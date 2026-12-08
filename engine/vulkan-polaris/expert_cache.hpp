#pragma once

#include "compute.hpp"
#include "strata/program/adaptive_expert_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::vulkan {

// Single-layer, fixed-size matrix residency adapter.
// Selection policy is shared with the original Strata engine.
// The caller owns Compute and serializes all operations.
class ExpertCache {
public:
    explicit ExpertCache(Compute& compute)
        : compute_(compute) {}

    bool initialize(
        size_t expert_count,
        std::span<const int32_t> initial) {

        if (!residency_.empty() ||
            expert_count == 0 ||
            expert_count >
                size_t(std::numeric_limits<int32_t>::max()) ||
            initial.empty() ||
            initial.size() != compute_.slot_count() ||
            initial.size() > expert_count)
            return false;

        std::vector<int32_t> map(expert_count, -1);

        for (size_t s = 0; s < initial.size(); ++s) {
            const int32_t e = initial[s];

            if (e < 0 ||
                size_t(e) >= expert_count ||
                map[e] >= 0)
                return false;

            map[e] = int32_t(s);
        }

        residency_ = std::move(map);
        return true;
    }

    int32_t slot_of(int32_t expert) const {
        if (expert < 0 ||
            size_t(expert) >= residency_.size())
            return -1;

        return residency_[expert];
    }

    bool translate(
        std::span<const int32_t> experts,
        std::span<int32_t> slots) const {

        if (experts.size() != slots.size())
            return false;

        for (int32_t e : experts)
            if (slot_of(e) < 0)
                return false;

        for (size_t i = 0; i < experts.size(); ++i)
            slots[i] = slot_of(experts[i]);

        return true;
    }

    template<class WeightSource>
    bool adapt(
        std::span<const float> usage,
        std::span<const uint8_t> pinned,
        float min_gain,
        int max_swaps,
        WeightSource&& source,
        size_t& completed) {

        completed = 0;

        if (residency_.empty() ||
            usage.size() != residency_.size() ||
            (!pinned.empty() &&
             pinned.size() != residency_.size()) ||
            max_swaps < 0)
            return false;

        using namespace strata::program;

        std::vector<ExpertScore> cand, vict;
        std::vector<AdaptiveExpertSwap> swaps;

        for (size_t e = 0; e < residency_.size(); ++e) {
            if (residency_[e] < 0) {
                if (usage[e] >= 2.0f)
                    cand.emplace_back(
                        usage[e], int32_t(e));
            } else if (pinned.empty() || !pinned[e]) {
                vict.emplace_back(
                    usage[e], int32_t(e));
            }
        }

        append_expert_swaps(
            0, cand, vict, min_gain, swaps);

        limit_expert_swaps(swaps, max_swaps);

        for (const auto& swap : swaps) {
            const int32_t slot = slot_of(swap.out);

            if (slot < 0 || slot_of(swap.in) >= 0)
                return false;

            const std::span<const uint8_t> weights =
                source(swap.in);

            if (!compute_.write_slot(
                    size_t(slot), weights))
                return false;

            // Publish only after synchronous GPU upload.
            residency_[swap.in] = slot;
            residency_[swap.out] = -1;

            ++completed;
        }

        return true;
    }

private:
    Compute& compute_;
    std::vector<int32_t> residency_;
};

} // namespace strata::vulkan
