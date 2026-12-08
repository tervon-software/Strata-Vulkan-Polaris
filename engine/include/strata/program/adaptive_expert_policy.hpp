#pragma once

// Original Strata adaptive expert ranking extracted
// from generate.cpp. Backend-independent.
// Candidate eligibility remains with each caller.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::program {

struct AdaptiveExpertSwap {
    float gain;
    int32_t layer, in, out;
};

using ExpertScore = std::pair<float, int32_t>;

template<class Swap>
inline void append_expert_swaps(
    int64_t l,
    std::vector<ExpertScore>& cand,
    std::vector<ExpertScore>& vict,
    float min_gain,
    std::vector<Swap>& swaps) {

                if (cand.empty() || vict.empty()) return;
                std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                  [](auto& a, auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + min_gain) break;
                    swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                }

}

template<class Swap>
inline void limit_expert_swaps(
    std::vector<Swap>& swaps,
    int max_swaps) {

            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);

}

} // namespace strata::program
