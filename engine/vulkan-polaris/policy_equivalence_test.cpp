#include "strata/program/adaptive_expert_policy.hpp"

#include <iostream>
#include <random>

using namespace strata::program;
using Swap = AdaptiveExpertSwap;

static void original(
    int64_t l,
    std::vector<ExpertScore>& cand,
    std::vector<ExpertScore>& vict,
    float min_gain,
    std::vector<Swap>& swaps) {

    if (cand.empty() || vict.empty()) return;

    std::sort(cand.begin(), cand.end(),
        [](auto& a, auto& b) {
            return a.first > b.first;
        });

    const size_t nc =
        std::min(cand.size(), vict.size());

    std::partial_sort(
        vict.begin(),
        vict.begin() + (ptrdiff_t) nc,
        vict.end(),
        [](auto& a, auto& b) {
            return a.first < b.first;
        });

    for (size_t i = 0; i < nc; ++i) {
        if (cand[i].first <
            vict[i].first + min_gain)
            break;

        swaps.push_back({
            cand[i].first - vict[i].first,
            (int32_t) l,
            cand[i].second,
            vict[i].second
        });
    }
}

int main() {
    std::mt19937 rng(803);

    constexpr int cases = 10000;

    for (int n = 0; n < cases; ++n) {
        std::vector<Swap> expected, actual;

        const float min_gain =
            n % 2 == 0
            ? 1.5f
            : float(rng() % 16) / 2.0f;

        const int max_swaps = rng() % 97;
        const int layers = 1 + rng() % 12;

        for (int l = 0; l < layers; ++l) {
            std::vector<ExpertScore> cand, vict;

            for (int e = 0; e < 64; ++e) {
                const float usage =
                    float(rng() % 64) / 2.0f;

                if (rng() % 2) {
                    if (usage >= 2.0f)
                        cand.emplace_back(usage, e);
                } else if (rng() % 4) {
                    vict.emplace_back(usage, e);
                }
            }

            if (n % 17 == 0) cand.clear();
            if (n % 19 == 0) vict.clear();

            auto c2 = cand;
            auto v2 = vict;

            original(
                l, cand, vict,
                min_gain, expected);

            append_expert_swaps(
                l, c2, v2,
                min_gain, actual);
        }

        std::sort(
            expected.begin(), expected.end(),
            [](const Swap& a, const Swap& b) {
                return a.gain > b.gain;
            });

        if ((int) expected.size() > max_swaps)
            expected.resize((size_t) max_swaps);

        limit_expert_swaps(actual, max_swaps);

        if (expected.size() != actual.size()) {
            std::cerr << "SIZE_MISMATCH case="
                      << n << "\n";
            return 1;
        }

        for (size_t i = 0; i < expected.size(); ++i) {
            const auto& a = expected[i];
            const auto& b = actual[i];

            if (a.gain != b.gain ||
                a.layer != b.layer ||
                a.in != b.in ||
                a.out != b.out) {
                std::cerr << "POLICY_MISMATCH case="
                          << n << " swap=" << i << "\n";
                return 1;
            }
        }
    }

    std::cout
        << "POLICY_EQUIVALENCE_CASES=10000\n"
        << "POLICY_MISMATCHES=0\n"
        << "POLICY_EQUIVALENCE=PASS\n";

    return 0;
}
