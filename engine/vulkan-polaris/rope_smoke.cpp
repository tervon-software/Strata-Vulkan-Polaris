#include "rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace strata::vulkan;

struct Geometry {
    int dim;
    int rot;
    int heads;
    int tokens;
    float base;
};

int main() {
    const Geometry geometries[] = {
        {64, 64, 64, 5, 1e4f},
        {64, 64, 32, 5, 1e7f},
        {64, 64, 8, 2, 1e7f},
        {128, 64, 8, 5, 1e7f},
        {256, 64, 4, 3, 1e7f},
        {128, 128, 4, 3, 1e4f},
        {256, 128, 4, 3, 1e7f}
    };

    std::mt19937 rng(803);
    std::normal_distribution<float> dist(0, 1);

    size_t cases = 0;
    size_t outputs = 0;
    size_t pairs = 0;
    size_t tail_values = 0;
    size_t replays = 0;

    double max_error = 0.0;
    double max_length_error = 0.0;

    for (auto mode : {
        RopeMode::Normal,
        RopeMode::Neox
    }) {
        for (const auto& g : geometries) {
            Rope rope;

            if (!rope.initialize(
                    g.dim, g.rot,
                    g.heads, g.tokens,
                    g.base, mode)) {

                std::cerr
                    << "INIT_FAILED"
                    << " mode=" << int(mode)
                    << " dim=" << g.dim
                    << " rot=" << g.rot
                    << "\n";

                return 1;
            }

            const size_t n =
                size_t(g.dim) *
                g.heads * g.tokens;

            std::vector<float> x(n);
            std::vector<float> y(n);
            std::vector<float> ref(n);

            std::vector<int32_t> pos(g.tokens);

            const float theta_scale =
                std::pow(
                    g.base,
                    -2.0f / float(g.rot));

            for (int first : {
                0, 7, 4096,
                32768, 262144, 1000000
            }) {
                for (auto& v : x)
                    v = dist(rng);

                for (int t = 0; t < g.tokens; ++t)
                    pos[t] = first + t;

                if (!rope.execute(x, pos, y))
                    return 1;

                ref = x;

                // Original Hy4-Flash CUDA angle
                // formula, not CPU recurrence.
                for (int t = 0;
                     t < g.tokens; ++t) {

                    for (int h = 0;
                         h < g.heads; ++h) {

                        const size_t off =
                            (size_t(t)*g.heads+h)
                            * g.dim;

                        for (int j = 0;
                             j < g.rot/2; ++j) {

                            const int a =
                                mode == RopeMode::Normal
                                    ? 2*j : j;

                            const int b =
                                mode == RopeMode::Normal
                                    ? 2*j+1
                                    : j+g.rot/2;

                            const float theta =
                                float(pos[t]) *
                                std::pow(
                                    theta_scale,
                                    float(j));

                            const float c =
                                std::cos(theta);

                            const float s =
                                std::sin(theta);

                            ref[off+a] =
                                x[off+a]*c -
                                x[off+b]*s;

                            ref[off+b] =
                                x[off+a]*s +
                                x[off+b]*c;

                            const double before =
                                std::hypot(
                                    double(x[off+a]),
                                    double(x[off+b]));

                            const double after =
                                std::hypot(
                                    double(y[off+a]),
                                    double(y[off+b]));

                            const double err =
                                std::abs(after-before) /
                                std::max(before, 1e-9);

                            max_length_error =
                                std::max(
                                    max_length_error,
                                    err);

                            if (!std::isfinite(err) ||
                                err >= 1e-5) {

                                std::cerr
                                    << "PAIR_LENGTH_FAIL\n";

                                return 1;
                            }

                            ++pairs;
                        }

                        for (int d = g.rot;
                             d < g.dim; ++d) {

                            if (std::memcmp(
                                    &x[off+d],
                                    &y[off+d],
                                    sizeof(float)) != 0) {

                                std::cerr
                                    << "TAIL_CHANGED\n";

                                return 1;
                            }

                            ++tail_values;
                        }
                    }
                }

                // Preserve original Hy4-Flash
                // tolerances at tested positions.
                // Intermediate long positions use
                // an explicit interpolated test budget.
                double tol = 1e-5;

                if (first >= 4096)
                    tol = 2e-3;

                if (first > 4096)
                    tol = std::max(
                        2e-3,
                        0.3 * double(first) / 1e6);

                double case_error = 0.0;

                for (size_t i = 0; i < n; ++i) {
                    const double err =
                        std::abs(
                            double(y[i]) -
                            double(ref[i]));

                    if (!std::isfinite(y[i]) ||
                        err >= tol) {

                        std::cerr
                            << "NUMERIC_FAIL"
                            << " mode=" << int(mode)
                            << " dim=" << g.dim
                            << " rot=" << g.rot
                            << " pos=" << first
                            << " error=" << err
                            << " tolerance=" << tol
                            << "\n";

                        return 1;
                    }

                    case_error =
                        std::max(case_error, err);

                    ++outputs;
                }

                max_error =
                    std::max(max_error, case_error);

                // Reuse the same graph with identical
                // input and positions.
                auto alias = x;

                if (!rope.execute(alias, pos, alias) ||
                    std::memcmp(
                        alias.data(),
                        y.data(),
                        n*sizeof(float)) != 0) {

                    std::cerr
                        << "GRAPH_REPLAY_FAIL\n";

                    return 1;
                }

                ++replays;
                ++cases;

                std::cout
                    << "ROPE_CASE=PASS"
                    << " mode=" << int(mode)
                    << " dim=" << g.dim
                    << " rot=" << g.rot
                    << " pos=" << first
                    << " max_error=" << case_error
                    << "\n";
            }

            pos[0] = -1;

            if (rope.execute(x, pos, y))
                return 1;

            if (rope.execute(x, {}, y))
                return 1;
        }
    }

    Rope invalid;

    if (invalid.initialize(
            64, 65, 1, 1,
            1e7f, RopeMode::Normal))
        return 1;

    if (invalid.initialize(
            64, 63, 1, 1,
            1e7f, RopeMode::Normal))
        return 1;

    if (invalid.initialize(
            64, 64, 1, 1,
            0.0f, RopeMode::Normal))
        return 1;

    if (cases != 84)
        return 1;

    std::cout
        << "ROPE_CASES=" << cases << "\n"
        << "VERIFIED_OUTPUTS=" << outputs << "\n"
        << "ROTATED_PAIRS=" << pairs << "\n"
        << "VERIFIED_TAIL_VALUES=" << tail_values << "\n"
        << "GRAPH_REPLAYS=" << replays << "\n"
        << "MAX_ABSOLUTE_ERROR=" << max_error << "\n"
        << "MAX_PAIR_LENGTH_ERROR="
        << max_length_error << "\n"
        << "NORMAL_ROPE=PASS\n"
        << "NEOX_ROPE=PASS\n"
        << "PARTIAL_ROPE=PASS\n"
        << "LONG_POSITIONS=PASS\n"
        << "DYNAMIC_POSITIONS=PASS\n"
        << "PAIR_LENGTH_PRESERVATION=PASS\n"
        << "UNROTATED_TAIL=BYTE_EXACT\n"
        << "HOST_INPLACE=BYTE_EXACT\n"
        << "INVALID_ARGUMENTS_REJECTED=PASS\n"
        << "VULKAN_BASIC_ROPE=PASS\n";

    return 0;
}
