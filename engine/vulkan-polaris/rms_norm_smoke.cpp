#include "rms_norm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace strata::vulkan;

int main() {
    constexpr float eps = 1e-5f;

    std::mt19937 rng(5);
    std::normal_distribution<float> dist(0, 1);

    size_t cases = 0;
    size_t values = 0;
    size_t row_checks = 0;
    size_t alias_checks = 0;

    double max_error = 0.0;

    for (int cols : {
        32, 33, 64, 100, 127,
        192, 255, 256, 257,
        512, 1000, 1536, 2048,
        2049, 3072, 4097,
        8192, 12288, 16384
    }) {
        for (int rows : {1, 5, 9}) {
            for (auto mode : {
                NormWeights::None,
                NormWeights::Shared,
                NormWeights::PerRow
            }) {
                const int tokens =
                    mode == NormWeights::PerRow
                        ? 3 : 1;

                size_t n =
                    size_t(cols) * rows * tokens;

                size_t nw = 0;

                if (mode == NormWeights::Shared)
                    nw = cols;

                if (mode == NormWeights::PerRow)
                    nw = size_t(cols) * rows;

                std::vector<float> gamma(nw);

                for (auto& v : gamma)
                    v = dist(rng);

                RmsNorm norm;

                if (!norm.initialize(
                        cols, rows, tokens,
                        eps, mode, gamma)) {
                    std::cerr
                        << "INIT_FAILED cols="
                        << cols
                        << " rows=" << rows
                        << " mode=" << int(mode)
                        << "\n";
                    return 1;
                }

                for (float scale : {
                    1.0f, 0.001f, 300.0f
                }) {
                    std::vector<float> x(n);
                    std::vector<float> y(n);

                    for (auto& v : x)
                        v = dist(rng) * scale;

                    if (!norm.execute(x, y))
                        return 1;

                    for (int t = 0;
                         t < tokens; ++t) {

                        for (int r = 0;
                             r < rows; ++r) {

                            const size_t off =
                                (size_t(t) * rows + r)
                                * cols;

                            double sum = 0;

                            for (int c = 0;
                                 c < cols; ++c) {
                                double v = x[off+c];
                                sum += v*v;
                            }

                            const double inv =
                                1.0 / std::sqrt(
                                    sum / cols +
                                    double(eps));

                            for (int c = 0;
                                 c < cols; ++c) {

                                double w = 1;

                                if (mode ==
                                    NormWeights::Shared)
                                    w = gamma[c];

                                if (mode ==
                                    NormWeights::PerRow)
                                    w = gamma[
                                        size_t(r)*cols+c];

                                const double ref =
                                    double(x[off+c])
                                    * inv * w;

                                const double error =
                                    std::abs(
                                        y[off+c]-ref);

                                max_error = std::max(
                                    max_error, error);

                                if (!std::isfinite(
                                        y[off+c]) ||
                                    error >
                                        1e-5 *
                                        std::abs(ref)
                                        + 1e-30) {

                                    std::cerr
                                        << "NUMERIC_FAIL"
                                        << " cols=" << cols
                                        << " rows=" << rows
                                        << " mode=" << int(mode)
                                        << " error=" << error
                                        << "\n";

                                    return 1;
                                }

                                ++values;
                            }
                        }
                    }

                    // Host-side aliasing:
                    // input and output share storage.
                    auto inplace = x;

                    if (!norm.execute(
                            inplace, inplace) ||
                        std::memcmp(
                            inplace.data(),
                            y.data(),
                            n*sizeof(float)) != 0)
                        return 1;

                    ++alias_checks;

                    // Each row alone must produce
                    // exactly the same output bits.
                    for (int r = 0;
                         r < rows; ++r) {

                        std::span<const float> w;

                        if (mode ==
                            NormWeights::Shared)
                            w = gamma;

                        if (mode ==
                            NormWeights::PerRow)
                            w = std::span<const float>(
                                gamma.data() +
                                    size_t(r)*cols,
                                cols);

                        RmsNorm single;

                        if (!single.initialize(
                                cols, 1, 1, eps,
                                w.empty()
                                    ? NormWeights::None
                                    : NormWeights::Shared,
                                w))
                            return 1;

                        std::vector<float> result(cols);

                        for (int t = 0;
                             t < tokens; ++t) {

                            size_t off =
                                (size_t(t)*rows+r)*cols;

                            if (!single.execute(
                                    std::span<const float>(
                                        x.data()+off,
                                        cols),
                                    result))
                                return 1;

                            if (std::memcmp(
                                    result.data(),
                                    y.data()+off,
                                    cols*sizeof(float))
                                    != 0) {

                                std::cerr
                                    << "ROW_INDEPENDENCE_FAIL"
                                    << " cols=" << cols
                                    << " rows=" << rows
                                    << " mode=" << int(mode)
                                    << "\n";

                                return 1;
                            }

                            ++row_checks;
                        }
                    }

                    ++cases;
                }
            }
        }
    }

    RmsNorm invalid;

    if (invalid.initialize(
            0, 1, 1, eps,
            NormWeights::None, {}))
        return 1;

    if (invalid.initialize(
            32, 1, 1, -1.0f,
            NormWeights::None, {}))
        return 1;

    if (invalid.initialize(
            32, 1, 1, eps,
            NormWeights::Shared, {}))
        return 1;

    if (cases != 513)
        return 1;

    std::cout
        << "RMSNORM_CASES=" << cases << "\n"
        << "VERIFIED_VALUES=" << values << "\n"
        << "ROW_CHECKS=" << row_checks << "\n"
        << "HOST_ALIAS_CHECKS=" << alias_checks << "\n"
        << "MAX_ABSOLUTE_ERROR=" << max_error << "\n"
        << "UNWEIGHTED_RMSNORM=PASS\n"
        << "SHARED_GAMMA=PASS\n"
        << "PER_ROW_GAMMA=PASS\n"
        << "MULTI_TOKEN_RMSNORM=PASS\n"
        << "ROW_INDEPENDENCE=BYTE_EXACT\n"
        << "HOST_INPLACE=BYTE_EXACT\n"
        << "INVALID_ARGUMENTS_REJECTED=PASS\n"
        << "VULKAN_RMSNORM=PASS\n";

    return 0;
}
