#pragma once

#include <cstdint>
#include <memory>
#include <span>

namespace strata::vulkan {

enum class NormWeights {
    None,
    Shared,
    PerRow
};

class RmsNorm {
public:
    RmsNorm();
    ~RmsNorm();

    RmsNorm(const RmsNorm&) = delete;
    RmsNorm& operator=(const RmsNorm&) = delete;

    bool initialize(
        int64_t cols,
        int64_t rows,
        int64_t tokens,
        float epsilon,
        NormWeights mode,
        std::span<const float> gamma);

    bool execute(
        std::span<const float> input,
        std::span<float> output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
