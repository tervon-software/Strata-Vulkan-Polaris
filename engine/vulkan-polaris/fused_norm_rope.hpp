#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "strata/kernels/rope_scaling.hpp"

namespace strata::vulkan {

class FusedNormRope {
public:
    FusedNormRope();
    ~FusedNormRope();

    FusedNormRope(const FusedNormRope&) = delete;
    FusedNormRope& operator=(const FusedNormRope&) = delete;

    bool initialize(
        int head_dim,
        int rows,
        int in_stride,
        float epsilon,
        const kernels::RopeScaling& scaling,
        std::span<const float> gamma,
        int table_capacity);

    bool execute(
        std::span<const float> input,
        std::span<const int32_t> positions_thw,
        std::span<float> output);

    size_t executions() const;
    size_t table_bytes() const;
    size_t table_uploads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
