#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "strata/kernels/rope_scaling.hpp"

namespace strata::vulkan {

class RopeTable {
public:
    RopeTable();
    ~RopeTable();

    RopeTable(const RopeTable&) = delete;
    RopeTable& operator=(const RopeTable&) = delete;

    bool initialize(
        int head_dim,
        int n_rot,
        int rows,
        int max_pos,
        const kernels::RopeScaling& scaling);

    bool execute(
        std::span<const float> input,
        std::span<const int32_t> positions,
        std::span<float> output);

    bool read_tables(
        std::span<float> cos_values,
        std::span<float> sin_values);

    size_t table_bytes() const;
    size_t table_uploads() const;
    size_t executions() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
