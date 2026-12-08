#pragma once

#include "runtime.hpp"
#include "ggml.h"

#include <cstdint>
#include <span>
#include <memory>

namespace strata::vulkan {

// Persistent, fixed-shape compute session.
// One weight upload, multiple synchronous executions.
class Compute {
public:
    Compute();
    ~Compute();

    Compute(const Compute&) = delete;
    Compute& operator=(const Compute&) = delete;

    bool initialize(
        ggml_type type,
        int64_t cols,
        int64_t rows,
        int64_t experts,
        int64_t used,
        int64_t tokens,
        std::span<const uint8_t> weights);

    bool execute(
        std::span<const float> input,
        std::span<const int32_t> ids,
        std::span<float> output);

    // Fixed-size expert slots in the existing GPU weight tensor.
    size_t slot_count() const;
    size_t slot_bytes() const;

    bool read_slot(
        size_t slot,
        std::span<uint8_t> output);

    // Synchronous replacement of one complete weight slot.
    // The caller publishes residency only after completion.
    bool write_slot(
        size_t slot,
        std::span<const uint8_t> weights);

    size_t slot_uploads() const;
    size_t slot_uploaded_bytes() const;

    size_t weight_uploads() const;
    size_t executions() const;
    size_t resident_weight_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
