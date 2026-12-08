#pragma once

#include <cstdint>
#include <memory>
#include <span>

namespace strata::vulkan {

enum class RopeMode {
    Normal,
    Neox
};

class Rope {
public:
    Rope();
    ~Rope();

    Rope(const Rope&) = delete;
    Rope& operator=(const Rope&) = delete;

    bool initialize(
        int head_dim,
        int n_rot,
        int heads,
        int tokens,
        float freq_base,
        RopeMode mode);

    bool execute(
        std::span<const float> input,
        std::span<const int32_t> positions,
        std::span<float> output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
