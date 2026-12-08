#include "rope.hpp"
#include "runtime.hpp"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace strata::vulkan {

struct Rope::Impl {
    Backend backend{nullptr, &ggml_backend_free};

    std::unique_ptr<ggml_context, decltype(&ggml_free)>
        ctx{nullptr, &ggml_free};

    Buffer buffer{nullptr, &ggml_backend_buffer_free};

    ggml_tensor* input = nullptr;
    ggml_tensor* positions = nullptr;
    ggml_tensor* output = nullptr;
    ggml_cgraph* graph = nullptr;
};

Rope::Rope() = default;
Rope::~Rope() = default;

bool Rope::initialize(
    int head_dim,
    int n_rot,
    int heads,
    int tokens,
    float freq_base,
    RopeMode mode) {

    if (impl_ ||
        head_dim <= 0 ||
        n_rot <= 0 ||
        n_rot > head_dim ||
        n_rot % 2 != 0 ||
        heads <= 0 ||
        tokens <= 0 ||
        !std::isfinite(freq_base) ||
        freq_base <= 1.0f)
        return false;

    if (size_t(head_dim) >
        std::numeric_limits<size_t>::max() /
        sizeof(float) /
        size_t(heads) /
        size_t(tokens))
        return false;

    int ggml_mode;

    switch (mode) {
        case RopeMode::Normal:
            ggml_mode = GGML_ROPE_TYPE_NORMAL;
            break;

        case RopeMode::Neox:
            ggml_mode = GGML_ROPE_TYPE_NEOX;
            break;

        default:
            return false;
    }

    auto p = std::make_unique<Impl>();

    auto* device = find_polaris();

    if (!device)
        return false;

    p->backend = open(device);

    if (!p->backend)
        return false;

    ggml_init_params params{};
    params.mem_size = 512 * 1024;
    params.no_alloc = true;

    p->ctx.reset(ggml_init(params));

    if (!p->ctx)
        return false;

    p->input = ggml_new_tensor_3d(
        p->ctx.get(),
        GGML_TYPE_F32,
        head_dim,
        heads,
        tokens);

    p->positions = ggml_new_tensor_1d(
        p->ctx.get(),
        GGML_TYPE_I32,
        tokens);

    ggml_set_input(p->input);
    ggml_set_input(p->positions);

    p->output = ggml_rope_ext(
        p->ctx.get(),
        p->input,
        p->positions,
        nullptr,
        n_rot,
        ggml_mode,
        0,
        freq_base,
        1.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f);

    if (!p->output ||
        !ggml_backend_dev_supports_op(
            device, p->output))
        return false;

    ggml_set_output(p->output);

    p->graph = ggml_new_graph(p->ctx.get());

    if (!p->graph)
        return false;

    ggml_build_forward_expand(
        p->graph, p->output);

    p->buffer.reset(
        ggml_backend_alloc_ctx_tensors(
            p->ctx.get(),
            p->backend.get()));

    if (!p->buffer)
        return false;

    synchronize(p->backend.get());

    impl_ = std::move(p);

    return true;
}

bool Rope::execute(
    std::span<const float> input,
    std::span<const int32_t> positions,
    std::span<float> output) {

    if (!impl_)
        return false;

    auto& p = *impl_;

    if (input.size_bytes() !=
            ggml_nbytes(p.input) ||
        positions.size_bytes() !=
            ggml_nbytes(p.positions) ||
        output.size_bytes() !=
            ggml_nbytes(p.output))
        return false;

    if (std::any_of(
            positions.begin(),
            positions.end(),
            [](int32_t v) { return v < 0; }))
        return false;

    ggml_backend_tensor_set(
        p.input,
        input.data(),
        0,
        input.size_bytes());

    ggml_backend_tensor_set(
        p.positions,
        positions.data(),
        0,
        positions.size_bytes());

    if (ggml_backend_graph_compute(
            p.backend.get(), p.graph)
            != GGML_STATUS_SUCCESS) {

        synchronize(p.backend.get());
        return false;
    }

    synchronize(p.backend.get());

    ggml_backend_tensor_get(
        p.output,
        output.data(),
        0,
        output.size_bytes());

    return true;
}

}
