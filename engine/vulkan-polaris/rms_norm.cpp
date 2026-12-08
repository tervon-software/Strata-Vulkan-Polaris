#include "rms_norm.hpp"
#include "runtime.hpp"
#include "ggml-alloc.h"

#include <cmath>
#include <limits>
#include <utility>

namespace strata::vulkan {

struct RmsNorm::Impl {
    Backend backend{nullptr, &ggml_backend_free};

    std::unique_ptr<ggml_context, decltype(&ggml_free)>
        ctx{nullptr, &ggml_free};

    Buffer buffer{nullptr, &ggml_backend_buffer_free};

    ggml_tensor* input = nullptr;
    ggml_tensor* gamma = nullptr;
    ggml_tensor* norm = nullptr;
    ggml_tensor* output = nullptr;
    ggml_cgraph* graph = nullptr;
};

RmsNorm::RmsNorm() = default;
RmsNorm::~RmsNorm() = default;

bool RmsNorm::initialize(
    int64_t cols,
    int64_t rows,
    int64_t tokens,
    float epsilon,
    NormWeights mode,
    std::span<const float> gamma) {

    if (impl_ ||
        cols <= 0 ||
        rows <= 0 ||
        tokens <= 0 ||
        !std::isfinite(epsilon) ||
        epsilon < 0.0f)
        return false;

    constexpr size_t limit =
        std::numeric_limits<size_t>::max();

    if (size_t(cols) >
        limit / sizeof(float) /
        size_t(rows) / size_t(tokens))
        return false;

    size_t gamma_count = 0;

    switch (mode) {
        case NormWeights::None:
            break;

        case NormWeights::Shared:
            gamma_count = size_t(cols);
            break;

        case NormWeights::PerRow:
            gamma_count =
                size_t(cols) * size_t(rows);
            break;

        default:
            return false;
    }

    if (gamma.size() != gamma_count)
        return false;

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
        cols, rows, tokens);

    ggml_set_input(p->input);

    p->norm = ggml_rms_norm(
        p->ctx.get(),
        p->input,
        epsilon);

    if (!p->norm ||
        !ggml_backend_dev_supports_op(
            device, p->norm))
        return false;

    p->output = p->norm;

    if (mode != NormWeights::None) {
        p->gamma = ggml_new_tensor_2d(
            p->ctx.get(),
            GGML_TYPE_F32,
            cols,
            mode == NormWeights::Shared
                ? 1 : rows);

        ggml_set_input(p->gamma);

        p->output = ggml_mul(
            p->ctx.get(),
            p->norm,
            p->gamma);

        if (!p->output ||
            !ggml_backend_dev_supports_op(
                device, p->output))
            return false;
    }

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

    if (p->gamma) {
        ggml_backend_tensor_set(
            p->gamma,
            gamma.data(),
            0,
            gamma.size_bytes());
    }

    synchronize(p->backend.get());

    impl_ = std::move(p);

    return true;
}

bool RmsNorm::execute(
    std::span<const float> input,
    std::span<float> output) {

    if (!impl_)
        return false;

    auto& p = *impl_;

    if (input.size_bytes() !=
            ggml_nbytes(p.input) ||
        output.size_bytes() !=
            ggml_nbytes(p.output))
        return false;

    ggml_backend_tensor_set(
        p.input,
        input.data(),
        0,
        input.size_bytes());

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
