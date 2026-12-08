#include "rope_table.hpp"
#include "runtime.hpp"
#include "ggml-alloc.h"
#include "strata/kernels/rope_table_math.hpp"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace strata::vulkan {

struct RopeTable::Impl {
    Backend backend{nullptr, &ggml_backend_free};

    std::unique_ptr<ggml_context, decltype(&ggml_free)>
        ctx{nullptr, &ggml_free};

    Buffer buffer{nullptr, &ggml_backend_buffer_free};

    ggml_tensor* input = nullptr;
    ggml_tensor* positions = nullptr;
    ggml_tensor* cos_table = nullptr;
    ggml_tensor* sin_table = nullptr;
    ggml_tensor* output = nullptr;
    ggml_cgraph* graph = nullptr;

    int max_pos = 0;
    size_t bytes = 0;
    size_t uploads = 0;
    size_t runs = 0;
};

RopeTable::RopeTable() = default;
RopeTable::~RopeTable() = default;

bool RopeTable::initialize(
    int head_dim,
    int n_rot,
    int rows,
    int max_pos,
    const kernels::RopeScaling& scaling) {

    if (impl_ ||
        head_dim <= 0 ||
        n_rot <= 0 ||
        n_rot > head_dim ||
        n_rot % 2 ||
        rows <= 0 ||
        max_pos <= 0 ||
        kernels::rope_scaling_invalid(scaling))
        return false;

    using Type = kernels::RopeScalingType;

    if (scaling.type != Type::None &&
        scaling.type != Type::Linear &&
        scaling.type != Type::YaRN)
        return false;

    const int half = n_rot / 2;

    constexpr size_t limit =
        std::numeric_limits<size_t>::max();

    if (size_t(half) >
            limit / sizeof(float) / 2 /
            size_t(max_pos) ||
        size_t(head_dim) >
            limit / sizeof(float) /
            size_t(rows))
        return false;

    auto p = std::make_unique<Impl>();

    auto* device = find_polaris();

    if (!device)
        return false;

    p->backend = open(device);

    if (!p->backend)
        return false;

    p->max_pos = max_pos;

    ggml_init_params params{};
    params.mem_size = 512 * 1024;
    params.no_alloc = true;

    p->ctx.reset(ggml_init(params));

    if (!p->ctx)
        return false;

    auto* ctx = p->ctx.get();

    p->input = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, head_dim, rows);

    p->positions = ggml_new_tensor_1d(
        ctx, GGML_TYPE_I32, rows);

    p->cos_table = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, half, max_pos);

    p->sin_table = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, half, max_pos);

    ggml_set_input(p->input);
    ggml_set_input(p->positions);
    ggml_set_input(p->cos_table);
    ggml_set_input(p->sin_table);

    auto* c = ggml_get_rows(
        ctx, p->cos_table, p->positions);

    auto* s = ggml_get_rows(
        ctx, p->sin_table, p->positions);

    const size_t stride =
        p->input->nb[1];

    auto* a = ggml_cont(
        ctx,
        ggml_view_2d(
            ctx, p->input,
            half, rows, stride, 0));

    auto* b = ggml_cont(
        ctx,
        ggml_view_2d(
            ctx, p->input,
            half, rows, stride,
            size_t(half)*sizeof(float)));

    auto* ac = ggml_mul(ctx, a, c);
    auto* bs = ggml_mul(ctx, b, s);
    auto* as = ggml_mul(ctx, a, s);
    auto* bc = ggml_mul(ctx, b, c);

    auto* left = ggml_sub(ctx, ac, bs);
    auto* right = ggml_add(ctx, as, bc);

    auto* rotated = ggml_concat(
        ctx, left, right, 0);

    p->output = rotated;

    for (auto* op : {
        c, s, a, b,
        ac, bs, as, bc,
        left, right, rotated
    }) {
        if (!ggml_backend_dev_supports_op(
                device, op))
            return false;
    }

    if (head_dim > n_rot) {
        auto* tail = ggml_cont(
            ctx,
            ggml_view_2d(
                ctx, p->input,
                head_dim-n_rot,
                rows, stride,
                size_t(n_rot)*sizeof(float)));

        p->output = ggml_concat(
            ctx, rotated, tail, 0);

        if (!ggml_backend_dev_supports_op(
                device, tail) ||
            !ggml_backend_dev_supports_op(
                device, p->output))
            return false;
    }

    ggml_set_output(p->output);

    p->graph = ggml_new_graph(ctx);

    if (!p->graph)
        return false;

    ggml_build_forward_expand(
        p->graph, p->output);

    p->buffer.reset(
        ggml_backend_alloc_ctx_tensors(
            ctx, p->backend.get()));

    if (!p->buffer)
        return false;

    const size_t count =
        size_t(half)*max_pos;

    std::vector<float> cos_values(count);
    std::vector<float> sin_values(count);

    kernels::table_detail::build_rope_table(
        n_rot, scaling, max_pos,
        cos_values.data(),
        sin_values.data());

    const size_t bytes =
        count*sizeof(float);

    ggml_backend_tensor_set(
        p->cos_table,
        cos_values.data(), 0, bytes);

    ggml_backend_tensor_set(
        p->sin_table,
        sin_values.data(), 0, bytes);

    synchronize(p->backend.get());

    p->bytes = 2*bytes;
    p->uploads = 2;

    impl_ = std::move(p);

    return true;
}

bool RopeTable::execute(
    std::span<const float> input,
    std::span<const int32_t> positions,
    std::span<float> output) {

    if (!impl_)
        return false;

    auto& p = *impl_;

    if (input.size_bytes() !=
            ggml_nbytes(p.input) ||
        output.size_bytes() !=
            ggml_nbytes(p.output) ||
        positions.size_bytes() !=
            ggml_nbytes(p.positions))
        return false;

    for (int32_t pos : positions)
        if (pos < 0 || pos >= p.max_pos)
            return false;

    ggml_backend_tensor_set(
        p.input, input.data(),
        0, input.size_bytes());

    ggml_backend_tensor_set(
        p.positions, positions.data(),
        0, positions.size_bytes());

    if (ggml_backend_graph_compute(
            p.backend.get(), p.graph)
            != GGML_STATUS_SUCCESS) {

        synchronize(p.backend.get());
        return false;
    }

    synchronize(p.backend.get());

    ggml_backend_tensor_get(
        p.output, output.data(),
        0, output.size_bytes());

    ++p.runs;

    return true;
}

bool RopeTable::read_tables(
    std::span<float> cos_values,
    std::span<float> sin_values) {

    if (!impl_)
        return false;

    auto& p = *impl_;

    if (cos_values.size_bytes() !=
            ggml_nbytes(p.cos_table) ||
        sin_values.size_bytes() !=
            ggml_nbytes(p.sin_table))
        return false;

    synchronize(p.backend.get());

    ggml_backend_tensor_get(
        p.cos_table,
        cos_values.data(),
        0, cos_values.size_bytes());

    ggml_backend_tensor_get(
        p.sin_table,
        sin_values.data(),
        0, sin_values.size_bytes());

    return true;
}

size_t RopeTable::table_bytes() const {
    return impl_ ? impl_->bytes : 0;
}

size_t RopeTable::table_uploads() const {
    return impl_ ? impl_->uploads : 0;
}

size_t RopeTable::executions() const {
    return impl_ ? impl_->runs : 0;
}

}
