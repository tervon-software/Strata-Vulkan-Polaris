#include "rope_table.hpp"
#include "rope.hpp"
#include "runtime.hpp"
#include "ggml-alloc.h"
#include "strata/kernels/rope_table_math.hpp"

#include <algorithm>
#include <array>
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

    std::unique_ptr<Rope> analytical;
    kernels::RopeScaling scaling;
    int head_dim = 0;
    size_t fallback_runs = 0;

    bool imrope = false;
    int rows = 0;

    std::array<ggml_tensor*,3> masks{};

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

    return initialize_internal(
        head_dim, n_rot, rows,
        max_pos, scaling, false);
}

bool RopeTable::initialize_imrope(
    int head_dim,
    int rows,
    int max_pos,
    const kernels::RopeScaling& scaling) {

    if ((head_dim != 128 && head_dim != 256) ||
        rows < 1 || rows > 65535)
        return false;

    return initialize_internal(
        head_dim, 64, rows,
        max_pos, scaling, true);
}

bool RopeTable::initialize_internal(
    int head_dim,
    int n_rot,
    int rows,
    int max_pos,
    const kernels::RopeScaling& scaling,
    bool imrope) {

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

    p->head_dim = head_dim;
    p->scaling = scaling;

    p->imrope = imrope;
    p->rows = rows;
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
        ctx, GGML_TYPE_I32,
        int64_t(rows)*(imrope ? 3 : 1));

    p->cos_table = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, half, max_pos);

    p->sin_table = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, half, max_pos);

    ggml_set_input(p->input);
    ggml_set_input(p->positions);
    ggml_set_input(p->cos_table);
    ggml_set_input(p->sin_table);

    ggml_tensor* c = nullptr;
    ggml_tensor* s = nullptr;

    if (!imrope) {
        c = ggml_get_rows(
            ctx, p->cos_table, p->positions);

        s = ggml_get_rows(
            ctx, p->sin_table, p->positions);
    } else {
        for (int axis=0; axis<3; ++axis) {
            p->masks[axis] =
                ggml_new_tensor_2d(
                    ctx, GGML_TYPE_F32,
                    half, 1);

            ggml_set_input(p->masks[axis]);
        }

        auto select_angles =
            [&](ggml_tensor* table)
                -> ggml_tensor* {

            ggml_tensor* result = nullptr;

            for (int axis=0; axis<3; ++axis) {
                auto* indices = ggml_view_1d(
                    ctx, p->positions, rows,
                    size_t(axis)*rows*
                    sizeof(int32_t));

                auto* selected = ggml_get_rows(
                    ctx, table, indices);

                auto* masked = ggml_mul(
                    ctx, selected,
                    p->masks[axis]);

                if (!ggml_backend_dev_supports_op(
                        device, selected) ||
                    !ggml_backend_dev_supports_op(
                        device, masked))
                    return nullptr;

                if (!result) {
                    result = masked;
                } else {
                    result = ggml_add(
                        ctx, result, masked);

                    if (!ggml_backend_dev_supports_op(
                            device, result))
                        return nullptr;
                }
            }

            return result;
        };

        c = select_angles(p->cos_table);
        s = select_angles(p->sin_table);

        if (!c || !s)
            return false;
    }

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

    if (imrope) {
        std::vector<float> mask(half);

        for (int axis=0; axis<3; ++axis) {
            for (int j=0; j<half; ++j)
                mask[j] =
                    j%3 == axis ? 1.0f : 0.0f;

            ggml_backend_tensor_set(
                p->masks[axis],
                mask.data(), 0,
                mask.size()*sizeof(float));
        }

        synchronize(p->backend.get());
    }

    p->bytes = 2*bytes;
    p->uploads = 2;

    impl_ = std::move(p);

    return true;
}

bool RopeTable::execute_imrope(
    std::span<const float> input,
    std::span<const int32_t> positions_thw,
    std::span<float> output) {

    if (!impl_ || !impl_->imrope)
        return false;

    const size_t rows = impl_->rows;

    if (positions_thw.size() != rows*3)
        return false;

    std::vector<int32_t> packed(rows*3);

    for (size_t r=0; r<rows; ++r) {
        for (size_t axis=0; axis<3; ++axis) {
            const int32_t v =
                positions_thw[r*3+axis];

            if (v < 0 || v >= impl_->max_pos)
                return false;

            packed[axis*rows+r] = v;
        }
    }

    return execute(input, packed, output);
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

bool RopeTable::execute_imrope_fallback(
    std::span<const float> input,
    std::span<const int32_t> positions_thw,
    std::span<float> output) {

    if (!impl_ || !impl_->imrope)
        return false;

    auto& p = *impl_;

    const size_t rows = p.rows;
    const size_t dim = p.head_dim;

    if (positions_thw.size() != rows*3 ||
        input.size() != rows*dim ||
        output.size() != rows*dim)
        return false;

    bool need_table = false;
    bool need_analytical = false;

    for (int32_t pos : positions_thw) {
        if (pos < 0)
            return false;

        if (pos < p.max_pos)
            need_table = true;
        else
            need_analytical = true;
    }

    // Fast path: all positions are cached.
    if (!need_analytical)
        return execute_imrope(
            input, positions_thw, output);

    // Allocate the analytical graph only when needed.
    if (!p.analytical) {
        auto analytical = std::make_unique<Rope>();

        if (!analytical->initialize_imrope(
                p.head_dim, p.rows, p.scaling))
            return false;

        p.analytical = std::move(analytical);
    }

    // All coordinates are outside the table.
    if (!need_table) {
        if (!p.analytical->execute_imrope(
                input, positions_thw, output))
            return false;

        ++p.fallback_runs;
        return true;
    }

    // Mixed coordinates: keep cached results
    // for every available pair.
    std::vector<int32_t> safe(
        positions_thw.begin(),
        positions_thw.end());

    for (auto& pos : safe)
        if (pos >= p.max_pos)
            pos = 0;

    std::vector<float> cached(input.size());
    std::vector<float> analytical(input.size());

    if (!execute_imrope(input, safe, cached))
        return false;

    if (!p.analytical->execute_imrope(
            input, positions_thw, analytical))
        return false;

    for (size_t r=0; r<rows; ++r) {
        const size_t off = r*dim;

        for (size_t j=0; j<32; ++j) {
            if (positions_thw[r*3+j%3]
                    >= p.max_pos) {

                cached[off+j] =
                    analytical[off+j];

                cached[off+j+32] =
                    analytical[off+j+32];
            }
        }
    }

    std::copy(
        cached.begin(), cached.end(),
        output.begin());

    ++p.fallback_runs;

    return true;
}

size_t RopeTable::fallback_executions() const {
    return impl_ ? impl_->fallback_runs : 0;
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
