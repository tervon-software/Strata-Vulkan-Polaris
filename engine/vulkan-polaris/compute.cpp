#include "compute.hpp"
#include "ggml-alloc.h"

#include <limits>
#include <utility>

namespace strata::vulkan {

struct Compute::Impl {
    Backend backend{nullptr, &ggml_backend_free};

    std::unique_ptr<ggml_context, decltype(&ggml_free)>
        ctx{nullptr, &ggml_free};

    Buffer buffer{nullptr, &ggml_backend_buffer_free};

    ggml_tensor* w = nullptr;
    ggml_tensor* x = nullptr;
    ggml_tensor* ids = nullptr;
    ggml_tensor* out = nullptr;
    ggml_cgraph* graph = nullptr;

    int64_t experts = 0;
    size_t uploads = 0;
    size_t slot_writes = 0;
    size_t slot_write_bytes = 0;
    size_t runs = 0;
    size_t weight_bytes = 0;
};

Compute::Compute() = default;
Compute::~Compute() = default;

bool Compute::initialize(
    ggml_type type,
    int64_t cols,
    int64_t rows,
    int64_t experts,
    int64_t used,
    int64_t tokens,
    std::span<const uint8_t> weights) {

    if (impl_) return false;

    if (type != GGML_TYPE_Q4_0 &&
        type != GGML_TYPE_Q4_K &&
        type != GGML_TYPE_IQ4_XS &&
        type != GGML_TYPE_Q8_0)
        return false;

    if (cols <= 0 || rows <= 0 ||
        experts <= 0 || used <= 0 ||
        tokens <= 0 || used > experts)
        return false;

    if (cols % ggml_blck_size(type) != 0)
        return false;

    const bool moe = experts > 1;

    if (!moe && (used != 1 || tokens != 1))
        return false;

    constexpr size_t limit =
        std::numeric_limits<size_t>::max();

    const size_t row_bytes =
        ggml_row_size(type, cols);

    if (!row_bytes ||
        size_t(rows) > limit / row_bytes ||
        size_t(experts) >
            limit / (row_bytes * size_t(rows)))
        return false;

    if (weights.size() !=
        row_bytes * size_t(rows) * size_t(experts))
        return false;

    if (size_t(cols) > limit / sizeof(float) /
        size_t(tokens))
        return false;

    if (size_t(rows) > limit / sizeof(float) /
        size_t(used) / size_t(tokens))
        return false;

    auto p = std::make_unique<Impl>();

    auto* device = find_polaris();

    if (!device) return false;

    p->backend = open(device);

    if (!p->backend) return false;

    ggml_init_params params{};
    params.mem_size = 512 * 1024;
    params.no_alloc = true;

    p->ctx.reset(ggml_init(params));

    if (!p->ctx) return false;

    p->w = moe
        ? ggml_new_tensor_3d(
            p->ctx.get(), type, cols, rows, experts)
        : ggml_new_tensor_2d(
            p->ctx.get(), type, cols, rows);

    p->x = moe
        ? ggml_new_tensor_3d(
            p->ctx.get(), GGML_TYPE_F32,
            cols, 1, tokens)
        : ggml_new_tensor_1d(
            p->ctx.get(), GGML_TYPE_F32, cols);

    if (moe) {
        p->ids = ggml_new_tensor_2d(
            p->ctx.get(), GGML_TYPE_I32,
            used, tokens);

        ggml_set_input(p->ids);

        p->out = ggml_mul_mat_id_ext(
            p->ctx.get(), p->w, p->x,
            p->ids, nullptr, nullptr);
    } else {
        p->out = ggml_mul_mat(
            p->ctx.get(), p->w, p->x);
    }

    if (!p->out ||
        p->out->ne[0] != rows ||
        p->out->ne[1] != used ||
        p->out->ne[2] != tokens ||
        ggml_nbytes(p->w) != weights.size())
        return false;

    ggml_set_input(p->w);
    ggml_set_input(p->x);
    ggml_set_output(p->out);

    p->graph = ggml_new_graph(p->ctx.get());

    if (!p->graph) return false;

    ggml_build_forward_expand(
        p->graph, p->out);

    if (!ggml_backend_dev_supports_op(
            device, p->out))
        return false;

    p->buffer.reset(
        ggml_backend_alloc_ctx_tensors(
            p->ctx.get(), p->backend.get()));

    if (!p->buffer) return false;

    ggml_backend_tensor_set(
        p->w, weights.data(), 0, weights.size());

    synchronize(p->backend.get());

    p->experts = experts;
    p->weight_bytes = weights.size();
    p->uploads = 1;

    impl_ = std::move(p);

    return true;
}

bool Compute::execute(
    std::span<const float> input,
    std::span<const int32_t> ids,
    std::span<float> output) {

    if (!impl_) return false;

    auto& p = *impl_;

    if (input.size_bytes() != ggml_nbytes(p.x) ||
        output.size_bytes() != ggml_nbytes(p.out))
        return false;

    if (p.ids) {
        if (ids.size_bytes() != ggml_nbytes(p.ids))
            return false;

        for (auto id : ids)
            if (id < 0 || id >= p.experts)
                return false;
    } else if (!ids.empty()) {
        return false;
    }

    ggml_backend_tensor_set(
        p.x, input.data(), 0, input.size_bytes());

    if (p.ids)
        ggml_backend_tensor_set(
            p.ids, ids.data(), 0, ids.size_bytes());

    if (ggml_backend_graph_compute(
            p.backend.get(), p.graph)
            != GGML_STATUS_SUCCESS) {
        synchronize(p.backend.get());
        return false;
    }

    synchronize(p.backend.get());

    ggml_backend_tensor_get(
        p.out, output.data(), 0, output.size_bytes());

    ++p.runs;

    return true;
}

size_t Compute::slot_count() const {
    return impl_ ? size_t(impl_->experts) : 0;
}

size_t Compute::slot_bytes() const {
    return impl_
        ? impl_->weight_bytes / size_t(impl_->experts)
        : 0;
}

bool Compute::read_slot(
    size_t slot,
    std::span<uint8_t> output) {

    if (!impl_ || slot >= slot_count() ||
        output.size() != slot_bytes())
        return false;

    auto& p = *impl_;

    synchronize(p.backend.get());

    ggml_backend_tensor_get(
        p.w,
        output.data(),
        slot * slot_bytes(),
        slot_bytes());

    synchronize(p.backend.get());

    return true;
}

bool Compute::write_slot(
    size_t slot,
    std::span<const uint8_t> weights) {

    if (!impl_ || slot >= slot_count() ||
        weights.size() != slot_bytes())
        return false;

    auto& p = *impl_;

    if (p.slot_writes ==
            std::numeric_limits<size_t>::max() ||
        weights.size() >
            std::numeric_limits<size_t>::max()
                - p.slot_write_bytes)
        return false;

    synchronize(p.backend.get());

    ggml_backend_tensor_set(
        p.w,
        weights.data(),
        slot * slot_bytes(),
        slot_bytes());

    synchronize(p.backend.get());

    ++p.slot_writes;
    p.slot_write_bytes += weights.size();

    return true;
}

size_t Compute::slot_uploads() const {
    return impl_ ? impl_->slot_writes : 0;
}

size_t Compute::slot_uploaded_bytes() const {
    return impl_ ? impl_->slot_write_bytes : 0;
}

size_t Compute::weight_uploads() const {
    return impl_ ? impl_->uploads : 0;
}

size_t Compute::executions() const {
    return impl_ ? impl_->runs : 0;
}

size_t Compute::resident_weight_bytes() const {
    return impl_ ? impl_->weight_bytes : 0;
}

}
