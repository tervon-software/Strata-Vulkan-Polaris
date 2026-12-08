#include "fused_norm_rope.hpp"
#include "runtime.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "strata/kernels/rope_table_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace strata::vulkan {

struct FusedNormRope::Impl {
    Backend backend{nullptr, &ggml_backend_free};

    std::unique_ptr<ggml_context, decltype(&ggml_free)>
        ctx{nullptr, &ggml_free};

    Buffer buffer{nullptr, &ggml_backend_buffer_free};

    ggml_tensor* storage = nullptr;
    ggml_tensor* gamma = nullptr;
    ggml_tensor* positions = nullptr;
    ggml_tensor* table = nullptr;
    ggml_tensor* output = nullptr;
    ggml_cgraph* graph = nullptr;

    int rows = 0;

    size_t runs = 0;
    size_t bytes = 0;
    size_t uploads = 0;

    std::vector<int32_t> packed;
};

FusedNormRope::FusedNormRope() = default;
FusedNormRope::~FusedNormRope() = default;

bool FusedNormRope::initialize(
    int head_dim,
    int rows,
    int in_stride,
    float epsilon,
    const kernels::RopeScaling& scaling,
    std::span<const float> gamma,
    int table_capacity) {

    using Type = kernels::RopeScalingType;

    if (impl_ ||
        (head_dim != 128 && head_dim != 256) ||
        rows < 1 || rows > 65535 ||
        in_stride < head_dim ||
        !std::isfinite(epsilon) ||
        epsilon < 0 ||
        gamma.size() != size_t(head_dim) ||
        table_capacity < 0 ||
        table_capacity > 67108863 ||
        kernels::rope_scaling_invalid(scaling))
        return false;

    if (scaling.type != Type::None &&
        scaling.type != Type::Linear &&
        scaling.type != Type::YaRN)
        return false;

    if (uint64_t(in_stride)*uint64_t(rows) >
        std::numeric_limits<uint32_t>::max())
        return false;

    const bool none =
        scaling.type == Type::None;

    const auto k = scaling.kernel_args(64);

    const float base =
        static_cast<float>(scaling.freq_base);

    if (!std::isfinite(base) || base <= 1 ||
        !std::isfinite(k.freq_scale) ||
        k.freq_scale <= 0 ||
        !std::isfinite(k.ext_factor) ||
        !std::isfinite(k.attn_factor))
        return false;

    if (!none &&
        (scaling.orig_ctx <= 0 ||
         scaling.orig_ctx >
            std::numeric_limits<int>::max()))
        return false;

    const int orig_ctx =
        none ? 0 : int(scaling.orig_ctx);

    if (!none &&
        double(orig_ctx) != scaling.orig_ctx)
        return false;

    const float beta_fast =
        none ? 32.0f : float(scaling.beta_fast);

    const float beta_slow =
        none ? 1.0f : float(scaling.beta_slow);

    if (!std::isfinite(beta_fast) ||
        !std::isfinite(beta_slow) ||
        beta_fast <= 0 || beta_slow <= 0)
        return false;

    auto p = std::make_unique<Impl>();

    auto* device = find_polaris();
    if (!device) return false;

    p->backend = open(device);
    if (!p->backend) return false;

    ggml_init_params params{};
    params.mem_size = 2*1024*1024;
    params.no_alloc = true;

    p->ctx.reset(ggml_init(params));
    if (!p->ctx) return false;

    auto* g = p->ctx.get();

    p->storage = ggml_new_tensor_3d(
        g, GGML_TYPE_F32, in_stride, 1, rows);

    auto* x = ggml_view_3d(
        g, p->storage, head_dim, 1, rows,
        size_t(in_stride)*sizeof(float),
        size_t(in_stride)*sizeof(float),
        0);

    p->gamma = ggml_new_tensor_1d(
        g, GGML_TYPE_F32, head_dim);

    p->positions = ggml_new_tensor_1d(
        g, GGML_TYPE_I32, int64_t(rows)*4);

    ggml_set_input(p->storage);
    ggml_set_input(p->gamma);
    ggml_set_input(p->positions);

    auto* norm = ggml_rms_norm(
        g, x, epsilon);

    auto* weighted = ggml_mul(
        g, norm, p->gamma);

    int sections[4] = {11,11,10,0};

    p->output = ggml_rope_multi(
        g, weighted, p->positions,
        nullptr, 64, sections,
        GGML_ROPE_TYPE_IMROPE,
        orig_ctx, base,
        k.freq_scale, k.ext_factor,
        k.attn_factor,
        beta_fast, beta_slow);

    if (table_capacity > 0) {
        p->table = ggml_new_tensor_2d(
            g, GGML_TYPE_F32,
            64, table_capacity);

        ggml_set_input(p->table);
        p->output->src[3] = p->table;
    }

    for (auto* op : {norm,weighted,p->output}) {
        if (!ggml_backend_dev_supports_op(
                device,op))
            return false;
    }

    ggml_set_output(p->output);

    p->graph = ggml_new_graph(g);

    ggml_build_forward_expand(
        p->graph,p->output);

    p->buffer.reset(
        ggml_backend_alloc_ctx_tensors(
            g,p->backend.get()));

    if (!p->buffer)
        return false;

    ggml_backend_tensor_set(
        p->gamma,gamma.data(),
        0,gamma.size_bytes());

    if (p->table) {
        const size_t count =
            size_t(table_capacity)*32;

        std::vector<float> c(count),s(count);
        std::vector<float> combined(count*2);

        kernels::table_detail::build_rope_table(
            64,scaling,table_capacity,
            c.data(),s.data());

        for (size_t i=0;i<count;++i) {
            combined[2*i]=c[i];
            combined[2*i+1]=s[i];
        }

        p->bytes =
            combined.size()*sizeof(float);

        ggml_backend_tensor_set(
            p->table,combined.data(),
            0,p->bytes);

        p->uploads=1;
    }

    p->rows=rows;
    p->packed.resize(size_t(rows)*4);

    synchronize(p->backend.get());

    impl_=std::move(p);

    return true;
}

bool FusedNormRope::execute(
    std::span<const float> input,
    std::span<const int32_t> positions_thw,
    std::span<float> output) {

    if (!impl_) return false;

    auto& p=*impl_;

    if (input.size_bytes()!=
            ggml_nbytes(p.storage) ||
        output.size_bytes()!=
            ggml_nbytes(p.output) ||
        positions_thw.size()!=size_t(p.rows)*3)
        return false;

    if (std::any_of(
            positions_thw.begin(),
            positions_thw.end(),
            [](int32_t v){return v<0;}))
        return false;

    for (int r=0;r<p.rows;++r) {
        for (int axis=0;axis<3;++axis) {
            p.packed[size_t(axis)*p.rows+r] =
                positions_thw[size_t(r)*3+axis];
        }

        p.packed[size_t(3)*p.rows+r] =
            positions_thw[size_t(r)*3];
    }

    ggml_backend_tensor_set(
        p.storage,input.data(),
        0,input.size_bytes());

    ggml_backend_tensor_set(
        p.positions,p.packed.data(),
        0,p.packed.size()*sizeof(int32_t));

    if (ggml_backend_graph_compute(
            p.backend.get(),p.graph)
            != GGML_STATUS_SUCCESS) {

        synchronize(p.backend.get());
        return false;
    }

    synchronize(p.backend.get());

    ggml_backend_tensor_get(
        p.output,output.data(),
        0,output.size_bytes());

    ++p.runs;

    return true;
}

size_t FusedNormRope::executions() const {
    return impl_ ? impl_->runs : 0;
}

size_t FusedNormRope::table_bytes() const {
    return impl_ ? impl_->bytes : 0;
}

size_t FusedNormRope::table_uploads() const {
    return impl_ ? impl_->uploads : 0;
}

}
