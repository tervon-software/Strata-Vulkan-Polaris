#include "runtime.hpp"
#include "strata_paged_kv.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <mutex>
#include <string>

namespace strata::vulkan {

static std::string uppercase(std::string s) {
    for (char& ch : s)
        ch = char(std::toupper(
            static_cast<unsigned char>(ch)));
    return s;
}

ggml_backend_dev_t find_polaris() {
    static std::once_flag initialized;

    std::call_once(initialized, [] {
        ggml_backend_load_all();
    });

    for (size_t i = 0;
         i < ggml_backend_dev_count(); ++i) {

        auto* dev = ggml_backend_dev_get(i);

        if (!dev ||
            ggml_backend_dev_type(dev) !=
                GGML_BACKEND_DEVICE_TYPE_GPU)
            continue;

        auto* reg = ggml_backend_dev_backend_reg(dev);

        if (!reg) continue;

        const auto backend =
            uppercase(ggml_backend_reg_name(reg));

        if (backend.find("VULKAN") ==
            std::string::npos)
            continue;

        const char* description =
            ggml_backend_dev_description(dev);

        const auto name =
            uppercase(description ? description : "");

        if (name.find("POLARIS10") == std::string::npos &&
            name.find("POLARIS20") == std::string::npos &&
            name.find("ELLESMERE") == std::string::npos)
            continue;

        std::cout << "GPU=" << description << "\n"
                  << "BACKEND=" << backend << "\n";

        return dev;
    }

    return nullptr;
}

Backend open(ggml_backend_dev_t device) {
    return Backend(
        device ? ggml_backend_dev_init(device, nullptr)
               : nullptr,
        &ggml_backend_free);
}

Buffer allocate(ggml_backend_t backend, size_t bytes) {
    return Buffer(
        backend && bytes
            ? ggml_backend_alloc_buffer(backend, bytes)
            : nullptr,
        &ggml_backend_buffer_free);
}

bool memory_info(ggml_backend_dev_t device,
                 size_t& free_bytes,
                 size_t& total_bytes) {
    free_bytes = 0;
    total_bytes = 0;

    if (!device) return false;

    ggml_backend_dev_memory(
        device, &free_bytes, &total_bytes);

    return total_bytes > 0 &&
           free_bytes <= total_bytes;
}

void synchronize(ggml_backend_t backend) {
    if (backend)
        ggml_backend_synchronize(backend);
}

ggml_tensor* paged_attention(ggml_context* context,
                             const PagedAttentionInputs& inputs,
                             float scale) {
    auto* out = ggml_flash_attn_ext_rows(
        context, inputs.query, inputs.key, inputs.value, inputs.mask,
        inputs.selected_ids, scale, 0.0f, 0.0f);
    strata_paged_kv::attach(
        out, inputs.page_table, inputs.steps, inputs.key_scale, inputs.value_scale);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

ggml_tensor* qsa_output_gate(ggml_context* context, ggml_tensor* attention,
                              ggml_tensor* projection) {
    GGML_ASSERT(attention->type == GGML_TYPE_F32);
    GGML_ASSERT(projection->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(projection));
    const auto* shape = attention->ne;
    GGML_ASSERT(projection->ne[0] == 2 * shape[0]);
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        GGML_ASSERT(projection->ne[axis] == shape[axis]);
    }
    auto* gate = ggml_view_4d(
        context, projection, shape[0], shape[1], shape[2], shape[3],
        projection->nb[1], projection->nb[2], projection->nb[3],
        size_t(shape[0]) * sizeof(float));
    return ggml_mul(context, attention, ggml_sigmoid(context, ggml_cont(context, gate)));
}

ggml_tensor* qsa_output_projection(ggml_context* context, ggml_tensor* attention,
                                   ggml_tensor* weights) {
    GGML_ASSERT(ggml_is_contiguous(attention));
    GGML_ASSERT(weights->ne[2] == 1 && weights->ne[3] == 1);
    const int64_t channels = attention->ne[0] * attention->ne[1];
    const int64_t tokens = attention->ne[2] * attention->ne[3];
    GGML_ASSERT(weights->ne[0] == channels);
    return ggml_mul_mat(context, weights, ggml_reshape_2d(context, attention, channels, tokens));
}

AsyncGraph::AsyncGraph(ggml_backend_t backend)
    : backend_(backend),
      completion_(backend ? ggml_backend_event_new(ggml_backend_get_device(backend)) : nullptr) {}

AsyncGraph::~AsyncGraph() {
    wait();
    if (completion_) ggml_backend_event_free(completion_);
}

ggml_status AsyncGraph::submit(ggml_cgraph* graph) {
    if (!completion_ || !graph || pending_) return GGML_STATUS_FAILED;

    const auto status = ggml_backend_graph_compute_async(backend_, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(backend_);
        return status;
    }
    ggml_backend_event_record(completion_, backend_);
    pending_ = true;
    return GGML_STATUS_SUCCESS;
}

void AsyncGraph::wait() {
    if (!pending_) return;
    ggml_backend_event_synchronize(completion_);
    pending_ = false;
}

}
