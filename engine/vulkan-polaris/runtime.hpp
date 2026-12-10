#pragma once

#include "ggml-backend.h"
#include <cstddef>
#include <memory>

namespace strata::vulkan {

using Backend = std::unique_ptr<
    ggml_backend, decltype(&ggml_backend_free)>;

using Buffer = std::unique_ptr<
    ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

ggml_backend_dev_t find_polaris();

Backend open(ggml_backend_dev_t device);

Buffer allocate(ggml_backend_t backend, size_t bytes);

bool memory_info(ggml_backend_dev_t device,
                 size_t& free_bytes,
                 size_t& total_bytes);

void synchronize(ggml_backend_t backend);

// Maps live logical write cells through the same page table used by Attention.
// The caller guarantees that each cell has a distinct valid physical destination.
ggml_tensor* paged_fp16_write_rows(ggml_context* context, ggml_tensor* cells,
                                   ggml_tensor* page_table, int64_t physical_pages);

struct PagedKvViews {
    ggml_tensor* key;
    ggml_tensor* value;
};

// The caller owns persistent FP16 pools in page/head/cell/channel order.
// physical_rows contains one unique destination per source row. The views
// carry a graph dependency on the writes, so Attention sees the updated cache.
PagedKvViews write_paged_fp16_kv(ggml_context* context,
                                ggml_tensor* key_pool, ggml_tensor* value_pool,
                                ggml_tensor* keys, ggml_tensor* values,
                                ggml_tensor* physical_rows);

struct PagedAttentionInputs {
    ggml_tensor* query;
    ggml_tensor* key;
    ggml_tensor* value;
    ggml_tensor* mask;
    ggml_tensor* selected_ids;
    ggml_tensor* page_table;
    ggml_tensor* steps;
    ggml_tensor* key_scale = nullptr;
    ggml_tensor* value_scale = nullptr;
};

// Adds an Attention node over caller-owned graph tensors.
ggml_tensor* paged_attention(ggml_context* context,
                             const PagedAttentionInputs& inputs,
                             float scale);

// projection stores [Q | gate] for each head. Returns FP32 for the output
// projection. The caller can cast to FP16 at the prefill boundary.
ggml_tensor* qsa_output_gate(ggml_context* context, ggml_tensor* attention,
                              ggml_tensor* projection);

// Flattens the output heads per token and applies the output weights.
ggml_tensor* qsa_output_projection(ggml_context* context, ggml_tensor* attention,
                                   ggml_tensor* weights);




// Owns one completion event. Backend, graph and its tensors must outlive
// an outstanding submission. Use from the backend's owning thread.
class AsyncGraph {
public:
    explicit AsyncGraph(ggml_backend_t backend);
    ~AsyncGraph();

    AsyncGraph(const AsyncGraph&) = delete;
    AsyncGraph& operator=(const AsyncGraph&) = delete;

    ggml_status submit(ggml_cgraph* graph);
    void wait();

private:
    ggml_backend_t backend_;
    ggml_backend_event_t completion_;
    bool pending_ = false;
};


}
