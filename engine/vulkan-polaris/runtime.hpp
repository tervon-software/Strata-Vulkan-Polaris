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

}
