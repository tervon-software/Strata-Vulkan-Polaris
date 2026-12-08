#include "runtime.hpp"
#include "ggml.h"
#include "ggml-alloc.h"

#include <cstdint>
#include <iostream>
#include <vector>
#include <memory>

int main() {
    using namespace strata::vulkan;

    auto* device = find_polaris();

    if (!device) {
        std::cerr << "FAIL: Polaris Vulkan GPU not found\n";
        return 1;
    }

    auto backend = open(device);

    if (!backend) return 2;

    size_t free_bytes = 0;
    size_t total_bytes = 0;

    if (!memory_info(device, free_bytes, total_bytes))
        return 3;

    std::cout << "VRAM_TOTAL=" << total_bytes << "\n"
              << "VRAM_FREE=" << free_bytes << "\n";

    constexpr size_t bytes = 16 * 1024 * 1024;

    {
        auto buffer = allocate(backend.get(), bytes);

        if (!buffer) return 4;

        if (ggml_backend_buffer_get_size(buffer.get()) < bytes)
            return 5;
    }

    std::cout << "ALLOCATION_RELEASE=PASS\n";

    ggml_init_params params{};
    params.mem_size = 512 * 1024;
    params.no_alloc = true;

    std::unique_ptr<ggml_context, decltype(&ggml_free)>
        ctx(ggml_init(params), &ggml_free);

    if (!ctx) return 6;

    auto* tensor = ggml_new_tensor_1d(
        ctx.get(), GGML_TYPE_I8, bytes);

    Buffer buffer(
        ggml_backend_alloc_ctx_tensors(
            ctx.get(), backend.get()),
        &ggml_backend_buffer_free);

    if (!buffer) return 7;

    std::vector<uint8_t> source(bytes);
    std::vector<uint8_t> result(bytes, 0);

    for (size_t i = 0; i < bytes; ++i)
        source[i] = uint8_t((i * 37 + 19) % 256);

    ggml_backend_tensor_set(
        tensor, source.data(), 0, bytes);

    synchronize(backend.get());

    ggml_backend_tensor_get(
        tensor, result.data(), 0, bytes);

    synchronize(backend.get());

    if (source != result) {
        std::cerr << "FAIL: memory roundtrip mismatch\n";
        return 8;
    }

    std::cout << "TRANSFER_BYTES=" << bytes << "\n"
              << "RAM_VRAM_RAM=BYTE_EXACT\n"
              << "SYNCHRONIZATION=PASS\n"
              << "VULKAN_RUNTIME=PASS\n";

    return 0;
}
