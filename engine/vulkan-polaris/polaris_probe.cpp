#include "runtime.hpp"

#include <iostream>

int main() {
    using namespace strata::vulkan;

    auto* device = find_polaris();
    if (!device) {
        std::cerr << "POLARIS_NOT_FOUND\n";
        return 2;
    }

    ggml_backend_dev_props properties{};
    ggml_backend_dev_get_props(device, &properties);
    if (!properties.caps.async || !properties.caps.events) {
        std::cerr << "POLARIS_ASYNC_UNAVAILABLE\n";
        return 3;
    }

    auto backend = open(device);
    if (!backend) {
        std::cerr << "POLARIS_BACKEND_INIT_FAILED\n";
        return 3;
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (!memory_info(device, free_bytes, total_bytes)) {
        std::cerr << "POLARIS_MEMORY_QUERY_FAILED\n";
        return 3;
    }

    auto* completion = ggml_backend_event_new(device);
    if (!completion) {
        std::cerr << "POLARIS_EVENT_INIT_FAILED\n";
        return 3;
    }
    ggml_backend_event_record(completion, backend.get());
    ggml_backend_event_synchronize(completion);
    ggml_backend_event_free(completion);

    std::cout << "POLARIS_PROBE=PASS\n"
              << "BACKEND_DEVICE=" << ggml_backend_dev_name(device) << '\n'
              << "VRAM_TOTAL_BYTES=" << total_bytes << '\n'
              << "VRAM_FREE_BYTES=" << free_bytes << '\n';
    if (properties.device_id) std::cout << "PCI_BUS_ID=" << properties.device_id << '\n';
    return 0;
}
