#include "runtime.hpp"

#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::vulkan;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Usage: strata-vulkan-qsa-qkv-smoke FIRST_GGUF_SHARD");
        constexpr int embedding = 2560;
        constexpr int head_dim = 256;
        constexpr int tokens = 8;
        constexpr std::array names{
            "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"
        };
        constexpr std::array output_widths{2 * 24 * head_dim, 2 * head_dim, 2 * head_dim};

        const gguf_init_params gguf_params{true, nullptr};
        std::unique_ptr<gguf_context, decltype(&gguf_free)>
            gguf(gguf_init_from_file(argv[1], gguf_params), gguf_free);
        require(bool(gguf), "GGUF metadata read failed");

        auto backend = open(find_polaris());
        require(bool(backend), "Polaris Vulkan backend initialization failed");

        ggml_init_params params{};
        params.mem_size = 1024 * 1024;
        params.no_alloc = true;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        require(bool(ctx), "GGML context initialization failed");

        auto* input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, embedding, tokens);
        auto* graph = ggml_new_graph(ctx.get());

        struct Projection {
            ggml_tensor* weights;
            ggml_tensor* output;
            std::vector<uint8_t> bytes;
        };
        std::array<Projection, names.size()> projections{};
        std::ifstream model(argv[1], std::ios::binary);
        require(bool(model), "Failed to open GGUF tensor payload");

        for (size_t i = 0; i < names.size(); ++i) {
            const int64_t index = gguf_find_tensor(gguf.get(), names[i]);
            if (index < 0) throw std::runtime_error(std::string("Missing GGUF tensor: ") + names[i]);
            const auto* shape = gguf_get_tensor_ne(gguf.get(), index);
            const auto type = gguf_get_tensor_type(gguf.get(), index);
            std::cout << "TENSOR=" << names[i] << " TYPE=" << ggml_type_name(type)
                      << " SHAPE=" << shape[0] << "x" << shape[1] << '\n';
            require(shape[0] == embedding && shape[1] == output_widths[i] &&
                    shape[2] == 1 && shape[3] == 1,
                    "Unexpected QSA projection geometry");
            require(ggml_get_type_traits(type)->to_float != nullptr,
                    "Weight type has no CPU dequantizer");

            auto& projection = projections[i];
            projection.weights = ggml_new_tensor_2d(ctx.get(), type, shape[0], shape[1]);
            projection.output = ggml_mul_mat(ctx.get(), projection.weights, input);
            ggml_build_forward_expand(graph, projection.output);
            const size_t bytes = gguf_get_tensor_size(gguf.get(), index);
            require(bytes == ggml_nbytes(projection.weights), "GGUF tensor byte count mismatch");
            projection.bytes.resize(bytes);
            model.seekg(std::streamoff(gguf_get_data_offset(gguf.get()) +
                                       gguf_get_tensor_offset(gguf.get(), index)));
            require(bool(model.read(reinterpret_cast<char*>(projection.bytes.data()),
                                    std::streamsize(bytes))), "GGUF tensor read failed");
        }

        Buffer buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
        require(bool(buffer), "GPU tensor allocation failed");

        std::mt19937 rng(0x51534133);
        std::uniform_real_distribution<float> distribution(-0.25f, 0.25f);
        std::vector<float> activations(embedding * tokens);
        for (auto& value : activations) value = distribution(rng);
        ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
        for (const auto& projection : projections) {
            require(ggml_backend_supports_op(backend.get(), projection.output),
                    "Vulkan does not support a QSA projection");
            ggml_backend_tensor_set(projection.weights, projection.bytes.data(), 0, projection.bytes.size());
        }

        AsyncGraph execution(backend.get());
        require(execution.submit(graph) == GGML_STATUS_SUCCESS, "QSA graph submission failed");
        execution.wait();

        std::vector<float> row_weights(embedding);
        for (size_t i = 0; i < projections.size(); ++i) {
            const auto& projection = projections[i];
            const int width = output_widths[i];
            std::vector<float> result(size_t(width) * tokens);
            ggml_backend_tensor_get(projection.output, result.data(), 0, ggml_nbytes(projection.output));
            const auto* traits = ggml_get_type_traits(projection.weights->type);
            double max_error = 0;
            for (int row = 0; row < width; ++row) {
                traits->to_float(projection.bytes.data() + size_t(row) * projection.weights->nb[1],
                                 row_weights.data(), embedding);
                for (int token = 0; token < tokens; ++token) {
                    double expected = 0;
                    for (int col = 0; col < embedding; ++col) {
                        expected += double(row_weights[col]) * activations[token * embedding + col];
                    }
                    const float actual = result[size_t(token) * width + row];
                    const double error = std::abs(double(actual) - expected);
                    if (!std::isfinite(actual) || error > 1e-3 + 1e-3 * std::abs(expected)) {
                        std::cerr << "FAIL tensor=" << names[i] << " token=" << token
                                  << " row=" << row << " expected=" << expected
                                  << " actual=" << actual << " error=" << error << '\n';
                        return 1;
                    }
                    max_error = std::max(max_error, error);
                }
            }
            std::cout << "PROJECTION=" << names[i] << " VERIFIED_VALUES=" << result.size()
                      << " MAX_ABS_ERROR=" << max_error << " PASS\n";
        }
        std::cout << "REAL_QSA_QKV_PROJECTIONS=PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
