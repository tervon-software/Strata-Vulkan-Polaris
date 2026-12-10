#include "runtime.hpp"

#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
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
        const bool layer = argc == 3 && std::string(argv[2]) == "--layer";
        require(argc == 2 || layer, "Usage: strata-vulkan-qsa-qkv-smoke FIRST_GGUF_SHARD [--layer]");
        constexpr int embedding = 2560;
        constexpr int head_dim = 256;
        constexpr int tokens = 8;
        constexpr int heads = 24;
        constexpr int kv_heads = 2;
        constexpr int page_size = 4;
        constexpr int rotary_dims = 64;
        constexpr float norm_epsilon = 1e-6f;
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

        std::array<Projection, 3> layer_weights{};
        std::array<ggml_tensor*, 6> layer_inputs{};
        ggml_tensor* layer_output = nullptr;
        constexpr std::array<int32_t, 2> page_table{1, 0};
        std::array<int32_t, tokens> positions{};
        std::iota(positions.begin(), positions.end(), 0);
        std::array<int32_t, tokens * tokens> indices{};
        std::array<int32_t, tokens * 4> steps{};
        std::array<int32_t, tokens * kv_heads> cache_rows{};
        const auto row_for = [&](int token, int head) {
            return (page_table[token / page_size] * kv_heads + head) * page_size + token % page_size;
        };

        // Default text rotary scaling matches Strata's default QSA path.
        float rope_base = 1e7f;
        if (layer) {
            const int64_t freq_key = gguf_find_key(gguf.get(), "qwen4exp.rope.freq_base");
            if (freq_key >= 0) {
                require(gguf_get_kv_type(gguf.get(), freq_key) == GGUF_TYPE_FLOAT32,
                        "Expected an FP32 RoPE base");
                rope_base = gguf_get_val_f32(gguf.get(), freq_key);
            }
            require(std::isfinite(rope_base) && rope_base > 1, "Invalid RoPE base");

            constexpr std::array layer_names{
                "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight", "blk.3.attn_output.weight"
            };
            for (size_t i = 0; i < layer_names.size(); ++i) {
                const auto index = gguf_find_tensor(gguf.get(), layer_names[i]);
                if (index < 0) throw std::runtime_error(std::string("Missing GGUF tensor: ") + layer_names[i]);
                const auto type = gguf_get_tensor_type(gguf.get(), index);
                const auto* shape = gguf_get_tensor_ne(gguf.get(), index);
                const bool norm = i < 2;
                require(shape[0] == (norm ? head_dim : head_dim * heads) &&
                        shape[1] == (norm ? 1 : embedding) && shape[2] == 1 && shape[3] == 1 &&
                        (norm ? type == GGML_TYPE_F32 : type == GGML_TYPE_Q4_K),
                        "Unexpected normalization or output projection weight");
                auto& w = layer_weights[i];
                w.weights = ggml_new_tensor_2d(ctx.get(), type, shape[0], shape[1]);
                w.bytes.resize(gguf_get_tensor_size(gguf.get(), index));
                require(w.bytes.size() == ggml_nbytes(w.weights), "Layer weight size mismatch");
                model.seekg(std::streamoff(gguf_get_data_offset(gguf.get()) +
                                           gguf_get_tensor_offset(gguf.get(), index)));
                require(bool(model.read(reinterpret_cast<char*>(w.bytes.data()), std::streamsize(w.bytes.size()))),
                        "Layer weight read failed");
            }

            auto* pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens);
            auto* rows = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens * kv_heads);
            auto* pages = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, page_table.size());
            auto* ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, tokens, tokens);
            auto* qsa_step = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, tokens);
            auto* mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, tokens, 1);
            auto* pool = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, head_dim, tokens * kv_heads);
            auto* value_pool = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, head_dim, tokens * kv_heads);
            layer_inputs = {pos, rows, pages, ids, qsa_step, mask};

            const auto normalize_rotate = [&](ggml_tensor* x, ggml_tensor* norm) {
                auto* normalized = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), x, norm_epsilon), norm);
                return ggml_rope_ext(ctx.get(), normalized, pos, nullptr, rotary_dims,
                                     GGML_ROPE_TYPE_NEOX, 0, rope_base, 1, 0, 1, 0, 0);
            };
            auto* packed_query = ggml_reshape_4d(
                ctx.get(), projections[0].output, 2 * head_dim, heads, 1, tokens);
            auto* query = ggml_view_3d(ctx.get(), packed_query, head_dim, heads, tokens,
                                      packed_query->nb[1], packed_query->nb[3], 0);
            auto* q_rot = normalize_rotate(ggml_cont(ctx.get(), query), layer_weights[0].weights);
            auto* key = ggml_reshape_3d(ctx.get(), projections[1].output, head_dim, kv_heads, tokens);
            auto* k_rot = normalize_rotate(key, layer_weights[1].weights);
            auto* k_rows = ggml_reshape_2d(ctx.get(), k_rot, head_dim, tokens * kv_heads);
            auto* v_rows = ggml_reshape_2d(ctx.get(), projections[2].output, head_dim, tokens * kv_heads);

            // The output pools depend on the GPU writes in this same graph.
            auto* k_written = ggml_set_rows(ctx.get(), pool, k_rows, rows);
            auto* v_written = ggml_set_rows(ctx.get(), value_pool, v_rows, rows);
            const size_t row_bytes = ggml_row_size(GGML_TYPE_F16, head_dim);
            const auto paged_view = [&](ggml_tensor* src) {
                return ggml_view_3d(ctx.get(), src, head_dim, tokens * kv_heads - page_size,
                                    kv_heads, row_bytes, page_size * row_bytes, 0);
            };
            auto* q = ggml_reshape_4d(ctx.get(), q_rot, head_dim, 1, heads, tokens);
            auto* attention = paged_attention(
                ctx.get(), {q, paged_view(k_written), paged_view(v_written), mask, ids, pages, qsa_step},
                1.0f / std::sqrt(float(head_dim)));
            auto* gated = qsa_output_gate(ctx.get(), attention, packed_query);
            auto* prefill = ggml_cast(ctx.get(), ggml_cast(ctx.get(), gated, GGML_TYPE_F16), GGML_TYPE_F32);
            layer_output = qsa_output_projection(ctx.get(), prefill, layer_weights[2].weights);
            ggml_build_forward_expand(graph, layer_output);

            for (int token = 0; token < tokens; ++token) {
                const int width = token + 1;
                steps[token * 4] = token;
                steps[token * 4 + 1] = width;
                steps[token * 4 + 2] = width / page_size;
                steps[token * 4 + 3] = width;
                for (int i = 0; i < tokens; ++i) {
                    indices[token * tokens + i] = i < width ? i : std::numeric_limits<int32_t>::max();
                }
                for (int head = 0; head < kv_heads; ++head) {
                    cache_rows[token * kv_heads + head] = row_for(token, head);
                }
            }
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

        if (layer) {
            const std::array<ggml_fp16_t, tokens> zeros{};
            const auto put = [](ggml_tensor* tensor, const auto& values) {
                ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
            };
            put(layer_inputs[0], positions);
            put(layer_inputs[1], cache_rows);
            put(layer_inputs[2], page_table);
            put(layer_inputs[3], indices);
            put(layer_inputs[4], steps);
            put(layer_inputs[5], zeros);
            for (const auto& weight : layer_weights) put(weight.weights, weight.bytes);
        }

        AsyncGraph execution(backend.get());
        require(execution.submit(graph) == GGML_STATUS_SUCCESS, "QSA graph submission failed");
        execution.wait();

        std::vector<float> row_weights(embedding);
        std::array<std::vector<float>, 3> references;
        for (size_t i = 0; i < projections.size(); ++i) {
            const auto& projection = projections[i];
            const int width = output_widths[i];
            std::vector<float> result(size_t(width) * tokens);
            ggml_backend_tensor_get(projection.output, result.data(), 0, ggml_nbytes(projection.output));
            const auto* traits = ggml_get_type_traits(projection.weights->type);
            double max_error = 0;
            if (layer) references[i].resize(result.size());
            for (int row = 0; row < width; ++row) {
                traits->to_float(projection.bytes.data() + size_t(row) * projection.weights->nb[1],
                                 row_weights.data(), embedding);
                for (int token = 0; token < tokens; ++token) {
                    double expected = 0;
                    for (int col = 0; col < embedding; ++col) {
                        expected += double(row_weights[col]) * activations[token * embedding + col];
                    }
                    if (layer) references[i][size_t(token) * width + row] = float(expected);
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
        if (layer) {
            // Independent CPU reference over the same weights and causal IDs.
            const auto& q_full = references[0];
            const auto norm_rope = [&](const float* input, const Projection& norm, int pos, float* out) {
                double sum_sq = 0;
                for (int d = 0; d < head_dim; ++d) sum_sq += double(input[d]) * input[d];
                const double scale = 1.0 / std::sqrt(sum_sq / head_dim + norm_epsilon);
                for (int d = 0; d < head_dim; ++d) {
                    float gamma;
                    std::memcpy(&gamma, norm.bytes.data() + size_t(d) * sizeof(float), sizeof(float));
                    out[d] = float(input[d] * scale * gamma);
                }
                for (int d = 0; d < rotary_dims / 2; ++d) {
                    const double angle = pos * std::pow(double(rope_base), -2.0 * d / rotary_dims);
                    const int j = d + rotary_dims / 2;
                    const float left = out[d], right = out[j];
                    out[d] = float(left * std::cos(angle) - right * std::sin(angle));
                    out[j] = float(left * std::sin(angle) + right * std::cos(angle));
                }
            };
            std::vector<float> keys(tokens * kv_heads * head_dim);
            auto values = references[2];
            std::vector<float> gated(tokens * heads * head_dim);
            const auto half_round = [](float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); };
            for (int token = 0; token < tokens; ++token) {
                for (int head = 0; head < kv_heads; ++head) {
                    const size_t offset = size_t(token * kv_heads + head) * head_dim;
                    norm_rope(references[1].data() + offset, layer_weights[1], token, keys.data() + offset);
                    for (int d = 0; d < head_dim; ++d) {
                        keys[offset + d] = half_round(keys[offset + d]);
                        values[offset + d] = half_round(values[offset + d]);
                    }
                }
                for (int head = 0; head < heads; ++head) {
                    const size_t out_base = size_t(token * heads + head) * head_dim;
                    const float* packed = q_full.data() + 2 * out_base;
                    std::array<float, head_dim> query{};
                    norm_rope(packed, layer_weights[0], token, query.data());
                    const int kh = head / (heads / kv_heads);
                    std::array<double, tokens> scores{};
                    double peak = -std::numeric_limits<double>::infinity();
                    for (int item = 0; item <= token; ++item) {
                        const size_t offset = size_t(item * kv_heads + kh) * head_dim;
                        for (int d = 0; d < head_dim; ++d) scores[item] += double(query[d]) * keys[offset + d];
                        scores[item] /= std::sqrt(double(head_dim));
                        peak = std::max(peak, scores[item]);
                    }
                    double total = 0;
                    for (int item = 0; item <= token; ++item) {
                        scores[item] = std::exp(scores[item] - peak);
                        total += scores[item];
                    }
                    for (int d = 0; d < head_dim; ++d) {
                        double sum = 0;
                        for (int item = 0; item <= token; ++item) {
                            sum += scores[item] * values[size_t(item * kv_heads + kh) * head_dim + d];
                        }
                        gated[out_base + d] = half_round(float(sum / total / (1.0 + std::exp(-double(packed[head_dim + d])))));
                    }
                }
            }
            std::vector<float> result(tokens * embedding);
            ggml_backend_tensor_get(layer_output, result.data(), 0, ggml_nbytes(layer_output));
            std::vector<float> output_row(heads * head_dim);
            const auto& w = layer_weights[2];
            const auto* traits = ggml_get_type_traits(w.weights->type);
            double max_error = 0;
            for (int row = 0; row < embedding; ++row) {
                traits->to_float(w.bytes.data() + size_t(row) * w.weights->nb[1], output_row.data(), heads * head_dim);
                for (int token = 0; token < tokens; ++token) {
                    double expected = 0;
                    for (size_t col = 0; col < output_row.size(); ++col) {
                        expected += double(output_row[col]) * gated[size_t(token) * output_row.size() + col];
                    }
                    const float actual = result[token * embedding + row];
                    const double error = std::abs(double(actual) - expected);
                    if (!std::isfinite(actual) || error > 1e-3 + 1e-3 * std::abs(expected)) {
                        std::cerr << "FAIL layer token=" << token << " row=" << row
                                  << " expected=" << expected << " actual=" << actual << " error=" << error << '\n';
                        return 1;
                    }
                    max_error = std::max(max_error, error);
                }
            }
            std::cout << "QSA_LAYER_VALUES=" << result.size() << '\n'
                      << "QSA_LAYER_MAX_ABS_ERROR=" << max_error << '\n'
                      << "QSA_LAYER_CONTROLLED_CAUSAL_IDS=PASS\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
