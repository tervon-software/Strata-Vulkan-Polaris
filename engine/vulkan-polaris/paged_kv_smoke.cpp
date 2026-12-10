#include "runtime.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <stdexcept>
#include <string_view>
#include <memory>

using namespace strata::vulkan;

static void fwht256(float* values) {
    for (int step = 1; step < 256; step *= 2) {
        for (int base = 0; base < 256; base += 2 * step) {
            for (int i = 0; i < step; ++i) {
                const float left = values[base + i];
                const float right = values[base + i + step];
                values[base + i] = left + right;
                values[base + i + step] = left - right;
            }
        }
    }
    for (int i = 0; i < 256; ++i) values[i] *= 1.0f / 16.0f;
}

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    try {
        bool int8 = false;
        bool hybrid = false;
        bool prompt = false;
        bool gated = false;
        bool projected = false;
        const char* model_path = nullptr;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--int8" && !int8 && !hybrid) int8 = true;
            else if (arg == "--k8v4" && !int8 && !hybrid) hybrid = true;
            else if (arg == "--prompt" && !prompt) prompt = true;
            else if (arg == "--gate" && !gated) gated = true;
            else if (arg == "--project" && !projected) projected = true;
            else if (arg == "--model-gguf" && !model_path && i + 1 < argc) model_path = argv[++i];
            else throw std::runtime_error("Usage: paged_kv_smoke [--int8|--k8v4] [--prompt [--gate [--project [--model-gguf FILE]]]]");
        }
        const bool quantized_k = int8 || hybrid;
        require(!gated || prompt, "--gate requires --prompt");
        require(!projected || gated, "--project requires --gate");
        require(!model_path || projected, "--model-gguf requires --project");
        const int slices = prompt ? 8 : 1;
        constexpr int D = 256;
        constexpr int H = 24;
        constexpr int HK = 2;
        constexpr int P = 4;
        constexpr int CELLS = 8192;
        constexpr int PAGES = CELLS / P;
        constexpr int ROWS = CELLS * HK;
        constexpr int WIDTH = 2051;
        constexpr const char* model_tensor = "blk.3.attn_output.weight";
        int output_channels = 96;
        size_t model_offset = 0;
        size_t model_bytes = 0;
        if (model_path) {
            const gguf_init_params gguf_params{true, nullptr};
            std::unique_ptr<gguf_context, decltype(&gguf_free)>
                metadata(gguf_init_from_file(model_path, gguf_params), gguf_free);
            require(bool(metadata), "Failed to read model GGUF metadata");
            const int64_t index = gguf_find_tensor(metadata.get(), model_tensor);
            require(index >= 0, "GGUF does not contain blk.3.attn_output.weight");
            const int64_t* shape = gguf_get_tensor_ne(metadata.get(), index);
            require(gguf_get_tensor_type(metadata.get(), index) == GGML_TYPE_Q4_K &&
                    shape[0] == H * D && shape[1] == 2560 && shape[2] == 1 && shape[3] == 1,
                    "Expected the Qwen Q4_K output matrix with shape 6144x2560");
            output_channels = int(shape[1]);
            model_offset = gguf_get_data_offset(metadata.get()) + gguf_get_tensor_offset(metadata.get(), index);
            model_bytes = gguf_get_tensor_size(metadata.get(), index);
        }

        auto dev = find_polaris();
        require(dev != nullptr, "Polaris not found");

        auto backend = open(dev);
        require(bool(backend), "Backend initialization failed");

        ggml_init_params params{};
        params.mem_size = 16 * 1024 * 1024;
        params.no_alloc = true;

        std::unique_ptr<ggml_context, decltype(&ggml_free)>
            context(ggml_init(params), ggml_free);

        require(bool(context), "Context allocation failed");
        auto* ctx = context.get();

        const ggml_type k_type = quantized_k ? GGML_TYPE_I8 : GGML_TYPE_F16;
        const ggml_type v_type = hybrid ? GGML_TYPE_Q4_0 : k_type;
        auto* k0 = ggml_new_tensor_2d(
            ctx, k_type, D, ROWS);
        auto* v0 = ggml_new_tensor_2d(
            ctx, v_type, D, ROWS);

        const size_t kb = ggml_row_size(k_type, D);
        const size_t vb = ggml_row_size(v_type, D);

        auto* k = ggml_view_3d(
            ctx, k0, D, ROWS-P, HK, kb, P*kb, 0);
        auto* v = ggml_view_3d(
            ctx, v0, D, ROWS-P, HK, vb, P*vb, 0);

        auto* q = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32, D, 1, H, slices);
        auto* ids = ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, WIDTH, slices);
        auto* mask = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F16, WIDTH, 1, 1, 1);

        auto* page_table = ggml_new_tensor_1d(
            ctx, GGML_TYPE_I32, PAGES);

        auto* qsa_step = ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, 4, slices);

        auto* k_scale = quantized_k ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D / 64, ROWS) : nullptr;
        auto* v_scale = int8 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D / 64, ROWS) : nullptr;

        auto* out = paged_attention(
            ctx, {q, k, v, mask, ids, page_table, qsa_step, k_scale, v_scale},
            1.0f / std::sqrt(float(D)));

        auto* attention_node = out;
        ggml_tensor* projection = nullptr;
        if (gated) {
            projection = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2 * D, H, 1, slices);
            out = ggml_cast(ctx, qsa_output_gate(ctx, out, projection), GGML_TYPE_F16);
        }

        ggml_tensor* weights = nullptr;
        if (projected) {
            weights = ggml_new_tensor_2d(
                ctx, model_path ? GGML_TYPE_Q4_K : GGML_TYPE_F16, H * D, output_channels);
            if (model_path) out = ggml_cast(ctx, out, GGML_TYPE_F32);
            out = qsa_output_projection(ctx, out, weights);
        }

        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);

        Buffer buffer(
            ggml_backend_alloc_ctx_tensors(
                ctx, backend.get()),
            ggml_backend_buffer_free);

        require(bool(buffer), "GPU allocation failed");

        require(
            ggml_backend_supports_op(backend.get(), attention_node),
            "GPU paged Attention unsupported");

        std::mt19937 rng(0x53545241);
        std::uniform_real_distribution<float>
            random(-0.5f, 0.5f);

        std::vector<ggml_fp16_t> keys(ROWS*D);
        std::vector<ggml_fp16_t> vals(ROWS*D);

        for (int page=0; page<PAGES; ++page) {
            for (int h=0; h<HK; ++h) {
                for (int cell=0; cell<P; ++cell) {
                    const int row =
                        (page*HK+h)*P+cell;

                    for (int d=0; d<D; ++d) {
                        const size_t i = size_t(row)*D+d;

                        keys[i] = ggml_fp32_to_fp16(
                            random(rng) + 0.1f*h);

                        vals[i] = ggml_fp32_to_fp16(
                            random(rng)
                            + 0.5f*h
                            + 0.03f*cell
                            + 0.001f*(page%127));
                    }
                }
            }
        }

        std::vector<int8_t> key_codes, value_codes;
        std::vector<ggml_fp16_t> key_scales, value_scales;
        auto quantize = [](const auto& source, auto& codes, auto& scales) {
            codes.resize(source.size());
            scales.resize(source.size() / 64);
            for (size_t group = 0; group < scales.size(); ++group) {
                float peak = 0;
                for (size_t d = 0; d < 64; ++d) {
                    peak = std::max(peak, std::abs(ggml_fp16_to_fp32(source[group * 64 + d])));
                }
                scales[group] = ggml_fp32_to_fp16(peak / 127.0f);
                const float scale = ggml_fp16_to_fp32(scales[group]);
                for (size_t d = 0; d < 64; ++d) {
                    const size_t i = group * 64 + d;
                    const float code = scale == 0 ? 0 : std::nearbyint(ggml_fp16_to_fp32(source[i]) / scale);
                    codes[i] = static_cast<int8_t>(std::clamp(code, -127.0f, 127.0f));
                }
            }
        };
        auto upload = [](ggml_tensor* tensor, const auto& data) {
            ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
        };
        if (quantized_k) {
            quantize(keys, key_codes, key_scales);
            upload(k0, key_codes);
            upload(k_scale, key_scales);
        } else {
            upload(k0, keys);
        }
        std::vector<uint8_t> v_q4;
        std::vector<float> v_restored;
        if (hybrid) {
            const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
            v_q4.resize(size_t(ROWS) * vb);
            v_restored.resize(size_t(ROWS) * D);
            for (int row = 0; row < ROWS; ++row) {
                float* values = v_restored.data() + size_t(row) * D;
                auto* blocks = v_q4.data() + size_t(row) * vb;
                for (int d = 0; d < D; ++d) values[d] = ggml_fp16_to_fp32(vals[size_t(row) * D + d]);
                fwht256(values);
                traits->from_float_ref(values, blocks, D);
                traits->to_float(blocks, values, D);
                // The inverse is linear, so apply it to each V row for the CPU oracle.
                fwht256(values);
            }
            upload(v0, v_q4);
        } else if (int8) {
            quantize(vals, value_codes, value_scales);
            upload(v0, value_codes);
            upload(v_scale, value_scales);
        } else {
            upload(v0, vals);
        }
        auto load_key = [&](size_t i) {
            return quantized_k ? float(key_codes[i]) * ggml_fp16_to_fp32(key_scales[i / 64]) :
                          ggml_fp16_to_fp32(keys[i]);
        };
        auto load_value = [&](size_t i) {
            if (hybrid) return v_restored[i];
            return int8 ? float(value_codes[i]) * ggml_fp16_to_fp32(value_scales[i / 64]) :
                          ggml_fp16_to_fp32(vals[i]);
        };

        AsyncGraph attention(backend.get());
        if (prompt) {
            const int widths[] = {1, 4, 63, 64, 65, 257, 2049, WIDTH};
            std::vector<int32_t> pages(PAGES);
            std::iota(pages.begin(), pages.end(), 0);
            std::shuffle(pages.begin(), pages.end(), rng);
            std::vector<int32_t> ids_by_slice(size_t(slices) * WIDTH, INT32_MAX);
            std::vector<int32_t> steps(size_t(slices) * 4);
            std::vector<ggml_fp16_t> masks(WIDTH, ggml_fp32_to_fp16(0.0f));
            std::vector<float> query(size_t(slices) * H * D);
            std::vector<float> result(query.size());
            std::vector<float> reference(query.size());
            std::vector<int32_t> cells(CELLS);
            std::vector<int> rows(WIDTH);
            std::vector<double> scores(WIDTH);
            for (float& x : query) x = random(rng);
            std::vector<float> q_full;
            std::vector<ggml_fp16_t> half_result;
            if (gated) {
                q_full.resize(2 * query.size());
                if (!projected) half_result.resize(query.size());
                for (size_t i = 0; i < query.size(); ++i) {
                    const size_t base = (i / D) * (2 * D) + i % D;
                    q_full[base] = query[i];
                    q_full[base + D] = random(rng) * 24.0f;
                }
                upload(projection, q_full);
            }


            for (int token = 0; token < slices; ++token) {
                const int width = widths[token];
                const int n_kv = width == WIDTH ? CELLS : width;
                const size_t id_base = size_t(token) * WIDTH;
                const size_t step_base = size_t(token) * 4;
                steps[step_base] = n_kv - 1;
                steps[step_base + 1] = n_kv;
                steps[step_base + 2] = n_kv / 4;
                steps[step_base + 3] = width;

                std::iota(cells.begin(), cells.begin() + n_kv, 0);
                std::shuffle(cells.begin(), cells.begin() + n_kv, rng);
                std::copy_n(cells.begin(), width, ids_by_slice.begin() + id_base);
                for (int h = 0; h < H; ++h) {
                    const size_t q_base = (size_t(token) * H + h) * D;
                    const int kh = h / (H / HK);
                    double peak = -INFINITY;
                    for (int i = 0; i < width; ++i) {
                        const int cell = cells[i];
                        rows[i] = (pages[cell / P] * HK + kh) * P + cell % P;
                        double dot = 0;
                        for (int d = 0; d < D; ++d) {
                            dot += double(query[q_base + d]) * load_key(size_t(rows[i]) * D + d);
                        }
                        scores[i] = dot / std::sqrt(double(D));
                        peak = std::max(peak, scores[i]);
                    }
                    double total = 0;
                    for (int i = 0; i < width; ++i) {
                        scores[i] = std::exp(scores[i] - peak);
                        total += scores[i];
                    }
                    for (int d = 0; d < D; ++d) {
                        double sum = 0;
                        for (int i = 0; i < width; ++i) {
                            sum += scores[i] * load_value(size_t(rows[i]) * D + d);
                        }
                        const float value = float(sum / total);
                        if (gated) {
                            const float gate = q_full[(q_base / D) * (2 * D) + D + d];
                            reference[q_base + d] =
                                ggml_fp16_to_fp32(ggml_fp32_to_fp16(value / (1.0f + std::exp(-gate))));
                        } else {
                            reference[q_base + d] = value;
                        }
                    }
                }
            }

            if (projected) {
                std::vector<ggml_fp16_t> matrix;
                std::vector<uint8_t> quantized;
                if (model_path) {
                    require(model_bytes == ggml_nbytes(weights), "GGUF matrix byte count mismatch");
                    quantized.resize(model_bytes);
                    std::ifstream file(model_path, std::ios::binary);
                    file.seekg(std::streamoff(model_offset));
                    require(bool(file.read(reinterpret_cast<char*>(quantized.data()), std::streamsize(model_bytes))),
                            "Failed to read Q4_K weight payload");
                    upload(weights, quantized);
                } else {
                    matrix.resize(size_t(output_channels) * H * D);
                    for (auto& value : matrix) value = ggml_fp32_to_fp16(random(rng) / 32.0f);
                    upload(weights, matrix);
                }
                std::vector<float> projected_reference(size_t(slices) * output_channels);
                std::vector<float> row_weights(H * D);
                const auto* traits = ggml_get_type_traits(weights->type);
                for (int row = 0; row < output_channels; ++row) {
                    if (model_path) {
                        traits->to_float(quantized.data() + size_t(row) * weights->nb[1],
                                         row_weights.data(), H * D);
                    } else {
                        std::transform(matrix.begin() + size_t(row) * H * D,
                                       matrix.begin() + size_t(row + 1) * H * D,
                                       row_weights.begin(), ggml_fp16_to_fp32);
                    }
                    for (int token = 0; token < slices; ++token) {
                        double sum = 0;
                        for (int col = 0; col < H * D; ++col) {
                            sum += double(reference[size_t(token) * H * D + col]) * row_weights[col];
                        }
                        projected_reference[size_t(token) * output_channels + row] = float(sum);
                    }
                }
                reference = std::move(projected_reference);
                result.resize(reference.size());
            }
            const size_t channels = projected ? output_channels : H * D;

            upload(page_table, pages);
            upload(ids, ids_by_slice);
            upload(mask, masks);
            upload(q, query);

            constexpr int invalid = 3;
            const size_t invalid_position = size_t(invalid) * 4;
            const int32_t saved_position = steps[invalid_position];
            float max_error = 0;
            for (int pass = 0; pass < 3; ++pass) {
                steps[invalid_position] = pass == 1 ? -1 : saved_position;
                upload(qsa_step, steps);
                require(attention.submit(graph) == GGML_STATUS_SUCCESS,
                        "Asynchronous prompt submission failed");
                require(attention.submit(graph) == GGML_STATUS_FAILED,
                        "An outstanding prompt submission was overwritten");
                attention.wait();
                if (gated && !projected) {
                    ggml_backend_tensor_get(out, half_result.data(), 0, ggml_nbytes(out));
                    std::transform(half_result.begin(), half_result.end(), result.begin(),
                                   ggml_fp16_to_fp32);
                } else {
                    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
                }
                for (size_t i = 0; i < result.size(); ++i) {
                    const size_t token = i / channels;
                    const bool invalid_slice = pass == 1 && token == invalid;
                    const float expected = invalid_slice ? 0 : reference[i];
                    const float error = std::abs(result[i] - expected);
                    const float tolerance = projected ? 5e-4f : gated ? std::max(3e-5f, std::abs(expected) / 1024.0f) : 3e-5f;
                    if (!std::isfinite(result[i]) || (invalid_slice ? error != 0 : error > tolerance)) {
                        std::cerr << "pass=" << pass << " token=" << token
                                  << " element=" << i % channels
                                  << " expected=" << expected << " actual=" << result[i] << '\n';
                        throw std::runtime_error("Prompt oracle mismatch");
                    }
                    max_error = std::max(max_error, error);
                }
            }
            std::cout << "PROMPT_SLICES=" << slices << '\n'
                      << "VERIFIED_VALUES=" << 3 * result.size() << '\n'
                      << "MAX_ABS_ERROR=" << max_error << '\n'
                      << "PROMPT_CPU_ORACLE=PASS\n"
                      << "INVALID_STEP_SLICE_ISOLATION=PASS\n"
                      << "PROMPT_RECOVERY=PASS\n"
                      << "PROMPT_ASYNC_COMPLETION=PASS\n";
            if (gated) std::cout << "PROMPT_GPU_OUTPUT_GATE=PASS\n";
            if (projected) std::cout << "PROMPT_GPU_OUTPUT_PROJECTION=PASS\n";
            if (model_path) {
                std::cout << "MODEL_TENSOR=" << model_tensor << '\n'
                          << "MODEL_WEIGHT_TYPE=Q4_K\n"
                          << "MODEL_WEIGHT_BYTES=" << model_bytes << '\n'
                          << "REAL_MODEL_PROJECTION=PASS\n";
            }
            return 0;
        }

        std::vector<int32_t> pages(PAGES);
        std::vector<int32_t> logical(CELLS);
        std::vector<int32_t> selected(WIDTH);
        std::vector<ggml_fp16_t> masks(WIDTH);
        std::vector<float> query(H*D);
        std::vector<float> result(H*D);
        std::vector<double> scores(WIDTH);
        std::vector<double> reference(D);

        std::iota(pages.begin(), pages.end(), 0);
        std::iota(logical.begin(), logical.end(), 0);

        double max_error = 0;
        uint64_t checked = 0;
        int cases = 0;

        for (int step=0; step<8; ++step) {
            std::shuffle(pages.begin(), pages.end(), rng);

            ggml_backend_tensor_set(
                page_table, pages.data(), 0,
                pages.size()*sizeof(int32_t));

            for (int width : {
                    1, 4, 63, 64, 65,
                    255, 256, 257,
                    2047, 2048, 2049, 2050, 2051}) {

                const int n_kv =
                    width < WIDTH ? width : CELLS;

                std::iota(logical.begin(), logical.end(), 0);

                std::shuffle(
                    logical.begin(), logical.begin()+n_kv, rng);

                const int32_t step_data[4] = {
                    n_kv-1, n_kv, n_kv/4, width
                };

                ggml_backend_tensor_set(
                    qsa_step, step_data, 0,
                    sizeof(step_data));
                std::sort(
                    logical.begin(), logical.begin()+width);

                for (auto& x : query) x = random(rng);

                std::fill(
                    selected.begin(), selected.end(), INT32_MAX);

                std::fill(
                    masks.begin(), masks.end(),
                    ggml_fp32_to_fp16(0));

                for (int i=0; i<width; ++i) {
                    const int t = logical[i];

                    selected[i] = t;

                    masks[i] = ggml_fp32_to_fp16(0);
                }

                ggml_backend_tensor_set(
                    q, query.data(), 0, query.size()*4);

                ggml_backend_tensor_set(
                    ids, selected.data(), 0,
                    selected.size()*4);

                ggml_backend_tensor_set(
                    mask, masks.data(), 0,
                    masks.size()*2);

                require(
                    attention.submit(graph)
                        == GGML_STATUS_SUCCESS,
                    "GPU graph failed");

                attention.wait();

                ggml_backend_tensor_get(
                    out, result.data(), 0,
                    result.size()*4);

                // Independent Strata physical-address oracle.
                for (int h=0; h<H; ++h) {
                    const int kh = h/(H/HK);
                    double maximum = -INFINITY;

                    for (int i=0; i<width; ++i) {
                        const int t = logical[i];

                        const int row =
                            (pages[t/P]*HK+kh)*P+t%P;

                        double dot = 0;

                        for (int d=0; d<D; ++d) {
                            dot += double(query[h*D+d])
                                * load_key(size_t(row)*D+d);
                        }

                        scores[i] = dot/std::sqrt(double(D));
                        maximum = std::max(maximum, scores[i]);
                    }

                    double denominator = 0;
                    std::fill(
                        reference.begin(), reference.end(), 0);

                    for (int i=0; i<width; ++i) {
                        const int t = logical[i];

                        const int row =
                            (pages[t/P]*HK+kh)*P+t%P;

                        const double weight =
                            std::exp(scores[i]-maximum);

                        denominator += weight;

                        for (int d=0; d<D; ++d) {
                            reference[d] += weight
                                * load_value(size_t(row)*D+d);
                        }
                    }

                    for (int d=0; d<D; ++d) {
                        const double expected =
                            reference[d]/denominator;

                        const double actual = result[h*D+d];
                        const double error =
                            std::abs(actual-expected);

                        require(std::isfinite(actual),
                                "Non-finite GPU output");

                        if (error >
                            3e-4 + 3e-4*std::abs(expected)) {
                            std::cerr
                                << "step=" << step
                                << " width=" << width
                                << " head=" << h
                                << " channel=" << d
                                << " expected=" << expected
                                << " actual=" << actual
                                << " error=" << error << '\n';

                            throw std::runtime_error(
                                "Independent oracle mismatch");
                        }

                        max_error = std::max(max_error,error);
                        ++checked;
                    }
                }

                ++cases;
            }
        }


        // Negative tests reuse the existing GPU graph and KV pool.
        int negative_cases = 0;

        auto negative_case = [&](
            const char* name,
            int32_t id0,
            int32_t id1,
            int32_t page0,
            int32_t page1,
            int32_t pos,
            int32_t n_kv,
            int32_t n_bid,
            int32_t width,
            int expected_cell)
        {
            std::iota(pages.begin(), pages.end(), 0);
            pages[0] = page0;
            pages[1] = page1;

            std::fill(selected.begin(), selected.end(), INT32_MAX);
            selected[0] = id0;
            selected[1] = id1;

            std::fill(masks.begin(), masks.end(),
                      ggml_fp32_to_fp16(0));

            const int32_t step_data[4] = {
                pos, n_kv, n_bid, width
            };

            ggml_backend_tensor_set(
                page_table, pages.data(), 0, pages.size()*4);
            ggml_backend_tensor_set(
                qsa_step, step_data, 0, sizeof(step_data));
            ggml_backend_tensor_set(
                ids, selected.data(), 0, selected.size()*4);
            ggml_backend_tensor_set(
                mask, masks.data(), 0, masks.size()*2);

            require(
                attention.submit(graph)
                    == GGML_STATUS_SUCCESS,
                "Negative test graph failed");

            attention.wait();

            ggml_backend_tensor_get(
                out, result.data(), 0, result.size()*4);

            for (int h=0; h<H; ++h) {
                for (int d=0; d<D; ++d) {
                    double expected = 0;

                    if (expected_cell >= 0) {
                        const int kh = h/(H/HK);
                        const int row =
                            (pages[expected_cell/P]*HK+kh)*P
                            + expected_cell%P;

                        expected = load_value(size_t(row)*D+d);
                    }

                    const double actual = result[h*D+d];

                    if (!std::isfinite(actual) ||
                        std::abs(actual-expected) >
                            3e-4 + 3e-4*std::abs(expected)) {
                        std::cerr
                            << "NEGATIVE_CASE=" << name
                            << " head=" << h
                            << " channel=" << d
                            << " expected=" << expected
                            << " actual=" << actual << '\n';

                        throw std::runtime_error(
                            "Negative oracle mismatch");
                    }
                }
            }

            ++negative_cases;
            std::cout << "NEGATIVE_CASE=" << name
                      << " PASS\n";
        };

        negative_case("negative_id",
                      -1, 0, 0, 1, 1, 2, 0, 2, 0);

        negative_case("id_equal_n_kv",
                      2, 0, 0, 1, 1, 2, 0, 2, 0);

        negative_case("id_int32_max",
                      INT32_MAX, 0, 0, 1, 1, 2, 0, 2, 0);

        negative_case("negative_page",
                      0, 4, -1, 1, 4, 5, 1, 5, 4);

        negative_case("page_equal_capacity",
                      0, 4, PAGES, 1, 4, 5, 1, 5, 4);

        negative_case("page_int32_max",
                      0, 4, INT32_MAX, 1, 4, 5, 1, 5, 4);

        negative_case("all_ids_invalid",
                      -1, INT32_MAX, 0, 1, 1, 2, 0, 2, -1);

        negative_case("negative_position",
                      0, 1, 0, 1, -1, 2, 0, 2, -1);

        negative_case("position_mismatch",
                      0, 1, 0, 1, 0, 2, 0, 2, -1);

        negative_case("zero_context",
                      0, 1, 0, 1, 0, 0, 0, 0, -1);

        negative_case("invalid_n_bid",
                      0, 1, 0, 1, 1, 2, 1, 2, -1);

        negative_case("zero_width",
                      0, 1, 0, 1, 1, 2, 0, 0, -1);

        negative_case("width_over_capacity",
                      0, 1, 0, 1,
                      CELLS-1, CELLS, CELLS/4,
                      WIDTH+1, -1);

        negative_case("recovery_after_invalid_step",
                      0, INT32_MAX, 0, 1, 0, 1, 0, 1, 0);

        require(negative_cases == 14,
                "Unexpected negative case count");

        std::cout
            << "NEGATIVE_CASES=" << negative_cases << '\n'
            << "NEGATIVE_VERIFIED_VALUES="
            << uint64_t(negative_cases)*H*D << '\n'
            << "NEGATIVE_PAGED_KV_ORACLE=PASS\n";

        auto check_readback = [](ggml_tensor* tensor, const auto& data) {
            auto readback = data;
            ggml_backend_tensor_get(tensor, readback.data(), 0, ggml_nbytes(tensor));
            require(readback == data, "KV storage modified");
        };
        if (quantized_k) {
            check_readback(k0, key_codes);
            check_readback(k_scale, key_scales);
        } else {
            check_readback(k0, keys);
        }
        if (hybrid) {
            check_readback(v0, v_q4);
        } else if (int8) {
            check_readback(v0, value_codes);
            check_readback(v_scale, value_scales);
        } else {
            check_readback(v0, vals);
        }

        require(cases == 104, "Unexpected case count");
        require(checked == 638976, "Unexpected value count");

        std::cout
            << "PAGED_KV_FORMAT=" << (hybrid ? "K8V4" : int8 ? "INT8_BLOCK_64" : "FP16") << '\n'
            << "PAGED_KV_CASES=" << cases << '\n'
            << "VERIFIED_VALUES=" << checked << '\n'
            << "MAX_ABS_ERROR=" << max_error << '\n'
            << "EXPLICIT_KV_UPLOADS=" << (hybrid ? 3 : int8 ? 4 : 2) << '\n'
            << "KV_POOL_READBACK=BYTE_EXACT\n"
            << "DYNAMIC_PAGE_TABLE=PASS\n"
            << "GPU_LOGICAL_IDS=PASS\n"
            << "GPU_QSA_STEP=PASS\n"
            << "ZERO_EXTERNAL_MASK=PASS\n"
            << "INDEPENDENT_PAGED_KV_ORACLE=PASS\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
