// Isolated Vulkan Q4_0 smoke test for Strata. The donor provides the Vulkan
// dispatch; Strata's own dequantizer is the independent CPU reference.
// This does not alter Strata's graph, scheduling, cache, or model execution.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
constexpr int64_t kCols = 512;
constexpr int64_t kRows = 128;
constexpr float kAbsoluteTolerance = 3.0e-3f;
constexpr float kRelativeTolerance = 1.0e-3f;

std::string uppercase(std::string s) {
    for (char & ch : s) {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
    }
    return s;
}

int run(bool q4k, bool iq4xs = false, bool q8 = false, bool moe = false) {
    const int64_t experts = moe ? 8 : 1;
    const int64_t used = moe ? 2 : 1;
    const int64_t tokens = moe ? 4 : 1;
    const int64_t weight_rows = kRows * experts;
    const int64_t output_rows = kRows * used * tokens;
    const auto strata_type = q8
        ? strata::quant::Type::Q8_0 : iq4xs
        ? strata::quant::Type::IQ4_XS : q4k
        ? strata::quant::Type::Q4_K
        : strata::quant::Type::Q4_0;
    const auto donor_type = q8
        ? GGML_TYPE_Q8_0 : iq4xs
        ? GGML_TYPE_IQ4_XS : q4k
        ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0;
    const char* format = q8 ? "Q8_0" : iq4xs ? "IQ4_XS" : q4k ? "Q4_K" : "Q4_0";
    const size_t strata_row_bytes = strata::quant::row_bytes(int(strata_type), kCols);
    const size_t donor_row_bytes = ggml_row_size(donor_type, kCols);
    if (strata_row_bytes != donor_row_bytes || strata_row_bytes != size_t(q8 ? (kCols / 32) * 34 :
            iq4xs ? (kCols / 256) * 136 :
            q4k ? (kCols / 256) * 144 : (kCols / 32) * 18)) {
        std::cerr << "FAIL: incompatible Strata / GGML " << format << " layout\n";
        return 1;
    }

    ggml_backend_load_all();
    ggml_backend_dev_t selected = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        auto * reg = ggml_backend_dev_backend_reg(dev);
        const std::string reg_name = reg ? uppercase(ggml_backend_reg_name(reg)) : "";
        const char * description = ggml_backend_dev_description(dev);
        const std::string device_description = description ? description : "";
        if (reg_name.find("VULKAN") == std::string::npos) continue;
        if (device_description.find("RX 570") == std::string::npos) continue;
        selected = dev;
        std::cout << "GPU=" << device_description << "\nBACKEND=" << reg_name << "\n";
        break;
    }
    if (!selected) {
        std::cerr << "FAIL: AMD RX 570 Vulkan device not detected (no CPU/llvmpipe fallback)\n";
        return 1;
    }

    using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    backend_ptr backend(ggml_backend_dev_init(selected, nullptr), &ggml_backend_free);
    if (!backend) {
        std::cerr << "FAIL: could not initialize Vulkan backend\n";
        return 1;
    }

    std::vector<uint8_t> weights(strata_row_bytes * weight_rows);
    if (q8) {
        for (int64_t row = 0; row < weight_rows; ++row) {
            for (int64_t block = 0; block < kCols / 32; ++block) {
                auto* ptr = weights.data()
                    + row * strata_row_bytes + block * 34;

                // Binary16 scale: 1/128.
                ptr[0] = 0x00;
                ptr[1] = 0x20;

                // Signed eight-bit quantized weights.
                for (int j = 0; j < 32; ++j) {
                    const int value =
                        int((row*17 + block*29 + j*37) % 255) - 127;
                    ptr[2+j] = uint8_t(value);
                }
            }
        }
    } else if (iq4xs) {
        for (int64_t row = 0; row < weight_rows; ++row) {
            for (int64_t block = 0; block < kCols / 256; ++block) {
                auto* ptr = weights.data()
                    + row * strata_row_bytes + block * 136;

                // Binary16 scale: 1/256.
                ptr[0] = 0x00;
                ptr[1] = 0x1c;

                // Packed high and low scale bits.
                for (int j = 0; j < 6; ++j)
                    ptr[2+j] = uint8_t(
                        (row*19 + block*31 + j*43 + 17) % 256);

                // Nonlinear four-bit weight indices.
                for (int j = 0; j < 128; ++j)
                    ptr[8+j] = uint8_t(
                        (row*13 + block*23 + j*37 + 11) % 256);
            }
        }
    } else if (q4k) {
        for (int64_t row = 0; row < weight_rows; ++row) {
            for (int64_t block = 0; block < kCols / 256; ++block) {
                auto* ptr = weights.data()
                    + row * strata_row_bytes + block * 144;

                // Binary16: d=1/64, dmin=1/128.
                ptr[0] = 0x00;
                ptr[1] = 0x24;
                ptr[2] = 0x00;
                ptr[3] = 0x20;

                for (int j = 0; j < 12; ++j)
                    ptr[4+j] = uint8_t(
                        (row*17 + block*29 + j*37 + 13) % 256);

                for (int j = 0; j < 128; ++j)
                    ptr[16+j] = uint8_t(
                        (row*11 + block*19 + j*23 + 7) % 256);
            }
        }
    } else for (int64_t row = 0; row < weight_rows; ++row) {
        for (int64_t block = 0; block < kCols / 32; ++block) {
            uint8_t * ptr = weights.data() + row * strata_row_bytes + block * 18;
            ptr[0] = 0x00; // IEEE-754 binary16, little-endian: 1.0
            ptr[1] = 0x3c;
            for (int j = 0; j < 16; ++j) {
                const unsigned lo = unsigned((row * 7 + block * 3 + j * 5 + 2) % 16);
                const unsigned hi = unsigned((row * 11 + block * 9 + j * 3 + 6) % 16);
                ptr[2 + j] = uint8_t(lo | (hi << 4));
            }
        }
    }

    std::vector<float> input(kCols * tokens);
    for (int64_t j = 0; j < kCols * tokens; ++j)
        input[j] = float((j * 17 + 3) % 37 - 18) / 32.0f;

    std::vector<int32_t> ids(used * tokens);
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t u = 0; u < used; ++u)
            ids[t * used + u] =
                int32_t((t * 3 + u * 5 + 1) % experts);
    }

    std::vector<float> expected(output_rows);
    std::vector<float> dequant(kCols);

    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t u = 0; u < used; ++u) {
            const int64_t expert = ids[t * used + u];

            for (int64_t row = 0; row < kRows; ++row) {
                const int64_t wr = expert * kRows + row;

                if (!strata::quant::dequant_row(
                        strata_type,
                        weights.data() + wr * strata_row_bytes,
                        dequant.data(), kCols)) {
                    std::cerr << "FAIL: Strata dequantization\n";
                    return 1;
                }

                double sum = 0.0;
                for (int64_t col = 0; col < kCols; ++col)
                    sum += double(dequant[col])
                         * double(input[t * kCols + col]);

                expected[(t * used + u) * kRows + row] =
                    float(sum);
            }
        }
    }

    ggml_init_params params = {};
    params.mem_size = 512 * 1024;
    params.no_alloc = true;
    using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    context_ptr ctx(ggml_init(params), &ggml_free);
    if (!ctx) {
        std::cerr << "FAIL: GGML metadata allocation\n";
        return 1;
    }

    ggml_tensor * w = moe
        ? ggml_new_tensor_3d(ctx.get(), donor_type,
                             kCols, kRows, experts)
        : ggml_new_tensor_2d(ctx.get(), donor_type,
                             kCols, kRows);

    ggml_tensor * x = moe
        ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32,
                             kCols, 1, tokens)
        : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, kCols);

    ggml_tensor * id_tensor = moe
        ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32,
                             used, tokens)
        : nullptr;

    ggml_tensor * out = moe
        ? ggml_mul_mat_id_ext(ctx.get(), w, x,
                              id_tensor, nullptr, nullptr)
        : ggml_mul_mat(ctx.get(), w, x);

    if (moe) {
        ggml_set_input(id_tensor);
        if (out->ne[0] != kRows ||
            out->ne[1] != used ||
            out->ne[2] != tokens) {
            std::cerr << "FAIL: MoE output shape\n";
            return 1;
        }
    }
    if (!w || !x || !out || ggml_nbytes(w) != weights.size() || ggml_nbytes(out) != output_rows * sizeof(float)) {
        std::cerr << "FAIL: unexpected tensor shape or byte size\n";
        return 1;
    }
    ggml_set_input(w);
    ggml_set_input(x);
    ggml_set_output(out);
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    if (!graph) {
        std::cerr << "FAIL: graph allocation\n";
        return 1;
    }
    ggml_build_forward_expand(graph, out);
    if (!ggml_backend_dev_supports_op(selected, out)) {
        std::cerr << "FAIL: selected Vulkan backend does not support " << format << " MUL_MAT\n";
        return 1;
    }

    using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), &ggml_backend_buffer_free);
    if (!buffer) {
        std::cerr << "FAIL: Vulkan tensor-buffer allocation\n";
        return 1;
    }
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    if (moe)
        ggml_backend_tensor_set(id_tensor, ids.data(),
                                0, ids.size() * sizeof(int32_t));

    if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
        std::cerr << "FAIL: Vulkan graph execution\n";
        return 1;
    }
    ggml_backend_synchronize(backend.get());
    std::vector<float> actual(output_rows, 0.0f);
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));

    float max_abs = 0.0f;
    for (int64_t row = 0; row < output_rows; ++row) {
        const float delta = std::abs(actual[row] - expected[row]);
        if (!std::isfinite(actual[row]) || delta > kAbsoluteTolerance + kRelativeTolerance * std::abs(expected[row])) {
            std::cerr << "FAIL: row=" << row << " GPU=" << actual[row]
                      << " Strata_CPU=" << expected[row] << " abs_error=" << delta << "\n";
            return 1;
        }
        max_abs = std::max(max_abs, delta);
    }
    if (moe)
        std::cout << "OP=MUL_MAT_ID\n"
                  << "EXPERTS=" << experts << "\n"
                  << "ACTIVE_EXPERTS=" << used << "\n"
                  << "TOKENS=" << tokens << "\n"
                  << "CHECKED_OUTPUTS=" << output_rows << "\n";

    std::cout << "SHAPE=" << kRows << "x" << kCols << " " << format << " x F32\n"
              << "STRATA_CPU_REFERENCE=dequant_row\n"
              << "MAX_ABS_ERROR=" << max_abs << "\n"
              << "RESULT=PASS\n";
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc == 1) return run(false);
    if (argc == 2 && std::string(argv[1]) == "q4_k")
        return run(true);
    if (argc == 2 && std::string(argv[1]) == "iq4_xs")
        return run(false, true);
    if (argc == 2 && std::string(argv[1]) == "q8_0")
        return run(false, false, true);
    if (argc == 2) {
        const std::string mode(argv[1]);
        if (mode == "moe_q4_0")
            return run(false, false, false, true);
        if (mode == "moe_q4_k")
            return run(true, false, false, true);
        if (mode == "moe_iq4_xs")
            return run(false, true, false, true);
        if (mode == "moe_q8_0")
            return run(false, false, true, true);
    }
    return 2;
}
