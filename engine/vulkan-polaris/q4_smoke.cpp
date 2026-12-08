#include "compute.hpp"
#include "runtime.hpp"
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



    if (moe) {
        const size_t block_bytes =
            q8 ? 34 : iq4xs ? 136 : q4k ? 144 : 18;

        const uint16_t base_scale =
            q8 ? 0x2000 : iq4xs ? 0x1c00 :
            q4k ? 0x2400 : 0x3c00;

        for (int64_t e = 0; e < experts; ++e) {
            const uint16_t scale =
                uint16_t(base_scale + e * 128);

            for (int64_t row = 0; row < kRows; ++row) {
                for (size_t off = 0;
                     off < strata_row_bytes;
                     off += block_bytes) {

                    auto* block = weights.data()
                        + (e * kRows + row)
                            * strata_row_bytes + off;

                    block[0] = uint8_t(scale);
                    block[1] = uint8_t(scale >> 8);
                }
            }
        }
    }

    strata::vulkan::Compute compute;

    if (!compute.initialize(
            donor_type, kCols, kRows,
            experts, used, tokens, weights)) {
        std::cerr << "FAIL: compute initialization\n";
        return 1;
    }


    const size_t slot_bytes =
        weights.size() / size_t(experts);

    if (compute.slot_count() != size_t(experts) ||
        compute.slot_bytes() != slot_bytes)
        return 1;

    std::vector<uint8_t> slot_data(slot_bytes);

    auto verify_slots = [&]() -> bool {
        for (size_t slot = 0;
             slot < compute.slot_count(); ++slot) {

            if (!compute.read_slot(slot, slot_data))
                return false;

            const auto begin =
                weights.begin() + slot * slot_bytes;

            if (!std::equal(
                    slot_data.begin(),
                    slot_data.end(),
                    begin))
                return false;
        }
        return true;
    };

    if (!verify_slots()) {
        std::cerr << "FAIL: initial slot contents\n";
        return 1;
    }

    if (compute.read_slot(
            compute.slot_count(), slot_data))
        return 1;

    if (compute.read_slot(
            0, std::span<uint8_t>()))
        return 1;

    if (moe) {
        for (size_t a = 0; a < size_t(experts); ++a) {
            for (size_t b = a + 1;
                 b < size_t(experts); ++b) {

                const auto first =
                    weights.begin() + a * slot_bytes;

                const auto second =
                    weights.begin() + b * slot_bytes;

                if (std::equal(
                        first, first + slot_bytes, second)) {
                    std::cerr << "FAIL: identical experts\n";
                    return 1;
                }
            }
        }

        std::cout << "DISTINCT_EXPERTS=PASS\n";
    }

    std::cout << "SLOT_COUNT="
              << compute.slot_count() << "\n"
              << "SLOT_BYTES="
              << compute.slot_bytes() << "\n"
              << "INITIAL_SLOT_CONTENTS=BYTE_EXACT\n"
              << "INVALID_SLOT_REJECTED=PASS\n";


    std::vector<uint8_t> replacement(slot_bytes);

    if (compute.write_slot(
            compute.slot_count(), replacement))
        return 1;

    if (compute.write_slot(
            0, std::span<const uint8_t>()))
        return 1;

    if (compute.slot_uploads() != 0 ||
        compute.slot_uploaded_bytes() != 0 ||
        !verify_slots())
        return 1;

    std::cout << "INVALID_SLOT_WRITE_REJECTED=PASS\n";

    constexpr int steps = 16;

    std::vector<float> input(kCols * tokens);
    std::vector<int32_t> ids(used * tokens);
    std::vector<float> expected(output_rows);
    std::vector<float> actual(output_rows);
    std::vector<float> dequant(kCols);

    float max_abs = 0.0f;


    for (int step = 0; step < steps; ++step) {

        if (moe && step > 0) {

            const size_t slot =
                size_t(step) % size_t(experts);

            const auto first =
                weights.begin() + slot * slot_bytes;

            std::copy(
                first,
                first + slot_bytes,
                replacement.begin());

            const size_t block_bytes =
                q8 ? 34 : iq4xs ? 136 : q4k ? 144 : 18;

            // Change the sign of each finite binary16
            // primary scale. Quantized layout is unchanged.
            for (size_t off = 0;
                 off < slot_bytes;
                 off += block_bytes)
                replacement[off + 1] ^= 0x80;

            if (std::equal(
                    replacement.begin(),
                    replacement.end(), first))
                return 1;

            if (!compute.write_slot(slot, replacement)) {
                std::cerr << "FAIL: slot replacement\n";
                return 1;
            }

            std::copy(
                replacement.begin(),
                replacement.end(), first);

            // Check every slot, including untouched slots.
            if (!verify_slots()) {
                std::cerr << "FAIL: slot isolation\n";
                return 1;
            }
        }


        for (int64_t j = 0; j < kCols * tokens; ++j)
            input[j] = float(
                (j * 17 + 3 + step * 11) % 37 - 18)
                / 32.0f;

        for (int64_t t = 0; t < tokens; ++t)
            for (int64_t u = 0; u < used; ++u)
                ids[t * used + u] =
                    int32_t(
                        (t * 3 + u * 5 + 1 + step)
                        % experts);


        // Every replacement must be consumed immediately
        // by at least one routed computation.
        if (moe && step > 0) {
            ids[0] = int32_t(step % experts);
            if (ids[1] == ids[0])
                ids[1] = int32_t((ids[0] + 1) % experts);
        }

        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t u = 0; u < used; ++u) {
                const int64_t expert =
                    ids[t * used + u];

                for (int64_t row = 0; row < kRows; ++row) {
                    const int64_t wr =
                        expert * kRows + row;

                    if (!strata::quant::dequant_row(
                            strata_type,
                            weights.data()
                                + wr * strata_row_bytes,
                            dequant.data(), kCols))
                        return 1;

                    double sum = 0.0;

                    for (int64_t col = 0; col < kCols; ++col)
                        sum += double(dequant[col])
                             * double(input[t * kCols + col]);

                    expected[(t * used + u) * kRows + row]
                        = float(sum);
                }
            }
        }

        const std::span<const int32_t> selected_ids =
            moe ? std::span<const int32_t>(ids)
                : std::span<const int32_t>();

        if (!compute.execute(input, selected_ids, actual)) {
            std::cerr << "FAIL: execution step "
                      << step << "\n";
            return 1;
        }

        for (int64_t row = 0; row < output_rows; ++row) {
            const float delta =
                std::abs(actual[row] - expected[row]);

            if (!std::isfinite(actual[row]) ||
                delta > kAbsoluteTolerance +
                    kRelativeTolerance *
                    std::abs(expected[row])) {
                std::cerr << "FAIL: step=" << step
                          << " row=" << row
                          << " abs_error=" << delta << "\n";
                return 1;
            }

            max_abs = std::max(max_abs, delta);
        }
    }


    if (!verify_slots()) {
        std::cerr << "FAIL: slot contents after compute\n";
        return 1;
    }

    std::cout << "FINAL_SLOT_CONTENTS=BYTE_EXACT\n"
              << "SLOT_STORAGE=PASS\n";

    if (compute.weight_uploads() != 1 ||
        compute.executions() != steps ||
        compute.resident_weight_bytes() != weights.size())
        return 1;


    const size_t expected_writes =
        moe ? size_t(steps - 1) : 0;

    if (compute.slot_uploads() != expected_writes ||
        compute.slot_uploaded_bytes() !=
            expected_writes * slot_bytes)
        return 1;

    std::cout << "SLOT_UPLOADS="
              << compute.slot_uploads() << "\n"
              << "SLOT_UPLOADED_BYTES="
              << compute.slot_uploaded_bytes() << "\n";

    if (moe)
        std::cout << "SLOT_REPLACEMENT=PASS\n"
                  << "SLOT_ISOLATION=BYTE_EXACT\n"
                  << "UPDATED_EXPERT_COMPUTE=PASS\n";

    // Reject malformed input without dispatch.
    if (compute.execute(
            std::span<const float>(),
            std::span<const int32_t>(), actual))
        return 1;

    if (moe) {
        ids[0] = int32_t(experts);

        if (compute.execute(input, ids, actual))
            return 1;
    }

    if (compute.executions() != steps)
        return 1;

    std::cout << "WEIGHT_UPLOADS="
              << compute.weight_uploads() << "\n"
              << "EXECUTIONS="
              << compute.executions() << "\n"
              << "RESIDENT_WEIGHT_BYTES="
              << compute.resident_weight_bytes() << "\n"
              << "TOTAL_CHECKED_OUTPUTS="
              << output_rows * steps << "\n"
              << "INVALID_INPUT_REJECTED=PASS\n"
              << "WEIGHT_REUSE=PASS\n";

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
