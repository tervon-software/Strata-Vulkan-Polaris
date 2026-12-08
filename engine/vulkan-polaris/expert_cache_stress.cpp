#include "expert_cache.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <iostream>
#include <string>

using namespace strata::vulkan;

int main(int argc, char** argv) {
    constexpr int cols = 512;
    constexpr int rows = 128;
    constexpr int experts = 16;
    constexpr int slots = 8;
    constexpr int used = 2;
    constexpr int tokens = 4;

    const std::string fmt =
        argc == 3 ? argv[1] : "q4_0";

    ggml_type gt;
    strata::quant::Type st;
    size_t block;
    uint16_t scale;

    if (fmt == "q4_0") {
        gt = GGML_TYPE_Q4_0;
        st = strata::quant::Type::Q4_0;
        block = 18;
        scale = 0x3000;
    } else if (fmt == "q4_k") {
        gt = GGML_TYPE_Q4_K;
        st = strata::quant::Type::Q4_K;
        block = 144;
        scale = 0x2400;
    } else if (fmt == "iq4_xs") {
        gt = GGML_TYPE_IQ4_XS;
        st = strata::quant::Type::IQ4_XS;
        block = 136;
        scale = 0x1c00;
    } else if (fmt == "q8_0") {
        gt = GGML_TYPE_Q8_0;
        st = strata::quant::Type::Q8_0;
        block = 34;
        scale = 0x2000;
    } else {
        return 2;
    }

    const size_t rb =
        strata::quant::row_bytes(int(st), cols);

    if (rb != ggml_row_size(gt, cols))
        return 1;

    const size_t sb = rb * rows;

    std::vector<uint8_t> host(sb * experts);

    for (int e = 0; e < experts; ++e) {
        const uint16_t d = scale + e * 64;

        for (size_t off = 0; off < sb; off += block) {
            auto* p = host.data() + e * sb + off;

            for (size_t j = 0; j < block; ++j)
                p[j] = uint8_t(
                    (e * 17 + off + j * 31) % 256);

            p[0] = uint8_t(d);
            p[1] = uint8_t(d >> 8);

            if (gt == GGML_TYPE_Q4_K) {
                p[2] = 0;
                p[3] = 0x20;
            }
        }
    }

    auto source = [&](int32_t e) {
        return std::span<const uint8_t>(
            host.data() + size_t(e) * sb, sb);
    };

    if (argc != 3)
        return 2;

    const std::string profile_path = argv[2];

    std::vector<int32_t> previous_residents;

    {
    Compute compute;

    if (!compute.initialize(
            gt, cols, rows, slots, used, tokens,
            std::span<const uint8_t>(
                host.data(), slots * sb)))
        return 1;

    ExpertCache cache(compute);

    std::vector<int32_t> initial{
        0, 1, 2, 3, 4, 5, 6, 7
    };

    if (!cache.initialize(experts, initial))
        return 1;

    std::vector<float> usage(experts, 0.0f);
    std::vector<uint8_t> pinned(experts, 0);

    pinned[0] = 1;

    usage[8] = 20;
    usage[9] = 15;
    usage[10] = 10;
    usage[11] = 1;

    size_t completed = 0;

    // Reject invalid source data without publishing
    // a new residency entry.
    auto invalid_source = [](int32_t) {
        return std::span<const uint8_t>();
    };

    if (cache.adapt(
            usage, pinned, 1.5f, 1,
            invalid_source, completed))
        return 1;

    if (completed != 0 ||
        cache.slot_of(8) != -1 ||
        compute.slot_uploads() != 0)
        return 1;

    for (int e = 0; e < slots; ++e)
        if (cache.slot_of(e) != e)
            return 1;

    std::cout << "FAILED_UPLOAD_NOT_PUBLISHED=PASS\n";

    if (!cache.adapt(
            usage, pinned, 1.5f, 2,
            source, completed))
        return 1;

    if (completed != 2 ||
        cache.slot_of(8) < 0 ||
        cache.slot_of(9) < 0 ||
        cache.slot_of(10) >= 0 ||
        cache.slot_of(11) >= 0 ||
        cache.slot_of(0) != 0)
        return 1;

    std::cout << "ADAPTIVE_SELECTION=PASS\n"
              << "PINNED_EXPERT_PRESERVED=PASS\n"
              << "SWAP_LIMIT=PASS\n";

    std::vector<uint8_t> readback(sb);

    auto verify_residency = [&]() {
        std::vector<int> seen(slots, 0);
        int resident = 0;

        for (int e = 0; e < experts; ++e) {
            const int32_t slot = cache.slot_of(e);

            if (slot < 0)
                continue;

            if (slot >= slots || seen[slot]++)
                return false;

            if (!compute.read_slot(slot, readback))
                return false;

            if (!std::equal(
                    readback.begin(),
                    readback.end(),
                    source(e).begin()))
                return false;

            ++resident;
        }

        return resident == slots;
    };

    if (!verify_residency())
        return 1;

    std::vector<float> input(cols * tokens);
    std::vector<float> output(rows * used * tokens);
    std::vector<float> dequant(cols);

    for (size_t i = 0; i < input.size(); ++i)
        input[i] =
            float(int(i % 37) - 18) / 32.0f;

    auto check_compute = [&](int32_t a, int32_t b) {
        std::vector<int32_t> logical{
            a, b, b, a, a, b, b, a
        };

        std::vector<int32_t> physical(logical.size());

        if (!cache.translate(logical, physical))
            return false;

        if (!compute.execute(input, physical, output))
            return false;

        for (int t = 0; t < tokens; ++t) {
            for (int u = 0; u < used; ++u) {
                const int e = logical[t * used + u];

                for (int r = 0; r < rows; ++r) {
                    if (!strata::quant::dequant_row(
                            st, source(e).data() + r * rb,
                            dequant.data(), cols))
                        return false;

                    double expected = 0;

                    for (int c = 0; c < cols; ++c)
                        expected +=
                            double(dequant[c]) *
                            input[t * cols + c];

                    const float actual =
                        output[(t * used + u) * rows + r];

                    if (!std::isfinite(actual) ||
                        std::abs(actual - expected) >
                            0.003 + 0.001 *
                            std::abs(expected))
                        return false;
                }
            }
        }

        return true;
    };

    if (!check_compute(8, 9))
        return 1;

    // Change the workload: formerly cold experts
    // become the hottest candidates.
    std::fill(usage.begin(), usage.end(), 0.0f);

    usage[12] = 40;
    usage[13] = 30;

    if (!cache.adapt(
            usage, pinned, 1.5f, 2,
            source, completed))
        return 1;

    if (completed != 2 ||
        cache.slot_of(12) < 0 ||
        cache.slot_of(13) < 0 ||
        cache.slot_of(0) != 0 ||
        !verify_residency() ||
        !check_compute(12, 13))
        return 1;

    std::vector<int32_t> miss{15};
    std::vector<int32_t> translated{-99};

    if (cache.translate(miss, translated) ||
        translated[0] != -99)
        return 1;

    if (compute.weight_uploads() != 1 ||
        compute.slot_uploads() != 4 ||
        compute.slot_uploaded_bytes() != 4 * sb ||
        compute.resident_weight_bytes() != slots * sb)
        return 1;

    std::cout
        << "FORMAT=" << fmt << "\n"
        << "LOGICAL_EXPERTS=" << experts << "\n"
        << "GPU_SLOTS=" << slots << "\n"
        << "ADAPTIVE_SWAPS=4\n"
        << "RESIDENCY=BYTE_EXACT\n"
        << "WORKLOAD_CHANGE=PASS\n"
        << "LOGICAL_TO_PHYSICAL_MAPPING=PASS\n"
        << "NONRESIDENT_EXPERT_REJECTED=PASS\n"
        << "UPDATED_EXPERT_COMPUTE=PASS\n"
        << "FULL_WEIGHT_UPLOADS=1\n"
        << "GPU_WEIGHT_ARENA_UNCHANGED=PASS\n"
        << "RESULT=PASS\n";



    constexpr int rounds = 256;

    size_t total_swaps = 0;
    size_t verified_outputs = 0;

    const size_t initial_uploads =
        compute.weight_uploads();

    const size_t initial_slot_uploads =
        compute.slot_uploads();

    const size_t initial_uploaded_bytes =
        compute.slot_uploaded_bytes();

    const size_t arena_bytes =
        compute.resident_weight_bytes();

    std::vector<double> accumulated_heat(
        experts, 0.0);

    std::vector<size_t> admissions(
        experts, 0);

    std::vector<size_t> evictions(
        experts, 0);

    for (int round = 0; round < rounds; ++round) {
        std::vector<int32_t> candidates;
        std::vector<int32_t> old_residency(experts);

        for (int e = 0; e < experts; ++e)
            old_residency[e] = cache.slot_of(e);

        // Rotate the logical expert demand.
        for (int i = 0; i < experts; ++i) {
            const int e =
                (round * 5 + i) % experts;

            if (cache.slot_of(e) < 0)
                candidates.push_back(e);
        }

        if (candidates.size() < 2)
            return 1;

        const int32_t a = candidates[0];
        const int32_t b = candidates[1];

        std::fill(
            usage.begin(), usage.end(), 0.0f);

        usage[a] = 100.0f;
        usage[b] = 90.0f;

        accumulated_heat[a] += usage[a];
        accumulated_heat[b] += usage[b];

        if (!cache.adapt(
                usage, pinned, 1.5f, 2,
                source, completed))
            return 1;

        if (completed != 2 ||
            cache.slot_of(a) < 0 ||
            cache.slot_of(b) < 0 ||
            cache.slot_of(0) != 0)
            return 1;

        size_t admitted = 0;
        size_t evicted = 0;

        for (int e = 0; e < experts; ++e) {
            const int32_t now = cache.slot_of(e);

            if (old_residency[e] < 0 && now >= 0) {
                ++admitted;
                ++admissions[e];
            }

            if (old_residency[e] >= 0 && now < 0) {
                ++evicted;
                ++evictions[e];
            }

            // Experts retained in VRAM must not move.
            if (old_residency[e] >= 0 &&
                now >= 0 &&
                old_residency[e] != now)
                return 1;
        }

        if (admitted != 2 || evicted != 2)
            return 1;

        if (!verify_residency())
            return 1;

        // Change activations as well as expert IDs.
        for (size_t i = 0; i < input.size(); ++i)
            input[i] =
                float(int((i + round * 7) % 37) - 18)
                / 32.0f;

        if (!check_compute(a, b))
            return 1;

        total_swaps += completed;

        verified_outputs +=
            rows * used * tokens;

        if (compute.weight_uploads() !=
                initial_uploads ||
            compute.slot_uploads() !=
                initial_slot_uploads + total_swaps ||
            compute.slot_uploaded_bytes() !=
                initial_uploaded_bytes +
                total_swaps * sb ||
            compute.resident_weight_bytes() !=
                arena_bytes)
            return 1;
    }

    size_t reloaded = 0;

    for (int e = 0; e < experts; ++e)
        if (admissions[e] > 1 && evictions[e] > 0)
            ++reloaded;

    if (total_swaps != 512 ||
        verified_outputs != 262144 ||
        reloaded == 0)
        return 1;

    std::cout
        << "STRESS_ROUNDS=" << rounds << "\n"
        << "STRESS_SWAPS=" << total_swaps << "\n"
        << "VERIFIED_OUTPUTS="
        << verified_outputs << "\n"
        << "RELOADED_EXPERTS=" << reloaded << "\n"
        << "PINNED_EXPERT_STRESS=PASS\n"
        << "SLOT_ISOLATION_STRESS=BYTE_EXACT\n"
        << "WEIGHT_ARENA_BYTES=" << arena_bytes << "\n"
        << "WEIGHT_ARENA_GROWTH=0\n"
        << "FULL_WEIGHT_REUPLOADS=0\n"
        << "ADAPTIVE_STRESS=PASS\n";

    std::vector<double> heat = accumulated_heat;



    for (int e = 0; e < experts; ++e)
        if (cache.slot_of(e) >= 0)
            previous_residents.push_back(e);

    std::string err;

    if (!cache.save_profile(
            profile_path, heat, {}, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    std::cout << "LEARNED_PROFILE_SAVED=PASS\n";

    } // Destroy original Compute and GPU allocation.

    std::cout << "ORIGINAL_GPU_CACHE_DESTROYED=PASS\n";

    std::vector<int32_t> restored;
    std::string err;

    if (!ExpertCache::load_profile(
            profile_path, experts, slots,
            restored, err)) {
        std::cerr << err << "\n";
        return 1;
    }

    if (restored.size() != slots)
        return 1;

    auto sorted = restored;
    std::sort(sorted.begin(), sorted.end());

    if (sorted != previous_residents)
        return 1;

    std::cout << "RESIDENT_EXPERT_SET_RESTORED=PASS\n";

    // Verify that a smaller GPU budget keeps
    // the highest-ranked experts.
    std::vector<int32_t> smaller;

    if (!ExpertCache::load_profile(
            profile_path, experts, 2,
            smaller, err) ||
        smaller != std::vector<int32_t>{restored[0], restored[1]})
        return 1;

    std::cout << "SMALLER_CACHE_PRIORITY=PASS\n";

    std::vector<uint8_t> weights;

    for (int32_t e : restored) {
        auto bytes = source(e);
        weights.insert(
            weights.end(), bytes.begin(), bytes.end());
    }

    Compute fresh;

    if (!fresh.initialize(
            gt, cols, rows, slots, used, tokens,
            weights))
        return 1;

    ExpertCache fresh_cache(fresh);

    if (!fresh_cache.initialize(experts, restored))
        return 1;

    std::vector<uint8_t> restored_bytes(sb);

    for (size_t slot = 0; slot < restored.size(); ++slot) {
        const int32_t e = restored[slot];

        if (fresh_cache.slot_of(e) != int32_t(slot) ||
            !fresh.read_slot(slot, restored_bytes) ||
            !std::equal(
                restored_bytes.begin(),
                restored_bytes.end(),
                source(e).begin()))
            return 1;
    }

    std::vector<float> input(cols * tokens);

    for (size_t i = 0; i < input.size(); ++i)
        input[i] =
            float(int(i % 37) - 18) / 32.0f;

    std::vector<int32_t> logical{
        restored[0], restored[1],
        restored[1], restored[0],
        restored[0], restored[1],
        restored[1], restored[0]
    };

    std::vector<int32_t> physical(logical.size());
    std::vector<float> output(rows * used * tokens);
    std::vector<float> dequant(cols);

    if (!fresh_cache.translate(logical, physical) ||
        !fresh.execute(input, physical, output))
        return 1;

    for (int t = 0; t < tokens; ++t) {
        for (int u = 0; u < used; ++u) {
            const int e = logical[t * used + u];

            for (int r = 0; r < rows; ++r) {
                if (!strata::quant::dequant_row(
                        st, source(e).data() + r * rb,
                        dequant.data(), cols))
                    return 1;

                double expected = 0;

                for (int c = 0; c < cols; ++c)
                    expected += double(dequant[c]) *
                                input[t * cols + c];

                const float actual =
                    output[(t * used + u) * rows + r];

                if (!std::isfinite(actual) ||
                    std::abs(actual - expected) >
                        0.003 + 0.001 * std::abs(expected))
                    return 1;
            }
        }
    }

    if (fresh.weight_uploads() != 1 ||
        fresh.slot_uploads() != 0)
        return 1;

    std::filesystem::remove(profile_path);

    std::cout
        << "RESTORED_GPU_WEIGHTS=BYTE_EXACT\n"
        << "RESTORED_EXPERT_COMPUTE=PASS\n"
        << "RESTORED_FULL_UPLOADS=1\n"
        << "RESTORED_SLOT_UPLOADS=0\n"
        << "PROFILE_RESTORE=PASS\n";

    return 0;
}
