#include "rope.hpp"
#include "rope_table.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace strata::vulkan;
using namespace strata::kernels;

int main() {
    constexpr int capacity = 4096;

    std::mt19937 rng(803);
    std::normal_distribution<float> dist(0,1);

    size_t cases = 0;
    size_t cached_pairs = 0;
    size_t analytical_pairs = 0;

    for (auto type : {
        RopeScalingType::None,
        RopeScalingType::Linear,
        RopeScalingType::YaRN
    }) {
        RopeScaling sc;
        sc.type = type;
        sc.freq_base = 1e7;
        sc.factor = 4;
        sc.orig_ctx = 4096;
        sc.ext_factor =
            type == RopeScalingType::YaRN
                ? 1.0 : 0.0;

        for (int dim : {128,256}) {
            for (int rows : {1,8,32}) {
                RopeTable table;
                Rope analytical;

                if (!table.initialize_imrope(
                        dim,rows,capacity,sc) ||
                    !analytical.initialize_imrope(
                        dim,rows,sc))
                    return 1;

                const size_t n =
                    size_t(dim)*rows;

                std::vector<float> x(n);
                std::vector<float> y(n);
                std::vector<float> cached(n);
                std::vector<float> direct(n);
                std::vector<float> expected(n);

                std::vector<int32_t> pos(
                    size_t(rows)*3);

                const size_t table_count =
                    size_t(capacity)*32;

                std::vector<float> c(table_count);
                std::vector<float> s(table_count);
                std::vector<float> c_after(table_count);
                std::vector<float> s_after(table_count);

                if (!table.read_tables(c,s))
                    return 1;

                size_t expected_fallbacks = 0;
                size_t expected_table_runs = 0;

                for (int step=0; step<16; ++step) {
                    for (int mask=0; mask<8; ++mask) {
                        for (auto& v : x)
                            v = dist(rng);

                        bool need_table = false;
                        bool need_analytical = false;

                        for (int r=0; r<rows; ++r) {
                            for (int axis=0;
                                 axis<3; ++axis) {

                                const bool outside =
                                    mask & (1<<axis);

                                int p =
                                    (step*791+r*17+
                                     axis*31)%capacity;

                                if (outside) {
                                    p += capacity;

                                    if (step == 0)
                                        p = capacity;

                                    if (step == 15)
                                        p = 262144;

                                    need_analytical = true;
                                } else {
                                    if (step == 0)
                                        p = capacity-1;

                                    if (step == 15)
                                        p = 0;

                                    need_table = true;
                                }

                                pos[3*r+axis] = p;
                            }
                        }

                        auto safe = pos;

                        for (auto& p : safe)
                            if (p >= capacity)
                                p = 0;

                        if (!table.execute_imrope(
                                x,safe,cached))
                            return 1;

                        ++expected_table_runs;

                        if (!analytical.execute_imrope(
                                x,pos,direct))
                            return 1;

                        expected = x;

                        for (int r=0; r<rows; ++r) {
                            const size_t off =
                                size_t(r)*dim;

                            for (int j=0; j<32; ++j) {
                                const bool outside =
                                    pos[3*r+j%3]
                                        >= capacity;

                                const auto& src =
                                    outside
                                        ? direct
                                        : cached;

                                expected[off+j] =
                                    src[off+j];

                                expected[off+j+32] =
                                    src[off+j+32];

                                if (outside)
                                    ++analytical_pairs;
                                else
                                    ++cached_pairs;
                            }
                        }

                        if (!table.execute_imrope_fallback(
                                x,pos,y))
                            return 1;

                        if (std::memcmp(
                                y.data(),
                                expected.data(),
                                n*sizeof(float))) {

                            std::cerr
                                << "FALLBACK_MISMATCH"
                                << " type=" << int(type)
                                << " dim=" << dim
                                << " rows=" << rows
                                << " mask=" << mask
                                << " step=" << step
                                << "\n";

                            return 1;
                        }

                        auto alias = x;

                        if (!table.execute_imrope_fallback(
                                alias,pos,alias) ||
                            std::memcmp(
                                alias.data(),y.data(),
                                n*sizeof(float)))
                            return 1;

                        if (need_analytical)
                            expected_fallbacks += 2;

                        if (need_table)
                            expected_table_runs += 2;

                        ++cases;
                    }
                }

                const auto before = y;

                pos[0] = -1;

                if (table.execute_imrope_fallback(
                        x,pos,y))
                    return 1;

                if (std::memcmp(
                        before.data(),y.data(),
                        n*sizeof(float)))
                    return 1;

                if (table.execute_imrope_fallback(
                        x,
                        std::span<const int32_t>{},
                        y))
                    return 1;

                if (table.fallback_executions()
                        != expected_fallbacks ||
                    table.executions()
                        != expected_table_runs ||
                    table.table_uploads() != 2 ||
                    table.table_bytes() !=
                        2*table_count*sizeof(float))
                    return 1;

                if (!table.read_tables(c_after,s_after) ||
                    std::memcmp(
                        c.data(),c_after.data(),
                        c.size()*sizeof(float)) ||
                    std::memcmp(
                        s.data(),s_after.data(),
                        s.size()*sizeof(float)))
                    return 1;

                std::cout
                    << "CONFIG=PASS"
                    << " type=" << int(type)
                    << " dim=" << dim
                    << " rows=" << rows
                    << " fallback_runs="
                    << expected_fallbacks
                    << "\n";
            }
        }
    }

    if (cases != 2304)
        return 1;

    std::cout
        << "CASES=" << cases << "\n"
        << "CACHED_PAIRS=" << cached_pairs << "\n"
        << "ANALYTICAL_PAIRS="
        << analytical_pairs << "\n"
        << "ALL_CACHED=PASS\n"
        << "ALL_ANALYTICAL=PASS\n"
        << "MIXED_THW=PASS\n"
        << "PAIR_LEVEL_SELECTION=BYTE_EXACT\n"
        << "TABLE_BOUNDARY=PASS\n"
        << "TABLE_CONTENTS=BYTE_EXACT\n"
        << "TABLE_REUSE=PASS\n"
        << "HOST_ALIAS=BYTE_EXACT\n"
        << "INVALID_POSITIONS_REJECTED=PASS\n"
        << "IMROPE_FALLBACK=PASS\n";

    return 0;
}
