#include "rope_table.hpp"
#include "rope_table_reference.hpp"
#include "strata/kernels/rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace strata::vulkan;
using namespace strata::kernels;

struct Config {
    const char* name;
    RopeScalingType type;
    double base, factor, fs, orig;
    double ext, attn, bf, bs;
    int rot;
};

int main() {
    const Config configs[] = {
        {"none", RopeScalingType::None,
         1e7,1,0,262144,0,1,32,1,64},

        {"linear2", RopeScalingType::Linear,
         1e7,2,0,262144,0,1,32,1,64},

        {"yarn4_big", RopeScalingType::YaRN,
         1e7,4,0,262144,1,1,32,1,64},

        {"yarn4_small", RopeScalingType::YaRN,
         1e4,4,0,4096,1,1,32,1,64},

        {"yarn8_128", RopeScalingType::YaRN,
         1e6,8,0,8192,1,1,32,1,128},

        {"yarn4_ext05", RopeScalingType::YaRN,
         1e7,4,0,262144,0.5,1.2,32,1,64},

        {"yarn2_fsin", RopeScalingType::YaRN,
         1e7,2,0.4,32768,1,1,16,2,64},

        {"yarn_degenerate", RopeScalingType::YaRN,
         1e4,2,0,64,1,1,32,1,8}
    };

    std::mt19937 rng(803);
    std::normal_distribution<float> dist(0,1);

    size_t configurations = 0;
    size_t values = 0;
    size_t table_values = 0;
    size_t tail_values = 0;
    size_t runs = 0;

    double max_error = 0;

    for (const auto& cfg : configs) {
        RopeScaling sc;

        sc.type = cfg.type;
        sc.freq_base = cfg.base;
        sc.factor = cfg.factor;
        sc.freq_scale_in = cfg.fs;
        sc.orig_ctx = cfg.orig;
        sc.ext_factor = cfg.ext;
        sc.attn_factor = cfg.attn;
        sc.beta_fast = cfg.bf;
        sc.beta_slow = cfg.bs;

        const int half = cfg.rot/2;

        const int max_pos =
            configurations == 0
                ? 1000001 : 32769;

        const size_t count =
            size_t(half)*max_pos;

        std::vector<float> c(count), s(count);

        table_reference::build_rope_table(
            cfg.rot, sc, max_pos,
            c.data(), s.data());

        for (int dim : {cfg.rot, cfg.rot+64}) {
            constexpr int rows = 8;

            RopeTable table;

            if (!table.initialize(
                    dim, cfg.rot, rows,
                    max_pos, sc)) {

                std::cerr
                    << "INIT_FAILED "
                    << cfg.name << "\n";

                return 1;
            }

            std::vector<float> gc(count);
            std::vector<float> gs(count);

            if (!table.read_tables(gc, gs))
                return 1;

            if (std::memcmp(
                    gc.data(), c.data(),
                    count*sizeof(float)) ||
                std::memcmp(
                    gs.data(), s.data(),
                    count*sizeof(float))) {

                std::cerr
                    << "TABLE_PARITY_FAIL "
                    << cfg.name << "\n";

                return 1;
            }

            table_values += 2*count;

            const size_t n = size_t(dim)*rows;

            std::vector<float> x(n);
            std::vector<float> y(n);
            std::vector<float> ref(n);

            std::vector<int32_t> pos(rows);

            for (int step=0; step<16; ++step) {
                for (auto& v : x)
                    v = dist(rng);

                for (int r=0; r<rows; ++r)
                    pos[r] =
                        (step*7919+r*997)
                        % max_pos;

                pos[0] = 0;
                pos[1] = max_pos-1;

                if (!table.execute(x,pos,y))
                    return 1;

                ref = x;

                for (int r=0; r<rows; ++r) {
                    const size_t off =
                        size_t(r)*dim;

                    const size_t toff =
                        size_t(pos[r])*half;

                    for (int j=0; j<half; ++j) {
                        rope_neox_pair(
                            x[off+j],
                            x[off+half+j],
                            c[toff+j],
                            s[toff+j],
                            ref[off+j],
                            ref[off+half+j]);
                    }

                    for (int j=cfg.rot;
                         j<dim; ++j) {

                        if (std::memcmp(
                                &x[off+j],
                                &y[off+j],
                                sizeof(float)))
                            return 1;

                        ++tail_values;
                    }
                }

                for (size_t i=0; i<n; ++i) {
                    const double err =
                        std::abs(
                            double(y[i])-
                            double(ref[i]));

                    const double tol =
                        2e-6 +
                        2e-6*std::abs(ref[i]);

                    if (!std::isfinite(y[i]) ||
                        err > tol) {

                        std::cerr
                            << "NUMERIC_FAIL "
                            << cfg.name
                            << " error=" << err
                            << "\n";

                        return 1;
                    }

                    max_error =
                        std::max(max_error,err);

                    ++values;
                }

                ++runs;
            }

            pos[0] = max_pos;

            if (table.execute(x,pos,y))
                return 1;

            pos[0] = -1;

            if (table.execute(x,pos,y))
                return 1;

            if (table.table_uploads() != 2 ||
                table.executions() != 16 ||
                table.table_bytes() !=
                    2*count*sizeof(float))
                return 1;

            if (!table.read_tables(gc,gs) ||
                std::memcmp(
                    gc.data(),c.data(),
                    count*sizeof(float)) ||
                std::memcmp(
                    gs.data(),s.data(),
                    count*sizeof(float)))
                return 1;

            std::cout
                << "CONFIG=PASS "
                << cfg.name
                << " dim=" << dim
                << " max_pos=" << max_pos
                << " table_bytes="
                << table.table_bytes()
                << "\n";
        }

        ++configurations;
    }

    if (configurations != 8 || runs != 256)
        return 1;

    std::cout
        << "CONFIGURATIONS=" << configurations << "\n"
        << "GRAPH_EXECUTIONS=" << runs << "\n"
        << "VERIFIED_VALUES=" << values << "\n"
        << "VERIFIED_TABLE_VALUES=" << table_values << "\n"
        << "VERIFIED_TAIL_VALUES=" << tail_values << "\n"
        << "MAX_ABSOLUTE_ERROR=" << max_error << "\n"
        << "ORIGINAL_FP64_TABLES=BYTE_EXACT\n"
        << "NONE_SCALING=PASS\n"
        << "LINEAR_SCALING=PASS\n"
        << "YARN_SCALING=PASS\n"
        << "LONG_CONTEXT=PASS\n"
        << "TABLE_REUSE=PASS\n"
        << "UNROTATED_TAIL=BYTE_EXACT\n"
        << "INVALID_POSITIONS_REJECTED=PASS\n"
        << "VULKAN_ROPE_TABLE=PASS\n";

    return 0;
}
