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

int main() {
    constexpr int max_pos = 32769;
    constexpr int half = 32;

    const size_t count =
        size_t(max_pos)*half;

    std::mt19937 rng(803);
    std::normal_distribution<float> dist(0,1);

    size_t cases = 0;
    size_t executions = 0;
    size_t values = 0;
    size_t tail_values = 0;

    double max_error = 0;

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

        std::vector<float> c(count), s(count);

        table_reference::build_rope_table(
            64, sc, max_pos,
            c.data(), s.data());

        for (int dim : {128,256}) {
            for (int rows : {1,8,32}) {
                RopeTable table;

                if (!table.initialize_imrope(
                        dim, rows,
                        max_pos, sc)) {

                    std::cerr
                        << "IMROPE_TABLE_INIT_FAIL\n";

                    return 1;
                }

                std::vector<float> gc(count);
                std::vector<float> gs(count);

                auto verify_tables = [&]() {
                    return table.read_tables(gc,gs)
                        && !std::memcmp(
                            gc.data(),c.data(),
                            count*sizeof(float))
                        && !std::memcmp(
                            gs.data(),s.data(),
                            count*sizeof(float));
                };

                if (!verify_tables())
                    return 1;

                const size_t n =
                    size_t(dim)*rows;

                std::vector<float> x(n);
                std::vector<float> y(n);
                std::vector<float> ref(n);

                std::vector<int32_t> pos(
                    size_t(rows)*3);

                size_t local_runs = 0;

                for (bool multimodal :
                        {false,true}) {

                    for (int step=0;
                         step<16; ++step) {

                        for (auto& v : x)
                            v = dist(rng);

                        for (int r=0;
                             r<rows; ++r) {

                            const int p =
                                (step*7919+r*997)
                                % max_pos;

                            pos[3*r] = p;

                            pos[3*r+1] =
                                multimodal
                                    ? (p+17)%max_pos
                                    : p;

                            pos[3*r+2] =
                                multimodal
                                    ? (p+43)%max_pos
                                    : p;
                        }

                        // Explicit boundary coverage.
                        if (step == 0) {
                            pos[0] = 0;
                            pos[1] = multimodal
                                ? max_pos-1 : 0;
                            pos[2] = multimodal
                                ? max_pos/2 : 0;
                        }

                        if (step == 15) {
                            pos[0] = max_pos-1;
                            pos[1] = max_pos-1;
                            pos[2] = max_pos-1;
                        }

                        if (!table.execute_imrope(
                                x,pos,y))
                            return 1;

                        ++local_runs;
                        ref = x;

                        for (int r=0;
                             r<rows; ++r) {

                            const size_t off =
                                size_t(r)*dim;

                            for (int j=0;
                                 j<half; ++j) {

                                const size_t ti =
                                    size_t(
                                        pos[3*r+j%3])
                                    *half+j;

                                rope_neox_pair(
                                    x[off+j],
                                    x[off+j+half],
                                    c[ti],s[ti],
                                    ref[off+j],
                                    ref[off+j+half]);
                            }

                            for (int j=64;
                                 j<dim; ++j) {

                                if (std::memcmp(
                                        &x[off+j],
                                        &y[off+j],
                                        sizeof(float)))
                                    return 1;

                                ++tail_values;
                            }
                        }

                        for (size_t i=0;
                             i<n; ++i) {

                            const double err =
                                std::abs(
                                    double(y[i])-
                                    double(ref[i]));

                            const double tol =
                                2e-6 +
                                2e-6*std::abs(ref[i]);

                            if (!std::isfinite(y[i])
                                || err > tol) {

                                std::cerr
                                    << "NUMERIC_FAIL"
                                    << " type="
                                    << int(type)
                                    << " dim=" << dim
                                    << " rows=" << rows
                                    << " step=" << step
                                    << " multimodal="
                                    << multimodal
                                    << " error=" << err
                                    << "\n";

                                return 1;
                            }

                            max_error =
                                std::max(max_error,err);

                            ++values;
                        }

                        auto alias = x;

                        if (!table.execute_imrope(
                                alias,pos,alias) ||
                            std::memcmp(
                                alias.data(),y.data(),
                                n*sizeof(float)))
                            return 1;

                        ++local_runs;
                        ++cases;
                    }
                }

                for (int axis=0; axis<3; ++axis) {
                    auto invalid = pos;
                    invalid[axis] = -1;

                    if (table.execute_imrope(
                            x,invalid,y))
                        return 1;

                    invalid[axis] = max_pos;

                    if (table.execute_imrope(
                            x,invalid,y))
                        return 1;
                }

                if (table.execute_imrope(
                        x,
                        std::span<const int32_t>{},
                        y))
                    return 1;

                if (table.table_uploads() != 2 ||
                    table.table_bytes() !=
                        2*count*sizeof(float) ||
                    table.executions() != local_runs ||
                    !verify_tables())
                    return 1;

                executions += local_runs;

                std::cout
                    << "CONFIG=PASS"
                    << " type=" << int(type)
                    << " dim=" << dim
                    << " rows=" << rows
                    << " runs=" << local_runs
                    << " table_bytes="
                    << table.table_bytes()
                    << "\n";
            }
        }
    }

    if (cases != 576 || executions != 1152)
        return 1;

    std::cout
        << "CASES=" << cases << "\n"
        << "GRAPH_EXECUTIONS="
        << executions << "\n"
        << "VERIFIED_VALUES="
        << values << "\n"
        << "VERIFIED_TAIL_VALUES="
        << tail_values << "\n"
        << "MAX_ABSOLUTE_ERROR="
        << max_error << "\n"
        << "TEXT_TABLE_IMROPE=PASS\n"
        << "MULTIMODAL_TABLE_IMROPE=PASS\n"
        << "ORIGINAL_TABLES=BYTE_EXACT\n"
        << "NONE_LINEAR_YARN=PASS\n"
        << "TABLE_REUSE=PASS\n"
        << "UNROTATED_TAIL=BYTE_EXACT\n"
        << "HOST_ALIAS=BYTE_EXACT\n"
        << "INVALID_POSITIONS_REJECTED=PASS\n"
        << "IMROPE_TABLE=PASS\n";

    return 0;
}
