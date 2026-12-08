#include "rope.hpp"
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
    std::mt19937 rng(803);
    std::normal_distribution<float> dist(0,1);

    size_t cases = 0;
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

        const auto k = sc.kernel_args(64);

        const float theta_scale =
            std::pow(
                float(sc.freq_base),
                -2.0f/64);

        for (int dim : {128,256}) {
            for (int rows : {1,8,32}) {
                Rope rope;

                if (!rope.initialize_imrope(
                        dim, rows, sc)) {

                    std::cerr
                        << "IMROPE_INIT_FAILED\n";

                    return 1;
                }

                const size_t n =
                    size_t(dim)*rows;

                std::vector<float> x(n);
                std::vector<float> y(n);
                std::vector<float> ref(n);

                std::vector<int32_t> pos(
                    size_t(rows)*3);

                for (bool multimodal :
                        {false,true}) {

                    for (int first : {
                        0,7,4096,32768,262144
                    }) {
                        for (auto& v : x)
                            v = dist(rng);

                        for (int r=0;
                             r<rows; ++r) {

                            const int p =
                                first+r;

                            pos[3*r] = p;

                            pos[3*r+1] =
                                multimodal
                                    ? p+17
                                    : p;

                            pos[3*r+2] =
                                multimodal
                                    ? p+43
                                    : p;
                        }

                        if (!rope.execute_imrope(
                                x,pos,y))
                            return 1;

                        ref = x;

                        for (int r=0;
                             r<rows; ++r) {

                            const size_t off =
                                size_t(r)*dim;

                            for (int j=0;
                                 j<32; ++j) {

                                const float angle =
                                    pos[3*r+j%3] *
                                    std::pow(
                                        theta_scale,
                                        float(j));

                                float c,s;

                                rope_scaled_angle(
                                    angle,
                                    k.freq_scale,
                                    k.corr_low,
                                    k.corr_high,
                                    k.ext_factor,
                                    k.attn_factor,
                                    j,c,s);

                                rope_neox_pair(
                                    x[off+j],
                                    x[off+j+32],
                                    c,s,
                                    ref[off+j],
                                    ref[off+j+32]);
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

                        const double tol =
                            first <= 7
                                ? 1e-5
                                : first <= 4096
                                    ? 2e-3
                                    : first <= 32768
                                        ? 1e-2
                                        : 8e-2;

                        double case_error = 0;

                        for (size_t i=0;
                             i<n; ++i) {

                            const double err =
                                std::abs(
                                    double(y[i]) -
                                    double(ref[i]));

                            if (!std::isfinite(y[i])
                                || err > tol) {

                                std::cerr
                                    << "IMROPE_NUMERIC_FAIL"
                                    << " type=" << int(type)
                                    << " dim=" << dim
                                    << " rows=" << rows
                                    << " multimodal="
                                    << multimodal
                                    << " position=" << first
                                    << " index=" << i
                                    << " error=" << err
                                    << " tolerance=" << tol
                                    << "\n";

                                return 1;
                            }

                            case_error =
                                std::max(
                                    case_error,err);

                            ++values;
                        }

                        max_error =
                            std::max(
                                max_error,
                                case_error);

                        auto alias = x;

                        if (!rope.execute_imrope(
                                alias,pos,alias) ||
                            std::memcmp(
                                alias.data(),
                                y.data(),
                                n*sizeof(float)))
                            return 1;

                        ++cases;

                        std::cout
                            << "CASE=PASS"
                            << " type=" << int(type)
                            << " dim=" << dim
                            << " rows=" << rows
                            << " multimodal="
                            << multimodal
                            << " position=" << first
                            << " max_error="
                            << case_error
                            << "\n";
                    }
                }

                pos[0] = -1;

                if (rope.execute_imrope(x,pos,y))
                    return 1;

                if (rope.execute_imrope(
                        x,
                        std::span<const int32_t>{},
                        y))
                    return 1;
            }
        }
    }

    if (cases != 180)
        return 1;

    std::cout
        << "CASES=" << cases << "\n"
        << "VERIFIED_VALUES=" << values << "\n"
        << "VERIFIED_TAIL_VALUES="
        << tail_values << "\n"
        << "MAX_ABSOLUTE_ERROR="
        << max_error << "\n"
        << "TEXT_IMROPE=PASS\n"
        << "MULTIMODAL_THW=PASS\n"
        << "NONE_LINEAR_YARN=PASS\n"
        << "UNROTATED_TAIL=BYTE_EXACT\n"
        << "HOST_ALIAS=BYTE_EXACT\n"
        << "INVALID_POSITIONS_REJECTED=PASS\n"
        << "ANALYTICAL_IMROPE=PASS\n";

    return 0;
}
