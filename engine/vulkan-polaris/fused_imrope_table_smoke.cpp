#include "runtime.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "strata/kernels/rope_table_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace strata::vulkan;
using namespace strata::kernels;

int main() {
    constexpr int capacity = 4096;
    constexpr int half = 32;
    constexpr float epsilon = 1e-6f;

    auto* device = find_polaris();
    if (!device) return 1;

    auto backend = open(device);
    if (!backend) return 1;

    std::mt19937 rng(803);
    std::uniform_real_distribution<float> dist(-1,1);

    size_t cases = 0;
    size_t values = 0;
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
            type == RopeScalingType::YaRN ? 1 : 0;

        const auto k = sc.kernel_args(64);

        std::vector<float> c(capacity*half);
        std::vector<float> s(capacity*half);
        std::vector<float> table(capacity*64);

        table_detail::build_rope_table(
            64, sc, capacity, c.data(), s.data());

        for (size_t i=0; i<c.size(); ++i) {
            table[2*i] = c[i];
            table[2*i+1] = s[i];
        }

        for (int dim : {128,256}) {
            for (int rows : {1,8,32}) {
              for (int stride : {
                  dim, dim+16, dim*2, dim*3
              }) {
                ggml_init_params params{};
                params.mem_size = 2*1024*1024;
                params.no_alloc = true;

                std::unique_ptr<
                    ggml_context, decltype(&ggml_free)>
                    ctx(ggml_init(params), &ggml_free);

                if (!ctx) return 1;
                auto* g = ctx.get();

                auto* storage = ggml_new_tensor_3d(
                    g, GGML_TYPE_F32, stride, 1, rows);

                auto* x = ggml_view_3d(
                    g, storage, dim, 1, rows,
                    size_t(stride)*sizeof(float),
                    size_t(stride)*sizeof(float),
                    0);

                auto* gamma = ggml_new_tensor_1d(
                    g, GGML_TYPE_F32, dim);

                auto* pos = ggml_new_tensor_1d(
                    g, GGML_TYPE_I32, rows*4);

                auto* angles = ggml_new_tensor_2d(
                    g, GGML_TYPE_F32, 64, capacity);

                for (auto* t : {storage,gamma,pos,angles})
                    ggml_set_input(t);

                auto make_rope = [&](bool cached) {
                    auto* norm = ggml_rms_norm(
                        g,x,epsilon);

                    auto* weighted = ggml_mul(
                        g,norm,gamma);

                    int sections[4] = {11,11,10,0};

                    auto* out = ggml_rope_multi(
                        g,weighted,pos,nullptr,64,
                        sections,GGML_ROPE_TYPE_IMROPE,
                        type == RopeScalingType::None
                            ? 0 : 4096,
                        float(sc.freq_base),
                        k.freq_scale,k.ext_factor,
                        k.attn_factor,
                        float(sc.beta_fast),
                        float(sc.beta_slow));

                    if (cached)
                        out->src[3] = angles;

                    ggml_set_output(out);
                    return out;
                };

                auto* analytical = make_rope(false);
                auto* cached = make_rope(true);

                ggml_set_name(
                    analytical,"strata_analytical");

                ggml_set_name(
                    cached,"strata_cached");

                auto* ga = ggml_new_graph(g);
                auto* gc = ggml_new_graph(g);

                ggml_build_forward_expand(
                    ga,analytical);

                ggml_build_forward_expand(
                    gc,cached);

                Buffer buffer(
                    ggml_backend_alloc_ctx_tensors(
                        g,backend.get()),
                    &ggml_backend_buffer_free);

                if (!buffer) return 1;

                ggml_backend_tensor_set(
                    angles,table.data(),0,
                    table.size()*sizeof(float));

                const size_t n = size_t(dim)*rows;

                std::vector<float> input(n);
                std::vector<float> strided(
                    size_t(stride)*rows);
                std::vector<float> weights(dim);
                std::vector<float> a(n),b(n),ref(n);
                std::vector<int32_t> positions(rows*4);

                for (auto& v : weights)
                    v = 1.0f + 0.25f*dist(rng);

                ggml_backend_tensor_set(
                    gamma,weights.data(),0,
                    weights.size()*sizeof(float));

                for (int step=0; step<16; ++step) {
                    for (int mask=0; mask<8; ++mask) {
                        for (auto& v : input)
                            v = dist(rng);

                        for (int r=0; r<rows; ++r) {
                            for (int axis=0; axis<3; ++axis) {
                                int p =
                                    (step*997+r*43+axis*17)
                                    % capacity;

                                if (step==0) p=0;
                                if (step==15) p=capacity-1;

                                if (mask & (1<<axis))
                                    p += capacity;

                                positions[axis*rows+r]=p;
                            }

                            positions[3*rows+r]=positions[r];
                        }

                        // Deliberately large padding values:
                        // any accidental inclusion in RMSNorm
                        // must cause a numerical failure.
                        std::fill(
                            strided.begin(),
                            strided.end(),10000.0f);

                        for (int r=0; r<rows; ++r) {
                            std::copy_n(
                                input.data()+size_t(r)*dim,
                                dim,
                                strided.data()+size_t(r)*stride);
                        }

                        ggml_backend_tensor_set(
                            storage,strided.data(),0,
                            strided.size()*sizeof(float));

                        ggml_backend_tensor_set(
                            pos,positions.data(),0,
                            positions.size()*sizeof(int32_t));

                        if (ggml_backend_graph_compute(
                                backend.get(),ga)
                                != GGML_STATUS_SUCCESS)
                            return 1;

                        synchronize(backend.get());

                        ggml_backend_tensor_get(
                            analytical,a.data(),0,
                            n*sizeof(float));

                        if (ggml_backend_graph_compute(
                                backend.get(),gc)
                                != GGML_STATUS_SUCCESS)
                            return 1;

                        synchronize(backend.get());

                        ggml_backend_tensor_get(
                            cached,b.data(),0,
                            n*sizeof(float));

                        ref=a;

                        for (int r=0; r<rows; ++r) {
                            const size_t off=size_t(r)*dim;

                            double sum=0;
                            for (int j=0; j<dim; ++j) {
                                double v=input[off+j];
                                sum+=v*v;
                            }

                            const double scale =
                                1.0/std::sqrt(
                                    sum/dim+epsilon);

                            for (int j=0; j<half; ++j) {
                                const int p =
                                    positions[(j%3)*rows+r];

                                if (p>=capacity)
                                    continue;

                                const size_t ti =
                                    size_t(p)*half+j;

                                const float u=float(
                                    input[off+j]*scale)
                                    *weights[j];

                                const float v=float(
                                    input[off+j+half]*scale)
                                    *weights[j+half];

                                ref[off+j]=u*c[ti]-v*s[ti];

                                ref[off+j+half]=
                                    u*s[ti]+v*c[ti];
                            }
                        }

                        for (size_t i=0; i<n; ++i) {
                            const double err=std::abs(
                                double(b[i])-ref[i]);

                            const double tol=
                                1e-5+5e-6*std::abs(ref[i]);

                            if (!std::isfinite(b[i]) ||
                                err>tol) {
                                std::cerr
                                    <<"NUMERIC_FAIL"
                                    <<" type="<<int(type)
                                    <<" dim="<<dim
                                    <<" rows="<<rows
                                    <<" mask="<<mask
                                    <<" step="<<step
                                    <<" index="<<i
                                    <<" error="<<err<<"\n";
                                return 1;
                            }

                            max_error=std::max(
                                max_error,err);

                            ++values;
                        }

                        ++cases;
                    }
                }

                std::vector<float> readback(table.size());

                ggml_backend_tensor_get(
                    angles,readback.data(),0,
                    readback.size()*sizeof(float));

                if (std::memcmp(
                        table.data(),readback.data(),
                        table.size()*sizeof(float)))
                    return 1;

                std::cout
                    <<"CONFIG=PASS"
                    <<" type="<<int(type)
                    <<" dim="<<dim
                    <<" rows="<<rows
                    <<" stride="<<stride<<"\n";
              }
            }
        }
    }

    if (cases!=9216) return 1;

    std::cout
        <<"CASES="<<cases<<"\n"
        <<"VERIFIED_VALUES="<<values<<"\n"
        <<"MAX_ABSOLUTE_ERROR="<<max_error<<"\n"
        <<"TABLE_READBACK=BYTE_EXACT\n"
        <<"ALL_FALLBACK_MASKS=PASS\n"
        <<"FUSED_TABLE_NUMERICAL=PASS\n"
        <<"STRIDED_INPUT_NUMERICAL=PASS\n";

    return 0;
}
