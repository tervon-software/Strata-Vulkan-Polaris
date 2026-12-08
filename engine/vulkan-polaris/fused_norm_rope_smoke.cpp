#include "fused_norm_rope.hpp"
#include "rms_norm.hpp"
#include "rope.hpp"
#include "rope_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace strata::vulkan;
using namespace strata::kernels;

int main() {
    constexpr int capacity=4096;
    constexpr float epsilon=1e-6f;

    std::mt19937 rng(803);
    std::uniform_real_distribution<float> dist(-1,1);

    size_t cases=0;
    size_t values=0;
    size_t aliases=0;
    double max_error=0;

    for (auto type : {
        RopeScalingType::None,
        RopeScalingType::Linear,
        RopeScalingType::YaRN
    }) {
        RopeScaling sc;
        sc.type=type;
        sc.freq_base=1e7;
        sc.factor=4;
        sc.orig_ctx=4096;
        sc.ext_factor=
            type==RopeScalingType::YaRN ? 1 : 0;

        for (int dim : {128,256}) {
            for (int rows : {1,8,32}) {
                const size_t n=size_t(dim)*rows;

                std::vector<float> gamma(dim);

                for (auto& v : gamma)
                    v=1.0f+0.25f*dist(rng);

                RmsNorm norm;
                Rope rope;
                RopeTable table;

                if (!norm.initialize(
                        dim,rows,1,epsilon,
                        NormWeights::Shared,gamma))
                    return 1;

                if (!rope.initialize_imrope(
                        dim,rows,sc))
                    return 1;

                if (!table.initialize_imrope(
                        dim,rows,capacity,sc))
                    return 1;

                for (int stride : {
                    dim,dim+1,dim+16,dim*2,dim*3
                }) {
                    for (int cap : {0,capacity}) {
                        FusedNormRope fused;

                        if (!fused.initialize(
                                dim,rows,stride,
                                epsilon,sc,gamma,cap)) {
                            std::cerr<<"INIT_FAIL\n";
                            return 1;
                        }

                        if (fused.executions()!=0 ||
                            fused.table_uploads()!=
                                size_t(cap>0) ||
                            fused.table_bytes()!=
                                size_t(cap)*64*sizeof(float))
                            return 1;

                        std::vector<float> x(n);
                        std::vector<float> normalized(n);
                        std::vector<float> ref(n),out(n);

                        std::vector<float> storage(
                            size_t(stride)*rows);

                        std::vector<int32_t> pos(
                            size_t(rows)*3);

                        size_t local_runs=0;

                        for (int step=0;step<4;++step) {
                            for (int mask=0;mask<8;++mask) {
                                for (auto& v:x)
                                    v=dist(rng);

                                std::fill(
                                    storage.begin(),
                                    storage.end(),10000.0f);

                                for (int r=0;r<rows;++r) {
                                    std::copy_n(
                                        x.data()+size_t(r)*dim,
                                        dim,
                                        storage.data()+
                                            size_t(r)*stride);

                                    for (int axis=0;
                                         axis<3;++axis) {

                                        int p=
                                            (step*997+r*43+
                                             axis*17)%capacity;

                                        if (step==0) p=0;
                                        if (step==3)
                                            p=capacity-1;

                                        if (mask&(1<<axis))
                                            p+=capacity;

                                        pos[size_t(r)*3+axis]=p;
                                    }
                                }

                                if (!norm.execute(
                                        x,normalized))
                                    return 1;

                                bool ok=cap>0
                                    ? table.execute_imrope_fallback(
                                        normalized,pos,ref)
                                    : rope.execute_imrope(
                                        normalized,pos,ref);

                                if (!ok) return 1;

                                if (!fused.execute(
                                        storage,pos,out))
                                    return 1;

                                ++local_runs;

                                for (size_t i=0;i<n;++i) {
                                    const double err=
                                        std::abs(
                                            double(out[i])-ref[i]);

                                    const double tol=
                                        1e-5+
                                        5e-6*std::abs(ref[i]);

                                    if (!std::isfinite(out[i]) ||
                                        err>tol) {

                                        std::cerr
                                            <<"NUMERIC_FAIL"
                                            <<" type="<<int(type)
                                            <<" dim="<<dim
                                            <<" rows="<<rows
                                            <<" stride="<<stride
                                            <<" capacity="<<cap
                                            <<" mask="<<mask
                                            <<" error="<<err<<"\n";

                                        return 1;
                                    }

                                    max_error=
                                        std::max(max_error,err);

                                    ++values;
                                }

                                if (stride==dim) {
                                    auto alias=storage;

                                    if (!fused.execute(
                                            alias,pos,alias) ||
                                        std::memcmp(
                                            alias.data(),
                                            out.data(),
                                            n*sizeof(float)))
                                        return 1;

                                    ++aliases;
                                    ++local_runs;
                                }

                                ++cases;
                            }
                        }

                        auto invalid=pos;
                        invalid[0]=-1;

                        if (fused.execute(
                                storage,invalid,out))
                            return 1;

                        if (fused.execute(
                                storage,
                                std::span<const int32_t>{},
                                out))
                            return 1;

                        if (fused.execute(
                                std::span<const float>{},
                                pos,out))
                            return 1;

                        if (fused.execute(
                                storage,pos,
                                std::span<float>{}))
                            return 1;

                        if (fused.initialize(
                                dim,rows,stride,
                                epsilon,sc,gamma,cap))
                            return 1;

                        if (fused.executions()!=local_runs ||
                            fused.table_uploads()!=
                                size_t(cap>0))
                            return 1;

                        std::cout
                            <<"CONFIG=PASS"
                            <<" type="<<int(type)
                            <<" dim="<<dim
                            <<" rows="<<rows
                            <<" stride="<<stride
                            <<" capacity="<<cap
                            <<" runs="<<local_runs<<"\n";
                    }
                }
            }
        }
    }

    RopeScaling sc;
    std::vector<float> gamma(128,1.0f);

    FusedNormRope invalid;

    if (invalid.initialize(
            64,1,64,epsilon,sc,gamma,0) ||
        invalid.initialize(
            128,0,128,epsilon,sc,gamma,0) ||
        invalid.initialize(
            128,1,127,epsilon,sc,gamma,0) ||
        invalid.initialize(
            128,1,128,-1.0f,sc,gamma,0) ||
        invalid.initialize(
            128,1,128,epsilon,sc,gamma,-1) ||
        invalid.initialize(
            128,1,128,epsilon,sc,
            std::span<const float>{},0))
        return 1;

    if (cases!=5760 || aliases!=1152)
        return 1;

    std::cout
        <<"CASES="<<cases<<"\n"
        <<"VERIFIED_VALUES="<<values<<"\n"
        <<"HOST_ALIAS_CASES="<<aliases<<"\n"
        <<"MAX_ABSOLUTE_ERROR="<<max_error<<"\n"
        <<"ANALYTICAL_MODE=PASS\n"
        <<"TABLE_FALLBACK_MODE=PASS\n"
        <<"PERSISTENT_GRAPH=PASS\n"
        <<"TABLE_UPLOAD_COUNTER=PASS\n"
        <<"INVALID_ARGUMENTS=PASS\n"
        <<"HOST_ALIAS=BYTE_EXACT\n"
        <<"FUSED_RUNTIME_NUMERICAL=PASS\n";

    return 0;
}
