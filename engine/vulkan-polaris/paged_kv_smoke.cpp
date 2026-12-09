#include "runtime.hpp"
#include "strata_paged_kv.hpp"
#include "ggml.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <stdexcept>
#include <memory>

using namespace strata::vulkan;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    try {
        constexpr int D = 256;
        constexpr int H = 24;
        constexpr int HK = 2;
        constexpr int P = 4;
        constexpr int CELLS = 8192;
        constexpr int PAGES = CELLS / P;
        constexpr int ROWS = CELLS * HK;
        constexpr int WIDTH = 2051;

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

        auto* k0 = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F16, D, ROWS);
        auto* v0 = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F16, D, ROWS);

        const size_t rb = D * sizeof(ggml_fp16_t);

        auto* k = ggml_view_3d(
            ctx, k0, D, ROWS-P, HK, rb, P*rb, 0);
        auto* v = ggml_view_3d(
            ctx, v0, D, ROWS-P, HK, rb, P*rb, 0);

        auto* q = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32, D, 1, H, 1);
        auto* ids = ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, WIDTH, 1);
        auto* mask = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F16, WIDTH, 1, 1, 1);

        auto* page_table = ggml_new_tensor_1d(
            ctx, GGML_TYPE_I32, PAGES);

        auto* qsa_step = ggml_new_tensor_1d(
            ctx, GGML_TYPE_I32, 4);

        auto* out = ggml_flash_attn_ext_rows(
            ctx, q, k, v, mask, ids,
            1.0f / std::sqrt(float(D)), 0.0f, 0.0f);

        strata_paged_kv::attach(
            out, page_table, qsa_step);

        ggml_prec_set_acc(out, GGML_PREC_F32);

        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);

        Buffer buffer(
            ggml_backend_alloc_ctx_tensors(
                ctx, backend.get()),
            ggml_backend_buffer_free);

        require(bool(buffer), "GPU allocation failed");

        require(
            ggml_backend_supports_op(backend.get(), out),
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

        ggml_backend_tensor_set(
            k0, keys.data(), 0, keys.size()*2);
        ggml_backend_tensor_set(
            v0, vals.data(), 0, vals.size()*2);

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
                    ggml_backend_graph_compute(
                        backend.get(), graph)
                        == GGML_STATUS_SUCCESS,
                    "GPU graph failed");

                synchronize(backend.get());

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
                                * ggml_fp16_to_fp32(
                                    keys[size_t(row)*D+d]);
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
                                * ggml_fp16_to_fp32(
                                    vals[size_t(row)*D+d]);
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
                ggml_backend_graph_compute(backend.get(), graph)
                    == GGML_STATUS_SUCCESS,
                "Negative test graph failed");

            synchronize(backend.get());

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

                        expected = ggml_fp16_to_fp32(
                            vals[size_t(row)*D+d]);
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

        std::vector<ggml_fp16_t> readback(ROWS*D);

        ggml_backend_tensor_get(
            k0, readback.data(), 0, readback.size()*2);
        require(readback == keys, "K pool modified");

        ggml_backend_tensor_get(
            v0, readback.data(), 0, readback.size()*2);
        require(readback == vals, "V pool modified");

        require(cases == 104, "Unexpected case count");
        require(checked == 638976, "Unexpected value count");

        std::cout
            << "PAGED_KV_CASES=" << cases << '\n'
            << "VERIFIED_VALUES=" << checked << '\n'
            << "MAX_ABS_ERROR=" << max_error << '\n'
            << "EXPLICIT_KV_UPLOADS=2\n"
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
