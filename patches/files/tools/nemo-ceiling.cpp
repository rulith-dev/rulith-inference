// Model-free gfx1151 prompt microbenchmarks. Run with graphs disabled.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define HIP_OK(x) CHECK((x) == hipSuccess)

constexpr int tokens = 2048;
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

// Eight waves. Each lane supplies one row of A and one column of B, duplicated in the two half waves.
template<int bm, int bn, int wm>
static __global__ void gemm(const _Float16 * a, const _Float16 * b, float * dst, int m, int k) {
#if defined(__gfx1151__)
    constexpr int wn = bn * (bm/wm) / 8;
    constexpr int stride = 40;
    __shared__ __align__(16) _Float16 tile[bm+bn][stride];
    const int t = threadIdx.x;
    const int row = blockIdx.x*bm;
    const int col = blockIdx.y*bn;
    const int i = (t/32 % (bm/wm))*wm + t%16;
    const int j = (t/32 / (bm/wm))*wn;
    v8f acc[wm/16][wn/16] = {};
    for (int p = 0; p < k; p += 32) {
#pragma unroll
        for (int l = t; l < (bm + bn)*4; l += 256) {
            const int r = l/4;
            const int off = l%4*8;
            const auto * src = r < bm ? a + (row+r)*k : b + (col+r-bm)*k;
            *(uint4 *) &tile[r][off] = r < bm && row+r >= m ? make_uint4(0,0,0,0) : *(const uint4 *) (src+p+off);
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 32; q += 16) {
#pragma unroll
            for (int x = 0; x < wm/16; ++x) {
                v16h av;
                __builtin_memcpy(&av, &tile[i+x*16][q], sizeof(av));
#pragma unroll
                for (int y = 0; y < wn/16; ++y) {
                    v16h bv;
                    __builtin_memcpy(&bv, &tile[bm+j+y*16+t%16][q], sizeof(bv));
                    acc[x][y] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bv, av, acc[x][y]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int x = 0; x < wm/16; ++x) {
        if (row+i+x*16 < m) {
#pragma unroll
            for (int y = 0; y < wn/16; ++y) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    dst[(col+j+y*16+2*l+(t/16)%2)*m+row+i+x*16] = acc[x][y][l];
                }
            }
        }
    }
#endif
}

template<int op>
static __global__ void stream_probe(const uint4 * a, uint4 * b) {
    const int tid = blockIdx.x*blockDim.x + threadIdx.x;
    uint4 sum = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = tid + i*blockDim.x*gridDim.x;
        if (op == 0) {
            uint4 v = a[p];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        } else {
            b[p] = op == 1 ? make_uint4(p,p+1,p+2,p+3) : a[p];
        }
    }
    if (op == 0) {
        const unsigned v = sum.x ^ sum.y ^ sum.z ^ sum.w;
        unsigned s = v;
        for (int i = 16; i; i /= 2) {
            s += __shfl_down(s, i);
        }
        if (tid%32 == 0) {
            ((unsigned *) b)[tid/32] = s;
        }
    }
}

template<class F>
static double time_ms(F launch) {
    launch();
    HIP_OK(hipDeviceSynchronize());
    double samples[5];
    for (double & sample : samples) {
        auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) { launch(); }
        HIP_OK(hipGetLastError());
        HIP_OK(hipDeviceSynchronize());
        sample = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count()/4;
    }
    std::sort(samples, samples+5);
    return samples[2];
}

static const char * kernel_filter = nullptr;
static const char * shape_filter = nullptr;
static int reported = 0;

static bool selected(const char * shape, const char * name) {
    return (!kernel_filter || !strcmp(kernel_filter, name)) && (!shape_filter || !strcmp(shape_filter, shape));
}

static void report(const char * shape, const char * name, double ms, double flops, double bytes, const char * tile = "-") {
    ++reported;
    printf("%s,%s,%.7f,%.7f,%.7f,%s\n", shape, name, ms, flops/1e9/ms, bytes/1e6/ms, tile);
    fflush(stdout);
}

static void bandwidth() {
    constexpr int size = 256*1024*1024;
    constexpr int grid = size/sizeof(uint4)/256/8;
    uint4 * a;
    uint4 * b;
    HIP_OK(hipMalloc(&a, size));
    HIP_OK(hipMalloc(&b, size));
    HIP_OK(hipMemset(a, 37, size));
    if (selected("stream", "read")) report("stream", "read", time_ms([&] { stream_probe<0><<<grid,256>>>(a,b); }), 0, size);
    if (selected("stream", "write")) report("stream", "write", time_ms([&] { stream_probe<1><<<grid,256>>>(a,b); }), 0, size);
    if (selected("stream", "copy")) report("stream", "copy", time_ms([&] { stream_probe<2><<<grid,256>>>(a,b); }), 0, 2*size);
    HIP_OK(hipFree(a));
    HIP_OK(hipFree(b));
}

static void plain(hipblasHandle_t blas, const char * shape, int m, int k) {
    float * a;
    float * b;
    float * d;
    HIP_OK(hipMalloc(&a, 4*std::max(128,m)*k));
    HIP_OK(hipMalloc(&b, 4*tokens*k));
    HIP_OK(hipMalloc(&d, 4*m*tokens));
    const double flops = 2.0*m*k*tokens;
    const double n = (m+tokens)*k;
    // Exact binary fractions make all tiles easy to check.
    std::vector<float> init(std::max(m,tokens)*k);
    for (size_t i = 0; i < init.size(); ++i) { init[i] = float(1+(i/k)%7)/128; }
    HIP_OK(hipMemcpy(a, init.data(), 4*m*k, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(b, init.data(), 4*tokens*k, hipMemcpyHostToDevice));
    auto check = [&] {
        for (int p : {0, m+3, (tokens-1)*m-1, tokens*m-1}) {
            float v;
            HIP_OK(hipMemcpy(&v, d+p, sizeof(v), hipMemcpyDeviceToHost));
            CHECK(v == k*init[(p%m)*k]*init[(p/m)*k]);
        }
    };
    const float one = 1, zero = 0;
    if (selected(shape, "f32")) {
        double ms = time_ms([&] {
            CHECK(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, m, tokens, k, &one, a,k,b,k,&zero,d,m) == HIPBLAS_STATUS_SUCCESS);
        });
        check();
        report(shape,"f32",ms,flops,4*(n+m*tokens),"hipBLAS");
    }
    if (!selected(shape, "wmma16")) {
        HIP_OK(hipFree(a));
        HIP_OK(hipFree(b));
        HIP_OK(hipFree(d));
        return;
    }
    std::vector<_Float16> halfs(init.begin(), init.end());
    HIP_OK(hipMemcpy(a, halfs.data(), 2*m*k, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(b, halfs.data(), 2*tokens*k, hipMemcpyHostToDevice));
    double best = 1e9;
    const char * winner = nullptr;
    auto trial = [&](const char * tile, auto launch) {
        HIP_OK(hipMemset(d, 0xff, 4*m*tokens));
        double elapsed = time_ms(launch);
        check();
        if (elapsed < best) { best = elapsed; winner = tile; }
    };
    auto * x = (_Float16 *) a;
    auto * y = (_Float16 *) b;
    trial("64x128", [&] { gemm<64,128,32><<<dim3((m+63)/64,16),256>>>(x,y,d,m,k); });
    trial("128x128", [&] { gemm<128,128,32><<<dim3((m+127)/128,16),256>>>(x,y,d,m,k); });
    trial("128x256", [&] { gemm<128,256,64><<<dim3((m+127)/128,8),256>>>(x,y,d,m,k); });
    report(shape,"wmma16",best,flops,2*n+4*m*tokens,winner);
    HIP_OK(hipFree(a));
    HIP_OK(hipFree(b));
    HIP_OK(hipFree(d));
}

static bool check_only = false;

static bool enabled(const char * name) {
    return !getenv(name) || atoi(getenv(name)) != 0;
}

static std::vector<int32_t> routes(bool skew) {
    std::vector<int32_t> picks(tokens*10);
    uint32_t rnd = 8;
    int counts[512] = {};
    for (int t = 0; t < tokens; ++t) {
        rnd = 1664525u*rnd + 1013904223u;
        auto begin = picks.begin() + 10*t;
        for (int l = 0; l < 10; ++l) {
            int e = ((rnd >> 16) + l*((rnd & 511) | 1)) & 511;
            if (skew) {
                // Three tiers. Draw without replacement within each token.
                do {
                    rnd ^= rnd << 13;
                    rnd ^= rnd >> 17;
                    rnd ^= rnd << 5;
                    const int tier = rnd >> 24;
                    e = tier < 90 ? rnd%64 : tier < 180 ? 64 + rnd%128 : 192 + rnd%320;
                } while (std::find(begin, begin+l, e) != begin+l);
            }
            begin[l] = e;
            ++counts[e];
        }
    }
    std::sort(counts, counts+512);
    int tiles = 0, cols = 0, short_cols = 0;
    for (int n : counts) {
        tiles += (n+63)/64;
        short_cols += 16*((n+15)/16);
        cols += 64*(n/64) + (n%64 == 0 ? 0 : n%64 <= 48 ? 48 : 64);
    }
    fprintf(stderr, "routes %s min=%d median=%d p90=%d max=%d tiles=%d columns48_64=%d columns16_64=%d\n",
            skew ? "skew" : "uniform", counts[0], counts[256], counts[460], counts[511], tiles, cols, short_cols);
    return picks;
}

struct test_graph {
    ggml_backend_t backend;
    ggml_context * ctx;
    ggml_cgraph * graph;
    std::vector<std::pair<const char *, ggml_tensor *>> extra;

    explicit test_graph(ggml_backend_t backend) : backend(backend) {
        ctx = ggml_init({2*1024*1024, nullptr, true});
        graph = ggml_new_graph(ctx);
    }
    ggml_tensor * f(int a, int b, int c=1, int d=1) {
        return ggml_new_tensor_4d(ctx,GGML_TYPE_F32,a,b,c,d);
    }
    void run(ggml_tensor * out, const char * shape, const char * name, double flops, double bytes,
             ggml_tensor * ids = nullptr, ggml_tensor * padded_q = nullptr, ggml_tensor * decay = nullptr) {
        if (!selected(shape, name)) {
            ggml_free(ctx);
            return;
        }
        ggml_build_forward_expand(graph,out);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx,backend);
        CHECK(buf);
        ggml_backend_buffer_clear(buf,0);
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx,t)) {
            if (t->op != GGML_OP_NONE || t == ids) { continue; }
            const int block = (int) ggml_type_size(t->type);
            std::vector<uint8_t> chunk(block*65536);
            for (int i = 0; i < 65536; ++i) {
                auto * p = &chunk[i*block];
                if (t->type == GGML_TYPE_I32) {
                    const int32_t zero = 0;
                    memcpy(p, &zero, 4);
                } else if (t->type == GGML_TYPE_F32) {
                    const float v = t == decay ? -0.01f : (i%19-8)*0.001f;
                    memcpy(p,&v,4);
                } else if (t->type == GGML_TYPE_F16) {
                    uint16_t v = 0x2000 + i%512;
                    memcpy(p,&v,2);
                } else if (t->type == GGML_TYPE_BF16) {
                    uint16_t v = 0x3c00 + i%128;
                    memcpy(p,&v,2);
                } else {
                    for (int j = 0; j < block; ++j) { p[j] = uint8_t(17*i+37*j); }
                    if (t->type == GGML_TYPE_MXFP4) { p[0] = 119+i%3; }
                    else { CHECK(t->type == GGML_TYPE_Q8_0); p[0] = 0; p[1] = 0x1c; }
                }
            }
            // Repeating the same chunk can hide a swap of two expert matrices or token rows.
            uint32_t seed = 1218;
            for (size_t off = 0; off < ggml_nbytes(t); off += chunk.size()) {
                if (check_only && ids) {
                    for (int i = 0; i < 65536; ++i) {
                        seed = 1664525u*seed + 1013904223u;
                        if (t->type == GGML_TYPE_MXFP4) {
                            chunk[i*block + 1] = uint8_t(seed >> 24);
                        } else {
                            CHECK(t->type == GGML_TYPE_F32);
                            const float v = float(int(seed >> 9) - (1 << 22))*0x1p-25f;
                            memcpy(&chunk[i*block], &v, 4);
                        }
                    }
                }
                ggml_backend_tensor_set(t,chunk.data(),off,std::min(chunk.size(),ggml_nbytes(t)-off));
            }
        }
        if (!strcmp(name, "norm-order")) {
            // The first two squares differ by one ulp if the compiler contracts the first instead of the second.
            auto * pre = out->src[0]->src[0];
            std::vector<float> x(ggml_nelements(pre->src[0]), 0.0f);
            std::vector<float> w(ggml_nelements(pre->src[1]), 1.0f);
            std::vector<float> scale(3072, 1.0f);
            uint32_t seed = 1218;
            for (size_t i = 3*3072; i < x.size(); ++i) {
                seed = 1664525u*seed + 1013904223u;
                x[i] = float(int(seed >> 9) - (1 << 22))*0x1p-21f;
            }
            x[0] = 0x1.8e291cp+0f;
            x[1024] = 0x1.f8457ep+0f;
            x[2048] = 0x1.129fep-2f;
            ggml_backend_tensor_set(pre->src[0], x.data(), 0, x.size()*4);
            ggml_backend_tensor_set(pre->src[1], w.data(), 0, w.size()*4);
            ggml_backend_tensor_set(out->src[1], scale.data(), 0, scale.size()*4);
        }
        if (out->op == GGML_OP_FLASH_ATTN_EXT && out->src[0]->ne[1] == tokens) {
            std::vector<uint16_t> mask(tokens*tokens);
            for (int j = 0; j < tokens; ++j) {
                std::fill(mask.begin()+j*tokens+j+1,mask.begin()+(j+1)*tokens,uint16_t(0xfc00));
            }
            ggml_backend_tensor_set(out->src[3],mask.data(),0,ggml_nbytes(out->src[3]));
        }
        if (ids) {
            auto picks = routes(strcmp(name, "mmq-mxfp4") != 0);
            ggml_backend_tensor_set(ids,picks.data(),0,ggml_nbytes(ids));
        }
        if (padded_q) {
            std::vector<float> q(ggml_nelements(padded_q)), g(ggml_nelements(decay));
            for (int i = 0; i < 3*tokens; ++i) {
                for (int j = 0; j < 24; ++j) {
                    g[i*24+j] = i%3 == 0 ? -0.01f : 0;
                    if (i%3 == 2) {
                        std::fill_n(&q[(i*24+j)*128],128,0.01f);
                    }
                }
            }
            ggml_backend_tensor_set(padded_q,q.data(),0,ggml_nbytes(padded_q));
            ggml_backend_tensor_set(decay,g.data(),0,ggml_nbytes(decay));
        }
        auto compute = [&] { CHECK(ggml_backend_graph_compute_async(backend,graph) == GGML_STATUS_SUCCESS); };
        double elapsed = 0;
        if (check_only) {
            compute();
            ggml_backend_synchronize(backend);
        } else {
            elapsed = time_ms(compute);
        }
        auto inspect = [&](const char * label, ggml_tensor * tensor) {
            CHECK(tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor));
            std::vector<float> sample(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, sample.data(), 0, ggml_nbytes(tensor));
            uint64_t hash = 14695981039346656037ULL;
            for (float v : sample) {
                CHECK(std::isfinite(v));
                if (check_only) {
                    uint32_t bits;
                    memcpy(&bits, &v, 4);
                    hash = (hash ^ bits)*1099511628211ULL;
                }
            }
            if (check_only) {
                ++reported;
                printf("%s %s %016llx\n", shape, label, (unsigned long long) hash);
                fflush(stdout);
            }
        };
        inspect(name, out);
        for (auto & item : extra) {
            inspect(item.first, item.second);
        }
        if (!check_only) {
            report(shape, name, elapsed, flops, bytes);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};

static void products(ggml_backend_t backend, hipblasHandle_t blas, bool mmb) {
    const int shapes[][2] = {{3072,3072},{3072,1536},{3072,4096},{3072,768},{3072,12288},
        {9216,3072},{4608,3072},{4096,3072},{1536,3072},{12288,3072},{512,3072},{768,3072},
        {24,3072},{72,3072},{128,3072},{256,3072},{768,4096},{4096,768}};
    for (auto & dims : shapes) {
        const int m = dims[0], k = dims[1];
        char shape[64];
        snprintf(shape,sizeof(shape),"%dx%dx%d",m,k,tokens);
        if (!mmb && !check_only && (selected(shape, "f32") || selected(shape, "wmma16"))) {
            plain(blas,shape,m,k);
        }
        for (auto type : { GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
            if (check_only) { break; }
            if (type == GGML_TYPE_BF16 && !mmb) { continue; }
            if (type == GGML_TYPE_F32 && (mmb || m != 512)) { continue; }
            test_graph g(backend);
            auto * w = ggml_new_tensor_2d(g.ctx,type,k,m);
            auto * x = g.f(k,tokens);
            auto * y = ggml_mul_mat(g.ctx,w,x);
            const char * name = type == GGML_TYPE_F32 ? "router" : type == GGML_TYPE_BF16 ? "mmb-bf16" : mmb ? "mmb-q8" : "mmq-q8";
            g.run(y,shape,name,2.0*m*k*tokens,ggml_nbytes(w)+ggml_nbytes(x)+ggml_nbytes(y));
        }
        if (!mmb && ((k == 4096 && m == 768) || (k == 768 && m == 4096))) {
            for (const char * variant : {"mmq-mxfp4", "mmq-skew", "experts", "up-act"}) {
                const bool paired = !strcmp(variant, "experts");
                const bool act = !strcmp(variant, "up-act");
                if ((paired || act) && m != 4096) { continue; }
                if (!selected(shape, variant) || (act && !check_only)) { continue; }
                test_graph g(backend);
                auto * w = ggml_new_tensor_3d(g.ctx,GGML_TYPE_MXFP4,k,m,512);
                auto * x = g.f(k,m == 768 ? 10 : 1,tokens);
                auto * ids = ggml_new_tensor_2d(g.ctx,GGML_TYPE_I32,10,tokens);
                auto * y = ggml_mul_mat_id(g.ctx,w,x,ids);
                double bytes = ggml_nbytes(w) + ggml_nbytes(x) + ggml_nbytes(ids);
                if (act || paired) {
                    y = ggml_sqr(g.ctx, ggml_relu(g.ctx, ggml_scale(g.ctx, ggml_tanh(g.ctx, ggml_scale(g.ctx, y, 1.0f/16)), 16)));
                }
                if (paired) {
                    auto * down = ggml_new_tensor_3d(g.ctx, GGML_TYPE_MXFP4, m, k, 512);
                    y = ggml_mul_mat_id(g.ctx, down, y, ids);
                    bytes += ggml_nbytes(down);
                }
                g.run(y, shape, variant, (paired ? 40.0 : 20.0)*m*k*tokens, bytes + ggml_nbytes(y), ids);
            }
        }
    }
}

static void conv_layout(ggml_backend_t backend, int t, const char * shape) {
    test_graph g(backend);
    auto * qk = ggml_concat(g.ctx, g.f(3072,t), g.f(9216,t), 0);
    auto * input = ggml_concat(g.ctx, qk, g.f(4608,t), 0);
    auto * state = g.f(3,16896);
    auto * history = ggml_concat(g.ctx, state, ggml_transpose(g.ctx, input), 0);
    auto * tail = ggml_view_2d(g.ctx, history, 3, 16896, history->nb[1], t*sizeof(float));
    auto * cache = g.f(3,16896);
    ggml_build_forward_expand(g.graph, ggml_cpy(g.ctx, tail, cache));
    auto * mixed = ggml_silu(g.ctx, ggml_ssm_conv(g.ctx, history, g.f(4,16896)));
    auto part = [&](int offset, int width, int steps) {
        return ggml_view_4d(g.ctx, mixed, width, 24, steps, t, width*4, width*24*4, mixed->nb[1], offset*4);
    };
    auto norm = [&](ggml_tensor * x) {
        return ggml_scale(g.ctx, ggml_rms_norm(g.ctx, x, 1e-6f/128), 1.0f/sqrtf(128));
    };
    auto * q = ggml_pad_ext(g.ctx, norm(part(0,128,1)), 0,0,0,0,2,0,0,0);
    auto * k = norm(part(3072,128,3));
    auto * v = ggml_pad(g.ctx, part(12288,64,3), 64,0,0,0);
    ggml_build_forward_expand(g.graph, ggml_reshape_3d(g.ctx, q, 128,24,3*t));
    ggml_build_forward_expand(g.graph, ggml_reshape_3d(g.ctx, k, 128,24,3*t));
    g.extra = {{"layout-q", q}, {"layout-k", k}, {"conv-tail", cache}};
    g.run(v, shape, "conv-layout", (8.0*16896 + 4.0*12288)*t,
            4.0*(16896*(t+10) + 3*9216*t));
}

static void short_checks(ggml_backend_t backend) {
    for (int t : {1, 2, 3, 4}) {
        char shape[48];
        snprintf(shape, sizeof(shape), "3072x3x%d", t);
        test_graph g(backend);
        auto * x = g.f(3072,3,t);
        auto * w = g.f(3,1);
        auto * mix = g.f(3,3);
        ggml_tensor * comb;
        if (t == 1 && enabled("NEMO_HC_DIRECT")) {
            comb = ggml_transpose(g.ctx, mix);
        } else if (t > 1 && enabled("NEMO_HC_BATCH")) {
            w = ggml_view_2d(g.ctx, w, 3,1,0,0);
            w->ne[1] = t;
            comb = ggml_view_3d(g.ctx, mix, 3,3,1,4,0,0);
            comb->nb[0] = 12;
            comb->ne[2] = t;
        } else {
            w = ggml_repeat_4d(g.ctx, w, 3,t,1,1);
            comb = ggml_repeat_4d(g.ctx, ggml_cont(g.ctx, ggml_transpose(g.ctx, mix)), 3,3,t,1);
        }
        auto * pre = ggml_dsv4_hc_pre(g.ctx, x, w);
        auto * norm = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, pre, 1e-5f), g.f(3072,1));
        ggml_build_forward_expand(g.graph, norm);
        g.extra = {{"short-norm", norm}};
        g.run(ggml_dsv4_hc_post(g.ctx, norm, x, w, comb), shape, "short-post", 0,0);

        test_graph h(backend);
        constexpr int d = 128*128*24;
        auto * cache = h.f(d,t);
        auto * row = ggml_new_tensor_1d(h.ctx, GGML_TYPE_I32, 1);
        auto * gather = ggml_get_rows(h.ctx, cache, row);
        gather->op_params[0] = 0x53474950;
        auto * state = ggml_reshape_3d(h.ctx, gather, 128,128,24);
        auto * pad = ggml_pad_ext(h.ctx, h.f(128,24,1,t), 0,0,0,0,2,0,0,0);
        auto * q = ggml_reshape_3d(h.ctx, pad, 128,24,3*t);
        auto * decay = ggml_reshape_3d(h.ctx, ggml_pad(h.ctx, h.f(24,1,t), 0,2,0,0), 1,24,3*t);
        auto * net = ggml_gated_delta_net(h.ctx, q, h.f(128,24,3*t), h.f(128,24,3*t),
                decay, h.f(1,24,3*t), state, 3*(t-1)+1);
        net->op_params[5] = 3;
        auto * scores = ggml_view_1d(h.ctx, net, 3*t*3072, 0);
        auto * snapshots = ggml_view_3d(h.ctx, net, d,1,t, d*4,3*d*4,3*t*3072*4);
        auto * slots = ggml_view_3d(h.ctx, cache, d,1,t, d*4,d*4,0);
        ggml_build_forward_expand(h.graph, ggml_cpy(h.ctx, snapshots, slots));
        h.extra = {{"gdp-cache", cache}};
        h.run(scores, shape, "gdp-short", 0,0);

        if (t == 1) { continue; }
        test_graph a(backend);
        auto * query = a.f(256,t,16);
        auto * key = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 256,tokens);
        auto * value = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 256,tokens);
        auto * mask = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, tokens,t);
        ggml_tensor * out = nullptr;
        const bool batch = enabled("NEMO_VERIFY_FA");
        for (int i = 0; i < t; i += batch ? t : 1) {
            auto * qi = batch ? query : ggml_cont(a.ctx, ggml_view_3d(a.ctx, query, 256,1,16, query->nb[1],query->nb[2],i*query->nb[1]));
            auto * mi = batch ? mask : ggml_view_2d(a.ctx, mask, tokens,1,mask->nb[1],i*mask->nb[1]);
            auto * fa = ggml_flash_attn_ext(a.ctx, qi, key, value, mi, 1.0f/16, 0,0);
            fa->op_params[6] = batch;
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            out = out ? ggml_concat(a.ctx, out, fa, 2) : fa;
        }
        snprintf(shape, sizeof(shape), "256x16x%d", t);
        a.run(out, shape, "fa-verify", 0,0);
    }
}

static void streaming_ops(ggml_backend_t backend) {
    const double n = 3072.0*tokens;
    conv_layout(backend, tokens, "16896x2048");
    if (check_only) {
        short_checks(backend);
        for (int rows : {4, 23, 2048}) {
            test_graph order(backend);
            auto * pre = ggml_dsv4_hc_pre(order.ctx, order.f(3072,3,rows), order.f(3,rows));
            auto * norm = ggml_mul(order.ctx, ggml_rms_norm(order.ctx, pre, 1e-5f), order.f(3072,1));
            char shape[48];
            snprintf(shape, sizeof(shape), "3072x3x%d", rows);
            order.run(norm, shape, "norm-order", 0,0);
        }
        conv_layout(backend, 129, "16896x129");
        conv_layout(backend, 4, "16896x4");
        test_graph p(backend);
        auto * x = p.f(3072,tokens);
        auto proj = [&](int m) { return ggml_mul_mat(p.ctx,ggml_new_tensor_2d(p.ctx,GGML_TYPE_Q8_0,3072,m),x); };
        auto * qk = ggml_concat(p.ctx,proj(3072),proj(9216),0);
        p.run(ggml_concat(p.ctx,qk,proj(4608),0),"16896x2048","qkv",0,0);
        test_graph g(backend);
        auto * pad = ggml_pad_ext(g.ctx,g.f(128,24,1,tokens),0,0,0,0,2,0,0,0);
        auto * q = ggml_reshape_3d(g.ctx,pad,128,24,3*tokens);
        auto * decay = g.f(1,24,3*tokens);
        auto * y = ggml_gated_delta_net(g.ctx,q,g.f(128,24,3*tokens),g.f(128,24,3*tokens),
                decay,g.f(1,24,3*tokens),g.f(128,128,24),1);
        y->op_params[5] = 3;
        g.run(y,"128x24x6144","gdp-padded",0,0,nullptr,nullptr,decay);
    }
    {
        test_graph g(backend);
        auto * q = g.f(256,tokens,16);
        auto * k = ggml_new_tensor_2d(g.ctx,GGML_TYPE_F16,256,tokens);
        auto * v = ggml_new_tensor_2d(g.ctx,GGML_TYPE_F16,256,tokens);
        auto * mask = ggml_new_tensor_2d(g.ctx,GGML_TYPE_F16,tokens,tokens);
        auto * y = ggml_flash_attn_ext(g.ctx,q,k,v,mask,1.0f/16,0,0);
        g.run(y,"256x16x2048","fa-causal",16.0*4*256*tokens*(tokens+1)/2,
                ggml_nbytes(q)+ggml_nbytes(k)+ggml_nbytes(v)+ggml_nbytes(mask)+ggml_nbytes(y));
    }
    for (int m : {12288,16896}) {
        test_graph g(backend);
        int prefix = m == 12288 ? 3072 : 12288;
        auto * y = ggml_concat(g.ctx,g.f(prefix,tokens),g.f(m-prefix,tokens),0);
        g.run(y,m == 12288 ? "12288x2048" : "16896x2048","concat",0,2*ggml_nbytes(y));
    }
    {
        test_graph g(backend);
        auto * y = ggml_add(g.ctx,g.f(3072,tokens),g.f(3072,tokens));
        g.run(y,"3072x2048","add",n,12*n);
    }
    for (bool value : {false,true}) {
        test_graph g(backend);
        auto * x = g.f(value ? 64 : 128,24,value ? 3 : 1,tokens);
        auto * y = value ? ggml_pad(g.ctx,x,64,0,0,0) : ggml_pad_ext(g.ctx,x,0,0,0,0,2,0,0,0);
        g.run(y,"128x24x3x2048",value ? "pad-v" : "pad-q",0,ggml_nbytes(x)+ggml_nbytes(y));
    }
    {
        test_graph g(backend);
        auto * x = g.f(4096,10,tokens);
        auto * y = ggml_sqr(g.ctx,ggml_relu(g.ctx,ggml_scale(g.ctx,ggml_tanh(g.ctx,ggml_scale(g.ctx,x,1.0f/16)),16)));
        g.run(y,"4096x10x2048","cap-relu2",3.0*ggml_nelements(x),2*ggml_nbytes(x));
    }
    for (int op = 0; op < 3; ++op) {
        test_graph g(backend);
        auto * x = g.f(3072,3,tokens);
        auto * p = g.f(3,tokens);
        if (op == 2) {
            auto * y = ggml_dsv4_hc_post(g.ctx,g.f(3072,tokens),x,p,g.f(3,3,tokens));
            g.run(y,"3072x3x2048","post",21*n,28*n+48*tokens);
        } else {
            auto * y = ggml_dsv4_hc_pre(g.ctx,x,p);
            if (op == 1) { y = ggml_mul(g.ctx,ggml_rms_norm(g.ctx,y,1e-5f),g.f(3072,1)); }
            g.run(y,"3072x3x2048",op ? "pre-norm" : "pre",(op ? 10 : 6)*n,16*n+12*tokens+op*3072*4);
        }
    }
    for (int steps : {1,3}) {
        test_graph g(backend);
        auto * x = g.f(128,24,steps,tokens);
        g.run(ggml_rms_norm(g.ctx,x,1e-6f),steps == 1 ? "128x24x2048" : "128x24x3x2048","rms",3*n*steps,8*n*steps);
    }
    {
        test_graph g(backend);
        auto * x = g.f(3072,tokens);
        g.run(ggml_mul(g.ctx,ggml_rms_norm(g.ctx,x,1e-5f),g.f(3072,1)),"3072x2048","rms-mul",4*n,8*n+4*3072);
    }
    {
        test_graph g(backend);
        auto * y = ggml_silu(g.ctx,ggml_ssm_conv(g.ctx,g.f(tokens+3,16896),g.f(4,16896)));
        g.run(y,"16896x2048","conv-silu",8.0*16896*tokens,4.0*16896*(2*tokens+7));
    }
    {
        test_graph g(backend);
        auto * q = g.f(128,24,3*tokens);
        auto * decay = g.f(1,24,3*tokens);
        auto * y = ggml_gated_delta_net(g.ctx,q,g.f(128,24,3*tokens),g.f(128,24,3*tokens),
                decay,g.f(1,24,3*tokens),g.f(128,128,24),1);
        y->op_params[5] = 3;
        g.run(y,"128x24x6144","gdp-r16",6.0*128*128*24*3*tokens,
                4.0*(24*3*tokens*(4*128+2)+2*24*128*128),nullptr,q,decay);
    }
}

int main(int argc, char ** argv) {
    bool mmb = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "mmb")) { mmb = true; }
        else if (!strcmp(argv[i], "check")) { check_only = true; }
        else if (!strcmp(argv[i], "--kernel") && i+1 < argc) { kernel_filter = argv[++i]; }
        else if (!strcmp(argv[i], "--shape") && i+1 < argc) { shape_filter = argv[++i]; }
        else { CHECK(false); }
    }
    if (kernel_filter && !strncmp(kernel_filter, "mmb-", 4)) {
        mmb = true;
    }
    CHECK(!mmb || !check_only);
    if (mmb) {
        CHECK(getenv("LLAMA_MMB") && atoi(getenv("LLAMA_MMB")) == 1);
        CHECK(getenv("LLAMA_MMB_BF16W") && atoi(getenv("LLAMA_MMB_BF16W")) == 1);
    }
    hipDeviceProp_t props;
    HIP_OK(hipGetDeviceProperties(&props,0));
    CHECK(strncmp(props.gcnArchName,"gfx1151",7) == 0 && props.warpSize == 32);
    auto backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    hipblasHandle_t blas;
    CHECK(hipblasCreate(&blas) == HIPBLAS_STATUS_SUCCESS);
    if (!mmb && !check_only && (selected("stream", "read") || selected("stream", "write") || selected("stream", "copy"))) {
        bandwidth();
    }
    products(backend,blas,mmb);
    if (!mmb) { streaming_ops(backend); }
    CHECK(hipblasDestroy(blas) == HIPBLAS_STATUS_SUCCESS);
    ggml_backend_free(backend);
    CHECK(reported > 0);
}
