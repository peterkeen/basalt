// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Three kernels:
//
//   norm : R' = R + bo_prev * 2 sigmoid(inj_prev / hc) into R_out (when apply),  rs[c] = rsqrt(mean(R'[c]^2) + eps)
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs (on the fly)
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo)
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kFusedGrMaxT;
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_WARPS = 4;     // 4 warps = 128 threads, 2 rows/warp = 8 rows/CTA
constexpr int DOWN_THREADS = DOWN_WARPS * 32;
constexpr int DOWN_TILE = 512;    // 512 floats = 32 lanes * 16 bytes (1 uint4) = 16 scale groups
constexpr int UP_THREADS = 256;

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    bool apply;
    float eps;
};

__device__ __forceinline__ const float* src_of(const Hc8Gr& p, int t) { return p.apply ? p.R_out[t] : p.R[t]; }
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// one CTA per (stream, token)
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    pdl_wait();
    __shared__ float red[32];
    const int n = p.n;
    const float4* r4 = reinterpret_cast<const float4*>(p.R[t] + (size_t) c * n);
    float4* out4 = p.apply ? reinterpret_cast<float4*>(p.R_out[t] + (size_t) c * n) : nullptr;
    const float4* bo4 = p.apply ? reinterpret_cast<const float4*>(p.bo[t]) : nullptr;
    float w = 0.0f;
    if (p.apply) w = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
    float ss = 0.0f;
    const int n4 = n >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 v = __ldg(r4 + i);
        if (p.apply) {
            const float4 b = __ldg(bo4 + i);
            v.x = fmaf(b.x, w, v.x);
            v.y = fmaf(b.y, w, v.y);
            v.z = fmaf(b.z, w, v.z);
            v.w = fmaf(b.w, w, v.w);
            out4[i] = v;
        }
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < (int) (blockDim.x >> 5); ++k) s += red[k];
        p.rs[t][c] = rsqrtf(s / (float) n + p.eps);
    }
}
__global__ void __launch_bounds__(256) hc8_norm_kernel(Hc8Gr p) { hc8_norm(p, blockIdx.x, blockIdx.y); }

// Unpack 4 int8s scaled by `sc` ONCE, then accumulate across all NT tokens.
template <int NT, bool EXACT>
__device__ __forceinline__ void acc4_s8_tokens(uint32_t w, float sc, const float* __restrict__ sbase, int stride,
                                               int off, int T, float (&acc)[NT]) {
    const float f0 = s8(w, 0) * sc;
    const float f1 = s8(w, 1) * sc;
    const float f2 = s8(w, 2) * sc;
    const float f3 = s8(w, 3) * sc;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (EXACT || t < T) {
            const float4 x = *reinterpret_cast<const float4*>(sbase + t * stride + off);
            acc[t] = fmaf(f0, x.x, fmaf(f1, x.y, fmaf(f2, x.z, fmaf(f3, x.w, acc[t]))));
        }
    }
}

// 8 output rows per 128-thread CTA (2 rows/warp), staging 512-float tiles of xn = R*w_norm*rs in shared memory.
// Unpacks each int8 weight ONCE and multiplies by its block scale ONCE across all NT tokens.
template <int NT, bool EXACT>
__global__ void __launch_bounds__(DOWN_THREADS) hc8_down_warp_kernel(Hc8Gr p) {
    pdl_wait();
    __shared__ __align__(16) float sx[NT * DOWN_TILE];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nrows = p.lr + p.ninj;
    const int r0 = (blockIdx.x * DOWN_WARPS + warp) * 2;
    const bool has0 = r0 < nrows;
    const bool has1 = (r0 + 1) < nrows;
    const int D = p.n * p.hc;

    const int8_t* q0 = nullptr;
    const uint16_t* s0 = nullptr;
    const int8_t* q1 = nullptr;
    const uint16_t* s1 = nullptr;
    if (has0) {
        q0 = r0 < p.lr ? (p.qd + (size_t) r0 * D) : (p.qi + (size_t) (r0 - p.lr) * D);
        s0 = r0 < p.lr ? (p.sd + (size_t) r0 * p.sd_row) : (p.si + (size_t) (r0 - p.lr) * p.si_row);
    }
    if (has1) {
        const int r1 = r0 + 1;
        q1 = r1 < p.lr ? (p.qd + (size_t) r1 * D) : (p.qi + (size_t) (r1 - p.lr) * D);
        s1 = r1 < p.lr ? (p.sd + (size_t) r1 * p.sd_row) : (p.si + (size_t) (r1 - p.lr) * p.si_row);
    }

    float acc0[NT], acc1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (int col0 = 0; col0 < D; col0 += DOWN_TILE) {
        const int tile_len = min(DOWN_TILE, D - col0);
        const int tile_f4 = tile_len >> 2;
        if (tid < tile_f4) {
            const int off = col0 + tid * 4;
            const int c = off / p.n;
            const float4 wn = __ldg(reinterpret_cast<const float4*>(p.w_norm + off));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (EXACT || t < p.T) {
                    const float rs = p.rs[t][c];
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(src_of(p, t) + off));
                    *reinterpret_cast<float4*>(sx + t * DOWN_TILE + tid * 4) =
                        make_float4(xv.x * wn.x * rs, xv.y * wn.y * rs, xv.z * wn.z * rs, xv.w * wn.w * rs);
                }
            }
        }
        __syncthreads();
        const int off16 = lane * 16;
        if (off16 < tile_len && has0) {
            const int g = (col0 + off16) >> 5;
            const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(q0 + col0 + off16));
            const float sc0 = f16f(__ldg(s0 + g));
            acc4_s8_tokens<NT, EXACT>(w0.x, sc0, sx, DOWN_TILE, off16 + 0, p.T, acc0);
            acc4_s8_tokens<NT, EXACT>(w0.y, sc0, sx, DOWN_TILE, off16 + 4, p.T, acc0);
            acc4_s8_tokens<NT, EXACT>(w0.z, sc0, sx, DOWN_TILE, off16 + 8, p.T, acc0);
            acc4_s8_tokens<NT, EXACT>(w0.w, sc0, sx, DOWN_TILE, off16 + 12, p.T, acc0);
            if (has1) {
                const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(q1 + col0 + off16));
                const float sc1 = f16f(__ldg(s1 + g));
                acc4_s8_tokens<NT, EXACT>(w1.x, sc1, sx, DOWN_TILE, off16 + 0, p.T, acc1);
                acc4_s8_tokens<NT, EXACT>(w1.y, sc1, sx, DOWN_TILE, off16 + 4, p.T, acc1);
                acc4_s8_tokens<NT, EXACT>(w1.z, sc1, sx, DOWN_TILE, off16 + 8, p.T, acc1);
                acc4_s8_tokens<NT, EXACT>(w1.w, sc1, sx, DOWN_TILE, off16 + 12, p.T, acc1);
            }
        }
        __syncthreads();
    }
    if (!has0) return;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (EXACT || t < p.T) {
            float v0 = acc0[t];
            float v1 = has1 ? acc1[t] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                if (has1) v1 += __shfl_xor_sync(0xffffffffu, v1, o);
            }
            if (lane == 0) {
                if (r0 < p.lr) {
                    const float x = v0 / (float) p.hc;
                    p.lo[t][r0] = x / (1.0f + expf(-x));
                } else {
                    p.inj_out[t][r0 - p.lr] = v0;
                }
                if (has1) {
                    const int r1 = r0 + 1;
                    if (r1 < p.lr) {
                        const float x = v1 / (float) p.hc;
                        p.lo[t][r1] = x / (1.0f + expf(-x));
                    } else {
                        p.inj_out[t][r1 - p.lr] = v1;
                    }
                }
            }
        }
    }
}

// 16-lane sub-warp per output column d (2 columns/warp, 16 columns/block), unpacking int8 weights ONCE across NT.
template <int NT, bool EXACT>
__global__ void __launch_bounds__(UP_THREADS) hc8_up_kernel(Hc8Gr p) {
    pdl_wait();
    __shared__ __align__(16) float slo[NT * MAX_LR];
    const int lr = p.lr;
    const int total = p.T * lr;
    for (int i = threadIdx.x; i < total; i += blockDim.x) slo[i] = p.lo[i / lr][i % lr];
    __syncthreads();
    const int sub = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int d = blockIdx.x * (UP_THREADS / 16) + sub;
    if (d >= p.n) return;
    const int n16 = lr >> 4;
    float part[MAX_HC][NT];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < NT; ++t) part[c][t] = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c < p.hc) {
            const size_t row = (size_t) c * p.n + d;
            const uint4* qr = reinterpret_cast<const uint4*>(p.qu + row * lr);
            const uint16_t* sr = p.su + row * p.su_row;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ch = lane + 16 * j;
                if (ch < n16) {
                    const uint4 w = __ldg(qr + ch);
                    const float sc = f16f(__ldg(sr + (ch >> 1)));
                    acc4_s8_tokens<NT, EXACT>(w.x, sc, slo, lr, ch * 16 + 0, p.T, part[c]);
                    acc4_s8_tokens<NT, EXACT>(w.y, sc, slo, lr, ch * 16 + 4, p.T, part[c]);
                    acc4_s8_tokens<NT, EXACT>(w.z, sc, slo, lr, ch * 16 + 8, p.T, part[c]);
                    acc4_s8_tokens<NT, EXACT>(w.w, sc, slo, lr, ch * 16 + 12, p.T, part[c]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (c < p.hc && (EXACT || t < p.T)) {
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) part[c][t] += __shfl_xor_sync(0xffffffffu, part[c][t], o);
            }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if ((EXACT || t < p.T) && lane == t) {
            const float* src = src_of(p, t);
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    const size_t i = (size_t) c * p.n + d;
                    const float xn = src[i] * p.w_norm[i] * p.rs[t][c];
                    m = fmaf(xn, 1.0f / (1.0f + expf(-part[c][t])), m);
                }
            }
            p.mixed[t][d] = m / (float) p.hc;
        }
    }
}

}  // namespace

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream) {
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            basalt::log::error("basalt", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        basalt::log::error("basalt", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(hc8_norm_kernel, dim3((unsigned) hc, (unsigned) n_tok), dim3(256), 0, st, p);
    const unsigned down_grid = (unsigned) ((p.lr + p.ninj + DOWN_WARPS * 2 - 1) / (DOWN_WARPS * 2));
    const unsigned up_grid = (unsigned) ((n_embd + UP_THREADS / 16 - 1) / (UP_THREADS / 16));
    switch (n_tok) {
        case 1:
            launch_pdl(hc8_down_warp_kernel<1, true>, dim3(down_grid), dim3(DOWN_THREADS), 0, st, p);
            launch_pdl(hc8_up_kernel<1, true>, dim3(up_grid), dim3(UP_THREADS), 0, st, p);
            break;
        case 2:
            launch_pdl(hc8_down_warp_kernel<2, true>, dim3(down_grid), dim3(DOWN_THREADS), 0, st, p);
            launch_pdl(hc8_up_kernel<2, true>, dim3(up_grid), dim3(UP_THREADS), 0, st, p);
            break;
        case 3:
            launch_pdl(hc8_down_warp_kernel<3, true>, dim3(down_grid), dim3(DOWN_THREADS), 0, st, p);
            launch_pdl(hc8_up_kernel<3, true>, dim3(up_grid), dim3(UP_THREADS), 0, st, p);
            break;
        case 4:
            launch_pdl(hc8_down_warp_kernel<4, true>, dim3(down_grid), dim3(DOWN_THREADS), 0, st, p);
            launch_pdl(hc8_up_kernel<4, true>, dim3(up_grid), dim3(UP_THREADS), 0, st, p);
            break;
        default:
            launch_pdl(hc8_down_warp_kernel<MT, false>, dim3(down_grid), dim3(DOWN_THREADS), 0, st, p);
            launch_pdl(hc8_up_kernel<MT, false>, dim3(up_grid), dim3(UP_THREADS), 0, st, p);
            break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
