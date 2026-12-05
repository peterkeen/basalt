// src/kernels/cuda/expert_requant.cu - warp-parallel GPU requantization of Q8_0 experts into Q5_K/Q5_1 or Q5_K/Q8_0.
#include "basalt/kernels/expert_requant.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "basalt/ggml/ggml.h"
#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_min_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Warp-parallel port of ggml's make_qkx2_quants(32, 31, ..., rmin=-0.5f, rdelta=0.1f, nstep=15, use_mad=false).
// Each lane holds one element `x` and importance weight `w`. Returns (scale, the_min) in lane 0 (all lanes match).
__device__ __forceinline__ void warp_qkx2_q5k(float x, float w, float& out_scale, float& out_min) {
    float mn = warp_min_f(x);
    const float mx = warp_max_f(x);
    const float sum_w = warp_sum_f(w);
    const float sum_x = warp_sum_f(w * x);
    if (mn > 0.0f) mn = 0.0f;
    if (mx == mn) {
        out_scale = 0.0f;
        out_min = -mn;
        return;
    }
    const float span = mx - mn;
    float iscale = 31.0f / span;
    float scale = 1.0f / iscale;
    float best_err;
    {
        const float l = fminf(31.0f, fmaxf(0.0f, rintf(iscale * (x - mn))));
        const float diff = scale * l + mn - x;
        best_err = warp_sum_f(w * diff * diff);
    }
    float best_scale = scale;
    float best_min = mn;
#pragma unroll 1
    for (int is = 0; is <= 15; ++is) {
        const float isc = (30.5f + 0.1f * (float) is) / span;
        const float l = fminf(31.0f, fmaxf(0.0f, rintf(isc * (x - mn))));
        const float wl = w * l;
        const float sum_l = warp_sum_f(wl);
        const float sum_l2 = warp_sum_f(wl * l);
        const float sum_xl = warp_sum_f(wl * x);
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            const float diff = this_scale * l + this_min - x;
            const float cur_err = warp_sum_f(w * diff * diff);
            if (cur_err < best_err) {
                best_err = cur_err;
                best_scale = this_scale;
                best_min = this_min;
            }
        }
    }
    out_scale = best_scale;
    out_min = -best_min;
}

// 1 block (256 threads = 8 warps) converts 8 block_q8_0 (256 values) -> 1 block_q5_K.
__global__ void __launch_bounds__(256, 4)
q8_0_to_q5_k_kernel(const block_q8_0* __restrict__ src, block_q5_K* __restrict__ dst, int64_t n_sb) {
    const int64_t sb = (int64_t) blockIdx.x;
    if (sb >= n_sb) return;
    const int tid = (int) threadIdx.x;
    const int j = tid >> 5;
    const int l = tid & 31;

    const block_q8_0* b = src + sb * 8 + j;
    const float x = __half2float(b->d) * (float) b->qs[l];
    const float sum_x2 = warp_sum_f(x * x);
    const float av_x = sqrtf(sum_x2 * (1.0f / 32.0f));
    const float w = av_x + fabsf(x);

    float sc_j = 0.0f, mn_j = 0.0f;
    warp_qkx2_q5k(x, w, sc_j, mn_j);

    __shared__ float s_sc[8];
    __shared__ float s_mn[8];
    __shared__ float s_d[8];
    __shared__ float s_dm[8];
    __shared__ uint8_t s_L[256];

    if (l == 0) {
        s_sc[j] = sc_j;
        s_mn[j] = mn_j;
    }
    __syncthreads();

    block_q5_K* out = dst + sb;
    if (tid == 0) {
        float max_scale = 0.0f, max_min = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (s_sc[k] > max_scale) max_scale = s_sc[k];
            if (s_mn[k] > max_min) max_min = s_mn[k];
        }
        const float inv_s = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        const float inv_m = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        uint8_t ls[8], lm[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int qs = (int) rintf(inv_s * s_sc[k]);
            int qm = (int) rintf(inv_m * s_mn[k]);
            ls[k] = (uint8_t) (qs < 0 ? 0 : qs > 63 ? 63 : qs);
            lm[k] = (uint8_t) (qm < 0 ? 0 : qm > 63 ? 63 : qm);
        }
        uint8_t sc_bytes[12];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sc_bytes[k] = ls[k];
            sc_bytes[k + 4] = lm[k];
        }
#pragma unroll
        for (int k = 4; k < 8; ++k) {
            sc_bytes[k + 4] = (uint8_t) ((ls[k] & 0xFu) | ((lm[k] & 0xFu) << 4));
            sc_bytes[k - 4] |= (uint8_t) ((ls[k] >> 4) << 6);
            sc_bytes[k] |= (uint8_t) ((lm[k] >> 4) << 6);
        }
#pragma unroll
        for (int k = 0; k < 12; ++k) out->scales[k] = sc_bytes[k];
        const __half hd = __float2half_rn(max_scale * (1.0f / 63.0f));
        const __half hdm = __float2half_rn(max_min * (1.0f / 63.0f));
        out->dm = __halves2half2(hd, hdm);
        const float fd = __half2float(hd);
        const float fdm = __half2float(hdm);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_d[k] = fd * (float) ls[k];
            s_dm[k] = fdm * (float) lm[k];
        }
    }
    __syncthreads();

    const float dj = s_d[j];
    int q = 0;
    if (dj > 0.0f) {
        q = (int) rintf((x + s_dm[j]) / dj);
        q = q < 0 ? 0 : q > 31 ? 31 : q;
    }
    s_L[tid] = (uint8_t) q;
    __syncthreads();

    if (tid < 128) {
        const int pair = tid >> 5;
        const int idx = tid & 31;
        const uint8_t l1 = s_L[pair * 64 + idx];
        const uint8_t l2 = s_L[pair * 64 + 32 + idx];
        out->qs[pair * 32 + idx] = (uint8_t) ((l1 & 15u) | ((l2 & 15u) << 4));
    }
    if (tid < 32) {
        uint8_t qh = 0u;
#pragma unroll
        for (int k = 0; k < 8; ++k) qh |= (uint8_t) (((s_L[k * 32 + tid] >> 4) & 1u) << k);
        out->qh[tid] = qh;
    }
}

// 1 warp (32 lanes) converts 1 block_q8_0 (32 values) -> 1 block_q5_1. 8 warps per block.
__global__ void __launch_bounds__(256, 4)
q8_0_to_q5_1_kernel(const block_q8_0* __restrict__ src, block_q5_1* __restrict__ dst, int64_t n_blk) {
    const int64_t b = ((int64_t) blockIdx.x << 3) + (threadIdx.x >> 5);
    if (b >= n_blk) return;
    const int l = (int) (threadIdx.x & 31);
    const block_q8_0* sb = src + b;
    const float x = __half2float(sb->d) * (float) sb->qs[l];
    const float mn = warp_min_f(x);
    const float mx = warp_max_f(x);
    const float d = (mx - mn) * (1.0f / 31.0f);
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int xi = (int) floorf((x - mn) * id + 0.5f);
    xi = xi < 0 ? 0 : xi > 31 ? 31 : xi;
    const uint32_t qh = __ballot_sync(0xffffffffu, (xi & 16) != 0);
    const int hi_nib = __shfl_down_sync(0xffffffffu, xi & 15, 16);
    block_q5_1* out = dst + b;
    if (l < 16) out->qs[l] = (uint8_t) ((xi & 15) | (hi_nib << 4));
    if (l == 0) {
        out->dm = __halves2half2(__float2half_rn(d), __float2half_rn(mn));
        out->qh[0] = (uint8_t) (qh & 0xFFu);
        out->qh[1] = (uint8_t) ((qh >> 8) & 0xFFu);
        out->qh[2] = (uint8_t) ((qh >> 16) & 0xFFu);
        out->qh[3] = (uint8_t) ((qh >> 24) & 0xFFu);
    }
}

}  // namespace

bool q8_0_expert_requant(const void* src_dev, void* dst_dev, int64_t n_embd, int64_t n_ff,
                         int dst_gu_type, int dst_d_type, void* stream) {
    if (!src_dev || !dst_dev || n_embd <= 0 || n_ff <= 0 || (n_embd & 255) != 0 || (n_ff & 31) != 0) return false;
    if (dst_gu_type != GGML_TYPE_Q5_K || (dst_d_type != GGML_TYPE_Q5_1 && dst_d_type != GGML_TYPE_Q8_0)) return false;

    const cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* src = (const uint8_t*) src_dev;
    uint8_t* dst = (uint8_t*) dst_dev;

    // Gate + Up are contiguous: 2 * n_ff rows of n_embd values.
    const int64_t gu_elems = 2 * n_ff * n_embd;
    const int64_t gu_sb = gu_elems / 256;
    const size_t src_down_off = (size_t) (gu_elems / 32) * sizeof(block_q8_0);
    const size_t dst_down_off = (size_t) gu_sb * sizeof(block_q5_K);

    q8_0_to_q5_k_kernel<<<(unsigned) gu_sb, 256, 0, s>>>(
        (const block_q8_0*) src, (block_q5_K*) dst, gu_sb);
    if (cudaGetLastError() != cudaSuccess) return false;

    const int64_t d_blk = (n_embd * n_ff) / 32;
    if (dst_d_type == GGML_TYPE_Q5_1) {
        const unsigned grid_d = (unsigned) ((d_blk + 7) / 8);
        q8_0_to_q5_1_kernel<<<grid_d, 256, 0, s>>>(
            (const block_q8_0*) (src + src_down_off), (block_q5_1*) (dst + dst_down_off), d_blk);
        return cudaGetLastError() == cudaSuccess;
    }
    return cudaMemcpyAsync(dst + dst_down_off, src + src_down_off, (size_t) d_blk * sizeof(block_q8_0),
                           cudaMemcpyDeviceToDevice, s) == cudaSuccess;
}

}  // namespace basalt::kernels
