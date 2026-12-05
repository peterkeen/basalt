#include "basalt/models/qwen4exp/kernels/bf16_quant.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__global__ void bf16_to_q8_0_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t* s = src + b * 32;
    float x[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        x[i] = bf16_to_f32(s[i]);
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const __half hd = __float2half_rn(amax / 127.0f);
    const float d = __half2float(hd);
    const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
    uint8_t* out = dst + b * 34;
    const uint16_t hu = __half_as_ushort(hd);
    out[0] = static_cast<uint8_t>(hu & 0xFFu);
    out[1] = static_cast<uint8_t>((hu >> 8) & 0xFFu);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float q = d > 0.0f ? fminf(fmaxf(rintf(x[i] * inv_d), -127.0f), 127.0f) : 0.0f;
        out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

__global__ void bf16_to_q5_0_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t n_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t* s = src + b * 32;
    float x[32];
    float amax = 0.0f;
    float max_val = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        x[i] = bf16_to_f32(s[i]);
        const float ax = fabsf(x[i]);
        if (ax > amax) {
            amax = ax;
            max_val = x[i];
        }
    }
    const __half hd = __float2half_rn(max_val / -16.0f);
    const float d = __half2float(hd);
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* out = dst + b * 22;
    const uint16_t hu = __half_as_ushort(hd);
    out[0] = static_cast<uint8_t>(hu & 0xFFu);
    out[1] = static_cast<uint8_t>((hu >> 8) & 0xFFu);
    uint32_t qh = 0u;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int xi0 = max(0, min(31, static_cast<int>(floorf(x[j] * id + 16.5f))));
        const int xi1 = max(0, min(31, static_cast<int>(floorf(x[j + 16] * id + 16.5f))));
        out[6 + j] = static_cast<uint8_t>((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
        qh |= static_cast<uint32_t>((xi0 >> 4) & 1) << j;
        qh |= static_cast<uint32_t>((xi1 >> 4) & 1) << (j + 16);
    }
    out[2] = static_cast<uint8_t>(qh & 0xFFu);
    out[3] = static_cast<uint8_t>((qh >> 8) & 0xFFu);
    out[4] = static_cast<uint8_t>((qh >> 16) & 0xFFu);
    out[5] = static_cast<uint8_t>((qh >> 24) & 0xFFu);
}

}  // namespace

bool bf16_to_q8_0(const uint16_t* src_dev, void* dst_dev, int64_t n_elems, void* stream) {
    if (!src_dev || !dst_dev || n_elems < 0 || (n_elems & 31) != 0) return false;
    if (n_elems == 0) return true;
    const int64_t n_blocks = n_elems / 32;
    const unsigned grid = static_cast<unsigned>((n_blocks + 255) / 256);
    bf16_to_q8_0_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_dev, static_cast<uint8_t*>(dst_dev), n_blocks);
    return cudaGetLastError() == cudaSuccess;
}

bool bf16_to_q5_0(const uint16_t* src_dev, void* dst_dev, int64_t n_elems, void* stream) {
    if (!src_dev || !dst_dev || n_elems < 0 || (n_elems & 31) != 0) return false;
    if (n_elems == 0) return true;
    const int64_t n_blocks = n_elems / 32;
    const unsigned grid = static_cast<unsigned>((n_blocks + 255) / 256);
    bf16_to_q5_0_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_dev, static_cast<uint8_t*>(dst_dev), n_blocks);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace basalt::kernels
