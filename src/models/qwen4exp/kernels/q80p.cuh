// src/models/qwen4exp/kernels/q80p.cuh - the bit-plane layout of a Q8_0 head row (include/basalt/models/qwen4exp/kernels/q80_vhead.hpp).
//
// A row of KB blocks (n_in = KB * 32: 2560 -> 80, 2048 -> 64) keeps its KB * 34 bytes:
//   [0,       KB*2)  : KB fp16 scales
//   [KB*2,    KB*10) : bits 6..7 of u = q + 128 (8 B/block; word h, quarters 2h and 2h+1)
//   [KB*10,   KB*26) : bits 2..5 of u = q + 128 (16 B/block; word p, quarter p)
//   [KB*26,   KB*34) : bits 0..1 of u = q + 128 (8 B/block; word h, quarters 2h and 2h+1)
// Placing top2 right after scales keeps BOTH the 2-bit draft screen ([0, KB*10)) and the 6-bit verify screen
// ([0, KB*26)) contiguous (and 128-byte aligned for KB = 64).
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace basalt::kernels::q80p {

template <int KB>
struct Layout {
    static constexpr int kBlocks = KB;
    static constexpr int kRowBytes = KB * 34;
    static constexpr int kScales = 0;
    static constexpr int kTop = KB * 2;
    static constexpr int kNib = KB * 10;
    static constexpr int kLow = KB * 26;
    static constexpr int kTopBytes = kNib;      // scales + bits 6..7
    static constexpr int kScreenBytes = kLow;   // scales + bits 2..7
};

constexpr int kBlocks = Layout<80>::kBlocks;
constexpr int kRowBytes = Layout<80>::kRowBytes;
constexpr int kScales = Layout<80>::kScales;
constexpr int kTop = Layout<80>::kTop;
constexpr int kNib = Layout<80>::kNib;
constexpr int kLow = Layout<80>::kLow;
constexpr int kScreenBytes = Layout<80>::kScreenBytes;

// The screen's codes of quarter p: u >> 2 for values 8p..8p+3 (h0) and 8p+4..8p+7 (h1), one per byte (0..63).
__device__ __forceinline__ void hi6(uint32_t nib, uint32_t top, int p, uint32_t& h0, uint32_t& h1) {
    const int s = 4 * (p & 1);
    h0 = (nib & 0x0F0F0F0Fu) | (((top >> s) & 0x03030303u) << 4);
    h1 = ((nib >> 4) & 0x0F0F0F0Fu) | (((top >> (s + 2)) & 0x03030303u) << 4);
}

// The Q8_0 words of quarter p (values 8p..8p+3 and 8p+4..8p+7), as the Q8_0 row holds them.
__device__ __forceinline__ void codes(uint32_t nib, uint32_t top, uint32_t low, int p, int& v0, int& v1) {
    uint32_t h0, h1;
    hi6(nib, top, p, h0, h1);
    const int s = 4 * (p & 1);
    v0 = (int) (((h0 << 2) | ((low >> s) & 0x03030303u)) ^ 0x80808080u);
    v1 = (int) (((h1 << 2) | ((low >> (s + 2)) & 0x03030303u)) ^ 0x80808080u);
}

// The raw words of one (row, block, quarter) and the block's scale.
struct Quarter {
    uint32_t nib, top, low;
    float d;
};
template <bool Stream, int KB = 80>
__device__ __forceinline__ Quarter load_quarter(const uint8_t* __restrict__ row, int kb, int p) {
    using L = Layout<KB>;
    const uint32_t* n = reinterpret_cast<const uint32_t*>(row + L::kNib + kb * 16) + p;
    const uint32_t* t = reinterpret_cast<const uint32_t*>(row + L::kTop + kb * 8) + (p >> 1);
    const uint32_t* l = reinterpret_cast<const uint32_t*>(row + L::kLow + kb * 8) + (p >> 1);
    const half* d = reinterpret_cast<const half*>(row + L::kScales) + kb;
    Quarter q;
    if constexpr (Stream) {
        q.nib = __ldcs(n); q.top = __ldcs(t); q.low = __ldcs(l); q.d = __half2float(__ldcs(d));
    } else {
        q.nib = __ldg(n); q.top = __ldg(t); q.low = __ldg(l); q.d = __half2float(__ldg(d));
    }
    return q;
}

// The 32 codes of block b of a plane row, as int8.
template <int KB = 80>
__device__ __forceinline__ void block_codes(const uint8_t* __restrict__ row, int b, int8_t (&q)[32], float& d) {
    using L = Layout<KB>;
    d = __half2float(reinterpret_cast<const half*>(row + L::kScales)[b]);
    for (int p = 0; p < 4; ++p) {
        const uint32_t nib = reinterpret_cast<const uint32_t*>(row + L::kNib + b * 16)[p];
        const uint32_t top = reinterpret_cast<const uint32_t*>(row + L::kTop + b * 8)[p >> 1];
        const uint32_t low = reinterpret_cast<const uint32_t*>(row + L::kLow + b * 8)[p >> 1];
        int v0, v1;
        codes(nib, top, low, p, v0, v1);
        for (int j = 0; j < 4; ++j) {
            q[8 * p + j] = (int8_t) (v0 >> (8 * j));
            q[8 * p + 4 + j] = (int8_t) (v1 >> (8 * j));
        }
    }
}

}  // namespace basalt::kernels::q80p
