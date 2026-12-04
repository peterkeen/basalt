// src/models/qwen4exp/kernels/q80_vhead.cu - see include/basalt/models/qwen4exp/kernels/q80_vhead.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q8_0 x q8_1 dot the exact rows repeat.
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "q80p.cuh"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int WARP = 32, WPB = 8;
constexpr int VHIST = 1024;        // bins per column of the block-maximum histogram
constexpr float VBIN = 8.0f;       // bins per logit unit, centred on zero
constexpr int kListCap = 1024;     // rows per block of the exact pass

constexpr int kTop1MaxBlocks = 256;
constexpr int kTop1PerWarp = 8;
constexpr int kTop1PerBlock = WPB * kTop1PerWarp;   // 64 candidates per screen block
constexpr int kTop1MaxCand = 128;                   // max candidates rescored exactly
constexpr float kTop1Delta = 8.0f;                  // 2-bit screen margin in logit units

struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34 && sizeof(Q81Block) == 36);

struct VScratch {   // the screen's last block clears the histogram and the counter for the next call
    unsigned hist[8][VHIST];
    float thr[8];
    unsigned done;
    unsigned lcnt[8], ldone;   // q80p_vhead_list's counts and arrivals, cleared by its last block
    unsigned fail;             // the share's input did not come (q80p_vhead_fetch), read by q80p_vhead_list
};

// The split's link (host memory both cards map, q80p_vhead_link_words words): the window's number (written by the
// host), then each card's words, a 64-byte line each, carrying the number of the window they belong to.
constexpr int kLinkSeq = 0;             // the host: this window
constexpr int kLinkIn = 16;             // CUDA0: the window whose input is in the input block
constexpr int kLinkPub = 32;            // CUDA0: the window whose thresholds follow (words 33..40)
constexpr int kLinkDone = 48;           // the peer: the window whose list is in the list block (bit 31: it gave up)
constexpr int kLinkErr = 56;            // CUDA0: the window whose share did not answer
constexpr int kLinkWords = 64;
constexpr unsigned kLinkFail = 0x80000000u;
constexpr unsigned long long kPubWaitNs = 2000000ull;     // a share waits this long for CUDA0's thresholds
constexpr unsigned long long kLinkWaitNs = 200000000ull;  // either card waits this long for the other's input or list
__device__ __forceinline__ unsigned long long dm_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// q80p_vhead_list's host block: the columns' counts, then per column n_out (row, logit bits) pairs
constexpr int kListHead = 16;   // words before the pairs
__host__ __device__ inline size_t list_bytes(int n_out) { return (size_t) kListHead * 4 + (size_t) 8 * n_out * 8; }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// The warp's sums of v[0..M) (M a power of two, 2..16), scattered: lane L ends with the sum of v[(L / (32 / M)) % M].
template <int M>
__device__ __forceinline__ float sum_scatter(float (&v)[M], int lane) {
#pragma unroll
    for (int h = M / 2; h >= 1; h /= 2) {
        const int mask = 32 * h / M;
        const bool up = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const float send = up ? v[i] : v[i + h];
            v[i] = (up ? v[i + h] : v[i]) + __shfl_xor_sync(0xffffffff, send, mask);
        }
    }
    float r = v[0];
#pragma unroll
    for (int mask = 16 / M; mask >= 1; mask /= 2) r += __shfl_xor_sync(0xffffffff, r, mask);
    return r;
}

// ---- the layout

template <int KB>
__global__ void __launch_bounds__(KB) q80p_pack_kernel(uint8_t* __restrict__ w) {
    using L = q80p::Layout<KB>;
    uint8_t* row = w + (size_t) blockIdx.x * L::kRowBytes;
    const int b = threadIdx.x;
    const Q80Block* src = reinterpret_cast<const Q80Block*>(row) + b;
    const uint16_t d = *reinterpret_cast<const uint16_t*>(&src->d);
    uint8_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) u[i] = (uint8_t) src->qs[i] ^ 0x80u;
    __syncthreads();
    uint32_t nib[4], top[2], low[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t x = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x |= ((uint32_t) ((u[8 * p + j] >> 2) & 15u) | ((uint32_t) ((u[8 * p + 4 + j] >> 2) & 15u) << 4)) << (8 * j);
        nib[p] = x;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t t = 0, l = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v = u[16 * h + 4 * k + j];
                t |= (v >> 6) << (8 * j + 2 * k);
                l |= (v & 3u) << (8 * j + 2 * k);
            }
        top[h] = t;
        low[h] = l;
    }
    reinterpret_cast<uint16_t*>(row + L::kScales)[b] = d;
    reinterpret_cast<uint2*>(row + L::kTop)[b] = make_uint2(top[0], top[1]);
    reinterpret_cast<uint4*>(row + L::kNib)[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
    reinterpret_cast<uint2*>(row + L::kLow)[b] = make_uint2(low[0], low[1]);
}

template <int KB>
__global__ void __launch_bounds__(KB) q80p_unpack_kernel(uint8_t* __restrict__ w) {
    using L = q80p::Layout<KB>;
    uint8_t* row = w + (size_t) blockIdx.x * L::kRowBytes;
    const int b = threadIdx.x;
    int8_t q[32];
    float d;
    q80p::block_codes<KB>(row, b, q, d);
    const uint16_t dh = reinterpret_cast<const uint16_t*>(row + L::kScales)[b];
    __syncthreads();
    Q80Block* dst = reinterpret_cast<Q80Block*>(row) + b;
    *reinterpret_cast<uint16_t*>(&dst->d) = dh;
#pragma unroll
    for (int i = 0; i < 32; ++i) dst->qs[i] = q[i];
}

// ---- exact rows, native_mmvq's arithmetic

template <int KB> struct RowTraits;
template <> struct RowTraits<80> {
    static constexpr int kNch = 10;
    static constexpr int kPasses = 3;
    __device__ __forceinline__ static int kb_of(int lane, int c) {
        constexpr int off[10] = {0, 32, 64, 8, 40, 72, 16, 48, 24, 56};
        return (lane >> 2) + off[c];
    }
    __device__ __forceinline__ static int vt_of(int c) {
        constexpr int vt[10] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3};
        return vt[c];
    }
};
template <> struct RowTraits<64> {
    static constexpr int kNch = 8;
    static constexpr int kPasses = 2;
    __device__ __forceinline__ static int kb_of(int lane, int c) {
        constexpr int off[8] = {0, 32, 8, 40, 16, 48, 24, 56};
        return (lane >> 2) + off[c];
    }
    __device__ __forceinline__ static int vt_of(int c) {
        constexpr int vt[8] = {0, 0, 1, 1, 2, 2, 3, 3};
        return vt[c];
    }
};

template <int KB, bool Stream = false>
__device__ __forceinline__ void row_load(const uint8_t* __restrict__ row, int lane,
                                         q80p::Quarter (&r)[RowTraits<KB>::kNch]) {
    using RT = RowTraits<KB>;
#pragma unroll
    for (int c = 0; c < RT::kNch; ++c) r[c] = q80p::load_quarter<Stream, KB>(row, RT::kb_of(lane, c), lane & 3);
}

template <int KB, int NC>
__device__ __forceinline__ void row_dot(const q80p::Quarter (&r)[RowTraits<KB>::kNch], const int4* __restrict__ xe,
                                        int lane, float (&out)[NC]) {
    using RT = RowTraits<KB>;
    const int p = lane & 3;
    float s[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int j = 0; j < NC; ++j) s[v][j] = 0.0f;
#pragma unroll
    for (int c = 0; c < RT::kNch; ++c) {
        int v0, v1;
        q80p::codes(r[c].nib, r[c].top, r[c].low, p, v0, v1);
        const int kb = RT::kb_of(lane, c);
        const int vt = RT::vt_of(c);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int4 e = xe[((size_t) j * KB + kb) * 4 + p];
            int sumi = 0;
            sumi = DP4A(v0, e.x, sumi);
            sumi = DP4A(v1, e.y, sumi);
            s[vt][j] += r[c].d * __int_as_float(e.z) * float(sumi);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float t = s[0][j];
#pragma unroll
        for (int v = 1; v < 4; ++v) t += s[v][j];
        out[j] = warp_sum(t);
    }
}

template <int KB>
__device__ __forceinline__ void load_xe(const Q81Block* __restrict__ x, int ncols, int4* __restrict__ xe) {
    for (int i = threadIdx.x; i < ncols * KB * 4; i += blockDim.x) {
        const Q81Block* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
}

// The exact pass.
template <int KB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80p_rows_kernel(const uint8_t* __restrict__ w,
                                                               const Q81Block* __restrict__ x, float* __restrict__ y,
                                                               int n_out, int n_scr, int per_block,
                                                               const int* __restrict__ k,
                                                               const VScratch* __restrict__ vs) {
    using L = q80p::Layout<KB>;
    using RT = RowTraits<KB>;
    extern __shared__ __align__(16) int4 xe[];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * per_block, r1 = min(n_scr, r0 + per_block);
    const int keep = k != nullptr ? __ldg(k) : 0;
    q80p::Quarter cur[RT::kNch];
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        if (row0 < n_out) row_load<KB>(w + (size_t) row0 * L::kRowBytes, lane, cur);
        pdl_wait();
        load_xe<KB>(x, NC, xe);
        __syncthreads();
        for (int row = row0; row < n_out; row += stride) {
            q80p::Quarter nxt[RT::kNch];
            if (row + stride < n_out) row_load<KB>(w + (size_t) (row + stride) * L::kRowBytes, lane, nxt);
            float v[NC];
            row_dot<KB, NC>(cur, xe, lane, v);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * n_out + row] = v[j];
#pragma unroll
            for (int c = 0; c < RT::kNch; ++c) cur[c] = nxt[c];
        }
        return;
    }
    pdl_wait();
    load_xe<KB>(x, NC, xe);
    if (tid == 0) cnt = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += blockDim.x) {
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * n_out + r0 + i) < thr[j])) m |= 1u << j;
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | m << 16;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (warp < n) row_load<KB>(w + (size_t) (r0 + (int) (list[warp] & 0xffffu)) * L::kRowBytes, lane, cur);
    for (int i = warp; i < n; i += WPB) {
        q80p::Quarter nxt[RT::kNch];
        if (i + WPB < n) row_load<KB>(w + (size_t) (r0 + (int) (list[i + WPB] & 0xffffu)) * L::kRowBytes, lane, nxt);
        float v[NC];
        row_dot<KB, NC>(cur, xe, lane, v);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (16 + j)) & 1u)) y[(size_t) j * n_out + r] = v[j];
#pragma unroll
        for (int c = 0; c < RT::kNch; ++c) cur[c] = nxt[c];
    }
}

// ---- the 6-bit verify screen

template <int KB>
struct ScreenRow {
    uint4 nib[RowTraits<KB>::kPasses];
    uint2 top[RowTraits<KB>::kPasses];
    float d[RowTraits<KB>::kPasses];
};

template <int KB>
__device__ __forceinline__ void screen_load(const uint8_t* __restrict__ row, int lane, ScreenRow<KB>& r) {
    using L = q80p::Layout<KB>;
#pragma unroll
    for (int i = 0; i < RowTraits<KB>::kPasses; ++i) {
        const int b = lane + 32 * i;
        if (KB % 32 == 0 || b < KB) {
            r.nib[i] = __ldcs(reinterpret_cast<const uint4*>(row + L::kNib) + b);
            r.top[i] = __ldcs(reinterpret_cast<const uint2*>(row + L::kTop) + b);
            r.d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row + L::kScales) + b));
        }
    }
}

template <int KB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80p_screen_kernel(const uint8_t* __restrict__ w,
                                                                 const Q81Block* __restrict__ x, float* __restrict__ y,
                                                                 int n_out, int n_scr, const int* __restrict__ k,
                                                                 VScratch* __restrict__ vs, unsigned* pub,
                                                                 const unsigned* sub) {
    using L = q80p::Layout<KB>;
    __shared__ __align__(16) int4 sy[NC][2][KB];
    __shared__ __align__(16) float4 sc[NC][KB];
    __shared__ float wmax[WPB][NC];
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    ScreenRow<KB> cur;
    if (keep != 0 && row0 < n_scr) screen_load<KB>(w + (size_t) row0 * L::kRowBytes, lane, cur);
    pdl_wait();
    if (keep == 0) return;
    if (n_scr < n_out) {
        const int nr = n_out - n_scr;
        for (int i = blockIdx.x * blockDim.x + tid; i < NC * nr; i += gridDim.x * blockDim.x)
            y[(size_t) (i / nr) * n_out + n_scr + i % nr] = __int_as_float(0xff800000);
    }
    if (tid < NC) bad[tid] = 0;
    __syncthreads();
    for (int i = tid; i < NC * KB; i += blockDim.x) {
        const int j = i / KB, b = i % KB;
        const Q81Block* blk = x + (size_t) j * KB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8], sum = 0;
        unsigned sabs = 0u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = __ldg(q + t);
            sum = DP4A(v[t], 0x01010101, sum);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v[t]), 0x01010101u, sabs);
        }
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[j][0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[j][1][b] = make_int4(v[4], v[5], v[6], v[7]);
        sc[j][b] = make_float4(4.0f * d, -31.625f * (float) sum, 1.5f * d * (float) sabs, 0.0f);
        if ((__float_as_uint(d) & 0x7f800000u) == 0x7f800000u) bad[j] = 1;
    }
    __syncthreads();
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    for (int row = row0; row < n_scr; row += stride) {
        const int nrow = row + stride;
        ScreenRow<KB> nxt;
        if (nrow < n_scr) screen_load<KB>(w + (size_t) nrow * L::kRowBytes, lane, nxt);
        constexpr int P = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;
        float v[2 * P];
#pragma unroll
        for (int j = 0; j < 2 * P; ++j) v[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < RowTraits<KB>::kPasses; ++i) {
            const int b = lane + 32 * i;
            if (KB % 32 == 0 || b < KB) {
                const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
                const uint32_t tp[2] = {cur.top[i].x, cur.top[i].y};
                uint32_t h[8];
#pragma unroll
                for (int p = 0; p < 4; ++p) q80p::hi6(nb[p], tp[p >> 1], p, h[2 * p], h[2 * p + 1]);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a = sy[j][0][b], e = sy[j][1][b];
                    int u = 0;
                    u = DP4A((int) h[0], a.x, u);
                    u = DP4A((int) h[1], a.y, u);
                    u = DP4A((int) h[2], a.z, u);
                    u = DP4A((int) h[3], a.w, u);
                    u = DP4A((int) h[4], e.x, u);
                    u = DP4A((int) h[5], e.y, u);
                    u = DP4A((int) h[6], e.z, u);
                    u = DP4A((int) h[7], e.w, u);
                    const float4 f = sc[j][b];
                    v[j] = fmaf(cur.d[i] * f.x, (float) u + f.y, v[j]);
                    v[P + j] = fmaf(cur.d[i], f.z, v[P + j]);
                }
            }
        }
        const float cs = sum_scatter<2 * P>(v, lane);
        const float ws = __shfl_xor_sync(0xffffffff, cs, 16);
        const int col = (lane / (16 / P)) % P;
        const float m = fmaf(ws, 1.0625f, 1e-6f);
        if (lane < 16 && lane % (16 / P) == 0 && col < NC) y[(size_t) col * n_out + row] = cs + m;
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (col == j && lane < 16) lmax[j] = fmaxf(lmax[j], cs - m);
        cur = nxt;
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float m = lmax[j];
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (lane == 0) wmax[warp][j] = m;
    }
    __syncthreads();
    if (tid < NC && !bad[tid]) {
        float m = wmax[0][tid];
#pragma unroll
        for (int v = 1; v < WPB; ++v) m = fmaxf(m, wmax[v][tid]);
        if (m > __int_as_float(0xff800000)) {
            m = fminf(fmaxf(m, -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[tid][bin], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kQ80pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done = 0u;
    if (pub != nullptr) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            volatile unsigned* l = pub;
            for (int c = 0; c < NC; ++c) l[kLinkPub + 1 + c] = __float_as_uint(__ldcg(&vs->thr[c]));
            __threadfence_system();
            l[kLinkPub] = l[kLinkSeq];
            __threadfence_system();
        }
    }
    if (sub != nullptr && tid == 0) {
        __threadfence();
        const volatile unsigned* l = sub;
        const unsigned want = l[kLinkSeq];
        unsigned long long t0 = 0;
        for (unsigned i = 0;; ++i) {
            if (l[kLinkPub] == want) {
                __threadfence_system();
                const uint4* p = reinterpret_cast<const uint4*>(sub + kLinkPub);
                const uint4 a = __ldcv(p), b = __ldcv(p + 1), c3 = __ldcv(p + 2);
                const unsigned t[8] = {a.y, a.z, a.w, b.x, b.y, b.z, b.w, c3.x};
                for (int c = 0; c < NC; ++c) vs->thr[c] = fmaxf(__ldcg(&vs->thr[c]), __uint_as_float(t[c]));
                break;
            }
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kPubWaitNs) break;
            }
            __nanosleep(64);
        }
    }
}

// ---- zero-VRAM 2-bit draft top-1 (reads only [kScales | kTop], rescores top candidates exactly)

template <int KB>
struct Top1Row {
    uint2 top[RowTraits<KB>::kPasses];
    float d[RowTraits<KB>::kPasses];
};

template <int KB>
__device__ __forceinline__ void top1_load(const uint8_t* __restrict__ row, int lane, Top1Row<KB>& r) {
    using L = q80p::Layout<KB>;
#pragma unroll
    for (int i = 0; i < RowTraits<KB>::kPasses; ++i) {
        const int b = lane + 32 * i;
        if (KB % 32 == 0 || b < KB) {
            r.top[i] = __ldcs(reinterpret_cast<const uint2*>(row + L::kTop) + b);
            r.d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row + L::kScales) + b));
        }
    }
}

template <int KB>
__global__ void __launch_bounds__(WPB * WARP) q80p_top1_screen_kernel(const uint8_t* __restrict__ w,
                                                                      const Q81Block* __restrict__ x, int n_out,
                                                                      float2* __restrict__ cand,
                                                                      float2* __restrict__ part) {
    using L = q80p::Layout<KB>;
    __shared__ __align__(16) int4 sy[2][KB];
    __shared__ __align__(16) float2 sc[KB];   // {64 * d8, -1.5078125 * sum_q} -> 64*u - 96.5*sum_q
    __shared__ float2 wpart[WPB];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    Top1Row<KB> cur;
    if (row0 < n_out) top1_load<KB>(w + (size_t) row0 * L::kRowBytes, lane, cur);
    pdl_wait();
    for (int b = tid; b < KB; b += blockDim.x) {
        const Q81Block* blk = x + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8], sum = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = __ldg(q + t);
            sum = DP4A(v[t], 0x01010101, sum);
        }
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[1][b] = make_int4(v[4], v[5], v[6], v[7]);
        sc[b] = make_float2(64.0f * d, -1.5078125f * (float) sum);
    }
    __syncthreads();

    const float ninf = __int_as_float(0xff800000);
    float wmax = ninf, wsum = 0.0f;
    float tv[kTop1PerWarp];
    int tr[kTop1PerWarp];
#pragma unroll
    for (int k = 0; k < kTop1PerWarp; ++k) { tv[k] = ninf; tr[k] = 0x7fffffff; }

    for (int row = row0; row < n_out; row += stride) {
        const int nrow = row + stride;
        Top1Row<KB> nxt;
        if (nrow < n_out) top1_load<KB>(w + (size_t) nrow * L::kRowBytes, lane, nxt);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < RowTraits<KB>::kPasses; ++i) {
            const int b = lane + 32 * i;
            if (KB % 32 == 0 || b < KB) {
                const uint32_t t0 = cur.top[i].x, t1 = cur.top[i].y;
                const int4 a = sy[0][b], e = sy[1][b];
                int u = 0;
                u = DP4A((int) (t0 & 0x03030303u), a.x, u);
                u = DP4A((int) ((t0 >> 2) & 0x03030303u), a.y, u);
                u = DP4A((int) ((t0 >> 4) & 0x03030303u), a.z, u);
                u = DP4A((int) ((t0 >> 6) & 0x03030303u), a.w, u);
                u = DP4A((int) (t1 & 0x03030303u), e.x, u);
                u = DP4A((int) ((t1 >> 2) & 0x03030303u), e.y, u);
                u = DP4A((int) ((t1 >> 4) & 0x03030303u), e.z, u);
                u = DP4A((int) ((t1 >> 6) & 0x03030303u), e.w, u);
                const float2 f = sc[b];
                acc = fmaf(cur.d[i] * f.x, (float) u + f.y, acc);
            }
        }
        const float s = warp_sum(acc);
        if (lane == 0) {
            if (s > wmax) {
                wsum = (wmax > ninf ? wsum * __expf(wmax - s) : 0.0f) + 1.0f;
                wmax = s;
            } else if (wmax > ninf) {
                wsum += __expf(s - wmax);
            }
            if (s > tv[kTop1PerWarp - 1] || (s == tv[kTop1PerWarp - 1] && row < tr[kTop1PerWarp - 1])) {
                int pos = kTop1PerWarp - 1;
                while (pos > 0 && (s > tv[pos - 1] || (s == tv[pos - 1] && row < tr[pos - 1]))) {
                    tv[pos] = tv[pos - 1];
                    tr[pos] = tr[pos - 1];
                    --pos;
                }
                tv[pos] = s;
                tr[pos] = row;
            }
        }
        cur = nxt;
    }

    if (lane == 0) {
        wpart[warp] = make_float2(wmax, wsum);
        const int base = (blockIdx.x * WPB + warp) * kTop1PerWarp;
#pragma unroll
        for (int k = 0; k < kTop1PerWarp; ++k) cand[base + k] = make_float2(tv[k], __int_as_float(tr[k]));
    }
    __syncthreads();
    if (tid == 0) {
        float bm = ninf, bs = 0.0f;
#pragma unroll
        for (int i = 0; i < WPB; ++i) bm = fmaxf(bm, wpart[i].x);
        if (bm > ninf) {
#pragma unroll
            for (int i = 0; i < WPB; ++i)
                if (wpart[i].y > 0.0f) bs += wpart[i].y * __expf(wpart[i].x - bm);
        }
        part[blockIdx.x] = make_float2(bm, bs);
    }
}

__device__ __forceinline__ unsigned long long top1_cand_key(float2 c) {
    const unsigned u = __float_as_uint(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) __float_as_int(c.y));
}

template <int KB>
__global__ void __launch_bounds__(512) q80p_top1_final_kernel(const uint8_t* __restrict__ w,
                                                              const Q81Block* __restrict__ x, int n_blocks,
                                                              const float2* __restrict__ cand,
                                                              const float2* __restrict__ part,
                                                              int* __restrict__ out_id, float* __restrict__ out_prob) {
    using L = q80p::Layout<KB>;
    using RT = RowTraits<KB>;
    __shared__ __align__(16) int4 xe[KB * 4];
    __shared__ float wmax[16];
    __shared__ int list[kTop1MaxCand];
    __shared__ float lp[kTop1MaxCand], ex[kTop1MaxCand];
    __shared__ int cnt;
    __shared__ int hist[256];
    __shared__ unsigned long long want_key;
    __shared__ int need_cnt;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    pdl_wait();
    if (tid == 0) cnt = 0;
    load_xe<KB>(x, 1, xe);

    const int nc = n_blocks * kTop1PerBlock;
    float m = ninf;
    for (int i = tid; i < nc; i += 512) m = fmaxf(m, __ldcg(&cand[i].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) wmax[warp] = m;
    __syncthreads();
    m = wmax[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) m = fmaxf(m, wmax[i]);
    if (m == ninf) {
        if (tid == 0) { *out_id = 0; *out_prob = 1.0f; }
        return;
    }

    for (int i = tid; i < nc; i += 512) {
        const float2 c = __ldcg(&cand[i]);
        if (c.x > ninf && c.x >= m - kTop1Delta) {
            const int p = atomicAdd(&cnt, 1);
            if (p < kTop1MaxCand) { list[p] = __float_as_int(c.y); lp[p] = c.x; }
        }
    }
    __syncthreads();
    const int total = cnt;
    if (total > kTop1MaxCand) {
        if (tid == 0) { want_key = 0ull; need_cnt = kTop1MaxCand; }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            const unsigned long long wk = want_key;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = __ldcg(&cand[i]);
                if (!(c.x > ninf && c.x >= m - kTop1Delta)) continue;
                const unsigned long long k = top1_cand_key(c);
                if ((k & mask) == wk) atomicAdd(&hist[(int) ((k >> shift) & 255u)], 1);
            }
            __syncthreads();
            if (warp == 0) {
                int b[8], s = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) { b[j] = hist[255 - 8 * lane - j]; s += b[j]; }
                int incl = s;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int need = need_cnt, excl = incl - s;
                if (excl < need && incl >= need) {
                    int acc = excl, j = 0;
                    while (acc + b[j] < need) acc += b[j++];
                    want_key = wk | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    need_cnt = need - acc;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = want_key;
        if (tid == 0) cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= m - kTop1Delta && top1_cand_key(c) >= kth) {
                const int p = atomicAdd(&cnt, 1);
                if (p < kTop1MaxCand) { list[p] = __float_as_int(c.y); lp[p] = c.x; }
            }
        }
        __syncthreads();
    }
    const int n = total < kTop1MaxCand ? total : kTop1MaxCand;
    int row = 0, rank = 0;
    float lpv = 0.0f;
    if (tid < n) {
        row = list[tid];
        lpv = lp[tid];
        for (int j = 0; j < n; ++j) rank += list[j] < row;
    }
    __syncthreads();
    if (tid < n) { list[rank] = row; lp[rank] = lpv; }
    __syncthreads();

    q80p::Quarter cur[RT::kNch], nxt[RT::kNch];
    if (warp < n) row_load<KB, true>(w + (size_t) list[warp] * L::kRowBytes, lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) row_load<KB, true>(w + (size_t) list[c + 16] * L::kRowBytes, lane, nxt);
        float y1[1];
        row_dot<KB, 1>(cur, xe, lane, y1);
        if (lane == 0) ex[c] = y1[0];
#pragma unroll
        for (int k = 0; k < RT::kNch; ++k) cur[k] = nxt[k];
    }
    __syncthreads();
    if (warp != 0) return;

    float bv = ninf;
    int bi = 0x7fffffff;
    for (int c = lane; c < n; c += 32)
        if (ex[c] > bv || (ex[c] == bv && list[c] < bi)) { bv = ex[c]; bi = list[c]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    float sum = 0.0f;
    for (int t = lane; t < n_blocks; t += 32) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = lane; c < n; c += 32) sum += __expf(ex[c] - bv) - __expf(lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        sum = fmaxf(sum, 1.0f);
        *out_id = bi < 0x7fffffff ? bi : 0;
        *out_prob = 1.0f / sum;
    }
}

// ---- a share on another card

__host__ __device__ inline size_t input_k_offset(int n_in, int ncols) {
    return ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) + 15) / 16 * 16;
}

__global__ void __launch_bounds__(256) q80p_post_kernel(const uint4* __restrict__ x, int n16, const int* __restrict__ k,
                                                        uint4* in, int ko, unsigned* link) {
    for (int i = threadIdx.x; i < n16; i += blockDim.x) in[i] = __ldg(x + i);
    if (threadIdx.x == 0) *(volatile int*) ((uint8_t*) in + ko) = __ldg(k);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* l = link;
        l[kLinkIn] = l[kLinkSeq];
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256) q80p_fetch_kernel(const uint4* in, int n16, int ko, const unsigned* link,
                                                         uint4* __restrict__ x, int* __restrict__ k,
                                                         VScratch* __restrict__ vs) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const volatile unsigned* l = link;
        const unsigned want = l[kLinkSeq];
        unsigned long long t0 = 0;
        bool got = false;
        for (unsigned i = 0;; ++i) {
            if (l[kLinkIn] == want) { got = true; break; }
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kLinkWaitNs) break;
            }
            __nanosleep(32);
        }
        __threadfence_system();
        ok = got;
        if (!got) { *k = 0; vs->fail = 1u; }
    }
    __syncthreads();
    if (!ok) return;
    for (int i = threadIdx.x; i < n16; i += blockDim.x) x[i] = __ldcv(in + i);
    if (threadIdx.x == 0) *k = *(const volatile int*) ((const uint8_t*) in + ko);
}

template <int NC>
__global__ void __launch_bounds__(256) q80p_list_kernel(const float* __restrict__ y, int n_out, const int* __restrict__ k,
                                                        VScratch* __restrict__ vs, unsigned* __restrict__ list,
                                                        unsigned* link) {
    __shared__ float thr[NC];
    __shared__ bool last;
    const int keep = __ldg(k);
    if (threadIdx.x < NC) thr[threadIdx.x] = __ldcg(&vs->thr[threadIdx.x]);
    __syncthreads();
    if (keep != 0) {
        uint2* pairs = reinterpret_cast<uint2*>(list + kListHead);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NC * n_out; i += gridDim.x * blockDim.x) {
            const int j = i / n_out;
            const float v = __ldcg(y + i);
            if (!(v < thr[j])) {
                const unsigned p = atomicAdd(&vs->lcnt[j], 1u);
                pairs[(size_t) j * n_out + p] = make_uint2((unsigned) (i - j * n_out), __float_as_uint(v));
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&vs->ldone, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 8) {
        const unsigned c = keep != 0 && threadIdx.x < NC ? __ldcg(&vs->lcnt[threadIdx.x]) : 0u;
        *(volatile unsigned*) (list + threadIdx.x) = c;
        *(volatile unsigned*) (list + 8 + threadIdx.x) = threadIdx.x < NC ? __float_as_uint(thr[threadIdx.x]) : 0u;
        vs->lcnt[threadIdx.x] = 0u;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        vs->ldone = 0u;
        volatile unsigned* l = link;
        l[kLinkDone] = l[kLinkSeq] | (vs->fail != 0u ? kLinkFail : 0u);
        vs->fail = 0u;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(256) q80p_merge_kernel(float* __restrict__ y, int n_out, int first, int ncols,
                                                         int list_rows, const int* __restrict__ k, const unsigned* list,
                                                         unsigned* link) {
    __shared__ int ok;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (__ldg(k) == 0) return;
    if (threadIdx.x == 0) {
        volatile unsigned* l = link;
        const unsigned want = l[kLinkSeq];
        unsigned long long t0 = 0;
        unsigned d = 0;
        for (unsigned i = 0;; ++i) {
            d = l[kLinkDone];
            if ((d & ~kLinkFail) == want) break;
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kLinkWaitNs) { d = kLinkFail; break; }
            }
            __nanosleep(32);
        }
        ok = (d & kLinkFail) == 0u;
        if (!ok) l[kLinkErr] = want;
        __threadfence_system();
    }
    __syncthreads();
    if (!ok || j >= ncols) return;
    const uint2* pairs = reinterpret_cast<const uint2*>(list + kListHead) + (size_t) j * list_rows;
    const unsigned n0 = lane == 0 ? __ldcv(list + j) : 0u;
    const uint2 e0 = lane < list_rows ? __ldcv(pairs + lane) : make_uint2(0u, 0u);
    const unsigned n = __shfl_sync(0xffffffffu, n0, 0);
    if ((unsigned) lane < n) y[(size_t) j * n_out + first + (int) e0.x] = __uint_as_float(e0.y);
    for (unsigned i = 32 + lane; i < n; i += 32) {
        const uint2 e = __ldcv(pairs + i);
        y[(size_t) j * n_out + first + (int) e.x] = __uint_as_float(e.y);
    }
}

// ---- launches

template <int KB, int NC>
void grids(int& screen, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][2];
    const int dev = opt_in_device("q80p");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, q80p_screen_kernel<KB, 8>, WPB * WARP, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, q80p_rows_kernel<KB, NC>, WPB * WARP,
                                                          (size_t) NC * KB * 4 * sizeof(int4));
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    rows = g[dev][1];
}

template <int KB>
int top1_blocks() {
    static std::atomic<int> b[64];
    const int dev = opt_in_device("q80p");
    int v = b[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        v = b[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int sms = 0, occ = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, q80p_top1_screen_kernel<KB>, WPB * WARP, 0);
            v = std::clamp((sms > 0 ? sms : 1) * (occ > 0 ? occ : 1), 1, kTop1MaxBlocks);
            b[dev].store(v, std::memory_order_release);
        }
    }
    return v;
}

template <int KB, int NC>
void launch(const void* w, const void* x, float* y, int n_out, int n_scr, const int* k, VScratch* vs, cudaStream_t s,
            unsigned* pub, const unsigned* sub) {
    int screen = 0, grid = 0;
    grids<KB, NC>(screen, grid);
    if (k != nullptr)
        launch_pdl(q80p_screen_kernel<KB, NC>, dim3((unsigned) screen), dim3(WPB * WARP), 0, s, (const uint8_t*) w,
                   (const Q81Block*) x, y, n_out, n_scr, k, vs, pub, sub);
    if ((long long) grid * kListCap < n_out) grid = (n_out + kListCap - 1) / kListCap;
    const int per_block = (n_out + grid - 1) / grid;
    grid = (n_out + per_block - 1) / per_block;
    launch_pdl(q80p_rows_kernel<KB, NC>, dim3((unsigned) grid), dim3(WPB * WARP), (size_t) NC * KB * 4 * sizeof(int4), s,
               (const uint8_t*) w, (const Q81Block*) x, y, n_out, n_scr, per_block, k, (const VScratch*) vs);
}

template <int NC>
void launch_list(const float* y, int n_out, const int* k, VScratch* vs, unsigned* list, unsigned* link, cudaStream_t s) {
    int sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    q80p_list_kernel<NC><<<(unsigned) std::max(sms, 1), 256, 0, s>>>(y, n_out, k, vs, list, link);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int KB>
void dispatch_kb(const void* w, const void* x, float* y, int n_out, int ncols, const int* k, VScratch* vs,
                 cudaStream_t s, int n_scr, unsigned* pub, const unsigned* sub) {
    switch (ncols) {
        case 1: launch<KB, 1>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 2: launch<KB, 2>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 3: launch<KB, 3>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 4: launch<KB, 4>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 5: launch<KB, 5>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 6: launch<KB, 6>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 7: launch<KB, 7>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        default: launch<KB, 8>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
    }
}

void dispatch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch,
              void* stream, const char* who, int n_scr, unsigned* pub = nullptr, const unsigned* sub = nullptr) {
    if (!q80p_supported(n_in, ncols) || n_out <= 0 || !w || !x || !y || (k != nullptr && scratch == nullptr) ||
        n_scr <= 0 || n_scr > n_out) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (n_in == 2048) dispatch_kb<64>(w, x, y, n_out, ncols, k, vs, s, n_scr, pub, sub);
    else dispatch_kb<80>(w, x, y, n_out, ncols, k, vs, s, n_scr, pub, sub);
    check(who);
}

}  // namespace

bool q80p_supported(int n_in, int ncols) { return (n_in == 2560 || n_in == 2048) && ncols >= 1 && ncols <= 8; }

void q80p_pack(void* rows, int64_t n, void* stream, int n_in) {
    if (n <= 0) return;
    if (n_in == 2048) q80p_pack_kernel<64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else if (n_in == 2560) q80p_pack_kernel<80><<<(unsigned) n, 80, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else { basalt::log::error("basalt", "q80p_pack: unsupported n_in %d", n_in); std::exit(1); }
    check("q80p_pack");
}

void q80p_unpack(void* rows, int64_t n, void* stream, int n_in) {
    if (n <= 0) return;
    if (n_in == 2048) q80p_unpack_kernel<64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else if (n_in == 2560) q80p_unpack_kernel<80><<<(unsigned) n, 80, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else { basalt::log::error("basalt", "q80p_unpack: unsupported n_in %d", n_in); std::exit(1); }
    check("q80p_unpack");
}

void q80p_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    dispatch(weights, x_q8_1, y, n_in, n_out, ncols, nullptr, nullptr, stream, "q80p_mmvq", n_out);
}

size_t q80p_vhead_scratch_bytes() { return sizeof(VScratch); }

void q80p_vhead(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k,
                void* scratch, void* stream, int n_screen, unsigned* link_pub, const unsigned* link_sub) {
    if (k == nullptr) {
        basalt::log::error("basalt", "q80p_vhead: no list length");
        std::exit(1);
    }
    dispatch(weights, x_q8_1, y, n_in, n_out, ncols, k, scratch, stream, "q80p_vhead", n_screen < 0 ? n_out : n_screen,
             link_pub, link_sub);
}

size_t q80p_top1_scratch_bytes() {
    return (size_t) kTop1MaxBlocks * (kTop1PerBlock + 1) * sizeof(float2);
}

bool q80p_top1(const void* weights, const void* x_q8_1, int n_in, int n_out, int* out_id, float* out_prob,
               void* scratch, void* stream) {
    if (!q80p_supported(n_in, 1) || n_out <= 0 || !weights || !x_q8_1 || !out_id || !out_prob || !scratch)
        return false;
    const auto s = (cudaStream_t) stream;
    const int nb = n_in == 2048 ? top1_blocks<64>() : top1_blocks<80>();
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) nb * kTop1PerBlock;
    if (n_in == 2048) {
        launch_pdl(q80p_top1_screen_kernel<64>, dim3((unsigned) nb), dim3(WPB * WARP), 0, s,
                   (const uint8_t*) weights, (const Q81Block*) x_q8_1, n_out, cand, part);
        launch_pdl(q80p_top1_final_kernel<64>, dim3(1), dim3(512), 0, s, (const uint8_t*) weights,
                   (const Q81Block*) x_q8_1, nb, (const float2*) cand, (const float2*) part, out_id, out_prob);
    } else {
        launch_pdl(q80p_top1_screen_kernel<80>, dim3((unsigned) nb), dim3(WPB * WARP), 0, s,
                   (const uint8_t*) weights, (const Q81Block*) x_q8_1, n_out, cand, part);
        launch_pdl(q80p_top1_final_kernel<80>, dim3(1), dim3(512), 0, s, (const uint8_t*) weights,
                   (const Q81Block*) x_q8_1, nb, (const float2*) cand, (const float2*) part, out_id, out_prob);
    }
    check("q80p_top1");
    return true;
}

size_t q80p_vhead_list_bytes(int ncols, int n_out) { return ncols >= 1 && ncols <= 8 ? list_bytes(n_out) : 0; }
size_t q80p_vhead_link_bytes() { return (size_t) kLinkWords * 4; }
size_t q80p_vhead_input_bytes(int n_in, int ncols) { return input_k_offset(n_in, ncols) + 16; }

void q80p_vhead_post(const void* x_q8_1, int n_in, int ncols, const int* k, void* input, void* link, void* stream) {
    if (!q80p_supported(n_in, ncols) || !x_q8_1 || !k || !input || !link) {
        basalt::log::error("basalt", "q80p_vhead_post: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const int n16 = (int) ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) / 16);
    q80p_post_kernel<<<1, 256, 0, (cudaStream_t) stream>>>((const uint4*) x_q8_1, n16, k, (uint4*) input,
                                                          (int) input_k_offset(n_in, ncols), (unsigned*) link);
    check("q80p_vhead_post");
}

void q80p_vhead_fetch(const void* input, const void* link, void* x_q8_1, int* k, int n_in, int ncols, void* scratch,
                      void* stream) {
    if (!q80p_supported(n_in, ncols) || !input || !link || !x_q8_1 || !k || !scratch) {
        basalt::log::error("basalt", "q80p_vhead_fetch: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const int n16 = (int) ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) / 16);
    q80p_fetch_kernel<<<1, 256, 0, (cudaStream_t) stream>>>((const uint4*) input, n16, (int) input_k_offset(n_in, ncols),
                                                           (const unsigned*) link, (uint4*) x_q8_1, k,
                                                           (VScratch*) scratch);
    check("q80p_vhead_fetch");
}

template <int KB, int NC>
static void prepare_cols_kb() {
    int screen = 0, rows = 0;
    grids<KB, NC>(screen, rows);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, q80p_screen_kernel<KB, NC>);
    cudaFuncGetAttributes(&fa, q80p_rows_kernel<KB, NC>);
}

template <int NC>
static void prepare_cols() {
    prepare_cols_kb<80, NC>();
    prepare_cols_kb<64, NC>();
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, q80p_list_kernel<NC>);
}

void q80p_vhead_prepare() {
    prepare_cols<1>(); prepare_cols<2>(); prepare_cols<3>(); prepare_cols<4>();
    prepare_cols<5>(); prepare_cols<6>(); prepare_cols<7>(); prepare_cols<8>();
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, q80p_post_kernel);
    cudaFuncGetAttributes(&fa, q80p_fetch_kernel);
    cudaFuncGetAttributes(&fa, q80p_merge_kernel);
    check("q80p_vhead_prepare");
}

bool q80p_vhead_link_failed(const void* link) {
    const volatile unsigned* l = (const volatile unsigned*) link;
    return l[kLinkErr] != 0u && l[kLinkErr] == l[kLinkSeq];
}

void q80p_vhead_list(const float* y, int n_out, int ncols, const int* k, void* scratch, void* list, void* link,
                     void* stream) {
    if (ncols < 1 || ncols > 8 || n_out <= 0 || !y || !k || !scratch || !list || !link) {
        basalt::log::error("basalt", "q80p_vhead_list: unsupported shape (n_out %d, ncols %d)", n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    unsigned* l = (unsigned*) list;
    switch (ncols) {
        case 1: launch_list<1>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 2: launch_list<2>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 3: launch_list<3>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 4: launch_list<4>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 5: launch_list<5>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 6: launch_list<6>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 7: launch_list<7>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        default: launch_list<8>(y, n_out, k, vs, l, (unsigned*) link, s); break;
    }
    check("q80p_vhead_list");
}

void q80p_vhead_merge(float* y, int n_out, int first, int ncols, int list_rows, const int* k, const void* list,
                      void* link, void* stream) {
    if (ncols < 1 || ncols > 8 || first < 0 || first + list_rows > n_out || !y || !k || !list || !link) {
        basalt::log::error("basalt", "q80p_vhead_merge: unsupported shape (n_out %d, first %d, rows %d, ncols %d)", n_out,
                           first, list_rows, ncols);
        std::exit(1);
    }
    q80p_merge_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(y, n_out, first, ncols, list_rows, k, (const unsigned*) list,
                                                         (unsigned*) link);
    check("q80p_vhead_merge");
}

}  // namespace basalt::kernels
