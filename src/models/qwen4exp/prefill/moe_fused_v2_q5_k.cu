// src/models/qwen4exp/prefill/moe_fused_v2_q5_k.cu - v2 INT8 TC gate/up (Q5_K) and down (Q5_1) prompt kernels for kA3b (2048 x 512).
#include "moe_fused_v2_a3b.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

namespace basalt::prefill::fused {
namespace {

constexpr int AB = 80;
constexpr int MAGIC = 0x4B400000;
constexpr float MAGICF = 12582912.0f;
constexpr int T_Q5_K = GGML_TYPE_Q5_K;
constexpr int T_Q5_1 = GGML_TYPE_Q5_1;
static_assert(sizeof(block_q5_K) == 176 && sizeof(block_q5_1) == 24, "Q5_K / Q5_1 block sizes");

constexpr int V2_WR = 256;
constexpr int V2_NR = 128;
constexpr int V2_CSTR = 144;
constexpr int V2_PF = 2;
static_assert(kV2A3bThreads == V2_WR, "one thread per weight row for L2 prefetches");

template <int WT, bool GU>
struct V2A3b {
    static constexpr int GU_K = 2048;
    static constexpr int D_K = 512;
    static constexpr bool Q5K_HALF = (WT == T_Q5_K);
    static constexpr bool WRITE_SUM = GU && (WT == T_Q5_K);
    static constexpr int K = GU ? GU_K : D_K;
    static constexpr int NC = K / 128;
    static constexpr int NU = Q5K_HALF ? (NC * 2) : NC;
    static constexpr int SB = Q5K_HALF ? 176 : 24;
    static constexpr int RB = Q5K_HALF ? 80 : 96;
    static constexpr int SLOT = RB;
    static constexpr int NP = SLOT / 16;
    static constexpr int NFB = (GU ? (2 * D_K) : GU_K) / V2_WR;
    static constexpr int ACT_LD = (K / 64) * AB;
    static constexpr int H_LD = (D_K / 64) * AB;
    static constexpr int ACT_SZ = V2_NR * V2_CSTR + 8 * V2_NR * 4;
    static constexpr int OFF_RAW = 2 * ACT_SZ;
    static constexpr int RAWBUF = V2_WR * SLOT;
    static constexpr int OFF_SROW = OFF_RAW + 2 * RAWBUF;
    static constexpr int OFF_MISC = OFF_SROW + V2_NR * 4;
    static constexpr int SMEM = OFF_MISC + 16;

    static_assert(SLOT % 16 == 0 && SB > 0 && H_LD > 0 && (WRITE_SUM || !GU), "v2 a3b slot alignment");
    static_assert(V2_WR * NP % kV2A3bThreads == 0 && V2_NR * 16 % kV2A3bThreads == 0, "v2 a3b copy loops");
    static_assert(16 * V2_NR * 4 <= ACT_SZ, "H scale + sum exchange fits in a chunk stage");
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
__device__ __forceinline__ uint32_t lds16(const uint8_t* sm, uint32_t off) { return *(const uint16_t*) (sm + off); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }

template <int T>
__device__ __forceinline__ void dec_sub(const uint8_t* sm, uint32_t ro, int ib, int j, uint32_t t,
                                        uint32_t& lo, uint32_t& hi, float& dw, float& mw) {
    if constexpr (T == T_Q5_K) {
        const uint32_t qs_lo = *(const uint32_t*) (sm + ro + 48u + 4u * t);
        const uint32_t qs_hi = *(const uint32_t*) (sm + ro + 64u + 4u * t);
        const uint32_t qh_lo = *(const uint32_t*) (sm + ro + 16u + 4u * t);
        const uint32_t qh_hi = *(const uint32_t*) (sm + ro + 32u + 4u * t);
        const uint32_t sub = (uint32_t) (ib & 1);
        lo = ((qs_lo >> (4u * sub)) & 0x0F0F0F0Fu) | (((qh_lo >> ib) << 4) & 0x10101010u);
        hi = ((qs_hi >> (4u * sub)) & 0x0F0F0F0Fu) | (((qh_hi >> ib) << 4) & 0x10101010u);
        const uint8_t* sc8 = sm + ro + 4u;
        const uint32_t sc = ib < 4 ? (sc8[ib] & 63u) : ((sc8[ib + 4] & 15u) | ((sc8[ib - 4] >> 6) << 4));
        const uint32_t mn = ib < 4 ? (sc8[ib + 4] & 63u) : ((sc8[ib + 4] >> 4) | ((sc8[ib] >> 6) << 4));
        dw = half_at(lds16(sm, ro)) * (float) sc;
        mw = -half_at(lds16(sm, ro + 2u)) * (float) mn;
    } else {   // T_Q5_1
        const uint32_t bo = ro + 24u * (uint32_t) j;
        const uint32_t vl = *(const uint32_t*) (sm + bo + 8u + 4u * t);
        const uint32_t qh = *(const uint32_t*) (sm + bo + 4u);
        lo = (vl & 0x0F0F0F0Fu) | ((((qh >> (4u * t)) & 0xFu) * 0x02040810u) & 0x10101010u);
        hi = ((vl >> 4) & 0x0F0F0F0Fu) | ((((qh >> (16u + 4u * t)) & 0xFu) * 0x02040810u) & 0x10101010u);
        dw = half_at(lds16(sm, bo));
        mw = half_at(lds16(sm, bo + 2u));
    }
}
#endif

template <int WT, bool GU>
__device__ __forceinline__ void v2_stage_a3b(int tid, const Batch& b, const NativeGeom& geo, const A3bTables& tb,
                                             const uint8_t* __restrict__ act, const int32_t* __restrict__ src,
                                             uint8_t* __restrict__ out, float* __restrict__ dm, int* __restrict__ ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = V2A3b<WT, GU>;
    extern __shared__ __align__(16) uint8_t smem[];
    int* srow = (int*) (smem + C::OFF_SROW);
    int* misc = (int*) (smem + C::OFF_MISC);
    const int lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const uint32_t t = lane & 3;

    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * C::NFB;
    const int b_lane = ((lane & 7) + 8 * (lane >> 4)) * V2_CSTR + 16 * ((lane >> 3) & 1);
    auto row_ptr = [&](const uint8_t* bl, int f, int r) -> const uint8_t* {
        if constexpr (GU) {
            const bool up = (r & 8) != 0;
            return bl + (up ? geo.up_off : 0) + (size_t) (128 * f + 8 * (r >> 4) + (r & 7)) * geo.gu_row;
        } else {
            return bl + geo.down_off + (size_t) (V2_WR * f + r) * geo.d_row;
        }
    };
    auto prefetch_unit = [&](const uint8_t* p, int u) {
        if constexpr (C::Q5K_HALF) {
            if ((u & 3) == 0) {
                const uint8_t* sbp = p + (u >> 2) * C::SB;
                pf_l2(sbp);
                pf_l2(sbp + 64);
                pf_l2(sbp + 128);
            }
        } else {
            pf_l2(p + u * C::RB);
            pf_l2(p + u * C::RB + C::RB - 1);
        }
    };

    if (tid == 0) misc[0] = atomicAdd(ctr, 1);
    __syncthreads();
    int w = misc[0];
    while (w < nwork) {
        const int2 tl = tb.tiles[t0 + w / C::NFB];
        const int fb = w % C::NFB, e = tl.x, row0 = tl.y;
        if (((row0 - tb.off[e]) & (V2_NR - 1)) != 0) {
            __syncthreads();
            if (tid == 0) misc[0] = atomicAdd(ctr, 1);
            __syncthreads();
            w = misc[0];
            continue;
        }
        const int nrows = min(V2_NR, tb.off[e + 1] - row0), npairs = (nrows + 15) >> 4;
        const uint8_t* blob = b.blob[e - b.e0];
        int nxt = 0;
        if (tid == 0) nxt = atomicAdd(ctr, 1);
        if (tid < V2_NR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : 0;
        const uint8_t* myrow = row_ptr(blob, fb, tid);
        __syncthreads();

        auto load_raw = [&](int u) {
            const int dst = C::OFF_RAW + (u & 1) * C::RAWBUF;
#pragma unroll
            for (int k = 0; k < V2_WR * C::NP / kV2A3bThreads; ++k) {
                const int idx = tid + k * kV2A3bThreads, r = idx / C::NP, p = idx - r * C::NP;
                if constexpr (C::Q5K_HALF) {
                    const uint8_t* sbp = row_ptr(blob, fb, r) + (u >> 2) * C::SB;
                    const uint8_t* src_p = p < 3 ? (sbp + 16 * p) : (sbp + 48 + 32 * (u & 3) + 16 * (p - 3));
                    cp16(smem + dst + r * C::SLOT + 16 * p, src_p);
                } else {
                    const uint8_t* a = row_ptr(blob, fb, r) + u * C::RB;
                    cp16(smem + dst + r * C::SLOT + 16 * p, a + 16 * p);
                }
            }
        };
        auto load_act = [&](int c) {
            const int so = (c & 1) * C::ACT_SZ;
            constexpr int AP = 16;
#pragma unroll
            for (int k = 0; k < V2_NR * AP / kV2A3bThreads; ++k) {
                const int idx = tid + k * kV2A3bThreads, r = idx / AP, p = idx - r * AP;
                if (r >= nrows) break;
                const uint8_t* s = act + (size_t) srow[r] * C::ACT_LD + (size_t) (2 * c) * AB;
                if (p < 8) cp16(smem + so + r * V2_CSTR + 16 * p, s + (p >> 2) * AB + 16 * (p & 3));
                else if (p < 12) cp4(smem + so + V2_NR * V2_CSTR + 4 * ((p - 8) * V2_NR + r),
                                     s + ((p - 8) >> 1) * AB + 64 + 4 * (p & 1));
                else cp4(smem + so + V2_NR * V2_CSTR + 4 * ((p - 8) * V2_NR + r),
                         s + ((p - 12) >> 1) * AB + 72 + 4 * (p & 1));
            }
        };
        load_raw(0);
        load_act(0);
        cp_commit();
#pragma unroll
        for (int u = 1; u <= V2_PF; ++u)
            if (u < C::NU) prefetch_unit(myrow, u);

        float acc[2][16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        uint32_t pr[2][2];
        auto run_sub = [&](int c, int j, int so) {
            uint32_t a[2][4];
            float dw0[2][2], nm0[2][2], mw0[2][2];
            const int ib = 4 * (c & 1) + j;
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    uint32_t lo, hi;
                    float s0, m0;
                    dec_sub<WT>(smem, pr[i][hh], ib, j, t, lo, hi, s0, m0);
                    a[i][hh] = lo;
                    a[i][2 + hh] = hi;
                    dw0[i][hh] = s0;
                    nm0[i][hh] = -MAGICF * s0;
                    mw0[i][hh] = m0;
                }
            const float* sdx = (const float*) (smem + so + V2_NR * V2_CSTR) + j * V2_NR;
            const float* ssx = sdx + 4 * V2_NR;
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                if (np >= npairs) break;
                uint32_t bq[4];
                ldsm4(bq, smem + so + b_lane + np * 16 * V2_CSTR + 32 * j);
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    const float2 dx = *(const float2*) (sdx + 16 * np + 8 * nn + 2 * t);
                    const float2 sx = *(const float2*) (ssx + 16 * np + 8 * nn + 2 * t);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int d[4];
                        mma32(d, a[i], bq[2 * nn], bq[2 * nn + 1]);
                        float* ac = acc[i][2 * np + nn];
                        ac[0] = __fmaf_rn(mw0[i][0], sx.x, __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw0[i][0], nm0[i][0]), dx.x, ac[0]));
                        ac[1] = __fmaf_rn(mw0[i][0], sx.y, __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw0[i][0], nm0[i][0]), dx.y, ac[1]));
                        ac[2] = __fmaf_rn(mw0[i][1], sx.x, __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw0[i][1], nm0[i][1]), dx.x, ac[2]));
                        ac[3] = __fmaf_rn(mw0[i][1], sx.y, __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw0[i][1], nm0[i][1]), dx.y, ac[3]));
                    }
                }
            }
        };

#pragma unroll 1
        for (int c = 0; c < C::NC; ++c) {
            const int so = (c & 1) * C::ACT_SZ;
            if constexpr (C::Q5K_HALF) {
                cp_wait<0>();
                __syncthreads();
                load_raw(2 * c + 1);
                if (2 * c + 1 + V2_PF < C::NU) prefetch_unit(myrow, 2 * c + 1 + V2_PF);
                cp_commit();
                if (c == 1) {
                    const int wn = misc[1];
                    if (wn < nwork) {
                        const int2 tn = tb.tiles[t0 + wn / C::NFB];
                        if (((tn.y - tb.off[tn.x]) & (V2_NR - 1)) == 0) {
                            const uint8_t* nrow = row_ptr(b.blob[tn.x - b.e0], wn % C::NFB, tid);
#pragma unroll
                            for (int u = 0; u < V2_PF; ++u)
                                if (u < C::NU) prefetch_unit(nrow, u);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        pr[i][hh] = C::OFF_RAW + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT;
                run_sub(c, 0, so);
                run_sub(c, 1, so);
                cp_wait<0>();
                __syncthreads();
                if (c + 1 < C::NC) {
                    load_act(c + 1);
                    load_raw(2 * (c + 1));
                    if (2 * (c + 1) + V2_PF < C::NU) prefetch_unit(myrow, 2 * (c + 1) + V2_PF);
                }
                cp_commit();
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        pr[i][hh] = C::OFF_RAW + C::RAWBUF + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT;
                run_sub(c, 2, so);
                run_sub(c, 3, so);
            } else {
                cp_wait<0>();
                __syncthreads();
                if (c + 1 < C::NC) {
                    load_act(c + 1);
                    load_raw(c + 1);
                    if (c + 1 + V2_PF < C::NU) prefetch_unit(myrow, c + 1 + V2_PF);
                }
                cp_commit();
                if (c == 1) {
                    const int wn = misc[1];
                    if (wn < nwork) {
                        const int2 tn = tb.tiles[t0 + wn / C::NFB];
                        if (((tn.y - tb.off[tn.x]) & (V2_NR - 1)) == 0) {
                            const uint8_t* nrow = row_ptr(b.blob[tn.x - b.e0], wn % C::NFB, tid);
#pragma unroll
                            for (int u = 0; u < V2_PF; ++u)
                                if (u < C::NU) prefetch_unit(nrow, u);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        pr[i][hh] = C::OFF_RAW + (c & 1) * C::RAWBUF + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT;
#pragma unroll
                for (int j = 0; j < 4; ++j) run_sub(c, j, so);
            }
            if (c == 0 && tid == 0) misc[1] = nxt;
        }

        if constexpr (GU) {
            float* sam = (float*) (smem + (C::NC & 1) * C::ACT_SZ);
            int* ssum = (int*) (sam + 8 * V2_NR);
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float gt = acc[i][n][cc], up = acc[i][n][2 + cc];
                        const float h = gt / (1.0f + __expf(-gt)) * up;
                        acc[i][n][cc] = h;
                        am = fmaxf(am, fabsf(h));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    acc[0][n][2 + cc] = am;
                    if (g == 0) sam[warp * V2_NR + 8 * n + 2 * t + cc] = am;
                }
            __syncthreads();
            const int blk = 4 * fb + (warp >> 1), hh = blk & 1;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * V2_NR + r]);
                    int qs = 0;
                    if (r < nrows) {
                        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                        uint8_t* o = out + (size_t) (row0 + r) * C::H_LD + (blk >> 1) * AB;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int qv = __float2int_rn(acc[i][n][cc] * inv);
                            o[32 * hh + 16 * (warp & 1) + 8 * i + g] = (uint8_t) (int8_t) qv;
                            if constexpr (C::WRITE_SUM) qs += qv;
                        }
                        if ((warp & 1) == 0 && g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                    if constexpr (C::WRITE_SUM) {
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
                        if (g == 0) ssum[warp * V2_NR + r] = qs;
                    }
                }
            if constexpr (C::WRITE_SUM) {
                __syncthreads();
                if ((warp & 1) == 0 && g == 0) {
#pragma unroll
                    for (int n = 0; n < 16; ++n)
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const int r = 8 * n + 2 * (int) t + cc;
                            if (r < nrows) {
                                const float am = fmaxf(sam[warp * V2_NR + r], sam[(warp ^ 1) * V2_NR + r]);
                                const int sq = ssum[warp * V2_NR + r] + ssum[(warp ^ 1) * V2_NR + r];
                                uint8_t* o = out + (size_t) (row0 + r) * C::H_LD + (blk >> 1) * AB;
                                *(float*) (o + 72 + 4 * hh) = (am / 127.0f) * (float) sq;
                            }
                        }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows)
                            dm[(size_t) (row0 + r) * C::GU_K + V2_WR * fb + 32 * warp + 16 * i + 8 * (q >> 1) + g] =
                                acc[i][n][q];
                    }
        }
        __syncthreads();
        w = misc[1];
    }
#else
    (void) tid; (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm; (void) ctr;
#endif
}

using CGu = V2A3b<T_Q5_K, true>;
using CDn = V2A3b<T_Q5_1, false>;

__global__ void __launch_bounds__(kV2A3bThreads, 1)
v2_kernel_q5_k_gu_2048(const Batch b, const NativeGeom geo, const A3bTables tb, const uint8_t* __restrict__ act,
                       const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm,
                       int* __restrict__ ctr) {
    v2_stage_a3b<T_Q5_K, true>((int) threadIdx.x, b, geo, tb, act, src, out, dm, ctr);
}

__global__ void __launch_bounds__(kV2A3bThreads, 1)
v2_kernel_q5_1_d_512(const Batch b, const NativeGeom geo, const A3bTables tb, const uint8_t* __restrict__ act,
                     const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm,
                     int* __restrict__ ctr) {
    v2_stage_a3b<T_Q5_1, false>((int) threadIdx.x, b, geo, tb, act, src, out, dm, ctr);
}

}  // namespace

V2A3bSpec v2_spec_q5_k_gu_2048() { return {(const void*) v2_kernel_q5_k_gu_2048, CGu::SMEM, CGu::NFB}; }
V2A3bSpec v2_spec_q5_1_d_512() { return {(const void*) v2_kernel_q5_1_d_512, CDn::SMEM, CDn::NFB}; }

}  // namespace basalt::prefill::fused
