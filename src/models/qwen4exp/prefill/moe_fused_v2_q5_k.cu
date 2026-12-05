// src/models/qwen4exp/prefill/moe_fused_v2_q5_k.cu - v2 gate/up (Q5_K) and down (Q5_1) kernels for kA3b (2048 x 512).
#include "moe_fused_v2.cuh"

namespace basalt::prefill::fused {
namespace {

using CGu = v2_detail::V2<v2_detail::T_Q5_K, true, v2_detail::T_Q5_K, 2048, 512>;
using CDn = v2_detail::V2<v2_detail::T_Q5_1, false, v2_detail::T_Q5_1, 2048, 512>;

__global__ void __launch_bounds__(kV2Threads, 1)
v2_kernel_q5_k_gu_2048(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                       const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm,
                       int* __restrict__ ctr) {
    v2_detail::v2_stage<v2_detail::T_Q5_K, true, v2_detail::T_Q5_K, 2048, 512>(
        (int) threadIdx.x, b, geo, tb, act, src, out, dm, ctr);
}

__global__ void __launch_bounds__(kV2Threads, 1)
v2_kernel_q5_1_d_512(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                     const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm,
                     int* __restrict__ ctr) {
    v2_detail::v2_stage<v2_detail::T_Q5_1, false, v2_detail::T_Q5_1, 2048, 512>(
        (int) threadIdx.x, b, geo, tb, act, src, out, dm, ctr);
}

}  // namespace

V2Spec v2_spec_q5_k_gu_2048() { return {(const void*) v2_kernel_q5_k_gu_2048, CGu::SMEM, CGu::NFB}; }
V2Spec v2_spec_q5_1_d_512() { return {(const void*) v2_kernel_q5_1_d_512, CDn::SMEM, CDn::NFB}; }

}  // namespace basalt::prefill::fused
