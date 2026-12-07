// src/models/qwen4exp/prefill/moe_fused_v2_a3b.hpp - v2 native fused prompt expert kernels for kA3b (2048 x 512) Q5_K/Q5_1.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"

namespace basalt::prefill::fused {

constexpr int kV2A3bThreads = 256;

struct A3bTables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};

struct V2A3bSpec {
    const void* fn;
    int smem;
    int nfb;
};

V2A3bSpec v2_spec_q5_k_gu_2048();
V2A3bSpec v2_spec_q5_1_d_512();

}  // namespace basalt::prefill::fused
