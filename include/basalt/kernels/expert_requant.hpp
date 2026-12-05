#pragma once
#include <cstdint>

namespace basalt::kernels {

/// Convert one Q8_0/Q8_0 routed expert blob on device into Q5_K/Q5_1 (dst_gu=13, dst_d=7) or
/// Q5_K/Q8_0 (dst_gu=13, dst_d=8). Runs on `stream` with zero host sync.
bool q8_0_expert_requant(const void* src_dev, void* dst_dev, int64_t n_embd, int64_t n_ff,
                         int dst_gu_type, int dst_d_type, void* stream);

}  // namespace basalt::kernels
