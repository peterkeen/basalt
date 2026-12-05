#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Quantize `n_elems` (multiple of 32) device BF16 values into GGML Q8_0 blocks (34 B / 32 elems).
bool bf16_to_q8_0(const uint16_t* src_dev, void* dst_dev, int64_t n_elems, void* stream = nullptr);

/// Quantize `n_elems` (multiple of 32) device BF16 values into GGML Q5_0 blocks (22 B / 32 elems).
bool bf16_to_q5_0(const uint16_t* src_dev, void* dst_dev, int64_t n_elems, void* stream = nullptr);

}  // namespace basalt::kernels
