// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LPT_BLOCK_ORDER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LPT_BLOCK_ORDER_H_

#include <cstdint>

// The order in which a prefill attention launch starts the blocks of query
// rows. Under a causal mask a later row of a chunk sees more keys, so the
// blocks of a launch that fills the device more than once finish soonest when
// the longest start first (longest processing time first). A device starts
// blocks in the order x, then y, then z of the grid, so a launch gives the
// slowest axis, z, to the position within a mask period, walked from its last
// block down. Query row r uses mask row r % mask_rows: with several query
// heads on one head of keys the rows of a head are several periods, called
// strips here, and the block at one step of every strip sees the same keys.
//
// Plain integer arithmetic that the launches and the kernels share, so that a
// host test (lpt_block_order_test.cc) can hold every grid to what the kernels
// need: each block of the ascending launch exactly once.
namespace litert::nvidia {

// The largest gridDim.y and gridDim.z of a launch.
inline constexpr int32_t kMaxGridAxis = 65535;

// The blocks of a mask period when a launch of `rows` query rows per head
// walks it from the last block down, or 1 to keep the ascending order: when
// disabled, when a period is not whole blocks or the rows are not whole
// periods, and when a period does not fit a grid axis.
constexpr int32_t LptPeriod(int32_t rows, int32_t mask_rows, int32_t block_rows,
                            bool enabled) {
  return enabled && block_rows > 0 && mask_rows >= block_rows &&
                 mask_rows % block_rows == 0 && rows > 0 &&
                 rows % mask_rows == 0 && mask_rows / block_rows <= kMaxGridAxis
             ? mask_rows / block_rows
             : 1;
}

// The block, counted within a head, that strip `strip` runs at step `step` of
// a period of `period` blocks: the last block of the strip at step 0. With a
// period of 1 it is `strip`, the ascending order. The kernels call it, and
// nvcc takes a call from a kernel only of a function marked for the device.
#if defined(__CUDACC__)
__host__ __device__
#endif
    constexpr int32_t LptBlock(int32_t strip, int32_t step, int32_t period) {
  return strip * period + (period - 1 - step);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LPT_BLOCK_ORDER_H_
