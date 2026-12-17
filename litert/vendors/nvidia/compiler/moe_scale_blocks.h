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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SCALE_BLOCKS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SCALE_BLOCKS_H_

#include <cstdint>

namespace litert::nvidia {

// The kernels of the mixture-of-experts plugin read the experts' blockwise
// INT4 rows with one scale per block of 32 input columns
// (trtllm/int4_block_gemv.h). A model whose scales each cover a wider block,
// a multiple of 32 columns, is the same model with every scale repeated over
// the kernels' blocks it covers, and that is how the plugin loads it.
inline constexpr uint64_t kMoeKernelScaleBlock = 32;

// The number of the kernels' blocks that one scale of an expert piece covers:
// 1 for a scale per 32 columns, n for a scale per 32 * n. The piece has `rows`
// rows of `columns` INT4 values, and its scales take `scale_bytes` bytes,
// `scale_width` each. 0 unless those are the bytes of equal blocks of whole
// multiples of 32 columns that divide a row, the same for every row.
inline uint64_t MoeScaleRepeat(uint64_t scale_bytes, uint64_t scale_width,
                               uint64_t rows, uint64_t columns) {
  if (scale_bytes == 0 || scale_width == 0 || rows == 0 || columns == 0 ||
      columns % kMoeKernelScaleBlock != 0 ||
      scale_bytes % (scale_width * rows) != 0) {
    return 0;
  }
  const uint64_t kernel_blocks = columns / kMoeKernelScaleBlock;
  const uint64_t model_blocks = scale_bytes / (scale_width * rows);
  return kernel_blocks % model_blocks == 0 ? kernel_blocks / model_blocks : 0;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SCALE_BLOCKS_H_
