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

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cuda_runtime.h"
#include "litert/vendors/nvidia/dispatch/mask_fill_kernel.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocksPerRow = 128;
constexpr uint32_t kMaxGridRows = 65535u;
constexpr uint32_t kAllOnesWord = 0x01010101u;

__device__ __forceinline__ uint32_t PackBoolWord(int32_t base, int32_t lo,
                                                 int32_t hi) {
  uint32_t word = 0u;
  if (base + 0 >= lo && base + 0 < hi) word |= 0x00000001u;
  if (base + 1 >= lo && base + 1 < hi) word |= 0x00000100u;
  if (base + 2 >= lo && base + 2 < hi) word |= 0x00010000u;
  if (base + 3 >= lo && base + 3 < hi) word |= 0x01000000u;
  return word;
}

__global__ void FillBoolIntervalsKernel(uint8_t* dst, const int32_t* bounds,
                                        int32_t rows, int32_t cols) {
  const int32_t row_stride = static_cast<int32_t>(gridDim.y);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * kThreads;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * kThreads +
                      static_cast<int32_t>(threadIdx.x);

  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < rows;
       row += row_stride) {
    int32_t lo = bounds[static_cast<size_t>(row) * 2];
    int32_t hi = bounds[static_cast<size_t>(row) * 2 + 1];
    if (lo < 0) lo = 0;
    if (hi > cols) hi = cols;
    if (lo >= hi) {
      lo = 0;
      hi = 0;
    }

    uint8_t* row_ptr =
        dst + static_cast<size_t>(row) * static_cast<size_t>(cols);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    int32_t head = static_cast<int32_t>((16u - (addr & 15u)) & 15u);
    if (head > cols) head = cols;

    const int32_t vec_cols = (cols - head) / 16;
    const int32_t tail_start = head + vec_cols * 16;

    if (head > 0 && blockIdx.x == 0) {
      for (int32_t j = static_cast<int32_t>(threadIdx.x); j < head;
           j += kThreads) {
        row_ptr[j] = (j >= lo && j < hi) ? 1u : 0u;
      }
    }

    uint4* vec_ptr = reinterpret_cast<uint4*>(row_ptr + head);
    for (int32_t c = tid; c < vec_cols; c += col_stride) {
      const int32_t c16 = head + c * 16;
      uint4 value;
      if (lo >= hi || c16 <= lo - 16 || c16 >= hi) {
        value = make_uint4(0u, 0u, 0u, 0u);
      } else if (c16 >= lo && c16 <= hi - 16) {
        value =
            make_uint4(kAllOnesWord, kAllOnesWord, kAllOnesWord, kAllOnesWord);
      } else {
        value = make_uint4(
            PackBoolWord(c16 + 0, lo, hi), PackBoolWord(c16 + 4, lo, hi),
            PackBoolWord(c16 + 8, lo, hi), PackBoolWord(c16 + 12, lo, hi));
      }
      vec_ptr[c] = value;
    }

    if (tail_start < cols && blockIdx.x == 0) {
      for (int32_t j = tail_start + static_cast<int32_t>(threadIdx.x); j < cols;
           j += kThreads) {
        row_ptr[j] = (j >= lo && j < hi) ? 1u : 0u;
      }
    }
  }
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchFillBoolIntervals(
    void* dst, const int32_t* bounds, int32_t rows, int32_t cols,
    cudaStream_t stream) {
  if (dst == nullptr || bounds == nullptr || rows <= 0 || cols <= 0) {
    return cudaErrorInvalidValue;
  }
  const int32_t max_vec_cols = cols / 16 + (cols % 16 != 0 ? 1 : 0);
  const int32_t needed_blocks = (max_vec_cols + kThreads - 1) / kThreads;
  const uint32_t blocks_per_row = static_cast<uint32_t>(
      std::max<int32_t>(1, std::min<int32_t>(needed_blocks, kMaxBlocksPerRow)));
  const uint32_t grid_rows =
      std::min<uint32_t>(static_cast<uint32_t>(rows), kMaxGridRows);
  const dim3 grid(blocks_per_row, grid_rows);
  FillBoolIntervalsKernel<<<grid, kThreads, 0, stream>>>(
      static_cast<uint8_t*>(dst), bounds, rows, cols);
  return cudaPeekAtLastError();
}
