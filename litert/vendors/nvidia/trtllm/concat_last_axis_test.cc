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

#include "litert/vendors/nvidia/trtllm/concat_last_axis.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"

namespace litert::nvidia {
namespace {

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  bool Allocate(size_t bytes) {
    if (bytes == 0) return true;
    return cudaMalloc(&ptr, bytes) == cudaSuccess;
  }
};

void FillDeterministicBytes(std::vector<uint8_t>* out, uint32_t seed) {
  uint32_t state = seed;
  for (size_t i = 0; i < out->size(); ++i) {
    state = state * 1664525u + 1013904223u;
    const uint8_t low = static_cast<uint8_t>((state >> 16) & 0xffu);
    (*out)[i] = static_cast<uint8_t>(low ^ (i * 131u));
  }
}

void RunAndCheckBitExact(int32_t outer_rows, int32_t element_bytes,
                         const std::vector<int32_t>& widths,
                         size_t output_misalign_elements = 0) {
  LiteRtNvidiaConcatLastAxisShape shape{};
  shape.num_inputs = static_cast<int32_t>(widths.size());
  shape.outer_rows = outer_rows;
  shape.element_bytes = element_bytes;
  int32_t total_width = 0;
  for (size_t k = 0; k < widths.size(); ++k) {
    shape.widths[k] = widths[k];
    total_width += widths[k];
  }
  ASSERT_TRUE(LiteRtNvidiaConcatLastAxisSupports(&shape));

  const size_t elem_size = static_cast<size_t>(element_bytes);
  const size_t total_row_bytes = static_cast<size_t>(total_width) * elem_size;
  const size_t out_bytes = static_cast<size_t>(outer_rows) * total_row_bytes;
  const size_t extra_bytes = output_misalign_elements * elem_size;

  std::vector<std::vector<uint8_t>> h_inputs(widths.size());
  std::vector<ScopedDeviceBuffer> d_inputs(widths.size());
  std::vector<const void*> in_ptrs(widths.size());
  for (size_t k = 0; k < widths.size(); ++k) {
    const size_t in_row_bytes = static_cast<size_t>(widths[k]) * elem_size;
    const size_t bytes = static_cast<size_t>(outer_rows) * in_row_bytes;
    h_inputs[k].resize(bytes);
    FillDeterministicBytes(
        &h_inputs[k],
        1000u + static_cast<uint32_t>(k * 97 + outer_rows * 17 + widths[k]));
    ASSERT_TRUE(d_inputs[k].Allocate(bytes));
    ASSERT_EQ(cudaMemcpy(d_inputs[k].ptr, h_inputs[k].data(), bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    in_ptrs[k] = d_inputs[k].ptr;
  }

  ScopedDeviceBuffer d_out;
  ASSERT_TRUE(d_out.Allocate(out_bytes + extra_bytes));
  ASSERT_EQ(cudaMemset(d_out.ptr, 0xa5, out_bytes + extra_bytes), cudaSuccess);
  void* dst_ptr = static_cast<uint8_t*>(d_out.ptr) + extra_bytes;

  ASSERT_EQ(LiteRtNvidiaLaunchConcatLastAxis(&shape, in_ptrs.data(), dst_ptr,
                                             /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint8_t> got(out_bytes);
  ASSERT_EQ(cudaMemcpy(got.data(), dst_ptr, out_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);

  std::vector<uint8_t> expected(out_bytes);
  for (int32_t row = 0; row < outer_rows; ++row) {
    size_t out_offset = 0;
    for (size_t k = 0; k < widths.size(); ++k) {
      const size_t in_row_bytes = static_cast<size_t>(widths[k]) * elem_size;
      std::memcpy(expected.data() + static_cast<size_t>(row) * total_row_bytes +
                      out_offset,
                  h_inputs[k].data() + static_cast<size_t>(row) * in_row_bytes,
                  in_row_bytes);
      out_offset += in_row_bytes;
    }
  }
  ASSERT_EQ(got, expected);
}

TEST(ConcatLastAxisTest, SupportsChecksContractBounds) {
  LiteRtNvidiaConcatLastAxisShape valid = {3, 128, 2, {512, 4, 4, 0}};
  EXPECT_TRUE(LiteRtNvidiaConcatLastAxisSupports(&valid));
  valid.num_inputs = 2;
  valid.element_bytes = 4;
  EXPECT_TRUE(LiteRtNvidiaConcatLastAxisSupports(&valid));
  valid.num_inputs = 4;
  valid.widths[3] = 16;
  EXPECT_TRUE(LiteRtNvidiaConcatLastAxisSupports(&valid));

  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(nullptr));
  LiteRtNvidiaConcatLastAxisShape bad = valid;
  bad.num_inputs = 1;
  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(&bad));
  bad = valid;
  bad.num_inputs = 5;
  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(&bad));
  bad = valid;
  bad.outer_rows = 0;
  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(&bad));
  bad = valid;
  bad.element_bytes = 1;
  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(&bad));
  bad = valid;
  bad.element_bytes = 8;
  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(&bad));
  bad = valid;
  bad.widths[2] = 0;
  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(&bad));
  bad = valid;
  bad.widths[0] = std::numeric_limits<int32_t>::max();
  bad.widths[1] = 1;
  EXPECT_FALSE(LiteRtNvidiaConcatLastAxisSupports(&bad));
}

TEST(ConcatLastAxisTest, InvalidArgumentsReturnInvalidValue) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  ScopedDeviceBuffer d_buf;
  ASSERT_TRUE(d_buf.Allocate(64));
  const void* inputs[2] = {d_buf.ptr, d_buf.ptr};
  const LiteRtNvidiaConcatLastAxisShape shape = {2, 1, 2, {4, 4, 0, 0}};

  EXPECT_EQ(
      LiteRtNvidiaLaunchConcatLastAxis(nullptr, inputs, d_buf.ptr, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchConcatLastAxis(&shape, nullptr, d_buf.ptr, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchConcatLastAxis(&shape, inputs, nullptr, nullptr),
            cudaErrorInvalidValue);
  const void* null_in[2] = {d_buf.ptr, nullptr};
  EXPECT_EQ(
      LiteRtNvidiaLaunchConcatLastAxis(&shape, null_in, d_buf.ptr, nullptr),
      cudaErrorInvalidValue);
}

TEST(ConcatLastAxisTest, BitExactAcrossRowCountsWidthsAndTypes) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  const int32_t row_counts[] = {1, 3, 128, 1024};
  for (int32_t elem_bytes : {2, 4}) {
    for (int32_t rows : row_counts) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " elem_bytes=" << elem_bytes);
      // 2-way uniform aligned (swiglu gate + up pattern).
      RunAndCheckBitExact(rows, elem_bytes, {256, 256});
      // 3-way non-uniform [A, B, B] (GDN zba pattern: wide + small heads).
      RunAndCheckBitExact(rows, elem_bytes, {512, 4, 4});
      // 3-way odd widths forcing 2B/4B scalar copies.
      RunAndCheckBitExact(rows, elem_bytes, {3, 5, 1});
      // 4-way mixed aligned + odd widths.
      RunAndCheckBitExact(rows, elem_bytes, {64, 7, 16, 5});
    }
  }
  // Wide path (row_chunks >= 128) at prefill scale + non-uniform and odd tails.
  RunAndCheckBitExact(1024, 2, {2048, 2048});
  RunAndCheckBitExact(1024, 2, {2048, 16, 16});
  RunAndCheckBitExact(128, 4, {1024, 16, 16, 32});
  // Unaligned 2B destination base pointer (1-element offset in output buffer).
  RunAndCheckBitExact(128, 2, {256, 16, 16}, /*output_misalign_elements=*/1);
}

}  // namespace
}  // namespace litert::nvidia
