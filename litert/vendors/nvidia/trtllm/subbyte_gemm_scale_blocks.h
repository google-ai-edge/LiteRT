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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_SCALE_BLOCKS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_SCALE_BLOCKS_H_

#include <cstddef>
#include <cstdint>

// How the dense INT4 GEMM (subbyte_gemm.cu, Int4GemmKernel) lays the
// blockwise scales of a weight row over its input dims. Plain integer
// arithmetic that the launch and the kernel share, so that a host test
// (subbyte_gemm_scale_blocks_test.cc) can hold both to the layout of the
// scales tensor [channels, input_size / scale_block]: the scale of an input
// dim is the one of the block the dim is in, whatever the block's size.
namespace litert::nvidia::subbyte_gemm {

// The input dims whose weights a thread of the GEMM converts at a time, all
// times one scale: the smallest scale block, and the unit of every other.
inline constexpr int32_t kScaleSegment = 32;

// Whether scales per block of `scale_block` input dims lie over weight rows
// of `input_size` dims: whole segments per block and whole blocks per row.
constexpr bool ScaleBlocksFit(int32_t scale_block, int32_t input_size) {
  return scale_block >= kScaleSegment && scale_block % kScaleSegment == 0 &&
         input_size > 0 && input_size % scale_block == 0;
}

// The segments of a scale block.
constexpr int32_t ScaleBlockSegments(int32_t scale_block) {
  return scale_block / kScaleSegment;
}

// The scale blocks of a weight row.
constexpr int32_t ScaleBlocks(int32_t scale_block, int32_t input_size) {
  return input_size / scale_block;
}

// log2 of the segments of a scale block when they are a power of two (256
// input dims: 3), so that the kernel finds a segment's block by a shift; -1
// otherwise (it divides).
constexpr int32_t ScaleBlockShift(int32_t scale_block) {
  const int32_t segments = ScaleBlockSegments(scale_block);
  if (segments <= 0 || (segments & (segments - 1)) != 0) {
    return -1;
  }
  int32_t shift = 0;
  while ((int32_t{1} << shift) < segments) {
    ++shift;
  }
  return shift;
}

// The scale block of segment `segment` of a weight row (its input dims
// [32 segment, 32 segment + 32)), with the shift and the segments per block
// of the row's scale blocks. The kernel calls it, and nvcc takes a call from
// a kernel only of a function marked for the device.
#if defined(__CUDACC__)
__host__ __device__
#endif
    constexpr uint32_t ScaleBlockOfSegment(uint32_t segment, int32_t shift,
                                           uint32_t segments) {
  return shift >= 0 ? segment >> shift : segment / segments;
}

// Scale blocks of 256 input dims are eight segments, found by a
// shift of three; blocks of 96 are three, found by a division.
static_assert(ScaleBlocksFit(256, 6144) && ScaleBlockShift(256) == 3);
static_assert(ScaleBlocksFit(96, 2112) && ScaleBlockShift(96) == -1);
static_assert(ScaleBlockShift(32) == 0);
static_assert(!ScaleBlocksFit(16, 2816) && !ScaleBlocksFit(48, 2880) &&
              !ScaleBlocksFit(256, 2112));

}  // namespace litert::nvidia::subbyte_gemm

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_SCALE_BLOCKS_H_
