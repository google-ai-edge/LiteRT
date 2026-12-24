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

#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "litert/vendors/nvidia/trtllm/subbyte_gemm_scale_blocks.h"

namespace {

using litert::nvidia::subbyte_gemm::kScaleSegment;
using litert::nvidia::subbyte_gemm::ScaleBlockOfSegment;
using litert::nvidia::subbyte_gemm::ScaleBlockSegments;
using litert::nvidia::subbyte_gemm::ScaleBlockShift;
using litert::nvidia::subbyte_gemm::ScaleBlocks;
using litert::nvidia::subbyte_gemm::ScaleBlocksFit;

std::atomic<int> gemm_scale_rows_fast{-1};
std::atomic<int> gemm_async_pipeline{-1};
std::atomic<int32_t> grouped_gemm_wide_override{-1};

bool GemmScaleRowsFastEnabled() {
  const int forced = gemm_scale_rows_fast.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GEMM_SCALE_ROWS_FAST");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

bool GemmAsyncPipelineEnabled() {
  const int forced = gemm_async_pipeline.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GEMM_ASYNC_PIPELINE");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

bool PrefillRowGatingEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_PREFILL_ROW_GATING");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

bool GroupedGemmWideEnabled() {
  const int32_t forced =
      grouped_gemm_wide_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GROUPED_GEMM_WIDE");
    return value != nullptr && value[0] != '\0' &&
           std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kBlockRows = 128;  // activation rows of a block
constexpr int kBlockCols = 128;  // weight rows of a block
constexpr int kChunk = 64;  // input dims staged at a time
constexpr int kSlices = kChunk / 16;
constexpr int kChunkVectors = kChunk / 8;  // 16-byte vectors per FP16 row
// The activation rows of a thread: one vector of each per chunk.
constexpr int kThreadRows = kBlockRows * kChunkVectors / kThreads;
constexpr int kThreadRowStep = kThreads / kChunkVectors;

// Row strides are padded so that the eight rows of one ldmatrix fall in
// distinct shared-memory banks. Everything is double buffered: the chunk
// being multiplied and the next one.
constexpr int kRowBytes = kChunk * 2 + 16;
constexpr size_t kActivationBytes = static_cast<size_t>(kBlockRows) * kRowBytes;
constexpr size_t kWeightBytes = static_cast<size_t>(kBlockCols) * kRowBytes;
constexpr size_t kTableBytes = 256 * sizeof(uint32_t);
// The packed weights of a column tile for one chunk.
constexpr size_t kTileChunkBytes = static_cast<size_t>(kBlockCols) * kChunk / 2;
constexpr size_t kSharedBytes = 2 * kActivationBytes + 2 * kWeightBytes +
                                2 * kTileChunkBytes + kTableBytes;
constexpr size_t kAsyncSharedBytes = 2 * kActivationBytes + 2 * kWeightBytes +
                                     3 * kTileChunkBytes + kTableBytes;
// A warp multiplies 64 activation rows by 32 weight rows.
constexpr int kWarpRowGroups = 4;  // of 16 rows
constexpr int kWarpColGroups = 4;  // of 8 weight rows

// The grouped GEMM's block: four warps and kGroupedRows activation rows,
// half a tile; two blocks share a multiprocessor. Its packed weight rows are
// padded so that the eight a warp reads at once fall in distinct banks.
constexpr int kGroupedThreads = 128;
constexpr int kGroupedRows = kLiteRtNvidiaGroupedGemmBlockRows;
constexpr int kStages = 3;
constexpr int kPackedRowBytes = kChunk / 2 + 16;
constexpr size_t kGroupedActivationBytes =
    static_cast<size_t>(kGroupedRows) * kRowBytes;
constexpr size_t kGroupedPackedBytes =
    static_cast<size_t>(kBlockCols) * kPackedRowBytes;
constexpr size_t kGroupedSharedBytes =
    kStages * (kGroupedActivationBytes + kGroupedPackedBytes);
// Wide grouped GEMM block: 8 warps (256 threads, one block per SM) over two
// column tiles sharing one activation stage (63 KiB opt-in shared memory).
constexpr int kGroupedWideThreads = 256;
constexpr int kGroupedWideTiles = 2;
constexpr size_t kGroupedWidePackedBytes =
    static_cast<size_t>(kGroupedWideTiles) * kGroupedPackedBytes;
constexpr size_t kGroupedWideSharedBytes =
    kStages * (kGroupedActivationBytes + kGroupedWidePackedBytes);

// m16n8k16 accumulating in fp16: twice the throughput of fp32 accumulation.
__device__ __forceinline__ void Mma(uint32_t& d0, uint32_t& d1, uint32_t a0,
                                    uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ldmatrix.x4: lanes 0-7 pass the addresses of the rows of matrix 0 (eight
// 16-bit elements each), lanes 8-15 those of matrix 1, and so on. Every lane
// receives its operand fragment of each matrix.
__device__ __forceinline__ void LoadMatrixX4(uint32_t& r0, uint32_t& r1,
                                             uint32_t& r2, uint32_t& r3,
                                             const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(address));
}

__device__ __forceinline__ void CopyAsync16(void* shared_pointer,
                                            const void* global_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(address), "l"(global_pointer)
               : "memory");
}

// The same, and the global memory's 128-byte block around the source comes
// into the L2 cache: the next chunks of a weight row then read from there.
__device__ __forceinline__ void CopyAsync16Ahead(void* shared_pointer,
                                                 const void* global_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
               :
               : "r"(address), "l"(global_pointer)
               : "memory");
}

__device__ __forceinline__ void CommitAsync() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void WaitAsync() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Waits for all but the most recent group of copies.
__device__ __forceinline__ void WaitAsyncButOne() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ float2 UnpackHalves(uint32_t word) {
  return __half22float2(*reinterpret_cast<const __half2*>(&word));
}

__device__ __forceinline__ uint32_t PackHalves(float lo, float hi) {
  const __half2 packed = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

// The gate's activation: GELU (tanh or erf) or SiLU.
__device__ __forceinline__ float Gelu(float x, int gate) {
  if (gate == kLiteRtNvidiaGemmGateSilu) {
    return x / (1.0f + __expf(-x));
  }
  if (gate == kLiteRtNvidiaGemmGateGeluTanh) {
    return 0.5f * x *
           (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  }
  return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

__device__ __forceinline__ float Softcap(float x, float cap) {
  return cap > 0.0f ? cap * tanhf(x / cap) : x;
}

// Out of line: the caller validates gate == kLiteRtNvidiaGemmGateSilu when
// either softcap is positive, and keeping the softcapped epilogue out of line
// keeps the unrolled 4x4 epilogue loops small enough for LLVM to keep
// acc[kWarpRowGroups][kWarpColGroups][4] in registers (STACK:0) instead of
// spilling the 256-byte accumulator array to local memory.
__device__ __noinline__ float ActivateSoftcappedSilu(float gate_val,
                                                     float up_val,
                                                     float gate_softcap,
                                                     float up_softcap) {
  const float g_cap = Softcap(gate_val, gate_softcap);
  const float u_cap = Softcap(up_val, up_softcap);
  return (g_cap / (1.0f + __expf(-gate_val))) * u_cap;
}

// One block per activation row: row_scale[m] is the power of two that brings
// the largest magnitude of the row into [0.5, 1). The rows times it, in FP16,
// are laid out as scaled[row tile][chunk][row of the tile][kChunk], so that
// a block of the GEMM reads one contiguous tile per chunk.
// With `norm_scale`, the row is first RMS-normalized: x * rsqrt(mean(x^2) +
// norm_eps) * norm_scale[k] * norm_multiplier.
__global__ void __launch_bounds__(kThreads)
    ScaleRowsKernel(const __nv_bfloat16* __restrict__ activation,
                    const int32_t* __restrict__ row_indices, int input_size,
                    const float* __restrict__ norm_scale, float norm_eps,
                    float norm_multiplier, float* __restrict__ row_scale,
                    __half* __restrict__ scaled) {
  __shared__ float max_s[kWarps];
  __shared__ float squares_s[kWarps];
  // A gathered row, a zero row for index -1, or nothing for an index below
  // -1 (a row of an unused tile).
  const int source =
      row_indices == nullptr ? static_cast<int>(blockIdx.x) : row_indices[blockIdx.x];
  if (source < -1) return;
  const __nv_bfloat162* row =
      source < 0 ? nullptr
                 : reinterpret_cast<const __nv_bfloat162*>(
                       activation + static_cast<size_t>(source) * input_size);
  // The norm factor of the row, if any, then the largest magnitude after it.
  float norm_factor = 1.0f;
  if (norm_scale != nullptr && row != nullptr) {
    float squares = 0.0f;
    for (int i = threadIdx.x; i < input_size / 2; i += kThreads) {
      const float2 values = __bfloat1622float2(row[i]);
      squares = fmaf(values.x, values.x, squares);
      squares = fmaf(values.y, values.y, squares);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      squares += __shfl_xor_sync(0xffffffffu, squares, offset);
    }
    if (threadIdx.x % 32 == 0) squares_s[threadIdx.x / 32] = squares;
    __syncthreads();
    squares = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) squares += squares_s[w];
    norm_factor =
        rsqrtf(squares / static_cast<float>(input_size) + norm_eps) *
        norm_multiplier;
  }
  auto value_at = [&](int i) -> float2 {
    float2 values = __bfloat1622float2(row[i]);
    if (norm_scale != nullptr) {
      const float2 scales = reinterpret_cast<const float2*>(norm_scale)[i];
      values.x *= norm_factor * scales.x;
      values.y *= norm_factor * scales.y;
    }
    return values;
  };
  float largest = 0.0f;
  for (int i = threadIdx.x; row != nullptr && i < input_size / 2; i += kThreads) {
    const float2 values = value_at(i);
    largest = fmaxf(largest, fmaxf(fabsf(values.x), fabsf(values.y)));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
  }
  if (threadIdx.x % 32 == 0) {
    max_s[threadIdx.x / 32] = largest;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    largest = fmaxf(largest, max_s[w]);
  }
  // Rows of zeros, and rows with an infinity or a NaN, stay as they are.
  int exponent = 0;
  if (largest > 0.0f && largest < INFINITY) {
    frexpf(largest, &exponent);
  }
  const float scale = ldexpf(1.0f, -exponent);
  if (threadIdx.x == 0) {
    row_scale[blockIdx.x] = scale;
  }
  const size_t tile = blockIdx.x / kBlockRows;
  const size_t tile_row = blockIdx.x % kBlockRows;
  __half2* out = reinterpret_cast<__half2*>(
      scaled + tile * kBlockRows * input_size + tile_row * kChunk);
  for (int i = threadIdx.x; i < input_size / 2; i += kThreads) {
    const float2 values =
        row == nullptr ? make_float2(0.0f, 0.0f) : value_at(i);
    out[static_cast<size_t>(i / (kChunk / 2)) * (kBlockRows * kChunk / 2) +
        i % (kChunk / 2)] =
        __floats2half2_rn(values.x * scale, values.y * scale);
  }
}

// Single-pass register-cached variant of ScaleRowsKernel for
// input_size <= 4096: loads each row element once and reads norm_scale once,
// preserving the exact FP32 accumulation and rounding order of ScaleRowsKernel.
template <bool kHasNorm, int kMaxPairs>
__global__ void __launch_bounds__(kThreads)
    ScaleRowsFastKernel(const __nv_bfloat16* __restrict__ activation,
                        const int32_t* __restrict__ row_indices, int input_size,
                        const float* __restrict__ norm_scale, float norm_eps,
                        float norm_multiplier, float* __restrict__ row_scale,
                        __half* __restrict__ scaled) {
  __shared__ float max_s[kWarps];
  __shared__ float squares_s[kWarps];
  const int source = row_indices == nullptr ? static_cast<int>(blockIdx.x)
                                            : row_indices[blockIdx.x];
  if (source < -1) return;
  const __nv_bfloat162* row =
      source < 0 ? nullptr
                 : reinterpret_cast<const __nv_bfloat162*>(
                       activation + static_cast<size_t>(source) * input_size);
  const size_t tile = blockIdx.x / kBlockRows;
  const size_t tile_row = blockIdx.x % kBlockRows;
  __half2* out = reinterpret_cast<__half2*>(
      scaled + tile * kBlockRows * input_size + tile_row * kChunk);
  const int pairs = input_size / 2;
  if (row == nullptr) {
    if (threadIdx.x == 0) {
      row_scale[blockIdx.x] = 1.0f;
    }
    const __half2 zero = __floats2half2_rn(0.0f, 0.0f);
    for (int i = threadIdx.x; i < pairs; i += kThreads) {
      out[static_cast<size_t>(i / (kChunk / 2)) * (kBlockRows * kChunk / 2) +
          i % (kChunk / 2)] = zero;
    }
    return;
  }
  float2 vals[kMaxPairs];
  float squares = 0.0f;
#pragma unroll
  for (int k = 0; k < kMaxPairs; ++k) {
    const int i = threadIdx.x + k * kThreads;
    if (i < pairs) {
      const __nv_bfloat162 raw =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          __ldg(&row[i]);
#else
          row[i];
#endif
      const float2 values = __bfloat1622float2(raw);
      vals[k] = values;
      if constexpr (kHasNorm) {
        squares = fmaf(values.x, values.x, squares);
        squares = fmaf(values.y, values.y, squares);
      }
    } else {
      vals[k] = make_float2(0.0f, 0.0f);
    }
  }
  float norm_factor = 1.0f;
  if constexpr (kHasNorm) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      squares += __shfl_xor_sync(0xffffffffu, squares, offset);
    }
    if (threadIdx.x % 32 == 0) squares_s[threadIdx.x / 32] = squares;
    __syncthreads();
    squares = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) squares += squares_s[w];
    norm_factor = rsqrtf(squares / static_cast<float>(input_size) + norm_eps) *
                  norm_multiplier;
  }
  const float2* norm_vec =
      kHasNorm ? reinterpret_cast<const float2*>(norm_scale) : nullptr;
  float largest = 0.0f;
#pragma unroll
  for (int k = 0; k < kMaxPairs; ++k) {
    const int i = threadIdx.x + k * kThreads;
    if (i < pairs) {
      float2 values = vals[k];
      if constexpr (kHasNorm) {
        const float2 scales =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __ldg(&norm_vec[i]);
#else
            norm_vec[i];
#endif
        values.x *= norm_factor * scales.x;
        values.y *= norm_factor * scales.y;
        vals[k] = values;
      }
      largest = fmaxf(largest, fmaxf(fabsf(values.x), fabsf(values.y)));
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
  }
  if (threadIdx.x % 32 == 0) {
    max_s[threadIdx.x / 32] = largest;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    largest = fmaxf(largest, max_s[w]);
  }
  int exponent = 0;
  if (largest > 0.0f && largest < INFINITY) {
    frexpf(largest, &exponent);
  }
  const float scale = ldexpf(1.0f, -exponent);
  if (threadIdx.x == 0) {
    row_scale[blockIdx.x] = scale;
  }
#pragma unroll
  for (int k = 0; k < kMaxPairs; ++k) {
    const int i = threadIdx.x + k * kThreads;
    if (i < pairs) {
      const float2 values = vals[k];
      out[static_cast<size_t>(i / (kChunk / 2)) * (kBlockRows * kChunk / 2) +
          i % (kChunk / 2)] =
          __floats2half2_rn(values.x * scale, values.y * scale);
    }
  }
}

void LaunchScaleRows(const void* activation, const int32_t* row_indices,
                     int32_t rows, int32_t input_size, const float* norm_scale,
                     float norm_eps, float norm_multiplier, float* row_scale,
                     void* scaled, cudaStream_t stream) {
  const __nv_bfloat16* act_ptr =
      static_cast<const __nv_bfloat16*>(activation);
  __half* out_ptr = static_cast<__half*>(scaled);
  // Rows wider than 4096 keep the two-pass kernel: caching 16 pairs per thread
  // measured slower than it (83 to 128 us for [1024, 6144] on an H100).
  if (!GemmScaleRowsFastEnabled() || input_size > 4096) {
    ScaleRowsKernel<<<rows, kThreads, 0, stream>>>(
        act_ptr, row_indices, input_size, norm_scale, norm_eps,
        norm_multiplier, row_scale, out_ptr);
    return;
  }
  const bool has_norm = norm_scale != nullptr;
  if (input_size <= 2048) {
    if (has_norm) {
      ScaleRowsFastKernel<true, 4><<<rows, kThreads, 0, stream>>>(
          act_ptr, row_indices, input_size, norm_scale, norm_eps,
          norm_multiplier, row_scale, out_ptr);
    } else {
      ScaleRowsFastKernel<false, 4><<<rows, kThreads, 0, stream>>>(
          act_ptr, row_indices, input_size, nullptr, norm_eps, norm_multiplier,
          row_scale, out_ptr);
    }
    return;
  }
  if (has_norm) {
    ScaleRowsFastKernel<true, 8><<<rows, kThreads, 0, stream>>>(
        act_ptr, row_indices, input_size, norm_scale, norm_eps, norm_multiplier,
        row_scale, out_ptr);
  } else {
    ScaleRowsFastKernel<false, 8><<<rows, kThreads, 0, stream>>>(
        act_ptr, row_indices, input_size, nullptr, norm_eps, norm_multiplier,
        row_scale, out_ptr);
  }
}

// One block per activation row: the sums of the row's scaled FP16 activations
// (the pre-pass's `scaled`) over each scale block of `segments` 32-dim
// segments, block_sums[row][block], in FP32. The zero points of a row's
// weights multiply them (Int4GemmKernel, kAnyBlock). Warp w sums the blocks
// w, w + kWarps, ...: lane l the values at position l of the block's segments
// in their order, then the lanes in pairs. The order is fixed, so that a host
// repeats the sums bit for bit (subbyte_gemm_reference.h).
__global__ void __launch_bounds__(kThreads)
    BlockSumsKernel(const __half* __restrict__ scaled, int input_size,
                    int segments, float* __restrict__ block_sums) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const size_t tile = blockIdx.x / kBlockRows;
  const size_t tile_row = blockIdx.x % kBlockRows;
  // Input dim d of the row is value d % kChunk of the row in chunk d / kChunk
  // of its tile.
  const __half* row =
      scaled + tile * kBlockRows * input_size + tile_row * kChunk;
  const int blocks = input_size / (segments * kScaleSegment);
  for (int block = warp; block < blocks; block += kWarps) {
    float sum = 0.0f;
    for (int segment = 0; segment < segments; ++segment) {
      const int dim = (block * segments + segment) * kScaleSegment + lane;
      sum += __half2float(
          row[static_cast<size_t>(dim / kChunk) * (kBlockRows * kChunk) +
              dim % kChunk]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
      block_sums[static_cast<size_t>(blockIdx.x) * blocks + block] = sum;
    }
  }
}

void LaunchBlockSums(const void* scaled, int32_t rows, int32_t input_size,
                     int32_t scale_block, float* block_sums,
                     cudaStream_t stream) {
  BlockSumsKernel<<<rows, kThreads, 0, stream>>>(
      static_cast<const __half*>(scaled), input_size,
      ScaleBlockSegments(scale_block), block_sums);
}

// Where a block's weights and scales are: dense row-major weights, or the
// interleaved experts of a grouped GEMM (LiteRtNvidiaGroupedGemmWeights).
struct WeightAddressing {
  const uint8_t* gate;
  const uint8_t* up;
  const void* gate_scales;
  const void* up_scales;
  uint64_t channel_stride;
  uint64_t scale_channel_stride;
  uint64_t expert_stride;
  uint64_t expert_scale_stride;
  const int32_t* tile_experts;
  // Compact scales (see LiteRtNvidiaGroupedGemmWeights).
  const void* gate_scale_max;
  const void* up_scale_max;
  uint64_t max_channel_stride;
  uint64_t max_expert_stride;
  int32_t compact_scales;
  const int32_t* row_source;
  // The output row of each row of a GEMM that gathers its rows (kGather), or
  // null (LiteRtNvidiaGroupedGemmWeights::row_target).
  const int32_t* row_target;
  // Rows per tile indexed by tile_experts (64 or 128).
  int32_t grouped_tile_rows;
  // Nonzero: skip inactive 16-row groups in Int4GroupedGemmKernel (requires
  // row_source != nullptr).
  int32_t row_gating;
  // 0 or 4: INT4 nibbles; 2: INT2 crumbs (Int4GroupedGemmKernel, blockwise).
  int32_t weight_bits;
  // With weight_bits == 2: 0 = two's-complement q; 1 = centered 2q + 1.
  int32_t centered;
  // Optional softcaps for gated SiLU prefill (0 disables).
  float gate_softcap;
  float up_softcap;
};

// The dense GEMM's weights with FP16 scales per block of any multiple of 32
// input dims (Int4GemmKernel's kAnyBlock): scale_channel_stride then counts
// the blocks of a weight row, and the scale of a row's 32-dim segment is the
// one of the block the segment is in.
struct AnyBlockAddressing : WeightAddressing {
  // The segments of a scale block, and their log2 when a power of two, -1
  // otherwise (ScaleBlockOfSegment).
  uint32_t scale_segments;
  int32_t scale_shift;
  // Optional (null: none): an FP32 zero point beside each scale, laid out as
  // the scales are ([channels, blocks], with a gate the up projection's at
  // up_zero_points), and the sums of each activation row's scaled values
  // over each scale block ([rows, blocks], BlockSumsKernel).
  const float* gate_zero_points;
  const float* up_zero_points;
  const float* block_sums;
  // The scale blocks of a weight row.
  int32_t scale_blocks;
};

// What the dense GEMM's kernel takes its weights by. The instances without
// kAnyBlock take what they took before it existed.
template <bool kAnyBlock>
using GemmAddressing =
    std::conditional_t<kAnyBlock, AnyBlockAddressing, WeightAddressing>;

// The dense GEMM. Its grid is (rows / kBlockRows, column tiles): the blocks
// that read the same weights are adjacent, so the weights come from memory
// once, and its activations (a prefill chunk's 1,024 rows) stay in the L2
// cache. kGrouped: the grouped GEMM whose weights are in host memory; its
// grid is (column tiles, rows / kBlockRows), the blocks of a row tile
// adjacent as in the grouped kernel, and a block multiplies a whole tile of
// the expert addressing.tile_experts names. A block
// multiplies kBlockRows activation rows by the kBlockCols weight rows of its
// column tile: the channels [n0, n0 + kBlockCols), or with a gate the
// channels [n0, n0 + kBlockCols / 2) of the gate projection followed by the
// same channels of the up projection. Warp w owns the 64 rows w / 4 and the
// 32 weight rows w % 4 of those: four row groups times four column groups
// per k-slice, from six ldmatrix.
//
// A multiprocessor has four tensor units, one per two warps of the block,
// and they are the bottleneck: a unit that waits costs throughput. The block
// walks the input dims in chunks. While it multiplies one chunk, the
// activations of the next and the packed weights of the one after are
// copied into shared memory, and every thread converts the packed weights
// of the next chunk, one word of eight weights per k-slice.
// kBlockwise: `scales` are FP16 per block of 32 input dims ([channels,
// input_size / 32]) and multiply the weights as they are converted; otherwise
// they are BF16 per channel and multiply the sums.
// kGather (kGrouped only): the tile's rows are gathered from source rows and
// their outputs go where addressing.row_target says, as in the grouped
// GEMM's own kernel (Int4GroupedGemmKernel); a row without a source is a row
// of zeros, where the rows of a tile past its expert's were multiplied as
// they happened to be.
// kAnyBlock (kBlockwise, dense only): the FP16 scales are per block of any
// multiple of 32 input dims ([channels, input_size / block],
// AnyBlockAddressing). A thread's 32 weights of a chunk are still times one
// scale, the one of the block they are in, so the products of a row are those
// of the same scales repeated per 32 input dims, bit for bit. With kZeroPoints
// (addressing.gate_zero_points != nullptr), a weight is s * (q - z): the block
// multiplies q * s in the K-loop, then stages tiled -(s * z) factors and
// activation block sums cooperatively through shared memory so the zero-point
// term is accumulated in the exact block order of ZeroPointTermReference with
// only four live FP32 registers.
template <typename T>
__device__ __forceinline__ T LoadRo(const T* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <bool kBlockwise, bool kGrouped, bool kGather = false,
          bool kAsyncPipeline = false, bool kAnyBlock = false,
          bool kZeroPoints = false>
__global__ void __launch_bounds__(kThreads, 1)
    Int4GemmKernel(const __half* __restrict__ activation,
                   const GemmAddressing<kAnyBlock> addressing,
                   const float* __restrict__ row_scale, int input_size,
                   int output_size, int gate,
                   __nv_bfloat16* __restrict__ output) {
  static_assert(!kAnyBlock || (kBlockwise && !kGrouped && !kGather),
                "Scale blocks of any size are the dense blockwise GEMM's");
  static_assert(!kZeroPoints || kAnyBlock,
                "Zero points require the any-block dense blockwise GEMM");
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* activation_s = smem;
  unsigned char* weight_s = smem + 2 * kActivationBytes;
  unsigned char* packed_s = weight_s + 2 * kWeightBytes;
  uint32_t* table_s = reinterpret_cast<uint32_t*>(
      packed_s + (kAsyncPipeline ? 3 : 2) * kTileChunkBytes);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = (kGrouped ? blockIdx.y : blockIdx.x) * kBlockRows;
  const int block_channels = gate != 0 ? kBlockCols / 2 : kBlockCols;
  const int n0 = (kGrouped ? blockIdx.x : blockIdx.y) * block_channels;
  const int chunks = input_size / kChunk;

  // table[byte] = the two INT4 values of the byte as FP16.
  {
    const int lo = ((tid & 15) ^ 8) - 8;
    const int hi = ((tid >> 4) ^ 8) - 8;
    table_s[tid] = PackHalves(static_cast<float>(lo), static_cast<float>(hi));
  }

  // A thread copies the vectors tid, tid + kThreads, ... of the tile of a
  // chunk, one of each of kThreadRows activation rows, and copies and
  // converts half of the 32 bytes a chunk takes from one weight row. The
  // weight rows of the block are the channels [n0, n0 + block_channels) of
  // the row-major weights, with a gate of the gate projection followed by
  // the up projection. Channels past the last one read the last one; their
  // products are not stored.
  const int a_vector = tid % kChunkVectors;
  const int a_row = tid / kChunkVectors;
  const __half* activation_tile =
      activation + static_cast<size_t>(m0) * input_size + tid * 8;
  const int w_row = tid / 2;
  const int w_channel = min(n0 + w_row % block_channels, output_size - 1);
  const int expert = kGrouped ? addressing.tile_experts[blockIdx.y] : 0;
  if (expert < 0) return;  // an unused tile of a grouped GEMM
  const bool up_half = w_row / block_channels != 0;
  const uint8_t* weight_row =
      (up_half ? addressing.up : addressing.gate) +
      expert * addressing.expert_stride +
      static_cast<uint64_t>(w_channel) * addressing.channel_stride +
      (tid % 2) * 16;
  unsigned char* activation_thread =
      activation_s + a_row * kRowBytes + a_vector * 16;
  unsigned char* packed_thread = packed_s + tid * 16;
  unsigned char* weight_thread =
      weight_s + w_row * kRowBytes + (tid % 2) * 64;
  // The thread's 32 weights of a chunk are one block: its scale, for chunk c,
  // is block 2 c + (tid % 2) of the thread's channel.
  const uint64_t scale_offset =
      expert * addressing.expert_scale_stride +
      static_cast<uint64_t>(w_channel) * addressing.scale_channel_stride +
      (tid % 2);
  const void* scale_base =
      up_half ? addressing.up_scales : addressing.gate_scales;
  const __half* block_scales = static_cast<const __half*>(scale_base) + scale_offset;
  const uint8_t* block_fractions =
      static_cast<const uint8_t*>(scale_base) + scale_offset;
  float row_max = 0.0f;
  if constexpr (kBlockwise) {
    if (addressing.compact_scales != 0) {
      const __half* maxima = static_cast<const __half*>(
          up_half ? addressing.up_scale_max : addressing.gate_scale_max);
      row_max = __half2float(
                    maxima[expert * addressing.max_expert_stride +
                           static_cast<uint64_t>(w_channel) *
                               addressing.max_channel_stride]) *
                (1.0f / 255.0f);
    }
  }
  auto scale_of = [&](int chunk) -> __half2 {
    if constexpr (kAnyBlock) {
      // The thread's 32 weights of chunk c are segment 2 c + (tid % 2) of its
      // channel's row, whose scales start (tid % 2) before block_scales.
      const uint32_t segment =
          2u * static_cast<uint32_t>(chunk) + static_cast<uint32_t>(tid % 2);
      return __half2half2((block_scales - (tid % 2))[ScaleBlockOfSegment(
          segment, addressing.scale_shift, addressing.scale_segments)]);
    } else if constexpr (kBlockwise) {
      if (addressing.compact_scales != 0) {
        return __half2half2(__float2half_rn(
            row_max * static_cast<float>(block_fractions[2 * chunk])));
      }
      return __half2half2(block_scales[2 * chunk]);
    } else {
      return __half2half2(__float2half(1.0f));
    }
  };

  // kGather: where the thread's vectors of its rows' sources start, null for
  // a row without a source, whose vectors are zeros in both buffers from
  // here on (no copy ever lands there).
  const __half* source_rows[kThreadRows];
  if constexpr (kGather) {
#pragma unroll
    for (int j = 0; j < kThreadRows; ++j) {
      const int source =
          addressing.row_source[m0 + a_row + j * kThreadRowStep];
      source_rows[j] = nullptr;
      if (source >= 0) {
        source_rows[j] =
            activation +
            static_cast<size_t>(source / kBlockRows) * kBlockRows * input_size +
            (source % kBlockRows) * kChunk + a_vector * 8;
        continue;
      }
#pragma unroll
      for (int buffer = 0; buffer < 2; ++buffer) {
        *reinterpret_cast<uint4*>(activation_thread +
                                  buffer * kActivationBytes +
                                  j * kThreadRowStep * kRowBytes) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  // `buffer` is the parity of the chunk.
  auto copy_activation = [&](int chunk, int buffer) {
#pragma unroll
    for (int j = 0; j < kThreadRows; ++j) {
      unsigned char* vector = activation_thread + buffer * kActivationBytes +
                              j * kThreadRowStep * kRowBytes;
      if constexpr (kGather) {
        if (source_rows[j] != nullptr) {
          CopyAsync16(vector,
                      source_rows[j] +
                          static_cast<size_t>(chunk) * kBlockRows * kChunk);
        }
      } else {
        CopyAsync16(vector,
                    activation_tile +
                        static_cast<size_t>(chunk) * kBlockRows * kChunk +
                        j * kThreads * 8);
      }
    }
  };
  auto copy_packed = [&](int chunk, int buffer) {
    void* dst = packed_thread + buffer * kTileChunkBytes;
    const void* src = weight_row + static_cast<size_t>(chunk) * (kChunk / 2);
    if constexpr (kAsyncPipeline) {
      CopyAsync16Ahead(dst, src);
    } else {
      CopyAsync16(dst, src);
    }
  };
  auto packed = [&](int buffer) {
    return *reinterpret_cast<const int4*>(packed_thread +
                                          buffer * kTileChunkBytes);
  };
  // Four bytes are eight weights: one 16-byte vector of FP16, times the
  // block's scale when the scales are blockwise.
  auto convert = [&](uint32_t word, __half2 scale) {
    int4 values =
        make_int4(table_s[word & 0xff], table_s[(word >> 8) & 0xff],
                  table_s[(word >> 16) & 0xff], table_s[word >> 24]);
    if constexpr (kBlockwise) {
      auto scaled = [&](int value) {
        __half2 pair = *reinterpret_cast<const __half2*>(&value);
        pair = __hmul2(pair, scale);
        return *reinterpret_cast<const int*>(&pair);
      };
      values.x = scaled(values.x);
      values.y = scaled(values.y);
      values.z = scaled(values.z);
      values.w = scaled(values.w);
    }
    return values;
  };
  auto store = [&](int buffer, int index, int4 vector) {
    *reinterpret_cast<int4*>(weight_thread + buffer * kWeightBytes +
                             index * 16) = vector;
  };

  const int warp_row = (warp / 4) * 64;
  const int warp_col = (warp % 4) * 32;
  float acc[kWarpRowGroups][kWarpColGroups][4];
  uint32_t sums[kWarpRowGroups][kWarpColGroups][2];
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      acc[rg][cg][0] = acc[rg][cg][1] = acc[rg][cg][2] = acc[rg][cg][3] = 0.0f;
      sums[rg][cg][0] = sums[rg][cg][1] = 0;
    }
  }

  // Per-lane operand addresses. A 16x16 "A" operand is {rows 0-7, rows 8-15}
  // x {dims 0-7, dims 8-15}.
  const unsigned char* activation_lane =
      activation_s +
      (warp_row + (lane & 7) + ((lane >> 3) & 1) * 8) * kRowBytes +
      (lane >> 4) * 16;
  // "B" (dims x weight rows): matrices {0, 1} are weight rows 0-7 at dims
  // {0-7, 8-15} of the slice, matrices {2, 3} weight rows 8-15.
  const unsigned char* weight_lane =
      weight_s + (warp_col + (lane & 7) + (lane >> 4) * 8) * kRowBytes +
      ((lane >> 3) & 1) * 16;

  struct Operands {
    uint32_t a[kWarpRowGroups][4];
    uint32_t b[kWarpColGroups / 2][4];
  };
  auto load_operands = [&](int buffer, int slice, Operands& operands) {
    const unsigned char* a_slice =
        activation_lane + buffer * kActivationBytes + slice * 32;
    const unsigned char* w_slice =
        weight_lane + buffer * kWeightBytes + slice * 32;
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
      LoadMatrixX4(operands.a[rg][0], operands.a[rg][1], operands.a[rg][2],
                   operands.a[rg][3], a_slice + rg * 16 * kRowBytes);
    }
#pragma unroll
    for (int pair = 0; pair < kWarpColGroups / 2; ++pair) {
      LoadMatrixX4(operands.b[pair][0], operands.b[pair][1],
                   operands.b[pair][2], operands.b[pair][3],
                   w_slice + pair * 16 * kRowBytes);
    }
  };

  Operands operands;
  int4 words = make_int4(0, 0, 0, 0);
  __half2 next_scale = scale_of(0);
  if constexpr (kAsyncPipeline) {
    // Stage chunk 0 and prefetch packed chunks 1 and 2 into separate async
    // groups so packed copies remain in flight across weight conversion and
    // matrix multiplies without blocking activation readiness.
    copy_activation(0, 0);
    copy_packed(0, 0);
    CommitAsync();
    if (chunks > 1) {
      copy_packed(1, 1);
    }
    CommitAsync();
    WaitAsyncButOne();
    __syncthreads();  // the table too
    {
      const int4 initial_words = packed(0);
      store(0, 0, convert(initial_words.x, next_scale));
      store(0, 1, convert(initial_words.y, next_scale));
      store(0, 2, convert(initial_words.z, next_scale));
      store(0, 3, convert(initial_words.w, next_scale));
    }
    if (chunks > 2) {
      copy_packed(2, 2);
    }
    CommitAsync();
    if (chunks > 1) {
      next_scale = scale_of(1);
    }
    WaitAsyncButOne();
    __syncthreads();
    load_operands(0, 0, operands);
    if (chunks > 1) {
      words = packed(1);
    }
  } else {
    // Chunks 0 and 1 of the packed weights and chunk 0 of the activations.
    copy_activation(0, 0);
    copy_packed(0, 0);
    if (chunks > 1) {
      copy_packed(1, 1);
    }
    CommitAsync();
    WaitAsync();
    __syncthreads();  // the table too
    {
      const int4 initial_words = packed(0);
      store(0, 0, convert(initial_words.x, next_scale));
      store(0, 1, convert(initial_words.y, next_scale));
      store(0, 2, convert(initial_words.z, next_scale));
      store(0, 3, convert(initial_words.w, next_scale));
    }
    __syncthreads();

    // Nothing in the loop waits for memory. The copies of a chunk start a
    // chunk (activations) or two (packed weights) before the block needs
    // them; the operands of a k-slice are in registers, and the weights of the
    // next chunk converted, a k-slice before.
    load_operands(0, 0, operands);
    if (chunks > 1) {
      words = packed(1);
    }
  }
  int slot_next = 2;
  int slot_prefetch = 0;
  for (int chunk = 0; chunk < chunks; chunk += 2) {
#pragma unroll
    for (int buffer = 0; buffer < 2; ++buffer) {
      const int current = chunk + buffer;
      const bool more = current + 1 < chunks;
      __half2 after_scale = next_scale;
      if constexpr (kAsyncPipeline) {
        if (more) {
          copy_activation(current + 1, buffer ^ 1);
        }
        CommitAsync();
        if (current + 3 < chunks) {
          copy_packed(current + 3, slot_prefetch);
        }
        CommitAsync();
        if (current + 2 < chunks) {
          after_scale = scale_of(current + 2);
        }
      } else {
        if (more) {
          copy_activation(current + 1, buffer ^ 1);
        }
        if (current + 2 < chunks) {
          copy_packed(current + 2, buffer);
        }
        CommitAsync();
        if (more) {
          next_scale = scale_of(current + 1);
        }
      }
      const uint32_t next_words[4] = {
          static_cast<uint32_t>(words.x), static_cast<uint32_t>(words.y),
          static_cast<uint32_t>(words.z), static_cast<uint32_t>(words.w)};
      // With an odd number of chunks the last buffer holds no chunk.
      if (current < chunks) {
#pragma unroll
        for (int slice = 0; slice < kSlices; ++slice) {
          Operands next;
          if (slice + 1 < kSlices) {
            load_operands(buffer, slice + 1, next);
          }
          const int4 converted = convert(next_words[slice], next_scale);
#pragma unroll
          for (int pair = 0; pair < kWarpColGroups / 2; ++pair) {
#pragma unroll
            for (int rg = 0; rg < kWarpRowGroups; ++rg) {
              Mma(sums[rg][2 * pair][0], sums[rg][2 * pair][1],
                  operands.a[rg][0], operands.a[rg][1], operands.a[rg][2],
                  operands.a[rg][3], operands.b[pair][0], operands.b[pair][1]);
              Mma(sums[rg][2 * pair + 1][0], sums[rg][2 * pair + 1][1],
                  operands.a[rg][0], operands.a[rg][1], operands.a[rg][2],
                  operands.a[rg][3], operands.b[pair][2], operands.b[pair][3]);
            }
          }
          if (more) {
            store(buffer ^ 1, slice, converted);
          }
          if (slice + 1 < kSlices) {
            operands = next;
          }
        }
      }
      if (buffer == 1) {
        // The fp16 sums cover two chunks: 128 products.
#pragma unroll
        for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
          for (int cg = 0; cg < kWarpColGroups; ++cg) {
            const float2 lo = UnpackHalves(sums[rg][cg][0]);
            const float2 hi = UnpackHalves(sums[rg][cg][1]);
            acc[rg][cg][0] += lo.x;
            acc[rg][cg][1] += lo.y;
            acc[rg][cg][2] += hi.x;
            acc[rg][cg][3] += hi.y;
            sums[rg][cg][0] = sums[rg][cg][1] = 0;
          }
        }
      }
      if constexpr (kAsyncPipeline) {
        WaitAsyncButOne();
        __syncthreads();
        if (more) {
          load_operands(buffer ^ 1, 0, operands);
          if (current + 2 < chunks) {
            words = packed(slot_next);
          }
          next_scale = after_scale;
        }
        const int rotated = slot_prefetch == 2 ? 0 : slot_prefetch + 1;
        slot_next = slot_prefetch;
        slot_prefetch = rotated;
      } else {
        WaitAsync();
        __syncthreads();
        if (more) {
          load_operands(buffer ^ 1, 0, operands);
          words = packed(buffer);
        }
      }
    }
  }
  if constexpr (kAsyncPipeline) {
    WaitAsync();
  }

  // acc[rg][cg][{0, 1}] are row 16 rg + g, weight rows 8 cg + 2t + {0, 1} of
  // the warp's tile; acc[rg][cg][{2, 3}] row 16 rg + g + 8.
  if constexpr (kZeroPoints) {
    // Stage tiled -(scale * zero_point) factors and row block sums into the
    // shared memory freed by the K-loop, reducing each tile in exact
    // block = 0..blocks-1 order (bit-identical to ZeroPointTermReference) with
    // four live FP32 registers per thread instead of term[4][4][4].
    constexpr int kZeroTileBlocks = 16;
    constexpr int kFactorStride = kBlockCols + 2;
    constexpr int kSumsStride = kBlockRows + 1;
    constexpr int kLoadRowStep = kThreads / kZeroTileBlocks;
    static_assert(kBlockCols == kBlockRows &&
                      kBlockCols % kLoadRowStep == 0,
                  "Cooperative zero-point loader requires 128x128 tiles");
    static_assert((static_cast<size_t>(kBlockRows) * kBlockCols +
                   static_cast<size_t>(kZeroTileBlocks) * kFactorStride +
                   static_cast<size_t>(kZeroTileBlocks) * kSumsStride) *
                          sizeof(float) <=
                      kSharedBytes,
                  "Zero-point shared staging must fit in kSharedBytes");
    float* term_s = reinterpret_cast<float*>(smem);
    float* factor_s = term_s + kBlockRows * kBlockCols;
    float* sums_s = factor_s + kZeroTileBlocks * kFactorStride;
    const int blocks = addressing.scale_blocks;
    const int load_b = tid & (kZeroTileBlocks - 1);
    const int load_rc0 = tid / kZeroTileBlocks;
    __syncthreads();  // K-loop shared buffers are no longer read.
    for (int b0 = 0; b0 < blocks; b0 += kZeroTileBlocks) {
      const int tile_blocks = min(kZeroTileBlocks, blocks - b0);
      const int b = b0 + load_b;
      if (load_b < tile_blocks) {
#pragma unroll
        for (int step = 0; step < kBlockCols / kLoadRowStep; ++step) {
          const int rc = load_rc0 + step * kLoadRowStep;
          const bool up = rc >= block_channels;
          const uint64_t ch = static_cast<uint64_t>(
              min(n0 + (up ? rc - block_channels : rc), output_size - 1));
          const uint64_t idx = ch * addressing.scale_channel_stride + b;
          const __half* s_ptr = static_cast<const __half*>(
              up ? addressing.up_scales : addressing.gate_scales);
          const float* z_ptr =
              up ? addressing.up_zero_points : addressing.gate_zero_points;
          factor_s[load_b * kFactorStride + rc] =
              -(__half2float(LoadRo(s_ptr + idx)) * LoadRo(z_ptr + idx));
          sums_s[load_b * kSumsStride + rc] = LoadRo(
              addressing.block_sums + static_cast<size_t>(m0 + rc) * blocks +
              b);
        }
      }
      __syncthreads();
      const bool first_tile = b0 == 0;
      const bool last_tile = b0 + tile_blocks == blocks;
#pragma unroll
      for (int rg = 0; rg < kWarpRowGroups; ++rg) {
        const int r_lo = warp_row + rg * 16 + g;
        const int r_hi = r_lo + 8;
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          const int col = warp_col + cg * 8 + 2 * t;
          float2* term_lo =
              reinterpret_cast<float2*>(term_s + r_lo * kBlockCols + col);
          float2* term_hi =
              reinterpret_cast<float2*>(term_s + r_hi * kBlockCols + col);
          float t0 = 0.0f;
          float t1 = 0.0f;
          float t2 = 0.0f;
          float t3 = 0.0f;
          if (!first_tile) {
            const float2 prev_lo = *term_lo;
            const float2 prev_hi = *term_hi;
            t0 = prev_lo.x;
            t1 = prev_lo.y;
            t2 = prev_hi.x;
            t3 = prev_hi.y;
          }
          for (int bl = 0; bl < tile_blocks; ++bl) {
            const float2 f = *reinterpret_cast<const float2*>(
                factor_s + bl * kFactorStride + col);
            const float lo = sums_s[bl * kSumsStride + r_lo];
            const float hi = sums_s[bl * kSumsStride + r_hi];
            t0 = fmaf(lo, f.x, t0);
            t1 = fmaf(lo, f.y, t1);
            t2 = fmaf(hi, f.x, t2);
            t3 = fmaf(hi, f.y, t3);
          }
          if (last_tile) {
            acc[rg][cg][0] += t0;
            acc[rg][cg][1] += t1;
            acc[rg][cg][2] += t2;
            acc[rg][cg][3] += t3;
          } else {
            *term_lo = make_float2(t0, t1);
            *term_hi = make_float2(t2, t3);
          }
        }
      }
      __syncthreads();  // Done before next tile or gate_s reuses smem.
    }
  }

  // With a gate, the warps w and w + 2 of a row half hold the gate and the
  // up projection of the same channels: the gate goes through shared memory.
  float* gate_s = reinterpret_cast<float*>(smem);
  if (gate != 0 && warp_col < block_channels) {
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        float* lo = gate_s +
                    (warp_row + rg * 16 + g) * block_channels + warp_col +
                    cg * 8 + 2 * t;
        *reinterpret_cast<float2*>(lo) =
            make_float2(acc[rg][cg][0], acc[rg][cg][1]);
        *reinterpret_cast<float2*>(lo + 8 * block_channels) =
            make_float2(acc[rg][cg][2], acc[rg][cg][3]);
      }
    }
  }
  if (gate != 0) {
    __syncthreads();
    if (warp_col < block_channels) {
      return;
    }
  }
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
    const int row = warp_row + rg * 16 + g;
    // The scale of the row's activations and the row's place in the output:
    // with kGather its source's scale (that of a row of zeros, one, without
    // a source) and the place addressing.row_target gives it, none for a
    // negative one.
    float row_scale_lo;
    float row_scale_hi;
    int target_lo = m0 + row;
    int target_hi = m0 + row + 8;
    __nv_bfloat16* out_lo =
        output + static_cast<size_t>(m0 + row) * output_size;
    __nv_bfloat16* out_hi = out_lo + static_cast<size_t>(8) * output_size;
    if constexpr (kGather) {
      const int source_lo = addressing.row_source[m0 + row];
      const int source_hi = addressing.row_source[m0 + row + 8];
      row_scale_lo = source_lo >= 0 ? row_scale[source_lo] : 1.0f;
      row_scale_hi = source_hi >= 0 ? row_scale[source_hi] : 1.0f;
      if (addressing.row_target != nullptr) {
        target_lo = addressing.row_target[m0 + row];
        target_hi = addressing.row_target[m0 + row + 8];
        out_lo = output + static_cast<size_t>(max(target_lo, 0)) * output_size;
        out_hi = output + static_cast<size_t>(max(target_hi, 0)) * output_size;
      }
    } else {
      row_scale_lo = row_scale[m0 + row];
      row_scale_hi = row_scale[m0 + row + 8];
    }
    const float unscale_lo = 1.0f / row_scale_lo;
    const float unscale_hi = 1.0f / row_scale_hi;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const int column = (gate != 0 ? warp_col - block_channels : warp_col) +
                         cg * 8 + 2 * t;
      const int n = n0 + column;
      if (n >= output_size) continue;
      float2 lo = make_float2(acc[rg][cg][0], acc[rg][cg][1]);
      float2 hi = make_float2(acc[rg][cg][2], acc[rg][cg][3]);
      float2 scale = make_float2(1.0f, 1.0f);
      float2 gate_scale = make_float2(1.0f, 1.0f);
      if constexpr (!kBlockwise) {
        // Per-channel scales: channel n of the (up) projection, consecutive.
        const auto* up_or_plain = static_cast<const __nv_bfloat16*>(
            gate != 0 ? addressing.up_scales : addressing.gate_scales);
        scale = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(up_or_plain + n));
        if (gate != 0) {
          gate_scale = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(
                  static_cast<const __nv_bfloat16*>(addressing.gate_scales) +
                  n));
        }
      }
      lo.x *= scale.x * unscale_lo;
      lo.y *= scale.y * unscale_lo;
      hi.x *= scale.x * unscale_hi;
      hi.y *= scale.y * unscale_hi;
      if (gate != 0) {
        const float2 gate_lo = *reinterpret_cast<const float2*>(
            gate_s + row * block_channels + column);
        const float2 gate_hi = *reinterpret_cast<const float2*>(
            gate_s + (row + 8) * block_channels + column);
        if constexpr (kGrouped) {
          if (addressing.gate_softcap == 0.0f && addressing.up_softcap == 0.0f) {
            lo.x *= Gelu(gate_lo.x * gate_scale.x * unscale_lo, gate);
            lo.y *= Gelu(gate_lo.y * gate_scale.y * unscale_lo, gate);
            hi.x *= Gelu(gate_hi.x * gate_scale.x * unscale_hi, gate);
            hi.y *= Gelu(gate_hi.y * gate_scale.y * unscale_hi, gate);
          } else {
            lo.x = ActivateSoftcappedSilu(gate_lo.x * gate_scale.x * unscale_lo,
                                          lo.x, addressing.gate_softcap,
                                          addressing.up_softcap);
            lo.y = ActivateSoftcappedSilu(gate_lo.y * gate_scale.y * unscale_lo,
                                          lo.y, addressing.gate_softcap,
                                          addressing.up_softcap);
            hi.x = ActivateSoftcappedSilu(gate_hi.x * gate_scale.x * unscale_hi,
                                          hi.x, addressing.gate_softcap,
                                          addressing.up_softcap);
            hi.y = ActivateSoftcappedSilu(gate_hi.y * gate_scale.y * unscale_hi,
                                          hi.y, addressing.gate_softcap,
                                          addressing.up_softcap);
          }
        } else {
          lo.x *= Gelu(gate_lo.x * gate_scale.x * unscale_lo, gate);
          lo.y *= Gelu(gate_lo.y * gate_scale.y * unscale_lo, gate);
          hi.x *= Gelu(gate_hi.x * gate_scale.x * unscale_hi, gate);
          hi.y *= Gelu(gate_hi.y * gate_scale.y * unscale_hi, gate);
        }
      }
      if constexpr (kGather) {
        if (target_lo >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(out_lo + n) =
              __floats2bfloat162_rn(lo.x, lo.y);
        }
        if (target_hi >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(out_hi + n) =
              __floats2bfloat162_rn(hi.x, hi.y);
        }
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out_lo + n) =
            __floats2bfloat162_rn(lo.x, lo.y);
        *reinterpret_cast<__nv_bfloat162*>(out_hi + n) =
            __floats2bfloat162_rn(hi.x, hi.y);
      }
    }
  }
}

// The grouped GEMM over weights in device memory (in host memory: the
// dense GEMM's kernel). Its grid is (column tiles, rows / kGroupedRows): the
// blocks of a row tile are adjacent, so its activations come from memory
// once. Its padded rows (Gemma 4 26B-A4B's experts: about 18,000 rows,
// 100 MB, for a 1,024-token chunk) would otherwise come from memory once per
// column tile, while the weights of a tile's expert are read by that tile's
// blocks either way. A block multiplies kGroupedRows activation rows, half a
// tile of the pre-pass's layout, by the kBlockCols weight rows of its column
// tile (as the dense GEMM's block does). Warp w owns the 32 weight rows from
// 32 w and every row of the block: four row groups times four column groups
// per k-slice, with each product's operands and order as in the dense GEMM.
// A block whose first row is no gathered row holds none of the expert's rows
// (they come first in its tiles): it returns, which leaves those output rows
// as they are.
//
// Two blocks share a multiprocessor, so the warps of one multiply while
// those of the other wait at their chunk's barrier. A block walks the input
// dims in chunks through kStages buffers: while it multiplies chunk c, the
// activations and packed weights of chunk c + 2 are copied into shared
// memory. A warp converts the packed weights of its own weight rows into the
// products' operands in registers. With about 64 rows per expert a launch
// reads the weights of every expert once, 32 bytes of each of a block's
// weight rows per chunk: the copies bring their 128-byte blocks into the L2
// cache, so that the next three chunks of a row do not each cost an access
// to memory.
//
// kGather: `activation` and `row_scale` are those of the source rows, each
// scaled once into the pre-pass's layout, and row m of the GEMM is source row
// addressing.row_source[m]'s, a row of zeros without one (a negative index):
// the block stages the bytes it would read of rows gathered ahead of it, so
// its products are the same bit for bit, while the rows that many of the
// GEMM's rows share (a token's row under each of its experts) stay in the L2
// cache instead of being written and read back once per GEMM row.
// Two INT2 crumbs from `word` as an FP16 pair times `scale`, exact to the bits
// of the widened INT4 nibbles converted by Int4GroupedGemmKernel.
__device__ __forceinline__ uint32_t ConvertCrumbs(uint32_t word, uint32_t sel,
                                                  uint32_t mask, uint32_t flip,
                                                  __half2 bias, __half2 scale) {
  const uint32_t bits = (__byte_perm(word, 0u, sel) & mask) ^ flip;
  __half2 value = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
  value = __hmul2(value, scale);
  return *reinterpret_cast<const uint32_t*>(&value);
}

// Per-thread constants for ConvertCrumbs from pair index t (0..3) and
// `centered` (0 or 1).
struct GroupedInt2Converter {
  uint32_t sel[2];
  uint32_t mask;
  uint32_t flip;
  __half2 bias;

  __device__ __forceinline__ void Init(int t, int centered) {
    const int off = 4 * (t & 1);
    const int p_lo = off == 0 ? 8 : 4;
    const int p_hi = off + 2;
    const uint32_t base_lo =
        static_cast<uint32_t>(25 - p_lo + centered) << 10;
    const uint32_t base_hi =
        static_cast<uint32_t>(25 - p_hi + centered) << 10;
    const uint32_t flip_lo = base_lo | (2u << p_lo);
    const uint32_t flip_hi = base_hi | (2u << p_hi);
    const uint32_t bias_lo =
        centered != 0 ? (base_lo | (3u << (p_lo - 1))) : flip_lo;
    const uint32_t bias_hi =
        centered != 0 ? (base_hi | (3u << (p_hi - 1))) : flip_hi;
    mask = (3u << p_lo) | (3u << (16 + p_hi));
    flip = flip_lo | (flip_hi << 16);
    bias = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(bias_lo)),
        __ushort_as_half(static_cast<unsigned short>(bias_hi)));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t byte = static_cast<uint32_t>(2 * h + (t >> 1));
      sel[h] = off == 0 ? (0x4004u | (byte << 8) | (byte << 4))
                        : (0x4040u | (byte << 8) | byte);
    }
  }

  __device__ __forceinline__ uint32_t Convert(uint32_t word, int h,
                                              __half2 scale) const {
    return ConvertCrumbs(word, sel[h], mask, flip, bias, scale);
  }
};

template <int kBits, size_t kStagePackedBytes = kGroupedPackedBytes>
__device__ __forceinline__ void CopyGroupedWeight(unsigned char* packed_thread,
                                                  const uint8_t* weight_row,
                                                  int chunk, int stage) {
  if constexpr (kBits == 2) {
    const uint8_t* source =
        weight_row + static_cast<size_t>(chunk) * (kChunk / 4);
    CopyAsync16Ahead(packed_thread + stage * kStagePackedBytes, source);
  } else {
    const uint8_t* source =
        weight_row + static_cast<size_t>(chunk) * (kChunk / 2);
    CopyAsync16Ahead(packed_thread + stage * kStagePackedBytes, source);
    CopyAsync16Ahead(packed_thread + stage * kStagePackedBytes + 16,
                     source + 16);
  }
}

template <int kActiveRgs>
struct GroupedOperands {
  uint32_t a[kActiveRgs][4];
  uint32_t b[kWarpColGroups][2];
};

template <int kActiveRgs, int kBits,
          size_t kStagePackedBytes = kGroupedPackedBytes, typename ConvertFn>
__device__ __forceinline__ void LoadGroupedOperands(
    const unsigned char* activation_lane, const unsigned char* packed_lane,
    const __half2 scales[kWarpColGroups][2], int stage, int slice,
    ConvertFn&& convert, const GroupedInt2Converter& int2_conv,
    GroupedOperands<kActiveRgs>& operands) {
  const unsigned char* a_slice =
      activation_lane + stage * kGroupedActivationBytes + slice * 32;
#pragma unroll
  for (int rg = 0; rg < kActiveRgs; ++rg) {
    LoadMatrixX4(operands.a[rg][0], operands.a[rg][1], operands.a[rg][2],
                 operands.a[rg][3], a_slice + rg * 16 * kRowBytes);
  }
  if constexpr (kBits == 2) {
    const unsigned char* b_slice =
        packed_lane + stage * kStagePackedBytes + slice * 4;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const uint32_t word = *reinterpret_cast<const uint32_t*>(
          b_slice + cg * 8 * kPackedRowBytes);
      operands.b[cg][0] = int2_conv.Convert(word, 0, scales[cg][slice / 2]);
      operands.b[cg][1] = int2_conv.Convert(word, 1, scales[cg][slice / 2]);
    }
  } else {
    const unsigned char* b_slice =
        packed_lane + stage * kStagePackedBytes + slice * 8;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const uint2 words = *reinterpret_cast<const uint2*>(
          b_slice + cg * 8 * kPackedRowBytes);
      operands.b[cg][0] = convert(words.x, scales[cg][slice / 2]);
      operands.b[cg][1] = convert(words.y, scales[cg][slice / 2]);
    }
  }
}

template <int kActiveRgs, int kBits,
          size_t kStagePackedBytes = kGroupedPackedBytes, int kWideTiles = 1,
          typename CopyActivationFn, typename ScaleBitsFn, typename ScaleOfFn,
          typename ConvertFn>
__device__ __forceinline__ void RunGroupedGemmChunks(
    int chunks, const unsigned char* activation_lane,
    const unsigned char* packed_lane, unsigned char* packed_thread,
    const uint8_t* weight_row, __half2 scales[kWarpColGroups][2],
    uint32_t next_bits[kWarpColGroups][2],
    float acc[kWarpRowGroups][kWarpColGroups][4],
    CopyActivationFn&& copy_activation, ScaleBitsFn&& scale_bits,
    ScaleOfFn&& scale_of, ConvertFn&& convert,
    const GroupedInt2Converter& int2_conv) {
  uint32_t sums[kActiveRgs][kWarpColGroups][2];
#pragma unroll
  for (int rg = 0; rg < kActiveRgs; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      sums[rg][cg][0] = sums[rg][cg][1] = 0;
    }
  }
  int stage = 0;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    // Chunk + 2 goes where chunk - 1 was, which every warp has finished
    // reading (the barrier at the end of chunk - 1).
    if (chunk + 2 < chunks) {
      const int next_stage = stage == 0 ? 2 : stage - 1;
      if constexpr (kWideTiles == 1) {
#pragma unroll
        for (int j = 0; j < kActiveRgs; ++j) {
          copy_activation(chunk + 2, next_stage, j);
        }
      } else {
        constexpr int kCopyIters = (kActiveRgs + kWideTiles - 1) / kWideTiles;
        const int tid_half = static_cast<int>(threadIdx.x) >> 7;
#pragma unroll
        for (int j = 0; j < kCopyIters; ++j) {
          if (j * kWideTiles + tid_half < kActiveRgs) {
            copy_activation(chunk + 2, next_stage, j);
          }
        }
      }
      CopyGroupedWeight<kBits, kStagePackedBytes>(packed_thread, weight_row,
                                                  chunk + 2, next_stage);
    }
    CommitAsync();
    GroupedOperands<kActiveRgs> operands;
    LoadGroupedOperands<kActiveRgs, kBits, kStagePackedBytes>(
        activation_lane, packed_lane, scales, stage, 0, convert, int2_conv,
        operands);
#pragma unroll
    for (int slice = 0; slice < kSlices; ++slice) {
      GroupedOperands<kActiveRgs> next;
      if (slice + 1 < kSlices) {
        LoadGroupedOperands<kActiveRgs, kBits, kStagePackedBytes>(
            activation_lane, packed_lane, scales, stage, slice + 1, convert,
            int2_conv, next);
      }
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
#pragma unroll
        for (int rg = 0; rg < kActiveRgs; ++rg) {
          Mma(sums[rg][cg][0], sums[rg][cg][1], operands.a[rg][0],
              operands.a[rg][1], operands.a[rg][2], operands.a[rg][3],
              operands.b[cg][0], operands.b[cg][1]);
        }
      }
      if (slice + 1 < kSlices) {
        operands = next;
      }
    }
    // The fp16 sums cover two chunks: 128 products.
    if ((chunk & 1) != 0 || chunk + 1 == chunks) {
#pragma unroll
      for (int rg = 0; rg < kActiveRgs; ++rg) {
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          const float2 lo = UnpackHalves(sums[rg][cg][0]);
          const float2 hi = UnpackHalves(sums[rg][cg][1]);
          acc[rg][cg][0] += lo.x;
          acc[rg][cg][1] += lo.y;
          acc[rg][cg][2] += hi.x;
          acc[rg][cg][3] += hi.y;
          sums[rg][cg][0] = sums[rg][cg][1] = 0;
        }
      }
    }
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      scales[cg][0] = scale_of(cg, next_bits[cg][0]);
      scales[cg][1] = scale_of(cg, next_bits[cg][1]);
      const int next = min(chunk + 2, chunks - 1);
      next_bits[cg][0] = scale_bits(cg, 2 * next);
      next_bits[cg][1] = scale_bits(cg, 2 * next + 1);
    }
    WaitAsyncButOne();
    __syncthreads();
    stage = stage == kStages - 1 ? 0 : stage + 1;
  }
  WaitAsync();
}

template <bool kBlockwise, bool kGather, int kBits = 4>
__global__ void __launch_bounds__(kGroupedThreads, 2)
    Int4GroupedGemmKernel(const __half* __restrict__ activation,
                   const WeightAddressing addressing,
                   const float* __restrict__ row_scale, int input_size,
                   int output_size, int gate,
                   __nv_bfloat16* __restrict__ output) {
  static_assert(kGroupedRows == 64 && kGroupedThreads == 128 &&
                kWarpRowGroups == 4);
  static_assert(kBits == 4 || (kBits == 2 && kBlockwise),
                "INT2 grouped GEMM requires blockwise scales");
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ uint32_t active_mask_s[2];
  unsigned char* activation_s = smem;
  unsigned char* packed_s = smem + kStages * kGroupedActivationBytes;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = blockIdx.y * kGroupedRows;
  const int act_tile = m0 / kBlockRows;
  const int expert_tile = addressing.grouped_tile_rows == kGroupedRows
                              ? static_cast<int>(blockIdx.y)
                              : act_tile;
  const int block_channels = gate != 0 ? kBlockCols / 2 : kBlockCols;
  const int n0 = blockIdx.x * block_channels;
  const int chunks = input_size / kChunk;
  const int expert = addressing.tile_experts[expert_tile];
  if (expert < 0) return;  // an unused tile
  if (addressing.row_source != nullptr && addressing.row_source[m0] < 0) {
    return;  // none of the expert's rows
  }

  // Weight row r of the block: channel n0 + r % block_channels of the gate
  // (or only) projection for r < block_channels, of the up projection
  // otherwise. Channels past the last one read the last one; their products
  // are not stored.
  auto channel_of = [&](int r) {
    return min(n0 + r % block_channels, output_size - 1);
  };
  auto up_half = [&](int r) { return r / block_channels != 0; };

  // Thread tid copies 16-byte vectors tid + 128 j of the block's activations
  // of a chunk (rows tid / 8 + 16 j) and the 32 bytes of weight row tid.
  const __half* activation_rows =
      activation + static_cast<size_t>(act_tile) * kBlockRows * input_size +
      (m0 % kBlockRows) * kChunk + tid * 8;
  unsigned char* activation_thread =
      activation_s + (tid / 8) * kRowBytes + (tid % 8) * 16;
  const uint8_t* weight_row =
      (up_half(tid) ? addressing.up : addressing.gate) +
      expert * addressing.expert_stride +
      static_cast<uint64_t>(channel_of(tid)) * addressing.channel_stride;
  unsigned char* packed_thread = packed_s + tid * kPackedRowBytes;
  // kGather: where the thread's vectors of its rows' sources start, null for
  // a row without a source, whose vectors are zeros in every stage from here
  // on (no copy ever lands there).
  constexpr int kThreadVectors = kGroupedRows * kChunk / 8 / kGroupedThreads;
  static_assert(kThreadVectors == kWarpRowGroups);
  const __half* source_rows[kThreadVectors];
  if constexpr (kGather) {
#pragma unroll
    for (int j = 0; j < kThreadVectors; ++j) {
      const int source =
          addressing.row_source[m0 + tid / 8 + j * (kGroupedThreads / 8)];
      source_rows[j] = nullptr;
      if (source >= 0) {
        source_rows[j] =
            activation +
            static_cast<size_t>(source / kBlockRows) * kBlockRows * input_size +
            (source % kBlockRows) * kChunk + (tid % 8) * 8;
        continue;
      }
#pragma unroll
      for (int stage = 0; stage < kStages; ++stage) {
        *reinterpret_cast<uint4*>(activation_thread +
                                  stage * kGroupedActivationBytes +
                                  j * (kGroupedThreads / 8) * kRowBytes) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  auto copy_activation = [&](int chunk, int stage, int j) {
    unsigned char* vector = activation_thread +
                            stage * kGroupedActivationBytes +
                            j * (kGroupedThreads / 8) * kRowBytes;
    if constexpr (kGather) {
      if (source_rows[j] != nullptr) {
        CopyAsync16(vector,
                    source_rows[j] +
                        static_cast<size_t>(chunk) * kBlockRows * kChunk);
      }
    } else {
      CopyAsync16(vector,
                  activation_rows +
                      static_cast<size_t>(chunk) * kBlockRows * kChunk +
                      j * kGroupedThreads * 8);
    }
  };

  // The lane's weight rows are 32 warp + 8 cg + g. A "B" operand of
  // m16n8k16 holds, for weight row g of an 8-row group, the dims {2t, 2t + 1}
  // and {2t + 8, 2t + 9} of the k-slice: bytes t and t + 4 of the slice's 8
  // packed bytes. Their scales: the 32-dim blocks 2 c and 2 c + 1 of chunk c.
  const unsigned char* packed_lane = packed_s + (warp * 32 + g) * kPackedRowBytes;
  const void* scale_rows[kWarpColGroups];
  float row_max[kWarpColGroups];
#pragma unroll
  for (int cg = 0; cg < kWarpColGroups; ++cg) {
    const int r = warp * 32 + cg * 8 + g;
    const uint64_t offset =
        expert * addressing.expert_scale_stride +
        static_cast<uint64_t>(channel_of(r)) * addressing.scale_channel_stride;
    const void* base = up_half(r) ? addressing.up_scales : addressing.gate_scales;
    scale_rows[cg] = addressing.compact_scales != 0
                         ? static_cast<const void*>(static_cast<const uint8_t*>(base) + offset)
                         : static_cast<const void*>(static_cast<const __half*>(base) + offset);
    row_max[cg] = 0.0f;
    if constexpr (kBlockwise) {
      if (addressing.compact_scales != 0) {
        const __half* maxima = static_cast<const __half*>(
            up_half(r) ? addressing.up_scale_max : addressing.gate_scale_max);
        row_max[cg] =
            __half2float(maxima[expert * addressing.max_expert_stride +
                                static_cast<uint64_t>(channel_of(r)) *
                                    addressing.max_channel_stride]) *
            (1.0f / 255.0f);
      }
    }
  }
  // The scale of a block as its stored bits, read a chunk ahead.
  auto scale_bits = [&](int cg, int block) -> uint32_t {
    if constexpr (kBlockwise) {
      if (addressing.compact_scales != 0) {
        return static_cast<const uint8_t*>(scale_rows[cg])[block];
      }
      return __half_as_ushort(static_cast<const __half*>(scale_rows[cg])[block]);
    } else {
      return 0;
    }
  };
  auto scale_of = [&](int cg, uint32_t bits) -> __half2 {
    if constexpr (kBlockwise) {
      if (addressing.compact_scales != 0) {
        return __half2half2(
            __float2half_rn(row_max[cg] * static_cast<float>(bits)));
      }
      return __half2half2(__ushort_as_half(static_cast<unsigned short>(bits)));
    } else {
      return __half2half2(__float2half(1.0f));
    }
  };
  // Byte t of a word: its two INT4 values as FP16 (1024 + (n ^ 8) is exact in
  // FP16, and so is subtracting 1032), times the block's scale.
  const uint32_t byte_selector = 0x4440u | static_cast<uint32_t>(t);
  const __half2 bias = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));
  auto convert = [&](uint32_t word, __half2 scale) -> uint32_t {
    const uint32_t spread = __byte_perm(word, 0u, byte_selector) * 0x1001u;
    uint32_t bits;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;\n"  // (a & b) ^ c
        : "=r"(bits)
        : "r"(spread), "r"(0x000f000fu), "r"(0x64086408u));
    __half2 value = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
    if constexpr (kBlockwise) {
      value = __hmul2(value, scale);
    }
    return *reinterpret_cast<const uint32_t*>(&value);
  };
  GroupedInt2Converter int2_conv;
  if constexpr (kBits == 2) {
    int2_conv.Init(t, addressing.centered);
  }

  float acc[kWarpRowGroups][kWarpColGroups][4];
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      acc[rg][cg][0] = acc[rg][cg][1] = acc[rg][cg][2] = acc[rg][cg][3] = 0.0f;
    }
  }

  // Per-lane "A" addresses: a 16x16 operand is {rows 0-7, rows 8-15} x
  // {dims 0-7, dims 8-15}.
  const unsigned char* activation_lane =
      activation_s + ((lane & 7) + ((lane >> 3) & 1) * 8) * kRowBytes +
      (lane >> 4) * 16;
  __half2 scales[kWarpColGroups][2];

  // Chunks 0 and 1 in flight; the scales of chunk 0 now, of chunk 1 a chunk
  // ahead.
#pragma unroll
  for (int j = 0; j < kThreadVectors; ++j) {
    copy_activation(0, 0, j);
  }
  CopyGroupedWeight<kBits>(packed_thread, weight_row, 0, 0);
  CommitAsync();
  if (chunks > 1) {
#pragma unroll
    for (int j = 0; j < kThreadVectors; ++j) {
      copy_activation(1, 1, j);
    }
    CopyGroupedWeight<kBits>(packed_thread, weight_row, 1, 1);
  }
  CommitAsync();
  uint32_t next_bits[kWarpColGroups][2];
#pragma unroll
  for (int cg = 0; cg < kWarpColGroups; ++cg) {
    scales[cg][0] = scale_of(cg, scale_bits(cg, 0));
    scales[cg][1] = scale_of(cg, scale_bits(cg, 1));
    const int next = min(1, chunks - 1);
    next_bits[cg][0] = scale_bits(cg, 2 * next);
    next_bits[cg][1] = scale_bits(cg, 2 * next + 1);
  }
  if (addressing.row_gating != 0 && tid < kGroupedRows) {
    const bool row_needed =
        addressing.row_source[m0 + tid] >= 0 ||
        (addressing.row_target != nullptr &&
         addressing.row_target[m0 + tid] >= 0);
    const uint32_t bits = __ballot_sync(0xffffffffu, row_needed);
    if (lane == 0) active_mask_s[warp] = bits;
  }
  WaitAsyncButOne();
  __syncthreads();

  int valid_groups = kWarpRowGroups;
  if (addressing.row_gating != 0) {
    const uint32_t lo = active_mask_s[0];
    const uint32_t hi = active_mask_s[1];
    valid_groups = (hi >> 16) != 0      ? 4
                   : (hi & 0xffffu) != 0 ? 3
                   : (lo >> 16) != 0     ? 2
                                         : 1;
  }
  switch (valid_groups) {
    case 1:
      RunGroupedGemmChunks<1, kBits>(chunks, activation_lane, packed_lane,
                                     packed_thread, weight_row, scales,
                                     next_bits, acc, copy_activation,
                                     scale_bits, scale_of, convert, int2_conv);
      break;
    case 2:
      RunGroupedGemmChunks<2, kBits>(chunks, activation_lane, packed_lane,
                                     packed_thread, weight_row, scales,
                                     next_bits, acc, copy_activation,
                                     scale_bits, scale_of, convert, int2_conv);
      break;
    case 3:
      RunGroupedGemmChunks<3, kBits>(chunks, activation_lane, packed_lane,
                                     packed_thread, weight_row, scales,
                                     next_bits, acc, copy_activation,
                                     scale_bits, scale_of, convert, int2_conv);
      break;
    default:
      RunGroupedGemmChunks<4, kBits>(chunks, activation_lane, packed_lane,
                                     packed_thread, weight_row, scales,
                                     next_bits, acc, copy_activation,
                                     scale_bits, scale_of, convert, int2_conv);
      break;
  }

  // acc[rg][cg][{0, 1}] are row 16 rg + g, weight rows 8 cg + 2t + {0, 1} of
  // the warp's tile; acc[rg][cg][{2, 3}] row 16 rg + g + 8. With a gate, the
  // warps w and w + 2 hold the gate and the up projection of the same
  // channels: the gate goes through shared memory.
  const int warp_col = warp * 32;
  float* gate_s = reinterpret_cast<float*>(smem);
  if (gate != 0 && warp_col < block_channels) {
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
      if (rg >= valid_groups) break;
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        float* lo = gate_s + (rg * 16 + g) * block_channels + warp_col +
                    cg * 8 + 2 * t;
        *reinterpret_cast<float2*>(lo) =
            make_float2(acc[rg][cg][0], acc[rg][cg][1]);
        *reinterpret_cast<float2*>(lo + 8 * block_channels) =
            make_float2(acc[rg][cg][2], acc[rg][cg][3]);
      }
    }
  }
  if (gate != 0) {
    __syncthreads();
    if (warp_col < block_channels) {
      return;
    }
  }
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
    const int row = rg * 16 + g;
    if (rg >= valid_groups) {
      if constexpr (kGather) {
        if (addressing.row_target != nullptr) continue;
      }
      __nv_bfloat16* out_lo =
          output + static_cast<size_t>(m0 + row) * output_size;
      __nv_bfloat16* out_hi = out_lo + static_cast<size_t>(8) * output_size;
      const __nv_bfloat162 zero = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        const int column = (gate != 0 ? warp_col - block_channels : warp_col) +
                           cg * 8 + 2 * t;
        const int n = n0 + column;
        if (n >= output_size) continue;
        *reinterpret_cast<__nv_bfloat162*>(out_lo + n) = zero;
        *reinterpret_cast<__nv_bfloat162*>(out_hi + n) = zero;
      }
      continue;
    }
    // The scale of the row's activations and the row's place in the output:
    // with kGather its source's scale (that of a row of zeros, one, without
    // a source) and the place addressing.row_target gives it, none for a
    // negative one.
    float row_scale_lo;
    float row_scale_hi;
    int target_lo = m0 + row;
    int target_hi = m0 + row + 8;
    __nv_bfloat16* out_lo =
        output + static_cast<size_t>(m0 + row) * output_size;
    __nv_bfloat16* out_hi = out_lo + static_cast<size_t>(8) * output_size;
    if constexpr (kGather) {
      const int source_lo = addressing.row_source[m0 + row];
      const int source_hi = addressing.row_source[m0 + row + 8];
      row_scale_lo = source_lo >= 0 ? row_scale[source_lo] : 1.0f;
      row_scale_hi = source_hi >= 0 ? row_scale[source_hi] : 1.0f;
      if (addressing.row_target != nullptr) {
        target_lo = addressing.row_target[m0 + row];
        target_hi = addressing.row_target[m0 + row + 8];
        out_lo = output + static_cast<size_t>(max(target_lo, 0)) * output_size;
        out_hi = output + static_cast<size_t>(max(target_hi, 0)) * output_size;
      }
    } else {
      row_scale_lo = row_scale[m0 + row];
      row_scale_hi = row_scale[m0 + row + 8];
    }
    const float unscale_lo = 1.0f / row_scale_lo;
    const float unscale_hi = 1.0f / row_scale_hi;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const int column = (gate != 0 ? warp_col - block_channels : warp_col) +
                         cg * 8 + 2 * t;
      const int n = n0 + column;
      if (n >= output_size) continue;
      float2 lo = make_float2(acc[rg][cg][0], acc[rg][cg][1]);
      float2 hi = make_float2(acc[rg][cg][2], acc[rg][cg][3]);
      float2 scale = make_float2(1.0f, 1.0f);
      float2 gate_scale = make_float2(1.0f, 1.0f);
      if constexpr (!kBlockwise) {
        // Per-channel scales: channel n of the (up) projection, consecutive.
        const auto* up_or_plain = static_cast<const __nv_bfloat16*>(
            gate != 0 ? addressing.up_scales : addressing.gate_scales);
        scale = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(up_or_plain + n));
        if (gate != 0) {
          gate_scale = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(
                  static_cast<const __nv_bfloat16*>(addressing.gate_scales) +
                  n));
        }
      }
      lo.x *= scale.x * unscale_lo;
      lo.y *= scale.y * unscale_lo;
      hi.x *= scale.x * unscale_hi;
      hi.y *= scale.y * unscale_hi;
      if (gate != 0) {
        const float2 gate_lo = *reinterpret_cast<const float2*>(
            gate_s + row * block_channels + column);
        const float2 gate_hi = *reinterpret_cast<const float2*>(
            gate_s + (row + 8) * block_channels + column);
        if (addressing.gate_softcap == 0.0f && addressing.up_softcap == 0.0f) {
          lo.x *= Gelu(gate_lo.x * gate_scale.x * unscale_lo, gate);
          lo.y *= Gelu(gate_lo.y * gate_scale.y * unscale_lo, gate);
          hi.x *= Gelu(gate_hi.x * gate_scale.x * unscale_hi, gate);
          hi.y *= Gelu(gate_hi.y * gate_scale.y * unscale_hi, gate);
        } else {
          lo.x = ActivateSoftcappedSilu(gate_lo.x * gate_scale.x * unscale_lo,
                                        lo.x, addressing.gate_softcap,
                                        addressing.up_softcap);
          lo.y = ActivateSoftcappedSilu(gate_lo.y * gate_scale.y * unscale_lo,
                                        lo.y, addressing.gate_softcap,
                                        addressing.up_softcap);
          hi.x = ActivateSoftcappedSilu(gate_hi.x * gate_scale.x * unscale_hi,
                                        hi.x, addressing.gate_softcap,
                                        addressing.up_softcap);
          hi.y = ActivateSoftcappedSilu(gate_hi.y * gate_scale.y * unscale_hi,
                                        hi.y, addressing.gate_softcap,
                                        addressing.up_softcap);
        }
      }
      if constexpr (kGather) {
        if (target_lo >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(out_lo + n) =
              __floats2bfloat162_rn(lo.x, lo.y);
        }
        if (target_hi >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(out_hi + n) =
              __floats2bfloat162_rn(hi.x, hi.y);
        }
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out_lo + n) =
            __floats2bfloat162_rn(lo.x, lo.y);
        *reinterpret_cast<__nv_bfloat162*>(out_hi + n) =
            __floats2bfloat162_rn(hi.x, hi.y);
      }
    }
  }
}

// Wide grouped GEMM: 256 threads (8 warps, 1 block per SM) over two adjacent
// column tiles sharing one activation stage. Keeps the exact per-element MMA,
// FP16->FP32 accumulation, and epilogue order of Int4GroupedGemmKernel so
// outputs match bit for bit.
template <bool kBlockwise, bool kGather, int kBits = 4>
__global__ void __launch_bounds__(kGroupedWideThreads, 1)
    Int4GroupedGemmWideKernel(const __half* __restrict__ activation,
                              const WeightAddressing addressing,
                              const float* __restrict__ row_scale,
                              int input_size, int output_size, int gate,
                              __nv_bfloat16* __restrict__ output) {
  static_assert(kGroupedRows == 64 && kGroupedWideThreads == 256 &&
                kGroupedWideTiles == 2 && kWarpRowGroups == 4);
  static_assert(kBits == 4 || (kBits == 2 && kBlockwise),
                "INT2 wide grouped GEMM requires blockwise scales");
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ uint32_t active_mask_s[2];
  unsigned char* activation_s = smem;
  unsigned char* packed_s = smem + kStages * kGroupedActivationBytes;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half = warp >> 2;      // 0: first column tile, 1: second column tile
  const int sub_warp = warp & 3;   // 0..3 within the half's column tile
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = blockIdx.y * kGroupedRows;
  const int act_tile = m0 / kBlockRows;
  const int expert_tile = addressing.grouped_tile_rows == kGroupedRows
                              ? static_cast<int>(blockIdx.y)
                              : act_tile;
  const int block_channels = gate != 0 ? kBlockCols / 2 : kBlockCols;
  const int n0 =
      (static_cast<int>(blockIdx.x) * kGroupedWideTiles + half) *
      block_channels;
  const int chunks = input_size / kChunk;
  const int expert = addressing.tile_experts[expert_tile];
  if (expert < 0) return;  // an unused tile
  if (addressing.row_source != nullptr && addressing.row_source[m0] < 0) {
    return;  // none of the expert's rows
  }

  // Weight row r in [0, 128) of this warp's column tile; channels past
  // output_size clamp to output_size - 1 for in-bounds reads and are skipped
  // on store.
  auto channel_of = [&](int r) {
    return min(n0 + r % block_channels, output_size - 1);
  };
  auto up_half = [&](int r) { return r / block_channels != 0; };

  // Thread tid copies 16-byte vectors tid + 256 * j of the shared activation
  // stage (rows tid / 8 + 32 * j) and weight row tid (half = tid >> 7, local
  // row = tid & 127).
  const __half* activation_rows =
      activation + static_cast<size_t>(act_tile) * kBlockRows * input_size +
      (m0 % kBlockRows) * kChunk + tid * 8;
  unsigned char* activation_thread =
      activation_s + (tid / 8) * kRowBytes + (tid % 8) * 16;
  const int local_tid = tid & 127;
  const uint8_t* weight_row =
      (up_half(local_tid) ? addressing.up : addressing.gate) +
      expert * addressing.expert_stride +
      static_cast<uint64_t>(channel_of(local_tid)) * addressing.channel_stride;
  unsigned char* packed_thread = packed_s + tid * kPackedRowBytes;

  constexpr int kThreadVectors =
      kGroupedRows * kChunk / 8 / kGroupedWideThreads;
  static_assert(kThreadVectors == 2);
  const __half* source_rows[kThreadVectors];
  if constexpr (kGather) {
#pragma unroll
    for (int j = 0; j < kThreadVectors; ++j) {
      const int source =
          addressing.row_source[m0 + tid / 8 + j * (kGroupedWideThreads / 8)];
      source_rows[j] = nullptr;
      if (source >= 0) {
        source_rows[j] =
            activation +
            static_cast<size_t>(source / kBlockRows) * kBlockRows * input_size +
            (source % kBlockRows) * kChunk + (tid % 8) * 8;
        continue;
      }
#pragma unroll
      for (int stage = 0; stage < kStages; ++stage) {
        *reinterpret_cast<uint4*>(activation_thread +
                                  stage * kGroupedActivationBytes +
                                  j * (kGroupedWideThreads / 8) * kRowBytes) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  auto copy_activation = [&](int chunk, int stage, int j) {
    unsigned char* vector = activation_thread +
                            stage * kGroupedActivationBytes +
                            j * (kGroupedWideThreads / 8) * kRowBytes;
    if constexpr (kGather) {
      if (source_rows[j] != nullptr) {
        CopyAsync16(vector,
                    source_rows[j] +
                        static_cast<size_t>(chunk) * kBlockRows * kChunk);
      }
    } else {
      CopyAsync16(vector,
                  activation_rows +
                      static_cast<size_t>(chunk) * kBlockRows * kChunk +
                      j * kGroupedWideThreads * 8);
    }
  };

  const unsigned char* packed_lane =
      packed_s + (warp * 32 + g) * kPackedRowBytes;
  const void* scale_rows[kWarpColGroups];
  float row_max[kWarpColGroups];
#pragma unroll
  for (int cg = 0; cg < kWarpColGroups; ++cg) {
    const int r = sub_warp * 32 + cg * 8 + g;
    const uint64_t offset =
        expert * addressing.expert_scale_stride +
        static_cast<uint64_t>(channel_of(r)) * addressing.scale_channel_stride;
    const void* base =
        up_half(r) ? addressing.up_scales : addressing.gate_scales;
    scale_rows[cg] =
        addressing.compact_scales != 0
            ? static_cast<const void*>(static_cast<const uint8_t*>(base) +
                                       offset)
            : static_cast<const void*>(static_cast<const __half*>(base) +
                                       offset);
    row_max[cg] = 0.0f;
    if constexpr (kBlockwise) {
      if (addressing.compact_scales != 0) {
        const __half* maxima = static_cast<const __half*>(
            up_half(r) ? addressing.up_scale_max : addressing.gate_scale_max);
        row_max[cg] =
            __half2float(maxima[expert * addressing.max_expert_stride +
                                static_cast<uint64_t>(channel_of(r)) *
                                    addressing.max_channel_stride]) *
            (1.0f / 255.0f);
      }
    }
  }
  auto scale_bits = [&](int cg, int block) -> uint32_t {
    if constexpr (kBlockwise) {
      if (addressing.compact_scales != 0) {
        return static_cast<const uint8_t*>(scale_rows[cg])[block];
      }
      return __half_as_ushort(
          static_cast<const __half*>(scale_rows[cg])[block]);
    } else {
      return 0;
    }
  };
  auto scale_of = [&](int cg, uint32_t bits) -> __half2 {
    if constexpr (kBlockwise) {
      if (addressing.compact_scales != 0) {
        return __half2half2(
            __float2half_rn(row_max[cg] * static_cast<float>(bits)));
      }
      return __half2half2(__ushort_as_half(static_cast<unsigned short>(bits)));
    } else {
      return __half2half2(__float2half(1.0f));
    }
  };
  const uint32_t byte_selector = 0x4440u | static_cast<uint32_t>(t);
  const __half2 bias =
      __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));
  auto convert = [&](uint32_t word, __half2 scale) -> uint32_t {
    const uint32_t spread = __byte_perm(word, 0u, byte_selector) * 0x1001u;
    uint32_t bits;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;\n"  // (a & b) ^ c
        : "=r"(bits)
        : "r"(spread), "r"(0x000f000fu), "r"(0x64086408u));
    __half2 value = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
    if constexpr (kBlockwise) {
      value = __hmul2(value, scale);
    }
    return *reinterpret_cast<const uint32_t*>(&value);
  };
  GroupedInt2Converter int2_conv;
  if constexpr (kBits == 2) {
    int2_conv.Init(t, addressing.centered);
  }

  float acc[kWarpRowGroups][kWarpColGroups][4];
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      acc[rg][cg][0] = acc[rg][cg][1] = acc[rg][cg][2] = acc[rg][cg][3] = 0.0f;
    }
  }

  const unsigned char* activation_lane =
      activation_s + ((lane & 7) + ((lane >> 3) & 1) * 8) * kRowBytes +
      (lane >> 4) * 16;
  __half2 scales[kWarpColGroups][2];

#pragma unroll
  for (int j = 0; j < kThreadVectors; ++j) {
    copy_activation(0, 0, j);
  }
  CopyGroupedWeight<kBits, kGroupedWidePackedBytes>(packed_thread, weight_row,
                                                    0, 0);
  CommitAsync();
  if (chunks > 1) {
#pragma unroll
    for (int j = 0; j < kThreadVectors; ++j) {
      copy_activation(1, 1, j);
    }
    CopyGroupedWeight<kBits, kGroupedWidePackedBytes>(packed_thread, weight_row,
                                                      1, 1);
  }
  CommitAsync();
  uint32_t next_bits[kWarpColGroups][2];
#pragma unroll
  for (int cg = 0; cg < kWarpColGroups; ++cg) {
    scales[cg][0] = scale_of(cg, scale_bits(cg, 0));
    scales[cg][1] = scale_of(cg, scale_bits(cg, 1));
    const int next = min(1, chunks - 1);
    next_bits[cg][0] = scale_bits(cg, 2 * next);
    next_bits[cg][1] = scale_bits(cg, 2 * next + 1);
  }
  if (addressing.row_gating != 0 && tid < kGroupedRows) {
    const bool row_needed =
        addressing.row_source[m0 + tid] >= 0 ||
        (addressing.row_target != nullptr &&
         addressing.row_target[m0 + tid] >= 0);
    const uint32_t bits = __ballot_sync(0xffffffffu, row_needed);
    if (lane == 0) active_mask_s[warp] = bits;
  }
  WaitAsyncButOne();
  __syncthreads();

  int valid_groups = kWarpRowGroups;
  if (addressing.row_gating != 0) {
    const uint32_t lo = active_mask_s[0];
    const uint32_t hi = active_mask_s[1];
    valid_groups = (hi >> 16) != 0      ? 4
                   : (hi & 0xffffu) != 0 ? 3
                   : (lo >> 16) != 0     ? 2
                                         : 1;
  }
  switch (valid_groups) {
    case 1:
      RunGroupedGemmChunks<1, kBits, kGroupedWidePackedBytes,
                           kGroupedWideTiles>(
          chunks, activation_lane, packed_lane, packed_thread, weight_row,
          scales, next_bits, acc, copy_activation, scale_bits, scale_of,
          convert, int2_conv);
      break;
    case 2:
      RunGroupedGemmChunks<2, kBits, kGroupedWidePackedBytes,
                           kGroupedWideTiles>(
          chunks, activation_lane, packed_lane, packed_thread, weight_row,
          scales, next_bits, acc, copy_activation, scale_bits, scale_of,
          convert, int2_conv);
      break;
    case 3:
      RunGroupedGemmChunks<3, kBits, kGroupedWidePackedBytes,
                           kGroupedWideTiles>(
          chunks, activation_lane, packed_lane, packed_thread, weight_row,
          scales, next_bits, acc, copy_activation, scale_bits, scale_of,
          convert, int2_conv);
      break;
    default:
      RunGroupedGemmChunks<4, kBits, kGroupedWidePackedBytes,
                           kGroupedWideTiles>(
          chunks, activation_lane, packed_lane, packed_thread, weight_row,
          scales, next_bits, acc, copy_activation, scale_bits, scale_of,
          convert, int2_conv);
      break;
  }

  const int warp_col = sub_warp * 32;
  float* gate_s = reinterpret_cast<float*>(smem) +
                  static_cast<size_t>(half) * kGroupedRows * block_channels;
  if (gate != 0 && warp_col < block_channels) {
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
      if (rg >= valid_groups) break;
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        float* lo = gate_s + (rg * 16 + g) * block_channels + warp_col +
                    cg * 8 + 2 * t;
        *reinterpret_cast<float2*>(lo) =
            make_float2(acc[rg][cg][0], acc[rg][cg][1]);
        *reinterpret_cast<float2*>(lo + 8 * block_channels) =
            make_float2(acc[rg][cg][2], acc[rg][cg][3]);
      }
    }
  }
  if (gate != 0) {
    __syncthreads();
    if (warp_col < block_channels) {
      return;
    }
  }
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
    const int row = rg * 16 + g;
    if (rg >= valid_groups) {
      if constexpr (kGather) {
        if (addressing.row_target != nullptr) continue;
      }
      __nv_bfloat16* out_lo =
          output + static_cast<size_t>(m0 + row) * output_size;
      __nv_bfloat16* out_hi = out_lo + static_cast<size_t>(8) * output_size;
      const __nv_bfloat162 zero = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        const int column = (gate != 0 ? warp_col - block_channels : warp_col) +
                           cg * 8 + 2 * t;
        const int n = n0 + column;
        if (n >= output_size) continue;
        *reinterpret_cast<__nv_bfloat162*>(out_lo + n) = zero;
        *reinterpret_cast<__nv_bfloat162*>(out_hi + n) = zero;
      }
      continue;
    }
    float row_scale_lo;
    float row_scale_hi;
    int target_lo = m0 + row;
    int target_hi = m0 + row + 8;
    __nv_bfloat16* out_lo =
        output + static_cast<size_t>(m0 + row) * output_size;
    __nv_bfloat16* out_hi = out_lo + static_cast<size_t>(8) * output_size;
    if constexpr (kGather) {
      const int source_lo = addressing.row_source[m0 + row];
      const int source_hi = addressing.row_source[m0 + row + 8];
      row_scale_lo = source_lo >= 0 ? row_scale[source_lo] : 1.0f;
      row_scale_hi = source_hi >= 0 ? row_scale[source_hi] : 1.0f;
      if (addressing.row_target != nullptr) {
        target_lo = addressing.row_target[m0 + row];
        target_hi = addressing.row_target[m0 + row + 8];
        out_lo = output + static_cast<size_t>(max(target_lo, 0)) * output_size;
        out_hi = output + static_cast<size_t>(max(target_hi, 0)) * output_size;
      }
    } else {
      row_scale_lo = row_scale[m0 + row];
      row_scale_hi = row_scale[m0 + row + 8];
    }
    const float unscale_lo = 1.0f / row_scale_lo;
    const float unscale_hi = 1.0f / row_scale_hi;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const int column = (gate != 0 ? warp_col - block_channels : warp_col) +
                         cg * 8 + 2 * t;
      const int n = n0 + column;
      if (n >= output_size) continue;
      float2 lo = make_float2(acc[rg][cg][0], acc[rg][cg][1]);
      float2 hi = make_float2(acc[rg][cg][2], acc[rg][cg][3]);
      float2 scale = make_float2(1.0f, 1.0f);
      float2 gate_scale = make_float2(1.0f, 1.0f);
      if constexpr (!kBlockwise) {
        const auto* up_or_plain = static_cast<const __nv_bfloat16*>(
            gate != 0 ? addressing.up_scales : addressing.gate_scales);
        scale = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(up_or_plain + n));
        if (gate != 0) {
          gate_scale = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(
                  static_cast<const __nv_bfloat16*>(addressing.gate_scales) +
                  n));
        }
      }
      lo.x *= scale.x * unscale_lo;
      lo.y *= scale.y * unscale_lo;
      hi.x *= scale.x * unscale_hi;
      hi.y *= scale.y * unscale_hi;
      if (gate != 0) {
        const float2 gate_lo = *reinterpret_cast<const float2*>(
            gate_s + row * block_channels + column);
        const float2 gate_hi = *reinterpret_cast<const float2*>(
            gate_s + (row + 8) * block_channels + column);
        if (addressing.gate_softcap == 0.0f && addressing.up_softcap == 0.0f) {
          lo.x *= Gelu(gate_lo.x * gate_scale.x * unscale_lo, gate);
          lo.y *= Gelu(gate_lo.y * gate_scale.y * unscale_lo, gate);
          hi.x *= Gelu(gate_hi.x * gate_scale.x * unscale_hi, gate);
          hi.y *= Gelu(gate_hi.y * gate_scale.y * unscale_hi, gate);
        } else {
          lo.x = ActivateSoftcappedSilu(gate_lo.x * gate_scale.x * unscale_lo,
                                        lo.x, addressing.gate_softcap,
                                        addressing.up_softcap);
          lo.y = ActivateSoftcappedSilu(gate_lo.y * gate_scale.y * unscale_lo,
                                        lo.y, addressing.gate_softcap,
                                        addressing.up_softcap);
          hi.x = ActivateSoftcappedSilu(gate_hi.x * gate_scale.x * unscale_hi,
                                        hi.x, addressing.gate_softcap,
                                        addressing.up_softcap);
          hi.y = ActivateSoftcappedSilu(gate_hi.y * gate_scale.y * unscale_hi,
                                        hi.y, addressing.gate_softcap,
                                        addressing.up_softcap);
        }
      }
      if constexpr (kGather) {
        if (target_lo >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(out_lo + n) =
              __floats2bfloat162_rn(lo.x, lo.y);
        }
        if (target_hi >= 0) {
          *reinterpret_cast<__nv_bfloat162*>(out_hi + n) =
              __floats2bfloat162_rn(hi.x, hi.y);
        }
      } else {
        *reinterpret_cast<__nv_bfloat162*>(out_lo + n) =
            __floats2bfloat162_rn(lo.x, lo.y);
        *reinterpret_cast<__nv_bfloat162*>(out_hi + n) =
            __floats2bfloat162_rn(hi.x, hi.y);
      }
    }
  }
}

bool DeviceSupportsGroupedGemmWide(int device) {
  constexpr int kMaxDevices = 64;
  static std::atomic<int> optin_ok[kMaxDevices]{};
  const bool cacheable = device >= 0 && device < kMaxDevices;
  int ok = cacheable ? optin_ok[device].load(std::memory_order_acquire) : 0;
  if (ok == 0) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    int shared_memory = 0;
    const cudaError_t status = cudaDeviceGetAttribute(
        &shared_memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (swapped) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (status != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    ok = static_cast<size_t>(shared_memory) >= kGroupedWideSharedBytes ? 1 : -1;
    if (cacheable) {
      optin_ok[device].store(ok, std::memory_order_release);
    }
  }
  return ok > 0;
}

template <bool kBlockwise, bool kGather, int kBits = 4>
cudaError_t LaunchGroupedGemmWideKernel(int device, dim3 grid,
                                        const __half* scaled,
                                        const WeightAddressing& addressing,
                                        const float* row_scale, int input_size,
                                        int output_size, int gate,
                                        __nv_bfloat16* output,
                                        cudaStream_t stream) {
  constexpr int kMaxDevices = 64;
  static std::atomic<int> attribute_set[kMaxDevices]{};
  const bool cacheable = device >= 0 && device < kMaxDevices;
  if (!cacheable ||
      attribute_set[device].load(std::memory_order_acquire) == 0) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    const cudaError_t status = cudaFuncSetAttribute(
        Int4GroupedGemmWideKernel<kBlockwise, kGather, kBits>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kGroupedWideSharedBytes));
    if (swapped) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (status != cudaSuccess) return status;
    if (cacheable) {
      attribute_set[device].store(1, std::memory_order_release);
    }
  }
  Int4GroupedGemmWideKernel<kBlockwise, kGather, kBits>
      <<<grid, kGroupedWideThreads, kGroupedWideSharedBytes, stream>>>(
          scaled, addressing, row_scale, input_size, output_size, gate, output);
  return cudaGetLastError();
}

size_t ScaleBytes(int rows) {
  return (static_cast<size_t>(rows) * sizeof(float) + 255) / 256 * 256;
}

int BlockChannels(const LiteRtNvidiaGemmShape& shape) {
  return shape.gate != 0 ? kBlockCols / 2 : kBlockCols;
}

int ColumnTiles(const LiteRtNvidiaGemmShape& shape) {
  return (shape.output_size + BlockChannels(shape) - 1) / BlockChannels(shape);
}

template <bool kBlockwise, bool kGrouped, bool kGather, bool kAsync,
          bool kAnyBlock = false, bool kZeroPoints = false>
cudaError_t LaunchDenseInt4GemmKernel(
    int device, dim3 grid, const __half* scaled,
    const GemmAddressing<kAnyBlock>& addressing, const float* row_scale,
    int input_size, int output_size, int gate, __nv_bfloat16* output,
    cudaStream_t stream) {
  constexpr size_t kSmem = kAsync ? kAsyncSharedBytes : kSharedBytes;
  constexpr int kMaxDevices = 64;
  static std::atomic<int> attribute_set[kMaxDevices]{};
  const bool cacheable = device >= 0 && device < kMaxDevices;
  if (!cacheable ||
      attribute_set[device].load(std::memory_order_acquire) == 0) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    const cudaError_t status = cudaFuncSetAttribute(
        Int4GemmKernel<kBlockwise, kGrouped, kGather, kAsync, kAnyBlock,
                       kZeroPoints>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmem));
    if (swapped) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (status != cudaSuccess) return status;
    if (cacheable) {
      attribute_set[device].store(1, std::memory_order_release);
    }
  }
  Int4GemmKernel<kBlockwise, kGrouped, kGather, kAsync, kAnyBlock, kZeroPoints>
      <<<grid, kThreads, kSmem, stream>>>(scaled, addressing, row_scale,
                                          input_size, output_size, gate,
                                          output);
  return cudaGetLastError();
}

// Whether the dense GEMM's launches on the current device take the kernels
// that keep a third chunk of packed weights in flight (kAsyncPipeline): the
// switch is on and the device has the shared memory for them, as
// DispatchDenseInt4Gemm decides it.
cudaError_t AnyBlockGemmUsesAsyncPipeline(int device, bool* use_async) {
  *use_async = false;
  if (!GemmAsyncPipelineEnabled()) return cudaSuccess;
  constexpr int kMaxDevices = 64;
  static std::atomic<int> optin_ok[kMaxDevices]{};
  const bool cacheable = device >= 0 && device < kMaxDevices;
  int ok = cacheable ? optin_ok[device].load(std::memory_order_acquire) : 0;
  if (ok == 0) {
    // The first launch may be inside a stream capture.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    int shared_memory = 0;
    const cudaError_t status = cudaDeviceGetAttribute(
        &shared_memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (swapped) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (status != cudaSuccess) return status;
    ok = static_cast<size_t>(shared_memory) >= kAsyncSharedBytes ? 1 : -1;
    if (cacheable) {
      optin_ok[device].store(ok, std::memory_order_release);
    }
  }
  *use_async = ok > 0;
  return cudaSuccess;
}

// The dense GEMM over scales per block of any multiple of 32 input dims.
cudaError_t DispatchAnyBlockInt4Gemm(dim3 grid, const __half* scaled,
                                     const AnyBlockAddressing& addressing,
                                     const float* row_scale, int input_size,
                                     int output_size, int gate,
                                     __nv_bfloat16* output,
                                     cudaStream_t stream) {
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  bool use_async = false;
  status = AnyBlockGemmUsesAsyncPipeline(device, &use_async);
  if (status != cudaSuccess) return status;
  if (addressing.gate_zero_points != nullptr) {
    return use_async
               ? LaunchDenseInt4GemmKernel<true, false, false, true, true,
                                           true>(
                     device, grid, scaled, addressing, row_scale, input_size,
                     output_size, gate, output, stream)
               : LaunchDenseInt4GemmKernel<true, false, false, false, true,
                                           true>(
                     device, grid, scaled, addressing, row_scale, input_size,
                     output_size, gate, output, stream);
  }
  return use_async
             ? LaunchDenseInt4GemmKernel<true, false, false, true, true, false>(
                   device, grid, scaled, addressing, row_scale, input_size,
                   output_size, gate, output, stream)
             : LaunchDenseInt4GemmKernel<true, false, false, false, true,
                                         false>(
                   device, grid, scaled, addressing, row_scale, input_size,
                   output_size, gate, output, stream);
}

template <bool kGrouped, bool kGather = false>
cudaError_t DispatchDenseInt4Gemm(bool blockwise, dim3 grid,
                                  const __half* scaled,
                                  const WeightAddressing& addressing,
                                  const float* row_scale, int input_size,
                                  int output_size, int gate,
                                  __nv_bfloat16* output, cudaStream_t stream) {
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  bool use_async = GemmAsyncPipelineEnabled();
  if (use_async) {
    constexpr int kMaxDevices = 64;
    static std::atomic<int> optin_ok[kMaxDevices]{};
    const bool cacheable = device >= 0 && device < kMaxDevices;
    int ok = cacheable ? optin_ok[device].load(std::memory_order_acquire) : 0;
    if (ok == 0) {
      int shared_memory = 0;
      status = cudaDeviceGetAttribute(
          &shared_memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
      if (status != cudaSuccess) return status;
      ok = static_cast<size_t>(shared_memory) >= kAsyncSharedBytes ? 1 : -1;
      if (cacheable) {
        optin_ok[device].store(ok, std::memory_order_release);
      }
    }
    use_async = ok > 0;
  }
  if (blockwise) {
    return use_async
               ? LaunchDenseInt4GemmKernel<true, kGrouped, kGather, true>(
                     device, grid, scaled, addressing, row_scale, input_size,
                     output_size, gate, output, stream)
               : LaunchDenseInt4GemmKernel<true, kGrouped, kGather, false>(
                     device, grid, scaled, addressing, row_scale, input_size,
                     output_size, gate, output, stream);
  }
  return use_async
             ? LaunchDenseInt4GemmKernel<false, kGrouped, kGather, true>(
                   device, grid, scaled, addressing, row_scale, input_size,
                   output_size, gate, output, stream)
             : LaunchDenseInt4GemmKernel<false, kGrouped, kGather, false>(
                   device, grid, scaled, addressing, row_scale, input_size,
                   output_size, gate, output, stream);
}

}  // namespace

extern "C" bool LiteRtNvidiaSubbyteGemmSupports(
    const LiteRtNvidiaGemmShape* shape) {
  if (shape == nullptr) return false;
  const bool int4 = shape->weight_bits == 0 || shape->weight_bits == 4;
  const bool int8 = shape->weight_bits == 8 &&
                    shape->gate == kLiteRtNvidiaGemmGateNone &&
                    shape->scale_block == 0;
  return (int4 || int8) && shape->rows > 0 &&
         shape->rows % kBlockRows == 0 && shape->input_size > 0 &&
         shape->input_size % kChunk == 0 && shape->output_size > 0 &&
         shape->output_size % 2 == 0 &&
         shape->gate >= kLiteRtNvidiaGemmGateNone &&
         shape->gate <= kLiteRtNvidiaGemmGateSilu &&
         (shape->scale_block == 0 ||
          (int4 && ScaleBlocksFit(shape->scale_block, shape->input_size)));
}

extern "C" bool LiteRtNvidiaSubbyteGemmAvailable() {
  int device = 0;
  int major = 0;
  int shared_memory = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                device) == cudaSuccess &&
         cudaDeviceGetAttribute(&shared_memory,
                                cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                device) == cudaSuccess &&
         major >= 8 && static_cast<size_t>(shared_memory) >= kSharedBytes;
}

extern "C" size_t LiteRtNvidiaSubbyteGemmWeightBytes(
    const LiteRtNvidiaGemmShape* shape) {
  if (!LiteRtNvidiaSubbyteGemmSupports(shape)) {
    return 0;
  }
  const size_t bits =
      static_cast<size_t>(shape->weight_bits == 0 ? 4 : shape->weight_bits);
  return static_cast<size_t>(shape->gate != 0 ? 2 : 1) * shape->output_size *
         shape->input_size * bits / 8;
}

extern "C" int32_t LiteRtNvidiaSubbyteGemmBlocks(
    const LiteRtNvidiaGemmShape* shape) {
  if (!LiteRtNvidiaSubbyteGemmSupports(shape)) {
    return 0;
  }
  return shape->rows / kBlockRows * ColumnTiles(*shape);
}

extern "C" bool LiteRtNvidiaSubbyteGemmFillsDevice(
    const LiteRtNvidiaGemmShape* shape) {
  int device = 0;
  int multiprocessors = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&multiprocessors,
                                cudaDevAttrMultiProcessorCount,
                                device) == cudaSuccess &&
         multiprocessors > 0 &&
         static_cast<int64_t>(LiteRtNvidiaSubbyteGemmBlocks(shape)) * 2 >=
             static_cast<int64_t>(multiprocessors) * 3;
}

extern "C" size_t LiteRtNvidiaSubbyteGemmWorkspaceBytes(
    const LiteRtNvidiaGemmShape* shape) {
  if (!LiteRtNvidiaSubbyteGemmSupports(shape)) {
    return 0;
  }
  // The scale of each row and the scaled rows, then for INT8 weights the
  // parts of a Stream-K launch (subbyte_gemm_w8.cu).
  return ScaleBytes(shape->rows) +
         static_cast<size_t>(shape->rows) * shape->input_size * sizeof(__half) +
         LiteRtNvidiaInt8WeightGemmPartBytes(shape);
}

extern "C" size_t LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(
    const LiteRtNvidiaGemmShape* shape) {
  // Zero points lie beside blockwise scales. The sums of the scaled rows over
  // each scale block, a float per row and block, follow the workspace of the
  // launch without zero points.
  if (!LiteRtNvidiaSubbyteGemmSupports(shape) || shape->scale_block == 0) {
    return 0;
  }
  const size_t block_sums = static_cast<size_t>(shape->rows) *
                            ScaleBlocks(shape->scale_block, shape->input_size) *
                            sizeof(float);
  return LiteRtNvidiaSubbyteGemmWorkspaceBytes(shape) +
         (block_sums + 255) / 256 * 256;
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4Gemm(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16Int4GemmNormed(shape, activation, nullptr, 0.0f,
                                              1.0f, weights, scales, output,
                                              workspace, stream);
}

namespace {

// The dense launch (LiteRtNvidiaLaunchBf16Int4GemmNormed), with the zero
// points of blockwise weights when `zero_points` is not null
// (LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints).
cudaError_t LaunchDenseInt4GemmNormed(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, const float* zero_points,
    void* output, void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaSubbyteGemmSupports(shape) ||
      (shape->weight_bits != 0 && shape->weight_bits != 4) ||
      activation == nullptr || weights == nullptr || scales == nullptr ||
      output == nullptr || workspace == nullptr ||
      (norm_scale != nullptr && norm_eps < 0.0f) ||
      (zero_points != nullptr && shape->scale_block == 0)) {
    return cudaErrorInvalidValue;
  }
  const bool blockwise = shape->scale_block != 0;
  float* row_scale = static_cast<float*>(workspace);
  __half* scaled = reinterpret_cast<__half*>(static_cast<char*>(workspace) +
                                             ScaleBytes(shape->rows));
  LaunchScaleRows(activation, nullptr, shape->rows, shape->input_size,
                  norm_scale, norm_eps, norm_multiplier, row_scale, scaled,
                  stream);
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  // Dense row-major weights: the up projection's channels follow the gate's.
  const uint64_t channel_bytes = static_cast<uint64_t>(shape->input_size) / 2;
  const uint64_t scale_stride =
      blockwise ? static_cast<uint64_t>(
                      ScaleBlocks(shape->scale_block, shape->input_size))
                : 1;
  const uint64_t up_channels = shape->gate != 0 ? shape->output_size : 0;
  const WeightAddressing addressing = {
      weights,
      weights + up_channels * channel_bytes,
      scales,
      static_cast<const uint8_t*>(scales) + up_channels * scale_stride * 2,
      channel_bytes,
      scale_stride,
      0,
      0,
      nullptr};
  const dim3 grid(shape->rows / kBlockRows, ColumnTiles(*shape));
  if (shape->scale_block > kScaleSegment || zero_points != nullptr) {
    // Scale blocks of more than 32 input dims, or zero points: the kernel
    // that finds the block of each 32 and adds the zero points' term. Blocks
    // of 32 without zero points, and per-channel scales, take the kernels
    // they always took.
    AnyBlockAddressing any_block = {};
    static_cast<WeightAddressing&>(any_block) = addressing;
    any_block.scale_segments =
        static_cast<uint32_t>(ScaleBlockSegments(shape->scale_block));
    any_block.scale_shift = ScaleBlockShift(shape->scale_block);
    any_block.scale_blocks = static_cast<int32_t>(scale_stride);
    if (zero_points != nullptr) {
      // The sums of the scaled rows over each scale block follow the rows in
      // the workspace (LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes).
      float* block_sums = reinterpret_cast<float*>(
          static_cast<char*>(workspace) +
          LiteRtNvidiaSubbyteGemmWorkspaceBytes(shape));
      LaunchBlockSums(scaled, shape->rows, shape->input_size,
                      shape->scale_block, block_sums, stream);
      const cudaError_t sums_status = cudaGetLastError();
      if (sums_status != cudaSuccess) return sums_status;
      any_block.gate_zero_points = zero_points;
      any_block.up_zero_points = zero_points + up_channels * scale_stride;
      any_block.block_sums = block_sums;
    }
    return DispatchAnyBlockInt4Gemm(
        grid, scaled, any_block, row_scale, shape->input_size,
        shape->output_size, shape->gate, static_cast<__nv_bfloat16*>(output),
        stream);
  }
  return DispatchDenseInt4Gemm<false>(
      blockwise, grid, scaled, addressing, row_scale, shape->input_size,
      shape->output_size, shape->gate, static_cast<__nv_bfloat16*>(output),
      stream);
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4GemmNormed(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream) {
  return LaunchDenseInt4GemmNormed(shape, activation, norm_scale, norm_eps,
                                   norm_multiplier, weights, scales,
                                   /*zero_points=*/nullptr, output, workspace,
                                   stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, const float* zero_points,
    void* output, void* workspace, cudaStream_t stream) {
  return LaunchDenseInt4GemmNormed(shape, activation, norm_scale, norm_eps,
                                   norm_multiplier, weights, scales,
                                   zero_points, output, workspace, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchGemmBlockSums(
    const void* scaled, int32_t rows, int32_t input_size, int32_t scale_block,
    float* block_sums, cudaStream_t stream) {
  if (scaled == nullptr || rows <= 0 || rows % kBlockRows != 0 ||
      input_size <= 0 || input_size % kChunk != 0 ||
      !ScaleBlocksFit(scale_block, input_size) || block_sums == nullptr) {
    return cudaErrorInvalidValue;
  }
  LaunchBlockSums(scaled, rows, input_size, scale_block, block_sums, stream);
  return cudaGetLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchGemmScaleRows(
    const void* activation, const int32_t* row_indices, int32_t rows,
    int32_t input_size, float* row_scale, void* scaled, cudaStream_t stream) {
  return LiteRtNvidiaLaunchGemmScaleRowsNormed(activation, row_indices, rows,
                                               input_size, nullptr, 0.0f, 1.0f,
                                               row_scale, scaled, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchGemmScaleRowsNormed(
    const void* activation, const int32_t* row_indices, int32_t rows,
    int32_t input_size, const float* norm_scale, float norm_eps,
    float norm_multiplier, float* row_scale, void* scaled,
    cudaStream_t stream) {
  if (activation == nullptr || rows <= 0 || rows % kBlockRows != 0 ||
      input_size <= 0 || input_size % kChunk != 0 || row_scale == nullptr ||
      scaled == nullptr || (norm_scale != nullptr && norm_eps < 0.0f)) {
    return cudaErrorInvalidValue;
  }
  LaunchScaleRows(activation, row_indices, rows, input_size, norm_scale,
                  norm_eps, norm_multiplier, row_scale, scaled, stream);
  return cudaGetLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
    const void* activation, int32_t rows, int32_t input_size,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    float* row_scale, void* scaled, cudaStream_t stream) {
  if (activation == nullptr || rows <= 0 || input_size <= 0 ||
      input_size % kChunk != 0 || row_scale == nullptr || scaled == nullptr ||
      (norm_scale != nullptr && norm_eps < 0.0f)) {
    return cudaErrorInvalidValue;
  }
  // One block per source row, as LiteRtNvidiaLaunchGemmScaleRowsNormed without
  // row indices: the register-cached kernel where it applies, the same bits.
  LaunchScaleRows(activation, nullptr, rows, input_size, norm_scale, norm_eps,
                  norm_multiplier, row_scale, scaled, stream);
  return cudaGetLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4GroupedGemm(
    const LiteRtNvidiaGemmShape* shape,
    const LiteRtNvidiaGroupedGemmWeights* weights, const void* scaled,
    const float* row_scale, void* output, cudaStream_t stream) {
  // The grouped GEMM's kernels take per-channel scales or scales per block of
  // 32 input dims only: larger blocks are the dense GEMM's.
  if (!LiteRtNvidiaSubbyteGemmSupports(shape) ||
      (shape->scale_block != 0 && shape->scale_block != kScaleSegment) ||
      (shape->weight_bits != 0 && shape->weight_bits != 4) ||
      weights == nullptr || weights->gate == nullptr ||
      weights->gate_scales == nullptr || weights->tile_experts == nullptr ||
      (shape->gate != 0 &&
       (weights->up == nullptr || weights->up_scales == nullptr)) ||
      (weights->gather_rows != 0 && weights->row_source == nullptr) ||
      (weights->row_target != nullptr && weights->gather_rows == 0) ||
      !std::isfinite(weights->gate_softcap) || weights->gate_softcap < 0.0f ||
      !std::isfinite(weights->up_softcap) || weights->up_softcap < 0.0f ||
      ((weights->gate_softcap > 0.0f || weights->up_softcap > 0.0f) &&
       shape->gate != kLiteRtNvidiaGemmGateSilu) ||
      scaled == nullptr || row_scale == nullptr || output == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int32_t grouped_tile_rows =
      weights->grouped_tile_rows == 0 ? kBlockRows : weights->grouped_tile_rows;
  if ((grouped_tile_rows != kGroupedRows && grouped_tile_rows != kBlockRows) ||
      (weights->host_memory != 0 && grouped_tile_rows == kGroupedRows)) {
    return cudaErrorInvalidValue;
  }
  const int32_t weight_bits =
      weights->weight_bits == 0 ? 4 : weights->weight_bits;
  if (weight_bits != 4 && weight_bits != 2) {
    return cudaErrorInvalidValue;
  }
  if (weight_bits == 2) {
    if (weights->host_memory != 0 || shape->scale_block != 32 ||
        (weights->centered != 0 && weights->centered != 1)) {
      return cudaErrorInvalidValue;
    }
  } else if (weights->centered != 0) {
    return cudaErrorInvalidValue;
  }
  const int32_t row_gating =
      (PrefillRowGatingEnabled() && weights->row_source != nullptr) ? 1 : 0;
  const bool blockwise = shape->scale_block == 32;
  const WeightAddressing addressing = {
      weights->gate,              weights->up,
      weights->gate_scales,       weights->up_scales,
      weights->channel_stride,    weights->scale_channel_stride,
      weights->expert_stride,     weights->expert_scale_stride,
      weights->tile_experts,      weights->gate_scale_max,
      weights->up_scale_max,      weights->max_channel_stride,
      weights->max_expert_stride, weights->compact_scales,
      weights->row_source,        weights->row_target,
      grouped_tile_rows,          row_gating,
      weight_bits,                weights->centered,
      weights->gate_softcap,      weights->up_softcap};
  const bool gather = weights->gather_rows != 0;
  if (weights->host_memory != 0) {
    // Whole tiles through the dense GEMM's kernel: the same products in the
    // same order, so the rows of the expert are bit-identical.
    const dim3 tiles(ColumnTiles(*shape), shape->rows / kBlockRows);
    return gather ? DispatchDenseInt4Gemm<true, true>(
                        blockwise, tiles, static_cast<const __half*>(scaled),
                        addressing, row_scale, shape->input_size,
                        shape->output_size, shape->gate,
                        static_cast<__nv_bfloat16*>(output), stream)
                  : DispatchDenseInt4Gemm<true, false>(
                        blockwise, tiles, static_cast<const __half*>(scaled),
                        addressing, row_scale, shape->input_size,
                        shape->output_size, shape->gate,
                        static_cast<__nv_bfloat16*>(output), stream);
  }
  if (GroupedGemmWideEnabled()) {
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess &&
        DeviceSupportsGroupedGemmWide(device)) {
      const dim3 wide_grid(
          (ColumnTiles(*shape) + kGroupedWideTiles - 1) / kGroupedWideTiles,
          shape->rows / kGroupedRows);
      if (weight_bits == 2) {
        return gather
                   ? LaunchGroupedGemmWideKernel<true, true, 2>(
                         device, wide_grid, static_cast<const __half*>(scaled),
                         addressing, row_scale, shape->input_size,
                         shape->output_size, shape->gate,
                         static_cast<__nv_bfloat16*>(output), stream)
                   : LaunchGroupedGemmWideKernel<true, false, 2>(
                         device, wide_grid, static_cast<const __half*>(scaled),
                         addressing, row_scale, shape->input_size,
                         shape->output_size, shape->gate,
                         static_cast<__nv_bfloat16*>(output), stream);
      }
      if (gather) {
        return blockwise
                   ? LaunchGroupedGemmWideKernel<true, true>(
                         device, wide_grid, static_cast<const __half*>(scaled),
                         addressing, row_scale, shape->input_size,
                         shape->output_size, shape->gate,
                         static_cast<__nv_bfloat16*>(output), stream)
                   : LaunchGroupedGemmWideKernel<false, true>(
                         device, wide_grid, static_cast<const __half*>(scaled),
                         addressing, row_scale, shape->input_size,
                         shape->output_size, shape->gate,
                         static_cast<__nv_bfloat16*>(output), stream);
      }
      return blockwise
                 ? LaunchGroupedGemmWideKernel<true, false>(
                       device, wide_grid, static_cast<const __half*>(scaled),
                       addressing, row_scale, shape->input_size,
                       shape->output_size, shape->gate,
                       static_cast<__nv_bfloat16*>(output), stream)
                 : LaunchGroupedGemmWideKernel<false, false>(
                       device, wide_grid, static_cast<const __half*>(scaled),
                       addressing, row_scale, shape->input_size,
                       shape->output_size, shape->gate,
                       static_cast<__nv_bfloat16*>(output), stream);
    }
  }
  const dim3 grid(ColumnTiles(*shape), shape->rows / kGroupedRows);
  if (weight_bits == 2) {
    if (gather) {
      Int4GroupedGemmKernel<true, true, 2>
          <<<grid, kGroupedThreads, kGroupedSharedBytes, stream>>>(
              static_cast<const __half*>(scaled), addressing, row_scale,
              shape->input_size, shape->output_size, shape->gate,
              static_cast<__nv_bfloat16*>(output));
    } else {
      Int4GroupedGemmKernel<true, false, 2>
          <<<grid, kGroupedThreads, kGroupedSharedBytes, stream>>>(
              static_cast<const __half*>(scaled), addressing, row_scale,
              shape->input_size, shape->output_size, shape->gate,
              static_cast<__nv_bfloat16*>(output));
    }
    return cudaGetLastError();
  }
  if (gather) {
    if (blockwise) {
      Int4GroupedGemmKernel<true, true>
          <<<grid, kGroupedThreads, kGroupedSharedBytes, stream>>>(
              static_cast<const __half*>(scaled), addressing, row_scale,
              shape->input_size, shape->output_size, shape->gate,
              static_cast<__nv_bfloat16*>(output));
    } else {
      Int4GroupedGemmKernel<false, true>
          <<<grid, kGroupedThreads, kGroupedSharedBytes, stream>>>(
              static_cast<const __half*>(scaled), addressing, row_scale,
              shape->input_size, shape->output_size, shape->gate,
              static_cast<__nv_bfloat16*>(output));
    }
    return cudaGetLastError();
  }
  if (blockwise) {
    Int4GroupedGemmKernel<true, false>
        <<<grid, kGroupedThreads, kGroupedSharedBytes, stream>>>(
            static_cast<const __half*>(scaled), addressing, row_scale,
            shape->input_size, shape->output_size, shape->gate,
            static_cast<__nv_bfloat16*>(output));
  } else {
    Int4GroupedGemmKernel<false, false>
        <<<grid, kGroupedThreads, kGroupedSharedBytes, stream>>>(
            static_cast<const __half*>(scaled), addressing, row_scale,
            shape->input_size, shape->output_size, shape->gate,
            static_cast<__nv_bfloat16*>(output));
  }
  return cudaGetLastError();
}

extern "C" void LiteRtNvidiaSetGemmScaleRowsFast(int32_t enabled) {
  gemm_scale_rows_fast.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetGemmAsyncPipeline(int32_t enabled) {
  gemm_async_pipeline.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetGroupedGemmWideOverrideForTest(int32_t enabled) {
  grouped_gemm_wide_override.store(enabled, std::memory_order_relaxed);
}
