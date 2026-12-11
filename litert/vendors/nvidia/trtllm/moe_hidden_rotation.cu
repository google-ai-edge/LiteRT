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

#include "litert/vendors/nvidia/trtllm/moe_hidden_rotation.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace litert::nvidia::moe_hidden_rotation {
namespace {

constexpr int kMaxThreads = 256;
constexpr int32_t kMaxStage2SmemFloats = 8192;
constexpr int32_t kStage2PreferredChunk = 64;
// The most dynamic shared memory a launch asks for: what the one-launch
// kernel takes for its widest row, under the 48 KiB every device gives a
// block without opting in.
constexpr size_t kMaxDynamicSmem =
    2 * static_cast<size_t>(kLiteRtNvidiaMoeHiddenRotationFusedMaxDim) *
    sizeof(float);
// Fallback block cap for a staged launch when the device SM count is unknown.
// On a known device the launch uses min(rows, SMs * 8) blocks so each block
// rotates more rows after staging q2 / q1 once.
constexpr int32_t kStagedMaxBlocksFallback = 2048;

// Layout constants of ScaleRowsFastKernel (subbyte_gemm.cu:282): scaled FP16
// outputs are tiled in 128-row tiles, then 64-value chunks, then rows within
// the tile.
constexpr int32_t kScaledTileRows = 128;
constexpr int32_t kScaledChunkCols = 64;

__device__ __forceinline__ float RoundToBf16Float(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

template <typename T>
struct HiddenTraits;

// Load4 and Store4 take four consecutive values at index `idx4` of a row
// read as groups of four (a row aligned to four values).
template <>
struct HiddenTraits<float> {
  __device__ __forceinline__ static float Load(float v) { return v; }
  __device__ __forceinline__ static float Store(float v) { return v; }
  __device__ __forceinline__ static float4 Load4(const float* row, int idx4) {
    return reinterpret_cast<const float4*>(row)[idx4];
  }
  __device__ __forceinline__ static void Store4(float* row, int idx4,
                                                float4 v) {
    reinterpret_cast<float4*>(row)[idx4] = v;
  }
};

template <>
struct HiddenTraits<__nv_bfloat16> {
  __device__ __forceinline__ static float Load(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
  __device__ __forceinline__ static __nv_bfloat16 Store(float v) {
    return __float2bfloat16_rn(v);
  }
  // A BF16 value is the high half of the FP32 value it converts to.
  __device__ __forceinline__ static float4 Load4(const __nv_bfloat16* row,
                                                 int idx4) {
    const uint2 packed = reinterpret_cast<const uint2*>(row)[idx4];
    return make_float4(__uint_as_float(packed.x << 16),
                       __uint_as_float(packed.x & 0xffff0000u),
                       __uint_as_float(packed.y << 16),
                       __uint_as_float(packed.y & 0xffff0000u));
  }
  __device__ __forceinline__ static void Store4(__nv_bfloat16* row, int idx4,
                                                float4 v) {
    const uint32_t x = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
    const uint32_t y = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
    const uint32_t z = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
    const uint32_t w = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
    reinterpret_cast<uint2*>(row)[idx4] = make_uint2(x | (y << 16),
                                                     z | (w << 16));
  }
};

// Stage 1: one CTA per (row, block b), rotating block [d] in place by `q2`
// [d, d]: y[b][o] = sum_{i=0..d-1} x[b][i] * q2[o * d + i].
template <typename T>
__global__ void __launch_bounds__(kMaxThreads)
    MoeHiddenRotateQ2Kernel(T* __restrict__ hidden,
                            const float* __restrict__ q2, int32_t hidden_dim,
                            int32_t d) {
  extern __shared__ float smem[];
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t block = static_cast<size_t>(blockIdx.y);
  T* blk_ptr = hidden + row * static_cast<size_t>(hidden_dim) +
               block * static_cast<size_t>(d);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < d;
       i += static_cast<int32_t>(blockDim.x)) {
    smem[i] = HiddenTraits<T>::Load(blk_ptr[i]);
  }
  __syncthreads();
  for (int32_t o = static_cast<int32_t>(threadIdx.x); o < d;
       o += static_cast<int32_t>(blockDim.x)) {
    const float* q2_row = q2 + static_cast<size_t>(o) * d;
    float acc = 0.0f;
    for (int32_t i = 0; i < d; ++i) {
      acc = fmaf(smem[i], q2_row[i], acc);
    }
    blk_ptr[o] = HiddenTraits<T>::Store(acc);
  }
}

// Stage 2: one CTA per (row, column chunk [col_start, col_start + cols)),
// rotating across blocks in place by `q1` [m, m]:
// z[o][j] = sum_{k=0..m-1} q1[o * m + k] * y[k][j].
template <typename T>
__global__ void __launch_bounds__(kMaxThreads)
    MoeHiddenRotateQ1Kernel(T* __restrict__ hidden,
                            const float* __restrict__ q1, int32_t hidden_dim,
                            int32_t m, int32_t d, int32_t chunk) {
  extern __shared__ float smem[];
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int32_t col_start = static_cast<int32_t>(blockIdx.y) * chunk;
  const int32_t remaining = d - col_start;
  const int32_t cols = remaining < chunk ? remaining : chunk;
  T* row_ptr = hidden + row * static_cast<size_t>(hidden_dim);
  const int32_t total = m * cols;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total;
       idx += static_cast<int32_t>(blockDim.x)) {
    const int32_t k = idx / cols;
    const int32_t c = idx % cols;
    smem[idx] = HiddenTraits<T>::Load(
        row_ptr[static_cast<size_t>(k) * d + col_start + c]);
  }
  __syncthreads();
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total;
       idx += static_cast<int32_t>(blockDim.x)) {
    const int32_t o = idx / cols;
    const int32_t c = idx % cols;
    const float* q1_row = q1 + static_cast<size_t>(o) * m;
    float acc = 0.0f;
    for (int32_t k = 0; k < m; ++k) {
      acc = fmaf(q1_row[k], smem[static_cast<size_t>(k) * cols + c], acc);
    }
    row_ptr[static_cast<size_t>(o) * d + col_start + c] =
        HiddenTraits<T>::Store(acc);
  }
}

// Both stages in one launch: one CTA per row keeps the row (`in`) and the
// stage-1 result (`mid`) in shared memory as FP32, 2 * hidden_dim floats.
//   mid[b * d + o] = sum_{i=0..d-1} in[b * d + i] * q2[o * d + i]
//   out[p * d + j] = sum_{k=0..m-1} q1[p * m + k] * mid[k * d + j]
// The sums are the fmaf chains of the two kernels above, in the same
// ascending order from 0.0f. The whole row is read before any of it is
// written, so rotating in place is safe, and nothing is rounded between the
// stages: an FP32 row gets the bits the two kernels give it, a BF16 row is
// rounded once, at the end.
template <typename T>
__global__ void __launch_bounds__(kMaxThreads)
    MoeHiddenRotateFusedKernel(T* __restrict__ hidden,
                               const float* __restrict__ q2,
                               const float* __restrict__ q1, int32_t hidden_dim,
                               int32_t m, int32_t d) {
  extern __shared__ float smem[];
  float* in = smem;
  float* mid = smem + hidden_dim;
  T* row_ptr = hidden + static_cast<size_t>(blockIdx.x) *
                            static_cast<size_t>(hidden_dim);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t threads = static_cast<int32_t>(blockDim.x);
  for (int32_t idx = tid; idx < hidden_dim; idx += threads) {
    in[idx] = HiddenTraits<T>::Load(row_ptr[idx]);
  }
  __syncthreads();
  for (int32_t idx = tid; idx < hidden_dim; idx += threads) {
    const int32_t b = idx / d;
    const int32_t o = idx - b * d;
    const float* block = in + static_cast<size_t>(b) * d;
    const float* q2_row = q2 + static_cast<size_t>(o) * d;
    float acc = 0.0f;
    for (int32_t i = 0; i < d; ++i) {
      acc = fmaf(block[i], q2_row[i], acc);
    }
    mid[idx] = acc;
  }
  __syncthreads();
  for (int32_t idx = tid; idx < hidden_dim; idx += threads) {
    const int32_t p = idx / d;
    const int32_t j = idx - p * d;
    const float* q1_row = q1 + static_cast<size_t>(p) * m;
    float acc = 0.0f;
    for (int32_t k = 0; k < m; ++k) {
      acc = fmaf(q1_row[k], mid[static_cast<size_t>(k) * d + j], acc);
    }
    row_ptr[idx] = HiddenTraits<T>::Store(acc);
  }
}

// acc += x . w over four consecutive values, in ascending order.
__device__ __forceinline__ void Dot4Accum(float& acc, float4 x, float4 w) {
  acc = fmaf(x.x, w.x, acc);
  acc = fmaf(x.y, w.y, acc);
  acc = fmaf(x.z, w.z, acc);
  acc = fmaf(x.w, w.w, acc);
}

// acc[c] += w[k] * x_k[c] for four consecutive k in ascending order, over
// four columns c.
__device__ __forceinline__ void Scale4Accum(float4& acc, float4 w, float4 x0,
                                            float4 x1, float4 x2, float4 x3) {
  acc.x = fmaf(w.x, x0.x, acc.x);
  acc.y = fmaf(w.x, x0.y, acc.y);
  acc.z = fmaf(w.x, x0.z, acc.z);
  acc.w = fmaf(w.x, x0.w, acc.w);
  acc.x = fmaf(w.y, x1.x, acc.x);
  acc.y = fmaf(w.y, x1.y, acc.y);
  acc.z = fmaf(w.y, x1.z, acc.z);
  acc.w = fmaf(w.y, x1.w, acc.w);
  acc.x = fmaf(w.z, x2.x, acc.x);
  acc.y = fmaf(w.z, x2.y, acc.y);
  acc.z = fmaf(w.z, x2.z, acc.z);
  acc.w = fmaf(w.z, x2.w, acc.w);
  acc.x = fmaf(w.w, x3.x, acc.x);
  acc.y = fmaf(w.w, x3.y, acc.y);
  acc.z = fmaf(w.w, x3.z, acc.z);
  acc.w = fmaf(w.w, x3.w, acc.w);
}

// The float4 a row of `d` values takes in shared memory: d / 4, made odd so
// that the threads of a warp reading one column of consecutive rows fall on
// different banks.
__host__ __device__ __forceinline__ int StagedRowStride4(int d) {
  return (d >> 2) | 1;
}

// The float4 a staged `q2` [d, d] takes: its rows with one float4 of skew
// before every fourth, so that the threads of a warp reading consecutive
// groups of four rows fall on different banks.
__host__ __device__ __forceinline__ int StagedQ2Size4(int d) {
  return d * (d >> 2) + (d >> 2);
}

// MoeHiddenRotateFusedKernel with every load shared by a warp or coalesced:
// both stages in one launch, the row and the stage-1 result in shared memory
// as FP32, and the same sums,
//   mid[b * d + o] = sum_{i=0..d-1} in[b * d + i] * q2[o * d + i]
//   out[p * d + j] = sum_{k=0..m-1} q1[p * m + k] * mid[k * d + j]
// each the fmaf chain of that kernel in the same ascending order from 0.0f
// with the same operands, so a row gets the same bits: an FP32 row those of
// the two kernels above, a BF16 row one rounding at the end.
//
// That kernel gives a thread one output and reads a matrix one value a
// product from global memory, every thread of a warp a different row of it:
// 32 cache lines a load. Here d and m are multiples of 4 and the row and the
// matrices are aligned for float4 loads. A thread of stage 1 computes four
// consecutive outputs o of one block b, the warp's threads taking consecutive
// blocks, so the q2 values a step reads are the same for the whole warp; a
// thread of stage 2 computes four consecutive columns j of one output block
// p, the warp's threads taking consecutive columns, so its q1 values are
// those of a few rows. With kStageQ2 and kStageQ1 the block first copies the
// matrix into shared memory (the launch stages what fits), and reads global
// memory otherwise.
//
// A block rotates the rows blockIdx.x, blockIdx.x + gridDim.x, ...: one row
// where the grid has a block per row, several in a launch of more rows than
// blocks. A row is read whole before any of it is written and belongs to one
// block, so rotating in place is safe.
//
// A thread's float4 of a row are tid, tid + blockDim.x, ...: `step` holds
// blockDim.x as (quotient, remainder) by d / 4 and by m, with which the
// thread steps from one to the next without dividing.
struct StagedSteps {
  int32_t quotient_d4;
  int32_t remainder_d4;
  int32_t quotient_m;
  int32_t remainder_m;
};

template <typename T, bool kStageQ2, bool kStageQ1, bool kScaled>
__global__ void __launch_bounds__(kMaxThreads)
    MoeHiddenRotateStagedKernel(T* __restrict__ hidden,
                                const float4* __restrict__ q2,
                                const float4* __restrict__ q1, int32_t rows,
                                int32_t hidden_dim, int32_t m, int32_t d,
                                StagedSteps step, float* __restrict__ row_scale,
                                __half* __restrict__ scaled) {
  static_assert(!kScaled || std::is_same<T, __nv_bfloat16>::value,
                "kScaled requires BF16 hidden input");
  extern __shared__ float4 smem4[];
  __shared__ float max_s[kMaxThreads / 32];
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  const int d4 = d >> 2;
  const int m4 = m >> 2;
  const int total4 = m * d4;  // hidden_dim / 4
  const int row_stride4 = StagedRowStride4(d);
  const int q1_stride4 = m4 | 1;
  // The thread's first float4 as (block, float4 column) and as (four outputs,
  // block).
  const int first_block = tid / d4;
  const int first_column4 = tid - first_block * d4;
  const int first_tile = tid / m;
  const int first_tile_block = tid - first_tile * m;
  float4* in4 = smem4;
  float4* mid4 = in4 + m * row_stride4;
  float4* q2_smem = mid4 + m * row_stride4;
  float4* q1_smem = q2_smem + (kStageQ2 ? StagedQ2Size4(d) : 0);
  // The matrices, which the barrier after the first row's load publishes.
  if constexpr (kStageQ2) {
    for (int idx = tid; idx < d * d4; idx += threads) {
      // Row o = idx / d4 goes o / 4 float4 further.
      q2_smem[idx + idx / d] = __ldg(q2 + idx);
    }
  }
  if constexpr (kStageQ1) {
    for (int idx = tid; idx < m * m4; idx += threads) {
      const int p = idx / m4;
      q1_smem[p * q1_stride4 + (idx - p * m4)] = __ldg(q1 + idx);
    }
  }
  for (size_t row = blockIdx.x; row < static_cast<size_t>(rows);
       row += gridDim.x) {
    T* row_ptr = hidden + row * static_cast<size_t>(hidden_dim);
    {
      int b = first_block;
      int c4 = first_column4;
      for (int idx4 = tid; idx4 < total4; idx4 += threads) {
        in4[b * row_stride4 + c4] = HiddenTraits<T>::Load4(row_ptr, idx4);
        b += step.quotient_d4;
        c4 += step.remainder_d4;
        if (c4 >= d4) {
          c4 -= d4;
          ++b;
        }
      }
    }
    // Also waits for the stage 2 of the row before, which reads `mid4`.
    __syncthreads();
    // Stage 1: outputs 4 * tile .. 4 * tile + 3 of block b.
    int tile = first_tile;
    int b = first_tile_block;
    for (int idx = tid; idx < total4; idx += threads) {
      const float4* x = in4 + b * row_stride4;
      float a0 = 0.0f;
      float a1 = 0.0f;
      float a2 = 0.0f;
      float a3 = 0.0f;
      if constexpr (kStageQ2) {
        const float4* w = q2_smem + tile * (4 * d4 + 1);
        for (int i4 = 0; i4 < d4; ++i4) {
          const float4 xv = x[i4];
          Dot4Accum(a0, xv, w[i4]);
          Dot4Accum(a1, xv, w[d4 + i4]);
          Dot4Accum(a2, xv, w[2 * d4 + i4]);
          Dot4Accum(a3, xv, w[3 * d4 + i4]);
        }
      } else {
        const float4* w = q2 + static_cast<size_t>(tile) * 4 * d4;
        for (int i4 = 0; i4 < d4; ++i4) {
          const float4 xv = x[i4];
          Dot4Accum(a0, xv, __ldg(w + i4));
          Dot4Accum(a1, xv, __ldg(w + d4 + i4));
          Dot4Accum(a2, xv, __ldg(w + 2 * d4 + i4));
          Dot4Accum(a3, xv, __ldg(w + 3 * d4 + i4));
        }
      }
      mid4[b * row_stride4 + tile] = make_float4(a0, a1, a2, a3);
      tile += step.quotient_m;
      b += step.remainder_m;
      if (b >= m) {
        b -= m;
        ++tile;
      }
    }
    __syncthreads();
    // Stage 2: columns 4 * j4 .. 4 * j4 + 3 of output block p.
    int p = first_block;
    int j4 = first_column4;
    float largest = 0.0f;
    for (int idx = tid; idx < total4; idx += threads) {
      const float4* y = mid4 + j4;
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if constexpr (kStageQ1) {
        const float4* w = q1_smem + p * q1_stride4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const float4* yk = y + 4 * k4 * row_stride4;
          Scale4Accum(acc, w[k4], yk[0], yk[row_stride4], yk[2 * row_stride4],
                      yk[3 * row_stride4]);
        }
      } else {
        const float4* w = q1 + static_cast<size_t>(p) * m4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const float4* yk = y + 4 * k4 * row_stride4;
          Scale4Accum(acc, __ldg(w + k4), yk[0], yk[row_stride4],
                      yk[2 * row_stride4], yk[3 * row_stride4]);
        }
      }
      if constexpr (kScaled) {
        // Round to BF16 and widen back to match what an unfused ScaleRows
        // launch would reload, staging in `in4` (dead after stage 1).
        const float4 rounded = make_float4(
            RoundToBf16Float(acc.x), RoundToBf16Float(acc.y),
            RoundToBf16Float(acc.z), RoundToBf16Float(acc.w));
        in4[idx] = rounded;
        largest = fmaxf(
            largest,
            fmaxf(fmaxf(fabsf(rounded.x), fabsf(rounded.y)),
                  fmaxf(fabsf(rounded.z), fabsf(rounded.w))));
      } else {
        HiddenTraits<T>::Store4(row_ptr, idx, acc);
      }
      p += step.quotient_d4;
      j4 += step.remainder_d4;
      if (j4 >= d4) {
        j4 -= d4;
        ++p;
      }
    }
    if constexpr (kScaled) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
      }
      const int warps = threads >> 5;
      if ((tid & 31) == 0) {
        max_s[tid >> 5] = largest;
      }
      __syncthreads();
      largest = 0.0f;
      for (int w = 0; w < warps; ++w) {
        largest = fmaxf(largest, max_s[w]);
      }
      int exponent = 0;
      if (largest > 0.0f && largest < INFINITY) {
        frexpf(largest, &exponent);
      }
      const float scale = ldexpf(1.0f, -exponent);
      if (tid == 0) {
        row_scale[row] = scale;
      }
      const size_t scaled_tile = row / kScaledTileRows;
      const size_t scaled_tile_row = row % kScaledTileRows;
      __half2* out2 = reinterpret_cast<__half2*>(
          scaled +
          scaled_tile * kScaledTileRows * static_cast<size_t>(hidden_dim) +
          scaled_tile_row * kScaledChunkCols);
      constexpr int kChunkGroups4 = kScaledChunkCols / 4;
      constexpr size_t kChunkStride2 =
          static_cast<size_t>(kScaledTileRows) * kScaledChunkCols / 2;
      for (int idx = tid; idx < total4; idx += threads) {
        const float4 v = in4[idx];
        const size_t chunk = static_cast<size_t>(idx / kChunkGroups4);
        const size_t pair_in_chunk =
            static_cast<size_t>(idx % kChunkGroups4) * 2;
        const size_t base2 = chunk * kChunkStride2 + pair_in_chunk;
        out2[base2] = __floats2half2_rn(v.x * scale, v.y * scale);
        out2[base2 + 1] = __floats2half2_rn(v.z * scale, v.w * scale);
      }
      // Wait for all reads of `in4` and `max_s` before the next row reuses
      // them.
      __syncthreads();
    } else {
      static_cast<void>(largest);
    }
  }
}

int SelectThreads(int32_t work) {
  if (work <= 32) return 32;
  if (work >= kMaxThreads) return kMaxThreads;
  return ((work + 31) / 32) * 32;
}

// LITERT_NVIDIA_MOE_ROTATION_FUSED=0 keeps the two kernels (read once);
// LiteRtNvidiaSetMoeHiddenRotationFusedForTest overrides it.
std::atomic<int32_t> g_fused_override{-1};

bool FusedFromEnvironment() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_ROTATION_FUSED");
  return value == nullptr || std::strcmp(value, "0") != 0;
}

bool FusedEnabled() {
  const int32_t override_value =
      g_fused_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = FusedFromEnvironment();
  return enabled;
}

// LITERT_NVIDIA_MOE_ROTATION_STAGED=0 keeps MoeHiddenRotateFusedKernel for
// the one launch (read once); LiteRtNvidiaSetMoeHiddenRotationStagedForTest
// overrides it.
std::atomic<int32_t> g_staged_override{-1};

bool StagedFromEnvironment() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_ROTATION_STAGED");
  return value == nullptr || std::strcmp(value, "0") != 0;
}

bool StagedEnabled() {
  const int32_t override_value =
      g_staged_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = StagedFromEnvironment();
  return enabled;
}

// What MoeHiddenRotateStagedKernel keeps in shared memory for a row of
// `hidden_dim` values in blocks of `d`
// (LiteRtNvidiaMoeHiddenRotationStagedPlan): the row and its stage-1 result,
// then q2, then q1, as far as kMaxDynamicSmem goes; 0 where the kernel does
// not take the shape.
int32_t StagedPlan(int32_t hidden_dim, int32_t d) {
  if (hidden_dim <= 0 || d <= 0 || hidden_dim % d != 0 ||
      hidden_dim > kLiteRtNvidiaMoeHiddenRotationFusedMaxDim) {
    return 0;
  }
  const int32_t m = hidden_dim / d;
  if ((d & 3) != 0 || (m & 3) != 0) return 0;
  const size_t limit4 = kMaxDynamicSmem / sizeof(float4);
  const size_t rows4 = 2 * static_cast<size_t>(m) * StagedRowStride4(d);
  const size_t q2_4 = static_cast<size_t>(StagedQ2Size4(d));
  const size_t q1_4 = static_cast<size_t>(m) * ((m >> 2) | 1);
  if (rows4 > limit4) return 0;
  int32_t plan = kLiteRtNvidiaMoeHiddenRotationStagedRows;
  if (rows4 + q2_4 > limit4) return plan;
  plan |= kLiteRtNvidiaMoeHiddenRotationStagedQ2;
  if (rows4 + q2_4 + q1_4 > limit4) return plan;
  return plan | kLiteRtNvidiaMoeHiddenRotationStagedQ1;
}

bool AlignedTo(const void* ptr, size_t bytes) {
  return reinterpret_cast<uintptr_t>(ptr) % bytes == 0;
}

int QueryDeviceMultiProcessors() {
  static constexpr int kMaxDevices = 64;
  static std::atomic<int> device_sm_count[kMaxDevices]{};
  int device = -1;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0 &&
      device < kMaxDevices) {
    const int cached = device_sm_count[device].load(std::memory_order_acquire);
    if (cached > 0) return cached;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int sms = 0;
  cudaError_t status = device >= 0 ? cudaSuccess : cudaGetDevice(&device);
  if (status == cudaSuccess && device >= 0) {
    int count = 0;
    status =
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
    if (status == cudaSuccess && count > 0) {
      if (device < kMaxDevices) {
        device_sm_count[device].store(count, std::memory_order_release);
      }
      sms = count;
    }
  }
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (sms <= 0 && status != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
  }
  return sms;
}

int32_t StagedMaxBlocks() {
  const int sms = QueryDeviceMultiProcessors();
  return sms > 0 ? sms * 8 : kStagedMaxBlocksFallback;
}

// Launches MoeHiddenRotateStagedKernel as `plan` (nonzero) stages it.
template <typename T, bool kScaled>
cudaError_t LaunchStaged(T* hidden, int32_t rows, int32_t hidden_dim, int32_t d,
                         const float* q2, const float* q1, int32_t plan,
                         float* row_scale, __half* scaled,
                         cudaStream_t stream) {
  const int32_t m = hidden_dim / d;
  const bool stage_q2 = (plan & kLiteRtNvidiaMoeHiddenRotationStagedQ2) != 0;
  const bool stage_q1 = (plan & kLiteRtNvidiaMoeHiddenRotationStagedQ1) != 0;
  const size_t smem4 = 2 * static_cast<size_t>(m) * StagedRowStride4(d) +
                       (stage_q2 ? static_cast<size_t>(StagedQ2Size4(d)) : 0) +
                       (stage_q1 ? static_cast<size_t>(m) * ((m >> 2) | 1) : 0);
  const size_t smem = smem4 * sizeof(float4);
  const auto grid = static_cast<unsigned>(std::min(rows, StagedMaxBlocks()));
  // A thread a float4 of the row, in both stages.
  const int threads = SelectThreads(hidden_dim / 4);
  const int32_t d4 = d / 4;
  const StagedSteps step = {threads / d4, threads % d4, threads / m,
                            threads % m};
  const auto* q2_4 = reinterpret_cast<const float4*>(q2);
  const auto* q1_4 = reinterpret_cast<const float4*>(q1);
  if (stage_q1) {
    MoeHiddenRotateStagedKernel<T, true, true, kScaled>
        <<<grid, threads, smem, stream>>>(hidden, q2_4, q1_4, rows, hidden_dim,
                                          m, d, step, row_scale, scaled);
  } else if (stage_q2) {
    MoeHiddenRotateStagedKernel<T, true, false, kScaled>
        <<<grid, threads, smem, stream>>>(hidden, q2_4, q1_4, rows, hidden_dim,
                                          m, d, step, row_scale, scaled);
  } else {
    MoeHiddenRotateStagedKernel<T, false, false, kScaled>
        <<<grid, threads, smem, stream>>>(hidden, q2_4, q1_4, rows, hidden_dim,
                                          m, d, step, row_scale, scaled);
  }
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t LaunchTyped(T* hidden, int32_t rows, int32_t hidden_dim, int32_t d,
                        const float* q2, const float* q1, cudaStream_t stream) {
  const int32_t m = hidden_dim / d;
  // One stage is one launch already, of m CTAs a row.
  if (q1 != nullptr &&
      hidden_dim <= kLiteRtNvidiaMoeHiddenRotationFusedMaxDim &&
      FusedEnabled()) {
    // The staged kernel where it takes the shape and the buffers are aligned
    // for its float4 loads (the row for four of its values).
    if (StagedEnabled()) {
      const int32_t plan = StagedPlan(hidden_dim, d);
      if (plan != 0 && AlignedTo(hidden, 4 * sizeof(T)) &&
          AlignedTo(q2, sizeof(float4)) && AlignedTo(q1, sizeof(float4))) {
        return LaunchStaged<T, false>(hidden, rows, hidden_dim, d, q2, q1, plan,
                                      /*row_scale=*/nullptr, /*scaled=*/nullptr,
                                      stream);
      }
    }
    const size_t fused_smem =
        2 * static_cast<size_t>(hidden_dim) * sizeof(float);
    MoeHiddenRotateFusedKernel<T><<<static_cast<unsigned>(rows),
                                    SelectThreads(hidden_dim), fused_smem,
                                    stream>>>(hidden, q2, q1, hidden_dim, m, d);
    return cudaPeekAtLastError();
  }
  const dim3 stage1_grid(static_cast<unsigned>(rows), static_cast<unsigned>(m));
  const int stage1_threads = SelectThreads(d);
  const size_t stage1_smem = static_cast<size_t>(d) * sizeof(float);
  MoeHiddenRotateQ2Kernel<T><<<stage1_grid, stage1_threads, stage1_smem,
                               stream>>>(hidden, q2, hidden_dim, d);
  cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess || q1 == nullptr) {
    return status;
  }

  const int32_t max_chunk = kMaxStage2SmemFloats / m;
  const int32_t chunk =
      std::min(d, std::min(kStage2PreferredChunk, max_chunk));
  const int32_t col_chunks = (d + chunk - 1) / chunk;
  const dim3 stage2_grid(static_cast<unsigned>(rows),
                         static_cast<unsigned>(col_chunks));
  const int stage2_threads = SelectThreads(m * chunk);
  const size_t stage2_smem =
      static_cast<size_t>(m) * static_cast<size_t>(chunk) * sizeof(float);
  MoeHiddenRotateQ1Kernel<T><<<stage2_grid, stage2_threads, stage2_smem,
                               stream>>>(hidden, q1, hidden_dim, m, d, chunk);
  return cudaPeekAtLastError();
}

}  // namespace
}  // namespace litert::nvidia::moe_hidden_rotation

extern "C" bool LiteRtNvidiaMoeHiddenRotationSupports(int32_t hidden_dim,
                                                      int32_t d) {
  if (hidden_dim <= 0 || d <= 0 || hidden_dim % d != 0) {
    return false;
  }
  const int32_t m = hidden_dim / d;
  return d <= kLiteRtNvidiaMoeHiddenRotationMaxDim &&
         m <= kLiteRtNvidiaMoeHiddenRotationMaxDim;
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeHiddenRotation(
    void* hidden, int32_t type, int32_t rows, int32_t hidden_dim, int32_t d,
    const float* q2, const float* q1, cudaStream_t stream) {
  using namespace litert::nvidia::moe_hidden_rotation;
  if (hidden == nullptr || q2 == nullptr || rows <= 0 ||
      !LiteRtNvidiaMoeHiddenRotationSupports(hidden_dim, d)) {
    return cudaErrorInvalidValue;
  }
  if (type == kLiteRtNvidiaMoeHiddenFp32) {
    return LaunchTyped<float>(static_cast<float*>(hidden), rows, hidden_dim, d,
                              q2, q1, stream);
  }
  if (type == kLiteRtNvidiaMoeHiddenBf16) {
    return LaunchTyped<__nv_bfloat16>(static_cast<__nv_bfloat16*>(hidden), rows,
                                      hidden_dim, d, q2, q1, stream);
  }
  return cudaErrorInvalidValue;
}

extern "C" bool LiteRtNvidiaMoeHiddenRotationFused(void) {
  return litert::nvidia::moe_hidden_rotation::FusedEnabled();
}

extern "C" void LiteRtNvidiaSetMoeHiddenRotationFusedForTest(int32_t mode) {
  litert::nvidia::moe_hidden_rotation::g_fused_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" bool LiteRtNvidiaMoeHiddenRotationStaged(void) {
  return litert::nvidia::moe_hidden_rotation::StagedEnabled();
}

extern "C" void LiteRtNvidiaSetMoeHiddenRotationStagedForTest(int32_t mode) {
  litert::nvidia::moe_hidden_rotation::g_staged_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" int32_t LiteRtNvidiaMoeHiddenRotationStagedPlan(int32_t hidden_dim,
                                                           int32_t d) {
  return litert::nvidia::moe_hidden_rotation::StagedPlan(hidden_dim, d);
}

extern "C" bool LiteRtNvidiaMoeHiddenRotationScaledSupports(int32_t hidden_dim,
                                                            int32_t d) {
  using namespace litert::nvidia::moe_hidden_rotation;
  return StagedPlan(hidden_dim, d) != 0 &&
         (hidden_dim % kScaledChunkCols) == 0;
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeHiddenRotationScaled(
    const void* hidden, int32_t rows, int32_t hidden_dim, int32_t d,
    const float* q2, const float* q1, float* row_scale, void* scaled,
    cudaStream_t stream) {
  using namespace litert::nvidia::moe_hidden_rotation;
  if (hidden == nullptr || q2 == nullptr || row_scale == nullptr ||
      scaled == nullptr || rows <= 0 ||
      !LiteRtNvidiaMoeHiddenRotationSupports(hidden_dim, d)) {
    return cudaErrorInvalidValue;
  }
  if (q1 == nullptr || !FusedEnabled() || !StagedEnabled()) {
    return cudaErrorNotSupported;
  }
  const int32_t plan = StagedPlan(hidden_dim, d);
  if (plan == 0 || (hidden_dim % kScaledChunkCols) != 0 ||
      !AlignedTo(hidden, 4 * sizeof(__nv_bfloat16)) ||
      !AlignedTo(q2, sizeof(float4)) || !AlignedTo(q1, sizeof(float4)) ||
      !AlignedTo(scaled, 16)) {
    return cudaErrorNotSupported;
  }
  return LaunchStaged<__nv_bfloat16, true>(
      const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(hidden)),
      rows, hidden_dim, d, q2, q1, plan, row_scale,
      static_cast<__half*>(scaled), stream);
}
