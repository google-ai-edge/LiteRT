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
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace litert::nvidia::moe_hidden_rotation {
namespace {

constexpr int kMaxThreads = 256;
constexpr int32_t kMaxStage2SmemFloats = 8192;
constexpr int32_t kStage2PreferredChunk = 64;

template <typename T>
struct HiddenTraits;

template <>
struct HiddenTraits<float> {
  __device__ __forceinline__ static float Load(float v) { return v; }
  __device__ __forceinline__ static float Store(float v) { return v; }
};

template <>
struct HiddenTraits<__nv_bfloat16> {
  __device__ __forceinline__ static float Load(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
  __device__ __forceinline__ static __nv_bfloat16 Store(float v) {
    return __float2bfloat16_rn(v);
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

template <typename T>
cudaError_t LaunchTyped(T* hidden, int32_t rows, int32_t hidden_dim, int32_t d,
                        const float* q2, const float* q1, cudaStream_t stream) {
  const int32_t m = hidden_dim / d;
  // One stage is one launch already, of m CTAs a row.
  if (q1 != nullptr &&
      hidden_dim <= kLiteRtNvidiaMoeHiddenRotationFusedMaxDim &&
      FusedEnabled()) {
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
