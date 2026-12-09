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
#include <cstddef>
#include <cstdint>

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

int SelectThreads(int32_t work) {
  if (work <= 32) return 32;
  if (work >= kMaxThreads) return kMaxThreads;
  return ((work + 31) / 32) * 32;
}

template <typename T>
cudaError_t LaunchTyped(T* hidden, int32_t rows, int32_t hidden_dim, int32_t d,
                        const float* q2, const float* q1, cudaStream_t stream) {
  const int32_t m = hidden_dim / d;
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
