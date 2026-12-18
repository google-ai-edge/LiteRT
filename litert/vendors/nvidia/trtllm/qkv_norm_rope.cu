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

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "litert/vendors/nvidia/trtllm/qkv_norm_rope.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxDepth = 1024;

// The CTA's head of one token, in FP32, into the shared `values`: the head's
// row of the fused projection, RMS-normalized by `scale` (no scale when null)
// when `normalize`, then turned by the token's position when `rotate`. Every
// thread of the CTA calls it; `partial` is the shared scratch of the sum.
// QkvNormRopeKernel and QkvNormRopeKvWriteKernel differ only in where they
// store `values`.
__device__ __forceinline__ void QkvNormRopeHead(
    const __nv_bfloat16* __restrict__ row, const float* __restrict__ scale,
    bool normalize, bool rotate, const int32_t* __restrict__ positions,
    int token, const LiteRtNvidiaQkvNormRopeParams& params, float* values,
    float* partial) {
  const int depth = params.depth;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < depth; i += kThreads) {
    const float x = __bfloat162float(row[i]);
    values[i] = x;
    sum += x * x;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float total = threadIdx.x < kThreads / 32 ? partial[threadIdx.x] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      total += __shfl_xor_sync(0xffffffffu, total, offset);
    }
    if (threadIdx.x == 0) partial[0] = total;
  }
  __syncthreads();
  const float inv_rms =
      normalize
          ? rsqrtf(partial[0] / static_cast<float>(depth) + params.epsilon)
          : 1.0f;
  __syncthreads();  // values complete, partial read
  if (normalize) {
    for (int i = threadIdx.x; i < depth; i += kThreads) {
      values[i] *= inv_rms * (scale != nullptr ? scale[i] : 1.0f);
    }
  }
  __syncthreads();
  if (rotate) {
    // Proportional RoPE: the timescales are spaced over all depth / 2 pairs
    // (i, i + depth / 2) and only the first rotary / 2 pairs turn, as in the
    // composite's decomposition. Equal to the plain RoPE when rotary = depth.
    const int half = params.rotary / 2;
    const float position = static_cast<float>(positions[token]);
    const float log_step = logf(params.max_timescale / params.min_timescale) /
                           static_cast<float>(depth / 2);
    for (int i = threadIdx.x; i < half; i += kThreads) {
      const float inv_timescale =
          expf(-static_cast<float>(i) * log_step) / params.min_timescale;
      float sine, cosine;
      sincosf(position * inv_timescale, &sine, &cosine);
      const float x1 = values[i];
      const float x2 = values[i + depth / 2];
      values[i] = x1 * cosine - x2 * sine;
      values[i + depth / 2] = x2 * cosine + x1 * sine;
    }
    __syncthreads();
  }
}

// The FP16 a key or value is stored as: the BF16 the composite's output has,
// in the caches' type.
__device__ __forceinline__ __half QkvKvFp16(float value) {
  const __nv_bfloat16 bf16 = __float2bfloat16_rn(value);
  return __float2half_rn(__bfloat162float(bf16));
}

// grid (heads + 2 kv_heads, tokens): one CTA per head of one token.
template <bool kKvFp16>
__global__ void __launch_bounds__(kThreads)
    QkvNormRopeKernel(const __nv_bfloat16* __restrict__ qkv,
                      const int32_t* __restrict__ positions,
                      const float* __restrict__ q_scale,
                      const float* __restrict__ k_scale,
                      LiteRtNvidiaQkvNormRopeParams params,
                      __nv_bfloat16* __restrict__ q, void* __restrict__ k,
                      void* __restrict__ v) {
  __shared__ float values[kMaxDepth];
  __shared__ float partial[kThreads / 32];
  const int head = blockIdx.x;
  const int token = blockIdx.y;
  const int depth = params.depth;
  // The projection's heads of a token, and this CTA's among them: with
  // shared_kv a value head reads its key head's row.
  const int in_heads =
      params.heads + (params.shared_kv != 0 ? 1 : 2) * params.kv_heads;
  const int in_head =
      params.shared_kv != 0 && head >= params.heads + params.kv_heads
          ? head - params.kv_heads
          : head;
  const __nv_bfloat16* row =
      qkv + (static_cast<size_t>(token) * in_heads + in_head) * depth;
  // Which projection, its scale and its output.
  const bool is_q = head < params.heads;
  const bool is_k = !is_q && head < params.heads + params.kv_heads;
  const float* scale = is_q ? q_scale : (is_k ? k_scale : nullptr);
  const bool normalize = is_q || is_k || params.has_v_norm != 0;
  const bool rotate = is_q || is_k;
  const size_t out_head =
      is_q
          ? static_cast<size_t>(head)
          : (is_k ? static_cast<size_t>(head - params.heads)
                  : static_cast<size_t>(head - params.heads - params.kv_heads));
  const size_t out_offset = (out_head * static_cast<size_t>(params.tokens) +
                             static_cast<size_t>(token)) *
                            static_cast<size_t>(depth);

  QkvNormRopeHead(row, scale, normalize, rotate, positions, token, params,
                  values, partial);
  if (is_q) {
    __nv_bfloat16* const dst = q + out_offset;
    for (int i = threadIdx.x; i < depth; i += kThreads) {
      dst[i] = __float2bfloat16_rn(values[i]);
    }
  } else if constexpr (kKvFp16) {
    __half* const dst = static_cast<__half*>(is_k ? k : v) + out_offset;
    for (int i = threadIdx.x; i < depth; i += kThreads) {
      dst[i] = QkvKvFp16(values[i]);
    }
  } else {
    __nv_bfloat16* const dst =
        static_cast<__nv_bfloat16*>(is_k ? k : v) + out_offset;
    for (int i = threadIdx.x; i < depth; i += kThreads) {
      dst[i] = __float2bfloat16_rn(values[i]);
    }
  }
}

// What the write kernel takes of LiteRtNvidiaQkvKvWrite, by value.
struct KvWriteArgs {
  __half* cache_k;
  __half* cache_v;
  int32_t cache_rows;
  int32_t ring;
  const int32_t* params;
  const int32_t* start_k;
  const int32_t* start_v;
};

// The grid of QkvNormRopeKernel. A query head goes to q as there; a key or
// value head of token t goes into its cache [kv_heads, cache_rows, depth], in
// FP16, at the row the cache update of the token's step writes:
//   linear: clamp(start, 0, cache_rows - tokens) + t, start being start_k[2]
//     for the keys and start_v[3] for the values;
//   ring: (params[0] % cache_rows + t) % cache_rows for t < params[3], and
//     nothing at all when params[0] < 0 or params[3] is outside [1, tokens].
// The positions are read here, on the device, so that a captured launch
// follows them.
__global__ void __launch_bounds__(kThreads)
    QkvNormRopeKvWriteKernel(const __nv_bfloat16* __restrict__ qkv,
                             const int32_t* __restrict__ positions,
                             const float* __restrict__ q_scale,
                             const float* __restrict__ k_scale,
                             LiteRtNvidiaQkvNormRopeParams params,
                             KvWriteArgs write, __nv_bfloat16* __restrict__ q) {
  __shared__ float values[kMaxDepth];
  __shared__ float partial[kThreads / 32];
  const int head = blockIdx.x;
  const int token = blockIdx.y;
  const int depth = params.depth;
  // The projection's heads of a token, and this CTA's among them: with
  // shared_kv a value head reads its key head's row.
  const int in_heads =
      params.heads + (params.shared_kv != 0 ? 1 : 2) * params.kv_heads;
  const int in_head =
      params.shared_kv != 0 && head >= params.heads + params.kv_heads
          ? head - params.kv_heads
          : head;
  const __nv_bfloat16* row =
      qkv + (static_cast<size_t>(token) * in_heads + in_head) * depth;
  const bool is_q = head < params.heads;
  const bool is_k = !is_q && head < params.heads + params.kv_heads;
  const float* scale = is_q ? q_scale : (is_k ? k_scale : nullptr);
  const bool normalize = is_q || is_k || params.has_v_norm != 0;
  const bool rotate = is_q || is_k;

  // The cache row of this CTA's head, or -1 for a row that is not written.
  int32_t cache_row = -1;
  if (!is_q) {
    if (write.ring != 0) {
      const int32_t position = write.params[0];
      const int32_t valid_rows = write.params[3];
      if (position >= 0 && valid_rows > 0 && valid_rows <= params.tokens &&
          token < valid_rows) {
        cache_row = position % write.cache_rows + token;
        if (cache_row >= write.cache_rows) cache_row -= write.cache_rows;
      }
    } else {
      const int32_t start = is_k ? write.start_k[2] : write.start_v[3];
      const int32_t last = write.cache_rows - params.tokens;
      cache_row = (start < 0 ? 0 : (start > last ? last : start)) + token;
    }
    if (cache_row < 0) return;
  }

  QkvNormRopeHead(row, scale, normalize, rotate, positions, token, params,
                  values, partial);
  if (is_q) {
    __nv_bfloat16* const dst =
        q + (static_cast<size_t>(head) * static_cast<size_t>(params.tokens) +
             static_cast<size_t>(token)) *
                static_cast<size_t>(depth);
    for (int i = threadIdx.x; i < depth; i += kThreads) {
      dst[i] = __float2bfloat16_rn(values[i]);
    }
    return;
  }
  const size_t kv_head =
      is_k ? static_cast<size_t>(head - params.heads)
           : static_cast<size_t>(head - params.heads - params.kv_heads);
  __half* const dst = (is_k ? write.cache_k : write.cache_v) +
                      (kv_head * static_cast<size_t>(write.cache_rows) +
                       static_cast<size_t>(cache_row)) *
                          static_cast<size_t>(depth);
  for (int i = threadIdx.x; i < depth; i += kThreads) {
    dst[i] = QkvKvFp16(values[i]);
  }
}

}  // namespace

extern "C" bool LiteRtNvidiaQkvNormRopeSupports(
    const LiteRtNvidiaQkvNormRopeParams* params) {
  return params != nullptr && params->tokens >= 1 && params->heads >= 1 &&
         params->kv_heads >= 1 && params->depth >= 2 &&
         params->depth <= kMaxDepth && params->depth % 2 == 0 &&
         params->rotary >= 0 && params->rotary <= params->depth &&
         params->rotary % 2 == 0 && params->epsilon >= 0.0f &&
         params->min_timescale > 0.0f &&
         params->max_timescale >= params->min_timescale &&
         (params->kv_fp16 == 0 || params->kv_fp16 == 1) &&
         (params->shared_kv == 0 || params->shared_kv == 1);
}

extern "C" cudaError_t LiteRtNvidiaLaunchQkvNormRope(
    const LiteRtNvidiaQkvNormRopeParams* params, const void* qkv,
    const int32_t* positions, const float* q_scale, const float* k_scale,
    void* q, void* k, void* v, cudaStream_t stream) {
  if (!LiteRtNvidiaQkvNormRopeSupports(params) || qkv == nullptr ||
      positions == nullptr || q_scale == nullptr || k_scale == nullptr ||
      q == nullptr || k == nullptr || v == nullptr) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(params->heads + 2 * params->kv_heads, params->tokens);
  if (params->kv_fp16 != 0) {
    QkvNormRopeKernel<true><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv), positions, q_scale, k_scale,
        *params, static_cast<__nv_bfloat16*>(q), k, v);
  } else {
    QkvNormRopeKernel<false><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv), positions, q_scale, k_scale,
        *params, static_cast<__nv_bfloat16*>(q), k, v);
  }
  return cudaPeekAtLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchQkvNormRopeKvWrite(
    const LiteRtNvidiaQkvNormRopeParams* params,
    const LiteRtNvidiaQkvKvWrite* write, const void* qkv,
    const int32_t* positions, const float* q_scale, const float* k_scale,
    void* q, cudaStream_t stream) {
  if (!LiteRtNvidiaQkvNormRopeSupports(params) || params->kv_fp16 != 1 ||
      write == nullptr || write->cache_k == nullptr ||
      write->cache_v == nullptr || write->cache_rows < params->tokens ||
      (write->ring != 0 && write->ring != 1) ||
      (write->ring != 0
           ? write->params == nullptr
           : (write->start_k == nullptr || write->start_v == nullptr)) ||
      qkv == nullptr || positions == nullptr || q_scale == nullptr ||
      k_scale == nullptr || q == nullptr) {
    return cudaErrorInvalidValue;
  }
  // The positions of the write stay on the device: nothing of them is read
  // here, so a captured launch replays with the values of its own step.
  const KvWriteArgs args = {static_cast<__half*>(write->cache_k),
                            static_cast<__half*>(write->cache_v),
                            write->cache_rows,
                            write->ring,
                            write->params,
                            write->start_k,
                            write->start_v};
  const dim3 grid(params->heads + 2 * params->kv_heads, params->tokens);
  QkvNormRopeKvWriteKernel<<<grid, kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(qkv), positions, q_scale, k_scale,
      *params, args, static_cast<__nv_bfloat16*>(q));
  return cudaPeekAtLastError();
}
