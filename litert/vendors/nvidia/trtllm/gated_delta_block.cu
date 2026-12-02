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

// The block of gated_delta_block.h in launches around the recurrent update of
// gated_delta.h: the prologue (norms, gates and masks, into the update's
// head-major layout), the valid length of a masked chunk, the update, and the
// gated norm. Everything is FP32.

#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"

#include <cfloat>
#include <cstddef>
#include <cstdint>

#include "litert/vendors/nvidia/trtllm/gated_delta.h"

namespace {

// A block's threads: four warps, which share the elements of one row of a
// head however many those are.
constexpr int kThreads = 128;
constexpr int kValidThreads = 256;
// The widest row of conv_out or zba, in elements.
constexpr int64_t kMaxRowElements = int64_t{1} << 30;

struct Workspace {
  size_t q, k, v, beta, g, o, valid, total;
};

Workspace Layout(const LiteRtNvidiaGatedDeltaBlockParams& p) {
  const auto align = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
  const size_t tokens = p.tokens;
  const size_t keys = tokens * p.key_heads * p.key_dim * sizeof(float);
  const size_t values = tokens * p.value_heads * p.value_dim * sizeof(float);
  const size_t gates = tokens * p.value_heads * sizeof(float);
  Workspace w{};
  w.q = 0;
  w.k = align(w.q + keys);
  w.v = align(w.k + keys);
  w.beta = align(w.v + values);
  w.g = align(w.beta + gates);
  w.o = align(w.g + gates);
  w.valid = align(w.o + values);
  w.total = align(w.valid + sizeof(int32_t));
  return w;
}

// The sum of `x` over the block's kThreads threads.
__device__ __forceinline__ float BlockSum(float x, float* scratch) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  }
  if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = x;
  __syncthreads();
  return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

// grid (tokens, 2 * key_heads + value_heads): row t of one head, the q heads,
// then the k heads, then the v heads with their gates.
__global__ void __launch_bounds__(kThreads)
    PrologueKernel(const float* __restrict__ conv_out,
                   const float* __restrict__ zba,
                   const float* __restrict__ a_log,
                   const float* __restrict__ dt_bias,
                   const float* __restrict__ mask,
                   LiteRtNvidiaGatedDeltaBlockParams p, float* __restrict__ q,
                   float* __restrict__ k, float* __restrict__ v,
                   float* __restrict__ beta, float* __restrict__ g) {
  __shared__ float scratch[kThreads / 32];
  const int t = blockIdx.x;
  const int group = blockIdx.y;
  const size_t keys = static_cast<size_t>(p.key_heads) * p.key_dim;
  const size_t values = static_cast<size_t>(p.value_heads) * p.value_dim;
  const float kept = mask != nullptr ? mask[t] : 1.0f;
  const float* row = conv_out + static_cast<size_t>(t) * (2 * keys + values);
  if (group < 2 * p.key_heads) {
    // A row of q or k: both l2-normalized, q of its masked values and with
    // 1 / sqrt(key_dim) on top.
    const bool is_q = group < p.key_heads;
    const int head = is_q ? group : group - p.key_heads;
    const float* x = row + static_cast<size_t>(group) * p.key_dim;
    const float scale = is_q ? kept : 1.0f;
    float squares = 0.0f;
    for (int i = threadIdx.x; i < p.key_dim; i += kThreads) {
      const float value = x[i] * scale;
      squares += value * value;
    }
    squares = BlockSum(squares, scratch);
    float factor = rsqrtf(squares + p.eps);
    if (is_q) factor /= sqrtf(static_cast<float>(p.key_dim));
    float* normed =
        (is_q ? q : k) + (static_cast<size_t>(head) * p.tokens + t) * p.key_dim;
    for (int i = threadIdx.x; i < p.key_dim; i += kThreads) {
      normed[i] = x[i] * scale * factor;
    }
    return;
  }
  const int head = group - 2 * p.key_heads;
  const float* x = row + 2 * keys + static_cast<size_t>(head) * p.value_dim;
  float* value = v + (static_cast<size_t>(head) * p.tokens + t) * p.value_dim;
  for (int i = threadIdx.x; i < p.value_dim; i += kThreads) {
    value[i] = x[i];
  }
  if (threadIdx.x == 0) {
    const float* gates =
        zba + static_cast<size_t>(t) * (values + 2 * p.value_heads) + values;
    const float b = gates[head];
    const float a = gates[p.value_heads + head] + dt_bias[head];
    const size_t at = static_cast<size_t>(head) * p.tokens + t;
    beta[at] = 1.0f / (1.0f + expf(-b)) * kept;
    // softplus(a) as relu(a) + log1p(exp(-|a|)), which no a overflows.
    g[at] =
        -expf(a_log[head]) * (fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)))) * kept;
  }
}

// One block: the valid length the decomposition takes from the mask of a
// chunk, int32(max over t of mask[t] * (t + 1)), which for a mask of zeros
// and ones is the row after the last one it keeps.
__global__ void __launch_bounds__(kValidThreads)
    ValidLengthKernel(const float* __restrict__ mask, int tokens,
                      int32_t* __restrict__ valid_len) {
  __shared__ float partial[kValidThreads / 32];
  float last = -FLT_MAX;
  for (int t = threadIdx.x; t < tokens; t += kValidThreads) {
    last = fmaxf(last, mask[t] * static_cast<float>(t + 1));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    last = fmaxf(last, __shfl_xor_sync(0xffffffffu, last, offset));
  }
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = last;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kValidThreads / 32; ++w) {
      last = fmaxf(last, partial[w]);
    }
    valid_len[0] = static_cast<int32_t>(last);
  }
}

// grid (tokens, value_heads): the gated norm of row t of a head.
__global__ void __launch_bounds__(kThreads)
    EpilogueKernel(const float* __restrict__ o, const float* __restrict__ zba,
                   const float* __restrict__ norm_weight,
                   const float* __restrict__ mask,
                   LiteRtNvidiaGatedDeltaBlockParams p,
                   float* __restrict__ out) {
  __shared__ float scratch[kThreads / 32];
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  const size_t values = static_cast<size_t>(p.value_heads) * p.value_dim;
  const float* x = o + (static_cast<size_t>(head) * p.tokens + t) * p.value_dim;
  float squares = 0.0f;
  for (int i = threadIdx.x; i < p.value_dim; i += kThreads) {
    squares += x[i] * x[i];
  }
  squares = BlockSum(squares, scratch);
  const float factor = rsqrtf(squares / p.value_dim + p.norm_eps);
  const bool kept = mask == nullptr || mask[t] != 0.0f;
  const float* z = zba + static_cast<size_t>(t) * (values + 2 * p.value_heads) +
                   static_cast<size_t>(head) * p.value_dim;
  float* gated = out + static_cast<size_t>(t) * values +
                 static_cast<size_t>(head) * p.value_dim;
  for (int i = threadIdx.x; i < p.value_dim; i += kThreads) {
    // sigmoid(z), or silu(z) = z * sigmoid(z).
    const float gate =
        (p.sigmoid_gate != 0 ? 1.0f : z[i]) / (1.0f + expf(-z[i]));
    gated[i] = kept ? x[i] * factor * norm_weight[i] * gate : 0.0f;
  }
}

}  // namespace

extern "C" bool LiteRtNvidiaGatedDeltaBlockSupports(
    const LiteRtNvidiaGatedDeltaBlockParams* p) {
  if (p == nullptr || !(p->eps >= 0.0f) || !(p->norm_eps >= 0.0f)) {
    return false;
  }
  const LiteRtNvidiaGatedDeltaParams update = {
      p->value_heads, p->key_heads, p->tokens, p->key_dim, p->value_dim};
  if (!LiteRtNvidiaGatedDeltaSupports(&update)) return false;
  // A head per block along the grid's second dimension, and row offsets that
  // fit the kernels' arithmetic.
  const int64_t keys = static_cast<int64_t>(p->key_heads) * p->key_dim;
  const int64_t values = static_cast<int64_t>(p->value_heads) * p->value_dim;
  return 2 * static_cast<int64_t>(p->key_heads) + p->value_heads <= 65535 &&
         2 * keys + values <= kMaxRowElements;
}

extern "C" size_t LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(
    const LiteRtNvidiaGatedDeltaBlockParams* params) {
  if (!LiteRtNvidiaGatedDeltaBlockSupports(params)) return 0;
  return Layout(*params).total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaBlock(
    const LiteRtNvidiaGatedDeltaBlockParams* params, const float* conv_out,
    const float* zba, const float* a_log, const float* dt_bias,
    const float* norm_weight, const float* state, const float* mask, float* out,
    float* new_state, void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaGatedDeltaBlockSupports(params) || conv_out == nullptr ||
      zba == nullptr || a_log == nullptr || dt_bias == nullptr ||
      norm_weight == nullptr || state == nullptr || out == nullptr ||
      new_state == nullptr || workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  const LiteRtNvidiaGatedDeltaBlockParams& p = *params;
  const Workspace w = Layout(p);
  char* base = static_cast<char*>(workspace);
  float* q = reinterpret_cast<float*>(base + w.q);
  float* k = reinterpret_cast<float*>(base + w.k);
  float* v = reinterpret_cast<float*>(base + w.v);
  float* beta = reinterpret_cast<float*>(base + w.beta);
  float* g = reinterpret_cast<float*>(base + w.g);
  float* o = reinterpret_cast<float*>(base + w.o);
  PrologueKernel<<<dim3(p.tokens, 2 * p.key_heads + p.value_heads), kThreads, 0,
                   stream>>>(conv_out, zba, a_log, dt_bias, mask, p, q, k, v,
                             beta, g);
  // The decomposition gives the update a valid length for a masked chunk
  // only: a masked single row goes by its zeroed query and gates.
  const int32_t* valid_len = nullptr;
  if (mask != nullptr && p.tokens > 1) {
    int32_t* valid = reinterpret_cast<int32_t*>(base + w.valid);
    ValidLengthKernel<<<1, kValidThreads, 0, stream>>>(mask, p.tokens, valid);
    valid_len = valid;
  }
  const LiteRtNvidiaGatedDeltaParams update = {
      p.value_heads, p.key_heads, p.tokens, p.key_dim, p.value_dim};
  const cudaError_t status = LiteRtNvidiaLaunchGatedDeltaUpdate(
      &update, q, k, v, beta, g, state, valid_len, o, new_state, stream);
  if (status != cudaSuccess) return status;
  EpilogueKernel<<<dim3(p.tokens, p.value_heads), kThreads, 0, stream>>>(
      o, zba, norm_weight, mask, p, out);
  return cudaPeekAtLastError();
}
