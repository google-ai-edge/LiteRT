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

#include "litert/vendors/nvidia/trtllm/mamba2_block.h"

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"

namespace {
using Shape = LiteRtNvidiaMamba2BlockShape;
using Args = LiteRtNvidiaMamba2BlockArgs;
using Weights = LiteRtNvidiaMamba2BlockWeights;
constexpr int kThreads = 256;

struct Layout {
  int inner;
  int channels;
  int width;
  float* activated;
  float* dt;
  float* decay;
  float* gated;
};

__device__ float Projected(const Args& a, int i) {
  return a.projected_type == 0
             ? static_cast<const float*>(a.projected)[i]
             : __bfloat162float(static_cast<const __nv_bfloat16*>(a.projected)[i]);
}

__device__ float Window(const Args& a, Layout l, int history, int t, int c) {
  if (t < history) return a.conv_state_in[t * l.channels + c];
  return Projected(a, (t - history) * l.width + l.inner + c);
}

__device__ float Silu(float v) { return v / (1.0f + expf(-v)); }

// Each CTA reads the original history. Updating it in this kernel would race
// the blocks for the other rows of the chunk.
__global__ void Prepare(Shape s, Args a, Weights w, Layout l) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * kThreads + threadIdx.x;
  const bool keep = !a.valid || a.valid[t] != 0;
  if (c < l.channels) {
    float sum = 0;
    for (int j = 0; j < s.conv_kernel; ++j) {
      sum = fmaf(Window(a, l, s.conv_kernel - 1, t + j, c),
                 w.conv_weight[j * l.channels + c], sum);
    }
    l.activated[t * l.channels + c] = keep ? Silu(sum + w.conv_bias[c]) : 0;
  } else if (c < l.channels + s.heads) {
    const int h = c - l.channels;
    const float z = Projected(a, t * l.width + l.inner + c) + w.dt_bias[h];
    float dt = z > s.softplus_threshold ? z : log1pf(expf(z));
    if (s.flags & kLiteRtNvidiaMamba2ClampMin) dt = fmaxf(dt, s.dt_min);
    if (s.flags & kLiteRtNvidiaMamba2ClampMax) dt = fminf(dt, s.dt_max);
    l.dt[t * s.heads + h] = keep ? dt : 0;
    l.decay[t * s.heads + h] = keep ? expf(dt * w.a[h]) : 1;
  }
}

// One CTA per head. A group of Lanes adjacent lanes owns one channel's
// N = Lanes*16 state values. Only that group accesses them, so they can stay
// in registers for the whole scan even when the final store is in place.
template <int Lanes>
__global__ void __launch_bounds__(128 * Lanes)
    Scan(Shape s, Args a, Weights w, Layout l) {
  constexpr int kN = Lanes * 16;
  const int h = blockIdx.x;
  const int lane = threadIdx.x % Lanes;
  const int p = threadIdx.x / Lanes;
  const int i = h * s.head_dim + p;
  const int state_base = i * kN + lane;
  const int group = h / (s.heads / s.groups);
  const int b_base = l.inner + group * kN;
  const int c_base = b_base + s.groups * kN;
  const float skip = w.d[h];
  __shared__ float b[kN], c[kN], x[128];
  float state[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    state[j] = a.ssm_state_in[state_base + j * Lanes];
  }
  for (int t = 0; t < s.rows; ++t) {
    const float* row = l.activated + t * l.channels;
    const float dt = l.dt[t * s.heads + h];
    const float decay = l.decay[t * s.heads + h];
    __syncthreads();
    for (int n = threadIdx.x; n < kN; n += blockDim.x) {
      b[n] = dt * row[b_base + n];
      c[n] = row[c_base + n];
    }
    if (threadIdx.x < s.head_dim) {
      x[threadIdx.x] = row[h * s.head_dim + threadIdx.x];
    }
    __syncthreads();
    const float value = x[p];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int n = lane + j * Lanes;
      state[j] = fmaf(state[j], decay, b[n] * value);
      sum = fmaf(state[j], c[n], sum);
    }
    const unsigned mask = __activemask();  // The last warp may be partial.
#pragma unroll
    for (int offset = Lanes / 2; offset > 0; offset /= 2) {
      sum += __shfl_down_sync(mask, sum, offset, Lanes);
    }
    if (lane == 0) {
      const float y = fmaf(skip, value, sum);
      l.gated[t * l.inner + i] = y * Silu(Projected(a, t * l.width + i));
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    a.ssm_state_out[state_base + j * Lanes] = state[j];
  }
}

// Only called by full blocks of kThreads. Both reductions use a fixed tree.
__device__ float BlockSum(float v) {
  __shared__ float partial[kThreads / 32];
  const int lane = threadIdx.x % 32;
  for (int j = 16; j > 0; j /= 2) v += __shfl_down_sync(0xffffffff, v, j);
  if (lane == 0) partial[threadIdx.x / 32] = v;
  __syncthreads();
  v = lane < kThreads / 32 ? partial[lane] : 0;
  for (int j = kThreads / 64; j > 0; j /= 2) {
    v += __shfl_down_sync(0xffffffff, v, j);
  }
  return __shfl_sync(0xffffffff, v, 0);
}

__global__ void Normalize(Shape s, Args a, Weights w, Layout l) {
  const int size = l.inner / s.norm_groups;
  const int start = blockIdx.x * size;
  const int weight = (blockIdx.x % s.norm_groups) * size;
  float sq = 0;
  for (int j = threadIdx.x; j < size; j += kThreads) {
    const float v = l.gated[start + j];
    sq = fmaf(v, v, sq);
  }
  const float factor = rsqrtf(BlockSum(sq) / size + s.eps);
  for (int j = threadIdx.x; j < size; j += kThreads) {
    const float v = w.norm_weight[weight + j] * (l.gated[start + j] * factor);
    if (a.output_type == 0) {
      static_cast<float*>(a.output)[start + j] = v;
    } else {
      static_cast<__nv_bfloat16*>(a.output)[start + j] = __float2bfloat16_rn(v);
    }
  }
}

// The mask sum selects a contiguous slice, not the last K-1 unmasked rows.
// One thread owns a channel: read the entire slice before replacing history.
__global__ void UpdateHistory(Shape s, Args a, Layout l) {
  int count = s.rows;
  if (a.valid) {
    float sum = 0;
    for (int t = threadIdx.x; t < s.rows; t += kThreads) {
      sum += a.valid[t] != 0;
    }
    count = static_cast<int>(BlockSum(sum));
  }
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= l.channels) return;
  const int history = s.conv_kernel - 1;
  float next[7];
  for (int j = 0; j < history; ++j) {
    next[j] = Window(a, l, history, count + j, c);
  }
  for (int j = 0; j < history; ++j) {
    a.conv_state_out[j * l.channels + c] = next[j];
  }
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchMamba2Block(
    const Shape* s, const Weights* w, const Args* a, cudaStream_t stream) {
  if (!LiteRtNvidiaMamba2BlockWorkspaceBytes(s) || !w || !a || !w->conv_weight ||
      !w->conv_bias || !w->dt_bias || !w->a || !w->d || !w->norm_weight ||
      !a->projected || !a->conv_state_in || !a->conv_state_out ||
      !a->ssm_state_in || !a->ssm_state_out || !a->output ||
      !LiteRtNvidiaMamba2BlockWorkspaceAligned(a->workspace) ||
      (a->valid != nullptr) != ((s->flags & kLiteRtNvidiaMamba2HasValid) != 0) ||
      (a->projected_type != 0 && a->projected_type != 1) ||
      (a->output_type != 0 && a->output_type != 1)) {
    return cudaErrorInvalidValue;
  }
  Layout l;
  l.inner = s->heads * s->head_dim;
  l.channels = l.inner + 2 * s->groups * s->state_size;
  l.width = l.inner + l.channels + s->heads;
  l.activated = static_cast<float*>(a->workspace);
  l.dt = l.activated + s->rows * l.channels;
  l.decay = l.dt + s->rows * s->heads;
  l.gated = l.decay + s->rows * s->heads;
  const dim3 grid((l.channels + s->heads + kThreads - 1) / kThreads, s->rows);
  Prepare<<<grid, kThreads, 0, stream>>>(*s, *a, *w, l);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  const int threads = s->head_dim * (s->state_size / 16);
  switch (s->state_size) {
    case 16:
      Scan<1><<<s->heads, threads, 0, stream>>>(*s, *a, *w, l);
      break;
    case 32:
      Scan<2><<<s->heads, threads, 0, stream>>>(*s, *a, *w, l);
      break;
    case 64:
      Scan<4><<<s->heads, threads, 0, stream>>>(*s, *a, *w, l);
      break;
    case 128:
      Scan<8><<<s->heads, threads, 0, stream>>>(*s, *a, *w, l);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  Normalize<<<s->rows * s->norm_groups, kThreads, 0, stream>>>(*s, *a, *w, l);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  UpdateHistory<<<(l.channels + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      *s, *a, l);
  return cudaGetLastError();
}
