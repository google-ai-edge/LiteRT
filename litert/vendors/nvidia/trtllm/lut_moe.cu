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

#include "litert/vendors/nvidia/trtllm/lut_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "litert/vendors/nvidia/trtllm/lut_linear.cuh"

namespace litert::nvidia::lut {
namespace {

constexpr int kGroupRows = 8;   // routed pairs an expert's weight tile serves
constexpr int kMaxExperts = 1024;
constexpr int kMaxTopK = 32;

// Workspace layout, in order: the routing lists (INT32), the hidden rows
// (FP32 [pairs, hidden_dim]) and the partial outputs (FP32 [pairs,
// model_dim]), each 256-byte aligned.
struct Layout {
  size_t sorted;   // int32 [pairs]: pair ids grouped by expert
  size_t group_expert;  // int32 [groups]
  size_t group_start;   // int32 [groups]: index into sorted
  size_t group_count;   // int32 [groups]
  size_t num_groups;    // int32 [1]
  size_t hidden;        // float [pairs, hidden_dim]
  size_t partial;       // float [pairs, model_dim]
  size_t total;
};

size_t Align(size_t v) { return (v + 255) & ~size_t{255}; }

int MaxGroups(int pairs, int experts) {
  return std::min(pairs, experts) + pairs / kGroupRows + 1;
}

Layout MakeLayout(const LiteRtNvidiaLutMoeShape& s) {
  const size_t pairs = static_cast<size_t>(s.rows) * s.top_k;
  const size_t groups = MaxGroups(static_cast<int>(pairs), s.experts);
  Layout l;
  size_t at = 0;
  l.sorted = at; at = Align(at + pairs * 4);
  l.group_expert = at; at = Align(at + groups * 4);
  l.group_start = at; at = Align(at + groups * 4);
  l.group_count = at; at = Align(at + groups * 4);
  l.num_groups = at; at = Align(at + 4);
  l.hidden = at; at = Align(at + pairs * s.hidden_dim * 4);
  l.partial = at; at = Align(at + pairs * s.model_dim * 4);
  l.total = at;
  return l;
}

// One CTA: the pairs (row r, slot j) = pair r * top_k + j grouped by their
// expert in increasing pair order, then cut into groups of at most
// kGroupRows pairs of one expert. Pairs whose expert is out of range are
// left out (their partial outputs are zeroed by the combine).
__global__ void __launch_bounds__(kMaxExperts)
    RouteKernel(const int32_t* __restrict__ top_indices, int pairs,
                int experts, int max_groups, int32_t* __restrict__ sorted,
                int32_t* __restrict__ group_expert,
                int32_t* __restrict__ group_start,
                int32_t* __restrict__ group_count,
                int32_t* __restrict__ num_groups) {
  __shared__ int counts[kMaxExperts];
  __shared__ int offsets[kMaxExperts + 1];
  __shared__ int group_offsets[kMaxExperts + 1];
  const int e = threadIdx.x;
  int count = 0;
  if (e < experts) {
    for (int p = 0; p < pairs; ++p) count += __ldg(top_indices + p) == e;
    counts[e] = count;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int at = 0;
    int g = 0;
    for (int x = 0; x < experts; ++x) {
      offsets[x] = at;
      group_offsets[x] = g;
      at += counts[x];
      g += (counts[x] + kGroupRows - 1) / kGroupRows;
    }
    offsets[experts] = at;
    group_offsets[experts] = min(g, max_groups);
    *num_groups = min(g, max_groups);
  }
  __syncthreads();
  if (e < experts && count > 0) {
    int at = offsets[e];
    for (int p = 0; p < pairs; ++p) {
      if (__ldg(top_indices + p) == e) sorted[at++] = p;
    }
    for (int i = 0; i * kGroupRows < count; ++i) {
      const int g = group_offsets[e] + i;
      if (g >= max_groups) break;
      group_expert[g] = e;
      group_start[g] = offsets[e] + i * kGroupRows;
      group_count[g] = min(kGroupRows, count - i * kGroupRows);
    }
  }
}

// Clang may retain loops despite the kernel's best-effort unroll hints, and
// reports the failed transformation at the kernel's declaration.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
// A projection of the pairs of one group by its expert's weights. CTA
// (blockIdx.x, blockIdx.y) computes output channels [TileRows * x, +TileRows)
// for group y. Each pair's activation row is `act_base` row
// (kUpRows ? pair / top_k : pair); its result goes to row `pair` of `out`.
// kUp: the up projection (activation fn, hidden rows out); otherwise the down
// projection (times the pair's routing weight, partial rows out).
template <int MaxRows, int Bits, int Threads, int TileRows, bool kUp>
__global__ void __launch_bounds__(Threads)
    ExpertKernel(const void* __restrict__ act_base, int act_type,
                 LiteRtNvidiaLutMoeWeights w, LutParams tables,
                 const int32_t* __restrict__ sorted,
                 const int32_t* __restrict__ group_expert,
                 const int32_t* __restrict__ group_start,
                 const int32_t* __restrict__ group_count,
                 const int32_t* __restrict__ num_groups,
                 const float* __restrict__ top_weights, int top_k,
                 float* __restrict__ out, int input_size, int output_size,
                 int activation_fn) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ float warp_sums[MaxRows * TileRows * kWarps];
  const int g = blockIdx.y;
  if (g >= *num_groups) return;
  const int expert = group_expert[g];
  const int start = group_start[g];
  const int count = min(group_count[g], MaxRows);
  LoadTables<Bits>(tables, true, code_lut, scale_lut);
  __syncthreads();
  const int n0 = blockIdx.x * TileRows;
  if (n0 >= output_size) return;
  const int valid = min(TileRows, output_size - n0);
  // The expert's weights of this projection.
  LiteRtNvidiaLutWeights ew;
  const uint64_t base = static_cast<uint64_t>(expert) * w.expert_stride;
  ew.codes = (kUp ? w.up_codes : w.down_codes) + base;
  ew.scales = (kUp ? w.up_scales : w.down_scales) + base;
  ew.tensor_scale = kUp ? w.up_tensor_scale[expert] : w.down_tensor_scale[expert];
  ew.code_bits = Bits;
  ew.block = w.block;
  const size_t code_row = static_cast<size_t>(input_size) * Bits / 8;
  const int scale_row = input_size / w.block;
  int pair[MaxRows];
  size_t row_offset[MaxRows];
#pragma unroll
  for (int r = 0; r < MaxRows; ++r) {
    pair[r] = r < count ? sorted[start + r] : 0;
    const int act_row = kUp ? pair[r] / top_k : pair[r];
    row_offset[r] = static_cast<size_t>(act_row) * input_size;
  }
  const int chunks = input_size / kChunk;
  float acc[MaxRows][TileRows] = {};
  for (int c = threadIdx.x; c < chunks; c += Threads) {
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      if (i >= valid) break;
      float wv[kChunk];
      DecodeChunk<Bits>(ew, code_row, scale_row, n0 + i, c, code_lut,
                        scale_lut, wv);
#pragma unroll
      for (int r = 0; r < MaxRows; ++r) {
        if (r >= count) break;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kChunk; k += 8) {
          float x[8];
          LoadEight(act_base, act_type, row_offset[r] + c * kChunk + k, x);
#pragma unroll
          for (int j = 0; j < 8; ++j) sum = fmaf(x[j], wv[k + j], sum);
        }
        acc[r][i] += sum;
      }
    }
  }
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
#pragma unroll
  for (int r = 0; r < MaxRows; ++r) {
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      float v = acc[r][i];
#pragma unroll
      for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) warp_sums[(r * TileRows + i) * kWarps + warp] = v;
    }
  }
  __syncthreads();
  for (int t = threadIdx.x; t < MaxRows * TileRows; t += Threads) {
    const int r = t / TileRows;
    const int i = t % TileRows;
    if (r >= count || i >= valid) continue;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kWarps; ++s) sum += warp_sums[t * kWarps + s];
    sum *= ew.tensor_scale;
    if constexpr (kUp) {
      sum = Activate(sum, activation_fn);
    } else {
      sum *= top_weights[pair[r]];
    }
    out[static_cast<size_t>(pair[r]) * output_size + n0 + i] = sum;
  }
}
#pragma clang diagnostic pop

// out[r][n] = sum over j of partial[r * top_k + j][n], j in order, for the
// pairs whose expert is in range.
__global__ void CombineKernel(const float* __restrict__ partial,
                              const int32_t* __restrict__ top_indices,
                              int top_k, int experts, int model_dim,
                              void* __restrict__ output, int output_type) {
  const int r = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= model_dim) return;
  float sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const int p = r * top_k + j;
    const int e = top_indices[p];
    if (e < 0 || e >= experts) continue;
    sum += partial[static_cast<size_t>(p) * model_dim + n];
  }
  StoreOutput(output, output_type, static_cast<size_t>(r) * model_dim + n, sum);
}

template <int MaxRows, int Bits, int TileRows, bool kUp>
cudaError_t LaunchExperts(const void* act, int act_type,
                          const LiteRtNvidiaLutMoeWeights& w,
                          const LutParams& tables, const Layout& l,
                          uint8_t* ws, int groups, const float* top_weights,
                          int top_k, float* out, int input_size,
                          int output_size, int activation_fn,
                          cudaStream_t stream) {
  const dim3 grid((output_size + TileRows - 1) / TileRows, groups);
  const int chunks = input_size / kChunk;
  const auto* sorted = reinterpret_cast<const int32_t*>(ws + l.sorted);
  const auto* ge = reinterpret_cast<const int32_t*>(ws + l.group_expert);
  const auto* gs = reinterpret_cast<const int32_t*>(ws + l.group_start);
  const auto* gc = reinterpret_cast<const int32_t*>(ws + l.group_count);
  const auto* ng = reinterpret_cast<const int32_t*>(ws + l.num_groups);
  if (chunks <= 64) {
    ExpertKernel<MaxRows, Bits, 64, TileRows, kUp><<<grid, 64, 0, stream>>>(
        act, act_type, w, tables, sorted, ge, gs, gc, ng, top_weights, top_k,
        out, input_size, output_size, activation_fn);
  } else {
    ExpertKernel<MaxRows, Bits, 128, TileRows, kUp><<<grid, 128, 0, stream>>>(
        act, act_type, w, tables, sorted, ge, gs, gc, ng, top_weights, top_k,
        out, input_size, output_size, activation_fn);
  }
  return cudaGetLastError();
}

template <int MaxRows, int Bits>
cudaError_t LaunchAll(const LiteRtNvidiaLutMoeShape& s,
                      const LiteRtNvidiaLutMoeWeights& w,
                      const LutParams& tables, const void* activation,
                      int activation_type, const int32_t* top_indices,
                      const float* top_weights, void* output, int output_type,
                      uint8_t* ws, cudaStream_t stream) {
  const Layout l = MakeLayout(s);
  const int pairs = s.rows * s.top_k;
  const int groups = MaxGroups(pairs, s.experts);
  RouteKernel<<<1, kMaxExperts, 0, stream>>>(
      top_indices, pairs, s.experts, groups,
      reinterpret_cast<int32_t*>(ws + l.sorted),
      reinterpret_cast<int32_t*>(ws + l.group_expert),
      reinterpret_cast<int32_t*>(ws + l.group_start),
      reinterpret_cast<int32_t*>(ws + l.group_count),
      reinterpret_cast<int32_t*>(ws + l.num_groups));
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  float* hidden = reinterpret_cast<float*>(ws + l.hidden);
  float* partial = reinterpret_cast<float*>(ws + l.partial);
  constexpr int kTile = MaxRows == 1 ? 8 : 16;
  status = LaunchExperts<MaxRows, Bits, kTile, true>(
      activation, activation_type, w, tables, l, ws, groups, top_weights,
      s.top_k, hidden, s.model_dim, s.hidden_dim, s.activation_fn, stream);
  if (status != cudaSuccess) return status;
  status = LaunchExperts<MaxRows, Bits, kTile, false>(
      hidden, kLiteRtNvidiaLutFloat32, w, tables, l, ws, groups, top_weights,
      s.top_k, partial, s.hidden_dim, s.model_dim, s.activation_fn, stream);
  if (status != cudaSuccess) return status;
  const dim3 grid((s.model_dim + 255) / 256, s.rows);
  CombineKernel<<<grid, 256, 0, stream>>>(partial, top_indices, s.top_k,
                                          s.experts, s.model_dim, output,
                                          output_type);
  return cudaGetLastError();
}

}  // namespace
}  // namespace litert::nvidia::lut

extern "C" bool LiteRtNvidiaLutMoeSupports(const LiteRtNvidiaLutMoeShape* s,
                                          int32_t code_bits, int32_t block) {
  using namespace litert::nvidia::lut;
  return s != nullptr && s->rows >= 1 && s->top_k >= 1 &&
         s->top_k <= kMaxTopK && s->experts >= 1 &&
         s->experts <= kMaxExperts && s->model_dim % 64 == 0 &&
         s->hidden_dim % 64 == 0 && s->model_dim > 0 && s->hidden_dim > 0 &&
         (code_bits == 4 || code_bits == 8) && (block == 16 || block == 32) &&
         (s->activation_fn == kLiteRtNvidiaLutActivationRelu ||
          s->activation_fn == kLiteRtNvidiaLutActivationReluSquare);
}

extern "C" size_t LiteRtNvidiaLutMoeWorkspaceBytes(
    const LiteRtNvidiaLutMoeShape* s) {
  if (s == nullptr) return 0;
  return litert::nvidia::lut::MakeLayout(*s).total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchLutMoe(
    const LiteRtNvidiaLutMoeShape* s, const LiteRtNvidiaLutMoeWeights* w,
    const LiteRtNvidiaLutTables* tables, const void* activation,
    int32_t activation_type, const int32_t* top_indices,
    const float* top_weights, void* output, int32_t output_type,
    void* workspace, cudaStream_t stream) {
  using namespace litert::nvidia::lut;
  if (s == nullptr || w == nullptr || tables == nullptr ||
      workspace == nullptr ||
      !LiteRtNvidiaLutMoeSupports(s, w->code_bits, w->block)) {
    return cudaErrorInvalidValue;
  }
  LutParams params;
  for (int i = 0; i < 256; ++i) {
    params.code[i] = tables->code[i];
    params.scale[i] = tables->scale[i];
  }
  auto* ws = static_cast<uint8_t*>(workspace);
  // One row (decode): each expert serves one pair.
  if (s->rows == 1) {
    return w->code_bits == 4
               ? LaunchAll<1, 4>(*s, *w, params, activation, activation_type,
                                 top_indices, top_weights, output, output_type,
                                 ws, stream)
               : LaunchAll<1, 8>(*s, *w, params, activation, activation_type,
                                 top_indices, top_weights, output, output_type,
                                 ws, stream);
  }
  return w->code_bits == 4
             ? LaunchAll<kGroupRows, 4>(*s, *w, params, activation,
                                        activation_type, top_indices,
                                        top_weights, output, output_type, ws,
                                        stream)
             : LaunchAll<kGroupRows, 8>(*s, *w, params, activation,
                                        activation_type, top_indices,
                                        top_weights, output, output_type, ws,
                                        stream);
}
