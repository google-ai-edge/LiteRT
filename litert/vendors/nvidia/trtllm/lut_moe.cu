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

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/lut_linear.cuh"

namespace litert::nvidia::lut {
namespace {

constexpr int kGroupRows = 8;   // routed pairs an expert's weight tile serves
// From this many rows on, the experts run on the tensor cores
// (ExpertGemmKernel).
constexpr int kGemmMinRows = 8;
constexpr int kMaxExperts = 1024;
constexpr int kMaxTopK = 32;
constexpr int kDecodeTile = 8;  // output channels per decode CTA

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

int MaxGroups(int pairs, int experts, int group_rows = kGroupRows) {
  return std::min(pairs, experts) + pairs / group_rows + 1;
}

Layout MakeLayout(const LiteRtNvidiaLutMoeShape& s) {
  const size_t pairs = static_cast<size_t>(s.rows) * s.top_k;
  const size_t groups =
      s.rows == 1 ? pairs : MaxGroups(static_cast<int>(pairs), s.experts);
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
// group_rows pairs of one expert. Leave pairs owned by other passes out
// of both projections. Their partial rows may already contain results.
__global__ void __launch_bounds__(kMaxExperts)
    RouteKernel(const int32_t* __restrict__ top_indices,
                const int32_t* __restrict__ slot_of, int pairs, int experts,
                int max_groups, int group_rows,
                int32_t* __restrict__ sorted,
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
    if (slot_of == nullptr || slot_of[e] >= 0) {
      for (int p = 0; p < pairs; ++p) count += __ldg(top_indices + p) == e;
    }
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
      g += (counts[x] + group_rows - 1) / group_rows;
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
    for (int i = 0; i * group_rows < count; ++i) {
      const int g = group_offsets[e] + i;
      if (g >= max_groups) break;
      group_expert[g] = e;
      group_start[g] = offsets[e] + i * group_rows;
      group_count[g] = min(group_rows, count - i * group_rows);
    }
  }
}

// One projection, described either by resident pointers (the original
// contiguous API) or by device region words and offsets within each slot.
struct Projection {
  const uint8_t* codes;
  const uint8_t* scales;
  uint64_t stride;
  const float* tensor_scale;
  int block;
  const uint8_t* const* base = nullptr;
  const int32_t* slots = nullptr;
  const int32_t* slot_of = nullptr;
  uint64_t codes_offset = 0;
  uint64_t scales_offset = 0;

  __device__ LiteRtNvidiaLutWeights ForExpert(int expert, int bits) const {
    const uint8_t* c = codes;
    const uint8_t* s = scales;
    int slot = expert;
    if (base != nullptr) {
      if (slot_of != nullptr) slot = slot_of[expert];
      const int first = slots[0];
      if (slot < 0 || first < 0) return {};
      const int region = slot >= first;
      if (region == 1) slot -= first;
      if (slot >= slots[region] || base[region] == nullptr) return {};
      c = base[region] + codes_offset;
      s = base[region] + scales_offset;
    }
    const uint64_t offset = slot * stride;
    return {c + offset, s + offset,
            tensor_scale == nullptr ? 1.0f : tensor_scale[expert], bits, block};
  }
};

// A nonnegative slot outside both regions must not address a disabled
// region or expose old partial rows. Only the down projection writes zeros.
template <bool kUp>
__device__ void ZeroInvalidGroup(const int32_t* sorted, int count, int n0,
                                 int channels, int output_size, float* out) {
  if constexpr (!kUp) {
    for (int i = threadIdx.x; i < count * channels; i += blockDim.x) {
      const size_t pair = sorted[i / channels];
      out[pair * output_size + n0 + i % channels] = 0.0f;
    }
  }
}

// Clang may retain loops despite the kernel's best-effort unroll hints, and
// reports the failed transformation at the kernel's declaration.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
// Each CTA projects one group onto TileRows channels. Normally start indexes
// the sorted pairs. For a direct decode CTA it is the single pair itself.
template <int MaxRows, int Bits, int Threads, int TileRows, bool kUp,
          bool kDirect>
__device__ __forceinline__ void ExpertTile(
    const void* act_base, int act_type, const Projection& w,
    const LutParams& tables, const int32_t* sorted, int expert, int start,
    int count, const float* top_weights, int top_k, float* out, int input_size,
    int output_size, int activation_fn, float activation_limit, float* code_lut,
    float* scale_lut, float* warp_sums) {
  static_assert(!kDirect || MaxRows == 1);
  static_assert(!kDirect || TileRows <= Threads);
  constexpr int kWarps = Threads / kWarpSize;
  LoadTables<Bits>(tables, true, code_lut, scale_lut);
  __syncthreads();
  const int n0 = blockIdx.x * TileRows;
  if (n0 >= output_size) return;
  const int valid = min(TileRows, output_size - n0);
  const auto ew = w.ForExpert(expert, Bits);
  if (ew.codes == nullptr) {
    if constexpr (kDirect) {
      const int i = threadIdx.x;
      if (!kUp && i < valid) {
        out[static_cast<size_t>(start) * output_size + n0 + i] = 0.0f;
      }
    } else {
      ZeroInvalidGroup<kUp>(sorted + start, count, n0, valid, output_size, out);
    }
    return;
  }
  const size_t code_row = static_cast<size_t>(input_size) * Bits / 8;
  const int scale_row = input_size / w.block;
  int pair[MaxRows];
  size_t row_offset[MaxRows];
#pragma unroll
  for (int r = 0; r < MaxRows; ++r) {
    int act_row;
    if constexpr (kDirect) {
      pair[r] = start;
      act_row = kUp ? 0 : start;
    } else {
      pair[r] = r < count ? sorted[start + r] : 0;
      act_row = kUp ? pair[r] / top_k : pair[r];
    }
    row_offset[r] = static_cast<size_t>(act_row) * input_size;
  }
  const int chunks = input_size / kChunk;
  // Reduce each tile row before starting the next, so a thread needs only
  // MaxRows sums instead of MaxRows * TileRows. The chunk and reduction
  // order for each output stays the same. Keep decode's smaller tile unrolled.
  if constexpr (MaxRows > 2 || TileRows > 8) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    for (int i = 0; i < valid; ++i) {
      float acc[MaxRows];
#pragma unroll
      for (int r = 0; r < MaxRows; ++r) acc[r] = 0.0f;
      for (int c = threadIdx.x; c < chunks; c += Threads) {
        float wv[kChunk];
        DecodeChunk<Bits>(ew, code_row, scale_row, n0 + i, c, code_lut,
                          scale_lut, wv);
#pragma unroll
        for (int r = 0; r < MaxRows; ++r) {
          if (r < count) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < kChunk; k += 8) {
              float x[8];
              LoadEight(act_base, act_type, row_offset[r] + c * kChunk + k, x);
#pragma unroll
              for (int j = 0; j < 8; ++j) sum = fmaf(x[j], wv[k + j], sum);
            }
            acc[r] += sum;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < MaxRows; ++r) {
        float v = acc[r];
#pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
          v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) warp_sums[(r * TileRows + i) * kWarps + warp] = v;
      }
    }
  } else {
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
    // A dynamic index into the larger pair array would put it on the stack.
    int p;
    if constexpr (MaxRows > 2) {
      p = sorted[start + r];
    } else {
      p = pair[r];
    }
    if constexpr (kUp) {
      sum = Activate(sum, activation_fn, activation_limit);
    } else {
      sum *= top_weights[p];
    }
    out[static_cast<size_t>(p) * output_size + n0 + i] = sum;
  }
}

// A projection of the pairs of one group by its expert's weights. CTA
// (blockIdx.x, blockIdx.y) computes output channels [TileRows * x, +TileRows)
// for group y. Each pair's activation row is `act_base` row
// (kUp ? pair / top_k : pair); its result goes to row `pair` of `out`.
// kUp: the up projection (activation fn, hidden rows out); otherwise the down
// projection (times the pair's routing weight, partial rows out).
template <int MaxRows, int Bits, int Threads, int TileRows, bool kUp>
__global__ void __launch_bounds__(Threads)
    ExpertKernel(const void* __restrict__ act_base, int act_type,
                 Projection w, LutParams tables,
                 const int32_t* __restrict__ sorted,
                 const int32_t* __restrict__ group_expert,
                 const int32_t* __restrict__ group_start,
                 const int32_t* __restrict__ group_count,
                 const int32_t* __restrict__ num_groups,
                 const float* __restrict__ top_weights, int top_k,
                 float* __restrict__ out, int input_size, int output_size,
                 int activation_fn, float activation_limit) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ float warp_sums[MaxRows * TileRows * kWarps];
  const int g = blockIdx.y + blockIdx.z * gridDim.y;
  if (g >= *num_groups) return;
  const int expert = group_expert[g];
  const int start = group_start[g];
  const int count = min(group_count[g], MaxRows);
  ExpertTile<MaxRows, Bits, Threads, TileRows, kUp, false>(
      act_base, act_type, w, tables, sorted, expert, start, count, top_weights,
      top_k, out, input_size, output_size, activation_fn, activation_limit,
      code_lut, scale_lut, warp_sums);
}

// One token: every pair forms its own group, even for duplicate expert IDs.
// A negative slot belongs to another pass; never overwrite its partial row.
template <int Bits, int Threads, bool kUp>
__global__ void __launch_bounds__(Threads) DirectExpertKernel(
    const void* __restrict__ act_base, int act_type, Projection w,
    LutParams tables, const int32_t* __restrict__ top_indices, int experts,
    const float* __restrict__ top_weights, float* __restrict__ out,
    int input_size, int output_size, int activation_fn, float activation_limit) {
  const int pair = blockIdx.y;
  const int expert = top_indices[pair];
  if (expert < 0 || expert >= experts) return;
  if (w.slot_of != nullptr && w.slot_of[expert] < 0) return;
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ float warp_sums[kDecodeTile * (Threads / kWarpSize)];
  ExpertTile<1, Bits, Threads, kDecodeTile, kUp, true>(
      act_base, act_type, w, tables, nullptr, expert, pair, 1, top_weights,
      /*top_k=*/1, out, input_size, output_size, activation_fn,
      activation_limit, code_lut, scale_lut, warp_sums);
}

// Wider tile-major decode kernel (TileRows = 16 or 32) selected via
// LITERT_NVIDIA_LUT_MOE_DECODE_TILE; keeps tile-8 DirectExpertKernel unchanged.
template <int Bits, int Threads, int TileRows, bool kUp>
__global__ void __launch_bounds__(Threads) DirectExpertKernel(
    const void* __restrict__ act_base, int act_type, Projection w,
    LutParams tables, const int32_t* __restrict__ top_indices, int experts,
    const float* __restrict__ top_weights, float* __restrict__ out,
    int input_size, int output_size, int activation_fn,
    float activation_limit) {
  static_assert(TileRows == 16 || TileRows == 32);
  const int pair = blockIdx.y;
  const int expert = top_indices[pair];
  if (expert < 0 || expert >= experts) return;
  if (w.slot_of != nullptr && w.slot_of[expert] < 0) return;
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ float warp_sums[TileRows * (Threads / kWarpSize)];
  ExpertTile<1, Bits, Threads, TileRows, kUp, true>(
      act_base, act_type, w, tables, nullptr, expert, pair, 1, top_weights,
      /*top_k=*/1, out, input_size, output_size, activation_fn,
      activation_limit, code_lut, scale_lut, warp_sums);
}
#pragma clang diagnostic pop

// The pairs of one group (up to kBm pairs of one expert) times a kBn-channel
// tile of the expert's projection on the tensor cores (GemmTile): CTA (x, y)
// computes output channels [kBn x, kBn x + kBn) of group y. A pair's
// activation row is `act_base` row (kUp ? pair / top_k : pair); its result
// goes to row `pair` of `out`. kUp: the up projection (activation fn, hidden
// rows out); otherwise the down projection (times the pair's routing weight,
// partial rows out). For many rows (a prefill chunk): an expert's weights
// are decoded once for all its pairs, not once per kGroupRows of them.
template <int Bits, bool kSplit, bool kUp>
__global__ void __launch_bounds__(kGemmThreads)
    ExpertGemmKernel(const void* __restrict__ act_base, int act_type,
                     Projection w, LutParams tables,
                     const int32_t* __restrict__ sorted,
                     const int32_t* __restrict__ group_expert,
                     const int32_t* __restrict__ group_start,
                     const int32_t* __restrict__ group_count,
                     const int32_t* __restrict__ num_groups,
                     const float* __restrict__ top_weights, int top_k,
                     float* __restrict__ out, int input_size, int output_size,
                     int activation_fn, float activation_limit) {
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ __align__(16) __nv_bfloat16 a_hi[kBm * kRowStride];
  __shared__ __align__(16) __nv_bfloat16 a_lo[kSplit ? kBm * kRowStride : 8];
  __shared__ __align__(16) __nv_bfloat16 b_s[kBn * kRowStride];
  __shared__ int32_t pairs[kBm];
  const int group = blockIdx.y + blockIdx.z * gridDim.y;
  if (group >= *num_groups) return;
  const int n0 = blockIdx.x * kBn;
  if (n0 >= output_size) return;
  const int expert = group_expert[group];
  const int start = group_start[group];
  const int count = min(group_count[group], kBm);
  LoadTables<Bits>(tables, true, code_lut, scale_lut);
  for (int r = threadIdx.x; r < kBm; r += blockDim.x) {
    pairs[r] = r < count ? sorted[start + r] : -1;
  }
  __syncthreads();
  const auto ew = w.ForExpert(expert, Bits);
  if (ew.codes == nullptr) {
    ZeroInvalidGroup<kUp>(sorted + start, count, n0, min(kBn, output_size - n0),
                          output_size, out);
    return;
  }
  const int stage_pair = pairs[threadIdx.x / 4];
  const int64_t stage_offset =
      stage_pair < 0
          ? -1
          : static_cast<int64_t>(kUp ? stage_pair / top_k : stage_pair) *
                input_size;
  float acc[2][4][4] = {};
  GemmTile<Bits, kSplit>(act_base, act_type, ew, code_lut, scale_lut, a_hi,
                         a_lo, b_s, stage_offset, n0, input_size, output_size,
                         acc);
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int wm = warp / 4;
  const int wn = warp % 4;
  const int g = lane / 4;
  const int t = lane % 4;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wm * 32 + mi * 16 + g + 8 * h;
        if (row >= count) continue;
        const int pair = pairs[row];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int n = n0 + wn * 32 + ni * 8 + 2 * t + j;
          if (n >= output_size) continue;
          float v = acc[mi][ni][2 * h + j] * ew.tensor_scale;
          if constexpr (kUp) {
            v = Activate(v, activation_fn, activation_limit);
          } else {
            v *= top_weights[pair];
          }
          out[static_cast<size_t>(pair) * output_size + n] = v;
        }
      }
    }
  }
}

// out[r][n] = sum over j of partial[r * top_k + j][n], j in order, for the
// pairs whose expert was computed by some pass.
__global__ void CombineKernel(const float* __restrict__ partial,
                              const int32_t* __restrict__ top_indices,
                              const int32_t* __restrict__ slot_tables,
                              int num_tables, int rows, int top_k, int experts,
                              int model_dim, void* __restrict__ output,
                              int output_type) {
  const int r = blockIdx.y + blockIdx.z * gridDim.y;
  if (r >= rows) return;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= model_dim) return;
  float sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const int p = r * top_k + j;
    const int e = top_indices[p];
    if (e < 0 || e >= experts) continue;
    if (slot_tables != nullptr) {
      int t = 0;
      while (t < num_tables &&
             slot_tables[static_cast<size_t>(t) * experts + e] < 0) {
        ++t;
      }
      if (t == num_tables) continue;
    }
    sum += partial[static_cast<size_t>(p) * model_dim + n];
  }
  StoreOutput(output, output_type, static_cast<size_t>(r) * model_dim + n, sum);
}

// Flatten grid.y and grid.z to address long prefills as well. Both grid
// dimensions are limited to 65535; the last slab may contain empty CTAs.
dim3 Grid(int tiles, int rows) {
  const int y = std::min(rows, 65535);
  return dim3(tiles, y, (rows - 1) / y + 1);
}

template <int MaxRows, int Bits, bool kUp, bool kDirect>
cudaError_t LaunchProjection(const LiteRtNvidiaLutMoeShape& s,
                             const Projection& w, const LutParams& tables,
                             const void* act, int act_type, const Layout& l,
                             uint8_t* ws, int groups, const float* top_weights,
                             const int32_t* top_indices, float* out,
                             cudaStream_t stream) {
  const int input_size = kUp ? s.model_dim : s.hidden_dim;
  const int output_size = kUp ? s.hidden_dim : s.model_dim;
  const auto* sorted = reinterpret_cast<const int32_t*>(ws + l.sorted);
  const auto* ge = reinterpret_cast<const int32_t*>(ws + l.group_expert);
  const auto* gs = reinterpret_cast<const int32_t*>(ws + l.group_start);
  const auto* gc = reinterpret_cast<const int32_t*>(ws + l.group_count);
  const auto* ng = reinterpret_cast<const int32_t*>(ws + l.num_groups);
  if constexpr (MaxRows == kBm) {
    const dim3 grid = Grid((output_size - 1) / kBn + 1, groups);
    if (act_type == kLiteRtNvidiaLutFloat32) {
      ExpertGemmKernel<Bits, true, kUp><<<grid, kGemmThreads, 0, stream>>>(
          act, act_type, w, tables, sorted, ge, gs, gc, ng, top_weights,
          s.top_k, out, input_size, output_size, s.activation_fn,
          s.activation_limit);
    } else {
      ExpertGemmKernel<Bits, false, kUp><<<grid, kGemmThreads, 0, stream>>>(
          act, act_type, w, tables, sorted, ge, gs, gc, ng, top_weights,
          s.top_k, out, input_size, output_size, s.activation_fn,
          s.activation_limit);
    }
  } else {
    constexpr int kTile = MaxRows == 1 ? kDecodeTile : 16;
    const dim3 grid = Grid((output_size - 1) / kTile + 1, groups);
    if constexpr (kDirect) {
      if (input_size / kChunk <= 64) {
        DirectExpertKernel<Bits, 64, kUp><<<grid, 64, 0, stream>>>(
            act, act_type, w, tables, top_indices, s.experts, top_weights,
            out, input_size, output_size, s.activation_fn, s.activation_limit);
      } else {
        DirectExpertKernel<Bits, 128, kUp><<<grid, 128, 0, stream>>>(
            act, act_type, w, tables, top_indices, s.experts, top_weights,
            out, input_size, output_size, s.activation_fn, s.activation_limit);
      }
    } else if (input_size / kChunk <= 64) {
      ExpertKernel<MaxRows, Bits, 64, kTile, kUp><<<grid, 64, 0, stream>>>(
          act, act_type, w, tables, sorted, ge, gs, gc, ng, top_weights,
          s.top_k, out, input_size, output_size, s.activation_fn,
          s.activation_limit);
    } else {
      ExpertKernel<MaxRows, Bits, 128, kTile, kUp><<<grid, 128, 0, stream>>>(
          act, act_type, w, tables, sorted, ge, gs, gc, ng, top_weights,
          s.top_k, out, input_size, output_size, s.activation_fn,
          s.activation_limit);
    }
  }
  return cudaGetLastError();
}

// Group size and projection kernels depend only on the original shape,
// not on which experts this pass owns. Thus a split cannot change the
// arithmetic for a pair, even at the GEMV/GEMM boundary.
template <int MaxRows, int Bits, bool kDirect = false>
cudaError_t LaunchPass(const LiteRtNvidiaLutMoeShape& s, const Projection& up,
                       const Projection& down, const LutParams& tables,
                       const void* activation, int activation_type,
                       const int32_t* top_indices, const float* top_weights,
                       uint8_t* ws, cudaStream_t stream) {
  const Layout l = MakeLayout(s);
  const int pairs = s.rows * s.top_k;
  const int groups =
      MaxRows == 1 ? pairs : MaxGroups(pairs, s.experts, MaxRows);
  static_assert(!kDirect || MaxRows == 1);
  if constexpr (!kDirect) {
    RouteKernel<<<1, kMaxExperts, 0, stream>>>(
        top_indices, up.slot_of, pairs, s.experts, groups, MaxRows,
        reinterpret_cast<int32_t*>(ws + l.sorted),
        reinterpret_cast<int32_t*>(ws + l.group_expert),
        reinterpret_cast<int32_t*>(ws + l.group_start),
        reinterpret_cast<int32_t*>(ws + l.group_count),
        reinterpret_cast<int32_t*>(ws + l.num_groups));
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  float* hidden = reinterpret_cast<float*>(ws + l.hidden);
  float* partial = reinterpret_cast<float*>(ws + l.partial);
  const cudaError_t status = LaunchProjection<MaxRows, Bits, true, kDirect>(
      s, up, tables, activation, activation_type, l, ws, groups, top_weights,
      top_indices, hidden, stream);
  if (status != cudaSuccess) return status;
  return LaunchProjection<MaxRows, Bits, false, kDirect>(
      s, down, tables, hidden, kLiteRtNvidiaLutFloat32, l, ws, groups,
      top_weights, top_indices, partial, stream);
}

bool ValidType(int type) {
  return type == kLiteRtNvidiaLutFloat32 || type == kLiteRtNvidiaLutBf16;
}

int32_t ParseDecodeTile(const char* value) {
  if (value == nullptr) return kDecodeTile;
  if (std::strcmp(value, "8") == 0) return 8;
  if (std::strcmp(value, "16") == 0) return 16;
  if (std::strcmp(value, "32") == 0) return 32;
  return kDecodeTile;
}

std::atomic<int32_t> g_decode_tile_override{0};

int32_t DecodeTile() {
  const int32_t override_value =
      g_decode_tile_override.load(std::memory_order_relaxed);
  if (override_value != 0) {
    return override_value == 16 || override_value == 32 ? override_value
                                                        : kDecodeTile;
  }
  static const int32_t tile =
      ParseDecodeTile(std::getenv("LITERT_NVIDIA_LUT_MOE_DECODE_TILE"));
  return tile;
}

template <int Bits, int TileRows, bool kUp>
cudaError_t LaunchWideDirectProjection(
    const LiteRtNvidiaLutMoeShape& s, const Projection& w,
    const LutParams& tables, const void* act, int act_type, int groups,
    const float* top_weights, const int32_t* top_indices, float* out,
    cudaStream_t stream) {
  const int input_size = kUp ? s.model_dim : s.hidden_dim;
  const int output_size = kUp ? s.hidden_dim : s.model_dim;
  const dim3 grid = Grid((output_size - 1) / TileRows + 1, groups);
  if (input_size / kChunk <= 64) {
    DirectExpertKernel<Bits, 64, TileRows, kUp><<<grid, 64, 0, stream>>>(
        act, act_type, w, tables, top_indices, s.experts, top_weights, out,
        input_size, output_size, s.activation_fn, s.activation_limit);
  } else {
    DirectExpertKernel<Bits, 128, TileRows, kUp><<<grid, 128, 0, stream>>>(
        act, act_type, w, tables, top_indices, s.experts, top_weights, out,
        input_size, output_size, s.activation_fn, s.activation_limit);
  }
  return cudaGetLastError();
}

template <int Bits, int TileRows>
cudaError_t LaunchWideDirectPass(
    const LiteRtNvidiaLutMoeShape& s, const Projection& up,
    const Projection& down, const LutParams& tables, const void* activation,
    int activation_type, const int32_t* top_indices, const float* top_weights,
    uint8_t* ws, cudaStream_t stream) {
  const Layout l = MakeLayout(s);
  const int groups = s.top_k;
  float* hidden = reinterpret_cast<float*>(ws + l.hidden);
  float* partial = reinterpret_cast<float*>(ws + l.partial);
  const cudaError_t status = LaunchWideDirectProjection<Bits, TileRows, true>(
      s, up, tables, activation, activation_type, groups, top_weights,
      top_indices, hidden, stream);
  if (status != cudaSuccess) return status;
  return LaunchWideDirectProjection<Bits, TileRows, false>(
      s, down, tables, hidden, kLiteRtNvidiaLutFloat32, groups, top_weights,
      top_indices, partial, stream);
}

cudaError_t DispatchPass(const LiteRtNvidiaLutMoeShape& s, int bits,
                         const Projection& up, const Projection& down,
                         const LiteRtNvidiaLutTables* tables,
                         const void* activation, int activation_type,
                         const int32_t* top_indices, const float* top_weights,
                         void* workspace, cudaStream_t stream) {
  if (tables == nullptr || activation == nullptr ||
      !ValidType(activation_type) || top_indices == nullptr ||
      top_weights == nullptr || workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  LutParams params;
  for (int i = 0; i < 256; ++i) {
    params.code[i] = tables->code[i];
    params.scale[i] = tables->scale[i];
  }
  auto* ws = static_cast<uint8_t*>(workspace);
  using Launcher = decltype(&LaunchPass<1, 4>);
  constexpr Launcher kDecode[] = {LaunchPass<1, 4>, LaunchPass<1, 8>};
  constexpr Launcher kGemv[] = {LaunchPass<kGroupRows, 4>,
                                LaunchPass<kGroupRows, 8>};
  constexpr Launcher kGemm[] = {LaunchPass<kBm, 4>, LaunchPass<kBm, 8>};
  constexpr Launcher kDirect[] = {LaunchPass<1, 4, true>,
                                  LaunchPass<1, 8, true>};
  constexpr Launcher kDirect16[] = {LaunchWideDirectPass<4, 16>,
                                    LaunchWideDirectPass<8, 16>};
  constexpr Launcher kDirect32[] = {LaunchWideDirectPass<4, 32>,
                                    LaunchWideDirectPass<8, 32>};
  const Launcher* kernels = s.rows >= kGemmMinRows ? kGemm : kGemv;
  // Only slot-indexed decode bypasses the routing lists. The contiguous
  // resident launch and all multi-row launches still group by expert.
  if (s.rows == 1) {
    if (up.base == nullptr) {
      kernels = kDecode;
    } else {
      const int32_t tile = DecodeTile();
      kernels = tile == 16 ? kDirect16 : (tile == 32 ? kDirect32 : kDirect);
    }
  }
  return kernels[bits == 8](s, up, down, params, activation, activation_type,
                            top_indices, top_weights, ws, stream);
}

// Match the variants selected in LaunchProjection. A first launch can force
// the context idle under lazy loading, including launches queued *after* a
// wait in the same stream, preventing another stream from releasing it.
template <int Bits, bool kUp, class Load>
void PreloadProjection(Load load) {
  load(ExpertKernel<1, Bits, 64, kDecodeTile, kUp>);
  load(ExpertKernel<1, Bits, 128, kDecodeTile, kUp>);
  load(ExpertKernel<kGroupRows, Bits, 64, 16, kUp>);
  load(ExpertKernel<kGroupRows, Bits, 128, 16, kUp>);
  load(ExpertGemmKernel<Bits, false, kUp>);
  load(ExpertGemmKernel<Bits, true, kUp>);
  load(DirectExpertKernel<Bits, 64, kUp>);
  load(DirectExpertKernel<Bits, 128, kUp>);
}

template <int Bits, bool kUp, class Load>
void PreloadWideDirect(Load load) {
  load(DirectExpertKernel<Bits, 64, 16, kUp>);
  load(DirectExpertKernel<Bits, 128, 16, kUp>);
  load(DirectExpertKernel<Bits, 64, 32, kUp>);
  load(DirectExpertKernel<Bits, 128, 32, kUp>);
}

template <int Bits, bool kUp>
cudaError_t LaunchDirectSingleProjection(
    const LiteRtNvidiaLutMoeShape& s, const Projection& w,
    const LutParams& tables, const void* act, int act_type,
    const float* top_weights, const int32_t* top_indices, float* out,
    cudaStream_t stream) {
  const int32_t tile = DecodeTile();
  if (tile == 16) {
    return LaunchWideDirectProjection<Bits, 16, kUp>(
        s, w, tables, act, act_type, s.top_k, top_weights, top_indices, out,
        stream);
  }
  if (tile == 32) {
    return LaunchWideDirectProjection<Bits, 32, kUp>(
        s, w, tables, act, act_type, s.top_k, top_weights, top_indices, out,
        stream);
  }
  const int input_size = kUp ? s.model_dim : s.hidden_dim;
  const int output_size = kUp ? s.hidden_dim : s.model_dim;
  const dim3 grid = Grid((output_size - 1) / kDecodeTile + 1, s.top_k);
  if (input_size / kChunk <= 64) {
    DirectExpertKernel<Bits, 64, kUp><<<grid, 64, 0, stream>>>(
        act, act_type, w, tables, top_indices, s.experts, top_weights, out,
        input_size, output_size, s.activation_fn, s.activation_limit);
  } else {
    DirectExpertKernel<Bits, 128, kUp><<<grid, 128, 0, stream>>>(
        act, act_type, w, tables, top_indices, s.experts, top_weights, out,
        input_size, output_size, s.activation_fn, s.activation_limit);
  }
  return cudaGetLastError();
}

bool SupportedShape(const LiteRtNvidiaLutMoeShape* s) {
  // Keep the signed pair counters and the two FP32 workspaces representable
  // even for the largest positive int32 dimensions.
  return s != nullptr && s->rows >= 1 && s->top_k >= 1 &&
         s->rows <= (INT32_MAX / 2) / s->top_k &&
         s->top_k <= kMaxTopK && s->experts >= 1 &&
         s->experts <= kMaxExperts && s->model_dim % 64 == 0 &&
         s->hidden_dim % 64 == 0 && s->model_dim > 0 && s->hidden_dim > 0 &&
         (s->activation_fn == kLiteRtNvidiaLutActivationRelu ||
          s->activation_fn == kLiteRtNvidiaLutActivationReluSquare);
}

}  // namespace
}  // namespace litert::nvidia::lut

extern "C" cudaError_t LiteRtNvidiaLutMoePreload() {
  using litert::nvidia::lut::PreloadProjection;
  using litert::nvidia::lut::PreloadWideDirect;
  cudaFuncAttributes attrs{};
  cudaError_t status = cudaSuccess;
  const auto load = [&](auto kernel) {
    if (status == cudaSuccess) status = cudaFuncGetAttributes(&attrs, kernel);
  };
  load(litert::nvidia::lut::RouteKernel);
  PreloadProjection<4, true>(load);
  PreloadProjection<4, false>(load);
  PreloadProjection<8, true>(load);
  PreloadProjection<8, false>(load);
  PreloadWideDirect<4, true>(load);
  PreloadWideDirect<4, false>(load);
  PreloadWideDirect<8, true>(load);
  PreloadWideDirect<8, false>(load);
  load(litert::nvidia::lut::CombineKernel);
  return status;
}

extern "C" bool LiteRtNvidiaLutMoeSupports(const LiteRtNvidiaLutMoeShape* s,
                                          int32_t code_bits, int32_t block) {
  using namespace litert::nvidia::lut;
  return SupportedShape(s) && (code_bits == 4 || code_bits == 8) &&
         (block == 16 || block == 32);
}

extern "C" size_t LiteRtNvidiaLutMoeWorkspaceBytes(
    const LiteRtNvidiaLutMoeShape* s) {
  if (!litert::nvidia::lut::SupportedShape(s)) return 0;
  return litert::nvidia::lut::MakeLayout(*s).total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchLutMoePass(
    const LiteRtNvidiaLutMoeShape* s, const LiteRtNvidiaLutMoeSlotArena* a,
    const LiteRtNvidiaLutTables* tables, const void* activation,
    int32_t activation_type, const int32_t* top_indices,
    const float* top_weights, const int32_t* slot_of, void* workspace,
    cudaStream_t stream) {
  using litert::nvidia::lut::DispatchPass;
  using litert::nvidia::lut::Projection;
  if (a == nullptr || a->base == nullptr || a->slots == nullptr ||
      a->slot_stride % 16 != 0 ||
      !LiteRtNvidiaLutMoeSupports(s, a->code_bits, a->block)) {
    return cudaErrorInvalidValue;
  }
  const uint64_t elements = static_cast<uint64_t>(s->model_dim) * s->hidden_dim;
  const uint64_t codes = elements / (8 / a->code_bits);
  const uint64_t scales = elements / a->block;
  const auto fits = [&](uint64_t offset, uint64_t size) {
    return offset % 16 == 0 && offset <= a->slot_stride &&
           size <= a->slot_stride - offset;
  };
  if (!fits(a->up_codes, codes) || !fits(a->down_codes, codes) ||
      !fits(a->up_scales, scales) || !fits(a->down_scales, scales)) {
    return cudaErrorInvalidValue;
  }
  const Projection up{nullptr, nullptr, a->slot_stride, a->up_tensor_scale,
                      a->block, a->base, a->slots, slot_of, a->up_codes,
                      a->up_scales};
  const Projection down{nullptr, nullptr, a->slot_stride, a->down_tensor_scale,
                        a->block, a->base, a->slots, slot_of, a->down_codes,
                        a->down_scales};
  return DispatchPass(*s, a->code_bits, up, down, tables, activation,
                      activation_type, top_indices, top_weights, workspace,
                      stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchLutMoeCombine(
    const LiteRtNvidiaLutMoeShape* s, const int32_t* top_indices,
    const int32_t* slot_tables, int32_t num_tables, const void* workspace,
    void* output, int32_t output_type, cudaStream_t stream) {
  using litert::nvidia::lut::CombineKernel;
  using litert::nvidia::lut::Grid;
  using litert::nvidia::lut::MakeLayout;
  using litert::nvidia::lut::SupportedShape;
  using litert::nvidia::lut::ValidType;
  if (!SupportedShape(s) || top_indices == nullptr || workspace == nullptr ||
      output == nullptr || num_tables < 0 || !ValidType(output_type)) {
    return cudaErrorInvalidValue;
  }
  const auto* ws = static_cast<const uint8_t*>(workspace);
  const auto* partial =
      reinterpret_cast<const float*>(ws + MakeLayout(*s).partial);
  const dim3 grid = Grid((s->model_dim - 1) / 256 + 1, s->rows);
  CombineKernel<<<grid, 256, 0, stream>>>(
      partial, top_indices, slot_tables, num_tables, s->rows, s->top_k,
      s->experts, s->model_dim, output, output_type);
  return cudaGetLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchLutMoe(
    const LiteRtNvidiaLutMoeShape* s, const LiteRtNvidiaLutMoeWeights* w,
    const LiteRtNvidiaLutTables* tables, const void* activation,
    int32_t activation_type, const int32_t* top_indices,
    const float* top_weights, void* output, int32_t output_type,
    void* workspace, cudaStream_t stream) {
  using namespace litert::nvidia::lut;
  if (w == nullptr || w->up_codes == nullptr || w->up_scales == nullptr ||
      w->down_codes == nullptr || w->down_scales == nullptr ||
      output == nullptr || !ValidType(output_type) ||
      !LiteRtNvidiaLutMoeSupports(s, w->code_bits, w->block)) {
    return cudaErrorInvalidValue;
  }
  const Projection up{w->up_codes, w->up_scales, w->expert_stride,
                      w->up_tensor_scale, w->block};
  const Projection down{w->down_codes, w->down_scales, w->expert_stride,
                        w->down_tensor_scale, w->block};
  const cudaError_t status = DispatchPass(
      *s, w->code_bits, up, down, tables, activation, activation_type,
      top_indices, top_weights, workspace, stream);
  if (status != cudaSuccess) return status;
  return LiteRtNvidiaLaunchLutMoeCombine(s, top_indices, nullptr, 0, workspace,
                                        output, output_type, stream);
}

extern "C" int32_t LiteRtNvidiaParseLutMoeDecodeTileForTest(const char* value) {
  return litert::nvidia::lut::ParseDecodeTile(value);
}

extern "C" void LiteRtNvidiaSetLutMoeDecodeTileForTest(int32_t tile) {
  litert::nvidia::lut::g_decode_tile_override.store(tile,
                                                    std::memory_order_relaxed);
}

extern "C" int32_t LiteRtNvidiaGetLutMoeDecodeTileForTest() {
  return litert::nvidia::lut::DecodeTile();
}

extern "C" cudaError_t LiteRtNvidiaLaunchLutMoeDirectProjectionForTest(
    const LiteRtNvidiaLutMoeShape* s, const LiteRtNvidiaLutMoeSlotArena* a,
    const LiteRtNvidiaLutTables* tables, const void* activation,
    int32_t activation_type, const int32_t* top_indices,
    const float* top_weights, const int32_t* slot_of, float* out, bool is_up,
    cudaStream_t stream) {
  using litert::nvidia::lut::kMaxExperts;
  using litert::nvidia::lut::kMaxTopK;
  using litert::nvidia::lut::LaunchDirectSingleProjection;
  using litert::nvidia::lut::LutParams;
  using litert::nvidia::lut::Projection;
  using litert::nvidia::lut::ValidType;
  if (s == nullptr || a == nullptr || tables == nullptr ||
      activation == nullptr || top_indices == nullptr ||
      top_weights == nullptr || out == nullptr || s->rows != 1 ||
      s->top_k < 1 || s->top_k > kMaxTopK || s->experts < 1 ||
      s->experts > kMaxExperts || !ValidType(activation_type) ||
      (s->activation_fn != kLiteRtNvidiaLutActivationRelu &&
       s->activation_fn != kLiteRtNvidiaLutActivationReluSquare) ||
      a->base == nullptr || a->slots == nullptr || a->slot_stride % 16 != 0 ||
      (a->code_bits != 4 && a->code_bits != 8) ||
      (a->block != 16 && a->block != 32)) {
    return cudaErrorInvalidValue;
  }
  const int input_size = is_up ? s->model_dim : s->hidden_dim;
  const int output_size = is_up ? s->hidden_dim : s->model_dim;
  if (input_size <= 0 || input_size % 64 != 0 || output_size <= 0) {
    return cudaErrorInvalidValue;
  }
  const uint64_t elements = static_cast<uint64_t>(input_size) * output_size;
  const uint64_t codes = elements / (8 / a->code_bits);
  const uint64_t scales = elements / a->block;
  const auto fits = [&](uint64_t offset, uint64_t size) {
    return offset % 16 == 0 && offset <= a->slot_stride &&
           size <= a->slot_stride - offset;
  };
  const uint64_t codes_offset = is_up ? a->up_codes : a->down_codes;
  const uint64_t scales_offset = is_up ? a->up_scales : a->down_scales;
  if (!fits(codes_offset, codes) || !fits(scales_offset, scales)) {
    return cudaErrorInvalidValue;
  }
  LutParams params;
  for (int i = 0; i < 256; ++i) {
    params.code[i] = tables->code[i];
    params.scale[i] = tables->scale[i];
  }
  const Projection w{
      nullptr,
      nullptr,
      a->slot_stride,
      is_up ? a->up_tensor_scale : a->down_tensor_scale,
      a->block,
      a->base,
      a->slots,
      slot_of,
      codes_offset,
      scales_offset};
  if (is_up) {
    return a->code_bits == 8
               ? LaunchDirectSingleProjection<8, true>(
                     *s, w, params, activation, activation_type, top_weights,
                     top_indices, out, stream)
               : LaunchDirectSingleProjection<4, true>(
                     *s, w, params, activation, activation_type, top_weights,
                     top_indices, out, stream);
  }
  return a->code_bits == 8
             ? LaunchDirectSingleProjection<8, false>(
                   *s, w, params, activation, activation_type, top_weights,
                   top_indices, out, stream)
             : LaunchDirectSingleProjection<4, false>(
                   *s, w, params, activation, activation_type, top_weights,
                   top_indices, out, stream);
}
