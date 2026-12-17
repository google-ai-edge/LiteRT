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

#include "litert/vendors/nvidia/trtllm/qsa_indexer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "litert/vendors/nvidia/trtllm/qsa_common.cuh"
#include "litert/vendors/nvidia/trtllm/qsa_select_plan.h"

namespace {

using litert::nvidia::qsa::BlockReduceMax;
using litert::nvidia::qsa::BlockReduceSum;
using litert::nvidia::qsa::CommitAsync;
using litert::nvidia::qsa::CopyAsync16;
using litert::nvidia::qsa::CopyAsync4;
using litert::nvidia::qsa::kBlock;
using litert::nvidia::qsa::kKeysPerThread;
using litert::nvidia::qsa::kSelectThreads;
using litert::nvidia::qsa::kStageKeys;
using litert::nvidia::qsa::kStreamBuf;
using litert::nvidia::qsa::kStreamGroups;
using litert::nvidia::qsa::kStreamMaxBlocks;
using litert::nvidia::qsa::kStreamMaxTopk;
using litert::nvidia::qsa::kStreamThreads;
using litert::nvidia::qsa::LoadAsFloat;
using litert::nvidia::qsa::LoadEightAsFloat;
using litert::nvidia::qsa::SelectListKeys;
using litert::nvidia::qsa::SelectRun;
using litert::nvidia::qsa::SelectsByStream;
using litert::nvidia::qsa::SelectThreads;
using litert::nvidia::qsa::StoreFromFloat;
using litert::nvidia::qsa::ToFloat;
using litert::nvidia::qsa::WaitAsync;
using litert::nvidia::qsa::WaitAsyncButOne;
using litert::nvidia::qsa::WarpSum;

constexpr int kMaxIndexDim = 256;
constexpr int kMaxIndexHeads = 32;
constexpr int kMaxTopk = 4096;
// Scores of at most this many bytes are kept at once; longer prefill chunks
// score and select their rows in chunks.
constexpr size_t kScoreBytes = size_t{32} << 20;
// The score of a block a row cannot see, and the bound below which a score
// marks such a block (the GPU delegate's sentinels).
constexpr float kHiddenScore = -1.0e4f;
constexpr float kHiddenBelow = -9999.0f;

// The diagonal entry of a mask row: whether the step's row t holds a real
// token (right padding hides its own key).
__device__ __forceinline__ bool DiagonalVisible(const void* mask, int32_t type,
                                                int64_t index) {
  if (type == kLiteRtNvidiaQsaMaskBool) {
    return static_cast<const uint8_t*>(mask)[index] != 0;
  }
  return static_cast<const float*>(mask)[index] > -1.0f;
}

// Whether all four keys of block `block` are visible to a row whose mask row
// starts at `row`.
__device__ __forceinline__ bool BlockComplete(const void* mask, int32_t type,
                                              int64_t row, int32_t block) {
  const int64_t at = row + int64_t{4} * block;
  if (type == kLiteRtNvidiaQsaMaskBool) {
    const uint8_t* m = static_cast<const uint8_t*>(mask) + at;
    return m[0] != 0 && m[1] != 0 && m[2] != 0 && m[3] != 0;
  }
  const float* m = static_cast<const float*>(mask) + at;
  return m[0] == 0.0f && m[1] == 0.0f && m[2] == 0.0f && m[3] == 0.0f;
}

// The diagonal entry of a mask row: whether the step's row t holds a real
// token (right padding hides its own key). Uses precomputed [rows, 4] interval
// bounds when available for the row, falling back to `mask` otherwise.
__device__ __forceinline__ bool DiagonalVisibleRow(
    const void* mask, int32_t type, int32_t mask_len,
    const int32_t* mask_rows, int32_t row, int64_t column) {
  if (mask_rows != nullptr) {
    const int32_t* mr = mask_rows + int64_t{row} * 4;
    if (mr[2] != 0) {
      return column >= mr[0] && column < mr[1];
    }
  }
  return DiagonalVisible(mask, type, int64_t{row} * mask_len + column);
}

// Whether all four keys of block `block` are visible to row `row`. Uses
// precomputed [rows, 4] interval bounds when available for the row, falling
// back to `mask` otherwise.
__device__ __forceinline__ bool BlockCompleteRow(
    const void* mask, int32_t type, int32_t mask_len,
    const int32_t* mask_rows, int32_t row, int32_t block) {
  if (mask_rows != nullptr) {
    const int32_t* mr = mask_rows + int64_t{row} * 4;
    if (mr[2] != 0) {
      const int32_t base = 4 * block;
      return base >= mr[0] && base + 4 <= mr[1];
    }
  }
  return BlockComplete(mask, type, int64_t{row} * mask_len, block);
}

// Summarizes each row of `mask` [rows, mask_len] into [rows, 4] int32 entries
// {lo, hi, is_interval, 0} once per chunk so downstream QSA kernels skip
// repeated full-mask reads on interval rows.
__global__ void __launch_bounds__(kBlock) QsaMaskRowsKernel(
    int32_t rows, int32_t mask_len, int32_t mask_type,
    const void* __restrict__ mask, int32_t* __restrict__ mask_rows) {
  constexpr int kWarps = kBlock / 32;
  __shared__ int32_t s_count[kWarps];
  __shared__ int32_t s_lo[kWarps];
  __shared__ int32_t s_hi[kWarps];
  __shared__ int32_t s_ambig[kWarps];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;

  int32_t count = 0;
  int32_t lo = mask_len;
  int32_t hi = 0;
  int32_t ambig = 0;

  if (mask_type == kLiteRtNvidiaQsaMaskBool) {
    const uint8_t* m =
        static_cast<const uint8_t*>(mask) + int64_t{row} * mask_len;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(m) & 15u) == 0u;
    const int32_t vec_end = aligned16 ? (mask_len & ~15) : 0;
    for (int32_t c = tid * 16; c < vec_end; c += kBlock * 16) {
      const uint4 raw = *reinterpret_cast<const uint4*>(m + c);
      if ((raw.x | raw.y | raw.z | raw.w) == 0u) continue;
      const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const uint32_t w = words[wi];
        const int32_t col = c + wi * 4;
        if (w == 0u) continue;
        if (w == 0x01010101u) {
          count += 4;
          lo = min(lo, col);
          hi = max(hi, col + 4);
        } else {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            if (((w >> (8 * b)) & 0xFFu) != 0u) {
              ++count;
              lo = min(lo, col + b);
              hi = max(hi, col + b + 1);
            }
          }
        }
      }
    }
    for (int32_t c = vec_end + tid; c < mask_len; c += kBlock) {
      if (m[c] != 0) {
        ++count;
        lo = min(lo, c);
        hi = max(hi, c + 1);
      }
    }
  } else {
    const float* m = static_cast<const float*>(mask) + int64_t{row} * mask_len;
    for (int32_t c = tid; c < mask_len; c += kBlock) {
      const float v = m[c];
      const bool vis = v == 0.0f;
      if (vis) {
        ++count;
        lo = min(lo, c);
        hi = max(hi, c + 1);
      }
      if ((v > -1.0f) != vis) ambig = 1;
    }
  }

  count = __reduce_add_sync(0xffffffffu, count);
  lo = __reduce_min_sync(0xffffffffu, lo);
  hi = __reduce_max_sync(0xffffffffu, hi);
  ambig = __reduce_or_sync(0xffffffffu, ambig);
  if (lane == 0) {
    s_count[warp] = count;
    s_lo[warp] = lo;
    s_hi[warp] = hi;
    s_ambig[warp] = ambig;
  }
  __syncthreads();
  if (warp == 0) {
    const bool has_w = lane < kWarps;
    const int32_t total =
        __reduce_add_sync(0xffffffffu, has_w ? s_count[lane] : 0);
    const int32_t min_lo =
        __reduce_min_sync(0xffffffffu, has_w ? s_lo[lane] : mask_len);
    const int32_t max_hi =
        __reduce_max_sync(0xffffffffu, has_w ? s_hi[lane] : 0);
    const int32_t any_ambig =
        __reduce_or_sync(0xffffffffu, has_w ? s_ambig[lane] : 0);
    if (lane == 0) {
      int32_t* out = mask_rows + int64_t{row} * 4;
      out[0] = total > 0 ? min_lo : 0;
      out[1] = total > 0 ? max_hi : 0;
      out[2] =
          (any_ambig == 0 && (total == 0 || max_hi - min_lo == total)) ? 1 : 0;
      out[3] = 0;
    }
  }
}

// The step's tokens up to the last one whose own key the mask shows.
__device__ int32_t ValidRows(const LiteRtNvidiaQsaIndexerParams& p,
                             const void* mask, const int32_t* mask_rows,
                             int32_t pos0, float* scratch) {
  int32_t valid = 0;
  for (int32_t t = threadIdx.x; t < p.rows; t += blockDim.x) {
    const int64_t column = int64_t{pos0} + t;
    if (column < p.mask_len &&
        DiagonalVisibleRow(mask, p.mask_type, p.mask_len, mask_rows, t,
                           column)) {
      valid = t + 1;
    }
  }
  return static_cast<int32_t>(
      BlockReduceMax(static_cast<float>(valid), scratch));
}

// The slot of row r of the row model (0 without slots), and whether r is
// the first row of its slot in the launch.
__device__ __forceinline__ int32_t SlotOf(const LiteRtNvidiaQsaRows& model,
                                          int32_t r) {
  return model.slot != nullptr ? model.slot[r] : 0;
}
__device__ __forceinline__ bool FirstOfSlot(const LiteRtNvidiaQsaRows& model,
                                            int32_t r) {
  return r == 0 || (model.slot != nullptr && model.slot[r - 1] != model.slot[r]);
}

// A CTA's part of the ring and pool update: candidate block `candidate` of
// the step (the block of start_pos first, which alone reads the incoming
// ring and writes the new one). With the row model (model.context_len set),
// the same for the slot of row first_row when that is the slot's first: a
// linear chain from the slot's context_len. Every thread of the CTA calls
// it; old_ring [4][kMaxIndexDim], pooled [kMaxIndexDim] and scratch [32] are
// the CTA's shared memory.
template <typename State>
__device__ void UpdateRingAndPool(
    const LiteRtNvidiaQsaIndexerParams& p, const void* __restrict__ k_new,
    State* ring, State* pool, const float* __restrict__ norm_weight,
    const float* __restrict__ cos, const float* __restrict__ sin,
    const int32_t* __restrict__ start_pos, const void* __restrict__ mask,
    const int32_t* __restrict__ mask_rows, const LiteRtNvidiaQsaRows& model,
    int64_t ring_stride, int64_t pool_stride, int32_t candidate,
    int32_t first_row, float (*old_ring)[kMaxIndexDim], float* pooled,
    float* scratch) {
  const int32_t dim = p.index_dim;
  const bool row_model = model.context_len != nullptr;
  if (row_model && !FirstOfSlot(model, first_row)) return;
  if (row_model) {
    const int32_t slot = SlotOf(model, first_row);
    ring += slot * ring_stride;
    pool += slot * pool_stride;
  }
  const int32_t pos0 =
      max(row_model ? model.context_len[first_row] : start_pos[0], 0);
  const int32_t start_blk = pos0 / kLiteRtNvidiaQsaBlockTokens;
  const int32_t block = start_blk + candidate;
  const bool owns_ring = candidate == 0;

  if (owns_ring) {
    for (int32_t i = threadIdx.x; i < kLiteRtNvidiaQsaBlockTokens * dim;
         i += blockDim.x) {
      old_ring[i / dim][i % dim] = ToFloat(ring[i]);
    }
  }
  int32_t valid = 0;
  if (row_model) {
    valid = 1;
    while (first_row + valid < p.rows &&
           !FirstOfSlot(model, first_row + valid)) {
      ++valid;
    }
    __syncthreads();
  } else {
    valid = ValidRows(p, mask, mask_rows, pos0, scratch);  // synchronizes
  }
  const int32_t end_pos = pos0 + valid;
  const int32_t end_blk = end_pos / kLiteRtNvidiaQsaBlockTokens;

  if (block < end_blk && block < p.max_blocks) {
    const int32_t base = block * kLiteRtNvidiaQsaBlockTokens;
    float square = 0.0f;
    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
      float sum = 0.0f;
      for (int r = 0; r < kLiteRtNvidiaQsaBlockTokens; ++r) {
        const int32_t token = base + r;
        sum += token >= pos0
                   ? LoadAsFloat(k_new, p.q_type,
                                 int64_t{first_row + token - pos0} * dim + d)
                   : old_ring[r][d];
      }
      const float mean = sum * (1.0f / kLiteRtNvidiaQsaBlockTokens);
      pooled[d] = mean;
      square += mean * mean;
    }
    const float total = BlockReduceSum(square, scratch);
    const float inv_rms =
        rsqrtf(total * (1.0f / static_cast<float>(dim)) + p.rms_norm_eps);
    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
      pooled[d] = pooled[d] * inv_rms * norm_weight[d];
    }
    __syncthreads();
    const int32_t half = p.rotary_dim / 2;
    const float* c = cos + int64_t{block} * p.rotary_dim;
    const float* s = sin + int64_t{block} * p.rotary_dim;
    State* out = pool + int64_t{block} * dim;
    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
      float value = pooled[d];
      if (d < p.rotary_dim) {
        const float partner = d < half ? -pooled[d + half] : pooled[d - half];
        value = value * c[d] + partner * s[d];
      }
      StoreFromFloat(value, out + d);
    }
  }

  if (owns_ring && valid > 0) {
    const int32_t base = end_blk * kLiteRtNvidiaQsaBlockTokens;
    for (int32_t i = threadIdx.x; i < kLiteRtNvidiaQsaBlockTokens * dim;
         i += blockDim.x) {
      const int32_t r = i / dim;
      const int32_t d = i % dim;
      const int32_t token = base + r;
      float value = 0.0f;
      if (token >= pos0 && token < end_pos) {
        value = LoadAsFloat(k_new, p.q_type,
                            int64_t{first_row + token - pos0} * dim + d);
      } else if (token < pos0 && end_blk == start_blk) {
        value = old_ring[r][d];
      }
      StoreFromFloat(value, ring + i);
    }
  }
}

// One CTA per block the step can complete (UpdateRingAndPool), and with the
// row model per row.
template <typename State>
__global__ void __launch_bounds__(kBlock) QsaPoolUpdateKernel(
    LiteRtNvidiaQsaIndexerParams p, const void* __restrict__ k_new,
    State* ring, State* pool, const float* __restrict__ norm_weight,
    const float* __restrict__ cos, const float* __restrict__ sin,
    const int32_t* __restrict__ start_pos, const void* __restrict__ mask,
    const int32_t* __restrict__ mask_rows, LiteRtNvidiaQsaRows model,
    int64_t ring_stride, int64_t pool_stride) {
  __shared__ float old_ring[kLiteRtNvidiaQsaBlockTokens][kMaxIndexDim];
  __shared__ float pooled[kMaxIndexDim];
  __shared__ float scratch[32];
  UpdateRingAndPool(p, k_new, ring, pool, norm_weight, cos, sin, start_pos,
                    mask, mask_rows, model, ring_stride, pool_stride,
                    static_cast<int32_t>(blockIdx.x),
                    static_cast<int32_t>(blockIdx.y), old_ring, pooled,
                    scratch);
}

template <typename State>
__device__ __forceinline__ int32_t StateType() {
  return sizeof(State) == 2 ? kLiteRtNvidiaQsaFloat16 : kLiteRtNvidiaQsaFloat32;
}

// The scores of rows [row0, row0 + chunk) against the blocks, as a tiled
// product in FP32: a CTA takes kTileBlocks pool rows and the query vectors
// (rows x heads, at most kTileVectors) of a group of rows, staged through
// shared memory kTileDims dims at a time, each thread accumulating 4 pool
// rows x 4 vectors; then each row's relu-sum over its heads, in head order.
constexpr int kTileBlocks = 64;
constexpr int kTileVectors = 64;
constexpr int kTileDims = 32;
constexpr int kTilePad = 4;

// The relu'd products of `vectors` query vectors (from q_vector0) with the
// pool rows [block0, block0 + kTileBlocks) below `bound`, into
// shared[vector][block] (kTileBlocks per vector): the tiled product of
// QsaScoreKernel (which keeps its own copy: as a call it takes more registers
// and runs slower), staged kTileDims dims at a time.
template <typename State>
__device__ __forceinline__ void TileReluProducts(
    const LiteRtNvidiaQsaIndexerParams& p, const void* __restrict__ q,
    int64_t q_vector0, int32_t vectors, const State* __restrict__ pool,
    int32_t block0, int32_t bound, float* shared) {
  float (*q_tile)[kTileVectors + kTilePad] =
      reinterpret_cast<float (*)[kTileVectors + kTilePad]>(shared);
  float (*k_tile)[kTileBlocks + kTilePad] =
      reinterpret_cast<float (*)[kTileBlocks + kTilePad]>(
          shared + kTileDims * (kTileVectors + kTilePad));
  float (*products)[kTileBlocks] =
      reinterpret_cast<float (*)[kTileBlocks]>(shared);
  const int32_t dim = p.index_dim;
  const int tid = threadIdx.x;
  const int tb = tid % (kTileBlocks / 4);
  const int tv = tid / (kTileBlocks / 4);
  float acc[4][4] = {};
  for (int32_t d0 = 0; d0 < dim; d0 += kTileDims) {
    // Eight dims at a time (index_dim % 8 == 0 keeps the loads aligned).
    if (dim % 8 == 0) {
      for (int i = tid * 8; i < kTileVectors * kTileDims; i += kBlock * 8) {
        const int v = i / kTileDims;
        const int d = i % kTileDims;
        float eight[8] = {};
        if (v < vectors && d0 + d < dim) {
          LoadEightAsFloat(q, p.q_type,
                           (q_vector0 + v) * dim + d0 + d,
                           eight);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) q_tile[d + j][v] = eight[j];
      }
      for (int i = tid * 8; i < kTileBlocks * kTileDims; i += kBlock * 8) {
        const int b = i / kTileDims;
        const int d = i % kTileDims;
        const int32_t block = block0 + b;
        float eight[8] = {};
        if (block < bound && d0 + d < dim) {
          LoadEightAsFloat(pool, StateType<State>(),
                           int64_t{block} * dim + d0 + d, eight);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) k_tile[d + j][b] = eight[j];
      }
    } else {
      for (int i = tid; i < kTileVectors * kTileDims; i += kBlock) {
        const int v = i / kTileDims;
        const int d = i % kTileDims;
        q_tile[d][v] =
            v < vectors && d0 + d < dim
                ? LoadAsFloat(q, p.q_type,
                              (q_vector0 + v) * dim + d0 + d)
                : 0.0f;
      }
      for (int i = tid; i < kTileBlocks * kTileDims; i += kBlock) {
        const int b = i / kTileDims;
        const int d = i % kTileDims;
        const int32_t block = block0 + b;
        k_tile[d][b] = block < bound && d0 + d < dim
                           ? ToFloat(pool[int64_t{block} * dim + d0 + d])
                           : 0.0f;
      }
    }
    __syncthreads();
#pragma unroll 8
    for (int d = 0; d < kTileDims; ++d) {
      const float4 kv = *reinterpret_cast<const float4*>(&k_tile[d][tb * 4]);
      const float4 qv = *reinterpret_cast<const float4*>(&q_tile[d][tv * 4]);
      const float ks[4] = {kv.x, kv.y, kv.z, kv.w};
      const float qs[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
      for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = fmaf(ks[a], qs[b], acc[a][b]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int b = 0; b < 4; ++b) {
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      products[tv * 4 + b][tb * 4 + a] = fmaxf(acc[a][b], 0.0f);
    }
  }
  __syncthreads();
}

// Steps of at least this many rows (prefill chunks) score on tensor cores.
constexpr int32_t kTensorScoreRows = 64;
// Resident-pool score kernel geometry (64 rows per CTA, pool tile stays in
// static shared memory <= 48 KB across all index heads for index_dim <= 128).
constexpr int kResidentRows = 64;
constexpr int kResidentMaxDim = 128;
constexpr int kResidentPoolLd = kResidentMaxDim + 8;  // 16-byte aligned halves
// Floats of the score kernels' shared memory: the FP32 tiles, or the FP16
// tiles of the tensor-core product (queries and pool, each in a high and a
// low part); the relu'd products [kTileVectors][kTileBlocks] reuse it.
constexpr int kTensorLd = kTileDims + 8;  // halves per staged row
constexpr int kScoreShared =
    std::max(2 * kTileDims * (kTileVectors + kTilePad),
             (2 * kTileVectors + 2 * kTileBlocks) * kTensorLd / 2);

// Eight floats split into a high and a low FP16 part, 16 bytes each.
__device__ __forceinline__ void SplitEightToHalf(const float (&eight)[8],
                                                 __half* hi, __half* lo) {
  __align__(16) __half h[8];
  __align__(16) __half l[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    h[j] = __float2half(eight[j]);
    l[j] = __float2half(eight[j] - __half2float(h[j]));
  }
  *reinterpret_cast<uint4*>(hi) = *reinterpret_cast<const uint4*>(h);
  *reinterpret_cast<uint4*>(lo) = *reinterpret_cast<const uint4*>(l);
}

// Eight floats split into two BF16 parts (exact for every finite FP16 value).
__device__ __forceinline__ void SplitEightToBf16Pair(const float (&eight)[8],
                                                     __nv_bfloat16* hi,
                                                     __nv_bfloat16* lo) {
  __align__(16) __nv_bfloat16 h[8];
  __align__(16) __nv_bfloat16 l[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    h[j] = __float2bfloat16_rn(eight[j]);
    l[j] = __float2bfloat16_rn(eight[j] - __bfloat162float(h[j]));
  }
  *reinterpret_cast<uint4*>(hi) = *reinterpret_cast<const uint4*>(h);
  *reinterpret_cast<uint4*>(lo) = *reinterpret_cast<const uint4*>(l);
}

// Eight floats split into three BF16 parts (24-bit FP32 precision across the
// full FP32 exponent range).
__device__ __forceinline__ void SplitEightToBf16Triple(const float (&eight)[8],
                                                       __nv_bfloat16* hi,
                                                       __nv_bfloat16* mid,
                                                       __nv_bfloat16* lo) {
  __align__(16) __nv_bfloat16 h[8];
  __align__(16) __nv_bfloat16 m[8];
  __align__(16) __nv_bfloat16 l[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    h[j] = __float2bfloat16_rn(eight[j]);
    const float r1 = eight[j] - __bfloat162float(h[j]);
    m[j] = __float2bfloat16_rn(r1);
    l[j] = __float2bfloat16_rn(r1 - __bfloat162float(m[j]));
  }
  *reinterpret_cast<uint4*>(hi) = *reinterpret_cast<const uint4*>(h);
  *reinterpret_cast<uint4*>(mid) = *reinterpret_cast<const uint4*>(m);
  *reinterpret_cast<uint4*>(lo) = *reinterpret_cast<const uint4*>(l);
}

// Native BF16 tensor-core products for BF16 queries: queries stay exact across
// the full FP32 exponent range without FP16 overflow/underflow, while FP16
// pools split exactly into 2 BF16 parts and FP32 pools split into 3 BF16 parts
// (24-bit precision, reusing the unused second query tile in shared memory).
template <typename State>
__device__ __forceinline__ void TileReluProductsTensorBf16(
    const LiteRtNvidiaQsaIndexerParams& p, const void* __restrict__ q,
    int64_t q_vector0, int32_t vectors, const State* __restrict__ pool,
    int32_t block0, int32_t bound, float* shared) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  namespace wmma = nvcuda::wmma;
  static_assert(kTileVectors == kTileBlocks,
                "BF16 triple pool split reuses the second query tile");
  constexpr bool kFp16State = sizeof(State) == 2;
  __nv_bfloat16* q_tile = reinterpret_cast<__nv_bfloat16*>(shared);
  __nv_bfloat16* p_hi = q_tile + kTileVectors * kTensorLd;
  __nv_bfloat16* p_mid = p_hi + kTileBlocks * kTensorLd;
  __nv_bfloat16* p_lo = p_mid + kTileBlocks * kTensorLd;
  float* products = shared;  // [kTileVectors][kTileBlocks]
  const int32_t dim = p.index_dim;
  const int warp = threadIdx.x / 32;
  const int vector0 = (warp / 2) * 16;  // 8 warps: 4 x 2 of 16 x 32
  const int column0 = (warp % 2) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);
  const uint16_t* q_bits = static_cast<const uint16_t*>(q);
  for (int32_t d0 = 0; d0 < dim; d0 += kTileDims) {
    for (int i = threadIdx.x * 8; i < kTileVectors * kTileDims;
         i += kBlock * 8) {
      const int v = i / kTileDims;
      const int d = i % kTileDims;
      uint4 raw = make_uint4(0, 0, 0, 0);
      if (v < vectors && d0 + d < dim) {
        raw = *reinterpret_cast<const uint4*>(
            q_bits + (q_vector0 + v) * dim + d0 + d);
      }
      *reinterpret_cast<uint4*>(q_tile + v * kTensorLd + d) = raw;
    }
    for (int i = threadIdx.x * 8; i < kTileBlocks * kTileDims;
         i += kBlock * 8) {
      const int b = i / kTileDims;
      const int d = i % kTileDims;
      const int32_t block = block0 + b;
      float eight[8] = {};
      if (block < bound && d0 + d < dim) {
        LoadEightAsFloat(pool, StateType<State>(),
                         int64_t{block} * dim + d0 + d, eight);
      }
      if constexpr (kFp16State) {
        SplitEightToBf16Pair(eight, p_hi + b * kTensorLd + d,
                             p_mid + b * kTensorLd + d);
      } else {
        SplitEightToBf16Triple(eight, p_hi + b * kTensorLd + d,
                               p_mid + b * kTensorLd + d,
                               p_lo + b * kTensorLd + d);
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kTileDims; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                     wmma::row_major>
          a;
      wmma::load_matrix_sync(a, q_tile + vector0 * kTensorLd + kk, kTensorLd);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int column = column0 + 16 * j;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                       wmma::col_major>
            b;
        if constexpr (!kFp16State) {
          wmma::load_matrix_sync(b, p_lo + column * kTensorLd + kk, kTensorLd);
          wmma::mma_sync(acc[j], a, b, acc[j]);
        }
        wmma::load_matrix_sync(b, p_mid + column * kTensorLd + kk, kTensorLd);
        wmma::mma_sync(acc[j], a, b, acc[j]);
        wmma::load_matrix_sync(b, p_hi + column * kTensorLd + kk, kTensorLd);
        wmma::mma_sync(acc[j], a, b, acc[j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    wmma::store_matrix_sync(products + vector0 * kTileBlocks + column0 + 16 * j,
                            acc[j], kTileBlocks, wmma::mem_row_major);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kTileVectors * kTileBlocks; i += kBlock) {
    products[i] = fmaxf(products[i], 0.0f);
  }
  __syncthreads();
#else
  TileReluProducts<State>(p, q, q_vector0, vectors, pool, block0, bound,
                          shared);
#endif
}

// TileReluProducts on tensor cores, for long steps: BF16 queries run on native
// BF16 tensor cores (exact query dynamic range, pool split into 2 or 3 BF16
// parts); FP16 and FP32 queries run on FP16 tensor cores with FP32
// accumulation (FP32 queries and pool split into FP16 high and low parts).
// index_dim a multiple of 16.
template <typename State>
__device__ __forceinline__ void TileReluProductsTensor(
    const LiteRtNvidiaQsaIndexerParams& p, const void* __restrict__ q,
    int64_t q_vector0, int32_t vectors, const State* __restrict__ pool,
    int32_t block0, int32_t bound, float* shared) {
  if (p.q_type == kLiteRtNvidiaQsaBFloat16) {
    TileReluProductsTensorBf16<State>(p, q, q_vector0, vectors, pool, block0,
                                      bound, shared);
    return;
  }
  namespace wmma = nvcuda::wmma;
  __half* q_hi = reinterpret_cast<__half*>(shared);
  __half* q_lo = q_hi + kTileVectors * kTensorLd;
  __half* p_hi = q_lo + kTileVectors * kTensorLd;
  __half* p_lo = p_hi + kTileBlocks * kTensorLd;
  float* products = shared;  // [kTileVectors][kTileBlocks]
  const int32_t dim = p.index_dim;
  const bool q_split = p.q_type == kLiteRtNvidiaQsaFloat32;
  const int warp = threadIdx.x / 32;
  const int vector0 = (warp / 2) * 16;  // 8 warps: 4 x 2 of 16 x 32
  const int column0 = (warp % 2) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);
  for (int32_t d0 = 0; d0 < dim; d0 += kTileDims) {
    for (int i = threadIdx.x * 8; i < kTileVectors * kTileDims;
         i += kBlock * 8) {
      const int v = i / kTileDims;
      const int d = i % kTileDims;
      float eight[8] = {};
      if (v < vectors && d0 + d < dim) {
        LoadEightAsFloat(q, p.q_type, (q_vector0 + v) * dim + d0 + d, eight);
      }
      SplitEightToHalf(eight, q_hi + v * kTensorLd + d,
                       q_lo + v * kTensorLd + d);
    }
    for (int i = threadIdx.x * 8; i < kTileBlocks * kTileDims;
         i += kBlock * 8) {
      const int b = i / kTileDims;
      const int d = i % kTileDims;
      const int32_t block = block0 + b;
      float eight[8] = {};
      if (block < bound && d0 + d < dim) {
        LoadEightAsFloat(pool, StateType<State>(),
                         int64_t{block} * dim + d0 + d, eight);
      }
      SplitEightToHalf(eight, p_hi + b * kTensorLd + d,
                       p_lo + b * kTensorLd + d);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kTileDims; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_hi;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_lo;
      wmma::load_matrix_sync(a_hi, q_hi + vector0 * kTensorLd + kk, kTensorLd);
      if (q_split) {
        wmma::load_matrix_sync(a_lo, q_lo + vector0 * kTensorLd + kk,
                               kTensorLd);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int column = column0 + 16 * j;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(b, p_lo + column * kTensorLd + kk, kTensorLd);
        wmma::mma_sync(acc[j], a_hi, b, acc[j]);
        if (q_split) {
          wmma::load_matrix_sync(b, p_hi + column * kTensorLd + kk, kTensorLd);
          wmma::mma_sync(acc[j], a_lo, b, acc[j]);
        }
        wmma::load_matrix_sync(b, p_hi + column * kTensorLd + kk, kTensorLd);
        wmma::mma_sync(acc[j], a_hi, b, acc[j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    wmma::store_matrix_sync(products + vector0 * kTileBlocks + column0 + 16 * j,
                            acc[j], kTileBlocks, wmma::mem_row_major);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kTileVectors * kTileBlocks; i += kBlock) {
    products[i] = fmaxf(products[i], 0.0f);
  }
  __syncthreads();
}

template <typename State, bool kTensorCores>
__global__ void __launch_bounds__(kBlock) QsaScoreKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0, int32_t chunk_rows,
    int32_t group_rows, const void* __restrict__ q,
    const State* __restrict__ pool, const int32_t* __restrict__ start_pos,
    const void* __restrict__ mask, const int32_t* __restrict__ mask_rows,
    float* __restrict__ scores) {
  // The staged operands, then the relu'd products [vector][block].
  __shared__ __align__(32) float shared[kTensorCores ? kScoreShared
                                                     : 2 * kTileDims *
                                                           (kTileVectors +
                                                            kTilePad)];
  float (*q_tile)[kTileVectors + kTilePad] =
      reinterpret_cast<float (*)[kTileVectors + kTilePad]>(shared);
  float (*k_tile)[kTileBlocks + kTilePad] =
      reinterpret_cast<float (*)[kTileBlocks + kTilePad]>(
          shared + kTileDims * (kTileVectors + kTilePad));
  float (*products)[kTileBlocks] =
      reinterpret_cast<float (*)[kTileBlocks]>(shared);
  const int32_t heads = p.index_heads;
  const int32_t dim = p.index_dim;
  const int32_t pos0 = max(start_pos[0], 0);
  const int32_t bound = min(
      max((pos0 + p.rows) / kLiteRtNvidiaQsaBlockTokens, 0), p.max_blocks);
  const bool dense = bound <= p.block_topk;
  const int32_t block0 = static_cast<int32_t>(blockIdx.x) * kTileBlocks;
  const int32_t first = row0 + static_cast<int32_t>(blockIdx.y) * group_rows;
  const int32_t rows = min(group_rows, row0 + chunk_rows - first);
  if (block0 >= bound || rows <= 0) return;
  const int32_t vectors = rows * heads;
  const int tid = threadIdx.x;
  const int tb = tid % (kTileBlocks / 4);
  const int tv = tid / (kTileBlocks / 4);

  if (!dense && kTensorCores) {
    TileReluProductsTensor<State>(p, q, int64_t{first} * heads, vectors, pool,
                                  block0, bound, shared);
  } else if (!dense) {
    float acc[4][4] = {};
    for (int32_t d0 = 0; d0 < dim; d0 += kTileDims) {
      // Eight dims at a time (index_dim % 8 == 0 keeps the loads aligned).
      if (dim % 8 == 0) {
        for (int i = tid * 8; i < kTileVectors * kTileDims; i += kBlock * 8) {
          const int v = i / kTileDims;
          const int d = i % kTileDims;
          float eight[8] = {};
          if (v < vectors && d0 + d < dim) {
            LoadEightAsFloat(q, p.q_type,
                             (int64_t{first} * heads + v) * dim + d0 + d,
                             eight);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) q_tile[d + j][v] = eight[j];
        }
        for (int i = tid * 8; i < kTileBlocks * kTileDims; i += kBlock * 8) {
          const int b = i / kTileDims;
          const int d = i % kTileDims;
          const int32_t block = block0 + b;
          float eight[8] = {};
          if (block < bound && d0 + d < dim) {
            LoadEightAsFloat(pool, StateType<State>(),
                             int64_t{block} * dim + d0 + d, eight);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) k_tile[d + j][b] = eight[j];
        }
      } else {
        for (int i = tid; i < kTileVectors * kTileDims; i += kBlock) {
          const int v = i / kTileDims;
          const int d = i % kTileDims;
          q_tile[d][v] =
              v < vectors && d0 + d < dim
                  ? LoadAsFloat(q, p.q_type,
                                (int64_t{first} * heads + v) * dim + d0 + d)
                  : 0.0f;
        }
        for (int i = tid; i < kTileBlocks * kTileDims; i += kBlock) {
          const int b = i / kTileDims;
          const int d = i % kTileDims;
          const int32_t block = block0 + b;
          k_tile[d][b] = block < bound && d0 + d < dim
                             ? ToFloat(pool[int64_t{block} * dim + d0 + d])
                             : 0.0f;
        }
      }
      __syncthreads();
#pragma unroll 8
      for (int d = 0; d < kTileDims; ++d) {
        const float4 kv = *reinterpret_cast<const float4*>(&k_tile[d][tb * 4]);
        const float4 qv = *reinterpret_cast<const float4*>(&q_tile[d][tv * 4]);
        const float ks[4] = {kv.x, kv.y, kv.z, kv.w};
        const float qs[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int a = 0; a < 4; ++a) {
#pragma unroll
          for (int b = 0; b < 4; ++b) acc[a][b] = fmaf(ks[a], qs[b], acc[a][b]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        products[tv * 4 + b][tb * 4 + a] = fmaxf(acc[a][b], 0.0f);
      }
    }
    __syncthreads();
  }
  for (int i = tid; i < rows * kTileBlocks; i += kBlock) {
    const int r = i / kTileBlocks;
    const int b = i % kTileBlocks;
    const int32_t block = block0 + b;
    if (block >= bound) continue;
    const int32_t row = first + r;
    float score = kHiddenScore;
    if (BlockCompleteRow(mask, p.mask_type, p.mask_len, mask_rows, row,
                         block)) {
      float sum = 0.0f;
      if (!dense) {
        for (int32_t h = 0; h < heads; ++h) sum += products[r * heads + h][b];
      }
      score = sum * p.scale;
    }
    scores[int64_t{row - row0} * p.max_blocks + block] = score;
  }
}

// 64-row resident-pool tensor-core score kernel for BF16 queries (index_dim
// multiple of 16, at most kResidentMaxDim): splits one pool tile of
// kPoolBlocks blocks into 2 (FP16 state, 64 blocks, 39 KB) or 3 (FP32 state,
// 32 blocks, 30.5 KB) BF16 parts once into static shared memory, loops heads
// inside with the exact MMA sequence and part order of
// TileReluProductsTensorBf16, accumulates relu(acc) in registers in head order,
// and writes masked scores once.
template <typename State, int kPoolBlocks>
__global__ void __launch_bounds__(kBlock) QsaScoreResidentBf16Kernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0, int32_t chunk_rows,
    const void* __restrict__ q, const State* __restrict__ pool,
    const int32_t* __restrict__ start_pos, const void* __restrict__ mask,
    const int32_t* __restrict__ mask_rows, float* __restrict__ scores) {
  constexpr bool kFp16State = sizeof(State) == 2;
  constexpr int kPoolParts = kFp16State ? 2 : 3;
  constexpr int kColFrags = kPoolBlocks / 32;
  constexpr int kSharedHalves =
      kPoolParts * kPoolBlocks * kResidentPoolLd + kResidentRows * kTensorLd;
  static_assert(kPoolBlocks == 32 || kPoolBlocks == 64,
                "32 or 64 pool blocks per CTA");
  static_assert(kSharedHalves * sizeof(__nv_bfloat16) <= 49152,
                "resident BF16 score shared memory fits static 48 KB");
  static_assert(kSharedHalves * sizeof(__nv_bfloat16) >=
                    kResidentRows * kPoolBlocks * sizeof(float),
                "shared memory holds final FP32 totals");

  __shared__ __align__(32) __nv_bfloat16 shared_buf[kSharedHalves];

  const int32_t heads = p.index_heads;
  const int32_t dim = p.index_dim;
  const int32_t pos0 = max(start_pos[0], 0);
  const int32_t bound = min(
      max((pos0 + p.rows) / kLiteRtNvidiaQsaBlockTokens, 0), p.max_blocks);
  const bool dense = bound <= p.block_topk;
  const int32_t block0 = static_cast<int32_t>(blockIdx.x) * kPoolBlocks;
  const int32_t first = row0 + static_cast<int32_t>(blockIdx.y) * kResidentRows;
  const int32_t cta_rows = min(kResidentRows, row0 + chunk_rows - first);
  if (block0 >= bound || cta_rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  float* totals = reinterpret_cast<float*>(shared_buf);

  if (!dense) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    namespace wmma = nvcuda::wmma;
    __nv_bfloat16* p_hi = shared_buf;
    __nv_bfloat16* p_mid = p_hi + kPoolBlocks * kResidentPoolLd;
    __nv_bfloat16* p_lo =
        kFp16State ? nullptr : (p_mid + kPoolBlocks * kResidentPoolLd);
    __nv_bfloat16* q_tile =
        shared_buf + kPoolParts * kPoolBlocks * kResidentPoolLd;

    const int32_t dim_padded =
        (dim + kTileDims - 1) / kTileDims * kTileDims;
    for (int i = tid * 8; i < kPoolBlocks * dim_padded; i += kBlock * 8) {
      const int b = i / dim_padded;
      const int d = i % dim_padded;
      const int32_t block = block0 + b;
      float eight[8] = {};
      if (block < bound && d < dim) {
        LoadEightAsFloat(pool, StateType<State>(), int64_t{block} * dim + d,
                         eight);
      }
      if constexpr (kFp16State) {
        SplitEightToBf16Pair(eight, p_hi + b * kResidentPoolLd + d,
                             p_mid + b * kResidentPoolLd + d);
      } else {
        SplitEightToBf16Triple(eight, p_hi + b * kResidentPoolLd + d,
                               p_mid + b * kResidentPoolLd + d,
                               p_lo + b * kResidentPoolLd + d);
      }
    }

    const int warp = tid / 32;
    const int row0_warp = (warp / 2) * 16;  // 8 warps: 4 x 2 tiles
    const int column0 = (warp % 2) * (16 * kColFrags);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> total[kColFrags];
#pragma unroll
    for (int j = 0; j < kColFrags; ++j) wmma::fill_fragment(total[j], 0.0f);

    const uint16_t* q_bits = static_cast<const uint16_t*>(q);
    for (int32_t h = 0; h < heads; ++h) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kColFrags];
#pragma unroll
      for (int j = 0; j < kColFrags; ++j) wmma::fill_fragment(acc[j], 0.0f);
      for (int32_t d0 = 0; d0 < dim; d0 += kTileDims) {
        for (int i = tid * 8; i < kResidentRows * kTileDims; i += kBlock * 8) {
          const int r = i / kTileDims;
          const int d = i % kTileDims;
          uint4 raw = make_uint4(0, 0, 0, 0);
          if (r < cta_rows && d0 + d < dim) {
            raw = *reinterpret_cast<const uint4*>(
                q_bits + (int64_t{first + r} * heads + h) * dim + d0 + d);
          }
          *reinterpret_cast<uint4*>(q_tile + r * kTensorLd + d) = raw;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTileDims; kk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                         wmma::row_major>
              a;
          wmma::load_matrix_sync(a, q_tile + row0_warp * kTensorLd + kk,
                                 kTensorLd);
#pragma unroll
          for (int j = 0; j < kColFrags; ++j) {
            const int column = column0 + 16 * j;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                           wmma::col_major>
                b;
            if constexpr (!kFp16State) {
              wmma::load_matrix_sync(
                  b, p_lo + column * kResidentPoolLd + d0 + kk,
                  kResidentPoolLd);
              wmma::mma_sync(acc[j], a, b, acc[j]);
            }
            wmma::load_matrix_sync(
                b, p_mid + column * kResidentPoolLd + d0 + kk,
                kResidentPoolLd);
            wmma::mma_sync(acc[j], a, b, acc[j]);
            wmma::load_matrix_sync(
                b, p_hi + column * kResidentPoolLd + d0 + kk,
                kResidentPoolLd);
            wmma::mma_sync(acc[j], a, b, acc[j]);
          }
        }
        __syncthreads();
      }
#pragma unroll
      for (int j = 0; j < kColFrags; ++j) {
#pragma unroll
        for (int e = 0; e < acc[j].num_elements; ++e) {
          total[j].x[e] += fmaxf(acc[j].x[e], 0.0f);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kColFrags; ++j) {
      wmma::store_matrix_sync(
          totals + row0_warp * kPoolBlocks + column0 + 16 * j, total[j],
          kPoolBlocks, wmma::mem_row_major);
    }
    __syncthreads();
#else
    for (int i = tid; i < cta_rows * kPoolBlocks; i += kBlock) {
      const int r = i / kPoolBlocks;
      const int b = i % kPoolBlocks;
      const int32_t block = block0 + b;
      float sum = 0.0f;
      if (block < bound) {
        for (int32_t h = 0; h < heads; ++h) {
          float dot = 0.0f;
          for (int32_t d = 0; d < dim; ++d) {
            dot = fmaf(
                LoadAsFloat(q, p.q_type,
                            (int64_t{first + r} * heads + h) * dim + d),
                ToFloat(pool[int64_t{block} * dim + d]), dot);
          }
          sum += fmaxf(dot, 0.0f);
        }
      }
      totals[i] = sum;
    }
    __syncthreads();
#endif
  }

  for (int i = tid; i < cta_rows * kPoolBlocks; i += kBlock) {
    const int r = i / kPoolBlocks;
    const int b = i % kPoolBlocks;
    const int32_t block = block0 + b;
    if (block >= bound) continue;
    const int32_t row = first + r;
    float score = kHiddenScore;
    if (BlockCompleteRow(mask, p.mask_type, p.mask_len, mask_rows, row,
                         block)) {
      score = (dense ? 0.0f : totals[r * kPoolBlocks + b]) * p.scale;
    }
    scores[int64_t{row - row0} * p.max_blocks + block] = score;
  }
}

// 64-row resident-pool FP16 tensor-core score kernel for FP16/FP32 queries
// (64 pool blocks per CTA; 27 KB for FP16 state where the low pool part is
// identically zero and dropped, 44 KB for FP32 state).
template <typename State>
__global__ void __launch_bounds__(kBlock) QsaScoreResidentHalfKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0, int32_t chunk_rows,
    const void* __restrict__ q, const State* __restrict__ pool,
    const int32_t* __restrict__ start_pos, const void* __restrict__ mask,
    const int32_t* __restrict__ mask_rows, float* __restrict__ scores) {
  namespace wmma = nvcuda::wmma;
  constexpr bool kFp16State = sizeof(State) == 2;
  constexpr int kPoolBlocks = 64;
  constexpr int kPoolParts = kFp16State ? 1 : 2;
  constexpr int kSharedHalves = kPoolParts * kPoolBlocks * kResidentPoolLd +
                                2 * kResidentRows * kTensorLd;
  static_assert(kSharedHalves * sizeof(__half) <= 49152,
                "resident FP16 score shared memory fits static 48 KB");
  static_assert(kSharedHalves * sizeof(__half) >=
                    kResidentRows * kPoolBlocks * sizeof(float),
                "shared memory holds final FP32 totals");

  __shared__ __align__(32) __half shared_buf[kSharedHalves];

  const int32_t heads = p.index_heads;
  const int32_t dim = p.index_dim;
  const int32_t pos0 = max(start_pos[0], 0);
  const int32_t bound = min(
      max((pos0 + p.rows) / kLiteRtNvidiaQsaBlockTokens, 0), p.max_blocks);
  const bool dense = bound <= p.block_topk;
  const int32_t block0 = static_cast<int32_t>(blockIdx.x) * kPoolBlocks;
  const int32_t first = row0 + static_cast<int32_t>(blockIdx.y) * kResidentRows;
  const int32_t cta_rows = min(kResidentRows, row0 + chunk_rows - first);
  if (block0 >= bound || cta_rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  float* totals = reinterpret_cast<float*>(shared_buf);

  if (!dense) {
    __half* p_hi = shared_buf;
    __half* p_lo =
        kFp16State ? nullptr : (p_hi + kPoolBlocks * kResidentPoolLd);
    __half* q_hi = shared_buf + kPoolParts * kPoolBlocks * kResidentPoolLd;
    __half* q_lo = q_hi + kResidentRows * kTensorLd;

    const int32_t dim_padded =
        (dim + kTileDims - 1) / kTileDims * kTileDims;
    for (int i = tid * 8; i < kPoolBlocks * dim_padded; i += kBlock * 8) {
      const int b = i / dim_padded;
      const int d = i % dim_padded;
      const int32_t block = block0 + b;
      if constexpr (kFp16State) {
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (block < bound && d < dim) {
          raw = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const uint16_t*>(pool) +
              int64_t{block} * dim + d);
        }
        *reinterpret_cast<uint4*>(p_hi + b * kResidentPoolLd + d) = raw;
      } else {
        float eight[8] = {};
        if (block < bound && d < dim) {
          LoadEightAsFloat(pool, StateType<State>(), int64_t{block} * dim + d,
                           eight);
        }
        SplitEightToHalf(eight, p_hi + b * kResidentPoolLd + d,
                         p_lo + b * kResidentPoolLd + d);
      }
    }

    const bool q_split = p.q_type == kLiteRtNvidiaQsaFloat32;
    const uint16_t* q_bits = static_cast<const uint16_t*>(q);
    const int warp = tid / 32;
    const int row0_warp = (warp / 2) * 16;
    const int column0 = (warp % 2) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> total[2];
    wmma::fill_fragment(total[0], 0.0f);
    wmma::fill_fragment(total[1], 0.0f);

    for (int32_t h = 0; h < heads; ++h) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
      wmma::fill_fragment(acc[0], 0.0f);
      wmma::fill_fragment(acc[1], 0.0f);
      for (int32_t d0 = 0; d0 < dim; d0 += kTileDims) {
        for (int i = tid * 8; i < kResidentRows * kTileDims; i += kBlock * 8) {
          const int r = i / kTileDims;
          const int d = i % kTileDims;
          if (!q_split) {
            uint4 raw = make_uint4(0, 0, 0, 0);
            if (r < cta_rows && d0 + d < dim) {
              raw = *reinterpret_cast<const uint4*>(
                  q_bits + (int64_t{first + r} * heads + h) * dim + d0 + d);
            }
            *reinterpret_cast<uint4*>(q_hi + r * kTensorLd + d) = raw;
          } else {
            float eight[8] = {};
            if (r < cta_rows && d0 + d < dim) {
              LoadEightAsFloat(q, p.q_type,
                               (int64_t{first + r} * heads + h) * dim + d0 + d,
                               eight);
            }
            SplitEightToHalf(eight, q_hi + r * kTensorLd + d,
                             q_lo + r * kTensorLd + d);
          }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTileDims; kk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
              a_hi;
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
              a_lo;
          wmma::load_matrix_sync(a_hi, q_hi + row0_warp * kTensorLd + kk,
                                 kTensorLd);
          if (q_split) {
            wmma::load_matrix_sync(a_lo, q_lo + row0_warp * kTensorLd + kk,
                                   kTensorLd);
          }
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int column = column0 + 16 * j;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>
                b;
            if constexpr (!kFp16State) {
              wmma::load_matrix_sync(
                  b, p_lo + column * kResidentPoolLd + d0 + kk,
                  kResidentPoolLd);
              wmma::mma_sync(acc[j], a_hi, b, acc[j]);
            }
            wmma::load_matrix_sync(
                b, p_hi + column * kResidentPoolLd + d0 + kk, kResidentPoolLd);
            if (q_split) {
              wmma::mma_sync(acc[j], a_lo, b, acc[j]);
            }
            wmma::mma_sync(acc[j], a_hi, b, acc[j]);
          }
        }
        __syncthreads();
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int e = 0; e < acc[j].num_elements; ++e) {
          total[j].x[e] += fmaxf(acc[j].x[e], 0.0f);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(
          totals + row0_warp * kPoolBlocks + column0 + 16 * j, total[j],
          kPoolBlocks, wmma::mem_row_major);
    }
    __syncthreads();
  }

  for (int i = tid; i < cta_rows * kPoolBlocks; i += kBlock) {
    const int r = i / kPoolBlocks;
    const int b = i % kPoolBlocks;
    const int32_t block = block0 + b;
    if (block >= bound) continue;
    const int32_t row = first + r;
    float score = kHiddenScore;
    if (BlockCompleteRow(mask, p.mask_type, p.mask_len, mask_rows, row,
                         block)) {
      score = (dense ? 0.0f : totals[r * kPoolBlocks + b]) * p.scale;
    }
    scores[int64_t{row - row0} * p.max_blocks + block] = score;
  }
}

// Target CTA count for QsaScoreHeadResidentKernel so short contexts stay
// saturated while long contexts (>= 64k) run with grid.y == 1 and stream the
// pool tile once per row-chunk.
constexpr int32_t kHeadResidentTargetCtas = 256;

// True iff none of the four bytes of `w` is zero (SWAR haszero).
__device__ __forceinline__ bool AllFourBytesNonZero(uint32_t w) {
  return (((w - 0x01010101u) & ~w) & 0x80808080u) == 0u;
}

// 64-bit mask of blocks in [block0, block0 + 64) whose four keys all lie in
// [lo, hi).
__device__ __forceinline__ uint64_t IntervalBlockMask64(int32_t lo, int32_t hi,
                                                        int32_t block0) {
  const int32_t clamped_lo = max(lo, 0);
  const int32_t clamped_hi = max(hi, 0);
  const int32_t first_b = (clamped_lo + 3) / 4;
  const int32_t end_b = clamped_hi / 4;
  const int32_t rel_lo = max(first_b - block0, 0);
  const int32_t rel_hi = min(end_b - block0, 64);
  if (rel_lo >= rel_hi) return 0ull;
  const int32_t count = rel_hi - rel_lo;
  const uint64_t ones =
      count == 64 ? ~uint64_t{0} : ((uint64_t{1} << count) - 1ull);
  return ones << rel_lo;
}

// Precomputes a 64-bit "block complete" bitmask for each row in
// [first, first + cta_rows) over blocks [block0, block0 + 64). Interval rows
// from `mask_rows` touch zero mask bytes; fallback rows read the CTA's 64
// blocks once via coalesced 16-byte loads (16 lanes per row).
__device__ __forceinline__ void PreloadTileCompleteMask64(
    const LiteRtNvidiaQsaIndexerParams& p, const void* __restrict__ mask,
    const int32_t* __restrict__ mask_rows, int32_t first, int32_t cta_rows,
    int32_t block0, int32_t bound, int tid, uint64_t* complete_mask_s) {
  const int lane = tid % 32;
  const int half_warp = tid / 16;
  const int h_lane = tid % 16;
  for (int r = half_warp; r < kResidentRows; r += 16) {
    const bool valid_row = r < cta_rows;
    const int32_t row = first + r;
    bool is_interval = false;
    int32_t mr_lo = 0;
    int32_t mr_hi = 0;
    if (valid_row && mask_rows != nullptr) {
      const int32_t* mr = mask_rows + int64_t{row} * 4;
      if (mr[2] != 0) {
        is_interval = true;
        mr_lo = mr[0];
        mr_hi = mr[1];
      }
    }
    if (p.mask_type == kLiteRtNvidiaQsaMaskBool) {
      uint32_t bits4 = 0u;
      if (valid_row && !is_interval) {
        const uint8_t* row_m =
            static_cast<const uint8_t*>(mask) + int64_t{row} * p.mask_len;
        const uint8_t* tile_m = row_m + int64_t{4} * block0;
        const bool aligned16 =
            (reinterpret_cast<uintptr_t>(tile_m) & 15u) == 0u;
        const int32_t b0 = 4 * h_lane;
        if (aligned16 && block0 + b0 + 4 <= bound) {
          const uint4 raw =
              *reinterpret_cast<const uint4*>(tile_m + h_lane * 16);
          bits4 = (AllFourBytesNonZero(raw.x) ? 1u : 0u) |
                  (AllFourBytesNonZero(raw.y) ? 2u : 0u) |
                  (AllFourBytesNonZero(raw.z) ? 4u : 0u) |
                  (AllFourBytesNonZero(raw.w) ? 8u : 0u);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int32_t blk = block0 + b0 + j;
            if (blk < bound &&
                BlockComplete(mask, kLiteRtNvidiaQsaMaskBool,
                              int64_t{row} * p.mask_len, blk)) {
              bits4 |= (1u << j);
            }
          }
        }
      }
      uint32_t word = bits4 << (4 * (h_lane & 7));
      word |= __shfl_xor_sync(0xffffffffu, word, 1);
      word |= __shfl_xor_sync(0xffffffffu, word, 2);
      word |= __shfl_xor_sync(0xffffffffu, word, 4);
      const uint32_t hi_word = __shfl_xor_sync(0xffffffffu, word, 8);
      if (h_lane == 0 && valid_row) {
        complete_mask_s[r] =
            is_interval ? IntervalBlockMask64(mr_lo, mr_hi, block0)
                        : (static_cast<uint64_t>(word) |
                           (static_cast<uint64_t>(hi_word) << 32));
      }
    } else {
      const float* row_m =
          valid_row && !is_interval
              ? (static_cast<const float*>(mask) + int64_t{row} * p.mask_len)
              : nullptr;
      const float* tile_m =
          row_m != nullptr ? (row_m + int64_t{4} * block0) : nullptr;
      const bool aligned16 =
          tile_m != nullptr &&
          (reinterpret_cast<uintptr_t>(tile_m) & 15u) == 0u;
      uint64_t row_mask = 0ull;
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int32_t b = pass * 16 + h_lane;
        const int32_t blk = block0 + b;
        bool vis = false;
        if (valid_row && !is_interval && blk < bound) {
          if (aligned16) {
            const float4 v = *reinterpret_cast<const float4*>(tile_m + 4 * b);
            vis = (v.x == 0.0f && v.y == 0.0f && v.z == 0.0f && v.w == 0.0f);
          } else {
            vis = BlockComplete(mask, kLiteRtNvidiaQsaMaskFloat,
                                int64_t{row} * p.mask_len, blk);
          }
        }
        const uint32_t warp_bits = __ballot_sync(0xffffffffu, vis);
        const uint32_t half_bits =
            lane < 16 ? (warp_bits & 0xFFFFu) : (warp_bits >> 16);
        row_mask |= static_cast<uint64_t>(half_bits) << (pass * 16);
      }
      if (h_lane == 0 && valid_row) {
        complete_mask_s[r] =
            is_interval ? IntervalBlockMask64(mr_lo, mr_hi, block0) : row_mask;
      }
    }
  }
}

// Head-resident FP16 score kernel (FP16 state, FP16 queries, index_dim a
// multiple of 32 and at most kResidentMaxDim): keeps one 64-block pool tile in
// static shared memory across a split of the row-chunk's 64-row tiles and
// stages each head's full [64 x dim] query slice with cp.async so all dim/16
// wmma rounds run back-to-back in ascending k0 order (bit-identical to
// QsaScoreResidentHalfKernel<__half>). Precomputes each row's 64-bit
// block-complete mask once per row tile via vectorized 16-byte loads on
// fallback rows (or O(1) interval bounds when `mask_rows` applies).
__global__ void __launch_bounds__(kBlock) QsaScoreHeadResidentKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0, int32_t chunk_rows,
    int32_t row_tiles, int32_t row_splits, const void* __restrict__ q,
    const __half* __restrict__ pool, const int32_t* __restrict__ start_pos,
    const void* __restrict__ mask, const int32_t* __restrict__ mask_rows,
    float* __restrict__ scores) {
  namespace wmma = nvcuda::wmma;
  constexpr int kPoolBlocks = 64;
  constexpr int kSharedHalves =
      kPoolBlocks * kResidentPoolLd + kResidentRows * kResidentPoolLd;
  static_assert(kSharedHalves * sizeof(__half) +
                        kResidentRows * sizeof(uint64_t) <=
                    49152,
                "head-resident FP16 score shared memory fits static 48 KB");
  static_assert(kResidentRows * kResidentPoolLd * sizeof(__half) >=
                    kResidentRows * kPoolBlocks * sizeof(float),
                "query buffer holds final FP32 totals without overwriting pool");

  __shared__ __align__(32) __half shared_buf[kSharedHalves];
  __shared__ uint64_t complete_mask_s[kResidentRows];

  const int32_t heads = p.index_heads;
  const int32_t dim = p.index_dim;
  const int32_t pos0 = max(start_pos[0], 0);
  const int32_t bound = min(
      max((pos0 + p.rows) / kLiteRtNvidiaQsaBlockTokens, 0), p.max_blocks);
  const bool dense = bound <= p.block_topk;
  const int32_t block0 = static_cast<int32_t>(blockIdx.x) * kPoolBlocks;
  const int32_t tiles_per_split = (row_tiles + row_splits - 1) / row_splits;
  const int32_t tile_begin =
      static_cast<int32_t>(blockIdx.y) * tiles_per_split;
  const int32_t tile_end = min(row_tiles, tile_begin + tiles_per_split);
  if (block0 >= bound || tile_begin >= tile_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  __half* p_hi = shared_buf;
  __half* q_hi = shared_buf + kPoolBlocks * kResidentPoolLd;
  // Alias totals onto q_hi (never p_hi) so the pool tile stays intact across
  // all row tiles handled by this CTA.
  float* totals = reinterpret_cast<float*>(q_hi);

  const int32_t dim_pieces = dim / 8;  // 16-byte pieces per row/block
  const uint16_t* q_bits = static_cast<const uint16_t*>(q);
  const int warp = tid / 32;
  const int row0_warp = (warp / 2) * 16;
  const int column0 = (warp % 2) * 32;

  if (!dense) {
    const uint16_t* pool_bits = reinterpret_cast<const uint16_t*>(pool);
    for (int i = tid; i < kPoolBlocks * dim_pieces; i += kBlock) {
      const int b = i / dim_pieces;
      const int d = (i % dim_pieces) * 8;
      const int32_t block = block0 + b;
      __half* dst = p_hi + b * kResidentPoolLd + d;
      if (block < bound) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        CopyAsync16(dst, pool_bits + int64_t{block} * dim + d);
#else
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
            pool_bits + int64_t{block} * dim + d);
#endif
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      }
    }
  }

  for (int32_t tile = tile_begin; tile < tile_end; ++tile) {
    const int32_t first = row0 + tile * kResidentRows;
    const int32_t cta_rows = min(kResidentRows, row0 + chunk_rows - first);
    if (!dense) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> total[2];
      wmma::fill_fragment(total[0], 0.0f);
      wmma::fill_fragment(total[1], 0.0f);

      for (int32_t h = 0; h < heads; ++h) {
        for (int i = tid; i < kResidentRows * dim_pieces; i += kBlock) {
          const int r = i / dim_pieces;
          const int d = (i % dim_pieces) * 8;
          __half* dst = q_hi + r * kResidentPoolLd + d;
          if (r < cta_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            CopyAsync16(dst,
                        q_bits + (int64_t{first + r} * heads + h) * dim + d);
#else
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
                q_bits + (int64_t{first + r} * heads + h) * dim + d);
#endif
          } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
          }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        CommitAsync();
#endif
        if (h == 0) {
          PreloadTileCompleteMask64(p, mask, mask_rows, first, cta_rows, block0,
                                    bound, tid, complete_mask_s);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        WaitAsync();
#endif
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
        wmma::fill_fragment(acc[0], 0.0f);
        wmma::fill_fragment(acc[1], 0.0f);
        for (int32_t k0 = 0; k0 < dim; k0 += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
          wmma::load_matrix_sync(a, q_hi + row0_warp * kResidentPoolLd + k0,
                                 kResidentPoolLd);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int column = column0 + 16 * j;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>
                b;
            wmma::load_matrix_sync(b, p_hi + column * kResidentPoolLd + k0,
                                   kResidentPoolLd);
            wmma::mma_sync(acc[j], a, b, acc[j]);
          }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int e = 0; e < acc[j].num_elements; ++e) {
            total[j].x[e] += fmaxf(acc[j].x[e], 0.0f);
          }
        }
        __syncthreads();
      }

#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(
            totals + row0_warp * kPoolBlocks + column0 + 16 * j, total[j],
            kPoolBlocks, wmma::mem_row_major);
      }
      __syncthreads();
    } else {
      PreloadTileCompleteMask64(p, mask, mask_rows, first, cta_rows, block0,
                                bound, tid, complete_mask_s);
      __syncthreads();
    }

    for (int i = tid; i < cta_rows * kPoolBlocks; i += kBlock) {
      const int r = i / kPoolBlocks;
      const int b = i % kPoolBlocks;
      const int32_t block = block0 + b;
      if (block >= bound) continue;
      const int32_t row = first + r;
      float score = kHiddenScore;
      if (((complete_mask_s[r] >> b) & 1ull) != 0ull) {
        score = (dense ? 0.0f : totals[r * kPoolBlocks + b]) * p.scale;
      }
      scores[int64_t{row - row0} * p.max_blocks + block] = score;
    }
    if (tile + 1 < tile_end) {
      __syncthreads();
    }
  }
}

// Four consecutive pool values from pool[index] (index a multiple of 4) as
// FP32, in one load.
__device__ __forceinline__ float4 LoadFour(const float* pool, int64_t index) {
  return *reinterpret_cast<const float4*>(pool + index);
}
__device__ __forceinline__ float4 LoadFour(const __half* pool, int64_t index) {
  const uint2 raw = *reinterpret_cast<const uint2*>(pool + index);
  const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
  const float2 a = __half22float2(pairs[0]);
  const float2 b = __half22float2(pairs[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

// An order-preserving key of a score: larger scores have larger keys, -0
// and +0 the same one.
__device__ __forceinline__ uint32_t ScoreKey(float score) {
  const uint32_t bits = __float_as_uint(score + 0.0f);
  return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
}

// A step of one row (decode) scores and selects through groups of blocks:
// group t of kGroups holds the blocks t, t + kGroups, ... (`slots` of them, a
// power of two from 4 to 32: its blocks sample the whole row), and the score
// kernel leaves each group's keys (ScoreKey, 0 for a block that is no
// candidate) in descending order, a tie's lower block first, with the slot
// each came from. The selection then reads the head of each group, as far as
// the group's keys matter.
constexpr int kBaseGroups = 1024;
constexpr int kExtendedGroups = 2048;
constexpr int kMaxGroupSlots = 32;
// What the one-row score kernel takes: the heads it holds accumulators for,
// the pool rows a CTA scores at a time (a warp's lanes) and their width.
constexpr int kRowScoreHeads = 8;
constexpr int kRowScoreRows = 32;
constexpr int kRowScoreDim = 128;

bool ExtendedGroupsEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_QSA_INDEXER_256K_GROUPS");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

std::atomic<int> qsa_decode_fast{-1};

bool QsaDecodeFastEnabled() {
  const int forced = qsa_decode_fast.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_QSA_DECODE_FAST");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

std::atomic<int> qsa_select_stream{-1};

bool QsaSelectStreamEnabled() {
  const int forced = qsa_select_stream.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_QSA_SELECT_STREAM");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

std::atomic<int> qsa_score_resident{-1};

bool QsaScoreResidentEnabled() {
  const int forced = qsa_score_resident.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_QSA_SCORE_RESIDENT");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

std::atomic<int> qsa_score_head_resident{1};

bool QsaScoreHeadResidentEnabled() {
  return qsa_score_head_resident.load(std::memory_order_relaxed) != 0;
}

std::atomic<int> qsa_select_prefetch{1};

bool QsaSelectPrefetchEnabled() {
  return qsa_select_prefetch.load(std::memory_order_relaxed) != 0;
}

// Bytes of a group's slot record: 16-byte loads read it.
__host__ __device__ constexpr int32_t GroupOrderStride(int32_t slots) {
  return slots < 16 ? 16 : slots;
}

// Clang may retain loops despite the kernel's best-effort unroll hints, and
// reports the failed transformation at the kernel's declaration.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
// QsaScoreKernel for a step of one row. A CTA takes kRowScoreRows pool rows
// at a time, the slots [32 * round, 32 * round + 32) of the groups (round
// blockIdx.x, then every gridDim.x-th): its threads copy the rows into
// shared memory without waiting on them (a second buffer takes the next
// round's during the products); a warp per head, a lane per row, accumulates
// the head's products in the tiled product's order (the same scores to the
// bit), and the first warp sums the heads, sorts each group's keys across
// its lanes and writes them. Against the tiled kernel for eight query
// vectors: no thread idles through four staged barriers per tile, and the
// rows arrive at the rate memory delivers them. One of the CTAs also makes
// the step's ring and pool update (no launch of its own).
template <typename State, int32_t kGroups>
__global__ void __launch_bounds__(kBlock) QsaRowScoreKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t slots, const void* __restrict__ q,
    const void* __restrict__ k_new, State* ring, State* pool,
    const float* __restrict__ norm_weight, const float* __restrict__ cos,
    const float* __restrict__ sin, const int32_t* __restrict__ start_pos,
    const void* __restrict__ mask, const int32_t* __restrict__ mask_rows,
    uint32_t* __restrict__ keys, uint8_t* __restrict__ order) {
  // Elements of a 16-byte copy; a row's stride keeps the lanes' reads of
  // their rows on different banks.
  constexpr int kChunk = 16 / sizeof(State);
  constexpr int kStride = kRowScoreDim + kChunk;
  constexpr int kThreadsPerRow = kBlock / kRowScoreRows;
  __shared__ __align__(16) State rows_s[2][kRowScoreRows * kStride];
  __shared__ __align__(16) float q_s[kRowScoreHeads * kRowScoreDim];
  __shared__ __align__(16) uint32_t mask_s[2][kRowScoreRows * 4];
  __shared__ float relu_s[kBlock];
  __shared__ float old_ring[kLiteRtNvidiaQsaBlockTokens][kMaxIndexDim];
  __shared__ float pooled[kMaxIndexDim];
  __shared__ float scratch[32];
  static_assert(kRowScoreHeads * 32 == kBlock && kRowScoreRows == 32,
                "a warp per head, a lane per row");
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int32_t heads = p.index_heads;
  const int32_t dim = p.index_dim;
  const int32_t pos0 = max(start_pos[0], 0);
  const int32_t bound = min(
      max((pos0 + p.rows) / kLiteRtNvidiaQsaBlockTokens, 0), p.max_blocks);
  const bool dense = bound <= p.block_topk;
  const int32_t rounds = kGroups * slots / kRowScoreRows;
  int32_t round = static_cast<int32_t>(blockIdx.x);
  if (round >= rounds) return;

  if (!dense) {
    if (dim % 8 == 0) {
      for (int32_t i = tid * 8; i < kRowScoreHeads * dim; i += kBlock * 8) {
        float eight[8] = {};
        if (i < heads * dim) LoadEightAsFloat(q, p.q_type, i, eight);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          q_s[(i / dim) * kRowScoreDim + i % dim + j] = eight[j];
        }
      }
    } else {
      for (int32_t i = tid; i < kRowScoreHeads * dim; i += kBlock) {
        q_s[(i / dim) * kRowScoreDim + i % dim] =
            i < heads * dim ? LoadAsFloat(q, p.q_type, i) : 0.0f;
      }
    }
  }

  // The block of row `row` of a round, and its slot in its group.
  const auto block_of = [&](int32_t at_round, int row) {
    const int32_t s = at_round * kRowScoreRows + row;
    return (s % slots) * kGroups + s / slots;
  };
  const bool row0_interval = mask_rows != nullptr && mask_rows[2] != 0;
  const int32_t row0_lo = row0_interval ? mask_rows[0] : 0;
  const int32_t row0_hi = row0_interval ? mask_rows[1] : 0;

  // Starts the copies of a round's rows and of their mask entries.
  const auto fetch = [&](int32_t at_round, int buffer) {
    const int row = tid / kThreadsPerRow;
    const int part = tid % kThreadsPerRow;
    const int32_t block = block_of(at_round, row);
    if (block < bound) {
      if (!dense) {
        const State* from = pool + int64_t{block} * dim;
        State* to = &rows_s[buffer][row * kStride];
        for (int32_t c = part * kChunk; c < dim; c += kThreadsPerRow * kChunk) {
          CopyAsync16(to + c, from + c);
        }
      }
      if (part == 0 && !row0_interval) {
        if (p.mask_type == kLiteRtNvidiaQsaMaskBool) {
          CopyAsync4(&mask_s[buffer][row * 4],
                     static_cast<const uint8_t*>(mask) + int64_t{4} * block);
        } else {
          CopyAsync16(&mask_s[buffer][row * 4],
                      static_cast<const float*>(mask) + int64_t{4} * block);
        }
      }
    }
    CommitAsync();
  };

  // The step's ring and pool update, by the CTA that scores the block the
  // step may complete: before it copies that block's row, and when that is
  // not in its first round, behind the first round's copies (the update
  // then runs while they arrive).
  const int32_t completing =
      min(pos0 / kLiteRtNvidiaQsaBlockTokens, p.max_blocks - 1);
  const int32_t completing_round =
      ((completing % kGroups) * slots + completing / kGroups) / kRowScoreRows;
  const bool updates =
      completing_round % static_cast<int32_t>(gridDim.x) == round;
  const auto update = [&]() {
    UpdateRingAndPool(p, k_new, ring, pool, norm_weight, cos, sin, start_pos,
                      mask, mask_rows, LiteRtNvidiaQsaRows{}, 0, 0, 0, 0,
                      old_ring, pooled, scratch);
    __syncthreads();
  };
  if (updates && completing_round == round) update();
  fetch(round, 0);
  if (updates && completing_round != round) update();
  for (int buffer = 0;; buffer ^= 1) {
    const int32_t next = round + static_cast<int32_t>(gridDim.x);
    if (next < rounds) {
      fetch(next, buffer ^ 1);
      WaitAsyncButOne();
    } else {
      WaitAsync();
    }
    __syncthreads();
    // Warp h, a lane per row: head h's product with the row, in the tiled
    // product's order. When every block in this round is past `bound`, skip
    // both the dot products and the warp bitonic sort.
    const bool round_active = (round * kRowScoreRows) / slots < bound;
    if (!dense && round_active && tid / 32 < heads) {
      const State* row = &rows_s[buffer][lane * kStride];
      const float* q_head = &q_s[(tid / 32) * kRowScoreDim];
      float acc = 0.0f;
#pragma unroll 4
      for (int32_t d = 0; d < dim; d += 4) {
        const float4 k = LoadFour(row, d);
        const float4 qv = *reinterpret_cast<const float4*>(q_head + d);
        acc = fmaf(k.x, qv.x, acc);
        acc = fmaf(k.y, qv.y, acc);
        acc = fmaf(k.z, qv.z, acc);
        acc = fmaf(k.w, qv.w, acc);
      }
      relu_s[tid] = fmaxf(acc, 0.0f);
    }
    __syncthreads();
    if (tid < kRowScoreRows) {
      const int32_t s = round * kRowScoreRows + lane;
      const int32_t slot = s % slots;
      if (!round_active) {
        keys[s] = 0u;
        order[int64_t{s / slots} * GroupOrderStride(slots) + slot] =
            static_cast<uint8_t>(slot);
      } else {
        const int32_t block = slot * kGroups + s / slots;
        float sum = 0.0f;
        if (!dense) {
          for (int32_t h = 0; h < heads; ++h) sum += relu_s[h * 32 + lane];
        }
        const float score = sum * p.scale;
        const uint32_t* m = &mask_s[buffer][lane * 4];
        bool complete = false;
        if (block < bound) {
          if (row0_interval) {
            const int32_t base = 4 * block;
            complete = base >= row0_lo && base + 4 <= row0_hi;
          } else if (p.mask_type == kLiteRtNvidiaQsaMaskBool) {
            const uint32_t bytes = m[0];
            complete = (bytes & 0xFFu) != 0 && (bytes & 0xFF00u) != 0 &&
                       (bytes & 0xFF0000u) != 0 && (bytes & 0xFF000000u) != 0;
          } else {
            complete = (m[0] << 1) == 0 && (m[1] << 1) == 0 &&
                       (m[2] << 1) == 0 && (m[3] << 1) == 0;
          }
        }
        // Each group's keys in descending order over its lanes, a tie's lower
        // slot first (a bitonic network of `slots` lanes).
        uint32_t key = complete && score > kHiddenBelow ? ScoreKey(score) : 0u;
        uint32_t from_slot = static_cast<uint32_t>(slot);
#pragma unroll
        for (int size = 2; size <= kMaxGroupSlots; size <<= 1) {
          if (size > slots) break;
#pragma unroll
          for (int step = size / 2; step > 0; step >>= 1) {
            const int partner =
                step == size / 2 ? lane ^ (size - 1) : lane ^ step;
            const uint32_t other_key = __shfl_sync(0xffffffffu, key, partner);
            const uint32_t other_slot =
                __shfl_sync(0xffffffffu, from_slot, partner);
            const bool mine_first =
                key > other_key || (key == other_key && from_slot < other_slot);
            if ((lane < partner) != mine_first) {
              key = other_key;
              from_slot = other_slot;
            }
          }
        }
        keys[s] = key;
        order[int64_t{s / slots} * GroupOrderStride(slots) + slot] =
            static_cast<uint8_t>(from_slot);
      }
    }
    if (next >= rounds) break;
    __syncthreads();  // the buffer is free for the round after the next
    round = next;
  }
}
#pragma clang diagnostic pop

// Floor CTAs of the one-row score kernel; dynamically raised to 2 * SM count
// per device (cached once under relaxed capture mode so graph capture is safe).
constexpr int32_t kRowScoreCtas = 168;
constexpr int kMaxCachedDevices = 64;

int32_t RowScoreCtas() {
  static std::atomic<int> cached[kMaxCachedDevices] = {};
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 ||
      device >= kMaxCachedDevices) {
    static_cast<void>(cudaGetLastError());
    return kRowScoreCtas;
  }
  int value = cached[device].load(std::memory_order_acquire);
  if (value > 0) return value;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int sms = 0;
  const cudaError_t status =
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (swapped) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (status == cudaSuccess && sms > 0) {
    value = std::max(kRowScoreCtas, 2 * sms);
  } else {
    static_cast<void>(cudaGetLastError());
    value = kRowScoreCtas;
  }
  cached[device].store(value, std::memory_order_release);
  return value;
}

// ---------------------------------------------------------------------------
// The row model (LiteRtNvidiaLaunchQsaIndexerRows)
// ---------------------------------------------------------------------------

// Row r of the row model: its slot, its slot's committed tokens, the rows of
// the step before it on its path, and (linear chains) its slot's first row.
struct RowView {
  int32_t slot;
  int32_t context;
  int32_t rank;
  int32_t first;
};

__device__ __forceinline__ RowView ViewRow(const LiteRtNvidiaQsaRows& model,
                                           int32_t r) {
  RowView view;
  view.slot = SlotOf(model, r);
  view.context = max(model.context_len[r], 0);
  if (model.ancestors != nullptr) {
    view.first = -1;
    view.rank = __popcll(model.ancestors[r] & ~(uint64_t{1} << r));
  } else {
    int32_t first = r;
    while (!FirstOfSlot(model, first)) --first;
    view.first = first;
    view.rank = r - first;
  }
  return view;
}

// The row of the step at path position `rank` (< view.rank + 1) of row r.
__device__ __forceinline__ int32_t PathRow(const LiteRtNvidiaQsaRows& model,
                                           const RowView& view, int32_t r,
                                           int32_t rank) {
  if (model.ancestors == nullptr) return view.first + rank;
  uint64_t bits = model.ancestors[r] | (uint64_t{1} << r);
  for (int32_t i = 0; i < rank; ++i) bits &= bits - 1;
  return __ffsll(static_cast<long long>(bits)) - 1;
}

// The blocks below a row's position that its path completes (those from its
// slot's context on): a CTA per block and row pools the four keys (the
// slot's ring before the context, the path's rows after), as the pool would
// hold them, and scores it. Also writes each row's bound (the blocks complete
// at its position).
template <typename State>
__global__ void __launch_bounds__(kBlock) QsaRowsPathKernel(
    LiteRtNvidiaQsaIndexerParams p, LiteRtNvidiaQsaRows model,
    int64_t ring_stride, const void* __restrict__ q,
    const void* __restrict__ k_new, const State* __restrict__ ring,
    const float* __restrict__ norm_weight, const float* __restrict__ cos,
    const float* __restrict__ sin, float* __restrict__ scores,
    int32_t* __restrict__ bounds) {
  __shared__ float pooled[kMaxIndexDim];
  __shared__ float head_sums[kMaxIndexHeads];
  __shared__ float scratch[32];
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const RowView view = ViewRow(model, r);
  const int32_t position = view.context + view.rank;
  const int32_t bound =
      min((position + 1) / kLiteRtNvidiaQsaBlockTokens, p.max_blocks);
  if (blockIdx.x == 0 && threadIdx.x == 0) bounds[r] = bound;
  const int32_t block =
      view.context / kLiteRtNvidiaQsaBlockTokens + static_cast<int32_t>(blockIdx.x);
  if (block >= bound) return;
  float* out = scores + int64_t{r} * p.max_blocks + block;
  if (bound <= p.block_topk) {
    if (threadIdx.x == 0) *out = 0.0f;
    return;
  }
  const int32_t dim = p.index_dim;
  const State* slot_ring = ring + view.slot * ring_stride;
  float square = 0.0f;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float sum = 0.0f;
    for (int t = 0; t < kLiteRtNvidiaQsaBlockTokens; ++t) {
      const int32_t token = block * kLiteRtNvidiaQsaBlockTokens + t;
      sum += token < view.context
                 ? ToFloat(slot_ring[int64_t{t} * dim + d])
                 : LoadAsFloat(k_new, p.q_type,
                               int64_t{PathRow(model, view, r,
                                               token - view.context)} *
                                       dim +
                                   d);
    }
    const float mean = sum * (1.0f / kLiteRtNvidiaQsaBlockTokens);
    pooled[d] = mean;
    square += mean * mean;
  }
  const float total = BlockReduceSum(square, scratch);
  const float inv_rms =
      rsqrtf(total * (1.0f / static_cast<float>(dim)) + p.rms_norm_eps);
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    pooled[d] = pooled[d] * inv_rms * norm_weight[d];
  }
  __syncthreads();
  // Rotated and rounded as the pool holds a block (QsaPoolUpdateKernel).
  const int32_t half = p.rotary_dim / 2;
  const float* c = cos + int64_t{block} * p.rotary_dim;
  const float* s = sin + int64_t{block} * p.rotary_dim;
  float rotated[kMaxIndexDim / kBlock + 1];
  int n = 0;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x, ++n) {
    float value = pooled[d];
    if (d < p.rotary_dim) {
      const float partner = d < half ? -pooled[d + half] : pooled[d - half];
      value = value * c[d] + partner * s[d];
    }
    State held;
    StoreFromFloat(value, &held);
    rotated[n] = ToFloat(held);
  }
  __syncthreads();
  n = 0;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x, ++n) {
    pooled[d] = rotated[n];
  }
  __syncthreads();
  // A warp per head: relu(q_h . block), summed in head order.
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  for (int32_t h = warp; h < p.index_heads; h += kBlock / 32) {
    float dot = 0.0f;
    for (int32_t d = lane; d < dim; d += 32) {
      dot += LoadAsFloat(q, p.q_type,
                         (int64_t{r} * p.index_heads + h) * dim + d) *
             pooled[d];
    }
    dot = WarpSum(dot);
    if (lane == 0) head_sums[h] = fmaxf(dot, 0.0f);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int32_t h = 0; h < p.index_heads; ++h) sum += head_sums[h];
    *out = sum * p.scale;
  }
}

// The slot's pooled blocks below its context: the tiled product of
// QsaScoreKernel over groups of up to group_rows consecutive rows of one
// slot (a CTA per group start: its row's offset from the slot's first row a
// multiple of group_rows).
template <typename State>
__global__ void __launch_bounds__(kBlock) QsaRowsScoreKernel(
    LiteRtNvidiaQsaIndexerParams p, LiteRtNvidiaQsaRows model,
    int64_t pool_stride, int32_t group_rows, const void* __restrict__ q,
    const State* __restrict__ pool, float* __restrict__ scores) {
  __shared__ __align__(16) float shared[2 * kTileDims *
                                        (kTileVectors + kTilePad)];
  float (*products)[kTileBlocks] =
      reinterpret_cast<float (*)[kTileBlocks]>(shared);
  const int32_t first = static_cast<int32_t>(blockIdx.y);
  int32_t slot_first = first;
  while (!FirstOfSlot(model, slot_first)) --slot_first;
  if ((first - slot_first) % group_rows != 0) return;
  int32_t rows = 1;
  while (rows < group_rows && first + rows < p.rows &&
         !FirstOfSlot(model, first + rows)) {
    ++rows;
  }
  // The rows of a slot share its context; the largest bounds the tiles.
  int32_t committed = 0;
  for (int32_t r = 0; r < rows; ++r) {
    committed = max(committed,
                    min(max(model.context_len[first + r], 0) /
                            kLiteRtNvidiaQsaBlockTokens,
                        p.max_blocks));
  }
  const int32_t block0 = static_cast<int32_t>(blockIdx.x) * kTileBlocks;
  if (block0 >= committed) return;
  const int32_t heads = p.index_heads;
  const State* slot_pool = pool + SlotOf(model, first) * pool_stride;
  // Dense when a row has no more blocks than it selects: every score 0.
  bool any_sparse = false;
  for (int32_t r = 0; r < rows; ++r) {
    const RowView view = ViewRow(model, first + r);
    any_sparse |= min((view.context + view.rank + 1) /
                          kLiteRtNvidiaQsaBlockTokens,
                      p.max_blocks) > p.block_topk;
  }
  if (any_sparse) {
    TileReluProducts<State>(p, q, int64_t{first} * heads, rows * heads,
                            slot_pool, block0, committed, shared);
  }
  for (int i = threadIdx.x; i < rows * kTileBlocks; i += kBlock) {
    const int r = i / kTileBlocks;
    const int b = i % kTileBlocks;
    const int32_t block = block0 + b;
    const RowView view = ViewRow(model, first + r);
    const int32_t row_committed =
        min(view.context / kLiteRtNvidiaQsaBlockTokens, p.max_blocks);
    if (block >= row_committed) continue;
    const bool dense = min((view.context + view.rank + 1) /
                               kLiteRtNvidiaQsaBlockTokens,
                           p.max_blocks) <= p.block_topk;
    float sum = 0.0f;
    if (!dense) {
      for (int32_t h = 0; h < heads; ++h) sum += products[r * heads + h][b];
    }
    scores[int64_t{first + r} * p.max_blocks + block] = sum * p.scale;
  }
}

// Exclusive prefix sum over the CTA, in thread order; `total` gets the sum.
// Int is int32_t or uint32_t (counts packed into the halves of a word).
template <typename Int>
__device__ Int BlockExclusiveScan(Int value, Int* warp_sums, Int* total) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  Int inclusive = value;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const Int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) inclusive += other;
  }
  __syncthreads();
  if (lane == 31) warp_sums[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    const int warps = blockDim.x / 32;
    Int sum = lane < warps ? warp_sums[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const Int other = __shfl_up_sync(0xffffffffu, sum, offset);
      if (lane >= offset) sum += other;
    }
    if (lane < warps) warp_sums[lane] = sum;  // inclusive over warps
  }
  __syncthreads();
  const Int before = warp == 0 ? 0 : warp_sums[warp - 1];
  *total = warp_sums[blockDim.x / 32 - 1];
  return before + inclusive - value;
}

// A row's top blocks by radix selection of the k-th largest key (four passes
// of eight bits), then their indices in ascending order: every block above
// the threshold and the lowest-indexed ones equal to it.
__global__ void __launch_bounds__(kSelectThreads) QsaSelectKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0,
    const int32_t* __restrict__ start_pos, const int32_t* __restrict__ bounds,
    const float* __restrict__ scores, int32_t* __restrict__ topk) {
  __shared__ int32_t histogram[256];
  __shared__ int32_t warp_sums[32];
  __shared__ int32_t shared_digit;
  __shared__ int32_t shared_remaining;
  const int32_t row = row0 + static_cast<int32_t>(blockIdx.x);
  // The row model's rows have bounds of their own.
  const int32_t bound =
      bounds != nullptr
          ? bounds[row]
          : min(max((max(start_pos[0], 0) + p.rows) /
                        kLiteRtNvidiaQsaBlockTokens,
                    0),
                p.max_blocks);
  const float* s = scores + int64_t{blockIdx.x} * p.max_blocks;
  int32_t* out = topk + int64_t{row} * p.block_topk;

  int32_t valid_local = 0;
  for (int32_t b = threadIdx.x; b < bound; b += blockDim.x) {
    valid_local += s[b] > kHiddenBelow ? 1 : 0;
  }
  int32_t valid = 0;
  BlockExclusiveScan(valid_local, warp_sums, &valid);
  const int32_t target = min(valid, p.block_topk);

  uint32_t prefix = 0;
  uint32_t prefix_mask = 0;
  int32_t remaining = target;  // keys equal to the threshold still to take
  if (target > 0) {
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = threadIdx.x; i < 256; i += blockDim.x) histogram[i] = 0;
      __syncthreads();
      // Whole warps step together so the ballot sees all their lanes.
      for (int32_t base = 0; base < bound; base += blockDim.x) {
        const int32_t b = base + static_cast<int32_t>(threadIdx.x);
        const float score = b < bound ? s[b] : kHiddenScore;
        const uint32_t key = ScoreKey(score);
        const bool counted =
            score > kHiddenBelow && (key & prefix_mask) == prefix;
        const uint32_t digit = (key >> shift) & 0xFFu;
        // One shared atomic per distinct digit of the warp: the scores of a
        // row crowd into few digits.
        const uint32_t active = __ballot_sync(0xffffffffu, counted);
        if (counted) {
          const uint32_t same = __match_any_sync(active, digit);
          if (static_cast<int>(threadIdx.x % 32) == __ffs(same) - 1) {
            atomicAdd(&histogram[digit], __popc(same));
          }
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int32_t above = 0;
        int32_t digit = 255;
        for (; digit > 0; --digit) {
          if (above + histogram[digit] >= remaining) break;
          above += histogram[digit];
        }
        shared_digit = digit;
        shared_remaining = remaining - above;
      }
      __syncthreads();
      prefix |= static_cast<uint32_t>(shared_digit) << shift;
      prefix_mask |= 0xFFu << shift;
      remaining = shared_remaining;
      __syncthreads();
    }
  }
  const uint32_t threshold = prefix;

  // Contiguous runs of blocks per thread keep the output in block order.
  const int32_t per = (bound + kSelectThreads - 1) / kSelectThreads;
  const int32_t lo = min(bound, static_cast<int32_t>(threadIdx.x) * per);
  const int32_t hi = min(bound, lo + per);
  int32_t above = 0;
  int32_t equal = 0;
  if (target > 0) {
    for (int32_t b = lo; b < hi; ++b) {
      const float score = s[b];
      if (score <= kHiddenBelow || !(score == score)) continue;
      const uint32_t key = ScoreKey(score);
      above += key > threshold ? 1 : 0;
      equal += key == threshold ? 1 : 0;
    }
  }
  int32_t unused = 0;
  const int32_t equal_before = BlockExclusiveScan(equal, warp_sums, &unused);
  const int32_t take_equal =
      min(max(remaining - equal_before, 0), equal);
  int32_t offset = BlockExclusiveScan(above + take_equal, warp_sums, &unused);
  if (target > 0) {
    int32_t equal_left = take_equal;
    for (int32_t b = lo; b < hi; ++b) {
      const float score = s[b];
      if (score <= kHiddenBelow || !(score == score)) continue;
      const uint32_t key = ScoreKey(score);
      if (key > threshold || (key == threshold && equal_left > 0)) {
        if (key == threshold) --equal_left;
        out[offset++] = b;
      }
    }
  }
  for (int32_t i = target + threadIdx.x; i < p.block_topk; i += blockDim.x) {
    out[i] = -1;
  }
}

// Sums three counts (each at most 32768 over the CTA) over the CTA, for every
// thread, behind one barrier; `sums` holds 128 ints (alternate calls use
// alternate halves, so the barrier also separates a call's writes from the
// reads of the call before).
__device__ __forceinline__ void BlockSumThreeAlternating(int32_t* a,
                                                         int32_t* b,
                                                         int32_t* c,
                                                         int32_t* sums,
                                                         int parity) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  // A warp's counts stay below 65536: two share a word.
  const uint32_t ab = __reduce_add_sync(
      0xffffffffu,
      static_cast<uint32_t>(*a) | (static_cast<uint32_t>(*b) << 16));
  const uint32_t cc =
      __reduce_add_sync(0xffffffffu, static_cast<uint32_t>(*c));
  int32_t* half = sums + parity * 64;
  if (lane == 0) {
    half[warp] = static_cast<int32_t>(ab);
    half[32 + warp] = static_cast<int32_t>(cc);
  }
  __syncthreads();
  const bool mine = lane < static_cast<int>(blockDim.x / 32);
  const uint32_t ab_lane = mine ? static_cast<uint32_t>(half[lane]) : 0u;
  const uint32_t c_lane = mine ? static_cast<uint32_t>(half[32 + lane]) : 0u;
  *a = static_cast<int32_t>(__reduce_add_sync(0xffffffffu, ab_lane & 0xFFFFu));
  *b = static_cast<int32_t>(__reduce_add_sync(0xffffffffu, ab_lane >> 16));
  *c = static_cast<int32_t>(__reduce_add_sync(0xffffffffu, c_lane));
}

// Sums three 32-bit counts over a CTA of at most 512 threads (16 warps),
// behind one barrier; `sums` holds 128 ints (alternate halves of 64 ints
// separate consecutive calls).
__device__ __forceinline__ void BlockSumThree32(int32_t* a, int32_t* b,
                                                int32_t* c, int32_t* sums,
                                                int parity) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int warps = static_cast<int>(blockDim.x) / 32;
  const int32_t sa = __reduce_add_sync(0xffffffffu, *a);
  const int32_t sb = __reduce_add_sync(0xffffffffu, *b);
  const int32_t sc = __reduce_add_sync(0xffffffffu, *c);
  int32_t* half = sums + parity * 64;
  if (lane == 0) {
    half[warp] = sa;
    half[16 + warp] = sb;
    half[32 + warp] = sc;
  }
  __syncthreads();
  const bool mine = lane < warps;
  *a = __reduce_add_sync(0xffffffffu, mine ? half[lane] : 0);
  *b = __reduce_add_sync(0xffffffffu, mine ? half[16 + lane] : 0);
  *c = __reduce_add_sync(0xffffffffu, mine ? half[32 + lane] : 0);
}

// QsaSelectKernel for rows of at most kKeys blocks per thread, with the
// row's scores held in registers: the k-th largest key two bits at a time
// (16 counting passes over the registers behind one barrier each, no
// shared-memory histogram whose atomics the scores of a row crowd into a few
// bins), then the indices in ascending order from contiguous runs per
// thread. Long rows select in two stages: first each chunk of `chunk` blocks
// (blockIdx.y) its own block_topk best into `list` (padded with -1), then
// the row's best among those candidates (`list` of list_len per row, in
// block order). A block a chunk leaves out cannot be among the row's best:
// block_topk blocks of its chunk beat it.
// A thread reads the first kKeys keys of its run (SelectRun), so a launch
// gives a CTA at most kKeys keys per thread: the blocks of a row or a chunk,
// or the candidates of a list (qsa_select_plan.h).
template <bool kCond, typename TTrue, typename TFalse>
struct ScanType {
  using Type = TTrue;
};
template <typename TTrue, typename TFalse>
struct ScanType<false, TTrue, TFalse> {
  using Type = TFalse;
};

template <int kKeys, bool kList, bool kFast = false>
__global__ void __launch_bounds__(kSelectThreads) QsaSelectInRegistersKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0,
    const int32_t* __restrict__ start_pos, const int32_t* __restrict__ bounds,
    int32_t chunk, const int32_t* __restrict__ list, int32_t list_len,
    const float* __restrict__ scores, int32_t* __restrict__ topk) {
  __shared__ uint32_t warp_low[32];
  __shared__ uint32_t warp_high[32];
  __shared__ uint32_t warp_least[32];
  __shared__ int32_t sums[128];
  __shared__ typename ScanType<kFast, uint32_t, int32_t>::Type warp_sums[32];
  const int32_t row = row0 + static_cast<int32_t>(blockIdx.x);
  // The row model's rows have bounds of their own.
  const int32_t bound =
      bounds != nullptr
          ? bounds[row]
          : min(max((max(start_pos[0], 0) + p.rows) /
                        kLiteRtNvidiaQsaBlockTokens,
                    0),
                p.max_blocks);
  const float* s = scores + int64_t{blockIdx.x} * p.max_blocks;
  // The candidates: blocks [lo, lo + count), or the list's.
  const int32_t* candidates =
      kList ? list + int64_t{blockIdx.x} * list_len : nullptr;
  int32_t lo = 0;
  int32_t count = bound;
  int32_t* out = topk + int64_t{row} * p.block_topk;
  if (chunk > 0) {
    lo = min(static_cast<int32_t>(blockIdx.y) * chunk, bound);
    count = min(chunk, bound - lo);
    out = topk + (int64_t{blockIdx.x} * gridDim.y + blockIdx.y) * p.block_topk;
  } else if (kList) {
    count = list_len;
  }
  // Runs of a multiple of 4 blocks, so that a run starts 16-byte aligned.
  const int32_t per = SelectRun(count, static_cast<int32_t>(blockDim.x));
  const int32_t first = static_cast<int32_t>(threadIdx.x) * per;
  const auto block_of = [&](int32_t i) {
    return kList ? candidates[i] : lo + i;
  };
  // Key 0 marks a block that is no candidate (every candidate's key is
  // above it).
  uint32_t key[kKeys];
  uint32_t most = 0;
  uint32_t least = 0xFFFFFFFFu;
  int32_t valid_local = 0;
#pragma unroll
  for (int j = 0; j < kKeys; j += 4) {
    const int32_t i = first + j;
    float4 four = make_float4(kHiddenScore, kHiddenScore, kHiddenScore,
                              kHiddenScore);
    if (kList) {
      if (kFast && j < per && i + 3 < count && list_len % 4 == 0) {
        const int4 ids = *reinterpret_cast<const int4*>(candidates + i);
        if (ids.x >= 0) four.x = s[ids.x];
        if (ids.y >= 0) four.y = s[ids.y];
        if (ids.z >= 0) four.z = s[ids.z];
        if (ids.w >= 0) four.w = s[ids.w];
      } else {
        float values[4] = {kHiddenScore, kHiddenScore, kHiddenScore,
                           kHiddenScore};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (j + e < per && i + e < count) {
            const int32_t b = candidates[i + e];
            if (b >= 0) values[e] = s[b];
          }
        }
        four = make_float4(values[0], values[1], values[2], values[3]);
      }
    } else if (j < per && i + 3 < count && p.max_blocks % 4 == 0 &&
               lo % 4 == 0) {
      four = *reinterpret_cast<const float4*>(s + lo + i);
    } else if (j < per && i < count) {
      four.x = s[lo + i];
      if (i + 1 < count) four.y = s[lo + i + 1];
      if (i + 2 < count) four.z = s[lo + i + 2];
      if (i + 3 < count) four.w = s[lo + i + 3];
    }
    const float values[4] = {four.x, four.y, four.z, four.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const bool valid = values[e] > kHiddenBelow;
      const uint32_t k = valid ? ScoreKey(values[e]) : 0u;
      key[j + e] = k;
      if constexpr (kFast) {
        most = max(most, k);
        if (valid) least = min(least, k);
      }
      valid_local += valid ? 1 : 0;
    }
  }
  int32_t target = 0;
  uint32_t threshold = 0;
  if constexpr (kFast) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warps = static_cast<int>(blockDim.x) / 32;
    uint32_t sorted = most;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
      for (int step = size / 2; step > 0; step >>= 1) {
        const int partner = step == size / 2 ? lane ^ (size - 1) : lane ^ step;
        const uint32_t other = __shfl_sync(0xffffffffu, sorted, partner);
        sorted = lane < partner ? max(sorted, other) : min(sorted, other);
      }
    }
    const int32_t rank = (p.block_topk + warps - 1) / warps;
    {
      const uint32_t warp_bound =
          rank <= 32 ? __shfl_sync(0xffffffffu, sorted, rank - 1) : 0u;
      const uint32_t warp_most = __shfl_sync(0xffffffffu, sorted, 0);
      const uint32_t warp_min = __reduce_min_sync(0xffffffffu, least);
      if (lane == 0) {
        warp_low[warp] = warp_bound;
        warp_high[warp] = warp_most;
        warp_least[warp] = warp_min;
      }
    }
    __syncthreads();
    const bool has_warp = lane < warps;
    const uint32_t low =
        __reduce_min_sync(0xffffffffu, has_warp ? warp_low[lane] : 0xFFFFFFFFu);
    const uint32_t high =
        __reduce_max_sync(0xffffffffu, has_warp ? warp_high[lane] : 0u);
    least = __reduce_min_sync(0xffffffffu,
                              has_warp ? warp_least[lane] : 0xFFFFFFFFu);

    int32_t above = 0;
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
      above += key[j] > low ? 1 : 0;
    }
    int32_t valid = valid_local;
    int32_t unused_b = 0;
    BlockSumThreeAlternating(&above, &unused_b, &valid, sums, 0);
    target = min(valid, p.block_topk);
    threshold = low;
    if (above > target) {
      const uint32_t floor = max(low + 1u, least);
      const uint32_t differ = floor ^ high;
      threshold = high;
      if (differ != 0) {
        int bit = (31 - __clz(static_cast<int>(differ))) & ~1;
        threshold = bit == 30 ? 0u : (high & ~((uint32_t{4} << bit) - 1u));
        int parity = 1;
        for (; bit >= 0; bit -= 2) {
          const uint32_t c1 = threshold | (1u << bit);
          const uint32_t c2 = threshold | (2u << bit);
          const uint32_t c3 = threshold | (3u << bit);
          int32_t n1 = 0;
          int32_t n2 = 0;
          int32_t n3 = 0;
#pragma unroll
          for (int j = 0; j < kKeys; ++j) {
            n1 += key[j] >= c1 ? 1 : 0;
            n2 += key[j] >= c2 ? 1 : 0;
            n3 += key[j] >= c3 ? 1 : 0;
          }
          BlockSumThreeAlternating(&n1, &n2, &n3, sums, parity);
          parity ^= 1;
          int32_t reached = -1;
          if (n3 >= target) {
            threshold = c3;
            reached = n3;
          } else if (n2 >= target) {
            threshold = c2;
            reached = n2;
          } else if (n1 >= target) {
            threshold = c1;
            reached = n1;
          }
          if (reached == target) break;
        }
      }
    }
  } else {
    int32_t valid = valid_local;
    int32_t unused_a = 0;
    int32_t unused_b = 0;
    BlockSumThreeAlternating(&unused_a, &unused_b, &valid, sums, 0);
    target = min(valid, p.block_topk);
    int parity = 1;
    if (target > 0) {
      for (int bit = 30; bit >= 0; bit -= 2) {
        // count(key >= threshold | d << bit) for d = 1, 2, 3: two packed sums.
        const uint32_t c1 = threshold | (1u << bit);
        const uint32_t c2 = threshold | (2u << bit);
        const uint32_t c3 = threshold | (3u << bit);
        int32_t n1 = 0;
        int32_t n2 = 0;
        int32_t n3 = 0;
#pragma unroll
        for (int j = 0; j < kKeys; ++j) {
          n1 += key[j] >= c1 ? 1 : 0;
          n2 += key[j] >= c2 ? 1 : 0;
          n3 += key[j] >= c3 ? 1 : 0;
        }
        BlockSumThreeAlternating(&n1, &n2, &n3, sums, parity);
        parity ^= 1;
        threshold = n3 >= target   ? c3
                    : n2 >= target ? c2
                    : n1 >= target ? c1
                                   : threshold;
      }
    }
  }
  int32_t above = 0;
  int32_t equal = 0;
  if (target > 0) {
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
      above += key[j] > threshold ? 1 : 0;
      if constexpr (kFast) {
        equal += (key[j] == threshold && key[j] != 0u) ? 1 : 0;
      } else {
        equal += key[j] == threshold ? 1 : 0;
      }
    }
  }
  int32_t offset = 0;
  int32_t equal_left = 0;
  if constexpr (kFast) {
    uint32_t totals = 0;
    const uint32_t counts = static_cast<uint32_t>(above) |
                            (static_cast<uint32_t>(equal) << 16);
    const uint32_t before = BlockExclusiveScan(counts, warp_sums, &totals);
    const int32_t remaining = target - static_cast<int32_t>(totals & 0xFFFFu);
    const int32_t equal_before = static_cast<int32_t>(before >> 16);
    offset = static_cast<int32_t>(before & 0xFFFFu) +
             min(equal_before, remaining);
    equal_left = min(max(remaining - equal_before, 0), equal);
  } else {
    int32_t above_total = 0;
    BlockExclusiveScan(above, warp_sums, &above_total);
    int32_t unused = 0;
    const int32_t equal_before = BlockExclusiveScan(equal, warp_sums, &unused);
    const int32_t remaining = target - above_total;
    const int32_t take_equal = min(max(remaining - equal_before, 0), equal);
    offset = BlockExclusiveScan(above + take_equal, warp_sums, &unused);
    equal_left = take_equal;
  }
  if (target > 0) {
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
      const bool taken =
          key[j] > threshold ||
          (key[j] == threshold && (!kFast || key[j] != 0u) && equal_left > 0);
      if (key[j] == threshold && taken) --equal_left;
      if (taken) out[offset++] = block_of(first + j);
    }
  }
  for (int32_t i = target + threadIdx.x; i < p.block_topk; i += blockDim.x) {
    out[i] = -1;
  }
}

// Candidates the row selection gathers for its counting passes, and how many
// of them a thread then holds.
constexpr int kCompactKeys = 2048;
constexpr int kWorkerKeys = 8;

// A row's top blocks in one CTA, for rows of at most kKeys blocks per
// thread. Thread t holds the keys of the blocks j * threads + t, so that a
// thread's keys sample the whole row and a warp's ballot over key j is a
// word of the row's bitmap. Three steps, each cheap in the usual case:
//  1. A lower bound of the k-th largest key without counting passes: the
//     warps' r-th largest thread maximum, r * warps >= k (at least k keys
//     reach the smallest of them). The keys above it are few.
//  2. The k-th largest key among those: none to find when they are at most
//     k (ties at the bound fill the rest); else they are gathered in shared
//     memory, a few warps count them two bits a pass from the first bit the
//     bound and the largest key differ in, and the passes stop once a
//     threshold has exactly k keys at or above it. (More candidates than
//     kCompactKeys: the passes count every thread's keys.)
//  3. The bitmaps of the keys above and at the threshold, a ballot a word;
//     one scan over their counts places every block in ascending order, the
//     lowest blocks of those at the threshold first.
template <int kKeys>
__global__ void __launch_bounds__(kSelectThreads) QsaSelectRowKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0,
    const int32_t* __restrict__ start_pos, const int32_t* __restrict__ bounds,
    const float* __restrict__ scores, int32_t* __restrict__ topk) {
  static_assert(kKeys * kSelectThreads <= 32768, "counts share a word");
  constexpr int kWordsPerThread = (kKeys + 31) / 32;
  __shared__ uint32_t above_map[kKeys * (kSelectThreads / 32)];
  __shared__ uint32_t equal_map[kKeys * (kSelectThreads / 32)];
  __shared__ uint32_t compact[kCompactKeys];
  __shared__ uint32_t warp_low[32];
  __shared__ uint32_t warp_high[32];
  __shared__ uint32_t warp_least[32];
  __shared__ int32_t sums[128];
  __shared__ uint32_t warp_sums[32];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int threads = blockDim.x;
  const int warps = threads / 32;
  const int32_t row = row0 + static_cast<int32_t>(blockIdx.x);
  // The row model's rows have bounds of their own.
  const int32_t bound =
      bounds != nullptr
          ? bounds[row]
          : min(max((max(start_pos[0], 0) + p.rows) /
                        kLiteRtNvidiaQsaBlockTokens,
                    0),
                p.max_blocks);
  const float* s = scores + int64_t{blockIdx.x} * p.max_blocks;
  int32_t* out = topk + int64_t{row} * p.block_topk;

  // Key 0 marks a block that is no candidate (every candidate's key is
  // above it).
  uint32_t key[kKeys];
  uint32_t most = 0;
  uint32_t least = 0xFFFFFFFFu;
  int32_t valid = 0;
  // Every load before the first use: a warp runs in order, and a load
  // between uses would be waited for.
  float held[kKeys];
#pragma unroll
  for (int j = 0; j < kKeys; ++j) {
    held[j] = s[min(j * threads + tid, p.max_blocks - 1)];
  }
#pragma unroll
  for (int j = 0; j < kKeys; ++j) {
    const float score = j * threads + tid < bound ? held[j] : kHiddenScore;
    const bool candidate = score > kHiddenBelow;
    key[j] = candidate ? ScoreKey(score) : 0u;
    most = max(most, key[j]);
    if (candidate) least = min(least, key[j]);
    valid += candidate ? 1 : 0;
  }

  // The warp's thread maxima in descending lane order (a bitonic network).
  uint32_t sorted = most;
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
    for (int step = size / 2; step > 0; step >>= 1) {
      const int partner = step == size / 2 ? lane ^ (size - 1) : lane ^ step;
      const uint32_t other = __shfl_sync(0xffffffffu, sorted, partner);
      sorted = lane < partner ? max(sorted, other) : min(sorted, other);
    }
  }
  const int32_t rank = (p.block_topk + warps - 1) / warps;
  {
    const uint32_t warp_bound =
        rank <= 32 ? __shfl_sync(0xffffffffu, sorted, rank - 1) : 0u;
    const uint32_t warp_most = __shfl_sync(0xffffffffu, sorted, 0);
    const uint32_t warp_min = __reduce_min_sync(0xffffffffu, least);
    if (lane == 0) {
      warp_low[warp] = warp_bound;
      warp_high[warp] = warp_most;
      warp_least[warp] = warp_min;
    }
  }
  __syncthreads();
  const bool has_warp = lane < warps;
  const uint32_t low = __reduce_min_sync(
      0xffffffffu, has_warp ? warp_low[lane] : 0xFFFFFFFFu);
  const uint32_t high =
      __reduce_max_sync(0xffffffffu, has_warp ? warp_high[lane] : 0u);
  least = __reduce_min_sync(0xffffffffu,
                            has_warp ? warp_least[lane] : 0xFFFFFFFFu);

  int32_t above_local = 0;
  int32_t above = 0;
  int32_t equal = 0;
#pragma unroll
  for (int j = 0; j < kKeys; ++j) {
    above_local += key[j] > low ? 1 : 0;
    equal += key[j] == low ? 1 : 0;
  }
  above = above_local;
  BlockSumThreeAlternating(&above, &equal, &valid, sums, 0);
  const int32_t target = min(valid, p.block_topk);

  // At most `target` keys above the bound: the bound is the threshold.
  uint32_t threshold = low;
  if (above > target) {
    const bool compacted =
        above <= min(kCompactKeys, threads * kWorkerKeys / 2);
    uint32_t gathered[kWorkerKeys];
    if (compacted) {
      uint32_t unused = 0;
      uint32_t at = BlockExclusiveScan(static_cast<uint32_t>(above_local),
                                       warp_sums, &unused);
#pragma unroll
      for (int j = 0; j < kKeys; ++j) {
        if (key[j] > low) compact[at++] = key[j];
      }
      __syncthreads();
      // Candidate i * workers + t to thread t: a warp's loads fall on
      // different banks.
      const int32_t workers = (above + kWorkerKeys - 1) / kWorkerKeys;
#pragma unroll
      for (int i = 0; i < kWorkerKeys; ++i) {
        const int32_t index = i * workers + tid;
        gathered[i] = tid < workers && index < above ? compact[index] : 0u;
      }
    }
    // The threshold lies in [floor, high]: their common leading bits stay.
    const uint32_t floor = max(low + 1u, least);
    const uint32_t differ = floor ^ high;
    threshold = high;
    if (differ != 0) {
      int bit = (31 - __clz(static_cast<int>(differ))) & ~1;
      threshold = high & ~((uint32_t{4} << bit) - 1u);
      int parity = 1;
      for (; bit >= 0; bit -= 2) {
        // count(key >= threshold | d << bit) for d = 1, 2, 3.
        const uint32_t c1 = threshold | (1u << bit);
        const uint32_t c2 = threshold | (2u << bit);
        const uint32_t c3 = threshold | (3u << bit);
        int32_t n1 = 0;
        int32_t n2 = 0;
        int32_t n3 = 0;
        if (compacted) {
#pragma unroll
          for (int i = 0; i < kWorkerKeys; ++i) {
            n1 += gathered[i] >= c1 ? 1 : 0;
            n2 += gathered[i] >= c2 ? 1 : 0;
            n3 += gathered[i] >= c3 ? 1 : 0;
          }
        } else {
#pragma unroll
          for (int j = 0; j < kKeys; ++j) {
            n1 += key[j] >= c1 ? 1 : 0;
            n2 += key[j] >= c2 ? 1 : 0;
            n3 += key[j] >= c3 ? 1 : 0;
          }
        }
        BlockSumThreeAlternating(&n1, &n2, &n3, sums, parity);
        parity ^= 1;
        int32_t reached = -1;
        if (n3 >= target) {
          threshold = c3;
          reached = n3;
        } else if (n2 >= target) {
          threshold = c2;
          reached = n2;
        } else if (n1 >= target) {
          threshold = c1;
          reached = n1;
        }
        // Exactly the keys to take are at or above the threshold.
        if (reached == target) break;
      }
    }
  }

  // Block j * threads + t is bit `lane` of word j * warps + warp.
#pragma unroll
  for (int j = 0; j < kKeys; ++j) {
    const uint32_t above_bits =
        __ballot_sync(0xffffffffu, key[j] > threshold);
    const uint32_t equal_bits =
        __ballot_sync(0xffffffffu, key[j] == threshold && key[j] != 0u);
    if (lane == 0) {
      above_map[j * warps + warp] = above_bits;
      equal_map[j * warps + warp] = equal_bits;
    }
  }
  __syncthreads();
  const int32_t words = kKeys * warps;
  uint32_t above_bits[kWordsPerThread];
  uint32_t equal_bits[kWordsPerThread];
  uint32_t counts = 0;  // above in the low half, equal in the high half
#pragma unroll
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int32_t w = tid * kWordsPerThread + i;
    above_bits[i] = w < words ? above_map[w] : 0u;
    equal_bits[i] = w < words ? equal_map[w] : 0u;
    counts += static_cast<uint32_t>(__popc(above_bits[i])) +
              (static_cast<uint32_t>(__popc(equal_bits[i])) << 16);
  }
  uint32_t totals = 0;
  const uint32_t before = BlockExclusiveScan(counts, warp_sums, &totals);
  // The keys at the threshold fill what those above it leave, lowest blocks
  // first.
  const int32_t remaining = target - static_cast<int32_t>(totals & 0xFFFFu);
  const int32_t equal_before = static_cast<int32_t>(before >> 16);
  int32_t offset =
      static_cast<int32_t>(before & 0xFFFFu) + min(equal_before, remaining);
  int32_t equal_left = max(remaining - equal_before, 0);
#pragma unroll
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int32_t w = tid * kWordsPerThread + i;
    uint32_t bits = above_bits[i] | equal_bits[i];
    while (bits != 0) {
      const int bit = __ffs(static_cast<int>(bits)) - 1;
      bits &= bits - 1;
      if (((above_bits[i] >> bit) & 1u) != 0 || equal_left-- > 0) {
        out[offset++] = w * 32 + bit;
      }
    }
  }
  for (int32_t i = target + tid; i < p.block_topk; i += threads) {
    out[i] = -1;
  }
}

// One-CTA streaming exact selection for long rows (4,096 < max_blocks <=
// 65,536, block_topk <= 1,024). Replaces the two-stage pair and the 1,024-
// thread QsaSelectRowKernel with a 512-thread CTA using ~25 KB of static
// shared memory (multi-CTA per SM) whose loops stop at the device-side `bound`:
//  1. Stream [0, bound) in 2,048-block strides (4 strided groups per thread)
//     to record group maxima, valid count, global min/max, and find the exact
//     target-th largest group maximum L (a lower bound of the true threshold).
//  2. Stream [0, bound) against L, collecting keys > L into a 2,048-entry
//     shared buffer and writing the key == L bitmap directly without atomics.
//  3. If survivors <= target, threshold is L (no pass 3). If survivors fit in
//     the buffer, find exact threshold in registers over the buffer. On buffer
//     overflow, find exact threshold via 32-bit counting passes over memory.
//  4. Emit ascending block indices via the shared above/equal bitmaps and
//     exclusive scan, padded with -1.
// Loads four consecutive scores at `b0`, using one 16-byte load when aligned
// and in bounds and padding past `bound` with `kHiddenScore`.
__device__ __forceinline__ float4 LoadFourScoresRaw(const float* __restrict__ s,
                                                    int32_t bound,
                                                    bool aligned4, int32_t b0) {
  if (aligned4 && b0 + 3 < bound) {
    return *reinterpret_cast<const float4*>(s + b0);
  }
  return make_float4(b0 < bound ? s[b0] : kHiddenScore,
                     b0 + 1 < bound ? s[b0 + 1] : kHiddenScore,
                     b0 + 2 < bound ? s[b0 + 2] : kHiddenScore,
                     b0 + 3 < bound ? s[b0 + 3] : kHiddenScore);
}

__device__ __forceinline__ void DecodeFourScoreKeys(const float4& v,
                                                    uint32_t (&keys)[4]) {
  const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    keys[e] = vals[e] > kHiddenBelow ? ScoreKey(vals[e]) : 0u;
  }
}

// Walks [0, bound) in kStreamGroups strides in ascending order. When kPrefetch
// is true, keeps the next two strides' score loads in flight in registers
// (issuing stride i + 2 before processing stride i).
template <bool kPrefetch, typename Body>
__device__ __forceinline__ void StreamScoreStrides(const float* __restrict__ s,
                                                   int32_t bound, bool aligned4,
                                                   int tid, Body&& body) {
  if constexpr (!kPrefetch) {
    for (int32_t base = 0; base < bound; base += kStreamGroups) {
      uint32_t keys[4];
      DecodeFourScoreKeys(
          LoadFourScoresRaw(s, bound, aligned4, base + 4 * tid), keys);
      body(base, keys);
    }
  } else {
    constexpr int32_t kStep = kStreamGroups;
    const float4 kEmpty =
        make_float4(kHiddenScore, kHiddenScore, kHiddenScore, kHiddenScore);
    float4 v0 = LoadFourScoresRaw(s, bound, aligned4, 4 * tid);
    float4 v1 = kStep < bound
                    ? LoadFourScoresRaw(s, bound, aligned4, kStep + 4 * tid)
                    : kEmpty;
    for (int32_t base = 0; base < bound; base += kStep) {
      const float4 v2 =
          (base + 2 * kStep < bound)
              ? LoadFourScoresRaw(s, bound, aligned4, base + 2 * kStep + 4 * tid)
              : kEmpty;
      uint32_t keys[4];
      DecodeFourScoreKeys(v0, keys);
      body(base, keys);
      v0 = v1;
      v1 = v2;
    }
  }
}

template <bool kPrefetch>
__global__ void __launch_bounds__(kStreamThreads) QsaSelectStreamKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t row0,
    const int32_t* __restrict__ start_pos, const int32_t* __restrict__ bounds,
    const float* __restrict__ scores, int32_t* __restrict__ topk) {
  constexpr int kWarps = kStreamThreads / 32;
  constexpr int kPerThread = kStreamGroups / kStreamThreads;
  constexpr int kWords = kStreamMaxBlocks / 32;
  constexpr int kWordsPerThread = kWords / kStreamThreads;
  static_assert(kPerThread == 4 && kStreamBuf == kStreamGroups,
                "4 groups and 4 buffer slots per thread");
  static_assert(kWarps == 16 && kWordsPerThread == 4,
                "512 threads over 65,536 blocks");

  __shared__ uint32_t surv_key[kStreamBuf];     // reused as above_map[kWords]
  __shared__ int32_t surv_blk[kStreamBuf];
  __shared__ uint32_t equal_map[kWords];
  __shared__ int32_t sums[128];
  __shared__ uint32_t warp_u32[32];
  __shared__ int32_t surv_count_s;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int32_t row = row0 + static_cast<int32_t>(blockIdx.x);
  const int32_t bound =
      bounds != nullptr
          ? bounds[row]
          : min(max((max(start_pos[0], 0) + p.rows) /
                        kLiteRtNvidiaQsaBlockTokens,
                    0),
                p.max_blocks);
  const float* s = scores + int64_t{blockIdx.x} * p.max_blocks;
  int32_t* out = topk + int64_t{row} * p.block_topk;

  if (bound <= 0) {
    for (int32_t i = tid; i < p.block_topk; i += kStreamThreads) out[i] = -1;
    return;
  }

  const bool aligned4 = (reinterpret_cast<uintptr_t>(s) & 15u) == 0u;
  const int32_t words = (bound + 31) / 32;
  uint32_t* above_map = surv_key;

  // Packs 4 block bits per lane (128 consecutive blocks per warp) into 4
  // bitmap words without atomics.
  const auto store_warp_bits = [&](uint32_t* map, int32_t base,
                                   uint32_t bits4) {
    uint32_t word = bits4 << (4 * (lane & 7));
    word |= __shfl_xor_sync(0xffffffffu, word, 1);
    word |= __shfl_xor_sync(0xffffffffu, word, 2);
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    if ((lane & 7) == 0) {
      const int32_t widx = (base + warp * 128) / 32 + (lane >> 3);
      if (widx < words) map[widx] = word;
    }
  };

  // Pass 1: group maxima across 2,048 strided groups, valid count, min/max.
  uint32_t gmax[kPerThread] = {0u, 0u, 0u, 0u};
  uint32_t least_local = 0xFFFFFFFFu;
  int32_t valid_local = 0;
  StreamScoreStrides<kPrefetch>(
      s, bound, aligned4, tid, [&](int32_t /*base*/, const uint32_t (&keys)[4]) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t k = keys[e];
          if (k != 0u) {
            gmax[e] = max(gmax[e], k);
            least_local = min(least_local, k);
            ++valid_local;
          }
        }
      });
  uint32_t high_local = max(max(gmax[0], gmax[1]), max(gmax[2], gmax[3]));
  int32_t nonempty_local = (gmax[0] != 0u ? 1 : 0) + (gmax[1] != 0u ? 1 : 0) +
                           (gmax[2] != 0u ? 1 : 0) + (gmax[3] != 0u ? 1 : 0);

  const int32_t w_valid = __reduce_add_sync(0xffffffffu, valid_local);
  const int32_t w_nonempty = __reduce_add_sync(0xffffffffu, nonempty_local);
  const uint32_t w_high = __reduce_max_sync(0xffffffffu, high_local);
  const uint32_t w_least = __reduce_min_sync(0xffffffffu, least_local);
  if (lane == 0) {
    sums[warp] = w_valid;
    sums[16 + warp] = w_nonempty;
    warp_u32[warp] = w_high;
    warp_u32[16 + warp] = w_least;
  }
  __syncthreads();
  const bool has_warp = lane < kWarps;
  const int32_t valid =
      __reduce_add_sync(0xffffffffu, has_warp ? sums[lane] : 0);
  const int32_t nonempty_groups =
      __reduce_add_sync(0xffffffffu, has_warp ? sums[16 + lane] : 0);
  const uint32_t high =
      __reduce_max_sync(0xffffffffu, has_warp ? warp_u32[lane] : 0u);
  const uint32_t least = __reduce_min_sync(
      0xffffffffu, has_warp ? warp_u32[16 + lane] : 0xFFFFFFFFu);

  const int32_t target = min(valid, p.block_topk);
  if (target == 0) {
    for (int32_t i = tid; i < p.block_topk; i += kStreamThreads) out[i] = -1;
    return;
  }

  if (valid <= p.block_topk) {
    // Every valid block is taken.
    StreamScoreStrides<kPrefetch>(
        s, bound, aligned4, tid, [&](int32_t base, const uint32_t (&keys)[4]) {
          const uint32_t bits4 =
              (keys[0] != 0u ? 1u : 0u) | (keys[1] != 0u ? 2u : 0u) |
              (keys[2] != 0u ? 4u : 0u) | (keys[3] != 0u ? 8u : 0u);
          store_warp_bits(above_map, base, bits4);
          store_warp_bits(equal_map, base, 0u);
        });
    __syncthreads();
  } else {
    // Pass 1b: exact target-th largest of the 2,048 group maxima (lower bound
    // of the true threshold). Starts at parity = 1 because Pass 1 just read
    // sums[0..31].
    uint32_t low = 0u;
    if (nonempty_groups >= target) {
      low = high;
      const uint32_t differ = least ^ high;
      if (differ != 0u) {
        int bit = (31 - __clz(static_cast<int>(differ))) & ~1;
        low = bit == 30 ? 0u : (high & ~((uint32_t{4} << bit) - 1u));
        int parity = 1;
        for (; bit >= 0; bit -= 2) {
          const uint32_t c1 = low | (1u << bit);
          const uint32_t c2 = low | (2u << bit);
          const uint32_t c3 = low | (3u << bit);
          int32_t n1 = 0;
          int32_t n2 = 0;
          int32_t n3 = 0;
#pragma unroll
          for (int e = 0; e < kPerThread; ++e) {
            n1 += gmax[e] >= c1 ? 1 : 0;
            n2 += gmax[e] >= c2 ? 1 : 0;
            n3 += gmax[e] >= c3 ? 1 : 0;
          }
          BlockSumThree32(&n1, &n2, &n3, sums, parity);
          parity ^= 1;
          low = n3 >= target   ? c3
                : n2 >= target ? c2
                : n1 >= target ? c1
                               : low;
        }
      }
    }

    // Pass 2: collect keys strictly above `low` into (surv_key, surv_blk) and
    // record keys equal to `low` in equal_map.
    if (tid == 0) surv_count_s = 0;
    __syncthreads();
    StreamScoreStrides<kPrefetch>(
        s, bound, aligned4, tid, [&](int32_t base, const uint32_t (&keys)[4]) {
          const int32_t b0 = base + 4 * tid;
          uint32_t eq4 = 0u;
          uint32_t ab4 = 0u;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if (keys[e] > low) {
              ++ab4;
            } else if (low != 0u && keys[e] == low) {
              eq4 |= (1u << e);
            }
          }
          store_warp_bits(equal_map, base, eq4);

          uint32_t warp_inc = ab4;
#pragma unroll
          for (int offset = 1; offset < 32; offset <<= 1) {
            const uint32_t other =
                __shfl_up_sync(0xffffffffu, warp_inc, offset);
            if (lane >= offset) warp_inc += other;
          }
          const uint32_t warp_total = __shfl_sync(0xffffffffu, warp_inc, 31);
          if (warp_total != 0u) {
            int32_t warp_base = 0;
            if (lane == 31) {
              warp_base =
                  atomicAdd(&surv_count_s, static_cast<int32_t>(warp_total));
            }
            warp_base = __shfl_sync(0xffffffffu, warp_base, 31);
            int32_t pos = warp_base + static_cast<int32_t>(warp_inc - ab4);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              if (keys[e] > low) {
                if (pos < kStreamBuf) {
                  surv_key[pos] = keys[e];
                  surv_blk[pos] = b0 + e;
                }
                ++pos;
              }
            }
          }
        });
    __syncthreads();

    const int32_t count_above = surv_count_s;
    if (count_above <= target) {
      // Case A: threshold is `low`. All count_above survivors fit in surv_blk
      // (target <= kStreamMaxTopk <= kStreamBuf); equal_map is already built.
      for (int32_t w = tid; w < words; w += kStreamThreads) above_map[w] = 0u;
      __syncthreads();
      for (int32_t i = tid; i < count_above; i += kStreamThreads) {
        const int32_t b = surv_blk[i];
        atomicOr(&above_map[b >> 5], 1u << (b & 31));
      }
      __syncthreads();
    } else if (count_above <= kStreamBuf) {
      // Case B1: threshold > low and all survivors sit in shared memory.
      uint32_t sk[kPerThread];
      int32_t sb[kPerThread];
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) {
        const int32_t idx = i * kStreamThreads + tid;
        if (idx < count_above) {
          sk[i] = surv_key[idx];
          sb[i] = surv_blk[idx];
        } else {
          sk[i] = 0u;
          sb[i] = -1;
        }
      }
      const uint32_t floor = max(low + 1u, least);
      const uint32_t differ = floor ^ high;
      uint32_t threshold = high;
      if (differ != 0u) {
        int bit = (31 - __clz(static_cast<int>(differ))) & ~1;
        threshold = bit == 30 ? 0u : (high & ~((uint32_t{4} << bit) - 1u));
        int parity = 0;
        for (; bit >= 0; bit -= 2) {
          const uint32_t c1 = threshold | (1u << bit);
          const uint32_t c2 = threshold | (2u << bit);
          const uint32_t c3 = threshold | (3u << bit);
          int32_t n1 = 0;
          int32_t n2 = 0;
          int32_t n3 = 0;
#pragma unroll
          for (int i = 0; i < kPerThread; ++i) {
            n1 += sk[i] >= c1 ? 1 : 0;
            n2 += sk[i] >= c2 ? 1 : 0;
            n3 += sk[i] >= c3 ? 1 : 0;
          }
          BlockSumThree32(&n1, &n2, &n3, sums, parity);
          parity ^= 1;
          int32_t reached = -1;
          if (n3 >= target) {
            threshold = c3;
            reached = n3;
          } else if (n2 >= target) {
            threshold = c2;
            reached = n2;
          } else if (n1 >= target) {
            threshold = c1;
            reached = n1;
          }
          if (reached == target) break;
        }
      }
      // Ensure every thread finished reading surv_key before aliasing it as
      // above_map (required when differ == 0 ran no counting passes).
      __syncthreads();
      for (int32_t w = tid; w < words; w += kStreamThreads) {
        above_map[w] = 0u;
        equal_map[w] = 0u;
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) {
        if (sb[i] >= 0) {
          if (sk[i] > threshold) {
            atomicOr(&above_map[sb[i] >> 5], 1u << (sb[i] & 31));
          } else if (sk[i] == threshold) {
            atomicOr(&equal_map[sb[i] >> 5], 1u << (sb[i] & 31));
          }
        }
      }
      __syncthreads();
    } else {
      // Case B2: survivor buffer overflowed; exact 2-bit counting fallback
      // directly over scores in memory, then one pass to build bitmaps.
      const uint32_t floor = max(low + 1u, least);
      const uint32_t differ = floor ^ high;
      uint32_t threshold = high;
      if (differ != 0u) {
        int bit = (31 - __clz(static_cast<int>(differ))) & ~1;
        threshold = bit == 30 ? 0u : (high & ~((uint32_t{4} << bit) - 1u));
        int parity = 0;
        for (; bit >= 0; bit -= 2) {
          const uint32_t c1 = threshold | (1u << bit);
          const uint32_t c2 = threshold | (2u << bit);
          const uint32_t c3 = threshold | (3u << bit);
          int32_t n1 = 0;
          int32_t n2 = 0;
          int32_t n3 = 0;
          StreamScoreStrides<kPrefetch>(
              s, bound, aligned4, tid,
              [&](int32_t /*base*/, const uint32_t (&keys)[4]) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                  n1 += keys[e] >= c1 ? 1 : 0;
                  n2 += keys[e] >= c2 ? 1 : 0;
                  n3 += keys[e] >= c3 ? 1 : 0;
                }
              });
          BlockSumThree32(&n1, &n2, &n3, sums, parity);
          parity ^= 1;
          int32_t reached = -1;
          if (n3 >= target) {
            threshold = c3;
            reached = n3;
          } else if (n2 >= target) {
            threshold = c2;
            reached = n2;
          } else if (n1 >= target) {
            threshold = c1;
            reached = n1;
          }
          if (reached == target) break;
        }
      }
      StreamScoreStrides<kPrefetch>(
          s, bound, aligned4, tid,
          [&](int32_t base, const uint32_t (&keys)[4]) {
            uint32_t ab4 = 0u;
            uint32_t eq4 = 0u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              if (keys[e] > threshold) {
                ab4 |= (1u << e);
              } else if (keys[e] == threshold && keys[e] != 0u) {
                eq4 |= (1u << e);
              }
            }
            store_warp_bits(above_map, base, ab4);
            store_warp_bits(equal_map, base, eq4);
          });
      __syncthreads();
    }
  }

  // Unified bitmap scan and ascending block-order emission.
  uint32_t above_bits[kWordsPerThread];
  uint32_t equal_bits[kWordsPerThread];
  uint32_t counts = 0u;  // above in low 16 bits, equal in high 16 bits
#pragma unroll
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int32_t w = tid * kWordsPerThread + i;
    above_bits[i] = w < words ? above_map[w] : 0u;
    equal_bits[i] = w < words ? equal_map[w] : 0u;
    counts += static_cast<uint32_t>(__popc(above_bits[i])) +
              (static_cast<uint32_t>(__popc(equal_bits[i])) << 16);
  }
  uint32_t totals = 0u;
  const uint32_t before = BlockExclusiveScan(counts, warp_u32, &totals);
  const int32_t remaining = target - static_cast<int32_t>(totals & 0xFFFFu);
  const int32_t equal_before = static_cast<int32_t>(before >> 16);
  int32_t offset =
      static_cast<int32_t>(before & 0xFFFFu) + min(equal_before, remaining);
  int32_t equal_left = max(remaining - equal_before, 0);
#pragma unroll
  for (int i = 0; i < kWordsPerThread; ++i) {
    const int32_t w = tid * kWordsPerThread + i;
    uint32_t bits = above_bits[i] | equal_bits[i];
    while (bits != 0u) {
      const int bit = __ffs(static_cast<int>(bits)) - 1;
      bits &= bits - 1u;
      if (((above_bits[i] >> bit) & 1u) != 0u || equal_left-- > 0) {
        out[offset++] = w * 32 + bit;
      }
    }
  }
  for (int32_t i = target + tid; i < p.block_topk; i += kStreamThreads) {
    out[i] = -1;
  }
}

// The selection of a step of one row from its groups' sorted keys
// (QsaRowScoreKernel), in one CTA of a thread per group. One multiprocessor
// runs all of it, so what counts is the instructions a thread executes, and
// its registers (64 at this CTA size):
//  1. A thread's largest key is its group's first. The warps' rank-th
//     largest thread maximum, rank * warps >= block_topk, is a lower bound
//     of the k-th largest key (at least block_topk keys reach the smallest
//     of them); the keys above it are the head of each group, about one a
//     group: a thread reads on only while its warp has a group whose key
//     last read is above the bound.
//  2. With at most k keys above the bound it is the threshold. Else the
//     k-th largest: a histogram of the keys above the bound over 1,024 bins
//     of their range, a scan from the top to the bin that holds it, and the
//     same again within that bin until the bin is one key or exactly the
//     keys to take are at or above its lower edge (four rounds at most).
//  3. The bitmaps of the keys above and at the threshold, and one scan over
//     their counts that places every block in ascending order, the lowest
//     blocks of those at the threshold first.
template <int kGroupMult>
__global__ void __launch_bounds__(kSelectThreads) QsaSelectGroupsKernel(
    LiteRtNvidiaQsaIndexerParams p, int32_t slots,
    const uint32_t* __restrict__ keys, const uint8_t* __restrict__ order,
    int32_t* __restrict__ topk) {
  static_assert(kGroupMult == 1 || kGroupMult == 2,
                "one or two groups per thread");
  constexpr int kGroups = kSelectThreads * kGroupMult;
  constexpr int kHistBins = kSelectThreads;
  constexpr int kWarps = kSelectThreads / 32;
  constexpr int kHeld = kGroupMult == 1 ? 8 : 4;  // keys per group in registers
  __shared__ uint32_t above_map[kGroups];  // [0..kHistBins) also the histogram
  __shared__ uint32_t equal_map[kGroups];
  __shared__ uint32_t warp_low[32];
  __shared__ uint32_t warp_high[32];
  __shared__ int32_t sums[128];
  __shared__ uint32_t warp_sums[32];
  __shared__ uint32_t found[3];  // the bin, the keys above it, its keys
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;

  // Each thread owns kGroupMult groups: gid = g * kSelectThreads + tid.
  // Hold the first kHeld keys in registers; defer loading slot records to
  // step 3 to keep register usage below 64 per thread at 1024 threads.
  uint32_t key[kGroupMult][kHeld];
  int loaded[kGroupMult];
#pragma unroll
  for (int g = 0; g < kGroupMult; ++g) {
    const int32_t gid = g * kSelectThreads + tid;
    const uint4 first =
        *reinterpret_cast<const uint4*>(keys + int64_t{gid} * slots);
    key[g][0] = first.x;
    key[g][1] = first.y;
    key[g][2] = first.z;
    key[g][3] = first.w;
    if constexpr (kHeld > 4) {
#pragma unroll
      for (int i = 4; i < kHeld; ++i) key[g][i] = 0u;
    }
    loaded[g] = 4;
  }
  // fn(key, index) for group g's keys from its first, as far as `more` holds
  // of the last key passed for some group of the warp.
  const auto for_keys_group = [&](int g, const auto& more, const auto& fn) {
    const int32_t gid = g * kSelectThreads + tid;
    const uint32_t* group = keys + int64_t{gid} * slots;
    if constexpr (kHeld > 4) {
      if (loaded[g] == 4 && slots > 4 &&
          __any_sync(0xffffffffu, more(key[g][3]))) {
        const uint4 next = *reinterpret_cast<const uint4*>(group + 4);
        key[g][4] = next.x;
        key[g][5] = next.y;
        key[g][6] = next.z;
        key[g][7] = next.w;
        loaded[g] = kHeld;
      }
    }
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
      if (i >= loaded[g]) break;
      fn(key[g][i], i);
    }
    if (loaded[g] < kHeld) return;
    uint32_t last = key[g][kHeld - 1];
    for (int32_t at = kHeld; at < slots; at += 4) {
      if (!__any_sync(0xffffffffu, more(last))) break;
      const uint4 next = *reinterpret_cast<const uint4*>(group + at);
      fn(next.x, at);
      fn(next.y, at + 1);
      fn(next.z, at + 2);
      fn(next.w, at + 3);
      last = next.w;
    }
  };

  // Step 1: exact rank-th largest group head and maximum across the warp's
  // 32 * kGroupMult groups.
  const int32_t rank = (p.block_topk + kWarps - 1) / kWarps;
  {
    uint32_t x = key[0][0];
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
      for (int step = size / 2; step > 0; step >>= 1) {
        const int partner = step == size / 2 ? lane ^ (size - 1) : lane ^ step;
        const uint32_t other = __shfl_sync(0xffffffffu, x, partner);
        x = lane < partner ? max(x, other) : min(x, other);
      }
    }
    uint32_t warp_bound = 0u;
    uint32_t warp_most = 0u;
    if constexpr (kGroupMult == 1) {
      warp_bound = rank <= 32 ? __shfl_sync(0xffffffffu, x, rank - 1) : 0u;
      warp_most = __shfl_sync(0xffffffffu, x, 0);
    } else {
      // Bitonic sort y ascending, split max/min against descending x, and
      // bitonic-merge hi (and lo if rank > 32) descending.
      uint32_t y = key[1][0];
#pragma unroll
      for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int step = size / 2; step > 0; step >>= 1) {
          const int partner =
              step == size / 2 ? lane ^ (size - 1) : lane ^ step;
          const uint32_t other = __shfl_sync(0xffffffffu, y, partner);
          y = lane < partner ? min(y, other) : max(y, other);
        }
      }
      uint32_t hi = max(x, y);
      uint32_t lo = min(x, y);
#pragma unroll
      for (int step = 16; step > 0; step >>= 1) {
        const int partner = lane ^ step;
        const uint32_t other = __shfl_sync(0xffffffffu, hi, partner);
        hi = lane < partner ? max(hi, other) : min(hi, other);
      }
      if (rank > 32 && rank <= 64) {
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
          const int partner = lane ^ step;
          const uint32_t other = __shfl_sync(0xffffffffu, lo, partner);
          lo = lane < partner ? max(lo, other) : min(lo, other);
        }
      }
      warp_bound = rank <= 32   ? __shfl_sync(0xffffffffu, hi, rank - 1)
                   : rank <= 64 ? __shfl_sync(0xffffffffu, lo, rank - 33)
                                : 0u;
      warp_most = __shfl_sync(0xffffffffu, hi, 0);
    }
    if (lane == 0) {
      warp_low[warp] = warp_bound;
      warp_high[warp] = warp_most;
    }
  }
  __syncthreads();
  const uint32_t low = __reduce_min_sync(0xffffffffu, warp_low[lane]);
  const uint32_t high = __reduce_max_sync(0xffffffffu, warp_high[lane]);

  int32_t above = 0;
  int32_t valid = 0;
#pragma unroll
  for (int g = 0; g < kGroupMult; ++g) {
    for_keys_group(g, [&](uint32_t last) { return last > low; },
                   [&](uint32_t value, int) {
                     above += value > low ? 1 : 0;
                     valid += value != 0u ? 1 : 0;
                   });
  }
  int32_t unused_count = 0;
  BlockSumThreeAlternating(&above, &valid, &unused_count, sums, 0);
  // A bound above 0 has block_topk keys at or above it; with none, every
  // candidate was read and counted.
  const int32_t target = low != 0u ? p.block_topk : min(valid, p.block_topk);

  // At most `target` keys above the bound: the bound is the threshold.
  uint32_t threshold = low;
  if (above > target) {
    // The `wanted`-th largest of the keys in [floor, ceiling].
    uint32_t floor = low + 1u;
    uint32_t ceiling = high;
    int32_t wanted = target;
    for (;;) {
      const uint32_t span = ceiling - floor;
      const int shift = max(0, 22 - __clz(static_cast<int>(span | 1u)));
      above_map[tid] = 0u;
      __syncthreads();
#pragma unroll
      for (int g = 0; g < kGroupMult; ++g) {
        for_keys_group(g, [&](uint32_t last) { return last >= floor; },
                       [&](uint32_t value, int) {
                         if (value >= floor && value <= ceiling) {
                           atomicAdd(&above_map[(value - floor) >> shift], 1u);
                         }
                       });
      }
      __syncthreads();
      // Thread t takes bin 1023 - t: the keys above its bin come before it.
      const uint32_t in_bin = above_map[kHistBins - 1 - tid];
      uint32_t all = 0;
      const uint32_t before = BlockExclusiveScan(in_bin, warp_sums, &all);
      if (static_cast<int32_t>(before) < wanted &&
          static_cast<int32_t>(before + in_bin) >= wanted) {
        found[0] = static_cast<uint32_t>(kHistBins - 1 - tid);
        found[1] = before;
        found[2] = in_bin;
      }
      __syncthreads();
      const uint32_t edge = floor + (found[0] << shift);
      threshold = edge;
      // The bin is one key, or exactly the keys to take are at or above its
      // lower edge.
      if (shift == 0 ||
          static_cast<int32_t>(found[1] + found[2]) == wanted) {
        break;
      }
      wanted -= static_cast<int32_t>(found[1]);
      floor = edge;
      const uint32_t bin_top = edge + ((1u << shift) - 1u);
      if (bin_top >= edge) ceiling = min(ceiling, bin_top);
    }
  }

#pragma unroll
  for (int g = 0; g < kGroupMult; ++g) {
    above_map[g * kSelectThreads + tid] = 0u;
    equal_map[g * kSelectThreads + tid] = 0u;
  }
  __syncthreads();
  // Block slot * kGroups + g * kSelectThreads + tid is bit `lane` of word
  // slot * (kWarps * kGroupMult) + g * kWarps + warp.
  const int32_t order_stride = GroupOrderStride(slots);
#pragma unroll
  for (int g = 0; g < kGroupMult; ++g) {
    const int32_t gid = g * kSelectThreads + tid;
    const uint8_t* group_order = order + int64_t{gid} * order_stride;
    bool loaded_first = false;
    bool loaded_more = false;
    uint4 first_slots = make_uint4(0, 0, 0, 0);
    uint4 more_slots = make_uint4(0, 0, 0, 0);
    for_keys_group(
        g, [&](uint32_t last) { return last != 0u && last >= threshold; },
        [&](uint32_t value, int index) {
          if (value == 0u || value < threshold) return;
          if (!loaded_first) {
            first_slots = *reinterpret_cast<const uint4*>(group_order);
            loaded_first = true;
          }
          if (index >= 16 && !loaded_more) {
            more_slots = *reinterpret_cast<const uint4*>(group_order + 16);
            loaded_more = true;
          }
          const uint4& bytes = index < 16 ? first_slots : more_slots;
          const uint32_t word = (index / 4) % 4 == 0   ? bytes.x
                                : (index / 4) % 4 == 1 ? bytes.y
                                : (index / 4) % 4 == 2 ? bytes.z
                                                       : bytes.w;
          const uint32_t slot = (word >> (8 * (index % 4))) & 0xFFu;
          const uint32_t word_idx =
              slot * (kWarps * kGroupMult) + g * kWarps + warp;
          atomicOr(value > threshold ? &above_map[word_idx]
                                     : &equal_map[word_idx],
                   1u << lane);
        });
  }
  __syncthreads();
  uint32_t above_bits[kGroupMult];
  uint32_t equal_bits[kGroupMult];
  uint32_t above_count = 0u;
  uint32_t equal_count = 0u;
#pragma unroll
  for (int i = 0; i < kGroupMult; ++i) {
    above_bits[i] = above_map[tid * kGroupMult + i];
    equal_bits[i] = equal_map[tid * kGroupMult + i];
    above_count += static_cast<uint32_t>(__popc(above_bits[i]));
    equal_count += static_cast<uint32_t>(__popc(equal_bits[i]));
  }
  // Above in the low half, equal in the high half (above <= kMaxTopk < 65536
  // never carries into bit 16, and equal_before < 65536 stays exact mod 2^32
  // even when all 65,536 blocks tie at threshold).
  const uint32_t counts = above_count + (equal_count << 16);
  uint32_t totals = 0;
  const uint32_t before = BlockExclusiveScan(counts, warp_sums, &totals);
  // The keys at the threshold fill what those above it leave, lowest blocks
  // first.
  const int32_t remaining = target - static_cast<int32_t>(totals & 0xFFFFu);
  const int32_t equal_before = static_cast<int32_t>(before >> 16);
  int32_t offset =
      static_cast<int32_t>(before & 0xFFFFu) + min(equal_before, remaining);
  int32_t equal_left = max(remaining - equal_before, 0);
#pragma unroll
  for (int i = 0; i < kGroupMult; ++i) {
    uint32_t bits = above_bits[i] | equal_bits[i];
    const int32_t base_block = (tid * kGroupMult + i) * 32;
    while (bits != 0) {
      const int bit = __ffs(static_cast<int>(bits)) - 1;
      bits &= bits - 1;
      if (((above_bits[i] >> bit) & 1u) != 0 || equal_left-- > 0) {
        topk[offset++] = base_block + bit;
      }
    }
  }
  for (int32_t i = target + tid; i < p.block_topk; i += kSelectThreads) {
    topk[i] = -1;
  }
}

struct GroupPlan {
  int32_t groups = 0;
  int32_t slots = 0;
};

// Group layout of the one-row step (QsaRowScoreKernel) for rows of max_blocks
// blocks, or {0, 0} when the step does not take that path: more blocks than
// its groups hold, or a shape its score kernel does not copy in 16-byte pieces.
template <typename State>
GroupPlan PlanGroups(const LiteRtNvidiaQsaIndexerParams& p,
                     bool allow_extended) {
  const int32_t max_groups = allow_extended ? kExtendedGroups : kBaseGroups;
  if (p.rows != 1 || p.index_heads > kRowScoreHeads ||
      p.index_dim > kRowScoreDim ||
      (p.index_dim * static_cast<int>(sizeof(State))) % 16 != 0 ||
      p.max_blocks > max_groups * kMaxGroupSlots) {
    return {};
  }
  const int32_t groups = p.max_blocks <= kBaseGroups * kMaxGroupSlots
                             ? kBaseGroups
                             : kExtendedGroups;
  int32_t slots = 4;
  while (slots * groups < p.max_blocks) slots *= 2;
  return {groups, slots};
}

// The groups' keys and slot records of the one-row step, 256-byte aligned.
size_t GroupBytes(int32_t groups, int32_t slots) {
  return static_cast<size_t>(groups) * slots * sizeof(uint32_t) +
         (static_cast<size_t>(groups) * GroupOrderStride(slots) + 255) / 256 *
             256;
}

// Whether rows of max_blocks blocks select with QsaSelectRowKernel: the
// longest that its 32 keys a thread hold (at 128k tokens a verify of 4 or 8
// rows takes 44-45 us against 49-52 with the two-stage selection, a
// 1,024-row chunk 1.9 ms against 2.4; at 64k a verify of 8 rows 34 us
// against 33). Shorter rows stay with the selection in registers, whose
// small CTAs run many rows a multiprocessor.
constexpr int kRowSelectKeys = 32;
bool SelectsByRow(const LiteRtNvidiaQsaIndexerParams& p) {
  return p.max_blocks > kRowSelectKeys * kSelectThreads / 2 &&
         p.max_blocks <= kRowSelectKeys * kSelectThreads;
}

// The first-stage chunks of a row that selects in two stages (0 for others),
// their blocks, and the candidates they leave the second stage per row
// (qsa_select_plan.h).
int32_t SelectChunkBlocks(const LiteRtNvidiaQsaIndexerParams& p) {
  return litert::nvidia::qsa::SelectChunkBlocks(p.max_blocks, p.block_topk);
}

int32_t SelectChunks(const LiteRtNvidiaQsaIndexerParams& p) {
  return litert::nvidia::qsa::SelectChunks(p.max_blocks, p.block_topk);
}

int32_t SelectCandidates(const LiteRtNvidiaQsaIndexerParams& p) {
  return litert::nvidia::qsa::SelectCandidates(p.max_blocks, p.block_topk);
}

// Selects the rows [row0, row0 + rows) (their scores in `scores`, the row
// model's bounds in `bounds` when set); `list` holds the first stage's
// candidates of rows x SelectCandidates(p).
template <int kKeys, bool kList>
void LaunchSelectInRegisters(dim3 grid, int32_t threads,
                             const LiteRtNvidiaQsaIndexerParams& p,
                             int32_t row0, const int32_t* start_pos,
                             const int32_t* bounds, int32_t chunk,
                             const int32_t* list, int32_t list_len,
                             const float* scores, int32_t* topk,
                             cudaStream_t stream) {
  if (QsaDecodeFastEnabled()) {
    QsaSelectInRegistersKernel<kKeys, kList, true>
        <<<grid, threads, 0, stream>>>(p, row0, start_pos, bounds, chunk, list,
                                       list_len, scores, topk);
  } else {
    QsaSelectInRegistersKernel<kKeys, kList, false>
        <<<grid, threads, 0, stream>>>(p, row0, start_pos, bounds, chunk, list,
                                       list_len, scores, topk);
  }
}

void LaunchSelect(const LiteRtNvidiaQsaIndexerParams& p, int32_t row0,
                  int32_t rows, const int32_t* start_pos,
                  const int32_t* bounds, const float* scores, int32_t* list,
                  int32_t* topk, cudaStream_t stream) {
  if (QsaSelectStreamEnabled() &&
      SelectsByStream(p.max_blocks, p.block_topk)) {
    if (QsaSelectPrefetchEnabled()) {
      QsaSelectStreamKernel<true><<<rows, kStreamThreads, 0, stream>>>(
          p, row0, start_pos, bounds, scores, topk);
    } else {
      QsaSelectStreamKernel<false><<<rows, kStreamThreads, 0, stream>>>(
          p, row0, start_pos, bounds, scores, topk);
    }
    return;
  }
  if (SelectsByRow(p)) {
    QsaSelectRowKernel<kRowSelectKeys><<<rows, kSelectThreads, 0, stream>>>(
        p, row0, start_pos, bounds, scores, topk);
    return;
  }
  const int32_t chunks = SelectChunks(p);
  if (chunks > 0) {
    // A chunk's blocks at kStageKeys a thread, then every chunk's candidates
    // in one CTA: the plan sizes the chunks so that it holds them all.
    const int32_t chunk = SelectChunkBlocks(p);
    LaunchSelectInRegisters<kStageKeys, false>(
        dim3(rows, chunks), SelectThreads(chunk, kStageKeys), p, row0,
        start_pos, bounds, chunk, nullptr, 0, scores, list, stream);
    const int32_t candidates = SelectCandidates(p);
    if (SelectListKeys(candidates) == kStageKeys) {
      LaunchSelectInRegisters<kStageKeys, true>(
          rows, SelectThreads(candidates, kStageKeys), p, row0, start_pos,
          bounds, 0, list, candidates, scores, topk, stream);
    } else {
      LaunchSelectInRegisters<kKeysPerThread, true>(
          rows, SelectThreads(candidates, kKeysPerThread), p, row0, start_pos,
          bounds, 0, list, candidates, scores, topk, stream);
    }
  } else if (p.max_blocks <= kKeysPerThread * kSelectThreads) {
    LaunchSelectInRegisters<kKeysPerThread, false>(
        rows, SelectThreads(p.max_blocks, kKeysPerThread), p, row0, start_pos,
        bounds, 0, nullptr, 0, scores, topk, stream);
  } else {
    // Rows longer than the registers of one CTA or the candidates of two
    // stages hold: from the scores in memory.
    QsaSelectKernel<<<rows, kSelectThreads, 0, stream>>>(
        p, row0, start_pos, bounds, scores, topk);
  }
}

bool ValidTypes(const LiteRtNvidiaQsaIndexerParams& p) {
  return (p.q_type == kLiteRtNvidiaQsaFloat32 ||
          p.q_type == kLiteRtNvidiaQsaFloat16 ||
          p.q_type == kLiteRtNvidiaQsaBFloat16) &&
         (p.state_type == kLiteRtNvidiaQsaFloat32 ||
          p.state_type == kLiteRtNvidiaQsaFloat16) &&
         (p.mask_type == kLiteRtNvidiaQsaMaskBool ||
          p.mask_type == kLiteRtNvidiaQsaMaskFloat);
}

// The scores of `rows` rows, 256-byte aligned.
size_t ScoreBytes(const LiteRtNvidiaQsaIndexerParams& p, int32_t rows) {
  const size_t bytes = static_cast<size_t>(rows) * p.max_blocks * sizeof(float);
  return (bytes + 255) / 256 * 256;
}

int32_t ChunkRows(const LiteRtNvidiaQsaIndexerParams& p) {
  const size_t row_bytes = static_cast<size_t>(p.max_blocks) * sizeof(float);
  const size_t rows = std::max<size_t>(1, kScoreBytes / row_bytes);
  return static_cast<int32_t>(std::min<size_t>(rows, p.rows));
}

// Rows per CTA of the score kernel: as many as kTileVectors query vectors
// hold.
int32_t GroupRows(const LiteRtNvidiaQsaIndexerParams& p) {
  return std::max(1, kTileVectors / p.index_heads);
}

template <typename State>
cudaError_t Launch(const LiteRtNvidiaQsaIndexerParams& p, const void* q,
                   const void* k_new, State* ring, State* pool,
                   const float* norm_weight, const float* cos, const float* sin,
                   const int32_t* start_pos, const void* mask,
                   const int32_t* mask_rows, int32_t* topk, float* scores,
                   int32_t* list, cudaStream_t stream) {
  if (const GroupPlan plan = PlanGroups<State>(p, ExtendedGroupsEnabled());
      plan.slots != 0) {
    // One row: the update and the groups' sorted keys, then the selection
    // from them.
    uint32_t* keys = reinterpret_cast<uint32_t*>(scores);
    uint8_t* order =
        reinterpret_cast<uint8_t*>(keys + int64_t{plan.groups} * plan.slots);
    const int32_t rounds = plan.groups * plan.slots / kRowScoreRows;
    const int32_t ctas = std::min(RowScoreCtas(), rounds);
    if (plan.groups == kBaseGroups) {
      QsaRowScoreKernel<State, kBaseGroups><<<ctas, kBlock, 0, stream>>>(
          p, plan.slots, q, k_new, ring, pool, norm_weight, cos, sin, start_pos,
          mask, mask_rows, keys, order);
      QsaSelectGroupsKernel<1><<<1, kSelectThreads, 0, stream>>>(
          p, plan.slots, keys, order, topk);
    } else {
      QsaRowScoreKernel<State, kExtendedGroups><<<ctas, kBlock, 0, stream>>>(
          p, plan.slots, q, k_new, ring, pool, norm_weight, cos, sin, start_pos,
          mask, mask_rows, keys, order);
      QsaSelectGroupsKernel<2><<<1, kSelectThreads, 0, stream>>>(
          p, plan.slots, keys, order, topk);
    }
    return cudaPeekAtLastError();
  }
  const int32_t candidates = std::max(
      1, std::min(p.max_blocks, p.rows / kLiteRtNvidiaQsaBlockTokens + 2));
  QsaPoolUpdateKernel<State><<<candidates, kBlock, 0, stream>>>(
      p, k_new, ring, pool, norm_weight, cos, sin, start_pos, mask, mask_rows,
      LiteRtNvidiaQsaRows{}, 0, 0);
  const int32_t chunk = ChunkRows(p);
  const int32_t group = GroupRows(p);
  // A CTA per tile of the pool (the tiles past the blocks a step can see,
  // only known on the device, return at once).
  const int32_t tiles = (p.max_blocks + kTileBlocks - 1) / kTileBlocks;
  for (int32_t row0 = 0; row0 < p.rows; row0 += chunk) {
    const int32_t rows = std::min(chunk, p.rows - row0);
    if (p.rows >= kTensorScoreRows && p.index_dim % 16 == 0 &&
        p.index_dim <= kResidentMaxDim && QsaScoreResidentEnabled()) {
      const int32_t row_tiles = (rows + kResidentRows - 1) / kResidentRows;
      if (p.q_type == kLiteRtNvidiaQsaBFloat16) {
        constexpr int kPoolBlocks = sizeof(State) == 2 ? 64 : 32;
        const int32_t res_tiles =
            (p.max_blocks + kPoolBlocks - 1) / kPoolBlocks;
        QsaScoreResidentBf16Kernel<State, kPoolBlocks>
            <<<dim3(res_tiles, row_tiles), kBlock, 0, stream>>>(
                p, row0, rows, q, pool, start_pos, mask, mask_rows, scores);
      } else {
        const int32_t res_tiles = (p.max_blocks + 64 - 1) / 64;
        if constexpr (sizeof(State) == 2) {
          if (p.q_type == kLiteRtNvidiaQsaFloat16 && p.index_dim % 32 == 0 &&
              QsaScoreHeadResidentEnabled()) {
            const int32_t row_splits = std::min(
                row_tiles,
                (kHeadResidentTargetCtas + res_tiles - 1) / res_tiles);
            QsaScoreHeadResidentKernel
                <<<dim3(res_tiles, row_splits), kBlock, 0, stream>>>(
                    p, row0, rows, row_tiles, row_splits, q, pool, start_pos,
                    mask, mask_rows, scores);
          } else {
            QsaScoreResidentHalfKernel<State>
                <<<dim3(res_tiles, row_tiles), kBlock, 0, stream>>>(
                    p, row0, rows, q, pool, start_pos, mask, mask_rows, scores);
          }
        } else {
          QsaScoreResidentHalfKernel<State>
              <<<dim3(res_tiles, row_tiles), kBlock, 0, stream>>>(
                  p, row0, rows, q, pool, start_pos, mask, mask_rows, scores);
        }
      }
    } else if (p.rows >= kTensorScoreRows && p.index_dim % 16 == 0) {
      const dim3 grid(tiles, (rows + group - 1) / group);
      QsaScoreKernel<State, true><<<grid, kBlock, 0, stream>>>(
          p, row0, rows, group, q, pool, start_pos, mask, mask_rows, scores);
    } else {
      const dim3 grid(tiles, (rows + group - 1) / group);
      QsaScoreKernel<State, false><<<grid, kBlock, 0, stream>>>(
          p, row0, rows, group, q, pool, start_pos, mask, mask_rows, scores);
    }
    LaunchSelect(p, row0, rows, start_pos, nullptr, scores, list, topk,
                 stream);
  }
  return cudaPeekAtLastError();
}


// The rows of a launch of the row model: their scores fit the workspace's
// one chunk.
template <typename State>
cudaError_t LaunchRows(const LiteRtNvidiaQsaIndexerParams& p,
                       const LiteRtNvidiaQsaRows& model, int64_t ring_stride,
                       int64_t pool_stride, const void* q, const void* k_new,
                       State* ring, State* pool, const float* norm_weight,
                       const float* cos, const float* sin, int32_t* topk,
                       float* scores, int32_t* bounds, int32_t* list,
                       cudaStream_t stream) {
  if (q != nullptr) {
    // Path blocks: a step of n rows completes at most n / 4 + 2 blocks from
    // a context.
    const int32_t path_blocks = std::max(
        1, std::min(p.max_blocks, p.rows / kLiteRtNvidiaQsaBlockTokens + 2));
    QsaRowsPathKernel<State><<<dim3(path_blocks, p.rows), kBlock, 0, stream>>>(
        p, model, ring_stride, q, k_new, ring, norm_weight, cos, sin, scores,
        bounds);
    const int32_t tiles = (p.max_blocks + kTileBlocks - 1) / kTileBlocks;
    QsaRowsScoreKernel<State><<<dim3(tiles, p.rows), kBlock, 0, stream>>>(
        p, model, pool_stride, GroupRows(p), q, pool, scores);
    LaunchSelect(p, 0, p.rows, nullptr, bounds, scores, list, topk, stream);
  }
  if (model.ancestors == nullptr) {
    const int32_t candidates = std::max(
        1, std::min(p.max_blocks, p.rows / kLiteRtNvidiaQsaBlockTokens + 2));
    QsaPoolUpdateKernel<State><<<dim3(candidates, p.rows), kBlock, 0, stream>>>(
        p, k_new, ring, pool, norm_weight, cos, sin, nullptr, nullptr, nullptr,
        model, ring_stride, pool_stride);
  }
  return cudaPeekAtLastError();
}
}  // namespace

extern "C" bool LiteRtNvidiaQsaIndexerSupports(
    const LiteRtNvidiaQsaIndexerParams* params) {
  if (params == nullptr) return false;
  const auto& p = *params;
  return ValidTypes(p) && p.rows >= 1 && p.index_heads >= 1 &&
         p.index_heads <= kMaxIndexHeads && p.index_dim >= 4 &&
         p.index_dim <= kMaxIndexDim && p.index_dim % 4 == 0 &&
         p.rotary_dim >= 2 && p.rotary_dim <= p.index_dim &&
         p.rotary_dim % 2 == 0 && p.max_blocks >= 1 && p.block_topk >= 1 &&
         p.block_topk <= kMaxTopk &&
         int64_t{p.mask_len} >=
             int64_t{p.max_blocks} * kLiteRtNvidiaQsaBlockTokens;
}

extern "C" size_t LiteRtNvidiaQsaIndexerWorkspaceBytes(
    const LiteRtNvidiaQsaIndexerParams* params) {
  if (!LiteRtNvidiaQsaIndexerSupports(params)) return 0;
  // Enough for a step of fewer rows too (a caller may size the workspace
  // for its longest step): a single row keeps its groups' keys instead of
  // scores.
  LiteRtNvidiaQsaIndexerParams one_row = *params;
  one_row.rows = 1;
  // Always size workspace for both the extended-group path and the fallback
  // path above 128k so toggling LITERT_NVIDIA_QSA_INDEXER_256K_GROUPS at
  // runtime on a cached engine never under-allocates workspace.
  const GroupPlan one_row_plan =
      params->state_type == kLiteRtNvidiaQsaFloat16
          ? PlanGroups<__half>(one_row, /*allow_extended=*/true)
          : PlanGroups<float>(one_row, /*allow_extended=*/true);
  const size_t group_bytes =
      one_row_plan.slots != 0
          ? GroupBytes(one_row_plan.groups, one_row_plan.slots)
          : 0;
  if (params->rows == 1 && one_row_plan.slots != 0 &&
      params->max_blocks <= kBaseGroups * kMaxGroupSlots) {
    return group_bytes;
  }
  return std::max(group_bytes,
                  ScoreBytes(*params, ChunkRows(*params)) +
                      static_cast<size_t>(ChunkRows(*params)) *
                          SelectCandidates(*params) * sizeof(int32_t));
}

extern "C" bool LiteRtNvidiaQsaMaskRowsSupports(int32_t rows, int32_t mask_len,
                                                int32_t mask_type) {
  return rows >= 1 && mask_len >= 1 &&
         (mask_type == kLiteRtNvidiaQsaMaskBool ||
          mask_type == kLiteRtNvidiaQsaMaskFloat);
}

extern "C" cudaError_t LiteRtNvidiaLaunchQsaMaskRows(
    int32_t rows, int32_t mask_len, int32_t mask_type, const void* mask,
    int32_t* mask_rows, cudaStream_t stream) {
  if (!LiteRtNvidiaQsaMaskRowsSupports(rows, mask_len, mask_type) ||
      mask == nullptr || mask_rows == nullptr) {
    return cudaErrorInvalidValue;
  }
  QsaMaskRowsKernel<<<rows, kBlock, 0, stream>>>(rows, mask_len, mask_type,
                                                 mask, mask_rows);
  return cudaPeekAtLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchQsaIndexerUpdateWithMaskRows(
    const LiteRtNvidiaQsaIndexerParams* params, const void* q,
    const void* k_new, void* ring, void* pool, const float* norm_weight,
    const float* cos, const float* sin, const int32_t* start_pos,
    const void* mask, const int32_t* mask_rows, int32_t* topk, void* workspace,
    cudaStream_t stream) {
  if (!LiteRtNvidiaQsaIndexerSupports(params) || q == nullptr ||
      k_new == nullptr || ring == nullptr || pool == nullptr ||
      norm_weight == nullptr || cos == nullptr || sin == nullptr ||
      start_pos == nullptr || mask == nullptr || topk == nullptr ||
      workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  float* scores = static_cast<float*>(workspace);
  int32_t* list = reinterpret_cast<int32_t*>(
      static_cast<char*>(workspace) +
      ScoreBytes(*params, ChunkRows(*params)));
  if (params->state_type == kLiteRtNvidiaQsaFloat16) {
    return Launch(*params, q, k_new, static_cast<__half*>(ring),
                  static_cast<__half*>(pool), norm_weight, cos, sin, start_pos,
                  mask, mask_rows, topk, scores, list, stream);
  }
  return Launch(*params, q, k_new, static_cast<float*>(ring),
                static_cast<float*>(pool), norm_weight, cos, sin, start_pos,
                mask, mask_rows, topk, scores, list, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchQsaIndexerUpdate(
    const LiteRtNvidiaQsaIndexerParams* params, const void* q,
    const void* k_new, void* ring, void* pool, const float* norm_weight,
    const float* cos, const float* sin, const int32_t* start_pos,
    const void* mask, int32_t* topk, void* workspace, cudaStream_t stream) {
  return LiteRtNvidiaLaunchQsaIndexerUpdateWithMaskRows(
      params, q, k_new, ring, pool, norm_weight, cos, sin, start_pos, mask,
      /*mask_rows=*/nullptr, topk, workspace, stream);
}

extern "C" bool LiteRtNvidiaQsaIndexerRowsSupports(
    const LiteRtNvidiaQsaIndexerParams* params,
    const LiteRtNvidiaQsaRows* rows) {
  if (params == nullptr || rows == nullptr || rows->context_len == nullptr) {
    return false;
  }
  LiteRtNvidiaQsaIndexerParams p = *params;
  p.mask_type = kLiteRtNvidiaQsaMaskBool;
  p.mask_len = p.max_blocks * kLiteRtNvidiaQsaBlockTokens;
  return LiteRtNvidiaQsaIndexerSupports(&p) &&
         (rows->ancestors == nullptr || p.rows <= 64) &&
         ChunkRows(p) == p.rows;
}

extern "C" size_t LiteRtNvidiaQsaIndexerRowsWorkspaceBytes(
    const LiteRtNvidiaQsaIndexerParams* params) {
  if (params == nullptr || params->rows < 1 || params->max_blocks < 1) {
    return 0;
  }
  return ScoreBytes(*params, params->rows) +
         (static_cast<size_t>(params->rows) * SelectCandidates(*params) +
          params->rows) *
             sizeof(int32_t);
}

extern "C" cudaError_t LiteRtNvidiaLaunchQsaIndexerRows(
    const LiteRtNvidiaQsaIndexerParams* params,
    const LiteRtNvidiaQsaRows* rows, int64_t ring_stride, int64_t pool_stride,
    const void* q, const void* k_new, void* ring, void* pool,
    const float* norm_weight, const float* cos, const float* sin,
    int32_t* topk, void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaQsaIndexerRowsSupports(params, rows) || k_new == nullptr ||
      ring == nullptr || pool == nullptr || norm_weight == nullptr ||
      cos == nullptr || sin == nullptr || (q == nullptr) != (topk == nullptr) ||
      (q != nullptr && workspace == nullptr) ||
      (q == nullptr && rows->ancestors != nullptr)) {
    return cudaErrorInvalidValue;
  }
  const auto& p = *params;
  float* scores = static_cast<float*>(workspace);
  int32_t* list = reinterpret_cast<int32_t*>(static_cast<char*>(workspace) +
                                             ScoreBytes(p, p.rows));
  int32_t* bounds = list + static_cast<size_t>(p.rows) * SelectCandidates(p);
  if (p.state_type == kLiteRtNvidiaQsaFloat16) {
    return LaunchRows(p, *rows, ring_stride, pool_stride, q, k_new,
                      static_cast<__half*>(ring), static_cast<__half*>(pool),
                      norm_weight, cos, sin, topk, scores, bounds, list,
                      stream);
  }
  return LaunchRows(p, *rows, ring_stride, pool_stride, q, k_new,
                    static_cast<float*>(ring), static_cast<float*>(pool),
                    norm_weight, cos, sin, topk, scores, bounds, list, stream);
}

extern "C" void LiteRtNvidiaSetQsaIndexerDecodeFast(int32_t enabled) {
  qsa_decode_fast.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaIndexerSelectStream(int32_t enabled) {
  qsa_select_stream.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaIndexerScoreResident(int32_t enabled) {
  qsa_score_resident.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaScoreHeadResidentForTest(int32_t enabled) {
  qsa_score_head_resident.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaSelectPrefetchForTest(int32_t enabled) {
  qsa_select_prefetch.store(enabled, std::memory_order_relaxed);
}
