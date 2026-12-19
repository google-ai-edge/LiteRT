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

#include "litert/vendors/nvidia/trtllm/decode_attention_tc128.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/decode_attention_tc128_policy.h"

namespace {

constexpr float kProbScale = 16384.0f;
constexpr int kDepth = litert::nvidia::kDecodeAttentionTc128Depth;
constexpr int kSlices = kDepth / 16;         // 8 K=16 slices for QK
constexpr int kVectorsPerRow = kDepth / 8;   // 16 int4 vectors per 128-dim row
constexpr int kStreamRows = litert::nvidia::kDecodeAttentionTc128Rows;
constexpr int kStreamTile = litert::nvidia::kDecodeAttentionTc128Tile;
constexpr int kStreamThreads = 256;
constexpr int kStreamWarps = kStreamThreads / 32;  // 8 warps
constexpr int kWarpDims = kDepth / 2;              // 64 dims per depth half
constexpr int kNSlices = kWarpDims / 8;            // 8 N=8 slices per half
constexpr int kQueryWords = kSlices * 4 * 32;      // 1024 uint32 (4096 B)
constexpr int kMaxSegments = litert::nvidia::kDecodeAttentionTc128MaxSegments;
// Pad reduction rows by 4 floats (16 B) to eliminate 8-way bank conflicts
// during the once-per-CTA epilogue while keeping rows 16-byte aligned.
constexpr int kReduceStride = kDepth + 4;

constexpr int kCombineThreads = 64;
constexpr int kCombineWarps = kCombineThreads / 32;  // 2 warps
constexpr int kCombineBatch = 8;

static_assert(kStreamRows * kVectorsPerRow == kStreamThreads,
              "One 16-byte query vector per thread");
static_assert(kDepth / kCombineThreads == 2, "One packed word per thread");
static_assert(kMaxSegments <= 64, "Four segments per thread cover a row");

__device__ __forceinline__ void Mma(float& d0, float& d1, float& d2, float& d3,
                                    uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  static_cast<void>(d0);
  static_cast<void>(d1);
  static_cast<void>(d2);
  static_cast<void>(d3);
  static_cast<void>(a0);
  static_cast<void>(a1);
  static_cast<void>(a2);
  static_cast<void>(a3);
  static_cast<void>(b0);
  static_cast<void>(b1);
#endif
}

__device__ __forceinline__ uint32_t PackHalves(float lo, float hi) {
  const __half2 packed = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t PackBf16(float lo, float hi) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t Bf16WordToHalfWord(uint32_t word) {
  const float2 values =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word));
  return PackHalves(values.x, values.y);
}

template <typename T>
struct IsBf16 {
  static constexpr bool kValue = false;
};
template <>
struct IsBf16<__nv_bfloat16> {
  static constexpr bool kValue = true;
};

template <typename T>
__device__ __forceinline__ int4 LoadQueryVector(const T* row, int vector) {
  int4 loaded = reinterpret_cast<const int4*>(row)[vector];
  if constexpr (IsBf16<T>::kValue) {
    loaded.x = Bf16WordToHalfWord(loaded.x);
    loaded.y = Bf16WordToHalfWord(loaded.y);
    loaded.z = Bf16WordToHalfWord(loaded.z);
    loaded.w = Bf16WordToHalfWord(loaded.w);
  }
  return loaded;
}

template <typename T>
__device__ __forceinline__ uint32_t PackOutput(float lo, float hi) {
  if constexpr (IsBf16<T>::kValue) {
    return PackBf16(lo, hi);
  } else {
    return PackHalves(lo, hi);
  }
}

// Summarizes each segment of each mask row as {first_masked, visible_end}
// (seq and 0 when the segment has none).
__global__ void __launch_bounds__(kStreamThreads)
    MaskSummary128Kernel(const bool* __restrict__ mask, int seq, int segments,
                         int* __restrict__ summary) {
  __shared__ int first_s[kStreamWarps];
  __shared__ int end_s[kStreamWarps];
  const int segment = blockIdx.x;
  const int mask_row = blockIdx.y;
  const int begin =
      static_cast<int>(static_cast<int64_t>(seq) * segment / segments);
  const int end =
      static_cast<int>(static_cast<int64_t>(seq) * (segment + 1) / segments);
  const bool* row = mask + static_cast<size_t>(mask_row) * seq;
  int first_masked = seq;
  int visible_end = 0;
  for (int j = begin + threadIdx.x; j < end; j += kStreamThreads) {
    const bool visible = row[j];
    first_masked = visible ? first_masked : min(first_masked, j);
    visible_end = visible ? max(visible_end, j + 1) : visible_end;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    first_masked =
        min(first_masked, __shfl_xor_sync(0xffffffffu, first_masked, offset));
    visible_end =
        max(visible_end, __shfl_xor_sync(0xffffffffu, visible_end, offset));
  }
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    first_s[warp] = first_masked;
    end_s[warp] = visible_end;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int w = 1; w < kStreamWarps; ++w) {
      first_masked = min(first_masked, first_s[w]);
      visible_end = max(visible_end, end_s[w]);
    }
    int* entry =
        summary + (static_cast<size_t>(mask_row) * segments + segment) * 2;
    entry[0] = first_masked;
    entry[1] = visible_end;
  }
}

__device__ __forceinline__ void InitializeRows(
    int tid, int mask_row, const bool* mask, const int* summary, int segments,
    int seq, int* first_s, int* end_s, float* max_s, float* sum_s) {
  int first_masked = seq;
  int visible_end = mask == nullptr ? seq : 0;
  if (mask != nullptr) {
    const int* entry = summary + static_cast<size_t>(mask_row) * segments * 2;
    int first[kMaxSegments / 16];
    int end[kMaxSegments / 16];
#pragma unroll
    for (int n = 0; n < kMaxSegments / 16; ++n) {
      const int s = min((tid & 15) + 16 * n, segments - 1);
      first[n] = entry[2 * s];
      end[n] = entry[2 * s + 1];
    }
#pragma unroll
    for (int n = 0; n < kMaxSegments / 16; ++n) {
      first_masked = min(first_masked, first[n]);
      visible_end = max(visible_end, end[n]);
    }
  }
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    first_masked =
        min(first_masked, __shfl_xor_sync(0xffffffffu, first_masked, offset));
    visible_end =
        max(visible_end, __shfl_xor_sync(0xffffffffu, visible_end, offset));
  }
  if ((tid & 15) == 0) {
    const int row = tid >> 4;
    first_s[row] = first_masked;
    end_s[row] = visible_end;
    max_s[row] = -INFINITY;
    sum_s[row] = 0.0f;
  }
}

// Tiles [0, full_end) are visible to all 16 rows; tiles from tile_end on are
// visible to none. An all-masked row takes softmax over all `seq` keys with
// score `fill`, matching the unfused graph.
__device__ __forceinline__ void TileRange(const int* first_s, const int* end_s,
                                          int seq, int* full_end,
                                          int* tile_end) {
  const int tiles = (seq + kStreamTile - 1) / kStreamTile;
  int full = seq / kStreamTile;
  int end = 0;
#pragma unroll
  for (int r = 0; r < kStreamRows; ++r) {
    full = min(full, first_s[r] / kStreamTile);
    end = max(end, end_s[r] == 0 ? tiles : (end_s[r] + kStreamTile - 1) /
                                               kStreamTile);
  }
  *full_end = full;
  *tile_end = end;
}

union ScoreProbTile128 {
  float scores[kStreamRows][kStreamTile];
  uint2 pairs[kStreamRows][kStreamTile / 2];
};

// Overlay the epilogue reduction buffer on top of query_s + score/prob scratch
// so total static shared memory stays ~17.2 KiB (allowing 5 CTAs/SM in smem).
union SharedTile128 {
  struct {
    uint32_t query_s[kQueryWords];
    ScoreProbTile128 scratch;
  } main;
  float reduce[2][kStreamRows][kReduceStride];
};

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

// Grid: (splits, heads). Block: 256 threads (8 warps).
// - QK: 8 warps x 8 keys = 64 keys per tile, single unrolled 4x16B burst per
//   lane covering all 128 dims via 8 m16n8k16 MMAs.
// - Softmax: 16 rows x 16 threads/row x 4 keys/thread, dual-half probabilities
//   scaled by 2^14, skipping mask reads for tiles < full_end.
// - PV: 8 warps partitioned as (dh = warp & 1, ks = warp >> 1): 2 depth halves
//   (64 dims each) x 4 16-key slices of the 64-key tile. Each warp keeps its
//   own rescaled 16x64 accumulator across tiles and sums deterministically
//   across the 4 ks slices once in the CTA epilogue.
template <typename T, bool kHighPrecision>
__global__ void __launch_bounds__(kStreamThreads, 3)
    StreamingAttention128Kernel(const T* __restrict__ q,
                                const __half* __restrict__ k,
                                const __half* __restrict__ v,
                                const bool* __restrict__ mask,
                                const int* __restrict__ summary, int mask_rows,
                                int segments, int seq, float fill,
                                float* __restrict__ ws_acc,
                                float* __restrict__ ws_m,
                                float* __restrict__ ws_l,
                                T* __restrict__ out) {
  __shared__ SharedTile128 shared;
  __shared__ float max_s[kStreamRows];
  __shared__ float sum_s[kStreamRows];
  __shared__ float scale_s[kStreamRows];
  __shared__ int first_s[kStreamRows];
  __shared__ int end_s[kStreamRows];

  const int splits = gridDim.x;
  const int split = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int dh = warp & 1;
  const int ks = warp >> 1;

  const int row_tid = tid >> 4;
  const int my_mask_row = mask_rows == 1 ? 0 : row_tid;
  InitializeRows(tid, my_mask_row, mask, summary, segments, seq, first_s, end_s,
                 max_s, sum_s);
  const bool* mask_row =
      mask == nullptr ? nullptr : mask + static_cast<size_t>(my_mask_row) * seq;
  __syncthreads();

  int full_end = 0;
  int tile_end = 0;
  TileRange(first_s, end_s, seq, &full_end, &tile_end);

  // Skip empty splits immediately without touching Q or ws_acc.
  if (splits > 1 && split >= tile_end) {
    if (tid < kStreamRows) {
      const size_t part = static_cast<size_t>(head) * splits + split;
      ws_m[part * kStreamRows + tid] = -INFINITY;
      ws_l[part * kStreamRows + tid] = 0.0f;
    }
    return;
  }

  const T* q_head = q + static_cast<size_t>(head) * kStreamRows * kDepth;
  const __half* k_head = k + static_cast<size_t>(head) * seq * kDepth;
  const __half* v_head = v + static_cast<size_t>(head) * seq * kDepth;
  T* out_head = out + static_cast<size_t>(head) * kStreamRows * kDepth;

  // Stage Q [16, 128] into m16n8k16 operand-A layout: 1 int4 load per thread.
  {
    const int q_row = tid >> 4;
    const int q_vec = tid & 15;
    const int4 loaded =
        LoadQueryVector<T>(q_head + static_cast<size_t>(q_row) * kDepth, q_vec);
    const int owner = (q_row & 7) * 4 + (q_vec & 3);
    const int slice = 2 * (q_vec >> 2);
    const int high = q_row >> 3;
    shared.main.query_s[(slice * 4 + high) * 32 + owner] = loaded.x;
    shared.main.query_s[(slice * 4 + 2 + high) * 32 + owner] = loaded.y;
    shared.main.query_s[((slice + 1) * 4 + high) * 32 + owner] = loaded.z;
    shared.main.query_s[((slice + 1) * 4 + 2 + high) * 32 + owner] = loaded.w;
  }
  __syncthreads();

  float acc[kNSlices][4];
#pragma unroll
  for (int ns = 0; ns < kNSlices; ++ns) {
    acc[ns][0] = acc[ns][1] = acc[ns][2] = acc[ns][3] = 0.0f;
  }

  for (int c = split; c < tile_end; c += splits) {
    const int j0 = c * kStreamTile;

    // QK: scores for rows (g, g + 8) x keys (8 * warp + 2 * t, +1).
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    {
      const int key = min(j0 + warp * 8 + g, seq - 1);
      const int4* k_row =
          reinterpret_cast<const int4*>(k_head +
                                        static_cast<size_t>(key) * kDepth) +
          t;
      constexpr int kBatch = kSlices / 2;  // 4 int4 loads = full 128 dims
      int4 kv[kBatch];
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        kv[b] = k_row[4 * b];
      }
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        const uint32_t* a = &shared.main.query_s[(2 * b) * 4 * 32 + lane];
        Mma(s0, s1, s2, s3, a[0], a[32], a[64], a[96], kv[b].x, kv[b].y);
        Mma(u0, u1, u2, u3, a[128], a[160], a[192], a[224], kv[b].z, kv[b].w);
      }
    }
    *reinterpret_cast<float2*>(
        &shared.main.scratch.scores[g][warp * 8 + 2 * t]) =
        make_float2(s0 + u0, s1 + u1);
    *reinterpret_cast<float2*>(
        &shared.main.scratch.scores[g + 8][warp * 8 + 2 * t]) =
        make_float2(s2 + u2, s3 + u3);
    __syncthreads();

    // Online softmax: 16 rows x 16 threads/row x 4 keys/thread.
    {
      const int row = tid >> 4;
      const int kq = (tid & 15) * 4;
      const int kp = kq >> 1;
      float sc[4];
      *reinterpret_cast<float4*>(&sc[0]) = *reinterpret_cast<const float4*>(
          &shared.main.scratch.scores[row][kq]);
      if (c >= full_end) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = j0 + kq + e;
          const bool visible =
              mask_row == nullptr || mask_row[min(key, seq - 1)];
          sc[e] = key < seq ? (visible ? sc[e] : fill) : -INFINITY;
        }
      }
      float tile_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1) {
        tile_max =
            fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset));
      }
      const float old_max = max_s[row];
      const float new_max = fmaxf(old_max, tile_max);
      const bool finite = new_max > -INFINITY;
      float tile_sum;
      if constexpr (kHighPrecision) {
        float p_val[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          p_val[e] = finite ? expf(sc[e] - new_max) * kProbScale : 0.0f;
        }
        const __half2 hi01 = __floats2half2_rn(p_val[0], p_val[1]);
        const __half2 hi23 = __floats2half2_rn(p_val[2], p_val[3]);
        const float2 fhi01 = __half22float2(hi01);
        const float2 fhi23 = __half22float2(hi23);
        const __half2 lo01 =
            __floats2half2_rn(p_val[0] - fhi01.x, p_val[1] - fhi01.y);
        const __half2 lo23 =
            __floats2half2_rn(p_val[2] - fhi23.x, p_val[3] - fhi23.y);
        tile_sum = (p_val[0] + p_val[1]) + (p_val[2] + p_val[3]);
        shared.main.scratch.pairs[row][kp] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hi01),
                       *reinterpret_cast<const uint32_t*>(&lo01));
        shared.main.scratch.pairs[row][kp + 1] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hi23),
                       *reinterpret_cast<const uint32_t*>(&lo23));
      } else {
        const __half2 p01 = __floats2half2_rn(
            finite ? __expf(sc[0] - new_max) * kProbScale : 0.0f,
            finite ? __expf(sc[1] - new_max) * kProbScale : 0.0f);
        const __half2 p23 = __floats2half2_rn(
            finite ? __expf(sc[2] - new_max) * kProbScale : 0.0f,
            finite ? __expf(sc[3] - new_max) * kProbScale : 0.0f);
        const float2 r01 = __half22float2(p01);
        const float2 r23 = __half22float2(p23);
        tile_sum = r01.x + r01.y + r23.x + r23.y;
        shared.main.scratch.pairs[row][kp].x =
            *reinterpret_cast<const uint32_t*>(&p01);
        shared.main.scratch.pairs[row][kp + 1].x =
            *reinterpret_cast<const uint32_t*>(&p23);
      }
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1) {
        tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, offset);
      }
      if ((tid & 15) == 0) {
        const float scale = old_max > -INFINITY
                                ? (kHighPrecision ? expf(old_max - new_max)
                                                  : __expf(old_max - new_max))
                                : 0.0f;
        max_s[row] = new_max;
        sum_s[row] = sum_s[row] * scale + tile_sum;
        scale_s[row] = scale;
      }
    }
    __syncthreads();

    // PV: each warp handles one (dh, ks) slice: 64 dims x 16 keys.
    {
      const float scale_lo = scale_s[g];
      const float scale_hi = scale_s[g + 8];
      if (scale_lo != 1.0f || scale_hi != 1.0f) {
#pragma unroll
        for (int ns = 0; ns < kNSlices; ++ns) {
          acc[ns][0] *= scale_lo;
          acc[ns][1] *= scale_lo;
          acc[ns][2] *= scale_hi;
          acc[ns][3] *= scale_hi;
        }
      }
      const int key = j0 + 16 * ks + 2 * t;
      const size_t column = static_cast<size_t>(dh) * kWarpDims + g * 8;
      uint32_t words[4][4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int key_w = min(key + (w & 1) + (w >> 1) * 8, seq - 1);
        const int4 loaded = *reinterpret_cast<const int4*>(
            v_head + static_cast<size_t>(key_w) * kDepth + column);
        words[w][0] = loaded.x;
        words[w][1] = loaded.y;
        words[w][2] = loaded.z;
        words[w][3] = loaded.w;
      }
      auto accum_pass = [&](bool lo_pass) {
        const uint32_t a0 = lo_pass
                                ? shared.main.scratch.pairs[g][8 * ks + t].y
                                : shared.main.scratch.pairs[g][8 * ks + t].x;
        const uint32_t a1 =
            lo_pass ? shared.main.scratch.pairs[g + 8][8 * ks + t].y
                    : shared.main.scratch.pairs[g + 8][8 * ks + t].x;
        const uint32_t a2 =
            lo_pass ? shared.main.scratch.pairs[g][8 * ks + 4 + t].y
                    : shared.main.scratch.pairs[g][8 * ks + 4 + t].x;
        const uint32_t a3 =
            lo_pass ? shared.main.scratch.pairs[g + 8][8 * ks + 4 + t].y
                    : shared.main.scratch.pairs[g + 8][8 * ks + 4 + t].x;
#pragma unroll
        for (int ns = 0; ns < kNSlices; ++ns) {
          const int word = ns >> 1;
          const int shift = (ns & 1) * 16;
          const uint32_t b0 = ((words[0][word] >> shift) & 0xffffu) |
                              ((words[1][word] >> shift) << 16);
          const uint32_t b1 = ((words[2][word] >> shift) & 0xffffu) |
                              ((words[3][word] >> shift) << 16);
          Mma(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a0, a1, a2, a3,
              b0, b1);
        }
      };
      if constexpr (kHighPrecision) {
        accum_pass(/*lo_pass=*/true);
      }
      accum_pass(/*lo_pass=*/false);
    }
    __syncthreads();
  }

  // Deterministic CTA epilogue: reduce the 4 ks warps per depth half through
  // shared.reduce[2][16][132] (overlaying query_s + scratch, now unused).
  const int col_base = dh * kWarpDims + 16 * t;
  if (ks < 2) {
#pragma unroll
    for (int ns = 0; ns < kNSlices; ++ns) {
      shared.reduce[ks][g][col_base + ns] = acc[ns][0];
      shared.reduce[ks][g][col_base + 8 + ns] = acc[ns][1];
      shared.reduce[ks][g + 8][col_base + ns] = acc[ns][2];
      shared.reduce[ks][g + 8][col_base + 8 + ns] = acc[ns][3];
    }
  }
  __syncthreads();
  if (ks >= 2) {
    const int slot = ks - 2;
#pragma unroll
    for (int ns = 0; ns < kNSlices; ++ns) {
      shared.reduce[slot][g][col_base + ns] += acc[ns][0];
      shared.reduce[slot][g][col_base + 8 + ns] += acc[ns][1];
      shared.reduce[slot][g + 8][col_base + ns] += acc[ns][2];
      shared.reduce[slot][g + 8][col_base + 8 + ns] += acc[ns][3];
    }
  }
  __syncthreads();

  // All 256 threads write 8 contiguous dims per thread (16B or 32B coalesced).
  const int out_row = tid >> 4;
  const int out_col = (tid & 15) * 8;
  float vals[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    vals[e] = shared.reduce[0][out_row][out_col + e] +
              shared.reduce[1][out_row][out_col + e];
  }
  if (splits == 1) {
    const float sum = sum_s[out_row];
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    uint4 packed;
    packed.x = PackOutput<T>(vals[0] * inv, vals[1] * inv);
    packed.y = PackOutput<T>(vals[2] * inv, vals[3] * inv);
    packed.z = PackOutput<T>(vals[4] * inv, vals[5] * inv);
    packed.w = PackOutput<T>(vals[6] * inv, vals[7] * inv);
    *reinterpret_cast<uint4*>(out_head + static_cast<size_t>(out_row) * kDepth +
                              out_col) = packed;
  } else {
    const size_t part = static_cast<size_t>(head) * splits + split;
    float* dst = ws_acc + (part * kStreamRows + out_row) * kDepth + out_col;
    *reinterpret_cast<float4*>(dst) =
        make_float4(vals[0], vals[1], vals[2], vals[3]);
    *reinterpret_cast<float4*>(dst + 4) =
        make_float4(vals[4], vals[5], vals[6], vals[7]);
    if (tid < kStreamRows) {
      ws_m[part * kStreamRows + tid] = max_s[tid];
      ws_l[part * kStreamRows + tid] = sum_s[tid];
    }
  }
}

#ifdef __clang__
#pragma clang diagnostic pop
#endif

// Grid: (16, heads). Block: 64 threads (2 dims per thread).
// Merges active split accumulators in fixed order using batched float2 loads,
// skipping trailing empty splits beyond active_splits without reading ws_acc.
template <typename T, bool kHighPrecision>
__global__ void __launch_bounds__(kCombineThreads)
    Combine128Kernel(const float* __restrict__ ws_acc,
                     const float* __restrict__ ws_m,
                     const float* __restrict__ ws_l, int splits,
                     T* __restrict__ out) {
  constexpr int kElems = kDepth / kCombineThreads;
  __shared__ float max_s[kCombineWarps];
  __shared__ int active_s[kCombineWarps];

  const int r = blockIdx.x;
  const size_t head = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t base = head * static_cast<size_t>(splits);

  float m = -INFINITY;
  int last_active = 0;
  for (int s = tid; s < splits; s += kCombineThreads) {
    const float ms = ws_m[(base + s) * kStreamRows + r];
    m = fmaxf(m, ms);
    if (ms > -INFINITY) {
      last_active = s + 1;
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    last_active = max(last_active, __shfl_xor_sync(0xffffffffu, last_active,
                                                   offset));
  }
  if ((tid & 31) == 0) {
    max_s[tid >> 5] = m;
    active_s[tid >> 5] = last_active;
  }
  __syncthreads();
  m = fmaxf(max_s[0], max_s[1]);
  const int active_splits = max(active_s[0], active_s[1]);

  float l = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int s0 = 0; s0 < active_splits; s0 += kCombineBatch) {
    float ms[kCombineBatch];
    float ls[kCombineBatch];
    float p0[kCombineBatch];
    float p1[kCombineBatch];
#pragma unroll
    for (int b = 0; b < kCombineBatch; ++b) {
      const int s = s0 + b;
      if (s < active_splits) {
        const size_t idx = (base + s) * kStreamRows + r;
        ms[b] = ws_m[idx];
        if (ms[b] > -INFINITY) {
          ls[b] = ws_l[idx];
          const float2 v = *reinterpret_cast<const float2*>(
              ws_acc + idx * kDepth + tid * kElems);
          p0[b] = v.x;
          p1[b] = v.y;
        } else {
          ls[b] = 0.0f;
          p0[b] = 0.0f;
          p1[b] = 0.0f;
        }
      } else {
        ms[b] = -INFINITY;
        ls[b] = 0.0f;
        p0[b] = 0.0f;
        p1[b] = 0.0f;
      }
    }
#pragma unroll
    for (int b = 0; b < kCombineBatch; ++b) {
      if (ms[b] > -INFINITY) {
        const float w =
            kHighPrecision ? expf(ms[b] - m) : __expf(ms[b] - m);
        l = fmaf(w, ls[b], l);
        acc0 = fmaf(w, p0[b], acc0);
        acc1 = fmaf(w, p1[b], acc1);
      }
    }
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  const size_t row = head * kStreamRows + r;
  *reinterpret_cast<uint32_t*>(out + row * kDepth + tid * kElems) =
      PackOutput<T>(acc0 * inv, acc1 * inv);
}

constexpr int kMaxDevices = 64;
std::atomic<int> sm80_support[kMaxDevices];
std::atomic<int> tc128_override{-1};
std::atomic<int> tc128_splits_override{0};
std::atomic<int> tc128_high_precision_override{-1};

bool Tc128Enabled() {
  const int forced = tc128_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_DECODE_ATTENTION_TC128");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

bool Tc128HighPrecision() {
  const int forced =
      tc128_high_precision_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_env = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_DECODE_ATTENTION_TC128_HIGH_PRECISION");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

int32_t RequestedSplits(int32_t heads, int32_t seq) {
  const int32_t max_splits =
      litert::nvidia::DecodeAttentionTc128MaxSplits(heads, seq);
  if (max_splits <= 1) return max_splits;
  int32_t requested = tc128_splits_override.load(std::memory_order_relaxed);
  if (requested <= 0) {
    static const int32_t env_splits = []() -> int32_t {
      const char* value =
          std::getenv("LITERT_NVIDIA_DECODE_ATTENTION_TC128_SPLITS");
      if (value == nullptr || value[0] == '\0') return 0;
      char* end = nullptr;
      const long parsed = std::strtol(value, &end, 10);
      if (end == value || *end != '\0' || parsed <= 0 ||
          parsed > litert::nvidia::kDecodeAttentionTc128MaxSplits) {
        return 0;
      }
      return static_cast<int32_t>(parsed);
    }();
    requested = env_splits;
  }
  if (requested <= 0 || requested >= max_splits) {
    return max_splits;
  }
  return requested;
}

// Queries SM >= 8.0 for the current CUDA device in relaxed stream-capture mode
// so a CUDA graph capture under way is never invalidated.
bool DeviceSupportsSm80() {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int device = -1;
  cudaError_t status = cudaGetDevice(&device);
  int result = 0;
  if (status == cudaSuccess && device >= 0) {
    if (device < kMaxDevices) {
      result = sm80_support[device].load(std::memory_order_acquire);
    }
    if (result == 0) {
      int major = 0;
      status = cudaDeviceGetAttribute(
          &major, cudaDevAttrComputeCapabilityMajor, device);
      if (status == cudaSuccess) {
        result = major >= 8 ? 1 : -1;
        if (device < kMaxDevices) {
          sm80_support[device].store(result, std::memory_order_release);
        }
      }
    }
  }
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (result == 0 && status != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
  }
  return result > 0;
}

template <typename T, bool kHighPrecision>
cudaError_t LaunchTyped(const T* q, const __half* k, const __half* v,
                        const bool* mask, int32_t mask_rows, int32_t heads,
                        int32_t seq, int32_t splits, float fill, T* out,
                        void* workspace, cudaStream_t stream) {
  const int32_t segments =
      litert::nvidia::DecodeAttentionTc128SegmentCount(mask_rows);
  const size_t summary_bytes =
      litert::nvidia::DecodeAttentionTc128SummaryBytes(mask_rows);

  char* ws = static_cast<char*>(workspace);
  int* summary = reinterpret_cast<int*>(ws);
  ws += summary_bytes;

  float* ws_acc = nullptr;
  float* ws_m = nullptr;
  float* ws_l = nullptr;
  if (splits > 1) {
    const size_t parts =
        static_cast<size_t>(heads) * static_cast<size_t>(splits);
    const size_t acc_bytes = litert::nvidia::DecodeAttentionTc128AlignUp(
        parts * kStreamRows * kDepth * sizeof(float));
    const size_t stat_bytes = litert::nvidia::DecodeAttentionTc128AlignUp(
        parts * kStreamRows * sizeof(float));
    ws_acc = reinterpret_cast<float*>(ws);
    ws_m = reinterpret_cast<float*>(ws + acc_bytes);
    ws_l = reinterpret_cast<float*>(ws + acc_bytes + stat_bytes);
  }

  if (mask != nullptr) {
    MaskSummary128Kernel<<<dim3(segments, mask_rows), kStreamThreads, 0,
                           stream>>>(mask, seq, segments, summary);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
      return status;
    }
  }

  StreamingAttention128Kernel<T, kHighPrecision>
      <<<dim3(splits, heads), kStreamThreads, 0, stream>>>(
          q, k, v, mask, summary, mask_rows, segments, seq, fill, ws_acc, ws_m,
          ws_l, out);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) {
    return status;
  }

  if (splits > 1) {
    Combine128Kernel<T, kHighPrecision>
        <<<dim3(kStreamRows, heads), kCombineThreads, 0, stream>>>(
            ws_acc, ws_m, ws_l, splits, out);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
      return status;
    }
  }
  return cudaSuccess;
}

}  // namespace

extern "C" bool LiteRtNvidiaDecodeAttentionTc128Supports(int32_t heads,
                                                         int32_t rows,
                                                         int32_t mask_rows,
                                                         int32_t depth) {
  return litert::nvidia::DecodeAttentionTc128Supports(heads, rows, mask_rows,
                                                      depth);
}

extern "C" bool LiteRtNvidiaDecodeAttentionTc128Available() {
  return Tc128Enabled() && DeviceSupportsSm80();
}

extern "C" void LiteRtNvidiaSetDecodeAttentionTc128(int32_t enabled) {
  tc128_override.store(enabled < 0 ? -1 : (enabled != 0 ? 1 : 0),
                       std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetDecodeAttentionTc128Splits(int32_t splits) {
  tc128_splits_override.store(splits <= 0 ? 0 : splits,
                              std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetDecodeAttentionTc128HighPrecision(
    int32_t enabled) {
  tc128_high_precision_override.store(enabled < 0 ? -1 : (enabled != 0 ? 1 : 0),
                                      std::memory_order_relaxed);
}

extern "C" size_t LiteRtNvidiaDecodeAttentionTc128WorkspaceBytes(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t seq,
    int32_t depth) {
  return litert::nvidia::DecodeAttentionTc128WorkspaceBytes(heads, rows,
                                                            mask_rows, seq,
                                                            depth);
}

extern "C" cudaError_t LiteRtNvidiaLaunchDecodeAttentionTc128(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t heads, int32_t rows, int32_t seq, int32_t depth,
    float fill, void* out, void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaDecodeAttentionTc128Supports(heads, rows, mask_rows,
                                                depth) ||
      seq <= 0 || q == nullptr || k == nullptr || v == nullptr ||
      out == nullptr || workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (!DeviceSupportsSm80()) {
    return cudaErrorNotSupported;
  }
  const int32_t splits = RequestedSplits(heads, seq);
  const bool high_precision = Tc128HighPrecision();
  const auto* k_half = static_cast<const __half*>(k);
  const auto* v_half = static_cast<const __half*>(v);
  if (q_bf16) {
    if (high_precision) {
      return LaunchTyped<__nv_bfloat16, true>(
          static_cast<const __nv_bfloat16*>(q), k_half, v_half, mask, mask_rows,
          heads, seq, splits, fill, static_cast<__nv_bfloat16*>(out), workspace,
          stream);
    }
    return LaunchTyped<__nv_bfloat16, false>(
        static_cast<const __nv_bfloat16*>(q), k_half, v_half, mask, mask_rows,
        heads, seq, splits, fill, static_cast<__nv_bfloat16*>(out), workspace,
        stream);
  }
  if (high_precision) {
    return LaunchTyped<__half, true>(
        static_cast<const __half*>(q), k_half, v_half, mask, mask_rows, heads,
        seq, splits, fill, static_cast<__half*>(out), workspace, stream);
  }
  return LaunchTyped<__half, false>(
      static_cast<const __half*>(q), k_half, v_half, mask, mask_rows, heads,
      seq, splits, fill, static_cast<__half*>(out), workspace, stream);
}
