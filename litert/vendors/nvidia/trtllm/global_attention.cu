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

#include "litert/vendors/nvidia/trtllm/global_attention.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

namespace {

// The kernel walks the keys in tiles with an online softmax (running row
// maximum and sum) and computes the two products with m16n8k16 tensor-core
// operations that accumulate in fp32. Probabilities are the fp16 "A" operand
// of the value product, stored scaled by 2^14 so that small ones keep
// precision; the row sums use the same rounded values.
constexpr float kProbScale = 16384.0f;
constexpr int kDepth = 512;
constexpr int kSlices = kDepth / 16;        // k-slices of the score product
constexpr int kVectorsPerRow = kDepth / 8;  // 16-byte vectors per cache row
constexpr int kMaxSegments = 64;

// Streaming kernel (decode): one block owns 16 query rows and reads each key
// and value once, straight into tensor-core operands. Prefill, with 16 rows
// per prompt token, runs on the tiled kernel (tiled_attention.h), whose
// blocks share every key and value they read among 64 rows.
constexpr int kStreamRows = 16;
constexpr int kStreamTile = 64;
constexpr int kStreamThreads = 256;
constexpr int kStreamWarps = kStreamThreads / 32;
constexpr int kMaxStreamSplits = 336;
constexpr int kMinTiledRows = 128;

// Where the 16 rows of a row tile are among the query rows, for tiles of
// chunk = 1 << chunk_shift tokens. Rows in order (chunk 16): tile t holds
// rows 16 t to 16 t + 15. Rows of `tokens` tokens per query head (row =
// head * tokens + token): tile t holds tokens t * chunk to t * chunk +
// chunk - 1 of each of its 16 / chunk heads, in the order a launch over
// those tokens alone holds them.
struct RowTiles {
  static constexpr bool kPadded = false;
  int tokens;
  int chunk_shift;
  __host__ __device__ int Row(int tile, int r) const {
    return (r >> chunk_shift) * tokens + (tile << chunk_shift) +
           (r & ((1 << chunk_shift) - 1));
  }
  __host__ __device__ bool Valid(int, int) const { return true; }
};

// The row tiles of any number of tokens per query head: the last tile's
// tokens past `tokens` are pad rows, each a copy of its head's last token
// (same query row, same mask row), so that a pad row reads nothing a real row
// does not and changes no real row's result. Pad rows are never written.
struct PaddedRowTiles {
  static constexpr bool kPadded = true;
  int tokens;
  int chunk_shift;
  __host__ __device__ int Token(int tile, int r) const {
    return (tile << chunk_shift) + (r & ((1 << chunk_shift) - 1));
  }
  __host__ __device__ bool Valid(int tile, int r) const {
    return Token(tile, r) < tokens;
  }
  __host__ __device__ int Row(int tile, int r) const {
    const int token = Token(tile, r);
    return (r >> chunk_shift) * tokens + (token < tokens ? token : tokens - 1);
  }
};

__device__ __forceinline__ void Mma(float& d0, float& d1, float& d2, float& d3,
                                    uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t PackHalves(float lo, float hi) {
  const __half2 packed = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t PackBf16(float lo, float hi) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

// Two BF16 values in one word -> two FP16 values in one word.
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
  if (IsBf16<T>::kValue) {
    loaded.x = Bf16WordToHalfWord(loaded.x);
    loaded.y = Bf16WordToHalfWord(loaded.y);
    loaded.z = Bf16WordToHalfWord(loaded.z);
    loaded.w = Bf16WordToHalfWord(loaded.w);
  }
  return loaded;
}

template <typename T>
__device__ __forceinline__ uint32_t PackOutput(float lo, float hi) {
  return IsBf16<T>::kValue ? PackBf16(lo, hi) : PackHalves(lo, hi);
}

// summary[(mask_row * segments + segment) * 2 + {0, 1}] = {first masked key,
// end of the visible keys} of the segment (seq and 0 when it has none).
__global__ void __launch_bounds__(kStreamThreads)
    MaskSummaryKernel(const bool* __restrict__ mask, int seq, int segments,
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
  const int warp = threadIdx.x / 32;
  if (threadIdx.x % 32 == 0) {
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

// Writes, for thread `tid` < block_rows, the first masked key and the end of
// the visible keys of its query row, whose mask row is `mask_row`, and resets
// its softmax state.
__device__ __forceinline__ void InitializeRow(
    int tid, int mask_row, const bool* mask, const int* summary, int segments,
    int seq, int* first_s, int* end_s, float* max_s, float* sum_s) {
  int first_masked = seq;
  int visible_end = mask == nullptr ? seq : 0;
  if (mask != nullptr) {
    const int* entry =
        summary + static_cast<size_t>(mask_row) * segments * 2;
    for (int s = 0; s < segments; ++s) {
      first_masked = min(first_masked, entry[2 * s]);
      visible_end = max(visible_end, entry[2 * s + 1]);
    }
  }
  first_s[tid] = first_masked;
  end_s[tid] = visible_end;
  max_s[tid] = -INFINITY;
  sum_s[tid] = 0.0f;
}

// InitializeRow for the 16 rows of a row tile by all the threads of a block:
// the 16 threads of row tid / 16, whose mask row is `mask_row`, share the
// segments of its summary, each loads its own up front and the half warp
// reduces them, where InitializeRow's 16 threads each walk every segment in
// turn while the block waits.
__device__ __forceinline__ void InitializeRows(
    int tid, int mask_row, const bool* mask, const int* summary, int segments,
    int seq, int* first_s, int* end_s, float* max_s, float* sum_s) {
  static_assert(kMaxSegments <= 64, "four segments per thread cover a row");
  int first_masked = seq;
  int visible_end = mask == nullptr ? seq : 0;
  if (mask != nullptr) {
    const int* entry =
        summary + static_cast<size_t>(mask_row) * segments * 2;
    int first[kMaxSegments / 16];
    int end[kMaxSegments / 16];
#pragma unroll
    for (int n = 0; n < kMaxSegments / 16; ++n) {
      // A segment past the last is the last again: the same minimum.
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

// Tiles [0, full_end) are visible to every row of the block; tiles from
// tile_end on are visible to none. A row that sees no key takes the softmax
// over the whole sequence (every score is `fill`), like the unfused graph.
__device__ __forceinline__ void TileRange(const int* first_s, const int* end_s,
                                          int block_rows, int tile, int seq,
                                          int* full_end, int* tile_end) {
  const int tiles = (seq + tile - 1) / tile;
  int full = seq / tile;  // a trailing partial tile takes the masked path
  int end = 0;
  for (int r = 0; r < block_rows; ++r) {
    full = min(full, first_s[r] / tile);
    end = max(end, end_s[r] == 0 ? tiles : (end_s[r] + tile - 1) / tile);
  }
  *full_end = full;
  *tile_end = end;
}

// grid (splits, blocks). Block (split, y) owns kTiles row tiles, from tile
// kTiles * y on (those below `row_tiles`), and visits key tiles split,
// split + splits, ... With one split the block writes `out`; otherwise its
// partial sums go to the workspace (acc [row tiles][splits][16][depth], row
// maximum and row sum [row tiles][splits][16]) for CombineKernel.
//
// A block of two or three row tiles reads each key and value once for all of
// them. A long cache is read at the memory's bandwidth whatever the rows, so
// two tiles then cost what one does; each tile's sums are those of a block
// that owns it alone (the same operations in the same order, over the same
// key tiles).
//
// Lane (g, t) of a warp (g = lane / 4) holds rows g and g + 8 of a 16-row
// operand. Dims are assigned to lanes so that loads are contiguous: in the
// score product lane t reads the 16-byte vectors 4m + t of a key row (the
// four lanes of a group read 64 contiguous bytes per load), in the value
// product the lanes of group g read dims 8g .. 8g + 7 of the warp's 64.
//
// With a `Layout` of PaddedRowTiles (StreamingAttentionKernelWide) the last
// row tile may hold pad rows, which the block computes and does not write to
// `out`, and the block's prologue has no loop a thread walks alone: the rows'
// mask summaries are reduced by all threads and the query rows are staged by
// loads issued together. The key tiles' operations are RowTiles' ones.
//
// The block's shared arrays are its kernel's (StreamingAttentionKernel,
// StreamingAttentionKernel3, StreamingAttentionKernelWide), per row tile:
// `scratch` aliases the FP32 scores and the overlaid dual-half probabilities
// on 16-byte boundaries, and
// query_s[tile][(slice * 4 + i) * 32 + lane], operand word i of `slice` for
// the lane, so every load reads 32 consecutive words.
constexpr int kQueryWords = kSlices * 4 * 32;

template <int kTiles>
union ScoreProbTile {
  float scores[kTiles][kStreamRows][kStreamTile];
  // Overlaid per key pair kp = key / 2: .x holds __half2(p_hi), .y holds
  // __half2(p_lo).
  uint2 pairs[kTiles][kStreamRows][kStreamTile / 2];
};

template <typename T, int kTiles, bool kHighPrecision, typename Layout>
__device__ __forceinline__ void StreamingAttentionBlock(
    const T* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, const bool* __restrict__ mask,
    const int* __restrict__ summary, int mask_rows, int segments, int seq,
    float fill, Layout layout, int row_tiles, float* __restrict__ ws_acc,
    float* __restrict__ ws_m, float* __restrict__ ws_l, T* __restrict__ out,
    ScoreProbTile<kTiles>* scratch, float (*max_s)[kStreamRows],
    float (*sum_s)[kStreamRows], float (*scale_s)[kStreamRows],
    int (*first_s)[kStreamRows], int (*end_s)[kStreamRows],
    uint32_t (*query_s)[kQueryWords]) {
  constexpr int kWarpDims = kDepth / kStreamWarps;
  constexpr int kNSlices = kWarpDims / 8;

  const int splits = gridDim.x;
  const int split = blockIdx.x;
  const int tile0 = blockIdx.y * kTiles;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc[kTiles][kNSlices][4];
  // The row tiles the block owns (the last block of an odd number owns one),
  // and the mask row of the row whose softmax the thread computes (tid / 16).
  bool owns[kTiles];
  const bool* mask_row[kTiles];
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
#pragma unroll
    for (int ns = 0; ns < kNSlices; ++ns) {
      acc[i][ns][0] = acc[i][ns][1] = acc[i][ns][2] = acc[i][ns][3] = 0.0f;
    }
    owns[i] = kTiles == 1 || tile0 + i < row_tiles;
    mask_row[i] = nullptr;
    if (!owns[i]) {
      continue;
    }
    if constexpr (Layout::kPadded) {
      InitializeRows(tid, layout.Row(tile0 + i, tid >> 4) % mask_rows, mask,
                     summary, segments, seq, first_s[i], end_s[i], max_s[i],
                     sum_s[i]);
    } else {
      if (tid < kStreamRows) {
        InitializeRow(tid, layout.Row(tile0 + i, tid) % mask_rows, mask,
                      summary, segments, seq, first_s[i], end_s[i], max_s[i],
                      sum_s[i]);
      }
    }
    if (mask != nullptr) {
      mask_row[i] =
          mask +
          static_cast<size_t>(layout.Row(tile0 + i, tid >> 4) % mask_rows) *
              seq;
    }
    if constexpr (Layout::kPadded) {
      constexpr int kLoads = kStreamRows * kVectorsPerRow / kStreamThreads;
      int4 loaded[kLoads];
#pragma unroll
      for (int n = 0; n < kLoads; ++n) {
        const int j = tid + n * kStreamThreads;
        loaded[n] = LoadQueryVector(
            q + static_cast<size_t>(layout.Row(tile0 + i, j / kVectorsPerRow)) *
                    kDepth,
            j % kVectorsPerRow);
      }
#pragma unroll
      for (int n = 0; n < kLoads; ++n) {
        const int j = tid + n * kStreamThreads;
        const int row = j / kVectorsPerRow;
        const int vector = j % kVectorsPerRow;
        const int owner = (row & 7) * 4 + (vector & 3);
        const int slice = 2 * (vector >> 2);
        const int high = row >> 3;
        query_s[i][(slice * 4 + high) * 32 + owner] = loaded[n].x;
        query_s[i][(slice * 4 + 2 + high) * 32 + owner] = loaded[n].y;
        query_s[i][((slice + 1) * 4 + high) * 32 + owner] = loaded[n].z;
        query_s[i][((slice + 1) * 4 + 2 + high) * 32 + owner] = loaded[n].w;
      }
    } else {
      for (int j = tid; j < kStreamRows * kVectorsPerRow;
           j += kStreamThreads) {
        const int row = j / kVectorsPerRow;
        const int vector = j % kVectorsPerRow;
        const int4 loaded = LoadQueryVector(
            q + static_cast<size_t>(layout.Row(tile0 + i, row)) * kDepth,
            vector);
        const int owner = (row & 7) * 4 + (vector & 3);
        const int slice = 2 * (vector >> 2);
        const int high = row >> 3;
        query_s[i][(slice * 4 + high) * 32 + owner] = loaded.x;
        query_s[i][(slice * 4 + 2 + high) * 32 + owner] = loaded.y;
        query_s[i][((slice + 1) * 4 + high) * 32 + owner] = loaded.z;
        query_s[i][((slice + 1) * 4 + 2 + high) * 32 + owner] = loaded.w;
      }
    }
  }
  __syncthreads();
  // Each row tile's key tiles are those its rows see, as in a block of its
  // own; the block walks up to the last of them.
  int full_end[kTiles];
  int tile_end[kTiles];
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
    full_end[i] = 0;
    tile_end[i] = 0;
    if (owns[i]) {
      TileRange(first_s[i], end_s[i], kStreamRows, kStreamTile, seq,
                &full_end[i], &tile_end[i]);
    }
  }
  int last = tile_end[0];
#pragma unroll
  for (int i = 1; i < kTiles; ++i) {
    last = max(last, tile_end[i]);
  }

  for (int c = split; c < last; c += splits) {
    const int j0 = c * kStreamTile;
    bool visits[kTiles];
    float s[kTiles][4];
    float u[kTiles][4];
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      visits[i] = kTiles == 1 || c < tile_end[i];
      s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
      u[i][0] = u[i][1] = u[i][2] = u[i][3] = 0.0f;
    }
    // Scores for rows (g, g + 8) x keys (8 * warp + 2t, +1).
    {
      const int key = min(j0 + warp * 8 + g, seq - 1);
      const int4* k_row =
          reinterpret_cast<const int4*>(k + static_cast<size_t>(key) * kDepth) +
          t;
      constexpr int kBatch = 4;
#pragma unroll
      for (int m0 = 0; m0 < kSlices / 2; m0 += kBatch) {
        int4 kv[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          kv[b] = k_row[4 * (m0 + b)];
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
#pragma unroll
          for (int i = 0; i < kTiles; ++i) {
            if (!visits[i]) {
              continue;
            }
            const uint32_t* a = &query_s[i][(2 * (m0 + b)) * 4 * 32 + lane];
            Mma(s[i][0], s[i][1], s[i][2], s[i][3], a[0], a[32], a[64], a[96],
                kv[b].x, kv[b].y);
            Mma(u[i][0], u[i][1], u[i][2], u[i][3], a[128], a[160], a[192],
                a[224], kv[b].z, kv[b].w);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      if (!visits[i]) {
        continue;
      }
      *reinterpret_cast<float2*>(&scratch->scores[i][g][warp * 8 + 2 * t]) =
          make_float2(s[i][0] + u[i][0], s[i][1] + u[i][1]);
      *reinterpret_cast<float2*>(&scratch->scores[i][g + 8][warp * 8 + 2 * t]) =
          make_float2(s[i][2] + u[i][2], s[i][3] + u[i][3]);
    }
    __syncthreads();

    // Online softmax: thread handles row tid / 16, keys 4 * (tid % 16) .. +3.
    // Overwrites its own 16 bytes of scratch->scores with two uint2 (p_hi,
    // p_lo) pairs before the barrier.
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      if (!visits[i]) {
        continue;
      }
      const int row = tid >> 4;
      const int kq = (tid & 15) * 4;
      const int kp = kq >> 1;
      float sc[4];
      *reinterpret_cast<float4*>(&sc[0]) =
          *reinterpret_cast<const float4*>(&scratch->scores[i][row][kq]);
      if (c >= full_end[i]) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          // Keys past the end of the cache do not exist: no weight, even for
          // a row whose scores are all `fill`.
          const int key = j0 + kq + e;
          const bool visible =
              mask_row[i] == nullptr || mask_row[i][min(key, seq - 1)];
          sc[e] = key < seq ? (visible ? sc[e] : fill) : -INFINITY;
        }
      }
      float tile_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1) {
        tile_max =
            fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset));
      }
      const float old_max = max_s[i][row];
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
        scratch->pairs[i][row][kp] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hi01),
                       *reinterpret_cast<const uint32_t*>(&lo01));
        scratch->pairs[i][row][kp + 1] =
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
        scratch->pairs[i][row][kp].x = *reinterpret_cast<const uint32_t*>(&p01);
        scratch->pairs[i][row][kp + 1].x =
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
        max_s[i][row] = new_max;
        sum_s[i][row] = sum_s[i][row] * scale + tile_sum;
        scale_s[i][row] = scale;
      }
    }
    __syncthreads();

    // Values: the warp owns dims [warp * kWarpDims, +kWarpDims); lane (g, t)
    // reads dims 8g .. 8g + 7 of them from keys 2t, 2t + 1, 2t + 8, 2t + 9 of
    // each 16-key slice.
    {
#pragma unroll
      for (int i = 0; i < kTiles; ++i) {
        if (!visits[i]) {
          continue;
        }
        const float scale_lo = scale_s[i][g];
        const float scale_hi = scale_s[i][g + 8];
        if (scale_lo != 1.0f || scale_hi != 1.0f) {
#pragma unroll
          for (int ns = 0; ns < kNSlices; ++ns) {
            acc[i][ns][0] *= scale_lo;
            acc[i][ns][1] *= scale_lo;
            acc[i][ns][2] *= scale_hi;
            acc[i][ns][3] *= scale_hi;
          }
        }
      }
#pragma unroll
      for (int ks = 0; ks < kStreamTile / 16; ++ks) {
        const int key = j0 + 16 * ks + 2 * t;
        const size_t column = static_cast<size_t>(warp) * kWarpDims + g * 8;
        uint32_t words[4][4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int key_w = min(key + (w & 1) + (w >> 1) * 8, seq - 1);
          const int4 loaded = *reinterpret_cast<const int4*>(
              v + static_cast<size_t>(key_w) * kDepth + column);
          words[w][0] = loaded.x;
          words[w][1] = loaded.y;
          words[w][2] = loaded.z;
          words[w][3] = loaded.w;
        }
        auto accum_pass = [&](int i, bool lo_pass) {
          const uint32_t a0 = lo_pass ? scratch->pairs[i][g][8 * ks + t].y
                                      : scratch->pairs[i][g][8 * ks + t].x;
          const uint32_t a1 = lo_pass ? scratch->pairs[i][g + 8][8 * ks + t].y
                                      : scratch->pairs[i][g + 8][8 * ks + t].x;
          const uint32_t a2 = lo_pass
                                  ? scratch->pairs[i][g][8 * ks + 4 + t].y
                                  : scratch->pairs[i][g][8 * ks + 4 + t].x;
          const uint32_t a3 =
              lo_pass ? scratch->pairs[i][g + 8][8 * ks + 4 + t].y
                      : scratch->pairs[i][g + 8][8 * ks + 4 + t].x;
#pragma unroll
          for (int ns = 0; ns < kNSlices; ++ns) {
            const int word = ns >> 1;
            const int shift = (ns & 1) * 16;
            const uint32_t b0 = ((words[0][word] >> shift) & 0xffffu) |
                                ((words[1][word] >> shift) << 16);
            const uint32_t b1 = ((words[2][word] >> shift) & 0xffffu) |
                                ((words[3][word] >> shift) << 16);
            Mma(acc[i][ns][0], acc[i][ns][1], acc[i][ns][2], acc[i][ns][3], a0,
                a1, a2, a3, b0, b1);
          }
        };
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {
          if (!visits[i]) {
            continue;
          }
          if constexpr (kHighPrecision) {
            accum_pass(i, /*lo_pass=*/true);
          }
          accum_pass(i, /*lo_pass=*/false);
        }
      }
    }
    // Wait for every warp to finish reading scratch->pairs before the next
    // iteration overwrites scratch->scores (and before reading max_s/sum_s in
    // the epilogue).
    __syncthreads();
  }

  // acc[i][ns][{0, 1}] are row g, dims 16t + {0, 8} + ns of the warp's range.
  const size_t column = static_cast<size_t>(warp) * kWarpDims + 16 * t;
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
    if (!owns[i]) {
      continue;
    }
    if (splits == 1) {
      const float sum_lo = sum_s[i][g];
      const float sum_hi = sum_s[i][g + 8];
      const float inv_lo = sum_lo > 0.0f ? 1.0f / sum_lo : 0.0f;
      const float inv_hi = sum_hi > 0.0f ? 1.0f / sum_hi : 0.0f;
      T* out_lo =
          out + static_cast<size_t>(layout.Row(tile0 + i, g)) * kDepth + column;
      T* out_hi = out +
                  static_cast<size_t>(layout.Row(tile0 + i, g + 8)) * kDepth +
                  column;
      // A pad row has no row of `out`.
      const bool write_lo = layout.Valid(tile0 + i, g);
      const bool write_hi = layout.Valid(tile0 + i, g + 8);
#pragma unroll
      for (int ns = 0; ns < kNSlices; ns += 2) {
        if (write_lo) {
          *reinterpret_cast<uint32_t*>(out_lo + ns) = PackOutput<T>(
              acc[i][ns][0] * inv_lo, acc[i][ns + 1][0] * inv_lo);
          *reinterpret_cast<uint32_t*>(out_lo + 8 + ns) = PackOutput<T>(
              acc[i][ns][1] * inv_lo, acc[i][ns + 1][1] * inv_lo);
        }
        if (write_hi) {
          *reinterpret_cast<uint32_t*>(out_hi + ns) = PackOutput<T>(
              acc[i][ns][2] * inv_hi, acc[i][ns + 1][2] * inv_hi);
          *reinterpret_cast<uint32_t*>(out_hi + 8 + ns) = PackOutput<T>(
              acc[i][ns][3] * inv_hi, acc[i][ns + 1][3] * inv_hi);
        }
      }
      continue;
    }
    const size_t part = static_cast<size_t>(tile0 + i) * splits + split;
    float* acc_lo = ws_acc + (part * kStreamRows + g) * kDepth + column;
    float* acc_hi = ws_acc + (part * kStreamRows + g + 8) * kDepth + column;
#pragma unroll
    for (int ns = 0; ns < kNSlices; ++ns) {
      acc_lo[ns] = acc[i][ns][0];
      acc_lo[8 + ns] = acc[i][ns][1];
      acc_hi[ns] = acc[i][ns][2];
      acc_hi[8 + ns] = acc[i][ns][3];
    }
    if (tid < kStreamRows) {
      ws_m[part * kStreamRows + tid] = max_s[i][tid];
      ws_l[part * kStreamRows + tid] = sum_s[i][tid];
    }
  }
}

// Clang reports the unroll hints it does not honor in the inlined block at
// the kernel's declaration.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
// Blocks of one or two row tiles: three or two of them fit a multiprocessor.
template <typename T, int kTiles, bool kHighPrecision>
__global__ void __launch_bounds__(kStreamThreads, kTiles == 1 ? 3 : 2)
    StreamingAttentionKernel(const T* __restrict__ q,
                             const __half* __restrict__ k,
                             const __half* __restrict__ v,
                             const bool* __restrict__ mask,
                             const int* __restrict__ summary, int mask_rows,
                             int segments, int seq, float fill,
                             RowTiles layout, int row_tiles,
                             float* __restrict__ ws_acc,
                             float* __restrict__ ws_m,
                             float* __restrict__ ws_l, T* __restrict__ out) {
  __shared__ __align__(16) ScoreProbTile<kTiles> scratch_s;
  __shared__ float max_s[kTiles][kStreamRows];
  __shared__ float sum_s[kTiles][kStreamRows];
  __shared__ float scale_s[kTiles][kStreamRows];
  __shared__ int first_s[kTiles][kStreamRows];
  __shared__ int end_s[kTiles][kStreamRows];
  __shared__ uint32_t query_s[kTiles][kQueryWords];
  StreamingAttentionBlock<T, kTiles, kHighPrecision>(
      q, k, v, mask, summary, mask_rows, segments, seq, fill, layout,
      row_tiles, ws_acc, ws_m, ws_l, out, &scratch_s, max_s, sum_s, scale_s,
      first_s, end_s, query_s);
}

// Blocks of three row tiles (48 rows: the six tokens of eight query heads a
// verify step may take) read each key and value once for the three. Their
// shared arrays are past the 48 KB a kernel may declare, so they are the
// launch's dynamic shared memory (kThreeTileSharedBytes, which the kernel's
// cudaFuncAttributeMaxDynamicSharedMemorySize must allow), and one block
// takes a multiprocessor.
constexpr int kThreeTiles = 3;
struct ThreeTileShared {
  ScoreProbTile<kThreeTiles> scratch;
  uint32_t query[kThreeTiles][kQueryWords];
  float max[kThreeTiles][kStreamRows];
  float sum[kThreeTiles][kStreamRows];
  float scale[kThreeTiles][kStreamRows];
  int first[kThreeTiles][kStreamRows];
  int end[kThreeTiles][kStreamRows];
};
constexpr size_t kThreeTileSharedBytes = sizeof(ThreeTileShared);
static_assert(offsetof(ThreeTileShared, scratch) == 0 &&
                  kThreeTileSharedBytes == 62400,
              "scratch starts at 0 and ThreeTileShared stays 62,400 bytes");

template <typename T, bool kHighPrecision>
__global__ void __launch_bounds__(kStreamThreads, 1)
    StreamingAttentionKernel3(const T* __restrict__ q,
                              const __half* __restrict__ k,
                              const __half* __restrict__ v,
                              const bool* __restrict__ mask,
                              const int* __restrict__ summary, int mask_rows,
                              int segments, int seq, float fill,
                              RowTiles layout, int row_tiles,
                              float* __restrict__ ws_acc,
                              float* __restrict__ ws_m,
                              float* __restrict__ ws_l, T* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char shared_s[];
  ThreeTileShared* shared = reinterpret_cast<ThreeTileShared*>(shared_s);
  StreamingAttentionBlock<T, kThreeTiles, kHighPrecision>(
      q, k, v, mask, summary, mask_rows, segments, seq, fill, layout,
      row_tiles, ws_acc, ws_m, ws_l, out, &shared->scratch, shared->max,
      shared->sum, shared->scale, shared->first, shared->end, shared->query);
}

// Blocks of three row tiles of several KV heads and of any number of tokens:
// grid (splits, blocks of three row tiles, KV heads). Block (split, y, head)
// is StreamingAttentionKernel3's block (split, y) over the head's queries
// (q and out [heads][rows][depth], rows = 16 / chunk * tokens), keys and
// values (k and v [heads][seq][depth]) and partial sums (the workspace's
// arrays hold [heads][row tiles][splits][16] parts), with the mask and its
// summary shared by the heads. One block takes a multiprocessor: its 230 or
// so registers a thread let the compiler issue a key tile's sixteen loads
// before the products that consume them, where the blocks of one and two row
// tiles, at their register limits, load a row at a time between products.
template <typename T, bool kHighPrecision>
__global__ void __launch_bounds__(kStreamThreads, 1)
    StreamingAttentionKernelWide(const T* __restrict__ q,
                                 const __half* __restrict__ k,
                                 const __half* __restrict__ v,
                                 const bool* __restrict__ mask,
                                 const int* __restrict__ summary,
                                 int mask_rows, int segments, int seq,
                                 float fill, PaddedRowTiles layout,
                                 int row_tiles, float* __restrict__ ws_acc,
                                 float* __restrict__ ws_m,
                                 float* __restrict__ ws_l,
                                 T* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char shared_s[];
  ThreeTileShared* shared = reinterpret_cast<ThreeTileShared*>(shared_s);
  const size_t head = blockIdx.z;
  const size_t q_head =
      head * (static_cast<size_t>(layout.tokens) *
              (kStreamRows >> layout.chunk_shift) * kDepth);
  const size_t kv_head = head * (static_cast<size_t>(seq) * kDepth);
  const size_t part_rows =
      head * (static_cast<size_t>(row_tiles) * gridDim.x * kStreamRows);
  StreamingAttentionBlock<T, kThreeTiles, kHighPrecision>(
      q + q_head, k + kv_head, v + kv_head, mask, summary, mask_rows, segments,
      seq, fill, layout, row_tiles, ws_acc + part_rows * kDepth,
      ws_m + part_rows, ws_l + part_rows, out + q_head, &shared->scratch,
      shared->max, shared->sum, shared->scale, shared->first, shared->end,
      shared->query);
}
#pragma clang diagnostic pop

// One block per query row: merges the partial sums of the splits.
constexpr int kCombineThreads = 256;
constexpr int kCombineWarps = kCombineThreads / 32;

template <typename T, bool kHighPrecision>
__global__ void __launch_bounds__(kCombineThreads)
    CombineKernel(const float* __restrict__ ws_acc,
                  const float* __restrict__ ws_m,
                  const float* __restrict__ ws_l, int splits,
                  RowTiles layout, T* __restrict__ out) {
  constexpr int kElems = kDepth / kCombineThreads;  // dims per thread
  __shared__ float max_s[kCombineWarps];
  const int row = blockIdx.x;
  const int r = row % kStreamRows;
  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(row / kStreamRows) * splits;
  float m = -INFINITY;
  for (int s = tid; s < splits; s += kCombineThreads) {
    m = fmaxf(m, ws_m[(base + s) * kStreamRows + r]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
  }
  if ((tid & 31) == 0) {
    max_s[tid >> 5] = m;
  }
  __syncthreads();
  m = max_s[0];
#pragma unroll
  for (int w = 1; w < kCombineWarps; ++w) {
    m = fmaxf(m, max_s[w]);
  }
  float l = 0.0f;
  float acc[kElems];
#pragma unroll
  for (int e = 0; e < kElems; ++e) {
    acc[e] = 0.0f;
  }
  for (int s = 0; s < splits; ++s) {
    const size_t idx = (base + s) * kStreamRows + r;
    const float ms = ws_m[idx];
    const float w =
        ms > -INFINITY ? (kHighPrecision ? expf(ms - m) : __expf(ms - m))
                       : 0.0f;
    l = fmaf(w, ws_l[idx], l);
    const float* part = ws_acc + idx * kDepth + tid * kElems;
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      acc[e] = fmaf(w, part[e], acc[e]);
    }
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  static_assert(kElems == 2, "one packed word per thread");
  *reinterpret_cast<uint32_t*>(
      out + static_cast<size_t>(layout.Row(row / kStreamRows, r)) * kDepth +
      tid * kElems) = PackOutput<T>(acc[0] * inv, acc[1] * inv);
}

// CombineKernel for StreamingAttentionKernelWide's parts: grid (16 * row
// tiles, KV heads), one block per query row of a head; a pad row's block
// writes nothing. The same sums in the same order (the bits of CombineKernel
// over the same parts), with the parts of kCombineBatch splits loaded before
// they are folded: a row's merge waits for splits / kCombineBatch loads in
// turn rather than for one per split.
constexpr int kCombineBatch = 8;

template <typename T, bool kHighPrecision>
__global__ void __launch_bounds__(kCombineThreads)
    CombineWideKernel(const float* __restrict__ ws_acc,
                      const float* __restrict__ ws_m,
                      const float* __restrict__ ws_l, int splits,
                      PaddedRowTiles layout, int row_tiles,
                      T* __restrict__ out) {
  constexpr int kElems = kDepth / kCombineThreads;  // dims per thread
  static_assert(kElems == 2, "one packed word per thread");
  __shared__ float max_s[kCombineWarps];
  const int tile = blockIdx.x / kStreamRows;
  const int r = blockIdx.x % kStreamRows;
  if (!layout.Valid(tile, r)) {
    return;
  }
  const size_t head = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t base = (head * row_tiles + tile) * splits;
  float m = -INFINITY;
  for (int s = tid; s < splits; s += kCombineThreads) {
    m = fmaxf(m, ws_m[(base + s) * kStreamRows + r]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
  }
  if ((tid & 31) == 0) {
    max_s[tid >> 5] = m;
  }
  __syncthreads();
  m = max_s[0];
#pragma unroll
  for (int w = 1; w < kCombineWarps; ++w) {
    m = fmaxf(m, max_s[w]);
  }
  float l = 0.0f;
  float acc[kElems] = {0.0f, 0.0f};
  for (int s0 = 0; s0 < splits; s0 += kCombineBatch) {
    float ms[kCombineBatch];
    float ls[kCombineBatch];
    float part[kCombineBatch][kElems];
#pragma unroll
    for (int b = 0; b < kCombineBatch; ++b) {
      // A split past the last is the last again, loaded and not folded.
      const size_t idx =
          (base + min(s0 + b, splits - 1)) * kStreamRows + r;
      ms[b] = ws_m[idx];
      ls[b] = ws_l[idx];
      part[b][0] = ws_acc[idx * kDepth + tid * kElems];
      part[b][1] = ws_acc[idx * kDepth + tid * kElems + 1];
    }
#pragma unroll
    for (int b = 0; b < kCombineBatch; ++b) {
      if (s0 + b < splits) {
        const float w =
            ms[b] > -INFINITY
                ? (kHighPrecision ? expf(ms[b] - m) : __expf(ms[b] - m))
                : 0.0f;
        l = fmaf(w, ls[b], l);
        acc[0] = fmaf(w, part[b][0], acc[0]);
        acc[1] = fmaf(w, part[b][1], acc[1]);
      }
    }
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  const size_t row =
      head * (static_cast<size_t>(layout.tokens) *
              (kStreamRows >> layout.chunk_shift)) +
      layout.Row(tile, r);
  *reinterpret_cast<uint32_t*>(out + row * kDepth + tid * kElems) =
      PackOutput<T>(acc[0] * inv, acc[1] * inv);
}

// StreamingAttentionKernelWide's blocks over INT8 per-tensor quantized caches
// as the model stores them: keys as rows k [heads][seq][depth] and values as
// columns v [heads][depth][seq], real = (quantized - zero point) * scale.
//
// The cache bytes are the tensor-core operands: a byte goes into a product as
// the FP16 value of quantized - zero point, which is exact (a magnitude of at
// most 255), the key scale multiplies the FP32 scores and the value scale the
// FP32 sums. No value is rounded to FP16 and no dequantized copy of a cache
// exists.
//
// A 16-byte load is four words of four bytes, and a word is the B operand of
// one product: bytes 0 and 1 are the lane's first operand word, bytes 2 and 3
// its second. A lane reads half the bytes per key tile that the FP16 block
// reads, in half the loads, and every byte of a key tile once.
//
// Scores: a key is a row of 512 bytes. Lane (g, t) of warp w reads the
// vectors 4m + t (m < 8) of key 8w + g, so the four lanes of a group read 64
// contiguous bytes per load and a warp eight keys, and word u of vector
// 4m + t is k-slice 4m + u: the slice's k index 2t + e is dim
// 64m + 16t + 4u + e and its k index 2t + 8 + e is dim 64m + 16t + 4u + 2 + e
// (e < 2). The query words are staged to match (Int8QueryLane,
// Int8QuerySlice).
//
// Values: a dim is a column of `seq` bytes. For each of its eight dims
// 64w + 8g + ns, lane (g, t) reads the 16 keys 16t .. 16t + 15 of the key
// tile, so the four lanes of a group read the 64 keys of a column and a warp
// eight columns, and word e of the vector is one product whose k index
// 2t + f is key 16t + 4e + f and whose k index 2t + 8 + f is key
// 16t + 4e + 2 + f (f < 2): the probability pairs Int8ProbPair(t, e) and the
// next one.
constexpr int kInt8KeyVectors = kDepth / 64;  // 16-byte loads of a key, a lane

// The lane t of a group that holds query vector `vector` (dims 8 * vector to
// 8 * vector + 7 of a query row), and the k-slice of its words x and y; z and
// w are the next slice's.
__host__ __device__ constexpr int Int8QueryLane(int vector) {
  return (vector >> 1) & 3;
}
__host__ __device__ constexpr int Int8QuerySlice(int vector) {
  return 4 * (vector >> 3) + 2 * (vector & 1);
}
// The 16-byte vector of a key row that lane t reads at its load m.
__host__ __device__ constexpr int Int8KeyVector(int m, int t) {
  return 4 * m + t;
}
// The probability pair (two keys of the key tile) that goes with bytes 0 and
// 1 of word `word` of lane t's value vector; bytes 2 and 3 go with the next.
__host__ __device__ constexpr int Int8ProbPair(int t, int word) {
  return 8 * t + 2 * word;
}

// Every query word meets the key bytes of its own four dims, and the 32
// k-slices cover the 512 dims once.
constexpr bool Int8ScoreLayoutIsExact() {
  bool seen[kDepth] = {};
  for (int vector = 0; vector < kVectorsPerRow; ++vector) {
    for (int half = 0; half < 2; ++half) {  // {x, y}, then {z, w}
      const int slice = Int8QuerySlice(vector) + half;
      const int query_dim = 8 * vector + 4 * half;
      const int key_dim = 16 * Int8KeyVector(slice / 4, Int8QueryLane(vector)) +
                          4 * (slice % 4);
      if (query_dim != key_dim) return false;
      for (int e = 0; e < 4; ++e) {
        if (seen[query_dim + e]) return false;
        seen[query_dim + e] = true;
      }
    }
  }
  for (int d = 0; d < kDepth; ++d) {
    if (!seen[d]) return false;
  }
  return true;
}

// Byte 4 * word + e of lane t's value vector is the key its probability word
// holds, and the four lanes' sixteen operands cover the 64 keys once.
constexpr bool Int8ValueLayoutIsExact() {
  bool seen[kStreamTile] = {};
  for (int t = 0; t < 4; ++t) {
    for (int word = 0; word < 4; ++word) {
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * t + 4 * word + e;
        if (key != 2 * (Int8ProbPair(t, word) + e / 2) + e % 2 || seen[key]) {
          return false;
        }
        seen[key] = true;
      }
    }
  }
  for (int j = 0; j < kStreamTile; ++j) {
    if (!seen[j]) return false;
  }
  return true;
}

static_assert(Int8ScoreLayoutIsExact() && Int8ValueLayoutIsExact(),
              "the INT8 operands pair every query dim with its key byte and "
              "every probability with its value byte, each once");
static_assert(kInt8KeyVectors * 4 == kSlices && kStreamTile == 64,
              "four k-slices per key load; four 16-key value vectors per tile");

// Bytes 2 * pair and 2 * pair + 1 of `word`, INT8 values, less `zero`, as two
// FP16 values in one word. Exact: the magnitudes are at most 255.
__device__ __forceinline__ uint32_t Int8PairToHalfWord(int word, int pair,
                                                       int zero) {
  const uint32_t bits = static_cast<uint32_t>(word) >> (16 * pair);
  const int lo = static_cast<int8_t>(bits) - zero;
  const int hi = static_cast<int8_t>(bits >> 8) - zero;
  const __half2 packed = __halves2half2(__int2half_rn(lo), __int2half_rn(hi));
  return *reinterpret_cast<const uint32_t*>(&packed);
}

// StreamingAttentionBlock for blocks of three padded row tiles over INT8
// caches: block (split, y) of a KV head, its partial sums and its shared
// arrays are that block's, and so are the rows' mask summaries, the staging
// of the query rows by loads issued together, the key tiles a row tile
// visits, the online softmax and the pad rows. The products differ: their
// cache operands are the bytes described above, the scores are scaled by
// `k_scale` on their way to the softmax, and the sums by `v_scale` on their
// way out (to `out` with one split, to the workspace otherwise, so that the
// merge of the splits is CombineWideKernel's as it is).
//
// `seq` is a multiple of 16. The keys of a last partial key tile past the
// end of the cache are read as the last key (rows) and as the last 16 keys
// (columns), which stay whole 16-byte vectors, and carry no weight.
template <typename T, bool kHighPrecision>
__device__ __forceinline__ void StreamingAttentionBlockInt8(
    const T* __restrict__ q, const int8_t* __restrict__ k,
    const int8_t* __restrict__ v, float k_scale, int k_zero, float v_scale,
    int v_zero, const bool* __restrict__ mask, const int* __restrict__ summary,
    int mask_rows, int segments, int seq, float fill, PaddedRowTiles layout,
    int row_tiles, float* __restrict__ ws_acc, float* __restrict__ ws_m,
    float* __restrict__ ws_l, T* __restrict__ out,
    ScoreProbTile<kThreeTiles>* scratch, float (*max_s)[kStreamRows],
    float (*sum_s)[kStreamRows], float (*scale_s)[kStreamRows],
    int (*first_s)[kStreamRows], int (*end_s)[kStreamRows],
    uint32_t (*query_s)[kQueryWords]) {
  constexpr int kTiles = kThreeTiles;
  constexpr int kWarpDims = kDepth / kStreamWarps;
  constexpr int kNSlices = kWarpDims / 8;

  const int splits = gridDim.x;
  const int split = blockIdx.x;
  const int tile0 = blockIdx.y * kTiles;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc[kTiles][kNSlices][4];
  // The row tiles the block owns (the last block of a head may own fewer),
  // and the mask row of the row whose softmax the thread computes (tid / 16).
  bool owns[kTiles];
  const bool* mask_row[kTiles];
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
#pragma unroll
    for (int ns = 0; ns < kNSlices; ++ns) {
      acc[i][ns][0] = acc[i][ns][1] = acc[i][ns][2] = acc[i][ns][3] = 0.0f;
    }
    owns[i] = tile0 + i < row_tiles;
    mask_row[i] = nullptr;
    if (!owns[i]) {
      continue;
    }
    InitializeRows(tid, layout.Row(tile0 + i, tid >> 4) % mask_rows, mask,
                   summary, segments, seq, first_s[i], end_s[i], max_s[i],
                   sum_s[i]);
    if (mask != nullptr) {
      mask_row[i] = mask + static_cast<size_t>(layout.Row(tile0 + i, tid >> 4) %
                                               mask_rows) *
                               seq;
    }
    constexpr int kLoads = kStreamRows * kVectorsPerRow / kStreamThreads;
    int4 loaded[kLoads];
#pragma unroll
    for (int n = 0; n < kLoads; ++n) {
      const int j = tid + n * kStreamThreads;
      loaded[n] = LoadQueryVector(
          q + static_cast<size_t>(layout.Row(tile0 + i, j / kVectorsPerRow)) *
                  kDepth,
          j % kVectorsPerRow);
    }
#pragma unroll
    for (int n = 0; n < kLoads; ++n) {
      const int j = tid + n * kStreamThreads;
      const int row = j / kVectorsPerRow;
      const int vector = j % kVectorsPerRow;
      const int owner = (row & 7) * 4 + Int8QueryLane(vector);
      const int slice = Int8QuerySlice(vector);
      const int high = row >> 3;
      query_s[i][(slice * 4 + high) * 32 + owner] = loaded[n].x;
      query_s[i][(slice * 4 + 2 + high) * 32 + owner] = loaded[n].y;
      query_s[i][((slice + 1) * 4 + high) * 32 + owner] = loaded[n].z;
      query_s[i][((slice + 1) * 4 + 2 + high) * 32 + owner] = loaded[n].w;
    }
  }
  __syncthreads();
  // Each row tile's key tiles are those its rows see, as in a block of its
  // own; the block walks up to the last of them.
  int full_end[kTiles];
  int tile_end[kTiles];
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
    full_end[i] = 0;
    tile_end[i] = 0;
    if (owns[i]) {
      TileRange(first_s[i], end_s[i], kStreamRows, kStreamTile, seq,
                &full_end[i], &tile_end[i]);
    }
  }
  int last = tile_end[0];
#pragma unroll
  for (int i = 1; i < kTiles; ++i) {
    last = max(last, tile_end[i]);
  }

  for (int c = split; c < last; c += splits) {
    const int j0 = c * kStreamTile;
    bool visits[kTiles];
    float s[kTiles][4];
    float u[kTiles][4];
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      visits[i] = c < tile_end[i];
      s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
      u[i][0] = u[i][1] = u[i][2] = u[i][3] = 0.0f;
    }
    // Scores for rows (g, g + 8) x keys (8 * warp + 2t, +1): the lane reads
    // the bytes of key 8 * warp + g.
    {
      const int key = min(j0 + warp * 8 + g, seq - 1);
      const int4* k_row =
          reinterpret_cast<const int4*>(k + static_cast<size_t>(key) * kDepth);
      constexpr int kBatch = 4;
#pragma unroll
      for (int m0 = 0; m0 < kInt8KeyVectors; m0 += kBatch) {
        int4 kv[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          kv[b] = k_row[Int8KeyVector(m0 + b, t)];
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          const int words[4] = {kv[b].x, kv[b].y, kv[b].z, kv[b].w};
#pragma unroll
          for (int word = 0; word < 4; ++word) {
            const int slice = 4 * (m0 + b) + word;
            const uint32_t b0 = Int8PairToHalfWord(words[word], 0, k_zero);
            const uint32_t b1 = Int8PairToHalfWord(words[word], 1, k_zero);
#pragma unroll
            for (int i = 0; i < kTiles; ++i) {
              if (!visits[i]) {
                continue;
              }
              const uint32_t* a = &query_s[i][slice * 4 * 32 + lane];
              // Two chains of sums, as the FP16 block keeps.
              if (word % 2 == 0) {
                Mma(s[i][0], s[i][1], s[i][2], s[i][3], a[0], a[32], a[64],
                    a[96], b0, b1);
              } else {
                Mma(u[i][0], u[i][1], u[i][2], u[i][3], a[0], a[32], a[64],
                    a[96], b0, b1);
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      if (!visits[i]) {
        continue;
      }
      *reinterpret_cast<float2*>(&scratch->scores[i][g][warp * 8 + 2 * t]) =
          make_float2(k_scale * (s[i][0] + u[i][0]),
                      k_scale * (s[i][1] + u[i][1]));
      *reinterpret_cast<float2*>(&scratch->scores[i][g + 8][warp * 8 + 2 * t]) =
          make_float2(k_scale * (s[i][2] + u[i][2]),
                      k_scale * (s[i][3] + u[i][3]));
    }
    __syncthreads();

    // Online softmax: thread handles row tid / 16, keys 4 * (tid % 16) .. +3.
    // Overwrites its own 16 bytes of scratch->scores with two uint2 (p_hi,
    // p_lo) pairs before the barrier.
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
      if (!visits[i]) {
        continue;
      }
      const int row = tid >> 4;
      const int kq = (tid & 15) * 4;
      const int kp = kq >> 1;
      float sc[4];
      *reinterpret_cast<float4*>(&sc[0]) =
          *reinterpret_cast<const float4*>(&scratch->scores[i][row][kq]);
      if (c >= full_end[i]) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          // Keys past the end of the cache do not exist: no weight, even for
          // a row whose scores are all `fill`.
          const int key = j0 + kq + e;
          const bool visible =
              mask_row[i] == nullptr || mask_row[i][min(key, seq - 1)];
          sc[e] = key < seq ? (visible ? sc[e] : fill) : -INFINITY;
        }
      }
      float tile_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1) {
        tile_max =
            fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset));
      }
      const float old_max = max_s[i][row];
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
        scratch->pairs[i][row][kp] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&hi01),
                       *reinterpret_cast<const uint32_t*>(&lo01));
        scratch->pairs[i][row][kp + 1] =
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
        scratch->pairs[i][row][kp].x = *reinterpret_cast<const uint32_t*>(&p01);
        scratch->pairs[i][row][kp + 1].x =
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
        max_s[i][row] = new_max;
        sum_s[i][row] = sum_s[i][row] * scale + tile_sum;
        scale_s[i][row] = scale;
      }
    }
    __syncthreads();

    // Values: the warp owns dims [warp * kWarpDims, +kWarpDims); lane (g, t)
    // reads keys 16t .. 16t + 15 of the key tile from each of the columns
    // 8g .. 8g + 7 of them.
    {
#pragma unroll
      for (int i = 0; i < kTiles; ++i) {
        if (!visits[i]) {
          continue;
        }
        const float scale_lo = scale_s[i][g];
        const float scale_hi = scale_s[i][g + 8];
        if (scale_lo != 1.0f || scale_hi != 1.0f) {
#pragma unroll
          for (int ns = 0; ns < kNSlices; ++ns) {
            acc[i][ns][0] *= scale_lo;
            acc[i][ns][1] *= scale_lo;
            acc[i][ns][2] *= scale_hi;
            acc[i][ns][3] *= scale_hi;
          }
        }
      }
      const int8_t* v_keys =
          v + (static_cast<size_t>(warp) * kWarpDims + g * 8) * seq +
          min(j0 + 16 * t, seq - 16);
      constexpr int kBatch = 4;
#pragma unroll
      for (int ns0 = 0; ns0 < kNSlices; ns0 += kBatch) {
        int4 vv[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          vv[b] = *reinterpret_cast<const int4*>(
              v_keys + static_cast<size_t>(ns0 + b) * seq);
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          const int ns = ns0 + b;
          const int words[4] = {vv[b].x, vv[b].y, vv[b].z, vv[b].w};
#pragma unroll
          for (int word = 0; word < 4; ++word) {
            // A word is converted just before its products, so that a lane
            // holds no converted operand past them: the block's registers
            // are its sums and the bytes it loaded.
            const uint32_t b0 = Int8PairToHalfWord(words[word], 0, v_zero);
            const uint32_t b1 = Int8PairToHalfWord(words[word], 1, v_zero);
            const int kp = Int8ProbPair(t, word);
            auto accum_pass = [&](int i, bool lo_pass) {
              const uint32_t a0 = lo_pass ? scratch->pairs[i][g][kp].y
                                          : scratch->pairs[i][g][kp].x;
              const uint32_t a1 = lo_pass ? scratch->pairs[i][g + 8][kp].y
                                          : scratch->pairs[i][g + 8][kp].x;
              const uint32_t a2 = lo_pass ? scratch->pairs[i][g][kp + 1].y
                                          : scratch->pairs[i][g][kp + 1].x;
              const uint32_t a3 = lo_pass ? scratch->pairs[i][g + 8][kp + 1].y
                                          : scratch->pairs[i][g + 8][kp + 1].x;
              Mma(acc[i][ns][0], acc[i][ns][1], acc[i][ns][2], acc[i][ns][3],
                  a0, a1, a2, a3, b0, b1);
            };
#pragma unroll
            for (int i = 0; i < kTiles; ++i) {
              if (!visits[i]) {
                continue;
              }
              if constexpr (kHighPrecision) {
                accum_pass(i, /*lo_pass=*/true);
              }
              accum_pass(i, /*lo_pass=*/false);
            }
          }
        }
      }
    }
    // Wait for every warp to finish reading scratch->pairs before the next
    // iteration overwrites scratch->scores (and before reading max_s/sum_s in
    // the epilogue).
    __syncthreads();
  }

  // acc[i][ns][{0, 1}] are row g, dims 16t + {0, 8} + ns of the warp's range.
  const size_t column = static_cast<size_t>(warp) * kWarpDims + 16 * t;
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
    if (!owns[i]) {
      continue;
    }
    if (splits == 1) {
      const float sum_lo = sum_s[i][g];
      const float sum_hi = sum_s[i][g + 8];
      const float inv_lo = sum_lo > 0.0f ? v_scale / sum_lo : 0.0f;
      const float inv_hi = sum_hi > 0.0f ? v_scale / sum_hi : 0.0f;
      T* out_lo =
          out + static_cast<size_t>(layout.Row(tile0 + i, g)) * kDepth + column;
      T* out_hi = out +
                  static_cast<size_t>(layout.Row(tile0 + i, g + 8)) * kDepth +
                  column;
      // A pad row has no row of `out`.
      const bool write_lo = layout.Valid(tile0 + i, g);
      const bool write_hi = layout.Valid(tile0 + i, g + 8);
#pragma unroll
      for (int ns = 0; ns < kNSlices; ns += 2) {
        if (write_lo) {
          *reinterpret_cast<uint32_t*>(out_lo + ns) =
              PackOutput<T>(acc[i][ns][0] * inv_lo, acc[i][ns + 1][0] * inv_lo);
          *reinterpret_cast<uint32_t*>(out_lo + 8 + ns) =
              PackOutput<T>(acc[i][ns][1] * inv_lo, acc[i][ns + 1][1] * inv_lo);
        }
        if (write_hi) {
          *reinterpret_cast<uint32_t*>(out_hi + ns) =
              PackOutput<T>(acc[i][ns][2] * inv_hi, acc[i][ns + 1][2] * inv_hi);
          *reinterpret_cast<uint32_t*>(out_hi + 8 + ns) =
              PackOutput<T>(acc[i][ns][3] * inv_hi, acc[i][ns + 1][3] * inv_hi);
        }
      }
      continue;
    }
    // The partial sums in real units: the merge of the splits knows no scale.
    const size_t part = static_cast<size_t>(tile0 + i) * splits + split;
    float* acc_lo = ws_acc + (part * kStreamRows + g) * kDepth + column;
    float* acc_hi = ws_acc + (part * kStreamRows + g + 8) * kDepth + column;
#pragma unroll
    for (int ns = 0; ns < kNSlices; ++ns) {
      acc_lo[ns] = acc[i][ns][0] * v_scale;
      acc_lo[8 + ns] = acc[i][ns][1] * v_scale;
      acc_hi[ns] = acc[i][ns][2] * v_scale;
      acc_hi[8 + ns] = acc[i][ns][3] * v_scale;
    }
    if (tid < kStreamRows) {
      ws_m[part * kStreamRows + tid] = max_s[i][tid];
      ws_l[part * kStreamRows + tid] = sum_s[i][tid];
    }
  }
}

// StreamingAttentionKernelWide over INT8 caches: grid (splits, blocks of
// three row tiles, KV heads), the same shared memory (kThreeTileSharedBytes,
// which the kernel's cudaFuncAttributeMaxDynamicSharedMemorySize must allow)
// and one block per multiprocessor. k and v hold a head's seq * depth bytes
// one head after the other, keys as rows and values as columns.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
template <typename T, bool kHighPrecision>
__global__ void __launch_bounds__(kStreamThreads, 1)
    StreamingAttentionKernelWideInt8(
        const T* __restrict__ q, const int8_t* __restrict__ k,
        const int8_t* __restrict__ v, float k_scale, int k_zero, float v_scale,
        int v_zero, const bool* __restrict__ mask,
        const int* __restrict__ summary, int mask_rows, int segments, int seq,
        float fill, PaddedRowTiles layout, int row_tiles,
        float* __restrict__ ws_acc, float* __restrict__ ws_m,
        float* __restrict__ ws_l, T* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char shared_s[];
  ThreeTileShared* shared = reinterpret_cast<ThreeTileShared*>(shared_s);
  const size_t head = blockIdx.z;
  const size_t q_head = head * (static_cast<size_t>(layout.tokens) *
                                (kStreamRows >> layout.chunk_shift) * kDepth);
  const size_t kv_head = head * (static_cast<size_t>(seq) * kDepth);
  const size_t part_rows =
      head * (static_cast<size_t>(row_tiles) * gridDim.x * kStreamRows);
  StreamingAttentionBlockInt8<T, kHighPrecision>(
      q + q_head, k + kv_head, v + kv_head, k_scale, k_zero, v_scale, v_zero,
      mask, summary, mask_rows, segments, seq, fill, layout, row_tiles,
      ws_acc + part_rows * kDepth, ws_m + part_rows, ws_l + part_rows,
      out + q_head, &shared->scratch, shared->max, shared->sum, shared->scale,
      shared->first, shared->end, shared->query);
}
#pragma clang diagnostic pop

// The split count bounds the workspace, which is sized from the shapes alone
// (the plan may be built on another device than the one that runs it).
int MaxSplits(int rows, int seq) {
  const int tiles = (seq + kStreamTile - 1) / kStreamTile;
  const int wanted = kMaxStreamSplits / (rows / kStreamRows);
  return wanted < 1 ? 1 : (wanted < tiles ? wanted : tiles);
}

int SegmentCount(int mask_rows) {
  const int wanted = 128 / mask_rows;
  return wanted < 1 ? 1 : (wanted > kMaxSegments ? kMaxSegments : wanted);
}

size_t SummaryBytes(int mask_rows) {
  const size_t bytes =
      static_cast<size_t>(mask_rows) * SegmentCount(mask_rows) * 2 * sizeof(int);
  return (bytes + 255) / 256 * 256;
}

// `split_rows`: the rows of the launch whose split count this one takes
// (Launch).
size_t StreamingWorkspaceBytes(int rows, int split_rows, int mask_rows,
                               int seq) {
  const size_t parts = static_cast<size_t>(rows) * MaxSplits(split_rows, seq);
  return SummaryBytes(mask_rows) +
         parts * (static_cast<size_t>(kDepth) + 2) * sizeof(float);
}

// The shape for the tiled kernel, if it takes it.
bool TiledShape(int rows, int mask_rows, int seq,
                LiteRtNvidiaAttentionShape* shape) {
  *shape = {/*heads=*/1, rows, mask_rows, kDepth, /*cache_len=*/seq,
            /*new_len=*/0};
  return rows >= kMinTiledRows && LiteRtNvidiaTiledAttentionSupports(shape);
}

// Whether the token launch's blocks may own three row tiles: -1 asks the
// environment (LITERT_NVIDIA_GLOBAL_ATTENTION_THREE_TILES=0 says no).
std::atomic<int> three_row_tiles{-1};

bool ThreeRowTilesEnabled() {
  const int forced = three_row_tiles.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_GLOBAL_ATTENTION_THREE_TILES");
    return value == nullptr || value[0] == '\0' ||
           std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

// Whether the streaming kernel uses dual-half probability accumulation and
// exact expf: -1 asks the environment
// (LITERT_NVIDIA_GLOBAL_ATTENTION_HIGH_PRECISION=0 disables it).
std::atomic<int> high_precision_override{-1};

bool HighPrecisionEnabled() {
  const int forced = high_precision_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_GLOBAL_ATTENTION_HIGH_PRECISION");
    return value == nullptr || value[0] == '\0' ||
           std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

// What each device answered when asked for the blocks of three row tiles
// (AskThreeRowTiles), per precision mode and query type: 0 not asked, 1
// granted, -1 refused. A kernel's shared memory limit is set per device and
// kernel specialization, so one specialization's or device's answer is not
// another's.
constexpr int kMaxDevices = 64;
std::atomic<int> three_row_tiles_granted[2][2][kMaxDevices];

void ResetThreeRowTilesGranted() {
  for (auto& precision : three_row_tiles_granted) {
    for (auto& type : precision) {
      for (std::atomic<int>& granted : type) {
        granted.store(0, std::memory_order_release);
      }
    }
  }
}

// Asks `device`, the current one, for the shared memory of a block of three
// row tiles, past the 48 KB every device grants a block (compute capability
// 8.9 grants 99 KB): 1 granted, -1 the device has no such blocks, 0 it could
// not be asked now. The launch that asks may be recorded by a stream capture
// (TensorRT-RTX's or the dispatch library's): setting the kernel's limit is
// not a launch, and the thread's capture mode is relaxed around it so that
// no capture under way is failed by it. An answer that is not the device's
// own (0) is not remembered: this launch takes blocks of two and the next
// one asks again.
template <typename T, bool kHighPrecision>
int AskThreeRowTiles(int device) {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int granted_bytes = 0;
  cudaError_t status = cudaDeviceGetAttribute(
      &granted_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  int result = 0;
  if (status == cudaSuccess &&
      granted_bytes < static_cast<int>(kThreeTileSharedBytes)) {
    result = -1;
  } else if (status == cudaSuccess) {
    status = cudaFuncSetAttribute(
        StreamingAttentionKernel3<T, kHighPrecision>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kThreeTileSharedBytes));
    if (status == cudaSuccess) {
      result = 1;
    }
  }
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (result == 0 && status != cudaSuccess) {
    // Not a launch's error: the launches that follow read the last one.
    static_cast<void>(cudaGetLastError());
  }
  return result;
}

// Whether `device`, the current one, runs the blocks of three row tiles: its
// answer, asked for at the first launch on it that could take them.
template <typename T, bool kHighPrecision>
bool ThreeRowTilesAvailable(int device) {
  if (device < 0 || device >= kMaxDevices) {
    return AskThreeRowTiles<T, kHighPrecision>(device) > 0;
  }
  std::atomic<int>& granted =
      three_row_tiles_granted[kHighPrecision ? 1 : 0][IsBf16<T>::kValue ? 1 : 0]
                             [device];
  int answer = granted.load(std::memory_order_acquire);
  if (answer == 0) {
    answer = AskThreeRowTiles<T, kHighPrecision>(device);
    if (answer != 0) {
      granted.store(answer, std::memory_order_release);
    }
  }
  return answer > 0;
}

// The row tiles a block of a launch on `device`, the current one, owns
// (Launch).
template <typename T, bool kHighPrecision>
int BlockTiles(int rows, int split_rows, int device) {
  if (split_rows == rows) {
    return 1;
  }
  return (rows / kStreamRows) % kThreeTiles == 0 && ThreeRowTilesEnabled() &&
                 ThreeRowTilesAvailable<T, kHighPrecision>(device)
             ? kThreeTiles
             : 2;
}

// `split_rows` is `rows`, or 16 for row tiles that are each computed as a
// 16-row launch of their own computes them: the splits are then that
// launch's, and a block owns three row tiles when the tiles come in threes
// (one read of the cache for the six tokens of eight query heads, where
// blocks of two would read it twice), two otherwise.
template <typename T, bool kHighPrecision>
cudaError_t LaunchMode(const T* q, const __half* k, const __half* v,
                       const bool* mask, int mask_rows, int rows, int seq,
                       float fill, RowTiles layout, int split_rows, T* out,
                       void* workspace, cudaStream_t stream) {
  int device = 0;
  int multiprocessors = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&multiprocessors,
                                  cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  // About two blocks per multiprocessor, within the workspace bound.
  const int row_tiles = rows / kStreamRows;
  const int split_tiles = split_rows / kStreamRows;
  const int max_splits = MaxSplits(split_rows, seq);
  int splits = (2 * multiprocessors + split_tiles - 1) / split_tiles;
  splits = splits < max_splits ? splits : max_splits;
  const int segments = SegmentCount(mask_rows);
  int* summary = static_cast<int*>(workspace);
  float* ws_acc = reinterpret_cast<float*>(static_cast<char*>(workspace) +
                                           SummaryBytes(mask_rows));
  const size_t parts = static_cast<size_t>(rows) * splits;
  float* ws_m = ws_acc + parts * kDepth;
  float* ws_l = ws_m + parts;
  if (mask != nullptr) {
    MaskSummaryKernel<<<dim3(segments, mask_rows), kStreamThreads, 0, stream>>>(
        mask, seq, segments, summary);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  const int block_tiles =
      BlockTiles<T, kHighPrecision>(rows, split_rows, device);
  if (block_tiles == 1) {
    StreamingAttentionKernel<T, 1, kHighPrecision>
        <<<dim3(splits, row_tiles), kStreamThreads, 0, stream>>>(
            q, k, v, mask, summary, mask_rows, segments, seq, fill, layout,
            row_tiles, ws_acc, ws_m, ws_l, out);
  } else if (block_tiles == kThreeTiles) {
    StreamingAttentionKernel3<T, kHighPrecision>
        <<<dim3(splits, row_tiles / kThreeTiles), kStreamThreads,
           kThreeTileSharedBytes, stream>>>(
            q, k, v, mask, summary, mask_rows, segments, seq, fill, layout,
            row_tiles, ws_acc, ws_m, ws_l, out);
  } else {
    StreamingAttentionKernel<T, 2, kHighPrecision>
        <<<dim3(splits, (row_tiles + 1) / 2), kStreamThreads, 0, stream>>>(
            q, k, v, mask, summary, mask_rows, segments, seq, fill, layout,
            row_tiles, ws_acc, ws_m, ws_l, out);
  }
  status = cudaGetLastError();
  if (status != cudaSuccess || splits == 1) return status;
  CombineKernel<T, kHighPrecision><<<rows, kCombineThreads, 0, stream>>>(
      ws_acc, ws_m, ws_l, splits, layout, out);
  return cudaGetLastError();
}

template <typename T>
cudaError_t Launch(const T* q, const __half* k, const __half* v,
                   const bool* mask, int mask_rows, int rows, int seq,
                   float fill, RowTiles layout, int split_rows, T* out,
                   void* workspace, cudaStream_t stream) {
  if (HighPrecisionEnabled()) {
    return LaunchMode<T, true>(q, k, v, mask, mask_rows, rows, seq, fill,
                               layout, split_rows, out, workspace, stream);
  }
  return LaunchMode<T, false>(q, k, v, mask, mask_rows, rows, seq, fill, layout,
                              split_rows, out, workspace, stream);
}

// The launch of several KV heads' tokens
// (LiteRtNvidiaLaunchGlobalAttentionHeads) and its switches. -1 asks the
// environment once; any other value of a variable than "0" leaves the switch
// on.
bool EnvironmentEnabled(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// A decimal number of at most six digits, 0 for anything else.
int EnvironmentDecimal(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return 0;
  }
  int number = 0;
  for (int i = 0; value[i] != '\0'; ++i) {
    if (i >= 6 || value[i] < '0' || value[i] > '9') {
      return 0;
    }
    number = number * 10 + (value[i] - '0');
  }
  return number;
}

// Whether the token counts the blocks of two and three row tiles take run on
// the wide blocks (LITERT_NVIDIA_GLOBAL_ATTENTION_WIDE=0 says no).
std::atomic<int> wide_override{-1};

bool WideEnabled() {
  const int forced = wide_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment =
      EnvironmentEnabled("LITERT_NVIDIA_GLOBAL_ATTENTION_WIDE");
  return from_environment;
}

// Whether the KV heads share the wide launch
// (LITERT_NVIDIA_GLOBAL_ATTENTION_HEAD_BATCH=0: a launch per head).
std::atomic<int> head_batch_override{-1};

bool HeadBatchEnabled() {
  const int forced = head_batch_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment =
      EnvironmentEnabled("LITERT_NVIDIA_GLOBAL_ATTENTION_HEAD_BATCH");
  return from_environment;
}

// The split count the wide launch is asked for, within its bound: 0 leaves
// it to the launch, -1 asks LITERT_NVIDIA_GLOBAL_ATTENTION_SPLITS (which
// leaves it to the launch unless it is a positive number).
std::atomic<int> splits_override{-1};

int PinnedSplits() {
  const int forced = splits_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced;
  }
  static const int from_environment =
      EnvironmentDecimal("LITERT_NVIDIA_GLOBAL_ATTENTION_SPLITS");
  return from_environment;
}

// What each device answered when asked for the wide blocks' shared memory,
// as three_row_tiles_granted.
std::atomic<int> wide_blocks_granted[2][2][kMaxDevices];

// The same for the wide blocks over INT8 caches
// (StreamingAttentionKernelWideInt8), whose limit is their kernel's own.
std::atomic<int> wide_int8_blocks_granted[2][2][kMaxDevices];

void ResetWideBlocksGranted() {
  for (auto& precision : wide_blocks_granted) {
    for (auto& type : precision) {
      for (std::atomic<int>& granted : type) {
        granted.store(0, std::memory_order_release);
      }
    }
  }
  for (auto& precision : wide_int8_blocks_granted) {
    for (auto& type : precision) {
      for (std::atomic<int>& granted : type) {
        granted.store(0, std::memory_order_release);
      }
    }
  }
}

// AskThreeRowTiles for StreamingAttentionKernelWide, whose blocks take the
// same shared memory: 1 granted, -1 the device has no such blocks, 0 it could
// not be asked now. Setting the kernel's limit is not a launch, and the
// thread's capture mode is relaxed around it, so a stream capture under way
// (the first launch may be the one an engine's step records) comes through.
template <typename T, bool kHighPrecision>
int AskWideBlocks(int device) {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int granted_bytes = 0;
  cudaError_t status = cudaDeviceGetAttribute(
      &granted_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  int result = 0;
  if (status == cudaSuccess &&
      granted_bytes < static_cast<int>(kThreeTileSharedBytes)) {
    result = -1;
  } else if (status == cudaSuccess) {
    status = cudaFuncSetAttribute(
        StreamingAttentionKernelWide<T, kHighPrecision>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kThreeTileSharedBytes));
    if (status == cudaSuccess) {
      result = 1;
    }
  }
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (result == 0 && status != cudaSuccess) {
    // Not a launch's error: the launches that follow read the last one.
    static_cast<void>(cudaGetLastError());
  }
  return result;
}

template <typename T, bool kHighPrecision>
bool WideBlocksAvailable(int device) {
  if (device < 0 || device >= kMaxDevices) {
    return AskWideBlocks<T, kHighPrecision>(device) > 0;
  }
  std::atomic<int>& granted =
      wide_blocks_granted[kHighPrecision ? 1 : 0][IsBf16<T>::kValue ? 1 : 0]
                         [device];
  int answer = granted.load(std::memory_order_acquire);
  if (answer == 0) {
    answer = AskWideBlocks<T, kHighPrecision>(device);
    if (answer != 0) {
      granted.store(answer, std::memory_order_release);
    }
  }
  return answer > 0;
}

// The row tiles of `tokens` tokens of 16 >> chunk_shift query heads, the
// last one padded.
int PaddedRowTileCount(int tokens, int chunk_shift) {
  return (tokens + (1 << chunk_shift) - 1) >> chunk_shift;
}

// The wide launch's blocks along the row tiles, three row tiles each.
int WideGroups(int row_tiles) {
  return (row_tiles + kThreeTiles - 1) / kThreeTiles;
}

// The splits of a wide launch over `kv_heads` heads on a device of
// `multiprocessors`: one block per multiprocessor, a full wave of the blocks
// that each take one. The bound keeps the parts of all the heads within the
// workspace, which is sized from the shapes for one head's row tiles and
// kMaxStreamSplits splits (the workspace of a plan built before the heads
// shared a launch): heads * splits never exceeds MaxSplits(16, seq).
int WideSplits(int kv_heads, int row_tiles, int seq, int multiprocessors) {
  const int64_t blocks =
      static_cast<int64_t>(kv_heads) * WideGroups(row_tiles);
  const int64_t bound = MaxSplits(kStreamRows, seq) / blocks;
  const int pinned = PinnedSplits();
  int64_t splits = pinned > 0 ? pinned : multiprocessors / blocks;
  splits = splits < bound ? splits : bound;
  return splits < 1 ? 1 : static_cast<int>(splits);
}

// One launch of the summary of the mask, which the heads share, then the
// heads' blocks in one launch (or a launch per head, with the same splits
// and so the same bits), and the launch that merges the splits' parts.
template <typename T, bool kHighPrecision>
cudaError_t LaunchWide(const T* q, const __half* k, const __half* v,
                       const bool* mask, int mask_rows,
                       PaddedRowTiles layout, int kv_heads, int seq,
                       float fill, T* out, void* workspace,
                       int multiprocessors, cudaStream_t stream) {
  const int rows = layout.tokens * (kStreamRows >> layout.chunk_shift);
  const int row_tiles = PaddedRowTileCount(layout.tokens, layout.chunk_shift);
  const int groups = WideGroups(row_tiles);
  const int splits = WideSplits(kv_heads, row_tiles, seq, multiprocessors);
  const int batch = HeadBatchEnabled() ? kv_heads : 1;
  const int segments = SegmentCount(mask_rows);
  int* summary = static_cast<int*>(workspace);
  float* ws_acc = reinterpret_cast<float*>(static_cast<char*>(workspace) +
                                           SummaryBytes(mask_rows));
  const size_t part_rows =
      static_cast<size_t>(batch) * row_tiles * splits * kStreamRows;
  float* ws_m = ws_acc + part_rows * kDepth;
  float* ws_l = ws_m + part_rows;
  cudaError_t status = cudaSuccess;
  if (mask != nullptr) {
    MaskSummaryKernel<<<dim3(segments, mask_rows), kStreamThreads, 0, stream>>>(
        mask, seq, segments, summary);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  const size_t q_head = static_cast<size_t>(rows) * kDepth;
  const size_t kv_head = static_cast<size_t>(seq) * kDepth;
  for (int head = 0; head < kv_heads; head += batch) {
    StreamingAttentionKernelWide<T, kHighPrecision>
        <<<dim3(splits, groups, batch), kStreamThreads, kThreeTileSharedBytes,
           stream>>>(q + head * q_head, k + head * kv_head, v + head * kv_head,
                     mask, summary, mask_rows, segments, seq, fill, layout,
                     row_tiles, ws_acc, ws_m, ws_l, out + head * q_head);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (splits == 1) continue;
    CombineWideKernel<T, kHighPrecision>
        <<<dim3(row_tiles * kStreamRows, batch), kCombineThreads, 0, stream>>>(
            ws_acc, ws_m, ws_l, splits, layout, row_tiles,
            out + head * q_head);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// The query heads' rows fill a row tile with 1 << chunk_shift tokens.
int ChunkShift(int query_heads) {
  int chunk_shift = 0;
  while (query_heads << chunk_shift < kStreamRows) {
    ++chunk_shift;
  }
  return chunk_shift;
}

// Whether the launch of the heads runs on the wide blocks: 1 yes, 0 the
// launches of LiteRtNvidiaLaunchGlobalAttentionTokens take the tokens, one
// per head (the switch is off, or the device has no wide blocks), -1 neither
// (the device has no wide blocks and the tokens leave a row tile partly
// filled).
template <typename T>
int UsesWideBlocks(int tokens, int chunk_shift, int device) {
  const bool whole_tiles = (tokens & ((1 << chunk_shift) - 1)) == 0;
  if (whole_tiles && !WideEnabled()) {
    return 0;
  }
  const bool available = HighPrecisionEnabled()
                             ? WideBlocksAvailable<T, true>(device)
                             : WideBlocksAvailable<T, false>(device);
  return available ? 1 : (whole_tiles ? 0 : -1);
}

template <typename T>
cudaError_t LaunchHeads(const T* q, const __half* k, const __half* v,
                        const bool* mask, int mask_rows, int tokens,
                        int kv_heads, int rows, int seq, float fill, T* out,
                        void* workspace, cudaStream_t stream) {
  int device = 0;
  int multiprocessors = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&multiprocessors,
                                  cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  const int chunk_shift = ChunkShift(rows / tokens);
  const int wide = UsesWideBlocks<T>(tokens, chunk_shift, device);
  if (wide < 0) {
    return cudaErrorNotSupported;
  }
  if (wide == 0) {
    // One launch per head, in order on the stream: they share the workspace.
    const size_t q_head = static_cast<size_t>(rows) * kDepth;
    const size_t kv_head = static_cast<size_t>(seq) * kDepth;
    for (int head = 0; head < kv_heads; ++head) {
      status = LiteRtNvidiaLaunchGlobalAttentionTokens(
          q + head * q_head, IsBf16<T>::kValue, k + head * kv_head,
          v + head * kv_head, mask, mask_rows, tokens, rows, seq, kDepth, fill,
          out + head * q_head, workspace, stream);
      if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
  }
  const PaddedRowTiles layout = {tokens, chunk_shift};
  if (HighPrecisionEnabled()) {
    return LaunchWide<T, true>(q, k, v, mask, mask_rows, layout, kv_heads, seq,
                               fill, out, workspace, multiprocessors, stream);
  }
  return LaunchWide<T, false>(q, k, v, mask, mask_rows, layout, kv_heads, seq,
                              fill, out, workspace, multiprocessors, stream);
}

// The launch of several KV heads' tokens over INT8 caches
// (LiteRtNvidiaLaunchGlobalAttentionHeadsInt8).
//
// AskWideBlocks for StreamingAttentionKernelWideInt8: 1 granted, -1 the
// device has no such blocks, 0 it could not be asked now. As there, setting
// the kernel's limit is not a launch and the thread's capture mode is relaxed
// around it, so a stream capture under way comes through.
template <typename T, bool kHighPrecision>
int AskWideInt8Blocks(int device) {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int granted_bytes = 0;
  cudaError_t status = cudaDeviceGetAttribute(
      &granted_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  int result = 0;
  if (status == cudaSuccess &&
      granted_bytes < static_cast<int>(kThreeTileSharedBytes)) {
    result = -1;
  } else if (status == cudaSuccess) {
    status = cudaFuncSetAttribute(
        StreamingAttentionKernelWideInt8<T, kHighPrecision>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kThreeTileSharedBytes));
    if (status == cudaSuccess) {
      result = 1;
    }
  }
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (result == 0 && status != cudaSuccess) {
    // Not a launch's error: the launches that follow read the last one.
    static_cast<void>(cudaGetLastError());
  }
  return result;
}

template <typename T, bool kHighPrecision>
bool WideInt8BlocksAvailable(int device) {
  if (device < 0 || device >= kMaxDevices) {
    return AskWideInt8Blocks<T, kHighPrecision>(device) > 0;
  }
  std::atomic<int>& granted =
      wide_int8_blocks_granted[kHighPrecision ? 1 : 0]
                              [IsBf16<T>::kValue ? 1 : 0][device];
  int answer = granted.load(std::memory_order_acquire);
  if (answer == 0) {
    answer = AskWideInt8Blocks<T, kHighPrecision>(device);
    if (answer != 0) {
      granted.store(answer, std::memory_order_release);
    }
  }
  return answer > 0;
}

// Whether `device`, the current one, runs the wide blocks over INT8 caches in
// the precision mode of the process.
template <typename T>
bool UsesWideInt8Blocks(int device) {
  return HighPrecisionEnabled() ? WideInt8BlocksAvailable<T, true>(device)
                                : WideInt8BlocksAvailable<T, false>(device);
}

// LaunchWide over INT8 caches: the same launches (the summary of the mask,
// the heads' blocks, the merge of the splits' parts), splits and workspace
// layout. k and v hold a head's seq * depth bytes one head after the other.
template <typename T, bool kHighPrecision>
cudaError_t LaunchWideInt8(const T* q, const int8_t* k, const int8_t* v,
                           const LiteRtNvidiaInt8CacheParams& params,
                           const bool* mask, int mask_rows,
                           PaddedRowTiles layout, int kv_heads, int seq,
                           float fill, T* out, void* workspace,
                           int multiprocessors, cudaStream_t stream) {
  const int rows = layout.tokens * (kStreamRows >> layout.chunk_shift);
  const int row_tiles = PaddedRowTileCount(layout.tokens, layout.chunk_shift);
  const int groups = WideGroups(row_tiles);
  const int splits = WideSplits(kv_heads, row_tiles, seq, multiprocessors);
  const int batch = HeadBatchEnabled() ? kv_heads : 1;
  const int segments = SegmentCount(mask_rows);
  int* summary = static_cast<int*>(workspace);
  float* ws_acc = reinterpret_cast<float*>(static_cast<char*>(workspace) +
                                           SummaryBytes(mask_rows));
  const size_t part_rows =
      static_cast<size_t>(batch) * row_tiles * splits * kStreamRows;
  float* ws_m = ws_acc + part_rows * kDepth;
  float* ws_l = ws_m + part_rows;
  MaskSummaryKernel<<<dim3(segments, mask_rows), kStreamThreads, 0, stream>>>(
      mask, seq, segments, summary);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  const size_t q_head = static_cast<size_t>(rows) * kDepth;
  const size_t kv_head = static_cast<size_t>(seq) * kDepth;
  for (int head = 0; head < kv_heads; head += batch) {
    StreamingAttentionKernelWideInt8<T, kHighPrecision>
        <<<dim3(splits, groups, batch), kStreamThreads, kThreeTileSharedBytes,
           stream>>>(q + head * q_head, k + head * kv_head, v + head * kv_head,
                     params.k_scale, params.k_zero_point, params.v_scale,
                     params.v_zero_point, mask, summary, mask_rows, segments,
                     seq, fill, layout, row_tiles, ws_acc, ws_m, ws_l,
                     out + head * q_head);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (splits == 1) continue;
    CombineWideKernel<T, kHighPrecision>
        <<<dim3(row_tiles * kStreamRows, batch), kCombineThreads, 0, stream>>>(
            ws_acc, ws_m, ws_l, splits, layout, row_tiles, out + head * q_head);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

template <typename T>
cudaError_t LaunchHeadsInt8(const T* q, const int8_t* k, const int8_t* v,
                            const LiteRtNvidiaInt8CacheParams& params,
                            const bool* mask, int mask_rows, int tokens,
                            int kv_heads, int rows, int seq, float fill, T* out,
                            void* workspace, cudaStream_t stream) {
  int device = 0;
  int multiprocessors = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&multiprocessors,
                                  cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  if (!UsesWideInt8Blocks<T>(device)) {
    return cudaErrorNotSupported;
  }
  const PaddedRowTiles layout = {tokens, ChunkShift(rows / tokens)};
  if (HighPrecisionEnabled()) {
    return LaunchWideInt8<T, true>(q, k, v, params, mask, mask_rows, layout,
                                   kv_heads, seq, fill, out, workspace,
                                   multiprocessors, stream);
  }
  return LaunchWideInt8<T, false>(q, k, v, params, mask, mask_rows, layout,
                                  kv_heads, seq, fill, out, workspace,
                                  multiprocessors, stream);
}

// The KV heads of a launch over INT8 caches are the launch's grid z.
constexpr int kMaxInt8Heads = 65535;

}  // namespace

extern "C" bool LiteRtNvidiaGlobalAttentionSupports(int32_t rows,
                                                    int32_t mask_rows,
                                                    int32_t depth) {
  return depth == kDepth && rows > 0 && rows % kStreamRows == 0 &&
         mask_rows > 0 && rows % mask_rows == 0;
}

extern "C" size_t LiteRtNvidiaGlobalAttentionWorkspaceBytes(int32_t rows,
                                                            int32_t mask_rows,
                                                            int32_t seq,
                                                            int32_t depth) {
  if (!LiteRtNvidiaGlobalAttentionSupports(rows, mask_rows, depth) ||
      seq <= 0) {
    return 0;
  }
  // The streaming kernel also serves the shapes of the tiled kernel on
  // devices that cannot run it.
  const size_t streaming =
      StreamingWorkspaceBytes(rows, rows, mask_rows, seq);
  LiteRtNvidiaAttentionShape shape;
  if (!TiledShape(rows, mask_rows, seq, &shape)) {
    return streaming;
  }
  const size_t tiled = LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape);
  return streaming > tiled ? streaming : tiled;
}

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttention(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t rows, int32_t seq, int32_t depth, float fill,
    void* out, void* workspace, cudaStream_t stream) {
  if (mask == nullptr) {
    mask_rows = 1;
  }
  if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
      workspace == nullptr || seq <= 0 ||
      !LiteRtNvidiaGlobalAttentionSupports(rows, mask_rows, depth)) {
    return cudaErrorInvalidValue;
  }
  // Without a mask the workspace may have been sized for any mask_rows.
  LiteRtNvidiaAttentionShape shape;
  if (mask != nullptr && TiledShape(rows, mask_rows, seq, &shape) &&
      LiteRtNvidiaTiledAttentionAvailable()) {
    return LiteRtNvidiaLaunchTiledAttention(
        &shape, q, q_bf16, k, v, /*k_new=*/nullptr, /*v_new=*/nullptr, mask,
        fill, out, workspace, stream);
  }
  const RowTiles in_order = {/*tokens=*/0, /*chunk_shift=*/4};
  if (q_bf16) {
    return Launch(static_cast<const __nv_bfloat16*>(q),
                  static_cast<const __half*>(k), static_cast<const __half*>(v),
                  mask, mask_rows, rows, seq, fill, in_order, rows,
                  static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return Launch(static_cast<const __half*>(q), static_cast<const __half*>(k),
                static_cast<const __half*>(v), mask, mask_rows, rows, seq,
                fill, in_order, rows, static_cast<__half*>(out), workspace,
                stream);
}

// The condition on which the launch above hands its rows to the tiled kernel.
extern "C" bool LiteRtNvidiaGlobalAttentionRunsTiled(int32_t rows,
                                                     int32_t mask_rows,
                                                     int32_t seq) {
  LiteRtNvidiaAttentionShape shape;
  return seq > 0 &&
         LiteRtNvidiaGlobalAttentionSupports(rows, mask_rows, kDepth) &&
         TiledShape(rows, mask_rows, seq, &shape) &&
         LiteRtNvidiaTiledAttentionAvailable();
}

extern "C" bool LiteRtNvidiaGlobalAttentionTokensSupports(int32_t rows,
                                                          int32_t tokens,
                                                          int32_t mask_rows,
                                                          int32_t depth) {
  if (depth != kDepth || rows <= 0 || tokens <= 0 || rows % tokens != 0) {
    return false;
  }
  // A row tile holds 16 / heads tokens of each query head.
  const int32_t heads = rows / tokens;
  return heads <= kStreamRows && (heads & (heads - 1)) == 0 &&
         tokens % (kStreamRows / heads) == 0 &&
         (mask_rows == 1 || mask_rows == tokens);
}

extern "C" size_t LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
    int32_t rows, int32_t tokens, int32_t mask_rows, int32_t seq,
    int32_t depth) {
  if (!LiteRtNvidiaGlobalAttentionTokensSupports(rows, tokens, mask_rows,
                                                 depth) ||
      seq <= 0) {
    return 0;
  }
  return StreamingWorkspaceBytes(rows, kStreamRows, mask_rows, seq);
}

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttentionTokens(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t tokens, int32_t rows, int32_t seq, int32_t depth,
    float fill, void* out, void* workspace, cudaStream_t stream) {
  if (mask == nullptr) {
    mask_rows = 1;
  }
  if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
      workspace == nullptr || seq <= 0 ||
      !LiteRtNvidiaGlobalAttentionTokensSupports(rows, tokens, mask_rows,
                                                 depth)) {
    return cudaErrorInvalidValue;
  }
  int chunk_shift = 0;
  while ((rows / tokens) << chunk_shift < kStreamRows) {
    ++chunk_shift;
  }
  const RowTiles by_token = {tokens, chunk_shift};
  if (q_bf16) {
    return Launch(static_cast<const __nv_bfloat16*>(q),
                  static_cast<const __half*>(k), static_cast<const __half*>(v),
                  mask, mask_rows, rows, seq, fill, by_token, kStreamRows,
                  static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return Launch(static_cast<const __half*>(q), static_cast<const __half*>(k),
                static_cast<const __half*>(v), mask, mask_rows, rows, seq,
                fill, by_token, kStreamRows, static_cast<__half*>(out),
                workspace, stream);
}

extern "C" int32_t LiteRtNvidiaGlobalAttentionTokensBlockTiles(
    int32_t rows, int32_t tokens, bool q_bf16) {
  // Either mask form: the block's tiles do not depend on it.
  if (!LiteRtNvidiaGlobalAttentionTokensSupports(rows, tokens, /*mask_rows=*/1,
                                                 kDepth)) {
    return 0;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 0;
  }
  if (HighPrecisionEnabled()) {
    return q_bf16
               ? BlockTiles<__nv_bfloat16, true>(rows, kStreamRows, device)
               : BlockTiles<__half, true>(rows, kStreamRows, device);
  }
  return q_bf16 ? BlockTiles<__nv_bfloat16, false>(rows, kStreamRows, device)
                : BlockTiles<__half, false>(rows, kStreamRows, device);
}

extern "C" void LiteRtNvidiaSetGlobalAttentionThreeTiles(int32_t enabled) {
  three_row_tiles.store(enabled < 0 ? -1 : (enabled != 0 ? 1 : 0),
                        std::memory_order_relaxed);
  ResetThreeRowTilesGranted();
}

extern "C" void LiteRtNvidiaSetGlobalAttentionHighPrecision(int32_t enabled) {
  high_precision_override.store(enabled < 0 ? -1 : (enabled != 0 ? 1 : 0),
                                std::memory_order_relaxed);
  ResetThreeRowTilesGranted();
}

extern "C" bool LiteRtNvidiaGlobalAttentionHeadsSupports(int32_t kv_heads,
                                                         int32_t rows,
                                                         int32_t tokens,
                                                         int32_t mask_rows,
                                                         int32_t depth) {
  if (depth != kDepth || kv_heads <= 0 || rows <= 0 || tokens <= 0 ||
      rows % tokens != 0) {
    return false;
  }
  const int32_t heads = rows / tokens;
  return heads <= kStreamRows && (heads & (heads - 1)) == 0 &&
         (mask_rows == 1 || mask_rows == tokens);
}

extern "C" size_t LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t mask_rows,
    int32_t seq, int32_t depth) {
  if (!LiteRtNvidiaGlobalAttentionHeadsSupports(kv_heads, rows, tokens,
                                                mask_rows, depth) ||
      seq <= 0) {
    return 0;
  }
  // The token launch's workspace for one head's row tiles, the last one
  // padded: the heads' parts fit it (WideSplits).
  const int row_tiles = PaddedRowTileCount(tokens, ChunkShift(rows / tokens));
  return StreamingWorkspaceBytes(row_tiles * kStreamRows, kStreamRows,
                                 mask_rows, seq);
}

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttentionHeads(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t tokens, int32_t kv_heads, int32_t rows,
    int32_t seq, int32_t depth, float fill, void* out, void* workspace,
    cudaStream_t stream) {
  if (mask == nullptr) {
    mask_rows = 1;
  }
  if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
      workspace == nullptr || seq <= 0 ||
      !LiteRtNvidiaGlobalAttentionHeadsSupports(kv_heads, rows, tokens,
                                                mask_rows, depth)) {
    return cudaErrorInvalidValue;
  }
  if (q_bf16) {
    return LaunchHeads(static_cast<const __nv_bfloat16*>(q),
                       static_cast<const __half*>(k),
                       static_cast<const __half*>(v), mask, mask_rows, tokens,
                       kv_heads, rows, seq, fill,
                       static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return LaunchHeads(static_cast<const __half*>(q),
                     static_cast<const __half*>(k),
                     static_cast<const __half*>(v), mask, mask_rows, tokens,
                     kv_heads, rows, seq, fill, static_cast<__half*>(out),
                     workspace, stream);
}

extern "C" int32_t LiteRtNvidiaGlobalAttentionHeadsSplits(int32_t kv_heads,
                                                          int32_t rows,
                                                          int32_t tokens,
                                                          int32_t seq,
                                                          bool q_bf16) {
  if (!LiteRtNvidiaGlobalAttentionHeadsSupports(kv_heads, rows, tokens,
                                                /*mask_rows=*/1, kDepth) ||
      seq <= 0) {
    return 0;
  }
  int device = 0;
  int multiprocessors = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                             device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 0;
  }
  const int chunk_shift = ChunkShift(rows / tokens);
  const int wide =
      q_bf16 ? UsesWideBlocks<__nv_bfloat16>(tokens, chunk_shift, device)
             : UsesWideBlocks<__half>(tokens, chunk_shift, device);
  if (wide <= 0) {
    return 0;
  }
  return WideSplits(kv_heads, PaddedRowTileCount(tokens, chunk_shift), seq,
                    multiprocessors);
}

extern "C" void LiteRtNvidiaSetGlobalAttentionWide(int32_t enabled) {
  wide_override.store(enabled < 0 ? -1 : (enabled != 0 ? 1 : 0),
                      std::memory_order_relaxed);
  ResetWideBlocksGranted();
}

extern "C" void LiteRtNvidiaSetGlobalAttentionHeadBatch(int32_t enabled) {
  head_batch_override.store(enabled < 0 ? -1 : (enabled != 0 ? 1 : 0),
                            std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetGlobalAttentionSplits(int32_t splits) {
  splits_override.store(splits < 0 ? -1 : splits, std::memory_order_relaxed);
}

// Host arithmetic alone: a plan is validated and its workspace sized without
// a device.
extern "C" bool LiteRtNvidiaGlobalAttentionHeadsInt8Supports(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t mask_rows,
    int32_t seq, int32_t depth) {
  if (depth != kDepth || kv_heads <= 0 || kv_heads > kMaxInt8Heads ||
      rows <= 0 || tokens <= 0 || tokens > kStreamRows || rows % tokens != 0 ||
      seq < 16 || seq % 16 != 0) {
    return false;
  }
  const int32_t heads = rows / tokens;
  return heads <= kStreamRows && (heads & (heads - 1)) == 0 &&
         (mask_rows == 1 || mask_rows == tokens);
}

extern "C" bool LiteRtNvidiaGlobalAttentionHeadsInt8Available() {
  int device = 0;
  int major = 0;
  int shared_bytes = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device) != cudaSuccess ||
      cudaDeviceGetAttribute(&shared_bytes,
                             cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return major >= 8 && shared_bytes >= static_cast<int>(kThreeTileSharedBytes);
}

extern "C" size_t LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t mask_rows,
    int32_t seq, int32_t depth) {
  if (!LiteRtNvidiaGlobalAttentionHeadsInt8Supports(kv_heads, rows, tokens,
                                                    mask_rows, seq, depth)) {
    return 0;
  }
  // LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(): the launches' parts are
  // laid out alike.
  const int row_tiles = PaddedRowTileCount(tokens, ChunkShift(rows / tokens));
  return StreamingWorkspaceBytes(row_tiles * kStreamRows, kStreamRows,
                                 mask_rows, seq);
}

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttentionHeadsInt8(
    const void* q, bool q_bf16, const void* k, const void* v,
    const LiteRtNvidiaInt8CacheParams* params, const bool* mask,
    int32_t mask_rows, int32_t tokens, int32_t kv_heads, int32_t rows,
    int32_t seq, int32_t depth, float fill, void* out, void* workspace,
    cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || params == nullptr ||
      mask == nullptr || out == nullptr || workspace == nullptr ||
      !LiteRtNvidiaGlobalAttentionHeadsInt8Supports(kv_heads, rows, tokens,
                                                    mask_rows, seq, depth) ||
      !params->value_columns || !std::isfinite(params->k_scale) ||
      !std::isfinite(params->v_scale) || params->k_scale <= 0.0f ||
      params->v_scale <= 0.0f || params->k_zero_point < -128 ||
      params->k_zero_point > 127 || params->v_zero_point < -128 ||
      params->v_zero_point > 127) {
    return cudaErrorInvalidValue;
  }
  if (q_bf16) {
    return LaunchHeadsInt8(static_cast<const __nv_bfloat16*>(q),
                           static_cast<const int8_t*>(k),
                           static_cast<const int8_t*>(v), *params, mask,
                           mask_rows, tokens, kv_heads, rows, seq, fill,
                           static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return LaunchHeadsInt8(
      static_cast<const __half*>(q), static_cast<const int8_t*>(k),
      static_cast<const int8_t*>(v), *params, mask, mask_rows, tokens, kv_heads,
      rows, seq, fill, static_cast<__half*>(out), workspace, stream);
}

extern "C" int32_t LiteRtNvidiaGlobalAttentionHeadsInt8Splits(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t seq, bool q_bf16) {
  if (!LiteRtNvidiaGlobalAttentionHeadsInt8Supports(
          kv_heads, rows, tokens, /*mask_rows=*/1, seq, kDepth)) {
    return 0;
  }
  int device = 0;
  int multiprocessors = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                             device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 0;
  }
  const bool available = q_bf16 ? UsesWideInt8Blocks<__nv_bfloat16>(device)
                                : UsesWideInt8Blocks<__half>(device);
  if (!available) {
    return 0;
  }
  return WideSplits(kv_heads,
                    PaddedRowTileCount(tokens, ChunkShift(rows / tokens)), seq,
                    multiprocessors);
}
