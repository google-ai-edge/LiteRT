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

#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "litert/vendors/nvidia/trtllm/lpt_block_order.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

std::atomic<int> tiled_attn_fast_mask{-1};
std::atomic<int> tiled_attn_fast_block_mask{-1};
std::atomic<int> tiled_attn_reg_stage{-1};
std::atomic<int> tiled_attn_lpt_order{-1};

bool TiledAttnFastMaskEnabled() {
  const int forced = tiled_attn_fast_mask.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_TILED_ATTN_FAST_MASK");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

bool TiledAttnFastBlockMaskEnabled() {
  const int forced = tiled_attn_fast_block_mask.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_TILED_ATTN_FAST_BLOCK_MASK");
    return value == nullptr || value[0] == '\0' ||
           !(value[0] == '0' && value[1] == '\0');
  }();
  return from_environment;
}

bool TiledAttnRegStageEnabled() {
  const int forced = tiled_attn_reg_stage.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_TILED_ATTN_REG_STAGE");
    return value == nullptr || value[0] == '\0' ||
           !(value[0] == '0' && value[1] == '\0');
  }();
  return from_environment;
}

// Whether a launch starts the blocks of a mask period from the last one down
// (lpt_block_order.h) rather than in ascending row order.
bool TiledAttnLptOrderEnabled() {
  const int forced = tiled_attn_lpt_order.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_TILED_ATTN_LPT_ORDER");
    return value == nullptr || value[0] == '\0' ||
           !(value[0] == '0' && value[1] == '\0');
  }();
  return from_environment;
}

constexpr int kTile = 16;  // keys per tile
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kBlockElements = 32768;  // query rows x depth of a block
constexpr int kMaxBitmapWords = 512;   // 16384 tiles
constexpr int kMaxSplits = 8;
constexpr size_t kMaxPartialBytes = size_t{144} << 20;
constexpr int kMaxDevices = 64;
// Probabilities are stored in FP16 scaled by 2^14 (matching global_attention)
// so small weights keep precision and dynamic range; the row sums use the
// same rounded values, and the factor cancels in the final normalization.
constexpr float kProbScale = 16384.0f;

__device__ __forceinline__ void Mma(float& d0, float& d1, float& d2, float& d3,
                                    uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ldmatrix.x4: lanes 0-7 pass the addresses of the rows of matrix 0 (eight
// 16-bit elements each), lanes 8-15 those of matrix 1, and so on. Every lane
// receives its operand fragment of each matrix.
__device__ __forceinline__ void LoadMatrixX4(uint32_t& r0, uint32_t& r1,
                                             uint32_t& r2, uint32_t& r3,
                                             const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(address));
}

__device__ __forceinline__ void LoadMatrixX4Trans(uint32_t& r0, uint32_t& r1,
                                                  uint32_t& r2, uint32_t& r3,
                                                  const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(address));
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

// A block of eight warps owns kRows query rows in kRowGroups groups of 16.
// kGroupWarps warps share a row group: each computes the scores over
// kWarpSlices k-slices (16 dims each) and the values of kWarpDims dims, both
// accumulating in fp32.
template <int kD>
struct Geometry {
  static constexpr int kRows = kBlockElements / kD;          // 64 | 128
  static constexpr int kRowGroups = kRows / 16;              // 4 | 8
  static constexpr int kGroupWarps = kWarps / kRowGroups;    // 2 | 1
  static constexpr int kSlices = kD / 16;                    // 32 | 16
  static constexpr int kWarpSlices = kSlices / kGroupWarps;  // 16
  // FP32 partial sums per score in shared memory (one per warp sharing a row
  // group).
  static constexpr int kPartials = kGroupWarps;
  static constexpr int kWarpDims = kD / kGroupWarps;         // 256
  static constexpr int kNSlices = kWarpDims / 8;             // 32
  static constexpr int kVectorsPerRow = kD / 8;  // 16-byte vectors per row
  static constexpr int kQueryVectors = kRows * kVectorsPerRow / kThreads;
  static constexpr int kStageVectors = kTile * kVectorsPerRow / kThreads;
  static constexpr int kRowThreads = kThreads / kRows;       // 4 | 2
  static constexpr int kThreadKeys = kTile / kRowThreads;    // 4 | 8

  // Row strides are padded so that the eight rows of one ldmatrix fall in
  // distinct shared-memory banks.
  static constexpr int kRowBytes = kD * 2 + 16;
  static constexpr int kProbRowBytes = kTile * 2 + 16;
  static constexpr size_t kQuery = 0;
  static constexpr size_t kCache =
      kQuery + static_cast<size_t>(kRows) * kRowBytes;
  static constexpr size_t kScores =
      kCache + static_cast<size_t>(kTile) * kRowBytes;
  static constexpr size_t kProbs =
      kScores + static_cast<size_t>(kPartials) * kRows * kTile * sizeof(float);
  static constexpr size_t kState =
      kProbs + static_cast<size_t>(kRows) * kProbRowBytes;
  // Row maximum, sum and scale, then a flag per softmax warp.
  static constexpr size_t kBitmaps =
      kState + static_cast<size_t>(kRows) * 3 * sizeof(float) +
      kWarps * sizeof(int);
  static constexpr size_t kBytes =
      kBitmaps + 2 * kMaxBitmapWords * sizeof(uint32_t);
};

constexpr size_t kSharedBytes =
    Geometry<256>::kBytes > Geometry<512>::kBytes
        ? Geometry<256>::kBytes
        : Geometry<512>::kBytes;
static_assert(Geometry<256>::kBytes <= 99 * 1024 &&
                  Geometry<512>::kBytes <= 99 * 1024,
              "tiled attention shared memory must fit within SM89 99 KiB");

__device__ __forceinline__ bool HasZeroByte(uint32_t word) {
  return (((word - 0x01010101u) & ~word & 0x80808080u) != 0u);
}

// row_bits[(mask_row * 2 + {0, 1}) * words + w]: bit c is set when the mask
// row sees a key of tile 32 w + c / when it sees all 16 keys of the tile.
__global__ void __launch_bounds__(kThreads)
    RowBitmapKernel(const bool* __restrict__ mask, int seq, int words,
                    bool fast_mask, uint32_t* __restrict__ row_bits) {
  static_assert(sizeof(bool) == 1, "expected 1-byte mask elements");
  const int word = blockIdx.x * kWarps + threadIdx.x / 32;
  const int j0 = (word * 32 + threadIdx.x % 32) * kTile;
  const int mask_row = blockIdx.y;
  const uint8_t* row = reinterpret_cast<const uint8_t*>(mask) +
                       static_cast<size_t>(mask_row) * seq;
  bool any = false;
  bool all = j0 + kTile <= seq;
  if (fast_mask && j0 + kTile <= seq) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(row + j0);
    if ((address & 15u) == 0u) {
      const uint4 v = *reinterpret_cast<const uint4*>(row + j0);
      any = (v.x | v.y | v.z | v.w) != 0u;
      all = !(HasZeroByte(v.x) || HasZeroByte(v.y) || HasZeroByte(v.z) ||
              HasZeroByte(v.w));
    } else if ((address & 3u) == 0u) {
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(row + j0);
      const uint32_t v0 = w4[0];
      const uint32_t v1 = w4[1];
      const uint32_t v2 = w4[2];
      const uint32_t v3 = w4[3];
      any = (v0 | v1 | v2 | v3) != 0u;
      all = !(HasZeroByte(v0) || HasZeroByte(v1) || HasZeroByte(v2) ||
              HasZeroByte(v3));
    } else {
      for (int j = j0; j < j0 + kTile; ++j) {
        const bool visible = row[j] != 0u;
        any = any || visible;
        all = all && visible;
      }
    }
  } else {
    for (int j = j0; j < min(j0 + kTile, seq); ++j) {
      const bool visible = row[j] != 0u;
      any = any || visible;
      all = all && visible;
    }
  }
  const uint32_t any_word = __ballot_sync(0xffffffffu, any);
  const uint32_t all_word = __ballot_sync(0xffffffffu, all);
  if (threadIdx.x % 32 == 0 && word < words) {
    uint32_t* bits = row_bits + static_cast<size_t>(mask_row) * 2 * words;
    bits[word] = any_word;
    bits[words + word] = all_word;
  }
}

// One block per `block_rows` consecutive mask rows: the tiles some row of
// the block sees and the tiles all of its rows see entirely. A row that sees
// no key takes the softmax over all keys (every score is `fill`), like the
// unfused graph, so its block visits every tile. With `blind_bits` such rows
// are left to BlindRowsKernel instead: bit r of blind_bits[block * block_rows
// / 32 + r / 32] says that row r of the block sees no key, and the block's
// tiles are those of its other rows.
__global__ void __launch_bounds__(kThreads)
    BlockBitmapKernel(const uint32_t* __restrict__ row_bits, int block_rows,
                      int words, int tiles, uint32_t* __restrict__ block_bits,
                      uint32_t* __restrict__ blind_bits) {
  constexpr int kThreadWords = kMaxBitmapWords / kThreads;
  __shared__ int sees_s[kBlockElements / 256];
  const int first_row = blockIdx.x * block_rows;
  if (threadIdx.x < block_rows) {
    sees_s[threadIdx.x] = 0;
  }
  __syncthreads();
  uint32_t any_words[kThreadWords];
  uint32_t all_words[kThreadWords];
#pragma unroll
  for (int i = 0; i < kThreadWords; ++i) {
    any_words[i] = 0;
    all_words[i] = 0xffffffffu;
    const int w = threadIdx.x + i * kThreads;
    if (w >= words) continue;
    for (int r = 0; r < block_rows; ++r) {
      const uint32_t* bits =
          row_bits + static_cast<size_t>(first_row + r) * 2 * words;
      const uint32_t any = bits[w];
      any_words[i] |= any;
      all_words[i] &= bits[words + w];
      if (any != 0) {
        sees_s[r] = 1;  // every writer stores the same value
      }
    }
  }
  __syncthreads();
  uint32_t* out = block_bits + static_cast<size_t>(blockIdx.x) * 2 * words;
  if (blind_bits != nullptr) {
    if (threadIdx.x < block_rows / 32) {
      uint32_t blind_word = 0;
      for (int r = 0; r < 32; ++r) {
        blind_word |= (sees_s[threadIdx.x * 32 + r] == 0 ? 1u : 0u) << r;
      }
      blind_bits[static_cast<size_t>(blockIdx.x) * (block_rows / 32) +
                 threadIdx.x] = blind_word;
    }
#pragma unroll
    for (int i = 0; i < kThreadWords; ++i) {
      const int w = threadIdx.x + i * kThreads;
      if (w >= words) continue;
      // A tile every seeing row sees entirely needs no mask: what the rows
      // that see nothing compute from it is overwritten.
      uint32_t all = 0xffffffffu;
      for (int r = 0; r < block_rows; ++r) {
        if (sees_s[r] != 0) {
          all &= row_bits[static_cast<size_t>(first_row + r) * 2 * words +
                          words + w];
        }
      }
      out[w] = any_words[i];
      out[words + w] = all;
    }
    return;
  }
  bool blind = false;
  for (int r = 0; r < block_rows; ++r) {
    blind = blind || sees_s[r] == 0;
  }
#pragma unroll
  for (int i = 0; i < kThreadWords; ++i) {
    const int w = threadIdx.x + i * kThreads;
    if (w >= words) continue;
    const int valid = min(max(tiles - w * 32, 0), 32);
    const uint32_t valid_bits =
        valid == 32 ? 0xffffffffu : ((1u << valid) - 1u);
    out[w] = blind ? valid_bits : any_words[i];
    out[words + w] = blind ? 0u : all_words[i];
  }
}

// Faster FP16 block-bitmap reduction (gated by
// LITERT_NVIDIA_TILED_ATTN_FAST_BLOCK_MASK): one thread per bitmap word (up to
// kMaxBitmapWords = 512), 4-row batched coalesced loads, and register-bitmask
// warp reduction instead of per-row shared-memory writes in the inner loop.
// Output is bit-identical to BlockBitmapKernel with blind_bits == nullptr.
constexpr int kFastBlockBitmapThreads = kMaxBitmapWords;
constexpr int kFastBlockBitmapWarps = kFastBlockBitmapThreads / 32;
static_assert(kFastBlockBitmapThreads == 512,
              "FastBlockBitmapKernel expects one thread per bitmap word");

__global__ void __launch_bounds__(kFastBlockBitmapThreads)
    FastBlockBitmapKernel(const uint32_t* __restrict__ row_bits, int block_rows,
                          int words, int tiles,
                          uint32_t* __restrict__ block_bits) {
  __shared__ uint32_t warp_seen[kFastBlockBitmapWarps][4];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int first_row = blockIdx.x * block_rows;
  const int row_words = block_rows >> 5;  // 2 (depth 512) or 4 (depth 256)

  uint32_t any_word = 0u;
  uint32_t all_word = 0xffffffffu;
  uint32_t seen0 = 0u;
  uint32_t seen1 = 0u;
  uint32_t seen2 = 0u;
  uint32_t seen3 = 0u;

  if (tid < words) {
    const size_t row_stride = static_cast<size_t>(2) * words;
    const uint32_t* base =
        row_bits + static_cast<size_t>(first_row) * row_stride + tid;
    #pragma unroll 1
    for (int rw = 0; rw < row_words; ++rw) {
      uint32_t word_seen = 0u;
      #pragma unroll 1
      for (int sub = 0; sub < 32; sub += 4) {
        const uint32_t a0 = base[0];
        const uint32_t a1 = base[row_stride];
        const uint32_t a2 = base[2 * row_stride];
        const uint32_t a3 = base[3 * row_stride];
        const uint32_t l0 = base[words];
        const uint32_t l1 = base[row_stride + words];
        const uint32_t l2 = base[2 * row_stride + words];
        const uint32_t l3 = base[3 * row_stride + words];
        any_word |= (a0 | a1 | a2 | a3);
        all_word &= (l0 & l1 & l2 & l3);
        const uint32_t bits4 = (a0 != 0u ? 1u : 0u) | (a1 != 0u ? 2u : 0u) |
                               (a2 != 0u ? 4u : 0u) | (a3 != 0u ? 8u : 0u);
        word_seen |= bits4 << sub;
        base += 4 * row_stride;
      }
      if (rw == 0) {
        seen0 = word_seen;
      } else if (rw == 1) {
        seen1 = word_seen;
      } else if (rw == 2) {
        seen2 = word_seen;
      } else {
        seen3 = word_seen;
      }
    }
  }

  auto reduce_seen = [&](uint32_t v, int k) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v |= __shfl_xor_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
      warp_seen[warp][k] = v;
    }
  };
  reduce_seen(seen0, 0);
  reduce_seen(seen1, 1);
  reduce_seen(seen2, 2);
  reduce_seen(seen3, 3);
  __syncthreads();

  if (tid >= words) return;

  uint32_t any_blind = 0u;
  for (int k = 0; k < row_words; ++k) {
    uint32_t total = 0u;
#pragma unroll
    for (int w = 0; w < kFastBlockBitmapWarps; ++w) {
      total |= warp_seen[w][k];
    }
    any_blind |= ~total;
  }

  uint32_t* out = block_bits + static_cast<size_t>(blockIdx.x) * 2 * words;
  const bool blind = any_blind != 0u;
  const int valid = min(max(tiles - tid * 32, 0), 32);
  const uint32_t valid_bits =
      valid == 32 ? 0xffffffffu : ((1u << valid) - 1u);
  out[tid] = blind ? valid_bits : any_word;
  out[words + tid] = blind ? 0u : all_word;
}

struct Sources {
  static constexpr bool kInt8 = false;
  static constexpr int kQuantBits = 0;
  const __half* k;
  const __half* v;
  const __half* k_new;
  const __half* v_new;
  int cache_len;
  int new_len;
};

// INT8 per-tensor quantized caches, real = quantized * scale + bias: the keys
// as rows [heads, cache_len, depth], the values as columns [heads, depth,
// cache_len], and no new keys. cache_len is a multiple of the tile, so every
// load is a whole 16-byte vector.
struct Int8Sources {
  static constexpr bool kInt8 = true;
  static constexpr int kQuantBits = 0;
  static constexpr int new_len = 0;
  const int8_t* k;
  const int8_t* v;
  int cache_len;
  float k_scale;
  float k_bias;
  float v_scale;
  float v_bias;
};

// The caches of LiteRtNvidiaQuantAttentionParams (zero points 0): the keys
// as rows [heads, cache_len, depth] and the values as columns [heads, depth,
// cache_len], INT8 or (kBits == 4) INT4 two per byte with the first in the
// low nibble. The new keys and values that follow the cache are INT8 rows
// [heads, new_len, depth] with the scales of the cache. cache_len is a
// multiple of the tile, so no tile holds keys of both.
template <int kBits>
struct QuantSources {
  static constexpr bool kInt8 = false;
  static constexpr int kQuantBits = kBits;
  const int8_t* k;
  const int8_t* v;
  const int8_t* k_new;
  const int8_t* v_new;
  int cache_len;
  int new_len;
  float k_scale;
  float v_scale;
};

// Byte `index` of a word of INT8 values, dequantized.
__device__ __forceinline__ float Dequantized(int word, int index, float scale,
                                             float bias) {
  const int value =
      static_cast<int8_t>(static_cast<uint32_t>(word) >> (8 * index));
  return fmaf(static_cast<float>(value), scale, bias);
}

// Sixteen INT8 values as sixteen dequantized FP16 values.
__device__ __forceinline__ void DequantizeVector(int4 bytes, float scale,
                                                 float bias, int4* halves) {
  const int in[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
  uint32_t out[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = PackHalves(Dequantized(in[i], 0, scale, bias),
                            Dequantized(in[i], 1, scale, bias));
    out[2 * i + 1] = PackHalves(Dequantized(in[i], 2, scale, bias),
                                Dequantized(in[i], 3, scale, bias));
  }
  halves[0] = make_int4(out[0], out[1], out[2], out[3]);
  halves[1] = make_int4(out[4], out[5], out[6], out[7]);
}

// INT4 value `index` of a word of eight, dequantized.
__device__ __forceinline__ float DequantizedNibble(int word, int index,
                                                   float scale) {
  const int value =
      static_cast<int>(static_cast<uint32_t>(word) << (28 - 4 * index)) >> 28;
  return static_cast<float>(value) * scale;
}

// Sixteen INT4 values (two words) as sixteen dequantized FP16 values.
__device__ __forceinline__ void DequantizeNibbles(int lo, int hi, float scale,
                                                  int4* halves) {
  const int in[2] = {lo, hi};
  uint32_t out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = PackHalves(DequantizedNibble(in[i / 4], 2 * (i % 4), scale),
                        DequantizedNibble(in[i / 4], 2 * (i % 4) + 1, scale));
  }
  halves[0] = make_int4(out[0], out[1], out[2], out[3]);
  halves[1] = make_int4(out[4], out[5], out[6], out[7]);
}

// grid (splits, heads * strips, period): the kRows-row blocks of a head are
// `strips` runs of `period` blocks, and block (split, y, z) owns block
// LptBlock(y % strips, z, period) of head y / strips (lpt_block_order.h). A
// launch with a period of one block runs the blocks of a head in ascending
// order; one whose period is the mask's starts the last block of every mask
// period first, the block that sees the most keys under a causal mask. The
// block visits the visible tiles congruent to `split` modulo `splits`. With
// one split it writes `out`; otherwise its partial sums go to the workspace
// (acc [blocks][kRows][depth], row maximum and row sum [blocks][kRows], the
// blocks in ascending order whatever the grid) for CombineKernel.
//
// Each thread loads the next tile into registers while its warp computes and
// stores it to shared memory once the block is done with the tile it
// replaces. The softmax weights of a row are relative to its largest score so
// far and scaled by kProbScale (2^14) in FP16; value products accumulate
// directly in FP32, and the running sums are rescaled when a larger score
// turns up.
//
// INT8 sources (Int8Sources) stay quantized in the registers, half the bytes
// of an FP16 tile, and are dequantized to FP16 on their way to shared memory;
// so do the INT8 and INT4 caches and the INT8 new keys of QuantSources.
template <typename QueryT, typename OutT, int kD, typename Src,
          bool kRegStage = false>
__global__ void __launch_bounds__(kThreads, 1)
    TiledAttentionKernel(const QueryT* __restrict__ q, Src src,
                         const bool* __restrict__ mask,
                         const uint32_t* __restrict__ block_bits,
                         int mask_rows, int rows, float fill,
                         float* __restrict__ ws_acc, float* __restrict__ ws_m,
                         float* __restrict__ ws_l, OutT* __restrict__ out) {
  using G = Geometry<kD>;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* query_s = smem + G::kQuery;
  unsigned char* cache_s = smem + G::kCache;
  float* scores_s = reinterpret_cast<float*>(smem + G::kScores);
  unsigned char* probs_s = smem + G::kProbs;
  float* max_s = reinterpret_cast<float*>(smem + G::kState);
  float* sum_s = max_s + G::kRows;
  float* scale_s = sum_s + G::kRows;
  int* rescaled_s = reinterpret_cast<int*>(scale_s + G::kRows);
  uint32_t* any_s = reinterpret_cast<uint32_t*>(smem + G::kBitmaps);
  uint32_t* all_s = any_s + kMaxBitmapWords;

  const int splits = gridDim.x;
  const int split = blockIdx.x;
  const int row_tiles = rows / G::kRows;
  const int period = gridDim.z;
  const int head_strips = row_tiles / period;
  const int head = blockIdx.y / head_strips;
  const int r0 =
      litert::nvidia::LptBlock(blockIdx.y % head_strips, blockIdx.z, period) *
      G::kRows;
  const int seq = src.cache_len + src.new_len;
  const int tiles = (seq + kTile - 1) / kTile;
  const int words = (tiles + 31) / 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_group = warp / G::kGroupWarps;
  const int part = warp % G::kGroupWarps;

  const QueryT* q_head = q + static_cast<size_t>(head) * rows * kD;
  // The caches of a head hold cache_len * kD elements in either layout.
  const auto* k_head = src.k + static_cast<size_t>(head) * src.cache_len * kD;
  const auto* v_head = src.v + static_cast<size_t>(head) * src.cache_len * kD;

  if (tid < G::kRows) {
    max_s[tid] = -INFINITY;
    sum_s[tid] = 0.0f;
  }
  for (int w = tid; w < words; w += kThreads) {
    if (block_bits == nullptr) {
      const int valid = min(tiles - w * 32, 32);
      any_s[w] = valid == 32 ? 0xffffffffu : ((1u << valid) - 1u);
      const int full = min(max(seq / kTile - w * 32, 0), 32);
      all_s[w] = full == 32 ? 0xffffffffu : ((1u << full) - 1u);
    } else {
      const uint32_t* bits =
          block_bits +
          static_cast<size_t>((r0 % mask_rows) / G::kRows) * 2 * words;
      any_s[w] = bits[w];
      all_s[w] = bits[words + w];
    }
  }
#pragma unroll
  for (int j = 0; j < G::kQueryVectors; ++j) {
    const int i = tid + j * kThreads;
    const int row = i / G::kVectorsPerRow;
    const int vector = i % G::kVectorsPerRow;
    *reinterpret_cast<int4*>(query_s + row * G::kRowBytes + vector * 16) =
        LoadQueryVector(q_head + static_cast<size_t>(r0 + row) * kD, vector);
  }
  float acc[G::kNSlices][4];
#pragma unroll
  for (int ns = 0; ns < G::kNSlices; ++ns) {
    acc[ns][0] = acc[ns][1] = acc[ns][2] = acc[ns][3] = 0.0f;
  }
  __syncthreads();

  // First visible tile at or after `c` among split, split + splits, ...
  auto next_tile = [&](int c) {
    while (c < tiles) {
      const uint32_t rest = any_s[c >> 5] >> (c & 31);
      if (rest & 1u) {
        return c;
      }
      if (rest == 0) {
        const int next_word = ((c >> 5) + 1) << 5;
        c += ((next_word - c + splits - 1) / splits) * splits;
      } else {
        c += splits;
      }
    }
    return tiles;
  };

  // Per-lane operand addresses. A 16x16 "A" operand is {rows 0-7, rows 8-15}
  // x {cols 0-7, cols 8-15}.
  const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_col = (lane >> 4) * 8;
  const unsigned char* query_lane =
      query_s + (row_group * 16 + a_row) * G::kRowBytes +
      (part * G::kWarpSlices * 16 + a_col) * 2;
  const unsigned char* probs_lane =
      probs_s + (row_group * 16 + a_row) * G::kProbRowBytes + a_col * 2;
  // Scores "B" (dims x keys): matrices {0, 1} are keys 0-7 at dims {0-7,
  // 8-15} of the slice, matrices {2, 3} keys 8-15.
  const unsigned char* key_lane =
      cache_s + ((lane & 7) + (lane >> 4) * 8) * G::kRowBytes +
      (part * G::kWarpSlices * 16 + ((lane >> 3) & 1) * 8) * 2;
  // Values "B" (keys x dims), loaded transposed: matrices {0, 1} are keys
  // {0-7, 8-15} at dims 0-7 of a pair of n-slices, matrices {2, 3} the same
  // keys at dims 8-15.
  const unsigned char* value_lane =
      cache_s + ((lane & 7) + ((lane >> 3) & 1) * 8) * G::kRowBytes +
      (part * G::kWarpDims + (lane >> 4) * 8) * 2;

  // A thread stages kStageVectors 16-byte vectors of an FP16 tile, or half as
  // many of an INT8 tile: 16 dims of a key, or 16 keys of one of its two dims
  // of the values, which are stored as columns.
  constexpr int kInt8Vectors = G::kStageVectors / 2;
  constexpr int kInt8RowVectors = kD / 16;
  static_assert(!kRegStage || (!Src::kInt8 && Src::kQuantBits == 0),
                "register staging applies to FP16 Sources only");
  int4 staged[kRegStage ? 1 : (Src::kInt8 ? kInt8Vectors : G::kStageVectors)];
  int staged_x[kRegStage ? G::kStageVectors : 1];
  int staged_y[kRegStage ? G::kStageVectors : 1];
  int staged_z[kRegStage ? G::kStageVectors : 1];
  int staged_w[kRegStage ? G::kStageVectors : 1];
  if constexpr (!Src::kInt8) {
    static_cast<void>(kInt8RowVectors);
  }
  if constexpr (kRegStage) {
    static_cast<void>(staged);
  } else {
    static_cast<void>(staged_x);
    static_cast<void>(staged_y);
    static_cast<void>(staged_z);
    static_cast<void>(staged_w);
  }
  // Quantized sources (QuantSources): whether the staged tile is one of new
  // keys, whose values are rows like their keys. A thread stages 16 dims of
  // a key (16 INT8 bytes, or 8 bytes of INT4), or 8 keys of two dims of the
  // values of the cache, which are stored as columns.
  bool staged_fresh = false;
  if constexpr (Src::kQuantBits == 0) {
    static_cast<void>(staged_fresh);
  }
  auto load_tile = [&](bool values, int tile) {
    const int j0 = tile * kTile;
    if constexpr (Src::kQuantBits != 0) {
      static_assert(kD == kThreads, "a thread stages 16 dims of a key");
      staged_fresh = j0 >= src.cache_len;
      const int key = tid / 16;
      if (staged_fresh || (!values && Src::kQuantBits == 8)) {
        const int8_t* rows =
            staged_fresh
                ? (values ? src.v_new : src.k_new) +
                      static_cast<size_t>(head) * src.new_len * kD
                : src.k + static_cast<size_t>(head) * src.cache_len * kD;
        const int first = staged_fresh ? j0 - src.cache_len : j0;
        const int last = (staged_fresh ? src.new_len : src.cache_len) - 1;
        staged[0] = reinterpret_cast<const int4*>(
            rows + static_cast<size_t>(min(first + key, last)) * kD)[tid % 16];
      } else if (!values) {
        const int2 nibbles = reinterpret_cast<const int2*>(
            src.k + (static_cast<size_t>(head) * src.cache_len + j0 + key) *
                        (kD / 2))[tid % 16];
        staged[0] = make_int4(nibbles.x, nibbles.y, 0, 0);
      } else {
        // Keys 8 * (tid / 128) and up of dims 2 * (tid % 128) and the next.
        const size_t first =
            (static_cast<size_t>(head) * kD + 2 * (tid % (kThreads / 2))) *
                src.cache_len +
            j0 + 8 * (tid / (kThreads / 2));
        if constexpr (Src::kQuantBits == 8) {
          const int2 lo = *reinterpret_cast<const int2*>(src.v + first);
          const int2 hi =
              *reinterpret_cast<const int2*>(src.v + first + src.cache_len);
          staged[0] = make_int4(lo.x, lo.y, hi.x, hi.y);
        } else {
          staged[0] = make_int4(
              *reinterpret_cast<const int*>(src.v + first / 2),
              *reinterpret_cast<const int*>(src.v +
                                            (first + src.cache_len) / 2),
              0, 0);
        }
      }
    } else if constexpr (Src::kInt8) {
      static_assert(kD == 2 * kThreads, "two dims of the values per thread");
#pragma unroll
      for (int j = 0; j < kInt8Vectors; ++j) {
        const int i = tid + j * kThreads;
        staged[j] =
            values ? *reinterpret_cast<const int4*>(
                         v_head +
                         static_cast<size_t>(2 * tid + j) * src.cache_len + j0)
                   : reinterpret_cast<const int4*>(
                         k_head +
                         static_cast<size_t>(j0 + i / kInt8RowVectors) *
                             kD)[i % kInt8RowVectors];
      }
    } else {
      const bool fresh = j0 >= src.cache_len;
      const __half* base =
          fresh ? (values ? src.v_new : src.k_new) +
                      static_cast<size_t>(head) * src.new_len * kD
                : (values ? v_head : k_head);
      const int first = fresh ? j0 - src.cache_len : j0;
      const int last = (fresh ? src.new_len : src.cache_len) - 1;
#pragma unroll
      for (int j = 0; j < G::kStageVectors; ++j) {
        const int i = tid + j * kThreads;
        const int key = min(first + i / G::kVectorsPerRow, last);
        if constexpr (kRegStage) {
          const int4 loaded = reinterpret_cast<const int4*>(
              base + static_cast<size_t>(key) * kD)[i % G::kVectorsPerRow];
          staged_x[j] = loaded.x;
          staged_y[j] = loaded.y;
          staged_z[j] = loaded.z;
          staged_w[j] = loaded.w;
        } else {
          staged[j] = reinterpret_cast<const int4*>(
              base + static_cast<size_t>(key) * kD)[i % G::kVectorsPerRow];
        }
      }
    }
  };
  // `values` says what load_tile staged.
  auto store_tile = [&](bool values) {
    if constexpr (Src::kQuantBits != 0) {
      // The keys are staged as their integers, which FP16 holds exactly: the
      // score products are then the decomposition's, and the softmax applies
      // the scale of the keys.
      const float scale = values ? src.v_scale : 1.0f;
      int4* row = reinterpret_cast<int4*>(cache_s + (tid / 16) * G::kRowBytes +
                                          (tid % 16) * 32);
      if (staged_fresh || (!values && Src::kQuantBits == 8)) {
        DequantizeVector(staged[0], scale, 0.0f, row);
      } else if (!values) {
        DequantizeNibbles(staged[0].x, staged[0].y, scale, row);
      } else {
        // Columns to rows: the thread's two dims of a key are one word of
        // the key's row.
        const int lo[2] = {staged[0].x, staged[0].y};
        const int hi[2] = {staged[0].z, staged[0].w};
#pragma unroll
        for (int i = 0; i < kTile / 2; ++i) {
          *reinterpret_cast<uint32_t*>(
              cache_s + (8 * (tid / (kThreads / 2)) + i) * G::kRowBytes +
              (tid % (kThreads / 2)) * 4) =
              Src::kQuantBits == 8
                  ? PackHalves(Dequantized(lo[i / 4], i % 4, scale, 0.0f),
                               Dequantized(hi[i / 4], i % 4, scale, 0.0f))
                  : PackHalves(DequantizedNibble(staged[0].x, i, scale),
                               DequantizedNibble(staged[0].y, i, scale));
        }
      }
    } else if constexpr (Src::kInt8) {
      if (values) {
        // Columns to rows: the thread's two dims of key i are one word of
        // row i.
        const int lo[4] = {staged[0].x, staged[0].y, staged[0].z, staged[0].w};
        const int hi[4] = {staged[1].x, staged[1].y, staged[1].z, staged[1].w};
#pragma unroll
        for (int i = 0; i < kTile; ++i) {
          *reinterpret_cast<uint32_t*>(cache_s + i * G::kRowBytes + tid * 4) =
              PackHalves(
                  Dequantized(lo[i / 4], i % 4, src.v_scale, src.v_bias),
                  Dequantized(hi[i / 4], i % 4, src.v_scale, src.v_bias));
        }
      } else {
#pragma unroll
        for (int j = 0; j < kInt8Vectors; ++j) {
          const int i = tid + j * kThreads;
          DequantizeVector(
              staged[j], src.k_scale, src.k_bias,
              reinterpret_cast<int4*>(cache_s +
                                      (i / kInt8RowVectors) * G::kRowBytes +
                                      (i % kInt8RowVectors) * 32));
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < G::kStageVectors; ++j) {
        const int i = tid + j * kThreads;
        if constexpr (kRegStage) {
          *reinterpret_cast<int4*>(cache_s +
                                   (i / G::kVectorsPerRow) * G::kRowBytes +
                                   (i % G::kVectorsPerRow) * 16) =
              make_int4(staged_x[j], staged_y[j], staged_z[j], staged_w[j]);
        } else {
          *reinterpret_cast<int4*>(cache_s +
                                   (i / G::kVectorsPerRow) * G::kRowBytes +
                                   (i % G::kVectorsPerRow) * 16) = staged[j];
        }
      }
    }
  };

  // Scores for rows (g, g + 8) of the row group x keys 8 kg + 2t, + 1 over
  // the warp's k-slices, of the key tile in shared memory. They stay in
  // registers until the softmax of the tile before is done with the scores
  // in shared memory.
  float scores[2][4];
  auto compute_scores = [&]() {
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
      scores[kg][0] = scores[kg][1] = scores[kg][2] = scores[kg][3] = 0.0f;
    }
    // The operands of a k-slice are in registers a k-slice before their
    // multiplications, which then never wait for shared memory.
    uint32_t a[4], b[4];
    LoadMatrixX4(a[0], a[1], a[2], a[3], query_lane);
    LoadMatrixX4(b[0], b[1], b[2], b[3], key_lane);
#pragma unroll
    for (int s = 0; s < G::kWarpSlices; ++s) {
      uint32_t na[4], nb[4];
      if (s + 1 < G::kWarpSlices) {
        LoadMatrixX4(na[0], na[1], na[2], na[3], query_lane + (s + 1) * 32);
        LoadMatrixX4(nb[0], nb[1], nb[2], nb[3], key_lane + (s + 1) * 32);
      }
      Mma(scores[0][0], scores[0][1], scores[0][2], scores[0][3], a[0], a[1],
          a[2], a[3], b[0], b[1]);
      Mma(scores[1][0], scores[1][1], scores[1][2], scores[1][3], a[0], a[1],
          a[2], a[3], b[2], b[3]);
      if (s + 1 < G::kWarpSlices) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          a[i] = na[i];
          b[i] = nb[i];
        }
      }
    }
  };
  auto store_scores = [&]() {
    float* lo = scores_s +
                (static_cast<size_t>(part) * G::kRows + row_group * 16 + g) *
                    kTile +
                2 * t;
    float* hi = lo + 8 * kTile;
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
      *reinterpret_cast<float2*>(lo + 8 * kg) =
          make_float2(scores[kg][0], scores[kg][1]);
      *reinterpret_cast<float2*>(hi + 8 * kg) =
          make_float2(scores[kg][2], scores[kg][3]);
    }
  };

  // Softmax of tile c from the scores in shared memory: a thread handles row
  // tid / kRowThreads and kThreadKeys keys.
  auto softmax = [&](int c) {
    const int j0 = c * kTile;
    const int row = tid / G::kRowThreads;
    const int kq = (tid % G::kRowThreads) * G::kThreadKeys;
    float sc[G::kThreadKeys];
#pragma unroll
    for (int e = 0; e < G::kThreadKeys; e += 2) {
      float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int p = 0; p < G::kPartials; ++p) {
        const size_t pair = (static_cast<size_t>(p) * G::kRows + row) *
                                (kTile / 2) +
                            (kq + e) / 2;
        const float2 partial =
            *reinterpret_cast<const float2*>(scores_s + 2 * pair);
        sum.x += partial.x;
        sum.y += partial.y;
      }
      sc[e] = sum.x;
      sc[e + 1] = sum.y;
      if constexpr (Src::kQuantBits != 0) {
        // The decomposition casts its scores to FP16 before the mask.
        const __half2 rounded =
            __floats2half2_rn(sc[e] * src.k_scale, sc[e + 1] * src.k_scale);
        const float2 scores = __half22float2(rounded);
        sc[e] = scores.x;
        sc[e + 1] = scores.y;
      }
    }
    if (((all_s[c >> 5] >> (c & 31)) & 1u) == 0) {
      const uint8_t* mask_row =
          mask == nullptr ? nullptr
                          : reinterpret_cast<const uint8_t*>(mask) +
                                static_cast<size_t>((r0 + row) % mask_rows) *
                                    seq;
#pragma unroll
      for (int e = 0; e < G::kThreadKeys; ++e) {
        // Keys past the end of the sequence do not exist: no weight, even
        // for a row whose scores are all `fill`.
        const int key = j0 + kq + e;
        const bool visible =
            mask_row == nullptr || mask_row[min(key, seq - 1)] != 0u;
        sc[e] = key < seq ? (visible ? sc[e] : fill) : -INFINITY;
      }
    }
    float tile_max = sc[0];
#pragma unroll
    for (int e = 1; e < G::kThreadKeys; ++e) {
      tile_max = fmaxf(tile_max, sc[e]);
    }
#pragma unroll
    for (int offset = G::kRowThreads / 2; offset > 0; offset >>= 1) {
      tile_max =
          fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset));
    }
    // Weights are relative to the largest score of the row so far and scaled
    // by kProbScale (2^14) so small weights stay in the normal FP16 range.
    const float old_max = max_s[row];
    const float new_max = fmaxf(old_max, tile_max);
    const bool finite = new_max > -INFINITY;
    float tile_sum = 0.0f;
    uint32_t* prob_words = reinterpret_cast<uint32_t*>(
        probs_s + row * G::kProbRowBytes + kq * 2);
#pragma unroll
    for (int e = 0; e < G::kThreadKeys; e += 2) {
      const __half2 packed = __floats2half2_rn(
          finite ? expf(sc[e] - new_max) * kProbScale : 0.0f,
          finite ? expf(sc[e + 1] - new_max) * kProbScale : 0.0f);
      // The row sums use the rounded weights the value product sees.
      const float2 rounded = __half22float2(packed);
      tile_sum += rounded.x + rounded.y;
      prob_words[e / 2] = *reinterpret_cast<const uint32_t*>(&packed);
    }
#pragma unroll
    for (int offset = G::kRowThreads / 2; offset > 0; offset >>= 1) {
      tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, offset);
    }
    // The rows of a warp are those of one row group; the running sums of a
    // row group are only rescaled when the maximum of one of its rows grew.
    const float scale =
        old_max >= new_max
            ? 1.0f
            : (old_max == -INFINITY ? 0.0f : expf(old_max - new_max));
    if (tid % G::kRowThreads == 0) {
      max_s[row] = new_max;
      sum_s[row] = sum_s[row] * scale + tile_sum;
      scale_s[row] = scale;
    }
    const bool rescaled = __any_sync(0xffffffffu, scale != 1.0f);
    if (lane == 0) {
      rescaled_s[warp] = rescaled ? 1 : 0;
    }
  };

  // A tile is loaded into registers as soon as those are free, a phase
  // before the block stores and needs it. Two phases per tile c:
  //   A  the softmax of c, and the scores of the next tile from its keys;
  //   B  the value products of c.
  // The two warps of a tensor unit (w and w + 4) take phase A in opposite
  // orders, so that the unit multiplies for one while the other computes the
  // softmax.
  const bool scores_first = (warp & 4) != 0;
  int c = next_tile(split);
  int next = tiles;
  if (c < tiles) {
    load_tile(/*values=*/false, c);
    store_tile(/*values=*/false);
    next = next_tile(c + splits);
    if (next < tiles) {
      load_tile(/*values=*/false, next);
    }
    __syncthreads();
    compute_scores();
    __syncthreads();
    store_scores();
  }
  while (c < tiles) {
    if (next < tiles) {
      store_tile(/*values=*/false);
    }
    load_tile(/*values=*/true, c);
    __syncthreads();
    if (scores_first) {
      if (next < tiles) {
        compute_scores();
      }
      softmax(c);
    } else {
      softmax(c);
      if (next < tiles) {
        compute_scores();
      }
    }
    __syncthreads();

    store_tile(/*values=*/true);
    int after = tiles;
    if (next < tiles) {
      store_scores();
      after = next_tile(next + splits);
      if (after < tiles) {
        load_tile(/*values=*/false, after);
      }
    }
    __syncthreads();
    // Values: rows of the row group x the warp's dims, accumulated directly in
    // fp32.
    {
      bool rescaled = false;
#pragma unroll
      for (int w = 0; w < G::kGroupWarps; ++w) {
        rescaled = rescaled || rescaled_s[row_group * G::kGroupWarps + w] != 0;
      }
      uint32_t a0, a1, a2, a3;
      LoadMatrixX4(a0, a1, a2, a3, probs_lane);
      uint32_t b[4];
      LoadMatrixX4Trans(b[0], b[1], b[2], b[3], value_lane);
      if (rescaled) {
        const float scale_lo = scale_s[row_group * 16 + g];
        const float scale_hi = scale_s[row_group * 16 + g + 8];
#pragma unroll
        for (int ns = 0; ns < G::kNSlices; ++ns) {
          acc[ns][0] *= scale_lo;
          acc[ns][1] *= scale_lo;
          acc[ns][2] *= scale_hi;
          acc[ns][3] *= scale_hi;
        }
      }
#pragma unroll
      for (int ns = 0; ns < G::kNSlices; ns += 2) {
        uint32_t nb[4];
        if (ns + 2 < G::kNSlices) {
          LoadMatrixX4Trans(nb[0], nb[1], nb[2], nb[3],
                            value_lane + (ns + 2) * 16);
        }
        Mma(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a0, a1, a2, a3,
            b[0], b[1]);
        Mma(acc[ns + 1][0], acc[ns + 1][1], acc[ns + 1][2], acc[ns + 1][3], a0,
            a1, a2, a3, b[2], b[3]);
        if (ns + 2 < G::kNSlices) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            b[i] = nb[i];
          }
        }
      }
    }
    __syncthreads();
    c = next;
    next = after;
  }

  // acc[ns][{0, 1}] are row g, dims 8 * ns + 2t + {0, 1} of the warp's range.
  const int row_lo = row_group * 16 + g;
  const size_t column = static_cast<size_t>(part) * G::kWarpDims + 2 * t;
  if (splits == 1) {
    const float sum_lo = sum_s[row_lo];
    const float sum_hi = sum_s[row_lo + 8];
    const float inv_lo = sum_lo > 0.0f ? 1.0f / sum_lo : 0.0f;
    const float inv_hi = sum_hi > 0.0f ? 1.0f / sum_hi : 0.0f;
    OutT* out_head = out + static_cast<size_t>(head) * rows * kD;
    uint32_t* out_lo = reinterpret_cast<uint32_t*>(
        out_head + static_cast<size_t>(r0 + row_lo) * kD + column);
    uint32_t* out_hi = reinterpret_cast<uint32_t*>(
        out_head + static_cast<size_t>(r0 + row_lo + 8) * kD + column);
#pragma unroll
    for (int ns = 0; ns < G::kNSlices; ++ns) {
      out_lo[ns * 4] =
          PackOutput<OutT>(acc[ns][0] * inv_lo, acc[ns][1] * inv_lo);
      out_hi[ns * 4] =
          PackOutput<OutT>(acc[ns][2] * inv_hi, acc[ns][3] * inv_hi);
    }
    return;
  }
  const size_t partial =
      (static_cast<size_t>(head) * (rows / G::kRows) + r0 / G::kRows) * splits +
      split;
  float* acc_lo = ws_acc + (partial * G::kRows + row_lo) * kD + column;
  float* acc_hi = ws_acc + (partial * G::kRows + row_lo + 8) * kD + column;
#pragma unroll
  for (int ns = 0; ns < G::kNSlices; ++ns) {
    *reinterpret_cast<float2*>(acc_lo + ns * 8) =
        make_float2(acc[ns][0], acc[ns][1]);
    *reinterpret_cast<float2*>(acc_hi + ns * 8) =
        make_float2(acc[ns][2], acc[ns][3]);
  }
  if (tid < G::kRows) {
    ws_m[partial * G::kRows + tid] = max_s[tid];
    ws_l[partial * G::kRows + tid] = sum_s[tid];
  }
}

// One block per query row, two dims per thread: merges the partial sums of
// the splits.
template <typename T, int kD>
__global__ void __launch_bounds__(kD / 2)
    CombineKernel(const float* __restrict__ ws_acc,
                  const float* __restrict__ ws_m,
                  const float* __restrict__ ws_l, int splits,
                  T* __restrict__ out) {
  constexpr int kCombineThreads = kD / 2;
  constexpr int kCombineWarps = kCombineThreads / 32;
  constexpr int kBlockRows = kBlockElements / kD;
  __shared__ float max_s[kCombineWarps];
  const int row = blockIdx.x;
  const int r = row % kBlockRows;
  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(row / kBlockRows) * splits;
  float m = -INFINITY;
  for (int s = tid; s < splits; s += kCombineThreads) {
    m = fmaxf(m, ws_m[(base + s) * kBlockRows + r]);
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
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const size_t idx = (base + s) * kBlockRows + r;
    const float ms = ws_m[idx];
    const float w = ms > -INFINITY ? expf(ms - m) : 0.0f;
    l = fmaf(w, ws_l[idx], l);
    const float2 partial =
        *reinterpret_cast<const float2*>(ws_acc + idx * kD + tid * 2);
    acc0 = fmaf(w, partial.x, acc0);
    acc1 = fmaf(w, partial.y, acc1);
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(row) * kD + tid * 2) =
      PackOutput<T>(acc0 * inv, acc1 * inv);
}

// The sum of the four INT8 values of a word.
__device__ __forceinline__ int ByteSum(int word) {
  return static_cast<int8_t>(word) + static_cast<int8_t>(word >> 8) +
         static_cast<int8_t>(word >> 16) + (word >> 24);
}

// mean[head * depth + d] = the average over all keys of dim d of an INT8
// value cache stored as columns [heads, depth, cache_len], dequantized: what
// a row that sees no key gets from a softmax over equal scores. Nothing is
// read unless some mask row is such a row (blind_bits, see
// BlockBitmapKernel). grid (depth / kMeanDims, heads): kThreads / kMeanDims
// threads share the cache_len / 16 vectors of a dim. `scale` is the scale of
// the cache divided by cache_len.
constexpr int kMeanDims = 4;

__global__ void __launch_bounds__(kThreads)
    BlindMeanKernel(const int8_t* __restrict__ v, int depth, int cache_len,
                    const uint32_t* __restrict__ blind_bits, int blind_words,
                    float scale, float bias, float* __restrict__ mean) {
  constexpr int kDimThreads = kThreads / kMeanDims;
  __shared__ int sums_s[kWarps];
  uint32_t blind = 0;
  for (int w = threadIdx.x; w < blind_words; w += kThreads) {
    blind |= blind_bits[w];
  }
  if (__syncthreads_or(blind != 0 ? 1 : 0) == 0) {
    return;
  }
  const int dim = blockIdx.x * kMeanDims + threadIdx.x / kDimThreads;
  const int4* column = reinterpret_cast<const int4*>(
      v + (static_cast<size_t>(blockIdx.y) * depth + dim) * cache_len);
  int sum = 0;
  for (int i = threadIdx.x % kDimThreads; i < cache_len / 16;
       i += kDimThreads) {
    const int4 bytes = column[i];
    sum += ByteSum(bytes.x) + ByteSum(bytes.y) + ByteSum(bytes.z) +
           ByteSum(bytes.w);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  if (threadIdx.x % 32 == 0) {
    sums_s[threadIdx.x / 32] = sum;
  }
  __syncthreads();
  if (threadIdx.x % kDimThreads == 0) {
    int total = 0;
#pragma unroll
    for (int w = 0; w < kDimThreads / 32; ++w) {
      total += sums_s[threadIdx.x / 32 + w];
    }
    mean[static_cast<size_t>(blockIdx.y) * depth + dim] =
        fmaf(static_cast<float>(total), scale, bias);
  }
}

// The rows whose mask row sees no key (blind_bits) get `mean` of their head,
// or zero without one (a `fill` of -inf gives such a row no weight at all).
// One block per attention block, two dims per thread.
template <typename T, int kD>
__global__ void __launch_bounds__(kD / 2)
    BlindRowsKernel(const uint32_t* __restrict__ blind_bits,
                    const float* __restrict__ mean, int mask_rows, int rows,
                    T* __restrict__ out) {
  constexpr int kBlockRows = kBlockElements / kD;
  constexpr int kBlockWords = kBlockRows / 32;
  const int row_tiles = rows / kBlockRows;
  const int head = blockIdx.x / row_tiles;
  const int r0 = (blockIdx.x % row_tiles) * kBlockRows;
  const uint32_t* bits =
      blind_bits +
      static_cast<size_t>((r0 % mask_rows) / kBlockRows) * kBlockWords;
  uint32_t blind[kBlockWords];
  uint32_t any = 0;
#pragma unroll
  for (int w = 0; w < kBlockWords; ++w) {
    blind[w] = bits[w];
    any |= blind[w];
  }
  if (any == 0) {
    return;
  }
  const int tid = threadIdx.x;
  const float2 values =
      mean == nullptr
          ? make_float2(0.0f, 0.0f)
          : *reinterpret_cast<const float2*>(
                mean + static_cast<size_t>(head) * kD + tid * 2);
  const uint32_t word = PackOutput<T>(values.x, values.y);
  T* out_block = out + (static_cast<size_t>(head) * rows + r0) * kD;
  for (int r = 0; r < kBlockRows; ++r) {
    if ((blind[r >> 5] >> (r & 31)) & 1u) {
      *reinterpret_cast<uint32_t*>(out_block + static_cast<size_t>(r) * kD +
                                   tid * 2) = word;
    }
  }
}

int BlockRows(int depth) { return kBlockElements / depth; }

int Tiles(const LiteRtNvidiaAttentionShape& shape) {
  return (shape.cache_len + shape.new_len + kTile - 1) / kTile;
}

int Words(const LiteRtNvidiaAttentionShape& shape) {
  return (Tiles(shape) + 31) / 32;
}

// The split count bounds the workspace, which is sized from the shape alone
// (the plan may be built on another device than the one that runs it).
int MaxSplits(const LiteRtNvidiaAttentionShape& shape,
              size_t max_partial_bytes = kMaxPartialBytes) {
  const size_t part_bytes = static_cast<size_t>(shape.heads) * shape.rows *
                            (shape.depth + 2) * sizeof(float);
  const size_t fit = max_partial_bytes / part_bytes;
  const int tiles = Tiles(shape);
  const int splits =
      fit < 1 ? 1 : (fit > kMaxSplits ? kMaxSplits : static_cast<int>(fit));
  return splits < tiles ? splits : tiles;
}

size_t BitmapBytes(const LiteRtNvidiaAttentionShape& shape) {
  const size_t block_rows = BlockRows(shape.depth);
  const size_t bitmaps = shape.mask_rows + shape.mask_rows / block_rows;
  const size_t bytes = bitmaps * 2 * Words(shape) * sizeof(uint32_t);
  return (bytes + 255) / 256 * 256;
}

// One block fills a multiprocessor, so the blocks run in waves of
// `multiprocessors`. Costs in units of one tile of one block: a block takes
// its share of the tiles plus about 12 to start, and merging the partial sums
// of a row about depth / 256000 per split.
int ChooseSplits(const LiteRtNvidiaAttentionShape& shape, int multiprocessors,
                 int max_splits) {
  const int blocks = shape.heads * (shape.rows / BlockRows(shape.depth));
  const double tiles = Tiles(shape);
  const double merge = static_cast<double>(shape.heads) * shape.rows *
                       shape.depth / 256000.0;
  int best = 1;
  double best_cost = 0.0;
  for (int s = 1; s <= max_splits; ++s) {
    const int waves = (blocks * s + multiprocessors - 1) / multiprocessors;
    const double cost = waves * (tiles / s + 12.0) + (s > 1 ? merge * s : 0.0);
    if (s == 1 || cost < best_cost) {
      best_cost = cost;
      best = s;
    }
  }
  return best;
}

struct DeviceLimits {
  int multiprocessors = 0;
  int shared_memory_optin = 0;
  int major = 0;
};

cudaError_t GetDeviceLimits(DeviceLimits* limits, int* out_device = nullptr) {
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  if (out_device != nullptr) *out_device = device;
  static std::atomic<int> cached_state[kMaxDevices]{};
  static std::atomic<int> cached_sms[kMaxDevices]{};
  static std::atomic<int> cached_major[kMaxDevices]{};
  static std::atomic<int> cached_smem[kMaxDevices]{};
  const bool cacheable = device >= 0 && device < kMaxDevices;
  if (cacheable && cached_state[device].load(std::memory_order_acquire) != 0) {
    limits->multiprocessors =
        cached_sms[device].load(std::memory_order_relaxed);
    limits->major = cached_major[device].load(std::memory_order_relaxed);
    limits->shared_memory_optin =
        cached_smem[device].load(std::memory_order_relaxed);
    return cudaSuccess;
  }
  DeviceLimits queried{};
  status = cudaDeviceGetAttribute(&queried.multiprocessors,
                                  cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&queried.major,
                                  cudaDevAttrComputeCapabilityMajor, device);
  if (status != cudaSuccess) return status;
  status = cudaDeviceGetAttribute(&queried.shared_memory_optin,
                                  cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                  device);
  if (status != cudaSuccess) return status;
  if (cacheable) {
    cached_sms[device].store(queried.multiprocessors,
                             std::memory_order_relaxed);
    cached_major[device].store(queried.major, std::memory_order_relaxed);
    cached_smem[device].store(queried.shared_memory_optin,
                              std::memory_order_relaxed);
    cached_state[device].store(1, std::memory_order_release);
  }
  *limits = queried;
  return cudaSuccess;
}

template <typename QueryT, typename OutT, int kD, typename Src,
          bool kRegStage = false>
cudaError_t LaunchBlocks(const LiteRtNvidiaAttentionShape& shape, int device,
                         const QueryT* q, const Src& src, const bool* mask,
                         const uint32_t* block_bits, float fill, int splits,
                         float* ws_acc, float* ws_m, float* ws_l, OutT* out,
                         cudaStream_t stream) {
  using G = Geometry<kD>;
  static std::atomic<int> attribute_set[kMaxDevices]{};  // per instantiation
  const bool cacheable = device >= 0 && device < kMaxDevices;
  if (!cacheable ||
      attribute_set[device].load(std::memory_order_acquire) == 0) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    const cudaError_t status = cudaFuncSetAttribute(
        TiledAttentionKernel<QueryT, OutT, kD, Src, kRegStage>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(G::kBytes));
    if (swapped) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (status != cudaSuccess) return status;
    if (cacheable) {
      attribute_set[device].store(1, std::memory_order_release);
    }
  }
  const int period = litert::nvidia::LptPeriod(
      shape.rows, shape.mask_rows, G::kRows, TiledAttnLptOrderEnabled());
  const int strips = shape.heads * (shape.rows / G::kRows / period);
  TiledAttentionKernel<QueryT, OutT, kD, Src, kRegStage>
      <<<dim3(splits, strips, period), kThreads, G::kBytes, stream>>>(
          q, src, mask, block_bits, shape.mask_rows, shape.rows, fill, ws_acc,
          ws_m, ws_l, out);
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess || splits == 1) return status;
  CombineKernel<OutT, kD><<<shape.heads * shape.rows, kD / 2, 0, stream>>>(
      ws_acc, ws_m, ws_l, splits, out);
  return cudaGetLastError();
}

cudaError_t LaunchRowBitmap(const bool* mask, int seq, int mask_rows, int words,
                            uint32_t* row_bits, cudaStream_t stream) {
  RowBitmapKernel<<<dim3((words + kWarps - 1) / kWarps, mask_rows), kThreads, 0,
                    stream>>>(mask, seq, words, TiledAttnFastMaskEnabled(),
                              row_bits);
  return cudaGetLastError();
}

template <typename T>
cudaError_t Launch(const LiteRtNvidiaAttentionShape& shape, const T* q,
                   const Sources& src, const bool* mask, float fill, T* out,
                   void* workspace, cudaStream_t stream) {
  DeviceLimits limits;
  int device = 0;
  cudaError_t status = GetDeviceLimits(&limits, &device);
  if (status != cudaSuccess) return status;
  if (static_cast<size_t>(limits.shared_memory_optin) < kSharedBytes) {
    return cudaErrorInvalidConfiguration;
  }
  const int block_rows = BlockRows(shape.depth);
  const int splits =
      ChooseSplits(shape, limits.multiprocessors, MaxSplits(shape));
  const int seq = shape.cache_len + shape.new_len;
  const int words = Words(shape);
  uint32_t* row_bits = static_cast<uint32_t*>(workspace);
  uint32_t* block_bits =
      row_bits + static_cast<size_t>(shape.mask_rows) * 2 * words;
  float* ws_acc = reinterpret_cast<float*>(static_cast<char*>(workspace) +
                                           BitmapBytes(shape));
  const size_t parts = static_cast<size_t>(shape.heads) * shape.rows * splits;
  float* ws_m = ws_acc + parts * shape.depth;
  float* ws_l = ws_m + parts;
  if (mask != nullptr) {
    status = LaunchRowBitmap(mask, seq, shape.mask_rows, words, row_bits,
                             stream);
    if (status != cudaSuccess) return status;
    if (TiledAttnFastBlockMaskEnabled()) {
      FastBlockBitmapKernel<<<shape.mask_rows / block_rows,
                              kFastBlockBitmapThreads, 0, stream>>>(
          row_bits, block_rows, words, Tiles(shape), block_bits);
    } else {
      BlockBitmapKernel<<<shape.mask_rows / block_rows, kThreads, 0, stream>>>(
          row_bits, block_rows, words, Tiles(shape), block_bits,
          /*blind_bits=*/nullptr);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  } else {
    block_bits = nullptr;
  }
  const bool reg_stage = TiledAttnRegStageEnabled();
  if (shape.depth == 512) {
    return reg_stage
               ? LaunchBlocks<T, T, 512, Sources, /*kRegStage=*/true>(
                     shape, device, q, src, mask, block_bits, fill, splits,
                     ws_acc, ws_m, ws_l, out, stream)
               : LaunchBlocks<T, T, 512, Sources, /*kRegStage=*/false>(
                     shape, device, q, src, mask, block_bits, fill, splits,
                     ws_acc, ws_m, ws_l, out, stream);
  }
  return reg_stage
             ? LaunchBlocks<T, T, 256, Sources, /*kRegStage=*/true>(
                   shape, device, q, src, mask, block_bits, fill, splits,
                   ws_acc, ws_m, ws_l, out, stream)
             : LaunchBlocks<T, T, 256, Sources, /*kRegStage=*/false>(
                   shape, device, q, src, mask, block_bits, fill, splits,
                   ws_acc, ws_m, ws_l, out, stream);
}

// The INT8 shapes of a whole prompt chunk fill the device with one split, and
// the workspace is device memory that every context of the engine holds:
// this much of it may go to partial sums, which leaves the splits to the
// short chunks they help.
constexpr size_t kMaxInt8PartialBytes = size_t{32} << 20;

int MaxInt8Splits(const LiteRtNvidiaAttentionShape& shape) {
  return MaxSplits(shape, kMaxInt8PartialBytes);
}

// Which mask rows see no key, a bit per row, and the average value of every
// dim of every head for them.
size_t BlindBytes(const LiteRtNvidiaAttentionShape& shape) {
  const size_t bytes =
      static_cast<size_t>(shape.mask_rows) / 32 * sizeof(uint32_t) +
      static_cast<size_t>(shape.heads) * shape.depth * sizeof(float);
  return (bytes + 255) / 256 * 256;
}

// The workspace holds the bitmaps, the rows that see no key and their average
// value, then the partial sums.
template <typename T>
cudaError_t LaunchInt8(const LiteRtNvidiaAttentionShape& shape, const T* q,
                       const Int8Sources& src, const bool* mask, float fill,
                       T* out, void* workspace, cudaStream_t stream) {
  constexpr int kD = 512;
  DeviceLimits limits;
  int device = 0;
  cudaError_t status = GetDeviceLimits(&limits, &device);
  if (status != cudaSuccess) return status;
  if (static_cast<size_t>(limits.shared_memory_optin) < kSharedBytes) {
    return cudaErrorInvalidConfiguration;
  }
  const int block_rows = BlockRows(kD);
  const int splits =
      ChooseSplits(shape, limits.multiprocessors, MaxInt8Splits(shape));
  const int words = Words(shape);
  const int blind_words = shape.mask_rows / 32;
  uint32_t* row_bits = static_cast<uint32_t*>(workspace);
  uint32_t* block_bits =
      row_bits + static_cast<size_t>(shape.mask_rows) * 2 * words;
  uint32_t* blind_bits = reinterpret_cast<uint32_t*>(
      static_cast<char*>(workspace) + BitmapBytes(shape));
  float* mean = reinterpret_cast<float*>(blind_bits + blind_words);
  float* ws_acc = reinterpret_cast<float*>(static_cast<char*>(workspace) +
                                           BitmapBytes(shape) +
                                           BlindBytes(shape));
  // One split writes the output itself and has no partial sums.
  const size_t parts =
      splits == 1 ? 0 : static_cast<size_t>(shape.heads) * shape.rows * splits;
  float* ws_m = ws_acc + parts * kD;
  float* ws_l = ws_m + parts;
  status = LaunchRowBitmap(mask, shape.cache_len, shape.mask_rows, words,
                           row_bits, stream);
  if (status != cudaSuccess) return status;
  BlockBitmapKernel<<<shape.mask_rows / block_rows, kThreads, 0, stream>>>(
      row_bits, block_rows, words, Tiles(shape), block_bits, blind_bits);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  // A finite fill gives a row that sees no key the average of all values.
  const bool average = std::isfinite(fill);
  if (average) {
    BlindMeanKernel<<<dim3(kD / kMeanDims, shape.heads), kThreads, 0, stream>>>(
        src.v, kD, shape.cache_len, blind_bits, blind_words,
        src.v_scale / shape.cache_len, src.v_bias, mean);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  status = LaunchBlocks<T, T, kD>(shape, device, q, src, mask, block_bits, fill,
                                  splits, ws_acc, ws_m, ws_l, out, stream);
  if (status != cudaSuccess) return status;
  BlindRowsKernel<T, kD><<<shape.heads * (shape.rows / block_rows), kD / 2, 0,
                           stream>>>(blind_bits, average ? mean : nullptr,
                                     shape.mask_rows, shape.rows, out);
  return cudaGetLastError();
}

// Quantized sources: the workspace holds the bitmaps and the rows that see no
// key, as LaunchInt8 lays them out, then the partial sums. A row that sees no
// key gets zero.
template <typename OutT, int kBits>
cudaError_t LaunchQuant(const LiteRtNvidiaAttentionShape& shape,
                        const __half* q, const QuantSources<kBits>& src,
                        const bool* mask, float fill, OutT* out,
                        void* workspace, cudaStream_t stream) {
  constexpr int kD = 256;
  DeviceLimits limits;
  int device = 0;
  cudaError_t status = GetDeviceLimits(&limits, &device);
  if (status != cudaSuccess) return status;
  if (static_cast<size_t>(limits.shared_memory_optin) < kSharedBytes) {
    return cudaErrorInvalidConfiguration;
  }
  const int block_rows = BlockRows(kD);
  const int splits =
      ChooseSplits(shape, limits.multiprocessors, MaxInt8Splits(shape));
  const int words = Words(shape);
  uint32_t* row_bits = static_cast<uint32_t*>(workspace);
  uint32_t* block_bits =
      row_bits + static_cast<size_t>(shape.mask_rows) * 2 * words;
  uint32_t* blind_bits = reinterpret_cast<uint32_t*>(
      static_cast<char*>(workspace) + BitmapBytes(shape));
  float* ws_acc = reinterpret_cast<float*>(static_cast<char*>(workspace) +
                                           BitmapBytes(shape) +
                                           BlindBytes(shape));
  // One split writes the output itself and has no partial sums.
  const size_t parts =
      splits == 1 ? 0 : static_cast<size_t>(shape.heads) * shape.rows * splits;
  float* ws_m = ws_acc + parts * kD;
  float* ws_l = ws_m + parts;
  status = LaunchRowBitmap(mask, shape.cache_len + shape.new_len,
                           shape.mask_rows, words, row_bits, stream);
  if (status != cudaSuccess) return status;
  BlockBitmapKernel<<<shape.mask_rows / block_rows, kThreads, 0, stream>>>(
      row_bits, block_rows, words, Tiles(shape), block_bits, blind_bits);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  status = LaunchBlocks<__half, OutT, kD>(shape, device, q, src, mask,
                                          block_bits, fill, splits, ws_acc,
                                          ws_m, ws_l, out, stream);
  if (status != cudaSuccess) return status;
  BlindRowsKernel<OutT, kD><<<shape.heads * (shape.rows / block_rows), kD / 2,
                              0, stream>>>(
      blind_bits, /*mean=*/nullptr, shape.mask_rows, shape.rows, out);
  return cudaGetLastError();
}

}  // namespace

extern "C" bool LiteRtNvidiaTiledAttentionSupports(
    const LiteRtNvidiaAttentionShape* shape) {
  if (shape == nullptr || (shape->depth != 256 && shape->depth != 512) ||
      shape->heads <= 0 || shape->rows <= 0 || shape->mask_rows <= 0 ||
      shape->cache_len <= 0 || shape->new_len < 0) {
    return false;
  }
  const int block_rows = BlockRows(shape->depth);
  return shape->rows % block_rows == 0 && shape->mask_rows % block_rows == 0 &&
         shape->rows % shape->mask_rows == 0 &&
         (shape->new_len == 0 || shape->cache_len % kTile == 0) &&
         static_cast<int64_t>(shape->cache_len) + shape->new_len <=
             int64_t{kMaxBitmapWords} * 32 * kTile;
}

extern "C" bool LiteRtNvidiaTiledAttentionAvailable() {
  DeviceLimits limits;
  return GetDeviceLimits(&limits) == cudaSuccess && limits.major >= 8 &&
         static_cast<size_t>(limits.shared_memory_optin) >= kSharedBytes;
}

extern "C" size_t LiteRtNvidiaTiledAttentionWorkspaceBytes(
    const LiteRtNvidiaAttentionShape* shape) {
  if (!LiteRtNvidiaTiledAttentionSupports(shape)) {
    return 0;
  }
  const size_t parts =
      static_cast<size_t>(shape->heads) * shape->rows * MaxSplits(*shape);
  return BitmapBytes(*shape) +
         parts * (static_cast<size_t>(shape->depth) + 2) * sizeof(float);
}

extern "C" cudaError_t LiteRtNvidiaLaunchTiledAttention(
    const LiteRtNvidiaAttentionShape* shape, const void* q, bool q_bf16,
    const void* k, const void* v, const void* k_new, const void* v_new,
    const bool* mask, float fill, void* out, void* workspace,
    cudaStream_t stream) {
  if (!LiteRtNvidiaTiledAttentionSupports(shape) || q == nullptr ||
      k == nullptr || v == nullptr || out == nullptr || workspace == nullptr ||
      (shape->new_len > 0 && (k_new == nullptr || v_new == nullptr))) {
    return cudaErrorInvalidValue;
  }
  const Sources src = {static_cast<const __half*>(k),
                       static_cast<const __half*>(v),
                       static_cast<const __half*>(k_new),
                       static_cast<const __half*>(v_new),
                       shape->cache_len,
                       shape->new_len};
  if (q_bf16) {
    return Launch(*shape, static_cast<const __nv_bfloat16*>(q), src, mask,
                  fill, static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return Launch(*shape, static_cast<const __half*>(q), src, mask, fill,
                static_cast<__half*>(out), workspace, stream);
}

extern "C" bool LiteRtNvidiaTiledAttentionInt8Supports(
    const LiteRtNvidiaAttentionShape* shape) {
  return LiteRtNvidiaTiledAttentionSupports(shape) && shape->depth == 512 &&
         shape->new_len == 0 && shape->cache_len % kTile == 0;
}

extern "C" size_t LiteRtNvidiaTiledAttentionInt8WorkspaceBytes(
    const LiteRtNvidiaAttentionShape* shape) {
  if (!LiteRtNvidiaTiledAttentionInt8Supports(shape)) {
    return 0;
  }
  // One split writes the output itself.
  const int max_splits = MaxInt8Splits(*shape);
  const size_t parts = max_splits == 1 ? 0
                                       : static_cast<size_t>(shape->heads) *
                                             shape->rows * max_splits;
  return BitmapBytes(*shape) + BlindBytes(*shape) +
         parts * (static_cast<size_t>(shape->depth) + 2) * sizeof(float);
}

extern "C" cudaError_t LiteRtNvidiaLaunchTiledAttentionInt8(
    const LiteRtNvidiaAttentionShape* shape, const void* q, bool q_bf16,
    const void* k, const void* v, const LiteRtNvidiaInt8CacheParams* params,
    const bool* mask, float fill, void* out, void* workspace,
    cudaStream_t stream) {
  if (!LiteRtNvidiaTiledAttentionInt8Supports(shape) || q == nullptr ||
      k == nullptr || v == nullptr || params == nullptr || mask == nullptr ||
      out == nullptr || workspace == nullptr || !params->value_columns ||
      !std::isfinite(params->k_scale) || !std::isfinite(params->v_scale)) {
    return cudaErrorInvalidValue;
  }
  const Int8Sources src = {
      static_cast<const int8_t*>(k),
      static_cast<const int8_t*>(v),
      shape->cache_len,
      params->k_scale,
      -static_cast<float>(params->k_zero_point) * params->k_scale,
      params->v_scale,
      -static_cast<float>(params->v_zero_point) * params->v_scale};
  if (q_bf16) {
    return LaunchInt8(*shape, static_cast<const __nv_bfloat16*>(q), src, mask,
                      fill, static_cast<__nv_bfloat16*>(out), workspace,
                      stream);
  }
  return LaunchInt8(*shape, static_cast<const __half*>(q), src, mask, fill,
                    static_cast<__half*>(out), workspace, stream);
}

extern "C" bool LiteRtNvidiaTiledQuantAttentionSupports(
    const LiteRtNvidiaAttentionShape* shape, int32_t cache_bits) {
  return LiteRtNvidiaTiledAttentionSupports(shape) && shape->depth == 256 &&
         shape->cache_len % kTile == 0 && (cache_bits == 8 || cache_bits == 4);
}

extern "C" size_t LiteRtNvidiaTiledQuantAttentionWorkspaceBytes(
    const LiteRtNvidiaAttentionShape* shape) {
  if (!LiteRtNvidiaTiledQuantAttentionSupports(shape, 8)) {
    return 0;
  }
  // One split writes the output itself.
  const int max_splits = MaxInt8Splits(*shape);
  const size_t parts = max_splits == 1 ? 0
                                       : static_cast<size_t>(shape->heads) *
                                             shape->rows * max_splits;
  return BitmapBytes(*shape) + BlindBytes(*shape) +
         parts * (static_cast<size_t>(shape->depth) + 2) * sizeof(float);
}

extern "C" cudaError_t LiteRtNvidiaLaunchTiledQuantAttention(
    const LiteRtNvidiaAttentionShape* shape,
    const LiteRtNvidiaQuantAttentionParams* params, const void* q,
    const void* k, const void* v, const void* k_new, const void* v_new,
    const bool* mask, float fill, void* out, bool out_bf16, void* workspace,
    cudaStream_t stream) {
  if (params == nullptr ||
      !LiteRtNvidiaTiledQuantAttentionSupports(shape, params->cache_bits) ||
      q == nullptr || k == nullptr || v == nullptr || mask == nullptr ||
      out == nullptr || workspace == nullptr ||
      (shape->new_len > 0 && (k_new == nullptr || v_new == nullptr)) ||
      !std::isfinite(params->k_scale) || !std::isfinite(params->v_scale)) {
    return cudaErrorInvalidValue;
  }
  if (params->cache_bits == 8) {
    const QuantSources<8> src = {static_cast<const int8_t*>(k),
                                 static_cast<const int8_t*>(v),
                                 static_cast<const int8_t*>(k_new),
                                 static_cast<const int8_t*>(v_new),
                                 shape->cache_len,
                                 shape->new_len,
                                 params->k_scale,
                                 params->v_scale};
    if (out_bf16) {
      return LaunchQuant(*shape, static_cast<const __half*>(q), src, mask, fill,
                         static_cast<__nv_bfloat16*>(out), workspace, stream);
    }
    return LaunchQuant(*shape, static_cast<const __half*>(q), src, mask, fill,
                       static_cast<__half*>(out), workspace, stream);
  }
  const QuantSources<4> src = {static_cast<const int8_t*>(k),
                               static_cast<const int8_t*>(v),
                               static_cast<const int8_t*>(k_new),
                               static_cast<const int8_t*>(v_new),
                               shape->cache_len,
                               shape->new_len,
                               params->k_scale,
                               params->v_scale};
  if (out_bf16) {
    return LaunchQuant(*shape, static_cast<const __half*>(q), src, mask, fill,
                       static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return LaunchQuant(*shape, static_cast<const __half*>(q), src, mask, fill,
                     static_cast<__half*>(out), workspace, stream);
}

extern "C" void LiteRtNvidiaSetTiledAttnFastMask(int32_t enabled) {
  tiled_attn_fast_mask.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetTiledAttnFastBlockMask(int32_t enabled) {
  tiled_attn_fast_block_mask.store(enabled, std::memory_order_relaxed);
}

extern "C" bool LiteRtNvidiaTiledAttnFastBlockMaskEnabled() {
  return TiledAttnFastBlockMaskEnabled();
}

extern "C" void LiteRtNvidiaSetTiledAttnRegStage(int32_t enabled) {
  tiled_attn_reg_stage.store(enabled, std::memory_order_relaxed);
}

extern "C" bool LiteRtNvidiaTiledAttnRegStageEnabled() {
  return TiledAttnRegStageEnabled();
}

extern "C" void LiteRtNvidiaSetTiledAttnLptOrder(int32_t enabled) {
  tiled_attn_lpt_order.store(enabled, std::memory_order_relaxed);
}

extern "C" bool LiteRtNvidiaTiledAttnLptOrderEnabled() {
  return TiledAttnLptOrderEnabled();
}
