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

#include "litert/vendors/nvidia/trtllm/qsa_sparse_attention.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "litert/vendors/nvidia/trtllm/lpt_block_order.h"
#include "litert/vendors/nvidia/trtllm/qsa_common.cuh"

namespace {

using litert::nvidia::qsa::CommitAsync;
using litert::nvidia::qsa::CopyAsync16;
using litert::nvidia::qsa::CopyAsync4;
using litert::nvidia::qsa::LoadAsFloat;
using litert::nvidia::qsa::LoadEightAsFloat;
using litert::nvidia::qsa::StoreFromFloat;
using litert::nvidia::qsa::ToFloat;
using litert::nvidia::qsa::WaitAsync;
using litert::nvidia::qsa::WaitAsyncButOne;
using litert::nvidia::qsa::WarpMax;
using litert::nvidia::qsa::WarpSum;

constexpr int kMaxExtraBlocks = 64;
constexpr int kMaxTopk = 4096;
constexpr int64_t kMaxCacheLen = int64_t{1} << 20;
constexpr int kListThreads = 1024;
// The attention CTA: four warps, each walking one row's block list (or a
// quarter of it for a single row).
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
// CTAs a launch aims for, and the fewest blocks a chunk of a list holds.
// Constants, so that how a row's keys are split does not depend on the
// device.
constexpr int kTargetCtas = 256;
constexpr int kMinBlocksPerSplit = 16;
constexpr int kMaxDevices = 64;

std::atomic<int> qsa_decode_fast{-1};
std::atomic<int> qsa_int8_decode_row{-1};
std::atomic<int> qsa_tile_lpt_order{-1};
std::atomic<int32_t> qsa_tile_fetch_for_test{0};
std::atomic<int32_t> qsa_tile_skip_for_test{1};
std::atomic<int32_t> qsa_fold_query_cast_for_test{1};

__host__ __device__ __forceinline__ int32_t EffectiveOutType(
    const LiteRtNvidiaQsaAttentionParams& p) {
  return p.out_type == kLiteRtNvidiaQsaTypeDefault ? p.q_type : p.out_type - 1;
}

__host__ __device__ __forceinline__ int32_t EffectiveQueryType(
    const LiteRtNvidiaQsaAttentionParams& p) {
  return p.q_round_type == kLiteRtNvidiaQsaTypeDefault ? p.q_type
                                                       : p.q_round_type - 1;
}

inline bool ValidOptionalType(int32_t encoded) {
  return encoded >= kLiteRtNvidiaQsaTypeDefault &&
         encoded <= kLiteRtNvidiaQsaTypeBFloat16;
}

__device__ __forceinline__ void RoundQueryEight(int32_t q_round_type,
                                                float (&eight)[8]) {
  if (q_round_type == kLiteRtNvidiaQsaTypeFloat16) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      eight[j] = __half2float(__float2half(eight[j]));
    }
  } else if (q_round_type == kLiteRtNvidiaQsaTypeBFloat16) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      eight[j] = __bfloat162float(__float2bfloat16(eight[j]));
    }
  }
}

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

bool QsaInt8DecodeRowEnabled() {
  const int forced = qsa_int8_decode_row.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_QSA_INT8_DECODE_ROW");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

// Whether a tile launch of one split starts its last tile first
// (lpt_block_order.h) rather than the first.
bool QsaTileLptOrderEnabled() {
  const int forced = qsa_tile_lpt_order.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_QSA_TILE_LPT_ORDER");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

__device__ __forceinline__ void CopyAsync8(void* shared_pointer,
                                           const void* global_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
               :
               : "r"(address), "l"(global_pointer)
               : "memory");
}

// Which of a block's four keys row `row` sees, as bits 0..3.
struct Visibility {
  int32_t type;
  const void* mask;
  const int32_t* mask_rows;
  LiteRtNvidiaQsaRows model;
  int32_t rows;
  int32_t cache_len;
  bool fast_rows;

  __device__ __forceinline__ bool RowInterval(int32_t row, int32_t* lo,
                                              int32_t* hi) const {
    if (mask_rows == nullptr || type == kLiteRtNvidiaQsaMaskRows) return false;
    const int32_t* mr = mask_rows + int64_t{row} * 4;
    if (mr[2] == 0) return false;
    const int32_t clamped_hi = min(max(mr[1], 0), cache_len);
    const int32_t clamped_lo = min(max(mr[0], 0), clamped_hi);
    *lo = clamped_lo;
    *hi = clamped_hi;
    return true;
  }

  __device__ __forceinline__ static uint32_t BlockInInterval(int32_t lo,
                                                             int32_t hi,
                                                             int32_t block) {
    const int32_t t0 = 4 * block;
    if (t0 >= hi || t0 + 4 <= lo) return 0u;
    if (t0 >= lo && t0 + 4 <= hi) return 0xFu;
    uint32_t bits = 0u;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int32_t tok = t0 + t;
      if (tok >= lo && tok < hi) bits |= 1u << t;
    }
    return bits;
  }

  __device__ __forceinline__ bool SingleRowWriteVisible() const {
    return model.ancestors == nullptr ||
           (model.ancestors[0] & uint64_t{1}) != 0;
  }

  __device__ bool Token(int32_t row, int32_t token) const {
    if (token < model.context_len[row]) return true;
    if (model.ancestors != nullptr) {
      uint64_t bits = model.ancestors[row];
      while (bits != 0) {
        const int j = __ffsll(static_cast<long long>(bits)) - 1;
        bits &= bits - 1;
        if (j < rows && model.write_index[j] == token) return true;
      }
      return false;
    }
    const int32_t slot = model.slot != nullptr ? model.slot[row] : 0;
    for (int32_t j = 0; j <= row; ++j) {
      if (model.write_index[j] == token &&
          (model.slot == nullptr || model.slot[j] == slot)) {
        return true;
      }
    }
    return false;
  }

  __device__ uint32_t Block(int32_t row, int32_t block) const {
    int32_t interval_lo = 0;
    int32_t interval_hi = 0;
    if (RowInterval(row, &interval_lo, &interval_hi)) {
      return BlockInInterval(interval_lo, interval_hi, block);
    }
    if (fast_rows && type == kLiteRtNvidiaQsaMaskRows && rows == 1) {
      const int32_t token0 = 4 * block;
      const int32_t ctx = model.context_len[0];
      if (token0 + 3 < ctx && token0 + 3 < cache_len) {
        return 0xFu;
      }
      const bool write_ok = SingleRowWriteVisible();
      const int32_t w = model.write_index[0];
      uint32_t bits = 0;
      for (int t = 0; t < 4; ++t) {
        const int32_t token = token0 + t;
        if (token >= cache_len) break;
        if (token < ctx || (write_ok && token == w)) bits |= 1u << t;
      }
      return bits;
    }
    const int64_t at = int64_t{row} * cache_len + int64_t{4} * block;
    // Whole blocks of a cache of a multiple of 4 keys are aligned: one load.
    if (cache_len % 4 == 0 && type == kLiteRtNvidiaQsaMaskBool) {
      const uint32_t bytes =
          *reinterpret_cast<const uint32_t*>(
              static_cast<const uint8_t*>(mask) + at);
      return ((bytes & 0xFFu) != 0 ? 1u : 0u) |
             ((bytes & 0xFF00u) != 0 ? 2u : 0u) |
             ((bytes & 0xFF0000u) != 0 ? 4u : 0u) |
             ((bytes & 0xFF000000u) != 0 ? 8u : 0u);
    }
    if (cache_len % 4 == 0 && type == kLiteRtNvidiaQsaMaskFloat) {
      const float4 m =
          *reinterpret_cast<const float4*>(static_cast<const float*>(mask) + at);
      return (m.x == 0.0f ? 1u : 0u) | (m.y == 0.0f ? 2u : 0u) |
             (m.z == 0.0f ? 4u : 0u) | (m.w == 0.0f ? 8u : 0u);
    }
    // Keys past the cache (the short last block) are not seen.
    uint32_t bits = 0;
    for (int t = 0; t < 4; ++t) {
      const int32_t token = 4 * block + t;
      if (token >= cache_len) break;
      bool seen;
      if (type == kLiteRtNvidiaQsaMaskBool) {
        seen = static_cast<const uint8_t*>(mask)[at + t] != 0;
      } else if (type == kLiteRtNvidiaQsaMaskFloat) {
        seen = static_cast<const float*>(mask)[at + t] == 0.0f;
      } else {
        seen = Token(row, token);
      }
      if (seen) bits |= 1u << t;
    }
    return bits;
  }

  // Block() of the blocks [block, block + 4) below `end` of row `row`, four
  // bits each (block a multiple of 4): one load for whole blocks of a bool
  // mask whose rows start 16 bytes aligned.
  __device__ uint32_t FourBlocks(int32_t row, int32_t block,
                                 int32_t end) const {
    int32_t interval_lo = 0;
    int32_t interval_hi = 0;
    if (RowInterval(row, &interval_lo, &interval_hi)) {
      uint32_t bits = 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (block + i < end) {
          bits |= BlockInInterval(interval_lo, interval_hi, block + i)
                  << (4 * i);
        }
      }
      return bits;
    }
    if (type == kLiteRtNvidiaQsaMaskBool && block + 4 <= end &&
        4 * (block + 4) <= cache_len && (row == 0 || cache_len % 16 == 0)) {
      const uint4 bytes = *reinterpret_cast<const uint4*>(
          static_cast<const uint8_t*>(mask) + int64_t{row} * cache_len +
          int64_t{4} * block);
      const uint32_t words[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
      uint32_t bits = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        bits |= (((words[i] & 0xFFu) != 0 ? 1u : 0u) |
                 ((words[i] & 0xFF00u) != 0 ? 2u : 0u) |
                 ((words[i] & 0xFF0000u) != 0 ? 4u : 0u) |
                 ((words[i] & 0xFF000000u) != 0 ? 8u : 0u))
                << (4 * i);
      }
      return bits;
    }
    uint32_t bits = 0;
    for (int i = 0; i < 4 && block + i < end; ++i) {
      bits |= Block(row, block + i) << (4 * i);
    }
    return bits;
  }
};

__device__ int32_t BlockExclusiveScan(int32_t value, int32_t* warp_sums,
                                      int32_t* total) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  int32_t inclusive = value;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int32_t other = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) inclusive += other;
  }
  __syncthreads();
  if (lane == 31) warp_sums[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    const int warps = blockDim.x / 32;
    int32_t sum = lane < warps ? warp_sums[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t other = __shfl_up_sync(0xffffffffu, sum, offset);
      if (lane >= offset) sum += other;
    }
    if (lane < warps) warp_sums[lane] = sum;
  }
  __syncthreads();
  const int32_t before = warp == 0 ? 0 : warp_sums[warp - 1];
  *total = warp_sums[blockDim.x / 32 - 1];
  return before + inclusive - value;
}

// Writes the set bits of `bitmap` (`words` words in shared memory) as
// ascending indices into `list`, at most `capacity`, and their count (capped)
// into `count`. Every thread of the CTA takes part.
__device__ void CompactBitmap(const uint32_t* bitmap, int32_t words,
                              int32_t capacity, int32_t* list, int32_t* count,
                              int32_t* warp_sums) {
  const int32_t per = (words + blockDim.x - 1) / blockDim.x;
  const int32_t lo = min(words, static_cast<int32_t>(threadIdx.x) * per);
  const int32_t hi = min(words, lo + per);
  int32_t mine = 0;
  for (int32_t w = lo; w < hi; ++w) mine += __popc(bitmap[w]);
  int32_t total = 0;
  int32_t offset = BlockExclusiveScan(mine, warp_sums, &total);
  for (int32_t w = lo; w < hi && offset < capacity; ++w) {
    uint32_t bits = bitmap[w];
    while (bits != 0 && offset < capacity) {
      const int bit = __ffs(bits) - 1;
      bits &= bits - 1;
      list[offset++] = w * 32 + bit;
    }
  }
  if (threadIdx.x == 0) *count = min(total, capacity);
}

// A row's blocks: the selected ones and those it sees partly, as a bitmap
// over the cache's blocks built in shared memory, listed in ascending order.
__global__ void __launch_bounds__(kListThreads) QsaListKernel(
    LiteRtNvidiaQsaAttentionParams p, const int32_t* __restrict__ topk,
    Visibility visibility, int32_t capacity, int32_t* __restrict__ lists,
    int32_t* __restrict__ counts) {
  extern __shared__ uint32_t bitmap[];
  __shared__ int32_t warp_sums[32];
  const int32_t row = blockIdx.x;
  // Selectable blocks; a short last block (cache_len % 4 keys) is seen
  // partly whenever any of its keys is.
  const int32_t blocks = p.cache_len / 4;
  const int32_t all_blocks = (p.cache_len + 3) / 4;
  const int32_t words = (all_blocks + 31) / 32;
  for (int32_t w = threadIdx.x; w < words; w += blockDim.x) bitmap[w] = 0;
  __syncthreads();
  int32_t interval_lo = 0;
  int32_t interval_hi = 0;
  if (visibility.RowInterval(row, &interval_lo, &interval_hi)) {
    if (threadIdx.x == 0 && interval_lo < interval_hi) {
      const int32_t b0 = interval_lo / 4;
      const uint32_t seen0 =
          Visibility::BlockInInterval(interval_lo, interval_hi, b0);
      if (seen0 != 0 && seen0 != 0xFu) {
        atomicOr(&bitmap[b0 / 32], 1u << (b0 % 32));
      }
      const int32_t b1 = (interval_hi - 1) / 4;
      if (b1 != b0) {
        const uint32_t seen1 =
            Visibility::BlockInInterval(interval_lo, interval_hi, b1);
        if (seen1 != 0 && seen1 != 0xFu) {
          atomicOr(&bitmap[b1 / 32], 1u << (b1 % 32));
        }
      }
    }
  } else if (visibility.fast_rows && p.rows == 1 &&
             visibility.type == kLiteRtNvidiaQsaMaskRows) {
    // Only the blocks holding context_len or write_index can be partly seen.
    if (threadIdx.x == 0) {
      const int32_t ctx = min(max(visibility.model.context_len[0], 0),
                              p.cache_len);
      const int32_t b0 = ctx / 4;
      if (b0 < all_blocks) {
        const uint32_t seen = visibility.Block(0, b0);
        if (seen != 0 && seen != 0xFu) {
          atomicOr(&bitmap[b0 / 32], 1u << (b0 % 32));
        }
      }
      const int32_t w_idx = visibility.model.write_index[0];
      if (visibility.SingleRowWriteVisible() && w_idx >= 0 &&
          w_idx < p.cache_len && w_idx / 4 != b0) {
        const int32_t b1 = w_idx / 4;
        const uint32_t seen = visibility.Block(0, b1);
        if (seen != 0 && seen != 0xFu) {
          atomicOr(&bitmap[b1 / 32], 1u << (b1 % 32));
        }
      }
    }
  } else {
    // Four blocks a load where the mask allows it: a warp waits for each.
    for (int32_t b = 4 * threadIdx.x; b < all_blocks; b += 4 * blockDim.x) {
      const uint32_t four = visibility.FourBlocks(row, b, all_blocks);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t seen = (four >> (4 * i)) & 0xFu;
        if (seen != 0 && seen != 0xFu) {
          atomicOr(&bitmap[(b + i) / 32], 1u << ((b + i) % 32));
        }
      }
    }
  }
  for (int32_t i = threadIdx.x; i < p.block_topk; i += blockDim.x) {
    const int32_t b = topk[int64_t{row} * p.block_topk + i];
    if (b >= 0 && b < blocks) atomicOr(&bitmap[b / 32], 1u << (b % 32));
  }
  __syncthreads();
  CompactBitmap(bitmap, words, capacity, lists + int64_t{row} * capacity,
                counts + row, warp_sums);
}

// Parallel multi-CTA scan of row 0's mask for QsaListCompactKernel: each CTA
// processes kFastListBlocks blocks (`32` uint32_t bitmap words) using warp
// shuffles so eight threads assemble and store one bitmap word cleanly.
constexpr int kFastListThreads = 256;
constexpr int kFastListBlocks = 4 * kFastListThreads;

__global__ void __launch_bounds__(kFastListThreads) QsaListMaskBitmapKernel(
    LiteRtNvidiaQsaAttentionParams p, Visibility visibility,
    uint32_t* __restrict__ partial_bitmap) {
  const int32_t all_blocks = (p.cache_len + 3) / 4;
  const int32_t words = (all_blocks + 31) / 32;
  const int32_t tid = threadIdx.x;
  const int32_t first = static_cast<int32_t>(blockIdx.x) * kFastListBlocks;
  const int32_t end = min(all_blocks, first + kFastListBlocks);
  const int32_t b = first + 4 * tid;
  uint32_t mine = 0;
  if (b < end) {
    const uint32_t four = visibility.FourBlocks(0, b, end);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t seen = (four >> (4 * i)) & 0xFu;
      if (seen != 0 && seen != 0xFu) {
        mine |= 1u << i;
      }
    }
  }
  uint32_t word = mine << (4 * (tid & 7));
  word |= __shfl_xor_sync(0xffffffffu, word, 1);
  word |= __shfl_xor_sync(0xffffffffu, word, 2);
  word |= __shfl_xor_sync(0xffffffffu, word, 4);
  const int32_t w = first / 32 + tid / 8;
  if ((tid & 7) == 0 && w < words) {
    partial_bitmap[w] = word;
  }
}

__global__ void __launch_bounds__(kListThreads) QsaListCompactKernel(
    LiteRtNvidiaQsaAttentionParams p, const uint32_t* __restrict__ in_bitmap,
    const int32_t* __restrict__ topk, int32_t capacity,
    int32_t* __restrict__ lists, int32_t* __restrict__ counts) {
  extern __shared__ uint32_t bitmap[];
  __shared__ int32_t warp_sums[32];
  const int32_t blocks = p.cache_len / 4;
  const int32_t all_blocks = (p.cache_len + 3) / 4;
  const int32_t words = (all_blocks + 31) / 32;
  for (int32_t w = threadIdx.x; w < words; w += blockDim.x) {
    bitmap[w] = in_bitmap[w];
  }
  __syncthreads();
  for (int32_t i = threadIdx.x; i < p.block_topk; i += blockDim.x) {
    const int32_t b = topk[i];
    if (b >= 0 && b < blocks) atomicOr(&bitmap[b / 32], 1u << (b % 32));
  }
  __syncthreads();
  CompactBitmap(bitmap, words, capacity, lists, counts, warp_sums);
}

// A row's blocks for the tensor-core path, as two bitmaps over the cache's
// blocks: the selected blocks the row sees whole (x) and the blocks it sees
// partly, selected or not (y). A CTA takes a slice of kBitmapBlocks blocks
// of a row: a warp waits for each load that misses its cache, and a row's
// mask is a long read for one CTA; here a thread loads the mask of four
// blocks once and an entry of the selection once. Nothing reads the mask
// again but for the partly seen blocks.
constexpr int kBitmapBlocks = 4 * kListThreads;

__global__ void __launch_bounds__(kListThreads) QsaRowBitmapKernel(
    LiteRtNvidiaQsaAttentionParams p, const int32_t* __restrict__ topk,
    Visibility visibility, uint2* __restrict__ bitmaps) {
  __shared__ uint32_t whole_s[kBitmapBlocks / 32];
  __shared__ uint32_t partly_s[kBitmapBlocks / 32];
  __shared__ uint16_t seen_s[kListThreads];  // of a thread's four blocks
  const int32_t tid = threadIdx.x;
  const int32_t row = blockIdx.x;
  const int32_t blocks = p.cache_len / 4;
  const int32_t all_blocks = (p.cache_len + 3) / 4;
  int32_t interval_lo = 0;
  int32_t interval_hi = 0;
  if (visibility.RowInterval(row, &interval_lo, &interval_hi)) {
    // Interval row: slice 0 builds both bitmaps from the selection and at most
    // two boundary blocks without reading the dense mask; other slices return.
    if (blockIdx.y != 0) return;
    const int32_t words = (all_blocks + 31) / 32;
    uint2* row_bm = bitmaps + int64_t{row} * words;
    for (int32_t w = tid; w < words; w += kListThreads) {
      row_bm[w] = make_uint2(0u, 0u);
    }
    __syncthreads();
    if (tid == 0 && interval_lo < interval_hi) {
      const int32_t b0 = interval_lo / 4;
      const uint32_t seen0 =
          Visibility::BlockInInterval(interval_lo, interval_hi, b0);
      if (seen0 != 0u && seen0 != 0xFu) {
        atomicOr(&row_bm[b0 / 32].y, 1u << (b0 % 32));
      }
      const int32_t b1 = (interval_hi - 1) / 4;
      if (b1 != b0) {
        const uint32_t seen1 =
            Visibility::BlockInInterval(interval_lo, interval_hi, b1);
        if (seen1 != 0u && seen1 != 0xFu) {
          atomicOr(&row_bm[b1 / 32].y, 1u << (b1 % 32));
        }
      }
    }
    for (int32_t i = tid; i < p.block_topk; i += kListThreads) {
      const int32_t selected = topk[int64_t{row} * p.block_topk + i];
      if (selected < 0 || selected >= blocks) continue;
      const int32_t base = 4 * selected;
      if (base >= interval_lo && base + 4 <= interval_hi) {
        atomicOr(&row_bm[selected / 32].x, 1u << (selected % 32));
      }
    }
    return;
  }
  const int32_t first = static_cast<int32_t>(blockIdx.y) * kBitmapBlocks;
  const int32_t end = min(all_blocks, first + kBitmapBlocks);
  if (tid < kBitmapBlocks / 32) {
    whole_s[tid] = 0;
    partly_s[tid] = 0;
  }
  // Both loads at once.
  const int32_t b = first + 4 * tid;
  const uint32_t four = b < end ? visibility.FourBlocks(row, b, end) : 0u;
  int32_t selected =
      tid < p.block_topk ? topk[int64_t{row} * p.block_topk + tid] : -1;
  seen_s[tid] = static_cast<uint16_t>(four);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t seen = (four >> (4 * i)) & 0xFu;
    if (seen != 0 && seen != 0xFu) {
      atomicOr(&partly_s[(b + i - first) / 32], 1u << ((b + i) % 32));
    }
  }
  for (int32_t i = tid; i < p.block_topk; i += kListThreads) {
    if (i != tid) selected = topk[int64_t{row} * p.block_topk + i];
    if (selected < first || selected >= end || selected >= blocks) continue;
    const int32_t at = selected - first;
    if (((seen_s[at / 4] >> (4 * (at % 4))) & 0xFu) == 0xFu) {
      atomicOr(&whole_s[at / 32], 1u << (at % 32));
    }
  }
  __syncthreads();
  // The slice's words of the row's (a slice starts at a multiple of 32).
  const int32_t words = (all_blocks + 31) / 32;
  const int32_t w = first / 32 + tid;
  if (tid < kBitmapBlocks / 32 && w < words) {
    bitmaps[int64_t{row} * words + w] = make_uint2(whole_s[tid], partly_s[tid]);
  }
}

// The tiles of the row model's rows: runs of up to tile_rows consecutive
// rows of one slot (a tile's rows read one slot's caches). tile_map[0] is
// their count, then each tile's first row and rows.
__global__ void QsaRowTilesKernel(LiteRtNvidiaQsaAttentionParams p,
                                  LiteRtNvidiaQsaRows model, int32_t tile_rows,
                                  int32_t* __restrict__ tile_map) {
  if (threadIdx.x != 0) return;
  int32_t tiles = 0;
  int32_t start = 0;
  for (int32_t r = 1; r <= p.rows; ++r) {
    if (r == p.rows || r - start == tile_rows ||
        (model.slot != nullptr && model.slot[r] != model.slot[start])) {
      tile_map[1 + 2 * tiles] = start;
      tile_map[2 + 2 * tiles] = r - start;
      ++tiles;
      start = r;
    }
  }
  tile_map[0] = tiles;
}

// A tile's first row and rows: from the tile map, or tile_rows rows each.
// False for a tile past the map's.
__device__ __forceinline__ bool TileRows(const int32_t* tile_map,
                                         int32_t tile, int32_t tile_rows,
                                         int32_t rows, int32_t* row0,
                                         int32_t* count) {
  if (tile_map != nullptr) {
    if (tile >= tile_map[0]) return false;
    *row0 = tile_map[1 + 2 * tile];
    *count = tile_map[2 + 2 * tile];
    return true;
  }
  *row0 = tile * tile_rows;
  *count = min(tile_rows, rows - *row0);
  return true;
}

// The blocks some row of a tile of rows attends to, in ascending order (the
// union of the rows' bitmaps), each with the rows that see it whole (bit r
// for row r of the tile) and those that see it partly (bit 16 + r), in
// `members`.
__global__ void __launch_bounds__(kListThreads) QsaTileListKernel(
    LiteRtNvidiaQsaAttentionParams p, int32_t tile_rows,
    const int32_t* __restrict__ tile_map, const uint2* __restrict__ bitmaps,
    int32_t capacity, int32_t* __restrict__ lists,
    uint32_t* __restrict__ members, int32_t* __restrict__ counts) {
  extern __shared__ uint32_t bitmap[];
  __shared__ int32_t warp_sums[32];
  const int32_t tile = blockIdx.x;
  int32_t row0 = 0;
  int32_t rows = 0;
  if (!TileRows(tile_map, tile, tile_rows, p.rows, &row0, &rows)) return;
  const int32_t words = ((p.cache_len + 3) / 4 + 31) / 32;
  for (int32_t w = threadIdx.x; w < words; w += blockDim.x) {
    uint32_t any = 0;
    for (int32_t r = 0; r < rows; ++r) {
      const uint2 row_bits = bitmaps[int64_t{row0 + r} * words + w];
      any |= row_bits.x | row_bits.y;
    }
    bitmap[w] = any;
  }
  __syncthreads();
  int32_t* list = lists + int64_t{tile} * capacity;
  CompactBitmap(bitmap, words, capacity, list, counts + tile, warp_sums);
  __syncthreads();
  uint32_t* member = members + int64_t{tile} * capacity;
  for (int32_t i = threadIdx.x; i < counts[tile]; i += blockDim.x) {
    const int32_t block = list[i];
    uint32_t rows_in = 0;
    for (int32_t r = 0; r < rows; ++r) {
      const uint2 row_bits =
          bitmaps[int64_t{row0 + r} * words + block / 32];
      rows_in |= ((row_bits.x >> (block % 32)) & 1u) << r;
      rows_in |= ((row_bits.y >> (block % 32)) & 1u) << (16 + r);
    }
    member[i] = rows_in;
  }
}

template <typename Cache>
struct Vec;
// Loads kN (2, 4 or 8) consecutive cache values as FP32, in the widest
// aligned vectors: a lane's slice starts at a multiple of kN.
template <>
struct Vec<float> {
  template <int kN>
  __device__ static void Load(const float* at, float (&out)[kN]) {
    if constexpr (kN % 4 == 0) {
#pragma unroll
      for (int i = 0; i < kN; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(at + i);
        out[i] = v.x;
        out[i + 1] = v.y;
        out[i + 2] = v.z;
        out[i + 3] = v.w;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kN; i += 2) {
        const float2 v = *reinterpret_cast<const float2*>(at + i);
        out[i] = v.x;
        out[i + 1] = v.y;
      }
    }
  }
};
template <>
struct Vec<__half> {
  template <int kN>
  __device__ static void Load(const __half* at, float (&out)[kN]) {
    if constexpr (kN % 8 == 0) {
#pragma unroll
      for (int i = 0; i < kN; i += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(at + i);
        const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 v = __half22float2(pairs[j]);
          out[i + 2 * j] = v.x;
          out[i + 2 * j + 1] = v.y;
        }
      }
    } else if constexpr (kN % 4 == 0) {
      const uint2 raw = *reinterpret_cast<const uint2*>(at);
      const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 v = __half22float2(pairs[j]);
        out[2 * j] = v.x;
        out[2 * j + 1] = v.y;
      }
    } else {
      const float2 v = __half22float2(*reinterpret_cast<const __half2*>(at));
      out[0] = v.x;
      out[1] = v.y;
    }
  }
};
// INT8 values, without their scale.
template <>
struct Vec<int8_t> {
  template <int kN>
  __device__ static void Load(const int8_t* at, float (&out)[kN]) {
    if constexpr (kN == 8) {
      const uint2 raw = *reinterpret_cast<const uint2*>(at);
      const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
      for (int w = 0; w < 2; ++w) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          out[4 * w + b] = static_cast<float>(
              static_cast<int8_t>((words[w] >> (8 * b)) & 0xFFu));
        }
      }
    } else if constexpr (kN == 4) {
      const uint32_t word = *reinterpret_cast<const uint32_t*>(at);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        out[b] = static_cast<float>(
            static_cast<int8_t>((word >> (8 * b)) & 0xFFu));
      }
    } else {
      const uint16_t pair = *reinterpret_cast<const uint16_t*>(at);
      out[0] = static_cast<float>(static_cast<int8_t>(pair & 0xFFu));
      out[1] = static_cast<float>(static_cast<int8_t>((pair >> 8) & 0xFFu));
    }
  }

  template <int kN>
  __device__ static void LoadScalar(const int8_t* at, float (&out)[kN]) {
#pragma unroll
    for (int i = 0; i < kN; ++i) out[i] = static_cast<float>(at[i]);
  }
};

// One element of a cache as FP32 (an INT8 one without its scale).
template <typename Cache>
__device__ __forceinline__ float CacheToFloat(Cache value) {
  if constexpr (std::is_same_v<Cache, int8_t>) {
    return static_cast<float>(value);
  } else {
    return ToFloat(value);
  }
}

// Clang may retain loops despite the kernel's best-effort unroll hints, and
// reports the failed transformation at the kernel's declaration.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
// Attention of up to kHeads query heads of one KV head over chunk `split` of
// the block lists of up to four rows. Lane l holds dims [l * kPerLane,
// (l + 1) * kPerLane) of every head's query, accumulator, keys and values.
template <int kDim, int kHeads, typename Cache>
__global__ void __launch_bounds__(kThreads) QsaAttendKernel(
    LiteRtNvidiaQsaAttentionParams p, int32_t head_chunks,
    int32_t rows_per_cta, int32_t splits, const void* __restrict__ q,
    const Cache* __restrict__ k, const Cache* __restrict__ v,
    const int32_t* __restrict__ lists, const int32_t* __restrict__ counts,
    int32_t capacity, Visibility visibility, void* __restrict__ out,
    float* __restrict__ partial) {
  constexpr int kPerLane = kDim / 32;
  extern __shared__ float shared[];  // queries, then the warps' merge
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int32_t group = p.q_heads / p.kv_heads;
  const int32_t kv_head = blockIdx.x / head_chunks;
  const int32_t head0 = kv_head * group + (blockIdx.x % head_chunks) * kHeads;
  const int32_t heads =
      min(kHeads, kv_head * group + group - head0);  // of this CTA
  const int32_t split = blockIdx.z;
  const int warps_per_row = kWarps / rows_per_cta;
  const int slot_in_cta = warp / warps_per_row;
  const int sub = warp % warps_per_row;
  const int32_t row =
      static_cast<int32_t>(blockIdx.y) * rows_per_cta + slot_in_cta;
  const bool active = row < p.rows;

  // Stage the queries of this CTA's rows as FP32, eight at a time.
  float* staged = shared;  // [rows_per_cta][kHeads][kDim]
#pragma unroll 2
  for (int32_t i = threadIdx.x * 8; i < rows_per_cta * kHeads * kDim;
       i += blockDim.x * 8) {
    const int32_t r = static_cast<int32_t>(blockIdx.y) * rows_per_cta +
                      i / (kHeads * kDim);
    const int32_t h = (i / kDim) % kHeads;
    const int32_t d = i % kDim;
    float eight[8] = {};
    if (r < p.rows && h < heads) {
      LoadEightAsFloat(q, p.q_type,
                       (int64_t{head0 + h} * p.rows + r) * kDim + d, eight);
      RoundQueryEight(p.q_round_type, eight);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) staged[i + j] = eight[j];
  }
  __syncthreads();
  const float* my_q = staged + slot_in_cta * kHeads * kDim + lane * kPerLane;

  float acc[kHeads][kPerLane];
  float m[kHeads];
  float l[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    m[h] = -INFINITY;
    l[h] = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) acc[h][i] = 0.0f;
  }

  int64_t slot_offset = 0;
  if (active && p.mask_type == kLiteRtNvidiaQsaMaskRows &&
      visibility.model.slot != nullptr) {
    slot_offset = int64_t{visibility.model.slot[row]} *
                  visibility.model.slot_stride;
  }
  const int64_t head_size = int64_t{p.cache_len} * kDim;
  const Cache* kh = k + slot_offset + kv_head * head_size;
  const Cache* vh = v + slot_offset + kv_head * head_size;
  const int32_t count = active ? counts[row] : 0;
  const int32_t per = (count + splits - 1) / splits;
  const int32_t lo = min(count, split * per);
  const int32_t hi = min(count, lo + per);
  const int32_t* list = lists + int64_t{row} * capacity;

  for (int32_t i = lo + sub; i < hi; i += warps_per_row) {
    const int32_t block = list[i];
    const uint32_t seen = visibility.Block(row, block);
    if (seen == 0) continue;
    const int32_t token0 = 4 * block;
    // Every load at once; a short last block reads its last key again for
    // the keys past the cache, which the row does not see.
    int32_t tokens[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) tokens[t] = min(token0 + t, p.cache_len - 1);
    float key[4][kPerLane];
    float value[4][kPerLane];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if constexpr (std::is_same_v<Cache, int8_t>) {
        if (visibility.fast_rows) {
          Vec<int8_t>::Load(kh + int64_t{tokens[t]} * kDim + lane * kPerLane,
                            key[t]);
        } else {
          Vec<int8_t>::LoadScalar(
              kh + int64_t{tokens[t]} * kDim + lane * kPerLane, key[t]);
        }
      } else {
        Vec<Cache>::Load(kh + int64_t{tokens[t]} * kDim + lane * kPerLane,
                         key[t]);
      }
    }
    if (p.value_columns) {
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const Cache* column = vh + int64_t{lane * kPerLane + j} * p.cache_len;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          value[t][j] = CacheToFloat(column[tokens[t]]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if constexpr (std::is_same_v<Cache, int8_t>) {
          if (visibility.fast_rows) {
            Vec<int8_t>::Load(
                vh + int64_t{tokens[t]} * kDim + lane * kPerLane, value[t]);
          } else {
            Vec<int8_t>::LoadScalar(
                vh + int64_t{tokens[t]} * kDim + lane * kPerLane, value[t]);
          }
        } else {
          Vec<Cache>::Load(vh + int64_t{tokens[t]} * kDim + lane * kPerLane,
                           value[t]);
        }
      }
    }
    if constexpr (std::is_same_v<Cache, int8_t>) {
      // The reals of INT8 caches: each product is rounded to FP32 here, so
      // what follows computes as over FP32 caches that hold the products.
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          key[t][j] *= p.k_scale;
          value[t][j] *= p.v_scale;
        }
      }
    }
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      if (h >= heads) break;
      float qh[kPerLane];
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) qh[j] = my_q[h * kDim + j];
      float score[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) dot = fmaf(qh[j], key[t][j], dot);
        score[t] = (seen >> t) & 1u ? WarpSum(dot) * p.scale : -INFINITY;
      }
      const float block_max =
          fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
      const float m_new = fmaxf(m[h], block_max);
      const float alpha = expf(m[h] - m_new);
      l[h] *= alpha;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) acc[h][j] *= alpha;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (((seen >> t) & 1u) == 0) continue;
        const float weight = expf(score[t] - m_new);
        l[h] += weight;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          acc[h][j] = fmaf(weight, value[t][j], acc[h][j]);
        }
      }
      m[h] = m_new;
    }
  }

  // Merge the warps of a row in warp order, through shared memory.
  float* merge = shared;  // [kWarps][kHeads][kDim + 2]
  constexpr int kStride = kDim + 2;
  if (warps_per_row > 1) {
    __syncthreads();  // the staged queries are no longer read
    float* mine = merge + warp * kHeads * kStride;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        mine[h * kStride + lane * kPerLane + j] = acc[h][j];
      }
      if (lane == 0) {
        mine[h * kStride + kDim] = m[h];
        mine[h * kStride + kDim + 1] = l[h];
      }
    }
    __syncthreads();
    if (sub != 0) return;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      float total_m = -INFINITY;
      for (int s = 0; s < warps_per_row; ++s) {
        total_m = fmaxf(total_m, merge[((warp + s) * kHeads + h) * kStride +
                                       kDim]);
      }
      float total_l = 0.0f;
      float merged[kPerLane];
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) merged[j] = 0.0f;
      for (int s = 0; s < warps_per_row; ++s) {
        const float* other = merge + ((warp + s) * kHeads + h) * kStride;
        const float ms = other[kDim];
        if (ms == -INFINITY) continue;
        const float weight = expf(ms - total_m);
        total_l += weight * other[kDim + 1];
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
          merged[j] = fmaf(weight, other[lane * kPerLane + j], merged[j]);
        }
      }
      m[h] = total_m;
      l[h] = total_l;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) acc[h][j] = merged[j];
    }
  }
  if (!active) return;

  for (int h = 0; h < heads && h < kHeads; ++h) {
    const int32_t q_head = head0 + h;
    if (splits == 1) {
      const int32_t out_type = EffectiveOutType(p);
      const float inv = l[h] > 0.0f ? 1.0f / l[h] : 0.0f;
      const int64_t base = (int64_t{row} * p.q_heads + q_head) * kDim +
                           lane * kPerLane;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const float value = acc[h][j] * inv;
        if (out_type == kLiteRtNvidiaQsaFloat16) {
          StoreFromFloat(value, static_cast<__half*>(out) + base + j);
        } else if (out_type == kLiteRtNvidiaQsaBFloat16) {
          StoreFromFloat(value, static_cast<__nv_bfloat16*>(out) + base + j);
        } else {
          StoreFromFloat(value, static_cast<float*>(out) + base + j);
        }
      }
    } else {
      float* part =
          partial +
          ((int64_t{row} * p.q_heads + q_head) * splits + split) * (kDim + 4);
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) part[lane * kPerLane + j] = acc[h][j];
      if (lane == 0) {
        part[kDim] = m[h];
        part[kDim + 1] = l[h];
      }
    }
  }
}
#pragma clang diagnostic pop

// Eight FP16 values of a 16-byte load as FP32.
__device__ __forceinline__ void HalvesToFloats(const uint4& raw,
                                               float (&out)[8]) {
  const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 pair = __half22float2(pairs[j]);
    out[2 * j] = pair.x;
    out[2 * j + 1] = pair.y;
  }
}

// Eight signed INT8 values of an 8-byte load as FP32 (without scale).
__device__ __forceinline__ void Int8sToFloats(const uint2& raw,
                                              float (&out)[8]) {
  const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
  for (int w = 0; w < 2; ++w) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      out[4 * w + b] = static_cast<float>(
          static_cast<int8_t>((words[w] >> (8 * b)) & 0xFFu));
    }
  }
}

// The one-row path (decode) over row-major FP16 or INT8 caches: a CTA
// of kRowThreads takes up to kRowHeads query heads of one KV head and chunk
// `split` of the row's selection, kPassSlots blocks at a time, in FP32.
constexpr int kRowThreads = 256;
constexpr int kRowHeads = 8;
constexpr int kPassSlots = 4;
constexpr int kPassTokens = 4 * kPassSlots;
// A key's parts: the threads that take its products, a part of its dims
// each (and as many heads as a CTA takes: lane h of a key ends with head
// h's weight).
constexpr int kKeyParts = 8;
// Selected blocks per CTA that the splits aim for (two slots of its last
// pass stay free for the partly seen blocks of a causal or sliding-window
// mask), and the most a CTA takes (up to 32 entries so uint32_t repeat bitmask
// remains exact when INT8 row decode caps splits to legacy workspace).
constexpr int kRowEntries = 4 * kPassSlots - 2;
constexpr int kMaxRowEntries = 32;
// The longest selection the path takes (a CTA holds a copy).
constexpr int kRowTopk = 1024;

template <int kDim, typename Cache>
__global__ void __launch_bounds__(
    kRowThreads, (kDim == 256 && !std::is_same_v<Cache, int8_t>) ? 2 : 3)
    QsaAttendRowKernel(
    LiteRtNvidiaQsaAttentionParams p, int32_t head_chunks, int32_t splits,
    const void* __restrict__ q, const Cache* __restrict__ k,
    const Cache* __restrict__ v, const int32_t* __restrict__ topk,
    Visibility visibility, void* __restrict__ out,
    float* __restrict__ partial) {
  constexpr bool kInt8Cache = std::is_same_v<Cache, int8_t>;
  constexpr int kPart = kDim / kKeyParts;
  // A key's threads read the queries of their parts at once: the parts lie
  // four banks apart.
  constexpr int kPartStride = kPart + 4;
  constexpr int kPartLoads = kPart / 8;
  constexpr int kKeyThreads = kPassTokens * kKeyParts;
  constexpr int kKeyWarps = kKeyThreads / 32;
  static_assert(kKeyParts == kRowHeads && kKeyThreads <= kRowThreads &&
                    kKeyThreads % 32 == 0,
                "a lane per head and part of a key");
  __shared__ __align__(16) Cache k_s[2][kPassTokens * kDim];
  __shared__ __align__(16) Cache v_s[2][kPassTokens * kDim];
  __shared__ __align__(16) float q_s[kRowHeads * kKeyParts * kPartStride];
  __shared__ int32_t topk_s[kRowTopk];
  __shared__ float w_s[kRowHeads * kPassTokens];
  __shared__ float warp_max_s[kKeyWarps * kRowHeads];
  __shared__ float pass_max_s[kRowHeads];
  __shared__ float run_max_s[kRowHeads];
  __shared__ int32_t entry_block_s[kMaxRowEntries];
  __shared__ int32_t slot_block_s[2][kPassSlots];
  __shared__ uint32_t slot_seen_s[2][kPassSlots];
  __shared__ uint32_t repeated_s;
  __shared__ int32_t warp_sums[32];
  __shared__ int32_t row_extra_block_s[2];
  __shared__ uint32_t row_extra_seen_s[2];
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int32_t group = p.q_heads / p.kv_heads;
  const int32_t kv_head = blockIdx.x / head_chunks;
  const int32_t head0 =
      kv_head * group + (blockIdx.x % head_chunks) * kRowHeads;
  const int32_t heads = min(kRowHeads, kv_head * group + group - head0);
  const int32_t split = blockIdx.z;
  const int32_t blocks = p.cache_len / 4;
  const int32_t all_blocks = (p.cache_len + 3) / 4;

  for (int32_t i = tid; i < p.block_topk; i += kRowThreads) {
    CopyAsync4(&topk_s[i], topk + i);
  }
  CommitAsync();
#pragma unroll 2
  for (int32_t i = tid * 8; i < kRowHeads * kDim; i += kRowThreads * 8) {
    const int32_t h = i / kDim;
    const int32_t d = i % kDim;
    float eight[8] = {};
    if (h < heads) {
      LoadEightAsFloat(q, p.q_type, int64_t{head0 + h} * kDim + d, eight);
      RoundQueryEight(p.q_round_type, eight);
    }
    float* at = q_s + (h * kKeyParts + d / kPart) * kPartStride + d % kPart;
    *reinterpret_cast<float4*>(at) =
        make_float4(eight[0], eight[1], eight[2], eight[3]);
    *reinterpret_cast<float4*>(at + 4) =
        make_float4(eight[4], eight[5], eight[6], eight[7]);
  }
  if (tid < kRowHeads) run_max_s[tid] = -INFINITY;
  if (tid == 0) repeated_s = 0;

  // This CTA's chunk of the mask row (whole fours of blocks): its partly
  // seen blocks.
  const int32_t slice = ((all_blocks + splits - 1) / splits + 3) / 4 * 4;
  const int32_t scan_lo = min(all_blocks, split * slice);
  const int32_t scan_hi = min(all_blocks, scan_lo + slice);
  const auto partly_seen = [](uint32_t four, int i) {
    const uint32_t seen = (four >> (4 * i)) & 0xFu;
    return seen != 0 && seen != 0xFu;
  };
  int32_t row0_lo = 0;
  int32_t row0_hi = 0;
  const bool interval_row0 = visibility.RowInterval(0, &row0_lo, &row0_hi);
  const bool fast_mask_rows =
      interval_row0 ||
      (visibility.fast_rows && p.mask_type == kLiteRtNvidiaQsaMaskRows);
  uint32_t first_four = 0;  // of the thread's first four blocks
  int32_t found = 0;
  if (fast_mask_rows) {
    if (tid == 0) {
      int32_t cands[2] = {-1, -1};
      if (interval_row0) {
        if (row0_lo < row0_hi) {
          cands[0] = row0_lo / 4;
          const int32_t b1 = (row0_hi - 1) / 4;
          if (b1 != cands[0]) {
            cands[1] = b1;
            if (cands[0] >= scan_lo && cands[0] < scan_hi && b1 >= scan_lo &&
                b1 < scan_hi) {
              const int32_t t0 = ((cands[0] - scan_lo) / 4) % kRowThreads;
              const int32_t t1 = ((b1 - scan_lo) / 4) % kRowThreads;
              if (t1 < t0) {
                const int32_t tmp = cands[0];
                cands[0] = cands[1];
                cands[1] = tmp;
              }
            }
          }
        }
      } else {
        const int32_t ctx =
            min(max(visibility.model.context_len[0], 0), p.cache_len);
        cands[0] = ctx / 4;
        const int32_t w_idx = visibility.model.write_index[0];
        if (visibility.SingleRowWriteVisible() && w_idx >= 0 &&
            w_idx < p.cache_len && w_idx / 4 != cands[0]) {
          cands[1] = w_idx / 4;
          if (cands[1] < cands[0]) {
            const int32_t tmp = cands[0];
            cands[0] = cands[1];
            cands[1] = tmp;
          }
        }
      }
      for (int i = 0; i < 2; ++i) {
        const int32_t cand = cands[i];
        if (cand >= scan_lo && cand < scan_hi) {
          const uint32_t seen = visibility.Block(0, cand);
          if (seen != 0 && seen != 0xFu) {
            row_extra_block_s[found] = cand;
            row_extra_seen_s[found] = seen;
            ++found;
          }
        }
      }
    }
  } else {
    for (int32_t b = scan_lo + 4 * tid; b < scan_hi; b += 4 * kRowThreads) {
      const uint32_t four = visibility.FourBlocks(0, b, scan_hi);
      if (b == scan_lo + 4 * tid) first_four = four;
#pragma unroll
      for (int i = 0; i < 4; ++i) found += partly_seen(four, i) ? 1 : 0;
    }
  }
  WaitAsync();
  __syncthreads();  // the selection and the queries

  // This CTA's entries of the selection: those in range that the row sees
  // whole (one it sees partly is taken as a partly seen block, by the CTA
  // whose chunk of the mask row holds it).
  const int32_t per = (p.block_topk + splits - 1) / splits;
  const int32_t lo = min(p.block_topk, split * per);
  const int32_t entries = min(p.block_topk, lo + per) - lo;
  if (tid < entries) {
    int32_t block = topk_s[lo + tid];
    if (block < 0 || block >= blocks || visibility.Block(0, block) != 0xFu) {
      block = -1;
    }
    entry_block_s[tid] = block;
  }
  // Whether the selection is in ascending order with its unused entries
  // last.
  constexpr int32_t kUnordered = 1 << 20;  // above any count of blocks
  for (int32_t i = tid; i + 1 < p.block_topk; i += kRowThreads) {
    const int32_t first = topk_s[i];
    const int32_t second = topk_s[i + 1];
    if (second >= 0 && second < blocks &&
        (first < 0 || first >= blocks || first >= second)) {
      found |= kUnordered;
    }
  }
  int32_t total = 0;
  const int32_t found_before =
      BlockExclusiveScan(found, warp_sums, &total) & (kUnordered - 1);
  const int32_t extras = total & (kUnordered - 1);
  if (total >= kUnordered) {
    // An entry before one of this CTA's with its block: the entry repeats
    // it.
    uint32_t repeated = 0;
    for (int32_t j = tid; j < p.block_topk; j += kRowThreads) {
      const int32_t block = topk_s[j];
      if (block < 0 || block >= blocks) continue;
      for (int32_t i = 0; i < entries; ++i) {
        if (j < lo + i && entry_block_s[i] == block) repeated |= 1u << i;
      }
    }
    if (repeated != 0) atomicOr(&repeated_s, repeated);
    __syncthreads();
    if (tid < entries && ((repeated_s >> tid) & 1u) != 0) {
      entry_block_s[tid] = -1;
    }
    __syncthreads();
  }

  const int32_t work = entries + extras;
  int64_t slot_offset = 0;
  if (p.mask_type == kLiteRtNvidiaQsaMaskRows &&
      visibility.model.slot != nullptr) {
    slot_offset =
        int64_t{visibility.model.slot[0]} * visibility.model.slot_stride;
  }
  const int64_t head_size = int64_t{p.cache_len} * kDim;
  const Cache* kh = k + slot_offset + kv_head * head_size;
  const Cache* vh = v + slot_offset + kv_head * head_size;
  // A key thread: part `part` of key `token` of the pass.
  const int token = tid / kKeyParts;
  const int part = tid % kKeyParts;

  // The slots of pass `pass` into buffer `buffer`: selected entries, then
  // the partly seen blocks in the order of the threads that found them.
  const auto prepare = [&](int32_t pass, int buffer) {
    const int32_t base = pass * kPassSlots;
    if (tid < kPassSlots) {
      const int32_t w = base + tid;
      if (w < entries) {
        slot_block_s[buffer][tid] = entry_block_s[w];
        slot_seen_s[buffer][tid] = entry_block_s[w] >= 0 ? 0xFu : 0u;
      } else if (w >= work) {
        slot_block_s[buffer][tid] = -1;
        slot_seen_s[buffer][tid] = 0u;
      }
    }
    if (base + kPassSlots > entries && extras > 0) {
      if (fast_mask_rows) {
        if (tid < extras) {
          const int32_t index = entries - base + tid;
          if (index >= 0 && index < kPassSlots) {
            slot_block_s[buffer][index] = row_extra_block_s[tid];
            slot_seen_s[buffer][index] = row_extra_seen_s[tid];
          }
        }
      } else {
        int32_t index = entries + found_before - base;  // the next one's slot
        for (int32_t b = scan_lo + 4 * tid; b < scan_hi && index < kPassSlots;
             b += 4 * kRowThreads) {
          const uint32_t four = b == scan_lo + 4 * tid
                                    ? first_four
                                    : visibility.FourBlocks(0, b, scan_hi);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (!partly_seen(four, i)) continue;
            if (index >= 0 && index < kPassSlots) {
              slot_block_s[buffer][index] = b + i;
              slot_seen_s[buffer][index] = (four >> (4 * i)) & 0xFu;
            }
            ++index;
          }
        }
      }
    }
  };
  // Starts the copies of a pass's keys and values (after a barrier past
  // prepare): a key thread its part of its key and of the key's value.
  const auto fetch = [&](int buffer) {
    if (tid < kKeyThreads) {
      const int32_t block = slot_block_s[buffer][token / 4];
      if (block >= 0) {
        const int32_t at = min(4 * block + token % 4, p.cache_len - 1);
        const int64_t from = int64_t{at} * kDim + part * kPart;
        const int to = token * kDim + part * kPart;
        if constexpr (kInt8Cache) {
          if constexpr (kPart >= 16) {
            constexpr int kInt8Loads = kPart / 16;
#pragma unroll
            for (int i = 0; i < kInt8Loads; ++i) {
              CopyAsync16(&k_s[buffer][to + 16 * i], kh + from + 16 * i);
              CopyAsync16(&v_s[buffer][to + 16 * i], vh + from + 16 * i);
            }
          } else {
            static_assert(kPart == 8, "expected 8-byte INT8 part");
            CopyAsync8(&k_s[buffer][to], kh + from);
            CopyAsync8(&v_s[buffer][to], vh + from);
          }
        } else {
#pragma unroll
          for (int i = 0; i < kPartLoads; ++i) {
            CopyAsync16(&k_s[buffer][to + 8 * i], kh + from + 8 * i);
            CopyAsync16(&v_s[buffer][to + 8 * i], vh + from + 8 * i);
          }
        }
      }
    }
    CommitAsync();
  };

  // A head's warp: its sums so far, relative to the largest score so far.
  float run[8] = {};
  float run_m = -INFINITY;
  float run_l = 0.0f;

  const int32_t passes = (work + kPassSlots - 1) / kPassSlots;
  if (passes > 0) {
    prepare(0, 0);
    __syncthreads();
    fetch(0);
  }
  for (int32_t pass = 0; pass < passes; ++pass) {
    const int buffer = pass & 1;
    if (pass + 1 < passes) prepare(pass + 1, buffer ^ 1);
    WaitAsync();
    __syncthreads();  // this pass's keys and values, the next one's slots
    if (pass + 1 < passes) fetch(buffer ^ 1);

    // The key's products with every head: this thread's part, then the
    // parts in order. Lane h of a key keeps head h's score.
    float score = -INFINITY;
    bool visible = false;
    if (tid < kKeyThreads) {
      float sum[kRowHeads][2];
#pragma unroll
      for (int h = 0; h < kRowHeads; ++h) sum[h][0] = sum[h][1] = 0.0f;
      const float* q_part = q_s + part * kPartStride;
      const Cache* key = &k_s[buffer][token * kDim + part * kPart];
#pragma unroll
      for (int i = 0; i < kPartLoads; ++i) {
        float key_f[8];
        if constexpr (kInt8Cache) {
          Int8sToFloats(
              *reinterpret_cast<const uint2*>(key + 8 * i), key_f);
        } else {
          HalvesToFloats(*reinterpret_cast<const uint4*>(key + 8 * i), key_f);
        }
#pragma unroll
        for (int h = 0; h < kRowHeads; ++h) {
          if (h >= heads) break;
          const float* q_at = q_part + h * kKeyParts * kPartStride + 8 * i;
          const float4 qa = *reinterpret_cast<const float4*>(q_at);
          const float4 qb = *reinterpret_cast<const float4*>(q_at + 4);
          sum[h][0] = fmaf(key_f[0], qa.x, sum[h][0]);
          sum[h][1] = fmaf(key_f[1], qa.y, sum[h][1]);
          sum[h][0] = fmaf(key_f[2], qa.z, sum[h][0]);
          sum[h][1] = fmaf(key_f[3], qa.w, sum[h][1]);
          sum[h][0] = fmaf(key_f[4], qb.x, sum[h][0]);
          sum[h][1] = fmaf(key_f[5], qb.y, sum[h][1]);
          sum[h][0] = fmaf(key_f[6], qb.z, sum[h][0]);
          sum[h][1] = fmaf(key_f[7], qb.w, sum[h][1]);
        }
      }
      // The parts of a key in order, the heads side by side (a shuffle's
      // result is waited for).
      float whole[kRowHeads];
#pragma unroll
      for (int h = 0; h < kRowHeads; ++h) whole[h] = sum[h][0] + sum[h][1];
#pragma unroll
      for (int offset = 1; offset < kKeyParts; offset <<= 1) {
#pragma unroll
        for (int h = 0; h < kRowHeads; ++h) {
          const float other = __shfl_xor_sync(0xffffffffu, whole[h], offset);
          whole[h] = (part & offset) == 0 ? whole[h] + other : other + whole[h];
        }
      }
      visible = ((slot_seen_s[buffer][token / 4] >> (token % 4)) & 1u) != 0;
      const float scale_k = kInt8Cache ? p.scale * p.k_scale : p.scale;
      float largest[kRowHeads];
#pragma unroll
      for (int h = 0; h < kRowHeads; ++h) {
        whole[h] = visible ? whole[h] * scale_k : -INFINITY;
        largest[h] = whole[h];
        if (part == h) score = whole[h];
      }
#pragma unroll
      for (int offset = kKeyParts; offset < 32; offset <<= 1) {
#pragma unroll
        for (int h = 0; h < kRowHeads; ++h) {
          largest[h] = fmaxf(
              largest[h], __shfl_xor_sync(0xffffffffu, largest[h], offset));
        }
      }
      if (lane < kRowHeads) {
        float mine = largest[0];
#pragma unroll
        for (int h = 1; h < kRowHeads; ++h) {
          if (lane == h) mine = largest[h];
        }
        warp_max_s[warp * kRowHeads + lane] = mine;
      }
    }
    __syncthreads();
    if (tid < kKeyThreads) {
      // Head `part`: the pass's largest score, the weight of this key
      // against the largest so far (-1 marks a key the row does not see).
      float pass_max = -INFINITY;
#pragma unroll
      for (int w = 0; w < kKeyWarps; ++w) {
        pass_max = fmaxf(pass_max, warp_max_s[w * kRowHeads + part]);
      }
      if (tid < kRowHeads) pass_max_s[part] = pass_max;
      const float largest = fmaxf(pass_max, run_max_s[part]);
      w_s[part * kPassTokens + token] =
          visible ? expf(score - largest) : -1.0f;
    }
    __syncthreads();  // the weights

    if (warp < heads) {
      const float pass_m = pass_max_s[warp];
      if (pass_m > run_m) {
        // The sums so far against the new largest score.
        if (run_m != -INFINITY) {
          const float keep = expf(run_m - pass_m);
#pragma unroll
          for (int j = 0; j < 8; ++j) run[j] *= keep;
          run_l *= keep;
        }
        run_m = pass_m;
      }
      float weight_sum = 0.0f;
      if (lane < kPassTokens) {
        weight_sum = fmaxf(w_s[warp * kPassTokens + lane], 0.0f);
      }
      run_l += WarpSum(weight_sum);
      if (lane < kDim / 8) {
#pragma unroll 4
        for (int t = 0; t < kPassTokens; ++t) {
          const float weight = w_s[warp * kPassTokens + t];
          if (weight < 0.0f) continue;
          float value[8];
          if constexpr (kInt8Cache) {
            Int8sToFloats(*reinterpret_cast<const uint2*>(
                              &v_s[buffer][t * kDim + 8 * lane]),
                          value);
          } else {
            HalvesToFloats(*reinterpret_cast<const uint4*>(
                               &v_s[buffer][t * kDim + 8 * lane]),
                           value);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) run[j] = fmaf(weight, value[j], run[j]);
        }
      }
      if (lane == 0) run_max_s[warp] = run_m;
    }
    __syncthreads();  // the buffer and the pass's state are free
  }

  if (warp >= heads || lane >= kDim / 8) return;
  const int32_t q_head = head0 + warp;
  if (splits == 1) {
    const int32_t out_type = EffectiveOutType(p);
    const float inv = run_l > 0.0f ? 1.0f / run_l : 0.0f;
    const int64_t base = int64_t{q_head} * kDim + 8 * lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float value = run[j] * inv;
      if constexpr (kInt8Cache) value *= p.v_scale;
      if (out_type == kLiteRtNvidiaQsaFloat16) {
        StoreFromFloat(value, static_cast<__half*>(out) + base + j);
      } else if (out_type == kLiteRtNvidiaQsaBFloat16) {
        StoreFromFloat(value, static_cast<__nv_bfloat16*>(out) + base + j);
      } else {
        StoreFromFloat(value, static_cast<float*>(out) + base + j);
      }
    }
  } else {
    // 16 bytes a store (a chunk's record is a multiple of 16 bytes).
    float* part_out =
        partial + (int64_t{q_head} * splits + split) * (kDim + 4);
    *reinterpret_cast<float4*>(part_out + 8 * lane) =
        make_float4(run[0], run[1], run[2], run[3]);
    *reinterpret_cast<float4*>(part_out + 8 * lane + 4) =
        make_float4(run[4], run[5], run[6], run[7]);
    if (lane == 0) {
      part_out[kDim] = run_m;
      part_out[kDim + 1] = run_l;
    }
  }
}

// The tensor-core path for steps of several rows (verify, prefill chunks)
// over FP16 caches holding values as rows: a CTA takes the query vectors
// (rows x heads, at most kMaxTileVectors) of a tile of rows on one KV head,
// a warp per 16 of them, and walks chunk `split` of the union of the rows'
// blocks kChunkTokens keys at a time, in one pass: each key and value is
// read once for all of them. Products on tensor cores (FP16 in, FP32
// accumulation): the scores of a chunk give each vector its weights against
// a reference score (FP16, for the products with the values), and the
// vector's sums so far are rescaled when the reference moves up with the
// largest score: an online softmax. A key counts for a row when the row
// lists its block (its bitmaps) and sees it.
//
// What is read comes from memory at memory's rate, and a warp waits for
// each global load that misses its cache. So a chunk's keys and values are
// copied into shared memory without a wait, the next chunk's during this
// chunk's products (two buffers), and kTileHelpers more warps only prepare:
// they start the copies (which cost a warp that computes a seventh of its
// time: alone on its tensor unit it issues an instruction every few cycles),
// and the first of them reads the chunks' blocks off the tile's list with
// the rows that see each whole or partly, two chunks ahead, and the mask
// only for a block a row sees partly. The warps that compute wait for
// nothing but the copies: four at most, one per tensor unit of a
// multiprocessor (two warps on a unit take turns). Between a chunk's scores
// and its products with the values the tensor unit waits for the weights:
// they stay in registers, in the layout the scores come in and the products
// take them (mma.sync's m16n8k16: lane l holds rows l / 4 and l / 4 + 8,
// columns 2 (l % 4) and the next, of each half of the columns). The sums
// leave through shared memory, a vector's record at a time: stores of a warp
// that lie side by side cost half of scattered ones.
constexpr int kChunkTokens = 16;
constexpr int kMaxTileVectors = 64;
constexpr int kMaxTileRows = 16;
// Warps that prepare besides the ones that compute (2 for FP16 caches, 4 for
// INT8 caches to distribute byte conversion across all four sub-cores).
constexpr int kTileHelpersFp16 = 2;
constexpr int kTileHelpersInt8 = 4;
// CTAs a launch aims for: one per multiprocessor of a desktop GPU (a CTA's
// buffers and queries leave no room for a second one, and a second wave of
// a few CTAs costs more than the splits save). A constant, as kTargetCtas.
constexpr int kTileTargetCtas = 84;

// d += a . b for a 16 x 16 and b 16 x 8 in MmaType (FP16 or BF16), d 16 x 8 in
// FP32.
template <typename MmaType>
__device__ __forceinline__ void Mma(float (&d)[4], const uint32_t (&a)[4],
                                    uint32_t b0, uint32_t b1) {
  if constexpr (std::is_same_v<MmaType, __nv_bfloat16>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}

// ldmatrix.x4: lanes 8j to 8j + 7 pass the addresses of the eight rows (of
// eight 16-bit elements) of matrix j, and lane l receives of each matrix
// row l / 4, columns 2 (l % 4) and the next; transposed, rows 2 (l % 4) and
// the next of column l / 4.
__device__ __forceinline__ void LoadMatrices(uint32_t (&r)[4],
                                             const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(address));
}

__device__ __forceinline__ void LoadMatricesTransposed(
    uint32_t (&r)[4], const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(address));
}

// 2^x, as exact as FP16 holds; 0 for -infinity.
__device__ __forceinline__ float Exp2(float x) {
  float result;
  asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(result) : "f"(x));
  return result;
}

// Unpacks 16 signed INT8 values (exact integers in [-128, 127]) into 16 FP16
// values stored to a 16-byte-aligned shared-memory row slice.
__device__ __forceinline__ void StoreInt8AsHalf16(__half* to, uint4 raw) {
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  __align__(16) __half halves[16];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t x = words[w];
    halves[4 * w + 0] = __int2half_rn(static_cast<int>(static_cast<int8_t>(x)));
    halves[4 * w + 1] =
        __int2half_rn(static_cast<int>(static_cast<int8_t>(x >> 8)));
    halves[4 * w + 2] =
        __int2half_rn(static_cast<int>(static_cast<int8_t>(x >> 16)));
    halves[4 * w + 3] =
        __int2half_rn(static_cast<int>(static_cast<int8_t>(x >> 24)));
  }
  const uint4* out = reinterpret_cast<const uint4*>(halves);
  *reinterpret_cast<uint4*>(to) = out[0];
  *reinterpret_cast<uint4*>(to + 8) = out[1];
}

// Unpacks 16 signed INT8 values (exact integers in [-128, 127]) into 16 FP16
// values stored to a 16-byte-aligned shared-memory row slice, using byte
// permutation into [1024, 1279] and exact half2 subtraction by 1152.
__device__ __forceinline__ void StoreInt8AsHalf16Fast(__half* to, uint4 raw) {
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  __align__(16) __half2 pairs[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
  constexpr uint32_t kSignFlip = 0x80808080u;
  constexpr uint32_t kExp1024 = 0x64006400u;  // half2(1024.0h, 1024.0h)
  const uint32_t bias_bits = 0x64806480u;     // half2(1152.0h, 1152.0h)
  const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t u = words[w] ^ kSignFlip;
    const uint32_t p0 = __byte_perm(u, kExp1024, 0x5150u);
    const uint32_t p1 = __byte_perm(u, kExp1024, 0x5352u);
    pairs[2 * w + 0] = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
    pairs[2 * w + 1] = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
  }
#else
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t x = words[w];
    pairs[2 * w + 0] = __floats2half2_rn(
        static_cast<float>(static_cast<int8_t>(x)),
        static_cast<float>(static_cast<int8_t>(x >> 8)));
    pairs[2 * w + 1] = __floats2half2_rn(
        static_cast<float>(static_cast<int8_t>(x >> 16)),
        static_cast<float>(static_cast<int8_t>(x >> 24)));
  }
#endif
  const uint4* out = reinterpret_cast<const uint4*>(pairs);
  *reinterpret_cast<uint4*>(to) = out[0];
  *reinterpret_cast<uint4*>(to + 8) = out[1];
}

// Unpacks 16 signed INT8 values (exact integers in [-128, 127]) into 16
// MmaType (__half or __nv_bfloat16) values stored to a 16-byte-aligned
// shared-memory row slice. Every integer in [-128, 127] converts exactly in
// both FP16 and BF16.
template <typename MmaType, bool kFastConvert>
__device__ __forceinline__ void StoreInt8AsMma16(MmaType* to, uint4 raw) {
  if constexpr (std::is_same_v<MmaType, __nv_bfloat16>) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    __align__(16) __nv_bfloat162 pairs[8];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t x = words[w];
      pairs[2 * w + 0] = __floats2bfloat162_rn(
          static_cast<float>(static_cast<int8_t>(x)),
          static_cast<float>(static_cast<int8_t>(x >> 8)));
      pairs[2 * w + 1] = __floats2bfloat162_rn(
          static_cast<float>(static_cast<int8_t>(x >> 16)),
          static_cast<float>(static_cast<int8_t>(x >> 24)));
    }
    const uint4* out = reinterpret_cast<const uint4*>(pairs);
    *reinterpret_cast<uint4*>(to) = out[0];
    *reinterpret_cast<uint4*>(to + 8) = out[1];
  } else if constexpr (kFastConvert) {
    StoreInt8AsHalf16Fast(to, raw);
  } else {
    StoreInt8AsHalf16(to, raw);
  }
}

// Whether the tile kernel of head dim kDim over caches of `Cache` takes a
// launch that starts its last tile first: heads of 256 over FP16 caches. The
// kernels of the smaller head dims and of INT8 caches do not: reading the
// tile from either axis of the grid costs them stack on some devices.
template <int kDim, typename Cache>
inline constexpr bool kLptTileOrder =
    kDim == 256 && !std::is_same_v<Cache, int8_t>;

// Clang may retain loops despite the kernel's best-effort unroll hints, and
// reports the failed transformation at the kernel's declaration.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
template <int kDim, typename Cache, typename MmaType, bool kHighPrecision,
          int kHelpers, bool kFastConvert, bool kAsyncInt8>
__global__ void __launch_bounds__((kMaxTileVectors / 16 + kHelpers) * 32)
    QsaAttendTileKernel(LiteRtNvidiaQsaAttentionParams p, int32_t tile_rows,
                        const int32_t* __restrict__ tile_map,
                        int32_t m_pad, int32_t splits,
                        const void* __restrict__ q,
                        const Cache* __restrict__ k,
                        const Cache* __restrict__ v,
                        const uint32_t* __restrict__ tile_members,
                        const int32_t* __restrict__ tile_lists,
                        const int32_t* __restrict__ tile_counts,
                        int32_t tile_capacity, Visibility visibility,
                        bool skip_unseen, void* __restrict__ out,
                        float* __restrict__ partial) {
  static_assert(sizeof(MmaType) == 2, "MmaType must be a 16-bit tensor type");
  constexpr bool kInt8 = std::is_same_v<Cache, int8_t>;
  static_assert(!kAsyncInt8 || kInt8, "kAsyncInt8 requires INT8 cache");
  // 16-bit elements per staged row: the eight rows of an ldmatrix fall in
  // different banks.
  constexpr int kLd = kDim + 8;
  constexpr int kChunkBlocks = kChunkTokens / 4;
  constexpr int kBuffer = 2 * kChunkTokens * kLd;  // a chunk's keys, values
  // In the single-pass mode, scores count in units of ln 2 (weights are
  // 2^(score - reference)) and FP16 holds weights up to 2^16, so a vector's
  // reference follows its largest score in steps. In the high-precision mode,
  // scores stay in natural-log units with exact chunk-max tracking (zero
  // headroom) and split (hi, lo) weights accumulated into FP32.
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  constexpr float kHeadroom = 11.0f;
  extern __shared__ __align__(32) unsigned char shared_bytes[];
  constexpr int kSlotRing = kAsyncInt8 ? 4 : 2;
  __shared__ int32_t slot_block_s[kSlotRing][kChunkBlocks];
  __shared__ uint32_t slot_members_s[kSlotRing][kChunkBlocks];
  // The keys of a chunk each row sees (a bit per key), and those some row
  // sees.
  __shared__ uint16_t allowed_s[2][kMaxTileRows];
  __shared__ uint32_t seen_s[2];
  MmaType* q_s = reinterpret_cast<MmaType*>(shared_bytes);
  MmaType* kv_s = q_s + m_pad * kLd;
  // Two raw INT8 staging buffers (K then V, 16 tokens * kDim bytes each) placed
  // past kv_s when kAsyncInt8 is enabled.
  constexpr int kRawHalf = kChunkTokens * kDim;
  constexpr int kRawBuffer = 2 * kRawHalf;
  unsigned char* raw_s =
      reinterpret_cast<unsigned char*>(kv_s + 2 * kBuffer);

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const bool computes = warp < m_pad / 16;
  // The warps past them copy, a piece of the chunk per thread and round;
  // the first of them reads the lists and the mask.
  const int copier = tid - (m_pad / 16) * 32;
  const bool prepares = warp == m_pad / 16;
  const int32_t group = p.q_heads / p.kv_heads;
  const int32_t kv_head = blockIdx.x;
  // Several splits have their tiles on y and the split on z. One split has
  // its tiles on y in ascending order, or on z from the last tile down
  // (lpt_block_order.h; kLptTileOrder).
  const int32_t tile =
      kLptTileOrder<kDim, Cache> && splits == 1
          ? litert::nvidia::LptBlock(blockIdx.y, blockIdx.z, gridDim.z)
          : blockIdx.y;
  const int32_t split =
      kLptTileOrder<kDim, Cache> && splits == 1 ? 0 : blockIdx.z;
  int32_t row0 = 0;
  int32_t rows = 0;
  if (!TileRows(tile_map, tile, tile_rows, p.rows, &row0, &rows)) return;
  // Vector m of the tile: its row m / group, head m % group of the KV head.
  const int32_t vectors = rows * group;

  // Stage queries in MmaType: matching 16-bit inputs (or BF16 destined for
  // in-place FP16 conversion) are copied without a wait.
  const bool copied =
      std::is_same_v<MmaType, __nv_bfloat16>
          ? (p.q_type == kLiteRtNvidiaQsaBFloat16)
          : (p.q_type != kLiteRtNvidiaQsaFloat32 &&
             (p.q_round_type != kLiteRtNvidiaQsaTypeBFloat16 ||
              p.q_type == kLiteRtNvidiaQsaBFloat16));
#pragma unroll 2
  for (int32_t i = tid * 8; i < m_pad * kDim; i += blockDim.x * 8) {
    const int32_t vector = i / kDim;
    const int32_t d = i % kDim;
    MmaType* to = q_s + vector * kLd + d;
    if (vector >= vectors) {
      *reinterpret_cast<uint4*>(to) = make_uint4(0, 0, 0, 0);
      continue;
    }
    const int64_t q_row = int64_t{kv_head * group + vector % group} * p.rows +
                          row0 + vector / group;
    if (copied) {
      CopyAsync16(to, static_cast<const uint16_t*>(q) + q_row * kDim + d);
    } else {
      float eight[8];
      LoadEightAsFloat(q, p.q_type, q_row * kDim + d, eight);
      RoundQueryEight(p.q_round_type, eight);
      __align__(16) MmaType staged[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if constexpr (std::is_same_v<MmaType, __nv_bfloat16>) {
          staged[j] = __float2bfloat16_rn(eight[j]);
        } else {
          staged[j] = __float2half(eight[j]);
        }
      }
      *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(staged);
    }
  }
  CommitAsync();

  // This CTA's chunk of the tile's list, a multiple of four blocks.
  const int32_t count = tile_counts[tile];
  const int32_t per = ((count + splits - 1) / splits + 3) / 4 * 4;
  const int32_t lo = min(count, split * per);
  const int32_t hi = min(count, lo + per);
  const int32_t chunks = (hi - lo + kChunkBlocks - 1) / kChunkBlocks;
  const int32_t* list = tile_lists + int64_t{tile} * tile_capacity;
  const uint32_t* members = tile_members + int64_t{tile} * tile_capacity;
  // A tile's rows share a slot (QsaRowTilesKernel).
  const int64_t head =
      int64_t{kv_head} * p.cache_len * kDim +
      (p.mask_type == kLiteRtNvidiaQsaMaskRows &&
               visibility.model.slot != nullptr
           ? int64_t{visibility.model.slot[row0]} *
                 visibility.model.slot_stride
           : 0);

  constexpr int kElemPerPiece = kInt8 ? 16 : 8;  // 16-byte global piece
  constexpr int kPieces = kDim / kElemPerPiece;
  constexpr int kChunkPieces = kChunkTokens * kPieces;
  constexpr int kHelperThreads = kHelpers * 32;
  static_assert((kInt8 ? (2 * kChunkPieces) : kChunkPieces) % kHelperThreads ==
                    0,
                "a piece a round");
  // The blocks of chunk `c` (none past the last one) into the slots of
  // `slot`, with the rows that see each.
  const auto prepare = [&](int32_t c, int slot) {
    if (prepares && lane < kChunkBlocks) {
      const int32_t entry = lo + c * kChunkBlocks + lane;
      slot_block_s[slot][lane] = entry < hi ? list[entry] : -1;
      slot_members_s[slot][lane] = entry < hi ? members[entry] : 0u;
    }
  };
  const auto compute_mask = [&](int kv_buf, int slot) {
    if (!prepares) return;
    // A lane per block and row, eight rows at a time: whole, or what the
    // mask says of a block the row sees partly.
    uint32_t seen_by_some = 0;
#pragma unroll
    for (int i = 0; i < kMaxTileRows / 8; ++i) {
      const int r = lane / kChunkBlocks + 8 * i;
      const int j = lane % kChunkBlocks;
      uint32_t seen = 0;
      if (r < rows) {
        const uint32_t rows_in = slot_members_s[slot][j];
        seen = ((rows_in >> r) & 1u) != 0 ? 0xFu : 0u;
        if (((rows_in >> (16 + r)) & 1u) != 0) {
          seen = visibility.Block(row0 + r, slot_block_s[slot][j]);
        }
      }
      uint32_t row_sees = seen << (4 * j);
      row_sees |= __shfl_xor_sync(0xffffffffu, row_sees, 1);
      row_sees |= __shfl_xor_sync(0xffffffffu, row_sees, 2);
      if (j == 0) allowed_s[kv_buf][r] = static_cast<uint16_t>(row_sees);
      seen_by_some |= row_sees;
      if (row_sees != 0u) seen_by_some |= (1u << (16 + r));
    }
#pragma unroll
    for (int offset = 16; offset >= kChunkBlocks; offset >>= 1) {
      seen_by_some |= __shfl_xor_sync(0xffffffffu, seen_by_some, offset);
    }
    if (lane == 0) seen_s[kv_buf] = seen_by_some;
  };
  // Asynchronous raw INT8 staging (`kAsyncInt8`): helper warps copy raw 16-byte
  // INT8 K/V pieces into `raw_s[raw_buf]` without waiting on global loads, and
  // unpack completed pieces from `raw_s[raw_buf]` into `kv_s[kv_buf]`.
  const auto stage_raw = [&](int raw_buf, int slot) {
    if constexpr (kAsyncInt8) {
      unsigned char* rk = raw_s + raw_buf * kRawBuffer;
      unsigned char* rv = rk + kRawHalf;
      if (copier >= 0) {
        if constexpr (kChunkPieces >= kHelperThreads) {
          constexpr int kPairRounds = kChunkPieces / kHelperThreads;
#pragma unroll
          for (int j = 0; j < kPairRounds; ++j) {
            const int i = copier + j * kHelperThreads;
            const int t = i / kPieces;
            const int32_t block = slot_block_s[slot][t / 4];
            const int32_t token = block * 4 + t % 4;
            if (block >= 0 && token < p.cache_len) {
              const int64_t at =
                  head + int64_t{token} * kDim + (i % kPieces) * 16;
              CopyAsync16(rk + i * 16, k + at);
              CopyAsync16(rv + i * 16, v + at);
            }
          }
        } else {
          static_assert(2 * kChunkPieces == kHelperThreads,
                        "half helpers per K and V");
          const bool is_v = copier >= kChunkPieces;
          const int i = is_v ? (copier - kChunkPieces) : copier;
          const int t = i / kPieces;
          const int32_t block = slot_block_s[slot][t / 4];
          const int32_t token = block * 4 + t % 4;
          if (block >= 0 && token < p.cache_len) {
            const int64_t at =
                head + int64_t{token} * kDim + (i % kPieces) * 16;
            CopyAsync16((is_v ? rv : rk) + i * 16, (is_v ? v : k) + at);
          }
        }
      }
      CommitAsync();
    }
  };
  const auto unpack_raw = [&](int raw_buf, int kv_buf, int slot) {
    if constexpr (kAsyncInt8) {
      const unsigned char* rk = raw_s + raw_buf * kRawBuffer;
      const unsigned char* rv = rk + kRawHalf;
      MmaType* k_to = kv_s + kv_buf * kBuffer;
      MmaType* v_to = k_to + kChunkTokens * kLd;
      if (copier >= 0) {
        if constexpr (kChunkPieces >= kHelperThreads) {
          constexpr int kPairRounds = kChunkPieces / kHelperThreads;
#pragma unroll
          for (int j = 0; j < kPairRounds; ++j) {
            const int i = copier + j * kHelperThreads;
            const int t = i / kPieces;
            const int32_t block = slot_block_s[slot][t / 4];
            const int32_t token = block * 4 + t % 4;
            if (block >= 0 && token < p.cache_len) {
              const int offset = t * kLd + (i % kPieces) * 16;
              const uint4 k_raw = *reinterpret_cast<const uint4*>(rk + i * 16);
              const uint4 v_raw = *reinterpret_cast<const uint4*>(rv + i * 16);
              StoreInt8AsMma16<MmaType, kFastConvert>(k_to + offset, k_raw);
              StoreInt8AsMma16<MmaType, kFastConvert>(v_to + offset, v_raw);
            }
          }
        } else {
          static_assert(2 * kChunkPieces == kHelperThreads,
                        "half helpers per K and V");
          const bool is_v = copier >= kChunkPieces;
          const int i = is_v ? (copier - kChunkPieces) : copier;
          const int t = i / kPieces;
          const int32_t block = slot_block_s[slot][t / 4];
          const int32_t token = block * 4 + t % 4;
          if (block >= 0 && token < p.cache_len) {
            const uint4 raw =
                *reinterpret_cast<const uint4*>((is_v ? rv : rk) + i * 16);
            StoreInt8AsMma16<MmaType, kFastConvert>(
                (is_v ? v_to : k_to) + t * kLd + (i % kPieces) * 16, raw);
          }
        }
      }
      compute_mask(kv_buf, slot);
    }
  };
  // Starts the copies of the keys and values of the slots of `buffer` (past
  // a barrier behind prepare) as a group of their own (for FP16), or loads
  // and unpacks INT8 rows into MmaType shared memory (ordinary loads by the
  // helper warps only), and finds what each row sees of them.
  const auto fetch = [&](int buffer) {
    MmaType* k_to = kv_s + buffer * kBuffer;
    MmaType* v_to = k_to + kChunkTokens * kLd;
    if (copier >= 0) {
      if constexpr (kInt8) {
        if constexpr (kChunkPieces >= kHelperThreads) {
          constexpr int kPairRounds = kChunkPieces / kHelperThreads;
          uint4 k_raw[kPairRounds];
          uint4 v_raw[kPairRounds];
          bool valid[kPairRounds];
          int offsets[kPairRounds];
#pragma unroll
          for (int j = 0; j < kPairRounds; ++j) {
            const int i = copier + j * kHelperThreads;
            const int t = i / kPieces;
            const int32_t block = slot_block_s[buffer][t / 4];
            const int32_t token = block * 4 + t % 4;
            valid[j] = block >= 0 && token < p.cache_len;
            offsets[j] = t * kLd + (i % kPieces) * 16;
            if (valid[j]) {
              const int64_t at =
                  head + int64_t{token} * kDim + (i % kPieces) * 16;
              k_raw[j] = *reinterpret_cast<const uint4*>(k + at);
              v_raw[j] = *reinterpret_cast<const uint4*>(v + at);
            }
          }
#pragma unroll
          for (int j = 0; j < kPairRounds; ++j) {
            if (valid[j]) {
              StoreInt8AsMma16<MmaType, kFastConvert>(k_to + offsets[j],
                                                      k_raw[j]);
              StoreInt8AsMma16<MmaType, kFastConvert>(v_to + offsets[j],
                                                      v_raw[j]);
            }
          }
        } else {
          // kDim == 64 with 4 helper warps: first half loads K, second loads V.
          static_assert(2 * kChunkPieces == kHelperThreads,
                        "half helpers per K and V");
          const bool is_v = copier >= kChunkPieces;
          const int i = is_v ? (copier - kChunkPieces) : copier;
          const int t = i / kPieces;
          const int32_t block = slot_block_s[buffer][t / 4];
          const int32_t token = block * 4 + t % 4;
          if (block >= 0 && token < p.cache_len) {
            const int64_t at =
                head + int64_t{token} * kDim + (i % kPieces) * 16;
            const uint4 raw =
                *reinterpret_cast<const uint4*>((is_v ? v : k) + at);
            StoreInt8AsMma16<MmaType, kFastConvert>(
                (is_v ? v_to : k_to) + t * kLd + (i % kPieces) * 16, raw);
          }
        }
      } else {
        constexpr int kCopyRounds = kChunkPieces / kHelperThreads;
#pragma unroll
        for (int j = 0; j < kCopyRounds; ++j) {
          const int i = copier + j * kHelperThreads;
          const int t = i / kPieces;
          const int32_t block = slot_block_s[buffer][t / 4];
          const int32_t token = block * 4 + t % 4;
          if (block < 0 || token >= p.cache_len) continue;
          const int offset = t * kLd + (i % kPieces) * 8;
          const int64_t at = head + int64_t{token} * kDim + (i % kPieces) * 8;
          CopyAsync16(k_to + offset, k + at);
          CopyAsync16(v_to + offset, v + at);
        }
      }
    }
    if constexpr (!kInt8) {
      CommitAsync();
    }
    compute_mask(buffer, buffer);
  };

  prepare(0, 0);
  prepare(1, 1);
  if constexpr (kAsyncInt8) {
    prepare(2, 2);
    prepare(3, 3);
  }
  __syncthreads();
  if constexpr (kAsyncInt8) {
    if (!computes) {
      if (chunks > 0) stage_raw(0, 0);
      if (chunks > 1) stage_raw(1, 1);
      if (chunks >= 2) {
        WaitAsyncButOne();  // queries and chunk 0 raw bytes; chunk 1 in flight
      } else {
        WaitAsync();  // queries (and chunk 0 raw bytes if chunks == 1)
      }
    } else {
      WaitAsync();  // the queries
    }
  } else {
    fetch(0);
    if constexpr (kInt8) {
      WaitAsync();  // the queries; INT8 fetch uses ordinary loads
    } else {
      WaitAsyncButOne();  // the queries; the first chunk stays in flight
    }
  }
  if constexpr (std::is_same_v<MmaType, __half>) {
    if (p.q_type == kLiteRtNvidiaQsaBFloat16) {
      for (int32_t i = tid * 8; i < vectors * kDim; i += blockDim.x * 8) {
        __half* at = q_s + (i / kDim) * kLd + i % kDim;
        const uint4 raw = *reinterpret_cast<const uint4*>(at);
        const uint16_t* bits = reinterpret_cast<const uint16_t*>(&raw);
        __align__(16) __half halves[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          halves[j] =
              __float2half(__bfloat162float(__ushort_as_bfloat16(bits[j])));
        }
        *reinterpret_cast<uint4*>(at) = *reinterpret_cast<const uint4*>(halves);
      }
    }
  }
  if constexpr (kAsyncInt8) {
    if (!computes && chunks > 0) {
      unpack_raw(0, 0, 0);
      if (chunks > 2) stage_raw(0, 2);
    }
  }

  // A lane's part of its warp's 16 vectors x 16 keys or dims: vectors
  // `first` and `first + 8` of the warp's (index 0 and 1 below), columns
  // `column`, `column + 1` and the two 8 further.
  const int first = lane / 4;
  const int column = 2 * (lane % 4);
  // The lane's rows of the queries and the buffers for ldmatrix.
  const int row_a = lane % 8 + 8 * ((lane / 8) & 1);
  const int row_b = lane % 8 + 8 * (lane / 16);
  const MmaType* q_mine = q_s + (warp * 16 + row_a) * kLd + 8 * (lane / 16);
  // Each vector's row of the tile (a vector past the tile's sees nothing),
  // its reference score (its weights are 2^(score - reference)) and the
  // sum of its weights.
  bool real[2];
  int32_t row_of[2];
  float reference[2];
  float weight_sum[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int32_t vector = warp * 16 + first + 8 * e;
    real[e] = computes && vector < vectors;
    row_of[e] = real[e] ? vector / group : 0;
    reference[e] = -INFINITY;
    weight_sum[e] = 0.0f;
  }
  static_assert(kMaxTileRows <= 16 && kChunkTokens <= 16,
                "seen_s packs 16 key bits (low) and 16 active-row bits (high)");
  uint32_t warp_rows_mask =
      (real[0] ? (1u << (16 + row_of[0])) : 0u) |
      (real[1] ? (1u << (16 + row_of[1])) : 0u);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    warp_rows_mask |= __shfl_xor_sync(0xffffffffu, warp_rows_mask, offset);
  }
  // The sums of 8 dims: [0] and [1] dims `column` and `column + 1` of vector
  // `first`, [2] and [3] of vector `first + 8`.
  float o[kDim / 8][4];
#pragma unroll
  for (int n = 0; n < kDim / 8; ++n) {
#pragma unroll
    for (int i = 0; i < 4; ++i) o[n][i] = 0.0f;
  }

  for (int32_t c = 0; c < chunks; ++c) {
    const int buffer = c & 1;
    if constexpr (!kInt8) {
      WaitAsync();
    }
    __syncthreads();  // this chunk's keys and values, the next one's slots
    const MmaType* k_s = kv_s + buffer * kBuffer;
    MmaType* v_s = kv_s + buffer * kBuffer + kChunkTokens * kLd;
    // The values of keys no row sees may hold anything, and nothing times
    // not-a-number is not nothing: they are zero here. (Nothing was copied
    // for the slots past the list either.)
    const uint32_t seen_packed = seen_s[buffer];
    const uint32_t hidden = ~seen_packed & ((1u << kChunkTokens) - 1u);
    if constexpr (kInt8) {
      if (hidden != 0) {
        if (copier >= 0) {
          constexpr int kHiddenRounds =
              (kChunkPieces + kHelperThreads - 1) / kHelperThreads;
#pragma unroll
          for (int j = 0; j < kHiddenRounds; ++j) {
            const int i = copier + j * kHelperThreads;
            if (i >= kChunkPieces) break;
            const int t = i / kPieces;
            if (((hidden >> t) & 1u) == 0) continue;
            MmaType* dst = v_s + t * kLd + (i % kPieces) * 16;
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0, 0, 0, 0);
          }
        }
        __syncthreads();
      }
      if (!computes) {
        if constexpr (kAsyncInt8) {
          prepare(c + 4, c & 3);
          if (c + 1 < chunks) {
            if (c + 2 < chunks) {
              WaitAsyncButOne();
            } else {
              WaitAsync();
            }
            unpack_raw(buffer ^ 1, buffer ^ 1, (c + 1) & 3);
            if (c + 3 < chunks) {
              stage_raw(buffer ^ 1, (c + 3) & 3);
            }
          }
        } else {
          if (c + 1 < chunks) fetch(buffer ^ 1);
          prepare(c + 2, buffer);
        }
        continue;
      }
    } else {
      fetch(buffer ^ 1);
      // Two chunks ahead: nothing reads this chunk's slots any more.
      prepare(c + 2, buffer);
      if (hidden != 0) {
        if (copier >= 0) {
          constexpr int kCopyRounds = kChunkPieces / kHelperThreads;
#pragma unroll
          for (int j = 0; j < kCopyRounds; ++j) {
            const int i = copier + j * kHelperThreads;
            const int t = i / kPieces;
            if (((hidden >> t) & 1u) == 0) continue;
            *reinterpret_cast<uint4*>(v_s + t * kLd + (i % kPieces) * 8) =
                make_uint4(0, 0, 0, 0);
          }
        }
        __syncthreads();
      }
      if (!computes) continue;
    }

    // If none of this compute warp's rows sees any key in this chunk (checked
    // via the high 16 active-row bits packed into seen_s[buffer]), all scores
    // would be -infinity and weights 0, leaving o/reference/weight_sum
    // bit-identical; skip the chunk's score MMAs, softmax, and value MMAs.
    if (skip_unseen && (seen_packed & warp_rows_mask) == 0u) continue;

    // The scores of this warp's 16 vectors with the chunk's keys, the first
    // eight keys and the last: [0], [1] keys `column` and the next of
    // vector `first`, [2], [3] of vector `first + 8`.
    float score[2][4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 4; ++i) score[half][i] = 0.0f;
    }
    const MmaType* k_mine = k_s + row_b * kLd + 8 * ((lane / 8) & 1);
#pragma unroll
    for (int kk = 0; kk < kDim / 16; ++kk) {
      uint32_t a[4];
      uint32_t b[4];
      LoadMatrices(a, q_mine + kk * 16);
      LoadMatrices(b, k_mine + kk * 16);
      Mma<MmaType>(score[0], a, b[0], b[1]);
      Mma<MmaType>(score[1], a, b[2], b[3]);
    }
    // Each vector's weights against its reference score, as the products
    // with the values take them, and by how much its sums so far shrink
    // when the reference moves. A key the vector does not see scores
    // -infinity: no weight.
    const float scale_k = kInt8 ? (p.scale * p.k_scale) : p.scale;
    const float to_score = kHighPrecision ? scale_k : scale_k * kLog2E;
    uint32_t weights[4];
    uint32_t weights_lo[4];
    float moved_from[2];  // the reference before, when it moved
    float sum[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const uint32_t row_sees = allowed_s[buffer][row_of[e]];
      const uint32_t allowed = real[e] ? row_sees >> column : 0u;
      // Keys `column`, `column + 1`, `column + 8` and `column + 9`.
      float s[4];
      float largest = -INFINITY;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        s[i] = ((allowed >> (8 * (i / 2) + i % 2)) & 1u) != 0
                   ? score[i / 2][2 * e + i % 2] * to_score
                   : -INFINITY;
        largest = fmaxf(largest, s[i]);
      }
      largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
      largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 2));
      const bool moves = kHighPrecision ? (largest > reference[e])
                                        : (largest > reference[e] + kHeadroom);
      moved_from[e] = moves ? reference[e] : -INFINITY;
      if (moves) reference[e] = largest;
      // When reference[e] is still -INFINITY (no visible key yet), every s[i]
      // is -INFINITY and `against = 0.0f` keeps `s[i] - against == -INFINITY`.
      const float against = reference[e] == -INFINITY ? 0.0f : reference[e];
      sum[e] = 0.0f;
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        if constexpr (kHighPrecision) {
          const float w0 = expf(s[2 * pair] - against);
          const float w1 = expf(s[2 * pair + 1] - against);
          sum[e] += w0 + w1;
          if constexpr (std::is_same_v<MmaType, __nv_bfloat16>) {
            const __nv_bfloat162 hi = __floats2bfloat162_rn(w0, w1);
            const float2 hi_f = __bfloat1622float2(hi);
            const __nv_bfloat162 lo =
                __floats2bfloat162_rn(w0 - hi_f.x, w1 - hi_f.y);
            weights[2 * pair + e] = *reinterpret_cast<const uint32_t*>(&hi);
            weights_lo[2 * pair + e] = *reinterpret_cast<const uint32_t*>(&lo);
          } else {
            const __half2 hi = __floats2half2_rn(w0, w1);
            const float2 hi_f = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(w0 - hi_f.x, w1 - hi_f.y);
            weights[2 * pair + e] = *reinterpret_cast<const uint32_t*>(&hi);
            weights_lo[2 * pair + e] = *reinterpret_cast<const uint32_t*>(&lo);
          }
        } else {
          const __half2 rounded = __floats2half2_rn(
              Exp2(s[2 * pair] - against), Exp2(s[2 * pair + 1] - against));
          weights[2 * pair + e] = *reinterpret_cast<const uint32_t*>(&rounded);
          const float2 taken = __half22float2(rounded);
          sum[e] += taken.x + taken.y;
        }
      }
      sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], 1);
      sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], 2);
    }
    // Seldom (or whenever a new chunk max arrives in high-precision mode): a
    // vector with sums moved its reference.
    if (__any_sync(0xffffffffu, moved_from[0] != -INFINITY ||
                                    moved_from[1] != -INFINITY)) {
      float scale[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        scale[e] =
            moved_from[e] != -INFINITY
                ? (kHighPrecision ? expf(moved_from[e] - reference[e])
                                  : exp2f(moved_from[e] - reference[e]))
                : 1.0f;
        weight_sum[e] *= scale[e];
      }
#pragma unroll
      for (int n = 0; n < kDim / 8; ++n) {
        o[n][0] *= scale[0];
        o[n][1] *= scale[0];
        o[n][2] *= scale[1];
        o[n][3] *= scale[1];
      }
    }
    weight_sum[0] += sum[0];
    weight_sum[1] += sum[1];
    const MmaType* v_mine = v_s + row_a * kLd + 8 * (lane / 16);
#pragma unroll
    for (int n = 0; n < kDim / 8; n += 2) {
      uint32_t b[4];
      LoadMatricesTransposed(b, v_mine + n * 8);
      if constexpr (kHighPrecision) {
        Mma<MmaType>(o[n], weights_lo, b[0], b[1]);
        Mma<MmaType>(o[n + 1], weights_lo, b[2], b[3]);
      }
      Mma<MmaType>(o[n], weights, b[0], b[1]);
      Mma<MmaType>(o[n + 1], weights, b[2], b[3]);
    }
  }

  // Out through shared memory: the queries and the buffers are free once
  // every warp is done, and hold the vectors' records, each a vector's sums,
  // its reference score and the sum of its weights. A thread stores 16
  // bytes of a record, a warp 512 bytes side by side.
  constexpr int kRecord = kDim + 4;
  static_assert(kMaxTileVectors * kRecord * 4 <=
                    kMaxTileVectors * kLd * 2 + 2 * kBuffer * 2,
                "the records fit the queries and the buffers");
  float* record_s = reinterpret_cast<float*>(shared_bytes);
  __syncthreads();  // what the records replace is read no more
  if (computes) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float* mine = record_s + (warp * 16 + first + 8 * e) * kRecord;
#pragma unroll
      for (int n = 0; n < kDim / 8; ++n) {
        *reinterpret_cast<float2*>(mine + 8 * n + column) =
            make_float2(o[n][2 * e], o[n][2 * e + 1]);
      }
      if (column == 0) {
        *reinterpret_cast<float4*>(mine + kDim) = make_float4(
            kHighPrecision ? reference[e] : reference[e] * kLn2, weight_sum[e],
            0.0f, 0.0f);
      }
    }
  }
  __syncthreads();
  if (splits > 1) {
    constexpr int kPiecesPerRecord = kRecord / 4;
    for (int32_t i = tid; i < vectors * kPiecesPerRecord; i += blockDim.x) {
      const int32_t vector = i / kPiecesPerRecord;
      const int32_t at = (i % kPiecesPerRecord) * 4;
      const int32_t out_row = row0 + vector / group;
      const int32_t out_head = kv_head * group + vector % group;
      float* to =
          partial +
          ((int64_t{out_row} * p.q_heads + out_head) * splits +
           (kLptTileOrder<kDim, Cache> ? int64_t{blockIdx.z}
                                       : int64_t{split})) *
              kRecord +
          at;
      *reinterpret_cast<float4*>(to) = *reinterpret_cast<const float4*>(
          record_s + vector * kRecord + at);
    }
    return;
  }
  const int32_t out_type = EffectiveOutType(p);
  for (int32_t i = tid; i < vectors * (kDim / 8); i += blockDim.x) {
    const int32_t vector = i / (kDim / 8);
    const int32_t d = (i % (kDim / 8)) * 8;
    const float* from = record_s + vector * kRecord;
    const float total = from[kDim + 1];
    float result[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float value = total > 0.0f ? from[d + j] / total : 0.0f;
      if constexpr (kInt8) value *= p.v_scale;
      result[j] = value;
    }
    const int64_t at = (int64_t{row0 + vector / group} * p.q_heads +
                        kv_head * group + vector % group) *
                           kDim +
                       d;
    if (out_type == kLiteRtNvidiaQsaFloat32) {
      float* to = static_cast<float*>(out) + at;
      *reinterpret_cast<float4*>(to) =
          make_float4(result[0], result[1], result[2], result[3]);
      *reinterpret_cast<float4*>(to + 4) =
          make_float4(result[4], result[5], result[6], result[7]);
    } else {
      __align__(16) uint16_t bits[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        bits[j] = out_type == kLiteRtNvidiaQsaFloat16
                      ? __half_as_ushort(__float2half(result[j]))
                      : __bfloat16_as_ushort(__float2bfloat16(result[j]));
      }
      *reinterpret_cast<uint4*>(static_cast<uint16_t*>(out) + at) =
          *reinterpret_cast<const uint4*>(bits);
    }
  }
}
#pragma clang diagnostic pop

// The chunks of a row and head into its output, in chunk order: the first
// warp weighs the chunks (at most kMaxSplits), then every thread sums its
// dims.
constexpr int kMaxSplits = 64;

__global__ void QsaCombineKernel(LiteRtNvidiaQsaAttentionParams p,
                                 int32_t splits, float out_scale,
                                 const float* __restrict__ partial,
                                 void* __restrict__ out) {
  __shared__ float weights[kMaxSplits];
  __shared__ float inv_total;
  const int32_t q_head = blockIdx.x;
  const int32_t row = blockIdx.y;
  const int32_t dim = p.head_dim;
  const int32_t stride = dim + 4;
  const float* parts =
      partial + (int64_t{row} * p.q_heads + q_head) * splits * stride;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float m[2];
    float l[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t s = lane + 32 * i;
      m[i] = s < splits ? parts[s * stride + dim] : -INFINITY;
      l[i] = s < splits ? parts[s * stride + dim + 1] : 0.0f;
    }
    float total_m = fmaxf(m[0], m[1]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total_m = fmaxf(total_m, __shfl_xor_sync(0xffffffffu, total_m, offset));
    }
    float total_l = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float weight = m[i] == -INFINITY ? 0.0f : expf(m[i] - total_m);
      if (lane + 32 * i < splits) weights[lane + 32 * i] = weight;
      total_l += weight * l[i];
    }
    // The sum in lane order (the same for every launch).
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total_l += __shfl_xor_sync(0xffffffffu, total_l, offset);
    }
    if (lane == 0) inv_total = total_l > 0.0f ? 1.0f / total_l : 0.0f;
  }
  __syncthreads();
  const int32_t out_type = EffectiveOutType(p);
  const int64_t base = (int64_t{row} * p.q_heads + q_head) * dim;
  for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float sum = 0.0f;
#pragma unroll 4
    for (int32_t s = 0; s < splits; ++s) {
      sum = fmaf(weights[s], parts[s * stride + d], sum);
    }
    float value = sum * inv_total;
    if (out_scale != 1.0f) value *= out_scale;
    if (out_type == kLiteRtNvidiaQsaFloat16) {
      StoreFromFloat(value, static_cast<__half*>(out) + base + d);
    } else if (out_type == kLiteRtNvidiaQsaBFloat16) {
      StoreFromFloat(value, static_cast<__nv_bfloat16*>(out) + base + d);
    } else {
      StoreFromFloat(value, static_cast<float*>(out) + base + d);
    }
  }
}

// QsaCombineKernel for a step of one row, the same sums: a CTA of a thread
// per dim takes kCombineDims dims of a head, copies them and each chunk's
// largest score and sum into shared memory without a wait (a thread that
// loads them one after the other waits for each: 1.9 us against 3.0 for 37
// chunks of 24 heads), the first warp weighs the chunks, then every thread
// sums its dim. A step of several rows has too many such CTAs for one wave
// (8 rows: 46 us against 44 with the kernel above).
constexpr int kCombineDims = 64;
constexpr int kCombineThreads = kCombineDims;
constexpr int kCombineRecord = kCombineDims + 4;  // the dims, then max and sum

__global__ void __launch_bounds__(kCombineThreads) QsaCombineRowKernel(
    LiteRtNvidiaQsaAttentionParams p, int32_t splits, float out_scale,
    const float* __restrict__ partial, void* __restrict__ out) {
  constexpr int kRecord = kCombineRecord;
  extern __shared__ __align__(16) float parts_s[];  // splits * kRecord
  __shared__ float weights[kMaxSplits];
  __shared__ float inv_total;
  const int32_t dim = p.head_dim;
  const int32_t pieces = (dim + kCombineDims - 1) / kCombineDims;
  const int32_t q_head = blockIdx.x / pieces;
  const int32_t d0 = (blockIdx.x % pieces) * kCombineDims;
  const int32_t stride = dim + 4;
  const float* parts = partial + int64_t{q_head} * splits * stride;
  // 16 bytes a copy: 17 of a chunk's record here.
  constexpr int kCopies = kRecord / 4;
  for (int32_t i = threadIdx.x; i < splits * kCopies; i += kCombineThreads) {
    const int32_t s = i / kCopies;
    const int32_t c = i % kCopies;
    const int32_t from = c < kCombineDims / 4 ? d0 + 4 * c : dim;
    if (from < stride) {
      litert::nvidia::qsa::CopyAsync16(&parts_s[s * kRecord + 4 * c],
                                       parts + s * stride + from);
    }
  }
  CommitAsync();
  WaitAsync();
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float m[2];
    float l[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t s = lane + 32 * i;
      m[i] = s < splits ? parts_s[s * kRecord + kCombineDims] : -INFINITY;
      l[i] = s < splits ? parts_s[s * kRecord + kCombineDims + 1] : 0.0f;
    }
    float total_m = fmaxf(m[0], m[1]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total_m = fmaxf(total_m, __shfl_xor_sync(0xffffffffu, total_m, offset));
    }
    float total_l = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float weight = m[i] == -INFINITY ? 0.0f : expf(m[i] - total_m);
      if (lane + 32 * i < splits) weights[lane + 32 * i] = weight;
      total_l += weight * l[i];
    }
    // The sum in lane order (the same for every launch).
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      total_l += __shfl_xor_sync(0xffffffffu, total_l, offset);
    }
    if (lane == 0) inv_total = total_l > 0.0f ? 1.0f / total_l : 0.0f;
  }
  __syncthreads();
  const int32_t d = d0 + static_cast<int32_t>(threadIdx.x);
  if (threadIdx.x >= kCombineDims || d >= dim) return;
  float sum = 0.0f;
#pragma unroll 4
  for (int32_t s = 0; s < splits; ++s) {
    sum = fmaf(weights[s], parts_s[s * kRecord + threadIdx.x], sum);
  }
  float value = sum * inv_total;
  if (out_scale != 1.0f) value *= out_scale;
  const int32_t out_type = EffectiveOutType(p);
  const int64_t at = int64_t{q_head} * dim + d;
  if (out_type == kLiteRtNvidiaQsaFloat16) {
    StoreFromFloat(value, static_cast<__half*>(out) + at);
  } else if (out_type == kLiteRtNvidiaQsaBFloat16) {
    StoreFromFloat(value, static_cast<__nv_bfloat16*>(out) + at);
  } else {
    StoreFromFloat(value, static_cast<float*>(out) + at);
  }
}

int32_t Capacity(const LiteRtNvidiaQsaAttentionParams& p) {
  return std::min((p.cache_len + 3) / 4, p.block_topk + kMaxExtraBlocks);
}

int32_t HeadsPerCta(int32_t group) { return group <= 2 ? 2 : (group <= 4 ? 4 : 8); }

int32_t RowsPerCta(int32_t rows) { return rows == 1 ? 1 : (rows == 2 ? 2 : 4); }

struct Plan {
  int32_t capacity;
  int32_t heads_per_cta;
  int32_t head_chunks;
  int32_t rows_per_cta;
  int32_t row_groups;
  int32_t splits;
  // The one-row path (QsaAttendRowKernel).
  bool row;
  // The tensor-core path (QsaAttendTileKernel).
  bool tiled;
  int32_t tile_rows;
  int32_t tiles;
  int32_t tile_capacity;
  int32_t m_pad;
};

int32_t LegacySplits(const LiteRtNvidiaQsaAttentionParams& p, int32_t capacity) {
  const int32_t group = p.q_heads / p.kv_heads;
  const int32_t heads_per_cta = HeadsPerCta(group);
  const int32_t head_chunks = (group + heads_per_cta - 1) / heads_per_cta;
  const int32_t rows_per_cta = RowsPerCta(p.rows);
  const int32_t row_groups = (p.rows + rows_per_cta - 1) / rows_per_cta;
  const int64_t base = int64_t{p.kv_heads} * head_chunks * row_groups;
  const int64_t useful = std::max<int64_t>(1, capacity / kMinBlocksPerSplit);
  const int64_t wanted = (kTargetCtas + base - 1) / base;
  return static_cast<int32_t>(
      std::max<int64_t>(1, std::min<int64_t>({wanted, useful, kMaxSplits})));
}

Plan MakeLegacyPlan(const LiteRtNvidiaQsaAttentionParams& p) {
  Plan plan = {};
  plan.capacity = Capacity(p);
  const int32_t group = p.q_heads / p.kv_heads;
  plan.heads_per_cta = HeadsPerCta(group);
  plan.head_chunks = (group + plan.heads_per_cta - 1) / plan.heads_per_cta;
  plan.rows_per_cta = RowsPerCta(p.rows);
  plan.row_groups = (p.rows + plan.rows_per_cta - 1) / plan.rows_per_cta;
  plan.splits = LegacySplits(p, plan.capacity);
  return plan;
}

Plan MakePlan(const LiteRtNvidiaQsaAttentionParams& p) {
  Plan plan = {};
  plan.capacity = Capacity(p);
  const int32_t group = p.q_heads / p.kv_heads;
  const bool tiled_cache =
      p.cache_type == kLiteRtNvidiaQsaFloat16 ||
      (p.cache_type == kLiteRtNvidiaQsaCacheInt8 && p.int8_tiled != 0);
  plan.tiled = p.rows >= 2 && tiled_cache && p.value_columns == 0 &&
               group <= kMaxTileVectors;
  const bool fp16_row = p.rows == 1 &&
                        p.cache_type == kLiteRtNvidiaQsaFloat16 &&
                        p.value_columns == 0 && p.block_topk <= kRowTopk;
  if (fp16_row) {
    plan.row = true;
    plan.heads_per_cta = kRowHeads;
    plan.head_chunks = (group + kRowHeads - 1) / kRowHeads;
    // Constants, as below: how a row's blocks are split does not depend on
    // the device.
    plan.splits =
        std::min(kMaxSplits, (p.block_topk + kRowEntries - 1) / kRowEntries);
    static_assert((kRowTopk + kMaxSplits - 1) / kMaxSplits <= kMaxRowEntries &&
                      kRowEntries <= kMaxRowEntries,
                  "a CTA's entries");
    return plan;
  }
  if (QsaInt8DecodeRowEnabled() && p.rows == 1 &&
      p.cache_type == kLiteRtNvidiaQsaCacheInt8 && p.int8_tiled != 0 &&
      p.value_columns == 0 && p.block_topk <= kRowTopk) {
    const int32_t legacy_splits = LegacySplits(p, plan.capacity);
    const int32_t row_splits =
        std::min(kMaxSplits, (p.block_topk + kRowEntries - 1) / kRowEntries);
    const int32_t splits = std::min(row_splits, legacy_splits);
    if ((p.block_topk + splits - 1) / splits <= kMaxRowEntries) {
      plan.row = true;
      plan.heads_per_cta = kRowHeads;
      plan.head_chunks = (group + kRowHeads - 1) / kRowHeads;
      plan.splits = splits;
      return plan;
    }
  }
  int64_t base = 0;
  int64_t useful = 0;
  if (plan.tiled) {
    plan.tile_rows = std::min({p.rows, kMaxTileRows,
                               std::max(1, kMaxTileVectors / group)});
    // The row model's tiles do not cross slots: as many as rows at most
    // (QsaRowTilesKernel maps them).
    plan.tiles = p.mask_type == kLiteRtNvidiaQsaMaskRows
                     ? p.rows
                     : (p.rows + plan.tile_rows - 1) / plan.tile_rows;
    plan.tile_capacity = static_cast<int32_t>(std::min<int64_t>(
        (p.cache_len + 3) / 4, int64_t{plan.tile_rows} * plan.capacity));
    plan.m_pad = (plan.tile_rows * group + 15) / 16 * 16;
    base = int64_t{p.kv_heads} * plan.tiles;
    // As little as two chunks of four blocks per split.
    useful = std::max<int64_t>(1, plan.capacity / 8);
  } else {
    plan.heads_per_cta = HeadsPerCta(group);
    plan.head_chunks = (group + plan.heads_per_cta - 1) / plan.heads_per_cta;
    plan.rows_per_cta = RowsPerCta(p.rows);
    plan.row_groups = (p.rows + plan.rows_per_cta - 1) / plan.rows_per_cta;
    base = int64_t{p.kv_heads} * plan.head_chunks * plan.row_groups;
    useful = std::max<int64_t>(1, plan.capacity / kMinBlocksPerSplit);
  }
  const int64_t target = plan.tiled ? kTileTargetCtas : kTargetCtas;
  const int64_t wanted = (target + base - 1) / base;
  plan.splits = static_cast<int32_t>(
      std::max<int64_t>(1, std::min<int64_t>({wanted, useful, kMaxSplits})));
  return plan;
}

int32_t Words(const LiteRtNvidiaQsaAttentionParams& p) {
  return ((p.cache_len + 3) / 4 + 31) / 32;
}

// The lists (or bitmaps and tile lists) of the workspace, 256-byte aligned.
size_t ListBytes(const LiteRtNvidiaQsaAttentionParams& p, const Plan& plan) {
  size_t bytes = 0;
  if (plan.row) return 0;
  if (plan.tiled) {
    // The rows' two bitmaps, then the tiles' lists, members and counts, and
    // the row model's tile map.
    bytes = static_cast<size_t>(p.rows) * Words(p) * sizeof(uint2) +
            (2 * static_cast<size_t>(plan.tiles) * plan.tile_capacity +
             plan.tiles) *
                sizeof(int32_t);
    if (p.mask_type == kLiteRtNvidiaQsaMaskRows) {
      bytes += (1 + 2 * static_cast<size_t>(plan.tiles)) * sizeof(int32_t);
    }
  } else {
    bytes = (static_cast<size_t>(p.rows) * plan.capacity + p.rows) *
            sizeof(int32_t);
  }
  return (bytes + 255) / 256 * 256;
}

size_t PartialBytes(const LiteRtNvidiaQsaAttentionParams& p,
                    const Plan& plan) {
  if (plan.splits == 1) return 0;
  return static_cast<size_t>(p.rows) * p.q_heads * plan.splits *
         (p.head_dim + 4) * sizeof(float);
}

// Of QsaAttendTileKernel: the queries and two chunks of keys and values (the
// vectors' records take their place), plus two raw INT8 staging buffers when
// kAsyncInt8 is enabled.
template <int kDim, bool kAsyncInt8>
size_t TileSharedBytes(int32_t m_pad) {
  const size_t ld = kDim + 8;
  const size_t base = static_cast<size_t>(m_pad) * ld * 2 +
                      2 * 2 * static_cast<size_t>(kChunkTokens) * ld * 2;
  return base + (kAsyncInt8 ? 2 * 2 * static_cast<size_t>(kChunkTokens) * kDim
                            : 0);
}

template <typename Kernel>
cudaError_t EnsureDynamicSharedMemory(
    Kernel kernel, size_t shared,
    std::atomic<size_t> (&configured)[kMaxDevices]) {
  if (shared <= 48 * 1024) return cudaSuccess;
  int device = -1;
  const bool has_device = cudaGetDevice(&device) == cudaSuccess &&
                          device >= 0 && device < kMaxDevices;
  if (has_device &&
      configured[device].load(std::memory_order_acquire) >= shared) {
    return cudaSuccess;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  const cudaError_t err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(shared));
  if (swapped) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (err == cudaSuccess && has_device) {
    size_t prev = configured[device].load(std::memory_order_relaxed);
    while (prev < shared &&
           !configured[device].compare_exchange_weak(
               prev, shared, std::memory_order_release,
               std::memory_order_relaxed)) {}
  }
  return err;
}

template <int kDim, typename Cache, typename MmaType, bool kHighPrecision,
          int kHelpers, bool kFastConvert, bool kAsyncInt8>
cudaError_t LaunchTileImpl(
    const LiteRtNvidiaQsaAttentionParams& p, const Plan& plan, const void* q,
    const void* k, const void* v, const int32_t* tile_map,
    const uint32_t* tile_members, const int32_t* tile_lists,
    const int32_t* tile_counts, const Visibility& visibility, void* out,
    float* partial, cudaStream_t stream) {
  const size_t shared = TileSharedBytes<kDim, kAsyncInt8>(plan.m_pad);
  auto kernel = QsaAttendTileKernel<kDim, Cache, MmaType, kHighPrecision,
                                    kHelpers, kFastConvert, kAsyncInt8>;
  static std::atomic<size_t> configured[kMaxDevices] = {};
  const cudaError_t attr_err =
      EnsureDynamicSharedMemory(kernel, shared, configured);
  if (attr_err != cudaSuccess) return attr_err;
  const bool skip_unseen =
      qsa_tile_skip_for_test.load(std::memory_order_relaxed) != 0;
  // The warps that compute and those that prepare.
  const int threads = (plan.m_pad / 16 + kHelpers) * 32;
  // The tiles of a prefill chunk grow with the rows they hold while a row
  // lists every block before it, so one split starts the last tile first.
  const bool last_tile_first = kLptTileOrder<kDim, Cache> && plan.splits == 1 &&
                               plan.tiles <= litert::nvidia::kMaxGridAxis &&
                               QsaTileLptOrderEnabled();
  const dim3 grid = last_tile_first ? dim3(p.kv_heads, 1, plan.tiles)
                                    : dim3(p.kv_heads, plan.tiles, plan.splits);
  kernel<<<grid, threads, shared, stream>>>(
      p, plan.tile_rows, tile_map, plan.m_pad, plan.splits, q,
      static_cast<const Cache*>(k), static_cast<const Cache*>(v), tile_members,
      tile_lists, tile_counts, plan.tile_capacity, visibility, skip_unseen, out,
      partial);
  return cudaSuccess;
}

template <int kDim, typename Cache, typename MmaType, bool kHighPrecision>
cudaError_t LaunchTile(const LiteRtNvidiaQsaAttentionParams& p,
                       const Plan& plan, const void* q, const void* k,
                       const void* v, const int32_t* tile_map,
                       const uint32_t* tile_members, const int32_t* tile_lists,
                       const int32_t* tile_counts, const Visibility& visibility,
                       void* out, float* partial, cudaStream_t stream) {
  if constexpr (std::is_same_v<Cache, int8_t>) {
    const int32_t mode =
        qsa_tile_fetch_for_test.load(std::memory_order_relaxed);
    if (mode == 1) {
      return LaunchTileImpl<kDim, Cache, MmaType, kHighPrecision,
                            kTileHelpersFp16, false, false>(
          p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
          visibility, out, partial, stream);
    }
    if (mode == 2) {
      return LaunchTileImpl<kDim, Cache, MmaType, kHighPrecision,
                            kTileHelpersInt8, true, false>(
          p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
          visibility, out, partial, stream);
    }
    return LaunchTileImpl<kDim, Cache, MmaType, kHighPrecision,
                          kTileHelpersInt8, true, true>(
        p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
        visibility, out, partial, stream);
  } else {
    return LaunchTileImpl<kDim, Cache, MmaType, kHighPrecision,
                          kTileHelpersFp16, false, false>(
        p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
        visibility, out, partial, stream);
  }
}

template <typename Cache, typename MmaType, bool kHighPrecision>
cudaError_t LaunchTileForDim(const LiteRtNvidiaQsaAttentionParams& p,
                             const Plan& plan, const void* q, const void* k,
                             const void* v, const int32_t* tile_map,
                             const uint32_t* tile_members,
                             const int32_t* tile_lists,
                             const int32_t* tile_counts,
                             const Visibility& visibility, void* out,
                             float* partial, cudaStream_t stream) {
  switch (p.head_dim) {
    case 64:
      return LaunchTile<64, Cache, MmaType, kHighPrecision>(
          p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
          visibility, out, partial, stream);
    case 128:
      return LaunchTile<128, Cache, MmaType, kHighPrecision>(
          p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
          visibility, out, partial, stream);
    default:
      return LaunchTile<256, Cache, MmaType, kHighPrecision>(
          p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
          visibility, out, partial, stream);
  }
}

template <int kDim, int kHeads, typename Cache>
cudaError_t LaunchAttend(const LiteRtNvidiaQsaAttentionParams& p,
                         const Plan& plan, const void* q, const void* k,
                         const void* v, const int32_t* lists,
                         const int32_t* counts, const Visibility& visibility,
                         void* out, float* partial, cudaStream_t stream) {
  const size_t staged = static_cast<size_t>(plan.rows_per_cta) * kHeads *
                        kDim * sizeof(float);
  const size_t merge =
      static_cast<size_t>(kWarps) * kHeads * (kDim + 2) * sizeof(float);
  const size_t shared = std::max(staged, merge);
  auto kernel = QsaAttendKernel<kDim, kHeads, Cache>;
  static std::atomic<size_t> configured[kMaxDevices] = {};
  const cudaError_t attr_err =
      EnsureDynamicSharedMemory(kernel, shared, configured);
  if (attr_err != cudaSuccess) return attr_err;
  const dim3 grid(p.kv_heads * plan.head_chunks, plan.row_groups, plan.splits);
  kernel<<<grid, kThreads, shared, stream>>>(
      p, plan.head_chunks, plan.rows_per_cta, plan.splits, q,
      static_cast<const Cache*>(k), static_cast<const Cache*>(v), lists,
      counts, plan.capacity, visibility, out, partial);
  return cudaSuccess;
}

template <int kDim, typename Cache>
cudaError_t LaunchForHeads(const LiteRtNvidiaQsaAttentionParams& p,
                           const Plan& plan, const void* q, const void* k,
                           const void* v, const int32_t* lists,
                           const int32_t* counts, const Visibility& visibility,
                           void* out, float* partial, cudaStream_t stream) {
  switch (plan.heads_per_cta) {
    case 2:
      return LaunchAttend<kDim, 2, Cache>(p, plan, q, k, v, lists, counts,
                                          visibility, out, partial, stream);
    case 4:
      return LaunchAttend<kDim, 4, Cache>(p, plan, q, k, v, lists, counts,
                                          visibility, out, partial, stream);
    default:
      return LaunchAttend<kDim, 8, Cache>(p, plan, q, k, v, lists, counts,
                                          visibility, out, partial, stream);
  }
}

template <typename Cache>
cudaError_t LaunchForDim(const LiteRtNvidiaQsaAttentionParams& p,
                         const Plan& plan, const void* q, const void* k,
                         const void* v, const int32_t* lists,
                         const int32_t* counts, const Visibility& visibility,
                         void* out, float* partial, cudaStream_t stream) {
  switch (p.head_dim) {
    case 64:
      return LaunchForHeads<64, Cache>(p, plan, q, k, v, lists, counts,
                                       visibility, out, partial, stream);
    case 128:
      return LaunchForHeads<128, Cache>(p, plan, q, k, v, lists, counts,
                                        visibility, out, partial, stream);
    default:
      return LaunchForHeads<256, Cache>(p, plan, q, k, v, lists, counts,
                                        visibility, out, partial, stream);
  }
}

// Whether the kernels read caches of `p`'s type: float ones, or INT8 ones
// with the scales that make reals of them.
bool CacheTypeSupported(const LiteRtNvidiaQsaAttentionParams& p) {
  if (p.cache_type == kLiteRtNvidiaQsaCacheInt8) {
    return std::isfinite(p.k_scale) && std::isfinite(p.v_scale) &&
           p.k_scale > 0.0f && p.v_scale > 0.0f;
  }
  return p.cache_type == kLiteRtNvidiaQsaFloat32 ||
         p.cache_type == kLiteRtNvidiaQsaFloat16;
}

}  // namespace

extern "C" bool LiteRtNvidiaQsaAttentionSupports(
    const LiteRtNvidiaQsaAttentionParams* params) {
  if (params == nullptr) return false;
  const auto& p = *params;
  return p.rows >= 1 && p.kv_heads >= 1 && p.q_heads >= p.kv_heads &&
         p.q_heads % p.kv_heads == 0 &&
         (p.head_dim == 64 || p.head_dim == 128 || p.head_dim == 256) &&
         p.cache_len >= 1 && p.cache_len <= kMaxCacheLen &&
         p.block_topk >= 1 &&
         p.block_topk <= kMaxTopk &&
         (p.q_type == kLiteRtNvidiaQsaFloat32 ||
          p.q_type == kLiteRtNvidiaQsaFloat16 ||
          p.q_type == kLiteRtNvidiaQsaBFloat16) &&
         ValidOptionalType(p.out_type) && ValidOptionalType(p.q_round_type) &&
         CacheTypeSupported(p) &&
         (p.mask_type == kLiteRtNvidiaQsaMaskBool ||
          p.mask_type == kLiteRtNvidiaQsaMaskFloat ||
          (p.mask_type == kLiteRtNvidiaQsaMaskRows && p.rows <= 64));
}

// What a launch of `p` keeps in the workspace. For INT8 single-row decode,
// preserve the legacy CUDA-core workspace size so pre-compiled engines and
// runtime switch toggles never exceed allocated workspace.
size_t PlanBytes(const LiteRtNvidiaQsaAttentionParams& p) {
  const Plan plan = MakePlan(p);
  const size_t actual = ListBytes(p, plan) + PartialBytes(p, plan);
  if (p.rows == 1 && p.cache_type == kLiteRtNvidiaQsaCacheInt8) {
    const Plan legacy = MakeLegacyPlan(p);
    return std::max(actual, ListBytes(p, legacy) + PartialBytes(p, legacy));
  }
  return actual;
}

template <typename Cache>
void LaunchRowKernel(const LiteRtNvidiaQsaAttentionParams& p, const Plan& plan,
                     const void* q, const void* k, const void* v,
                     const int32_t* topk, const Visibility& visibility,
                     void* out, float* partial, cudaStream_t stream) {
  const dim3 grid(p.kv_heads * plan.head_chunks, 1, plan.splits);
  const Cache* keys = static_cast<const Cache*>(k);
  const Cache* values = static_cast<const Cache*>(v);
  switch (p.head_dim) {
    case 64:
      QsaAttendRowKernel<64, Cache><<<grid, kRowThreads, 0, stream>>>(
          p, plan.head_chunks, plan.splits, q, keys, values, topk, visibility,
          out, partial);
      break;
    case 128:
      QsaAttendRowKernel<128, Cache><<<grid, kRowThreads, 0, stream>>>(
          p, plan.head_chunks, plan.splits, q, keys, values, topk, visibility,
          out, partial);
      break;
    default:
      QsaAttendRowKernel<256, Cache><<<grid, kRowThreads, 0, stream>>>(
          p, plan.head_chunks, plan.splits, q, keys, values, topk, visibility,
          out, partial);
      break;
  }
}

void LaunchRowList(const LiteRtNvidiaQsaAttentionParams& p, const Plan& plan,
                   const int32_t* topk, const Visibility& visibility,
                   size_t bitmap_bytes, int32_t* lists, int32_t* counts,
                   float* partial, cudaStream_t stream) {
  const int32_t all_blocks = (p.cache_len + 3) / 4;
  const int32_t slices =
      (all_blocks + kFastListBlocks - 1) / kFastListBlocks;
  const bool use_split_list =
      visibility.fast_rows && visibility.mask_rows == nullptr && p.rows == 1 &&
      p.mask_type != kLiteRtNvidiaQsaMaskRows && slices >= 4 &&
      static_cast<size_t>(Words(p)) * sizeof(uint32_t) <=
          PartialBytes(p, plan);
  if (use_split_list) {
    uint32_t* partial_bitmap = reinterpret_cast<uint32_t*>(partial);
    QsaListMaskBitmapKernel<<<slices, kFastListThreads, 0, stream>>>(
        p, visibility, partial_bitmap);
    QsaListCompactKernel<<<1, kListThreads, bitmap_bytes, stream>>>(
        p, partial_bitmap, topk, plan.capacity, lists, counts);
    return;
  }
  QsaListKernel<<<p.rows, kListThreads, bitmap_bytes, stream>>>(
      p, topk, visibility, plan.capacity, lists, counts);
}

extern "C" size_t LiteRtNvidiaQsaAttentionWorkspaceBytes(
    const LiteRtNvidiaQsaAttentionParams* params) {
  if (!LiteRtNvidiaQsaAttentionSupports(params)) return 0;
  // Enough for a step of fewer rows too (a caller may size the workspace
  // for its longest step): a single row has a plan of its own.
  LiteRtNvidiaQsaAttentionParams one_row = *params;
  one_row.rows = 1;
  return std::max(PlanBytes(*params), PlanBytes(one_row));
}

extern "C" cudaError_t LiteRtNvidiaLaunchQsaAttentionWithMaskRows(
    const LiteRtNvidiaQsaAttentionParams* params, const void* q, const void* k,
    const void* v, const int32_t* topk, const void* mask,
    const int32_t* mask_rows, const LiteRtNvidiaQsaRows* row_model, void* out,
    void* workspace, cudaStream_t stream) {
  // A single row of few selected blocks needs no workspace.
  if (!LiteRtNvidiaQsaAttentionSupports(params) || q == nullptr ||
      k == nullptr || v == nullptr || topk == nullptr || out == nullptr ||
      (workspace == nullptr && PlanBytes(*params) != 0)) {
    return cudaErrorInvalidValue;
  }
  const auto& p = *params;
  const bool rows_model = p.mask_type == kLiteRtNvidiaQsaMaskRows;
  if (rows_model ? (row_model == nullptr || row_model->context_len == nullptr ||
                    row_model->write_index == nullptr)
                 : mask == nullptr) {
    return cudaErrorInvalidValue;
  }
  const Plan plan = MakePlan(p);
  Visibility visibility{};
  visibility.type = p.mask_type;
  visibility.mask = mask;
  visibility.mask_rows = rows_model ? nullptr : mask_rows;
  if (rows_model) visibility.model = *row_model;
  visibility.rows = p.rows;
  visibility.cache_len = p.cache_len;
  visibility.fast_rows = QsaDecodeFastEnabled();

  float* partial = reinterpret_cast<float*>(static_cast<char*>(workspace) +
                                            ListBytes(p, plan));
  const size_t bitmap_bytes = static_cast<size_t>(Words(p)) * sizeof(uint32_t);
  if (bitmap_bytes > 48 * 1024) {
    static std::atomic<size_t> list_configured[kMaxDevices] = {};
    static std::atomic<size_t> compact_configured[kMaxDevices] = {};
    static std::atomic<size_t> tile_list_configured[kMaxDevices] = {};
    cudaError_t attr_err = EnsureDynamicSharedMemory(
        QsaListKernel, bitmap_bytes, list_configured);
    if (attr_err == cudaSuccess) {
      attr_err = EnsureDynamicSharedMemory(QsaListCompactKernel, bitmap_bytes,
                                           compact_configured);
    }
    if (attr_err == cudaSuccess) {
      attr_err = EnsureDynamicSharedMemory(QsaTileListKernel, bitmap_bytes,
                                           tile_list_configured);
    }
    if (attr_err != cudaSuccess) return attr_err;
  }
  cudaError_t attend_err = cudaSuccess;
  if (plan.row) {
    if (p.cache_type == kLiteRtNvidiaQsaCacheInt8) {
      LaunchRowKernel<int8_t>(p, plan, q, k, v, topk, visibility, out, partial,
                              stream);
    } else {
      LaunchRowKernel<__half>(p, plan, q, k, v, topk, visibility, out, partial,
                              stream);
    }
  } else if (plan.tiled) {
    uint2* bitmaps = static_cast<uint2*>(workspace);
    int32_t* tile_lists = reinterpret_cast<int32_t*>(
        bitmaps + static_cast<size_t>(p.rows) * Words(p));
    uint32_t* tile_members = reinterpret_cast<uint32_t*>(
        tile_lists + static_cast<size_t>(plan.tiles) * plan.tile_capacity);
    int32_t* tile_counts = reinterpret_cast<int32_t*>(
        tile_members + static_cast<size_t>(plan.tiles) * plan.tile_capacity);
    int32_t* tile_map = nullptr;
    if (rows_model) {
      tile_map = tile_counts + plan.tiles;
      QsaRowTilesKernel<<<1, 32, 0, stream>>>(p, *row_model, plan.tile_rows,
                                              tile_map);
    }
    const int32_t slices =
        ((p.cache_len + 3) / 4 + kBitmapBlocks - 1) / kBitmapBlocks;
    QsaRowBitmapKernel<<<dim3(p.rows, slices), kListThreads, 0, stream>>>(
        p, topk, visibility, bitmaps);
    QsaTileListKernel<<<plan.tiles, kListThreads, bitmap_bytes, stream>>>(
        p, plan.tile_rows, tile_map, bitmaps, plan.tile_capacity, tile_lists,
        tile_members, tile_counts);
    if (p.cache_type == kLiteRtNvidiaQsaCacheInt8) {
      if (p.int8_tiled == 1) {
        attend_err = LaunchTileForDim<int8_t, __half, false>(
            p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
            visibility, out, partial, stream);
      } else if (EffectiveQueryType(p) == kLiteRtNvidiaQsaBFloat16) {
        attend_err = LaunchTileForDim<int8_t, __nv_bfloat16, true>(
            p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
            visibility, out, partial, stream);
      } else {
        attend_err = LaunchTileForDim<int8_t, __half, true>(
            p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
            visibility, out, partial, stream);
      }
    } else {
      attend_err = LaunchTileForDim<__half, __half, true>(
          p, plan, q, k, v, tile_map, tile_members, tile_lists, tile_counts,
          visibility, out, partial, stream);
    }
  } else if (p.cache_type == kLiteRtNvidiaQsaFloat16) {
    int32_t* lists = static_cast<int32_t*>(workspace);
    int32_t* counts = lists + static_cast<size_t>(p.rows) * plan.capacity;
    LaunchRowList(p, plan, topk, visibility, bitmap_bytes, lists, counts,
                  partial, stream);
    attend_err = LaunchForDim<__half>(p, plan, q, k, v, lists, counts,
                                      visibility, out, partial, stream);
  } else if (p.cache_type == kLiteRtNvidiaQsaCacheInt8) {
    int32_t* lists = static_cast<int32_t*>(workspace);
    int32_t* counts = lists + static_cast<size_t>(p.rows) * plan.capacity;
    LaunchRowList(p, plan, topk, visibility, bitmap_bytes, lists, counts,
                  partial, stream);
    attend_err = LaunchForDim<int8_t>(p, plan, q, k, v, lists, counts,
                                      visibility, out, partial, stream);
  } else {
    int32_t* lists = static_cast<int32_t*>(workspace);
    int32_t* counts = lists + static_cast<size_t>(p.rows) * plan.capacity;
    LaunchRowList(p, plan, topk, visibility, bitmap_bytes, lists, counts,
                  partial, stream);
    attend_err = LaunchForDim<float>(p, plan, q, k, v, lists, counts,
                                     visibility, out, partial, stream);
  }
  if (attend_err != cudaSuccess) return attend_err;
  if (plan.splits > 1 && plan.row) {
    const float out_scale =
        p.cache_type == kLiteRtNvidiaQsaCacheInt8 ? p.v_scale : 1.0f;
    QsaCombineRowKernel<<<p.q_heads * (p.head_dim / kCombineDims),
                          kCombineThreads,
                          plan.splits * kCombineRecord * sizeof(float),
                          stream>>>(p, plan.splits, out_scale, partial, out);
  } else if (plan.splits > 1) {
    const dim3 grid(p.q_heads, p.rows);
    const float out_scale =
        plan.tiled && p.cache_type == kLiteRtNvidiaQsaCacheInt8 ? p.v_scale
                                                                : 1.0f;
    QsaCombineKernel<<<grid, std::min(256, p.head_dim), 0, stream>>>(
        p, plan.splits, out_scale, partial, out);
  }
  return cudaPeekAtLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchQsaAttention(
    const LiteRtNvidiaQsaAttentionParams* params, const void* q, const void* k,
    const void* v, const int32_t* topk, const void* mask,
    const LiteRtNvidiaQsaRows* row_model, void* out, void* workspace,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchQsaAttentionWithMaskRows(
      params, q, k, v, topk, mask, /*mask_rows=*/nullptr, row_model, out,
      workspace, stream);
}

extern "C" void LiteRtNvidiaSetQsaDecodeFast(int32_t enabled) {
  qsa_decode_fast.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaInt8DecodeRow(int32_t enabled) {
  qsa_int8_decode_row.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaTileLptOrder(int32_t enabled) {
  qsa_tile_lpt_order.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaTileFetchForTest(int32_t mode) {
  qsa_tile_fetch_for_test.store(mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetQsaFoldQueryCastForTest(int32_t enabled) {
  qsa_fold_query_cast_for_test.store(enabled != 0 ? 1 : 0,
                                     std::memory_order_relaxed);
}

extern "C" bool LiteRtNvidiaQsaFoldQueryCastEnabled() {
  return qsa_fold_query_cast_for_test.load(std::memory_order_relaxed) != 0;
}

extern "C" void LiteRtNvidiaSetQsaTileSkipForTest(int32_t enabled) {
  qsa_tile_skip_for_test.store(enabled != 0 ? 1 : 0, std::memory_order_relaxed);
}
