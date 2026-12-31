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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT4_BLOCK_GEMV_CUH_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT4_BLOCK_GEMV_CUH_

// Device code of the blockwise INT4 GEMV: a few activation rows times a tile
// of weight rows whose INT4 values carry one FP16 scale per block of 32 input
// dims (TFLite blockwise quantization along the input dimension). Shared by
// the dense fully-connected launch and the mixture-of-experts launches of
// int4_block_gemv.cu.
//
// A thread owns whole input blocks (16 bytes of weights per row and 32
// activation values per activation row), so a block's scale is applied to
// its eight nibbles per word while they are converted and the products are
// accumulated in FP32 straight into the row accumulators.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace litert::nvidia::int4_block {

constexpr int kBlock = 32;     // input dims per scale
constexpr int kTileRows = 8;   // weight rows per CTA tile (the largest)
constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;

// A tile of up to kTileRows consecutive weight rows: row i starts at
// weights + i * weight_stride bytes and its scales at scales + i *
// scale_stride halves.
struct WeightTile {
  const uint8_t* weights;
  size_t weight_stride;
  const __half* scales;
  size_t scale_stride;
  int valid_rows;
  // Compact scales instead of `scales`: a row's blocks' fractions (bytes,
  // scale_stride apart per row) of the row's maximum (scale_max, max_stride
  // halves apart per row).
  const uint8_t* fractions = nullptr;
  const __half* scale_max = nullptr;
  size_t max_stride = 0;
};

// The activation rows of a launch: row r is `rows[r]` (or r without a row
// index) of a [*, stride] matrix. BF16 rows with `lo` are the high parts of
// FP32 values split once for the whole launch (SplitPair), whose low parts
// lo holds at the same places.
template <typename T>
struct ActivationRows {
  const T* base;
  size_t stride;
  const int32_t* rows;  // nullptr: the identity
  const __nv_bfloat16* lo = nullptr;
  __device__ __forceinline__ const T* Row(int r) const {
    return base + static_cast<size_t>(rows == nullptr ? r : rows[r]) * stride;
  }
};

// Eight consecutive values of an activation row as four float2 pairs.
template <typename T>
__device__ __forceinline__ void LoadPairs(const T* values, float2 pairs[4]);

template <>
__device__ __forceinline__ void LoadPairs<__nv_bfloat16>(
    const __nv_bfloat16* values, float2 pairs[4]) {
  const uint4 bits = __ldg(reinterpret_cast<const uint4*>(values));
  const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 pair;
    *reinterpret_cast<uint32_t*>(&pair) = words[i];
    pairs[i] = __bfloat1622float2(pair);
  }
}

template <>
__device__ __forceinline__ void LoadPairs<float>(const float* values,
                                                 float2 pairs[4]) {
  const float4 lo = __ldg(reinterpret_cast<const float4*>(values));
  const float4 hi = __ldg(reinterpret_cast<const float4*>(values) + 1);
  pairs[0] = make_float2(lo.x, lo.y);
  pairs[1] = make_float2(lo.z, lo.w);
  pairs[2] = make_float2(hi.x, hi.y);
  pairs[3] = make_float2(hi.z, hi.w);
}

__device__ __forceinline__ float Nibble(uint32_t word, int index) {
  // Two's complement sign extension of bits [4 index, 4 index + 4).
  const uint32_t bits = (word >> (4 * index)) & 0xfu;
  return static_cast<float>(static_cast<int>((bits ^ 8u) - 8u));
}

// INT2 code `index` of `crumbs` (bits [2 index, 2 index + 2)) as its
// two's-complement value q.
__device__ __forceinline__ float Crumb(uint32_t crumbs, int index) {
  const uint32_t bits = (crumbs >> (2 * index)) & 0x3u;
  return static_cast<float>(static_cast<int>((bits ^ 2u) - 2u));
}

// An INT2 weight times its block's scale s is fmaf(q, mul, add) with these
// two per-block values: the FP32 value Nibble(n) * s of the nibble n a
// loader widens the code to, bit for bit. n is q, or with `centered` 2q + 1,
// and (2q + 1) s = q (s + s) + s as reals with s + s exact, so both round the
// same real once; the -0.0f addend leaves a zero product its sign where
// there is no s to add (q s itself, and every product with a zero scale).
// s + s is finite for every scale the compact format holds (a finite FP16
// maximum times 255ths).
__device__ __forceinline__ float CrumbMul(float s, int centered) {
  return centered != 0 ? s + s : s;
}
__device__ __forceinline__ float CrumbAdd(float s, int centered) {
  return centered != 0 && s != 0.0f ? s : -0.0f;
}

// With programmatic dependent launch, the point before which a kernel may
// not read what the kernel before it wrote: a no-op for a kernel launched
// without the dependency.
__device__ __forceinline__ void WaitForKernelBefore() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

// Accumulates, for every activation row r and tile row i, the dot products
// over the input blocks this thread owns (blockIdx-independent: block b for
// b = threadIdx.x, threadIdx.x + Threads, ...) into acc[r][i]. With
// `norm_scale` (an RMS norm fused into the product), activation k is
// multiplied by norm_scale[k] and the thread's sum of squares of the raw
// activations of each row goes to squares[r]; the caller divides by the
// row's RMS after the reduction. With kDependentLaunch, the thread's first
// weights are asked for before the wait on the kernel before: the weights
// are not its output, the activations are.
// Explicit-tid variant of AccumulateTile: `tid` replaces `threadIdx.x` so a
// multi-warp CTA (e.g. one warp per routed slot in MoeDownFusedKernel) can assign
// distinct warps independent tiles using local lane indices `0..Threads-1`.
// With kBits 2 the tile's weights are INT2 crumbs, 8 bytes per block and row,
// with compact scales and no fused norm: a weight is the FP32 value its
// widened nibble gives (CrumbMul, `centered`), and the blocks, the products
// and their order are the INT4 ones, so the sums have the INT4 tile's bits.
template <typename T, int Rows, int Threads, int TileRows = kTileRows,
          bool kCompact = false, bool kDependentLaunch = false, int kBits = 4>
__device__ __forceinline__ void AccumulateTileWithTid(
    const WeightTile& tile, const ActivationRows<T>& act, int input_size,
    int tid, float acc[Rows][TileRows], const float* norm_scale = nullptr,
    float* squares = nullptr, int centered = 0) {
  static_assert(kBits == 4 || (kBits == 2 && kCompact && !kDependentLaunch),
                "INT2 tiles carry compact scales");
  const int blocks = input_size / kBlock;
  const T* rows[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    rows[r] = act.Row(r);
  }
  // Compact scales (kCompact): the rows' maxima, loaded once; converted
  // where first used so the loads overlap the first weight loads.
  __half row_max[TileRows];
  if constexpr (kCompact) {
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      row_max[i] = i < tile.valid_rows
                       ? __ldg(tile.scale_max + i * tile.max_stride)
                       : __float2half(0.0f);
    }
  }
  if constexpr (kBits == 2) {
    for (int b = tid; b < blocks; b += Threads) {
      // The block's 32 crumbs of each row: .x columns 0 to 15, .y 16 to 31.
      uint2 words[TileRows];
      float mul[TileRows];
      float add[TileRows];
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        // A zero crumb is not a zero weight when centered: the zero scale
        // is what keeps a row past the tile out of the sums.
        float scale = 0.0f;
        words[i] = make_uint2(0, 0);
        if (i < tile.valid_rows) {
          words[i] = __ldg(reinterpret_cast<const uint2*>(
              tile.weights + i * tile.weight_stride + b * (kBlock / 4)));
          scale = __half2float(row_max[i]) * (1.0f / 255.0f) *
                  static_cast<float>(
                      __ldg(tile.fractions + i * tile.scale_stride + b));
        }
        mul[i] = CrumbMul(scale, centered);
        add[i] = CrumbAdd(scale, centered);
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        float2 pairs[Rows][4];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          LoadPairs<T>(rows[r] + b * kBlock + w * 8, pairs[r]);
        }
#pragma unroll
        for (int i = 0; i < TileRows; ++i) {
          // Columns 8w to 8w + 7, as an INT4 word holds them.
          const uint32_t crumbs =
              (w < 2 ? words[i].x : words[i].y) >> (16 * (w & 1));
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            const float w0 = fmaf(Crumb(crumbs, 2 * n), mul[i], add[i]);
            const float w1 = fmaf(Crumb(crumbs, 2 * n + 1), mul[i], add[i]);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
              acc[r][i] = fmaf(pairs[r][n].x, w0, acc[r][i]);
              acc[r][i] = fmaf(pairs[r][n].y, w1, acc[r][i]);
            }
          }
        }
      }
    }
    return;
  }
  for (int b = tid; b < blocks; b += Threads) {
    uint4 words[TileRows];
    float scales[TileRows];
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      if (i < tile.valid_rows) {
        words[i] = __ldg(reinterpret_cast<const uint4*>(
            tile.weights + i * tile.weight_stride + b * (kBlock / 2)));
        if constexpr (kCompact) {
          scales[i] = __half2float(row_max[i]) * (1.0f / 255.0f) *
                      static_cast<float>(
                          __ldg(tile.fractions + i * tile.scale_stride + b));
        } else {
          scales[i] = __half2float(tile.scales[i * tile.scale_stride + b]);
        }
      } else {
        words[i] = make_uint4(0, 0, 0, 0);
        scales[i] = 0.0f;
      }
    }
    if constexpr (kDependentLaunch) {
      if (b == tid) WaitForKernelBefore();
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      float2 pairs[Rows][4];
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        LoadPairs<T>(rows[r] + b * kBlock + w * 8, pairs[r]);
      }
      if (norm_scale != nullptr) {
        float2 scales2[4];
        LoadPairs<float>(norm_scale + b * kBlock + w * 8, scales2);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            squares[r] = fmaf(pairs[r][n].x, pairs[r][n].x, squares[r]);
            squares[r] = fmaf(pairs[r][n].y, pairs[r][n].y, squares[r]);
            pairs[r][n].x *= scales2[n].x;
            pairs[r][n].y *= scales2[n].y;
          }
        }
      }
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        const uint32_t word = w == 0   ? words[i].x
                              : w == 1 ? words[i].y
                              : w == 2 ? words[i].z
                                       : words[i].w;
        const float scale = scales[i];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float w0 = Nibble(word, 2 * n) * scale;
          const float w1 = Nibble(word, 2 * n + 1) * scale;
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            acc[r][i] = fmaf(pairs[r][n].x, w0, acc[r][i]);
            acc[r][i] = fmaf(pairs[r][n].y, w1, acc[r][i]);
          }
        }
      }
    }
  }
}

template <typename T, int Rows, int Threads, int TileRows = kTileRows,
          bool kCompact = false, bool kDependentLaunch = false, int kBits = 4>
__device__ __forceinline__ void AccumulateTile(const WeightTile& tile,
                                               const ActivationRows<T>& act,
                                               int input_size,
                                               float acc[Rows][TileRows],
                                               const float* norm_scale = nullptr,
                                               float* squares = nullptr,
                                               int centered = 0) {
  AccumulateTileWithTid<T, Rows, Threads, TileRows, kCompact, kDependentLaunch,
                        kBits>(tile, act, input_size, threadIdx.x, acc,
                               norm_scale, squares, centered);
}

// Explicit-tid variant of ReduceTile: afterwards local `tid == 0` holds the
// tile sums in acc[r][i]. `warp_sums` is unused when `Threads <= kWarpSize`.
template <int Rows, int Threads, int TileRows = kTileRows>
__device__ __forceinline__ void ReduceTileWithTid(float acc[Rows][TileRows],
                                                  float* warp_sums, int tid) {
  constexpr int kWarps = Threads / kWarpSize;
  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        acc[r][i] += __shfl_down_sync(kFullWarpMask, acc[r][i], offset);
      }
    }
  }
  if constexpr (kWarps > 1) {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int i = 0; i < TileRows; ++i) {
          warp_sums[(r * TileRows + i) * kWarps + warp] = acc[r][i];
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int i = 0; i < TileRows; ++i) {
          float sum = 0.0f;
#pragma unroll
          for (int source = 0; source < kWarps; ++source) {
            sum += warp_sums[(r * TileRows + i) * kWarps + source];
          }
          acc[r][i] = sum;
        }
      }
    }
  }
}

// Reduces acc over the CTA: afterwards thread 0 holds the tile sums in
// acc[r][i] (other threads: unspecified). `warp_sums` is shared memory of
// Rows * kTileRows * (Threads / 32) floats, unused by a single warp.
template <int Rows, int Threads, int TileRows = kTileRows>
__device__ __forceinline__ void ReduceTile(float acc[Rows][TileRows],
                                           float* warp_sums) {
  ReduceTileWithTid<Rows, Threads, TileRows>(acc, warp_sums, threadIdx.x);
}

// Dual-tile reduction sharing one warp-reduce barrier across `acc0` and
// `acc1`; preserves exact per-tile reduction order. `warp_sums` holds
// 2 * Rows * TileRows * (Threads / 32) floats (unused when `Threads <= 32`).
template <int Rows, int Threads, int TileRows = kTileRows>
__device__ __forceinline__ void ReduceTile2(float acc0[Rows][TileRows],
                                            float acc1[Rows][TileRows],
                                            float* warp_sums) {
  constexpr int kWarps = Threads / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        acc0[r][i] += __shfl_down_sync(kFullWarpMask, acc0[r][i], offset);
        acc1[r][i] += __shfl_down_sync(kFullWarpMask, acc1[r][i], offset);
      }
    }
  }
  if constexpr (kWarps > 1) {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int i = 0; i < TileRows; ++i) {
          warp_sums[(r * TileRows + i) * kWarps + warp] = acc0[r][i];
          warp_sums[(Rows * TileRows + r * TileRows + i) * kWarps + warp] =
              acc1[r][i];
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int i = 0; i < TileRows; ++i) {
          float sum0 = 0.0f;
          float sum1 = 0.0f;
#pragma unroll
          for (int source = 0; source < kWarps; ++source) {
            sum0 += warp_sums[(r * TileRows + i) * kWarps + source];
            sum1 +=
                warp_sums[(Rows * TileRows + r * TileRows + i) * kWarps +
                          source];
          }
          acc0[r][i] = sum0;
          acc1[r][i] = sum1;
        }
      }
    }
  }
}

// Sums `Rows` per-thread values over the CTA into thread 0's `values`.
// `scratch` is shared memory of Rows * (Threads / 32) floats.
template <int Rows, int Threads>
__device__ __forceinline__ void ReduceRows(float values[Rows], float* scratch) {
  constexpr int kWarps = Threads / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      values[r] += __shfl_down_sync(kFullWarpMask, values[r], offset);
    }
  }
  if constexpr (kWarps > 1) {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) scratch[r * kWarps + warp] = values[r];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (int source = 0; source < kWarps; ++source) {
          sum += scratch[r * kWarps + source];
        }
        values[r] = sum;
      }
    }
  }
}

// --- One input block of the fused decode down projection --------------------
//
// The kernels that take a decode row's routed experts in one launch
// (MoeDownFusedSlotsKernel of int4_block_gemv.cu) give a lane one input block
// of one expert: the block's 32 activations times the tile's weights, into
// the lane's accumulators. A row's FP32 operations and their order are
// AccumulateTileWithTid's (columns 0 to 31 ascending, a fused multiply-add
// each), so its sums have that function's bits.

// The values q[j] of nibbles j = 0 to 7 of an INT4 word (columns 8w to 8w + 7
// of its block), Nibble's bit for bit, by byte permutes into FP32 mantissas.
__device__ __forceinline__ void DecodeNibbles(uint32_t word, float q[8]) {
  // A nibble with its sign bit flipped is v = value + 8 in 0 to 15; the bytes
  // {v, 0, 0, 0x4b} are the float 2^23 + v, and 2^23 + 8 less is the value
  // exactly (+0.0f for zero, as Nibble's).
  const uint32_t flipped = word ^ 0x88888888u;
  const uint32_t even = flipped & 0x0f0f0f0fu;
  const uint32_t odd = (flipped >> 4) & 0x0f0f0f0fu;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    q[2 * k] = __uint_as_float(__byte_perm(even, 0x4b000000u, 0x7540u + k)) -
               8388616.0f;
    q[2 * k + 1] = __uint_as_float(__byte_perm(odd, 0x4b000000u, 0x7540u + k)) -
                   8388616.0f;
  }
}

// The values q[j] of crumbs j = 0 to 7 of the low 16 bits of `crumbs`
// (columns 8w to 8w + 7 of an INT2 block), Crumb's bit for bit.
__device__ __forceinline__ void DecodeCrumbs(uint32_t crumbs, float q[8]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) q[j] = Crumb(crumbs, j);
}

// Word `w` (columns 8w to 8w + 7) of a block's 16 INT4 bytes.
__device__ __forceinline__ uint32_t BlockWord(const uint4& words, int w) {
  return w == 0 ? words.x : w == 1 ? words.y : w == 2 ? words.z : words.w;
}

// The 16 crumbs of columns 8w to 8w + 7 of a block's 8 INT2 bytes (.x columns
// 0 to 15, .y 16 to 31), in the low 16 bits.
__device__ __forceinline__ uint32_t BlockCrumbs(const uint2& words, int w) {
  return (w < 2 ? words.x : words.y) >> (16 * (w & 1));
}

// A block's scale of a row from the code the walk of a block holds for it
// until the row is taken: the block's FP16 scale's bits, or with compact scales
// the row's maximum's FP16 bits and, 16 bits up, the block's fraction of it
// (the product AccumulateTileWithTid forms; zero for a zero code).
template <bool kCompact>
__device__ __forceinline__ float DownBlockScale(uint32_t code) {
  if constexpr (kCompact) {
    return __half2float(
               __ushort_as_half(static_cast<unsigned short>(code & 0xffffu))) *
           (1.0f / 255.0f) * static_cast<float>(code >> 16);
  } else {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(code)));
  }
}

// The rows whose weights the walk of a block has asked for and not yet taken:
// their words are what a lane holds beside the block's 32 activations. The
// tiles of 4 rows that MoeDownFusedSlotsKernel walks have every row asked
// for at the start.
constexpr int kDownRowsAhead = 4;

// A row's weights of one input block and the code of its scale there.
struct DownRow {
  uint4 words;  // INT2: .x and .y alone
  uint32_t scale_code;
};

// Row i of the tile at `block`: zero words and a zero scale past the tile.
template <bool kCompact, int kBits>
__device__ __forceinline__ DownRow LoadDownRow(const WeightTile& tile,
                                               int block, int i) {
  DownRow row = {make_uint4(0, 0, 0, 0), 0};
  if (i < tile.valid_rows) {
    if constexpr (kBits == 2) {
      const uint2 crumbs = __ldg(reinterpret_cast<const uint2*>(
          tile.weights + i * tile.weight_stride + block * (kBlock / 4)));
      row.words.x = crumbs.x;
      row.words.y = crumbs.y;
    } else {
      row.words = __ldg(reinterpret_cast<const uint4*>(
          tile.weights + i * tile.weight_stride + block * (kBlock / 2)));
    }
    if constexpr (kCompact) {
      row.scale_code =
          static_cast<uint32_t>(
              __half_as_ushort(__ldg(tile.scale_max + i * tile.max_stride))) |
          (static_cast<uint32_t>(
               __ldg(tile.fractions + i * tile.scale_stride + block))
           << 16);
    } else {
      row.scale_code =
          __half_as_ushort(__ldg(tile.scales + i * tile.scale_stride + block));
    }
  }
  return row;
}

// A row as it is, read through bits of the sum of the row before it, which
// the caller clears with a mask of no bits that the compiler cannot know to
// be zero: the row's products then wait for that sum. The rows' sums are
// independent of each other, and left to itself the compiler interleaves
// them, so that every row's weights are read early and no row is done before
// all have arrived; in order, a row waits for its own weights alone.
__device__ __forceinline__ DownRow DownRowAfter(const DownRow& row,
                                                uint32_t after) {
  DownRow ordered = row;
  ordered.words.x ^= after;
  ordered.words.y ^= after;
  ordered.words.z ^= after;
  ordered.words.w ^= after;
  ordered.scale_code ^= after;
  return ordered;
}

// acc plus a row's products with the block's activations xv, columns 0 to 31
// in ascending order, a fused multiply-add each: AccumulateTileWithTid's sum
// of the row and block, bit for bit.
template <int kBits>
__device__ __forceinline__ float AccumulateDownRow(const uint4& words,
                                                   float scale, int centered,
                                                   const float xv[kBlock],
                                                   float acc) {
  if constexpr (kBits == 2) {
    // A weight is fmaf(q, mul, add).
    const float mul = CrumbMul(scale, centered);
    const float add = CrumbAdd(scale, centered);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      float q[8];
      DecodeCrumbs(BlockCrumbs(make_uint2(words.x, words.y), w), q);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = fmaf(xv[8 * w + j], fmaf(q[j], mul, add), acc);
      }
    }
  } else {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      float q[8];
      DecodeNibbles(BlockWord(words, w), q);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = fmaf(xv[8 * w + j], q[j] * scale, acc);
      }
    }
  }
  return acc;
}

// acc[i] += the dot product of the block's activations x[0..32) with row i's
// weights of input block `block`, for the tile's rows; rows past the tile
// keep their sums.
//
// AccumulateTileWithTid's block takes every row's products of columns 0 to 7,
// then of 8 to 15, and so on, so that no product is formed before every row's
// weights are in. This walk loads the block's activations once and finishes
// one row after the other, with the weights of the next kDownRowsAhead rows
// asked for: a row needs its own weights alone, so the rows that have arrived
// are done while the later ones are on their way. Both add a row's products
// in the same order. `no_bits` is zero, from a source the compiler cannot
// fold (DownRowAfter): the walk ties each row to the sum of the row before
// it.
template <int TileRows, bool kCompact, int kBits>
__device__ __forceinline__ void AccumulateDownBlock(const WeightTile& tile,
                                                    const float* x, int block,
                                                    int centered,
                                                    uint32_t no_bits,
                                                    float acc[TileRows]) {
  static_assert(kBits == 4 || (kBits == 2 && kCompact),
                "INT2 tiles carry compact scales");
  // The first rows' weights and the block's activations, then a row at a
  // time, another row's weights asked for as each row is taken.
  DownRow rows[TileRows];
#pragma unroll
  for (int i = 0; i < TileRows; ++i) {
    if (i < kDownRowsAhead) {
      rows[i] = LoadDownRow<kCompact, kBits>(tile, block, i);
    }
  }
  float xv[kBlock];
#pragma unroll
  for (int k = 0; k < kBlock / 4; ++k) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(x) + k);
    xv[4 * k] = v.x;
    xv[4 * k + 1] = v.y;
    xv[4 * k + 2] = v.z;
    xv[4 * k + 3] = v.w;
  }
  // The row before's sum with every bit cleared: what makes a row's weights
  // wait for that sum (DownRowAfter). The first row waits for none.
  uint32_t after = 0;
#pragma unroll
  for (int i = 0; i < TileRows; ++i) {
    const DownRow row = DownRowAfter(rows[i], after);
    acc[i] = AccumulateDownRow<kBits>(row.words,
                                      DownBlockScale<kCompact>(row.scale_code),
                                      centered, xv, acc[i]);
    after = __float_as_uint(acc[i]) & no_bits;
    if (i + kDownRowsAhead < TileRows) {
      rows[i + kDownRowsAhead] =
          LoadDownRow<kCompact, kBits>(tile, block, i + kDownRowsAhead);
    }
  }
}

// Gate activations of a gated feed-forward: act(gate) * up, with the tanh
// approximation (1) or the exact erf form (2) of GELU, or SiLU (3).
__device__ __forceinline__ float Gelu(float x, int gate) {
  if (gate == 3) {
    return x / (1.0f + __expf(-x));
  }
  if (gate == 1) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
  }
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

// Softcap helper: c * tanh(x / c) when c > 0, identity when c == 0.
__device__ __forceinline__ float Softcap(float x, float cap) {
  return cap > 0.0f ? cap * tanhf(x / cap) : x;
}

// Gated activation with optional softcaps (SiLU, gate == 3, when active):
//   cap(gate, gate_softcap) * sigmoid(gate) * cap(up, up_softcap)
// Notice sigmoid is evaluated on the uncapped gate value.
__device__ __forceinline__ float ActivateGateUp(float gate_val, float up_val,
                                                int gate, float gate_softcap,
                                                float up_softcap) {
  if (gate_softcap == 0.0f && up_softcap == 0.0f) {
    return Gelu(gate_val, gate) * up_val;
  }
  const float g_cap = Softcap(gate_val, gate_softcap);
  const float u_cap = Softcap(up_val, up_softcap);
  const float g_act = gate_softcap > 0.0f ? g_cap / (1.0f + __expf(-gate_val))
                                          : Gelu(gate_val, gate);
  return g_act * u_cap;
}

// --- A verify step's rows on the tensor cores --------------------------------
//
// Two or more activation rows (a verify step's) times tiles of kMmaTile
// weight rows by mma.sync m16n8k16 with BF16 operands and FP32 accumulation:
// the weight rows are the A operand, the activation rows the B operand's
// kMmaRows columns (columns past the rows in use are zero). Lane (g, c) =
// (lane / 4, lane % 4) holds word c (elements 8c to 8c + 7) of a block of
// weight rows g and g + 8 and of activation row g, and a block's MMAs take
// each lane's elements in pairs (0, 4), (1, 5) | (2, 6), (3, 7): the order
// of a block's 32 products differs from the elements' but is the same for
// both operands. A nibble is an exact BF16 integer, and a block's sum is
// multiplied by its scale in FP32 after its MMAs, as in AccumulateTile.
// Activations that are FP32 (an expert's hidden row) or reach the product
// through an FP32 multiply (a fused norm's scale) are split into a BF16 high
// part and a BF16 low part, each with its own MMAs, so that they keep 16 of
// their 24 bits instead of 8. What differs from AccumulateTile's arithmetic
// is the order of the FP32 sums (inside the tensor core, and a block's sum
// before its scale) and those activations' remaining rounding.
constexpr int kMmaTile = 16;   // weight rows of an MMA tile
constexpr int kMmaRows = 8;    // activation rows of an MMA
constexpr int kMmaUnroll = 4;  // consecutive input blocks a warp loads at once

__device__ __forceinline__ void MmaBf16(float d[4], const uint32_t a[4],
                                        uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The nibbles of a weight word as BF16 pairs of exact integers, pair j
// holding nibbles j (low half) and j + 4. 0x4300 is BF16 128.0, whose
// mantissa's lowest bit is 1: the nibble plus 8 (its sign bit flipped) in
// the mantissa gives 136 + nibble, and subtracting 136 the nibble.
__device__ __forceinline__ void NibblePairs(uint32_t word, uint32_t pairs[4]) {
  const __nv_bfloat162 bias = __floats2bfloat162_rn(136.0f, 136.0f);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t bits = ((word >> (4 * j)) & 0x000f000fu) ^ 0x43084308u;
    const __nv_bfloat162 value =
        __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&bits), bias);
    pairs[j] = *reinterpret_cast<const uint32_t*>(&value);
  }
}

// Eight INT2 crumbs in half `half` (0: bytes 0..1, 1: bytes 2..3) of `word` as
// BF16 pairs of exact integers, pair j holding crumbs j (low half) and j + 4:
// two's-complement q, or with `centered` 2q + 1. The per-launch constants are
// mask = 0x00030003u << centered, flip = centered ? 0x43054305u : 0x43024302u,
// and bias = BF16 pair of (centered ? 132.0f : 130.0f).
__device__ __forceinline__ void CrumbPairs(uint32_t word, int half,
                                           int centered, uint32_t mask,
                                           uint32_t flip, __nv_bfloat162 bias,
                                           uint32_t pairs[4]) {
  // Bytes {b0, 0, b1, 0} of the half: crumb j at bits 2j, j + 4 at 16 + 2j.
  const uint32_t wide =
      __byte_perm(word, 0u, half != 0 ? 0x4342u : 0x4140u) << centered;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t bits = ((wide >> (2 * j)) & mask) ^ flip;
    const __nv_bfloat162 value =
        __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&bits), bias);
    pairs[j] = *reinterpret_cast<const uint32_t*>(&value);
  }
}

// FP32 values as BF16 pairs: the high parts (rounded to nearest) and the
// remainders' (lo).
__device__ __forceinline__ void SplitPair(float a, float b, uint32_t& hi,
                                          uint32_t& lo) {
  const __nv_bfloat162 high = __floats2bfloat162_rn(a, b);
  const float2 back = __bfloat1622float2(high);
  const __nv_bfloat162 low = __floats2bfloat162_rn(a - back.x, b - back.y);
  hi = *reinterpret_cast<const uint32_t*>(&high);
  lo = *reinterpret_cast<const uint32_t*>(&low);
}

// A lane's B operand for one block: elements 8c to 8c + 7 of its activation
// row as the pairs (0, 4), (1, 5), (2, 6), (3, 7), high parts in hi and,
// for FP32 values, low parts in lo.
struct ActivationFragment {
  uint32_t hi[4];
  uint32_t lo[4];
};

// The fragment from raw values `x` (eight, as four float pairs) times
// `scale` (or not).
__device__ __forceinline__ void SplitFragment(const float2 x[4],
                                              const float2* scale,
                                              ActivationFragment& f) {
  float v[8];
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    v[2 * n] = scale != nullptr ? x[n].x * scale[n].x : x[n].x;
    v[2 * n + 1] = scale != nullptr ? x[n].y * scale[n].y : x[n].y;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) SplitPair(v[j], v[j + 4], f.hi[j], f.lo[j]);
}

// Whether the activations of type T take low parts: FP32 rows, or BF16 rows
// with a fused norm.
template <typename T, bool kNorm>
constexpr bool kSplitActivations = !std::is_same_v<T, __nv_bfloat16> || kNorm;

// The block scale of a tile row (row < tile.valid_rows).
template <bool kCompact>
__device__ __forceinline__ float RowScale(const WeightTile& tile, int row,
                                          int block, float row_max) {
  if constexpr (kCompact) {
    return row_max * (1.0f / 255.0f) *
           static_cast<float>(
               __ldg(tile.fractions + row * tile.scale_stride + block));
  } else {
    return __half2float(tile.scales[row * tile.scale_stride + block]);
  }
}

// ldmatrix.x4: lanes 8j to 8j + 7 pass the addresses of the eight 16-byte
// rows of matrix j, and lane (g, c) receives word c of row g of each.
__device__ __forceinline__ void LoadMatrixX4(uint32_t r[4],
                                             const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(address));
}

// A warp's staging of a group's weights: for each tile and half h, eight
// rows (g + 8h) of kMmaUnroll 16-byte blocks, a row's blocks XOR-swizzled by
// its index so that the lanes' 16-byte stores and ldmatrix's row reads each
// fall in distinct banks.
template <int kTiles>
struct MmaStage {
  uint4 chunks[kTiles][2][8][kMmaUnroll];
};
static_assert(kMmaUnroll == 4, "the swizzle permutes four blocks of a row");

__device__ __forceinline__ int SwizzledBlock(int row, int block) {
  return block ^ ((row >> 1) & 3);
}

// Lane (g, c)'s block of a group starting at b0: its weights and scale. With
// kBits == 2, the block's 8 bytes (uint2 v) stage as (v.x, v.x, v.y, v.y) so
// lane (g, c) receives its 8 columns in half (c & 1) of the word ldmatrix
// delivers.
template <int kTiles, bool kCompact, int kBits>
__device__ __forceinline__ void LoadMmaChunk(
    const WeightTile (&tiles)[kTiles], const float (&row_max)[kTiles][2],
    int blocks, int b0, int g, int c, uint4 (&chunk)[kTiles][2],
    float (&scale)[kTiles][2]) {
  const int b = b0 + c;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = g + 8 * h;
      chunk[t][h] = make_uint4(0, 0, 0, 0);
      scale[t][h] = 0.0f;
      if (b < blocks && r < tiles[t].valid_rows) {
        if constexpr (kBits == 2) {
          const uint2 v = __ldg(reinterpret_cast<const uint2*>(
              tiles[t].weights + r * tiles[t].weight_stride +
              b * (kBlock / 4)));
          chunk[t][h] = make_uint4(v.x, v.x, v.y, v.y);
        } else {
          chunk[t][h] = __ldg(reinterpret_cast<const uint4*>(
              tiles[t].weights + r * tiles[t].weight_stride +
              b * (kBlock / 2)));
        }
        scale[t][h] = RowScale<kCompact>(tiles[t], r, b, row_max[t][h]);
      }
    }
  }
}

// Accumulates, for activation rows 0 to count - 1 of `act` and kTiles weight
// tiles of kMmaTile rows, the sums over the input blocks of the groups of
// kMmaUnroll consecutive blocks first, first + step, ...: lane (g, c) adds to
// acc[t] the values of tile t's rows g (acc[t][0], [1]) and g + 8 ([2], [3])
// for activation rows 2c ([0], [2]) and 2c + 1 ([1], [3]), the MMA
// accumulator's layout. A group's weights are read a whole block per lane
// (lane (g, c) block c of rows g and g + 8, as the one-row kernel reads them)
// and reach the MMA's layout through `stage` and ldmatrix; the next group's
// are in flight while a group multiplies. With kNorm the activations are
// multiplied by norm_scale on the way in and the lane's sum of squares of its
// raw values of row g goes to *squares (each of a row's values is one lane's
// of one block). With kPreSplit the rows are split already (act.lo): the
// same fragments as SplitFragment's, read instead of computed. With kBits 2
// the tiles hold INT2 crumbs (8 bytes per block and row, compact scales, no
// fused norm), decoded to the exact BF16 integers of the widened nibbles.
template <typename T, int kTiles, bool kCompact, bool kNorm,
          bool kPreSplit = false, int kBits = 4>
__device__ __forceinline__ void AccumulateMma(const WeightTile (&tiles)[kTiles],
                                              const ActivationRows<T>& act,
                                              int count, int input_size,
                                              int first, int step,
                                              MmaStage<kTiles>& stage,
                                              float acc[kTiles][4],
                                              const float* norm_scale,
                                              float* squares,
                                              int centered = 0) {
  static_assert(!kPreSplit || (std::is_same_v<T, __nv_bfloat16> && !kNorm),
                "split rows are BF16 high and low parts, normed already");
  static_assert(kBits == 4 || (kBits == 2 && kCompact && !kNorm),
                "INT2 MMA tiles carry compact scales without a fused norm");
  constexpr bool kSplit = kSplitActivations<T, kNorm> || kPreSplit;
  const int lane = threadIdx.x % kWarpSize;
  const int g = lane / 4;
  const int c = lane % 4;
  const int blocks = input_size / kBlock;
  const T* row = g < count ? act.Row(g) : nullptr;
  const __nv_bfloat16* row_lo = nullptr;
  if constexpr (kPreSplit) {
    if (row != nullptr) row_lo = act.lo + (row - act.base);
  }
  float row_max[kTiles][2] = {};
  if constexpr (kCompact) {
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (g + 8 * h < tiles[t].valid_rows) {
          row_max[t][h] = __half2float(
              __ldg(tiles[t].scale_max + (g + 8 * h) * tiles[t].max_stride));
        }
      }
    }
  }
  const uint32_t crumb_mask = 0x00030003u << centered;
  const uint32_t crumb_flip = centered != 0 ? 0x43054305u : 0x43024302u;
  const __nv_bfloat162 crumb_bias =
      centered != 0 ? __floats2bfloat162_rn(132.0f, 132.0f)
                    : __floats2bfloat162_rn(130.0f, 130.0f);
  int b0 = first * kMmaUnroll;
  uint4 chunk[kTiles][2];
  float scale[kTiles][2];
  if (b0 < blocks) {
    LoadMmaChunk<kTiles, kCompact, kBits>(tiles, row_max, blocks, b0, g, c,
                                          chunk, scale);
  }
  for (; b0 < blocks; b0 += step * kMmaUnroll) {
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        stage.chunks[t][h][g][SwizzledBlock(g, c)] = chunk[t][h];
      }
    }
    // The group's scales of rows g and g + 8, block by block, from the
    // quad's lanes.
    float scales[kMmaUnroll][kTiles][2];
#pragma unroll
    for (int u = 0; u < kMmaUnroll; ++u) {
#pragma unroll
      for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          scales[u][t][h] = __shfl_sync(kFullWarpMask, scale[t][h],
                                        (lane & ~3) | u);
        }
      }
    }
    const int next = b0 + step * kMmaUnroll;
    if (next < blocks) {
      LoadMmaChunk<kTiles, kCompact, kBits>(tiles, row_max, blocks, next, g, c,
                                            chunk, scale);
    }
    __syncwarp();
    uint32_t words[kTiles][2][kMmaUnroll];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = lane % 8;
        LoadMatrixX4(words[t][h],
                     &stage.chunks[t][h][m][SwizzledBlock(m, lane / 8)]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < kMmaUnroll; ++u) {
      const int b = b0 + u;
      if (b >= blocks) break;
      ActivationFragment x = {};
      if (row != nullptr) {
        const T* values = row + b * kBlock + 8 * c;
        if constexpr (!kSplit || kPreSplit) {
          const uint4 bits = __ldg(reinterpret_cast<const uint4*>(values));
          x.hi[0] = __byte_perm(bits.x, bits.z, 0x5410);
          x.hi[1] = __byte_perm(bits.x, bits.z, 0x7632);
          x.hi[2] = __byte_perm(bits.y, bits.w, 0x5410);
          x.hi[3] = __byte_perm(bits.y, bits.w, 0x7632);
          if constexpr (kPreSplit) {
            const uint4 low = __ldg(
                reinterpret_cast<const uint4*>(row_lo + b * kBlock + 8 * c));
            x.lo[0] = __byte_perm(low.x, low.z, 0x5410);
            x.lo[1] = __byte_perm(low.x, low.z, 0x7632);
            x.lo[2] = __byte_perm(low.y, low.w, 0x5410);
            x.lo[3] = __byte_perm(low.y, low.w, 0x7632);
          }
        } else {
          float2 raw[4];
          LoadPairs<T>(values, raw);
          if constexpr (kNorm) {
            float2 norm[4];
            LoadPairs<float>(norm_scale + b * kBlock + 8 * c, norm);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              *squares = fmaf(raw[n].x, raw[n].x, *squares);
              *squares = fmaf(raw[n].y, raw[n].y, *squares);
            }
            SplitFragment(raw, norm, x);
          } else {
            SplitFragment(raw, nullptr, x);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < kTiles; ++t) {
        uint32_t lo[4];
        uint32_t hi[4];
        if constexpr (kBits == 2) {
          CrumbPairs(words[t][0][u], c & 1, centered, crumb_mask, crumb_flip,
                     crumb_bias, lo);
          CrumbPairs(words[t][1][u], c & 1, centered, crumb_mask, crumb_flip,
                     crumb_bias, hi);
        } else {
          NibblePairs(words[t][0][u], lo);
          NibblePairs(words[t][1][u], hi);
        }
        const uint32_t a0[4] = {lo[0], hi[0], lo[1], hi[1]};
        const uint32_t a1[4] = {lo[2], hi[2], lo[3], hi[3]};
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        MmaBf16(d, a0, x.hi[0], x.hi[1]);
        MmaBf16(d, a1, x.hi[2], x.hi[3]);
        if constexpr (kSplit) {
          MmaBf16(d, a0, x.lo[0], x.lo[1]);
          MmaBf16(d, a1, x.lo[2], x.lo[3]);
        }
        acc[t][0] = fmaf(d[0], scales[u][t][0], acc[t][0]);
        acc[t][1] = fmaf(d[1], scales[u][t][0], acc[t][1]);
        acc[t][2] = fmaf(d[2], scales[u][t][1], acc[t][2]);
        acc[t][3] = fmaf(d[3], scales[u][t][1], acc[t][3]);
      }
    }
  }
}

}  // namespace litert::nvidia::int4_block

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT4_BLOCK_GEMV_CUH_
