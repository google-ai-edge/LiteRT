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

// FP16 tensor-core GEMM of BF16 activation rows with signed INT8 per-channel
// row-major weights [output_size, input_size] and BF16 per-channel scales.
//
// Reuses LiteRtNvidiaLaunchGemmScaleRowsNormed (subbyte_gemm.cu) to scale each
// activation row by a power of two into (-1, 1) as FP16 in 128-row tiles,
// stages raw INT8 weights into shared memory with a 3-stage cp.async pipeline,
// converts INT8 pairs exactly to FP16 in registers, and accumulates in FP16
// over 128 input dims (|sum| <= 128 * 128 = 16,384 < 65,504) before flushing
// to FP32.
//
// The work of a launch is its tiles, each over its blocks of 128 input dims.
// The launch shares it between its blocks in one of three ways:
//   - A 2-D grid with one tile per block. LITERT_NVIDIA_INT8_GEMM_STREAM=0
//     keeps the grids.
//   - More tiles than multiprocessors: one block per multiprocessor walks its
//     share of whole tiles and keeps its copies running from one tile to the
//     next. LITERT_NVIDIA_INT8_GEMM_STREAM_K=0 keeps whole tiles per block and
//     turns Stream-K off.
//   - Stream-K, the default, for tiles that fill at most two thirds of the
//     multiprocessors. A tile's blocks of 128 input dims go to several blocks,
//     each stores the FP32 sums of its part to the workspace, and a second
//     launch adds the parts of a tile in the order of the input dims.
// Every way multiplies the same FP16 products in the same order within a block
// of 128 input dims. The first two also add the FP32 sums of those blocks in
// one order, so their outputs are bit-identical for every tile size. Stream-K
// adds the same FP32 sums in another grouping: a sum whose FP32 additions
// round can differ from the 2-D grids' sum (typically by at most one BF16
// step, or more under cancellation). LITERT_NVIDIA_INT8_GEMM_STREAM_K=0 turns
// it off when bit-identical outputs are needed. On an RTX 4090 it took 4.5 ms
// off the 63 ms of a 1,024-token prefill chunk of Qwen 4 35B-A3B, and whole
// tiles took 0.9 ms off.

#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

constexpr int kBlockRows = 128;  // ScaleRowsKernel's tile height
constexpr int kChunk = 64;       // input dims staged per pipeline stage
constexpr int kSlices = kChunk / 16;
constexpr int kStages = 3;
// Padded shared-memory row strides avoid bank conflicts on ldmatrix (FP16
// activations) and per-lane uint16_t loads (INT8 weights) while keeping every
// 16-byte cp.async destination 16-byte aligned.
constexpr int kRowBytes = kChunk * 2 + 16;    // 144 B
constexpr int kWeightRowBytes = kChunk + 16;  // 80 B
// The most blocks of a Stream-K launch. The workspace has room for the parts
// of that many (LiteRtNvidiaInt8WeightGemmPartBytes).
constexpr uint32_t kMaxStreamBlocks = 176;

// A block that multiplies kTileRows activation rows by kTileCols weight rows
// with kThreads threads, kWarpRows by kWarpCols warps. A warp multiplies
// kWarpRowGroups groups of 16 activation rows by kWarpColGroups groups of 8
// weight rows. With kExtra the tile has one more group of 8 weight rows past
// the kMainCols of the warps' own groups: warp column c of each warp row
// multiplies its row group c by it, so the warps share the group evenly.
template <int kTileRowsOf, int kTileColsOf, int kThreadsOf, int kWarpRowsOf,
          int kWarpColsOf, int kMinBlocksOf>
struct TileLayout {
  static constexpr int kTileRows = kTileRowsOf;
  static constexpr int kTileCols = kTileColsOf;
  static constexpr int kThreads = kThreadsOf;
  static constexpr int kWarpRows = kWarpRowsOf;
  static constexpr int kWarpCols = kWarpColsOf;
  static constexpr int kMinBlocks = kMinBlocksOf;
  static constexpr int kWarpRowGroups = (kTileRows / kWarpRows) / 16;
  static constexpr int kWarpColGroups = (kTileCols / kWarpCols) / 8;
  static constexpr int kMainCols = kWarpCols * kWarpColGroups * 8;
  static constexpr bool kExtra = kTileCols != kMainCols;
  // A stage of the copy pipeline: a chunk of the activation rows, then of the
  // weight rows.
  static constexpr size_t kActivationStageBytes =
      static_cast<size_t>(kTileRows) * kRowBytes;
  static constexpr size_t kStageBytes =
      kActivationStageBytes + static_cast<size_t>(kTileCols) * kWeightRowBytes;
  static constexpr size_t kSharedBytes = kStages * kStageBytes;
  // The float4 vectors of the FP32 sums of a tile: one per thread and pair of
  // a row group and a column group, then one per thread for the extra group.
  static constexpr int kPartVectors =
      (kWarpRowGroups * kWarpColGroups + (kExtra ? 1 : 0)) * kThreads;

  static_assert(kBlockRows % kTileRows == 0, "Tile rows must divide 128");
  static_assert(kWarpRows * kWarpCols * 32 == kThreads,
                "Warp grid must match block threads");
  static_assert(kTileRows % (kWarpRows * 16) == 0,
                "Warp row span must be a multiple of 16");
  static_assert(!kExtra ||
                    (kTileCols == kMainCols + 8 && kWarpRowGroups == kWarpCols),
                "The extra group is 8 weight rows, one row group per warp");
};

using SmallTile = TileLayout<64, 64, 128, 2, 2, 2>;    // 43,008 B shared
using LargeTile = TileLayout<128, 128, 256, 2, 4, 1>;  // 86,016 B shared
using WideTile = TileLayout<128, 136, 256, 2, 4, 1>;   // 87,936 B shared

__device__ __forceinline__ void Mma(uint32_t& d0, uint32_t& d1, uint32_t a0,
                                    uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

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

__device__ __forceinline__ void CopyAsync16(void* shared_pointer,
                                            const void* global_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(address), "l"(global_pointer)
               : "memory");
}

__device__ __forceinline__ void CopyAsync16Ahead(void* shared_pointer,
                                                 const void* global_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
               :
               : "r"(address), "l"(global_pointer)
               : "memory");
}

__device__ __forceinline__ void CommitAsync() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void WaitAsync() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void WaitAsyncButOne() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ float2 UnpackHalves(uint32_t word) {
  return __half22float2(*reinterpret_cast<const __half2*>(&word));
}

// Converts two signed INT8 values packed in `pair` into two exact FP16 values:
// 1024 + (uint8(b) ^ 0x80) - 1152 == int8(b) for every b in [-128, 127].
__device__ __forceinline__ uint32_t Int8PairToHalf2(uint16_t pair) {
  const uint32_t spread =
      __byte_perm(static_cast<uint32_t>(pair), 0u, 0x4140u);
  const uint32_t bits = spread ^ 0x64806480u;
  const __half2 bias =
      __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
  const __half2 value =
      __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
  return *reinterpret_cast<const uint32_t*>(&value);
}

// Scales FP32 sums by the channel scales and the inverse row scales, and
// stores them as BF16. acc[rg][cg][{0, 1}] are row row0 + 16 rg + g and
// channels col0 + 8 cg + 2 t + {0, 1}; acc[rg][cg][{2, 3}] are row
// row0 + 16 rg + g + 8. Channels past the last one are not stored.
template <int kRowGroups, int kColGroups>
__device__ __forceinline__ void StoreSums(
    const float (&acc)[kRowGroups][kColGroups][4], int row0, int64_t col0,
    int g, int t, const __nv_bfloat16* __restrict__ scales,
    const float* __restrict__ row_scale, int output_size,
    __nv_bfloat16* __restrict__ output) {
#pragma unroll
  for (int rg = 0; rg < kRowGroups; ++rg) {
    const int row = row0 + rg * 16 + g;
    const float unscale_lo = 1.0f / row_scale[row];
    const float unscale_hi = 1.0f / row_scale[row + 8];
    __nv_bfloat16* out_lo = output + static_cast<size_t>(row) * output_size;
    __nv_bfloat16* out_hi = out_lo + static_cast<size_t>(8) * output_size;
#pragma unroll
    for (int cg = 0; cg < kColGroups; ++cg) {
      const int64_t n = col0 + cg * 8 + 2 * t;
      if (n >= output_size) continue;
      const float2 scale = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162*>(scales + n));
      *reinterpret_cast<__nv_bfloat162*>(out_lo + n) = __floats2bfloat162_rn(
          acc[rg][cg][0] * scale.x * unscale_lo,
          acc[rg][cg][1] * scale.y * unscale_lo);
      *reinterpret_cast<__nv_bfloat162*>(out_hi + n) = __floats2bfloat162_rn(
          acc[rg][cg][2] * scale.x * unscale_hi,
          acc[rg][cg][3] * scale.y * unscale_hi);
    }
  }
}

// Dense per-channel INT8-weight FP16 tensor-core GEMM. A block walks a range
// of the launch's work, the pairs (tile, block of 128 input dims) in the order
// tile * tile_blocks + block, with tile = column tile * row tiles + row tile.
// It keeps its copies two chunks ahead across the tiles of its range, so only
// its first tile waits for memory.
//   stream_blocks == 0: the grid is (row tiles, column tiles), and a block
//     multiplies its own tile.
//   stream_blocks > 0: the grid is stream_blocks blocks. Block c takes the
//     pairs [c * units / stream_blocks, (c + 1) * units / stream_blocks) *
//     granule of the units = pairs / granule. With granule == tile_blocks a
//     block takes whole tiles. With granule == 1 (Stream-K) the blocks of 128
//     input dims of a tile may go to several blocks: each stores the FP32 sums
//     of its part to `parts`, and Int8WeightGemmFixupKernel adds the parts.
// Every tile size executes identical m16n8k16 slices and 128-dim FP32 flushes
// in the same order, so a tile that one block multiplies whole gets
// bit-identical outputs from every instantiation.
template <typename Tile>
__global__ void __launch_bounds__(Tile::kThreads, Tile::kMinBlocks)
    Int8WeightGemmKernel(const __half* __restrict__ activation,
                         const uint8_t* __restrict__ weights,
                         const __nv_bfloat16* __restrict__ scales,
                         const float* __restrict__ row_scale, int rows,
                         int input_size, int output_size,
                         __nv_bfloat16* __restrict__ output,
                         float* __restrict__ parts, uint32_t stream_blocks,
                         uint32_t granule) {
  constexpr int kTileRows = Tile::kTileRows;
  constexpr int kTileCols = Tile::kTileCols;
  constexpr int kThreads = Tile::kThreads;
  constexpr int kWarpCols = Tile::kWarpCols;
  constexpr int kWarpRowGroups = Tile::kWarpRowGroups;
  constexpr int kWarpColGroups = Tile::kWarpColGroups;
  constexpr int kMainCols = Tile::kMainCols;
  constexpr bool kExtra = Tile::kExtra;
  constexpr size_t kActivationStageBytes = Tile::kActivationStageBytes;
  constexpr size_t kStageBytes = Tile::kStageBytes;
  constexpr int kActVecsPerRow = kChunk / 8;
  constexpr int kActRowStep = kThreads / kActVecsPerRow;
  constexpr int kActIters = kTileRows / kActRowStep;
  constexpr int kWeightVecsPerRow = kChunk / 16;
  constexpr int kWeightRowStep = kThreads / kWeightVecsPerRow;
  constexpr int kWeightIters = kMainCols / kWeightRowStep;
  // The threads that copy the extra group's weight rows.
  constexpr int kExtraVectors = (kTileCols - kMainCols) * kWeightVecsPerRow;

  static_assert(kTileRows % kActRowStep == 0,
                "Activation copy rows must tile evenly");
  static_assert(kMainCols % kWeightRowStep == 0,
                "Weight copy rows must tile evenly");

  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int chunks = input_size / kChunk;
  const uint64_t tile_blocks = (static_cast<uint64_t>(chunks) + 1) / 2;
  const uint64_t row_tiles = static_cast<uint64_t>(rows / kTileRows);

  // The block's pairs [first, last), computed in 64 bits so large grids
  // never wrap into the partial-tile path.
  uint64_t first;
  uint64_t last;
  if (stream_blocks == 0) {
    first = (static_cast<uint64_t>(blockIdx.x) +
             static_cast<uint64_t>(blockIdx.y) * row_tiles) *
            tile_blocks;
    last = first + tile_blocks;
  } else {
    const uint64_t col_tiles =
        (static_cast<uint64_t>(output_size) + kTileCols - 1) / kTileCols;
    const uint64_t units = row_tiles * col_tiles * (tile_blocks / granule);
    first = (static_cast<uint64_t>(blockIdx.x) * units / stream_blocks) *
            granule;
    last = ((static_cast<uint64_t>(blockIdx.x) + 1ull) * units /
            stream_blocks) *
           granule;
    if (first >= last) return;
  }
  // The chunk past the block's last one of `tile`.
  auto piece_end = [&](uint64_t tile_idx) -> int {
    const uint64_t remaining = last - tile_idx * tile_blocks;
    const uint64_t stop = remaining < tile_blocks ? remaining : tile_blocks;
    const uint64_t end_chunk = 2 * stop;
    return end_chunk < static_cast<uint64_t>(chunks)
               ? static_cast<int>(end_chunk)
               : chunks;
  };

  const int act_row = tid / kActVecsPerRow;
  const int act_vec = tid % kActVecsPerRow;
  unsigned char* activation_dst = smem + act_row * kRowBytes + act_vec * 16;
  const int w_row = tid / kWeightVecsPerRow;
  const int w_vec = tid % kWeightVecsPerRow;
  unsigned char* weight_dst = smem + kActivationStageBytes +
                              w_row * kWeightRowBytes + w_vec * 16;

  // Where the thread's vectors of chunk 0 of a tile start: one of each of
  // kActIters activation rows and kWeightIters weight rows, and with kExtra
  // one of the extra group's rows (threads below kExtraVectors). Channels past
  // the last one read the last one; their products are not stored.
  struct Sources {
    const __half* activation;
    const uint8_t* weights[kWeightIters + 1];
  };
  auto aim = [&](uint64_t tile_idx, Sources& sources) {
    const int m0 = static_cast<int>(tile_idx % row_tiles) * kTileRows;
    const int64_t n0 = static_cast<int64_t>(tile_idx / row_tiles) * kTileCols;
    sources.activation =
        activation +
        static_cast<size_t>(m0 / kBlockRows) * kBlockRows * input_size +
        static_cast<size_t>(m0 % kBlockRows + act_row) * kChunk + act_vec * 8;
#pragma unroll
    for (int j = 0; j < kWeightIters + (kExtra ? 1 : 0); ++j) {
      const int64_t raw_channel = n0 + w_row + j * kWeightRowStep;
      const int64_t max_channel = static_cast<int64_t>(output_size - 1);
      const size_t channel = static_cast<size_t>(
          raw_channel < max_channel ? raw_channel : max_channel);
      sources.weights[j] =
          weights + channel * static_cast<size_t>(input_size) + w_vec * 16;
    }
  };
  auto copy_chunk = [&](const Sources& sources, int chunk, int stage) {
#pragma unroll
    for (int j = 0; j < kActIters; ++j) {
      CopyAsync16(activation_dst + stage * kStageBytes +
                      j * kActRowStep * kRowBytes,
                  sources.activation +
                      static_cast<size_t>(chunk) * kBlockRows * kChunk +
                      j * kActRowStep * kChunk);
    }
#pragma unroll
    for (int j = 0; j < kWeightIters; ++j) {
      CopyAsync16Ahead(weight_dst + stage * kStageBytes +
                           j * kWeightRowStep * kWeightRowBytes,
                       sources.weights[j] + static_cast<size_t>(chunk) * kChunk);
    }
    if (kExtra && tid < kExtraVectors) {
      CopyAsync16Ahead(
          weight_dst + stage * kStageBytes + kMainCols * kWeightRowBytes,
          sources.weights[kWeightIters] + static_cast<size_t>(chunk) * kChunk);
    }
  };

  // The tile that is multiplied, the block's chunks [c0, c1) of it, and its
  // sources.
  uint64_t tile = first / tile_blocks;
  const uint64_t first_tile = tile;
  int c0 = 2 * static_cast<int>(first - tile * tile_blocks);
  int c1 = piece_end(tile);
  Sources sources;
  aim(tile, sources);
  // Copies chunk `chunk` of the tile, or past the block's last chunk of it the
  // chunk that follows in the block's range, if any.
  auto copy_ahead = [&](int chunk, int stage) {
    if (chunk < c1) {
      copy_chunk(sources, chunk, stage);
      return;
    }
    chunk -= c1;
    for (uint64_t later = tile + 1; later * tile_blocks < last; ++later) {
      const int length = piece_end(later);
      if (chunk < length) {
        Sources later_sources;
        aim(later, later_sources);
        copy_chunk(later_sources, chunk, stage);
        return;
      }
      chunk -= length;
    }
  };

  const int warp_row = (warp / kWarpCols) * (kTileRows / Tile::kWarpRows);
  const int warp_col = (warp % kWarpCols) * (kMainCols / kWarpCols);
  // The row group that the warp multiplies by the extra group.
  [[maybe_unused]] const int extra_row = warp_row + (warp % kWarpCols) * 16;
  const unsigned char* activation_lane =
      smem + (warp_row + (lane & 7) + ((lane >> 3) & 1) * 8) * kRowBytes +
      (lane >> 4) * 16;
  const unsigned char* weight_lane = smem + kActivationStageBytes +
                                     (warp_col + g) * kWeightRowBytes + 2 * t;

  float acc[kWarpRowGroups][kWarpColGroups][4];
  uint32_t sums[kWarpRowGroups][kWarpColGroups][2];
  [[maybe_unused]] float extra_acc[1][1][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}}};
  [[maybe_unused]] uint32_t extra_sums[2] = {0, 0};
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      acc[rg][cg][0] = acc[rg][cg][1] = acc[rg][cg][2] = acc[rg][cg][3] = 0.0f;
      sums[rg][cg][0] = sums[rg][cg][1] = 0;
    }
  }

  struct Operands {
    uint32_t a[kWarpRowGroups][4] = {};
    uint32_t b[kWarpColGroups][2] = {};
    uint32_t extra_a[4] = {};
    uint32_t extra_b[2] = {};
  };
  auto load_operands = [&](int stage, int slice, Operands& operands) {
    const unsigned char* a_slice =
        activation_lane + stage * kStageBytes + slice * 32;
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
      LoadMatrixX4(operands.a[rg][0], operands.a[rg][1], operands.a[rg][2],
                   operands.a[rg][3], a_slice + rg * 16 * kRowBytes);
    }
    const unsigned char* b_slice =
        weight_lane + stage * kStageBytes + slice * 16;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const unsigned char* row_ptr = b_slice + cg * 8 * kWeightRowBytes;
      operands.b[cg][0] =
          Int8PairToHalf2(*reinterpret_cast<const uint16_t*>(row_ptr));
      operands.b[cg][1] =
          Int8PairToHalf2(*reinterpret_cast<const uint16_t*>(row_ptr + 8));
    }
    if constexpr (kExtra) {
      LoadMatrixX4(operands.extra_a[0], operands.extra_a[1],
                   operands.extra_a[2], operands.extra_a[3],
                   a_slice + (extra_row - warp_row) * kRowBytes);
      const unsigned char* row_ptr =
          b_slice + (kMainCols - warp_col) * kWeightRowBytes;
      operands.extra_b[0] =
          Int8PairToHalf2(*reinterpret_cast<const uint16_t*>(row_ptr));
      operands.extra_b[1] =
          Int8PairToHalf2(*reinterpret_cast<const uint16_t*>(row_ptr + 8));
    }
  };

  copy_ahead(c0, 0);
  CommitAsync();
  copy_ahead(c0 + 1, 1);
  CommitAsync();
  WaitAsyncButOne();
  __syncthreads();

  int stage = 0;
  while (true) {
    for (int chunk = c0; chunk < c1; ++chunk) {
      copy_ahead(chunk + 2, stage == 0 ? 2 : stage - 1);
      CommitAsync();
      Operands operands;
      load_operands(stage, 0, operands);
#pragma unroll
      for (int slice = 0; slice < kSlices; ++slice) {
        Operands next;
        if (slice + 1 < kSlices) {
          load_operands(stage, slice + 1, next);
        }
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
#pragma unroll
          for (int rg = 0; rg < kWarpRowGroups; ++rg) {
            Mma(sums[rg][cg][0], sums[rg][cg][1], operands.a[rg][0],
                operands.a[rg][1], operands.a[rg][2], operands.a[rg][3],
                operands.b[cg][0], operands.b[cg][1]);
          }
        }
        if constexpr (kExtra) {
          Mma(extra_sums[0], extra_sums[1], operands.extra_a[0],
              operands.extra_a[1], operands.extra_a[2], operands.extra_a[3],
              operands.extra_b[0], operands.extra_b[1]);
        }
        if (slice + 1 < kSlices) {
          operands = next;
        }
      }
      // Flush FP16 partial sums to FP32 every two chunks (128 input dims).
      if ((chunk & 1) != 0 || chunk + 1 == c1) {
#pragma unroll
        for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
          for (int cg = 0; cg < kWarpColGroups; ++cg) {
            const float2 lo = UnpackHalves(sums[rg][cg][0]);
            const float2 hi = UnpackHalves(sums[rg][cg][1]);
            acc[rg][cg][0] += lo.x;
            acc[rg][cg][1] += lo.y;
            acc[rg][cg][2] += hi.x;
            acc[rg][cg][3] += hi.y;
            sums[rg][cg][0] = sums[rg][cg][1] = 0;
          }
        }
        if constexpr (kExtra) {
          const float2 lo = UnpackHalves(extra_sums[0]);
          const float2 hi = UnpackHalves(extra_sums[1]);
          extra_acc[0][0][0] += lo.x;
          extra_acc[0][0][1] += lo.y;
          extra_acc[0][0][2] += hi.x;
          extra_acc[0][0][3] += hi.y;
          extra_sums[0] = extra_sums[1] = 0;
        }
      }
      WaitAsyncButOne();
      __syncthreads();
      stage = stage == kStages - 1 ? 0 : stage + 1;
    }

    // The block's chunks of the tile are multiplied: store the tile, or the
    // sums of a part of it.
    const int m0 = static_cast<int>(tile % row_tiles) * kTileRows;
    const int64_t n0 = static_cast<int64_t>(tile / row_tiles) * kTileCols;
    if (c0 == 0 && c1 == chunks) {
      StoreSums<kWarpRowGroups, kWarpColGroups>(
          acc, m0 + warp_row, n0 + warp_col, g, t, scales, row_scale,
          output_size, output);
      if constexpr (kExtra) {
        StoreSums<1, 1>(extra_acc, m0 + extra_row, n0 + kMainCols, g, t,
                        scales, row_scale, output_size, output);
      }
    } else {
      // The block's first tile goes to slot blockIdx.x. A later tile, which
      // the block starts and another block ends, goes to slot stream_blocks +
      // tile. A slot holds vector rg * kWarpColGroups + cg of every thread,
      // the threads of a vector adjacent, then the extra group's vectors.
      const size_t slot = tile == first_tile
                              ? static_cast<size_t>(blockIdx.x)
                              : static_cast<size_t>(stream_blocks) +
                                    static_cast<size_t>(tile);
      float4* part = reinterpret_cast<float4*>(parts) +
                     slot * Tile::kPartVectors + tid;
#pragma unroll
      for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          if (n0 + warp_col + cg * 8 + 2 * t >= output_size) {
            continue;
          }
          part[(rg * kWarpColGroups + cg) * kThreads] =
              make_float4(acc[rg][cg][0], acc[rg][cg][1], acc[rg][cg][2],
                          acc[rg][cg][3]);
        }
      }
      if constexpr (kExtra) {
        if (n0 + kMainCols + 2 * t < output_size) {
          part[kWarpRowGroups * kWarpColGroups * kThreads] =
              make_float4(extra_acc[0][0][0], extra_acc[0][0][1],
                          extra_acc[0][0][2], extra_acc[0][0][3]);
        }
      }
    }
    ++tile;
    if (tile * tile_blocks >= last) break;
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        acc[rg][cg][0] = acc[rg][cg][1] = acc[rg][cg][2] = acc[rg][cg][3] =
            0.0f;
      }
    }
    if constexpr (kExtra) {
      extra_acc[0][0][0] = extra_acc[0][0][1] = extra_acc[0][0][2] =
          extra_acc[0][0][3] = 0.0f;
    }
    c0 = 0;
    c1 = piece_end(tile);
    aim(tile, sources);
  }
  WaitAsync();
}

// Adds the parts of the tiles that a Stream-K launch of Int8WeightGemmKernel
// split between blocks, each tile's in the order of its input dims, and
// stores the tiles. Every block of that launch has a pair. Block b is row
// group b % kWarpRowGroups of warp (b / kWarpRowGroups) % (kThreads / 32) of
// tile b / (kWarpRowGroups * kThreads / 32); its threads are those of the
// GEMM's warp.
template <typename Tile>
__global__ void __launch_bounds__(32)
    Int8WeightGemmFixupKernel(const float* __restrict__ parts,
                              const __nv_bfloat16* __restrict__ scales,
                              const float* __restrict__ row_scale, int rows,
                              int input_size, int output_size,
                              __nv_bfloat16* __restrict__ output,
                              uint32_t stream_blocks) {
  constexpr int kThreads = Tile::kThreads;
  constexpr int kWarps = kThreads / 32;
  constexpr int kWarpCols = Tile::kWarpCols;
  constexpr int kWarpRowGroups = Tile::kWarpRowGroups;
  constexpr int kWarpColGroups = Tile::kWarpColGroups;
  const int rg = blockIdx.x % kWarpRowGroups;
  const int warp = (blockIdx.x / kWarpRowGroups) % kWarps;
  const uint32_t tile = blockIdx.x / (kWarpRowGroups * kWarps);
  const int lane = threadIdx.x;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint64_t tile_blocks =
      (static_cast<uint64_t>(input_size / kChunk) + 1) / 2;
  const uint64_t row_tiles = static_cast<uint64_t>(rows / Tile::kTileRows);
  const uint64_t col_tiles =
      (static_cast<uint64_t>(output_size) + Tile::kTileCols - 1) /
      Tile::kTileCols;
  const uint64_t pairs = row_tiles * col_tiles * tile_blocks;
  // The block of the GEMM that pair `pair` went to: the last one whose first
  // pair is at or before it.
  auto owner = [&](uint64_t pair) -> uint32_t {
    return static_cast<uint32_t>(((pair + 1) * stream_blocks + pairs - 1) /
                                 pairs) -
           1;
  };
  const uint64_t tile_first = static_cast<uint64_t>(tile) * tile_blocks;
  const uint32_t opener = owner(tile_first);
  const uint32_t closer = owner(tile_first + tile_blocks - 1);
  if (opener == closer) return;  // one block multiplied the tile whole
  // The opener's part is in its own slot when it starts with this tile.
  const uint64_t opener_first =
      static_cast<uint64_t>(opener) * pairs / stream_blocks;
  const size_t opener_slot =
      opener_first == tile_first ? opener : stream_blocks + tile;
  const int m0 = static_cast<int>(tile % row_tiles) * Tile::kTileRows;
  const int64_t n0 = static_cast<int64_t>(tile / row_tiles) * Tile::kTileCols;
  const int row0 =
      m0 + (warp / kWarpCols) * (Tile::kTileRows / Tile::kWarpRows) + rg * 16;
  const int64_t col0 =
      n0 + (warp % kWarpCols) * (Tile::kMainCols / kWarpCols);
  // Vector `vector` of the thread in `slot`.
  auto part = [&](size_t slot, int vector) -> float4 {
    return reinterpret_cast<const float4*>(
        parts)[slot * Tile::kPartVectors + vector * kThreads + warp * 32 + lane];
  };

  float acc[1][kWarpColGroups][4] = {};
#pragma unroll
  for (int cg = 0; cg < kWarpColGroups; ++cg) {
    if (col0 + cg * 8 + 2 * t >= output_size) continue;
    const float4 v = part(opener_slot, rg * kWarpColGroups + cg);
    acc[0][cg][0] = v.x;
    acc[0][cg][1] = v.y;
    acc[0][cg][2] = v.z;
    acc[0][cg][3] = v.w;
  }
  for (uint32_t c = opener + 1; c <= closer; ++c) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      if (col0 + cg * 8 + 2 * t >= output_size) continue;
      const float4 v = part(c, rg * kWarpColGroups + cg);
      acc[0][cg][0] += v.x;
      acc[0][cg][1] += v.y;
      acc[0][cg][2] += v.z;
      acc[0][cg][3] += v.w;
    }
  }
  StoreSums<1, kWarpColGroups>(acc, row0, col0, g, t, scales, row_scale,
                               output_size, output);
  if constexpr (Tile::kExtra) {
    // The warp's row group of the extra group is its warp column's.
    if (rg != warp % kWarpCols || n0 + Tile::kMainCols + 2 * t >= output_size) {
      return;
    }
    constexpr int kExtraVector = kWarpRowGroups * kWarpColGroups;
    const float4 v = part(opener_slot, kExtraVector);
    float extra_acc[1][1][4] = {{{v.x, v.y, v.z, v.w}}};
    for (uint32_t c = opener + 1; c <= closer; ++c) {
      const float4 w = part(c, kExtraVector);
      extra_acc[0][0][0] += w.x;
      extra_acc[0][0][1] += w.y;
      extra_acc[0][0][2] += w.z;
      extra_acc[0][0][3] += w.w;
    }
    StoreSums<1, 1>(extra_acc, row0, n0 + Tile::kMainCols, g, t, scales,
                    row_scale, output_size, output);
  }
}

size_t ScaleBytes(int rows) {
  return (static_cast<size_t>(rows) * sizeof(float) + 255) / 256 * 256;
}

// How the launch's own choice shares the tiles between the blocks.
enum StreamMode : int {
  // The 2-D grids alone: the small tile when the large one has fewer blocks
  // than the device has multiprocessors.
  kStreamGrids = 0,
  // Stream-K where it pays, whole tiles per block otherwise.
  kStreamSplit = 1,
  // Whole tiles per block: the outputs of the grids, bit for bit.
  kStreamTiles = 2,
};

std::atomic<int> stream_override{-1};

// Stream-K where it pays and whole tiles per block otherwise;
// LITERT_NVIDIA_INT8_GEMM_STREAM=0 keeps the 2-D grids and
// LITERT_NVIDIA_INT8_GEMM_STREAM_K=0 keeps whole tiles per block. Read once
// per process.
int StreamModeOfProcess() {
  const int forced = stream_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced;
  }
  static const int from_environment = [] {
    const char* stream = std::getenv("LITERT_NVIDIA_INT8_GEMM_STREAM");
    if (stream != nullptr && std::strcmp(stream, "0") == 0) {
      return static_cast<int>(kStreamGrids);
    }
    const char* split = std::getenv("LITERT_NVIDIA_INT8_GEMM_STREAM_K");
    return static_cast<int>(split != nullptr && std::strcmp(split, "0") == 0
                                ? kStreamTiles
                                : kStreamSplit);
  }();
  return from_environment;
}

template <typename Tile>
uint64_t Tiles(const LiteRtNvidiaGemmShape& shape) {
  return static_cast<uint64_t>(shape.rows / Tile::kTileRows) *
         ((static_cast<uint64_t>(shape.output_size) + Tile::kTileCols - 1) /
          Tile::kTileCols);
}

// The blocks of 128 input dims of a tile; the last one holds a single chunk
// when the chunks are odd.
uint32_t TileBlocks(const LiteRtNvidiaGemmShape& shape) {
  return static_cast<uint32_t>(
      (static_cast<uint64_t>(shape.input_size / kChunk) + 1) / 2);
}

// Whether the wide tile covers the channels with fewer column tiles than the
// large one: a few channels past a multiple of 128 then cost a group of 8
// weight rows, not a column tile.
bool WideTileHelps(const LiteRtNvidiaGemmShape& shape) {
  const uint64_t out = static_cast<uint64_t>(shape.output_size);
  return (out + WideTile::kTileCols - 1) / WideTile::kTileCols <
         (out + LargeTile::kTileCols - 1) / LargeTile::kTileCols;
}

// The bytes of the parts of a Stream-K launch of `blocks` blocks: a slot per
// block and one per tile.
template <typename Tile>
size_t PartBytes(const LiteRtNvidiaGemmShape& shape, uint32_t blocks) {
  const uint64_t tiles = Tiles<Tile>(shape);
  const uint64_t slot_bytes =
      static_cast<uint64_t>(Tile::kPartVectors) * sizeof(float4);
  if (tiles > std::numeric_limits<size_t>::max() / slot_bytes - blocks) {
    return std::numeric_limits<size_t>::max();
  }
  return static_cast<size_t>((static_cast<uint64_t>(blocks) + tiles) *
                             slot_bytes);
}

// Whether Stream-K pays with at most `blocks` blocks: the tiles leave a third
// of the blocks idle, and a tile has input dims to share.
template <typename Tile>
bool StreamKPays(const LiteRtNvidiaGemmShape& shape, uint32_t blocks) {
  return TileBlocks(shape) >= 2 &&
         Tiles<Tile>(shape) <= (static_cast<uint64_t>(blocks) * 2) / 3;
}

constexpr int kMaxCachedDevices = 64;

cudaError_t EnsureDeviceConfigured(int& multiprocessors) {
  static std::atomic<int> cached_sms[kMaxCachedDevices] = {};
  int device = -1;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  const bool cacheable = device >= 0 && device < kMaxCachedDevices;
  if (cacheable) {
    const int sms = cached_sms[device].load(std::memory_order_acquire);
    if (sms > 0) {
      multiprocessors = sms;
      return cudaSuccess;
    }
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  status = cudaFuncSetAttribute(Int8WeightGemmKernel<LargeTile>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(LargeTile::kSharedBytes));
  if (status == cudaSuccess) {
    status = cudaFuncSetAttribute(Int8WeightGemmKernel<WideTile>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(WideTile::kSharedBytes));
  }
  if (status == cudaSuccess) {
    status = cudaFuncSetAttribute(Int8WeightGemmKernel<SmallTile>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(SmallTile::kSharedBytes));
  }
  int sms = 0;
  if (status == cudaSuccess) {
    status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                    device);
  }
  if (swapped) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (status != cudaSuccess) return status;
  if (cacheable && sms > 0) {
    cached_sms[device].store(sms, std::memory_order_release);
  }
  multiprocessors = sms;
  return cudaSuccess;
}

// The operands of a launch after the activation pre-pass.
struct Product {
  const LiteRtNvidiaGemmShape* shape;
  const __half* scaled;
  const uint8_t* weights;
  const __nv_bfloat16* scales;
  const float* row_scale;
  __nv_bfloat16* output;
  float* parts;
  cudaStream_t stream;
};

// Validates CUDA grid bounds and 64-bit tile/pair indexing before launch.
template <typename Tile>
bool CanLaunch(const LiteRtNvidiaGemmShape& shape, uint32_t stream_blocks,
               bool split) {
  const uint64_t row_tiles =
      static_cast<uint64_t>(shape.rows / Tile::kTileRows);
  const uint64_t col_tiles =
      (static_cast<uint64_t>(shape.output_size) + Tile::kTileCols - 1) /
      Tile::kTileCols;
  if (col_tiles >
      static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) /
          Tile::kTileCols) {
    return false;
  }
  const uint64_t total_tiles = row_tiles * col_tiles;
  const uint64_t tile_blocks = TileBlocks(shape);
  if (total_tiles == 0 || tile_blocks == 0 ||
      total_tiles > (std::numeric_limits<uint64_t>::max() - tile_blocks) /
                        tile_blocks) {
    return false;
  }
  const uint64_t pairs = total_tiles * tile_blocks;
  if (stream_blocks == 0) {
    return row_tiles <= 2147483647ull && col_tiles <= 65535ull;
  }
  const uint64_t units = split ? pairs : total_tiles;
  const uint64_t blocks =
      static_cast<uint64_t>(stream_blocks) > units ? units : stream_blocks;
  if (blocks == 0 || blocks > 2147483647ull ||
      units > std::numeric_limits<uint64_t>::max() / blocks) {
    return false;
  }
  if (split) {
    const uint64_t fixup_blocks_per_tile =
        static_cast<uint64_t>(Tile::kThreads / 32) * Tile::kWarpRowGroups;
    if (total_tiles > 2147483647ull / fixup_blocks_per_tile ||
        pairs > (std::numeric_limits<uint64_t>::max() - blocks) / (blocks + 1)) {
      return false;
    }
  }
  return true;
}

// stream_blocks == 0: the 2-D grid. Otherwise that many blocks walk the tiles,
// whole ones or with `split` parts of them (Stream-K, with its fixup launch).
// Every block gets work: at most one block per tile, or with `split` per block
// of 128 input dims.
template <typename Tile>
cudaError_t Launch(const Product& product, uint32_t stream_blocks, bool split) {
  const LiteRtNvidiaGemmShape& shape = *product.shape;
  if (!CanLaunch<Tile>(shape, stream_blocks, split)) {
    return cudaErrorInvalidValue;
  }
  const uint64_t row_tiles =
      static_cast<uint64_t>(shape.rows / Tile::kTileRows);
  const uint64_t col_tiles =
      (static_cast<uint64_t>(shape.output_size) + Tile::kTileCols - 1) /
      Tile::kTileCols;
  const uint64_t total_tiles = row_tiles * col_tiles;
  const uint64_t tile_blocks = TileBlocks(shape);
  const uint64_t units = total_tiles * (split ? tile_blocks : 1);
  if (stream_blocks > units) {
    stream_blocks = static_cast<uint32_t>(units);
  }
  const dim3 grid =
      stream_blocks == 0
          ? dim3(static_cast<uint32_t>(row_tiles),
                 static_cast<uint32_t>(col_tiles))
          : dim3(stream_blocks);
  Int8WeightGemmKernel<Tile>
      <<<grid, Tile::kThreads, Tile::kSharedBytes, product.stream>>>(
          product.scaled, product.weights, product.scales, product.row_scale,
          shape.rows, shape.input_size, shape.output_size, product.output,
          product.parts, stream_blocks,
          split ? 1u : static_cast<uint32_t>(tile_blocks));
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  // Stream-K splits tiles of 128 activation rows alone.
  if constexpr (Tile::kTileRows == kBlockRows) {
    if (stream_blocks != 0 && split) {
      const uint32_t fixup_blocks = static_cast<uint32_t>(
          total_tiles * (Tile::kThreads / 32) * Tile::kWarpRowGroups);
      Int8WeightGemmFixupKernel<Tile><<<fixup_blocks, 32, 0, product.stream>>>(
          product.parts, product.scales, product.row_scale, shape.rows,
          shape.input_size, shape.output_size, product.output, stream_blocks);
      status = cudaGetLastError();
    }
  }
  return status;
}

// Resolves automatic tile, block count, and Stream-K choice for `shape`.
void ResolveAutoLaunch(const LiteRtNvidiaGemmShape& shape, int multiprocessors,
                       bool allow_split, int32_t& tile_size,
                       uint32_t& stream_blocks, bool& split) {
  const uint32_t sms =
      multiprocessors > 0 ? static_cast<uint32_t>(multiprocessors) : 0u;
  const uint64_t tiles = Tiles<LargeTile>(shape);
  const int mode = StreamModeOfProcess();
  if (mode == kStreamGrids || sms == 0) {
    tile_size = tiles < sms ? 64 : 128;
    stream_blocks = 0;
    split = false;
    return;
  }
  if (mode == kStreamSplit && allow_split) {
    const uint32_t blocks = sms < kMaxStreamBlocks ? sms : kMaxStreamBlocks;
    if (WideTileHelps(shape)) {
      if (StreamKPays<WideTile>(shape, blocks)) {
        tile_size = 136;
        stream_blocks = blocks;
        split = true;
        return;
      }
    } else if (StreamKPays<LargeTile>(shape, blocks)) {
      tile_size = 128;
      stream_blocks = blocks;
      split = true;
      return;
    }
  }
  // No split of the input dims. More tiles than multiprocessors: a block per
  // multiprocessor walks its share of the large tiles.
  if (tiles > sms) {
    tile_size = 128;
    stream_blocks = sms;
    split = false;
    return;
  }
  // The small tile when all its blocks run at once, two per multiprocessor:
  // a multiprocessor then runs four warps or eight where the large grid would
  // leave half the multiprocessors idle. With more small blocks than that,
  // the ones that wait cost more than the idle multiprocessors of the large
  // grid (61 against 48 us for 80 large tiles on 128 multiprocessors).
  if (tiles <= sms / 2) {
    tile_size = 64;
    stream_blocks = 0;
    split = false;
    return;
  }
  tile_size = 128;
  stream_blocks = 0;
  split = false;
}

cudaError_t LaunchBf16Int8GemmImpl(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    int32_t tile_size, int32_t stream_blocks, int32_t split_k, bool allow_split,
    cudaStream_t stream) {
  if (!LiteRtNvidiaSubbyteGemmSupports(shape) || shape->weight_bits != 8 ||
      activation == nullptr || weights == nullptr || scales == nullptr ||
      output == nullptr || workspace == nullptr ||
      (norm_scale != nullptr && norm_eps < 0.0f) ||
      (tile_size != 0 && tile_size != 64 && tile_size != 128 &&
       tile_size != 136) ||
      stream_blocks < 0 ||
      (tile_size == 0 && (stream_blocks != 0 || split_k != 0)) ||
      (split_k != 0 && (stream_blocks == 0 || tile_size == 64))) {
    return cudaErrorInvalidValue;
  }
  if (split_k != 0) {
    // The parts must fit the workspace, and a block must have a pair.
    const size_t part_bytes =
        tile_size == 136
            ? PartBytes<WideTile>(*shape, static_cast<uint32_t>(stream_blocks))
            : PartBytes<LargeTile>(*shape,
                                   static_cast<uint32_t>(stream_blocks));
    const size_t limit = LiteRtNvidiaInt8WeightGemmPartBytes(shape);
    if (limit == 0 || part_bytes > limit) {
      return cudaErrorInvalidValue;
    }
  }
  int multiprocessors = 0;
  cudaError_t status = EnsureDeviceConfigured(multiprocessors);
  if (status != cudaSuccess) return status;

  int32_t resolved_tile = tile_size;
  uint32_t resolved_blocks = static_cast<uint32_t>(stream_blocks);
  bool resolved_split = split_k != 0;
  if (resolved_tile == 0) {
    ResolveAutoLaunch(*shape, multiprocessors, allow_split, resolved_tile,
                      resolved_blocks, resolved_split);
  }
  const bool valid =
      resolved_tile == 64
          ? CanLaunch<SmallTile>(*shape, resolved_blocks, false)
          : (resolved_tile == 136
                 ? CanLaunch<WideTile>(*shape, resolved_blocks, resolved_split)
                 : CanLaunch<LargeTile>(*shape, resolved_blocks,
                                        resolved_split));
  if (!valid) {
    return cudaErrorInvalidValue;
  }

  float* row_scale = static_cast<float*>(workspace);
  void* scaled = static_cast<char*>(workspace) + ScaleBytes(shape->rows);
  status = LiteRtNvidiaLaunchGemmScaleRowsNormed(
      activation, nullptr, shape->rows, shape->input_size, norm_scale, norm_eps,
      norm_multiplier, row_scale, scaled, stream);
  if (status != cudaSuccess) return status;

  // The parts of a Stream-K launch follow the scaled rows.
  const Product product = {
      shape,
      static_cast<const __half*>(scaled),
      weights,
      static_cast<const __nv_bfloat16*>(scales),
      row_scale,
      static_cast<__nv_bfloat16*>(output),
      reinterpret_cast<float*>(static_cast<char*>(scaled) +
                               static_cast<size_t>(shape->rows) *
                                   shape->input_size * sizeof(__half)),
      stream};
  switch (resolved_tile) {
    case 64:
      return Launch<SmallTile>(product, resolved_blocks, false);
    case 128:
      return Launch<LargeTile>(product, resolved_blocks, resolved_split);
    case 136:
      return Launch<WideTile>(product, resolved_blocks, resolved_split);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

extern "C" bool LiteRtNvidiaInt8WeightGemmAvailable() {
  int device = 0;
  int major = 0;
  int shared_memory = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                device) == cudaSuccess &&
         cudaDeviceGetAttribute(&shared_memory,
                                cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                device) == cudaSuccess &&
         major >= 8 &&
         static_cast<size_t>(shared_memory) >= WideTile::kSharedBytes;
}

extern "C" size_t LiteRtNvidiaInt8WeightGemmPartBytes(
    const LiteRtNvidiaGemmShape* shape) {
  if (!LiteRtNvidiaSubbyteGemmSupports(shape) || shape->weight_bits != 8) {
    return 0;
  }
  // The tile that ResolveAutoLaunch splits, on a device with kMaxStreamBlocks
  // multiprocessors or more: fewer blocks need less.
  if (WideTileHelps(*shape)) {
    return StreamKPays<WideTile>(*shape, kMaxStreamBlocks)
               ? PartBytes<WideTile>(*shape, kMaxStreamBlocks)
               : 0;
  }
  return StreamKPays<LargeTile>(*shape, kMaxStreamBlocks)
             ? PartBytes<LargeTile>(*shape, kMaxStreamBlocks)
             : 0;
}

extern "C" size_t LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(
    int32_t min_rows, const LiteRtNvidiaGemmShape* max_shape) {
  if (max_shape == nullptr || max_shape->weight_bits != 8 ||
      max_shape->rows < kBlockRows) {
    return 0;
  }
  const int32_t max_valid = (max_shape->rows / kBlockRows) * kBlockRows;
  const int32_t clamped_min = min_rows < kBlockRows ? kBlockRows : min_rows;
  const int64_t min_valid =
      ((static_cast<int64_t>(clamped_min) + kBlockRows - 1) / kBlockRows) *
      kBlockRows;
  if (min_valid > max_valid) {
    return 0;
  }
  LiteRtNvidiaGemmShape top = *max_shape;
  top.rows = max_valid;
  if (!LiteRtNvidiaSubbyteGemmSupports(&top)) {
    return 0;
  }
  size_t best = LiteRtNvidiaSubbyteGemmWorkspaceBytes(&top);
  // Workspace size is increasing in rows within the Stream-K regime and again
  // above it, so the maximum over [min_valid, max_valid] is reached either at
  // max_valid or at the largest row count in range where Stream-K still pays.
  const uint64_t tile_cols = WideTileHelps(top)
                                 ? static_cast<uint64_t>(WideTile::kTileCols)
                                 : static_cast<uint64_t>(LargeTile::kTileCols);
  const uint64_t col_tiles =
      (static_cast<uint64_t>(top.output_size) + tile_cols - 1) / tile_cols;
  const uint64_t max_split_row_tiles =
      (static_cast<uint64_t>(kMaxStreamBlocks) * 2 / 3) / col_tiles;
  const uint64_t top_row_tiles = static_cast<uint64_t>(max_valid / kBlockRows);
  const uint64_t split_row_tiles =
      top_row_tiles < max_split_row_tiles ? top_row_tiles : max_split_row_tiles;
  const int64_t split_rows = static_cast<int64_t>(split_row_tiles) * kBlockRows;
  if (split_rows >= min_valid && split_rows > 0) {
    LiteRtNvidiaGemmShape split_shape = top;
    split_shape.rows = static_cast<int32_t>(split_rows);
    const size_t split_bytes =
        LiteRtNvidiaSubbyteGemmWorkspaceBytes(&split_shape);
    if (split_bytes > best) {
      best = split_bytes;
    }
  }
  return best;
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    int32_t tile_size, int32_t stream_blocks, int32_t split_k,
    cudaStream_t stream) {
  return LaunchBf16Int8GemmImpl(shape, activation, norm_scale, norm_eps,
                                norm_multiplier, weights, scales, output,
                                workspace, tile_size, stream_blocks, split_k,
                                /*allow_split=*/true, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    int32_t tile_size, cudaStream_t stream) {
  if (tile_size != 0 && tile_size != 64 && tile_size != 128) {
    return cudaErrorInvalidValue;
  }
  return LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks(
      shape, activation, norm_scale, norm_eps, norm_multiplier, weights, scales,
      output, workspace, tile_size, /*stream_blocks=*/0, /*split_k=*/0, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormed(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
      shape, activation, norm_scale, norm_eps, norm_multiplier, weights, scales,
      output, workspace, /*tile_size=*/0, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormedNoSplit(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream) {
  return LaunchBf16Int8GemmImpl(shape, activation, norm_scale, norm_eps,
                                norm_multiplier, weights, scales, output,
                                workspace, /*tile_size=*/0, /*stream_blocks=*/0,
                                /*split_k=*/0, /*allow_split=*/false, stream);
}

extern "C" void LiteRtNvidiaSetInt8WeightGemmStream(int32_t mode) {
  stream_override.store(mode < 0 || mode > kStreamTiles ? -1 : mode,
                        std::memory_order_relaxed);
}
