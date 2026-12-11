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

// The prefill rotated-linear GEMM group (rotated_linear_gemm.h): exact int32
// products of the keys' int8 codes with raw INT2, INT4 or INT8 weights on the
// int8 tensor cores, and the batched GEMV group's FP32 epilogue.
//
// A prep launch turns a key's rows of integers a = q - zp (BF16, in
// [-255, 255], a row spanning at most 255) into int8 codes a + c with the
// row's offset c = -128 - min(0, min a), laid out by row tile and chunk of
// 128 input dims so that a block of the GEMM reads contiguous tiles. The GEMM
// is subbyte_gemm_int8.cu's block (128 activation rows by 128 weight rows,
// three stages of operands copied ahead of the tensor cores) without its
// float domain: the sums stay int32 over the whole input (at most
// 128 * 128 * 8192 = 2^27 in magnitude), the row's offset times the channel's
// code sum comes off them, and two FP32 multiplications, the centered members'
// fused add and one rounding give the output, written where its member's
// columns are in the (possibly shared) output rows.

#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

namespace litert::nvidia::rotated_linear_gemm {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kBlockRows = kLiteRtNvidiaRotatedLinearGemmTileRows;
constexpr int kBlockCols = 128;  // weight rows (channels) of a block
// The codes' layout: [row tile][chunk of kLayoutChunk dims][row of the tile].
constexpr int kLayoutChunk = 128;
// The prologue stores a rotated key's codes in this layout itself
// (LiteRtNvidiaLaunchRotatedLinearPrologueCodes).
static_assert(kBlockRows == kLiteRtNvidiaRotatedLinearCodesTileRows,
              "the prologue's codes tiles are the GEMM's row tiles");
static_assert(kLayoutChunk == kLiteRtNvidiaRotatedLinearCodesChunk,
              "the prologue's codes chunks are the GEMM's");
constexpr int kLegacyStages = 3;
constexpr int kWarpRowGroups = 4;  // 16 rows each: a warp owns 64 rows
constexpr int kWarpColGroups = 4;  // 8 channels each: 32 channels
constexpr int kMaxMembers = kLiteRtNvidiaRotatedLinearGemmMaxMembers;
constexpr int kMaxKeys = kLiteRtNvidiaRotatedLinearGemmMaxKeys;
// The keys of one pipeline call (their descriptors sit on the stack).
constexpr int kMaxPipelineKeys = kLiteRtNvidiaRotatedLinearPrefillMaxKeys;

// The stages of a block by weight width: the input dims a stage holds (INT8
// weights are as wide as the activations, and three stages of 128 dims of
// both would not fit a block's shared memory), their int8 MMA slices of 32
// dims, and the bytes of the staged rows, padded by 16 so that ldmatrix reads
// without bank conflicts.
template <int kBits, int kStageDimsArg = (kBits == 8 ? 64 : 128),
          int kStagesArg = kLegacyStages>
struct Geometry {
  static constexpr int kStageDims = kStageDimsArg;
  static constexpr int kStages = kStagesArg;
  static constexpr int kSlices = kStageDims / 32;
  static constexpr int kActivationRowBytes = kStageDims + 16;
  static constexpr int kActivationStageBytes =
      kBlockRows * kActivationRowBytes;
  static constexpr int kPackedBytes = kStageDims * kBits / 8;
  static constexpr int kPackedRowBytes = kPackedBytes + 16;
  static constexpr int kPackedStageBytes = kBlockCols * kPackedRowBytes;
  static constexpr int kSharedBytes =
      kStages * (kActivationStageBytes + kPackedStageBytes);
};

// 2-CTA/SM stage geometries fitting <= 49,152 B/block so two blocks fit a
// 100 KB SM alongside static shared memory and register budget <= 128/thread.
template <int kBits>
using TwoBlockGeometry =
    Geometry<kBits, kBits == 2 ? 128 : 64, kBits == 4 ? 3 : 2>;

static_assert(TwoBlockGeometry<2>::kSharedBytes == 49152,
              "INT2 2-CTA/SM geometry must be 49,152 B");
static_assert(TwoBlockGeometry<4>::kSharedBytes == 49152,
              "INT4 2-CTA/SM geometry must be 49,152 B");
static_assert(TwoBlockGeometry<8>::kSharedBytes == 40960,
              "INT8 2-CTA/SM geometry must be 40,960 B");

// Lean stage geometries (G1.5a): INT2/INT4 keep 128x3, INT8 moves to 128x2
// (73,728 B) so every activation and weight row of a stage is a full 128-byte
// line.
template <int kBits>
using LeanGeometry = Geometry<kBits, 128, kBits == 8 ? 2 : 3>;

static_assert(LeanGeometry<2>::kSharedBytes == 73728,
              "INT2 lean geometry must be 73,728 B");
static_assert(LeanGeometry<4>::kSharedBytes == 86016,
              "INT4 lean geometry must be 86,016 B");
static_assert(LeanGeometry<8>::kSharedBytes == 73728,
              "INT8 lean geometry must be 73,728 B");

// Whole-line weight ring geometry (G1.5b, INT2 and INT4): 3 activation stages
// of 128 dims (55,296 B) plus 2 weight stages of 128 bytes/row (36,864 B) =
// 92,160 B for both widths.
constexpr int kWholeLineActStages = 3;
constexpr int kWholeLineWeightStages = 2;
constexpr int kWholeLineActDims = 128;
constexpr int kWholeLineActRowBytes = kWholeLineActDims + 16;
constexpr int kWholeLineActStageBytes = kBlockRows * kWholeLineActRowBytes;
constexpr int kWholeLineWeightBytes = 128;
constexpr int kWholeLineWeightRowBytes = kWholeLineWeightBytes + 16;
constexpr int kWholeLineWeightStageBytes =
    kBlockCols * kWholeLineWeightRowBytes;
constexpr int kWholeLineSharedBytes =
    kWholeLineActStages * kWholeLineActStageBytes +
    kWholeLineWeightStages * kWholeLineWeightStageBytes;
static_assert(kWholeLineSharedBytes == 92160,
              "G1.5b whole-line geometry must be 92,160 B");
// INT2 72 KB, INT4 84 KB, INT8 60 KB: below the 99 KB a block can opt in to.
constexpr int kMaxSharedBytes =
    Geometry<4>::kSharedBytes > Geometry<2>::kSharedBytes
        ? (Geometry<4>::kSharedBytes > Geometry<8>::kSharedBytes
               ? Geometry<4>::kSharedBytes
               : Geometry<8>::kSharedBytes)
        : (Geometry<2>::kSharedBytes > Geometry<8>::kSharedBytes
               ? Geometry<2>::kSharedBytes
               : Geometry<8>::kSharedBytes);

int SharedBytes(int bit_width) {
  return bit_width == 2   ? Geometry<2>::kSharedBytes
         : bit_width == 4 ? Geometry<4>::kSharedBytes
                          : Geometry<8>::kSharedBytes;
}

int LeanSharedBytes(int bit_width) {
  return bit_width == 2   ? LeanGeometry<2>::kSharedBytes
         : bit_width == 4 ? LeanGeometry<4>::kSharedBytes
                          : LeanGeometry<8>::kSharedBytes;
}

__device__ __forceinline__ void MmaS8(int32_t& d0, int32_t& d1, int32_t& d2,
                                      int32_t& d3, uint32_t a0, uint32_t a1,
                                      uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void LoadMatrixX4(uint32_t& r0, uint32_t& r1,
                                             uint32_t& r2, uint32_t& r3,
                                             const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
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
__device__ __forceinline__ void CommitAsync() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void WaitAsyncButOne() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
__device__ __forceinline__ void WaitAsyncAll() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Four nibbles (a 16-bit word, nibble i = input dim i) widened to four int8
// bytes holding 16 times their two's-complement value: the nibble goes to
// the byte's high half, so its sign bit is the byte's. The sums are multiples
// of 16 and shift back exactly.
__device__ __forceinline__ uint32_t WidenNibbles(uint32_t x) {
  const uint32_t lo = (x << 4) & 0xF0F0u;  // nibbles 0, 2 -> bytes 0, 1
  const uint32_t hi = x & 0xF0F0u;         // nibbles 1, 3 -> bytes 0, 1
  uint32_t result;
  asm("prmt.b32 %0, %1, %2, 0x5140;\n" : "=r"(result) : "r"(lo), "r"(hi));
  return result;
}

// Four crumbs (a byte, crumb i = input dim i) widened to four int8 bytes
// holding their two's-complement values: 0, 1, 2, 3 -> 0, 1, -2, -1.
__device__ __forceinline__ uint32_t WidenCrumbs(uint32_t x) {
  const uint32_t spread =
      (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
  const uint32_t low = spread & 0x01010101u;
  const uint32_t high = (spread >> 1) & 0x01010101u;
  return low | (high * 0xFEu);
}

// A member of a GEMM launch: its key's codes and row values, its weights, and
// where its columns go.
struct GemmMemberArgs {
  const int8_t* codes;        // the key's int8 codes, tile layout
  const int32_t* row_offset;  // the key's [rows] offsets c
  const float* row_scale;     // [rows]
  const float* row_sum;       // [rows]; read only when centered
  const uint8_t* weights;
  const float* scales;
  const float* weight_sums;
  void* output;
  int32_t output_size;
  int32_t output_stride;
  int32_t output_offset;
  int32_t bit_width;
  int32_t centered;
  int32_t output_fp32;
  int32_t first_tile;          // member's first column tile of the launch
  int32_t scratch_first_tile;  // batch-wide first column tile in scratch
};

struct GemmArgs {
  GemmMemberArgs members[kMaxMembers];
  int32_t num_members;
  int32_t input_size;
};

struct GemmSplitKArgs {
  GemmArgs gemm;
  int32_t* scratch;
  int32_t rows;
  int32_t total_tiles;
  int32_t splits;
  int32_t reserved;
};

struct PrepArgs {
  const __nv_bfloat16* source[kMaxKeys];
  int8_t* codes[kMaxKeys];
  int32_t* row_offset[kMaxKeys];
  float* row_scale[kMaxKeys];
  float* row_sum[kMaxKeys];
  int32_t quantize[kMaxKeys];
  int32_t input_size;
  int32_t reserved;
};

__device__ __forceinline__ float Bf16BitsToFloat(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint2 LoadBf16x4(const uint16_t* row_ptr, int idx4,
                                            bool aligned8) {
  if (aligned8) {
    return __ldg(reinterpret_cast<const uint2*>(row_ptr) + idx4);
  }
  const uint16_t* p = row_ptr + (idx4 << 2);
  const uint32_t lo = static_cast<uint32_t>(__ldg(p)) |
                      (static_cast<uint32_t>(__ldg(p + 1)) << 16);
  const uint32_t hi = static_cast<uint32_t>(__ldg(p + 2)) |
                      (static_cast<uint32_t>(__ldg(p + 3)) << 16);
  return make_uint2(lo, hi);
}

__device__ __forceinline__ float4 UnpackBf16x4(uint2 packed) {
  return make_float4(Bf16BitsToFloat(static_cast<uint16_t>(packed.x & 0xFFFFu)),
                     Bf16BitsToFloat(static_cast<uint16_t>(packed.x >> 16)),
                     Bf16BitsToFloat(static_cast<uint16_t>(packed.y & 0xFFFFu)),
                     Bf16BitsToFloat(static_cast<uint16_t>(packed.y >> 16)));
}

__device__ __forceinline__ uint32_t PackInt8x4(int q0, int q1, int q2, int q3) {
  return (static_cast<uint32_t>(q0) & 0xFFu) |
         ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
         ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

// Rounds to nearest integer with ties to even, canonicalizing -0.0f to +0.0f
// to match rotated_linear_prologue.cu and the host reference bit-for-bit.
__device__ __forceinline__ float RoundHalfToEven(float value) {
  const float rounded = rintf(value);
  return rounded == 0.0f ? 0.0f : rounded;
}

__device__ __forceinline__ float ClampInt8(float value) {
  return fminf(fmaxf(value, -128.0f), 127.0f);
}

// grid (rows, keys of the launch), one block per row of a key. Both branches
// read each BF16 input row once in 8-byte quads (cached in registers) and write
// 4-byte packed int8 quads directly into [row_tile][k_chunk][128][128] layout.
//   quantize[key] == 0: `source` holds the prologue's integers a = q - zp
//     (BF16, in [-255, 255], a row spanning at most 255). Computes
//     c = -128 - min(0, min a) and stores int8 codes a + c.
//   quantize[key] != 0: unrotated key (d == 0); `source` holds raw BF16 x.
//     Quantizes x directly using the exact dynamic INT8 formula of
//     rotated_linear_prologue.cu (int2_gemv.cu) and a deterministic 256-thread
//     FP32 row_sum order, storing codes = q, row_offset = zp, row_scale, and
//     (when row_sum != nullptr) row_sum. Since a = q - zp,
//     sum_k q * code - zp * W = sum_k a * code holds identically.
template <int kMaxVecs>
__global__ void __launch_bounds__(kThreads)
    RotatedLinearGemmPrepKernel(PrepArgs args) {
  __shared__ int lowest_s[kWarps];
  __shared__ float min_s[kWarps];
  __shared__ float max_s[kWarps];
  __shared__ float sum_s[kWarps];
  const int key = blockIdx.y;
  const int row = blockIdx.x;
  const int input_size = args.input_size;
  const int total4 = input_size >> 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t tile = static_cast<size_t>(row) / kBlockRows;
  const size_t tile_row = static_cast<size_t>(row) % kBlockRows;
  uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
      args.codes[key] + tile * kBlockRows * input_size +
      tile_row * kLayoutChunk);
  const uint16_t* src_row = reinterpret_cast<const uint16_t*>(args.source[key]) +
                            static_cast<size_t>(row) * input_size;
  const bool aligned8 = (reinterpret_cast<uintptr_t>(src_row) & 7u) == 0u;
  uint2 cached[kMaxVecs];

  if (args.quantize[key] != 0) {
    const bool need_sum = (args.row_sum[key] != nullptr);
    float t_min = 0.0f;
    float t_max = 0.0f;
    float t_sum = 0.0f;
#pragma unroll
    for (int step = 0; step < kMaxVecs; ++step) {
      const int idx4 = tid + step * kThreads;
      if (idx4 < total4) {
        const uint2 raw = LoadBf16x4(src_row, idx4, aligned8);
        cached[step] = raw;
        const float4 v = UnpackBf16x4(raw);
        t_min = fminf(t_min, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        t_max = fmaxf(t_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        if (need_sum) {
          t_sum = __fadd_rn(
              __fadd_rn(__fadd_rn(__fadd_rn(t_sum, v.x), v.y), v.z), v.w);
        }
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      t_min = fminf(t_min, __shfl_down_sync(0xffffffffu, t_min, offset));
      t_max = fmaxf(t_max, __shfl_down_sync(0xffffffffu, t_max, offset));
      if (need_sum) {
        t_sum = __fadd_rn(t_sum, __shfl_down_sync(0xffffffffu, t_sum, offset));
      }
    }
    if (lane == 0) {
      min_s[warp] = t_min;
      max_s[warp] = t_max;
      if (need_sum) sum_s[warp] = t_sum;
    }
    __syncthreads();
    if (need_sum && tid == 0) {
      float total_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        total_sum = __fadd_rn(total_sum, sum_s[w]);
      }
      args.row_sum[key][row] = total_sum;
    }
    float rmin = 0.0f;
    float rmax = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      rmin = fminf(rmin, min_s[w]);
      rmax = fmaxf(rmax, max_s[w]);
    }
    const float range = __fsub_rn(rmax, rmin);
    const float scale = __fdiv_rn(range, 255.0f);
    const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
    const float zp = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
    if (tid == 0) {
      args.row_scale[key][row] = scale;
      args.row_offset[key][row] = static_cast<int32_t>(zp);
    }
#pragma unroll
    for (int step = 0; step < kMaxVecs; ++step) {
      const int idx4 = tid + step * kThreads;
      if (idx4 < total4) {
        const float4 v = UnpackBf16x4(cached[step]);
        const int q0 =
            static_cast<int>(ClampInt8(RoundHalfToEven(fmaf(v.x, inv, zp))));
        const int q1 =
            static_cast<int>(ClampInt8(RoundHalfToEven(fmaf(v.y, inv, zp))));
        const int q2 =
            static_cast<int>(ClampInt8(RoundHalfToEven(fmaf(v.z, inv, zp))));
        const int q3 =
            static_cast<int>(ClampInt8(RoundHalfToEven(fmaf(v.w, inv, zp))));
        const uint32_t u = static_cast<uint32_t>(idx4);
        out_u32[(static_cast<size_t>(u >> 5) << 12) + (u & 31u)] =
            PackInt8x4(q0, q1, q2, q3);
      }
    }
    return;
  }

  int lowest = 0;
#pragma unroll
  for (int step = 0; step < kMaxVecs; ++step) {
    const int idx4 = tid + step * kThreads;
    if (idx4 < total4) {
      const uint2 raw = LoadBf16x4(src_row, idx4, aligned8);
      cached[step] = raw;
      const float4 v = UnpackBf16x4(raw);
      lowest = min(lowest, min(min(__float2int_rn(v.x), __float2int_rn(v.y)),
                               min(__float2int_rn(v.z), __float2int_rn(v.w))));
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    lowest = min(lowest, __shfl_xor_sync(0xffffffffu, lowest, offset));
  }
  if (lane == 0) lowest_s[warp] = lowest;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kWarps; ++w) lowest = min(lowest, lowest_s[w]);
  lowest = max(lowest, -255);
  const int row_offset = -128 - lowest;
  if (tid == 0) args.row_offset[key][row] = row_offset;
#pragma unroll
  for (int step = 0; step < kMaxVecs; ++step) {
    const int idx4 = tid + step * kThreads;
    if (idx4 < total4) {
      const float4 v = UnpackBf16x4(cached[step]);
      const int c0 = min(max(__float2int_rn(v.x) + row_offset, -128), 127);
      const int c1 = min(max(__float2int_rn(v.y) + row_offset, -128), 127);
      const int c2 = min(max(__float2int_rn(v.z) + row_offset, -128), 127);
      const int c3 = min(max(__float2int_rn(v.w) + row_offset, -128), 127);
      const uint32_t u = static_cast<uint32_t>(idx4);
      out_u32[(static_cast<size_t>(u >> 5) << 12) + (u & 31u)] =
          PackInt8x4(c0, c1, c2, c3);
    }
  }
}

cudaError_t LaunchPrepBatch(const PrepArgs& args, int32_t rows, int32_t count,
                            cudaStream_t stream) {
  if (args.input_size <= 1024) {
    RotatedLinearGemmPrepKernel<1>
        <<<dim3(rows, count), kThreads, 0, stream>>>(args);
  } else if (args.input_size <= 2048) {
    RotatedLinearGemmPrepKernel<2>
        <<<dim3(rows, count), kThreads, 0, stream>>>(args);
  } else if (args.input_size <= 4096) {
    RotatedLinearGemmPrepKernel<4>
        <<<dim3(rows, count), kThreads, 0, stream>>>(args);
  } else {
    RotatedLinearGemmPrepKernel<8>
        <<<dim3(rows, count), kThreads, 0, stream>>>(args);
  }
  return cudaGetLastError();
}

// The block of one member's column tile `tile` and row tile blockIdx.x: 128
// activation rows by the 128 channels [128 * tile, 128 * tile + 128) of the
// member. Warp w: rows 64 (w / 4), channels 32 (w % 4). When kSplitK is true,
// multiplies the split's slice of stages and writes raw int32 sums to scratch.
template <int kBits, typename G = Geometry<kBits>, bool kSkipOobWeights = false,
          bool kSplitK = false>
__device__ __forceinline__ void GemmBlock(const GemmMemberArgs& member,
                                          int input_size, int tile,
                                          unsigned char* smem,
                                          int32_t* scratch = nullptr,
                                          int rows = 0, int total_tiles = 0,
                                          int splits = 1) {
  static_assert(G::kStages == 2 || G::kStages == 3,
                "GemmBlock supports 2-stage and 3-stage pipelines");
  unsigned char* activation_s = smem;
  unsigned char* packed_s = smem + G::kStages * G::kActivationStageBytes;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = blockIdx.x * kBlockRows;
  const int n0 = tile * kBlockCols;
  const int output_size = member.output_size;
  const int total_stages = input_size / G::kStageDims;
  const int stage_begin =
      kSplitK ? (static_cast<int>(blockIdx.z) * total_stages) / splits : 0;
  const int stage_end =
      kSplitK ? ((static_cast<int>(blockIdx.z) + 1) * total_stages) / splits
              : total_stages;
  const int stages = stage_end - stage_begin;
  const int warp_row = (warp / 4) * 64;
  const int warp_col = (warp % 4) * 32;
  // The warp's column groups (8 channels each) that hold a channel of the
  // member: the others, past the last tile's channels, are not multiplied.
  const int channels_left = output_size - n0 - warp_col;
  const int active_groups =
      channels_left <= 0 ? 0 : min((channels_left + 7) / 8, kWarpColGroups);

  // The copies of a stage: its 128 activation rows of kStageDims bytes, and
  // the 128 weight rows' kPackedBytes, 16 bytes at a time.
  constexpr int kActivationVectors = G::kStageDims / 16;  // per row
  constexpr int kActivationCopies = kBlockRows * kActivationVectors / kThreads;
  constexpr int kActivationRowStep = kThreads / kActivationVectors;
  constexpr int kPackedVectors = G::kPackedBytes / 16;  // per row
  constexpr int kPackedCopies = kBlockCols * kPackedVectors / kThreads;
  constexpr int kPackedRowStep = kThreads / kPackedVectors;
  const int a_vector = tid % kActivationVectors;
  const int a_row = tid / kActivationVectors;
  const int8_t* activation_tile =
      member.codes +
      static_cast<size_t>(blockIdx.x) * kBlockRows * input_size;
  const int w_vector = tid % kPackedVectors;
  const int w_row = tid / kPackedVectors;
  const uint64_t channel_bytes = static_cast<uint64_t>(input_size) * kBits / 8;
  const uint8_t* weight_base = member.weights + w_vector * 16;
  // Legacy path reads the last channel for weight rows past the member's
  // channels (their products are not stored). Lean stages skip OOB copies and
  // zero those shared-memory rows once before the loop.
  const uint8_t* weight_rows[kSkipOobWeights ? 1 : kPackedCopies];
  if constexpr (kSkipOobWeights) {
#pragma unroll
    for (int r = 0; r < kPackedCopies; ++r) {
      const int row = w_row + r * kPackedRowStep;
      if (n0 + row >= output_size) {
#pragma unroll
        for (int s = 0; s < G::kStages; ++s) {
          *reinterpret_cast<uint4*>(packed_s + s * G::kPackedStageBytes +
                                    row * G::kPackedRowBytes + w_vector * 16) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < kPackedCopies; ++r) {
      const int channel =
          min(n0 + w_row + r * kPackedRowStep, output_size - 1);
      weight_rows[r] =
          weight_base + static_cast<uint64_t>(channel) * channel_bytes;
    }
  }
  auto copy_stage = [&](int local_index, int stage) {
    const int global_index = stage_begin + local_index;
    unsigned char* a = activation_s + stage * G::kActivationStageBytes;
    const int dim = global_index * G::kStageDims;
    const int8_t* source =
        activation_tile +
        static_cast<size_t>(dim / kLayoutChunk) * (kBlockRows * kLayoutChunk) +
        dim % kLayoutChunk;
#pragma unroll
    for (int r = 0; r < kActivationCopies; ++r) {
      const int row = a_row + r * kActivationRowStep;
      CopyAsync16(a + row * G::kActivationRowBytes + a_vector * 16,
                  source + row * kLayoutChunk + a_vector * 16);
    }
    unsigned char* p = packed_s + stage * G::kPackedStageBytes;
#pragma unroll
    for (int r = 0; r < kPackedCopies; ++r) {
      const int row = w_row + r * kPackedRowStep;
      if constexpr (kSkipOobWeights) {
        if (n0 + row < output_size) {
          CopyAsync16(
              p + row * G::kPackedRowBytes + w_vector * 16,
              weight_base + static_cast<uint64_t>(n0 + row) * channel_bytes +
                  static_cast<uint64_t>(global_index) * G::kPackedBytes);
        }
      } else {
        CopyAsync16(p + row * G::kPackedRowBytes + w_vector * 16,
                    weight_rows[r] +
                        static_cast<uint64_t>(global_index) * G::kPackedBytes);
      }
    }
  };

  int32_t sums[kWarpRowGroups][kWarpColGroups][4];
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      sums[rg][cg][0] = sums[rg][cg][1] = sums[rg][cg][2] = sums[rg][cg][3] =
          0;
    }
  }

  // ldmatrix row addresses: lanes 0-7 rows 0-7 at k 0-15, 8-15 rows 8-15 at
  // k 0-15, 16-23 rows 0-7 at k 16-31, 24-31 rows 8-15 at k 16-31 (bytes of
  // the slice).
  const int a_lane_row = warp_row + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_lane_k = (lane >> 4) * 16;
  // The thread's weight rows: channel g of each column group; its codes of
  // the slice's dims 4t..4t+3 and 16+4t..16+4t+3.
  const int b_row = warp_col + g;

  if constexpr (G::kStages == 2) {
    copy_stage(0, 0);
    CommitAsync();
    WaitAsyncAll();
    __syncthreads();
  } else {
    copy_stage(0, 0);
    CommitAsync();
    if (stages > 1) copy_stage(1, 1);
    CommitAsync();
    WaitAsyncButOne();
    __syncthreads();
  }

  int stage = 0;
  for (int index = 0; index < stages; ++index) {
    const int next_stage = stage + 1 == G::kStages ? 0 : stage + 1;
    if constexpr (G::kStages == 2) {
      if (index + 1 < stages) {
        copy_stage(index + 1, next_stage);
        CommitAsync();
      }
    } else {
      const int after_stage = next_stage + 1 == G::kStages ? 0 : next_stage + 1;
      // The stage after next takes the place of the previous one, which every
      // warp left at the barrier below.
      if (index + 2 < stages) copy_stage(index + 2, after_stage);
      CommitAsync();
    }
    if (active_groups > 0) {
      const unsigned char* a_stage =
          activation_s + stage * G::kActivationStageBytes;
      const unsigned char* p_stage = packed_s + stage * G::kPackedStageBytes;
#pragma unroll
      for (int slice = 0; slice < G::kSlices; ++slice) {
        uint32_t a[kWarpRowGroups][4];
#pragma unroll
        for (int rg = 0; rg < kWarpRowGroups; ++rg) {
          LoadMatrixX4(a[rg][0], a[rg][1], a[rg][2], a[rg][3],
                       a_stage +
                           (a_lane_row + rg * 16) * G::kActivationRowBytes +
                           slice * 32 + a_lane_k);
        }
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          if (cg < active_groups) {
            const unsigned char* row =
                p_stage + (b_row + cg * 8) * G::kPackedRowBytes;
            uint32_t b0;
            uint32_t b1;
            if constexpr (kBits == 2) {
              // 8 bytes of crumbs per slice: a byte per four dims. (A table
              // of the 256 widened words in shared memory measured the same.)
              b0 = WidenCrumbs(row[slice * 8 + t]);
              b1 = WidenCrumbs(row[slice * 8 + 4 + t]);
            } else if constexpr (kBits == 4) {
              // 16 bytes of nibbles per slice: two bytes per four dims.
              b0 = WidenNibbles(*reinterpret_cast<const uint16_t*>(
                  row + slice * 16 + 2 * t));
              b1 = WidenNibbles(*reinterpret_cast<const uint16_t*>(
                  row + slice * 16 + 8 + 2 * t));
            } else {
              b0 = *reinterpret_cast<const uint32_t*>(row + slice * 32 + 4 * t);
              b1 = *reinterpret_cast<const uint32_t*>(row + slice * 32 + 16 +
                                                      4 * t);
            }
#pragma unroll
            for (int rg = 0; rg < kWarpRowGroups; ++rg) {
              MmaS8(sums[rg][cg][0], sums[rg][cg][1], sums[rg][cg][2],
                    sums[rg][cg][3], a[rg][0], a[rg][1], a[rg][2], a[rg][3], b0,
                    b1);
            }
          }
        }
      }
    }
    if constexpr (G::kStages == 2) {
      if (index + 1 < stages) {
        WaitAsyncAll();
        __syncthreads();
      }
    } else {
      WaitAsyncButOne();
      __syncthreads();
    }
    stage = next_stage;
  }

  // The epilogue of the batched GEMV group, per element: the exact integer
  // sum of a * code, the row's scale, the channel's scale, the centered
  // members' half scale times the row's float sum, one rounding. The thread
  // holds rows g and g + 8 of each row group and channels 2t and 2t + 1 of
  // each column group.
  if (active_groups == 0) return;
  if constexpr (kSplitK) {
    const int global_tile = member.scratch_first_tile + tile;
    const size_t split_base =
        (static_cast<size_t>(blockIdx.z) * total_tiles + global_tile) * rows +
        m0;
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = warp_row + rg * 16 + g + h * 8;
        int32_t* dst_row = scratch + (split_base + row) * kBlockCols;
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          if (cg >= active_groups) continue;
          const int c = warp_col + cg * 8 + 2 * t;
          const int n = n0 + c;
          if (n >= output_size) continue;
          const int32_t v0 = sums[rg][cg][2 * h];
          const int32_t v1 = sums[rg][cg][2 * h + 1];
          if (n + 1 < output_size) {
            *reinterpret_cast<int2*>(dst_row + c) = make_int2(v0, v1);
          } else {
            dst_row[c] = v0;
          }
        }
      }
    }
    return;
  }
  const int32_t* row_offsets = member.row_offset + m0;
  const float* row_scales = member.row_scale + m0;
  const float* row_sums = member.row_sum;
  const bool centered = member.centered != 0;
  const bool output_fp32 = member.output_fp32 != 0;
  float scale[kWarpColGroups][2];
  int32_t weight_sum[kWarpColGroups][2];
#pragma unroll
  for (int cg = 0; cg < kWarpColGroups; ++cg) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int n = n0 + warp_col + cg * 8 + 2 * t + e;
      const bool stored = n < output_size;
      scale[cg][e] = stored ? member.scales[n] : 0.0f;
      weight_sum[cg][e] =
          stored ? __float2int_rn(member.weight_sums[n]) : 0;
    }
  }
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = warp_row + rg * 16 + g + h * 8;
      const int32_t row_offset = row_offsets[row];
      const float row_scale = row_scales[row];
      const float row_sum = centered ? row_sums[m0 + row] : 0.0f;
      const int64_t row_index =
          static_cast<int64_t>(m0 + row) * member.output_stride +
          member.output_offset;
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        if (cg >= active_groups) continue;
        const int n = n0 + warp_col + cg * 8 + 2 * t;
        float value[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          int32_t sum = sums[rg][cg][2 * h + e];
          if constexpr (kBits == 4) sum >>= 4;
          const int32_t acc = sum - row_offset * weight_sum[cg][e];
          float product = __fmul_rn(
              __fmul_rn(__int2float_rn(acc), row_scale), scale[cg][e]);
          if (centered) {
            product = fmaf(__fmul_rn(0.5f, scale[cg][e]), row_sum, product);
          }
          value[e] = product;
        }
        if (n >= output_size) continue;
        const int64_t index = row_index + n;
        if (output_fp32) {
          float* out = static_cast<float*>(member.output) + index;
          out[0] = value[0];
          if (n + 1 < output_size) out[1] = value[1];
        } else {
          __nv_bfloat16* out =
              static_cast<__nv_bfloat16*>(member.output) + index;
          __nv_bfloat162 pair;
          pair.x = __float2bfloat16_rn(value[0]);
          pair.y = __float2bfloat16_rn(value[1]);
          if (n + 1 < output_size &&
              (reinterpret_cast<uintptr_t>(out) & 3u) == 0u) {
            *reinterpret_cast<__nv_bfloat162*>(out) = pair;
          } else {
            out[0] = pair.x;
            if (n + 1 < output_size) out[1] = pair.y;
          }
        }
      }
    }
  }
}

// grid (rows / 128, the members' column tiles one member after the other). A
// block belongs to one member, so it multiplies weights of one width.
__global__ void __launch_bounds__(kThreads, 1)
    RotatedLinearGemmKernel(GemmArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.num_members &&
        static_cast<int>(blockIdx.y) >= args.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  switch (member.bit_width) {
    case 2:
      GemmBlock<2>(member, args.input_size, tile, smem);
      break;
    case 4:
      GemmBlock<4>(member, args.input_size, tile, smem);
      break;
    default:
      GemmBlock<8>(member, args.input_size, tile, smem);
      break;
  }
}

// Uniform-width GEMM kernel: one weight bit width per kernel so ptxas stays
// within 128 registers/thread with zero stack frame.
template <int kBits>
__global__ void __launch_bounds__(kThreads, 2)
    RotatedLinearGemmUniformKernel(GemmArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.num_members &&
        static_cast<int>(blockIdx.y) >= args.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  GemmBlock<kBits>(member, args.input_size, tile, smem);
}

// Uniform-width 2-CTA/SM GEMM kernel: INT4 64x3 (49,152 B), INT2 128x2
// (49,152 B), INT8 64x2 (40,960 B).
template <int kBits>
__global__ void __launch_bounds__(kThreads, 2)
    RotatedLinearGemmTwoBlockKernel(GemmArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.num_members &&
        static_cast<int>(blockIdx.y) >= args.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  GemmBlock<kBits, TwoBlockGeometry<kBits>>(member, args.input_size, tile,
                                            smem);
}

// Uniform-width lean-stage GEMM kernel (G1.5a): skips OOB weight copies and
// runs INT8 at 128-dim x 2 stages (73,728 B).
template <int kBits>
__global__ void __launch_bounds__(kThreads, 2)
    RotatedLinearGemmLeanKernel(GemmArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.num_members &&
        static_cast<int>(blockIdx.y) >= args.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  GemmBlock<kBits, LeanGeometry<kBits>, /*kSkipOobWeights=*/true>(
      member, args.input_size, tile, smem);
}

// Whole-line weight ring block (G1.5b, INT2 and INT4): 3-stage 128-dim
// activation ring + 2-stage 128-byte/row weight ring (92,160 B), skipping OOB
// weight rows and partial trailing bytes on the last weight stage.
template <int kBits, bool kSplitK = false>
__device__ __forceinline__ void GemmBlockWholeLine(
    const GemmMemberArgs& member, int input_size, int tile, unsigned char* smem,
    int32_t* scratch = nullptr, int rows = 0, int total_tiles = 0,
    int splits = 1) {
  static_assert(kBits == 2 || kBits == 4,
                "GemmBlockWholeLine is for INT2 and INT4");
  constexpr int kSlices = kWholeLineActDims / 32;  // 4
  constexpr int kPackedPerActStage = kWholeLineActDims * kBits / 8;  // 32 / 64
  constexpr int kWeightGroup = kWholeLineWeightBytes / kPackedPerActStage;
  unsigned char* activation_s = smem;
  unsigned char* packed_s =
      smem + kWholeLineActStages * kWholeLineActStageBytes;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = blockIdx.x * kBlockRows;
  const int n0 = tile * kBlockCols;
  const int output_size = member.output_size;
  const int total_stages = input_size / kWholeLineActDims;
  const int stage_begin =
      kSplitK ? (static_cast<int>(blockIdx.z) * total_stages) / splits : 0;
  const int stage_end =
      kSplitK ? ((static_cast<int>(blockIdx.z) + 1) * total_stages) / splits
              : total_stages;
  const int stages = stage_end - stage_begin;
  const int num_w_stages = (stages + kWeightGroup - 1) / kWeightGroup;
  const int warp_row = (warp / 4) * 64;
  const int warp_col = (warp % 4) * 32;
  const int channels_left = output_size - n0 - warp_col;
  const int active_groups =
      channels_left <= 0 ? 0 : min((channels_left + 7) / 8, kWarpColGroups);

  constexpr int kActVectors = kWholeLineActDims / 16;  // 8
  constexpr int kActCopies = kBlockRows * kActVectors / kThreads;  // 4
  constexpr int kActRowStep = kThreads / kActVectors;  // 32
  constexpr int kWeightVectors = kWholeLineWeightBytes / 16;  // 8
  constexpr int kWeightCopies = kBlockCols * kWeightVectors / kThreads;  // 4
  constexpr int kWeightRowStep = kThreads / kWeightVectors;  // 32
  const int a_vector = tid % kActVectors;
  const int a_row = tid / kActVectors;
  const int8_t* activation_tile =
      member.codes +
      static_cast<size_t>(blockIdx.x) * kBlockRows * input_size;
  const int w_vector = tid % kWeightVectors;
  const int w_row = tid / kWeightVectors;
  const uint64_t channel_bytes = static_cast<uint64_t>(input_size) * kBits / 8;
  const uint64_t slice_weight_offset =
      static_cast<uint64_t>(stage_begin) * kPackedPerActStage;
  const uint64_t part_weight_bytes =
      static_cast<uint64_t>(stages) * kPackedPerActStage;
  const uint8_t* weight_base =
      member.weights + slice_weight_offset + w_vector * 16;

#pragma unroll
  for (int r = 0; r < kWeightCopies; ++r) {
    const int row = w_row + r * kWeightRowStep;
    if (n0 + row >= output_size) {
#pragma unroll
      for (int s = 0; s < kWholeLineWeightStages; ++s) {
        *reinterpret_cast<uint4*>(packed_s + s * kWholeLineWeightStageBytes +
                                  row * kWholeLineWeightRowBytes +
                                  w_vector * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  auto copy_act = [&](int local_index, int a_buf) {
    const int global_index = stage_begin + local_index;
    unsigned char* a = activation_s + a_buf * kWholeLineActStageBytes;
    const int8_t* source =
        activation_tile +
        static_cast<size_t>(global_index) * (kBlockRows * kLayoutChunk);
#pragma unroll
    for (int r = 0; r < kActCopies; ++r) {
      const int row = a_row + r * kActRowStep;
      CopyAsync16(a + row * kWholeLineActRowBytes + a_vector * 16,
                  source + row * kLayoutChunk + a_vector * 16);
    }
  };

  auto copy_weight = [&](int w_idx, int w_buf) {
    const uint64_t w_byte_off =
        static_cast<uint64_t>(w_idx) * kWholeLineWeightBytes;
    if (w_byte_off + static_cast<uint64_t>(w_vector * 16) >=
        part_weight_bytes) {
      return;
    }
    unsigned char* p = packed_s + w_buf * kWholeLineWeightStageBytes;
#pragma unroll
    for (int r = 0; r < kWeightCopies; ++r) {
      const int row = w_row + r * kWeightRowStep;
      if (n0 + row < output_size) {
        CopyAsync16(
            p + row * kWholeLineWeightRowBytes + w_vector * 16,
            weight_base + static_cast<uint64_t>(n0 + row) * channel_bytes +
                w_byte_off);
      }
    }
  };

  int32_t sums[kWarpRowGroups][kWarpColGroups][4];
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      sums[rg][cg][0] = sums[rg][cg][1] = sums[rg][cg][2] = sums[rg][cg][3] =
          0;
    }
  }

  const int a_lane_row = warp_row + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_lane_k = (lane >> 4) * 16;
  const int b_row = warp_col + g;

  copy_act(0, 0);
  copy_weight(0, 0);
  CommitAsync();
  if (stages > 1) copy_act(1, 1);
  CommitAsync();
  WaitAsyncButOne();
  __syncthreads();

  int a_buf = 0;
  int w_idx = 0;
  int w_buf = 0;
  int sub = 0;
  for (int index = 0; index < stages; ++index) {
    const int next_a = a_buf + 1 == kWholeLineActStages ? 0 : a_buf + 1;
    const int after_a = next_a + 1 == kWholeLineActStages ? 0 : next_a + 1;
    if (index + 2 < stages) copy_act(index + 2, after_a);
    if (sub == 0 && w_idx + 1 < num_w_stages) {
      copy_weight(w_idx + 1, 1 - w_buf);
    }
    CommitAsync();
    if (active_groups > 0) {
      const unsigned char* a_stage =
          activation_s + a_buf * kWholeLineActStageBytes;
      const unsigned char* p_stage =
          packed_s + w_buf * kWholeLineWeightStageBytes +
          sub * kPackedPerActStage;
#pragma unroll
      for (int slice = 0; slice < kSlices; ++slice) {
        uint32_t a[kWarpRowGroups][4];
#pragma unroll
        for (int rg = 0; rg < kWarpRowGroups; ++rg) {
          LoadMatrixX4(a[rg][0], a[rg][1], a[rg][2], a[rg][3],
                       a_stage +
                           (a_lane_row + rg * 16) * kWholeLineActRowBytes +
                           slice * 32 + a_lane_k);
        }
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          if (cg < active_groups) {
            const unsigned char* row =
                p_stage + (b_row + cg * 8) * kWholeLineWeightRowBytes;
            uint32_t b0;
            uint32_t b1;
            if constexpr (kBits == 2) {
              b0 = WidenCrumbs(row[slice * 8 + t]);
              b1 = WidenCrumbs(row[slice * 8 + 4 + t]);
            } else {
              b0 = WidenNibbles(*reinterpret_cast<const uint16_t*>(
                  row + slice * 16 + 2 * t));
              b1 = WidenNibbles(*reinterpret_cast<const uint16_t*>(
                  row + slice * 16 + 8 + 2 * t));
            }
#pragma unroll
            for (int rg = 0; rg < kWarpRowGroups; ++rg) {
              MmaS8(sums[rg][cg][0], sums[rg][cg][1], sums[rg][cg][2],
                    sums[rg][cg][3], a[rg][0], a[rg][1], a[rg][2], a[rg][3], b0,
                    b1);
            }
          }
        }
      }
    }
    WaitAsyncButOne();
    __syncthreads();
    a_buf = next_a;
    if (++sub == kWeightGroup) {
      sub = 0;
      ++w_idx;
      w_buf ^= 1;
    }
  }

  if (active_groups == 0) return;
  if constexpr (kSplitK) {
    const int global_tile = member.scratch_first_tile + tile;
    const size_t split_base =
        (static_cast<size_t>(blockIdx.z) * total_tiles + global_tile) * rows +
        m0;
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = warp_row + rg * 16 + g + h * 8;
        int32_t* dst_row = scratch + (split_base + row) * kBlockCols;
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          if (cg >= active_groups) continue;
          const int c = warp_col + cg * 8 + 2 * t;
          const int n = n0 + c;
          if (n >= output_size) continue;
          const int32_t v0 = sums[rg][cg][2 * h];
          const int32_t v1 = sums[rg][cg][2 * h + 1];
          if (n + 1 < output_size) {
            *reinterpret_cast<int2*>(dst_row + c) = make_int2(v0, v1);
          } else {
            dst_row[c] = v0;
          }
        }
      }
    }
    return;
  }
  const int32_t* row_offsets = member.row_offset + m0;
  const float* row_scales = member.row_scale + m0;
  const float* row_sums = member.row_sum;
  const bool centered = member.centered != 0;
  const bool output_fp32 = member.output_fp32 != 0;
  float scale[kWarpColGroups][2];
  int32_t weight_sum[kWarpColGroups][2];
#pragma unroll
  for (int cg = 0; cg < kWarpColGroups; ++cg) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int n = n0 + warp_col + cg * 8 + 2 * t + e;
      const bool stored = n < output_size;
      scale[cg][e] = stored ? member.scales[n] : 0.0f;
      weight_sum[cg][e] =
          stored ? __float2int_rn(member.weight_sums[n]) : 0;
    }
  }
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = warp_row + rg * 16 + g + h * 8;
      const int32_t row_offset = row_offsets[row];
      const float row_scale = row_scales[row];
      const float row_sum = centered ? row_sums[m0 + row] : 0.0f;
      const int64_t row_index =
          static_cast<int64_t>(m0 + row) * member.output_stride +
          member.output_offset;
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
        if (cg >= active_groups) continue;
        const int n = n0 + warp_col + cg * 8 + 2 * t;
        float value[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          int32_t sum = sums[rg][cg][2 * h + e];
          if constexpr (kBits == 4) sum >>= 4;
          const int32_t acc = sum - row_offset * weight_sum[cg][e];
          float product = __fmul_rn(
              __fmul_rn(__int2float_rn(acc), row_scale), scale[cg][e]);
          if (centered) {
            product = fmaf(__fmul_rn(0.5f, scale[cg][e]), row_sum, product);
          }
          value[e] = product;
        }
        if (n >= output_size) continue;
        const int64_t index = row_index + n;
        if (output_fp32) {
          float* out = static_cast<float*>(member.output) + index;
          out[0] = value[0];
          if (n + 1 < output_size) out[1] = value[1];
        } else {
          __nv_bfloat16* out =
              static_cast<__nv_bfloat16*>(member.output) + index;
          __nv_bfloat162 pair;
          pair.x = __float2bfloat16_rn(value[0]);
          pair.y = __float2bfloat16_rn(value[1]);
          if (n + 1 < output_size &&
              (reinterpret_cast<uintptr_t>(out) & 3u) == 0u) {
            *reinterpret_cast<__nv_bfloat162*>(out) = pair;
          } else {
            out[0] = pair.x;
            if (n + 1 < output_size) out[1] = pair.y;
          }
        }
      }
    }
  }
}

template <int kBits>
__global__ void __launch_bounds__(kThreads, 2)
    RotatedLinearGemmWholeLineKernel(GemmArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.num_members &&
        static_cast<int>(blockIdx.y) >= args.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  GemmBlockWholeLine<kBits, /*kSplitK=*/false>(member, args.input_size, tile,
                                               smem);
}

template <int kBits>
__global__ void __launch_bounds__(kThreads, 2)
    RotatedLinearGemmSplitKWholeLinePartsKernel(GemmSplitKArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.gemm.num_members &&
        static_cast<int>(blockIdx.y) >= args.gemm.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.gemm.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  GemmBlockWholeLine<kBits, /*kSplitK=*/true>(
      member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
      args.total_tiles, args.splits);
}

// Split-K parts kernel (G1.6): grid (rows / 128, tiles, splits). Each block z
// multiplies its share of input stages and stores raw int32 sums to scratch.
template <int kBits, typename G, bool kSkipOobWeights>
__global__ void __launch_bounds__(kThreads, 2)
    RotatedLinearGemmSplitKPartsKernel(GemmSplitKArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.gemm.num_members &&
        static_cast<int>(blockIdx.y) >= args.gemm.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.gemm.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  GemmBlock<kBits, G, kSkipOobWeights, /*kSplitK=*/true>(
      member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
      args.total_tiles, args.splits);
}

// Combined mixed-width split-K parts kernel (G2): launches all widths of a
// mixed-width batch in one grid (rows / 128, tiles, splits) so small-grid
// mixed batches (e.g. INT4 + INT8) execute in a single wave.
template <bool kLean>
__global__ void __launch_bounds__(kThreads, 1)
    RotatedLinearGemmSplitKCombinedPartsKernel(GemmSplitKArgs args) {
  extern __shared__ __align__(16) unsigned char smem[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.gemm.num_members &&
        static_cast<int>(blockIdx.y) >= args.gemm.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.gemm.members[index];
  const int tile = static_cast<int>(blockIdx.y) - member.first_tile;
  if constexpr (kLean) {
    switch (member.bit_width) {
      case 2:
        GemmBlock<2, LeanGeometry<2>, true, /*kSplitK=*/true>(
            member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
            args.total_tiles, args.splits);
        break;
      case 4:
        GemmBlock<4, LeanGeometry<4>, true, /*kSplitK=*/true>(
            member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
            args.total_tiles, args.splits);
        break;
      default:
        GemmBlock<8, LeanGeometry<8>, true, /*kSplitK=*/true>(
            member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
            args.total_tiles, args.splits);
        break;
    }
  } else {
    switch (member.bit_width) {
      case 2:
        GemmBlock<2, Geometry<2>, false, /*kSplitK=*/true>(
            member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
            args.total_tiles, args.splits);
        break;
      case 4:
        GemmBlock<4, Geometry<4>, false, /*kSplitK=*/true>(
            member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
            args.total_tiles, args.splits);
        break;
      default:
        GemmBlock<8, Geometry<8>, false, /*kSplitK=*/true>(
            member, args.gemm.input_size, tile, smem, args.scratch, args.rows,
            args.total_tiles, args.splits);
        break;
    }
  }
}

constexpr int kSplitKFinishRows = 4;
constexpr int kSplitKFinishThreads = 128;  // 4 warps = 4 rows x 32 int4 cols

// Vectorized split-K finish kernel (G2): grid (rows / 4, total_tiles), 128
// threads (one warp per row, 4 adjacent columns per lane via 128-bit int4
// coalesced scratch loads and compile-time unrolled kSplits reduction).
// Applies the exact same FP32 epilogue bit-for-bit as unsplit GEMM.
template <int kSplits>
__global__ void __launch_bounds__(kSplitKFinishThreads)
    RotatedLinearGemmSplitKFinishKernel(GemmSplitKArgs args) {
  int index = 0;
#pragma unroll
  for (int i = 1; i < kMaxMembers; ++i) {
    if (i < args.gemm.num_members &&
        static_cast<int>(blockIdx.y) >= args.gemm.members[i].first_tile) {
      index = i;
    }
  }
  const GemmMemberArgs member = args.gemm.members[index];
  const int global_tile = static_cast<int>(blockIdx.y);
  const int tile = global_tile - member.first_tile;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c = lane * 4;
  const int n = tile * kBlockCols + c;
  const int output_size = member.output_size;
  if (n >= output_size) return;

  const int row = static_cast<int>(blockIdx.x) * kSplitKFinishRows + warp;
  const int rows = args.rows;
  const size_t split_stride =
      static_cast<size_t>(args.total_tiles) * rows * kBlockCols;
  const int32_t* row_scratch =
      args.scratch +
      (static_cast<size_t>(global_tile) * rows + row) * kBlockCols + c;

  int32_t sum[4] = {0, 0, 0, 0};
#pragma unroll
  for (int z = 0; z < kSplits; ++z) {
    const int4 v = __ldg(reinterpret_cast<const int4*>(
        row_scratch + static_cast<size_t>(z) * split_stride));
    sum[0] += v.x;
    sum[1] += v.y;
    sum[2] += v.z;
    sum[3] += v.w;
  }

  const int32_t row_offset = __ldg(member.row_offset + row);
  const float row_scale = __ldg(member.row_scale + row);
  const bool centered = member.centered != 0;
  const float row_sum = centered ? __ldg(member.row_sum + row) : 0.0f;
  const bool is_int4 = member.bit_width == 4;
  const bool output_fp32 = member.output_fp32 != 0;
  const int count = min(4, output_size - n);

  float prod[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    if (e < count) {
      int32_t s = sum[e];
      if (is_int4) s >>= 4;
      const float scale = __ldg(member.scales + n + e);
      const int32_t weight_sum =
          __float2int_rn(__ldg(member.weight_sums + n + e));
      const int32_t acc = s - row_offset * weight_sum;
      float product =
          __fmul_rn(__fmul_rn(__int2float_rn(acc), row_scale), scale);
      if (centered) {
        product = fmaf(__fmul_rn(0.5f, scale), row_sum, product);
      }
      prod[e] = product;
    }
  }

  const int64_t out_index = static_cast<int64_t>(row) * member.output_stride +
                            member.output_offset + n;
  if (output_fp32) {
    float* out = static_cast<float*>(member.output) + out_index;
    if (count == 4 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
      *reinterpret_cast<float4*>(out) =
          make_float4(prod[0], prod[1], prod[2], prod[3]);
    } else if (count == 4 && (reinterpret_cast<uintptr_t>(out) & 7u) == 0u) {
      *reinterpret_cast<float2*>(out) = make_float2(prod[0], prod[1]);
      *reinterpret_cast<float2*>(out + 2) = make_float2(prod[2], prod[3]);
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (e < count) out[e] = prod[e];
      }
    }
  } else {
    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(member.output) + out_index;
    if (count == 4 && (reinterpret_cast<uintptr_t>(out) & 7u) == 0u) {
      const uint32_t lo =
          static_cast<uint32_t>(
              __bfloat16_as_ushort(__float2bfloat16_rn(prod[0]))) |
          (static_cast<uint32_t>(
               __bfloat16_as_ushort(__float2bfloat16_rn(prod[1])))
           << 16);
      const uint32_t hi =
          static_cast<uint32_t>(
              __bfloat16_as_ushort(__float2bfloat16_rn(prod[2]))) |
          (static_cast<uint32_t>(
               __bfloat16_as_ushort(__float2bfloat16_rn(prod[3])))
           << 16);
      *reinterpret_cast<uint2*>(out) = make_uint2(lo, hi);
    } else if (count >= 2 && (reinterpret_cast<uintptr_t>(out) & 3u) == 0u) {
      __nv_bfloat162 p0;
      p0.x = __float2bfloat16_rn(prod[0]);
      p0.y = __float2bfloat16_rn(prod[1]);
      *reinterpret_cast<__nv_bfloat162*>(out) = p0;
      if (count == 4) {
        __nv_bfloat162 p1;
        p1.x = __float2bfloat16_rn(prod[2]);
        p1.y = __float2bfloat16_rn(prod[3]);
        *reinterpret_cast<__nv_bfloat162*>(out + 2) = p1;
      } else if (count == 3) {
        out[2] = __float2bfloat16_rn(prod[2]);
      }
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        if (e < count) out[e] = __float2bfloat16_rn(prod[e]);
      }
    }
  }
}

constexpr int kMaxGemmKernelSlots = 24;
constexpr int kGemmSlotCombined = 0;
constexpr int kGemmSlotUniform2 = 1;
constexpr int kGemmSlotUniform4 = 2;
constexpr int kGemmSlotUniform8 = 3;
constexpr int kGemmSlotTwoBlock2 = 4;
constexpr int kGemmSlotTwoBlock4 = 5;
constexpr int kGemmSlotTwoBlock8 = 6;
constexpr int kGemmSlotLean2 = 7;
constexpr int kGemmSlotLean4 = 8;
constexpr int kGemmSlotLean8 = 9;
constexpr int kGemmSlotSplitKLegacy2 = 10;
constexpr int kGemmSlotSplitKLegacy4 = 11;
constexpr int kGemmSlotSplitKLegacy8 = 12;
constexpr int kGemmSlotSplitKLean2 = 13;
constexpr int kGemmSlotSplitKLean4 = 14;
constexpr int kGemmSlotSplitKLean8 = 15;
constexpr int kGemmSlotWholeLine2 = 16;
constexpr int kGemmSlotWholeLine4 = 17;
constexpr int kGemmSlotSplitKWholeLine2 = 18;
constexpr int kGemmSlotSplitKWholeLine4 = 19;
constexpr int kGemmSlotSplitKCombinedLegacy = 20;
constexpr int kGemmSlotSplitKCombinedLean = 21;

// Opts in to dynamic shared memory once per (kernel slot, device), outside a
// stream capture's reach.
cudaError_t EnsureGemmKernelAttributes(int slot, const void* func,
                                       int max_shared_bytes) {
  static constexpr int kMaxDevices = 64;
  static std::atomic<int> configured[kMaxGemmKernelSlots][kMaxDevices]{};
  int device = -1;
  const bool cacheable = cudaGetDevice(&device) == cudaSuccess &&
                         device >= 0 && device < kMaxDevices && slot >= 0 &&
                         slot < kMaxGemmKernelSlots;
  if (!cacheable) {
    static_cast<void>(cudaGetLastError());
  } else if (configured[slot][device].load(std::memory_order_acquire) != 0) {
    return cudaSuccess;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  if (!swapped) {
    static_cast<void>(cudaGetLastError());
  }
  const cudaError_t status = cudaFuncSetAttribute(
      func, cudaFuncAttributeMaxDynamicSharedMemorySize, max_shared_bytes);
  if (swapped) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (status == cudaSuccess && cacheable) {
    configured[slot][device].store(1, std::memory_order_release);
  }
  return status;
}

std::atomic<int32_t> gemm_geometry_override{-1};
std::atomic<int32_t> gemm_stages_override{-1};
std::atomic<int32_t> gemm_split_k_override{-1};
std::atomic<int32_t> gemm_sm_count_override{0};
std::atomic<int32_t> gemm_max_blocks_override{0};

int32_t GemmSplitKMode() {
  const int32_t forced = gemm_split_k_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int32_t from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_GEMM_SPLIT_K");
    if (value == nullptr || value[0] == '\0' || value[1] != '\0') {
      return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearGemmSplitKAuto);
    }
    const int parsed = value[0] - '0';
    if (parsed >= 0 && parsed <= 8) return static_cast<int32_t>(parsed);
    return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearGemmSplitKAuto);
  }();
  return from_environment;
}

int32_t GemmStagesMode() {
  const int32_t forced = gemm_stages_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int32_t from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_GEMM_STAGES");
    if (value != nullptr && std::strcmp(value, "0") == 0) {
      return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearGemmStagesOff);
    }
    if (value != nullptr && std::strcmp(value, "2") == 0) {
      return static_cast<int32_t>(
          kLiteRtNvidiaRotatedLinearGemmStagesWholeLine);
    }
    return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearGemmStagesLean);
  }();
  return from_environment;
}

int32_t GemmGeometryMode() {
  const int32_t forced = gemm_geometry_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int32_t from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_GEMM_GEOMETRY");
    if (value != nullptr && std::strcmp(value, "0") == 0) {
      return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearGemmGeometryLegacy);
    }
    if (value != nullptr && std::strcmp(value, "2") == 0) {
      return static_cast<int32_t>(
          kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm);
    }
    return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearGemmGeometryUniform);
  }();
  return from_environment;
}

// Queries active blocks/SM once per (kernel slot, device) after opting in to
// dynamic shared memory, outside any stream capture's reach. Returns 0 on
// error so the caller falls back to the uniform legacy geometry.
int32_t GemmBlocksPerMultiprocessor(int slot, const void* func,
                                    int shared_bytes) {
  const int32_t forced =
      gemm_max_blocks_override.load(std::memory_order_relaxed);
  if (forced > 0) return forced;
  static constexpr int kMaxDevices = 64;
  static std::atomic<int32_t> cached[kMaxGemmKernelSlots][kMaxDevices]{};
  int device = -1;
  const bool cacheable = cudaGetDevice(&device) == cudaSuccess && device >= 0 &&
                         device < kMaxDevices && slot >= 0 &&
                         slot < kMaxGemmKernelSlots;
  if (!cacheable) {
    static_cast<void>(cudaGetLastError());
  } else {
    const int32_t blocks =
        cached[slot][device].load(std::memory_order_acquire);
    if (blocks != 0) return blocks > 0 ? blocks : 0;
  }
  if (EnsureGemmKernelAttributes(slot, func, shared_bytes) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    if (cacheable) cached[slot][device].store(-1, std::memory_order_release);
    return 0;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  if (!swapped) {
    static_cast<void>(cudaGetLastError());
  }
  int blocks = 0;
  const cudaError_t status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, func, kThreads, static_cast<size_t>(shared_bytes));
  if (swapped) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (status != cudaSuccess || blocks < 1) {
    static_cast<void>(cudaGetLastError());
    if (cacheable) cached[slot][device].store(-1, std::memory_order_release);
    return 0;
  }
  if (cacheable) {
    cached[slot][device].store(blocks, std::memory_order_release);
  }
  return blocks;
}

int32_t GemmDeviceSmCount() {
  const int32_t forced = gemm_sm_count_override.load(std::memory_order_relaxed);
  if (forced > 0) return forced;
  static constexpr int kMaxDevices = 64;
  static std::atomic<int32_t> cached_sms[kMaxDevices]{};
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return 1;
  }
  const bool cacheable = device >= 0 && device < kMaxDevices;
  if (cacheable) {
    const int32_t sms = cached_sms[device].load(std::memory_order_acquire);
    if (sms > 0) return sms;
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) !=
          cudaSuccess ||
      sms < 1) {
    static_cast<void>(cudaGetLastError());
    return 1;
  }
  if (cacheable) {
    cached_sms[device].store(sms, std::memory_order_release);
  }
  return sms;
}

cudaError_t LaunchCombinedGemm(const GemmArgs& args, int32_t rows,
                               int32_t tiles, int shared_bytes,
                               cudaStream_t stream) {
  const cudaError_t attr_status = EnsureGemmKernelAttributes(
      kGemmSlotCombined, reinterpret_cast<const void*>(RotatedLinearGemmKernel),
      kMaxSharedBytes);
  if (attr_status != cudaSuccess) return attr_status;
  RotatedLinearGemmKernel<<<dim3(rows / kBlockRows, tiles), kThreads,
                            static_cast<size_t>(shared_bytes), stream>>>(args);
  return cudaGetLastError();
}

template <int kBits>
cudaError_t LaunchWidthGemm(int32_t geometry_mode, int uniform_slot,
                            int two_slot, const GemmArgs& args, int32_t rows,
                            int32_t tiles, cudaStream_t stream) {
  if (geometry_mode >= kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm) {
    constexpr int kTwoShared = TwoBlockGeometry<kBits>::kSharedBytes;
    const void* two_func = reinterpret_cast<const void*>(
        RotatedLinearGemmTwoBlockKernel<kBits>);
    if (GemmBlocksPerMultiprocessor(two_slot, two_func, kTwoShared) >= 2) {
      const cudaError_t attr_status =
          EnsureGemmKernelAttributes(two_slot, two_func, kTwoShared);
      if (attr_status != cudaSuccess) return attr_status;
      RotatedLinearGemmTwoBlockKernel<kBits>
          <<<dim3(rows / kBlockRows, tiles), kThreads,
             static_cast<size_t>(kTwoShared), stream>>>(args);
      return cudaGetLastError();
    }
  }
  constexpr int kSharedBytes = Geometry<kBits>::kSharedBytes;
  const void* func =
      reinterpret_cast<const void*>(RotatedLinearGemmUniformKernel<kBits>);
  const cudaError_t attr_status =
      EnsureGemmKernelAttributes(uniform_slot, func, kSharedBytes);
  if (attr_status != cudaSuccess) return attr_status;
  RotatedLinearGemmUniformKernel<kBits>
      <<<dim3(rows / kBlockRows, tiles), kThreads,
         static_cast<size_t>(kSharedBytes), stream>>>(args);
  return cudaGetLastError();
}

template <int kBits>
cudaError_t LaunchLeanGemmKernel(int slot, const GemmArgs& args, int32_t rows,
                                 int32_t tiles, cudaStream_t stream) {
  constexpr int kSharedBytes = LeanGeometry<kBits>::kSharedBytes;
  const void* func =
      reinterpret_cast<const void*>(RotatedLinearGemmLeanKernel<kBits>);
  const cudaError_t attr_status =
      EnsureGemmKernelAttributes(slot, func, kSharedBytes);
  if (attr_status != cudaSuccess) return attr_status;
  RotatedLinearGemmLeanKernel<kBits>
      <<<dim3(rows / kBlockRows, tiles), kThreads,
         static_cast<size_t>(kSharedBytes), stream>>>(args);
  return cudaGetLastError();
}

template <int kBits>
cudaError_t LaunchWholeLineGemmKernel(int slot, const GemmArgs& args,
                                      int32_t rows, int32_t tiles,
                                      cudaStream_t stream) {
  const void* func =
      reinterpret_cast<const void*>(RotatedLinearGemmWholeLineKernel<kBits>);
  const cudaError_t attr_status =
      EnsureGemmKernelAttributes(slot, func, kWholeLineSharedBytes);
  if (attr_status != cudaSuccess) return attr_status;
  RotatedLinearGemmWholeLineKernel<kBits>
      <<<dim3(rows / kBlockRows, tiles), kThreads,
         static_cast<size_t>(kWholeLineSharedBytes), stream>>>(args);
  return cudaGetLastError();
}

cudaError_t LaunchUniformGemm(int32_t geometry_mode, int32_t stages_mode,
                              int bit_width, const GemmArgs& args, int32_t rows,
                              int32_t tiles, cudaStream_t stream) {
  if (stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesWholeLine) {
    switch (bit_width) {
      case 2:
        return LaunchWholeLineGemmKernel<2>(kGemmSlotWholeLine2, args, rows,
                                            tiles, stream);
      case 4:
        return LaunchWholeLineGemmKernel<4>(kGemmSlotWholeLine4, args, rows,
                                            tiles, stream);
      default:
        return LaunchLeanGemmKernel<8>(kGemmSlotLean8, args, rows, tiles,
                                       stream);
    }
  }
  // Large pure-INT2 grids benefit from 2-CTA/SM TwoBlockGeometry<2> (128x2,
  // 49,152 B/block) when occupancy >= 2.
  if (bit_width == 2 &&
      geometry_mode >= kLiteRtNvidiaRotatedLinearGemmGeometryUniform &&
      tiles >= 8) {
    constexpr int kTwoShared = TwoBlockGeometry<2>::kSharedBytes;
    const void* two_func = reinterpret_cast<const void*>(
        RotatedLinearGemmTwoBlockKernel<2>);
    if (GemmBlocksPerMultiprocessor(kGemmSlotTwoBlock2, two_func, kTwoShared) >=
        2) {
      const cudaError_t attr_status = EnsureGemmKernelAttributes(
          kGemmSlotTwoBlock2, two_func, kTwoShared);
      if (attr_status != cudaSuccess) return attr_status;
      RotatedLinearGemmTwoBlockKernel<2>
          <<<dim3(rows / kBlockRows, tiles), kThreads,
             static_cast<size_t>(kTwoShared), stream>>>(args);
      return cudaGetLastError();
    }
  }
  if (stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesLean) {
    switch (bit_width) {
      case 2:
        return LaunchLeanGemmKernel<2>(kGemmSlotLean2, args, rows, tiles,
                                       stream);
      case 4:
        return LaunchLeanGemmKernel<4>(kGemmSlotLean4, args, rows, tiles,
                                       stream);
      default:
        return LaunchLeanGemmKernel<8>(kGemmSlotLean8, args, rows, tiles,
                                       stream);
    }
  }
  switch (bit_width) {
    case 2:
      return LaunchWidthGemm<2>(geometry_mode, kGemmSlotUniform2,
                                kGemmSlotTwoBlock2, args, rows, tiles, stream);
    case 4:
      return LaunchWidthGemm<4>(geometry_mode, kGemmSlotUniform4,
                                kGemmSlotTwoBlock4, args, rows, tiles, stream);
    default:
      return LaunchWidthGemm<8>(geometry_mode, kGemmSlotUniform8,
                                kGemmSlotTwoBlock8, args, rows, tiles, stream);
  }
}

template <int kBits, typename G, bool kSkipOobWeights>
cudaError_t LaunchSplitKPartsKernel(int slot, const GemmSplitKArgs& args,
                                    int32_t tiles, cudaStream_t stream) {
  constexpr int kSharedBytes = G::kSharedBytes;
  const void* func = reinterpret_cast<const void*>(
      RotatedLinearGemmSplitKPartsKernel<kBits, G, kSkipOobWeights>);
  const cudaError_t attr_status =
      EnsureGemmKernelAttributes(slot, func, kSharedBytes);
  if (attr_status != cudaSuccess) return attr_status;
  RotatedLinearGemmSplitKPartsKernel<kBits, G, kSkipOobWeights>
      <<<dim3(args.rows / kBlockRows, tiles, args.splits), kThreads,
         static_cast<size_t>(kSharedBytes), stream>>>(args);
  return cudaGetLastError();
}

template <int kBits>
cudaError_t LaunchSplitKWholeLinePartsKernel(int slot,
                                             const GemmSplitKArgs& args,
                                             int32_t tiles,
                                             cudaStream_t stream) {
  const void* func = reinterpret_cast<const void*>(
      RotatedLinearGemmSplitKWholeLinePartsKernel<kBits>);
  const cudaError_t attr_status =
      EnsureGemmKernelAttributes(slot, func, kWholeLineSharedBytes);
  if (attr_status != cudaSuccess) return attr_status;
  RotatedLinearGemmSplitKWholeLinePartsKernel<kBits>
      <<<dim3(args.rows / kBlockRows, tiles, args.splits), kThreads,
         static_cast<size_t>(kWholeLineSharedBytes), stream>>>(args);
  return cudaGetLastError();
}

cudaError_t LaunchSplitKParts(int32_t stages_mode, int bit_width,
                              const GemmSplitKArgs& args, int32_t tiles,
                              cudaStream_t stream) {
  if (stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesWholeLine) {
    switch (bit_width) {
      case 2:
        return LaunchSplitKWholeLinePartsKernel<2>(
            kGemmSlotSplitKWholeLine2, args, tiles, stream);
      case 4:
        return LaunchSplitKWholeLinePartsKernel<4>(
            kGemmSlotSplitKWholeLine4, args, tiles, stream);
      default:
        return LaunchSplitKPartsKernel<8, LeanGeometry<8>, true>(
            kGemmSlotSplitKLean8, args, tiles, stream);
    }
  }
  if (stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesLean) {
    switch (bit_width) {
      case 2:
        return LaunchSplitKPartsKernel<2, LeanGeometry<2>, true>(
            kGemmSlotSplitKLean2, args, tiles, stream);
      case 4:
        return LaunchSplitKPartsKernel<4, LeanGeometry<4>, true>(
            kGemmSlotSplitKLean4, args, tiles, stream);
      default:
        return LaunchSplitKPartsKernel<8, LeanGeometry<8>, true>(
            kGemmSlotSplitKLean8, args, tiles, stream);
    }
  }
  switch (bit_width) {
    case 2:
      return LaunchSplitKPartsKernel<2, Geometry<2>, false>(
          kGemmSlotSplitKLegacy2, args, tiles, stream);
    case 4:
      return LaunchSplitKPartsKernel<4, Geometry<4>, false>(
          kGemmSlotSplitKLegacy4, args, tiles, stream);
    default:
      return LaunchSplitKPartsKernel<8, Geometry<8>, false>(
          kGemmSlotSplitKLegacy8, args, tiles, stream);
  }
}

cudaError_t LaunchSplitKCombinedParts(bool lean_stages,
                                      const GemmSplitKArgs& args, int32_t tiles,
                                      int shared_bytes, cudaStream_t stream) {
  if (lean_stages) {
    const void* func = reinterpret_cast<const void*>(
        RotatedLinearGemmSplitKCombinedPartsKernel<true>);
    const cudaError_t attr_status = EnsureGemmKernelAttributes(
        kGemmSlotSplitKCombinedLean, func, kMaxSharedBytes);
    if (attr_status != cudaSuccess) return attr_status;
    RotatedLinearGemmSplitKCombinedPartsKernel<true>
        <<<dim3(args.rows / kBlockRows, tiles, args.splits), kThreads,
           static_cast<size_t>(shared_bytes), stream>>>(args);
    return cudaGetLastError();
  }
  const void* func = reinterpret_cast<const void*>(
      RotatedLinearGemmSplitKCombinedPartsKernel<false>);
  const cudaError_t attr_status = EnsureGemmKernelAttributes(
      kGemmSlotSplitKCombinedLegacy, func, kMaxSharedBytes);
  if (attr_status != cudaSuccess) return attr_status;
  RotatedLinearGemmSplitKCombinedPartsKernel<false>
      <<<dim3(args.rows / kBlockRows, tiles, args.splits), kThreads,
         static_cast<size_t>(shared_bytes), stream>>>(args);
  return cudaGetLastError();
}

cudaError_t LaunchSplitKFinish(const GemmSplitKArgs& args, int32_t tiles,
                               cudaStream_t stream) {
  const dim3 grid(args.rows / kSplitKFinishRows, tiles);
  switch (args.splits) {
    case 2:
      RotatedLinearGemmSplitKFinishKernel<2>
          <<<grid, kSplitKFinishThreads, 0, stream>>>(args);
      break;
    case 3:
      RotatedLinearGemmSplitKFinishKernel<3>
          <<<grid, kSplitKFinishThreads, 0, stream>>>(args);
      break;
    case 4:
      RotatedLinearGemmSplitKFinishKernel<4>
          <<<grid, kSplitKFinishThreads, 0, stream>>>(args);
      break;
    case 5:
      RotatedLinearGemmSplitKFinishKernel<5>
          <<<grid, kSplitKFinishThreads, 0, stream>>>(args);
      break;
    case 6:
      RotatedLinearGemmSplitKFinishKernel<6>
          <<<grid, kSplitKFinishThreads, 0, stream>>>(args);
      break;
    case 7:
      RotatedLinearGemmSplitKFinishKernel<7>
          <<<grid, kSplitKFinishThreads, 0, stream>>>(args);
      break;
    default:
      RotatedLinearGemmSplitKFinishKernel<8>
          <<<grid, kSplitKFinishThreads, 0, stream>>>(args);
      break;
  }
  return cudaGetLastError();
}

int32_t ChooseSplitK(int32_t split_k_mode, int32_t stages_mode,
                     const GemmArgs& args, int32_t rows, int32_t tiles,
                     int32_t input_size, const int32_t* scratch,
                     size_t scratch_bytes) {
  if (split_k_mode == kLiteRtNvidiaRotatedLinearGemmSplitKOff ||
      scratch == nullptr || scratch_bytes == 0 || input_size < 2048) {
    return 1;
  }
  int32_t min_stages = input_size;
  for (int32_t i = 0; i < args.num_members; ++i) {
    const int bw = args.members[i].bit_width;
    const int stage_dims =
        stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesLean
            ? 128
            : (bw == 8 ? 64 : 128);
    min_stages = std::min<int32_t>(min_stages, input_size / stage_dims);
  }
  const int64_t blocks = static_cast<int64_t>(rows / kBlockRows) * tiles;
  const size_t per_split = static_cast<size_t>(rows) *
                           static_cast<size_t>(tiles) * kBlockCols *
                           sizeof(int32_t);
  if (per_split == 0 || scratch_bytes / per_split < 2) return 1;
  int32_t splits = 1;
  if (split_k_mode == kLiteRtNvidiaRotatedLinearGemmSplitKAuto) {
    const int32_t sms = GemmDeviceSmCount();
    if (blocks * 2 > sms) return 1;
    const int32_t by_sms = static_cast<int32_t>(sms / blocks);
    const int32_t by_scratch =
        static_cast<int32_t>(std::min<size_t>(8, scratch_bytes / per_split));
    splits = std::min<int32_t>(std::min<int32_t>(by_sms, by_scratch),
                               min_stages / 4);
    if (splits < 2) return 1;
  } else {
    splits = split_k_mode;
    if (splits < 2 || splits > 8 || splits > min_stages) return 1;
    if (static_cast<size_t>(splits) * per_split > scratch_bytes) return 1;
  }
  return splits;
}

size_t Align(size_t bytes) { return (bytes + 255) / 256 * 256; }

// The group launch's workspace: per key the int8 codes [rows * input_size]
// and the rows' offsets.
struct GroupWorkspace {
  size_t offsets;  // of a key's row offsets, from the key's start
  size_t key_bytes;
  size_t total;
};
GroupWorkspace GroupLayout(int32_t rows, int32_t input_size,
                           int32_t num_keys) {
  GroupWorkspace w{};
  w.offsets = Align(static_cast<size_t>(rows) * input_size);
  w.key_bytes = w.offsets + Align(static_cast<size_t>(rows) * sizeof(int32_t));
  w.total = w.key_bytes * static_cast<size_t>(num_keys);
  return w;
}

// The pipeline's workspace: per-key row scales and row sums, BF16 integer
// staging buffers for rotated keys only (d > 0; unrotated keys quantize x
// directly in prep), then the group launch's int8 codes and row offsets.
struct PipelineWorkspace {
  size_t row_scale_stride;
  size_t row_sum_offset;
  size_t integers_offset;
  size_t integers_stride;
  size_t group_offset;
  size_t total;
};
PipelineWorkspace PipelineLayout(int32_t rows, int32_t input_size,
                                 int32_t num_keys, int32_t num_rotated) {
  PipelineWorkspace w{};
  w.row_scale_stride = Align(static_cast<size_t>(rows) * sizeof(float));
  const size_t scales_total =
      w.row_scale_stride * static_cast<size_t>(num_keys);
  w.row_sum_offset = scales_total;
  w.integers_offset = w.row_sum_offset + scales_total;
  w.integers_stride =
      Align(static_cast<size_t>(rows) * input_size * sizeof(uint16_t));
  w.group_offset =
      w.integers_offset + w.integers_stride * static_cast<size_t>(num_rotated);
  w.total = w.group_offset + GroupLayout(rows, input_size, num_keys).total;
  return w;
}

int32_t CountRotatedKeys(const LiteRtNvidiaRotatedLinearPrefillKey* keys,
                         int32_t num_keys) {
  int32_t count = 0;
  for (int32_t k = 0; k < num_keys; ++k) {
    if (keys[k].d > 0) ++count;
  }
  return count;
}

bool ShapeSupported(int32_t rows, int32_t input_size) {
  return rows > 0 && rows % kBlockRows == 0 && input_size > 0 &&
         input_size % kLayoutChunk == 0 &&
         input_size <= kLiteRtNvidiaRotatedLinearGemmMaxInputSize;
}

bool MemberValid(const LiteRtNvidiaRotatedLinearGemmMember& member,
                 int32_t num_keys) {
  return member.key >= 0 && member.key < num_keys &&
         (member.bit_width == 2 || member.bit_width == 4 ||
          member.bit_width == 8) &&
         member.packed_weights != nullptr &&
         (reinterpret_cast<uintptr_t>(member.packed_weights) & 15u) == 0u &&
         member.scales != nullptr && member.weight_sums != nullptr &&
         member.output != nullptr && member.output_size >= 1 &&
         member.output_offset >= 0 &&
         static_cast<int64_t>(member.output_stride) >=
             static_cast<int64_t>(member.output_offset) + member.output_size &&
         (member.centered == 0 || member.centered == 1) &&
         (member.output_fp32 == 0 || member.output_fp32 == 1);
}

cudaError_t LaunchGemmBatches(
    const LiteRtNvidiaRotatedLinearGemmKey* keys,
    const LiteRtNvidiaRotatedLinearGemmMember* members, int32_t num_members,
    int32_t rows, int32_t input_size, char* group_base,
    const GroupWorkspace& group_layout, cudaStream_t stream,
    int32_t* split_k_scratch = nullptr, size_t split_k_scratch_bytes = 0) {
  const auto codes_of = [&](int32_t key) {
    return reinterpret_cast<int8_t*>(group_base + group_layout.key_bytes * key);
  };
  const auto offsets_of = [&](int32_t key) {
    return reinterpret_cast<int32_t*>(
        group_base + group_layout.key_bytes * key + group_layout.offsets);
  };
  const int32_t geometry_mode = GemmGeometryMode();
  const int32_t stages_mode = GemmStagesMode();
  const int32_t split_k_mode = GemmSplitKMode();
  const bool lean_stages =
      stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesLean;
  for (int32_t first = 0; first < num_members; first += kMaxMembers) {
    const int32_t count = std::min<int32_t>(kMaxMembers, num_members - first);
    GemmArgs args{};
    int32_t tiles = 0;
    int shared_bytes = 0;
    int lean_shared_bytes = 0;
    int32_t uniform_bits = members[first].bit_width;
    for (int32_t i = 0; i < count; ++i) {
      const LiteRtNvidiaRotatedLinearGemmMember& member = members[first + i];
      const LiteRtNvidiaRotatedLinearGemmKey& key = keys[member.key];
      GemmMemberArgs& m = args.members[i];
      m.codes = codes_of(member.key);
      m.row_offset = offsets_of(member.key);
      m.row_scale = key.row_scale;
      m.row_sum = key.row_sum;
      m.weights = member.packed_weights;
      m.scales = member.scales;
      m.weight_sums = member.weight_sums;
      m.output = member.output;
      m.output_size = member.output_size;
      m.output_stride = member.output_stride;
      m.output_offset = member.output_offset;
      m.bit_width = member.bit_width;
      m.centered = member.centered;
      m.output_fp32 = member.output_fp32;
      m.first_tile = tiles;
      m.scratch_first_tile = tiles;
      tiles += (member.output_size + kBlockCols - 1) / kBlockCols;
      shared_bytes = std::max(shared_bytes, SharedBytes(member.bit_width));
      lean_shared_bytes =
          std::max(lean_shared_bytes, LeanSharedBytes(member.bit_width));
      if (member.bit_width != uniform_bits) uniform_bits = 0;
    }
    args.num_members = count;
    args.input_size = input_size;
    const int32_t splits =
        ChooseSplitK(split_k_mode, stages_mode, args, rows, tiles, input_size,
                     split_k_scratch, split_k_scratch_bytes);
    if (splits >= 2) {
      GemmSplitKArgs finish_args{};
      finish_args.gemm = args;
      finish_args.scratch = split_k_scratch;
      finish_args.rows = rows;
      finish_args.total_tiles = tiles;
      finish_args.splits = splits;
      if (uniform_bits != 0) {
        const cudaError_t status = LaunchSplitKParts(
            stages_mode, uniform_bits, finish_args, tiles, stream);
        if (status != cudaSuccess) return status;
      } else {
        const cudaError_t status = LaunchSplitKCombinedParts(
            lean_stages, finish_args, tiles,
            lean_stages ? lean_shared_bytes : shared_bytes, stream);
        if (status != cudaSuccess) return status;
      }
      const cudaError_t finish_status =
          LaunchSplitKFinish(finish_args, tiles, stream);
      if (finish_status != cudaSuccess) return finish_status;
      continue;
    }
    if (uniform_bits == 0 ||
        (!lean_stages &&
         geometry_mode == kLiteRtNvidiaRotatedLinearGemmGeometryLegacy)) {
      const cudaError_t status =
          LaunchCombinedGemm(args, rows, tiles, shared_bytes, stream);
      if (status != cudaSuccess) return status;
      continue;
    }
    const cudaError_t status = LaunchUniformGemm(
        geometry_mode, stages_mode, uniform_bits, args, rows, tiles, stream);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// LiteRtNvidiaSetRotatedLinearPrefillCodesForTest's value; negative: the
// environment's choice.
std::atomic<int32_t> prefill_codes_override{-1};

// A LiteRtNvidiaRotatedLinearPrefillCodes.
int32_t PrefillCodesMode() {
  const int32_t forced = prefill_codes_override.load(std::memory_order_relaxed);
  if (forced >= 0) return forced;
  static const int32_t from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_PREFILL_CODES");
    if (value != nullptr && std::strcmp(value, "0") == 0) {
      return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearPrefillCodesOff);
    }
    if (value != nullptr && std::strcmp(value, "2") == 0) {
      return static_cast<int32_t>(
          kLiteRtNvidiaRotatedLinearPrefillCodesRotatedOnly);
    }
    if (value != nullptr && std::strcmp(value, "3") == 0) {
      return static_cast<int32_t>(
          kLiteRtNvidiaRotatedLinearPrefillCodesAlwaysCarry);
    }
    return static_cast<int32_t>(kLiteRtNvidiaRotatedLinearPrefillCodesOn);
  }();
  return from_environment;
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_gemm

extern "C" void LiteRtNvidiaSetRotatedLinearPrefillCodesForTest(int32_t mode) {
  int32_t stored = kLiteRtNvidiaRotatedLinearPrefillCodesOn;
  if (mode < 0) {
    stored = -1;
  } else if (mode == kLiteRtNvidiaRotatedLinearPrefillCodesOff ||
             mode == kLiteRtNvidiaRotatedLinearPrefillCodesRotatedOnly ||
             mode == kLiteRtNvidiaRotatedLinearPrefillCodesAlwaysCarry) {
    stored = mode;
  }
  litert::nvidia::rotated_linear_gemm::prefill_codes_override.store(
      stored, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetRotatedLinearGemmGeometryForTest(int32_t mode) {
  int32_t stored = kLiteRtNvidiaRotatedLinearGemmGeometryLegacy;
  if (mode < 0) {
    stored = -1;
  } else if (mode == kLiteRtNvidiaRotatedLinearGemmGeometryUniform ||
             mode == kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm) {
    stored = mode;
  }
  litert::nvidia::rotated_linear_gemm::gemm_geometry_override.store(
      stored, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetRotatedLinearGemmSmCountForTest(
    int32_t sm_count) {
  litert::nvidia::rotated_linear_gemm::gemm_sm_count_override.store(
      sm_count > 0 ? sm_count : 0, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetRotatedLinearGemmMaxBlocksPerSmForTest(
    int32_t blocks) {
  litert::nvidia::rotated_linear_gemm::gemm_max_blocks_override.store(
      blocks > 0 ? blocks : 0, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetRotatedLinearGemmStagesForTest(int32_t mode) {
  int32_t stored = kLiteRtNvidiaRotatedLinearGemmStagesOff;
  if (mode < 0) {
    stored = -1;
  } else if (mode == kLiteRtNvidiaRotatedLinearGemmStagesLean ||
             mode == kLiteRtNvidiaRotatedLinearGemmStagesWholeLine) {
    stored = mode;
  }
  litert::nvidia::rotated_linear_gemm::gemm_stages_override.store(
      stored, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetRotatedLinearGemmSplitKForTest(int32_t mode) {
  int32_t stored = kLiteRtNvidiaRotatedLinearGemmSplitKOff;
  if (mode < 0) {
    stored = -1;
  } else if (mode >= 1 && mode <= 8) {
    stored = mode;
  }
  litert::nvidia::rotated_linear_gemm::gemm_split_k_override.store(
      stored, std::memory_order_relaxed);
}

extern "C" bool LiteRtNvidiaRotatedLinearGemmSupports(int32_t rows,
                                                      int32_t input_size,
                                                      int32_t bit_width) {
  return litert::nvidia::rotated_linear_gemm::ShapeSupported(rows,
                                                             input_size) &&
         (bit_width == 2 || bit_width == 4 || bit_width == 8);
}

extern "C" bool LiteRtNvidiaRotatedLinearGemmAvailable() {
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
         shared_memory >=
             litert::nvidia::rotated_linear_gemm::kMaxSharedBytes;
}

extern "C" size_t LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(
    int32_t rows, int32_t input_size, int32_t num_keys) {
  using namespace litert::nvidia::rotated_linear_gemm;
  if (!ShapeSupported(rows, input_size) || num_keys < 1) return 0;
  return GroupLayout(rows, input_size, num_keys).total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearGemmGroup(
    const LiteRtNvidiaRotatedLinearGemmKey* keys, int32_t num_keys,
    const LiteRtNvidiaRotatedLinearGemmMember* members, int32_t num_members,
    int32_t rows, int32_t input_size, void* workspace, cudaStream_t stream) {
  using namespace litert::nvidia::rotated_linear_gemm;
  if (!ShapeSupported(rows, input_size) || keys == nullptr || num_keys < 1 ||
      members == nullptr || num_members < 1 || workspace == nullptr ||
      (reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u) {
    return cudaErrorInvalidValue;
  }
  for (int32_t k = 0; k < num_keys; ++k) {
    if (keys[k].integers == nullptr || keys[k].row_scale == nullptr) {
      return cudaErrorInvalidValue;
    }
  }
  for (int32_t i = 0; i < num_members; ++i) {
    if (!MemberValid(members[i], num_keys) ||
        (members[i].centered != 0 &&
         keys[members[i].key].row_sum == nullptr)) {
      return cudaErrorInvalidValue;
    }
  }
  cudaError_t status = cudaSuccess;
  const GroupWorkspace layout = GroupLayout(rows, input_size, num_keys);
  char* base = static_cast<char*>(workspace);
  const auto codes_of = [&](int32_t key) {
    return reinterpret_cast<int8_t*>(base + layout.key_bytes * key);
  };
  const auto offsets_of = [&](int32_t key) {
    return reinterpret_cast<int32_t*>(base + layout.key_bytes * key +
                                      layout.offsets);
  };
  for (int32_t first = 0; first < num_keys; first += kMaxKeys) {
    const int32_t count = std::min<int32_t>(kMaxKeys, num_keys - first);
    PrepArgs args{};
    for (int32_t k = 0; k < count; ++k) {
      args.source[k] =
          static_cast<const __nv_bfloat16*>(keys[first + k].integers);
      args.codes[k] = codes_of(first + k);
      args.row_offset[k] = offsets_of(first + k);
    }
    args.input_size = input_size;
    status = LaunchPrepBatch(args, rows, count, stream);
    if (status != cudaSuccess) return status;
  }
  return LaunchGemmBatches(keys, members, num_members, rows, input_size, base,
                           layout, stream);
}

extern "C" bool LiteRtNvidiaRotatedLinearPrefillGroupSupports(
    int32_t rows, int32_t input_size,
    const LiteRtNvidiaRotatedLinearPrefillKey* keys, int32_t num_keys) {
  using namespace litert::nvidia::rotated_linear_gemm;
  if (!ShapeSupported(rows, input_size) || keys == nullptr || num_keys < 1 ||
      num_keys > kMaxPipelineKeys) {
    return false;
  }
  for (int32_t k = 0; k < num_keys; ++k) {
    const LiteRtNvidiaRotatedLinearPrologueShape shape = {
        rows,
        input_size,
        keys[k].d,
        keys[k].two_stage,
        kLiteRtNvidiaRotatedLinearQuantMain,
        kLiteRtNvidiaRotatedLinearEmitInteger};
    if (!LiteRtNvidiaRotatedLinearPrologueSupports(&shape)) return false;
  }
  return true;
}

extern "C" size_t LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(
    int32_t rows, int32_t input_size, int32_t num_keys) {
  using namespace litert::nvidia::rotated_linear_gemm;
  if (!ShapeSupported(rows, input_size) || num_keys < 1 ||
      num_keys > kMaxPipelineKeys) {
    return 0;
  }
  return PipelineLayout(rows, input_size, num_keys, num_keys).total;
}

extern "C" size_t LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
    int32_t rows, int32_t input_size,
    const LiteRtNvidiaRotatedLinearPrefillKey* keys, int32_t num_keys) {
  using namespace litert::nvidia::rotated_linear_gemm;
  if (!LiteRtNvidiaRotatedLinearPrefillGroupSupports(rows, input_size, keys,
                                                     num_keys)) {
    return 0;
  }
  return PipelineLayout(rows, input_size, num_keys,
                        CountRotatedKeys(keys, num_keys))
      .total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
    const void* x, const LiteRtNvidiaRotatedLinearPrefillKey* keys,
    int32_t num_keys, const LiteRtNvidiaRotatedLinearGemmMember* members,
    int32_t num_members, int32_t rows, int32_t input_size, void* workspace,
    cudaStream_t stream) {
  using namespace litert::nvidia::rotated_linear_gemm;
  if (x == nullptr || members == nullptr || num_members < 1 ||
      workspace == nullptr ||
      (reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u ||
      !LiteRtNvidiaRotatedLinearPrefillGroupSupports(rows, input_size, keys,
                                                     num_keys)) {
    return cudaErrorInvalidValue;
  }
  // Validate every key and member before launching any kernel.
  for (int32_t k = 0; k < num_keys; ++k) {
    if ((keys[k].d > 0 && keys[k].rot_d == nullptr) ||
        (keys[k].two_stage != 0 && keys[k].rot_m == nullptr)) {
      return cudaErrorInvalidValue;
    }
  }
  bool centered_key[kMaxPipelineKeys] = {};
  for (int32_t i = 0; i < num_members; ++i) {
    if (!MemberValid(members[i], num_keys)) {
      return cudaErrorInvalidValue;
    }
    if (members[i].centered != 0) centered_key[members[i].key] = true;
  }
  cudaError_t status = cudaSuccess;

  const int32_t num_rotated = CountRotatedKeys(keys, num_keys);
  const PipelineWorkspace layout =
      PipelineLayout(rows, input_size, num_keys, num_rotated);
  const GroupWorkspace group_layout = GroupLayout(rows, input_size, num_keys);
  char* base = static_cast<char*>(workspace);
  char* group_base = base + layout.group_offset;

  const auto codes_of = [&](int32_t key) {
    return reinterpret_cast<int8_t*>(group_base + group_layout.key_bytes * key);
  };
  const auto offsets_of = [&](int32_t key) {
    return reinterpret_cast<int32_t*>(
        group_base + group_layout.key_bytes * key + group_layout.offsets);
  };

  // A rotated key's prologue stores the key's codes and row offsets where the
  // GEMM reads them, and the first of them to do so stores the first
  // unrotated key's too (unless the switch leaves the unrotated keys to the
  // prep kernel): it holds the rows of x. A rotated key whose shape or
  // operands that launch does not take gets the prologue's BF16 integers in
  // its staging slot, and the prep kernel after it; so do the other unrotated
  // keys, from x. (The staging slot of a key whose prologue stored the codes
  // stays unused: the workspace's layout is the same either way.)
  constexpr int32_t kMaxFp32PiggybackInputSize = 4096;
  const int32_t codes_mode = PrefillCodesMode();
  const bool codes_enabled =
      codes_mode != kLiteRtNvidiaRotatedLinearPrefillCodesOff;
  LiteRtNvidiaRotatedLinearGemmKey group_keys[kMaxPipelineKeys];
  float* key_scales[kMaxPipelineKeys];
  float* key_sums[kMaxPipelineKeys];
  bool key_needs_prep[kMaxPipelineKeys];
  int32_t first_unrotated = -1;
  for (int32_t k = 0; k < num_keys; ++k) {
    key_scales[k] =
        reinterpret_cast<float*>(base + layout.row_scale_stride * k);
    key_sums[k] = centered_key[k]
                      ? reinterpret_cast<float*>(base + layout.row_sum_offset +
                                                 layout.row_scale_stride * k)
                      : nullptr;
    group_keys[k].row_scale = key_scales[k];
    group_keys[k].row_sum = key_sums[k];
    // Unrotated key: RotatedLinearGemmPrepKernel quantizes BF16 x directly.
    group_keys[k].integers = x;
    key_needs_prep[k] = true;
    if (keys[k].d == 0 && first_unrotated < 0) first_unrotated = k;
  }
  bool unrotated_carried = false;
  int32_t rot_slot = 0;
  for (int32_t k = 0; k < num_keys; ++k) {
    if (keys[k].d == 0) continue;
    char* integers =
        base + layout.integers_offset + layout.integers_stride * rot_slot++;
    group_keys[k].integers = integers;
    const LiteRtNvidiaRotatedLinearPrologueShape shape = {
        rows,
        input_size,
        keys[k].d,
        keys[k].two_stage,
        kLiteRtNvidiaRotatedLinearQuantMain,
        kLiteRtNvidiaRotatedLinearEmitInteger};
    if (codes_enabled) {
      const LiteRtNvidiaRotatedLinearCodesOutput codes = {
          codes_of(k), offsets_of(k), key_scales[k], key_sums[k], nullptr};
      const bool carry_allowed =
          codes_mode == kLiteRtNvidiaRotatedLinearPrefillCodesAlwaysCarry ||
          (codes_mode == kLiteRtNvidiaRotatedLinearPrefillCodesOn &&
           (input_size <= kMaxFp32PiggybackInputSize ||
            LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape)));
      const bool carry =
          carry_allowed && first_unrotated >= 0 && !unrotated_carried;
      LiteRtNvidiaRotatedLinearCodesOutput carried = {};
      if (carry) {
        carried.codes = codes_of(first_unrotated);
        carried.row_offset = offsets_of(first_unrotated);
        carried.row_scale = key_scales[first_unrotated];
        carried.row_sum = key_sums[first_unrotated];
      }
      status = LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &shape, x, keys[k].rot_d, keys[k].rot_m, &codes,
          carry ? &carried : nullptr, kLiteRtNvidiaRotatedLinearCodesMathAuto,
          stream);
      if (status == cudaSuccess) {
        key_needs_prep[k] = false;
        if (carry) {
          unrotated_carried = true;
          key_needs_prep[first_unrotated] = false;
        }
        continue;
      }
      if (status != cudaErrorNotSupported) return status;
    }
    status = LiteRtNvidiaLaunchRotatedLinearPrologue(
        &shape, x, keys[k].rot_d, keys[k].rot_m, integers, key_scales[k],
        key_sums[k], stream);
    if (status != cudaSuccess) return status;
  }
  int32_t prep_keys[kMaxPipelineKeys];
  int32_t num_prep_keys = 0;
  for (int32_t k = 0; k < num_keys; ++k) {
    if (key_needs_prep[k]) prep_keys[num_prep_keys++] = k;
  }

  for (int32_t first = 0; first < num_prep_keys; first += kMaxKeys) {
    const int32_t count = std::min<int32_t>(kMaxKeys, num_prep_keys - first);
    PrepArgs args{};
    for (int32_t k = 0; k < count; ++k) {
      const int32_t key_idx = prep_keys[first + k];
      args.source[k] =
          static_cast<const __nv_bfloat16*>(group_keys[key_idx].integers);
      args.codes[k] = codes_of(key_idx);
      args.row_offset[k] = offsets_of(key_idx);
      if (keys[key_idx].d == 0) {
        args.row_scale[k] = key_scales[key_idx];
        args.row_sum[k] = key_sums[key_idx];
        args.quantize[k] = 1;
      }
    }
    args.input_size = input_size;
    status = LaunchPrepBatch(args, rows, count, stream);
    if (status != cudaSuccess) return status;
  }
  int32_t* split_k_scratch =
      num_rotated > 0
          ? reinterpret_cast<int32_t*>(base + layout.integers_offset)
          : nullptr;
  const size_t split_k_scratch_bytes =
      layout.integers_stride * static_cast<size_t>(num_rotated);
  return LaunchGemmBatches(group_keys, members, num_members, rows, input_size,
                           group_base, group_layout, stream, split_k_scratch,
                           split_k_scratch_bytes);
}
