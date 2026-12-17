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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_limits.h"

// Activation quantization mode for the odml.rotated_linear prologue kernel.
enum LiteRtNvidiaRotatedLinearQuant : int32_t {
  // "float": activation is the rotated row rounded to BF16; row_scale is 1.
  kLiteRtNvidiaRotatedLinearQuantNone = 0,
  // "spec": dynamic asymmetric INT8 quantization of each rotated row.
  kLiteRtNvidiaRotatedLinearQuantMain = 1,
  // "reference": also dynamically quantize the rows entering stage d (d values
  // per block) and stage m (m values per column).
  kLiteRtNvidiaRotatedLinearQuantAll = 2,
};

// Output representation of `activation` when quant != None.
enum LiteRtNvidiaRotatedLinearEmit : int32_t {
  // Default: dequantized x_hat = (q - zp) * scale rounded to BF16 (or the
  // rotated row itself when quant == None).
  kLiteRtNvidiaRotatedLinearEmitDequantized = 0,
  // Integer q - zp in [-255, 255] stored in BF16 (or the rotated row when
  // quant == None); caller scales the downstream product by row_scale.
  kLiteRtNvidiaRotatedLinearEmitInteger = 1,
};

// Shape and mode of LiteRtNvidiaLaunchRotatedLinearPrologue.
struct LiteRtNvidiaRotatedLinearPrologueShape {
  int32_t rows;        // >= 1
  int32_t input_size;  // I: 1 <= I <= 8192
  // 0: no rotation (requires two_stage == 0), else 1 <= d <= 256 and I % d == 0
  int32_t d;
  // 0 or 1; if 1, requires d > 0 and m = I / d <= 256
  int32_t two_stage;
  int32_t quant;  // LiteRtNvidiaRotatedLinearQuant in {0, 1, 2}
  int32_t emit;   // LiteRtNvidiaRotatedLinearEmit in {0, 1}
};

// Whether LiteRtNvidiaLaunchRotatedLinearPrologue supports `shape`.
extern "C" bool LiteRtNvidiaRotatedLinearPrologueSupports(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape);

// Fused rotation + dynamic INT8 quantizer + float row sum for
// odml.rotated_linear in one launch (one CTA per row, no workspace):
//   x          BF16 [rows, I]
//   rot_d      FP32 [d, d] row-major (required when d > 0, ignored when d == 0)
//   rot_m      FP32 [m, m] row-major (required when two_stage != 0, ignored
//              otherwise), where m = I / d
//   activation BF16 [rows, I]:
//              - quant == None: rotated row rounded to BF16
//              - quant != None, emit == 0: (q - zp) * scale rounded to BF16
//              - quant != None, emit == 1: (q - zp) stored in BF16
//   row_scale  FP32 [rows] or nullptr: rotated row's dynamic INT8 scale (1.0f
//              when quant == None), regardless of `emit`; skipped if nullptr
//   row_sum    FP32 [rows] or nullptr: sum of the float rotated row (for
//              centered INT2); skipped if nullptr
//
// Stage d (when d > 0, row read as [m, d]):
//   y[b][o] = sum_{i=0..d-1} in[b][i] * rot_d[o * d + i]
// Stage m (when two_stage != 0, y read as [m, d]):
//   z[p][j] = sum_{k=0..m-1} rot_m[p * m + k] * in[k][j]
// With quant == QuantAll, each block of d values entering stage d and each
// column of m values entering stage m is replaced by its dynamic INT8 integers
// (q - zp), and the stage output is multiplied by that block/column's scale.
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrologue(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape, const void* x,
    const float* rot_d, const float* rot_m, void* activation, float* row_scale,
    float* row_sum, cudaStream_t stream);

// Controls whether LiteRtNvidiaLaunchRotatedLinearPrologue delegates
// small-batch out-of-place BF16 rotations (quant == None, row_scale == nullptr,
// row_sum == nullptr, activation != x, and automatic tile count > 1) to
// LiteRtNvidiaLaunchRotatedLinearRotation. On by default unless the environment
// has LITERT_NVIDIA_ROTATED_LINEAR_PROLOGUE_TILED=0 (read once per process).
// For tests: 1 turns delegation on and 0 off whatever the environment says; a
// negative value goes back to the environment's choice. Output bits are
// identical either way.
extern "C" void LiteRtNvidiaSetRotatedLinearPrologueTiledForTest(
    int32_t enabled);

// Output format of LiteRtNvidiaLaunchRotatedLinearRotation.
enum LiteRtNvidiaRotatedLinearRotationOut : int32_t {
  // FP32 [rows, input_size] rotated rows plus optional per-tile (min, max)
  // pairs [rows, tiles, 2] for downstream group GEMV quantization.
  kLiteRtNvidiaRotatedLinearRotationOutFp32 = 0,
  // BF16 [rows, input_size] rounded once at the end, no tile ranges
  // (bit-identical to LiteRtNvidiaLaunchRotatedLinearPrologue with
  // quant == None).
  kLiteRtNvidiaRotatedLinearRotationOutBf16 = 1,
};

// Shape and output format of LiteRtNvidiaLaunchRotatedLinearRotation.
struct LiteRtNvidiaRotatedLinearRotationShape {
  int32_t rows;        // >= 1
  int32_t input_size;  // I: 1 <= I <= 8192
  int32_t d;           // 1 <= d <= 256 and I % d == 0
  int32_t two_stage;   // 0 or 1; if 1, m = I / d <= 256
  int32_t out_format;  // LiteRtNvidiaRotatedLinearRotationOut in {0, 1}
};

// Whether LiteRtNvidiaLaunchRotatedLinearRotation supports `shape`.
extern "C" bool LiteRtNvidiaRotatedLinearRotationSupports(
    const LiteRtNvidiaRotatedLinearRotationShape* shape);

// Row-stride padding multiple (in (min, max) pairs) for `tile_ranges` emitted
// by LiteRtNvidiaLaunchRotatedLinearRotation. Each row occupies
// `((tiles + 15) / 16) * 16` pairs, with (0.0f, 0.0f) written by tile 0 into
// the trailing padding slots [tiles, padded_tiles).
constexpr int32_t kLiteRtNvidiaRotatedLinearTileRangePad = 16;

// Number of output-column tiles (grid.y) used by
// LiteRtNvidiaLaunchRotatedLinearRotation for `shape`, or 0 if unsupported.
// Callers size `tile_ranges` as `rows * roundup(tiles, 16) * 2` floats when
// out_format == Fp32 and tile_ranges != nullptr.
extern "C" int32_t LiteRtNvidiaRotatedLinearRotationTiles(
    const LiteRtNvidiaRotatedLinearRotationShape* shape);

// Overrides the column-tile count for tests: > 0 forces min(forced, max_tiles)
// (clamped to >= 1); <= 0 restores automatic selection.
extern "C" void LiteRtNvidiaSetRotatedLinearRotationTilesForTest(
    int32_t forced_tiles);

// Shared-memory layout of the vectorized column-tiled rotation body
// (RotationTileFastBody in rotated_linear_rotation.cuh) for one launch.
struct LiteRtNvidiaRotatedLinearRotationPlan {
  int32_t swizzle;       // 1 when d % 32 == 0: the staged row is XOR-swizzled
  int32_t small_cta;     // 1 when a tile's work fits a 128-thread CTA
  int32_t x_stride4;     // float4 row stride of the staged input row [m, d]
  int32_t tile_stride4;  // float4 row stride of the stage-d tile (0: one stage)
  int32_t rd_stride4;    // float4 row stride of staged rot_d rows (0: global)
  int32_t rm_stride4;    // float4 row stride of staged rot_m (0: global)
  size_t smem_bytes;     // dynamic shared memory of a CTA
};

// Plans the vectorized body for `shape` split into `tiles` column tiles with
// at most `smem_budget` bytes of dynamic shared memory per CTA (clamped to
// the kernels' 64 KiB maximum): the row and stage-d tile always, then this
// tile's rot_d rows and rot_m while they fit. Returns false, leaving `plan`
// untouched, when the vectorized body does not apply: unsupported shape,
// `tiles` outside [1, d / 4], d or (two-stage) m not a multiple of 4,
// operands not aligned as LiteRtNvidiaLaunchRotatedLinearRotation documents,
// or the row and tile alone exceeding the budget.
extern "C" bool LiteRtNvidiaPlanRotatedLinearRotation(
    const LiteRtNvidiaRotatedLinearRotationShape* shape, const void* x,
    const float* rot_d, const float* rot_m, const void* output, int32_t tiles,
    size_t smem_budget, LiteRtNvidiaRotatedLinearRotationPlan* plan);

// Column-tiled 1- or 2-stage Kronecker rotation launch:
//   grid = (rows, tiles), splitting output columns [0, d) across CTAs without
//   redundant work or cross-CTA dependencies.
//   x           BF16 [rows, I]
//   rot_d       FP32 [d, d] row-major (required)
//   rot_m       FP32 [m, m] row-major (required when two_stage != 0)
//   output      FP32 [rows, I] (out_format == Fp32) or BF16 [rows, I] (Bf16);
//               must not alias `x` (out-of-place only; rejected if output == x)
//   tile_ranges FP32 [rows, roundup(tiles, 16), 2] or nullptr (must be nullptr
//               when out_format == Bf16): per-tile (min, max) pairs clamped to
//               include 0 (min <= 0, max >= 0), padded to a multiple of 16
//               pairs per row with (0.0f, 0.0f) written by tile 0.
//   tiles       0 selects LiteRtNvidiaRotatedLinearRotationTiles(shape);
//               > 0 launches that exact column-tile count, validated against
//               [1, max_tiles] where max_tiles = (d % 4 == 0) ? d / 4 : d.
// Alignment: the vectorized fast path requires 16-byte alignment for `rot_d`,
// `rot_m`, and FP32 `output` (and 8-byte alignment for `x` and BF16 `output`);
// unaligned pointers fall back to the scalar tiled kernel.
// Every element uses the exact ascending fmaf chain of
// LiteRtNvidiaLaunchRotatedLinearPrologue.
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearRotation(
    const LiteRtNvidiaRotatedLinearRotationShape* shape, const void* x,
    const float* rot_d, const float* rot_m, void* output, float* tile_ranges,
    int32_t tiles, cudaStream_t stream);

// The layout of a key's int8 codes as the prefill GEMM reads them
// (rotated_linear_gemm.h): by tile of 128 rows, then by chunk of 128 input
// dims, then by row of the tile, so that a block of the GEMM copies contiguous
// tiles.
inline constexpr int32_t kLiteRtNvidiaRotatedLinearCodesTileRows = 128;
inline constexpr int32_t kLiteRtNvidiaRotatedLinearCodesChunk = 128;

// Byte offset of the code of (row, k) in a key's codes buffer of
// [rows * input_size] bytes (rows and input_size multiples of 128).
inline constexpr size_t LiteRtNvidiaRotatedLinearCodesOffset(
    int32_t row, int32_t k, int32_t input_size) {
  return static_cast<size_t>(row / kLiteRtNvidiaRotatedLinearCodesTileRows) *
             static_cast<size_t>(kLiteRtNvidiaRotatedLinearCodesTileRows) *
             static_cast<size_t>(input_size) +
         static_cast<size_t>(k / kLiteRtNvidiaRotatedLinearCodesChunk) *
             static_cast<size_t>(kLiteRtNvidiaRotatedLinearCodesTileRows *
                                 kLiteRtNvidiaRotatedLinearCodesChunk) +
         static_cast<size_t>(row % kLiteRtNvidiaRotatedLinearCodesTileRows) *
             static_cast<size_t>(kLiteRtNvidiaRotatedLinearCodesChunk) +
         static_cast<size_t>(k % kLiteRtNvidiaRotatedLinearCodesChunk);
}

// One key's outputs of LiteRtNvidiaLaunchRotatedLinearPrologueCodes: what the
// prefill GEMM reads of the key. With q the dynamic INT8 code of a value and
// zp the row's zero point (the q - zp of
// LiteRtNvidiaLaunchRotatedLinearPrologue with emit == Integer),
//   sum_k q[k] * w[k] - zp * sum_k w[k] = sum_k (q[k] - zp) * w[k]
// exactly, so the codes are q itself and the row's offset is zp.
struct LiteRtNvidiaRotatedLinearCodesOutput {
  // [rows * input_size] at LiteRtNvidiaRotatedLinearCodesOffset: q in
  // [-128, 127]; 4-byte aligned.
  int8_t* codes;
  int32_t* row_offset;  // [rows]: zp
  float* row_scale;     // [rows]: the row's dynamic INT8 scale
  // [rows] or nullptr: the sum of the row's float values, in the order of
  // LiteRtNvidiaLaunchRotatedLinearPrologue for the rotated key and in the
  // order of the prefill GEMM's prep kernel for the unrotated key (256
  // threads, each adding the quads tid, tid + 256, ... of the row value by
  // value; a shuffle-down reduction per warp; the warps in ascending order).
  float* row_sum;
  // FP32 [rows, input_size] row-major or nullptr: the rotated rows the
  // quantizer read, for tests; 16-byte aligned. Must be nullptr for the
  // unrotated key.
  float* rotated_fp32;
};

// The arithmetic of the rotation of
// LiteRtNvidiaLaunchRotatedLinearPrologueCodes.
enum LiteRtNvidiaRotatedLinearCodesMath : int32_t {
  // The launch chooses: the tensor cores where they are enabled and take the
  // shape (see LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest), else
  // Fp32.
  kLiteRtNvidiaRotatedLinearCodesMathAuto = 0,
  // The exact ascending fmaf chains of LiteRtNvidiaLaunchRotatedLinearPrologue:
  // every output is bit-identical to that launch followed by the GEMM's prep.
  kLiteRtNvidiaRotatedLinearCodesMathFp32 = 1,
};

// LiteRtNvidiaLaunchRotatedLinearPrologue for a rotated key (shape->d > 0,
// shape->quant == Main; shape->emit is not read) of the prefill GEMM, storing
// the GEMM's operands directly: the key's int8 codes in the GEMM's layout, the
// rows' offsets, scales and (optionally) sums. One launch, no workspace, no
// host state: it can be captured in a CUDA graph.
//
// With `unrotated` != nullptr the launch also stores the same for the
// unrotated key of the same x, the dynamic INT8 quantization of the rows of x
// themselves (a row is in the block's shared memory for the rotation): what
// the prefill GEMM's prep kernel stores for an unrotated key, bit for bit,
// without its launch.
//
// Returns cudaErrorInvalidValue for arguments outside the contract, and
// cudaErrorNotSupported, having launched nothing, for a shape or operands the
// fused kernels do not take: rows or input_size not a multiple of 128, d or
// (two-stage) m not a multiple of 4, x not 8-byte aligned, rot_d or rot_m not
// 16-byte aligned, or a row that does not fit the kernels' shared memory.
// The caller then runs LiteRtNvidiaLaunchRotatedLinearPrologue and the GEMM's
// prep instead.
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape, const void* x,
    const float* rot_d, const float* rot_m,
    const LiteRtNvidiaRotatedLinearCodesOutput* rotated,
    const LiteRtNvidiaRotatedLinearCodesOutput* unrotated, int32_t math,
    cudaStream_t stream);

// The rotation of LiteRtNvidiaLaunchRotatedLinearPrologueCodes on the tensor
// cores, for the wide two-stage shapes (m, d) in {(64, 128), (64, 64),
// (32, 64)}, on a device of compute capability 8.0 or newer whose blocks have
// the shared memory for a row and rot_d. Every product is a TF32 (m16n8k8)
// tensor-core product of operands split into two TF32 halves, hi(v) + lo(v) =
// v to 2^-22:
//   hi(v) = v rounded to TF32's 11 significant bits, half away from zero
//           (non-finite values kept unchanged so NaN is not lost)
//   lo(v) = hi(v - hi(v))
//   stage d, y[b][o]: for each 8 input dims in turn, the products with
//     hi(rot_d), then those with lo(rot_d), added to one accumulator (x is
//     BF16, which TF32 holds exactly)
//   stage m, z[p][j]: for each 8 rows in turn, hi(rot_m) hi(y), then
//     hi(rot_m) lo(y), then lo(rot_m) hi(y), added to one accumulator
// The rotated rows are therefore those of the FP32 chains to about 1e-6 of a
// row's values and not to the bit: an INT8 code in some tens of thousands
// differs by one from Fp32's. The quantizer, the row sum and everything
// after them are exact on the rows the kernel rotated. The unrotated key does
// not depend on the rotation: it keeps its bits.
//
// On by default unless the environment has
// LITERT_NVIDIA_ROTATED_LINEAR_PROLOGUE_TC=0 (read once per process). For
// tests: 1 turns the tensor cores on and 0 off whatever the environment says,
// a negative value goes back to the environment's choice. Shapes and devices
// they do not take run Fp32.
extern "C" void LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest(
    int32_t enabled);

// The blocks of a tensor-core launch, each of which takes every `blocks`-th
// row, for tests: > 0 forces min(blocks, rows); <= 0 restores the device's
// number of concurrent blocks. A row's results do not depend on it.
extern "C" void LiteRtNvidiaSetRotatedLinearPrologueTensorCoreBlocksForTest(
    int32_t blocks);

// Whether a launch of `shape` with math == Auto would run on the tensor cores
// of the current device as the switch stands (operands aligned as the launch
// documents).
extern "C" bool LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_H_
