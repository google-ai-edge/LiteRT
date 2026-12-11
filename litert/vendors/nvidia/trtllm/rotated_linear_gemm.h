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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_GEMM_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_GEMM_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

// The prefill products of odml.rotated_linear composites that share an input:
// many activation rows (a prefill chunk) times the raw INT2, INT4 or INT8
// weights of every member, on the int8 tensor cores.
//
// A member's activation is a key: the rows after the key's rotation and the
// dynamic INT8 quantizer, as the exact integers a = q - zp in [-255, 255]
// with the row's scale (LiteRtNvidiaLaunchRotatedLinearPrologue with
// emit == Integer). A row spans at most 255 codes, so a + c fits int8 for a
// per-row offset c, and
//   sum_k a[r][k] * code[n][k] =
//       sum_k (a[r][k] + c[r]) * code[n][k] - c[r] * W[n],
//   W[n] = sum_k code[n][k],
// holds exactly: the first sum accumulates in int32 over the whole input, and
// W is a constant of the weights. Nothing is requantized and no float enters
// before the epilogue, which is the batched GEMV group's
// (LiteRtNvidiaLaunchBf16SubbyteGemvGroup with a DynamicInt8 activation):
//   t = __fmul_rn(__fmul_rn(float(acc), row_scale[r]), s[n]);
//   centered: t = fmaf(__fmul_rn(0.5f, s[n]), row_sum[r], t);
//   y = __float2bfloat16_rn(t)   (or t itself with output_fp32).
// A prefill row therefore gets what the same row gets in a decode step, up to
// the order in which the two reduce row_sum (unconditionally for INT2 and INT4
// weights, where sum|a*code| < 2^24; for INT8 weights while decode's FP32
// partial sums stay below 2^24, past which prefill's int32 sum stays exact and
// can differ from decode in the last FP32 bit).

// The activation rows of a block of the GEMM: rows are a multiple of it.
inline constexpr int32_t kLiteRtNvidiaRotatedLinearGemmTileRows = 128;
// The most members one GEMM launch and the most keys one prep launch take; a
// call with more splits into several launches.
inline constexpr int32_t kLiteRtNvidiaRotatedLinearGemmMaxMembers = 8;
inline constexpr int32_t kLiteRtNvidiaRotatedLinearGemmMaxKeys = 8;
// The most keys one LiteRtNvidiaLaunchRotatedLinearPrefillGroup call takes.
inline constexpr int32_t kLiteRtNvidiaRotatedLinearPrefillMaxKeys = 64;
// The widest input (LiteRtNvidiaLaunchRotatedLinearPrologue's).
inline constexpr int32_t kLiteRtNvidiaRotatedLinearGemmMaxInputSize = 8192;

// One activation key of LiteRtNvidiaLaunchRotatedLinearGemmGroup.
struct LiteRtNvidiaRotatedLinearGemmKey {
  // BF16 [rows, input_size]: the exact integers a = q - zp in [-255, 255],
  // every row spanning at most 255 (min(0, min a) to max a).
  const void* integers;
  // FP32 [rows]: the rows' quantization scales.
  const float* row_scale;
  // FP32 [rows]: the sums of the float rows, for centered members; null when
  // no centered member reads the key.
  const float* row_sum;
};

// One member projection of a group.
struct LiteRtNvidiaRotatedLinearGemmMember {
  int32_t key;        // index into the keys
  int32_t bit_width;  // 2, 4 or 8
  // Raw TFLite row-major two's-complement codes [output_size, input_size *
  // bit_width / 8], the least significant code of a byte first; 16-byte
  // aligned.
  const uint8_t* packed_weights;
  const float* scales;  // FP32 [output_size]
  // FP32 [output_size]: W[n] = sum_k code[n][k], an exact integer
  // (RotatedLinearGemmWeightSums in rotated_linear_gemm_reference.h).
  const float* weight_sums;
  // Output base; row r, channel n is written at
  // output[r * output_stride + output_offset + n], and nothing else is.
  void* output;
  int32_t output_size;    // >= 1
  int32_t output_stride;  // elements per row (>= output_offset + output_size)
  int32_t output_offset;  // column offset (>= 0)
  // 0 or 1; 1 adds fmaf(0.5f * s[n], row_sum[r], t): the codes stand for
  // 2q + 1 at half the scale.
  int32_t centered;
  // 0 or 1; 1 writes FP32 `t` (output is float*), 0 writes BF16.
  int32_t output_fp32;
};

// rows a positive multiple of 128, input_size a positive multiple of 128 of at
// most 8192, bit_width 2, 4 or 8.
extern "C" bool LiteRtNvidiaRotatedLinearGemmSupports(int32_t rows,
                                                      int32_t input_size,
                                                      int32_t bit_width);

// Whether the current device can run the kernels (compute capability 8.0 or
// newer with about 86 KB of opt-in shared memory per block).
extern "C" bool LiteRtNvidiaRotatedLinearGemmAvailable();

// The bytes of LiteRtNvidiaLaunchRotatedLinearGemmGroup's workspace (0 for an
// unsupported shape or num_keys < 1). The launch writes every byte it reads.
extern "C" size_t LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(
    int32_t rows, int32_t input_size, int32_t num_keys);

// One prep launch per 8 keys (the rows' offsets and int8 codes) and one GEMM
// launch per 8 members. Members may share keys and output buffers (disjoint
// columns). `workspace` must be 16-byte aligned and at least
// LiteRtNvidiaRotatedLinearGemmWorkspaceBytes bytes. No host state outlives
// the call and nothing is read back: the launches can be captured in a CUDA
// graph.
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearGemmGroup(
    const LiteRtNvidiaRotatedLinearGemmKey* keys, int32_t num_keys,
    const LiteRtNvidiaRotatedLinearGemmMember* members, int32_t num_members,
    int32_t rows, int32_t input_size, void* workspace, cudaStream_t stream);

// One activation key of LiteRtNvidiaLaunchRotatedLinearPrefillGroup: the
// rotation the key applies to the shared input before it is quantized.
struct LiteRtNvidiaRotatedLinearPrefillKey {
  int32_t d;           // 0: unrotated; else 1 <= d <= 256, input_size % d == 0
  int32_t two_stage;   // 0 or 1; 1 requires d > 0 and input_size / d <= 256
  const float* rot_d;  // FP32 [d, d] row-major (d > 0)
  const float* rot_m;  // FP32 [m, m] row-major, m = input_size / d (two_stage)
};

// Whether LiteRtNvidiaLaunchRotatedLinearPrefillGroup takes the keys (their
// pointers are not read) for rows of input_size values
// (1 <= num_keys <= kLiteRtNvidiaRotatedLinearPrefillMaxKeys).
extern "C" bool LiteRtNvidiaRotatedLinearPrefillGroupSupports(
    int32_t rows, int32_t input_size,
    const LiteRtNvidiaRotatedLinearPrefillKey* keys, int32_t num_keys);

// Conservative upper-bound workspace bytes of
// LiteRtNvidiaLaunchRotatedLinearPrefillGroup assuming every key is rotated
// (0 for an unsupported shape or num_keys outside
// [1, kLiteRtNvidiaRotatedLinearPrefillMaxKeys]).
extern "C" size_t LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(
    int32_t rows, int32_t input_size, int32_t num_keys);

// Exact workspace bytes of LiteRtNvidiaLaunchRotatedLinearPrefillGroup for the
// given keys (their pointers are not read): unrotated keys (d == 0) quantize
// directly from x in the prep kernel and need no BF16 integer staging buffer.
extern "C" size_t LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
    int32_t rows, int32_t input_size,
    const LiteRtNvidiaRotatedLinearPrefillKey* keys, int32_t num_keys);

// The whole prefill group over the shared input x (BF16 [rows, input_size]):
// a rotated key (d > 0) runs LiteRtNvidiaLaunchRotatedLinearPrologueCodes,
// which stores the key's GEMM codes itself, or, for a shape or operands that
// launch does not take, LiteRtNvidiaLaunchRotatedLinearPrologue into the
// workspace and the prep kernel. By default (mode 1), the first unrotated key
// (d == 0) is quantized by the first rotated key's codes launch when
// input_size <= 4096 (256-thread kernels); at wider inputs, without such a
// launch, and for further unrotated keys, the prep kernel quantizes x (no
// prologue launch). One GEMM launch per 8 members follows. Every output has
// the same bits whichever launch stored a key.
// LiteRtNvidiaSetRotatedLinearPrefillCodesForTest has the switch between
// these launches.
// `members[i].key` indexes `keys`, `workspace` must be 16-byte aligned and at
// least LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys bytes, and
// no output may alias x. All arguments are validated before any kernel launch.
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
    const void* x, const LiteRtNvidiaRotatedLinearPrefillKey* keys,
    int32_t num_keys, const LiteRtNvidiaRotatedLinearGemmMember* members,
    int32_t num_members, int32_t rows, int32_t input_size, void* workspace,
    cudaStream_t stream);

// The launches of LiteRtNvidiaLaunchRotatedLinearPrefillGroup's keys.
enum LiteRtNvidiaRotatedLinearPrefillCodes : int32_t {
  // Every rotated key takes LiteRtNvidiaLaunchRotatedLinearPrologue and the
  // prep kernel; every unrotated key the prep kernel.
  kLiteRtNvidiaRotatedLinearPrefillCodesOff = 0,
  // A rotated key's prologue stores the key's GEMM codes, and the first of
  // them stores the first unrotated key's too when input_size <= 4096 or when
  // that rotated key runs on the tensor cores; at wider FP32 inputs unrotated
  // keys take the prep kernel. The default.
  kLiteRtNvidiaRotatedLinearPrefillCodesOn = 1,
  // A rotated key's prologue stores the key's GEMM codes; every unrotated key
  // takes the prep kernel.
  kLiteRtNvidiaRotatedLinearPrefillCodesRotatedOnly = 2,
  // A rotated key's prologue stores the key's GEMM codes, and the first of
  // them stores the first unrotated key's at every input_size and math path.
  kLiteRtNvidiaRotatedLinearPrefillCodesAlwaysCarry = 3,
};

// Which of them LiteRtNvidiaLaunchRotatedLinearPrefillGroup runs: On unless
// the environment has LITERT_NVIDIA_ROTATED_LINEAR_PREFILL_CODES=0 (Off),
// =2 (RotatedOnly), or =3 (AlwaysCarry), read once per process. For tests: a
// value of the enum whatever the environment says, a negative value goes back
// to the environment's choice. Every output has the same bits in all four.
extern "C" void LiteRtNvidiaSetRotatedLinearPrefillCodesForTest(int32_t mode);

// The kernel geometry of the prefill GEMM launches. Every geometry computes
// exact int32 products through the same FP32 epilogue and produces the same
// output bits.
enum LiteRtNvidiaRotatedLinearGemmGeometry : int32_t {
  // Legacy combined kernel (all bit widths in one kernel). The default.
  kLiteRtNvidiaRotatedLinearGemmGeometryLegacy = 0,
  // Per-width kernels with the legacy 3-stage geometry; small mixed-width
  // batches ((rows / 128) * tiles <= SM count) stay on the combined kernel,
  // larger mixed-width batches split into one uniform launch per width.
  kLiteRtNvidiaRotatedLinearGemmGeometryUniform = 1,
  // Per-width 2-CTA/SM stage geometry (INT4 64x3, INT2 128x2, INT8 64x2);
  // falls back to Uniform if device occupancy is < 2 active blocks per SM.
  kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm = 2,
};

// Which geometry the GEMM launches run: Legacy (0) unless the environment has
// LITERT_NVIDIA_ROTATED_LINEAR_GEMM_GEOMETRY set to a value of the enum, read
// once per process. For tests: a value of the enum whatever the environment
// says; a negative value goes back to the environment's choice.
extern "C" void LiteRtNvidiaSetRotatedLinearGemmGeometryForTest(int32_t mode);

// Overrides the device multiprocessor count used by the mixed-width batch
// split rule in tests: > 0 forces `sm_count`; <= 0 restores the device count.
extern "C" void LiteRtNvidiaSetRotatedLinearGemmSmCountForTest(
    int32_t sm_count);

// Overrides the active-blocks-per-SM occupancy queried for 2-CTA/SM GEMM
// kernels in tests: > 0 forces `blocks`; <= 0 restores the device query.
extern "C" void LiteRtNvidiaSetRotatedLinearGemmMaxBlocksPerSmForTest(
    int32_t blocks);

// Stage-copy variant of the prefill GEMM's uniform kernels. Every variant
// produces the same output bits as Off (0). When non-zero, mixed-width batches
// launch one uniform kernel per width and this takes precedence over
// LITERT_NVIDIA_ROTATED_LINEAR_GEMM_GEOMETRY.
enum LiteRtNvidiaRotatedLinearGemmStages : int32_t {
  // Legacy stage copies (geometry controlled by
  // LITERT_NVIDIA_ROTATED_LINEAR_GEMM_GEOMETRY). The default.
  kLiteRtNvidiaRotatedLinearGemmStagesOff = 0,
  // Lean stages (a): skip weight copies past a member's channels (zeroing
  // those shared-memory rows once) and run INT8 at 128-dim x 2 stages
  // (73,728 B).
  kLiteRtNvidiaRotatedLinearGemmStagesLean = 1,
  // Lean stages (a + b): also load INT4/INT2 weights in 2-stage rings of
  // 128 bytes per row (256 dims INT4 / 512 dims INT2, 92,160 B), copying only
  // valid row bytes on the last weight stage.
  kLiteRtNvidiaRotatedLinearGemmStagesWholeLine = 2,
};

// Which stage variant the GEMM launches run: Off (0) unless the environment
// has LITERT_NVIDIA_ROTATED_LINEAR_GEMM_STAGES set to a value of the enum,
// read once per process. For tests: a value of the enum whatever the
// environment says; a negative value goes back to the environment's choice.
extern "C" void LiteRtNvidiaSetRotatedLinearGemmStagesForTest(int32_t mode);

// Split-K mode for small-grid prefill GEMM launches (input_size >= 2048) inside
// LiteRtNvidiaLaunchRotatedLinearPrefillGroup. Reuses the rotated keys' dead
// BF16 staging slots as scratch (no workspace-size change). Exact int32
// partial reduction produces the same output bits as Off (0).
//   0: off (default)
//   1: automatic when blocks <= SMs / 2 and scratch fits
//   2..8: forced split factor for tests (declines if scratch/input/stages do
//         not support it)
enum LiteRtNvidiaRotatedLinearGemmSplitK : int32_t {
  kLiteRtNvidiaRotatedLinearGemmSplitKOff = 0,
  kLiteRtNvidiaRotatedLinearGemmSplitKAuto = 1,
};

// Which split-K mode runs: Off (0) unless the environment has
// LITERT_NVIDIA_ROTATED_LINEAR_GEMM_SPLIT_K set to 1 (Auto) or 2..8 (forced),
// read once per process. For tests: 0, 1, or 2..8 whatever the environment
// says; a negative value goes back to the environment's choice.
extern "C" void LiteRtNvidiaSetRotatedLinearGemmSplitKForTest(int32_t mode);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_GEMM_H_
