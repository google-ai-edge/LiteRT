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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT2_GEMV_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT2_GEMV_H_

#include <cstddef>
#include <cstdint>

#include "driver_types.h"

// Computes one BF16 activation row times raw TFLite row-major signed INT2
// weights. Four consecutive two's-complement INT2 values occupy each byte,
// least-significant value first. Scales and output are BF16; accumulation is
// FP32.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int2PerChannelGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int input_size, int output_size, cudaStream_t stream);

// Computes one BF16 activation row times raw TFLite row-major signed INT2 or
// INT4 weights with BF16 per-channel scales and FP32 accumulation.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int bit_width, int input_size, int output_size,
    cudaStream_t stream);

// The most activation rows the batched GEMV takes: a verify step over the
// draft tokens and the token they follow.
constexpr int kLiteRtNvidiaSubbyteGemvMaxRows = 8;

// Computes `rows` BF16 activation rows [rows, input_size] times the same
// row-major INT2 or INT4 weights [output_size, input_size], giving
// [rows, output_size] BF16 outputs with FP32 accumulation. Each thread reads
// a weight word once and multiplies it with every row, so a few rows cost
// about one row's memory traffic. 1 <= rows <= kLiteRtNvidiaSubbyteGemvMaxRows.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int bit_width, int rows, int input_size, int output_size,
    cudaStream_t stream);

// The same with an RMS norm of each activation row fused in: row x becomes
// x * rsqrt(mean(x^2) + norm_eps) * norm_scale[k] * norm_multiplier
// (norm_scale an FP32 vector of input_size values; null is the plain
// product). INT4 weights only.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int bit_width, int rows, int input_size, int output_size,
    cudaStream_t stream);

// Same as LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed, with optional
// FP32 output (output_fp32 == 1 writes FP32 values directly without BF16
// rounding) and/or FP32 per-channel scales (scales_fp32 == 1 reads float
// scales instead of BF16). output_fp32 and scales_fp32 must each be 0 or 1.
// When norm_scale is null, bit_width may be 2, 4, or 8; when norm_scale is
// non-null, bit_width must be 4.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int bit_width, int rows, int input_size, int output_size,
    int output_fp32, int scales_fp32, cudaStream_t stream);

// Overrides LITERT_NVIDIA_SUBBYTE_GEMV_ADAPTIVE_TILES for tests: 0 forces
// fixed 8-channel blocks, > 0 enables adaptive single-row block sizing, < 0
// restores the environment variable (default on).
extern "C" void LiteRtNvidiaSetSubbyteGemvAdaptiveTiles(int32_t enabled);

// Overrides single-row OutputsPerBlock for tests and microbenchmarks: 1, 2,
// 4, or 8 forces that block width when rows == 1; any other value restores
// automatic selection.
extern "C" void LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(
    int32_t outputs_per_block);

// Overrides LITERT_NVIDIA_SUBBYTE_GEMV_FLAT for tests: 0 disables the flat
// dynamic-INT8 group GEMV body, > 0 enables it, < 0 restores the environment
// variable (default on).
extern "C" void LiteRtNvidiaSetSubbyteGemvFlatForTest(int32_t enabled);

// Maximum members dispatched in one group GEMV kernel launch. Calls with more
// members split into multiple launches of at most this many members.
constexpr int kLiteRtNvidiaSubbyteGemvGroupMaxMembers = 8;

// Row-stride padding multiple (in (min, max) pairs) for `tile_ranges` passed
// between Launch A and Launch B. Each row's tile ranges occupy
// `((num_tiles + 15) / 16) * 16` pairs with (0.0f, 0.0f) in the trailing
// padding slots [num_tiles, padded_tiles).
constexpr int kLiteRtNvidiaSubbyteGemvTileRangePad = 16;

// Activation representation and epilogue mode for one member of a group GEMV.
enum LiteRtNvidiaSubbyteGemvActMode : int32_t {
  // Plain BF16 activation [rows, input_size] and BF16 per-channel scales
  // [output_size], bit-identical to
  // LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows.
  kLiteRtNvidiaSubbyteGemvActBf16Plain = 0,
  // Unrotated BF16 activation [rows, input_size] quantized dynamically to
  // asymmetric INT8 inside the CTA, with FP32 per-channel scales [output_size]
  // and exact FP32 epilogue (including optional centered +0.5*s*row_sum).
  kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8 = 1,
  // Rotated FP32 activation [rows, input_size] quantized dynamically to
  // asymmetric INT8 inside the CTA (reducing padded per-tile (min, max) pairs
  // `tile_ranges` [rows, roundup(num_tiles, 16), 2] when num_tiles > 0, or
  // reducing over `activation` when num_tiles == 0), with FP32 per-channel
  // scales [output_size] and exact FP32 epilogue.
  kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8 = 2,
};

// Descriptor for one member projection of
// LiteRtNvidiaLaunchBf16SubbyteGemvGroup.
struct LiteRtNvidiaSubbyteGemvGroupMember {
  // Activation buffer [rows, input_size] (BF16 for Plain / Bf16DynamicInt8,
  // FP32 for Fp32DynamicInt8).
  const void* activation;
  // Optional per-tile (min, max) pairs [rows, roundup(num_tiles, 16), 2] from
  // LiteRtNvidiaLaunchRotatedLinearRotation for Fp32DynamicInt8 (trailing
  // padding slots [num_tiles, padded_tiles) must be (0.0f, 0.0f)); nullptr
  // when unused (or when num_tiles == 0).
  const float* tile_ranges;
  int32_t num_tiles;
  int32_t act_mode;  // LiteRtNvidiaSubbyteGemvActMode
  // Raw TFLite row-major packed weights [output_size, input_size * bit_width /
  // 8].
  const uint8_t* packed_weights;
  // Per-channel scales [output_size]: BF16 for Plain, FP32 for DynamicInt8.
  const void* scales;
  // Output buffer base; row r, channel n writes at
  // output[r * output_stride + output_offset + n].
  void* output;
  int32_t bit_width;      // 2, 4, or 8
  int32_t output_size;    // >= 1
  int32_t output_stride;  // elements per row (>= output_offset + output_size)
  int32_t output_offset;  // column offset (>= 0)
  // 0 or 1; when 1 (DynamicInt8 modes only), adds fmaf(0.5f * s[n], row_sum, t)
  // in FP32 before the final store, where row_sum is the FP32 sum of the float
  // activation row in fixed per-thread/warp reduction order.
  int32_t centered;
  // 0 or 1; when 1, writes FP32 `t` directly to `output` (float*) without BF16
  // rounding; when 0, writes BF16 (`__nv_bfloat16*`).
  int32_t output_fp32;
};

// Computes `num_members` mixed-bit-width per-channel subbyte GEMVs sharing
// `rows` and `input_size` in ceil(num_members / 8) launches (split on mode
// boundary if Plain and DynamicInt8 members are mixed). In Plain mode, every
// member's output is bit-identical to a standalone
// LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows launch. In DynamicInt8 modes,
// activations reach the product as exact integers (q - zp) matching
// LiteRtNvidiaLaunchRotatedLinearPrologue's emit=Integer output bit-for-bit,
// and the epilogue computes:
//   t = __fmul_rn(__fmul_rn(acc, scale_row[r]), s[n]);
//   centered: t = fmaf(__fmul_rn(0.5f, s[n]), row_sum[r], t);
//   y = __float2bfloat16_rn(t);
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
    const LiteRtNvidiaSubbyteGemvGroupMember* members, int num_members,
    int rows, int input_size, cudaStream_t stream);

// One key of a rotated group: a Kronecker rotation of the group's input row,
// as LiteRtNvidiaLaunchRotatedLinearRotation computes it.
struct LiteRtNvidiaRotatedGroupKey {
  const float* rot_d;  // FP32 [d, d] row-major
  const float* rot_m;  // FP32 [m, m] row-major, m = input_size / d (two-stage)
  float* rotated;      // FP32 [input_size]: the rotated row (workspace)
  // FP32 [roundup(tiles, 16), 2]: the row's per-tile (min, max) (workspace).
  float* tile_ranges;
  int32_t d;
  int32_t two_stage;  // 0 or 1
  int32_t tiles;      // column tiles of the rotation
};

// Bytes of the state of LiteRtNvidiaLaunchRotatedGroupFused: device memory
// that is zero before the first launch. Each launch leaves words 0 and 1
// zero again; word 2 counts the column tiles that GEMV blocks computed in
// place of tile CTAs that were not running (a diagnostic, never reset).
// Launches that share a state must not overlap.
extern "C" size_t LiteRtNvidiaRotatedGroupFusedStateBytes();

// The rotation of each key (LiteRtNvidiaLaunchRotatedLinearRotation with
// FP32 output and tile ranges, into key.rotated and key.tile_ranges) and
// LiteRtNvidiaLaunchBf16SubbyteGemvGroup over `members` in one launch:
// `rotated`, `tile_ranges` and the members' outputs get the same bits as
// from those launches. `x` is the BF16 input row [input_size]. Every member
// is kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8 with `activation` one key's
// `rotated`, and that key's `tile_ranges` and `tiles`. Members beyond the
// first kLiteRtNvidiaSubbyteGemvGroupMaxMembers are a group launch behind
// the fused one.
//
// Returns cudaErrorNotSupported, having launched nothing, where the fused
// launch does not apply and the caller issues the separate launches: rows
// != 1, a null state, more than 4 keys or 32 tiles in all, a key whose d is
// not a multiple of 32 or whose operands the vectorized rotation does not
// take (LiteRtNvidiaPlanRotatedLinearRotation within 44 KiB of shared
// memory), a member that is not over a key, or
// LITERT_NVIDIA_ROTATED_GROUP_FUSED_LAUNCH=0 in the environment.
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedGroupFused(
    const void* x, const LiteRtNvidiaRotatedGroupKey* keys, int num_keys,
    const LiteRtNvidiaSubbyteGemvGroupMember* members, int num_members,
    int rows, int input_size, void* state, cudaStream_t stream);

// Overrides LITERT_NVIDIA_ROTATED_GROUP_FUSED_LAUNCH for tests: 0 disables
// the fused launch, > 0 enables it, < 0 restores the environment variable
// (default on).
extern "C" void LiteRtNvidiaSetRotatedGroupFusedForTest(int32_t enabled);

// For tests of the fused launch's recovery when tile CTAs are not running.
// `help_after`: polls of the done mask before a GEMV block computes a
// missing tile itself (< 0: the default). `skip_tile_mask`: tile CTAs that do
// nothing, as if they were not running.
extern "C" void LiteRtNvidiaSetRotatedGroupFusedDebugForTest(
    int32_t help_after, uint32_t skip_tile_mask);

// One key of an inline-rotated decode group: a Kronecker rotation of the
// group's input row computed inside each GEMV block with no global workspace.
struct LiteRtNvidiaRotatedGroupInlineKey {
  const float* rot_d;  // FP32 [d, d] row-major
  const float* rot_m;  // FP32 [m, m] row-major, m = input_size / d (two-stage)
  int32_t d;
  int32_t two_stage;  // 0 or 1
};

// Computes each rotated key and the dynamic-INT8 group GEMV over `members` in
// one launch per chunk of up to kLiteRtNvidiaSubbyteGemvGroupMaxMembers
// members, recomputing each block's key in shared memory with no global
// workspace or cross-CTA synchronization. `x` is the BF16 input row
// [input_size]; `member_keys[i]` selects the key in [0, num_keys) for
// `members[i]`. Every member's output is bit-identical to
// LiteRtNvidiaLaunchRotatedLinearRotation followed by
// LiteRtNvidiaLaunchBf16SubbyteGemvGroup.
//
// Returns cudaErrorNotSupported, having launched nothing, when the inline
// launch does not apply: rows != 1, input_size > 512, num_keys > 4, any
// unrotated key, any key rejected by LiteRtNvidiaPlanRotatedLinearRotation
// with tiles = 1 and a 16 KiB budget, any non-FP32-dynamic-INT8 member, more
// than 2048 total blocks across all chunks, or
// LITERT_NVIDIA_ROTATED_GROUP_INLINE != 1 (default off).
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedGroupInline(
    const void* x, const LiteRtNvidiaRotatedGroupInlineKey* keys, int num_keys,
    const LiteRtNvidiaSubbyteGemvGroupMember* members,
    const int32_t* member_keys, int num_members, int rows, int input_size,
    cudaStream_t stream);

// Overrides LITERT_NVIDIA_ROTATED_GROUP_INLINE for tests: 0 disables the
// inline rotation launch, > 0 enables it, < 0 restores the environment
// variable (default off).
extern "C" void LiteRtNvidiaSetRotatedGroupInlineForTest(int32_t enabled);

// One BF16 activation row [input_size] times per-channel INT8 weights
// [rows, input_size] (BF16 scales [rows]) of which rows
// [gate_first, gate_first + gate_size) are the gate projection and the next
// gate_size rows the up projection of a SwiGLU:
//   gated[n] = bf16(silu(y[gate_first + n]) * y[gate_first + gate_size + n])
//   plain[j] = bf16(y[r_j]) for the other rows r_0 < r_1 < .. in order
// silu(x) = x / (1 + exp(-x)). y[r] is the FP32 value that
// LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx gives row r with
// output_fp32 = 1: the same sums in the same order, so every plain value has
// the bits the plain launch gives it. `plain` may be null when
// rows == 2 * gate_size. One launch.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8SwigluGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* gated, void* plain, int input_size, int rows, int gate_first,
    int gate_size, cudaStream_t stream);

// Whether LiteRtNvidiaLaunchBf16Int8SwigluGemv takes the shape.
extern "C" bool LiteRtNvidiaInt8SwigluGemvSupports(int input_size, int rows,
                                                   int gate_first,
                                                   int gate_size);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT2_GEMV_H_
