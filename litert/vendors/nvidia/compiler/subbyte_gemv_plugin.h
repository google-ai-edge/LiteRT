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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SUBBYTE_GEMV_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SUBBYTE_GEMV_PLUGIN_H_

#include <cstdint>
#include <vector>

#include "NvInferRuntime.h"

namespace litert::nvidia {

// BF16 activations [..., columns] times signed INT2 or INT4 weights
// [rows, columns] with BF16 per-channel scales:
//   inputs  activation BF16, packed weights INT8 (or a holder INT64, see
//           below), scales BF16
//   output  [..., rows] BF16
// One activation row (decode) runs as a GEMV with FP32 accumulation over the
// raw TFLite row-major weight bytes (trtllm/int2_gemv.h).
//
// `gemm`: many activation rows (prefill) run with INT4 weights as a GEMM on
// the tensor cores (trtllm/subbyte_gemm.h), for the shapes that supports. It
// reads the same row-major bytes as the GEMV.
//
// A `gate` (LiteRtNvidiaGemmGate) fuses the two projections of a gated
// feed-forward block in the GEMM: the weights and scales hold the gate
// projection followed by the up projection, rows / 2 channels each, and the
// output is gelu(gate) * up, [..., rows / 2].
//
// With `holder_granule` the weights input is not the packed weights but an
// INT64 "holder" constant that many plugins of the engine read: the packed
// weights are `weight_offset` bytes into the segment the holder stands for,
// which starts at the first multiple of `holder_granule` (a power of two) in
// the holder's device memory. The holder is one granule larger than the
// segment, so the segment fits wherever TensorRT places the holder, and an
// application can back it with CUDA virtual memory that it maps into several
// engines (bytecode.h, TensorRtWeightStore).
//
// `scale_block` 32 selects TFLite blockwise quantization (Gemma 4 26B-A4B):
// INT4 weights with one FP16 scale per block of 32 input dims, the scales
// [rows, columns / 32]. The scales input is then FP16, or, with
// `scale_offset` >= 0, the holder again: the scales are `scale_offset` bytes
// into its segment. The GEMV is trtllm/int4_block_gemv.h and the GEMM takes
// the scales per block.
//
// `scale_block` may be any multiple of 32 that divides `columns` (both the
// GEMV and the GEMM take the blocks their kernels support): one FP16 scale per
// block of that many input dims, the scales [rows, columns / scale_block] in
// the layout of the model file. `has_zero_points` (blockwise GEMV and FP16
// GEMM) adds an input after the scales, the FP32 zero points
// [rows * columns / scale_block], one per scale block: a weight is
// (q - zero_point) * scale, formed in FP32 inside the kernel, so the product
// is one launch. With `zero_point_offset` >= 0 that input is the holder again
// and the zero points lie `zero_point_offset` bytes (a multiple of 4) into its
// segment. The inputs are then, in order: activation, weights, scales, zero
// points, the fused norm's scale vector, the rows' positions, each of the last
// three only where its option is set. A gate, a fused norm, slot rows (GEMV)
// and row-concatenated projections keep their meaning; the rows of a gated
// plugin's scales and zero points follow the rows of its weights. Wide blocks
// and zero points run the GEMV on the CUDA cores
// (LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed) and the GEMM on the FP16
// tensor-core kernel (LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints), never
// the INT8 GEMM path, so `row_positions` is declined with them and
// `int8_blockwise` is kept only for `scale_block` 32 without zero points.
// `scale_block` 32 without zero points takes the launches it always took and
// serializes as before: both fields are serialized only when zero points are
// set.
//
// `norm_eps` >= 0 fuses an RMS norm of the activation rows in front of the
// product (blockwise weights only): another input after the scales (and the
// zero points), the norm's FP32 scale
// vector [columns], and x * rsqrt(mean(x^2) + norm_eps) * scale *
// norm_multiplier replaces x. With a gate the blockwise GEMV also takes a
// few rows (gemm false): gelu(gate) * up in one launch.
//
// `row_positions` (gemm only) adds a last input, the INT32 token positions of
// the activation rows, one per row: the int8 tensor-core path then chooses its
// outlier dims over the rows whose position continues the first row's, not
// over the padding a runtime appends to a prefill chunk
// (LiteRtNvidiaLaunchBf16Int4GemmInt8Normed).
// LITERT_NVIDIA_GEMM_INT8_REAL_ROWS=0 ignores the input: every row chooses, as
// without it.
//
// `slot_rows` (blockwise GEMV only): the activation rows are separate
// sequences, the slots of a batched decode step: each row gets the bits it gets
// alone (LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed), the weights read
// once. The field is serialized only when set.
//
// `int8_blockwise` (gemm with blockwise scales) runs the product on the int8
// tensor cores like the per-channel ones; LITERT_NVIDIA_GEMM_INT8_BLOCKWISE=0
// or =1 overrides the choice at run time.
//
// `output_fp32` and `scales_fp32` (per-channel GEMV only: !gemm and
// scale_block == 0): store FP32 output without BF16 rounding and/or read FP32
// per-channel scales instead of BF16 scales. Each field is serialized only
// when set so default engines serialize unchanged.
//
// `gate_first` and `gate_size` (one-row per-channel INT8 SiLU GEMV only):
// rows [gate_first, gate_first + gate_size) are the gate and the next
// gate_size rows the up projection of a SwiGLU. Output 0 is the gated values
// [..., gate_size] BF16, and when rows > 2 * gate_size output 1 is the plain
// rows [..., rows - 2 * gate_size] BF16 in their order. Both fields are
// serialized only when gate_size != 0.
//
// `int8_stream_k_workspace` (INT8 GEMM only, default true on creation):
// serialized as 1 for newly built INT8 GEMMs so the engine reserves room for
// Stream-K parts in its workspace. Engines serialized before this field omit
// it and deserialize with it false, disabling Stream-K splitting so they never
// write past their workspace.
nvinfer1::IPluginV3* CreateSubbyteGemvPlugin(
    int32_t bit_width, int32_t rows, int32_t columns, int32_t gate = 0,
    bool gemm = false, int64_t weight_offset = 0, int64_t holder_granule = 0,
    int32_t scale_block = 0, int64_t scale_offset = -1, float norm_eps = -1.0f,
    float norm_multiplier = 1.0f, bool row_positions = false,
    bool int8_blockwise = false, bool slot_rows = false,
    bool output_fp32 = false, bool scales_fp32 = false, int32_t gate_first = 0,
    int32_t gate_size = 0, bool has_zero_points = false,
    int64_t zero_point_offset = -1,
    bool int8_stream_k_workspace = true) noexcept;

// The plugin a batched decode engine's merged projection runs for a GEMV
// plugin of this file, over the rows of every slot with each row's bits the
// ones it gets alone: a blockwise INT4 GEMV's slot-rows form, a per-channel
// GEMV itself (its kernel keeps each row's order at any row count); null for
// a GEMM or any other plugin.
nvinfer1::IPluginV3* SubbyteGemvSlotRowsPlugin(
    nvinfer1::IPluginV3& plugin) noexcept;

// One rotation key of a LiteRtNvidiaRotatedLinearGroup plugin.
// An unrotated key has d == 0, two_stage == false, rot_d_input == -1,
// rot_m_input == -1, and tiles == 0. A 1-stage rotated key has d >= 1,
// two_stage == false, rot_d_input >= 1, and rot_m_input == -1. A 2-stage
// rotated key adds rot_m_input >= 1 (with m = columns / d). For rotated keys,
// tiles == 0 selects LiteRtNvidiaRotatedLinearRotationTiles at plugin creation
// time and > 0 freezes an explicit tile count in [1, max_tiles] serialized into
// the engine so workspace sizing and enqueue always agree.
struct RotatedLinearGroupKeySpec {
  int32_t d = 0;
  bool two_stage = false;
  int32_t rot_d_input = -1;
  int32_t rot_m_input = -1;
  int32_t tiles = 0;
};

// One member projection of a LiteRtNvidiaRotatedLinearGroup plugin.
struct RotatedLinearGroupMemberSpec {
  int32_t key = 0;             // index in RotatedLinearGroupSpec::keys
  int32_t bit_width = 0;       // 2, 4, or 8
  int32_t channels = 0;        // output channels > 0
  bool centered = false;       // INT2 only (requires bit_width == 2)
  int32_t weight_input = -1;   // input index >= 1 (INT8 or INT64 holder)
  int64_t weight_offset = 0;   // byte offset in holder (0 when granule == 0)
  int64_t holder_granule = 0;  // 0 for INT8 constant; power-of-two >= 16 holder
  int32_t scale_offset = 0;    // element offset in the FP32 scales input
  int32_t output_index = 0;    // index in [0, output_widths.size())
  int32_t output_offset = 0;   // column offset in outputs[output_index]
};

// Configuration for LiteRtNvidiaRotatedLinearGroup: one activation x BF16
// [..., columns] (1..8 rows at runtime) feeding one or more per-channel
// dynamic-INT8 projections sharing rotation keys and/or concatenated outputs.
// Inputs are:
//   0                     : x BF16 [..., columns]
//   1 .. num_inputs - 2   : FP32 rotation matrices [d, d] / [m, m] and
//                           member weights (INT8 constants or INT64 holders)
//   num_inputs - 1        : FP32 concatenated per-channel weight scales
// Outputs are output_widths.size() tensors [..., output_widths[o]], BF16 by
// default or FP32 where output_fp32[o] is true (empty output_fp32 means all
// BF16; the output_fp32 field is serialized only when at least one output is
// FP32).
struct RotatedLinearGroupSpec {
  int32_t columns = 0;
  int32_t num_inputs = 0;
  std::vector<RotatedLinearGroupKeySpec> keys;
  std::vector<RotatedLinearGroupMemberSpec> members;
  std::vector<int32_t> output_widths;
  std::vector<bool> output_fp32;
};

nvinfer1::IPluginV3* CreateRotatedLinearGroupPlugin(
    const RotatedLinearGroupSpec& spec) noexcept;

// Overrides the plugin-level opt-in for
// LITERT_NVIDIA_ROTATED_GROUP_FUSED_LAUNCH in tests: 0 disables, > 0 enables, <
// 0 restores the environment variable (default off; opt in with
// LITERT_NVIDIA_ROTATED_GROUP_FUSED_LAUNCH=1).
void SetRotatedGroupPluginFusedForTest(int32_t enabled) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureSubbyteGemvPluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_SUBBYTE_GEMV_PLUGIN_H_
