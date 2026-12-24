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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

// Tensor-core GEMM of many BF16 activation rows (prefill) with signed INT4
// weights (two two's-complement values per byte, least-significant first)
// and BF16 per-channel scales:
//   y[m][n] = scales[n] * sum_k activation[m][k] * weights[n][k]
// The output is BF16.
//
// A block multiplies 128 activation rows by 128 weight rows. It reads the
// activations, which a first launch scales per row by a power of two into
// [-1, 1] and converts to FP16, and converts the weights to FP16 while it
// multiplies. The weights are the raw TFLite row-major bytes [channels,
// input_size], the layout the decode GEMV (int2_gemv.h) reads too, so prefill
// and decode engines can share one copy of them: a block stages 64 input dims
// of its 128 weight rows at a time. Products accumulate in FP16 over 128 input
// dims at a time, which cannot overflow (activations of at most 1 times
// weights of at most 8), and in FP32 beyond; the error this adds stays below
// the rounding of a BF16 result.
enum LiteRtNvidiaGemmGate : int32_t {
  // output[m][n] = y[m][n] for output_size channels.
  kLiteRtNvidiaGemmGateNone = 0,
  // weights and scales hold 2 * output_size channels, the gate projection
  // followed by the up projection of a feed-forward block:
  // output[m][n] = gelu(y[m][n]) * y[m][output_size + n], with the tanh
  // approximation of GELU or the exact one.
  kLiteRtNvidiaGemmGateGeluTanh = 1,
  kLiteRtNvidiaGemmGateGeluErf = 2,
  // output[m][n] = silu(y[m][n]) * y[m][output_size + n], silu(x) =
  // x * sigmoid(x): the SwiGLU of Qwen 3.5's fused gate/up projection.
  kLiteRtNvidiaGemmGateSilu = 3,
};

struct LiteRtNvidiaGemmShape {
  int32_t rows;
  int32_t input_size;
  int32_t output_size;
  int32_t gate;  // LiteRtNvidiaGemmGate
  // 0: one BF16 scale per channel ([channels]). 32: TFLite blockwise
  // quantization, one FP16 scale per block of 32 input dims ([channels,
  // input_size / 32]), applied to the weights as they are converted. Any
  // other multiple of 32 that divides input_size (INT4 weights, the dense
  // GEMM only): one FP16 scale per block of that many input dims ([channels,
  // input_size / scale_block]), each applied as it is to the block's 32-dim
  // slices, so the products are those of the same scales repeated per 32
  // input dims, bit for bit.
  int32_t scale_block;
  // 0 or 4: signed INT4 weights (two nibbles per byte). 8: signed INT8
  // per-channel weights (one byte per element, gate == 0, scale_block == 0).
  int32_t weight_bits;
};

// rows a multiple of 128, input_size a multiple of 64, an even output_size,
// scale_block 0 or, with INT4 weights, a multiple of 32 that divides
// input_size. The grouped GEMM (LiteRtNvidiaLaunchBf16Int4GroupedGemm) takes
// scale_block 0 or 32 of these.
extern "C" bool LiteRtNvidiaSubbyteGemmSupports(
    const LiteRtNvidiaGemmShape* shape);

// Whether the current device can run the kernel (compute capability 8.0 or
// newer with about 81 KB of shared memory per block).
extern "C" bool LiteRtNvidiaSubbyteGemmAvailable();

extern "C" size_t LiteRtNvidiaSubbyteGemmWorkspaceBytes(
    const LiteRtNvidiaGemmShape* shape);

// The workspace of the launch with zero points
// (LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints): that of the launch
// without them and a float per activation row and scale block. 0 for a shape
// with per-channel scales, which have no zero points.
extern "C" size_t LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(
    const LiteRtNvidiaGemmShape* shape);

// The bytes of the row-major weights the launch reads: [channels,
// input_size * weight_bits / 8], with a gate the gate projection followed by
// the up projection (2 * output_size channels).
extern "C" size_t LiteRtNvidiaSubbyteGemmWeightBytes(
    const LiteRtNvidiaGemmShape* shape);

// The blocks of a launch, one per 128 activation rows and column tile.
extern "C" int32_t LiteRtNvidiaSubbyteGemmBlocks(
    const LiteRtNvidiaGemmShape* shape);

// Whether the launch keeps the current device busy: it has at least three
// blocks per two multiprocessors. Part of the device idles during smaller
// products.
extern "C" bool LiteRtNvidiaSubbyteGemmFillsDevice(
    const LiteRtNvidiaGemmShape* shape);

// A grouped GEMM over experts whose rows interleave within a projection
// (Gemma 4 26B-A4B's experts: row o of expert e is row o * experts + e):
// row tile t of the activations belongs to expert tile_experts[t], and the
// weights of channel c of expert e start at weights + e * expert_stride +
// c * channel_stride bytes (their scales at scales + e *
// expert_scale_stride + c * scale_channel_stride halves). With a gate the
// up projection has its own base pointers instead of following the gate
// channels. The activations are already in the GEMM's tile layout
// (LiteRtNvidiaLaunchGemmScaleRows); the padded rows of a tile past its
// expert's last row produce rows the caller ignores. A block of this GEMM
// multiplies half a tile, and two blocks share a multiprocessor (weights in
// device memory; see host_memory).
struct LiteRtNvidiaGroupedGemmWeights {
  const uint8_t* gate;
  const uint8_t* up;  // gate mode only
  const void* gate_scales;
  const void* up_scales;          // gate mode only
  uint64_t channel_stride;        // bytes
  uint64_t scale_channel_stride;  // halves
  uint64_t expert_stride;         // bytes
  uint64_t expert_scale_stride;   // halves
  const int32_t* tile_experts;    // [rows / 128]
  // Compact scales (compact_scales != 0): gate_scales/up_scales then hold a
  // byte per block, the fraction (255ths) of the channel's maximum, and
  // these the maxima as FP16, max_expert_stride and max_channel_stride
  // halves apart per expert and channel; the strides above count bytes.
  const void* gate_scale_max;
  const void* up_scale_max;
  uint64_t max_channel_stride;
  uint64_t max_expert_stride;
  int32_t compact_scales;
  // Optional (null: every row is multiplied): the gather indices of the rows
  // (LiteRtNvidiaLaunchGemmScaleRows' row_indices). A block of the GEMM's
  // kLiteRtNvidiaGroupedGemmBlockRows rows whose first index is negative is
  // skipped, its output rows left as they are: an expert's rows come first in
  // its tiles, so such a block holds none of them. (With host_memory every
  // row of a tile is multiplied.)
  const int32_t* row_source;
  // Nonzero: the weights and scales are in mapped host memory (an expert
  // arena that did not fit the device), which the device reads across the
  // bus. Half-tile blocks took 2 to 4 times as long there as blocks of a
  // whole tile (Gemma 4 26B-A4B's experts, RTX 5080), so the launch then
  // multiplies whole tiles with the dense GEMM's kernel: the same products,
  // bit for bit.
  int32_t host_memory;
  // Nonzero (with row_source): the launch's `scaled` and `row_scale` are not
  // the GEMM's rows but the source rows the indices name, each scaled once
  // (LiteRtNvidiaLaunchGemmScaleSourceRowsNormed), and the GEMM gathers them:
  // row m is source row row_source[m]'s, a row of zeros for a negative index
  // (with host_memory too, where a tile's rows past its expert's then are
  // rows of zeros). The products of a row with a source are those of the rows
  // gathered ahead of the GEMM (LiteRtNvidiaLaunchGemmScaleRows over
  // row_source), bit for bit.
  int32_t gather_rows;
  // Optional, with gather_rows: where the GEMM's rows go. Row m's output is
  // output row row_target[m], and is not stored for a negative index (a row
  // of zeros that pads a block), so the output holds no more rows than the
  // targets name. Null: output row m.
  const int32_t* row_target;
  // Optional: rows per tile indexed by tile_experts (0 defaults to 128; 64 or
  // 128 are valid; 64 requires host_memory == 0).
  int32_t grouped_tile_rows;
  // Optional: 0 or 4 = signed INT4 weights (two nibbles per byte); 2 = INT2
  // weights (four crumbs per byte, blockwise scales in device memory only).
  int32_t weight_bits;
  // With weight_bits == 2: 0 = two's-complement crumbs {-2, -1, 0, 1};
  // 1 = centered odd values 2q + 1 ({-3, -1, 1, 3}) with halved scales. Must
  // be 0 for INT4.
  int32_t centered;
  // Optional softcaps for gated SiLU prefill (gate == kLiteRtNvidiaGemmGateSilu
  // only; 0 disables):
  //   cap(x, c) = c > 0 ? c * tanh(x / c) : x
  //   out = (cap(gate, gate_softcap) / (1 + exp(-gate))) * cap(up, up_softcap)
  float gate_softcap;
  float up_softcap;
};

// The rows of a block of the grouped GEMM: half a tile.
inline constexpr int32_t kLiteRtNvidiaGroupedGemmBlockRows = 64;

// The activation pre-pass of the GEMM on its own: `rows` rows of
// `input_size` BF16 values, row r taken from source row row_indices[r]
// (-1 gives a zero row, an index below -1 leaves the row untouched, nullptr
// gives the identity), scaled
// per row into the tile layout `scaled` (FP16, rows * input_size) with the
// scale factors in `row_scale` (rows floats). rows a multiple of 128.
extern "C" cudaError_t LiteRtNvidiaLaunchGemmScaleRows(
    const void* activation, const int32_t* row_indices, int32_t rows,
    int32_t input_size, float* row_scale, void* scaled, cudaStream_t stream);

// The pre-pass with an RMS norm of each gathered row (see
// LiteRtNvidiaLaunchBf16Int4GemmNormed).
extern "C" cudaError_t LiteRtNvidiaLaunchGemmScaleRowsNormed(
    const void* activation, const int32_t* row_indices, int32_t rows,
    int32_t input_size, const float* norm_scale, float norm_eps,
    float norm_multiplier, float* row_scale, void* scaled, cudaStream_t stream);

// The pre-pass over the source rows of a grouped GEMM that gathers them
// (LiteRtNvidiaGroupedGemmWeights::gather_rows): each of the `rows` rows of
// `activation` scaled once, row r where LiteRtNvidiaLaunchGemmScaleRows puts
// its row r. `rows` need not fill a tile: `scaled` holds the tiles the rows
// start (`rows` rounded up to 128, times input_size FP16 values), `row_scale`
// `rows` floats.
extern "C" cudaError_t LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
    const void* activation, int32_t rows, int32_t input_size,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    float* row_scale, void* scaled, cudaStream_t stream);

// The GEMM over pre-scaled activations (LiteRtNvidiaLaunchGemmScaleRows) and
// grouped weights. `shape.rows` is the padded row count, a multiple of 128.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4GroupedGemm(
    const LiteRtNvidiaGemmShape* shape,
    const LiteRtNvidiaGroupedGemmWeights* weights, const void* scaled,
    const float* row_scale, void* output, cudaStream_t stream);

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4Gemm(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream);

// The same with an RMS norm of the activation rows fused into the pre-pass:
// row x becomes x * rsqrt(mean(x^2) + norm_eps) * norm_scale[k] *
// norm_multiplier (norm_scale an FP32 vector of input_size values; null is
// the plain product).
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4GemmNormed(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream);

// The same with zero points beside blockwise scales (shape->scale_block a
// multiple of 32): `zero_points` are FP32, [channels, input_size /
// scale_block] as the scales are (with a gate the gate projection's followed
// by the up projection's), and a weight is scale * (q - zero_point):
//   y[m][n] = sum_k x[m][k] * s[n][block(k)] * (q[n][k] - z[n][block(k)])
// The launch multiplies x by q * s as without zero points, the same FP16
// products bit for bit, and adds the zero points' part of each sum in FP32:
//   sum_b blocksum(x[m])[b] * -(s[n][b] * z[n][b]),
// blocksum(x[m])[b] the sum of row m's (normed and scaled) activations over
// scale block b. A zero point is not folded into the FP16 weights: it need
// not be an FP16 value. `workspace` holds
// LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes. A null `zero_points` is
// LiteRtNvidiaLaunchBf16Int4GemmNormed itself, with its workspace.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, const float* zero_points,
    void* output, void* workspace, cudaStream_t stream);

// The block sums of the launch with zero points on their own: for each of
// the `rows` rows of `scaled` (the pre-pass's tile layout,
// LiteRtNvidiaLaunchGemmScaleRows) the FP32 sums of its input_size values
// over each block of scale_block input dims, block_sums[row][block]. rows a
// multiple of 128, scale_block a multiple of 32 that divides input_size.
extern "C" cudaError_t LiteRtNvidiaLaunchGemmBlockSums(
    const void* scaled, int32_t rows, int32_t input_size, int32_t scale_block,
    float* block_sums, cudaStream_t stream);

// Whether the current device can run the INT8-weight FP16 tensor-core GEMM
// (compute capability 8.0 or newer with at least 86 KB of opt-in shared memory
// per block).
extern "C" bool LiteRtNvidiaInt8WeightGemmAvailable();

// FP16 tensor-core GEMM of BF16 activation rows with signed INT8 per-channel
// row-major weights [output_size, input_size] and BF16 per-channel scales
// (subbyte_gemm_w8.cu). Reuses the power-of-two FP16 activation pre-pass and
// converts INT8 weights exactly to FP16 in registers. By default, a launch
// whose tiles would leave a third of the multiprocessors idle uses Stream-K:
// it splits a tile's input dims between blocks at multiples of 128 and adds
// the FP32 sums of the parts in a second launch. Regrouping the FP32 additions
// can change rounding compared with the 2-D grids' sum (typically by at most
// one BF16 step, or more under cancellation). Larger launches walk whole
// 128x128 tiles with one block per multiprocessor, and smaller ones use a 2-D
// grid of 64x64 or 128x128 tiles.
// LITERT_NVIDIA_INT8_GEMM_STREAM_K=0 turns Stream-K off (whole tiles or 2-D
// grids, bit-identical to the grids) and LITERT_NVIDIA_INT8_GEMM_STREAM=0
// keeps the 2-D grids.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormed(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream);

// Same as LiteRtNvidiaLaunchBf16Int8GemmNormed without Stream-K splitting:
// uses whole tiles per block or 2-D grids and never accesses Stream-K parts
// past the scaled rows, for engines serialized without parts workspace.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormedNoSplit(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream);

// Same as LiteRtNvidiaLaunchBf16Int8GemmNormed with explicit tile selection:
// `tile_size` == 0 selects automatically, 64 forces the 2-D grid of 64x64
// tiles, and 128 forces the 2-D grid of 128x128 tiles.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    int32_t tile_size, cudaStream_t stream);

// The same with the blocks of the launch chosen too, for tests and benchmarks.
// `tile_size` is 64, 128 or 136 weight rows per tile (136: 128 activation rows
// by 17 groups of 8 weight rows), or 0 for the launch's own choice with
// `stream_blocks` and `split_k` 0. `stream_blocks` == 0 is the 2-D grid, one
// tile per block. Otherwise that many blocks walk the tiles in order: whole
// tiles each, or with `split_k` != 0 (tile_size 128 or 136) Stream-K, whose
// parts must fit LiteRtNvidiaInt8WeightGemmPartBytes: a slot of 65,536 bytes
// (69,632 for tile_size 136) per block and per tile.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormedBlocks(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    int32_t tile_size, int32_t stream_blocks, int32_t split_k,
    cudaStream_t stream);

// The bytes that LiteRtNvidiaSubbyteGemmWorkspaceBytes holds for the parts of
// a Stream-K launch of the INT8-weight GEMM, after the scaled rows: 0 for a
// shape that no device splits (INT4 weights, tiles for more than two thirds
// of 176 blocks, or fewer than 192 input dims). The workspace holds them
// whether or not Stream-K is on, so that the switch needs no other engine.
extern "C" size_t LiteRtNvidiaInt8WeightGemmPartBytes(
    const LiteRtNvidiaGemmShape* shape);

// The largest workspace bytes needed by LiteRtNvidiaLaunchBf16Int8GemmNormed
// for any supported row count in [min_rows, max_shape->rows] (multiples of
// 128) with max_shape's other dimensions and weight_bits == 8. Bounds
// dynamic profiles where smaller row counts qualify for Stream-K parts while
// larger row counts do not.
extern "C" size_t LiteRtNvidiaInt8WeightGemmWorkspaceBytesForRowRange(
    int32_t min_rows, const LiteRtNvidiaGemmShape* max_shape);

// Overrides LITERT_NVIDIA_INT8_GEMM_STREAM and
// LITERT_NVIDIA_INT8_GEMM_STREAM_K for tests: 0 keeps the 2-D grids of the
// INT8-weight GEMM, 1 lets it split the input dims of a tile between blocks
// (Stream-K, the default), 2 lets its blocks walk whole tiles, and any other
// value restores the environment variables.
extern "C" void LiteRtNvidiaSetInt8WeightGemmStream(int32_t mode);

// The same product on the int8 tensor cores (subbyte_gemm_int8.cu): int8
// activations per block of 128 input dims, the 32 input dims with the largest
// magnitude over the rows added back exactly through an fp16 MMA chunk.
// `positions` (null: every row counts) are the token positions of the rows:
// the 32 dims are then those of the rows whose position continues the first
// row's (positions[r] == positions[0] + r), so the padding a runtime appends
// to a chunk (LiteRT-LM's rows past the tokens hold position 0) does not
// choose them for the chunk's rows. Every row is multiplied either way.
// Per-channel scales (scale_block 0) or blockwise ones (32: the scale of
// each 32-dim slice applies to its int32 sums in fp32, and the activation
// scales round up to 16 significant bits), input_size a multiple of 128 and
// at most 24576. The workspace is this kernel's own, not the fp16 kernel's.
extern "C" bool LiteRtNvidiaInt8GemmSupports(
    const LiteRtNvidiaGemmShape* shape);
extern "C" size_t LiteRtNvidiaInt8GemmWorkspaceBytes(
    const LiteRtNvidiaGemmShape* shape);
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const int32_t* positions, const float* norm_scale, float norm_eps,
    float norm_multiplier, const uint8_t* weights, const void* scales,
    void* output, void* workspace, cudaStream_t stream);

// Overrides LITERT_NVIDIA_INT8_GEMM_FUSED_PREP for tests: 0 forces the legacy
// prep path, > 0 forces the fused prep path, < 0 restores the environment
// variable (default on).
extern "C" void LiteRtNvidiaSetInt8GemmFusedPrep(int32_t enabled);

// Overrides LITERT_NVIDIA_GEMM_SCALE_ROWS_FAST for tests: 0 disables the
// register-cached ScaleRows path, > 0 enables it, < 0 restores the environment
// variable (default on).
extern "C" void LiteRtNvidiaSetGemmScaleRowsFast(int32_t enabled);

// Overrides LITERT_NVIDIA_GROUPED_GEMM_WIDE for tests: 0 disables the
// 256-thread wide grouped GEMM kernel, > 0 enables it, < 0 restores the
// environment variable (default off).
extern "C" void LiteRtNvidiaSetGroupedGemmWideOverrideForTest(int32_t enabled);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_H_
