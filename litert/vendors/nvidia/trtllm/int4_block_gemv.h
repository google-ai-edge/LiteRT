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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT4_BLOCK_GEMV_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT4_BLOCK_GEMV_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

// GEMV over TFLite blockwise-quantized INT4 weights (Gemma 4 26B-A4B): raw
// row-major signed INT4 values, two per byte and the even element in the low
// nibble, with one FP16 scale per block of 32 input dims:
//   y[r][n] = sum_b scales[n][b] * sum_{k in block b} activation[r][k] *
//   w[n][k]
// Activations and outputs are BF16; products and sums are FP32. The weights
// are [output_size, input_size / 2] bytes, the scales [output_size,
// input_size / 32] halves, both the layout of the model file.
//
// `rows` activation rows, 1 for decode and up to
// kLiteRtNvidiaInt4BlockGemvMaxRows for a verify step, share every weight
// read. input_size must be a multiple of 32. Two or more rows (a verify step)
// multiply on the tensor cores (BF16 MMA, FP32 accumulation): a nibble is an
// exact BF16 value, a block's sum takes its scale after the block, and FP32
// activations (a fused norm's scaled ones) enter as a BF16 high and low part.
// Only the order of the FP32 sums and those activations' last bits differ
// from one row's arithmetic, which a row alone keeps bit for bit.
//
// `gate` selects a gated feed-forward: the weights and scales then hold
// 2 * output_size rows, the gate projection followed by the up projection,
// and output[r][n] = act(y_gate[r][n]) * y_up[r][n] with the tanh
// approximation (1) or the exact erf form (2) of GELU, or SiLU (3, Qwen 3.5's
// SwiGLU); 0 is a plain GEMV.
constexpr int kLiteRtNvidiaInt4BlockGemvMaxRows = 8;

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int rows, int input_size, int output_size, int gate,
    cudaStream_t stream);

// The same product with an RMS norm of the activation rows fused in front
// of it (Gemma's rms_norm composite feeding a projection): each row x is
// replaced by x * rsqrt(mean(x^2) + norm_eps) * norm_scale[k] *
// norm_multiplier, with `norm_scale` an FP32 vector of input_size values.
// A null norm_scale is the plain product.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int rows, int input_size, int output_size, int gate,
    cudaStream_t stream);

// The same product for rows that are separate sequences (a batched decode
// step: one row per sequence slot): every row's sums are the ones the row
// gets alone (rows 1), bit for bit, on the CUDA cores, while the weights are
// still read once for all the rows. Rows 1 to
// kLiteRtNvidiaInt4BlockGemvMaxRows.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int rows, int input_size, int output_size, int gate,
    cudaStream_t stream);

// The same products over TFLite blockwise quantization with a scale block of
// any multiple of 32 input dims and a zero point per block:
//   y[r][n] = sum_k (w[n][k] - zero_points[n][k / scale_block]) *
//             scales[n][k / scale_block] * activation[r][k]
// `scales` are FP16 and `zero_points` FP32, both [output_size, input_size /
// scale_block] (with a gate, 2 * output_size rows) in the layout of the model
// file; a null `zero_points` is no zero points. input_size is a multiple of
// scale_block, and zero_points are aligned to 4 bytes. The dequantized weight
// (w - zero_point) * scale and its product with the activation are FP32, so a
// zero point keeps every bit FP32 holds. The fused norm, the gate and the
// row-concatenated weights of several projections mean what they mean above.
//
// scale_block 32 without zero points is LiteRtNvidiaLaunchBf16Int4BlockGemv-
// RowsNormed (slot_rows 0) or -SlotRowsNormed (nonzero) itself: the same
// kernels, the same bits. Every other form runs 1 to
// kLiteRtNvidiaInt4BlockGemvMaxRows rows on the CUDA cores, each row with the
// sums it gets alone whatever slot_rows says (two or more rows do not take
// the tensor cores), the weights read once for all the rows.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* zero_points, int scale_block, const float* norm_scale,
    float norm_eps, float norm_multiplier, void* output, int rows,
    int input_size, int output_size, int gate, int slot_rows,
    cudaStream_t stream);

// Test-only: the kernels LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed
// runs for wide scale blocks or zero points, for any scale_block that is a
// multiple of 32 and with or without zero points: with scale_block 32 and no
// zero points too, where that launch takes the kernels of
// LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed, whose one-row and slot-row
// bits these kernels then reproduce.
extern "C" cudaError_t LiteRtNvidiaLaunchInt4WideBlockGemvKernelForTest(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* zero_points, int scale_block, const float* norm_scale,
    float norm_eps, float norm_multiplier, void* output, int rows,
    int input_size, int output_size, int gate, cudaStream_t stream);

// Test-only override for the output channels a block of those kernels
// computes: 2, 4 or 8 forces that many (blocks of sixteen warps, which long
// rows into few outputs take, keep their one), < 0 restores the rule. The
// output bits do not depend on it.
extern "C" void LiteRtNvidiaSetInt4WideBlockGemvTileRowsOverrideForTest(
    int32_t tile_rows);

// Mixture-of-experts feed-forward over blockwise INT4 experts (the "moe"
// custom op of Gemma 4 26B-A4B): for every activation row r and each of its
// top_k routed experts e = top_indices[r][j],
//   hidden = gelu(x_r . gate_e) * (x_r . up_e)          [hidden_dim]
//   out_r += top_weights[r][j] * per_expert_scale[e] * (hidden . down_e)
// The model's layout interleaves the experts within the output dimension:
// row o of expert e of the gate and up projections is row o * experts + e of
// a [hidden_dim * experts, model_dim] INT4 matrix, and of the down projection
// row o * experts + e of [model_dim * experts, hidden_dim]; the scales are
// FP16 per block of 32 input dims in the same row order. An arena holds the
// rows in that order or expert by expert (`expert_major`). Activations and
// outputs are BF16.
struct LiteRtNvidiaMoeArena {
  const uint8_t* gate;
  const uint8_t* up;
  const uint8_t* down;
  const void* gate_scales;
  const void* up_scales;
  const void* down_scales;
  // The router's INT4 blockwise rows [experts, model_dim] and FP16 scales
  // (the fused launch only; null otherwise).
  const uint8_t* router;
  const void* router_scales;
  // The layer's dense feed-forward (the layer-block launch only; null
  // otherwise): its gate and up INT4 rows stacked [2 * dense_hidden,
  // model_dim] with FP16 scales, and its down rows [model_dim, dense_hidden]
  // with theirs.
  const uint8_t* dense_gate_up;
  const void* dense_gate_up_scales;
  const uint8_t* dense_down;
  const void* dense_down_scales;
  // Compact expert scales (compact_scales != 0): gate_scales, up_scales and
  // down_scales then hold one byte per block, the block's scale as a
  // fraction (in 255ths) of its row's maximum, and these hold the rows'
  // maxima as FP16, one per row in the piece's row order.
  const void* gate_scale_max;
  const void* up_scale_max;
  const void* down_scale_max;
  int32_t compact_scales;
  // The experts' rows (weights, scales and maxima) expert by expert
  // (expert_major != 0): row o of expert e is row e * hidden_dim + o of the
  // gate and up projections and row e * model_dim + o of the down
  // projection, so that what a routed expert reads is contiguous. In the
  // model's order an expert's rows lie `experts` rows apart, each among the
  // rows of the experts not routed to.
  int32_t expert_major;
  // A verify step's rows (2 to kLiteRtNvidiaInt4BlockGemvMaxRows) grouped by
  // expert (group_rows != 0, compact scales only): an expert's weights are
  // read once for the rows routed to it instead of once per row, the rows
  // multiplied on the tensor cores (the rounding of the dense GEMV's rows).
  int32_t group_rows;
  // The pieces are in mapped host memory (host_memory != 0: a layer that did
  // not fit the device), which the prefill's grouped GEMM reads in whole
  // tiles (LiteRtNvidiaGroupedGemmWeights::host_memory).
  int32_t host_memory;
  // Optional in-place hidden Kronecker rotation between the gated hidden
  // projection and the down projection (LiteRtNvidiaLaunchMoeHiddenRotation).
  // Null hidden_rot_q2 disables rotation; hidden_rot_q1 may be null for stage
  // 1 only.
  const float* hidden_rot_q2;
  const float* hidden_rot_q1;
  int32_t hidden_rot_d;
  // The experts' weight codes: 0 or 4, INT4 nibbles (two per byte); 2, INT2
  // crumbs (four per byte, least-significant first), the model file's bytes.
  // INT2 experts take compact scales and device memory, and neither a fused
  // norm nor a layer block.
  int32_t weight_bits;
  // INT2 only. The value of a crumb c is ((c ^ 2) << centered) - (2 +
  // centered): 0, the two's-complement code q; 1, 2q + 1 (centered INT2,
  // whose scales in the arena are half the model's).
  int32_t centered;
};

// A loader's step from the model's order to an expert-major arena: copies
// the rows of the output channels [first_channel, first_channel + channels)
// of a projection, `model_rows` in the model's order (row (c - first_channel)
// * experts + e), to their places in the expert-major projection
// `expert_rows` (row e * expert_channels + c). A row is row_bytes long, a
// multiple of 16; both are device memory aligned to 16 bytes.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeExpertRows(
    const void* model_rows, void* expert_rows, int32_t first_channel,
    int32_t channels, int32_t experts, int32_t expert_channels,
    int32_t row_bytes, cudaStream_t stream);

// A row of block scales into the compact format: the row's maximum as FP16
// bits, then each block's scale as round(255 * scale / maximum) (scales are
// non-negative; a negative one quantizes to 0).
extern "C" void LiteRtNvidiaCompactScaleRow(const float* scales, int32_t blocks,
                                            uint8_t* fractions,
                                            uint16_t* max_half);

struct LiteRtNvidiaMoeShape {
  int32_t rows;
  int32_t top_k;
  int32_t experts;
  int32_t model_dim;   // a multiple of 32
  int32_t hidden_dim;  // a multiple of 32
  int32_t gate;        // 1: tanh GELU, 2: erf GELU, 3: SiLU
  // Prefill (more rows than kLiteRtNvidiaInt4BlockGemvMaxRows), nonzero: each
  // token's row is normed and scaled once, the experts' grouped GEMMs gather
  // their rows, and what they compute is held per routed (token, expert) pair.
  // Zero: the rows are gathered ahead of the GEMMs, each token's normed and
  // scaled once per routed expert and written where the GEMM reads it back,
  // and every buffer holds the rows padded to the experts' tiles (the pairs
  // and up to a tile of 128 rows per expert). The output is the same bit for
  // bit. A launch's workspace is the one its shape asks for
  // (LiteRtNvidiaMoeWorkspaceBytes, LiteRtNvidiaMoeBlockWorkspaceBytes), which
  // is smaller with unique_rows, so an engine carries the value it was built
  // with.
  int32_t unique_rows;
  // Optional softcaps applied to the gate and up hidden projections before the
  // SiLU gate product (gate == 3 only; 0 disables):
  //   cap(x, c) = c > 0 ? c * tanh(x / c) : x
  //   hidden = (cap(gate, gate_softcap) * sigmoid(gate)) * cap(up, up_softcap)
  // Sigmoid is evaluated on the uncapped gate projection.
  float gate_softcap;
  float up_softcap;
};

// Whether the launch takes the shape: rows >= 1, top_k in [1, 32], experts
// in [1, 1024], the dims multiples of 32, and finite non-negative softcaps
// (SiLU gate == 3 only when either softcap is > 0).
extern "C" bool LiteRtNvidiaMoeSupports(const LiteRtNvidiaMoeShape* shape);

// The scratch bytes a launch of the shape needs.
extern "C" size_t LiteRtNvidiaMoeWorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape);

// A few rows (decode, a verify step: rows <= kLiteRtNvidiaInt4BlockGemvMaxRows)
// run one GEMV per routed expert; more rows (prefill) are grouped by expert
// so that an expert's weights are read once per tile of tokens
// (LiteRtNvidiaMoeShape::unique_rows says how the tokens' rows reach it).
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4Block(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const int32_t* top_indices,
    const float* top_weights, const float* per_expert_scale, void* workspace,
    void* output, cudaStream_t stream);

// Mixture-of-experts feed-forward routed directly from BF16 router logits
// [..., logits_stride] at column slice [logits_offset, logits_offset + experts)
// without a fused router GEMV or RMS norm. When `select_bf16_prob != 0`, each
// row's softmax probabilities are rounded to BF16 before top-k selection (ties
// to lower index), and with `renormalize != 0` the FP32 sum of the selected
// BF16 probabilities and each renormalized weight are rounded to BF16.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogits(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const void* logits, int32_t logits_offset,
    int32_t logits_stride, int renormalize, int select_bf16_prob,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream);

// Same as LiteRtNvidiaLaunchMoeInt4BlockLogits, reading FP32 router logits
// [..., logits_stride] at column slice [logits_offset, logits_offset +
// experts).
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* logits, int32_t logits_offset,
    int32_t logits_stride, int renormalize, int select_bf16_prob,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream);

// The whole mixture-of-experts block of a layer from the residual stream
// `activation` [rows, model_dim]: the router's RMS norm (router_norm_scale,
// times router_multiplier), the router's logits from the arena's router
// rows, a softmax, the top_k experts (renormalized to a sum of one with
// `renormalize`), and the experts over the row normalized with
// expert_norm_scale; both norms share norm_eps. rows <= model_dim <= 4096.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockFused(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* per_expert_scale,
    const float* router_norm_scale, float router_multiplier,
    const float* expert_norm_scale, float norm_eps, int renormalize,
    void* workspace, void* output, cudaStream_t stream);

// The rest of a layer's feed-forward block around the experts.
struct LiteRtNvidiaMoeBlockParams {
  int32_t dense_hidden;           // the dense feed-forward's hidden size
  int32_t dense_gate;             // its GELU: 1 tanh approximation, 2 erf
  float residual_multiplier;      // scales the block's output
  const float* dense_norm_scale;  // [model_dim] the dense input norm
  const float* dense_post_scale;  // [model_dim] the dense output norm
  const float* moe_post_scale;    // [model_dim] the experts' output norm
  const float* sum_post_scale;    // [model_dim] the norm of their sum
  cudaStream_t side_stream;       // the dense feed-forward runs here
  cudaEvent_t fork;               // the events that fork and join it
  cudaEvent_t join;
};

// The scratch bytes LiteRtNvidiaLaunchMoeLayerBlock needs.
extern "C" size_t LiteRtNvidiaMoeBlockWorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape, int32_t dense_hidden,
    int32_t dense_gate);

// LiteRtNvidiaLaunchMoeInt4BlockFused and the rest of the layer's
// feed-forward block, Gemma 4's:
//   dense = down(gelu(gate(n_d(x))) * up(n_d(x)))      (the arena's dense rows)
//   output = (x + n_s(n_dp(dense) + n_mp(moe))) * residual_multiplier
// where every n is an RMS norm (norm_eps) scaled by its vector. The dense
// feed-forward runs on block->side_stream, forked from `stream` through
// block->fork and joined back through block->join before the epilogue.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeLayerBlock(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* per_expert_scale,
    const float* router_norm_scale, float router_multiplier,
    const float* expert_norm_scale, float norm_eps, int renormalize,
    const LiteRtNvidiaMoeBlockParams* block, void* workspace, void* output,
    cudaStream_t stream);

// LiteRtNvidiaLaunchMoeLayerBlock for rows that are separate sequences (the
// slots of a batched decode step, 1 to kLiteRtNvidiaInt4BlockGemvMaxRows):
// every row gets the bits that launch gives it alone. The router and the
// dense feed-forward read their weights once for all the rows, on the FP32
// kernels (LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed) where a verify
// step's rows take the tensor cores, and each row's experts run as the row's
// own (arena->group_rows is not followed: its grouped kernels round as the
// tensor cores do). So a launch reads the router and the dense pieces once
// and top_k experts per row, where a launch per row reads all of them per
// row. The arguments and the workspace are that launch's.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* per_expert_scale,
    const float* router_norm_scale, float router_multiplier,
    const float* expert_norm_scale, float norm_eps, int renormalize,
    const LiteRtNvidiaMoeBlockParams* block, void* workspace, void* output,
    cudaStream_t stream);

// --- Staged decode of an arena in host memory --------------------------------
//
// A decode launch over an arena that lies in mapped host memory, through a
// stage: device memory for a few of its experts. The launch copies the routed
// experts the stage does not hold from the arena, 16 bytes a load, and runs
// the kernels of LiteRtNvidiaLaunchMoeInt4Block over the stage, which then
// read device memory only. A sticky stage keeps its experts from one launch
// to the next and skips the copy of an expert routed again.
inline constexpr int32_t kLiteRtNvidiaMoeStageMaxSlots = 64;

struct LiteRtNvidiaMoeStage {
  // Device memory of LiteRtNvidiaMoeStageBytes() bytes, aligned to 256 bytes
  // and zero-filled once (every slot empty). It is the stage's state between
  // launches, which are in stream order on it, and belongs to one arena: the
  // caller's memory, not a launch's workspace.
  void* buffer;
  // The experts it holds: top_k <= slots <= min(experts,
  // kLiteRtNvidiaMoeStageMaxSlots).
  int32_t slots;
  // Nonzero: a slot keeps its expert between launches. Zero: every expert a
  // row routes is copied.
  int32_t sticky;
};

// The bytes of a stage of `slots` slots for the experts of `shape` (its
// top_k, experts and dims; not its rows) in the codes and scales of `arena`:
// a header of 4 KiB and the experts' pieces. 0 where no stage holds them: a
// shape or codes no decode launch takes, or slots out of their range.
extern "C" size_t LiteRtNvidiaMoeStageBytes(const LiteRtNvidiaMoeShape* shape,
                                            const LiteRtNvidiaMoeArena* arena,
                                            int32_t slots);

// Whether the staged launches take the shape, the arena and the stage. False
// where the launch must take the existing path: rows above
// kLiteRtNvidiaInt4BlockGemvMaxRows, a router or dense pieces, or INT4
// experts in a launch that groups its rows (LiteRtNvidiaMoeArena::group_rows,
// whose kernels round as the tensor cores do); and for an arena or a stage no
// launch takes (a null or misaligned buffer, slots out of their range, codes
// that are neither INT4 nor compact INT2).
extern "C" bool LiteRtNvidiaMoeStagedSupports(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage);

// LiteRtNvidiaLaunchMoeInt4Block over `arena` through `stage`. `arena` is the
// source: its pieces may be mapped host memory (whatever its host_memory
// says), INT4 or compact INT2, in either row order. Every row gets the bits
// LiteRtNvidiaLaunchMoeInt4Block gives it over the same arena in device
// memory with group_rows 0: the rows are staged and run one after the other,
// each as a row alone. `workspace` is the one of `shape`
// (LiteRtNvidiaMoeWorkspaceBytes). cudaErrorInvalidValue, with nothing
// launched, where LiteRtNvidiaMoeStagedSupports is false or an argument is
// null.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockStaged(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream);

// LiteRtNvidiaLaunchMoeInt4BlockLogits (logits_fp32 0: BF16 logits) or
// LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32 (nonzero: FP32 logits) over
// `arena` through `stage`, likewise.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogitsStaged(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const void* logits, int32_t logits_offset, int32_t logits_stride,
    int renormalize, int select_bf16_prob, int logits_fp32,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream);

// --- Dynamic storage-tier streaming over a mapped host pool (§7) -------------
//
// Three-tier execution for general `tfl.custom("moe")`:
//   T0: existing sticky LiteRtNvidiaMoeStage in device memory
//   T1: mapped pinned host pool of `pool_slots` expert-major records with
//       mapped `pool_slot[experts]` table (-1 absent, else 0..pool_slots-1)
//   T2: host MoeStreamSession storage reader via LiteRtNvidiaMoePoolMailbox
//
// Decode (rows == 1) and verify (2 <= rows <= 8) stage misses from T1 into T0
// (with hit bypass when all needed experts are in T0/T1, and grouped verify
// waves when group_rows != 0). Prefill (rows > 8) runs in waves of at most
// `pool_slots` experts per wave (blocks outside the wave return at entry).
// On a wait/read failure, missing experts contribute exact zeros and
// `mailbox->device_status` is latched (never slot-0 fallback).
struct LiteRtNvidiaMoePool {
  // Device-visible LiteRtNvidiaMoePoolMailbox*.
  void* mailbox;
  // Device-visible mapped table [experts]: >= 0 is pool slot, -1 absent.
  const int32_t* pool_slot;
  // Device-visible mapped base of the host pool [pool_slots, pool_slot_stride].
  const uint8_t* pool_records;
  int32_t pool_slots;
  uint64_t pool_slot_stride;
  // Byte offsets of the 9 expert-major pieces inside one pool slot:
  //   0..2: gate, up, down weights
  //   3..5: gate, up, down scales (compact fractions when compact_scales != 0)
  //   6..8: gate, up, down scale maxima (FP16 when compact_scales != 0, else 0)
  uint64_t piece_offsets[9];
  int32_t compact_scales;
  int32_t group_rows;
  int32_t weight_bits;  // 0 or 4: INT4; 2: INT2 (compact)
  int32_t centered;
  const float* hidden_rot_q2;
  const float* hidden_rot_q1;
  int32_t hidden_rot_d;
};

extern "C" bool LiteRtNvidiaMoeStreamedSupports(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoePool* pool,
    const LiteRtNvidiaMoeStage* stage);

extern "C" size_t LiteRtNvidiaMoeStreamedWorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape);

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockStreamed(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoePool* pool,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream);

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogitsStreamed(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoePool* pool,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const void* logits, int32_t logits_offset, int32_t logits_stride,
    int renormalize, int select_bf16_prob, int logits_fp32,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream);

// Slots found and slots copied since the buffer was zero-filled: the routed
// (row, slot) pairs whose expert the stage held, and the experts copied into
// it. Synchronizes the device: not for a stream that is being captured.
extern "C" cudaError_t LiteRtNvidiaMoeStageCounters(
    const LiteRtNvidiaMoeStage* stage, uint64_t* hits, uint64_t* copies);

// Waves of a staged layer-block launch over `shape` and `arena` with `slots`
// slots (`slot_rows` nonzero: the slot-rows launch, which does not group its
// rows). 0 for arguments no launch takes (rows outside 1..8, top_k < 1,
// slots < top_k, slots > min(experts, kLiteRtNvidiaMoeStageMaxSlots)). Pure
// host function.
extern "C" int32_t LiteRtNvidiaMoeBlockStageWaves(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    int32_t slots, int32_t slot_rows);

// Whether LiteRtNvidiaLaunchMoeLayerBlockStaged takes the shape, the arena
// and the stage: rows 1 to kLiteRtNvidiaInt4BlockGemvMaxRows, INT4 experts,
// router and dense pieces present, a stage LiteRtNvidiaMoeStageBytes() takes,
// and no hidden rotation.
extern "C" bool LiteRtNvidiaMoeBlockStagedSupports(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage);

// LiteRtNvidiaLaunchMoeLayerBlock (slot_rows 0) or
// LiteRtNvidiaLaunchMoeLayerBlockSlotRows (nonzero) with the experts read
// through `stage`: the arena's gate, up and down weights, scales and maxima
// may be mapped host memory, while the router and dense pieces are read as
// they are. `workspace` is the one of the unstaged launch
// (LiteRtNvidiaMoeBlockWorkspaceBytes). cudaErrorInvalidValue, with nothing
// launched, where LiteRtNvidiaMoeBlockStagedSupports is false or an argument
// is invalid.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeLayerBlockStaged(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const float* per_expert_scale, const float* router_norm_scale,
    float router_multiplier, const float* expert_norm_scale, float norm_eps,
    int renormalize, const LiteRtNvidiaMoeBlockParams* block, int slot_rows,
    void* workspace, void* output, cudaStream_t stream);

// The stage plan policy on the host (the plan kernels' specification; pure
// host function).
struct LiteRtNvidiaMoeStagePlanState {
  uint64_t epoch;
  uint64_t hits;
  uint64_t copies;
  uint64_t copy_mask;
  uint64_t age[kLiteRtNvidiaMoeStageMaxSlots];
  int32_t tag[kLiteRtNvidiaMoeStageMaxSlots];
};

extern "C" void LiteRtNvidiaMoeStagePlanReference(
    LiteRtNvidiaMoeStagePlanState* state, const int32_t* experts_in,
    int32_t count, int32_t experts, int32_t slots, int32_t sticky,
    int32_t* slots_out);

// Test-only: one device plan step over `count` (<= 256) expert ids on the
// stage, then writes the assigned slots and resulting state. Synchronizes.
extern "C" cudaError_t LiteRtNvidiaMoeStagePlanForTest(
    const LiteRtNvidiaMoeStage* stage, const int32_t* experts_in, int32_t count,
    int32_t experts, int32_t* slots_out,
    LiteRtNvidiaMoeStagePlanState* state_out);

// Test-only override for the 64-thread (two-warp) decode hidden tier for
// 33..64 input blocks: 0 forces the 96-thread tier, >0 forces 64 threads,
// <0 restores the default (enabled).
extern "C" void LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(int32_t mode);

// Test-only override for the single-pass gate+up INT2 hidden kernel
// (LITERT_NVIDIA_MOE_INT2_DUAL): 0 forces the two-pass kernel, >0 forces the
// single-pass dual kernel, <0 restores the environment setting (default on).
extern "C" void LiteRtNvidiaSetMoeInt2DualOverrideForTest(int32_t mode);

// Test-only override for the single-pass gate+up hidden kernel over INT4
// experts without a fused norm (LITERT_NVIDIA_MOE_INT4_DUAL): 0 forces the
// two-pass kernel, 1 the single-pass kernel on the 32- and 64-thread tiers
// (up to 64 input blocks; the default), 2 on every tier, <0 restores the
// environment setting.
extern "C" void LiteRtNvidiaSetMoeInt4DualOverrideForTest(int32_t mode);

// Test-only override for the tiles of four hidden channels a block of the
// single-pass hidden kernel takes (LITERT_NVIDIA_MOE_DUAL_SUB_TILES): 0 sizes
// the grid to the device (the default: as many as bring one tile a block
// within the blocks its multiprocessors hold at once, 1 to 4), 1 to 4 forces
// that many, <0 restores the environment setting. The output bits do not
// depend on it.
extern "C" void LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(
    int32_t sub_tiles);

// Test-only: forgets what the device said of the single-pass hidden kernel's
// occupancy, so that the next launch asks again (as the first launch of a
// process does, which may be one a stream capture records).
extern "C" void LiteRtNvidiaResetMoeDualOccupancyForTest(void);

// Test-only: the tiles a block of the single-pass hidden kernel takes in a
// decode launch of `shape` over `arena` on the current device (1 to 4), or 0
// where the launch runs another hidden kernel (the two-pass one, a normed
// launch's own, a verify step's grouped rows) or `shape` is a prefill's.
// `normed` nonzero: a launch with a fused norm.
extern "C" int32_t LiteRtNvidiaMoeDualHiddenSubTilesForTest(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    int32_t normed);

// Test-only override for the prefill's one routing and tiling kernel
// (LITERT_NVIDIA_MOE_PREFILL_FUSED_ROUTE; up to 65536 routed pairs): 0 forces
// the memset and the five kernels it replaces, >0 forces the one kernel, <0
// restores the environment setting (default on). The output bits do not
// depend on it.
extern "C" void LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(
    int32_t mode);

// Test-only override for the prefill's gather-combine of eight columns a
// thread (LITERT_NVIDIA_MOE_COMBINE_VECTOR), which a launch takes where the
// workspace and the output are aligned to 16 bytes: 0 forces the kernel of a
// column a thread, >0 allows the vectorized one, <0 restores the environment
// setting (default on). The output bits do not depend on it.
extern "C" void LiteRtNvidiaSetMoeCombineVectorOverrideForTest(int32_t mode);

// Test-only override for the prefill's hidden rotation with the down GEMM's
// row scaling in one launch (LITERT_NVIDIA_MOE_ROTATION_SCALE_FUSED), which a
// launch with unique_rows and both rotation matrices takes where
// LiteRtNvidiaLaunchMoeHiddenRotationScaled takes its rows: 0 forces the
// rotation and the scaling as two launches, >0 allows the one, <0 restores
// the environment setting (default on). The output bits do not depend on it.
extern "C" void LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(
    int32_t mode);

// Test-only: how a prefill launch (rows above
// kLiteRtNvidiaInt4BlockGemvMaxRows) routes and combines, and where its
// workspace holds the routing tables its GEMMs and its combine read.
struct LiteRtNvidiaMoePrefillPlan {
  int32_t fused_route;     // nonzero: the one routing and tiling kernel
  int32_t vector_combine;  // nonzero: the vectorized gather-combine
  int32_t tile_rows;       // the rows of an expert's tile: 64 or 128
  int32_t max_tiles;       // the tiles the tables cover
  // Byte offsets in the workspace of the int32_t tables.
  size_t tile_experts;  // [max_tiles] a tile's expert, -1 unused
  size_t row_source;    // [max_tiles * tile_rows] a row's token; -1 a zero
                        // row, -2 unused
  size_t row_self;      // [max_tiles * tile_rows] the row (with unique_rows
                        // its pair); -1 a zero row's with unique_rows, -2
                        // unused
  size_t pair_row;      // [rows * top_k] a routed pair's row (with
                        // unique_rows the pair)
};

// Test-only: fills `plan` for a launch of `shape` over `arena` with that
// workspace and output (LiteRtNvidiaLaunchMoeInt4Block and the logits
// launches). False for a shape that is not a prefill's or that no launch
// takes.
extern "C" bool LiteRtNvidiaMoePrefillPlanForTest(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* workspace, const void* output,
    LiteRtNvidiaMoePrefillPlan* plan);

// Test-only override for the narrow ungated GEMV (128..256 outputs, tiers up
// to 96 threads) tile rows (LITERT_NVIDIA_GEMV_NARROW_TILE_ROWS): 1, 2 or 4
// forces that many rows a block for every row count; <0 restores the
// environment setting (default 4 for rows <= 5, 2 for rows 6..8).
extern "C" void LiteRtNvidiaSetGemvNarrowTileRowsOverrideForTest(
    int32_t tile_rows);

// Test-only override for the one-row dense feed-forward branch inside
// LiteRtNvidiaLaunchMoeLayerBlock* (LITERT_NVIDIA_MOE_BLOCK_DENSE_TILE_ROWS):
// 0 uses the tier rules (Drop 1), 2/4/8 forces that many rows a block, <0
// restores the environment setting (default 4).
extern "C" void LiteRtNvidiaSetMoeBlockDenseTileRowsOverrideForTest(
    int32_t tile_rows);

// Test-only override for enqueuing the router GEMV before the side-stream fork
// in LiteRtNvidiaLaunchMoeLayerBlock* (LITERT_NVIDIA_MOE_BLOCK_ROUTER_FIRST=N,
// 0..8): enqueues the router before the fork for launches of up to `max_rows`
// rows (never for prefill rows). 0 uses Drop 1's fork-first order for every
// launch; 1..8 sets the max row count (clamped to 8); <0 restores the
// environment setting (default 1).
extern "C" void LiteRtNvidiaSetMoeBlockRouterFirstOverrideForTest(
    int32_t max_rows);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT4_BLOCK_GEMV_H_
