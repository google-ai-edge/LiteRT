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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_BLOCK_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_BLOCK_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/gated_delta.h"

// odml.gated_delta_block: a gated DeltaNet layer from the output of its short
// convolution to the input of its output projection, over the rows of a
// prefill chunk or a decode step, FP32 in and out. With Hk key heads of Dk
// and Hv value heads of Dv:
//   conv_out [tokens][2 * Hk * Dk + Hv * Dv]   q, k and v, head after head
//   zba      [tokens][Hv * Dv + 2 * Hv]        z, then b and a per value head
//   a_log, dt_bias [Hv], norm_weight [Dv]
//   state    [Hv][Dk][Dv]
//   mask     [tokens], or none: 0 for a row of padding
// and, as the composite's decomposition has it,
//   beta = sigmoid(b) * mask
//   g    = -exp(a_log) * softplus(a + dt_bias) * mask
//   q    = l2_norm(q * mask) / sqrt(Dk),  k = l2_norm(k)
//          (l2_norm(x) = x * rsqrt(sum(x^2) + eps))
//   o    = the gated delta rule (gated_delta.h) from `state`. Under a mask a
//          chunk of several rows has a valid length, the row after the last
//          one the mask keeps: the rows from there on output zero and leave
//          the state alone, as a dropped row before it does by its zero q,
//          beta and g
//   out  = rms_norm(o over a head's Dv values) * norm_weight (norm_eps)
//          * silu(z), or sigmoid(z) with sigmoid_gate; zero for a row the mask
//          drops                                [tokens][Hv * Dv]
struct LiteRtNvidiaGatedDeltaBlockParams {
  int32_t tokens;
  int32_t key_heads;
  int32_t value_heads;   // a multiple of key_heads
  int32_t key_dim;       // per head: 64, 128 or 256
  int32_t value_dim;     // per head: a multiple of 32
  float eps;             // of the l2 norms of q and k
  float norm_eps;        // of the output's rms norm
  int32_t sigmoid_gate;  // the output gate: 0 silu(z), 1 sigmoid(z)
};

extern "C" bool LiteRtNvidiaGatedDeltaBlockSupports(
    const LiteRtNvidiaGatedDeltaBlockParams* params);

// The bytes of `workspace` a launch needs, 0 for unsupported params.
extern "C" size_t LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(
    const LiteRtNvidiaGatedDeltaBlockParams* params);

// `mask` may be null (every row counts). `new_state` may be `state` (an
// in-place update).
extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaBlock(
    const LiteRtNvidiaGatedDeltaBlockParams* params, const float* conv_out,
    const float* zba, const float* a_log, const float* dt_bias,
    const float* norm_weight, const float* state, const float* mask, float* out,
    float* new_state, void* workspace, cudaStream_t stream);

// Fused odml.short_conv_step + odml.gated_delta_block reading a fused GEMV
// group's BF16 row `proj` [.., tokens, proj_stride] at `conv_offset` (C =
// 2 * Hk * Dk + Hv * Dv channels) and `zba_offset` (Hv * (Dv + 2) elements)
// and writing BF16 `out` [.., tokens, Hv * Dv].
// Matches the standalone chain (BF16->FP32 -> short_conv -> FP32->BF16->FP32
// -> gated_delta_block -> FP32->BF16) bit for bit: the convolution output is
// rounded to BF16 and widened before the block's norms and v copy, and the
// block output is rounded to BF16 with round-to-nearest-even.
struct LiteRtNvidiaFusedGatedDeltaBlockParams {
  LiteRtNvidiaGatedDeltaBlockParams block;
  int32_t taps;           // 2 to 16
  int32_t silu;           // short conv SiLU activation
  int32_t channels_last;  // layout of conv_state and conv_weight
  int32_t proj_stride;    // elements per BF16 row of proj
  int32_t conv_offset;    // start column of short conv input in proj
  int32_t zba_offset;     // start column of zba in proj
};

extern "C" bool LiteRtNvidiaFusedGatedDeltaBlockSupports(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* params);

// The bytes of `workspace` a fused launch needs, 0 for unsupported params.
extern "C" size_t LiteRtNvidiaFusedGatedDeltaBlockWorkspaceBytes(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* params);

// `proj` and `out` are BF16. `valid_len` (optional device INT32) governs only
// the short-conv state update; `mask` (optional FP32 [tokens]) governs only
// the gated delta block. `new_conv_state` may alias `conv_state` and
// `new_state` may alias `state`.
extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlock(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* params, const void* proj,
    const float* conv_state, const float* conv_weight, const float* a_log,
    const float* dt_bias, const float* norm_weight, const float* state,
    const int32_t* valid_len, const float* mask, void* out,
    float* new_conv_state, float* new_state, void* workspace,
    cudaStream_t stream);

// Same as LiteRtNvidiaLaunchFusedGatedDeltaBlock, additionally emitting
// per-row short-conv and/or recurrent state snapshots while updating
// `new_conv_state` and `new_state` in place.
extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlockWithRowStates(
    const LiteRtNvidiaFusedGatedDeltaBlockParams* params, const void* proj,
    const float* conv_state, const float* conv_weight, const float* a_log,
    const float* dt_bias, const float* norm_weight, const float* state,
    const int32_t* valid_len, const float* mask, void* out,
    float* new_conv_state, float* new_state,
    const LiteRtNvidiaRowStateOutputs* conv_row_states,
    const LiteRtNvidiaRowStateOutputs* rec_row_states, void* workspace,
    cudaStream_t stream);

// Split-projection variant reading separate BF16 `conv_proj`
// [.., tokens, conv_stride] at `conv_offset` (C = 2 * Hk * Dk + Hv * Dv
// channels) and `zba_proj` [.., tokens, zba_stride] at `zba_offset`
// (Hv * (Dv + 2) elements), avoiding concatenation prior to launch.
struct LiteRtNvidiaFusedGatedDeltaBlockSplitParams {
  LiteRtNvidiaGatedDeltaBlockParams block;
  int32_t taps;           // 2 to 16
  int32_t silu;           // short conv SiLU activation
  int32_t channels_last;  // layout of conv_state and conv_weight
  int32_t conv_stride;    // elements per BF16 row of conv_proj
  int32_t conv_offset;    // start column of short conv input in conv_proj
  int32_t zba_stride;     // elements per BF16 row of zba_proj
  int32_t zba_offset;     // start column of zba in zba_proj
};

extern "C" bool LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* params);

// The bytes of `workspace` a split fused launch needs, 0 for unsupported
// params.
extern "C" size_t LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* params);

// Split-projection variant of LiteRtNvidiaLaunchFusedGatedDeltaBlock.
// `conv_proj`, `zba_proj`, and `out` are BF16 (`conv_proj` and `zba_proj` may
// alias for a contiguous packed buffer). `new_conv_state` may alias
// `conv_state` and `new_state` may alias `state`.
extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* params,
    const void* conv_proj, const void* zba_proj, const float* conv_state,
    const float* conv_weight, const float* a_log, const float* dt_bias,
    const float* norm_weight, const float* state, const int32_t* valid_len,
    const float* mask, void* out, float* new_conv_state, float* new_state,
    void* workspace, cudaStream_t stream);

// Same as LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit, additionally emitting
// per-row short-conv and/or recurrent state snapshots while updating
// `new_conv_state` and `new_state` in place. When both snapshot descriptors
// are null or have count == 0, dispatches identically to the single-state
// launch.
extern "C" cudaError_t LiteRtNvidiaLaunchFusedGatedDeltaBlockSplitWithRowStates(
    const LiteRtNvidiaFusedGatedDeltaBlockSplitParams* params,
    const void* conv_proj, const void* zba_proj, const float* conv_state,
    const float* conv_weight, const float* a_log, const float* dt_bias,
    const float* norm_weight, const float* state, const int32_t* valid_len,
    const float* mask, void* out, float* new_conv_state, float* new_state,
    const LiteRtNvidiaRowStateOutputs* conv_row_states,
    const LiteRtNvidiaRowStateOutputs* rec_row_states, void* workspace,
    cudaStream_t stream);

// A fused launch of a chunk of several rows computes its prologue either a
// block per row of a head or, with the rows kernel, a warp per segment of a
// head's rows, and its epilogue a block per row (or, when forced for tests,
// with the epilogue rows kernel): the same bits, and the same launches of a
// captured graph. For tests: 1, never the rows kernels; 2, the prologue rows
// kernel for every chunk of several rows; 3, both prologue and epilogue rows
// kernels for every chunk of several rows; anything else (the default), the
// launch's own choice (prologue rows kernel by row count, per-row epilogue).
extern "C" void LiteRtNvidiaSetGatedDeltaBlockRowsKernelsForTest(int32_t mode);

// The rows a warp of the rows kernels takes one after another (a segment),
// for tests and timing: anything under 1 is the default. The bits do not
// depend on it.
extern "C" void LiteRtNvidiaSetGatedDeltaBlockRowsSegmentForTest(
    int32_t tokens);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_BLOCK_H_
