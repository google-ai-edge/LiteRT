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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

// Qwen 3.5's linear-attention layers (Gated DeltaNet), FP32 in and out.
//
// gated_delta_update (litert/experimental/custom_ops/gated_delta_net):
//   q, k [1, key_heads, tokens, key_dim], v [1, heads, tokens, value_dim],
//   beta, g [1, heads, tokens], state [1, heads, key_dim, value_dim] and an
//   optional int32 valid length -> out [1, heads, tokens, value_dim] and
//   state'. Value head h reads key head h / (heads / key_heads); for every
//   row t below the valid length (all rows without one):
//     S = exp(g_t) S;  S += k_t ((v_t - S^T k_t) beta_t)^T;  out_t = S^T q_t
//   with the right-padding sentinels of the reference: g_t > 0 leaves S
//   undecayed and beta_t <= 0 adds nothing. Rows at or after the valid
//   length output zero and leave the state alone.
// state and state' may be one buffer: a block owns a set of value columns,
// reads them before writing them, and no other block touches them.
struct LiteRtNvidiaGatedDeltaParams {
  int32_t heads;  // value heads, a multiple of key_heads
  int32_t key_heads;
  int32_t tokens;
  int32_t key_dim;    // 64, 128 or 256
  int32_t value_dim;  // a multiple of 32
};

extern "C" bool LiteRtNvidiaGatedDeltaSupports(
    const LiteRtNvidiaGatedDeltaParams* params);

extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaUpdate(
    const LiteRtNvidiaGatedDeltaParams* params, const float* q, const float* k,
    const float* v, const float* beta, const float* g, const float* state,
    const int32_t* valid_len, float* out, float* new_state,
    cudaStream_t stream);

// The update with a workspace of LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes
// bytes (0 for parameters whose update takes none, and for unsupported
// ones). A prefill chunk's update of key_dim 128 goes over its rows 16 at a
// time; with a workspace, a first launch computes the part of every 16 rows'
// work that depends on their keys, queries and gates alone (into the
// workspace) and the update then reads it, instead of computing it between
// two updates of the state in every block of a head's value columns. The
// outputs' bits are the same. One more launch where that applies, none
// otherwise; with a null workspace (or one not aligned to 8 bytes) the
// launch is LiteRtNvidiaLaunchGatedDeltaUpdate's. The workspace holds
// nothing between launches.
extern "C" size_t LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(
    const LiteRtNvidiaGatedDeltaParams* params);

inline constexpr int32_t kLiteRtNvidiaMaxRowStateOutputs = 8;

// Optional per-row state snapshot outputs written in the same launch as the
// primary in-place state update. Passed by value to CUDA kernels so no device
// pointer table allocation or H2D transfer is needed (CUDA-graph safe).
//   - For gated delta recurrent updates: steps[i] in [0, tokens - 1] writes
//     the recurrent state after applying rows 0..steps[i] under the active
//     mask (if steps[i] >= active, equals the state after all active rows).
//   - For short-conv updates: steps[i] in [0, tokens] writes the (taps - 1)-row
//     window starting at row steps[i] in concat(state, x).
struct LiteRtNvidiaRowStateOutputs {
  int32_t count;
  float* ptrs[kLiteRtNvidiaMaxRowStateOutputs];
  int32_t steps[kLiteRtNvidiaMaxRowStateOutputs];
};

extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
    const LiteRtNvidiaGatedDeltaParams* params, const float* q, const float* k,
    const float* v, const float* beta, const float* g, const float* state,
    const int32_t* valid_len, float* out, float* new_state, void* workspace,
    cudaStream_t stream);

// Same as LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace, additionally writing
// per-row recurrent state snapshots specified by `row_states` (if non-null and
// count > 0) before overwriting `new_state` in place. When `row_states` is null
// or count == 0, dispatches identically to the single-state launch.
extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaUpdateWithRowStates(
    const LiteRtNvidiaGatedDeltaParams* params, const float* q, const float* k,
    const float* v, const float* beta, const float* g, const float* state,
    const int32_t* valid_len, float* out, float* new_state,
    const LiteRtNvidiaRowStateOutputs* row_states, void* workspace,
    cudaStream_t stream);

// For tests: 1, a launch with a workspace does not use it; anything else
// (the default), it does.
extern "C" void LiteRtNvidiaSetGatedDeltaWyPrepForTest(int32_t mode);

// odml.short_conv_step: the causal depthwise convolution in front of a
// Gated DeltaNet layer. x [1, tokens, channels], state [1, channels,
// taps - 1], weight [channels, 1, taps] and an optional int32 valid length
// -> y [1, tokens, channels], state'. Over the window xx = state ++ x along
// time, y_t = act(sum_j weight[c, j] xx[t + j]) with act SiLU (or identity),
// and state' = xx[valid .. valid + taps - 2] (valid = tokens without the
// input): the last taps - 1 valid inputs. state and state' may be one buffer
// (the outputs are written by a first launch, the state by a second).
// With channels_last the state is [1, taps - 1, channels] and the weight
// [1, taps, channels]: a row of channels per tap, as the composite's exporter
// lays both out now.
struct LiteRtNvidiaShortConvParams {
  int32_t channels;
  int32_t tokens;
  int32_t taps;  // 2 to 16
  int32_t silu;
  int32_t channels_last;        // the layout of state and weight
  float residual_scale = 0.0f;  // > 0: y = (conv + x) * residual_scale
  int32_t num_heads = 0;  // > 0: dynamic lag-indexed taps [1, tokens, H * taps]
};

extern "C" bool LiteRtNvidiaShortConvSupports(
    const LiteRtNvidiaShortConvParams* params);

extern "C" cudaError_t LiteRtNvidiaLaunchShortConv(
    const LiteRtNvidiaShortConvParams* params, const float* x,
    const float* state, const float* weight, const int32_t* valid_len, float* y,
    float* new_state, cudaStream_t stream);

// Same as LiteRtNvidiaLaunchShortConv, with optional per-token dynamic tap
// deltas `dyn_weight` [1, tokens, num_heads * taps] indexed by lag (0 = current
// token, taps - 1 = oldest). `dyn_weight` must be non-null iff num_heads > 0.
extern "C" cudaError_t LiteRtNvidiaLaunchShortConvWithDynamic(
    const LiteRtNvidiaShortConvParams* params, const float* x,
    const float* state, const float* weight, const float* dyn_weight,
    const int32_t* valid_len, float* y, float* new_state, cudaStream_t stream);

// Same as LiteRtNvidiaLaunchShortConvWithDynamic, additionally writing
// per-row window slices specified by `row_states` (if non-null and count > 0)
// before overwriting `new_state` in place.
extern "C" cudaError_t LiteRtNvidiaLaunchShortConvWithRowStates(
    const LiteRtNvidiaShortConvParams* params, const float* x,
    const float* state, const float* weight, const float* dyn_weight,
    const int32_t* valid_len, float* y, float* new_state,
    const LiteRtNvidiaRowStateOutputs* row_states, cudaStream_t stream);

#if defined(__CUDACC__)
namespace litert_nvidia_gated_delta_detail {

// Where entry `j` of channel `c` sits in a short-conv state (`per_channel` =
// taps - 1) or weight (`per_channel` = taps).
__device__ __forceinline__ size_t ShortConvIndex(int32_t channels_last,
                                                 int32_t channels,
                                                 int32_t per_channel, int32_t c,
                                                 int32_t j) {
  return channels_last != 0 ? static_cast<size_t>(j) * channels + c
                            : static_cast<size_t>(c) * per_channel + j;
}

// Evaluates the short convolution at channel `c` for one time step by summing
// `weight[c, j] * sample_at(j)` in tap order and optionally applying SiLU.
// Shared between ShortConvOutputKernel and the fused DeltaNet block prologue
// so both compile the same contraction.
template <typename SampleFn>
__device__ __forceinline__ float EvalShortConv(const float* __restrict__ weight,
                                               int32_t channels_last,
                                               int32_t channels, int32_t taps,
                                               int32_t silu, int32_t c,
                                               SampleFn sample_at) {
  float acc = 0.0f;
  for (int32_t j = 0; j < taps; ++j) {
    acc += weight[ShortConvIndex(channels_last, channels, taps, c, j)] *
           sample_at(j);
  }
  if (silu != 0) acc = acc / (1.0f + expf(-acc));
  return acc;
}

}  // namespace litert_nvidia_gated_delta_detail
#endif  // defined(__CUDACC__)

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_H_
