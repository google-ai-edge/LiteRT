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

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GATED_DELTA_BLOCK_H_
