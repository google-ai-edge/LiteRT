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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_INT8_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_INT8_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"

// Mixture-of-experts feed-forward over per-row signed INT8 experts (plain form,
// any row count). Same mathematical contract as LiteRtNvidiaLaunchMoeInt4Block:
// for every activation row r and each of its top_k routed experts
// e = top_indices[r * top_k + j],
//   hidden[r * top_k + j][o] = act(x_r . gate_{e, o}) * (x_r . up_{e, o})
//   out[r][o] = sum_j top_weights[r * top_k + j] * per_expert_scale[e] *
//                     (hidden[r * top_k + j] . down_{e, o})
//
// Rows are stored in the model's interleaved order: row o of expert e is row
// o * experts + e, with one FP32 scale per row in the same order:
//   gate, up:         int8_t [hidden_dim * experts, model_dim]
//   gate_scale, up_scale: float [hidden_dim * experts]
//   down:             int8_t [model_dim * experts, hidden_dim]
//   down_scale:       float [model_dim * experts]
//
// Activations and outputs are BF16; intermediate hidden rows are FP32 at the
// start of `workspace` so callers may apply an in-place hidden rotation between
// the two launches.
struct LiteRtNvidiaMoeInt8Weights {
  const int8_t* gate;
  const int8_t* up;
  const int8_t* down;
  const float* gate_scale;
  const float* up_scale;
  const float* down_scale;
};

// Whether the INT8 MoE launches support `shape`: rows >= 1, top_k in [1, 32],
// experts in [1, 1024], model_dim and hidden_dim positive multiples of 4,
// gate in {1, 2, 3}.
extern "C" bool LiteRtNvidiaMoeInt8Supports(const LiteRtNvidiaMoeShape* shape);

// Workspace bytes needed by LiteRtNvidiaLaunchMoeInt8Hidden and
// LiteRtNvidiaLaunchMoeInt8Down (the FP32 hidden rows [rows * top_k,
// hidden_dim], 256-byte aligned). Returns 0 for unsupported shapes.
extern "C" size_t LiteRtNvidiaMoeInt8WorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape);

// Computes hidden [rows * top_k, hidden_dim] FP32 at the start of `workspace`
// from BF16 activation [rows, model_dim] and INT32 top_indices [rows, top_k].
// An expert index outside [0, experts) writes a zero row.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt8Hidden(
    const LiteRtNvidiaMoeShape* shape,
    const LiteRtNvidiaMoeInt8Weights* weights, const void* activation,
    const int32_t* top_indices, void* workspace, cudaStream_t stream);

// Computes the down projection and weighted combine in one launch from FP32
// hidden [rows * top_k, hidden_dim] at the start of `workspace`, writing BF16
// output [rows, model_dim] rounded to nearest even. An expert index outside
// [0, experts) is skipped.
extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt8Down(
    const LiteRtNvidiaMoeShape* shape,
    const LiteRtNvidiaMoeInt8Weights* weights, const void* workspace,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale, void* output, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_INT8_H_
