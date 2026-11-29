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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_MOE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_MOE_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"  // from @local_cuda
#include "litert/vendors/nvidia/trtllm/lut_linear.h"

// The routed experts of a mixture-of-experts layer whose experts have no gate
// and LUT-coded weights (lut_linear.h): NVIDIA Model Optimizer's NVFP4
// NemotronH experts, down(relu(up(x))^2). For every activation row r and each
// of its top_k routed experts e = top_indices[r][j],
//   hidden = act(x_r . up_e)              [hidden_dim]
//   out_r += top_weights[r][j] * (hidden . down_e)
// with act relu^2 (kLiteRtNvidiaLutActivationReluSquare) or relu.
//
// The experts' weights are in one arena, expert by expert: expert e's up
// codes at up_codes + e * expert_stride, its up scale codes at up_scales + e
// * expert_stride, and likewise its down codes and scales (the model file
// keeps an expert's four pieces together, so a store of them in that order
// has one stride for all four). An expert's tensor scales are up_scale[e]
// and down_scale[e] (device memory, FP32).
struct LiteRtNvidiaLutMoeWeights {
  const uint8_t* up_codes;
  const uint8_t* up_scales;
  const uint8_t* down_codes;
  const uint8_t* down_scales;
  uint64_t expert_stride;  // bytes from one expert's pieces to the next's
  const float* up_tensor_scale;    // [experts]
  const float* down_tensor_scale;  // [experts]
  int32_t code_bits;  // 4 (NVFP4) or 8
  int32_t block;      // 16 or 32 input dims per scale code
};

struct LiteRtNvidiaLutMoeShape {
  int32_t rows;
  int32_t top_k;
  int32_t experts;
  int32_t model_dim;   // a multiple of 64
  int32_t hidden_dim;  // a multiple of 64
  int32_t activation_fn;  // LiteRtNvidiaLutActivation
};

extern "C" bool LiteRtNvidiaLutMoeSupports(const LiteRtNvidiaLutMoeShape* shape,
                                          int32_t code_bits, int32_t block);

// The scratch bytes of a launch of the shape (the hidden rows, the partial
// outputs and the routing lists).
extern "C" size_t LiteRtNvidiaLutMoeWorkspaceBytes(
    const LiteRtNvidiaLutMoeShape* shape);

// activation [rows, model_dim] (FP32 or BF16), top_indices INT32 [rows,
// top_k], top_weights FP32 [rows, top_k], output [rows, model_dim] (FP32 or
// BF16). The rows routed to an expert are multiplied together, a weight tile
// read once per kLiteRtNvidiaLutGemvMaxRows of them; products and sums are
// FP32.
extern "C" cudaError_t LiteRtNvidiaLaunchLutMoe(
    const LiteRtNvidiaLutMoeShape* shape,
    const LiteRtNvidiaLutMoeWeights* weights,
    const LiteRtNvidiaLutTables* tables, const void* activation,
    int32_t activation_type, const int32_t* top_indices,
    const float* top_weights, void* output, int32_t output_type,
    void* workspace, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_MOE_H_
