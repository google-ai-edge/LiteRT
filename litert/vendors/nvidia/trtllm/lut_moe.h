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
  // Positive: apply limit * tanh(y / limit) before squared ReLU only.
  float activation_limit = 0.0f;
};

// Resolve every projection and routing kernel for the current CUDA context.
// Call before the first cross-stream wait, not during graph capture.
extern "C" cudaError_t LiteRtNvidiaLutMoePreload();

extern "C" bool LiteRtNvidiaLutMoeSupports(const LiteRtNvidiaLutMoeShape* shape,
                                          int32_t code_bits, int32_t block);

// A slot holds one expert's four pieces, with byte offsets relative to the
// slot. Region 0 is dedicated memory, region 1 is borrowed. Slot numbers
// concatenate the two regions. Both base[2] and slots[2] are device arrays:
// they can change between graph replays. Zero slots disables a region.
struct LiteRtNvidiaLutMoeSlotArena {
  const uint8_t* const* base;
  const int32_t* slots;
  uint64_t slot_stride;  // bytes; stride and offsets are multiples of 16
  uint64_t up_codes;
  uint64_t up_scales;
  uint64_t down_codes;
  uint64_t down_scales;
  const float* up_tensor_scale;    // [experts] by expert id; null means 1
  const float* down_tensor_scale;  // [experts] by expert id; null means 1
  int32_t code_bits;
  int32_t block;
};

// The scratch bytes of a launch of the shape (the hidden rows, the partial
// outputs and the routing lists). All passes and their combine share the
// same workspace, in stream order; no initialization is needed.
extern "C" size_t LiteRtNvidiaLutMoeWorkspaceBytes(
    const LiteRtNvidiaLutMoeShape* shape);

// Compute only the pairs whose expert e has slot_of[e] >= 0, leaving the
// other partial rows untouched. slot_of is a device array [experts]; null
// maps each expert e to slot e. As in the contiguous launch below, the
// shape, arena descriptor and tables are host values, the tensors device
// memory. Each expert may be selected in at most one pass per combine.
extern "C" cudaError_t LiteRtNvidiaLaunchLutMoePass(
    const LiteRtNvidiaLutMoeShape* shape,
    const LiteRtNvidiaLutMoeSlotArena* arena,
    const LiteRtNvidiaLutTables* tables, const void* activation,
    int32_t activation_type, const int32_t* top_indices,
    const float* top_weights, const int32_t* slot_of, void* workspace,
    cudaStream_t stream);

// Sum in top_k order across all passes. slot_tables is the contiguous
// device array [num_tables, experts] of the passes' slot_of arrays, or null
// if every expert was computed. These tables must be preserved, but the
// slots themselves can be reused between passes. Missing and out-of-range
// experts contribute zero without reading the corresponding partial rows.
extern "C" cudaError_t LiteRtNvidiaLaunchLutMoeCombine(
    const LiteRtNvidiaLutMoeShape* shape, const int32_t* top_indices,
    const int32_t* slot_tables, int32_t num_tables, const void* workspace,
    void* output, int32_t output_type, cudaStream_t stream);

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
