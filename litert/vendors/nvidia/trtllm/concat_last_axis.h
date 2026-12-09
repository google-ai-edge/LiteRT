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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_CONCAT_LAST_AXIS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_CONCAT_LAST_AXIS_H_

#include <cstdint>

#include "cuda_runtime_api.h"

enum LiteRtNvidiaConcatLastAxisConstants : int32_t {
  kLiteRtNvidiaConcatLastAxisMinInputs = 2,
  kLiteRtNvidiaConcatLastAxisMaxInputs = 4,
};

// Last-axis concatenation of `num_inputs` row-major tensors
// [outer_rows, widths[k]] into output [outer_rows, sum(widths)]:
//   num_inputs     in [2, 4]
//   outer_rows     >= 1
//   element_bytes  2 (BF16 / FP16) or 4 (FP32)
//   widths[0..k-1] >= 1, with sum(widths) <= INT32_MAX.
struct LiteRtNvidiaConcatLastAxisShape {
  int32_t num_inputs;
  int32_t outer_rows;
  int32_t element_bytes;
  int32_t widths[kLiteRtNvidiaConcatLastAxisMaxInputs];
};

// Whether LiteRtNvidiaLaunchConcatLastAxis supports `shape`.
extern "C" bool LiteRtNvidiaConcatLastAxisSupports(
    const LiteRtNvidiaConcatLastAxisShape* shape);

// Concatenates `inputs[0..shape->num_inputs - 1]` along the last axis into
// `output` without temporary workspace or host synchronization.
extern "C" cudaError_t LiteRtNvidiaLaunchConcatLastAxis(
    const LiteRtNvidiaConcatLastAxisShape* shape, const void* const* inputs,
    void* output, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_CONCAT_LAST_AXIS_H_
