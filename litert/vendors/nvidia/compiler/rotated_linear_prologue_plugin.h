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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_PROLOGUE_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_PROLOGUE_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

namespace litert::nvidia {

// TensorRT IPluginV3 wrapping LiteRtNvidiaLaunchRotatedLinearPrologue:
//   inputs  x BF16 [..., I]; rot_d FP32 [d, d] when d > 0;
//           rot_m FP32 [m, m] when two_stage is true (m = I / d)
//   outputs activation BF16 [..., I];
//           optional row_scale FP32 [..., 1] when emit_row_scale is true;
//           optional row_sum FP32 [..., 1] when emit_row_sum is true.
// `quant` selects LiteRtNvidiaRotatedLinearQuant; `emit` selects
// LiteRtNvidiaRotatedLinearEmit (default 0: dequantized x_hat in BF16).
// Declaring only consumed outputs prevents dead plugin outputs from aliasing
// live activation buffers in TensorRT's memory planner.
// Returns nullptr if parameters violate the kernel contract.
nvinfer1::IPluginV3* CreateRotatedLinearProloguePlugin(
    int32_t d, bool two_stage, int32_t quant,
    int32_t emit = kLiteRtNvidiaRotatedLinearEmitDequantized,
    bool emit_row_scale = false, bool emit_row_sum = false) noexcept;

// Whether odml.rotated_linear lowering uses the prologue plugin instead of
// TensorRT layers (LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_PROLOGUE, read once
// per process; enabled unless set to "0").
bool RotatedLinearPrologueEnabled() noexcept;

// Referenced by EnsureSubbyteGemvPluginRegistered so the creator's
// registration object is retained when linking the dispatch shared library.
void EnsureRotatedLinearProloguePluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_PROLOGUE_PLUGIN_H_
