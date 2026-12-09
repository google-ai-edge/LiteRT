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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_GEMM_GROUP_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_GEMM_GROUP_PLUGIN_H_

#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"
#include "NvInferRuntime.h"

namespace litert::nvidia {

// TensorRT IPluginV3 ("LiteRtNvidiaRotatedLinearGemmGroup", version "1")
// wrapping LiteRtNvidiaLaunchRotatedLinearPrefillGroup: the prefill twin of
// LiteRtNvidiaRotatedLinearGroup.
//
// Takes the same RotatedLinearGroupSpec (with `tiles` on keys ignored and
// BF16 outputs only) and input roles, except the last input holds both scales
// and precomputed per-channel weight code sums:
//   0                     : x BF16 [..., columns] (rows positive multiple of
//                           128; columns positive multiple of 128, <= 8192)
//   1 .. num_inputs - 2   : FP32 rotation matrices [d, d] / [m, m] and
//                           member weights (INT8 constants or INT64 holders;
//                           resolved weight pointers must be 16-byte aligned
//                           and misaligned pointers are rejected at enqueue)
//   num_inputs - 1        : FP32 [scales (C floats) | weight_sums (C floats)]
//                           where C = max_m(scale_offset + channels), and
//                           member m reads scales at offset scale_offset and
//                           weight_sums at offset C + scale_offset.
// Outputs are output_widths.size() BF16 tensors [..., output_widths[o]].
// Returns nullptr if `spec` violates the plugin or kernel contract.
nvinfer1::IPluginV3* CreateRotatedLinearGemmGroupPlugin(
    const RotatedLinearGroupSpec& spec) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureRotatedLinearGemmGroupPluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_GEMM_GROUP_PLUGIN_H_
