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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"  // from @local_tensorrt_rtx
#include "litert/vendors/nvidia/trtllm/lut_linear.h"

namespace litert::nvidia {

// The routed experts of a mixture-of-experts layer over LUT-coded weights,
// experts without a gate (trtllm/lut_moe.h), as a TensorRT plugin:
//   inputs  x [rows, model_dim] FP32 or BF16 (activation_type),
//           top_indices INT32 [rows, top_k], top_weights FP32 [rows, top_k],
//           the arena: INT8 bytes, or with `holder_granule` an INT64 holder
//           of a weight store segment holding it at `weight_offset`,
//           tensor_scales FP32 [2, experts]: every expert's up projection
//           scale, then its down projection scale
//   output  [rows, model_dim] FP32 or BF16 (output_type)
// The arena holds expert e's pieces at e * expert_stride plus their offsets
// (the up codes, up scale codes, down codes and down scale codes).
struct LutMoeLayout {
  int64_t expert_stride = 0;
  int64_t up_codes = 0;
  int64_t up_scales = 0;
  int64_t down_codes = 0;
  int64_t down_scales = 0;
};

nvinfer1::IPluginV3* CreateLutMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t code_bits, int32_t block, int32_t activation_fn,
    int32_t activation_type, int32_t output_type, const LutMoeLayout& layout,
    const LiteRtNvidiaLutTables& tables, int64_t weight_offset = 0,
    int64_t holder_granule = 0) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureLutMoePluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_H_
