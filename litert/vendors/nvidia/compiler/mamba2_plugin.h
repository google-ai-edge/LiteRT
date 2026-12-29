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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"

namespace litert::nvidia {

// The Mamba-2 mixer between the two projections. The leading dimensions of
// projected [..., W] flatten to T rows. Next come the two FP32 states
// [1,K-1,C], [1,H,P,N], FP32 convolution weights [K,C], packed FP32 parameters
// [conv_bias | dt_bias | A | D | norm_weight], and optionally valid FP32 [T].
// Outputs are [..., H*P] and the two updated states, each of which can alias
// its own input. Activation and output types are independently 0 (FP32) or
// 1 (BF16). Returns a caller-owned plugin, or nullptr for unsupported inputs.
nvinfer1::IPluginV3* CreateMamba2Plugin(const LiteRtNvidiaMamba2BlockShape& s,
                                        int32_t activation_type,
                                        int32_t output_type) noexcept;

// Retain the plugin creator in libraries that only deserialize engines.
void EnsureMamba2PluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_PLUGIN_H_
