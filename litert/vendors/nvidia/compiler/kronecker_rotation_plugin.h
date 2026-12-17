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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_KRONECKER_ROTATION_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_KRONECKER_ROTATION_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"

namespace litert::nvidia {

// TensorRT plugin ("LiteRtNvidiaKroneckerRotation") applying a 1- or 2-stage
// Kronecker rotation over the last dimension D = m * d of a BF16 activation:
//   inputs:  x BF16 [..., D], q2 FP32 [d, d], optional q1 FP32 [m, m]
//   output:  BF16 [..., D] (same shape as x)
// Executes cudaMemcpyAsync (x -> output) followed by the in-place BF16 kernel
// LiteRtNvidiaLaunchMoeHiddenRotation (trtllm/moe_hidden_rotation.h).
nvinfer1::IPluginV3* CreateKroneckerRotationPlugin(int32_t d,
                                                   bool two_stage) noexcept;

// Called from EnsureMoePluginRegistered() so the creator's registration object
// is retained in both compiler_plugin_so and dispatch_api_so.
void EnsureKroneckerRotationPluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_KRONECKER_ROTATION_PLUGIN_H_
