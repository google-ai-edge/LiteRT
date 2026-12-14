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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_LIMITS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_LIMITS_H_

#include <cstdint>

// Maximum square rotation factor dimension (d, and m on two-stage chains)
// supported directly by the fused rotated-linear prologue kernels. Shared by
// the CUDA prologue kernels, host reference, TensorRT plugin, and pure-host
// Kronecker rotation matcher.
inline constexpr int32_t kLiteRtNvidiaRotatedLinearPrologueMaxFactor = 256;

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_LIMITS_H_
