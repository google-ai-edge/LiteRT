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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_CONCAT_LAST_AXIS_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_CONCAT_LAST_AXIS_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"

namespace litert::nvidia {

// TensorRT IPluginV3 wrapping LiteRtNvidiaLaunchConcatLastAxis:
//   inputs  num_inputs in [2, 4] row-major kLINEAR tensors with matching rank
//           >= 1, identical leading dimensions [d0, ..., d_{r-2}], and
//           identical dtype (kBF16 or kFLOAT);
//   output  1 tensor [d0, ..., d_{r-2}, sum(widths)] of the same dtype.
// Returns nullptr if `num_inputs` is outside [2, 4].
nvinfer1::IPluginV3* CreateConcatLastAxisPlugin(int32_t num_inputs) noexcept;

// Referenced by EnsureSubbyteGemvPluginRegistered so the creator's
// registration object is retained when linking the dispatch shared library.
void EnsureConcatLastAxisPluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_CONCAT_LAST_AXIS_PLUGIN_H_
