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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ARGMAX_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ARGMAX_PLUGIN_H_

#include "NvInferRuntime.h"

namespace litert::nvidia {

// TensorRT IPluginV3 wrapping LiteRtNvidiaLaunchF32ArgMaxRows:
//   input   2D kFLOAT kLINEAR tensor [rows, count] (rows >= 1, count >= 1);
//   output  1D kINT32 kLINEAR tensor [rows], lowest index on ties.
nvinfer1::IPluginV3* CreateArgMaxPlugin() noexcept;

// Referenced by dispatch_api so the creator's registration object is retained
// when linking the dispatch shared library.
void EnsureArgMaxPluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ARGMAX_PLUGIN_H_
