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

#ifndef LITERT_VENDORS_AMD_AMD_BUFFER_TYPE_H_
#define LITERT_VENDORS_AMD_AMD_BUFFER_TYPE_H_

// The LiteRT tensor buffer type of AMD device memory (hipMalloc).
// libLiteRtDispatch_AMD.so implements it through the custom tensor buffer
// handlers interface, and MIGraphX programs read and write such buffers without
// a copy.
//
// 100..199 (kLiteRtTensorBufferTypeUserCustomBuffer..End) are left to vendors;
// 100 is OpenVINO's and 101 NVIDIA's CUDA buffers, and registering other
// handlers under a used number fails. The value is part of the interface to
// applications: do not change it.

#include "litert/c/litert_tensor_buffer_types.h"

namespace amd {

inline constexpr LiteRtTensorBufferType kHipTensorBufferType =
    static_cast<LiteRtTensorBufferType>(
        kLiteRtTensorBufferTypeUserCustomBuffer + 2);

}  // namespace amd

#endif  // LITERT_VENDORS_AMD_AMD_BUFFER_TYPE_H_
