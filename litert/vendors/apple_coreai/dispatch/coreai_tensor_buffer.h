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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_COREAI_TENSOR_BUFFER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_COREAI_TENSOR_BUFFER_H_

#include <cstddef>

#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

namespace litert::apple_coreai {

// Official LiteRT tensor buffer type for Apple CoreAI runtime-owned buffers.
inline constexpr LiteRtTensorBufferType kCoreAiOwnedTensorBuffer =
    kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer;

// Maps a `LiteRtElementType` to the string token expected by the CoreAI Swift
// bridge (`"float32"`, `"float16"`, `"int32"`, etc.), or `"unknown"` when the
// element type is not supported at the runtime boundary.
const char* MapElementType(LiteRtElementType type);

// Returns whether tensors of `type` can be bound to a CoreAI function port,
// i.e. whether `MapElementType` knows the type.
bool IsBindableElementType(LiteRtElementType type);

// Maps an `LcaiElementType` from the LCAI container manifest
// (`tflite.TensorType` numbering) to the corresponding `LiteRtElementType`.
Expected<LiteRtElementType> MapLcaiElementType(schema::LcaiElementType type);

// Validates that `tensor_type` matches the element type and static shape
// recorded in `port_spec`.
Expected<void> ValidateTensorTypeAgainstPortSpec(
    const LiteRtRankedTensorType& tensor_type, const LcaiPortSpec& port_spec);

// Computes the required byte size of a dense tensor of `type`, rejecting
// unsupported dtypes, negative/dynamic dimensions, non-dense strides, and size
// overflows.
Expected<size_t> DenseBufferSize(const LiteRtRankedTensorType& type);

// Custom tensor buffer handlers for `kCoreAiOwnedTensorBuffer`, published
// through `LiteRtDispatchQueryInterface` for
// `kLiteRtInterfaceCustomTensorBufferHandlers`.
extern const LiteRtCustomTensorBufferHandlersDef_V1
    coreai_tensor_buffer_handlers;

}  // namespace litert::apple_coreai

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_COREAI_TENSOR_BUFFER_H_
