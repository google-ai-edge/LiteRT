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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_TFLITE_CONTEXT_INFO_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_TFLITE_CONTEXT_INFO_H_

#include <stddef.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TfLiteContext TfLiteContext;

// Implementations of LiteRtRuntimeContext::get_tensor_constant_buffer_ids and
// LiteRtRuntimeContext::get_subgraph_index_and_name. `context` must be the
// context of a tflite::Subgraph of this runtime, as the one a delegate kernel
// receives.
//
// They cast `context->impl_` to this runtime's tflite::Subgraph, so they are
// reached only through LrtGetRuntimeContext() and carry the Lrt prefix, which
// the Bazel LiteRt* export lists of the runtime library do not match (the
// CMake Linux export script does export Lrt*).
LiteRtStatus LrtGetTensorConstantBufferIds(const TfLiteContext* context,
                                           int tensor_index, size_t* buffer_id,
                                           size_t* external_buffer_id);

LiteRtStatus LrtGetSubgraphIndexAndName(const TfLiteContext* context,
                                        int* subgraph_index, const char** name);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_TFLITE_CONTEXT_INFO_H_
