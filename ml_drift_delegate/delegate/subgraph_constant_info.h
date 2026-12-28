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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DELEGATE_SUBGRAPH_CONSTANT_INFO_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DELEGATE_SUBGRAPH_CONSTANT_INFO_H_

#include <cstddef>
#include <string>
#include <unordered_map>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "tflite/core/c/common.h"

namespace litert::ml_drift {

// What the interpreter recorded about the subgraph behind a TfLiteContext:
// the flatbuffer buffer of each constant tensor, the external buffer of each
// tensor whose data lives outside the flatbuffer, and the subgraph's index
// and name. The maps hold the same entries as
// tflite::Subgraph::GetTensorBufferIdentifiers() and
// GetExternalTensorBufferIdentifiers().
struct SubgraphConstantInfo {
  std::unordered_map<size_t, size_t> buffer_ids;
  std::unordered_map<size_t, size_t> external_buffer_ids;
  int subgraph_index = 0;
  std::string subgraph_name;
};

enum class SubgraphConstantInfoSource {
  // Through LiteRtRuntimeContext::get_tensor_constant_buffer_ids and
  // get_subgraph_index_and_name, which read tflite::Subgraph inside the
  // runtime library.
  kRuntimeContext,
  // By reading tflite::Subgraph here. Only safe when the delegate and the
  // interpreter agree on the C++ standard library layout.
  kSubgraph,
  // Not available.
  kNone,
};

// Picks how the delegate can learn about the subgraph behind a context.
//
// Without a runtime context (a plain TFLite delegate) it reads
// tflite::Subgraph directly, as before. A runtime context of version 1.4 or
// later has the accessors. A runtime context without them (an older one, or
// one of another major version) gives kNone when this code is built with LLVM
// libc++ for a target other than Apple or Android: the prebuilt desktop
// accelerators carry their own libc++ while the runtime next to them may use
// another C++ standard library, and the subgraph's std::unordered_map and
// std::string members cannot be read across that boundary. Every other build
// keeps the direct read.
SubgraphConstantInfoSource GetSubgraphConstantInfoSource(
    const LiteRtRuntimeContext* runtime_context);

// Reads the subgraph behind `context`. Fails with
//   - kNotFound if `context` or its subgraph is null: there is nothing to
//     read;
//   - kFailedPrecondition if the source is kNone;
//   - kInternal if the runtime rejects a call.
absl::StatusOr<SubgraphConstantInfo> ReadSubgraphConstantInfo(
    const LiteRtRuntimeContext* runtime_context, const TfLiteContext* context);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_DELEGATE_SUBGRAPH_CONSTANT_INFO_H_
