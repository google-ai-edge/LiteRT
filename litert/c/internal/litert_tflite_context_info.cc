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

#include "litert/c/internal/litert_tflite_context_info.h"

#include <cstddef>
#include <unordered_map>

#include "litert/c/litert_common.h"
#include "tflite/c/common.h"
#include "tflite/core/subgraph.h"

namespace {

const tflite::Subgraph* SubgraphOf(const TfLiteContext* context) {
  return context == nullptr
             ? nullptr
             : static_cast<const tflite::Subgraph*>(context->impl_);
}

size_t Lookup(const std::unordered_map<size_t, size_t>& ids,
              size_t tensor_index) {
  const auto it = ids.find(tensor_index);
  return it == ids.end() ? kTfLiteNoBufferIdentifier : it->second;
}

}  // namespace

extern "C" {

LiteRtStatus LrtGetTensorConstantBufferIds(const TfLiteContext* context,
                                           int tensor_index, size_t* buffer_id,
                                           size_t* external_buffer_id) {
  const tflite::Subgraph* subgraph = SubgraphOf(context);
  if (subgraph == nullptr || buffer_id == nullptr ||
      external_buffer_id == nullptr || tensor_index < 0 ||
      static_cast<size_t>(tensor_index) >= context->tensors_size) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t index = static_cast<size_t>(tensor_index);
  *buffer_id = Lookup(subgraph->GetTensorBufferIdentifiers(), index);
  *external_buffer_id =
      Lookup(subgraph->GetExternalTensorBufferIdentifiers(), index);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetSubgraphIndexAndName(const TfLiteContext* context,
                                        int* subgraph_index,
                                        const char** name) {
  const tflite::Subgraph* subgraph = SubgraphOf(context);
  if (subgraph == nullptr || subgraph_index == nullptr || name == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *subgraph_index = subgraph->GetSubgraphIndex();
  *name = subgraph->GetName().c_str();
  return kLiteRtStatusOk;
}

}  // extern "C"
