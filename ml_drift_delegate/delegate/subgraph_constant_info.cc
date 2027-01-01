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

#include "ml_drift_delegate/delegate/subgraph_constant_info.h"

#include <cstddef>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "tflite/core/c/common.h"
#include "tflite/core/subgraph.h"

namespace litert::ml_drift {
namespace {

absl::StatusOr<SubgraphConstantInfo> ReadThroughRuntimeContext(
    const LiteRtRuntimeContext& runtime_context, const TfLiteContext& context) {
  SubgraphConstantInfo info;
  const char* name = nullptr;
  if (const LiteRtStatus status = runtime_context.get_subgraph_index_and_name(
          &context, &info.subgraph_index, &name);
      status != kLiteRtStatusOk) {
    return absl::InternalError(absl::StrCat(
        "LiteRtRuntimeContext::get_subgraph_index_and_name failed: ",
        static_cast<int>(status)));
  }
  if (name != nullptr) {
    info.subgraph_name = name;
  }
  for (size_t i = 0; i < context.tensors_size; ++i) {
    size_t buffer_id = kTfLiteNoBufferIdentifier;
    size_t external_buffer_id = kTfLiteNoBufferIdentifier;
    if (const LiteRtStatus status =
            runtime_context.get_tensor_constant_buffer_ids(
                &context, static_cast<int>(i), &buffer_id, &external_buffer_id);
        status != kLiteRtStatusOk) {
      return absl::InternalError(absl::StrCat(
          "LiteRtRuntimeContext::get_tensor_constant_buffer_ids failed for "
          "tensor ",
          i, ": ", static_cast<int>(status)));
    }
    if (buffer_id != kTfLiteNoBufferIdentifier) {
      info.buffer_ids.emplace(i, buffer_id);
    }
    if (external_buffer_id != kTfLiteNoBufferIdentifier) {
      info.external_buffer_ids.emplace(i, external_buffer_id);
    }
  }
  return info;
}

SubgraphConstantInfo ReadSubgraph(const tflite::Subgraph& subgraph) {
  SubgraphConstantInfo info;
  info.buffer_ids = subgraph.GetTensorBufferIdentifiers();
  info.external_buffer_ids = subgraph.GetExternalTensorBufferIdentifiers();
  info.subgraph_index = subgraph.GetSubgraphIndex();
  info.subgraph_name = subgraph.GetName();
  return info;
}

}  // namespace

SubgraphConstantInfoSource GetSubgraphConstantInfoSource(
    const LiteRtRuntimeContext* runtime_context) {
  if (runtime_context == nullptr) {
    return SubgraphConstantInfoSource::kSubgraph;
  }
  if (LITERT_ABI_HAS_API(runtime_context, 1, get_tensor_constant_buffer_ids) &&
      LITERT_ABI_HAS_API(runtime_context, 1, get_subgraph_index_and_name)) {
    return SubgraphConstantInfoSource::kRuntimeContext;
  }
  // _LIBCPP_VERSION says which C++ standard library this file, and so the
  // delegate, is built with. Apple and Android runtimes use the platform's
  // libc++ as well.
#if defined(_LIBCPP_VERSION) && !defined(__APPLE__) && !defined(__ANDROID__)
  return SubgraphConstantInfoSource::kNone;
#else
  return SubgraphConstantInfoSource::kSubgraph;
#endif
}

absl::StatusOr<SubgraphConstantInfo> ReadSubgraphConstantInfo(
    const LiteRtRuntimeContext* runtime_context, const TfLiteContext* context) {
  if (context == nullptr || context->impl_ == nullptr) {
    return absl::NotFoundError("The context has no subgraph.");
  }
  switch (GetSubgraphConstantInfoSource(runtime_context)) {
    case SubgraphConstantInfoSource::kRuntimeContext:
      return ReadThroughRuntimeContext(*runtime_context, *context);
    case SubgraphConstantInfoSource::kSubgraph:
      return ReadSubgraph(
          *static_cast<const tflite::Subgraph*>(context->impl_));
    case SubgraphConstantInfoSource::kNone:
      break;
  }
  return absl::FailedPreconditionError(
      "The LiteRT runtime does not provide "
      "LiteRtRuntimeContext::get_tensor_constant_buffer_ids and "
      "get_subgraph_index_and_name.");
}

}  // namespace litert::ml_drift
