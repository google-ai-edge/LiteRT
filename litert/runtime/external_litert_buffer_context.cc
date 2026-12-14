// Copyright 2024 Google LLC.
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

#include "litert/runtime/external_litert_buffer_context.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/tensor_buffer.h"
#include "litert/runtime/tensor_buffer_requirements.h"
#include "litert/runtime/tensor_identifier.h"
#include "litert/runtime/tfl_utils.h"
#include "tflite/c/c_api_opaque.h"
#include "tflite/c/common.h"

using litert::internal::TfLiteTensorIdentifier;

void LiteRtExternalLiteRtBufferContextT::RegisterDispatchCustomBufferEndpoint(
    const TfLiteOpaqueTensor* tensor, void* invocation_context, int io_index,
    LiteRtCustomTensorBufferIoType io_type) {
  if (invocation_context == nullptr || io_index < 0) return;
  const LiteRtCustomTensorBufferEndpoint endpoint = {
      .invocation_context = invocation_context,
      .io_index = io_index,
      .io_type = io_type,
  };
  std::lock_guard<std::mutex> lock(dispatch_buffer_endpoints_mutex_);
  auto& endpoints =
      dispatch_buffer_endpoints_[get_tensor_identifier_fn_(tensor)];
  const auto duplicate = std::find_if(
      endpoints.begin(), endpoints.end(), [&](const auto& existing) {
        return existing.invocation_context == endpoint.invocation_context &&
               existing.io_index == endpoint.io_index &&
               existing.io_type == endpoint.io_type;
      });
  if (duplicate == endpoints.end()) endpoints.push_back(endpoint);
}

void LiteRtExternalLiteRtBufferContextT::
    UnregisterDispatchCustomBufferEndpoints(void* invocation_context) {
  if (invocation_context == nullptr) return;
  std::lock_guard<std::mutex> lock(dispatch_buffer_endpoints_mutex_);
  for (auto it = dispatch_buffer_endpoints_.begin();
       it != dispatch_buffer_endpoints_.end();) {
    auto& endpoints = it->second;
    endpoints.erase(
        std::remove_if(endpoints.begin(), endpoints.end(),
                       [&](const auto& endpoint) {
                         return endpoint.invocation_context ==
                                invocation_context;
                       }),
        endpoints.end());
    if (endpoints.empty()) {
      it = dispatch_buffer_endpoints_.erase(it);
    } else {
      ++it;
    }
  }
}

LiteRtStatus LiteRtExternalLiteRtBufferContextT::RegisterBufferRequirements(
    const TfLiteOpaqueTensor* tensor,
    LiteRtTensorBufferRequirementsPtr buffer_requirements) {
  TfLiteTensorIdentifier tensor_id = get_tensor_identifier_fn_(tensor);
  auto [iter, inserted] = buffer_requirements_.try_emplace(
      tensor_id, std::move(buffer_requirements));
  if (!inserted) {
    LiteRtTensorBufferRequirementsT* joined_requirements;
    LITERT_RETURN_IF_ERROR(LiteRtJoinTensorBufferRequirements(
        iter->second.get(), buffer_requirements.get(), &joined_requirements));
    LiteRtTensorBufferRequirementsPtr joined_requirements_ptr(
        joined_requirements);
    iter->second = std::move(joined_requirements_ptr);
  }
  return kLiteRtStatusOk;
}

litert::Expected<LiteRtTensorBufferRequirementsConst>
LiteRtExternalLiteRtBufferContextT::GetBufferRequirements(
    const TfLiteOpaqueTensor* tensor) {
  TfLiteTensorIdentifier tensor_id = get_tensor_identifier_fn_(tensor);
  auto it = buffer_requirements_.find(tensor_id);
  if (it == buffer_requirements_.end()) {
    return litert::Unexpected(
        kLiteRtStatusErrorNotFound,
        absl::StrCat("Buffer requirements not found for tensor ",
                     reinterpret_cast<uintptr_t>(tensor)));
  }
  return it->second.get();
}

LiteRtStatus LiteRtExternalLiteRtBufferContextT::RegisterTensorBuffer(
    const TfLiteOpaqueTensor* tensor, LiteRtTensorBufferPtr tensor_buffer) {
  TfLiteTensorIdentifier tensor_id = get_tensor_identifier_fn_(tensor);
  tensor_buffers_[tensor_id] = std::move(tensor_buffer);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtExternalLiteRtBufferContextT::UnregisterTensorBuffer(
    const TfLiteOpaqueTensor* tensor) {
  TfLiteTensorIdentifier tensor_id = get_tensor_identifier_fn_(tensor);
  if (tensor_buffers_.erase(tensor_id) == 0) {
    return kLiteRtStatusErrorNotFound;
  }
  return kLiteRtStatusOk;
}

litert::Expected<LiteRtTensorBufferPtr>
LiteRtExternalLiteRtBufferContextT::GetTensorBuffer(
    const TfLiteOpaqueTensor* tensor) {
  TfLiteTensorIdentifier tensor_id = get_tensor_identifier_fn_(tensor);
  auto it = tensor_buffers_.find(tensor_id);
  if (it == tensor_buffers_.end()) {
    return litert::Unexpected(kLiteRtStatusErrorNotFound,
                              "Tensor buffer not found");
  }
  it->second->Duplicate();
  return LiteRtTensorBufferPtr(it->second.get());
}

litert::Expected<LiteRtTensorBufferPtr>
LiteRtExternalLiteRtBufferContextT::CreateBufferForTensor(
    const TfLiteOpaqueTensor* tensor) {
  LITERT_ASSIGN_OR_RETURN(
      LiteRtTensorBufferRequirementsConst tensor_buffer_requirements,
      GetBufferRequirements(tensor));

  LITERT_ASSIGN_OR_RETURN(auto tensor_type,
                          litert::internal::ConvertTensorType(tensor));

  const auto& supported_tensor_buffer_types =
      tensor_buffer_requirements->SupportedBufferTypes();
  if (supported_tensor_buffer_types.empty()) {
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        "Insufficient number of supported tensor buffer types");
  }

  size_t tensor_buffer_size = tensor_buffer_requirements->BufferSize();
  auto litert_tensor_type = static_cast<LiteRtRankedTensorType>(tensor_type);
  const TfLiteTensorIdentifier tensor_id = get_tensor_identifier_fn_(tensor);
  std::vector<LiteRtCustomTensorBufferEndpoint> endpoints;
  {
    std::lock_guard<std::mutex> lock(dispatch_buffer_endpoints_mutex_);
    if (const auto it = dispatch_buffer_endpoints_.find(tensor_id);
        it != dispatch_buffer_endpoints_.end()) {
      endpoints = it->second;
    }
  }

  litert::Error last_error(kLiteRtStatusErrorUnsupported,
                           "No compatible tensor buffer type");
  for (LiteRtTensorBufferType buffer_type : supported_tensor_buffer_types) {
    if (IsUserCustomBuffer(buffer_type) && !endpoints.empty()) {
      auto contextual = LiteRtTensorBufferT::CreateManagedCustomTensorBufferV2(
          env_, endpoints, litert_tensor_type, buffer_type,
          tensor_buffer_size);
      if (contextual) return LiteRtTensorBufferPtr(contextual->release());
      last_error = contextual.Error();
      if (last_error.Status() != kLiteRtStatusErrorUnsupported &&
          last_error.Status() != kLiteRtStatusErrorNotFound) {
        return litert::Unexpected(last_error);
      }
      continue;
    }

    auto managed = LiteRtTensorBufferT::CreateManaged(
        env_, buffer_type, litert_tensor_type, tensor_buffer_size);
    if (managed) return LiteRtTensorBufferPtr(managed->release());
    last_error = managed.Error();
    if (last_error.Status() != kLiteRtStatusErrorUnsupported &&
        last_error.Status() != kLiteRtStatusErrorNotFound) {
      return litert::Unexpected(last_error);
    }
  }
  return litert::Unexpected(last_error);
}
