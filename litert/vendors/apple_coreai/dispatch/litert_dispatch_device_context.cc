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

#include "litert/vendors/apple_coreai/dispatch/litert_dispatch_device_context.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/options/litert_apple_coreai_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_tensor_buffer.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"
#include "litert/vendors/c/litert_dispatch.h"

using ::litert::Error;

LiteRtDispatchDeviceContextT::~LiteRtDispatchDeviceContextT() = default;

litert::Expected<LiteRtDispatchDeviceContextT::Ptr>
LiteRtDispatchDeviceContextT::Create(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options) {
  if (runtime_context == nullptr) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Runtime context cannot be null");
  }

  const char* toml_payload = "";
  if (options != nullptr) {
    litert::internal::OptionsWrapper internal_options(
        litert::internal::ContextWrapper(runtime_context), options);
    if (auto opaque_options = internal_options.GetOpaqueOptions();
        opaque_options) {
      if (auto payload = opaque_options->FindOpaqueOptions(
              LrtAppleCoreAiOptionsGetIdentifier());
          payload && *payload != nullptr) {
        toml_payload = static_cast<const char*>(*payload);
      }
    }
  }

  LrtAppleCoreAiOptions parsed_opts = nullptr;
  LITERT_RETURN_IF_ERROR(
      LrtCreateAppleCoreAiOptionsFromToml(toml_payload, &parsed_opts));
  absl::Cleanup destroy_opts = [parsed_opts] {
    LrtDestroyAppleCoreAiOptions(parsed_opts);
  };

  LiteRtAppleCoreAiComputeUnit compute_unit = kLiteRtAppleCoreAiComputeUnitAuto;
  LITERT_RETURN_IF_ERROR(
      LrtAppleCoreAiOptionsGetComputeUnit(parsed_opts, &compute_unit));

  const char* cache_dir = "";
  LITERT_RETURN_IF_ERROR(
      LrtAppleCoreAiOptionsGetModelCacheDirectory(parsed_opts, &cache_dir));

  bool use_runtime_owned_buffers = true;
  LITERT_RETURN_IF_ERROR(LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(
      parsed_opts, &use_runtime_owned_buffers));

  bool use_borrowed_io = true;
  LITERT_RETURN_IF_ERROR(
      LrtAppleCoreAiOptionsGetUseBorrowedIo(parsed_opts, &use_borrowed_io));

  bool keep_model_cache = false;
  LITERT_RETURN_IF_ERROR(
      LrtAppleCoreAiOptionsGetKeepModelCache(parsed_opts, &keep_model_cache));

  return std::unique_ptr<LiteRtDispatchDeviceContextT>(
      new LiteRtDispatchDeviceContextT(
          runtime_context, compute_unit,
          cache_dir != nullptr ? std::string(cache_dir) : std::string(),
          use_runtime_owned_buffers, use_borrowed_io, keep_model_cache));
}

litert::Expected<LiteRtTensorBufferHandle>
LiteRtDispatchDeviceContextT::RegisterTensorBuffer(
    LiteRtTensorBuffer tensor_buffer) {
  LiteRtTensorBufferType tensor_buffer_type;
  LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_type(
      tensor_buffer, &tensor_buffer_type));

  if (tensor_buffer_type != kLiteRtTensorBufferTypeHostMemory &&
      tensor_buffer_type != litert::apple_coreai::kCoreAiOwnedTensorBuffer) {
    return Error(
        kLiteRtStatusErrorUnsupported,
        absl::StrFormat(
            "Unsupported buffer type %d. Apple CoreAI dispatch supports host "
            "memory and Apple CoreAI tensor buffers (%d).",
            tensor_buffer_type,
            static_cast<int>(litert::apple_coreai::kCoreAiOwnedTensorBuffer)));
  }

  size_t tensor_buffer_size = 0;
  LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_size(
      tensor_buffer, &tensor_buffer_size));

  LiteRtRankedTensorType tensor_type = {};
  LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_tensor_type(
      tensor_buffer, &tensor_type));

  void* host_mem_ptr = nullptr;
  std::shared_ptr<void> owned_buffer;
  if (tensor_buffer_type == litert::apple_coreai::kCoreAiOwnedTensorBuffer) {
    LITERT_ASSIGN_OR_RETURN(size_t logical_size,
                            litert::apple_coreai::DenseBufferSize(tensor_type));
    size_t offset = 0;
    LITERT_RETURN_IF_ERROR(
        runtime_context_->get_tensor_buffer_offset(tensor_buffer, &offset));
    if (offset > tensor_buffer_size ||
        logical_size > tensor_buffer_size - offset) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Owned tensor exceeds buffer capacity");
    }
    HwMemoryHandle storage = nullptr;
    LITERT_RETURN_IF_ERROR(
        runtime_context_->get_tensor_buffer_custom_tensor_buffer_handle(
            tensor_buffer, &storage));
    if (storage == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null owned buffer handle");
    }
    const char* error = nullptr;
    CoreAiBufferHandle descriptor = CoreAiOwnedBufferView(
        storage, tensor_type.layout.dimensions,
        static_cast<int>(tensor_type.layout.rank),
        litert::apple_coreai::MapElementType(tensor_type.element_type), offset,
        tensor_buffer_size - offset, &error);
    if (descriptor == nullptr) {
      std::string message =
          error != nullptr ? error : "Invalid owned buffer view";
      std::free(const_cast<char*>(error));
      return Error(kLiteRtStatusErrorInvalidArgument, message);
    }
    owned_buffer = std::shared_ptr<void>(descriptor, CoreAiBufferDestroy);
    tensor_buffer_size -= offset;
  } else {
    LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_host_memory(
        tensor_buffer, &host_mem_ptr));
    if (host_mem_ptr == nullptr && tensor_buffer_size != 0) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Host memory pointer is null");
    }
    // The host memory address is the start of the allocation; the tensor
    // starts `offset` bytes into it.
    size_t offset = 0;
    LITERT_RETURN_IF_ERROR(
        runtime_context_->get_tensor_buffer_offset(tensor_buffer, &offset));
    if (offset > tensor_buffer_size) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Host tensor buffer offset exceeds buffer size");
    }
    if (offset != 0) {
      host_mem_ptr = static_cast<char*>(host_mem_ptr) + offset;
      tensor_buffer_size -= offset;
    }
  }

  absl::MutexLock lock(buffers_mutex_);
  const LiteRtTensorBufferHandle handle = next_handle_++;
  registered_buffers_.emplace(
      handle, BufferInfo{host_mem_ptr, tensor_buffer_size, tensor_type,
                         std::move(owned_buffer)});
  return handle;
}

litert::Expected<void> LiteRtDispatchDeviceContextT::UnregisterTensorBuffer(
    LiteRtTensorBufferHandle handle) {
  if (handle <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid tensor buffer handle");
  }
  absl::MutexLock lock(buffers_mutex_);
  auto it = registered_buffers_.find(handle);
  if (it == registered_buffers_.end()) {
    return Error(kLiteRtStatusErrorNotFound, "Buffer handle is not registered");
  }
  registered_buffers_.erase(it);
  return {};
}

litert::Expected<LiteRtDispatchDeviceContextT::BufferInfo>
LiteRtDispatchDeviceContextT::GetBufferInfo(LiteRtTensorBufferHandle handle) {
  if (handle <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid tensor buffer handle");
  }
  absl::MutexLock lock(buffers_mutex_);
  auto it = registered_buffers_.find(handle);
  if (it == registered_buffers_.end()) {
    return Error(kLiteRtStatusErrorNotFound, "Buffer handle is not registered");
  }
  return it->second;
}

litert::Expected<std::shared_ptr<LiteRtDispatchDeviceContextT::LoadedModel>>
LiteRtDispatchDeviceContextT::AcquireModel(absl::Span<const uint8_t> payload) {
  const ModelCacheKey key{payload.data(), payload.size()};
  std::shared_ptr<PendingLoad> pending;
  bool load_here = false;
  {
    absl::MutexLock lock(models_mutex_);
    absl::erase_if(model_cache_,
                   [](const auto& entry) { return entry.second.expired(); });
    if (auto it = model_cache_.find(key); it != model_cache_.end()) {
      if (std::shared_ptr<LoadedModel> model = it->second.lock()) {
        return model;
      }
    }
    auto [it, inserted] = pending_loads_.try_emplace(key);
    if (inserted) {
      it->second = std::make_shared<PendingLoad>();
      load_here = true;
    }
    pending = it->second;
  }

  if (!load_here) {
    pending->done.WaitForNotification();
    return pending->result;
  }

  pending->result = LoadModel(payload);
  {
    absl::MutexLock lock(models_mutex_);
    if (pending->result) {
      model_cache_[key] = *pending->result;
    }
    pending_loads_.erase(key);
  }
  pending->done.Notify();
  return pending->result;
}

litert::Expected<std::shared_ptr<LiteRtDispatchDeviceContextT::LoadedModel>>
LiteRtDispatchDeviceContextT::LoadModel(
    absl::Span<const uint8_t> payload) const {
  LITERT_ASSIGN_OR_RETURN(
      litert::apple_coreai::ExtractedAiModel extracted,
      litert::apple_coreai::ExtractedAiModel::Create(
          payload, model_cache_directory_, keep_model_cache_));

  const char* load_err = nullptr;
  // A private fallback extraction is temporary, so CoreAI must not keep it.
  CoreAiModelHandle model_handle = CoreAiModelLoad(
      extracted.aimodel_path().c_str(), static_cast<int>(compute_unit_),
      extracted.keep_directory() ? 1 : 0, &load_err);
  if (model_handle == nullptr) {
    std::string err_str = load_err != nullptr ? load_err : "Unknown error";
    std::free(const_cast<char*>(load_err));
    return Error(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrFormat(
            "Failed to load CoreAI model from extracted AIModel directory: %s",
            err_str));
  }

  return std::make_shared<LoadedModel>(std::move(extracted), model_handle);
}
