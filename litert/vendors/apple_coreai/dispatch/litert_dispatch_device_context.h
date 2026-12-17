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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/options/litert_apple_coreai_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"
#include "litert/vendors/c/litert_dispatch.h"

class LiteRtDispatchDeviceContextT {
 public:
  using Ptr = std::unique_ptr<LiteRtDispatchDeviceContextT>;

  struct BufferInfo {
    void* host_mem_ptr = nullptr;
    size_t size = 0;
    LiteRtRankedTensorType tensor_type = {};
    std::shared_ptr<void> owned_buffer;
  };

  // Owns an extracted `.aimodel` bundle on disk together with the loaded
  // `CoreAiModelHandle`. Destroys `model_handle` before `extracted_model`
  // removes the temporary directory tree.
  struct LoadedModel {
    litert::apple_coreai::ExtractedAiModel extracted_model;
    CoreAiModelHandle model_handle = nullptr;

    LoadedModel(litert::apple_coreai::ExtractedAiModel extracted,
                CoreAiModelHandle handle)
        : extracted_model(std::move(extracted)), model_handle(handle) {}

    LoadedModel(const LoadedModel&) = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    ~LoadedModel() {
      if (model_handle != nullptr) {
        CoreAiModelDestroy(model_handle);
        model_handle = nullptr;
      }
    }
  };

  ~LiteRtDispatchDeviceContextT();

  // Reads the Apple CoreAI options attached to `options`, if any; they apply
  // to every invocation context created on the device context.
  static litert::Expected<Ptr> Create(
      const LiteRtRuntimeContext* runtime_context, LiteRtOptions options);

  litert::Expected<LiteRtTensorBufferHandle> RegisterTensorBuffer(
      LiteRtTensorBuffer tensor_buffer) ABSL_LOCKS_EXCLUDED(buffers_mutex_);

  litert::Expected<void> UnregisterTensorBuffer(
      LiteRtTensorBufferHandle tensor_buffer_handle)
      ABSL_LOCKS_EXCLUDED(buffers_mutex_);

  litert::Expected<BufferInfo> GetBufferInfo(
      LiteRtTensorBufferHandle tensor_buffer_handle)
      ABSL_LOCKS_EXCLUDED(buffers_mutex_);

  // Extracts and loads the LCAI container in `payload`, or returns the
  // `LoadedModel` already loaded from the same bytecode slice while it is
  // still alive. Concurrent calls for the same slice share one load; calls for
  // other slices, buffer registration and inference do not wait for it.
  //
  // The cache holds models weakly, so a model is released, and its extracted
  // bundle removed, once the last invocation context using it is destroyed.
  // Entries are keyed by the address and size of the bytecode. This relies on
  // LiteRT keeping a model's bytecode mapped for as long as an invocation
  // context created from it is alive: while an entry is live, no other
  // bytecode can occupy the same address range.
  litert::Expected<std::shared_ptr<LoadedModel>> AcquireModel(
      absl::Span<const uint8_t> payload) ABSL_LOCKS_EXCLUDED(models_mutex_);

  const LiteRtRuntimeContext* runtime_context() const {
    return runtime_context_;
  }

  LiteRtAppleCoreAiComputeUnit compute_unit() const { return compute_unit_; }

  const std::string& model_cache_directory() const {
    return model_cache_directory_;
  }

  // Whether `kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer` is advertised
  // ahead of host memory in buffer requirements.
  bool use_runtime_owned_buffers() const { return use_runtime_owned_buffers_; }

  // Whether inference binds input and output buffers without copying them.
  bool use_borrowed_io() const { return use_borrowed_io_; }

  // Whether the extracted bundle directory (`main.aimodel` or `main.aimodelc`)
  // and its specialized `AIModelCache.default` entry are retained on model
  // destruction.
  bool keep_model_cache() const { return keep_model_cache_; }

 private:
  using ModelCacheKey = std::pair<const uint8_t*, size_t>;

  // A load in progress. `result` is written once, before `done` is notified.
  struct PendingLoad {
    absl::Notification done;
    litert::Expected<std::shared_ptr<LoadedModel>> result =
        litert::Error(kLiteRtStatusErrorRuntimeFailure, "Load not finished");
  };

  LiteRtDispatchDeviceContextT(const LiteRtRuntimeContext* runtime_context,
                               LiteRtAppleCoreAiComputeUnit compute_unit,
                               std::string model_cache_directory,
                               bool use_runtime_owned_buffers,
                               bool use_borrowed_io, bool keep_model_cache)
      : runtime_context_(runtime_context),
        compute_unit_(compute_unit),
        model_cache_directory_(std::move(model_cache_directory)),
        use_runtime_owned_buffers_(use_runtime_owned_buffers),
        use_borrowed_io_(use_borrowed_io),
        keep_model_cache_(keep_model_cache) {}

  litert::Expected<std::shared_ptr<LoadedModel>> LoadModel(
      absl::Span<const uint8_t> payload) const;

  const LiteRtRuntimeContext* runtime_context_;
  const LiteRtAppleCoreAiComputeUnit compute_unit_;
  const std::string model_cache_directory_;
  const bool use_runtime_owned_buffers_;
  const bool use_borrowed_io_;
  const bool keep_model_cache_;

  absl::Mutex buffers_mutex_;
  LiteRtTensorBufferHandle next_handle_ ABSL_GUARDED_BY(buffers_mutex_) = 1;
  absl::flat_hash_map<LiteRtTensorBufferHandle, BufferInfo> registered_buffers_
      ABSL_GUARDED_BY(buffers_mutex_);

  absl::Mutex models_mutex_;
  absl::flat_hash_map<ModelCacheKey, std::weak_ptr<LoadedModel>> model_cache_
      ABSL_GUARDED_BY(models_mutex_);
  absl::flat_hash_map<ModelCacheKey, std::shared_ptr<PendingLoad>>
      pending_loads_ ABSL_GUARDED_BY(models_mutex_);
};

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_
