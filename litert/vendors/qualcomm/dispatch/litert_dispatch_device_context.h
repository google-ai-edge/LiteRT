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

#ifndef ODML_LITERT_LITERT_VENDORS_QUALCOMM_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_
#define ODML_LITERT_LITERT_VENDORS_QUALCOMM_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_

#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "QnnCommon.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/dispatch/context_graph_registry.h"
#include "litert/vendors/qualcomm/dispatch/registry.h"
#include "litert/vendors/qualcomm/qnn_manager.h"

class LiteRtDispatchDeviceContextT {
 public:
  using Ptr = std::unique_ptr<LiteRtDispatchDeviceContextT>;

  ~LiteRtDispatchDeviceContextT() = default;

  static litert::Expected<Ptr> Create(
      const LiteRtRuntimeContext* runtime_context,
      litert::qnn::QnnManager& qnn_manager, ::qnn::QnnBackend& qnn_backend);

  // Sets the functions expected to run on this device context. An empty set
  // means all functions are expected. Must be called before creating a QNN
  // context.
  litert::Expected<void> SetExpectedFunctions(
      absl::flat_hash_set<std::string> expected_functions);

  // Sets how the memory holding the model bytecode was allocated. Bytecode
  // pages are only released after deserialization when this is
  // kLiteRtModelAllocationTypeFileBackedMmap. Must be called before creating a
  // QNN context.
  litert::Expected<void> SetModelAllocationType(
      LiteRtModelAllocationType allocation_type);

  litert::Expected<LiteRtTensorBufferHandle> RegisterTensorBuffer(
      LiteRtTensorBuffer tensor_buffer) {
    return tensor_buffer_registry_.Register(
        TensorBufferRegistryEntry(tensor_buffer));
  }

  // Unregisters the tensor buffer and its QNN memory registration, if any.
  litert::Expected<void> UnregisterTensorBuffer(
      LiteRtTensorBufferHandle tensor_buffer_handle);

  litert::Expected<LiteRtTensorBuffer> GetTensorBuffer(
      LiteRtTensorBufferHandle tensor_buffer_handle);

  litert::Expected<Qnn_MemHandle_t> GetMemHandle(
      LiteRtTensorBufferHandle tensor_buffer_handle, const Qnn_Tensor_t& tensor,
      Qnn_ContextHandle_t context_handle);

  // Returns a cached QNN context containing `required_graph`, or creates one
  // from the context binary. `available_graphs` must contain every graph in the
  // binary and remain consistent for the same bytecode buffer.
  litert::Expected<const litert::qnn::QnnManager::ContextHandle&>
  GetOrCreateContext(const void* bytecode_ptr, size_t bytecode_size,
                     absl::flat_hash_set<std::string> available_graphs,
                     absl::string_view required_graph,
                     Qnn_ProfileHandle_t profile_handle);

  const LiteRtRuntimeContext* runtime_context() const {
    return runtime_context_;
  }

 private:
  struct TensorBufferRegistryEntry {
    LiteRtTensorBuffer tensor_buffer;
    absl::flat_hash_map<Qnn_ContextHandle_t, Qnn_MemHandle_t> qnn_mem_handles;
    explicit TensorBufferRegistryEntry(LiteRtTensorBuffer tensor_buffer_)
        : tensor_buffer(tensor_buffer_) {}
    bool operator==(const TensorBufferRegistryEntry& other) const {
      return tensor_buffer == other.tensor_buffer;
    }
  };

  using TensorBufferRegistry = litert::qnn::Registry<LiteRtTensorBufferHandle,
                                                     TensorBufferRegistryEntry>;

  explicit LiteRtDispatchDeviceContextT(
      const LiteRtRuntimeContext* runtime_context,
      litert::qnn::QnnManager& qnn_manager, ::qnn::QnnBackend& qnn_backend)
      : runtime_context_(runtime_context),
        qnn_manager_(qnn_manager),
        qnn_backend_(qnn_backend) {}

  litert::Expected<Qnn_MemHandle_t> RegisterTensorBuffer(
      LiteRtTensorBuffer tensor_buffer, const Qnn_Tensor_t& tensor,
      Qnn_ContextHandle_t context_handle);

  const LiteRtRuntimeContext* runtime_context_;
  litert::qnn::QnnManager& qnn_manager_;
  ::qnn::QnnBackend& qnn_backend_;
  absl::flat_hash_set<std::string> expected_functions_;
  LiteRtModelAllocationType model_allocation_type_ =
      kLiteRtModelAllocationTypeUnknown;
  TensorBufferRegistry tensor_buffer_registry_;

  struct MemHandleCacheKey {
    Qnn_ContextHandle_t context_handle;
    int fd;
    size_t offset;

    bool operator==(const MemHandleCacheKey& other) const {
      return context_handle == other.context_handle && fd == other.fd &&
             offset == other.offset;
    }
    template <typename H>
    friend H AbslHashValue(H h, const MemHandleCacheKey& k) {
      return H::combine(std::move(h), k.context_handle, k.fd, k.offset);
    }
  };
  struct CachedMemHandle {
    Qnn_MemHandle_t handle;
    size_t ref_count;
  };
  // Alias tensor buffers may share the same fd and offset, and registering the
  // same (context, fd, offset) twice in QNN fails; cache handles for reuse.
  absl::flat_hash_map<MemHandleCacheKey, CachedMemHandle> mem_handle_cache_;

  struct ContextCacheKey {
    const void* ptr;
    size_t size;

    bool operator==(const ContextCacheKey& other) const {
      return ptr == other.ptr && size == other.size;
    }
    template <typename H>
    friend H AbslHashValue(H h, const ContextCacheKey& k) {
      return H::combine(std::move(h), k.ptr, k.size);
    }
  };
  // One registry per context binary; each registry owns its QNN contexts.
  absl::flat_hash_map<
      ContextCacheKey,
      litert::qnn::ContextGraphRegistry<litert::qnn::QnnManager::ContextHandle>>
      context_registries_;
};

#endif  // ODML_LITERT_LITERT_VENDORS_QUALCOMM_DISPATCH_LITERT_DISPATCH_DEVICE_CONTEXT_H_
