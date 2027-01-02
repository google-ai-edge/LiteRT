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

#ifndef ODML_LITERT_LITERT_RUNTIME_EXTERNAL_LITERT_BUFFER_CONTEXT_H_
#define ODML_LITERT_LITERT_RUNTIME_EXTERNAL_LITERT_BUFFER_CONTEXT_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/cc/litert_expected.h"
#include "litert/runtime/tensor_identifier.h"
#include "tflite/c/c_api_opaque.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"

struct LiteRtTensorBufferRequirementsDeleter {
  void operator()(LiteRtTensorBufferRequirementsT* requirements) const {
    if (requirements) {
      LiteRtDestroyTensorBufferRequirements(requirements);
    }
  }
};

using LiteRtTensorBufferRequirementsPtr =
    std::unique_ptr<LiteRtTensorBufferRequirementsT,
                    LiteRtTensorBufferRequirementsDeleter>;

struct LiteRtTensorBufferDeleter {
  void operator()(LiteRtTensorBufferT* buffer) const {
    if (buffer) {
      LiteRtDestroyTensorBuffer(buffer);
    }
  }
};

using LiteRtTensorBufferPtr =
    std::unique_ptr<LiteRtTensorBufferT, LiteRtTensorBufferDeleter>;

using GetTensorIdentifierFn =
    std::function<litert::internal::TfLiteTensorIdentifier(
        const TfLiteOpaqueTensor* tensor)>;

class LiteRtExternalLiteRtBufferContextT : public TfLiteExternalContext {
 public:
  explicit LiteRtExternalLiteRtBufferContextT(
      LiteRtEnvironment env, GetTensorIdentifierFn get_tensor_identifier_fn)
      : env_(env), get_tensor_identifier_fn_(get_tensor_identifier_fn) {}

  ~LiteRtExternalLiteRtBufferContextT() = default;

  static litert::Expected<LiteRtExternalLiteRtBufferContextT*> GetInstance(
      TfLiteOpaqueContext* context) {
    void* external_context;
    TfLiteOpaqueContextGetExternalContext(context, &external_context,
                                          kTfLiteLiteRtBufferContext);
    if (!external_context) {
      return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                                "External context not found");
    }
    return reinterpret_cast<LiteRtExternalLiteRtBufferContextT*>(
        external_context);
  }

  // Registers a tensor buffer requirements for the given tensor.
  // The registered TensorBufferRequirements object is owned by
  // LiteRtExternalLiteRtBufferContextT.
  // Note: Currently, the system pre-registers tensor buffer requirements before
  // they're actually used. A more efficient approach would be to query
  // DelegateKernel only when these requirements are needed.
  LiteRtStatus RegisterBufferRequirements(
      const TfLiteOpaqueTensor* tensor,
      LiteRtTensorBufferRequirementsPtr buffer_requirements);

  inline LiteRtStatus RegisterBufferRequirements(
      const TfLiteTensor* tensor,
      LiteRtTensorBufferRequirementsPtr buffer_requirements) {
    return RegisterBufferRequirements(
        reinterpret_cast<const TfLiteOpaqueTensor*>(tensor),
        std::move(buffer_requirements));
  }

  // Gets a registered tensor buffer requirements for the given tensor.
  // The returned TensorBufferRequirements object is still owned by
  // LiteRtExternalLiteRtBufferContextT.
  litert::Expected<const LiteRtTensorBufferRequirementsT*>
  GetBufferRequirements(const TfLiteOpaqueTensor* tensor);

  inline litert::Expected<const LiteRtTensorBufferRequirementsT*>
  GetBufferRequirements(const TfLiteTensor* tensor) {
    return GetBufferRequirements(
        reinterpret_cast<const TfLiteOpaqueTensor*>(tensor));
  }

  // Registers a tensor buffer for the given tensor.
  // The registered TensorBuffer object is owned by
  // LiteRtExternalLiteRtBufferContextT.
  LiteRtStatus RegisterTensorBuffer(const TfLiteOpaqueTensor* tensor,
                                    LiteRtTensorBufferPtr tensor_buffer);

  inline LiteRtStatus RegisterTensorBuffer(
      const TfLiteTensor* tensor, LiteRtTensorBufferPtr tensor_buffer) {
    return RegisterTensorBuffer(
        reinterpret_cast<const TfLiteOpaqueTensor*>(tensor),
        std::move(tensor_buffer));
  }

  // Unregisters a tensor buffer for the given tensor.
  LiteRtStatus UnregisterTensorBuffer(const TfLiteOpaqueTensor* tensor);

  inline LiteRtStatus UnregisterTensorBuffer(const TfLiteTensor* tensor) {
    return UnregisterTensorBuffer(
        reinterpret_cast<const TfLiteOpaqueTensor*>(tensor));
  }

  // Gets a registered tensor buffer for the given tensor.
  // The returned TensorBuffer object is a duplicate (reference counted)
  // of registered TensorBuffer.
  litert::Expected<LiteRtTensorBufferPtr> GetTensorBuffer(
      const TfLiteOpaqueTensor* tensor);

  // Gets a registered tensor buffer for the given tensor.
  // The returned TensorBuffer object is a duplicate (reference counted)
  // of registered TensorBuffer.
  inline litert::Expected<LiteRtTensorBufferPtr> GetTensorBuffer(
      const TfLiteTensor* tensor) {
    return GetTensorBuffer(reinterpret_cast<const TfLiteOpaqueTensor*>(tensor));
  }

  // Creates a tensor buffer for the given tensor.
  // The callers takes ownership of the returned TensorBuffer object.
  litert::Expected<LiteRtTensorBufferPtr> CreateBufferForTensor(
      const TfLiteOpaqueTensor* tensor);

  inline litert::Expected<LiteRtTensorBufferPtr> CreateBufferForTensor(
      const TfLiteTensor* tensor) {
    return CreateBufferForTensor(
        reinterpret_cast<const TfLiteOpaqueTensor*>(tensor));
  }

  // Counts the changes to what tensors are bound to: a buffer registered for a
  // tensor that had none or another one, a tensor's buffer unregistered, and
  // buffer requirements registered. Registering the buffer a tensor already
  // has leaves it as it is. While it is unchanged, every tensor has the buffer
  // and the requirements it had, and this context holds a reference to each of
  // those buffers.
  uint64_t registration_epoch() const { return registration_epoch_; }

  // Sets the async execution mode. It's set by CompiledModel and used by
  // DelegateKernel to decide whether to use async execution mode.
  inline void SetAsyncExecutionMode(bool async_execution_mode) {
    async_execution_mode_ = async_execution_mode;
  }

  // Returns true if the async execution mode is set.
  inline bool IsAsyncExecutionMode() const { return async_execution_mode_; }

  // Sets the per-run options to be used for the next invocation.
  //
  // This handle is not owned by the context and is expected to remain valid for
  // the duration of the invocation.
  inline void SetRunOptions(LiteRtOptions run_options) {
    run_options_ = run_options;
  }

  // Returns the per-run options handle for the current invocation, or nullptr
  // if no per-run options were provided.
  inline LiteRtOptions GetRunOptions() const { return run_options_; }

  // Sets scheduling info for the current inference request.
  inline void SetCurrentSchedulingInfo(
      const LiteRtSchedulingInfo& scheduling_info) {
    current_scheduling_info_ = scheduling_info;
    if (current_scheduling_info_.fields_mask &
        kLiteRtSchedulingInfoFieldDebugFeatureId) {
      current_debug_feature_id_storage_ =
          current_scheduling_info_.debug_feature_id != nullptr
              ? current_scheduling_info_.debug_feature_id
              : "";
      current_scheduling_info_.debug_feature_id =
          current_debug_feature_id_storage_.c_str();
    } else {
      current_scheduling_info_.debug_feature_id = nullptr;
    }
    has_current_scheduling_info_ = true;
  }

  // Clears the current inference request scheduling info.
  inline void ClearCurrentSchedulingInfo() {
    has_current_scheduling_info_ = false;
  }

  // Returns scheduling info for the current inference request, or null if
  // unset.
  inline const LiteRtSchedulingInfo* GetCurrentSchedulingInfo() const {
    return has_current_scheduling_info_ ? &current_scheduling_info_ : nullptr;
  }

  // Returns the LiteRtEnvironment used to create CompiledModel.
  inline LiteRtEnvironment GetEnvironment() const { return env_; }

  // Sets how the memory backing the compiled model's flatbuffer (including any
  // embedded NPU bytecode) was allocated. It's set by CompiledModel once at
  // model loading time and forwarded by delegates to vendor runtimes so they
  // can decide whether model pages may be discarded after use.
  inline void SetModelAllocationType(
      LiteRtModelAllocationType allocation_type) {
    model_allocation_type_ = allocation_type;
  }

  // Returns the model allocation type, or
  // kLiteRtModelAllocationTypeUnknown if it was never set.
  inline LiteRtModelAllocationType GetModelAllocationType() const {
    return model_allocation_type_;
  }

  // Sets dispatch annotations that should be propagated to dispatch graphs.
  void SetDispatchAnnotations(
      const std::unordered_map<std::string, std::string>& annotations) {
    dispatch_annotations_ = annotations;
  }

  // Gets all dispatch annotations.
  const std::unordered_map<std::string, std::string>& GetDispatchAnnotations()
      const {
    return dispatch_annotations_;
  }

  // Sets dispatch annotations for a specific signature.
  void SetSignatureDispatchAnnotation(size_t signature_index,
                                      const std::string& key,
                                      const std::string& value) {
    per_signature_annotations_[signature_index][key] = value;
  }

  // Gets a dispatch annotation for a specific signature.
  const std::string* GetSignatureDispatchAnnotation(
      size_t signature_index, const std::string& key) const {
    auto sig_it = per_signature_annotations_.find(signature_index);
    if (sig_it == per_signature_annotations_.end()) {
      return nullptr;
    }
    auto ann_it = sig_it->second.find(key);
    if (ann_it == sig_it->second.end()) {
      return nullptr;
    }
    return &ann_it->second;
  }

  // Removes a dispatch annotation for a specific signature.
  void RemoveSignatureDispatchAnnotation(size_t signature_index,
                                         const std::string& key) {
    auto sig_it = per_signature_annotations_.find(signature_index);
    if (sig_it != per_signature_annotations_.end()) {
      sig_it->second.erase(key);
      if (sig_it->second.empty()) {
        per_signature_annotations_.erase(sig_it);
      }
    }
  }

  // Gets all dispatch annotations for a specific signature.
  const std::unordered_map<std::string, std::string>*
  GetSignatureDispatchAnnotations(size_t signature_index) const {
    auto it = per_signature_annotations_.find(signature_index);
    if (it == per_signature_annotations_.end()) {
      return nullptr;
    }
    return &it->second;
  }

  // A tensor buffer registered by RegisterBuffer(), with its registration
  // count.
  struct RegisteredBuffer {
    LiteRtTensorBufferPtr tensor_buffer;
    int reg_count = 0;
  };

  // Called with `registered` set when a buffer is first registered by
  // RegisterBuffer(), and cleared when it is last unregistered by
  // UnregisterBuffer().
  using RegistrationListener =
      std::function<void(LiteRtTensorBufferT* tensor_buffer, bool registered)>;

  // Registers `tensor_buffer` until UnregisterBuffer() is called as many times.
  // Unlike RegisterTensorBuffer(), it does not bind it to a tensor.
  void RegisterBuffer(LiteRtTensorBufferT* tensor_buffer) {
    RegisteredBuffer& registered = registered_buffers_[tensor_buffer];
    ABSL_DCHECK_GE(registered.reg_count, 0);
    if (registered.reg_count++ == 0) {
      LiteRtDuplicateTensorBuffer(tensor_buffer);
      registered.tensor_buffer.reset(tensor_buffer);
      NotifyRegistrationListeners(tensor_buffer, /*registered=*/true);
    }
  }

  // Releases a registration made by RegisterBuffer().
  void UnregisterBuffer(LiteRtTensorBufferT* tensor_buffer) {
    auto it = registered_buffers_.find(tensor_buffer);
    if (it == registered_buffers_.end()) {
      return;
    }
    ABSL_DCHECK_GT(it->second.reg_count, 0);
    // Erasing the entry once reg_count reaches 0 ensures it never goes below 0.
    if (--it->second.reg_count <= 0) {
      // Keep the buffer alive while the listeners release it.
      LiteRtTensorBufferPtr released = std::move(it->second.tensor_buffer);
      registered_buffers_.erase(it);
      NotifyRegistrationListeners(tensor_buffer, /*registered=*/false);
    }
  }

  // Returns the buffers registered by RegisterBuffer().
  const std::unordered_map<LiteRtTensorBufferT*, RegisteredBuffer>&
  GetRegisteredBuffers() const {
    return registered_buffers_;
  }

  // Adds a listener. It is held weakly, so that its owner can outlive this
  // context.
  void AddRegistrationListener(std::weak_ptr<RegistrationListener> listener) {
    registration_listeners_.push_back(std::move(listener));
  }

 private:
  void NotifyRegistrationListeners(LiteRtTensorBufferT* tensor_buffer,
                                   bool registered) {
    for (auto it = registration_listeners_.begin();
         it != registration_listeners_.end();) {
      if (auto listener = it->lock()) {
        (*listener)(tensor_buffer, registered);
        ++it;
      } else {
        it = registration_listeners_.erase(it);
      }
    }
  }

  LiteRtEnvironment env_;
  GetTensorIdentifierFn get_tensor_identifier_fn_;
  absl::flat_hash_map<litert::internal::TfLiteTensorIdentifier,
                      LiteRtTensorBufferRequirementsPtr>
      buffer_requirements_;
  absl::flat_hash_map<litert::internal::TfLiteTensorIdentifier,
                      LiteRtTensorBufferPtr>
      tensor_buffers_;
  // See registration_epoch().
  uint64_t registration_epoch_ = 0;

  LiteRtExternalLiteRtBufferContextT(
      const LiteRtExternalLiteRtBufferContextT&) = delete;
  LiteRtExternalLiteRtBufferContextT& operator=(
      const LiteRtExternalLiteRtBufferContextT&) = delete;

  bool async_execution_mode_ = false;
  LiteRtOptions run_options_ = nullptr;
  bool has_current_scheduling_info_ = false;
  LiteRtSchedulingInfo current_scheduling_info_{};
  std::string current_debug_feature_id_storage_;
  LiteRtModelAllocationType model_allocation_type_ =
      kLiteRtModelAllocationTypeUnknown;

  // Dispatch annotations from the compiled model to be propagated to dispatch
  // graphs.
  // TODO (b/436921503): Remove this field once the per-signature annotations
  // are fully supported.
  std::unordered_map<std::string, std::string> dispatch_annotations_;

  // Per-signature dispatch annotations.
  std::unordered_map<size_t, std::unordered_map<std::string, std::string>>
      per_signature_annotations_;

  // Tensor buffers registered by RegisterBuffer().
  std::unordered_map<LiteRtTensorBufferT*, RegisteredBuffer>
      registered_buffers_;

  // Listeners added by AddRegistrationListener().
  std::vector<std::weak_ptr<RegistrationListener>> registration_listeners_;
};

#endif  // ODML_LITERT_LITERT_RUNTIME_EXTERNAL_LITERT_BUFFER_CONTEXT_H_
