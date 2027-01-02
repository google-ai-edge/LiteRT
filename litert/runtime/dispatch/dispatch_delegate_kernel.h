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

#ifndef ODML_LITERT_LITERT_RUNTIME_DISPATCH_DISPATCH_DELEGATE_KERNEL_H_
#define ODML_LITERT_LITERT_RUNTIME_DISPATCH_DISPATCH_DELEGATE_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/container/node_hash_map.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/dispatch_op_schema.h"
#include "litert/runtime/dispatch/dispatch_kernel_interface.h"
#include "litert/runtime/external_litert_buffer_context.h"
#include "litert/runtime/metrics.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"

class LiteRtExternalLiteRtBufferContextT;
struct LiteRtEventT;

namespace litert::internal {

// Builds a memory buffer containing the executable bytecode for a dispatch op,
// using the provided dispatch options and allocation base information.
Expected<LiteRtMemBuffer> BuildExecutableBytecodeBuffer(
    const DispatchOpOptions& dispatch_options, const void* alloc_base,
    int alloc_base_fd, size_t alloc_base_file_offset, size_t alloc_base_size,
    bool has_alloc_base_file_region);

// Returns true if `event` has completed (or cannot be queried, to avoid
// leaking deferred buffer handles) and its associated buffer handle may be
// released. Uses non-blocking `IsSignaled()` for custom and sync-fence events.
bool IsEventReadyForDeferredUnregistration(LiteRtEventT& event);

// A TFL kernel that the interpreter calls to dispatch execution through the
// Dispatch API.
class DispatchDelegateKernel : public DispatchKernelInterface {
 public:
  ~DispatchDelegateKernel() override;

  static Expected<std::unique_ptr<DispatchDelegateKernel>> Create(
      std::string&& graph_name, LiteRtEnvironmentOptions environment_options,
      LiteRtOptions options, LiteRtDispatchDeviceContext device_context);

  TfLiteStatus Init(TfLiteOpaqueContext* context,
                    const TfLiteOpaqueDelegateParams* params) override;

  TfLiteStatus Prepare(TfLiteOpaqueContext* context,
                       TfLiteOpaqueNode* node) override;

  TfLiteStatus Eval(TfLiteOpaqueContext* context,
                    TfLiteOpaqueNode* node) override;

  Expected<void> StartMetricsCollection(int detail_level) override;

  Expected<LiteRtMetricsT> StopMetricsCollection() override;

  // The evaluations, of every kernel of the process, that allocated and
  // attached their tensor buffers rather than run with the ones that the
  // evaluation before left bound. For tests.
  static uint64_t NumBindingPassesForTesting();

 private:
  DispatchDelegateKernel(LiteRtEnvironmentOptions environment_options,
                         LiteRtOptions options, std::string&& graph_name,
                         LiteRtDispatchDeviceContext device_context,
                         bool async_dispatch,
                         bool multi_inflight_async = false)
      : environment_options_(environment_options),
        options_(options),
        graph_name_(std::move(graph_name)),
        device_context_(std::move(device_context)),
        async_dispatch_(async_dispatch),
        multi_inflight_async_(multi_inflight_async) {}

  static Expected<std::vector<TfLiteOpaqueNode*>> GetNodes(
      TfLiteOpaqueContext* context, const TfLiteOpaqueDelegateParams& params);
  static Expected<std::vector<TfLiteOpaqueTensor*>> GetTensors(
      const TfLiteOpaqueContext* context, const TfLiteIntArray& tensor_ids);
  static Expected<std::vector<TfLiteOpaqueTensor*>> GetInternalTensors(
      TfLiteOpaqueContext* context, const std::vector<TfLiteOpaqueNode*>& nodes,
      const std::vector<TfLiteOpaqueTensor*>& input_tensors,
      const std::vector<TfLiteOpaqueTensor*>& output_tensors);

  Expected<void> InitHelper(TfLiteOpaqueContext* context,
                            const TfLiteOpaqueDelegateParams& params);
  Expected<void> PrepareHelper(TfLiteOpaqueContext* context,
                               TfLiteOpaqueNode* node);
  Expected<void> EvalHelper(TfLiteOpaqueContext* context,
                            TfLiteOpaqueNode* node);

  Expected<LiteRtDispatchInvocationContext> CreateNodeInvocationContext(
      TfLiteOpaqueContext* context, TfLiteOpaqueNode* node);

  Expected<LiteRtTensorBufferRequirementsPtr> GetBufferRequirements(
      int node_idx, TfLiteOpaqueTensor* io_tfl_tensor, int io_tensor_index,
      bool is_input) const;

  Expected<void> ComputeRequirements(TfLiteOpaqueContext* context);
  Expected<void> ComputeTensorPortConnections(TfLiteOpaqueContext* context);

  Expected<void> AllocateTensorBuffersIfNeeded(TfLiteOpaqueContext* context);
  Expected<LiteRtTensorBufferPtr> AllocateTensorBuffer(
      TfLiteOpaqueTensor* tfl_tensor);
  Expected<void> RegisterBufferWithDispatchApi(
      int tensor_id, LiteRtTensorBufferPtr&& tensor_buffer);

  Expected<void> AttachBuffersToInvocationContextsIfNeeded(
      TfLiteOpaqueContext* context);

  // Allocates a new tensor buffer or reuses an existing one, registering it
  // with the dispatch API. If an I/O buffer is replaced, defers its
  // unregistration until `prev_out_fence_buffer`'s completion event (if any)
  // is signaled.
  Expected<void> AllocateAndRegisterBuffer(
      int tensor_id, TfLiteOpaqueContext* context,
      const absl::flat_hash_set<int>& io_tensor_ids,
      LiteRtTensorBufferT* prev_out_fence_buffer);

  // Polls fences for stale buffers in deferred_unregistrations_ and unregisters
  // them if their execution has completed.
  void ProcessDeferredUnregistrations();

  // Registers `tensor_buffer`, newly registered in buffer_context_, with the
  // Dispatch API if this kernel can use it, unless it holds a handle for it
  // already. A failed registration is not retried: the buffer is registered
  // when it is bound instead.
  void OnBufferRegistered(LiteRtTensorBuffer tensor_buffer);

  // Releases the handle of `tensor_buffer`, no longer registered in
  // buffer_context_.
  void OnBufferUnregistered(LiteRtTensorBuffer tensor_buffer);

  // Returns the handle of `tensor_buffer` if this kernel holds one, for being
  // user-registered, bound to a tensor or awaiting a deferred unregistration.
  std::optional<LiteRtTensorBufferHandle> FindBufferHandle(
      LiteRtTensorBuffer tensor_buffer) const;

  // Returns the handle of `tensor_buffer` if it is currently bound to a tensor
  // or awaiting a deferred unregistration.
  std::optional<LiteRtTensorBufferHandle> FindBoundOrDeferredBufferHandle(
      LiteRtTensorBuffer tensor_buffer) const;

  // Unregisters `buffer_handle` from the Dispatch API, unless it is still used
  // by user_registered_buffers_, tensor_buffer_infos_ or
  // deferred_unregistrations_.
  void ReleaseBufferHandle(LiteRtTensorBufferHandle buffer_handle);

  Expected<void> ScheduleAsyncExecution(TfLiteOpaqueContext* context);
  Expected<void> ScheduleSyncExecution(TfLiteOpaqueContext* context);

  // Retrieves the allocation base from the options.
  Expected<const void*> FindAllocBase() const;
  // Retrieves the allocation base file descriptor from the options.
  Expected<int> FindAllocBaseFd() const;
  // Retrieves the allocation base file offset from the options.
  Expected<size_t> FindAllocBaseFileOffset() const;
  // Retrieves the allocation base size from the options.
  Expected<size_t> FindAllocBaseSize() const;
  // Checks if the allocation base file region (offset and size) is set in the
  // options.
  Expected<bool> HasAllocBaseFileRegion() const;

  LiteRtEnvironmentOptions environment_options_;
  LiteRtOptions options_;
  const std::string graph_name_;
  LiteRtDispatchDeviceContext device_context_;
  const bool async_dispatch_;  // Indicates whether the Dispatch API can be
                               // invoked asynchronously.
  const bool multi_inflight_async_;  // Indicates whether the Dispatch API
                                     // supports >1 in-flight async invocation.

  LiteRtExternalLiteRtBufferContextT* buffer_context_ = nullptr;
  std::vector<TfLiteOpaqueNode*> nodes_;
  std::vector<LiteRtDispatchInvocationContext> node_invocation_contexts_;
  std::vector<std::vector<int>> node_input_tensor_indices_;
  std::vector<std::vector<int>> node_output_tensor_indices_;

  // Store TFlite Tensor indices - get tensors on demand to avoid stale pointers
  std::vector<int> input_tensor_ids_;
  std::vector<int> output_tensor_ids_;
  std::vector<int> internal_tensor_ids_;

  std::unordered_map<int, LiteRtTensorBufferHandle>
      tensor_idx_to_handle_;  // NOLINT

  struct TensorInfo {
    LiteRtTensorBufferPtr tensor_buffer;
    LiteRtTensorBufferHandle buffer_handle;
    bool maybe_sync_with_cpu = false;
    size_t tensor_buffer_used_size = 0;
    bool attached = false;
    // Tensor buffer that holds out-fence, allowing for deferred unregistration
    // of tensor_buffer.
    LiteRtTensorBufferPtr out_fence_buffer;

    TensorInfo() = default;

    void MarkAsMaybeSyncWithCpu(size_t used_size) {
      maybe_sync_with_cpu = true;
      tensor_buffer_used_size = used_size;
    }
  };

  // Keep the mapping from tensor ID to tensor info. Using this map to avoid
  // TfLiteOpaqueTensor* pointer being stale during reallocations.
  // Tensor ID will be stable across reallocations.
  absl::node_hash_map<int, TensorInfo> tensor_buffer_infos_;

  struct PortConnection {
    int node_idx;
    int port_idx;        // The index of the I/O node port.
    bool is_input_port;  // Wheter this connection is to a node input or to a
                         // node output.
  };

  // Keep the mapping from tensor ID to port connections. Using this map to
  // avoid TfLiteOpaqueTensor* pointer being stale during reallocations.
  // Tensor ID will be stable across reallocations.
  absl::flat_hash_map<int, std::vector<PortConnection>>
      io_tensors_port_connections_;

  // Hold stale TensorInfo records for non-blocking out-fence unregistration.
  std::vector<std::pair<int, TensorInfo>> deferred_unregistrations_;

  // Whether the last evaluation left every tensor's buffer allocated,
  // registered and attached, and the registration epoch of buffer_context_ as
  // it did: an evaluation that finds the epoch unchanged has the same buffers
  // to run with (see EvalHelper).
  bool bindings_bound_ = false;
  uint64_t bound_registration_epoch_ = 0;
  // Whether a tensor's buffer may have to be copied from or to CPU memory
  // around an evaluation, as of the last one that bound the buffers.
  bool any_cpu_sync_ = true;

  // A buffer explicitly registered by the user in buffer_context_ that this
  // kernel has registered with the Dispatch API. Binding it to a tensor reuses
  // its handle.
  struct UserRegisteredBufferInfo {
    LiteRtTensorBufferPtr tensor_buffer;
    LiteRtTensorBufferHandle buffer_handle = 0;
  };
  absl::flat_hash_map<LiteRtTensorBuffer, UserRegisteredBufferInfo>
      user_registered_buffers_;

  // Buffer types that the Dispatch API accepts for the I/Os of this kernel.
  absl::flat_hash_set<LiteRtTensorBufferType> supported_buffer_types_;

  // Calls OnBufferRegistered() or OnBufferUnregistered() when buffer_context_
  // registers or unregisters a buffer. buffer_context_ holds it weakly, since
  // it may be destroyed first.
  std::shared_ptr<LiteRtExternalLiteRtBufferContextT::RegistrationListener>
      registration_listener_;
};

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_RUNTIME_DISPATCH_DISPATCH_DELEGATE_KERNEL_H_
