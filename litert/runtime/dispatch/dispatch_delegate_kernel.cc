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

#include "litert/runtime/dispatch/dispatch_delegate_kernel.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/container/node_hash_set.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_event_type.h"
#include "litert/c/litert_metrics.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_tflite_error_status_builder.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/core/dispatch_op_schema.h"
#include "litert/runtime/dispatch/dispatch_opaque_options.h"
#include "litert/runtime/event.h"
#include "litert/runtime/external_litert_buffer_context.h"
#include "litert/runtime/tensor_buffer.h"
#include "litert/runtime/tensor_buffer_requirements.h"
#include "litert/runtime/tfl_utils.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "tflite/c/c_api_opaque.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/core/c/c_api_opaque.h"

namespace litert::internal {

namespace {

// Attaching an input event to an invocation can be expensive: on Google Tensor,
// an attached sync fence is sent to the TPU service over binder on every
// invocation. So asynchronous executions only attach events that haven't
// signaled yet, and synchronous executions, which have to wait for the inputs
// anyway, wait for them on the CPU.

// Whether `event` is a sync fence that has already signaled. Other events are
// always attached: they may not report their state reliably (e.g. the Vulkan
// custom events always report signaled, b/403337563).
bool IsSignaled(const LiteRtEventT& event) {
  if (event.type != LiteRtEventTypeSyncFenceFd) return false;
  Expected<bool> signaled = event.IsSignaled();
  return signaled.HasValue() && *signaled;
}

// Waits for a sync fence `event` on the CPU for up to a second and returns
// whether it signaled; if not, a synchronous execution attaches the event to
// the invocation instead. Sync fences don't report errors from Wait(), so they
// must also report IsSignaled().
bool WaitOnCpu(LiteRtEventT& event) {
#if LITERT_HAS_SYNC_FENCE_SUPPORT
  constexpr int64_t kTimeoutMs = 1000;
  if (event.type != LiteRtEventTypeSyncFenceFd || event.fd < 0) return false;
  if (!event.Wait(kTimeoutMs).HasValue()) return false;
  return IsSignaled(event);
#else
  return false;
#endif  // LITERT_HAS_SYNC_FENCE_SUPPORT
}

// The evaluations, of every kernel, that allocated and attached their buffers
// rather than run with the ones already bound.
std::atomic<uint64_t> num_binding_passes{0};

}  // namespace

Expected<LiteRtMemBuffer> BuildExecutableBytecodeBuffer(
    const DispatchOpOptions& dispatch_options, const void* alloc_base,
    int alloc_base_fd, size_t alloc_base_file_offset, size_t alloc_base_size,
    bool has_alloc_base_file_region) {
  if (dispatch_options.bytecode_offset == 0) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Found dispatch op with missing bytecode offset");
  }

  if (has_alloc_base_file_region) {
    if (dispatch_options.bytecode_offset + dispatch_options.bytecode_size >
        alloc_base_size) {
      return Unexpected(
          kLiteRtStatusErrorRuntimeFailure,
          "Dispatch bytecode range exceeds the model file region bounds");
    }
    if (alloc_base_fd < 0) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "alloc_base_fd should be provided");
    }
  }

#if defined(_WIN32)
  // A C runtime file descriptor is only valid in the modules that share this
  // module's C runtime, so it is never handed to a Dispatch library on
  // Windows. The model file is passed as an OS file HANDLE through
  // LiteRtDispatchDeviceContextSetModelFile instead.
  alloc_base_fd = -1;
#endif  // defined(_WIN32)

  return LiteRtMemBuffer{
      /*.fd=*/alloc_base_fd,
      /*.base_addr=*/alloc_base,
      /*.offset=*/dispatch_options.bytecode_offset,
      /*.size=*/dispatch_options.bytecode_size,
      /*.alloc_base_file_offset=*/
      has_alloc_base_file_region ? alloc_base_file_offset : 0,
  };
}

DispatchDelegateKernel::~DispatchDelegateKernel() {
  // Detach all buffer handles from invocation contexts.
  {
    for (const auto& [tensor_id, tensor_info] : tensor_buffer_infos_) {
      auto itpc_it = io_tensors_port_connections_.find(tensor_id);
      if (itpc_it == io_tensors_port_connections_.end()) {
        LITERT_LOG(LITERT_ERROR,
                   "IO tensor port connections not found for tensor id %d",
                   tensor_id);
        continue;
      }
      const auto& port_connections = itpc_it->second;

      auto tbi_it = tensor_buffer_infos_.find(tensor_id);
      if (tbi_it == tensor_buffer_infos_.end()) {
        // Tensor buffer initialized but never consumed will not present in
        // tensor_buffer_infos_.
        LITERT_LOG(LITERT_WARNING,
                   "Tensor buffer info not found for tensor id %d", tensor_id);
        continue;
      }
      const auto& tensor_buffer_info = tbi_it->second;
      for (auto& pc : port_connections) {
        auto* invocation_context = node_invocation_contexts_[pc.node_idx];
        if (pc.is_input_port) {
          (void)LiteRtDispatchDetachInput(invocation_context, pc.port_idx,
                                          tensor_buffer_info.buffer_handle);
        } else {
          (void)LiteRtDispatchDetachOutput(invocation_context, pc.port_idx,
                                           tensor_buffer_info.buffer_handle);
        }
      }
    }
  }

  // Unregister all NPU buffer handles before destroying the kernel. A single
  // buffer handle may appear in multiple tracking structures (e.g., both in
  // user_registered_buffers_ and bound to a tensor in tensor_buffer_infos_), so
  // deduplicate handles to unregister each one only once. Deferred buffers do
  // not need detaching above because their replacements were already attached.
  absl::flat_hash_set<LiteRtTensorBufferHandle> unregistered_handles;
  auto unregister = [&](LiteRtTensorBufferHandle buffer_handle) {
    if (!unregistered_handles.insert(buffer_handle).second) {
      return;
    }
    if (auto status = LiteRtDispatchUnregisterTensorBuffer(device_context_,
                                                           buffer_handle);
        status != kLiteRtStatusOk) {
      LITERT_LOG(LITERT_ERROR, "Failed to unregister buffer %" PRIu64 ": %d",
                 buffer_handle, status);
    }
  };
  for (const auto& [tensor_id, tensor_info] : tensor_buffer_infos_) {
    if (tensor_info.tensor_buffer != nullptr) {
      unregister(tensor_info.buffer_handle);
    }
  }
  for (const auto& [tensor_id, tensor_info] : deferred_unregistrations_) {
    if (tensor_info.tensor_buffer != nullptr) {
      unregister(tensor_info.buffer_handle);
    }
  }
  // Callers don't have to call UnregisterBuffer() before destroying the
  // CompiledModel, and unbound buffers in a registered pool are not in
  // tensor_buffer_infos_. Unregister them here so their NPU buffer handles
  // are not leaked in device_context_.
  for (const auto& [tensor_buffer, user_registered] :
       user_registered_buffers_) {
    unregister(user_registered.buffer_handle);
  }

  // Destroy all invocation contexts.
  for (auto invocation_context : node_invocation_contexts_) {
    (void)LiteRtDispatchInvocationContextDestroy(invocation_context);
  }
}

Expected<std::unique_ptr<DispatchDelegateKernel>>
DispatchDelegateKernel::Create(std::string&& graph_name,
                               LiteRtEnvironmentOptions environment_options,
                               LiteRtOptions options,
                               LiteRtDispatchDeviceContext device_context) {
  int capabilities;
  if (auto status = LiteRtDispatchGetCapabilities(&capabilities);
      status != kLiteRtStatusOk) {
    return Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to get Dispatch API capabilities: ", status));
  }

  bool async_dispatch = (capabilities & kLiteRtDispatchCapabilitiesAsync);
  bool multi_inflight_async =
      (capabilities & kLiteRtDispatchCapabilitiesMultiInflightAsync);
  if (async_dispatch) {
    LITERT_LOG(LITERT_INFO,
               "Found async dispatch capabilities (multi_inflight=%d)",
               multi_inflight_async);
  }

  return absl::WrapUnique(new DispatchDelegateKernel(
      environment_options, options, std::move(graph_name), device_context,
      async_dispatch, multi_inflight_async));
}

Expected<const void*> DispatchDelegateKernel::FindAllocBase() const {
  auto opaque_options =
      OpaqueOptions::WrapCObject(options_->options, OwnHandle::kNo);
  LITERT_ASSIGN_OR_RETURN(
      auto dispatch_options,
      FindOpaqueOptions<DispatchDelegateOptions>(opaque_options));
  return dispatch_options.GetAllocBase();
}

Expected<int> DispatchDelegateKernel::FindAllocBaseFd() const {
  auto opaque_options =
      OpaqueOptions::WrapCObject(options_->options, OwnHandle::kNo);
  LITERT_ASSIGN_OR_RETURN(
      auto dispatch_options,
      FindOpaqueOptions<DispatchDelegateOptions>(opaque_options));
  return dispatch_options.GetAllocBaseFd();
}

Expected<size_t> DispatchDelegateKernel::FindAllocBaseFileOffset() const {
  auto opaque_options =
      OpaqueOptions::WrapCObject(options_->options, OwnHandle::kNo);
  LITERT_ASSIGN_OR_RETURN(
      auto dispatch_options,
      FindOpaqueOptions<DispatchDelegateOptions>(opaque_options));
  return dispatch_options.GetAllocBaseFileOffset();
}

Expected<size_t> DispatchDelegateKernel::FindAllocBaseSize() const {
  auto opaque_options =
      OpaqueOptions::WrapCObject(options_->options, OwnHandle::kNo);
  LITERT_ASSIGN_OR_RETURN(
      auto dispatch_options,
      FindOpaqueOptions<DispatchDelegateOptions>(opaque_options));
  return dispatch_options.GetAllocBaseSize();
}

Expected<bool> DispatchDelegateKernel::HasAllocBaseFileRegion() const {
  auto opaque_options =
      OpaqueOptions::WrapCObject(options_->options, OwnHandle::kNo);
  LITERT_ASSIGN_OR_RETURN(
      auto dispatch_options,
      FindOpaqueOptions<DispatchDelegateOptions>(opaque_options));
  return dispatch_options.HasAllocBaseFileRegion();
}

TfLiteStatus DispatchDelegateKernel::Init(
    TfLiteOpaqueContext* context, const TfLiteOpaqueDelegateParams* params) {
  LITERT_RETURN_IF_ERROR(
      InitHelper(context, *params),
      AsTfLiteStatus(_ << "Couldn't initialize the dispatch delegate kernel"));
  return kTfLiteOk;
}

TfLiteStatus DispatchDelegateKernel::Prepare(TfLiteOpaqueContext* context,
                                             TfLiteOpaqueNode* node) {
  if (auto status = PrepareHelper(context, node); !status) {
    LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
    return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus DispatchDelegateKernel::Eval(TfLiteOpaqueContext* context,
                                          TfLiteOpaqueNode* node) {
  if (auto status = EvalHelper(context, node); !status) {
    LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
    return kTfLiteError;
  }
  return kTfLiteOk;
}

litert::Expected<void> DispatchDelegateKernel::StartMetricsCollection(
    int detail_level) {
  for (auto invocation_context : node_invocation_contexts_) {
    LITERT_RETURN_IF_ERROR(
        LiteRtDispatchStartMetricsCollection(invocation_context, detail_level));
  }
  return {};
}

Expected<LiteRtMetricsT> DispatchDelegateKernel::StopMetricsCollection() {
  std::vector<LiteRtMetricsT::Metric> metrics;

  for (auto invocation_context : node_invocation_contexts_) {
    LiteRtDispatchMetrics dispatch_metrics;
    LITERT_RETURN_IF_ERROR(LiteRtDispatchStopMetricsCollection(
        invocation_context, &dispatch_metrics));

    absl::Cleanup metrics_cleanup = [&dispatch_metrics] {
      if (auto status = LiteRtDispatchDestroyMetrics(dispatch_metrics);
          status != kLiteRtStatusOk) {
        LITERT_LOG(LITERT_ERROR, "Failed to destroy metrics: %d", status);
      }
    };

    int num_metrics = 0;
    LITERT_RETURN_IF_ERROR(
        LiteRtDispatchGetNumMetrics(dispatch_metrics, &num_metrics));

    for (int i = 0; i < num_metrics; ++i) {
      LiteRtMetric metric;
      LITERT_RETURN_IF_ERROR(
          LiteRtDispatchGetMetric(dispatch_metrics, i, &metric));
      metrics.push_back({/*.name=*/metric.name, /*.value=*/metric.value});
    }
  }

  return LiteRtMetricsT{/*.metrics=*/std::move(metrics)};
}

// /////////////////////////////////////////////////////////////////////////////

Expected<void> DispatchDelegateKernel::InitHelper(
    TfLiteOpaqueContext* context, const TfLiteOpaqueDelegateParams& params) {
  LITERT_ASSIGN_OR_RETURN(
      auto buffer_context,
      LiteRtExternalLiteRtBufferContextT::GetInstance(context));
  std::swap(buffer_context_, buffer_context);

  // Build the graph.

  LITERT_ASSIGN_OR_RETURN(auto nodes, GetNodes(context, params));
  std::swap(nodes_, nodes);

  node_input_tensor_indices_.clear();
  node_input_tensor_indices_.reserve(nodes_.size());
  node_output_tensor_indices_.clear();
  node_output_tensor_indices_.reserve(nodes_.size());

  for (auto& node : nodes_) {
    LITERT_ASSIGN_OR_RETURN(auto node_invocation_contexts,
                            CreateNodeInvocationContext(context, node));
    node_invocation_contexts_.push_back(node_invocation_contexts);

    const int* input_indices = nullptr;
    int num_inputs = 0;
    TfLiteOpaqueNodeInputs(node, &input_indices, &num_inputs);
    std::vector<int> node_input_indices;
    node_input_indices.reserve(num_inputs);
    for (int i = 0; i < num_inputs; ++i) {
      node_input_indices.push_back(input_indices[i]);
    }
    node_input_tensor_indices_.push_back(std::move(node_input_indices));

    const int* output_indices = nullptr;
    int num_outputs = 0;
    TfLiteOpaqueNodeOutputs(node, &output_indices, &num_outputs);
    std::vector<int> node_output_indices;
    node_output_indices.reserve(num_outputs);
    for (int i = 0; i < num_outputs; ++i) {
      node_output_indices.push_back(output_indices[i]);
    }
    node_output_tensor_indices_.push_back(std::move(node_output_indices));
  }

  // Store tensor IDs for later pointer refresh
  input_tensor_ids_.clear();
  input_tensor_ids_.reserve(params.input_tensors->size);
  for (int i = 0; i < params.input_tensors->size; ++i) {
    input_tensor_ids_.push_back(params.input_tensors->data[i]);
  }

  output_tensor_ids_.clear();
  output_tensor_ids_.reserve(params.output_tensors->size);
  for (int i = 0; i < params.output_tensors->size; ++i) {
    output_tensor_ids_.push_back(params.output_tensors->data[i]);
  }

  LITERT_ASSIGN_OR_RETURN(auto input_tensors,
                          GetTensors(context, *params.input_tensors));

  LITERT_ASSIGN_OR_RETURN(auto output_tensors,
                          GetTensors(context, *params.output_tensors));

  LITERT_ASSIGN_OR_RETURN(
      auto internal_tensors,
      GetInternalTensors(context, nodes_, input_tensors, output_tensors));

  // Store internal tensor IDs
  for (auto* node : nodes_) {
    const int* node_inputs = nullptr;
    int num_inputs = 0;
    TfLiteOpaqueNodeInputs(node, &node_inputs, &num_inputs);

    const int* node_outputs = nullptr;
    int num_outputs = 0;
    TfLiteOpaqueNodeOutputs(node, &node_outputs, &num_outputs);

    // Check if any node inputs/outputs are internal tensors
    for (int i = 0; i < num_inputs; ++i) {
      int tensor_id = node_inputs[i];
      auto* tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
      if (std::find(internal_tensors.begin(), internal_tensors.end(), tensor) !=
          internal_tensors.end()) {
        if (std::find(internal_tensor_ids_.begin(), internal_tensor_ids_.end(),
                      tensor_id) == internal_tensor_ids_.end()) {
          internal_tensor_ids_.push_back(tensor_id);
        }
      }
    }
    for (int i = 0; i < num_outputs; ++i) {
      int tensor_id = node_outputs[i];
      auto* tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
      if (std::find(internal_tensors.begin(), internal_tensors.end(), tensor) !=
          internal_tensors.end()) {
        if (std::find(internal_tensor_ids_.begin(), internal_tensor_ids_.end(),
                      tensor_id) == internal_tensor_ids_.end()) {
          internal_tensor_ids_.push_back(tensor_id);
        }
      }
    }
  }

  LITERT_RETURN_IF_ERROR(ComputeTensorPortConnections(context));

  // Compute requirements across the graph.
  LITERT_RETURN_IF_ERROR(ComputeRequirements(context));

  // Register any buffers that the user already registered in buffer_context_
  // before this kernel was initialized, and subscribe to future user buffer
  // registrations and unregistrations.
  for (const auto& [tensor_buffer, registered] :
       buffer_context_->GetRegisteredBuffers()) {
    OnBufferRegistered(tensor_buffer);
  }
  registration_listener_ = std::make_shared<
      LiteRtExternalLiteRtBufferContextT::RegistrationListener>(
      [this](LiteRtTensorBuffer tensor_buffer, bool registered) {
        if (registered) {
          OnBufferRegistered(tensor_buffer);
        } else {
          OnBufferUnregistered(tensor_buffer);
        }
      });
  buffer_context_->AddRegistrationListener(registration_listener_);

  return {};
}

Expected<void> DispatchDelegateKernel::PrepareHelper(
    TfLiteOpaqueContext* context, TfLiteOpaqueNode* node) {
  // The tensors may have been resized: the next evaluation checks every
  // buffer again.
  bindings_bound_ = false;
  return {};
}

uint64_t DispatchDelegateKernel::NumBindingPassesForTesting() {
  return num_binding_passes.load(std::memory_order_relaxed);
}

Expected<void> DispatchDelegateKernel::EvalHelper(TfLiteOpaqueContext* context,
                                                  TfLiteOpaqueNode* node) {
  // The buffers that the last evaluation left bound are the ones to run with
  // when no tensor's buffer has been registered, replaced or unregistered
  // since, none awaits a deferred unregistration, and the run is synchronous:
  // allocating and attaching them again would find nothing to do.
  const bool bound =
      bindings_bound_ && buffer_context_ != nullptr &&
      buffer_context_->registration_epoch() == bound_registration_epoch_ &&
      deferred_unregistrations_.empty() &&
      !(async_dispatch_ && buffer_context_->IsAsyncExecutionMode());
  if (!bound) {
    bindings_bound_ = false;
    num_binding_passes.fetch_add(1, std::memory_order_relaxed);
    LITERT_RETURN_IF_ERROR(AllocateTensorBuffersIfNeeded(context));
    LITERT_RETURN_IF_ERROR(AttachBuffersToInvocationContextsIfNeeded(context));
    if (async_dispatch_ && !multi_inflight_async_ && buffer_context_ &&
        buffer_context_->IsAsyncExecutionMode()) {
      // In single-inflight async mode, AllocateTensorBuffersIfNeeded() already
      // waited for the previous invocation's output events to signal, and
      // AttachBuffersToInvocationContextsIfNeeded() has now replaced any old
      // buffers on the invocation context ports. Unregister those replaced
      // buffers immediately before scheduling the next invocation.
      ProcessDeferredUnregistrations();
    }
    if (buffer_context_ != nullptr) {
      // Read after the calls above, which register this kernel's own buffers.
      bound_registration_epoch_ = buffer_context_->registration_epoch();
      any_cpu_sync_ = absl::c_any_of(
          tensor_buffer_infos_,
          [](const auto& info) { return info.second.maybe_sync_with_cpu; });
      bindings_bound_ = true;
    }
  }

  // Copy input buffers from CPU, if needed.
  if (any_cpu_sync_) {
    for (int tensor_id : input_tensor_ids_) {
      auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
      if (!tfl_tensor) {
        continue;
      }

      if (auto& tensor_buffer_info =
              tensor_buffer_infos_.find(tensor_id)->second;
          tensor_buffer_info.maybe_sync_with_cpu) {
        void* tensor_data = TfLiteOpaqueTensorData(tfl_tensor);
        // Note that tensor_data may be null if the TFL allocated decided to not
        // allocate heap memory for the tensor and, instead, just use the
        // attached tensor buffer. No memcpy is necessary in that case.
        if (tensor_data) {
          size_t buffer_size = tensor_buffer_info.tensor_buffer_used_size;
          LITERT_ASSIGN_OR_RETURN(void* host_buffer,
                                  tensor_buffer_info.tensor_buffer->Lock(
                                      kLiteRtTensorBufferLockModeWrite));
          std::memcpy(host_buffer, tensor_data, buffer_size);
          LITERT_RETURN_IF_ERROR(tensor_buffer_info.tensor_buffer->Unlock());
        }
      }
    }
  }

  // Apply per-request scheduling info (if provided) to each invocation context.
  //
  // The scheduling info is set by the CompiledModel for the duration of a
  // single inference request via the ExternalLiteRtBufferContext.
  if (buffer_context_) {
    const LiteRtSchedulingInfo* scheduling_info =
        buffer_context_->GetCurrentSchedulingInfo();
    for (auto invocation_context : node_invocation_contexts_) {
      LiteRtStatus status = LiteRtDispatchInvocationContextSetSchedulingInfo(
          invocation_context, scheduling_info);
      if (status != kLiteRtStatusOk &&
          status != kLiteRtStatusErrorUnsupported) {
        LITERT_LOG(LITERT_WARNING,
                   "Failed to set scheduling info on invocation context: %d",
                   status);
      }
    }
  }

  if (async_dispatch_ && buffer_context_->IsAsyncExecutionMode()) {
    LITERT_RETURN_IF_ERROR(ScheduleAsyncExecution(context));
  } else {
    LITERT_RETURN_IF_ERROR(ScheduleSyncExecution(context));
  }

  // Copy output buffers to CPU, if needed.
  if (any_cpu_sync_) {
    for (int tensor_id : output_tensor_ids_) {
      auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
      if (!tfl_tensor) {
        continue;
      }

      if (auto& tensor_buffer_info =
              tensor_buffer_infos_.find(tensor_id)->second;
          tensor_buffer_info.maybe_sync_with_cpu) {
        void* tensor_data = TfLiteOpaqueTensorData(tfl_tensor);
        // Note that tensor_data may be null if the TFL allocated decided to not
        // allocate heap memory for the tensor and, instead, just use the
        // attached tensor buffer. No memcpy is necessary in that case.
        if (tensor_data) {
          size_t buffer_size = tensor_buffer_info.tensor_buffer_used_size;
          LITERT_ASSIGN_OR_RETURN(void* host_buffer,
                                  tensor_buffer_info.tensor_buffer->Lock(
                                      kLiteRtTensorBufferLockModeRead));
          std::memcpy(tensor_data, host_buffer, buffer_size);
          LITERT_RETURN_IF_ERROR(tensor_buffer_info.tensor_buffer->Unlock());
        }
      }
    }
  }

  return {};
}

// /////////////////////////////////////////////////////////////////////////////

Expected<std::vector<TfLiteOpaqueNode*>> DispatchDelegateKernel::GetNodes(
    TfLiteOpaqueContext* context, const TfLiteOpaqueDelegateParams& params) {
  auto num_nodes = params.nodes_to_replace->size;

  std::vector<TfLiteOpaqueNode*> nodes;
  nodes.reserve(num_nodes);

  for (auto i = 0; i < num_nodes; ++i) {
    auto node_id = params.nodes_to_replace->data[i];
    TfLiteOpaqueNode* node;
    TfLiteOperator* op;
    if (auto status = TfLiteOpaqueContextGetNodeAndRegistration(
            context, node_id, &node, &op);
        status != kTfLiteOk) {
      return Unexpected(
          kLiteRtStatusErrorRuntimeFailure,
          absl::StrCat("Failed to get node and registration: ", status));
    }
    nodes.push_back(node);
  }

  return nodes;
}

Expected<std::vector<TfLiteOpaqueTensor*>> DispatchDelegateKernel::GetTensors(
    const TfLiteOpaqueContext* context, const TfLiteIntArray& tensor_ids) {
  auto num_tensors = tensor_ids.size;

  std::vector<TfLiteOpaqueTensor*> tensors;
  tensors.reserve(num_tensors);

  for (auto i = 0; i < num_tensors; ++i) {
    auto tensor_id = tensor_ids.data[i];
    auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
    if (!tfl_tensor) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure, "Tensor not found");
    }
    tensors.push_back(tfl_tensor);
  }

  return tensors;
}

Expected<std::vector<TfLiteOpaqueTensor*>>
DispatchDelegateKernel::GetInternalTensors(
    TfLiteOpaqueContext* context, const std::vector<TfLiteOpaqueNode*>& nodes,
    const std::vector<TfLiteOpaqueTensor*>& input_tensors,
    const std::vector<TfLiteOpaqueTensor*>& output_tensors) {
  absl::flat_hash_set<TfLiteOpaqueTensor*> io_tensors;
  io_tensors.insert(input_tensors.begin(), input_tensors.end());
  io_tensors.insert(output_tensors.begin(), output_tensors.end());

  absl::flat_hash_set<TfLiteOpaqueTensor*> tensors;

  for (auto& node : nodes) {
    auto num_node_inputs = TfLiteOpaqueNodeNumberOfInputs(node);
    for (auto i = 0; i < num_node_inputs; ++i) {
      auto* tfl_tensor = const_cast<TfLiteOpaqueTensor*>(
          TfLiteOpaqueNodeGetInput(context, node, i));
      if (!tfl_tensor) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure, "Tensor not found");
      }
      if (io_tensors.find(tfl_tensor) == io_tensors.end()) {
        tensors.insert(tfl_tensor);
      }
    }
    auto num_node_outputs = TfLiteOpaqueNodeNumberOfOutputs(node);
    for (auto i = 0; i < num_node_outputs; ++i) {
      auto* tfl_tensor = TfLiteOpaqueNodeGetOutput(context, node, i);
      if (!tfl_tensor) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure, "Tensor not found");
      }
      if (io_tensors.find(tfl_tensor) == io_tensors.end()) {
        tensors.insert(tfl_tensor);
      }
    }
  }

  std::vector<TfLiteOpaqueTensor*> tensors_vec;
  tensors_vec.reserve(tensors.size());
  absl::c_copy(tensors, std::back_inserter(tensors_vec));

  return tensors_vec;
}

Expected<LiteRtDispatchInvocationContext>
DispatchDelegateKernel::CreateNodeInvocationContext(
    TfLiteOpaqueContext* context, TfLiteOpaqueNode* node) {
  const void* init_data;
  int init_data_size;
  if (auto status = TfLiteOpaqueNodeGetCustomInitialData(node, &init_data,
                                                         &init_data_size);
      status != kTfLiteOk) {
    return Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        absl::StrCat("Failed to get custom initial data: ", status));
  }
  if (!init_data || !init_data_size) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Found custom op with missing initial data");
  }

  BufferRef<uint8_t> custom_opts(init_data, init_data_size);

  // Read offset and size (relative to alloc_base) from the custom options (and
  // name).
  const auto dispatch_opts = GetDispatchOpOptions(custom_opts);
  const auto& function_name = dispatch_opts.name;

  auto num_node_inputs = TfLiteOpaqueNodeNumberOfInputs(node);
  auto num_node_outputs = TfLiteOpaqueNodeNumberOfOutputs(node);

  LiteRtDispatchInvocationContext invocation_context;

  auto opaque_options =
      OpaqueOptions::WrapCObject(options_->options, OwnHandle::kNo);
  LITERT_ASSIGN_OR_RETURN(
      auto dispatch_delegate_options,
      FindOpaqueOptions<DispatchDelegateOptions>(opaque_options));

  auto exec_handle_expected =
      dispatch_delegate_options.GetExecHandle(function_name);
  if (exec_handle_expected.HasValue() &&
      exec_handle_expected.Value() != nullptr) {
    LiteRtMemBuffer exec_bytecode_buffer = {
        /*.fd=*/-1,
        /*.base_addr=*/exec_handle_expected.Value(),
        /*.offset=*/0,
        /*.size=*/0};

    if (auto status = LiteRtDispatchInvocationContextCreate(
            LrtGetRuntimeContext(), device_context_,
            kLiteRtDispatchExecutableTypeJitHandle, &exec_bytecode_buffer,
            function_name.data(), num_node_inputs, num_node_outputs,
            &invocation_context);
        status != kLiteRtStatusOk) {
      return Unexpected(status, "Failed to create invocation context");
    }
  } else {
    if (dispatch_opts.bytecode_offset == 0) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Found dispatch op with missing bytecode offset");
    }

    // Find pointer to the start of the loaded model buffer.
    LITERT_ASSIGN_OR_RETURN(const void* alloc_base, FindAllocBase());
    LITERT_ASSIGN_OR_RETURN(const int alloc_fd, FindAllocBaseFd());
    LITERT_ASSIGN_OR_RETURN(const size_t alloc_base_file_offset,
                            FindAllocBaseFileOffset());
    LITERT_ASSIGN_OR_RETURN(const size_t alloc_base_size, FindAllocBaseSize());
    LITERT_ASSIGN_OR_RETURN(const bool has_alloc_base_file_region,
                            HasAllocBaseFileRegion());

    // Get location of bytecode in the model buffer relative to alloc_base.
    LITERT_ASSIGN_OR_RETURN(
        LiteRtMemBuffer exec_bytecode_buffer,
        BuildExecutableBytecodeBuffer(dispatch_opts, alloc_base, alloc_fd,
                                      alloc_base_file_offset, alloc_base_size,
                                      has_alloc_base_file_region));
    const auto& function_name = dispatch_opts.name;

    auto num_node_inputs = TfLiteOpaqueNodeNumberOfInputs(node);
    auto num_node_outputs = TfLiteOpaqueNodeNumberOfOutputs(node);

    if (auto status = LiteRtDispatchInvocationContextCreate(
            LrtGetRuntimeContext(), device_context_,
            kLiteRtDispatchExecutableTypeMlModel, &exec_bytecode_buffer,
            function_name.data(), num_node_inputs, num_node_outputs,
            &invocation_context);
        status != kLiteRtStatusOk) {
      return Unexpected(status, "Failed to create invocation context");
    }
  }

  // Apply dispatch annotations from the compiled model
  if (buffer_context_) {
    const auto& annotations = buffer_context_->GetDispatchAnnotations();
    if (!annotations.empty()) {
      // Get the dispatch graph from the invocation context
      LiteRtDispatchGraph graph = nullptr;
      if (LiteRtDispatchInvocationContextGetGraph(invocation_context, &graph) ==
              kLiteRtStatusOk &&
          graph != nullptr) {
        // Apply annotations to the dispatch graph
        // TODO (b/436921503): Dispatch graph should map to compiled model's
        // subgraph
        for (const auto& [key, value] : annotations) {
          if (auto status = LiteRtDispatchAnnotateGraph(graph, key.c_str(),
                                                        value.c_str());
              status != kLiteRtStatusOk) {
            LITERT_LOG(LITERT_WARNING,
                       "Failed to apply dispatch annotation %s=%s: %d",
                       key.c_str(), value.c_str(), status);
          }
        }
      }
    }
  }

  return invocation_context;
}

Expected<void> DispatchDelegateKernel::ComputeTensorPortConnections(
    TfLiteOpaqueContext* context) {
  for (auto node_idx = 0; node_idx < node_invocation_contexts_.size();
       ++node_idx) {
    const auto& input_indices = node_input_tensor_indices_[node_idx];
    for (auto i = 0; i < input_indices.size(); ++i) {
      int tensor_idx = input_indices[i];
      io_tensors_port_connections_[tensor_idx].push_back(
          {/*.node_idx=*/node_idx, /*port_idx*/ i, /*is_input_port=*/true});
    }

    const auto& output_indices = node_output_tensor_indices_[node_idx];
    for (auto i = 0; i < output_indices.size(); ++i) {
      int tensor_idx = output_indices[i];
      io_tensors_port_connections_[tensor_idx].push_back(
          {/*.node_idx=*/node_idx, /*port_idx*/ i, /*is_input_port=*/false});
    }
  }

  return {};
}

Expected<LiteRtTensorBufferRequirementsPtr>
DispatchDelegateKernel::GetBufferRequirements(int node_idx,
                                              TfLiteOpaqueTensor* io_tfl_tensor,
                                              int io_tensor_index,
                                              bool is_input) const {
  auto* invocation_context = node_invocation_contexts_[node_idx];

  LITERT_ASSIGN_OR_RETURN(auto tensor_type, ConvertTensorType(io_tfl_tensor));
  auto litert_tensor_type = static_cast<LiteRtRankedTensorType>(tensor_type);

  LiteRtTensorBufferRequirements tensor_buffer_requirements;
  if (is_input) {
    LITERT_RETURN_IF_ERROR(LiteRtDispatchGetInputRequirements(
        invocation_context, /*input_index=*/io_tensor_index,
        &litert_tensor_type, &tensor_buffer_requirements))
        << "Failed to get input tensor requirements";
  } else {
    LITERT_RETURN_IF_ERROR(LiteRtDispatchGetOutputRequirements(
        invocation_context, /*output_index=*/io_tensor_index,
        &litert_tensor_type, &tensor_buffer_requirements));
  }
  // Check for MediaTek's contradictory buffer size for Float32 tensors
  if (litert_tensor_type.element_type == kLiteRtElementTypeFloat32) {
    size_t expected_elements = 1;
    for (int i = 0; i < litert_tensor_type.layout.rank; ++i) {
      expected_elements *= litert_tensor_type.layout.dimensions[i];
    }
    size_t expected_buffer_size = expected_elements * 4;  // Float32 is 4 bytes
    size_t reported_buffer_size = tensor_buffer_requirements->BufferSize();

    // Half the size is a float32 tensor the accelerator keeps as FP16 (the
    // NVIDIA dispatch's KV caches), not a contradiction.
    if (reported_buffer_size != expected_buffer_size &&
        reported_buffer_size * 2 != expected_buffer_size) {
      LITERT_LOG(
          LITERT_WARNING,
          "MediaTek dispatch API returned contradictory buffer requirements "
          "for Float32 tensor %p:\n"
          "  Tensor type: Float32 (element_type=%d), dims=[%s], expected "
          "size=%zu bytes\n"
          "  But dispatch API returned: %zu bytes (%.1f bytes per element "
          "instead of 4)",
          io_tfl_tensor, litert_tensor_type.element_type,
          [&litert_tensor_type]() -> std::string {
            std::string dims;
            for (int i = 0; i < litert_tensor_type.layout.rank; ++i) {
              if (i > 0) dims += ",";
              dims += std::to_string(litert_tensor_type.layout.dimensions[i]);
            }
            return dims;
          }()
                                         .c_str(),
          expected_buffer_size, reported_buffer_size,
          static_cast<float>(reported_buffer_size) / expected_elements);
    }
  }

  // TODO (b/406285051): Remove this once we have a proper solution.
  // Deep clone the requirements into the framework's memory domain.
  // This ensures that when the buffer context is destroyed, the framework's
  // operator delete matches the framework's operator new.
  // Note: This temporarily leaks the original `tensor_buffer_requirements`
  // pointer allocated by the dispatch API, until the dispatch API ownership
  // model is updated to retain ownership.
  std::vector<uint32_t> cloned_strides = tensor_buffer_requirements->Strides();
  auto* cloned_requirements = new LiteRtTensorBufferRequirementsT(
      tensor_buffer_requirements->SupportedBufferTypes().size(),
      tensor_buffer_requirements->SupportedBufferTypes().data(),
      tensor_buffer_requirements->BufferSize(), std::move(cloned_strides),
      tensor_buffer_requirements->Alignment());

  return LiteRtTensorBufferRequirementsPtr(cloned_requirements);
}

Expected<void> DispatchDelegateKernel::ComputeRequirements(
    TfLiteOpaqueContext* context) {
  for (auto node_idx = 0; node_idx < nodes_.size(); ++node_idx) {
    auto& node = nodes_[node_idx];
    auto num_node_inputs = TfLiteOpaqueNodeNumberOfInputs(node);
    for (auto i = 0; i < num_node_inputs; ++i) {
      auto* tfl_tensor = const_cast<TfLiteOpaqueTensor*>(
          TfLiteOpaqueNodeGetInput(context, node, i));
      if (!tfl_tensor) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure, "Tensor not found");
      }
      LITERT_ASSIGN_OR_RETURN(
          LiteRtTensorBufferRequirementsPtr buffer_requirements,
          GetBufferRequirements(node_idx, tfl_tensor, i, /*is_input=*/true));
      // Record the buffer types supported by this kernel's I/Os so that
      // OnBufferRegistered() only registers buffers compatible with this
      // dispatch kernel (e.g., ignoring CPU/GPU buffers in partially delegated
      // models).
      const auto& input_buffer_types =
          buffer_requirements->SupportedBufferTypes();
      supported_buffer_types_.insert(input_buffer_types.begin(),
                                     input_buffer_types.end());
      LITERT_RETURN_IF_ERROR(buffer_context_->RegisterBufferRequirements(
          tfl_tensor, std::move(buffer_requirements)));
    }

    auto num_node_outputs = TfLiteOpaqueNodeNumberOfOutputs(node);
    for (auto i = 0; i < num_node_outputs; ++i) {
      auto* tfl_tensor = TfLiteOpaqueNodeGetOutput(context, node, i);
      if (!tfl_tensor) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure, "Tensor not found");
      }
      LITERT_ASSIGN_OR_RETURN(
          LiteRtTensorBufferRequirementsPtr buffer_requirements,
          GetBufferRequirements(node_idx, tfl_tensor, i, /*is_input=*/false));
      const auto& output_buffer_types =
          buffer_requirements->SupportedBufferTypes();
      supported_buffer_types_.insert(output_buffer_types.begin(),
                                     output_buffer_types.end());
      LITERT_RETURN_IF_ERROR(buffer_context_->RegisterBufferRequirements(
          tfl_tensor, std::move(buffer_requirements)));
    }
  }

  return {};
}

void DispatchDelegateKernel::ProcessDeferredUnregistrations() {
  auto it = deferred_unregistrations_.begin();
  while (it != deferred_unregistrations_.end()) {
    bool ready = true;
    auto& info = it->second;
    if (info.out_fence_buffer && info.out_fence_buffer->HasEvent()) {
      if (auto ev_res = info.out_fence_buffer->GetEvent(); ev_res && *ev_res) {
        ready = (*ev_res)->Wait(0).HasValue();
      } else if (!ev_res) {
        LITERT_LOG(LITERT_ERROR,
                   "Failed to get event for deferred unregistration of tensor "
                   "id %d: %s",
                   it->first, ev_res.Error().Message().c_str());
        // Keep ready = true to unregister the buffer and avoid a permanent
        // resource leak.
      }
    }

    if (ready) {
      // No detaching is needed, since the replacement was attached in the
      // invocation that deferred it. Keep the buffer alive until its handle is
      // released.
      TensorInfo stale_info = std::move(info);
      it = deferred_unregistrations_.erase(it);
      ReleaseBufferHandle(stale_info.buffer_handle);
    } else {
      ++it;
    }
  }
}

void DispatchDelegateKernel::OnBufferRegistered(
    LiteRtTensorBuffer tensor_buffer) {
  if (!supported_buffer_types_.contains(tensor_buffer->buffer_type())) {
    return;
  }
  auto [it, inserted] = user_registered_buffers_.try_emplace(tensor_buffer);
  if (!inserted) {
    return;
  }
  LiteRtTensorBufferHandle buffer_handle = 0;
  if (auto held_handle = FindBoundOrDeferredBufferHandle(tensor_buffer);
      held_handle.has_value()) {
    buffer_handle = *held_handle;
  } else if (auto status = LiteRtDispatchRegisterTensorBuffer(
                 device_context_, tensor_buffer, &buffer_handle);
             status != kLiteRtStatusOk) {
    // Not retried until the buffer is registered again: the buffer is
    // registered when it is bound to a tensor instead.
    user_registered_buffers_.erase(it);
    LITERT_LOG(LITERT_WARNING, "Failed to register a buffer: %d", status);
    return;
  }
  tensor_buffer->Duplicate();
  it->second = {LiteRtTensorBufferPtr(tensor_buffer), buffer_handle};
}

void DispatchDelegateKernel::OnBufferUnregistered(
    LiteRtTensorBuffer tensor_buffer) {
  auto it = user_registered_buffers_.find(tensor_buffer);
  if (it == user_registered_buffers_.end()) {
    return;
  }
  // Keep the buffer alive until its handle is released.
  UserRegisteredBufferInfo released = std::move(it->second);
  user_registered_buffers_.erase(it);
  ReleaseBufferHandle(released.buffer_handle);
}

std::optional<LiteRtTensorBufferHandle>
DispatchDelegateKernel::FindBufferHandle(
    LiteRtTensorBuffer tensor_buffer) const {
  if (auto it = user_registered_buffers_.find(tensor_buffer);
      it != user_registered_buffers_.end()) {
    return it->second.buffer_handle;
  }
  return FindBoundOrDeferredBufferHandle(tensor_buffer);
}

std::optional<LiteRtTensorBufferHandle>
DispatchDelegateKernel::FindBoundOrDeferredBufferHandle(
    LiteRtTensorBuffer tensor_buffer) const {
  const auto uses_buffer = [tensor_buffer](const auto& entry) {
    return entry.second.tensor_buffer.get() == tensor_buffer;
  };
  if (auto it = absl::c_find_if(tensor_buffer_infos_, uses_buffer);
      it != tensor_buffer_infos_.end()) {
    return it->second.buffer_handle;
  }
  if (auto it = absl::c_find_if(deferred_unregistrations_, uses_buffer);
      it != deferred_unregistrations_.end()) {
    return it->second.buffer_handle;
  }
  return std::nullopt;
}

void DispatchDelegateKernel::ReleaseBufferHandle(
    LiteRtTensorBufferHandle buffer_handle) {
  // Entries without a buffer are tensor slots reset for a new binding.
  const auto uses_handle = [buffer_handle](const auto& entry) {
    return entry.second.tensor_buffer != nullptr &&
           entry.second.buffer_handle == buffer_handle;
  };
  if (absl::c_any_of(user_registered_buffers_, uses_handle) ||
      absl::c_any_of(tensor_buffer_infos_, uses_handle) ||
      absl::c_any_of(deferred_unregistrations_, uses_handle)) {
    return;
  }
  if (auto status =
          LiteRtDispatchUnregisterTensorBuffer(device_context_, buffer_handle);
      status != kLiteRtStatusOk) {
    LITERT_LOG(LITERT_WARNING, "Failed to unregister buffer %" PRIu64 ": %d",
               buffer_handle, status);
  }
}

Expected<void> DispatchDelegateKernel::AllocateAndRegisterBuffer(
    int tensor_id, TfLiteOpaqueContext* context,
    const absl::flat_hash_set<int>& io_tensor_ids,
    LiteRtTensorBufferT* prev_out_fence_buffer) {
  auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
  if (!tfl_tensor) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure, "Tensor not found");
  }

  auto iter = tensor_buffer_infos_.find(tensor_id);
  if (iter != tensor_buffer_infos_.end()) {
    auto& tensor_buffer_info = iter->second;

    // If a new tensor buffer was attached to an I/O TFL tensor (e.g., user
    // has supplied new inputs/outputs to the model, then we need to use that
    // one.
    if (io_tensor_ids.find(tensor_id) == io_tensor_ids.end()) {
      return {};
    }

    LITERT_ASSIGN_OR_RETURN(LiteRtTensorBufferPtr tensor_buffer,
                            buffer_context_->GetTensorBuffer(tfl_tensor));
    if (tensor_buffer == tensor_buffer_info.tensor_buffer) {
      return {};
    }

    // The tensor buffer associated with tfl_tensor has changed across frames.
    // To safely defer unregistration until this specific pipeline stage truly
    // finishes, pin the previous frame's completion out-fence buffer (resolved
    // before any tensor_buffer_infos_ entries are replaced for the current
    // frame) and poll it (in a non-blocking way) during subsequent runs.
    if (prev_out_fence_buffer != nullptr) {
      // Increment ref count via Duplicate() to safely share the specific
      // output buffer and its completion event.
      prev_out_fence_buffer->Duplicate();
      tensor_buffer_info.out_fence_buffer.reset(prev_out_fence_buffer);
    }

    // Preserve old TensorInfo for deferred unregistration.
    deferred_unregistrations_.push_back(
        std::make_pair(tensor_id, std::move(tensor_buffer_info)));

    // Reset the current TensorInfo slot and register the new buffer.
    tensor_buffer_infos_[tensor_id] = TensorInfo();
    LITERT_RETURN_IF_ERROR(
        RegisterBufferWithDispatchApi(tensor_id, std::move(tensor_buffer)));

    return {};
  }

  // Allocate a tensor_buffer_info record for tfl_tensor. It will be used by
  // the calls below.
  auto& tensor_buffer_info = tensor_buffer_infos_[tensor_id];

  LiteRtTensorBufferPtr buffer_to_register;
  if (auto tensor_buffer = buffer_context_->GetTensorBuffer(tfl_tensor);
      tensor_buffer) {
    buffer_to_register = std::move(*tensor_buffer);
  } else {
    LITERT_ASSIGN_OR_RETURN(auto new_tensor_buffer,
                            AllocateTensorBuffer(tfl_tensor));
    // The LiteRtTensorBuffer is shared between the buffer_context_ and the
    // Dispatch API. To manage its lifetime correctly, we use manual reference
    // counting. A new buffer is created with a ref count of 1. We then call
    // Duplicate() to increment the ref count to 2. One reference is owned by
    // the buffer_context_ (via context_buffer) and the other is passed to the
    // Dispatch API (via buffer_to_register). The buffer will be deallocated
    // only when both owners have released their references.
    new_tensor_buffer->Duplicate();
    LiteRtTensorBufferPtr context_buffer(new_tensor_buffer.get());
    LITERT_RETURN_IF_ERROR(buffer_context_->RegisterTensorBuffer(
        tfl_tensor, std::move(context_buffer)));
    size_t tfl_tensor_size = TfLiteOpaqueTensorByteSize(tfl_tensor);
    tensor_buffer_info.MarkAsMaybeSyncWithCpu(tfl_tensor_size);

    buffer_to_register = std::move(new_tensor_buffer);
  }

  // Register the tensor buffer with the dispatch API.
  LITERT_RETURN_IF_ERROR(
      RegisterBufferWithDispatchApi(tensor_id, std::move(buffer_to_register)));
  return {};
}

Expected<void> DispatchDelegateKernel::AllocateTensorBuffersIfNeeded(
    TfLiteOpaqueContext* context) {
  if (async_dispatch_ && !multi_inflight_async_ && buffer_context_ &&
      buffer_context_->IsAsyncExecutionMode()) {
    // If the underlying dispatch runtime does not support multiple in-flight
    // async invocations, wait for any previous async invocation's output events
    // to complete before detaching or replacing buffers and scheduling the next
    // invocation.
    for (int out_id : output_tensor_ids_) {
      auto info_it = tensor_buffer_infos_.find(out_id);
      if (info_it != tensor_buffer_infos_.end() &&
          info_it->second.tensor_buffer &&
          info_it->second.tensor_buffer->HasEvent()) {
        if (Expected<LiteRtEventT*> ev_res =
                info_it->second.tensor_buffer->GetEvent();
            ev_res && *ev_res) {
          if (Expected<void> wait_res = (*ev_res)->Wait(-1); !wait_res) {
            LITERT_LOG(LITERT_WARNING,
                       "Failed to wait for previous async invocation output "
                       "event for tensor id %d: %s",
                       out_id, wait_res.Error().Message().c_str());
          }
        }
      }
    }
  }

  ProcessDeferredUnregistrations();

  // Resolve the previous invocation's output fence buffer once before mutating
  // tensor_buffer_infos_ so that replacing an output tensor with a reused
  // pooled buffer (which may still carry an already-signaled event from an
  // earlier frame) cannot shadow the previous invocation's in-flight event when
  // replacing subsequent output tensors.
  LiteRtTensorBufferPtr prev_out_fence_buffer;
  for (int out_id : output_tensor_ids_) {
    auto info_it = tensor_buffer_infos_.find(out_id);
    if (info_it != tensor_buffer_infos_.end() &&
        info_it->second.tensor_buffer &&
        info_it->second.tensor_buffer->HasEvent()) {
      info_it->second.tensor_buffer->Duplicate();
      prev_out_fence_buffer.reset(info_it->second.tensor_buffer.get());
      break;
    }
  }

  absl::flat_hash_set<int> io_tensor_ids;
  io_tensor_ids.insert(input_tensor_ids_.begin(), input_tensor_ids_.end());
  io_tensor_ids.insert(output_tensor_ids_.begin(), output_tensor_ids_.end());

  // First allocate I/O tensor buffers. However, note that if a tensor buffer is
  // already associated with a given I/O, we use that one; otherwise allocate a
  // new tensor buffer.
  //
  // NOTE: Any allocated I/O tensor buffer is stored in and owned by
  // buffer_context_, so that the tensor buffer can may be retrieved by a
  // downstream delegate kernel or by the upper-level runtime. This class will
  // also keep a non-owned alias of I/O tensor buffers in tensor_buffer_infos_,
  // for internal processing.

  // Allocate buffers for input tensors
  for (int tensor_id : input_tensor_ids_) {
    auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
    if (!tfl_tensor) {
      continue;
    }
    LITERT_RETURN_IF_ERROR(AllocateAndRegisterBuffer(
        tensor_id, context, io_tensor_ids, prev_out_fence_buffer.get()));
  }

  // Allocate buffers for output tensors
  for (int tensor_id : output_tensor_ids_) {
    auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
    if (!tfl_tensor) {
      continue;
    }
    LITERT_RETURN_IF_ERROR(AllocateAndRegisterBuffer(
        tensor_id, context, io_tensor_ids, prev_out_fence_buffer.get()));
  }

  // Then allocate intermediate tensor buffers. They are always allocated,
  // without attempt to share them when possible.
  //
  // NOTE: Internal tensor buffers are be stored in and owned by
  // tensor_buffer_infos_. There is no need to store them in buffer_context_
  // since they will not need to be accessed outside of the scope of this class
  // instance.
  //
  // TODO: implement logic to share tensor buffers across intermediate tensors,
  // whenever possible.
  // Allocate buffers for internal tensors
  for (int tensor_id : internal_tensor_ids_) {
    auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
    if (!tfl_tensor) {
      continue;
    }

    if (auto iter = tensor_buffer_infos_.find(tensor_id);
        iter != tensor_buffer_infos_.end()) {
      // A tensor buffer was already allocated for tfl_tensor.
      continue;
    }

    // Allocate a tensor_buffer_info record for tfl_tensor. It will be used
    // (internally) by the calls below.
    auto& tensor_buffer_info = tensor_buffer_infos_[tensor_id];
    (void)tensor_buffer_info;

    // For now we just allocate tensor buffers as needed, without attempting to
    // reuse them.
    LITERT_ASSIGN_OR_RETURN(LiteRtTensorBufferPtr tensor_buffer,
                            AllocateTensorBuffer(tfl_tensor));
    // Register an allocated tensor buffer with the dispatch API.
    LITERT_RETURN_IF_ERROR(
        RegisterBufferWithDispatchApi(tensor_id, std::move(tensor_buffer)));
  }

  return {};
}

Expected<LiteRtTensorBufferPtr> DispatchDelegateKernel::AllocateTensorBuffer(
    TfLiteOpaqueTensor* tfl_tensor) {
  LITERT_ASSIGN_OR_RETURN(auto requirements_ptr,
                          buffer_context_->GetBufferRequirements(tfl_tensor));
  const auto& supported_types = requirements_ptr->SupportedBufferTypes();

  LiteRtTensorBufferType buffer_type = supported_types[0];
  LITERT_ASSIGN_OR_RETURN(LiteRtRankedTensorType litert_tensor_type,
                          ConvertTensorType(tfl_tensor));
  size_t buffer_size = requirements_ptr->BufferSize();

  LiteRtTensorBufferT* tensor_buffer;
  LITERT_RETURN_IF_ERROR(LiteRtCreateManagedTensorBuffer(
      buffer_context_->GetEnvironment(), buffer_type, &litert_tensor_type,
      buffer_size, &tensor_buffer));
  return LiteRtTensorBufferPtr(tensor_buffer);
}

Expected<void> DispatchDelegateKernel::RegisterBufferWithDispatchApi(
    int tensor_id, LiteRtTensorBufferPtr&& tensor_buffer) {
  LiteRtTensorBufferHandle buffer_handle = 0;
  if (tensor_buffer && tensor_buffer.get()) {
    // Reuse the handle of a buffer registered, bound to another tensor or
    // replaced recently (e.g. swapped between tensors), instead of registering
    // it again.
    if (auto held_handle = FindBufferHandle(tensor_buffer.get());
        held_handle.has_value()) {
      buffer_handle = *held_handle;
    } else {
      LITERT_RETURN_IF_ERROR(LiteRtDispatchRegisterTensorBuffer(
          device_context_, tensor_buffer.get(), &buffer_handle));
    }
  } else {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Invalid tensor buffer");
  }

  auto iter = tensor_buffer_infos_.find(tensor_id);
  if (iter == tensor_buffer_infos_.end()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure, "TensorInfo not found");
  }

  auto& tensor_buffer_info = iter->second;
  tensor_buffer_info.tensor_buffer = std::move(tensor_buffer);
  tensor_buffer_info.buffer_handle = buffer_handle;
  tensor_idx_to_handle_[tensor_id] = buffer_handle;
  return {};
}

Expected<void>
DispatchDelegateKernel::AttachBuffersToInvocationContextsIfNeeded(
    TfLiteOpaqueContext* context) {
  for (auto node_idx = 0; node_idx < node_invocation_contexts_.size();
       ++node_idx) {
    auto invocation_context = node_invocation_contexts_[node_idx];

    // Process inputs
    const auto& input_indices = node_input_tensor_indices_[node_idx];
    for (auto i = 0; i < input_indices.size(); ++i) {
      int tensor_idx = input_indices[i];

      auto tensor_info_iter = tensor_buffer_infos_.find(tensor_idx);
      if (tensor_info_iter == tensor_buffer_infos_.end()) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Tensor info not found for input tensor");
      }

      auto& tensor_buffer_info = tensor_info_iter->second;
      if (tensor_buffer_info.attached) {
        continue;
      }

      // Look up buffer handle by tensor ID
      auto handle_iter = tensor_idx_to_handle_.find(tensor_idx);
      if (handle_iter == tensor_idx_to_handle_.end()) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Buffer handle not found for input tensor");
      }

      LiteRtTensorBufferHandle buffer_handle = handle_iter->second;
      LITERT_RETURN_IF_ERROR(
          LiteRtDispatchAttachInput(invocation_context, i, buffer_handle));
    }

    // Process outputs
    const auto& output_indices = node_output_tensor_indices_[node_idx];
    for (auto i = 0; i < output_indices.size(); ++i) {
      int tensor_idx = output_indices[i];

      auto tensor_info_iter = tensor_buffer_infos_.find(tensor_idx);
      if (tensor_info_iter == tensor_buffer_infos_.end()) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Tensor info not found for output tensor");
      }

      auto& tensor_buffer_info = tensor_info_iter->second;
      if (tensor_buffer_info.attached) {
        continue;
      }

      // Look up buffer handle by tensor ID
      auto handle_iter = tensor_idx_to_handle_.find(tensor_idx);
      if (handle_iter == tensor_idx_to_handle_.end()) {
        return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                          "Buffer handle not found for output tensor");
      }

      LiteRtTensorBufferHandle buffer_handle = handle_iter->second;
      LITERT_RETURN_IF_ERROR(
          LiteRtDispatchAttachOutput(invocation_context, i, buffer_handle));
    }
  }

  // Mark buffers as attached only at the end since a given buffer may be
  // attached to multiple invocation context I/Os.
  for (auto& item : tensor_buffer_infos_) {
    item.second.attached = true;
  }

  return {};
}

Expected<void> DispatchDelegateKernel::ScheduleAsyncExecution(
    TfLiteOpaqueContext* context) {
  std::vector<LiteRtEvent> output_events;

  // Run NPU bytecodes asynchronously and in topological order.
  for (auto node_idx = 0; node_idx < node_invocation_contexts_.size();
       ++node_idx) {
    auto invocation_context = node_invocation_contexts_[node_idx];

    const auto& input_indices = node_input_tensor_indices_[node_idx];
    for (auto i = 0; i < input_indices.size(); ++i) {
      auto tensor_idx = input_indices[i];
      auto& tensor_buffer_info = tensor_buffer_infos_.find(tensor_idx)->second;
      if (tensor_buffer_info.tensor_buffer->HasEvent()) {
        LITERT_ASSIGN_OR_RETURN(LiteRtEventT * event,
                                tensor_buffer_info.tensor_buffer->GetEvent());
        if (!IsSignaled(*event)) {
          LITERT_RETURN_IF_ERROR(
              LiteRtDispatchAttachInputEvent(invocation_context, i, event));
        }
      }
    }

    const auto& output_indices = node_output_tensor_indices_[node_idx];
    output_events.resize(output_indices.size());

    // Apply per-run options, if supported by the dispatch runtime.
    {
      LiteRtOptions run_options =
          buffer_context_ ? buffer_context_->GetRunOptions() : nullptr;
      LiteRtStatus status = LiteRtDispatchInvocationContextSetOptions(
          invocation_context, run_options);
      if (status != kLiteRtStatusOk &&
          status != kLiteRtStatusErrorUnsupported) {
        return Unexpected(
            status,
            absl::StrCat("Failed to set dispatch invocation options for node ",
                         node_idx, ": ", status));
      }
    }

    LITERT_RETURN_IF_ERROR(LiteRtDispatchInvokeAsync(
        invocation_context, output_events.size(), output_events.data()));

    for (auto i = 0; i < output_indices.size(); ++i) {
      auto tensor_idx = output_indices[i];
      auto& tensor_buffer_info = tensor_buffer_infos_.find(tensor_idx)->second;
      tensor_buffer_info.tensor_buffer->SetEvent(output_events[i]);
    }
  }

  return {};
}

Expected<void> DispatchDelegateKernel::ScheduleSyncExecution(
    TfLiteOpaqueContext* context) {
  // Deal with any events attached to inputs.
  for (int tensor_id : input_tensor_ids_) {
    auto* tfl_tensor = TfLiteOpaqueContextGetOpaqueTensor(context, tensor_id);
    if (!tfl_tensor) {
      continue;
    }
    auto& tensor_buffer_info = tensor_buffer_infos_.find(tensor_id)->second;
    if (tensor_buffer_info.tensor_buffer->HasEvent()) {
      LITERT_ASSIGN_OR_RETURN(LiteRtEventT * event,
                              tensor_buffer_info.tensor_buffer->GetEvent());
      // Wait on the CPU (returns at once if the event has signaled). If that
      // fails (e.g. unsupported event type) or times out, pass the event to the
      // HW if it supports async dispatch; otherwise, wait without a timeout,
      // which may lead to deadlocks, based on how the user code is written.
      if (WaitOnCpu(*event)) {
        continue;
      }
      if (async_dispatch_) {
        const auto& port_connections =
            io_tensors_port_connections_.find(tensor_id)->second;
        for (const auto& [node_idx, port_idx, is_input_port] :
             port_connections) {
          if (is_input_port) {
            auto invocation_context = node_invocation_contexts_[node_idx];
            (void)LiteRtDispatchAttachInputEvent(invocation_context, port_idx,
                                                 event);
          }
        }

      } else {
        LITERT_LOG(LITERT_WARNING,
                   "CPU wait for an input tensor buffer event; this could "
                   "lead to deadlock");
        event->Wait(-1);
      }
    }
  }

  // Run NPU bytecodes synchronously and in topological order.
  for (auto node_idx = 0; node_idx < node_invocation_contexts_.size();
       ++node_idx) {
    auto invocation_context = node_invocation_contexts_[node_idx];
    // Apply per-run options, if supported by the dispatch runtime.
    LiteRtOptions run_options =
        buffer_context_ ? buffer_context_->GetRunOptions() : nullptr;
    LiteRtStatus status = LiteRtDispatchInvocationContextSetOptions(
        invocation_context, run_options);
    if (status != kLiteRtStatusOk && status != kLiteRtStatusErrorUnsupported) {
      return Unexpected(
          status,
          absl::StrCat("Failed to set dispatch invocation options: ", status));
    }
    LITERT_RETURN_IF_ERROR(LiteRtDispatchInvoke(invocation_context));
  }

  return {};
}

}  // namespace litert::internal
