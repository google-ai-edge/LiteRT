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

#include "litert/vendors/google_tensor/dispatch/litert_dispatch_invocation_context.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_event_type.h"
#include "litert/c/options/litert_google_tensor_options.h"
#include "litert/c/options/litert_google_tensor_options_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/c/litert_dispatch.h"
#if LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
#include "litert/c/options/google/litert_google_tensor_privileged_options_type.h"
#include "litert/vendors/google_tensor/dispatch/google/google_tensor_privileged_options_utils.h"
#endif  // LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
#include "litert/vendors/google_tensor/dispatch/dispatch_api_config.h"
#include "litert/vendors/google_tensor/dispatch/dispatch_api_macros.h"
#include "litert/vendors/google_tensor/dispatch/dispatch_api_utils.h"
#include "litert/vendors/google_tensor/dispatch/google_tensor_buffer.h"
#include "litert/vendors/google_tensor/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/google_tensor/dispatch/litert_dispatch_graph.h"
#include "litert/vendors/google_tensor/dispatch/litert_dispatch_metrics.h"
#include "litert/vendors/google_tensor/dispatch/sb_api.h"

namespace gt = litert::google_tensor;

namespace {

// On Android platforms, a sync fence fd is expected to be a dma-fence fd. On
// other Linux platforms, it is expected to be an eventfd.
constexpr ThrFenceType DefaultInputSyncFenceType() {
#if defined(__ANDROID__)
  return kThrFenceTypeDma;
#else
  return kThrFenceTypeEventFd;
#endif
}

// On Android platforms, a custom event fence fd is expected to be a
// vendor-preferred (IIF) fence fd. On other Linux platforms, output fences are
// backed by eventfds, so input custom fences are registered as eventfds.
constexpr ThrFenceType DefaultInputCustomFenceType() {
#if defined(__ANDROID__)
  return kThrFenceTypeVendorPreferred;
#else
  return kThrFenceTypeEventFd;
#endif
}

int PollFenceFd(int fd, int64_t timeout_in_ms, int16_t* revents = nullptr) {
  pollfd fds = {.fd = fd, .events = POLLIN};
  int ret;
  do {
    ret = poll(&fds, 1, timeout_in_ms);
  } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
  if (revents != nullptr) {
    *revents = fds.revents;
  }
  return ret;
}

// Custom LiteRT event backed by an owned vendor-preferred fence fd.
class GoogleTensorVendorPreferredCustomEvent : public LiteRtCustomEventT {
 public:
  explicit GoogleTensorVendorPreferredCustomEvent(int fd) : fd_(fd) {
    Retain = [](LiteRtCustomEvent event) {
      if (event != nullptr) {
        static_cast<GoogleTensorVendorPreferredCustomEvent*>(event)
            ->ref_count_.fetch_add(1, std::memory_order_relaxed);
      }
    };
    Release = [](LiteRtCustomEvent event) {
      auto* self = static_cast<GoogleTensorVendorPreferredCustomEvent*>(event);
      if (self != nullptr &&
          self->ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete self;
      }
    };
    Wait = [](LiteRtCustomEvent event, int64_t timeout_in_ms) {
      auto* self = static_cast<GoogleTensorVendorPreferredCustomEvent*>(event);
      if (self == nullptr || self->fd_ < 0) return;
      int ret = PollFenceFd(self->fd_, timeout_in_ms);
      if (ret == 0) {
        LITERT_LOG(LITERT_WARNING, "Timeout expired: %" PRId64 " ms on fd %d",
                   timeout_in_ms, self->fd_);
      } else if (ret < 0) {
        LITERT_LOG(LITERT_ERROR,
                   "Failed to wait on vendor-preferred fence fd %d: %s",
                   self->fd_, strerror(errno));
      }
    };
    IsSignaled = [](LiteRtCustomEvent event) -> int {
      auto* self = static_cast<GoogleTensorVendorPreferredCustomEvent*>(event);
      int16_t revents = 0;
      return (self != nullptr && self->fd_ >= 0 &&
              PollFenceFd(self->fd_, /*timeout_in_ms=*/0, &revents) == 1 &&
              (revents & (POLLERR | POLLNVAL)) == 0)
                 ? 1
                 : 0;
    };
    GetNative = [](LiteRtCustomEvent event) -> void* {
      auto* self = static_cast<GoogleTensorVendorPreferredCustomEvent*>(event);
      return self != nullptr ? &self->fd_ : nullptr;
    };
  }

  ~GoogleTensorVendorPreferredCustomEvent() {
    if (fd_ >= 0) {
      close(fd_);
    }
  }

 private:
  std::atomic<int> ref_count_{1};
  int fd_ = -1;
};

LiteRtStatus CreateCustomEventFromFd(
    const LiteRtRuntimeContext* runtime_context, int fd,
    LiteRtEvent* out_event) {
  auto* custom_event = new GoogleTensorVendorPreferredCustomEvent(fd);
  absl::Cleanup release_custom_event = [custom_event] {
    custom_event->Release(custom_event);
  };
  LITERT_RETURN_IF_ERROR(runtime_context->create_managed_event(
      /*env=*/nullptr, LiteRtEventTypeCustom, out_event));
  return runtime_context->set_custom_event(*out_event, custom_event);
}

LiteRtStatus ParsePerformanceModeOptions(
    const LiteRtRuntimeContext* absl_nullable runtime_context,
    absl_nullable LiteRtOptions options,
    std::optional<LiteRtGoogleTensorOptionsPerformanceMode>& out_mode) {
  out_mode = std::nullopt;
  if (options == nullptr) {
    return kLiteRtStatusOk;
  }
  GT_LOG_RETURN_IF_NULL(runtime_context);
  GT_LOG_RETURN_IF_NULL(runtime_context->get_opaque_options);
  GT_LOG_RETURN_IF_NULL(runtime_context->find_opaque_options_data);
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_opaque_options(options, &opaque_opts));
  if (opaque_opts == nullptr) {
    return kLiteRtStatusOk;
  }
  void* payload = nullptr;
  const LiteRtStatus find_status = runtime_context->find_opaque_options_data(
      opaque_opts, LrtGoogleTensorOptionsGetIdentifier(), &payload);
  if (find_status == kLiteRtStatusErrorNotFound) {
    return kLiteRtStatusOk;
  }
  LITERT_RETURN_IF_ERROR(find_status);
  if (payload == nullptr) {
    return kLiteRtStatusOk;
  }
  LrtGoogleTensorOptions gt_options = nullptr;
  LITERT_RETURN_IF_ERROR(LrtCreateGoogleTensorOptionsFromToml(
      static_cast<const char*>(payload), &gt_options));
  absl::Cleanup deleter = [gt_options] {
    LrtDestroyGoogleTensorOptions(gt_options);
  };
  LiteRtGoogleTensorOptionsPerformanceMode mode;
  if (LrtGoogleTensorOptionsGetPerformanceMode(gt_options, &mode) ==
      kLiteRtStatusOk) {
    out_mode = mode;
  }
  return kLiteRtStatusOk;
}

}  // namespace

LiteRtStatus LiteRtDispatchInvocationContextT::CreateFromBytecode(
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer& exec_bytecode_buffer,
    const char* absl_nullable function_name, int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext& invocation_context) {
  GT_LOG_RETURN_IF_NULL(device_context);

  LiteRtDispatchExecutableHandle exec_handle;
  LITERT_RETURN_IF_ERROR(device_context->LoadExecutable(
      exec_type, exec_bytecode_buffer, exec_handle));
  absl::Cleanup exec_cleanup = [device_context, exec_handle] {
    device_context->UnloadExecutable(exec_handle);
  };

  LiteRtDispatchGraph graph;
  LITERT_RETURN_IF_ERROR(LiteRtDispatchGraphT::Create(device_context, graph));
  absl::Cleanup graph_cleanup = [graph] { graph->Destroy(); };

  LiteRtDispatchNodeId node_id = 0;
  LiteRtDispatchNodeType node_type;
  switch (exec_type) {
    case kLiteRtDispatchExecutableTypeDspLibrary:
      node_type = kLiteRtDispatchNodeTypeDsp;
      break;
    case kLiteRtDispatchExecutableTypeMlModel:
      node_type = kLiteRtDispatchNodeTypeNpu;
      break;
    case kLiteRtDispatchExecutableTypeTfliteModel:
      node_type = kLiteRtDispatchNodeTypeCpu;
      break;
    default:
      LITERT_LOG(LITERT_ERROR, "Invalid executable type %d", exec_type);
      return kLiteRtStatusErrorInvalidArgument;
  }

  // The positional node connection API is used here so that this path remains
  // compatible with older SouthBound versions. As a result, support for the
  // basic Dispatch API can still be advertised in the presence of an old
  // SouthBound version.
  LITERT_RETURN_IF_ERROR(graph->AddPositionalNode(node_id, node_type));
  LITERT_RETURN_IF_ERROR(
      graph->AssignNodeFunction(node_id, exec_handle, function_name));

  LiteRtDispatchEdgeId next_edge_id = 0;
  for (int input_index = 0; input_index < num_inputs; ++input_index) {
    LiteRtDispatchEdgeId edge_id = next_edge_id++;

    LITERT_RETURN_IF_ERROR(graph->AddEdge(edge_id));
    LITERT_RETURN_IF_ERROR(graph->ConnectPositionalNodeInput(node_id, edge_id));
    LITERT_RETURN_IF_ERROR(graph->ConnectGraphInput(input_index, edge_id));
  }

  for (int output_index = 0; output_index < num_outputs; ++output_index) {
    LiteRtDispatchEdgeId edge_id = next_edge_id++;

    LITERT_RETURN_IF_ERROR(graph->AddEdge(edge_id));
    LITERT_RETURN_IF_ERROR(
        graph->ConnectPositionalNodeOutput(node_id, edge_id));
    LITERT_RETURN_IF_ERROR(graph->ConnectGraphOutput(output_index, edge_id));
  }

  LITERT_RETURN_IF_ERROR(gt::AnnotateCoherencyEdges(
      device_context, function_name, num_inputs, num_outputs, graph));

  LITERT_RETURN_IF_ERROR(
      CreateFromGraph(device_context, exec_handle, graph, invocation_context));

  std::move(graph_cleanup).Cancel();
  std::move(exec_cleanup).Cancel();

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::CreateFromGraph(
    LiteRtDispatchDeviceContext device_context,
    std::optional<LiteRtDispatchExecutableHandle> exec_handle,
    LiteRtDispatchGraph graph,
    LiteRtDispatchInvocationContext& invocation_context) {
  GT_LOG_RETURN_IF_NULL(device_context);
  GT_LOG_RETURN_IF_NULL(graph);

  ThrInvocationContext* thr_invocation_context = thrInvocationContextGet(
      graph->thr_graph(), device_context->thr_context());
  if (thr_invocation_context == nullptr) {
    LITERT_LOG(LITERT_ERROR, "Failed to get SB invocation context");
    return kLiteRtStatusErrorRuntimeFailure;
  }

  // The returned instance must be allocated with `new`, as it will be
  // deallocated via `delete` in `Destroy`.
  invocation_context = new LiteRtDispatchInvocationContextT(
      device_context, exec_handle, graph, thr_invocation_context);
  absl::Cleanup invocation_context_cleanup = [invocation_context] {
    invocation_context->Destroy();
  };

  if (!exec_handle.has_value()) {
    // In this case, the invocation context does not own the graph, and thus
    // must be registered with the graph to ensure that the graph remains alive
    // until after the invocation context is destroyed.
    LITERT_RETURN_IF_ERROR(
        graph->RegisterInvocationContext(invocation_context));
    invocation_context->registered_with_graph_ = true;
  }

  std::move(invocation_context_cleanup).Cancel();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::Destroy() {
  LITERT_RETURN_IF_ERROR(DetachAndUnregisterInFences());

  GT_LOG_RETURN_IF_SB_ERROR(
      thrInvocationContextDelete(graph_->thr_graph(), thr_invocation_context_),
      "Failed to delete SB invocation context");

  if (exec_handle_.has_value()) {
    // In this case, the invocation context owns the graph.
    LITERT_RETURN_IF_ERROR(graph_->Destroy());
    LITERT_RETURN_IF_ERROR(device_context_->UnloadExecutable(*exec_handle_));
  } else if (registered_with_graph_) {
    LITERT_RETURN_IF_ERROR(graph_->UnregisterInvocationContext(this));
  }

  delete this;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::AttachBufferToEdge(
    LiteRtDispatchEdgeId edge_id, LiteRtTensorBufferHandle tensor_buffer_handle,
    const char* absl_nonnull direction) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrInvocationContextAttachBuffer(
          thr_invocation_context_, device_context_->thr_context(),
          gt::ToThrEdgeId(edge_id), tensor_buffer_handle),
      "Failed to attach tensor buffer %" PRIu64 " to %s edge %" PRIu64,
      tensor_buffer_handle, direction, edge_id);

  if (std::shared_ptr<gt::GoogleTensorBufferCoherencyState> state =
          device_context_->GetGoogleTensorBufferState(tensor_buffer_handle);
      state != nullptr) {
    attached_edge_buffers_.insert_or_assign(edge_id, std::move(state));
  } else {
    attached_edge_buffers_.erase(edge_id);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::DetachBufferFromEdge(
    LiteRtDispatchEdgeId edge_id, LiteRtTensorBufferHandle tensor_buffer_handle,
    const char* absl_nonnull direction) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrInvocationContextDetachBuffer(
          thr_invocation_context_, device_context_->thr_context(),
          gt::ToThrEdgeId(edge_id), tensor_buffer_handle),
      "Failed to detach tensor buffer %" PRIu64 " from %s edge %" PRIu64,
      tensor_buffer_handle, direction, edge_id);

  attached_edge_buffers_.erase(edge_id);
  return kLiteRtStatusOk;
}

litert::Expected<std::vector<gt::GoogleTensorExecutionGuard>>
LiteRtDispatchInvocationContextT::PrepareGoogleTensorBuffersForInvoke() {
  std::vector<gt::GoogleTensorExecutionGuard> guards;
  if (attached_edge_buffers_.empty()) {
    return guards;
  }

  // Resolve desired coherency per unique buffer across all currently attached
  // edges and reject opposite-coherency bindings within the same invocation.
  absl::flat_hash_map<std::shared_ptr<gt::GoogleTensorBufferCoherencyState>,
                      bool>
      buffer_policies;
  buffer_policies.reserve(attached_edge_buffers_.size());
  for (const auto& [edge_id, state] : attached_edge_buffers_) {
    const bool is_coherent = graph_->IsEdgeCoherent(edge_id);
    auto [it, inserted] = buffer_policies.try_emplace(state, is_coherent);
    if (!inserted && it->second != is_coherent) {
      LITERT_LOG(LITERT_ERROR,
                 "Cannot bind GoogleTensor DMA-BUF fd %d simultaneously to "
                 "both coherent and non-coherent edges",
                 gt::GetGoogleTensorBufferStateFd(state));
      return litert::Unexpected(kLiteRtStatusErrorInvalidArgument);
    }
  }

  guards.reserve(buffer_policies.size());
  for (const auto& [state, is_coherent] : buffer_policies) {
    LITERT_ASSIGN_OR_RETURN(
        gt::GoogleTensorExecutionGuard guard,
        gt::GoogleTensorExecutionGuard::Acquire(state, is_coherent));
    guards.push_back(std::move(guard));
  }
  return guards;
}

LiteRtStatus LiteRtDispatchInvocationContextT::AttachInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  LiteRtDispatchEdgeId edge_id;
  LITERT_RETURN_IF_ERROR(graph_->GetInputEdgeId(graph_input_index, edge_id));
  return AttachBufferToEdge(edge_id, tensor_buffer_handle, "input");
}

LiteRtStatus LiteRtDispatchInvocationContextT::AttachOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  LiteRtDispatchEdgeId edge_id;
  LITERT_RETURN_IF_ERROR(graph_->GetOutputEdgeId(graph_output_index, edge_id));
  return AttachBufferToEdge(edge_id, tensor_buffer_handle, "output");
}

LiteRtStatus LiteRtDispatchInvocationContextT::DetachInput(
    int graph_input_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  LiteRtDispatchEdgeId edge_id;
  LITERT_RETURN_IF_ERROR(graph_->GetInputEdgeId(graph_input_index, edge_id));
  return DetachBufferFromEdge(edge_id, tensor_buffer_handle, "input");
}

LiteRtStatus LiteRtDispatchInvocationContextT::DetachOutput(
    int graph_output_index, LiteRtTensorBufferHandle tensor_buffer_handle) {
  LiteRtDispatchEdgeId edge_id;
  LITERT_RETURN_IF_ERROR(graph_->GetOutputEdgeId(graph_output_index, edge_id));
  return DetachBufferFromEdge(edge_id, tensor_buffer_handle, "output");
}

LiteRtStatus LiteRtDispatchInvocationContextT::SetRunOptions(
    LiteRtOptions run_options) {
  std::optional<LiteRtGoogleTensorOptionsPerformanceMode> run_performance_mode;
  LITERT_RETURN_IF_ERROR(ParsePerformanceModeOptions(
      device_context_->runtime_context(), run_options, run_performance_mode));

#if LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
  // Parse per-invocation privileged options from `run_options` (using
  // `runtime_context()` only for opaque-option lookup callbacks), distinct from
  // session-level privileged options set on `device_context_` at creation.
  std::optional<LrtGoogleTensorPrivilegedOptionsT> run_privileged_options;
  LITERT_RETURN_IF_ERROR(gt::ParseGoogleTensorPrivilegedOptions(
      device_context_->runtime_context(), run_options, run_privileged_options));

  const bool device_context_is_privileged =
      device_context_->GetGoogleTensorPrivilegedOptions().has_value();
  if (run_privileged_options.has_value() && !device_context_is_privileged) {
    LITERT_LOG(LITERT_ERROR,
               "GoogleTensorPrivilegedOptions requires a privileged device "
               "context");
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (device_context_is_privileged) {
    LITERT_RETURN_IF_ERROR(gt::ValidateGoogleTensorRunPowerControlMode(
        graph_, run_performance_mode.has_value(), run_privileged_options));
    LITERT_RETURN_IF_ERROR(gt::ApplyGoogleTensorPrivilegedOptionsOverride(
        graph_, run_privileged_options));
    const LiteRtStatus perf_status =
        graph_->ApplyPerformanceModeOverride(run_performance_mode);
    if (perf_status != kLiteRtStatusOk) {
      (void)gt::ApplyGoogleTensorPrivilegedOptionsOverride(
          graph_, privileged_options_override_);
      return perf_status;
    }
    privileged_options_override_ = std::move(run_privileged_options);
    performance_mode_override_ = run_performance_mode;
    return kLiteRtStatusOk;
  }
#endif  // LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT

  LITERT_RETURN_IF_ERROR(
      graph_->ApplyPerformanceModeOverride(run_performance_mode));
  performance_mode_override_ = run_performance_mode;
  return kLiteRtStatusOk;
}

LiteRtStatus
LiteRtDispatchInvocationContextT::SyncGraphWithInvocationOptions() {
#if LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
  if (device_context_->GetGoogleTensorPrivilegedOptions().has_value()) {
    LITERT_RETURN_IF_ERROR(gt::ApplyGoogleTensorPrivilegedOptionsOverride(
        graph_, privileged_options_override_));
  }
#endif  // LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
  return graph_->ApplyPerformanceModeOverride(performance_mode_override_);
}

LiteRtStatus LiteRtDispatchInvocationContextT::Invoke() {
  LITERT_RETURN_IF_ERROR(SyncGraphWithInvocationOptions());

  LITERT_ASSIGN_OR_RETURN(
      std::vector<gt::GoogleTensorExecutionGuard> gt_buffer_guards,
      PrepareGoogleTensorBuffersForInvoke());

  GT_LOG_RETURN_IF_SB_ERROR(
      thrInvocationContextPrepareForInvoke(thr_invocation_context_,
                                           /*create_output_sync_fence=*/false),
      "Failed to prepare SB invocation context for invoke");

  GT_LOG_RETURN_IF_SB_ERROR(
      thrInvocationContextInvokeOnce(thr_invocation_context_),
      "Failed to invoke SB invocation context");

  LITERT_RETURN_IF_ERROR(DetachAndUnregisterInFences());

  GT_LOG_RETURN_IF_SB_ERROR(thrInvocationContextWait(thr_invocation_context_),
                            "Failed to wait for SB invocation context");

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::AttachInputEvent(
    int graph_input_index, LiteRtEvent input_event) {
  LiteRtEventType type;
  LITERT_RETURN_IF_ERROR(
      device_context_->runtime_context()->get_event_event_type(input_event,
                                                               &type));
  int sync_fence_fd = -1;
  ThrFenceType thr_fence_type;
  if (type == LiteRtEventTypeSyncFenceFd) {
    // This API does not return a duped fd, so `sync_fence_fd` must not be
    // closed.
    LITERT_RETURN_IF_ERROR(
        device_context_->runtime_context()->get_event_sync_fence_fd(
            input_event, &sync_fence_fd));

    thr_fence_type = DefaultInputSyncFenceType();
  } else if (type == LiteRtEventTypeCustom) {
    LiteRtCustomEvent custom_event = nullptr;
    LITERT_RETURN_IF_ERROR(device_context_->runtime_context()->get_custom_event(
        input_event, &custom_event));
    GT_LOG_RETURN_IF_NULL(custom_event);
    GT_LOG_RETURN_IF_NULL(custom_event->GetNative);
    void* native = custom_event->GetNative(custom_event);
    GT_LOG_RETURN_IF_NULL(native);
    sync_fence_fd = *static_cast<const int*>(native);
    if (sync_fence_fd < 0) {
      LITERT_LOG(LITERT_ERROR, "Invalid custom event fence fd %d",
                 sync_fence_fd);
      return kLiteRtStatusErrorInvalidArgument;
    }
    thr_fence_type = DefaultInputCustomFenceType();
  } else {
    LITERT_LOG(LITERT_ERROR,
               "Attaching input event with type %d is not supported", type);
    return kLiteRtStatusErrorUnsupported;
  }

  LiteRtDispatchEdgeId edge_id;
  LITERT_RETURN_IF_ERROR(graph_->GetInputEdgeId(graph_input_index, edge_id));

  ThrFenceHandle thr_fence_handle;
  GT_LOG_RETURN_IF_SB_ERROR(
      thrRegisterFence(device_context_->thr_context(), thr_fence_type,
                       sync_fence_fd, &thr_fence_handle),
      "Failed to register fence fd %d of type %d with SB", sync_fence_fd,
      thr_fence_type);
  absl::Cleanup thr_fence_handle_cleanup = [this, thr_fence_handle]() {
    thrUnregisterFence(device_context_->thr_context(), thr_fence_handle);
  };

  GT_LOG_RETURN_IF_SB_ERROR(
      thrInvocationContextAttachInputBufferFence(
          thr_invocation_context_, gt::ToThrEdgeId(edge_id), thr_fence_handle),
      "Failed to attach SB fence %" PRIu64 " to input edge %" PRIu64,
      thr_fence_handle, edge_id);

  in_fences_.insert_or_assign(edge_id, thr_fence_handle);

  std::move(thr_fence_handle_cleanup).Cancel();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::InvokeAsync(
    absl::Span<LiteRtEvent> output_events) {
  if (output_events.size() != graph_->NumOutputEdges()) {
    LITERT_LOG(LITERT_ERROR,
               "Graph has %zu outputs but %zu output events were provided",
               graph_->NumOutputEdges(), output_events.size());
    return kLiteRtStatusErrorInvalidArgument;
  }

  LITERT_RETURN_IF_ERROR(SyncGraphWithInvocationOptions());

  LITERT_ASSIGN_OR_RETURN(
      std::vector<gt::GoogleTensorExecutionGuard> gt_buffer_guards,
      PrepareGoogleTensorBuffersForInvoke());

  bool use_vendor_preferred_fence = false;
#if LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
  use_vendor_preferred_fence = gt::ShouldUseVendorPreferredFence(
      device_context_, privileged_options_override_);
#endif  // LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
  if (use_vendor_preferred_fence) {
    if (!vendor_preferred_fence_supported_) {
      use_vendor_preferred_fence = false;
    } else if (thrInvocationContextPrepareForInvoke2(
                   thr_invocation_context_, kThrFenceTypeVendorPreferred) !=
               kThrStatusSuccess) {
      LITERT_LOG(LITERT_WARNING,
                 "Vendor-preferred fence is not supported on this device; "
                 "falling back to DMA fence");
      vendor_preferred_fence_supported_ = false;
      use_vendor_preferred_fence = false;
    }
  }
  if (!use_vendor_preferred_fence) {
    GT_LOG_RETURN_IF_SB_ERROR(
        thrInvocationContextPrepareForInvoke2(thr_invocation_context_,
                                              kThrFenceTypeDma),
        "Failed to prepare SB invocation context with out-fence type %d",
        kThrFenceTypeDma);
  }

  GT_LOG_RETURN_IF_SB_ERROR(
      thrInvocationContextInvokeOnce(thr_invocation_context_),
      "Failed to invoke SB invocation context");

  // Once `thrInvocationContextInvokeOnce` succeeds, device execution is in
  // flight. If an error occurs (or no output fences exist) before deferring
  // `gt_buffer_guards` to output completion fences, wait before releasing them
  // so buffer coherency state cannot transition mid-flight.
  absl::Cleanup wait_on_early_exit = [this,
                                      has_guards = !gt_buffer_guards.empty()] {
    if (has_guards) {
      thrInvocationContextWait(thr_invocation_context_);
    }
  };

  LITERT_RETURN_IF_ERROR(DetachAndUnregisterInFences());

  std::vector<int> completion_fence_fds;
  if (!gt_buffer_guards.empty()) {
    completion_fence_fds.reserve(output_events.size());
  }
  absl::Cleanup close_completion_fds = [&completion_fence_fds] {
    for (int fd : completion_fence_fds) {
      if (fd >= 0) {
        close(fd);
      }
    }
  };

  for (int graph_output_index = 0; graph_output_index < output_events.size();
       graph_output_index++) {
    LiteRtDispatchEdgeId edge_id;
    LITERT_RETURN_IF_ERROR(
        graph_->GetOutputEdgeId(graph_output_index, edge_id));

    ThrFenceHandle thr_fence_handle;
    GT_LOG_RETURN_IF_SB_ERROR(thrInvocationContextGetOutputBufferFence(
                                  thr_invocation_context_,
                                  gt::ToThrEdgeId(edge_id), &thr_fence_handle),
                              "Failed to get output fence for edge %" PRIu64,
                              edge_id);
    absl::Cleanup thr_fence_handle_cleanup = [this, thr_fence_handle]() {
      thrUnregisterFence(device_context_->thr_context(), thr_fence_handle);
    };

    int sync_fence_fd;
    // This API returns a duped fd, so `sync_fence_fd` must be closed.
    GT_LOG_RETURN_IF_SB_ERROR(
        thrFenceGetDupFd(device_context_->thr_context(), thr_fence_handle,
                         &sync_fence_fd),
        "Failed to dup fd of SB fence %" PRIu64, thr_fence_handle);
    absl::Cleanup sync_fence_fd_cleanup = [sync_fence_fd]() {
      close(sync_fence_fd);
    };

    if (!gt_buffer_guards.empty() && sync_fence_fd >= 0) {
      const int tracked_fd = fcntl(sync_fence_fd, F_DUPFD_CLOEXEC, 0);
      if (tracked_fd < 0) {
        LITERT_LOG(LITERT_ERROR, "Failed to duplicate output fence fd %d: %s",
                   sync_fence_fd, strerror(errno));
        return kLiteRtStatusErrorRuntimeFailure;
      }
      completion_fence_fds.push_back(tracked_fd);
    }

    if (use_vendor_preferred_fence) {
      std::move(sync_fence_fd_cleanup).Cancel();
      LITERT_RETURN_IF_ERROR(CreateCustomEventFromFd(
          device_context_->runtime_context(), sync_fence_fd,
          &output_events[graph_output_index]));
    } else {
      // `owns_fd=true` so that `sync_fence_fd` is closed when the event is
      // destroyed.
      LITERT_RETURN_IF_ERROR(
          device_context_->runtime_context()->create_event_from_sync_fence_fd(
              /*env=*/nullptr, sync_fence_fd, /*owns_fd=*/true,
              &output_events[graph_output_index]));
      std::move(sync_fence_fd_cleanup).Cancel();
    }

    std::move(thr_fence_handle_cleanup).Cancel();
    GT_LOG_RETURN_IF_SB_ERROR(
        thrUnregisterFence(device_context_->thr_context(), thr_fence_handle),
        "Failed to unregister output SB fence %" PRIu64, thr_fence_handle);
  }

  if (!gt_buffer_guards.empty()) {
    if (!completion_fence_fds.empty()) {
      std::move(close_completion_fds).Cancel();
      auto completion_fence = std::make_shared<gt::GoogleTensorCompletionFence>(
          std::move(completion_fence_fds));
      for (gt::GoogleTensorExecutionGuard& guard : gt_buffer_guards) {
        guard.DeferReleaseUntilSignaled(completion_fence);
      }
      std::move(wait_on_early_exit).Cancel();
    }
  } else {
    std::move(wait_on_early_exit).Cancel();
  }

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::StartMetricsCollection(
    int detail_level) {
  GT_LOG_RETURN_IF_SB_ERROR(thrInvocationContextStartMetricsCollection(
                                thr_invocation_context_, detail_level),
                            "Failed to start SB metrics collection");

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::StopMetricsCollection(
    LiteRtDispatchMetrics& metrics) {
  ThrInvocationMetrics thr_metrics{
      .version = kThrInvocationMetricsStructVersion,
  };

  GT_LOG_RETURN_IF_SB_ERROR(thrInvocationContextStopMetricsCollection(
                                thr_invocation_context_, &thr_metrics),
                            "Failed to stop SB metrics collection");

  metrics = new LiteRtDispatchMetricsT(thr_metrics);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchInvocationContextT::DetachAndUnregisterInFences() {
  while (!in_fences_.empty()) {
    auto iter = in_fences_.begin();
    LiteRtDispatchEdgeId edge_id = iter->first;
    ThrFenceHandle thr_fence_handle = iter->second;

    GT_LOG_RETURN_IF_SB_ERROR(
        thrInvocationContextDetachInputBufferFence(thr_invocation_context_,
                                                   gt::ToThrEdgeId(edge_id),
                                                   thr_fence_handle),
        "Failed to detach input SB fence %" PRIu64 " from edge %" PRIu64,
        thr_fence_handle, edge_id);

    GT_LOG_RETURN_IF_SB_ERROR(
        thrUnregisterFence(device_context_->thr_context(), thr_fence_handle),
        "Failed to unregister input SB fence %" PRIu64, thr_fence_handle);

    in_fences_.erase(iter);
  }

  return kLiteRtStatusOk;
}
