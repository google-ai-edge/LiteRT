// Copyright 2025 Google LLC.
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

#include "litert/vendors/google_tensor/dispatch/litert_dispatch_graph.h"

#include <cinttypes>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_google_tensor_options_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/c/litert_dispatch.h"
#if LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
#include "litert/vendors/google_tensor/dispatch/google/google_tensor_privileged_options_utils.h"
#endif  // LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
#include "litert/vendors/google_tensor/dispatch/dispatch_api_macros.h"
#include "litert/vendors/google_tensor/dispatch/dispatch_api_utils.h"
#include "litert/vendors/google_tensor/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/google_tensor/dispatch/sb_api.h"
#include "litert/vendors/google_tensor/dispatch/sb_api_features.h"

namespace gt = litert::google_tensor;

namespace {

constexpr char kPerformanceModeKey[] = "edgetpu_performance_mode";
constexpr absl::string_view kCachePolicyKey = "cache_policy";

bool IsValidPerformanceMode(LiteRtGoogleTensorOptionsPerformanceMode mode) {
  switch (mode) {
    case kLiteRtGoogleTensorOptionsPerformanceModeExtremePowerSaver:
    case kLiteRtGoogleTensorOptionsPerformanceModePowerSaver:
    case kLiteRtGoogleTensorOptionsPerformanceModeBalanced:
    case kLiteRtGoogleTensorOptionsPerformanceModeHighPerformance:
    case kLiteRtGoogleTensorOptionsPerformanceModeSustainedPerformance:
    case kLiteRtGoogleTensorOptionsPerformanceModeBurst:
      return true;
  }
  return false;
}

LiteRtStatus ToThrNodeType(LiteRtDispatchNodeType node_type,
                           ThrNodeType& thr_node_type) {
  switch (node_type) {
    case kLiteRtDispatchNodeTypeDsp:
      thr_node_type = kThrNodeTypeDsp;
      break;
    case kLiteRtDispatchNodeTypeNpu:
      thr_node_type = kThrNodeTypeNpu;
      break;
    case kLiteRtDispatchNodeTypeCpu:
      thr_node_type = kThrNodeTypeCpu;
      break;
    default:
      LITERT_LOG(LITERT_ERROR, "Invalid node type %d", node_type);
      return kLiteRtStatusErrorInvalidArgument;
  }

  return kLiteRtStatusOk;
}

}  // namespace

LiteRtStatus LiteRtDispatchGraphT::Create(
    LiteRtDispatchDeviceContext device_context, LiteRtDispatchGraph& graph) {
  GT_LOG_RETURN_IF_NULL(device_context);

  ThrGraph* thr_graph = thrGraphCreate(device_context->thr_context());
  if (thr_graph == nullptr) {
    LITERT_LOG(LITERT_ERROR, "Failed to create SB graph");
    return kLiteRtStatusErrorRuntimeFailure;
  }

  // The returned instance must be allocated with `new`, as it will be
  // deallocated via `delete` in `Destroy`.
  LiteRtDispatchGraph new_graph =
      new LiteRtDispatchGraphT(device_context, thr_graph);
  absl::Cleanup graph_cleanup = [new_graph] { new_graph->Destroy(); };

  const auto& gt_options = device_context->GetGoogleTensorOptions();
  const bool has_performance_mode =
      gt_options.has_value() && gt_options->performance_mode.has_value();

#if LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT
  LITERT_RETURN_IF_ERROR(gt::ApplyGoogleTensorPrivilegedOptionsToGraph(
      new_graph, device_context->GetGoogleTensorPrivilegedOptions(),
      /*has_performance_mode=*/has_performance_mode));
#endif  // LITERT_HAS_GOOGLE_TENSOR_PRIVILEGED_OPTIONS_SUPPORT

  // Apply Google Tensor specific options.
  if (has_performance_mode) {
    if (GoogleTensorSouthBoundFeatureSupported(
            GoogleTensorSouthBoundFeature::kPerformanceModeAnnotation)) {
      // TODO: b/520090381 - Use warning status/log macro on failure when
      // available.
      if (new_graph->AnnotateGraph(
              kPerformanceModeKey,
              std::to_string(static_cast<int>(*gt_options->performance_mode))
                  .c_str()) != kLiteRtStatusOk) {
        LITERT_LOG(LITERT_WARNING, "Failed to apply edgetpu_performance_mode.");
      }
    } else {
      LITERT_LOG(
          LITERT_WARNING,
          "Skipped applying edgetpu_performance_mode (%s) - unsupported "
          "feature on older southbound runtime version (got: %d.%d, "
          "requires: >=0.18).",
          std::to_string(static_cast<int>(*gt_options->performance_mode))
              .c_str(),
          GoogleTensorSouthBoundMajorVersion(),
          GoogleTensorSouthBoundMinorVersion());
    }
  }

  LITERT_RETURN_IF_ERROR(device_context->RegisterGraph(new_graph));
  new_graph->registered_with_device_context_ = true;

  std::move(graph_cleanup).Cancel();
  graph = new_graph;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::Destroy() {
  if (!registered_icontexts_.empty()) {
    LITERT_LOG(LITERT_ERROR,
               "Cannot destroy graph with %zu invocation contexts registered",
               registered_icontexts_.size());
    return kLiteRtStatusErrorRuntimeFailure;
  }

  if (registered_with_device_context_) {
    LITERT_RETURN_IF_ERROR(device_context_->UnregisterGraph(this));
  }

  GT_LOG_RETURN_IF_SB_ERROR(thrGraphDelete(thr_graph_),
                            "Failed to delete SB graph");

  delete this;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::AddPositionalNode(
    LiteRtDispatchNodeId node_id, LiteRtDispatchNodeType node_type) {
  ThrNodeType thr_node_type;
  LITERT_RETURN_IF_ERROR(ToThrNodeType(node_type, thr_node_type));

  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphAddSqNode(thr_graph_, gt::ToThrNodeId(node_id), thr_node_type),
      "Failed to add positional node %" PRIu64 " with type %d to SB graph",
      node_id, node_type);

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ConnectPositionalNodeInput(
    LiteRtDispatchNodeId node_id, LiteRtDispatchEdgeId edge_id) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphConnectNodeInput(thr_graph_, gt::ToThrNodeId(node_id),
                               gt::ToThrEdgeId(edge_id)),
      "Failed to connect positional node %" PRIu64 " to input edge %" PRIu64,
      node_id, edge_id);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ConnectPositionalNodeOutput(
    LiteRtDispatchNodeId node_id, LiteRtDispatchEdgeId edge_id) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphConnectNodeOutput(thr_graph_, gt::ToThrNodeId(node_id),
                                gt::ToThrEdgeId(edge_id)),
      "Failed to connect positional node %" PRIu64 " to output edge %" PRIu64,
      node_id, edge_id);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::AddIndexedNode(
    LiteRtDispatchNodeId node_id, LiteRtDispatchNodeType node_type) {
  ThrNodeType thr_node_type;
  LITERT_RETURN_IF_ERROR(ToThrNodeType(node_type, thr_node_type));

  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphAddSqNodeWithInterfaceBindingMode(
          thr_graph_, gt::ToThrNodeId(node_id), thr_node_type,
          kThrNodeInterfaceBindingModeIndexed),
      "Failed to add indexed node %" PRIu64 " with type %d to SB graph",
      node_id, node_type);

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ConnectIndexedNodeInput(
    LiteRtDispatchNodeId node_id, int input_index,
    LiteRtDispatchEdgeId edge_id) {
  GT_LOG_RETURN_IF_SB_ERROR(thrGraphConnectNodeInputWithPortIndex(
                                thr_graph_, gt::ToThrNodeId(node_id),
                                gt::ToThrEdgeId(edge_id), input_index),
                            "Failed to connect indexed node %" PRIu64
                            " to input edge %" PRIu64 " at index %d",
                            node_id, edge_id, input_index);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ConnectIndexedNodeOutput(
    LiteRtDispatchNodeId node_id, int output_index,
    LiteRtDispatchEdgeId edge_id) {
  GT_LOG_RETURN_IF_SB_ERROR(thrGraphConnectNodeOutputWithPortIndex(
                                thr_graph_, gt::ToThrNodeId(node_id),
                                gt::ToThrEdgeId(edge_id), output_index),
                            "Failed to connect indexed node %" PRIu64
                            " to output edge %" PRIu64 " at index %d",
                            node_id, edge_id, output_index);

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::AddEdge(LiteRtDispatchEdgeId edge_id) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphAddEdge(thr_graph_, gt::ToThrEdgeId(edge_id), kThrEdgeTypeTensor),
      "Failed to add edge %" PRIu64 " to SB graph", edge_id);

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ConnectGraphInput(
    int input_index, LiteRtDispatchEdgeId edge_id) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphSetInputEdge(thr_graph_, gt::ToThrEdgeId(edge_id)),
      "Failed to set input edge %" PRIu64 " on SB graph", edge_id);
  auto [it, inserted] = input_edge_ids_.insert({input_index, edge_id});
  if (!inserted) {
    LITERT_LOG(LITERT_ERROR,
               "Received duplicate connection request for graph input on "
               "position %d with edge_id %" PRIu64 ". Already connected to "
               "edge_id %" PRIu64 ".",
               input_index, edge_id, it->second);
    return kLiteRtStatusErrorInvalidArgument;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ConnectGraphOutput(
    int output_index, LiteRtDispatchEdgeId edge_id) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphSetOutputEdge(thr_graph_, gt::ToThrEdgeId(edge_id)),
      "Failed to set output edge %" PRIu64 " on SB graph", edge_id);
  auto [it, inserted] = output_edge_ids_.insert({output_index, edge_id});
  if (!inserted) {
    LITERT_LOG(LITERT_ERROR,
               "Received duplicate connection request for graph output on "
               "position %d with edge_id %" PRIu64 ". Already connected to "
               "edge_id %" PRIu64 ".",
               output_index, edge_id, it->second);
    return kLiteRtStatusErrorInvalidArgument;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::AssignNodeFunction(
    LiteRtDispatchNodeId node_id, LiteRtDispatchExecutableHandle exec_handle,
    const char* absl_nullable function_name) {
  // An empty function name represents no function name being provided, and
  // therefore we must pass `nullptr` to the call below, otherwise SB expects a
  // model with a signature - b/378913220.
  const char* valid_function_name =
      (!function_name || *function_name == '\0') ? nullptr : function_name;

  if (!device_context_->IsTfliteExecutable(exec_handle) &&
      valid_function_name != nullptr &&
      !GoogleTensorSouthBoundFeatureSupported(
          GoogleTensorSouthBoundFeature::kTachyonNamedSqFunctions)) {
    LITERT_LOG(LITERT_VERBOSE,
               "Named SQ functions are not supported, so overriding function "
               "name '%s' to ''",
               valid_function_name);
    valid_function_name = nullptr;
  }

  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphAssignSq(thr_graph_, gt::ToThrNodeId(node_id), exec_handle,
                       valid_function_name),
      "Failed to assign function '%s' from executable %" PRIu64
      " to node %" PRIu64,
      valid_function_name, exec_handle, node_id);

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::SendGraphAnnotationToSb(
    absl::string_view key, absl::string_view value) {
  const std::string key_str(key);
  const std::string value_str(value);
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphAnnotateGraph(thr_graph_, key_str.c_str(), value_str.c_str()),
      "Failed to annotate SB graph with key '%s' and value '%s'",
      key_str.c_str(), value_str.c_str());
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::AnnotateGraph(
    const char* absl_nonnull key, const char* absl_nonnull value) {
  LITERT_RETURN_IF_ERROR(SendGraphAnnotationToSb(key, value));
  baseline_annotations_[absl::string_view(key)] = value;
  applied_annotations_[absl::string_view(key)] =
      AppliedAnnotation{value, /*synced=*/true};
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ApplyAnnotationOverride(
    absl::string_view key, absl::string_view value) {
  auto it = applied_annotations_.find(key);
  if (it != applied_annotations_.end() && it->second.synced &&
      it->second.value == value) {
    return kLiteRtStatusOk;
  }
  LITERT_RETURN_IF_ERROR(SendGraphAnnotationToSb(key, value));
  if (it != applied_annotations_.end()) {
    it->second.value = std::string(value);
    it->second.synced = true;
  } else {
    applied_annotations_.emplace(
        key, AppliedAnnotation{std::string(value), /*synced=*/true});
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::RestoreAnnotationToBaseline(
    absl::string_view key, absl::string_view default_value) {
  if (std::optional<absl::string_view> baseline = GetBaselineAnnotation(key);
      baseline.has_value()) {
    return ApplyAnnotationOverride(key, *baseline);
  }
  // Only restore `default_value` if a prior override succeeded on SouthBound;
  // on runtimes where the annotation is unsupported, `applied_annotations_`
  // never records `key` so this remains a no-op.
  if (GetAppliedAnnotation(key).has_value()) {
    return ApplyAnnotationOverride(key, default_value);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::ApplyPerformanceModeOverride(
    std::optional<LiteRtGoogleTensorOptionsPerformanceMode> performance_mode) {
  if (!performance_mode.has_value()) {
    constexpr int kDefaultPerformanceMode =
        static_cast<int>(kLiteRtGoogleTensorOptionsPerformanceModeBalanced);
    return RestoreAnnotationToBaseline(
        kPerformanceModeKey, std::to_string(kDefaultPerformanceMode));
  }

  if (!IsValidPerformanceMode(*performance_mode)) {
    LITERT_LOG(LITERT_ERROR, "Invalid GoogleTensor performance_mode: %d",
               static_cast<int>(*performance_mode));
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int mode_val = static_cast<int>(*performance_mode);
  if (!GoogleTensorSouthBoundFeatureSupported(
          GoogleTensorSouthBoundFeature::kPerformanceModeAnnotation)) {
    LITERT_LOG(LITERT_WARNING,
               "Skipped applying per-invocation edgetpu_performance_mode (%d): "
               "not supported by the SouthBound runtime; try a newer "
               "SouthBound runtime version.",
               mode_val);
    return kLiteRtStatusErrorUnsupported;
  }
  return ApplyAnnotationOverride(kPerformanceModeKey, std::to_string(mode_val));
}

LiteRtStatus LiteRtDispatchGraphT::AnnotateNode(
    LiteRtDispatchNodeId node_id, const char* absl_nonnull key,
    const char* absl_nonnull value) {
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphAnnotateNode(thr_graph_, gt::ToThrNodeId(node_id), key, value),
      "Failed to annotate node %" PRIu64 " with key '%s' and value '%s'",
      node_id, key, value);

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::AnnotateEdge(
    LiteRtDispatchEdgeId edge_id, const char* absl_nonnull key,
    const char* absl_nonnull value) {
  GT_LOG_RETURN_IF_NULL(key);
  GT_LOG_RETURN_IF_NULL(value);
  GT_LOG_RETURN_IF_SB_ERROR(
      thrGraphAnnotateEdge(thr_graph_, gt::ToThrEdgeId(edge_id), key, value),
      "Failed to annotate edge %" PRIu64 " with key '%s' and value '%s'",
      edge_id, key, value);
  // External graph builders (`LiteRtDispatchAnnotateEdge`) and
  // `AnnotateCoherencyEdges` pass "cache_policy" through `AnnotateEdge`, so
  // intercept it here to keep `edge_cache_policies_` in sync with Southbound.
  if (absl::string_view(key) == kCachePolicyKey) {
    const absl::string_view policy(value);
    if (policy == "coherent") {
      edge_cache_policies_[edge_id] = EdgeCachePolicy::kCoherent;
    } else if (policy == "default") {
      edge_cache_policies_[edge_id] = EdgeCachePolicy::kDefault;
    } else {
      edge_cache_policies_[edge_id] = EdgeCachePolicy::kDisableCmo;
    }
  }

  return kLiteRtStatusOk;
}

bool LiteRtDispatchGraphT::IsEdgeCoherent(LiteRtDispatchEdgeId edge_id) const {
  if (auto iter = edge_cache_policies_.find(edge_id);
      iter != edge_cache_policies_.end()) {
    return iter->second == EdgeCachePolicy::kCoherent;
  }
  return false;
}

LiteRtStatus LiteRtDispatchGraphT::IsInputCoherent(int input_index,
                                                   bool& is_coherent) const {
  LiteRtDispatchEdgeId edge_id;
  LITERT_RETURN_IF_ERROR(GetInputEdgeId(input_index, edge_id));
  is_coherent = IsEdgeCoherent(edge_id);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::IsOutputCoherent(int output_index,
                                                    bool& is_coherent) const {
  LiteRtDispatchEdgeId edge_id;
  LITERT_RETURN_IF_ERROR(GetOutputEdgeId(output_index, edge_id));
  is_coherent = IsEdgeCoherent(edge_id);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::RegisterInvocationContext(
    LiteRtDispatchInvocationContext icontext) {
  if (auto [_, inserted] = registered_icontexts_.insert(icontext); !inserted) {
    LITERT_LOG(LITERT_ERROR, "Invocation context 0x%p is already registered",
               icontext);
    return kLiteRtStatusErrorInvalidArgument;
  }
  // New sibling executors inherit the frozen compile-time Program directives
  // rather than runtime overrides pushed to existing contexts. Invalidate the
  // sync flag so the next override/restore re-pushes to SouthBound.
  for (auto& [_, state] : applied_annotations_) {
    state.synced = false;
  }

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDispatchGraphT::UnregisterInvocationContext(
    LiteRtDispatchInvocationContext icontext) {
  if (registered_icontexts_.erase(icontext) == 0) {
    LITERT_LOG(LITERT_ERROR,
               "Invocation context 0x%p was not previously registered",
               icontext);
    return kLiteRtStatusErrorInvalidArgument;
  }

  return kLiteRtStatusOk;
}
