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

#ifndef ODML_LITERT_LITERT_VENDORS_GOOGLE_TENSOR_DISPATCH_LITERT_DISPATCH_GRAPH_H_
#define ODML_LITERT_LITERT_VENDORS_GOOGLE_TENSOR_DISPATCH_LITERT_DISPATCH_GRAPH_H_

#include <cstddef>
#include <optional>
#include <string>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_google_tensor_options_type.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/google_tensor/dispatch/sb_api.h"

// This class is thread-compatible. All invocation contexts sharing a graph must
// be externally serialized across `SetRunOptions`, `Invoke`, `InvokeAsync`, and
// context creation/destruction, since per-invocation option updates mutate
// shared graph annotation state and SouthBound graph attributes across sibling
// contexts.
class LiteRtDispatchGraphT {
 public:
  static LiteRtStatus Create(LiteRtDispatchDeviceContext device_context,
                             LiteRtDispatchGraph& graph);

  LiteRtStatus Destroy();

  // To remain compatible with older SouthBound versions, this class exposes
  // both positional and indexed node connection APIs.
  //
  // The APIs cannot be "mixed and matched", and therefore a call sequence such
  // as the following will produce an error:
  //
  // ```
  // LiteRtDispatchNodeId node_id = 0;
  // graph->AddPositionalNode(node_id, ...);
  // graph->ConnectIndexedNodeInput(node_id, ...);
  // ```

  // The positional node connection API.
  LiteRtStatus AddPositionalNode(LiteRtDispatchNodeId node_id,
                                 LiteRtDispatchNodeType node_type);

  LiteRtStatus ConnectPositionalNodeInput(LiteRtDispatchNodeId node_id,
                                          LiteRtDispatchEdgeId edge_id);

  LiteRtStatus ConnectPositionalNodeOutput(LiteRtDispatchNodeId node_id,
                                           LiteRtDispatchEdgeId edge_id);

  // The indexed node connection API.
  LiteRtStatus AddIndexedNode(LiteRtDispatchNodeId node_id,
                              LiteRtDispatchNodeType node_type);

  LiteRtStatus ConnectIndexedNodeInput(LiteRtDispatchNodeId node_id,
                                       int input_index,
                                       LiteRtDispatchEdgeId edge_id);

  LiteRtStatus ConnectIndexedNodeOutput(LiteRtDispatchNodeId node_id,
                                        int output_index,
                                        LiteRtDispatchEdgeId edge_id);

  LiteRtStatus AddEdge(LiteRtDispatchEdgeId edge_id);

  LiteRtStatus ConnectGraphInput(int input_index,
                                 LiteRtDispatchEdgeId edge_id);

  LiteRtStatus ConnectGraphOutput(int output_index,
                                  LiteRtDispatchEdgeId edge_id);

  LiteRtStatus AssignNodeFunction(LiteRtDispatchNodeId node_id,
                                  LiteRtDispatchExecutableHandle exec_handle,
                                  const char* absl_nullable function_name);

  LiteRtStatus AnnotateSystemAttribute(const char* absl_nonnull key,
                                       const char* absl_nonnull value);

  LiteRtStatus AnnotateGraph(const char* absl_nonnull key,
                             const char* absl_nonnull value);

  LiteRtStatus AnnotateNode(LiteRtDispatchNodeId node_id,
                            const char* absl_nonnull key,
                            const char* absl_nonnull value);

  LiteRtStatus AnnotateEdge(LiteRtDispatchEdgeId edge_id,
                            const char* absl_nonnull key,
                            const char* absl_nonnull value);

  // Registers an invocation context with the graph.
  //
  // This has the effect of guaranteeing that the graph remains alive until the
  // invocation context is unregistered, meaning that a subsequent call to
  // `UnregisterInvocationContext` is required to permit the graph to be
  // destroyed.
  //
  // NOTE: an invocation context may only be registered once.
  LiteRtStatus RegisterInvocationContext(
      LiteRtDispatchInvocationContext icontext);

  LiteRtStatus UnregisterInvocationContext(
      LiteRtDispatchInvocationContext icontext);

  LiteRtStatus GetInputEdgeId(int input_index,
                              LiteRtDispatchEdgeId& edge_id) const {
    auto iter = input_edge_ids_.find(input_index);
    if (iter == input_edge_ids_.end()) {
      LITERT_LOG(LITERT_ERROR, "Edge ID not found for input index %d",
                 input_index);
      return kLiteRtStatusErrorNotFound;
    }

    edge_id = iter->second;
    return kLiteRtStatusOk;
  }

  LiteRtStatus GetOutputEdgeId(int output_index,
                               LiteRtDispatchEdgeId& edge_id) const {
    auto iter = output_edge_ids_.find(output_index);
    if (iter == output_edge_ids_.end()) {
      LITERT_LOG(LITERT_ERROR, "Edge ID not found for output index %d",
                 output_index);
      return kLiteRtStatusErrorNotFound;
    }

    edge_id = iter->second;
    return kLiteRtStatusOk;
  }

  bool IsEdgeCoherent(LiteRtDispatchEdgeId edge_id) const;

  LiteRtStatus IsInputCoherent(int input_index, bool& is_coherent) const;

  LiteRtStatus IsOutputCoherent(int output_index, bool& is_coherent) const;

  ThrGraph* absl_nonnull thr_graph() { return thr_graph_; }

  size_t NumOutputEdges() const { return output_edge_ids_.size(); }

  // Applies a runtime annotation override on `thr_graph_` and records it in
  // `applied_annotations_` without modifying `baseline_annotations_`. No-ops if
  // `value` is already active.
  LiteRtStatus ApplyAnnotationOverride(absl::string_view key,
                                       absl::string_view value);

  // Restores `key` to its compile-time value in `baseline_annotations_`, or to
  // `default_value` if `key` was only set by a prior runtime override. No-ops
  // if `key` has never been annotated on `thr_graph_`.
  LiteRtStatus RestoreAnnotationToBaseline(absl::string_view key,
                                           absl::string_view default_value);

  // Applies a per-invocation `performance_mode` override on `thr_graph_`.
  // Passing `std::nullopt` clears any active override (e.g. when
  // `LiteRtDispatchInvocationContextSetOptions` is called with `nullptr` or
  // `LiteRtOptions` omitting `performance_mode`) and restores the graph's
  // baseline mode (or `kBalanced` if none was configured at compile time).
  LiteRtStatus ApplyPerformanceModeOverride(
      std::optional<LiteRtGoogleTensorOptionsPerformanceMode> performance_mode);

  // Returns the compile-time annotation value recorded by `AnnotateGraph`, if
  // any. See `baseline_annotations_` vs. `applied_annotations_` below for
  // lifecycle details.
  std::optional<absl::string_view> GetBaselineAnnotation(
      absl::string_view key) const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    auto iter = baseline_annotations_.find(key);
    if (iter == baseline_annotations_.end()) {
      return std::nullopt;
    }
    return iter->second;
  }

  // Returns the annotation value most recently applied to `thr_graph_` (via
  // either `AnnotateGraph` or `ApplyAnnotationOverride`). See
  // `baseline_annotations_` vs. `applied_annotations_` below.
  std::optional<absl::string_view> GetAppliedAnnotation(
      absl::string_view key) const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    auto iter = applied_annotations_.find(key);
    if (iter == applied_annotations_.end()) {
      return std::nullopt;
    }
    return iter->second.value;
  }

  // Returns true if `key` has an applied annotation that is currently synced
  // across all registered invocation contexts on this graph.
  bool IsAnnotationSynced(absl::string_view key) const {
    auto iter = applied_annotations_.find(key);
    return iter != applied_annotations_.end() && iter->second.synced;
  }

 private:
  struct AppliedAnnotation {
    std::string value;
    // Set to false when a new sibling invocation context is registered on this
    // graph (its SouthBound executor inherits frozen compile-time directives),
    // forcing the next override/restore for `key` to re-push to SouthBound.
    bool synced = true;
  };

  enum class EdgeCachePolicy {
    kDefault,
    kCoherent,
    kDisableCmo,
  };
  LiteRtDispatchGraphT(LiteRtDispatchDeviceContext device_context,
                       ThrGraph* absl_nonnull thr_graph)
      : device_context_(device_context), thr_graph_(thr_graph) {}

  // Consumers of this class must use `Destroy` to delete the instance.
  ~LiteRtDispatchGraphT() = default;

  // Forwards a graph annotation to the SouthBound runtime (`thr_graph_`)
  // without modifying `baseline_annotations_` or `applied_annotations_`.
  LiteRtStatus SendGraphAnnotationToSb(absl::string_view key,
                                       absl::string_view value);

  LiteRtDispatchDeviceContext device_context_;
  ThrGraph* absl_nonnull thr_graph_;
  // Set to `true` after the graph is successfully registered with its device
  // context. This prevents 'Destroy' from attempting to unregister the graph
  // from its device context when the graph has not previously been registered.
  bool registered_with_device_context_ = false;
  // `baseline_annotations_` stores compile-time graph annotations set via
  // `AnnotateGraph` during graph construction and is never mutated by
  // per-invocation overrides. `applied_annotations_` tracks the annotation
  // values currently active on `thr_graph_` (reflecting either compilation
  // baselines or per-invocation overrides) so redundant SouthBound calls are
  // skipped and cleared overrides can restore `baseline_annotations_`
  // (go/litert-gt-run-options).
  absl::flat_hash_map<std::string, std::string> baseline_annotations_;
  absl::flat_hash_map<std::string, AppliedAnnotation> applied_annotations_;
  // Associates an input index with its edge ID.
  absl::flat_hash_map<int, LiteRtDispatchEdgeId> input_edge_ids_;
  // Associates an output index with its edge ID.
  absl::flat_hash_map<int, LiteRtDispatchEdgeId> output_edge_ids_;
  // Per-edge cache policy recorded from `AnnotateEdge(..., "cache_policy",
  // ...)`.
  absl::flat_hash_map<LiteRtDispatchEdgeId, EdgeCachePolicy>
      edge_cache_policies_;
  // A graph cannot be destroyed with any registered invocation contexts.
  absl::flat_hash_set<LiteRtDispatchInvocationContext> registered_icontexts_;
};

#endif  // ODML_LITERT_LITERT_VENDORS_GOOGLE_TENSOR_DISPATCH_LITERT_DISPATCH_GRAPH_H_
