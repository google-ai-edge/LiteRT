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

#include "ml_drift_delegate/delegate/composite/simplify_quantize_and_layout.h"

#include <any>
#include <array>
#include <cmath>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/fused_sdpa_cache_update_parser.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_parser.h"

namespace litert::ml_drift {
namespace {

constexpr int kMaxSimplifyIterations = 4;

struct QuantGrid {
  float min = 0.0f;
  float max = 0.0f;
  float scale = 0.0f;

  friend bool operator==(const QuantGrid&, const QuantGrid&) = default;
};

std::optional<QuantGrid> ExtractQuantGrid(const std::any& attr) {
  const auto* qdq =
      std::any_cast<::ml_drift::QuantizeAndDequantizeAttributes>(&attr);
  if (qdq == nullptr || !std::isfinite(qdq->min) || !std::isfinite(qdq->max) ||
      !std::isfinite(qdq->scale) || qdq->scale <= 0.0f) {
    return std::nullopt;
  }
  return QuantGrid{qdq->min, qdq->max, qdq->scale};
}

bool IsValuePreservingUnaryLayoutOp(const std::string& op_type) {
  switch (::ml_drift::OperationTypeFromString(op_type)) {
    case ::ml_drift::OperationType::kCopy:
    case ::ml_drift::OperationType::kReshape:
    case ::ml_drift::OperationType::kSlice:
    case ::ml_drift::OperationType::kTranspose:
      return true;
    default:
      return false;
  }
}

bool IsQdqSinkableLayoutOp(const std::string& op_type) {
  switch (::ml_drift::OperationTypeFromString(op_type)) {
    case ::ml_drift::OperationType::kReshape:
    case ::ml_drift::OperationType::kSlice:
    case ::ml_drift::OperationType::kTranspose:
      return true;
    default:
      return false;
  }
}

bool IsNonFusingQdqProducer(absl::string_view op_type) {
  return op_type == kFusedSdpaCacheUpdateType || op_type == kSdpaTransposedType;
}

// Returns true when `perm` only reorders size-1 axes of `in_shape`, so the
// transpose preserves flat element order and is equivalent to a Reshape.
bool IsUnitAxisOnlyTranspose(const ::ml_drift::BHWC& in_shape,
                             const ::ml_drift::BHWC& perm) {
  const std::array<int, 4> dims = {in_shape.b, in_shape.h, in_shape.w,
                                   in_shape.c};
  const std::array<int, 4> p = {perm.b, perm.h, perm.w, perm.c};
  std::array<bool, 4> seen = {false, false, false, false};
  int last_non_unit_axis = -1;
  for (int axis : p) {
    if (axis < 0 || axis >= 4 || seen[axis]) {
      return false;
    }
    seen[axis] = true;
    if (dims[axis] > 1) {
      if (axis < last_non_unit_axis) {
        return false;
      }
      last_non_unit_axis = axis;
    }
  }
  return true;
}

class GraphFloat32Adapter {
 public:
  using OpId = ::ml_drift::NodeId;
  using TensorId = ::ml_drift::ValueId;

  explicit GraphFloat32Adapter(::ml_drift::GraphFloat32* graph)
      : graph_(graph) {}

  std::vector<OpId> LiveOps() const {
    std::vector<OpId> ids;
    const std::vector<::ml_drift::Node*> nodes = graph_->nodes();
    ids.reserve(nodes.size());
    for (const ::ml_drift::Node* node : nodes) {
      if (node != nullptr) ids.push_back(node->id);
    }
    return ids;
  }

  bool HasOp(OpId op_id) const { return graph_->GetNode(op_id) != nullptr; }

  const std::string& OpType(OpId op_id) const {
    return graph_->GetNode(op_id)->operation.type;
  }

  const std::any& OpAttr(OpId op_id) const {
    return graph_->GetNode(op_id)->operation.attributes;
  }

  std::vector<TensorId> Inputs(OpId op_id) const {
    std::vector<TensorId> ids;
    for (const ::ml_drift::Value* v : graph_->FindInputs(op_id)) {
      if (v != nullptr) ids.push_back(v->id);
    }
    return ids;
  }

  struct UnaryEndpoints {
    TensorId in;
    TensorId out;
  };

  std::optional<UnaryEndpoints> GetUnaryEndpoints(OpId op_id) const {
    const std::vector<::ml_drift::Value*> inputs = graph_->FindInputs(op_id);
    const std::vector<::ml_drift::Value*> outputs = graph_->FindOutputs(op_id);
    if (inputs.size() != 1 || outputs.size() != 1 || inputs[0] == nullptr ||
        outputs[0] == nullptr || inputs[0]->tensor.is_variable_input ||
        outputs[0]->tensor.is_variable_input) {
      return std::nullopt;
    }
    return UnaryEndpoints{inputs[0]->id, outputs[0]->id};
  }

  std::optional<OpId> Producer(TensorId tensor_id) const {
    const ::ml_drift::Node* prod = graph_->FindProducer(tensor_id);
    return prod != nullptr ? std::optional<OpId>(prod->id) : std::nullopt;
  }

  std::vector<OpId> Consumers(TensorId tensor_id) const {
    std::vector<OpId> ids;
    for (const ::ml_drift::Node* c : graph_->FindConsumers(tensor_id)) {
      if (c != nullptr) ids.push_back(c->id);
    }
    return ids;
  }

  bool IsGraphInput(TensorId tensor_id) const {
    return graph_->IsGraphInput(tensor_id);
  }

  bool IsGraphOutput(TensorId tensor_id) const {
    return graph_->IsGraphOutput(tensor_id);
  }

  bool SameDataType(TensorId a, TensorId b) const {
    return graph_->GetValue(a)->tensor.type == graph_->GetValue(b)->tensor.type;
  }

  bool SameShape(TensorId a, TensorId b) const {
    return graph_->GetValue(a)->tensor.shape ==
           graph_->GetValue(b)->tensor.shape;
  }

  bool Is4D(TensorId) const { return true; }

  ::ml_drift::BHWC Shape4D(TensorId tensor_id) const {
    return graph_->GetValue(tensor_id)->tensor.shape;
  }

  bool CanSwapShape(TensorId, TensorId) const { return true; }

  void RewriteToReshape(OpId op_id, const ::ml_drift::BHWC& new_shape) {
    ::ml_drift::Node* node = graph_->GetNode(op_id);
    node->operation.type = ToString(::ml_drift::OperationType::kReshape);
    node->operation.attributes = ::ml_drift::ReshapeAttributes{new_shape};
  }

  void SwapOpsAndUpdateMid(OpId first_op, OpId second_op, TensorId mid_id,
                           TensorId out_id) {
    std::swap(graph_->GetNode(first_op)->operation,
              graph_->GetNode(second_op)->operation);
    ::ml_drift::Value* mid = graph_->GetValue(mid_id);
    mid->tensor.shape = graph_->GetValue(out_id)->tensor.shape;
    mid->quant_params.reset();
  }

  absl::StatusOr<bool> TryRemoveSimpleOp(OpId op_id, TensorId in_id,
                                         TensorId out_id) {
    ::ml_drift::Node* node = graph_->GetNode(op_id);
    if (!graph_->IsGraphOutput(out_id)) {
      const std::vector<::ml_drift::Node*> consumers =
          graph_->FindConsumers(out_id);
      if (consumers.empty()) return false;
      for (const ::ml_drift::Node* consumer : consumers) {
        for (const ::ml_drift::Value* c_in : graph_->FindInputs(consumer->id)) {
          if (c_in != nullptr && c_in->id == in_id) return false;
        }
      }
      ABSL_RETURN_IF_ERROR(::ml_drift::RemoveSimpleNodeKeepInput(graph_, node));
      return true;
    }
    if (!graph_->IsGraphInput(in_id) && !graph_->IsGraphOutput(in_id) &&
        graph_->FindConsumers(in_id).size() == 1 &&
        graph_->FindProducer(in_id) != nullptr) {
      ABSL_RETURN_IF_ERROR(
          ::ml_drift::RemoveSimpleNodeKeepOutput(graph_, node));
      return true;
    }
    return false;
  }

 private:
  ::ml_drift::GraphFloat32* graph_;
};

class IrModelAdapter {
 public:
  using OpId = ::ml_drift::ir::IrOpId;
  using TensorId = ::ml_drift::ir::IrTensorId;

  explicit IrModelAdapter(::ml_drift::ir::IrModel* model) : model_(model) {}

  std::vector<OpId> LiveOps() const {
    std::vector<OpId> ids;
    ids.reserve(model_->ops().size());
    for (const auto& op_ptr : model_->ops()) {
      if (op_ptr != nullptr) ids.push_back(op_ptr->id);
    }
    return ids;
  }

  bool HasOp(OpId op_id) const { return model_->op(op_id) != nullptr; }

  const std::string& OpType(OpId op_id) const {
    return model_->op(op_id)->name;
  }

  const std::any& OpAttr(OpId op_id) const { return model_->op(op_id)->attr; }

  std::vector<TensorId> Inputs(OpId op_id) const {
    return model_->op(op_id)->inputs;
  }

  struct UnaryEndpoints {
    TensorId in;
    TensorId out;
  };

  std::optional<UnaryEndpoints> GetUnaryEndpoints(OpId op_id) const {
    const ::ml_drift::ir::IrOp* op = model_->op(op_id);
    if (op == nullptr || op->inputs.size() != 1 || op->outputs.size() != 1 ||
        model_->tensor(op->inputs[0]) == nullptr ||
        model_->tensor(op->outputs[0]) == nullptr) {
      return std::nullopt;
    }
    return UnaryEndpoints{op->inputs[0], op->outputs[0]};
  }

  std::optional<OpId> Producer(TensorId tensor_id) const {
    const ::ml_drift::ir::IrTensor* t = model_->tensor(tensor_id);
    if (t == nullptr || !t->producer.has_value() ||
        model_->op(*t->producer) == nullptr) {
      return std::nullopt;
    }
    return *t->producer;
  }

  std::vector<OpId> Consumers(TensorId tensor_id) const {
    std::vector<OpId> ids;
    for (const ::ml_drift::ir::IrOp* c : model_->FindConsumers(tensor_id)) {
      if (c != nullptr) ids.push_back(c->id);
    }
    return ids;
  }

  bool IsGraphInput(TensorId tensor_id) const {
    return model_->IsGraphInput(tensor_id);
  }

  bool IsGraphOutput(TensorId tensor_id) const {
    return model_->IsGraphOutput(tensor_id);
  }

  bool SameDataType(TensorId a, TensorId b) const {
    return model_->tensor(a)->desc.GetDataType() ==
           model_->tensor(b)->desc.GetDataType();
  }

  bool SameShape(TensorId a, TensorId b) const {
    return model_->tensor(a)->desc.GetBHWDCShape() ==
           model_->tensor(b)->desc.GetBHWDCShape();
  }

  bool Is4D(TensorId tensor_id) const {
    return model_->tensor(tensor_id)->desc.GetBHWDCShape().d == 1;
  }

  ::ml_drift::BHWC Shape4D(TensorId tensor_id) const {
    return model_->tensor(tensor_id)->desc.GetBHWCShape();
  }

  bool CanSwapShape(TensorId mid_id, TensorId out_id) const {
    return model_->tensor(mid_id)->desc.GetLayout() ==
           model_->tensor(out_id)->desc.GetLayout();
  }

  void RewriteToReshape(OpId op_id, const ::ml_drift::BHWC& new_shape) {
    ::ml_drift::ir::IrOp* op = model_->ops()[op_id].get();
    op->name = ToString(::ml_drift::OperationType::kReshape);
    op->attr = ::ml_drift::ReshapeAttributes{new_shape};
  }

  void SwapOpsAndUpdateMid(OpId first_op, OpId second_op, TensorId mid_id,
                           TensorId out_id) {
    ::ml_drift::ir::IrOp* first = model_->ops()[first_op].get();
    ::ml_drift::ir::IrOp* second = model_->ops()[second_op].get();
    std::swap(first->name, second->name);
    std::swap(first->attr, second->attr);
    ::ml_drift::ir::IrTensor* mid = model_->GetMutableTensor(mid_id);
    mid->desc.SetBHWDCShape(model_->tensor(out_id)->desc.GetBHWDCShape());
    mid->quant_params.reset();
  }

  absl::StatusOr<bool> TryRemoveSimpleOp(OpId op_id, TensorId in_id,
                                         TensorId out_id) {
    const bool keep_output = model_->IsGraphOutput(out_id);
    if (keep_output) {
      if (model_->IsGraphInput(in_id) || model_->IsGraphOutput(in_id) ||
          !Producer(in_id).has_value() || Consumers(in_id).size() != 1) {
        return false;
      }
    } else {
      for (OpId consumer_id : Consumers(out_id)) {
        if (consumer_id == op_id) continue;
        for (TensorId c_in : Inputs(consumer_id)) {
          if (c_in == in_id) return false;
        }
      }
    }
    ABSL_RETURN_IF_ERROR(model_->RemoveSimpleOp(op_id));
    return true;
  }

 private:
  ::ml_drift::ir::IrModel* model_;
};

// Returns live op IDs in topological order (producers before consumers).
template <typename Adapter>
std::vector<typename Adapter::OpId> ComputeTopologicalOrder(
    const Adapter& adapter) {
  using OpId = typename Adapter::OpId;
  using TensorId = typename Adapter::TensorId;

  const std::vector<OpId> live_ops = adapter.LiveOps();
  absl::flat_hash_map<OpId, int> indegree;
  absl::flat_hash_map<OpId, std::vector<OpId>> dependents;
  indegree.reserve(live_ops.size());
  for (OpId op_id : live_ops) {
    indegree.emplace(op_id, 0);
  }
  for (OpId op_id : live_ops) {
    absl::flat_hash_set<OpId> seen_producers;
    for (TensorId in_id : adapter.Inputs(op_id)) {
      const std::optional<OpId> prod_id = adapter.Producer(in_id);
      if (!prod_id.has_value() || *prod_id == op_id) continue;
      if (seen_producers.insert(*prod_id).second) {
        dependents[*prod_id].push_back(op_id);
        indegree[op_id]++;
      }
    }
  }

  std::deque<OpId> ready;
  for (OpId op_id : live_ops) {
    if (indegree[op_id] == 0) ready.push_back(op_id);
  }
  std::vector<OpId> order;
  order.reserve(live_ops.size());
  while (!ready.empty()) {
    const OpId cur = ready.front();
    ready.pop_front();
    order.push_back(cur);
    if (auto it = dependents.find(cur); it != dependents.end()) {
      for (OpId dep : it->second) {
        if (--indegree[dep] == 0) ready.push_back(dep);
      }
    }
  }
  return order;
}

template <typename Adapter>
absl::StatusOr<bool> RemoveRedundantQdqs(Adapter& adapter) {
  using OpId = typename Adapter::OpId;
  using TensorId = typename Adapter::TensorId;

  const std::string qdq_type =
      ToString(::ml_drift::OperationType::kQuantizeAndDequantize);
  absl::flat_hash_map<TensorId, QuantGrid> known_grid;
  bool changed = false;

  for (OpId op_id : ComputeTopologicalOrder(adapter)) {
    if (!adapter.HasOp(op_id)) continue;

    const auto endpoints = adapter.GetUnaryEndpoints(op_id);
    if (!endpoints.has_value() ||
        !adapter.SameDataType(endpoints->in, endpoints->out)) {
      continue;
    }
    const TensorId in_id = endpoints->in;
    const TensorId out_id = endpoints->out;

    const std::string& op_type = adapter.OpType(op_id);
    if (op_type == qdq_type) {
      const std::optional<QuantGrid> grid =
          ExtractQuantGrid(adapter.OpAttr(op_id));
      if (!grid.has_value()) continue;

      if (auto it = known_grid.find(in_id);
          it != known_grid.end() && it->second == *grid) {
        const bool kept_output = adapter.IsGraphOutput(out_id);
        ABSL_ASSIGN_OR_RETURN(const bool removed,
                              adapter.TryRemoveSimpleOp(op_id, in_id, out_id));
        if (removed) {
          if (kept_output) known_grid[out_id] = *grid;
          changed = true;
          continue;
        }
      }
      known_grid[out_id] = *grid;
      continue;
    }

    if (IsValuePreservingUnaryLayoutOp(op_type)) {
      if (auto it = known_grid.find(in_id); it != known_grid.end()) {
        known_grid[out_id] = it->second;
      }
    }
  }
  return changed;
}

template <typename Adapter>
absl::StatusOr<bool> SimplifyLayoutOps(Adapter& adapter) {
  using OpId = typename Adapter::OpId;
  using TensorId = typename Adapter::TensorId;

  const std::string reshape_type =
      ToString(::ml_drift::OperationType::kReshape);
  const std::string transpose_type =
      ToString(::ml_drift::OperationType::kTranspose);
  bool changed = false;

  // 1. Rewrite 4D unit-axis-only Transpose ops into Reshape.
  for (OpId op_id : adapter.LiveOps()) {
    if (!adapter.HasOp(op_id) || adapter.OpType(op_id) != transpose_type) {
      continue;
    }
    const auto endpoints = adapter.GetUnaryEndpoints(op_id);
    if (!endpoints.has_value() ||
        !adapter.SameDataType(endpoints->in, endpoints->out) ||
        !adapter.Is4D(endpoints->in) || !adapter.Is4D(endpoints->out)) {
      continue;
    }
    const auto* t_attr =
        std::any_cast<::ml_drift::TransposeAttributes>(&adapter.OpAttr(op_id));
    if (t_attr == nullptr) continue;
    const ::ml_drift::BHWC in_shape = adapter.Shape4D(endpoints->in);
    const ::ml_drift::BHWC out_shape = adapter.Shape4D(endpoints->out);
    if (in_shape.DimensionsProduct() == out_shape.DimensionsProduct() &&
        IsUnitAxisOnlyTranspose(in_shape, t_attr->perm)) {
      adapter.RewriteToReshape(op_id, out_shape);
      changed = true;
    }
  }

  // 2. Merge consecutive 4D Reshapes: in -> r1 -> mid -> r2 -> out becomes
  //    in -> r2 -> out.
  for (OpId r1_id : adapter.LiveOps()) {
    if (!adapter.HasOp(r1_id) || adapter.OpType(r1_id) != reshape_type) {
      continue;
    }
    const auto r1_ep = adapter.GetUnaryEndpoints(r1_id);
    if (!r1_ep.has_value() || adapter.IsGraphOutput(r1_ep->out) ||
        !adapter.SameDataType(r1_ep->in, r1_ep->out) ||
        !adapter.Is4D(r1_ep->in) || !adapter.Is4D(r1_ep->out)) {
      continue;
    }
    if (std::any_cast<::ml_drift::ReshapeAttributes>(&adapter.OpAttr(r1_id)) ==
        nullptr) {
      continue;
    }
    const TensorId in_id = r1_ep->in;
    const TensorId mid_id = r1_ep->out;
    const std::vector<OpId> mid_consumers = adapter.Consumers(mid_id);
    if (mid_consumers.size() != 1) continue;
    const OpId r2_id = mid_consumers[0];
    if (!adapter.HasOp(r2_id) || adapter.OpType(r2_id) != reshape_type ||
        std::any_cast<::ml_drift::ReshapeAttributes>(&adapter.OpAttr(r2_id)) ==
            nullptr) {
      continue;
    }
    const auto r2_ep = adapter.GetUnaryEndpoints(r2_id);
    if (!r2_ep.has_value() || r2_ep->in != mid_id ||
        !adapter.SameDataType(mid_id, r2_ep->out) ||
        !adapter.Is4D(r2_ep->out)) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(const bool removed,
                          adapter.TryRemoveSimpleOp(r1_id, in_id, mid_id));
    changed |= removed;
  }

  // 3. Remove identity Reshapes.
  for (OpId op_id : adapter.LiveOps()) {
    if (!adapter.HasOp(op_id) || adapter.OpType(op_id) != reshape_type) {
      continue;
    }
    const auto endpoints = adapter.GetUnaryEndpoints(op_id);
    if (!endpoints.has_value() ||
        !adapter.SameDataType(endpoints->in, endpoints->out) ||
        !adapter.SameShape(endpoints->in, endpoints->out)) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(
        const bool removed,
        adapter.TryRemoveSimpleOp(op_id, endpoints->in, endpoints->out));
    changed |= removed;
  }
  return changed;
}

template <typename Adapter>
bool SinkStandaloneQdqs(Adapter& adapter) {
  using OpId = typename Adapter::OpId;
  using TensorId = typename Adapter::TensorId;

  const std::string qdq_type =
      ToString(::ml_drift::OperationType::kQuantizeAndDequantize);
  bool changed = false;

  for (OpId qdq_id : adapter.LiveOps()) {
    if (!adapter.HasOp(qdq_id) || adapter.OpType(qdq_id) != qdq_type) continue;
    const auto qdq_ep = adapter.GetUnaryEndpoints(qdq_id);
    if (!qdq_ep.has_value() || !adapter.SameDataType(qdq_ep->in, qdq_ep->out) ||
        adapter.IsGraphOutput(qdq_ep->out)) {
      continue;
    }
    const TensorId in_id = qdq_ep->in;
    const TensorId mid_id = qdq_ep->out;

    const std::optional<OpId> producer = adapter.Producer(in_id);
    const bool cannot_fuse_upstream =
        !producer.has_value() || adapter.Consumers(in_id).size() > 1 ||
        IsNonFusingQdqProducer(adapter.OpType(*producer));
    if (!cannot_fuse_upstream) continue;

    const std::vector<OpId> mid_consumers = adapter.Consumers(mid_id);
    if (mid_consumers.size() != 1) continue;
    const OpId layout_id = mid_consumers[0];
    if (!adapter.HasOp(layout_id) ||
        !IsQdqSinkableLayoutOp(adapter.OpType(layout_id))) {
      continue;
    }
    const auto layout_ep = adapter.GetUnaryEndpoints(layout_id);
    if (!layout_ep.has_value() || layout_ep->in != mid_id ||
        !adapter.SameDataType(mid_id, layout_ep->out) ||
        !adapter.CanSwapShape(mid_id, layout_ep->out)) {
      continue;
    }

    adapter.SwapOpsAndUpdateMid(qdq_id, layout_id, mid_id, layout_ep->out);
    changed = true;
  }
  return changed;
}

template <typename Adapter>
absl::Status SimplifyQuantizeAndLayoutImpl(Adapter& adapter) {
  for (int iter = 0; iter < kMaxSimplifyIterations; ++iter) {
    bool changed = false;
    ABSL_ASSIGN_OR_RETURN(const bool removed_qdq, RemoveRedundantQdqs(adapter));
    changed |= removed_qdq;
    ABSL_ASSIGN_OR_RETURN(const bool simplified_layout,
                          SimplifyLayoutOps(adapter));
    changed |= simplified_layout;
    changed |= SinkStandaloneQdqs(adapter);
    if (!changed) break;
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status SimplifyQuantizeAndLayout(::ml_drift::GraphFloat32* graph) {
  if (graph == nullptr) return absl::OkStatus();
  GraphFloat32Adapter adapter(graph);
  return SimplifyQuantizeAndLayoutImpl(adapter);
}

namespace ir {

absl::Status SimplifyQuantizeAndLayout(::ml_drift::ir::IrModel* model) {
  if (model == nullptr) return absl::OkStatus();
  IrModelAdapter adapter(model);
  return SimplifyQuantizeAndLayoutImpl(adapter);
}

}  // namespace ir
}  // namespace litert::ml_drift
