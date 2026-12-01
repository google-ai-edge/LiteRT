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

#include "ml_drift_delegate/delegate/composite/graph_transform_utils.h"

#include <any>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

// Upper exclusive bound (2^31) for exact float-to-int32 conversion.
constexpr float kInt32UpperExclusiveFloat = 2147483648.0f;

// Returns the cached canonical op name for `op_type` when available, or
// `std::nullopt` if the caller must fall back to `ToString(op_type)`.
std::optional<absl::string_view> LookupCommonOpName(
    ::ml_drift::OperationType op_type) {
  const CommonOpNames& names = GetCommonOpNames();
  switch (op_type) {
    case ::ml_drift::OperationType::kAdd:
      return names.add;
    case ::ml_drift::OperationType::kBatchedMatmul:
      return names.batched_matmul;
    case ::ml_drift::OperationType::kConcat:
      return names.concat;
    case ::ml_drift::OperationType::kConstant:
      return names.constant;
    case ::ml_drift::OperationType::kCopy:
      return names.copy;
    case ::ml_drift::OperationType::kDiv:
      return names.div;
    case ::ml_drift::OperationType::kFloorMod:
      return names.floor_mod;
    case ::ml_drift::OperationType::kMaximum:
      return names.maximum;
    case ::ml_drift::OperationType::kMinimum:
      return names.minimum;
    case ::ml_drift::OperationType::kMul:
      return names.mul;
    case ::ml_drift::OperationType::kSelectV2:
      return names.select_v2;
    case ::ml_drift::OperationType::kSlice:
      return names.slice;
    case ::ml_drift::OperationType::kSoftmax:
      return names.softmax;
    case ::ml_drift::OperationType::kSub:
      return names.sub;
    case ::ml_drift::OperationType::kTanh:
      return names.tanh;
    case ::ml_drift::OperationType::kTranspose:
      return names.transpose;
    default:
      return std::nullopt;
  }
}

// Returns true iff `actual_name` matches the canonical name of `op_type`.
bool MatchesOpType(absl::string_view actual_name,
                   ::ml_drift::OperationType op_type) {
  if (std::optional<absl::string_view> cached = LookupCommonOpName(op_type);
      cached.has_value()) {
    return actual_name == *cached;
  }
  return actual_name == ToString(op_type);
}

}  // namespace

const CommonOpNames& GetCommonOpNames() {
  static const absl::NoDestructor<CommonOpNames> kOpNames([] {
    CommonOpNames names;
    names.add = ToString(::ml_drift::OperationType::kAdd);
    names.batched_matmul = ToString(::ml_drift::OperationType::kBatchedMatmul);
    names.concat = ToString(::ml_drift::OperationType::kConcat);
    names.constant = ToString(::ml_drift::OperationType::kConstant);
    names.copy = ToString(::ml_drift::OperationType::kCopy);
    names.div = ToString(::ml_drift::OperationType::kDiv);
    names.floor_mod = ToString(::ml_drift::OperationType::kFloorMod);
    names.maximum = ToString(::ml_drift::OperationType::kMaximum);
    names.minimum = ToString(::ml_drift::OperationType::kMinimum);
    names.mul = ToString(::ml_drift::OperationType::kMul);
    names.select_v2 = ToString(::ml_drift::OperationType::kSelectV2);
    names.slice = ToString(::ml_drift::OperationType::kSlice);
    names.softmax = ToString(::ml_drift::OperationType::kSoftmax);
    names.sub = ToString(::ml_drift::OperationType::kSub);
    names.tanh = ToString(::ml_drift::OperationType::kTanh);
    names.transpose = ToString(::ml_drift::OperationType::kTranspose);
    return names;
  }());
  return *kOpNames;
}

std::optional<float> GetScalarFloatFromConstAttr(const std::any& attr_any) {
  const auto* attr =
      std::any_cast<::ml_drift::ConstTensorAttributes>(&attr_any);
  if (attr == nullptr) {
    return std::nullopt;
  }
  if (const auto* t_f32 = std::get_if<::ml_drift::TensorFloat32>(&attr->tensor);
      t_f32 != nullptr && t_f32->data.size() == 1) {
    return t_f32->data[0];
  }
  if (const auto* t_f16 = std::get_if<::ml_drift::TensorFloat16>(&attr->tensor);
      t_f16 != nullptr && t_f16->data.size() == 1) {
    return static_cast<float>(t_f16->data[0]);
  }
  return std::nullopt;
}

std::optional<int> GetScalarIntFromConstAttr(const std::any& attr_any) {
  const auto* attr =
      std::any_cast<::ml_drift::ConstTensorAttributes>(&attr_any);
  if (attr == nullptr) {
    return std::nullopt;
  }
  if (const auto* t_i32 = std::get_if<::ml_drift::TensorInt32>(&attr->tensor);
      t_i32 != nullptr && t_i32->data.size() == 1) {
    return t_i32->data[0];
  }
  return std::nullopt;
}

std::optional<float> GetScalarFloatFromElementwiseAttr(
    const std::any& attr_any) {
  const auto* attr =
      std::any_cast<::ml_drift::ElementwiseAttributes>(&attr_any);
  if (attr == nullptr) {
    return std::nullopt;
  }
  const float* val = ::ml_drift::GetIfFloatScalar(&attr->param);
  if (val == nullptr) {
    return std::nullopt;
  }
  return *val;
}

std::optional<int> GetScalarIntFromElementwiseAttr(const std::any& attr_any) {
  const auto* attr =
      std::any_cast<::ml_drift::ElementwiseAttributes>(&attr_any);
  if (attr == nullptr) {
    return std::nullopt;
  }
  const auto* scalar = std::get_if<::ml_drift::ScalarValue>(&attr->param);
  if (scalar == nullptr) {
    return std::nullopt;
  }
  if (const int* v = std::get_if<int>(scalar); v != nullptr) {
    return *v;
  }
  if (const unsigned int* v = std::get_if<unsigned int>(scalar); v != nullptr) {
    if (*v <= static_cast<unsigned int>(std::numeric_limits<int>::max())) {
      return static_cast<int>(*v);
    }
    return std::nullopt;
  }
  if (const float* v = std::get_if<float>(scalar); v != nullptr) {
    if (std::isfinite(*v) && std::floor(*v) == *v &&
        *v >= static_cast<float>(std::numeric_limits<int>::min()) &&
        *v < kInt32UpperExclusiveFloat) {
      return static_cast<int>(*v);
    }
  }
  return std::nullopt;
}

bool IsUnitStrideSlice(const std::any& attr_any, const ::ml_drift::BHWC& starts,
                       const ::ml_drift::BHWC& ends) {
  const auto* attr = std::any_cast<::ml_drift::SliceAttributes>(&attr_any);
  if (attr == nullptr) {
    return false;
  }
  return attr->starts == starts && attr->ends == ends &&
         attr->strides == ::ml_drift::BHWC(1, 1, 1, 1);
}

bool IsConcatOnAxis(const std::any& attr_any, ::ml_drift::Axis axis) {
  const auto* attr = std::any_cast<::ml_drift::ConcatAttributes>(&attr_any);
  return attr != nullptr && attr->axis == axis;
}

bool IsSwapLastTwoDimsTranspose(const std::any& attr_any) {
  const auto* attr = std::any_cast<::ml_drift::TransposeAttributes>(&attr_any);
  return attr != nullptr && attr->perm == ::ml_drift::BHWC(0, 1, 3, 2);
}

::ml_drift::Value* PeelCopy(const ::ml_drift::GraphFloat32* graph,
                            ::ml_drift::Value* value) {
  if (graph == nullptr) {
    return value;
  }
  const std::string& copy_op = GetCommonOpNames().copy;
  std::optional<absl::flat_hash_set<::ml_drift::ValueId>> visited;
  while (value != nullptr) {
    ::ml_drift::Node* prod = graph->FindProducer(value->id);
    if (prod == nullptr || prod->operation.type != copy_op) {
      break;
    }
    std::vector<::ml_drift::Value*> ins = graph->FindInputs(prod->id);
    if (ins.size() != 1 || ins[0] == nullptr) {
      break;
    }
    if (!visited.has_value()) {
      visited.emplace();
      visited->insert(value->id);
    }
    if (!visited->insert(ins[0]->id).second) {
      break;
    }
    value = ins[0];
  }
  return value;
}

bool IsSingleUseInternal(
    const ::ml_drift::GraphFloat32* graph, const ::ml_drift::Value* value,
    const absl::flat_hash_set<::ml_drift::ValueId>& orig_graph_outputs) {
  return graph != nullptr && value != nullptr &&
         !orig_graph_outputs.contains(value->id) &&
         graph->FindConsumers(value->id).size() == 1;
}

::ml_drift::Value* MatchElementwiseIntConst(
    const ::ml_drift::GraphFloat32* graph, const ::ml_drift::Node* node,
    ::ml_drift::OperationType op_type, int expected_const,
    bool require_first_runtime) {
  if (graph == nullptr || node == nullptr ||
      !MatchesOpType(node->operation.type, op_type)) {
    return nullptr;
  }
  std::vector<::ml_drift::Value*> ins = graph->FindInputs(node->id);
  if (ins.size() == 1) {
    const auto* attr = std::any_cast<::ml_drift::ElementwiseAttributes>(
        &node->operation.attributes);
    if (attr == nullptr) {
      return nullptr;
    }
    if (require_first_runtime && attr->runtime_tensor_is_second) {
      return nullptr;
    }
    std::optional<int> c =
        GetScalarIntFromElementwiseAttr(node->operation.attributes);
    if (!c.has_value() || *c != expected_const) {
      return nullptr;
    }
    return ins[0];
  }
  if (ins.size() == 2 && ins[0] != nullptr && ins[1] != nullptr) {
    const std::string& const_op = GetCommonOpNames().constant;
    ::ml_drift::Node* prod1 = graph->FindProducer(ins[1]->id);
    if (prod1 != nullptr && prod1->operation.type == const_op) {
      std::optional<int> c =
          GetScalarIntFromConstAttr(prod1->operation.attributes);
      if (c.has_value() && *c == expected_const) {
        return ins[0];
      }
    }
    if (!require_first_runtime) {
      ::ml_drift::Node* prod0 = graph->FindProducer(ins[0]->id);
      if (prod0 != nullptr && prod0->operation.type == const_op) {
        std::optional<int> c =
            GetScalarIntFromConstAttr(prod0->operation.attributes);
        if (c.has_value() && *c == expected_const) {
          return ins[1];
        }
      }
    }
  }
  return nullptr;
}

absl::Status PruneDeadNodes(
    ::ml_drift::GraphFloat32* graph, std::vector<::ml_drift::ValueId> worklist,
    const absl::flat_hash_set<::ml_drift::ValueId>& orig_graph_outputs) {
  if (graph == nullptr) {
    return absl::OkStatus();
  }

  // Phase 1: Collect candidate dead nodes reachable backward from `worklist`.
  absl::flat_hash_set<::ml_drift::NodeId> dead_nodes;
  auto all_consumers_in_dead_nodes = [&](::ml_drift::ValueId vid) {
    for (const ::ml_drift::Node* consumer : graph->FindConsumers(vid)) {
      if (consumer != nullptr && !dead_nodes.contains(consumer->id)) {
        return false;
      }
    }
    return true;
  };

  while (!worklist.empty()) {
    const ::ml_drift::ValueId vid = worklist.back();
    worklist.pop_back();
    if (orig_graph_outputs.contains(vid)) {
      continue;
    }
    ::ml_drift::Value* val = graph->GetValue(vid);
    if (val == nullptr || !all_consumers_in_dead_nodes(vid)) {
      continue;
    }
    ::ml_drift::Node* prod = graph->FindProducer(vid);
    if (prod == nullptr || dead_nodes.contains(prod->id)) {
      continue;
    }
    std::vector<::ml_drift::Value*> prod_outs = graph->FindOutputs(prod->id);
    bool all_outputs_dead = true;
    for (const ::ml_drift::Value* out : prod_outs) {
      if (out == nullptr || orig_graph_outputs.contains(out->id) ||
          !all_consumers_in_dead_nodes(out->id)) {
        all_outputs_dead = false;
        break;
      }
    }
    if (!all_outputs_dead) {
      continue;
    }
    dead_nodes.insert(prod->id);
    for (const ::ml_drift::Value* in : graph->FindInputs(prod->id)) {
      if (in != nullptr) {
        worklist.push_back(in->id);
      }
    }
  }

  // Phase 2: Shrink `dead_nodes` to the maximal subset that can be deleted
  // without exposing a dead output of a surviving producer as a consumer-less
  // `GraphFloat32::outputs()` entry.
  bool changed = true;
  while (changed && !dead_nodes.empty()) {
    changed = false;
    std::vector<::ml_drift::NodeId> to_keep;
    for (::ml_drift::NodeId nid : dead_nodes) {
      const ::ml_drift::Node* node = graph->GetNode(nid);
      if (node == nullptr) {
        to_keep.push_back(nid);
        continue;
      }
      bool must_keep = false;
      for (const ::ml_drift::Value* out : graph->FindOutputs(nid)) {
        if (out == nullptr || orig_graph_outputs.contains(out->id) ||
            !all_consumers_in_dead_nodes(out->id)) {
          must_keep = true;
          break;
        }
      }
      if (!must_keep) {
        for (const ::ml_drift::Value* in : graph->FindInputs(nid)) {
          if (in == nullptr || !all_consumers_in_dead_nodes(in->id)) {
            continue;
          }
          const ::ml_drift::Node* in_prod = graph->FindProducer(in->id);
          if (in_prod != nullptr && !dead_nodes.contains(in_prod->id) &&
              !orig_graph_outputs.contains(in->id)) {
            must_keep = true;
            break;
          }
        }
      }
      if (must_keep) {
        to_keep.push_back(nid);
      }
    }
    if (!to_keep.empty()) {
      changed = true;
      for (::ml_drift::NodeId nid : to_keep) {
        dead_nodes.erase(nid);
      }
    }
  }

  // Phase 3: Delete surviving dead nodes in consumer-before-producer order so
  // their outputs have no consumers when removed.
  while (!dead_nodes.empty()) {
    std::vector<::ml_drift::NodeId> ready;
    for (::ml_drift::NodeId nid : dead_nodes) {
      if (graph->GetNode(nid) == nullptr) {
        ready.push_back(nid);
        continue;
      }
      bool outputs_consumerless = true;
      for (const ::ml_drift::Value* out : graph->FindOutputs(nid)) {
        if (out != nullptr && !graph->FindConsumers(out->id).empty()) {
          outputs_consumerless = false;
          break;
        }
      }
      if (outputs_consumerless) {
        ready.push_back(nid);
      }
    }
    if (ready.empty()) {
      break;
    }
    for (::ml_drift::NodeId nid : ready) {
      dead_nodes.erase(nid);
      if (graph->GetNode(nid) == nullptr) {
        continue;
      }
      std::vector<::ml_drift::Value*> prod_outs = graph->FindOutputs(nid);
      std::vector<::ml_drift::ValueId> out_ids;
      out_ids.reserve(prod_outs.size());
      for (const ::ml_drift::Value* out : prod_outs) {
        if (out != nullptr) {
          out_ids.push_back(out->id);
        }
      }
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(nid));
      for (::ml_drift::ValueId out_id : out_ids) {
        ABSL_RETURN_IF_ERROR(graph->DeleteValue(out_id));
      }
    }
  }
  return absl::OkStatus();
}

namespace ir {

::ml_drift::ir::IrTensorId PeelCopy(const ::ml_drift::ir::IrModel* model,
                                    ::ml_drift::ir::IrTensorId tensor_id) {
  if (model == nullptr) {
    return tensor_id;
  }
  const std::string& copy_op = GetCommonOpNames().copy;
  std::optional<absl::flat_hash_set<::ml_drift::ir::IrTensorId>> visited;
  while (model->tensor(tensor_id) != nullptr) {
    ::ml_drift::ir::IrOp* prod = model->FindProducer(tensor_id);
    if (prod == nullptr || prod->name != copy_op || prod->inputs.size() != 1) {
      break;
    }
    const ::ml_drift::ir::IrTensorId next_id = prod->inputs[0];
    if (model->tensor(next_id) == nullptr) {
      break;
    }
    if (!visited.has_value()) {
      visited.emplace();
      visited->insert(tensor_id);
    }
    if (!visited->insert(next_id).second) {
      break;
    }
    tensor_id = next_id;
  }
  return tensor_id;
}

bool IsSingleUseInternal(
    const ::ml_drift::ir::IrModel* model, ::ml_drift::ir::IrTensorId tensor_id,
    const absl::flat_hash_set<::ml_drift::ir::IrTensorId>& orig_graph_outputs) {
  if (model == nullptr) {
    return false;
  }
  const ::ml_drift::ir::IrTensor* t = model->tensor(tensor_id);
  return t != nullptr && !orig_graph_outputs.contains(tensor_id) &&
         t->consumers.size() == 1;
}

std::optional<::ml_drift::ir::IrTensorId> MatchElementwiseIntConst(
    const ::ml_drift::ir::IrModel* model, const ::ml_drift::ir::IrOp* op,
    ::ml_drift::OperationType op_type, int expected_const,
    bool require_first_runtime) {
  if (model == nullptr || op == nullptr || !MatchesOpType(op->name, op_type)) {
    return std::nullopt;
  }
  if (op->inputs.size() == 1) {
    const auto* attr =
        std::any_cast<::ml_drift::ElementwiseAttributes>(&op->attr);
    if (attr == nullptr) {
      return std::nullopt;
    }
    if (require_first_runtime && attr->runtime_tensor_is_second) {
      return std::nullopt;
    }
    std::optional<int> c = GetScalarIntFromElementwiseAttr(op->attr);
    if (!c.has_value() || *c != expected_const) {
      return std::nullopt;
    }
    return op->inputs[0];
  }
  if (op->inputs.size() == 2) {
    const std::string& const_op = GetCommonOpNames().constant;
    if (model->tensor(op->inputs[1]) != nullptr) {
      ::ml_drift::ir::IrOp* prod1 = model->FindProducer(op->inputs[1]);
      if (prod1 != nullptr && prod1->name == const_op) {
        std::optional<int> c = GetScalarIntFromConstAttr(prod1->attr);
        if (c.has_value() && *c == expected_const) {
          return op->inputs[0];
        }
      }
    }
    if (!require_first_runtime && model->tensor(op->inputs[0]) != nullptr) {
      ::ml_drift::ir::IrOp* prod0 = model->FindProducer(op->inputs[0]);
      if (prod0 != nullptr && prod0->name == const_op) {
        std::optional<int> c = GetScalarIntFromConstAttr(prod0->attr);
        if (c.has_value() && *c == expected_const) {
          return op->inputs[1];
        }
      }
    }
  }
  return std::nullopt;
}

void ClearOpInPlace(::ml_drift::ir::IrModel* model, ::ml_drift::ir::IrOp* op) {
  if (model == nullptr || op == nullptr) {
    return;
  }
  for (::ml_drift::ir::IrTensorId in_id : op->inputs) {
    if (::ml_drift::ir::IrTensor* t = model->GetMutableTensor(in_id);
        t != nullptr) {
      t->consumers.erase(op->id);
    }
  }
  for (::ml_drift::ir::IrTensorId out_id : op->outputs) {
    if (::ml_drift::ir::IrTensor* t = model->GetMutableTensor(out_id);
        t != nullptr && t->producer == op->id) {
      t->producer.reset();
    }
  }
  op->inputs.clear();
  op->outputs.clear();
  op->attr.reset();
}

absl::Status DeleteOrphanedTensor(
    ::ml_drift::ir::IrModel* model, ::ml_drift::ir::IrTensorId tensor_id,
    const absl::flat_hash_set<::ml_drift::ir::IrTensorId>& orig_graph_outputs) {
  if (model == nullptr || orig_graph_outputs.contains(tensor_id)) {
    return absl::OkStatus();
  }
  const ::ml_drift::ir::IrTensor* t = model->tensor(tensor_id);
  if (t == nullptr || t->producer.has_value() || !t->consumers.empty() ||
      t->buffer_source.is_shared) {
    return absl::OkStatus();
  }
  // `IrModel` does not expose a direct tensor deletion API; removing a
  // transient 1-input op invokes `IrModel::RemoveOp`'s canonical orphan
  // cleanup path on `tensor_id`.
  ::ml_drift::ir::IrOp* cleanup_op = model->add_op();
  model->AddConsumer(tensor_id, cleanup_op->id);
  return model->RemoveOp(cleanup_op->id);
}

absl::Status PruneDeadOps(
    ::ml_drift::ir::IrModel* model,
    std::vector<::ml_drift::ir::IrTensorId> worklist,
    const absl::flat_hash_set<::ml_drift::ir::IrTensorId>& orig_graph_outputs) {
  if (model == nullptr) {
    return absl::OkStatus();
  }

  // Phase 1: Collect candidate dead ops reachable backward from `worklist`.
  absl::flat_hash_set<::ml_drift::ir::IrOpId> dead_ops;
  auto all_consumers_in_dead_ops = [&](const ::ml_drift::ir::IrTensor* t) {
    for (::ml_drift::ir::IrOpId cid : t->consumers) {
      if (!dead_ops.contains(cid)) {
        return false;
      }
    }
    return true;
  };

  while (!worklist.empty()) {
    const ::ml_drift::ir::IrTensorId tid = worklist.back();
    worklist.pop_back();
    if (orig_graph_outputs.contains(tid)) {
      continue;
    }
    const ::ml_drift::ir::IrTensor* t = model->tensor(tid);
    if (t == nullptr || !all_consumers_in_dead_ops(t)) {
      continue;
    }
    ::ml_drift::ir::IrOp* prod = model->FindProducer(tid);
    if (prod == nullptr || dead_ops.contains(prod->id)) {
      continue;
    }
    bool all_outputs_dead = true;
    for (::ml_drift::ir::IrTensorId out_id : prod->outputs) {
      const ::ml_drift::ir::IrTensor* out_t = model->tensor(out_id);
      if (orig_graph_outputs.contains(out_id) || out_t == nullptr ||
          !all_consumers_in_dead_ops(out_t)) {
        all_outputs_dead = false;
        break;
      }
    }
    if (!all_outputs_dead) {
      continue;
    }
    dead_ops.insert(prod->id);
    for (::ml_drift::ir::IrTensorId in_id : prod->inputs) {
      worklist.push_back(in_id);
    }
  }

  // Phase 2: Shrink `dead_ops` to the maximal subset that can be removed via
  // `IrModel::RemoveOp` without triggering any of its side-effect hazards:
  //   1) Adding an internal output of a still-live producer to
  //      `model->outputs()`.
  //   2) Tombstoning a shared constant (`buffer_source.is_shared`), which
  //      would crash `InitializeExternalSharedConstantTensors`.
  //   3) Erasing and tombstoning a pass-through graph output (`!producer` and
  //      in `orig_graph_outputs`).
  bool changed = true;
  while (changed && !dead_ops.empty()) {
    changed = false;
    std::vector<::ml_drift::ir::IrOpId> to_keep;
    for (::ml_drift::ir::IrOpId op_id : dead_ops) {
      const ::ml_drift::ir::IrOp* op = model->op(op_id);
      if (op == nullptr) {
        to_keep.push_back(op_id);
        continue;
      }
      bool must_keep = false;
      for (::ml_drift::ir::IrTensorId out_id : op->outputs) {
        const ::ml_drift::ir::IrTensor* out_t = model->tensor(out_id);
        if (orig_graph_outputs.contains(out_id) || out_t == nullptr ||
            !all_consumers_in_dead_ops(out_t)) {
          must_keep = true;
          break;
        }
      }
      if (!must_keep) {
        for (::ml_drift::ir::IrTensorId in_id : op->inputs) {
          const ::ml_drift::ir::IrTensor* in_t = model->tensor(in_id);
          if (in_t == nullptr || !all_consumers_in_dead_ops(in_t)) {
            continue;
          }
          if (in_t->producer.has_value()) {
            if (!dead_ops.contains(*in_t->producer) &&
                !orig_graph_outputs.contains(in_id)) {
              must_keep = true;
              break;
            }
          } else {
            if (in_t->buffer_source.is_shared ||
                orig_graph_outputs.contains(in_id)) {
              must_keep = true;
              break;
            }
          }
        }
      }
      if (must_keep) {
        to_keep.push_back(op_id);
      }
    }
    if (!to_keep.empty()) {
      changed = true;
      for (::ml_drift::ir::IrOpId op_id : to_keep) {
        dead_ops.erase(op_id);
      }
    }
  }

  // Phase 3: Remove surviving dead ops in consumer-before-producer order so
  // intermediate tensors are tombstoned cleanly and never left in `outputs()`.
  while (!dead_ops.empty()) {
    std::vector<::ml_drift::ir::IrOpId> ready;
    for (::ml_drift::ir::IrOpId op_id : dead_ops) {
      const ::ml_drift::ir::IrOp* op = model->op(op_id);
      if (op == nullptr) {
        ready.push_back(op_id);
        continue;
      }
      bool outputs_consumerless = true;
      for (::ml_drift::ir::IrTensorId out_id : op->outputs) {
        const ::ml_drift::ir::IrTensor* out_t = model->tensor(out_id);
        if (out_t != nullptr && !out_t->consumers.empty()) {
          outputs_consumerless = false;
          break;
        }
      }
      if (outputs_consumerless) {
        ready.push_back(op_id);
      }
    }
    if (ready.empty()) {
      break;
    }
    for (::ml_drift::ir::IrOpId op_id : ready) {
      dead_ops.erase(op_id);
      if (model->op(op_id) != nullptr) {
        ABSL_RETURN_IF_ERROR(model->RemoveOp(op_id));
      }
    }
  }

  return absl::OkStatus();
}

}  // namespace ir
}  // namespace litert::ml_drift
