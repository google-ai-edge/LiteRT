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

#include "ml_drift_delegate/delegate/composite/deduplicate_kronecker_rotations.h"

#include <any>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/graph_transform_utils.h"
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"

namespace litert::ml_drift {
namespace {

template <typename TensorIdT>
struct RotationKey {
  TensorIdT src_id;
  int inner_size = 0;
  int outer_size = 0;
  std::vector<uint32_t> inner_bits;
  std::vector<uint32_t> outer_bits;

  bool operator==(const RotationKey& other) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const RotationKey& key) {
    return H::combine(std::move(h), key.src_id, key.inner_size, key.outer_size,
                      key.inner_bits, key.outer_bits);
  }
};

std::optional<std::vector<uint32_t>> EncodeCanonicalFloatBits(
    const std::vector<float>& values) {
  std::vector<uint32_t> bits;
  bits.reserve(values.size());
  for (float v : values) {
    if (std::isnan(v)) {
      return std::nullopt;
    }
    const float norm = (v == 0.0f) ? 0.0f : v;
    uint32_t raw = 0;
    std::memcpy(&raw, &norm, sizeof(raw));
    bits.push_back(raw);
  }
  return bits;
}

template <typename TensorIdT>
std::optional<RotationKey<TensorIdT>> BuildRotationKey(
    TensorIdT src_id, const std::any& attr_any) {
  if (attr_any.type() != typeid(KroneckerRotationAttributes)) {
    return std::nullopt;
  }
  const auto& attr =
      std::any_cast<const KroneckerRotationAttributes&>(attr_any);
  auto inner_bits = EncodeCanonicalFloatBits(attr.inner_weights);
  if (!inner_bits.has_value()) {
    return std::nullopt;
  }
  auto outer_bits = EncodeCanonicalFloatBits(attr.outer_weights);
  if (!outer_bits.has_value()) {
    return std::nullopt;
  }
  RotationKey<TensorIdT> key;
  key.src_id = src_id;
  key.inner_size = attr.inner_size;
  key.outer_size = attr.outer_size;
  key.inner_bits = std::move(*inner_bits);
  key.outer_bits = std::move(*outer_bits);
  return key;
}

}  // namespace

absl::Status DeduplicateKroneckerRotations(::ml_drift::GraphFloat32* graph) {
  if (graph == nullptr) {
    return absl::OkStatus();
  }

  absl::flat_hash_set<::ml_drift::ValueId> orig_graph_outputs;
  for (const ::ml_drift::Value* out : graph->outputs()) {
    if (out != nullptr) {
      orig_graph_outputs.insert(out->id);
    }
  }

  std::vector<::ml_drift::NodeId> node_ids;
  for (const ::ml_drift::Node* node : graph->nodes()) {
    if (node != nullptr && node->operation.type == kKroneckerRotationType) {
      node_ids.push_back(node->id);
    }
  }

  absl::flat_hash_map<RotationKey<::ml_drift::ValueId>, ::ml_drift::Value*>
      canonical_outputs;
  for (::ml_drift::NodeId node_id : node_ids) {
    ::ml_drift::Node* node = graph->GetNode(node_id);
    if (node == nullptr || node->operation.type != kKroneckerRotationType) {
      continue;
    }
    const auto inputs = graph->FindInputs(node->id);
    const auto outputs = graph->FindOutputs(node->id);
    if (inputs.size() != 1 || outputs.size() != 1 || inputs[0] == nullptr ||
        outputs[0] == nullptr) {
      continue;
    }
    ::ml_drift::Value* raw_src = inputs[0];
    ::ml_drift::Value* peeled_src = PeelCopy(graph, raw_src);
    if (peeled_src == nullptr) {
      continue;
    }
    ::ml_drift::Value* dup_out = outputs[0];
    if (peeled_src->tensor.shape != raw_src->tensor.shape ||
        peeled_src->tensor.type != raw_src->tensor.type) {
      continue;
    }

    auto key = BuildRotationKey(peeled_src->id, node->operation.attributes);
    if (!key.has_value()) {
      continue;
    }

    auto [it, inserted] = canonical_outputs.emplace(std::move(*key), dup_out);
    if (inserted) {
      continue;
    }
    ::ml_drift::Value* canon_out = it->second;
    if (canon_out == nullptr ||
        canon_out->tensor.shape != dup_out->tensor.shape ||
        canon_out->tensor.type != dup_out->tensor.type) {
      continue;
    }
    if (orig_graph_outputs.contains(dup_out->id) ||
        graph->IsGraphOutput(dup_out->id)) {
      continue;
    }

    const auto consumers = graph->FindConsumers(dup_out->id);
    bool can_replace_all = true;
    for (const ::ml_drift::Node* consumer : consumers) {
      if (consumer == nullptr) {
        can_replace_all = false;
        break;
      }
      int dup_occurrences = 0;
      for (const ::ml_drift::Value* in_val : graph->FindInputs(consumer->id)) {
        if (in_val == canon_out) {
          can_replace_all = false;
          break;
        }
        if (in_val == dup_out) {
          ++dup_occurrences;
        }
      }
      if (!can_replace_all || dup_occurrences != 1) {
        can_replace_all = false;
        break;
      }
    }
    if (!can_replace_all) {
      continue;
    }

    for (::ml_drift::Node* consumer : consumers) {
      ABSL_RETURN_IF_ERROR(
          graph->ReplaceInput(consumer->id, dup_out->id, canon_out->id));
    }
    if (orig_graph_outputs.contains(canon_out->id) &&
        !graph->IsGraphOutput(canon_out->id)) {
      graph->AddKnownGraphOutput(canon_out);
    }
    const ::ml_drift::ValueId raw_src_id = raw_src->id;
    const ::ml_drift::ValueId peeled_src_id = peeled_src->id;
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(node->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(dup_out->id));
    if (raw_src_id != peeled_src_id) {
      ABSL_RETURN_IF_ERROR(
          PruneDeadNodes(graph, {raw_src_id}, orig_graph_outputs));
    }
  }
  return absl::OkStatus();
}

namespace ir {

absl::Status DeduplicateKroneckerRotations(::ml_drift::ir::IrModel* model) {
  if (model == nullptr) {
    return absl::OkStatus();
  }

  absl::flat_hash_set<::ml_drift::ir::IrTensorId> orig_graph_outputs(
      model->outputs().begin(), model->outputs().end());

  std::vector<::ml_drift::ir::IrOpId> op_ids;
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr != nullptr && op_ptr->name == kKroneckerRotationType) {
      op_ids.push_back(op_ptr->id);
    }
  }

  absl::flat_hash_map<RotationKey<::ml_drift::ir::IrTensorId>,
                      ::ml_drift::ir::IrTensorId>
      canonical_outputs;
  for (::ml_drift::ir::IrOpId op_id : op_ids) {
    ::ml_drift::ir::IrOp* op =
        op_id < model->ops().size() ? model->ops()[op_id].get() : nullptr;
    if (op == nullptr || op->name != kKroneckerRotationType) {
      continue;
    }
    if (op->inputs.size() != 1 || op->outputs.size() != 1) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId raw_src_id = op->inputs[0];
    const ::ml_drift::ir::IrTensorId peeled_src_id =
        PeelCopy(model, raw_src_id);
    const ::ml_drift::ir::IrTensorId dup_out_id = op->outputs[0];
    const ::ml_drift::ir::IrTensor* raw_src = model->tensor(raw_src_id);
    const ::ml_drift::ir::IrTensor* peeled_src = model->tensor(peeled_src_id);
    const ::ml_drift::ir::IrTensor* dup_out = model->tensor(dup_out_id);
    if (raw_src == nullptr || peeled_src == nullptr || dup_out == nullptr) {
      continue;
    }
    if (peeled_src->desc.GetBHWCShape() != raw_src->desc.GetBHWCShape() ||
        peeled_src->desc.GetDataType() != raw_src->desc.GetDataType()) {
      continue;
    }

    auto key = BuildRotationKey(peeled_src_id, op->attr);
    if (!key.has_value()) {
      continue;
    }

    auto [it, inserted] =
        canonical_outputs.emplace(std::move(*key), dup_out_id);
    if (inserted) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId canon_out_id = it->second;
    const ::ml_drift::ir::IrTensor* canon_out = model->tensor(canon_out_id);
    if (canon_out == nullptr ||
        canon_out->desc.GetBHWCShape() != dup_out->desc.GetBHWCShape() ||
        canon_out->desc.GetDataType() != dup_out->desc.GetDataType()) {
      continue;
    }
    if (orig_graph_outputs.contains(dup_out_id) ||
        model->IsGraphOutput(dup_out_id)) {
      continue;
    }

    const std::vector<::ml_drift::ir::IrOpId> consumers(
        dup_out->consumers.begin(), dup_out->consumers.end());
    for (::ml_drift::ir::IrOpId consumer_id : consumers) {
      ABSL_RETURN_IF_ERROR(
          model->ReplaceInput(consumer_id, dup_out_id, canon_out_id));
    }

    ClearOpInPlace(model, op);
    ABSL_RETURN_IF_ERROR(model->RemoveOp(op_id));
    ABSL_RETURN_IF_ERROR(
        DeleteOrphanedTensor(model, dup_out_id, orig_graph_outputs));
    if (raw_src_id != peeled_src_id) {
      ABSL_RETURN_IF_ERROR(
          PruneDeadOps(model, {raw_src_id}, orig_graph_outputs));
    }
  }
  return absl::OkStatus();
}

}  // namespace ir
}  // namespace litert::ml_drift
