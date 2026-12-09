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

#include "ml_drift_delegate/delegate/deduplicate_gpu_quantize.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/arguments.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Arguments;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuNode;
using ::ml_drift::GPUOperation;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::ValueId;

bool TensorDescFullyEqual(const TensorDescriptor& a,
                          const TensorDescriptor& b) {
  return a == b && a.GetBHWDCShape() == b.GetBHWDCShape();
}

bool HasNanFloatArgs(const Arguments& args) {
  for (const auto& [name, val] : args.GetFloatValues()) {
    if (std::isnan(val.value)) {
      return true;
    }
  }
  return false;
}

bool ScalarArgsEqual(const Arguments& a, const Arguments& b) {
  if (a.GetIntValues().size() != b.GetIntValues().size() ||
      a.GetUintValues().size() != b.GetUintValues().size() ||
      a.GetFloatValues().size() != b.GetFloatValues().size() ||
      a.GetHalfValues().size() != b.GetHalfValues().size()) {
    return false;
  }
  for (const auto& [k, va] : a.GetIntValues()) {
    auto it = b.GetIntValues().find(k);
    if (it == b.GetIntValues().end() || va.value != it->second.value) {
      return false;
    }
  }
  for (const auto& [k, va] : a.GetUintValues()) {
    auto it = b.GetUintValues().find(k);
    if (it == b.GetUintValues().end() || va.value != it->second.value) {
      return false;
    }
  }
  for (const auto& [k, va] : a.GetFloatValues()) {
    auto it = b.GetFloatValues().find(k);
    if (it == b.GetFloatValues().end()) {
      return false;
    }
    uint32_t bits_a = 0;
    uint32_t bits_b = 0;
    std::memcpy(&bits_a, &va.value, sizeof(bits_a));
    std::memcpy(&bits_b, &it->second.value, sizeof(bits_b));
    if (bits_a != bits_b) {
      return false;
    }
  }
  for (const auto& [k, va] : a.GetHalfValues()) {
    auto it = b.GetHalfValues().find(k);
    if (it == b.GetHalfValues().end()) {
      return false;
    }
    uint16_t bits_a = 0;
    uint16_t bits_b = 0;
    std::memcpy(&bits_a, &va.value, sizeof(bits_a));
    std::memcpy(&bits_b, &it->second.value, sizeof(bits_b));
    if (bits_a != bits_b) {
      return false;
    }
  }
  return true;
}

enum class QuantizeMatchKind {
  kNone,
  kReuseCanonical,
  kPromoteCanonical,
};

bool ParamsDescMatchesExceptSumChannel(const TensorDescriptor& a,
                                       const TensorDescriptor& b) {
  if (!(a == b)) {
    return false;
  }
  const auto sa = a.GetBHWDCShape();
  const auto sb = b.GetBHWDCShape();
  if (sa.b != sb.b || sa.h != sb.h || sa.w != sb.w || sa.d != sb.d) {
    return false;
  }
  return (sa.c == 2 && sb.c == 3) || (sa.c == 3 && sb.c == 2);
}

// Verifies that `code_with_sum` is the exact `calculate_sum = true` superset
// of `code_without_sum` (from `quantize_and_dequantize.cc`, either before or
// after `ResolveArgs`), producing bit-identical quantized activations and
// `dst_params.xy` while also writing the activation sum to `dst_params.z` in
// the same 1-slice 4-channel tensor.
bool IsCalculateSumUpgrade(absl::string_view code_without_sum,
                           absl::string_view code_with_sum) {
  constexpr absl::string_view kSumDecl = "  int sum = 0;\n";
  const size_t pos_no = code_without_sum.find(kSumDecl);
  const size_t pos_yes = code_with_sum.find(kSumDecl);
  if (pos_no == absl::string_view::npos || pos_no != pos_yes ||
      code_without_sum.substr(0, pos_no) != code_with_sum.substr(0, pos_yes)) {
    return false;
  }
  const size_t quant_start = pos_no + kSumDecl.size();
  const size_t sum_x_pos =
      code_with_sum.find("sum += src_quantized.x;", quant_start);
  if (sum_x_pos == absl::string_view::npos) {
    return false;
  }
  const size_t sum_if_pos = code_with_sum.rfind("    if (S < ", sum_x_pos);
  if (sum_if_pos == absl::string_view::npos || sum_if_pos < quant_start) {
    return false;
  }
  const absl::string_view quant_body =
      code_with_sum.substr(quant_start, sum_if_pos - quant_start);
  if (quant_body.empty() ||
      code_without_sum.substr(quant_start, quant_body.size()) != quant_body) {
    return false;
  }
  constexpr absl::string_view kSumIfEnd = "    }\n";
  const size_t sum_if_end = code_with_sum.find(kSumIfEnd, sum_x_pos);
  if (sum_if_end == absl::string_view::npos) {
    return false;
  }
  const size_t write_start_no = quant_start + quant_body.size();
  const size_t write_start_yes = sum_if_end + kSumIfEnd.size();
  constexpr absl::string_view kLoopEnd = "\n  }\n";
  const size_t loop_end_no = code_without_sum.find(kLoopEnd, write_start_no);
  const size_t loop_end_yes = code_with_sum.find(kLoopEnd, write_start_yes);
  if (loop_end_no == absl::string_view::npos ||
      loop_end_yes == absl::string_view::npos ||
      code_without_sum.substr(write_start_no, loop_end_no - write_start_no) !=
          code_with_sum.substr(write_start_yes,
                               loop_end_yes - write_start_yes)) {
    return false;
  }
  if (absl::StrContains(code_without_sum, "final_value.z") ||
      !absl::StrContains(code_without_sum, "final_value.x =") ||
      !absl::StrContains(code_with_sum, "final_value.x =")) {
    return false;
  }
  const size_t y_pos_no = code_without_sum.find("final_value.y =", loop_end_no);
  const size_t y_pos_yes = code_with_sum.find("final_value.y =", loop_end_yes);
  const size_t z_pos_yes = code_with_sum.find("final_value.z =", loop_end_yes);
  if (y_pos_no == absl::string_view::npos ||
      y_pos_yes == absl::string_view::npos ||
      z_pos_yes == absl::string_view::npos || z_pos_yes <= y_pos_yes) {
    return false;
  }
  const size_t y_nl_no = code_without_sum.find('\n', y_pos_no);
  const size_t z_nl_yes = code_with_sum.find('\n', z_pos_yes);
  if (y_nl_no == absl::string_view::npos ||
      z_nl_yes == absl::string_view::npos) {
    return false;
  }
  auto trim_leading_ws = [](absl::string_view s) {
    while (!s.empty() &&
           (s.front() == ' ' || s.front() == '\t' || s.front() == '\n')) {
      s.remove_prefix(1);
    }
    return s;
  };
  return trim_leading_ws(code_without_sum.substr(y_nl_no)) ==
         trim_leading_ws(code_with_sum.substr(z_nl_yes));
}

QuantizeMatchKind MatchQuantizeNodes(const GpuNode& canon, const GpuNode& node,
                                     const GpuModel& gpu_model) {
  if (canon.inputs[0] != node.inputs[0] || canon.name != node.name ||
      canon.optional_tag != node.optional_tag) {
    return QuantizeMatchKind::kNone;
  }
  const GPUOperation& op_a = *canon.gpu_operation;
  const GPUOperation& op_b = *node.gpu_operation;
  if (op_a.work_group_size_ != op_b.work_group_size_ ||
      op_a.tensor_to_grid_ != op_b.tensor_to_grid_ ||
      op_a.compiler_options_ != op_b.compiler_options_ ||
      op_a.GetSrcTensorsNames() != op_b.GetSrcTensorsNames() ||
      op_a.GetDstTensorsNames() != op_b.GetDstTensorsNames() ||
      op_a.GetDstTensorsNames().size() != 2 ||
      !ScalarArgsEqual(op_a.args_, op_b.args_)) {
    return QuantizeMatchKind::kNone;
  }
  // `outputs[0]` (the quantized activations tensor) must always match exactly.
  const auto it_q_a = gpu_model.tensors.find(canon.outputs[0]);
  const auto it_q_b = gpu_model.tensors.find(node.outputs[0]);
  const auto it_p_a = gpu_model.tensors.find(canon.outputs[1]);
  const auto it_p_b = gpu_model.tensors.find(node.outputs[1]);
  if (it_q_a == gpu_model.tensors.end() || it_q_b == gpu_model.tensors.end() ||
      it_p_a == gpu_model.tensors.end() || it_p_b == gpu_model.tensors.end() ||
      !TensorDescFullyEqual(it_q_a->second, it_q_b->second)) {
    return QuantizeMatchKind::kNone;
  }
  const std::vector<std::string>& dst_names = op_a.GetDstTensorsNames();
  TensorDescriptor op_q_a;
  TensorDescriptor op_q_b;
  TensorDescriptor op_p_a;
  TensorDescriptor op_p_b;
  if (!op_a.GetTensorDescriptor(dst_names[0], &op_q_a).ok() ||
      !op_b.GetTensorDescriptor(dst_names[0], &op_q_b).ok() ||
      !op_a.GetTensorDescriptor(dst_names[1], &op_p_a).ok() ||
      !op_b.GetTensorDescriptor(dst_names[1], &op_p_b).ok() ||
      !TensorDescFullyEqual(op_q_a, op_q_b)) {
    return QuantizeMatchKind::kNone;
  }
  if (op_a.code_ == op_b.code_ &&
      TensorDescFullyEqual(it_p_a->second, it_p_b->second) &&
      TensorDescFullyEqual(op_p_a, op_p_b)) {
    return QuantizeMatchKind::kReuseCanonical;
  }
  if (!ParamsDescMatchesExceptSumChannel(it_p_a->second, it_p_b->second) ||
      !ParamsDescMatchesExceptSumChannel(op_p_a, op_p_b)) {
    return QuantizeMatchKind::kNone;
  }
  const int ca = it_p_a->second.GetBHWDCShape().c;
  const int cb = it_p_b->second.GetBHWDCShape().c;
  if (op_p_a.GetBHWDCShape().c != ca || op_p_b.GetBHWDCShape().c != cb) {
    return QuantizeMatchKind::kNone;
  }
  if (ca == 3 && cb == 2 && IsCalculateSumUpgrade(op_b.code_, op_a.code_)) {
    return QuantizeMatchKind::kReuseCanonical;
  }
  if (ca == 2 && cb == 3 && IsCalculateSumUpgrade(op_a.code_, op_b.code_)) {
    return QuantizeMatchKind::kPromoteCanonical;
  }
  return QuantizeMatchKind::kNone;
}

void CollectSubgraphValueIds(const GpuModel& subgraph,
                             absl::flat_hash_set<ValueId>* ids) {
  for (const auto& [id, ref] : subgraph.input_ids_and_refs) {
    ids->insert(id);
  }
  for (const auto& [id, ref] : subgraph.output_ids_and_refs) {
    ids->insert(id);
  }
  for (const GpuNode& node : subgraph.nodes) {
    for (ValueId id : node.inputs) ids->insert(id);
    for (ValueId id : node.outputs) ids->insert(id);
  }
  for (const auto& [name, nested] : subgraph.subgraphs) {
    CollectSubgraphValueIds(nested, ids);
  }
}

int DeduplicateSingleGpuModel(const CreateGpuModelInfo& create_info,
                              GpuModel* gpu_model) {
  if (gpu_model == nullptr || gpu_model->nodes.size() < 2) {
    return 0;
  }

  // Protect model boundary, external, and subgraph-referenced tensors so we
  // only eliminate strictly internal transient quantize outputs.
  absl::flat_hash_set<ValueId> protected_ids;
  for (const auto& [id, ref] : gpu_model->input_ids_and_refs) {
    protected_ids.insert(id);
  }
  for (const auto& [id, ref] : gpu_model->output_ids_and_refs) {
    protected_ids.insert(id);
  }
  for (const auto& [id, desc] : create_info.predefined) {
    protected_ids.insert(id);
  }
  for (const auto& [id, tensor] : create_info.external_immutable_tensors) {
    protected_ids.insert(id);
  }
  for (const auto& [id, desc] : create_info.external_mutable_tensors) {
    protected_ids.insert(id);
  }
  for (const auto& [name, subgraph] : gpu_model->subgraphs) {
    CollectSubgraphValueIds(subgraph, &protected_ids);
  }

  // Track writes per tensor id to ensure source tensors are never mutated after
  // quantization and candidate outputs have a unique producer.
  absl::flat_hash_map<ValueId, int> write_count;
  absl::flat_hash_map<ValueId, size_t> last_write_idx;
  for (size_t i = 0; i < gpu_model->nodes.size(); ++i) {
    for (ValueId out_id : gpu_model->nodes[i].outputs) {
      ++write_count[out_id];
      last_write_idx[out_id] = i;
    }
  }

  auto is_eligible = [&](size_t idx) -> bool {
    const GpuNode& node = gpu_model->nodes[idx];
    if (node.gpu_operation == nullptr || !node.subgraph_id.empty()) {
      return false;
    }
    if (!absl::StartsWith(node.name, "quantize_") || node.inputs.size() != 1 ||
        node.outputs.size() != 2) {
      return false;
    }
    const ValueId src_id = node.inputs[0];
    const ValueId out0 = node.outputs[0];
    const ValueId out1 = node.outputs[1];
    if (src_id == out0 || src_id == out1 || out0 == out1) {
      return false;
    }
    if (create_info.external_mutable_tensors.contains(src_id)) {
      return false;
    }
    if (const auto it = write_count.find(src_id);
        it != write_count.end() && it->second > 1) {
      return false;
    }
    if (const auto it = last_write_idx.find(src_id);
        it != last_write_idx.end() && it->second >= idx) {
      return false;
    }
    for (ValueId out_id : {out0, out1}) {
      if (protected_ids.contains(out_id) ||
          gpu_model->const_tensors.contains(out_id) ||
          !gpu_model->tensors.contains(out_id)) {
        return false;
      }
      if (const auto it = write_count.find(out_id);
          it == write_count.end() || it->second != 1) {
        return false;
      }
    }
    if (!node.gpu_operation->args_.GetObjects().empty() ||
        HasNanFloatArgs(node.gpu_operation->args_)) {
      return false;
    }
    return true;
  };

  // Bucket canonical quantize node indices by `src_id` in topological order.
  absl::flat_hash_map<ValueId, std::vector<size_t>> canonical_by_src;
  absl::flat_hash_map<ValueId, ValueId> output_remap;
  std::vector<bool> remove_node(gpu_model->nodes.size(), false);
  std::vector<ValueId> dead_tensors;
  int eliminated = 0;

  for (size_t i = 0; i < gpu_model->nodes.size(); ++i) {
    if (!is_eligible(i)) {
      continue;
    }
    GpuNode& node = gpu_model->nodes[i];
    std::vector<size_t>& bucket = canonical_by_src[node.inputs[0]];
    bool matched = false;
    for (size_t canon_idx : bucket) {
      GpuNode& canon = gpu_model->nodes[canon_idx];
      const QuantizeMatchKind match =
          MatchQuantizeNodes(canon, node, *gpu_model);
      if (match != QuantizeMatchKind::kNone) {
        if (match == QuantizeMatchKind::kPromoteCanonical) {
          canon.gpu_operation = std::move(node.gpu_operation);
          gpu_model->tensors.at(canon.outputs[1])
              .SetBHWDCShape(
                  gpu_model->tensors.at(node.outputs[1]).GetBHWDCShape());
        }
        output_remap[node.outputs[0]] = canon.outputs[0];
        output_remap[node.outputs[1]] = canon.outputs[1];
        dead_tensors.push_back(node.outputs[0]);
        dead_tensors.push_back(node.outputs[1]);
        remove_node[i] = true;
        ++eliminated;
        matched = true;
        break;
      }
    }
    if (!matched) {
      bucket.push_back(i);
    }
  }

  if (eliminated == 0) {
    return 0;
  }

  // Rewrite all consumers to use the canonical outputs and compact `nodes`.
  std::vector<GpuNode> kept_nodes;
  kept_nodes.reserve(gpu_model->nodes.size() - eliminated);
  for (size_t i = 0; i < gpu_model->nodes.size(); ++i) {
    if (remove_node[i]) {
      continue;
    }
    GpuNode& node = gpu_model->nodes[i];
    for (ValueId& in_id : node.inputs) {
      if (const auto it = output_remap.find(in_id); it != output_remap.end()) {
        in_id = it->second;
      }
    }
    kept_nodes.push_back(std::move(node));
  }
  gpu_model->nodes = std::move(kept_nodes);

  for (ValueId dead_id : dead_tensors) {
    gpu_model->tensors.erase(dead_id);
  }
  return eliminated;
}

}  // namespace

int DeduplicateGpuQuantizeOps(const CreateGpuModelInfo& create_info,
                              GpuModel* gpu_model) {
  if (gpu_model == nullptr) {
    return 0;
  }
  int total = DeduplicateSingleGpuModel(create_info, gpu_model);
  for (auto& [name, subgraph] : gpu_model->subgraphs) {
    total += DeduplicateGpuQuantizeOps(create_info, &subgraph);
  }
  return total;
}

}  // namespace litert::ml_drift
