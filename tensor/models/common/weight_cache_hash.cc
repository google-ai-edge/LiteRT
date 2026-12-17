/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/weight_cache_hash.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic_graph.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/tensor_hash.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common::weight_cache_internal {
namespace {

void HashNamedWeightInfo(const graph::TensorInformation& info,
                         uint64_t* hash_state) {
  graph::hash_internal::HashConstantTensorInfo(
      info, /*raw_data=*/nullptr, /*raw_size=*/0,
      /*include_name=*/true, hash_state);
}

// Iteratively traverses the subgraph rooted at `t` in post-order (avoiding
// deep recursion on constrained stacks such as 512 KiB iOS GCD workers),
// collecting every named constant weight tensor into `named_weights` and
// folding op metadata plus constant operands into `ordered_ops_hash`.
// `named_weights` captures the unordered set of named checkpoint weights
// (sorted later for order-independent identity), while `ordered_ops_hash` also
// distinguishes unnamed constant biases and changes in op attributes or weight
// binding order.
void CollectNamedAndOrderedSubgraphWeights(
    const graph::Tensor& t,
    absl::flat_hash_set<const graph::TensorGroup*>* visited,
    absl::flat_hash_map<absl::string_view, const graph::TensorInformation*>*
        named_weights,
    uint64_t* ordered_ops_hash) {
  if (t.group == nullptr || !visited->insert(t.group.get()).second) {
    return;
  }
  struct Frame {
    const std::shared_ptr<graph::TensorGroup>* group;
    size_t next_input;
  };
  std::vector<Frame> stack;
  stack.push_back({&t.group, 0});
  while (!stack.empty()) {
    Frame& top = stack.back();
    const std::shared_ptr<graph::TensorGroup>& group = *top.group;
    const std::shared_ptr<graph::Operation>& op = group->producer;
    if (op != nullptr && top.next_input < op->inputs.size()) {
      const graph::Tensor& input = op->inputs[top.next_input++];
      if (input.group != nullptr && visited->insert(input.group.get()).second) {
        stack.push_back({&input.group, 0});
      }
      continue;
    }
    stack.pop_back();
    if (op == nullptr) {
      for (const graph::TensorInformation& info : group->tensor_infos) {
        if (info.buffer == nullptr || info.name.empty()) continue;
        named_weights->try_emplace(info.name, &info);
      }
      continue;
    }
    auto hash_const_operand = [&](size_t idx) {
      if (idx >= op->inputs.size()) {
        FnvMixScalar(ordered_ops_hash, uint8_t{0});
        return;
      }
      const graph::Tensor& in = op->inputs[idx];
      if (in.group == nullptr || in.group->producer != nullptr) {
        FnvMixScalar(ordered_ops_hash, uint8_t{0});
        return;
      }
      if (absl::StatusOr<const graph::TensorInformation&> info =
              graph::GetInfo(in);
          !info.ok() || info->buffer == nullptr) {
        FnvMixScalar(ordered_ops_hash, uint8_t{0});
      } else {
        FnvMixScalar(ordered_ops_hash, uint8_t{1});
        HashNamedWeightInfo(*info, ordered_ops_hash);
      }
    };

    if (auto fc = op->As<graph::FullyConnectedOperation>(); fc.ok()) {
      FnvMixScalar(ordered_ops_hash, uint32_t{1});
      FnvMixScalar(ordered_ops_hash, static_cast<int32_t>(fc->activation));
      FnvMixScalar(ordered_ops_hash, fc->asymmetric_quantize_inputs);
      FnvMixScalar(ordered_ops_hash, static_cast<int32_t>(fc->weights_format));
      hash_const_operand(1);
      hash_const_operand(2);
    } else if (auto conv = op->As<graph::Conv2DOperation>(); conv.ok()) {
      FnvMixScalar(ordered_ops_hash, uint32_t{2});
      FnvMixScalar(ordered_ops_hash, static_cast<int32_t>(conv->activation));
      hash_const_operand(1);
      hash_const_operand(2);
    } else if (auto dw = op->As<graph::DepthwiseConv2DOperation>(); dw.ok()) {
      FnvMixScalar(ordered_ops_hash, uint32_t{3});
      FnvMixScalar(ordered_ops_hash, static_cast<int32_t>(dw->activation));
      hash_const_operand(1);
      hash_const_operand(2);
    } else if (auto bmm = op->As<graph::BatchMatMulOperation>();
               bmm.ok() && op->inputs.size() >= 2 &&
               op->inputs[1].group != nullptr &&
               op->inputs[1].group->producer == nullptr) {
      FnvMixScalar(ordered_ops_hash, uint32_t{4});
      FnvMixScalar(ordered_ops_hash, bmm->adj_x);
      FnvMixScalar(ordered_ops_hash, bmm->adj_y);
      hash_const_operand(1);
    }
  }
}

}  // namespace

void HashDecoderLayoutAndWeights(const DecoderLayout& layout,
                                 absl::Span<const TensorHandle> output_handles,
                                 uint64_t* h) {
  FnvMixScalar(h, layout.hidden_size);
  FnvMixScalar(h, layout.vocab_size);
  FnvMixScalar(h, layout.rotary_dim);
  FnvMixScalar(h, layout.rope_theta);
  FnvMixScalar(h, layout.rope_proportion);
  FnvMixScalar(h, layout.local_rotary_dim);
  FnvMixScalar(h, layout.local_rope_theta);
  FnvMixScalar(h, layout.local_rope_proportion);
  FnvMixScalar(h, layout.local_sliding_window);
  FnvMixScalar(h, layout.per_layer_input_dim);
  // Only mixed when set, so existing caches of layouts without an explicit
  // total width keep their hash.
  if (layout.per_layer_input_total_dim > 0) {
    // A tag keeps the extra field from colliding with the layer fields below.
    constexpr int32_t kPerLayerInputTotalDimTag = 0x504c4954;  // "PLIT"
    FnvMixScalar(h, kPerLayerInputTotalDimTag);
    FnvMixScalar(h, layout.per_layer_input_total_dim);
  }
  FnvMixScalar(h, layout.num_layers());
  for (const LayerStateSpec& spec : layout.layers) {
    FnvMixScalar(h, static_cast<int32_t>(spec.kind));
    FnvMixScalar(h, spec.num_kv_heads);
    if (spec.value_num_kv_heads > 0 &&
        spec.value_num_kv_heads != spec.num_kv_heads) {
      constexpr int32_t kValueNumKvHeadsTag = 0x564b5648;  // "VKVH"
      FnvMixScalar(h, kValueNumKvHeadsTag);
      FnvMixScalar(h, spec.value_num_kv_heads);
    }
    FnvMixScalar(h, spec.head_dim);
    FnvMixScalar(h, spec.sliding_window);
    FnvMixScalar(h, static_cast<uint64_t>(spec.conv_state_shape.size()));
    for (int32_t dim : spec.conv_state_shape) {
      FnvMixScalar(h, dim);
    }
    FnvMixScalar(h, static_cast<uint64_t>(spec.recurrent_state_shape.size()));
    for (int32_t dim : spec.recurrent_state_shape) {
      FnvMixScalar(h, dim);
    }
  }
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  absl::flat_hash_map<absl::string_view, const graph::TensorInformation*>
      named_weights;
  uint64_t ordered_ops_hash = kFnvOffsetBasis;
  for (const TensorHandle& out : output_handles) {
    CollectNamedAndOrderedSubgraphWeights(out.GetRaw(), &visited,
                                          &named_weights, &ordered_ops_hash);
  }
  std::vector<absl::string_view> sorted_names;
  sorted_names.reserve(named_weights.size());
  for (const auto& [name, _] : named_weights) {
    sorted_names.push_back(name);
  }
  std::sort(sorted_names.begin(), sorted_names.end());
  for (absl::string_view name : sorted_names) {
    HashNamedWeightInfo(*named_weights[name], h);
  }
  FnvMixScalar(h, ordered_ops_hash);
}

}  // namespace litert::tensor::models::common::weight_cache_internal
