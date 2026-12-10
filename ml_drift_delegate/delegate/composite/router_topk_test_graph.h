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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_ROUTER_TOPK_TEST_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_ROUTER_TOPK_TEST_GRAPH_H_

#include <initializer_list>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/router_topk.h"

namespace litert::ml_drift::testing {

struct RouterGraph {
  using Node = ::ml_drift::Node;
  using Value = ::ml_drift::Value;
  using Type = ::ml_drift::DataType;
  using Op = ::ml_drift::OperationType;

  Value* NewValue(int channels, Type type = Type::kFloat32) {
    auto* v = graph.NewValue();
    v->tensor.shape = ::ml_drift::BHWC(1, 1, tokens, channels);
    v->tensor.type = type;
    return v;
  }

  Node* Add(const std::string& type, std::initializer_list<Value*> inputs,
            std::initializer_list<Value*> outputs) {
    auto* node = graph.NewNode();
    node->operation.type = type;
    for (auto* v : inputs) graph.AddConsumer(node->id, v->id);
    for (auto* v : outputs) graph.SetProducer(node->id, v->id);
    return node;
  }

  explicit RouterGraph(int channels = 256, int k = 8, int tokens = 1)
      : tokens(tokens),
        logits(NewValue(channels)),
        prob(NewValue(channels)),
        selected(NewValue(k)),
        ids(NewValue(k, Type::kInt32)),
        weights(NewValue(k)) {
    sm->operation.attributes =
        ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kChannels};
    top->operation.attributes = ::ml_drift::TopKAttributes{k};
  }

  void AddNormalization() {
    sum = Add(ToString(Op::kReduceSum), {selected}, {total});
    div = Add(ToString(Op::kDiv), {selected, total}, {weights});
    sum->operation.attributes =
        ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
  }

  Node* AddExperts(int count = 256) {
    MoeExpertsAttributes attr;
    attr.num_experts = count;
    attr.num_active_experts = weights->tensor.shape.c;
    attr.model_dim = attr.hidden_dim = 4;
    auto new_table = [&] {
      auto* table = NewValue(4);
      table->tensor.shape = ::ml_drift::BHWC(4, count, 1, 4);
      return table;
    };
    auto* scale = NewValue(count);
    scale->tensor.shape.w = 1;
    Node* moe = Add(kMoeExpertsType,
                    {NewValue(4), weights, ids, new_table(), new_table(),
                     new_table(), scale},
                    {NewValue(4)});
    moe->operation.attributes = attr;
    return moe;
  }

  // Lower just the routing slice after pattern matching with the real MoE
  // input slots. This exposes its two results for old/new comparisons.
  absl::Status Lower(bool fused, const ::ml_drift::GpuInfo& gpu,
                     const ::ml_drift::CreateGpuModelInfo& info,
                     ::ml_drift::GpuModel* model) {
    AddNormalization();
    Node* moe = AddExperts();
    if (fused) {
      ABSL_RETURN_IF_ERROR(FuseRouterTopK(&graph));
      if (sm->operation.type != kRouterTopKType) {
        return absl::InternalError("Router pattern did not match");
      }
    }
    const auto expert_inputs = graph.FindInputs(moe->id);
    Value* expert_output = graph.FindOutputs(moe->id)[0];
    ABSL_RETURN_IF_ERROR(graph.DeleteNode(moe->id));
    ABSL_RETURN_IF_ERROR(graph.DeleteValue(expert_output->id));
    for (Value* input : expert_inputs) {
      if (input != weights && input != ids) {
        ABSL_RETURN_IF_ERROR(graph.DeleteValue(input->id));
      }
    }
    LiteRtOpSelector selector(&info, &gpu);
    return ::ml_drift::GraphToGpuModel(graph, info, gpu, model, &selector);
  }

  ::ml_drift::GraphFloat32 graph;
  const int tokens;
  Value* logits;
  Value* prob;
  Value* selected;
  Value* ids;
  Value* total = NewValue(1);
  Value* weights;
  Node* sm = Add(ToString(Op::kSoftmax), {logits}, {prob});
  Node* top = Add(ToString(Op::kTopK), {prob}, {selected, ids});
  Node* sum = nullptr;
  Node* div = nullptr;
};

}  // namespace litert::ml_drift::testing

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_ROUTER_TOPK_TEST_GRAPH_H_
