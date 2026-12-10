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

#include "ml_drift_delegate/delegate/composite/router_topk.h"

#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/transformations/model_transformations.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/custom_transformations.h"
#include "ml_drift_delegate/delegate/composite/router_topk_test_graph.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/tflite/model_builder_internal.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/stub_tflite_context.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"

namespace litert::ml_drift::testing {
namespace {

TEST(RouterTopK, RewritesOnlyTheRouterFeedingMoE) {
  RouterGraph r;
  r.AddNormalization();
  auto* moe = r.AddExperts();
  const auto expert_inputs = r.graph.FindInputs(moe->id);

  // A second router shares the logits and feeds a weighted gather.
  auto* probs = r.NewValue(256);
  auto* selected = r.NewValue(8);
  auto* ids = r.NewValue(8, RouterGraph::Type::kInt32);
  auto* total = r.NewValue(1);
  auto* weights = r.NewValue(8);
  auto* gathered = r.NewValue(8);
  auto* sm = r.Add(ToString(RouterGraph::Op::kSoftmax), {r.logits}, {probs});
  sm->operation.attributes = r.sm->operation.attributes;
  auto* top = r.Add(ToString(RouterGraph::Op::kTopK), {probs}, {selected, ids});
  top->operation.attributes = r.top->operation.attributes;
  auto* sum = r.Add(ToString(RouterGraph::Op::kReduceSum), {selected}, {total});
  sum->operation.attributes = r.sum->operation.attributes;
  auto* div =
      r.Add(ToString(RouterGraph::Op::kDiv), {selected, total}, {weights});
  auto* gather =
      r.Add(ToString(RouterGraph::Op::kGather), {r.logits, ids}, {gathered});
  gather->operation.attributes =
      ::ml_drift::GatherAttributes{::ml_drift::Axis::kChannels};
  auto* mul = r.Add(ToString(RouterGraph::Op::kMul), {gathered, weights},
                    {r.NewValue(8)});

  ASSERT_TRUE(FuseRouterTopK(&r.graph).ok());
  ASSERT_EQ(r.graph.nodes(), (std::vector<RouterGraph::Node*>{
                                 r.sm, moe, sm, top, sum, div, gather, mul}));
  EXPECT_EQ(r.sm->operation.type, kRouterTopKType);
  EXPECT_EQ(r.graph.FindInputs(r.sm->id),
            (std::vector<RouterGraph::Value*>{r.logits}));
  EXPECT_EQ(r.graph.FindOutputs(r.sm->id),
            (std::vector<RouterGraph::Value*>{r.weights, r.ids}));
  EXPECT_EQ(r.graph.FindInputs(moe->id), expert_inputs);
  EXPECT_EQ(sm->operation.type, ToString(RouterGraph::Op::kSoftmax));
  EXPECT_EQ(r.graph.FindProducer(ids->id), top);
  EXPECT_EQ(r.graph.FindProducer(weights->id), div);
}

// Check both the node identities and the producers of the routing results.
void ExpectOriginalRouter(RouterGraph& r) {
  const auto before = r.graph.nodes();
  const auto* weights_producer = r.graph.FindProducer(r.weights->id);
  const auto* ids_producer = r.graph.FindProducer(r.ids->id);
  ASSERT_TRUE(FuseRouterTopK(&r.graph).ok());
  ASSERT_EQ(r.graph.nodes(), before);
  EXPECT_EQ(r.sm->operation.type, ToString(RouterGraph::Op::kSoftmax));
  EXPECT_EQ(r.graph.FindProducer(r.weights->id), weights_producer);
  EXPECT_EQ(r.graph.FindProducer(r.ids->id), ids_producer);
}

TEST(RouterTopK, KeepsRouterFor128ExpertTableWith256Logits) {
  RouterGraph r;
  r.AddNormalization();
  r.AddExperts(128);
  ExpectOriginalRouter(r);
}

TEST(RouterTopK, RejectsOtherRouterShapes) {
  struct Shape {
    int channels;
    int k;
    int tokens;
  };
  for (Shape shape : {Shape{256, 4, 1}, Shape{128, 8, 1}, Shape{256, 8, 16}}) {
    SCOPED_TRACE(::testing::PrintToString(
        std::vector<int>{shape.channels, shape.k, shape.tokens}));
    RouterGraph r(shape.channels, shape.k, shape.tokens);
    r.AddNormalization();
    r.AddExperts(shape.channels);
    ExpectOriginalRouter(r);
  }
}

TEST(RouterTopK, RejectsGraphAttributeAndConsumerNearMisses) {
  int scenario = 0;
  for (auto change : std::vector<void (*)(RouterGraph&)>{
           [](RouterGraph& r) {
             r.sum->operation.attributes =
                 ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kWidth}};
           },
           [](RouterGraph& r) {
             r.sm->operation.attributes =
                 ::ml_drift::SoftmaxAttributes{::ml_drift::Axis::kHeight};
           },
           [](RouterGraph& r) {
             ::ml_drift::ElementwiseAttributes attr;
             attr.runtime_tensor_is_second = true;
             r.div->operation.attributes = attr;
           },
           [](RouterGraph& r) {
             ::ml_drift::ElementwiseAttributes attr;
             attr.param = ::ml_drift::ScalarValue(2.0f);
             r.div->operation.attributes = attr;
           },
           [](RouterGraph& r) {
             r.div->operation.attributes =
                 ::ml_drift::ReduceAttributes{{::ml_drift::Axis::kChannels}};
           },
           [](RouterGraph& r) {
             r.ids->tensor.type = RouterGraph::Type::kFloat32;
           },
           [](RouterGraph& r) { r.total->tensor.is_variable_input = true; },
           [](RouterGraph& r) { r.graph.AddKnownGraphOutput(r.prob); },
           [](RouterGraph& r) { r.Add("tap", {r.selected}, {}); },
           [](RouterGraph& r) { r.Add("tap", {r.weights}, {}); },
           [](RouterGraph& r) {
             ASSERT_TRUE(
                 r.graph.RemoveConsumer(r.div->id, r.selected->id).ok());
             r.graph.AddConsumer(r.div->id, r.selected->id);
           },
       }) {
    RouterGraph r;
    r.AddNormalization();
    r.AddExperts();
    SCOPED_TRACE(scenario++);
    change(r);
    ExpectOriginalRouter(r);
  }
}

TEST(RouterTopK, MatchesDivWithPlainElementwiseAttributes) {
  RouterGraph r;
  r.AddNormalization();
  r.AddExperts();
  r.div->operation.attributes = ::ml_drift::ElementwiseAttributes{};
  ASSERT_TRUE(FuseRouterTopK(&r.graph).ok());
  EXPECT_EQ(r.sm->operation.type, kRouterTopKType);
  EXPECT_EQ(r.graph.FindOutputs(r.sm->id),
            (std::vector<RouterGraph::Value*>{r.weights, r.ids}));
}

absl::Status ParseOp(RouterGraph& r, StubTfLiteContext& context,
                     absl::flat_hash_map<int, RouterGraph::Value*> values) {
  auto parser = NewOperationParser(context.node(), context.registration());
  ABSL_RETURN_IF_ERROR(
      parser->IsSupported(&context, context.node(), context.registration()));
  ObjectReader reader(&r.graph, &context, context.node(), &values);
  parser->Parse(context.node(), context.registration(), &r.graph, &reader);
  return absl::OkStatus();
}

TEST(RouterTopK, MatchesParsedRankDroppingSumOnlyWithPlainDiv) {
  for (auto activation : {kTfLiteActNone, kTfLiteActTanh}) {
    SCOPED_TRACE(activation);
    RouterGraph r;
    StubTfLiteContext sum(kTfLiteBuiltinSum, 1, 2, {1, 1, 8});
    sum.ChangeTensorShape(2, {1});
    sum.SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
    sum.tensor(2)->data.i32[0] = 2;
    sum.ChangeTensorShape(3, {1, 1});
    static_cast<TfLiteReducerParams*>(sum.node()->builtin_data)->keep_dims =
        false;
    auto status = ParseOp(r, sum, {{1, r.selected}, {3, r.total}});
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_NE(r.graph.FindProducer(r.total->id), nullptr);
    ASSERT_EQ(r.graph.FindProducer(r.total->id)->operation.type,
              ToString(RouterGraph::Op::kReshape));

    StubTfLiteContext div(kTfLiteBuiltinDiv, 1, 2, {1, 1, 8});
    div.ChangeTensorShape(2, {1, 1});
    static_cast<TfLiteDivParams*>(div.node()->builtin_data)->activation =
        activation;
    status = ParseOp(r, div, {{1, r.selected}, {2, r.total}, {3, r.weights}});
    ASSERT_TRUE(status.ok()) << status;
    auto* moe = r.AddExperts();
    status = ::ml_drift::ApplyGpuModelTransformations(&r.graph);
    ASSERT_TRUE(status.ok()) << status;
    // Cleanup can replace a parser-inserted reshape and its output value.
    const auto inputs = r.graph.FindInputs(moe->id);
    r.weights = inputs[1];
    r.ids = inputs[2];
    if (activation == kTfLiteActTanh) {
      ASSERT_NE(r.graph.FindProducer(r.weights->id), nullptr);
      ASSERT_EQ(r.graph.FindProducer(r.weights->id)->operation.type,
                ToString(RouterGraph::Op::kTanh));
      ExpectOriginalRouter(r);
    } else {
      ASSERT_TRUE(FuseRouterTopK(&r.graph).ok());
      EXPECT_EQ(r.sm->operation.type, kRouterTopKType);
      EXPECT_EQ(r.graph.FindOutputs(r.sm->id),
                (std::vector<RouterGraph::Value*>{r.weights, r.ids}));
    }
  }
}

TEST(RouterTopK, DelegateEnablesFusionOnAppleMetal) {
  using ::ml_drift::GpuApi;
  struct Target {
    const char* name;
    GpuApi api;
    int wave_size;
    bool expected;
  };
  for (Target target : {Target{"Apple M4 Max", GpuApi::kMetal, 32, true},
                        Target{"Apple M4 Max", GpuApi::kMetal, 64, false},
                        Target{"Apple A9", GpuApi::kMetal, 32, false},
                        Target{"Apple M4 Max", GpuApi::kOpenCl, 32, false},
                        Target{"unknown", GpuApi::kUnknown, 32, false},
                        Target{nullptr, GpuApi::kUnknown, 0, false}}) {
    SCOPED_TRACE(target.name ? target.name : "no device");
    SCOPED_TRACE(target.wave_size);
    RouterGraph r;
    r.AddNormalization();
    r.AddExperts();
    ::ml_drift::GpuInfo gpu;
    CustomTransformationsContext context;
    if (target.name) {
      ::ml_drift::GetGpuInfoFromDeviceDescription(target.name, target.api,
                                                  &gpu);
      gpu.supported_wave_sizes = {target.wave_size};
      context.gpu_info = &gpu;
    }
    auto status =
        ApplyCustomTransformations(&r.graph, MlDriftDelegateOptions{}, context);
    ASSERT_TRUE(status.ok()) << status;
    EXPECT_EQ(r.sm->operation.type, target.expected
                                        ? kRouterTopKType
                                        : ToString(RouterGraph::Op::kSoftmax));
  }
}

TEST(RouterTopK, AssemblesOneNodeWithOneMetalDispatchCandidate) {
  ::ml_drift::GpuInfo gpu;
  ::ml_drift::GetGpuInfoFromDeviceDescription("Apple M4 Max",
                                              ::ml_drift::GpuApi::kMetal, &gpu);
  gpu.metal_info.buffer_max_size = 256 * 1024 * 1024;
  for (auto precision : {::ml_drift::CalculationsPrecision::kF32,
                         ::ml_drift::CalculationsPrecision::kF16}) {
    ::ml_drift::CreateGpuModelInfo info;
    info.precision = precision;
    info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
    RouterGraph r;
    ::ml_drift::GpuModel model;
    auto status = r.Lower(true, gpu, info, &model);
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_EQ(model.nodes.size(), 1);
    const auto& node = model.nodes.front();
    EXPECT_EQ(node.name, "router_topk");
    EXPECT_EQ(node.outputs,
              (std::vector<::ml_drift::ValueId>{r.weights->id, r.ids->id}));
    EXPECT_EQ(node.gpu_operation->work_group_size_, ::ml_drift::int3(32, 1, 1));
    node.gpu_operation->RecalculateGridSize();
    std::vector<::ml_drift::GPUOperation::DispatchInfo> candidates;
    node.gpu_operation->GetPossibleDispatches(
        ::ml_drift::TuningType::kFast, gpu, ::ml_drift::KernelInfo{0, 1024},
        &candidates);
    ASSERT_EQ(candidates.size(), 1);
    EXPECT_EQ(candidates[0].work_group_size, ::ml_drift::int3(32, 1, 1));
    EXPECT_EQ(candidates[0].work_groups_count, ::ml_drift::int3(1, 1, 1));
  }
}

}  // namespace
}  // namespace litert::ml_drift::testing
