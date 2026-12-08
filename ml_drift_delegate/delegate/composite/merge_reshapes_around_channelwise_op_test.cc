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

#include "ml_drift_delegate/delegate/composite/merge_reshapes_around_channelwise_op.h"

#include <any>
#include <cstddef>
#include <string>
#include <utility>

#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::Value;

Value* NewValue(GraphFloat32& graph, const BHWC& shape) {
  Value* v = graph.NewValue();
  v->tensor.type = DataType::kFloat32;
  v->tensor.shape = shape;
  return v;
}

Node* AddReshape(GraphFloat32& graph, Value* in, Value* out) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kReshape);
  ReshapeAttributes attr;
  attr.new_shape = out->tensor.shape;
  node->operation.attributes = attr;
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

Node* AddMulByLinear(GraphFloat32& graph, Value* in, Value* out, int size) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kMul);
  ElementwiseAttributes attr;
  Tensor<Linear, DataType::kFloat32> t;
  t.shape = Linear(size);
  t.data.assign(size, 2.0f);
  attr.param = std::move(t);
  node->operation.attributes = std::move(attr);
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

Node* AddConsumerNode(GraphFloat32& graph, Value* in) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kAbs);
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, NewValue(graph, in->tensor.shape)->id);
  return node;
}

// The Qwen4 hyper-connection norm: [T, 4, 2048] -> [T, 8192] -> * w[8192] ->
// [1, T, 8192], read by two ops.
struct Pattern {
  GraphFloat32 graph;
  Value* x;
  Value* y;
  Value* z;
  Value* out;
  Node* r1;
  Node* mul;
  Node* r2;
};

void BuildPattern(Pattern& p, int mul_channels = 8192,
                  BHWC out_shape = BHWC(1, 1, 64, 8192)) {
  p.x = NewValue(p.graph, BHWC(64, 1, 4, 2048));
  p.y = NewValue(p.graph, BHWC(64, 1, 1, 8192));
  p.z = NewValue(p.graph, BHWC(64, 1, 1, 8192));
  p.out = NewValue(p.graph, out_shape);
  p.r1 = AddReshape(p.graph, p.x, p.y);
  p.mul = AddMulByLinear(p.graph, p.y, p.z, mul_channels);
  p.r2 = AddReshape(p.graph, p.z, p.out);
  AddConsumerNode(p.graph, p.out);
  AddConsumerNode(p.graph, p.out);
}

TEST(MergeReshapesAroundChannelwiseOpTest, MergesReshapesAroundPerChannelMul) {
  Pattern p;
  BuildPattern(p);
  const size_t nodes_before = p.graph.nodes().size();
  const auto r2_id = p.r2->id;

  ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());

  EXPECT_EQ(p.graph.nodes().size(), nodes_before - 1);
  EXPECT_EQ(p.graph.GetNode(r2_id), nullptr);
  const auto& r1_attr =
      std::any_cast<const ReshapeAttributes&>(p.r1->operation.attributes);
  EXPECT_EQ(r1_attr.new_shape, BHWC(1, 1, 64, 8192));
  const auto r1_outs = p.graph.FindOutputs(p.r1->id);
  ASSERT_EQ(r1_outs.size(), 1u);
  EXPECT_EQ(r1_outs[0]->tensor.shape, BHWC(1, 1, 64, 8192));
  const auto mul_ins = p.graph.FindInputs(p.mul->id);
  ASSERT_EQ(mul_ins.size(), 1u);
  EXPECT_EQ(mul_ins[0]->id, r1_outs[0]->id);
  const auto mul_outs = p.graph.FindOutputs(p.mul->id);
  ASSERT_EQ(mul_outs.size(), 1u);
  EXPECT_EQ(mul_outs[0]->id, p.out->id);
  EXPECT_EQ(p.graph.FindConsumers(p.out->id).size(), 2u);
  EXPECT_EQ(p.graph.FindInputs(p.r1->id)[0]->id, p.x->id);
}

TEST(MergeReshapesAroundChannelwiseOpTest, SkipsWhenChannelCountChanges) {
  Pattern p;
  BuildPattern(p, /*mul_channels=*/8192, BHWC(1, 64, 4, 2048));
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(MergeReshapesAroundChannelwiseOpTest, SkipsConstantThatIsNotPerChannel) {
  Pattern p;
  BuildPattern(p);
  ElementwiseAttributes attr;
  Tensor<::ml_drift::BHWC, DataType::kFloat32> t;
  t.shape = BHWC(1, 1, 64, 8192);
  t.data.assign(t.shape.DimensionsProduct(), 1.0f);
  attr.param = std::move(t);
  p.mul->operation.attributes = std::move(attr);
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(MergeReshapesAroundChannelwiseOpTest,
     SkipsWhenFirstReshapeOutputIsShared) {
  Pattern p;
  BuildPattern(p);
  AddConsumerNode(p.graph, p.y);
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(MergeReshapesAroundChannelwiseOpTest, SkipsWhenChannelsAreNotWholeSlices) {
  // [64, 2, 3] -> [64, 6] -> * w[6] -> [1, 64, 6]: out has padding lanes.
  GraphFloat32 graph;
  Value* x = NewValue(graph, BHWC(64, 1, 2, 3));
  Value* y = NewValue(graph, BHWC(64, 1, 1, 6));
  Value* z = NewValue(graph, BHWC(64, 1, 1, 6));
  Value* out = NewValue(graph, BHWC(1, 1, 64, 6));
  AddReshape(graph, x, y);
  AddMulByLinear(graph, y, z, 6);
  AddReshape(graph, z, out);
  AddConsumerNode(graph, out);
  ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), 4u);
}

TEST(MergeReshapesAroundChannelwiseOpTest, SkipsExportedIntermediates) {
  for (int which = 0; which < 4; ++which) {
    Pattern p;
    BuildPattern(p);
    Value* flagged = which % 2 == 0 ? p.y : p.z;
    if (which < 2) {
      flagged->tensor.is_variable_input = true;
    } else {
      p.graph.AddKnownGraphOutput(flagged);
    }
    const auto flagged_id = flagged->id;
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());
    ASSERT_EQ(p.graph.nodes().size(), nodes_before);
    EXPECT_NE(p.graph.GetValue(flagged_id), nullptr);
  }
}

TEST(MergeReshapesAroundChannelwiseOpTest, SkipsWhenOutputTypeDiffers) {
  Pattern p;
  BuildPattern(p);
  p.out->tensor.type = DataType::kFloat16;
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(MergeReshapesAroundChannelwiseOpTest, SkipsExportedOutput) {
  for (int which = 0; which < 2; ++which) {
    Pattern p;
    BuildPattern(p);
    if (which == 0) {
      p.out->tensor.is_variable_input = true;
    } else {
      p.graph.AddKnownGraphOutput(p.out);
    }
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());
    ASSERT_EQ(p.graph.nodes().size(), nodes_before);
    EXPECT_EQ(p.graph.FindProducer(p.z->id), p.mul);
  }
}

TEST(MergeReshapesAroundChannelwiseOpTest,
     SkipsReshapeWhoseAttributeDiffersFromItsOutput) {
  for (int which = 0; which < 2; ++which) {
    Pattern p;
    BuildPattern(p);
    ReshapeAttributes attr;
    attr.new_shape = BHWC(1, 64, 1, 8192);
    (which == 0 ? p.r1 : p.r2)->operation.attributes = attr;
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&p.graph).ok());
    ASSERT_EQ(p.graph.nodes().size(), nodes_before);
    EXPECT_EQ(p.graph.FindProducer(p.z->id), p.mul);
  }
}

TEST(MergeReshapesAroundChannelwiseOpTest, SkipsWithoutReshapeBeforeTheOp) {
  GraphFloat32 graph;
  Value* y = NewValue(graph, BHWC(64, 1, 1, 8192));
  Value* z = NewValue(graph, BHWC(64, 1, 1, 8192));
  Value* out = NewValue(graph, BHWC(1, 1, 64, 8192));
  AddMulByLinear(graph, y, z, 8192);
  AddReshape(graph, z, out);
  AddConsumerNode(graph, out);
  ASSERT_TRUE(MergeReshapesAroundChannelwiseOp(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), 3u);
}

}  // namespace
}  // namespace litert::ml_drift
