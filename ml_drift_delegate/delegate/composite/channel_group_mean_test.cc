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

#include "ml_drift_delegate/delegate/composite/channel_group_mean.h"

#include <any>
#include <cstddef>
#include <set>
#include <string>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReduceAttributes;
using ::ml_drift::ReshapeAttributes;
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

Node* AddMean(GraphFloat32& graph, Value* in, Value* out, Axis axis) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kMean);
  ReduceAttributes attr;
  attr.dims = {axis};
  node->operation.attributes = attr;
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

Node* AddAbs(GraphFloat32& graph, Value* in, Value* out) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kAbs);
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

// The Qwen4 hyper-connection stream mean: [1, T, 4 * 2048] -> [1, T, 4, 2048]
// -> MEAN over the streams -> [1, T, 2048], read by two ops.
struct Pattern {
  GraphFloat32 graph;
  Value* x;
  Value* y;
  Value* m;
  Value* out;
};

void BuildPattern(Pattern& p, BHWC y_shape = BHWC(1, 64, 4, 2048),
                  Axis axis = Axis::kWidth) {
  Value* in = NewValue(p.graph, BHWC(1, 1, 64, 8192));
  p.x = NewValue(p.graph, BHWC(1, 1, 64, 8192));
  p.y = NewValue(p.graph, y_shape);
  BHWC m_shape = y_shape;
  if (axis == Axis::kWidth) m_shape.w = 1;
  if (axis == Axis::kChannels) m_shape.c = 1;
  p.m = NewValue(p.graph, m_shape);
  p.out = NewValue(p.graph, BHWC(1, 1, 64, m_shape.w * m_shape.c));
  AddAbs(p.graph, in, p.x);
  AddReshape(p.graph, p.x, p.y);
  AddMean(p.graph, p.y, p.m, axis);
  AddReshape(p.graph, p.m, p.out);
  AddConsumerNode(p.graph, p.out);
  AddConsumerNode(p.graph, p.out);
}

TEST(FuseChannelGroupMeanTest, FusesReshapeMeanReshape) {
  Pattern p;
  BuildPattern(p);
  const size_t nodes_before = p.graph.nodes().size();
  const auto y_id = p.y->id;
  const auto m_id = p.m->id;

  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());

  EXPECT_EQ(p.graph.nodes().size(), nodes_before - 2);
  Node* fused = p.graph.FindProducer(p.out->id);
  ASSERT_NE(fused, nullptr);
  EXPECT_EQ(fused->operation.type, kChannelGroupMeanType);
  const auto& attr =
      std::any_cast<const ChannelGroupMeanAttributes&>(
          fused->operation.attributes);
  EXPECT_EQ(attr.groups, 4);
  const auto inputs = p.graph.FindInputs(fused->id);
  ASSERT_EQ(inputs.size(), 1u);
  EXPECT_EQ(inputs[0]->id, p.x->id);
  EXPECT_EQ(p.graph.FindConsumers(p.x->id).size(), 1u);
  EXPECT_EQ(p.graph.FindConsumers(p.out->id).size(), 2u);
  EXPECT_EQ(p.graph.GetValue(y_id), nullptr);
  EXPECT_EQ(p.graph.GetValue(m_id), nullptr);
  // The fused node runs before the consumers of out.
  bool seen_fused = false;
  for (Node* node : p.graph.nodes()) {
    if (node == fused) seen_fused = true;
    for (Value* input : p.graph.FindInputs(node->id)) {
      if (input->id == p.out->id) EXPECT_TRUE(seen_fused);
    }
  }
}

TEST(FuseChannelGroupMeanTest, SkipsEightOrMoreGroups) {
  // ML Drift may reduce 8 or more groups with a work-group reduction, which
  // adds them in another order than the fused kernel.
  Pattern p;
  BuildPattern(p, BHWC(1, 64, 8, 1024));
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsVariableIntermediates) {
  for (int which = 0; which < 2; ++which) {
    Pattern p;
    BuildPattern(p);
    (which == 0 ? p.y : p.m)->tensor.is_variable_input = true;
    const auto y_id = p.y->id;
    const auto m_id = p.m->id;
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
    if (which == 0) {
      EXPECT_EQ(p.graph.nodes().size(), nodes_before);
      EXPECT_NE(p.graph.GetValue(y_id), nullptr);
    } else {
      // The second reshape stays and MEAN's output survives.
      EXPECT_NE(p.graph.GetValue(m_id), nullptr);
      Node* producer = p.graph.FindProducer(p.out->id);
      ASSERT_NE(producer, nullptr);
      EXPECT_EQ(producer->operation.type, ToString(OperationType::kReshape));
    }
  }
}

TEST(FuseChannelGroupMeanTest, SkipsExportedOutput) {
  for (int which = 0; which < 2; ++which) {
    Pattern p;
    BuildPattern(p);
    if (which == 0) {
      p.out->tensor.is_variable_input = true;
    } else {
      p.graph.AddKnownGraphOutput(p.out);
    }
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
    EXPECT_EQ(p.graph.nodes().size(), nodes_before);
    Node* producer = p.graph.FindProducer(p.out->id);
    ASSERT_NE(producer, nullptr);
    EXPECT_EQ(producer->operation.type, ToString(OperationType::kReshape));
  }
}

TEST(FuseChannelGroupMeanTest,
     SkipsReshapeWhoseAttributeDiffersFromItsOutput) {
  Pattern p;
  BuildPattern(p);
  Node* r1 = p.graph.FindProducer(p.y->id);
  ReshapeAttributes attr;
  attr.new_shape = BHWC(1, 128, 2, 2048);
  r1->operation.attributes = attr;
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsMeanOverChannels) {
  Pattern p;
  BuildPattern(p, BHWC(1, 64, 4, 2048), Axis::kChannels);
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsWhenGroupsDoNotSplitChannels) {
  Pattern p;
  // [1, T, 8192] -> [1, 2 * T, 2, 2048]: the first reshape does not split
  // each row's channels into the groups that MEAN averages.
  BuildPattern(p, BHWC(1, 128, 2, 2048));
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsWhenGroupedValueIsShared) {
  Pattern p;
  BuildPattern(p);
  AddConsumerNode(p.graph, p.y);
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, FusesSingleRowWithoutSecondReshape) {
  // One token: MEAN's output [1, 1, 1, 2048] already has the fused output's
  // shape, so there is no reshape after it.
  GraphFloat32 graph;
  Value* x = NewValue(graph, BHWC(1, 1, 1, 8192));
  Value* y = NewValue(graph, BHWC(1, 1, 4, 2048));
  Value* m = NewValue(graph, BHWC(1, 1, 1, 2048));
  AddReshape(graph, x, y);
  AddMean(graph, y, m, Axis::kWidth);
  AddConsumerNode(graph, m);
  ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), 2u);
  Node* fused = graph.FindProducer(m->id);
  ASSERT_NE(fused, nullptr);
  EXPECT_EQ(fused->operation.type, kChannelGroupMeanType);
  const auto inputs = graph.FindInputs(fused->id);
  ASSERT_EQ(inputs.size(), 1u);
  EXPECT_EQ(inputs[0]->id, x->id);
  EXPECT_EQ(graph.FindConsumers(m->id).size(), 1u);
}

TEST(FuseChannelGroupMeanTest, KeepsSecondReshapeToExportedOutput) {
  // One token with a reshape to an exported output: the first reshape and
  // MEAN fuse into a node that writes MEAN's output, and the reshape stays.
  GraphFloat32 graph;
  Value* x = NewValue(graph, BHWC(1, 1, 1, 8192));
  Value* y = NewValue(graph, BHWC(1, 1, 4, 2048));
  Value* m = NewValue(graph, BHWC(1, 1, 1, 2048));
  Value* out = NewValue(graph, BHWC(1, 1, 1, 2048));
  AddReshape(graph, x, y);
  AddMean(graph, y, m, Axis::kWidth);
  AddReshape(graph, m, out);
  graph.AddKnownGraphOutput(out);
  ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
  ASSERT_EQ(graph.nodes().size(), 2u);
  Node* fused = graph.FindProducer(m->id);
  ASSERT_NE(fused, nullptr);
  EXPECT_EQ(fused->operation.type, kChannelGroupMeanType);
  Node* reshape = graph.FindProducer(out->id);
  ASSERT_NE(reshape, nullptr);
  EXPECT_EQ(reshape->operation.type, ToString(OperationType::kReshape));
}

TEST(FuseChannelGroupMeanTest, SkipsWithoutSecondReshapeForManyRows) {
  GraphFloat32 graph;
  Value* x = NewValue(graph, BHWC(1, 1, 64, 8192));
  Value* y = NewValue(graph, BHWC(1, 64, 4, 2048));
  Value* m = NewValue(graph, BHWC(1, 64, 1, 2048));
  AddReshape(graph, x, y);
  AddMean(graph, y, m, Axis::kWidth);
  AddConsumerNode(graph, m);
  ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), 3u);
}

TEST(FuseChannelGroupMeanTest, SkipsEmptyTensors) {
  // No rows: y [1, 0, 2, 4] from x [1, 1, 0, 8].
  // No channels: y [1, 4, 2, 0] from x [1, 1, 4, 0].
  const BHWC shapes[2][4] = {
      {BHWC(1, 1, 0, 8), BHWC(1, 0, 2, 4), BHWC(1, 0, 1, 4), BHWC(1, 1, 0, 4)},
      {BHWC(1, 1, 4, 0), BHWC(1, 4, 2, 0), BHWC(1, 4, 1, 0), BHWC(1, 1, 4, 0)},
  };
  for (const auto& s : shapes) {
    GraphFloat32 graph;
    Value* in = NewValue(graph, s[0]);
    Value* x = NewValue(graph, s[0]);
    Value* y = NewValue(graph, s[1]);
    Value* m = NewValue(graph, s[2]);
    Value* out = NewValue(graph, s[3]);
    AddAbs(graph, in, x);
    AddReshape(graph, x, y);
    AddMean(graph, y, m, Axis::kWidth);
    AddReshape(graph, m, out);
    AddConsumerNode(graph, out);
    const size_t nodes_before = graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
    EXPECT_EQ(graph.nodes().size(), nodes_before);
  }
}

TEST(FuseChannelGroupMeanTest, SkipsGroupedValueWithoutProducer) {
  // y [1, 64, 4, 2048] is a graph input with one consumer, so there is no
  // first reshape to fuse.
  GraphFloat32 graph;
  Value* y = NewValue(graph, BHWC(1, 64, 4, 2048));
  Value* m = NewValue(graph, BHWC(1, 64, 1, 2048));
  Value* out = NewValue(graph, BHWC(1, 1, 64, 2048));
  AddMean(graph, y, m, Axis::kWidth);
  AddReshape(graph, m, out);
  AddConsumerNode(graph, out);
  const size_t nodes_before = graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsNodesWithoutAttributes) {
  for (int which = 0; which < 2; ++which) {
    Pattern p;
    BuildPattern(p);
    Node* node = which == 0 ? p.graph.FindProducer(p.y->id)
                            : p.graph.FindProducer(p.m->id);
    ASSERT_NE(node, nullptr);
    node->operation.attributes = std::any();
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
    EXPECT_EQ(p.graph.nodes().size(), nodes_before);
  }
}

TEST(FuseChannelGroupMeanTest, SkipsValuesThatAreNotPlainFloat) {
  // 0: y has another data type than x. 1: m has quantization parameters.
  // 2: every value is int32. 3: x has quantization parameters. 4: the output
  // has quantization parameters.
  for (int which = 0; which < 5; ++which) {
    Pattern p;
    BuildPattern(p);
    if (which == 0) p.y->tensor.type = DataType::kFloat16;
    if (which == 1) p.m->quant_params = ::ml_drift::QuantizationParams();
    if (which == 3) p.x->quant_params = ::ml_drift::QuantizationParams();
    if (which == 4) p.out->quant_params = ::ml_drift::QuantizationParams();
    if (which == 2) {
      for (Value* v : {p.x, p.y, p.m, p.out}) v->tensor.type = DataType::kInt32;
    }
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
    EXPECT_EQ(p.graph.nodes().size(), nodes_before);
  }
}

TEST(FuseChannelGroupMeanTest, SkipsMeanWithTwoOutputs) {
  Pattern p;
  BuildPattern(p);
  Node* mean = p.graph.FindProducer(p.m->id);
  ASSERT_NE(mean, nullptr);
  p.graph.SetProducer(mean->id, NewValue(p.graph, p.m->tensor.shape)->id);
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsBatchedValues) {
  // 0: x has batch 2. 1: y has batch 2 (and the first reshape writes it).
  for (int which = 0; which < 2; ++which) {
    Pattern p;
    BuildPattern(p);
    if (which == 0) p.x->tensor.shape.b = 2;
    if (which == 1) {
      p.y->tensor.shape.b = 2;
      Node* r1 = p.graph.FindProducer(p.y->id);
      ASSERT_NE(r1, nullptr);
      std::any_cast<ReshapeAttributes>(&r1->operation.attributes)->new_shape =
          p.y->tensor.shape;
    }
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
    EXPECT_EQ(p.graph.nodes().size(), nodes_before);
  }
}

TEST(FuseChannelGroupMeanTest, SkipsChannelsNotAMultipleOfFour) {
  // x [1, 1, 2, 24] -> y [1, 2, 4, 6]: four groups of 6 channels.
  GraphFloat32 graph;
  Value* in = NewValue(graph, BHWC(1, 1, 2, 24));
  Value* x = NewValue(graph, BHWC(1, 1, 2, 24));
  Value* y = NewValue(graph, BHWC(1, 2, 4, 6));
  Value* m = NewValue(graph, BHWC(1, 2, 1, 6));
  Value* out = NewValue(graph, BHWC(1, 1, 2, 6));
  AddAbs(graph, in, x);
  AddReshape(graph, x, y);
  AddMean(graph, y, m, Axis::kWidth);
  AddReshape(graph, m, out);
  AddConsumerNode(graph, out);
  const size_t nodes_before = graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsInputChannelsOtherThanGroupsTimesChannels) {
  // x [1, 1, 64, 8196] -> y [1, 64, 4, 2048]: every other shape matches, but
  // x has 4 channels more than the 4 groups of 2048.
  GraphFloat32 graph;
  Value* in = NewValue(graph, BHWC(1, 1, 64, 8196));
  Value* x = NewValue(graph, BHWC(1, 1, 64, 8196));
  Value* y = NewValue(graph, BHWC(1, 64, 4, 2048));
  Value* m = NewValue(graph, BHWC(1, 64, 1, 2048));
  Value* out = NewValue(graph, BHWC(1, 1, 64, 2048));
  AddAbs(graph, in, x);
  AddReshape(graph, x, y);
  AddMean(graph, y, m, Axis::kWidth);
  AddReshape(graph, m, out);
  AddConsumerNode(graph, out);
  const size_t nodes_before = graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, SkipsShapesThatBreakOneCheck) {
  // Each row breaks one shape check: x, y, MEAN's output m and the output.
  const BHWC shapes[4][4] = {
      // No rows in x's height.
      {BHWC(1, 0, 4, 8), BHWC(1, 0, 2, 4), BHWC(1, 0, 1, 4), BHWC(1, 0, 4, 4)},
      // One group.
      {BHWC(1, 1, 64, 2048), BHWC(1, 64, 1, 2048), BHWC(1, 64, 1, 2048),
       BHWC(1, 1, 64, 2048)},
      // y has another number of rows than x.
      {BHWC(1, 1, 64, 8192), BHWC(1, 32, 4, 2048), BHWC(1, 32, 1, 2048),
       BHWC(1, 1, 64, 2048)},
      // m does not have y's rows and channels.
      {BHWC(1, 1, 64, 8192), BHWC(1, 64, 4, 2048), BHWC(1, 64, 2, 1024),
       BHWC(1, 1, 64, 2048)},
  };
  for (const auto& s : shapes) {
    GraphFloat32 graph;
    Value* in = NewValue(graph, s[0]);
    Value* x = NewValue(graph, s[0]);
    Value* y = NewValue(graph, s[1]);
    Value* m = NewValue(graph, s[2]);
    Value* out = NewValue(graph, s[3]);
    AddAbs(graph, in, x);
    AddReshape(graph, x, y);
    AddMean(graph, y, m, Axis::kWidth);
    AddReshape(graph, m, out);
    AddConsumerNode(graph, out);
    const size_t nodes_before = graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
    EXPECT_EQ(graph.nodes().size(), nodes_before);
  }
}

TEST(FuseChannelGroupMeanTest, SkipsNodesThatAreNotThePattern) {
  // 0: the first reshape has another op type. 1: it has two inputs.
  // 2: MEAN is a REDUCE_SUM with the same attributes. 3: MEAN has two inputs.
  // 4: the first reshape has two outputs. 5: MEAN reduces the height.
  for (int which = 0; which < 6; ++which) {
    Pattern p;
    BuildPattern(p);
    Node* r1 = p.graph.FindProducer(p.y->id);
    Node* mean = p.graph.FindProducer(p.m->id);
    ASSERT_NE(r1, nullptr);
    ASSERT_NE(mean, nullptr);
    if (which == 0) r1->operation.type = ToString(OperationType::kAbs);
    if (which == 1) {
      Value* extra = NewValue(p.graph, BHWC(1, 1, 1, 4));
      p.graph.AddConsumer(r1->id, extra->id);
    }
    if (which == 2) {
      mean->operation.type = ToString(OperationType::kReduceSum);
    }
    if (which == 3) {
      Value* extra = NewValue(p.graph, BHWC(1, 1, 1, 4));
      p.graph.AddConsumer(mean->id, extra->id);
    }
    if (which == 4) {
      Value* extra = NewValue(p.graph, BHWC(1, 1, 1, 4));
      p.graph.SetProducer(r1->id, extra->id);
    }
    if (which == 5) {
      ReduceAttributes attr;
      attr.dims = {Axis::kHeight};
      mean->operation.attributes = attr;
    }
    const size_t nodes_before = p.graph.nodes().size();
    ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
    EXPECT_EQ(p.graph.nodes().size(), nodes_before);
  }
}

TEST(FuseChannelGroupMeanTest, KeepsAnOpAfterMeanThatIsNotAReshape) {
  // MEAN's output feeds an ABS whose output already has the fused output's
  // shape. MEAN's own output does not, so nothing is fused.
  Pattern p;
  BuildPattern(p);
  Node* r2 = p.graph.FindProducer(p.out->id);
  ASSERT_NE(r2, nullptr);
  r2->operation.type = ToString(OperationType::kAbs);
  const size_t nodes_before = p.graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
}

TEST(FuseChannelGroupMeanTest, AcceptsNullGraph) {
  EXPECT_TRUE(FuseChannelGroupMean(nullptr).ok());
}

TEST(FuseChannelGroupMeanTest, KeepsAnOpThatReadsMeanOutput) {
  // A single row whose MEAN output feeds an ABS instead of a reshape: the
  // fused node writes m, and the ABS stays.
  GraphFloat32 graph;
  Value* in = NewValue(graph, BHWC(1, 1, 1, 8192));
  Value* x = NewValue(graph, BHWC(1, 1, 1, 8192));
  Value* y = NewValue(graph, BHWC(1, 1, 4, 2048));
  Value* m = NewValue(graph, BHWC(1, 1, 1, 2048));
  AddAbs(graph, in, x);
  AddReshape(graph, x, y);
  AddMean(graph, y, m, Axis::kWidth);
  Node* abs = AddConsumerNode(graph, m);
  const size_t nodes_before = graph.nodes().size();
  ASSERT_TRUE(FuseChannelGroupMean(&graph).ok());
  // The reshape and MEAN become one node.
  EXPECT_EQ(graph.nodes().size(), nodes_before - 1);
  EXPECT_NE(graph.GetNode(abs->id), nullptr);
  Node* producer = graph.FindProducer(m->id);
  ASSERT_NE(producer, nullptr);
  EXPECT_EQ(producer->operation.type, kChannelGroupMeanType);
}

::ml_drift::TensorDescriptor MakeDesc(const BHWC& shape,
                                      ::ml_drift::Layout layout) {
  ::ml_drift::TensorDescriptor desc(DataType::kFloat32,
                                    ::ml_drift::TensorStorageType::kBuffer,
                                    layout);
  desc.SetBHWCShape(shape);
  return desc;
}

TEST(CreateChannelGroupMeanFromNodeTest, RejectsMissingBuilderAndValues) {
  GraphFloat32 graph;
  Value* in = NewValue(graph, BHWC(1, 1, 4, 8));
  Value* out = NewValue(graph, BHWC(1, 1, 4, 4));
  Node node{/*id=*/0, {}};
  node.operation.type = kChannelGroupMeanType;
  ChannelGroupMeanAttributes attr;
  attr.groups = 2;
  node.operation.attributes = attr;
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  ::ml_drift::GpuModelBuilder builder(gpu_info, {});

  EXPECT_EQ(CreateChannelGroupMeanFromNode({in}, {out}, node, nullptr).code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      CreateChannelGroupMeanFromNode({nullptr}, {out}, node, &builder).code(),
      absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      CreateChannelGroupMeanFromNode({in}, {nullptr}, node, &builder).code(),
      absl::StatusCode::kInvalidArgument);
}

TEST(CreateChannelGroupMeanFromNodeTest, RejectsLinearLayoutAndEmptyOutput) {
  Node node{/*id=*/0, {}};
  node.operation.type = kChannelGroupMeanType;
  ChannelGroupMeanAttributes attr;
  attr.groups = 2;
  node.operation.attributes = attr;
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  struct Case {
    ::ml_drift::Layout src_layout;
    ::ml_drift::Layout out_layout;
    BHWC out_shape;
    absl::StatusCode code;
  };
  const Case cases[] = {
      {::ml_drift::Layout::kLinear, ::ml_drift::Layout::kHWC,
       BHWC(1, 1, 4, 4), absl::StatusCode::kUnimplemented},
      {::ml_drift::Layout::kHWC, ::ml_drift::Layout::kLinear,
       BHWC(1, 1, 4, 4), absl::StatusCode::kUnimplemented},
      {::ml_drift::Layout::kHWDC, ::ml_drift::Layout::kHWC,
       BHWC(1, 1, 4, 4), absl::StatusCode::kUnimplemented},
      {::ml_drift::Layout::kHWC, ::ml_drift::Layout::kHWDC,
       BHWC(1, 1, 4, 4), absl::StatusCode::kUnimplemented},
      {::ml_drift::Layout::kHWC, ::ml_drift::Layout::kHWC, BHWC(1, 1, 4, 0),
       absl::StatusCode::kInvalidArgument},
      // The registered output is [1, 1, 4, 4]; the node's output differs.
      {::ml_drift::Layout::kHWC, ::ml_drift::Layout::kHWC, BHWC(1, 1, 2, 4),
       absl::StatusCode::kInvalidArgument},
  };
  for (const Case& c : cases) {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    auto src = builder.AddTensor(MakeDesc(BHWC(1, 1, 4, 8), c.src_layout));
    auto dst = builder.AddTensor(MakeDesc(BHWC(1, 1, 4, 4), c.out_layout));
    Value in{static_cast<::ml_drift::ValueId>(src.id), {}, {}};
    in.tensor.shape = BHWC(1, 1, 4, 8);
    Value out{static_cast<::ml_drift::ValueId>(dst.id), {}, {}};
    out.tensor.shape = c.out_shape;
    EXPECT_EQ(
        CreateChannelGroupMeanFromNode({&in}, {&out}, node, &builder).code(),
        c.code);
  }
}

TEST(CreateChannelGroupMeanFromNodeTest, AcceptsMatchingShapes) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  ::ml_drift::GpuModelBuilder builder(gpu_info, {});
  auto src = builder.AddTensor(
      MakeDesc(BHWC(1, 1, 4, 8), ::ml_drift::Layout::kHWC));
  auto dst = builder.AddTensor(
      MakeDesc(BHWC(1, 1, 4, 4), ::ml_drift::Layout::kHWC));
  Value in{static_cast<::ml_drift::ValueId>(src.id), {}, {}};
  in.tensor.shape = BHWC(1, 1, 4, 8);
  Value out{static_cast<::ml_drift::ValueId>(dst.id), {}, {}};
  out.tensor.shape = BHWC(1, 1, 4, 4);
  Node node{/*id=*/0, {}};
  node.operation.type = kChannelGroupMeanType;
  ChannelGroupMeanAttributes attr;
  attr.groups = 2;
  node.operation.attributes = attr;
  EXPECT_TRUE(
      CreateChannelGroupMeanFromNode({&in}, {&out}, node, &builder).ok());
}

TEST(CreateChannelGroupMeanFromNodeTest, RejectsEachBadInputByItsOwnCheck) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  struct Case {
    BHWC src_shape;
    BHWC out_shape;
    int groups;
    bool two_inputs;
    const char* message;
  };
  // Each case breaks one condition, so the message names the check that
  // rejected it.
  const Case cases[] = {
      {BHWC(1, 1, 4, 8), BHWC(1, 1, 4, 4), 2, true, "one input"},
      {BHWC(1, 1, 4, 8), BHWC(1, 1, 4, 4), 0, false, "no valid attributes"},
      {BHWC(1, 0, 4, 8), BHWC(1, 0, 4, 4), 2, false, "nonempty"},
      {BHWC(1, 1, 0, 8), BHWC(1, 1, 0, 4), 2, false, "nonempty"},
      {BHWC(2, 1, 4, 8), BHWC(1, 1, 4, 4), 2, false, "do not match"},
      {BHWC(1, 1, 4, 8), BHWC(2, 1, 4, 4), 2, false, "do not match"},
      {BHWC(1, 2, 4, 8), BHWC(1, 1, 4, 4), 2, false, "do not match"},
      {BHWC(1, 1, 2, 8), BHWC(1, 1, 4, 4), 2, false, "do not match"},
      {BHWC(1, 1, 4, 4), BHWC(1, 1, 4, 2), 2, false, "do not match"},
      {BHWC(1, 1, 4, 12), BHWC(1, 1, 4, 4), 2, false, "do not match"},
  };
  for (const Case& c : cases) {
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    auto src =
        builder.AddTensor(MakeDesc(c.src_shape, ::ml_drift::Layout::kHWC));
    auto dst =
        builder.AddTensor(MakeDesc(c.out_shape, ::ml_drift::Layout::kHWC));
    Value in{static_cast<::ml_drift::ValueId>(src.id), {}, {}};
    in.tensor.shape = c.src_shape;
    Value out{static_cast<::ml_drift::ValueId>(dst.id), {}, {}};
    out.tensor.shape = c.out_shape;
    Node node{/*id=*/0, {}};
    node.operation.type = kChannelGroupMeanType;
    ChannelGroupMeanAttributes attr;
    attr.groups = c.groups;
    node.operation.attributes = attr;
    std::vector<Value*> inputs = {&in};
    if (c.two_inputs) inputs.push_back(&in);
    const absl::Status status =
        CreateChannelGroupMeanFromNode(inputs, {&out}, node, &builder);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << c.message;
    EXPECT_NE(std::string(status.message()).find(c.message),
              std::string::npos)
        << status.message();
  }
}

TEST(CreateChannelGroupMeanFromNodeTest, RejectsOtherBadInputsByTheirOwnCheck) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  // 0: two outputs. 1: no attributes. 2: no channels in either tensor.
  // 3: the registered output is [1, 1, 4, 8] while the node's output is
  // [1, 1, 4, 4], which matches the input.
  const char* messages[4] = {"one input", "no valid attributes", "nonempty",
                             "another shape"};
  for (int which = 0; which < 4; ++which) {
    const BHWC src_shape = which == 2 ? BHWC(1, 1, 4, 0) : BHWC(1, 1, 4, 8);
    const BHWC out_shape = which == 2 ? BHWC(1, 1, 4, 0) : BHWC(1, 1, 4, 4);
    const BHWC registered_shape = which == 3 ? BHWC(1, 1, 4, 8) : out_shape;
    ::ml_drift::GpuModelBuilder builder(gpu_info, {});
    auto src =
        builder.AddTensor(MakeDesc(src_shape, ::ml_drift::Layout::kHWC));
    auto dst = builder.AddTensor(
        MakeDesc(registered_shape, ::ml_drift::Layout::kHWC));
    Value in{static_cast<::ml_drift::ValueId>(src.id), {}, {}};
    in.tensor.shape = src_shape;
    Value out{static_cast<::ml_drift::ValueId>(dst.id), {}, {}};
    out.tensor.shape = out_shape;
    Node node{/*id=*/0, {}};
    node.operation.type = kChannelGroupMeanType;
    if (which != 1) {
      ChannelGroupMeanAttributes attr;
      attr.groups = 2;
      node.operation.attributes = attr;
    }
    std::vector<Value*> outputs = {&out};
    if (which == 0) outputs.push_back(&out);
    const absl::Status status =
        CreateChannelGroupMeanFromNode({&in}, outputs, node, &builder);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument)
        << messages[which];
    EXPECT_NE(std::string(status.message()).find(messages[which]),
              std::string::npos)
        << status.message();
  }
}

}  // namespace
}  // namespace litert::ml_drift
