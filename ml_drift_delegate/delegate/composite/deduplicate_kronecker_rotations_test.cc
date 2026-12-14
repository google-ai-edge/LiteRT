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

#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::Value;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensorId;

KroneckerRotationAttributes MakeRotAttr(int d, int m, float inner_val,
                                        float outer_val) {
  KroneckerRotationAttributes attr;
  attr.inner_size = d;
  attr.outer_size = m;
  attr.inner_weights.assign(d * d, inner_val);
  if (outer_val != 0.0f) {
    attr.outer_weights.assign(m * m, outer_val);
  }
  return attr;
}

Value* AddGraphRotation(GraphFloat32* graph, Value* src,
                        KroneckerRotationAttributes attr) {
  Value* out = graph->NewValue();
  out->tensor.type = src->tensor.type;
  out->tensor.shape = src->tensor.shape;
  Node* node = graph->NewNode();
  node->operation.type = std::string(kKroneckerRotationType);
  node->operation.attributes = std::move(attr);
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, out->id);
  return out;
}

Value* AddGraphConsumer(GraphFloat32* graph, Value* src) {
  Value* out = graph->NewValue();
  out->tensor.type = src->tensor.type;
  out->tensor.shape = src->tensor.shape;
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kRelu);
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, out->id);
  return out;
}

IrTensorId AddIrRotation(IrModel* model, IrTensorId src_id,
                         KroneckerRotationAttributes attr) {
  const auto* src = model->tensor(src_id);
  const IrTensorId out_id =
      model->add_tensor(src->desc.GetDataType(), src->desc.GetBHWCShape())->id;
  IrOp* op = model->add_op();
  op->name = std::string(kKroneckerRotationType);
  op->attr = std::move(attr);
  model->AddConsumer(src_id, op->id);
  model->SetProducer(out_id, op->id);
  return out_id;
}

IrTensorId AddIrConsumer(IrModel* model, IrTensorId src_id) {
  const auto* src = model->tensor(src_id);
  const IrTensorId out_id =
      model->add_tensor(src->desc.GetDataType(), src->desc.GetBHWCShape())->id;
  IrOp* op = model->add_op();
  op->name = ToString(OperationType::kRelu);
  model->AddConsumer(src_id, op->id);
  model->SetProducer(out_id, op->id);
  return out_id;
}

TEST(DeduplicateKroneckerRotationsTest, DeduplicatesIdenticalGraphFloat32) {
  GraphFloat32 graph;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat32;
  x->tensor.shape = BHWC(1, 1, 1, 16);

  // Three identical rotations (e.g., Q, K, V) and one with different weights.
  Value* r0 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  Value* r1 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  Value* r2 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  Value* r_diff = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.75f));

  Value* y0 = AddGraphConsumer(&graph, r0);
  Value* y1 = AddGraphConsumer(&graph, r1);
  Value* y2 = AddGraphConsumer(&graph, r2);
  Value* y_diff = AddGraphConsumer(&graph, r_diff);

  ASSERT_OK(DeduplicateKroneckerRotations(&graph));

  int rot_count = 0;
  for (const Node* n : graph.nodes()) {
    if (n->operation.type == kKroneckerRotationType) {
      ++rot_count;
    }
  }
  EXPECT_EQ(rot_count, 2);

  // Consumers of r0, r1, r2 all read r0; consumer of r_diff still reads r_diff.
  EXPECT_EQ(graph.FindInputs(graph.FindProducer(y0->id)->id)[0], r0);
  EXPECT_EQ(graph.FindInputs(graph.FindProducer(y1->id)->id)[0], r0);
  EXPECT_EQ(graph.FindInputs(graph.FindProducer(y2->id)->id)[0], r0);
  EXPECT_EQ(graph.FindInputs(graph.FindProducer(y_diff->id)->id)[0], r_diff);
}

TEST(DeduplicateKroneckerRotationsTest, PreservesGraphOutputsGraphFloat32) {
  GraphFloat32 graph;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat32;
  x->tensor.shape = BHWC(1, 1, 1, 16);

  Value* r0 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  // r1 has no consumers, so it is a graph output and must not be deleted.
  Value* r1 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  (void)AddGraphConsumer(&graph, r0);
  (void)r1;

  ASSERT_OK(DeduplicateKroneckerRotations(&graph));

  int rot_count = 0;
  for (const Node* n : graph.nodes()) {
    if (n->operation.type == kKroneckerRotationType) {
      ++rot_count;
    }
  }
  EXPECT_EQ(rot_count, 2);
}

TEST(DeduplicateKroneckerRotationsTest,
     PreservesCanonicalGraphOutputWhenRewiringDuplicate) {
  GraphFloat32 graph;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat32;
  x->tensor.shape = BHWC(1, 1, 1, 16);

  // r0 has no initial consumers (implicitly a graph output); r1 feeds y1.
  Value* r0 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  Value* r1 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  Value* y1 = AddGraphConsumer(&graph, r1);
  ASSERT_TRUE(graph.IsGraphOutput(r0->id));

  ASSERT_OK(DeduplicateKroneckerRotations(&graph));

  int rot_count = 0;
  for (const Node* n : graph.nodes()) {
    if (n->operation.type == kKroneckerRotationType) {
      ++rot_count;
    }
  }
  EXPECT_EQ(rot_count, 1);
  EXPECT_EQ(graph.FindInputs(graph.FindProducer(y1->id)->id)[0], r0);
  EXPECT_TRUE(graph.IsGraphOutput(r0->id));
  EXPECT_THAT(graph.outputs(), ::testing::UnorderedElementsAre(r0, y1));
}

TEST(DeduplicateKroneckerRotationsTest, SkipsBinaryConsumerOfBothOutputs) {
  GraphFloat32 graph;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat32;
  x->tensor.shape = BHWC(1, 1, 1, 16);

  Value* r0 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  Value* r1 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  Value* out = graph.NewValue();
  out->tensor.type = DataType::kFloat32;
  out->tensor.shape = BHWC(1, 1, 1, 16);
  Node* add = graph.NewNode();
  add->operation.type = ToString(OperationType::kAdd);
  graph.AddConsumer(add->id, r0->id);
  graph.AddConsumer(add->id, r1->id);
  graph.SetProducer(add->id, out->id);

  ASSERT_OK(DeduplicateKroneckerRotations(&graph));
  EXPECT_EQ(graph.FindInputs(add->id).size(), 2);
}

TEST(DeduplicateKroneckerRotationsTest, DeduplicatesIdenticalIrModel) {
  IrModel model;
  const IrTensorId x =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 16))->id;
  model.add_input(x);

  const IrTensorId r0 =
      AddIrRotation(&model, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  const IrTensorId r1 =
      AddIrRotation(&model, x, MakeRotAttr(4, 4, 0.25f, 0.5f));
  const IrTensorId r_diff =
      AddIrRotation(&model, x, MakeRotAttr(4, 4, 0.5f, 0.5f));

  const IrTensorId y0 = AddIrConsumer(&model, r0);
  const IrTensorId y1 = AddIrConsumer(&model, r1);
  const IrTensorId y_diff = AddIrConsumer(&model, r_diff);
  model.add_output(y0);
  model.add_output(y1);
  model.add_output(y_diff);

  ASSERT_OK(ir::DeduplicateKroneckerRotations(&model));

  int rot_count = 0;
  for (const auto& op : model.ops()) {
    if (op != nullptr && op->name == kKroneckerRotationType) {
      ++rot_count;
    }
  }
  EXPECT_EQ(rot_count, 2);
  EXPECT_EQ(model.FindProducer(y0)->inputs[0], r0);
  EXPECT_EQ(model.FindProducer(y1)->inputs[0], r0);
  EXPECT_EQ(model.FindProducer(y_diff)->inputs[0], r_diff);
}

TEST(DeduplicateKroneckerRotationsTest, SkipsNanWeights) {
  GraphFloat32 graph;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat32;
  x->tensor.shape = BHWC(1, 1, 1, 16);

  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  Value* r0 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, nan_val, 0.5f));
  Value* r1 = AddGraphRotation(&graph, x, MakeRotAttr(4, 4, nan_val, 0.5f));
  (void)AddGraphConsumer(&graph, r0);
  (void)AddGraphConsumer(&graph, r1);

  ASSERT_OK(DeduplicateKroneckerRotations(&graph));

  int rot_count = 0;
  for (const Node* n : graph.nodes()) {
    if (n->operation.type == kKroneckerRotationType) {
      ++rot_count;
    }
  }
  EXPECT_EQ(rot_count, 2);
}

}  // namespace
}  // namespace litert::ml_drift
