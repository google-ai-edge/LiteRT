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

#include <string>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/fused_sdpa_cache_update_parser.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::TransposeAttributes;
using ::ml_drift::Value;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensor;

QuantizeAndDequantizeAttributes MakeQdqAttr(float scale, float min_val = -1.0f,
                                            float max_val = 1.0f) {
  QuantizeAndDequantizeAttributes attr;
  attr.min = min_val;
  attr.max = max_val;
  attr.scale = scale;
  return attr;
}

TEST(SimplifyQuantizeAndLayoutTest,
     RemovesRedundantQdqsAndSinksAfterFusedSdpaGraphFloat32) {
  // Simulates fused_sdpa_cache_update -> QDQ -> Reshape -> QDQ -> Transpose ->
  // QDQ -> Reshape -> QDQ -> out (prefill layout).
  GraphFloat32 graph;
  Value* in = graph.NewValue();
  in->tensor.type = DataType::kFloat16;
  in->tensor.shape = BHWC(1, 2, 16, 128);

  Value* sdpa_out = graph.NewValue();
  sdpa_out->tensor.type = DataType::kFloat16;
  sdpa_out->tensor.shape = BHWC(1, 2, 16, 128);

  Value* q0 = graph.NewValue();
  q0->tensor.type = DataType::kFloat16;
  q0->tensor.shape = BHWC(1, 2, 16, 128);

  Value* r1_out = graph.NewValue();
  r1_out->tensor.type = DataType::kFloat16;
  r1_out->tensor.shape = BHWC(1, 4, 8, 128);

  Value* q1 = graph.NewValue();
  q1->tensor.type = DataType::kFloat16;
  q1->tensor.shape = BHWC(1, 4, 8, 128);

  Value* tr_out = graph.NewValue();
  tr_out->tensor.type = DataType::kFloat16;
  tr_out->tensor.shape = BHWC(1, 8, 4, 128);

  Value* q2 = graph.NewValue();
  q2->tensor.type = DataType::kFloat16;
  q2->tensor.shape = BHWC(1, 8, 4, 128);

  Value* r2_out = graph.NewValue();
  r2_out->tensor.type = DataType::kFloat16;
  r2_out->tensor.shape = BHWC(1, 1, 8, 512);

  Value* q3 = graph.NewValue();
  q3->tensor.type = DataType::kFloat16;
  q3->tensor.shape = BHWC(1, 1, 8, 512);

  Node* sdpa = graph.NewNode();
  sdpa->operation.type = kFusedSdpaCacheUpdateType;
  graph.AddConsumer(sdpa->id, in->id);
  graph.SetProducer(sdpa->id, sdpa_out->id);

  auto add_qdq = [&](Value* src, Value* dst) {
    Node* n = graph.NewNode();
    n->operation.type = ToString(OperationType::kQuantizeAndDequantize);
    n->operation.attributes = MakeQdqAttr(0.05f);
    graph.AddConsumer(n->id, src->id);
    graph.SetProducer(n->id, dst->id);
  };
  auto add_reshape = [&](Value* src, Value* dst) {
    Node* n = graph.NewNode();
    n->operation.type = ToString(OperationType::kReshape);
    n->operation.attributes = ReshapeAttributes{dst->tensor.shape};
    graph.AddConsumer(n->id, src->id);
    graph.SetProducer(n->id, dst->id);
  };

  add_qdq(sdpa_out, q0);
  add_reshape(q0, r1_out);
  add_qdq(r1_out, q1);

  Node* tr = graph.NewNode();
  tr->operation.type = ToString(OperationType::kTranspose);
  tr->operation.attributes = TransposeAttributes{BHWC(0, 2, 1, 3)};
  graph.AddConsumer(tr->id, q1->id);
  graph.SetProducer(tr->id, tr_out->id);

  add_qdq(tr_out, q2);
  add_reshape(q2, r2_out);
  add_qdq(r2_out, q3);

  ASSERT_OK(SimplifyQuantizeAndLayout(&graph));

  // Expect: sdpa -> Reshape -> QDQ -> Transpose -> Reshape (5 nodes; 3 QDQs
  // removed and the remaining QDQ sunk behind the first Reshape).
  std::vector<std::string> op_types;
  for (const Node* n : graph.nodes()) {
    op_types.push_back(n->operation.type);
  }
  EXPECT_EQ(op_types, (std::vector<std::string>{
                          kFusedSdpaCacheUpdateType,
                          ToString(OperationType::kReshape),
                          ToString(OperationType::kQuantizeAndDequantize),
                          ToString(OperationType::kTranspose),
                          ToString(OperationType::kReshape),
                      }));
}

TEST(SimplifyQuantizeAndLayoutTest,
     PreservesDifferentGridAndCastBoundaryGraphFloat32) {
  GraphFloat32 graph;
  Value* in = graph.NewValue();
  in->tensor.type = DataType::kFloat16;
  in->tensor.shape = BHWC(1, 1, 4, 8);

  Value* v1 = graph.NewValue();
  v1->tensor.type = DataType::kFloat16;
  v1->tensor.shape = BHWC(1, 1, 4, 8);

  Value* v2 = graph.NewValue();
  v2->tensor.type = DataType::kFloat16;
  v2->tensor.shape = BHWC(1, 1, 4, 8);

  Value* v3 = graph.NewValue();
  v3->tensor.type = DataType::kFloat32;
  v3->tensor.shape = BHWC(1, 1, 4, 8);

  Value* v4 = graph.NewValue();
  v4->tensor.type = DataType::kFloat32;
  v4->tensor.shape = BHWC(1, 1, 4, 8);

  Node* q1 = graph.NewNode();
  q1->operation.type = ToString(OperationType::kQuantizeAndDequantize);
  q1->operation.attributes = MakeQdqAttr(0.05f);
  graph.AddConsumer(q1->id, in->id);
  graph.SetProducer(q1->id, v1->id);

  // Different scale must NOT be removed.
  Node* q2 = graph.NewNode();
  q2->operation.type = ToString(OperationType::kQuantizeAndDequantize);
  q2->operation.attributes = MakeQdqAttr(0.10f);
  graph.AddConsumer(q2->id, v1->id);
  graph.SetProducer(q2->id, v2->id);

  // Cast breaks grid propagation so q3 must NOT be removed.
  Node* cast = graph.NewNode();
  cast->operation.type = ToString(OperationType::kCast);
  graph.AddConsumer(cast->id, v2->id);
  graph.SetProducer(cast->id, v3->id);

  Node* q3 = graph.NewNode();
  q3->operation.type = ToString(OperationType::kQuantizeAndDequantize);
  q3->operation.attributes = MakeQdqAttr(0.10f);
  graph.AddConsumer(q3->id, v3->id);
  graph.SetProducer(q3->id, v4->id);

  ASSERT_OK(SimplifyQuantizeAndLayout(&graph));
  EXPECT_EQ(graph.nodes().size(), 4u);
}

TEST(SimplifyQuantizeAndLayoutTest,
     CollapsesUnitAxisTransposeAndConsecutiveReshapesGraphFloat32) {
  GraphFloat32 graph;
  Value* in = graph.NewValue();
  in->tensor.type = DataType::kFloat16;
  in->tensor.shape = BHWC(1, 8, 1, 128);

  Value* v1 = graph.NewValue();
  v1->tensor.type = DataType::kFloat16;
  v1->tensor.shape = BHWC(1, 1, 8, 128);

  Value* v2 = graph.NewValue();
  v2->tensor.type = DataType::kFloat16;
  v2->tensor.shape = BHWC(1, 1, 1, 1024);

  Node* tr = graph.NewNode();
  tr->operation.type = ToString(OperationType::kTranspose);
  tr->operation.attributes = TransposeAttributes{BHWC(0, 2, 1, 3)};
  graph.AddConsumer(tr->id, in->id);
  graph.SetProducer(tr->id, v1->id);

  Node* reshape = graph.NewNode();
  reshape->operation.type = ToString(OperationType::kReshape);
  reshape->operation.attributes = ReshapeAttributes{BHWC(1, 1, 1, 1024)};
  graph.AddConsumer(reshape->id, v1->id);
  graph.SetProducer(reshape->id, v2->id);

  ASSERT_OK(SimplifyQuantizeAndLayout(&graph));
  ASSERT_EQ(graph.nodes().size(), 1u);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(OperationType::kReshape));
  EXPECT_EQ(graph.FindInputs(graph.nodes()[0]->id)[0]->id, in->id);
  EXPECT_EQ(graph.FindOutputs(graph.nodes()[0]->id)[0]->id, v2->id);
}

TEST(SimplifyQuantizeAndLayoutTest,
     DoesNotSinkQdqAfterSingleConsumerFullyConnectedGraphFloat32) {
  GraphFloat32 graph;
  Value* in = graph.NewValue();
  in->tensor.type = DataType::kFloat16;
  in->tensor.shape = BHWC(1, 1, 4, 16);

  Value* fc_out = graph.NewValue();
  fc_out->tensor.type = DataType::kFloat16;
  fc_out->tensor.shape = BHWC(1, 1, 4, 16);

  Value* q_out = graph.NewValue();
  q_out->tensor.type = DataType::kFloat16;
  q_out->tensor.shape = BHWC(1, 1, 4, 16);

  Value* r_out = graph.NewValue();
  r_out->tensor.type = DataType::kFloat16;
  r_out->tensor.shape = BHWC(1, 4, 1, 16);

  Node* fc = graph.NewNode();
  fc->operation.type = ToString(OperationType::kFullyConnected);
  graph.AddConsumer(fc->id, in->id);
  graph.SetProducer(fc->id, fc_out->id);

  Node* qdq = graph.NewNode();
  qdq->operation.type = ToString(OperationType::kQuantizeAndDequantize);
  qdq->operation.attributes = MakeQdqAttr(0.05f);
  graph.AddConsumer(qdq->id, fc_out->id);
  graph.SetProducer(qdq->id, q_out->id);

  Node* reshape = graph.NewNode();
  reshape->operation.type = ToString(OperationType::kReshape);
  reshape->operation.attributes = ReshapeAttributes{BHWC(1, 4, 1, 16)};
  graph.AddConsumer(reshape->id, q_out->id);
  graph.SetProducer(reshape->id, r_out->id);

  ASSERT_OK(SimplifyQuantizeAndLayout(&graph));
  std::vector<std::string> op_types;
  for (const Node* n : graph.nodes()) {
    op_types.push_back(n->operation.type);
  }
  EXPECT_EQ(op_types, (std::vector<std::string>{
                          ToString(OperationType::kFullyConnected),
                          ToString(OperationType::kQuantizeAndDequantize),
                          ToString(OperationType::kReshape),
                      }));
}

TEST(SimplifyQuantizeAndLayoutTest,
     RemovesRedundantQdqsAndCollapsesLayoutIrModel) {
  IrModel model;
  IrTensor* in = model.add_tensor(DataType::kFloat16, BHWC(1, 2, 1, 128));
  IrTensor* sdpa_out = model.add_tensor(DataType::kFloat16, BHWC(1, 2, 1, 128));
  IrTensor* q0 = model.add_tensor(DataType::kFloat16, BHWC(1, 2, 1, 128));
  IrTensor* tr_out = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 2, 128));
  IrTensor* q1 = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 2, 128));
  IrTensor* r_out = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 1, 256));
  IrTensor* q2 = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 1, 256));
  model.add_input(in->id);
  model.add_output(q2->id);

  IrOp* sdpa = model.add_op();
  sdpa->name = kFusedSdpaCacheUpdateType;
  model.AddConsumer(in->id, sdpa->id);
  model.SetProducer(sdpa_out->id, sdpa->id);

  auto add_qdq = [&](IrTensor* src, IrTensor* dst) {
    IrOp* op = model.add_op();
    op->name = ToString(OperationType::kQuantizeAndDequantize);
    op->attr = MakeQdqAttr(0.05f);
    model.AddConsumer(src->id, op->id);
    model.SetProducer(dst->id, op->id);
  };

  add_qdq(sdpa_out, q0);

  IrOp* tr = model.add_op();
  tr->name = ToString(OperationType::kTranspose);
  tr->attr = TransposeAttributes{BHWC(0, 2, 1, 3)};
  model.AddConsumer(q0->id, tr->id);
  model.SetProducer(tr_out->id, tr->id);

  add_qdq(tr_out, q1);

  IrOp* r = model.add_op();
  r->name = ToString(OperationType::kReshape);
  r->attr = ReshapeAttributes{BHWC(1, 1, 1, 256)};
  model.AddConsumer(q1->id, r->id);
  model.SetProducer(r_out->id, r->id);

  add_qdq(r_out, q2);

  ASSERT_OK(ir::SimplifyQuantizeAndLayout(&model));

  // Expect: sdpa -> Reshape([1,1,1,256]) -> QDQ -> q2 (3 live ops total;
  // unit-axis Transpose merged with Reshape, 2 redundant QDQs removed, and the
  // remaining QDQ sunk behind the merged Reshape).
  std::vector<std::string> live_ops;
  for (const auto& op_ptr : model.ops()) {
    if (op_ptr != nullptr) {
      live_ops.push_back(op_ptr->name);
    }
  }
  EXPECT_EQ(live_ops, (std::vector<std::string>{
                          kFusedSdpaCacheUpdateType,
                          ToString(OperationType::kReshape),
                          ToString(OperationType::kQuantizeAndDequantize),
                      }));
  ASSERT_EQ(model.outputs().size(), 1u);
  EXPECT_EQ(model.outputs()[0], q2->id);
}

TEST(SimplifyQuantizeAndLayoutTest,
     PreservesDualGraphOutputsAndVariableTensors) {
  // IrModel: when both input and output of a redundant QDQ are graph outputs,
  // the QDQ must not be removed (removing it would delete a graph output).
  {
    IrModel model;
    IrTensor* in = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 8));
    IrTensor* q1_out = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 8));
    IrTensor* q2_out = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 8));
    model.add_input(in->id);
    model.add_output(q1_out->id);
    model.add_output(q2_out->id);

    IrOp* q1 = model.add_op();
    q1->name = ToString(OperationType::kQuantizeAndDequantize);
    q1->attr = MakeQdqAttr(0.05f);
    model.AddConsumer(in->id, q1->id);
    model.SetProducer(q1_out->id, q1->id);

    IrOp* q2 = model.add_op();
    q2->name = ToString(OperationType::kQuantizeAndDequantize);
    q2->attr = MakeQdqAttr(0.05f);
    model.AddConsumer(q1_out->id, q2->id);
    model.SetProducer(q2_out->id, q2->id);

    ASSERT_OK(ir::SimplifyQuantizeAndLayout(&model));
    EXPECT_NE(model.tensor(q1_out->id), nullptr);
    EXPECT_NE(model.tensor(q2_out->id), nullptr);
    int live_ops = 0;
    for (const auto& op : model.ops()) {
      if (op != nullptr) ++live_ops;
    }
    EXPECT_EQ(live_ops, 2);
  }

  // GraphFloat32: variable input tensors are never bypassed or sunk across.
  {
    GraphFloat32 graph;
    Value* in = graph.NewValue();
    in->tensor.type = DataType::kFloat16;
    in->tensor.shape = BHWC(1, 1, 4, 8);
    in->tensor.is_variable_input = true;

    Value* q1_out = graph.NewValue();
    q1_out->tensor.type = DataType::kFloat16;
    q1_out->tensor.shape = BHWC(1, 1, 4, 8);

    Value* r_out = graph.NewValue();
    r_out->tensor.type = DataType::kFloat16;
    r_out->tensor.shape = BHWC(1, 4, 1, 8);

    Node* q1 = graph.NewNode();
    q1->operation.type = ToString(OperationType::kQuantizeAndDequantize);
    q1->operation.attributes = MakeQdqAttr(0.05f);
    graph.AddConsumer(q1->id, in->id);
    graph.SetProducer(q1->id, q1_out->id);

    Node* r = graph.NewNode();
    r->operation.type = ToString(OperationType::kReshape);
    r->operation.attributes = ReshapeAttributes{BHWC(1, 4, 1, 8)};
    graph.AddConsumer(r->id, q1_out->id);
    graph.SetProducer(r->id, r_out->id);

    ASSERT_OK(SimplifyQuantizeAndLayout(&graph));
    ASSERT_EQ(graph.nodes().size(), 2u);
    EXPECT_EQ(graph.nodes()[0]->operation.type,
              ToString(OperationType::kQuantizeAndDequantize));
    EXPECT_EQ(graph.nodes()[1]->operation.type,
              ToString(OperationType::kReshape));
  }
}

}  // namespace
}  // namespace litert::ml_drift
