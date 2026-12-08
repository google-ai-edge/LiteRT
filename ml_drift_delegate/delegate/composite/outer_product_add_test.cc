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

#include "ml_drift_delegate/delegate/composite/outer_product_add.h"

#include <cstddef>

#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::Value;

Value* NewValue(GraphFloat32& graph, const BHWC& shape,
                DataType type = DataType::kFloat32) {
  Value* v = graph.NewValue();
  v->tensor.type = type;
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

Node* AddBinary(GraphFloat32& graph, OperationType type, Value* a, Value* b,
                Value* out) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(type);
  graph.AddConsumer(node->id, a->id);
  graph.AddConsumer(node->id, b->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

Node* AddAbs(GraphFloat32& graph, Value* in, Value* out) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kAbs);
  graph.AddConsumer(node->id, in->id);
  graph.SetProducer(node->id, out->id);
  return node;
}

Node* AddConsumerNode(GraphFloat32& graph, Value* in) {
  return AddAbs(graph, in, NewValue(graph, in->tensor.shape));
}

// The Qwen4 hyper-connection inject with T rows, S streams and C channels:
//   x [1, T, C] -> [T, 1, C], g [1, T, S] -> [T, S, 1],
//   out [T, S, C] = h + x * g, read by one op.
struct Pattern {
  GraphFloat32 graph;
  Value* h;
  Value* x;
  Value* g;
  Value* x_rows;
  Value* g_rows;
  Value* m;
  Value* out;
  Node* mul;
};

struct Options {
  int rows_h = 1;
  int rows_w = 6;
  int streams = 4;
  int channels = 8;
  bool swap_add = false;
  bool swap_mul = false;
  DataType x_type = DataType::kFloat32;
};

void BuildPattern(Pattern& p, const Options& o = Options()) {
  const int t = o.rows_h * o.rows_w;
  Value* h_in = NewValue(p.graph, BHWC(t, 1, o.streams, o.channels));
  Value* x_in = NewValue(p.graph, BHWC(1, o.rows_h, o.rows_w, o.channels),
                         o.x_type);
  Value* g_in = NewValue(p.graph, BHWC(1, o.rows_h, o.rows_w, o.streams));
  p.h = NewValue(p.graph, h_in->tensor.shape);
  p.x = NewValue(p.graph, x_in->tensor.shape, o.x_type);
  p.g = NewValue(p.graph, g_in->tensor.shape);
  AddAbs(p.graph, h_in, p.h);
  AddAbs(p.graph, x_in, p.x);
  AddAbs(p.graph, g_in, p.g);
  p.x_rows = NewValue(p.graph, BHWC(t, 1, 1, o.channels), o.x_type);
  p.g_rows = NewValue(p.graph, BHWC(t, 1, o.streams, 1));
  p.m = NewValue(p.graph, BHWC(t, 1, o.streams, o.channels));
  p.out = NewValue(p.graph, BHWC(t, 1, o.streams, o.channels));
  AddReshape(p.graph, p.x, p.x_rows);
  AddReshape(p.graph, p.g, p.g_rows);
  p.mul = o.swap_mul ? AddBinary(p.graph, OperationType::kMul, p.g_rows,
                                 p.x_rows, p.m)
                     : AddBinary(p.graph, OperationType::kMul, p.x_rows,
                                 p.g_rows, p.m);
  if (o.swap_add) {
    AddBinary(p.graph, OperationType::kAdd, p.m, p.h, p.out);
  } else {
    AddBinary(p.graph, OperationType::kAdd, p.h, p.m, p.out);
  }
  AddConsumerNode(p.graph, p.out);
}

void ExpectFused(Pattern& p, size_t nodes_before) {
  const auto x_rows_id = p.x_rows->id;
  const auto g_rows_id = p.g_rows->id;
  const auto m_id = p.m->id;

  ASSERT_TRUE(FuseOuterProductAdd(&p.graph).ok());

  EXPECT_EQ(p.graph.nodes().size(), nodes_before - 3);
  Node* fused = p.graph.FindProducer(p.out->id);
  ASSERT_NE(fused, nullptr);
  EXPECT_EQ(fused->operation.type, kOuterProductAddType);
  const auto inputs = p.graph.FindInputs(fused->id);
  ASSERT_EQ(inputs.size(), 3u);
  EXPECT_EQ(inputs[0]->id, p.h->id);
  EXPECT_EQ(inputs[1]->id, p.x->id);
  EXPECT_EQ(inputs[2]->id, p.g->id);
  EXPECT_EQ(p.graph.GetValue(x_rows_id), nullptr);
  EXPECT_EQ(p.graph.GetValue(g_rows_id), nullptr);
  EXPECT_EQ(p.graph.GetValue(m_id), nullptr);
  EXPECT_EQ(p.graph.FindConsumers(p.out->id).size(), 1u);
  // The fused node comes after the producers of its inputs.
  bool seen_inputs = false;
  for (Node* node : p.graph.nodes()) {
    if (node->id == p.graph.FindProducer(p.g->id)->id) seen_inputs = true;
    if (node->id == fused->id) EXPECT_TRUE(seen_inputs);
  }
}

void ExpectNotFused(Pattern& p, size_t nodes_before) {
  ASSERT_TRUE(FuseOuterProductAdd(&p.graph).ok());
  EXPECT_EQ(p.graph.nodes().size(), nodes_before);
  Node* producer = p.graph.FindProducer(p.out->id);
  ASSERT_NE(producer, nullptr);
  EXPECT_EQ(producer->operation.type, ToString(OperationType::kAdd));
}

TEST(FuseOuterProductAddTest, FusesReshapesMulAdd) {
  Pattern p;
  BuildPattern(p);
  ExpectFused(p, p.graph.nodes().size());
}

TEST(FuseOuterProductAddTest, FusesWithOperandsInEitherOrder) {
  for (bool swap_add : {false, true}) {
    for (bool swap_mul : {false, true}) {
      Pattern p;
      Options o;
      o.swap_add = swap_add;
      o.swap_mul = swap_mul;
      BuildPattern(p, o);
      ExpectFused(p, p.graph.nodes().size());
    }
  }
}

TEST(FuseOuterProductAddTest, FusesRowsSplitOverHeightAndWidth) {
  Pattern p;
  Options o;
  o.rows_h = 2;
  o.rows_w = 3;
  BuildPattern(p, o);
  ExpectFused(p, p.graph.nodes().size());
}

TEST(FuseOuterProductAddTest, SkipsSharedIntermediates) {
  for (int which = 0; which < 3; ++which) {
    Pattern p;
    BuildPattern(p);
    AddConsumerNode(p.graph, which == 0   ? p.x_rows
                             : which == 1 ? p.g_rows
                                          : p.m);
    ExpectNotFused(p, p.graph.nodes().size());
  }
}

TEST(FuseOuterProductAddTest, SkipsExportedIntermediates) {
  for (int which = 0; which < 3; ++which) {
    for (bool variable : {false, true}) {
      Pattern p;
      BuildPattern(p);
      Value* v = which == 0 ? p.x_rows : which == 1 ? p.g_rows : p.m;
      if (variable) {
        v->tensor.is_variable_input = true;
      } else {
        p.graph.AddKnownGraphOutput(v);
      }
      ExpectNotFused(p, p.graph.nodes().size());
    }
  }
}

TEST(FuseOuterProductAddTest, SkipsExportedOutput) {
  for (bool variable : {false, true}) {
    Pattern p;
    BuildPattern(p);
    if (variable) {
      p.out->tensor.is_variable_input = true;
    } else {
      p.graph.AddKnownGraphOutput(p.out);
    }
    ExpectNotFused(p, p.graph.nodes().size());
  }
}

TEST(FuseOuterProductAddTest, SkipsInputsThatAreGraphInputs) {
  for (int which = 0; which < 3; ++which) {
    Pattern p;
    BuildPattern(p);
    Value* v = which == 0 ? p.h : which == 1 ? p.x : p.g;
    // Detach the producer, so the value becomes a graph input.
    Node* producer = p.graph.FindProducer(v->id);
    ASSERT_TRUE(p.graph.DeleteNode(producer->id).ok());
    ExpectNotFused(p, p.graph.nodes().size());
  }
}

TEST(FuseOuterProductAddTest, SkipsExportedInputs) {
  for (int which = 0; which < 3; ++which) {
    for (bool variable : {false, true}) {
      Pattern p;
      BuildPattern(p);
      Value* v = which == 0 ? p.h : which == 1 ? p.x : p.g;
      if (variable) {
        v->tensor.is_variable_input = true;
      } else {
        p.graph.AddKnownGraphOutput(v);
      }
      ExpectNotFused(p, p.graph.nodes().size());
    }
  }
}

TEST(FuseOuterProductAddTest, SkipsMulWithConstantOperand) {
  Pattern p;
  BuildPattern(p);
  ElementwiseAttributes attr;
  attr.param = 2.0f;
  p.mul->operation.attributes = attr;
  ExpectNotFused(p, p.graph.nodes().size());
}

TEST(FuseOuterProductAddTest, SkipsChannelsNotMultipleOfFour) {
  Pattern p;
  Options o;
  o.channels = 6;
  BuildPattern(p, o);
  ExpectNotFused(p, p.graph.nodes().size());
}

TEST(FuseOuterProductAddTest, SkipsWhenRowsDoNotMatch) {
  Pattern p;
  BuildPattern(p);
  // g has rows [1, 2, 3] while x has [1, 1, 6].
  p.g->tensor.shape = BHWC(1, 2, 3, 4);
  ExpectNotFused(p, p.graph.nodes().size());
}

TEST(FuseOuterProductAddTest, SkipsMixedTypes) {
  Pattern p;
  Options o;
  o.x_type = DataType::kFloat16;
  BuildPattern(p, o);
  ExpectNotFused(p, p.graph.nodes().size());
}

TEST(FuseOuterProductAddTest, SkipsReshapeWhoseAttributeDiffersFromItsOutput) {
  Pattern p;
  BuildPattern(p);
  Node* reshape = p.graph.FindProducer(p.x_rows->id);
  ReshapeAttributes attr;
  attr.new_shape = BHWC(1, 1, 6, 8);
  reshape->operation.attributes = attr;
  ExpectNotFused(p, p.graph.nodes().size());
}

}  // namespace
}  // namespace litert::ml_drift
