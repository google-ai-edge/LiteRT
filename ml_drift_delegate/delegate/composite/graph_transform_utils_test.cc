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

#include "ml_drift_delegate/delegate/composite/graph_transform_utils.h"

#include <any>
#include <cfloat>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::ConcatAttributes;
using ::ml_drift::ConstTensorAttributes;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::SliceAttributes;
using ::ml_drift::TensorFloat16;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorInt32;
using ::ml_drift::TransposeAttributes;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensor;
using ::ml_drift::ir::IrTensorId;

Value* AddGraphValue(GraphFloat32& graph, DataType dtype, const BHWC& shape) {
  Value* v = graph.NewValue();
  v->tensor.type = dtype;
  v->tensor.shape = shape;
  return v;
}

TEST(GraphTransformUtilsTest, ScalarConstExtractors) {
  ConstTensorAttributes f32_attr;
  TensorFloat32 f32_tensor;
  f32_tensor.shape = BHWC(1, 1, 1, 1);
  f32_tensor.data = {-10000.0f};
  f32_attr.tensor = std::move(f32_tensor);
  EXPECT_EQ(GetScalarFloatFromConstAttr(f32_attr), -10000.0f);
  EXPECT_EQ(GetScalarIntFromConstAttr(f32_attr), std::nullopt);

  ConstTensorAttributes f16_attr;
  TensorFloat16 f16_tensor;
  f16_tensor.shape = BHWC(1, 1, 1, 1);
  f16_tensor.data = {::ml_drift::half(2.5f)};
  f16_attr.tensor = std::move(f16_tensor);
  EXPECT_EQ(GetScalarFloatFromConstAttr(f16_attr), 2.5f);

  ConstTensorAttributes i32_attr;
  TensorInt32 i32_tensor;
  i32_tensor.shape = BHWC(1, 1, 1, 1);
  i32_tensor.data = {128};
  i32_attr.tensor = std::move(i32_tensor);
  EXPECT_EQ(GetScalarIntFromConstAttr(i32_attr), 128);
  EXPECT_EQ(GetScalarFloatFromConstAttr(i32_attr), std::nullopt);

  // Multi-element constant tensors are rejected.
  ConstTensorAttributes vec_attr;
  TensorInt32 vec_tensor;
  vec_tensor.shape = BHWC(1, 1, 1, 2);
  vec_tensor.data = {1, 2};
  vec_attr.tensor = std::move(vec_tensor);
  EXPECT_EQ(GetScalarIntFromConstAttr(vec_attr), std::nullopt);
  EXPECT_EQ(GetScalarFloatFromConstAttr(std::any()), std::nullopt);
}

TEST(GraphTransformUtilsTest, ScalarElementwiseExtractorsAndOverflowBounds) {
  ElementwiseAttributes f_attr;
  f_attr.param = 3.5f;
  EXPECT_EQ(GetScalarFloatFromElementwiseAttr(f_attr), 3.5f);
  EXPECT_EQ(GetScalarIntFromElementwiseAttr(f_attr), std::nullopt);

  ElementwiseAttributes exact_f_attr;
  exact_f_attr.param = -42.0f;
  EXPECT_EQ(GetScalarIntFromElementwiseAttr(exact_f_attr), -42);

  // Boundary exact int32 minimum in float (-2^31) is representable; +2^31 and
  // larger finite floats must be rejected without UB.
  ElementwiseAttributes min_int_f_attr;
  min_int_f_attr.param = static_cast<float>(std::numeric_limits<int>::min());
  EXPECT_EQ(GetScalarIntFromElementwiseAttr(min_int_f_attr),
            std::numeric_limits<int>::min());

  for (float bad_float : {2147483648.0f, 1e20f, FLT_MAX, -FLT_MAX,
                          std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    ElementwiseAttributes overflow_f;
    overflow_f.param = bad_float;
    EXPECT_EQ(GetScalarIntFromElementwiseAttr(overflow_f), std::nullopt);
  }

  ElementwiseAttributes i_attr;
  i_attr.param = -7;
  EXPECT_EQ(GetScalarIntFromElementwiseAttr(i_attr), -7);

  ElementwiseAttributes ok_u_attr;
  ok_u_attr.param = static_cast<unsigned int>(std::numeric_limits<int>::max());
  EXPECT_EQ(GetScalarIntFromElementwiseAttr(ok_u_attr),
            std::numeric_limits<int>::max());

  // Unsigned values exceeding INT_MAX must not wrap to negative.
  ElementwiseAttributes overflow_u_attr;
  overflow_u_attr.param =
      static_cast<unsigned int>(std::numeric_limits<int>::max()) + 1u;
  EXPECT_EQ(GetScalarIntFromElementwiseAttr(overflow_u_attr), std::nullopt);

  ElementwiseAttributes max_u_attr;
  max_u_attr.param = std::numeric_limits<unsigned int>::max();
  EXPECT_EQ(GetScalarIntFromElementwiseAttr(max_u_attr), std::nullopt);
}

TEST(GraphTransformUtilsTest, AttributePredicates) {
  SliceAttributes slice_attr;
  slice_attr.starts = BHWC(0, 0, 0, 1);
  slice_attr.ends = BHWC(1, 1, 1, 2);
  slice_attr.strides = BHWC(1, 1, 1, 1);
  EXPECT_TRUE(
      IsUnitStrideSlice(slice_attr, BHWC(0, 0, 0, 1), BHWC(1, 1, 1, 2)));
  EXPECT_FALSE(
      IsUnitStrideSlice(slice_attr, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, 2)));
  slice_attr.strides = BHWC(1, 1, 1, 2);
  EXPECT_FALSE(
      IsUnitStrideSlice(slice_attr, BHWC(0, 0, 0, 1), BHWC(1, 1, 1, 2)));

  ConcatAttributes concat_attr;
  concat_attr.axis = Axis::kWidth;
  EXPECT_TRUE(IsConcatOnAxis(concat_attr, Axis::kWidth));
  EXPECT_FALSE(IsConcatOnAxis(concat_attr, Axis::kChannels));

  TransposeAttributes tr_attr;
  tr_attr.perm = BHWC(0, 1, 3, 2);
  EXPECT_TRUE(IsSwapLastTwoDimsTranspose(tr_attr));
  tr_attr.perm = BHWC(0, 2, 1, 3);
  EXPECT_FALSE(IsSwapLastTwoDimsTranspose(tr_attr));
}

TEST(GraphTransformUtilsTest, PeelCopyAndSingleUseGraphFloat32) {
  GraphFloat32 graph;
  Value* src = AddGraphValue(graph, DataType::kInt32, BHWC(1, 1, 1, 1));
  Node* c1 = graph.NewNode();
  c1->operation.type = GetCommonOpNames().copy;
  graph.AddConsumer(c1->id, src->id);
  Value* mid = AddGraphValue(graph, DataType::kInt32, BHWC(1, 1, 1, 1));
  graph.SetProducer(c1->id, mid->id);

  Node* c2 = graph.NewNode();
  c2->operation.type = GetCommonOpNames().copy;
  graph.AddConsumer(c2->id, mid->id);
  Value* dst = AddGraphValue(graph, DataType::kInt32, BHWC(1, 1, 1, 1));
  graph.SetProducer(c2->id, dst->id);

  EXPECT_EQ(PeelCopy(&graph, dst), src);
  EXPECT_EQ(PeelCopy(&graph, nullptr), nullptr);

  absl::flat_hash_set<ValueId> outputs = {dst->id};
  EXPECT_TRUE(IsSingleUseInternal(&graph, mid, outputs));
  EXPECT_FALSE(IsSingleUseInternal(&graph, dst, outputs));
  EXPECT_FALSE(IsSingleUseInternal(&graph, nullptr, outputs));
}

TEST(GraphTransformUtilsTest, MatchElementwiseIntConstBothGraphs) {
  // GraphFloat32: 1-input with runtime_tensor_is_second and 2-input const.
  GraphFloat32 graph;
  Value* x = AddGraphValue(graph, DataType::kInt32, BHWC(1, 1, 1, 1));
  Node* mod_node = graph.NewNode();
  mod_node->operation.type = GetCommonOpNames().floor_mod;
  ElementwiseAttributes mod_attr;
  mod_attr.param = 16;
  mod_attr.runtime_tensor_is_second = true;
  mod_node->operation.attributes = mod_attr;
  graph.AddConsumer(mod_node->id, x->id);
  Value* mod_out = AddGraphValue(graph, DataType::kInt32, BHWC(1, 1, 1, 1));
  graph.SetProducer(mod_node->id, mod_out->id);

  EXPECT_EQ(MatchElementwiseIntConst(&graph, mod_node, OperationType::kFloorMod,
                                     16, /*require_first_runtime=*/true),
            nullptr);
  EXPECT_EQ(MatchElementwiseIntConst(&graph, mod_node, OperationType::kFloorMod,
                                     16, /*require_first_runtime=*/false),
            x);

  // IrModel: 2-input commutative kMinimum with constant as input 0.
  IrModel model;
  IrTensorId ix = model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 1))->id;
  model.add_input(ix);
  IrOp* const_op = model.add_op();
  const_op->name = GetCommonOpNames().constant;
  ConstTensorAttributes c_attr;
  TensorInt32 c_tensor;
  c_tensor.shape = BHWC(1, 1, 1, 1);
  c_tensor.data = {32};
  c_attr.tensor = std::move(c_tensor);
  const_op->attr = std::move(c_attr);
  IrTensorId c_id = model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 1))->id;
  model.SetProducer(c_id, const_op->id);

  IrOp* min_op = model.add_op();
  min_op->name = GetCommonOpNames().minimum;
  model.AddConsumer(c_id, min_op->id);
  model.AddConsumer(ix, min_op->id);
  IrTensorId min_out = model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 1))->id;
  model.SetProducer(min_out, min_op->id);

  EXPECT_EQ(
      ir::MatchElementwiseIntConst(&model, min_op, OperationType::kMinimum, 32,
                                   /*require_first_runtime=*/false),
      ix);
  EXPECT_EQ(
      ir::MatchElementwiseIntConst(&model, min_op, OperationType::kMinimum, 32,
                                   /*require_first_runtime=*/true),
      std::nullopt);
}

TEST(GraphTransformUtilsTest, PruneDeadNodesPreservesLiveMultiOutputProducer) {
  GraphFloat32 graph;
  Value* in = AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
  Node* multi = graph.NewNode();
  multi->operation.type = "split";
  graph.AddConsumer(multi->id, in->id);
  Value* dead_branch =
      AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 2));
  Value* live_branch =
      AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 2));
  graph.SetProducer(multi->id, dead_branch->id);
  graph.SetProducer(multi->id, live_branch->id);

  Node* dead_consumer = graph.NewNode();
  dead_consumer->operation.type = GetCommonOpNames().copy;
  graph.AddConsumer(dead_consumer->id, dead_branch->id);
  Value* dead_out = AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 2));
  graph.SetProducer(dead_consumer->id, dead_out->id);

  const ::ml_drift::NodeId dead_consumer_id = dead_consumer->id;
  const ::ml_drift::NodeId multi_id = multi->id;
  const ValueId dead_branch_id = dead_branch->id;
  const ValueId live_branch_id = live_branch->id;
  const size_t initial_outputs_size = graph.outputs().size();
  absl::flat_hash_set<ValueId> orig_outputs = {live_branch_id};
  ASSERT_TRUE(PruneDeadNodes(&graph, {dead_out->id}, orig_outputs).ok());
  // Fixed-point guard keeps `dead_consumer` alive so `dead_branch` is never
  // exposed as a new consumer-less output of surviving `multi`.
  EXPECT_NE(graph.GetNode(dead_consumer_id), nullptr);
  EXPECT_NE(graph.GetNode(multi_id), nullptr);
  EXPECT_NE(graph.GetValue(live_branch_id), nullptr);
  EXPECT_FALSE(graph.IsGraphOutput(dead_branch_id));
  EXPECT_EQ(graph.outputs().size(), initial_outputs_size);
}

TEST(GraphTransformUtilsTest,
     PruneDeadNodesPositiveChainAndMultiHopFixedPoint) {
  // 1. Positive pruning: dead chain off a still-live graph input is completely
  // removed, leaving only the original live graph output.
  {
    GraphFloat32 graph;
    Value* in = AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
    Node* live_op = graph.NewNode();
    live_op->operation.type = GetCommonOpNames().copy;
    graph.AddConsumer(live_op->id, in->id);
    Value* live_out =
        AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
    graph.SetProducer(live_op->id, live_out->id);

    Node* dead1 = graph.NewNode();
    dead1->operation.type = GetCommonOpNames().copy;
    graph.AddConsumer(dead1->id, in->id);
    Value* mid = AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
    graph.SetProducer(dead1->id, mid->id);

    Node* dead2 = graph.NewNode();
    dead2->operation.type = GetCommonOpNames().copy;
    graph.AddConsumer(dead2->id, mid->id);
    Value* dead_out =
        AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
    graph.SetProducer(dead2->id, dead_out->id);

    const ::ml_drift::NodeId dead1_id = dead1->id;
    const ::ml_drift::NodeId dead2_id = dead2->id;
    const ValueId live_out_id = live_out->id;
    absl::flat_hash_set<ValueId> orig_outputs = {live_out_id};
    ASSERT_TRUE(PruneDeadNodes(&graph, {dead_out->id}, orig_outputs).ok());
    EXPECT_EQ(graph.GetNode(dead1_id), nullptr);
    EXPECT_EQ(graph.GetNode(dead2_id), nullptr);
    ASSERT_EQ(graph.outputs().size(), 1u);
    EXPECT_EQ(graph.outputs()[0]->id, live_out_id);
  }

  // 2. Multi-hop fixed-point guard: `multi -> dead_branch -> hop1 -> hop2`
  // keeps both `hop1` and `hop2` alive so neither `dead_branch` nor `hop1_out`
  // is exposed as a new graph output.
  {
    GraphFloat32 graph;
    Value* in = AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
    Node* multi = graph.NewNode();
    multi->operation.type = "split";
    graph.AddConsumer(multi->id, in->id);
    Value* dead_branch =
        AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 2));
    Value* live_branch =
        AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 2));
    graph.SetProducer(multi->id, dead_branch->id);
    graph.SetProducer(multi->id, live_branch->id);

    Node* hop1 = graph.NewNode();
    hop1->operation.type = GetCommonOpNames().copy;
    graph.AddConsumer(hop1->id, dead_branch->id);
    Value* hop1_out =
        AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 2));
    graph.SetProducer(hop1->id, hop1_out->id);

    Node* hop2 = graph.NewNode();
    hop2->operation.type = GetCommonOpNames().copy;
    graph.AddConsumer(hop2->id, hop1_out->id);
    Value* dead_out =
        AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 2));
    graph.SetProducer(hop2->id, dead_out->id);

    const ::ml_drift::NodeId hop1_id = hop1->id;
    const ::ml_drift::NodeId hop2_id = hop2->id;
    const ValueId dead_branch_id = dead_branch->id;
    const ValueId hop1_out_id = hop1_out->id;
    const ValueId live_branch_id = live_branch->id;
    ASSERT_TRUE(PruneDeadNodes(&graph, {dead_out->id}, {live_branch_id}).ok());
    EXPECT_NE(graph.GetNode(hop1_id), nullptr);
    EXPECT_NE(graph.GetNode(hop2_id), nullptr);
    EXPECT_FALSE(graph.IsGraphOutput(dead_branch_id));
    EXPECT_FALSE(graph.IsGraphOutput(hop1_out_id));
  }
}

TEST(GraphTransformUtilsTest,
     IrPruneDeadOpsPositiveChainAndMultiHopFixedPoint) {
  // 1. Positive pruning: dead 2-op chain off a live input is completely removed
  // without altering `model.outputs()`.
  {
    IrModel model;
    IrTensorId in = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
    model.add_input(in);

    IrOp* live_op = model.add_op();
    live_op->name = GetCommonOpNames().copy;
    model.AddConsumer(in, live_op->id);
    IrTensorId live_out =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
    model.SetProducer(live_out, live_op->id);
    model.add_output(live_out);

    IrOp* dead1 = model.add_op();
    dead1->name = GetCommonOpNames().copy;
    model.AddConsumer(in, dead1->id);
    IrTensorId mid = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
    model.SetProducer(mid, dead1->id);

    IrOp* dead2 = model.add_op();
    dead2->name = GetCommonOpNames().copy;
    model.AddConsumer(mid, dead2->id);
    IrTensorId dead_out =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
    model.SetProducer(dead_out, dead2->id);

    const ::ml_drift::ir::IrOpId dead1_id = dead1->id;
    const ::ml_drift::ir::IrOpId dead2_id = dead2->id;
    ASSERT_TRUE(ir::PruneDeadOps(&model, {dead_out}, {live_out}).ok());
    EXPECT_EQ(model.op(dead1_id), nullptr);
    EXPECT_EQ(model.op(dead2_id), nullptr);
    EXPECT_EQ(model.tensor(mid), nullptr);
    EXPECT_EQ(model.tensor(dead_out), nullptr);
    ASSERT_EQ(model.outputs().size(), 1u);
    EXPECT_EQ(model.outputs()[0], live_out);
  }

  // 2. Multi-hop fixed-point guard: `multi -> out_a -> hop1 -> hop2` keeps both
  // `hop1` and `hop2` alive so neither `out_a` nor `hop1_out` leaks into
  // `model.outputs()`.
  {
    IrModel model;
    IrTensorId in = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
    model.add_input(in);

    IrOp* multi = model.add_op();
    multi->name = "split";
    model.AddConsumer(in, multi->id);
    IrTensorId out_a =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 2))->id;
    IrTensorId out_b =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 2))->id;
    model.SetProducer(out_a, multi->id);
    model.SetProducer(out_b, multi->id);
    model.add_output(out_b);

    IrOp* hop1 = model.add_op();
    hop1->name = GetCommonOpNames().copy;
    model.AddConsumer(out_a, hop1->id);
    IrTensorId hop1_out =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 2))->id;
    model.SetProducer(hop1_out, hop1->id);

    IrOp* hop2 = model.add_op();
    hop2->name = GetCommonOpNames().copy;
    model.AddConsumer(hop1_out, hop2->id);
    IrTensorId dead_out =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 2))->id;
    model.SetProducer(dead_out, hop2->id);

    const ::ml_drift::ir::IrOpId hop1_id = hop1->id;
    const ::ml_drift::ir::IrOpId hop2_id = hop2->id;
    ASSERT_TRUE(ir::PruneDeadOps(&model, {dead_out}, {out_b}).ok());
    EXPECT_NE(model.op(hop1_id), nullptr);
    EXPECT_NE(model.op(hop2_id), nullptr);
    ASSERT_EQ(model.outputs().size(), 1u);
    EXPECT_EQ(model.outputs()[0], out_b);
  }
}

TEST(GraphTransformUtilsTest,
     IrPruneDeadOpsDoesNotLeakMultiOutputProducerOutput) {
  IrModel model;
  IrTensorId in = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  model.add_input(in);

  IrOp* multi = model.add_op();
  multi->name = "split";
  model.AddConsumer(in, multi->id);
  IrTensorId out_a = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 2))->id;
  IrTensorId out_b = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 2))->id;
  model.SetProducer(out_a, multi->id);
  model.SetProducer(out_b, multi->id);

  // Dead consumer hanging off `out_a`; `out_b` is a live graph output.
  IrOp* dead_copy = model.add_op();
  dead_copy->name = GetCommonOpNames().copy;
  model.AddConsumer(out_a, dead_copy->id);
  IrTensorId dead_out =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 2))->id;
  model.SetProducer(dead_out, dead_copy->id);
  model.add_output(out_b);

  const ::ml_drift::ir::IrOpId multi_id = multi->id;
  absl::flat_hash_set<IrTensorId> orig_outputs = {out_b};
  ASSERT_TRUE(ir::PruneDeadOps(&model, {dead_out}, orig_outputs).ok());
  // `dead_copy` must be kept rather than calling RemoveOp and leaking `out_a`
  // into `model.outputs()`.
  EXPECT_EQ(model.outputs().size(), 1u);
  EXPECT_EQ(model.outputs()[0], out_b);
  EXPECT_NE(model.op(multi_id), nullptr);
}

TEST(GraphTransformUtilsTest, IrPruneDeadOpsPreservesSharedConstants) {
  IrModel model;
  IrTensor* shared_const =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4));
  shared_const->buffer_source.is_shared = true;
  const IrTensorId shared_id = shared_const->id;

  IrOp* dead_op = model.add_op();
  dead_op->name = GetCommonOpNames().copy;
  model.AddConsumer(shared_id, dead_op->id);
  IrTensorId dead_out =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  model.SetProducer(dead_out, dead_op->id);

  absl::flat_hash_set<IrTensorId> orig_outputs;
  ASSERT_TRUE(ir::PruneDeadOps(&model, {dead_out}, orig_outputs).ok());
  // Shared constant must not be tombstoned (calling FindConsumers must stay
  // safe for InitializeExternalSharedConstantTensors).
  ASSERT_NE(model.tensor(shared_id), nullptr);
  EXPECT_FALSE(model.FindConsumers(shared_id).empty());
}

TEST(GraphTransformUtilsTest, IrPruneDeadOpsPreservesPassThroughGraphOutputs) {
  IrModel model;
  IrTensorId passthrough =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  model.add_input(passthrough);
  model.add_output(passthrough);

  IrOp* dead_op = model.add_op();
  dead_op->name = GetCommonOpNames().copy;
  model.AddConsumer(passthrough, dead_op->id);
  IrTensorId dead_out =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  model.SetProducer(dead_out, dead_op->id);

  absl::flat_hash_set<IrTensorId> orig_outputs = {passthrough};
  ASSERT_TRUE(ir::PruneDeadOps(&model, {dead_out}, orig_outputs).ok());
  EXPECT_NE(model.tensor(passthrough), nullptr);
  EXPECT_TRUE(model.IsGraphOutput(passthrough));
}

TEST(GraphTransformUtilsTest, IrPeelCopyAndDeleteOrphanedTensorHandleBounds) {
  IrModel model;
  // Invalid out-of-range tensor ID must not crash `ir::PeelCopy`.
  EXPECT_EQ(ir::PeelCopy(&model, 999), 999u);

  // Tombstoned copy input must not overwrite the returned valid tensor ID.
  IrTensorId dead_in =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  IrOp* copy_from_dead = model.add_op();
  copy_from_dead->name = GetCommonOpNames().copy;
  copy_from_dead->inputs.push_back(dead_in);
  IrTensorId valid_out =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  model.SetProducer(valid_out, copy_from_dead->id);
  ASSERT_TRUE(ir::DeleteOrphanedTensor(&model, dead_in, {}).ok());
  ASSERT_EQ(model.tensor(dead_in), nullptr);
  EXPECT_EQ(ir::PeelCopy(&model, valid_out), valid_out);

  // Copy cycle in `IrModel` must terminate cleanly.
  IrTensorId cyc_a = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  IrTensorId cyc_b = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  IrOp* c1 = model.add_op();
  c1->name = GetCommonOpNames().copy;
  model.AddConsumer(cyc_a, c1->id);
  model.SetProducer(cyc_b, c1->id);
  IrOp* c2 = model.add_op();
  c2->name = GetCommonOpNames().copy;
  model.AddConsumer(cyc_b, c2->id);
  model.SetProducer(cyc_a, c2->id);
  const IrTensorId peeled_ir = ir::PeelCopy(&model, cyc_b);
  EXPECT_TRUE(peeled_ir == cyc_a || peeled_ir == cyc_b);

  // Copy cycle in `GraphFloat32` must terminate cleanly.
  GraphFloat32 graph;
  Value* g_a = AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
  Value* g_b = AddGraphValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
  Node* gc1 = graph.NewNode();
  gc1->operation.type = GetCommonOpNames().copy;
  graph.AddConsumer(gc1->id, g_a->id);
  graph.SetProducer(gc1->id, g_b->id);
  Node* gc2 = graph.NewNode();
  gc2->operation.type = GetCommonOpNames().copy;
  graph.AddConsumer(gc2->id, g_b->id);
  graph.SetProducer(gc2->id, g_a->id);
  Value* peeled_gf32 = PeelCopy(&graph, g_b);
  EXPECT_TRUE(peeled_gf32 == g_a || peeled_gf32 == g_b);

  IrTensorId orphan =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4))->id;
  absl::flat_hash_set<IrTensorId> orig_outputs;
  ASSERT_TRUE(ir::DeleteOrphanedTensor(&model, orphan, orig_outputs).ok());
  EXPECT_EQ(model.tensor(orphan), nullptr);
}

}  // namespace
}  // namespace litert::ml_drift
