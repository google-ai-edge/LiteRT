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

#include "ml_drift_delegate/delegate/composite/fuse_generic_kronecker_rotations.h"

#include <any>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/deduplicate_kronecker_rotations.h"
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::FullyConnectedInt8Attributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::OHWI;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::TransposeAttributes;
using ::ml_drift::Value;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensorId;

struct Int8TensorFixture {
  std::vector<int8_t> data;
  TfLiteIntArray* dims = nullptr;
  TfLiteFloatArray* scales = nullptr;
  TfLiteIntArray* zero_points = nullptr;
  TfLiteAffineQuantization quant{};
  TfLiteTensor tensor{};

  Int8TensorFixture(int dim, int8_t val, float scale) : data(dim * dim, val) {
    dims = TfLiteIntArrayCreate(2);
    dims->data[0] = dim;
    dims->data[1] = dim;
    scales = TfLiteFloatArrayCreate(1);
    scales->data[0] = scale;
    zero_points = TfLiteIntArrayCreate(1);
    zero_points->data[0] = 0;
    quant.scale = scales;
    quant.zero_point = zero_points;
    quant.quantized_dimension = 0;
    tensor.type = kTfLiteInt8;
    tensor.allocation_type = kTfLiteMmapRo;
    tensor.dims = dims;
    tensor.bytes = data.size();
    tensor.data.int8 = data.data();
    tensor.quantization.type = kTfLiteAffineQuantization;
    tensor.quantization.params = &quant;
  }

  ~Int8TensorFixture() {
    TfLiteIntArrayFree(dims);
    TfLiteFloatArrayFree(scales);
    TfLiteIntArrayFree(zero_points);
  }
};

TEST(FuseGenericKroneckerRotationsTest,
     FusesSharedInt8ChainAndDeduplicatesWithSiblingInGraphFloat32) {
  Int8TensorFixture rot_d_fx(/*dim=*/4, /*val=*/2, /*scale=*/0.125f);
  Int8TensorFixture rot_m_fx(/*dim=*/4, /*val=*/4, /*scale=*/0.125f);
  std::vector<TfLiteTensor> tflite_tensors = {rot_d_fx.tensor, rot_m_fx.tensor};
  TfLiteContext ctx{};
  ctx.tensors = tflite_tensors.data();
  ctx.tensors_size = tflite_tensors.size();

  GraphFloat32 graph;
  SharedConstTensorsMap shared_tensors;

  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat16;
  x->tensor.shape = BHWC(1, 1, 2, 16);

  // Sibling `odml.kronecker_rotation` (e.g., from `shared_expert`).
  Value* sib_rot = graph.NewValue();
  sib_rot->tensor.type = DataType::kFloat16;
  sib_rot->tensor.shape = BHWC(1, 1, 2, 16);
  {
    Node* n = graph.NewNode();
    n->operation.type = std::string(kKroneckerRotationType);
    KroneckerRotationAttributes attr;
    attr.inner_size = 4;
    attr.outer_size = 4;
    attr.inner_weights.assign(16, 0.25f);
    attr.outer_weights.assign(16, 0.5f);
    n->operation.attributes = std::move(attr);
    graph.AddConsumer(n->id, x->id);
    graph.SetProducer(n->id, sib_rot->id);
  }

  // Generic 6-op chain on the same input `x` with shared INT8 weights.
  auto make_val = [&](const BHWC& s, DataType dt = DataType::kFloat16) {
    Value* v = graph.NewValue();
    v->tensor.type = dt;
    v->tensor.shape = s;
    return v;
  };
  Value* x0 = make_val(BHWC(1, 2, 4, 4));
  {
    Node* r0 = graph.NewNode();
    r0->operation.type = ToString(OperationType::kReshape);
    r0->operation.attributes = ReshapeAttributes{.new_shape = x0->tensor.shape};
    graph.AddConsumer(r0->id, x->id);
    graph.SetProducer(r0->id, x0->id);
  }
  Value* w_d = make_val(BHWC(4, 1, 1, 4), DataType::kInt8);
  shared_tensors[w_d->id] =
      SharedTfliteTensor{.tflite_tensor_id = 0, .global_id = 100};
  Value* x1 = make_val(BHWC(1, 2, 4, 4));
  {
    Node* fc_d = graph.NewNode();
    fc_d->operation.type = ToString(OperationType::kFullyConnectedInt8);
    FullyConnectedInt8Attributes attr;
    attr.weights.shape = OHWI(4, 1, 1, 4);
    fc_d->operation.attributes = std::move(attr);
    graph.AddConsumer(fc_d->id, x0->id);
    graph.AddConsumer(fc_d->id, w_d->id);
    graph.SetProducer(fc_d->id, x1->id);
  }
  Value* x2 = make_val(BHWC(1, 2, 4, 4));
  {
    Node* t0 = graph.NewNode();
    t0->operation.type = ToString(OperationType::kTranspose);
    t0->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
    graph.AddConsumer(t0->id, x1->id);
    graph.SetProducer(t0->id, x2->id);
  }
  Value* w_m = make_val(BHWC(4, 1, 1, 4), DataType::kInt8);
  shared_tensors[w_m->id] =
      SharedTfliteTensor{.tflite_tensor_id = 1, .global_id = 101};
  Value* x3 = make_val(BHWC(1, 2, 4, 4));
  {
    Node* fc_m = graph.NewNode();
    fc_m->operation.type = ToString(OperationType::kFullyConnectedInt8);
    FullyConnectedInt8Attributes attr;
    attr.weights.shape = OHWI(4, 1, 1, 4);
    fc_m->operation.attributes = std::move(attr);
    graph.AddConsumer(fc_m->id, x2->id);
    graph.AddConsumer(fc_m->id, w_m->id);
    graph.SetProducer(fc_m->id, x3->id);
  }
  Value* x4 = make_val(BHWC(1, 2, 4, 4));
  {
    Node* t1 = graph.NewNode();
    t1->operation.type = ToString(OperationType::kTranspose);
    t1->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
    graph.AddConsumer(t1->id, x3->id);
    graph.SetProducer(t1->id, x4->id);
  }
  Value* gen_rot = make_val(BHWC(1, 1, 2, 16));
  {
    Node* r1 = graph.NewNode();
    r1->operation.type = ToString(OperationType::kReshape);
    r1->operation.attributes =
        ReshapeAttributes{.new_shape = gen_rot->tensor.shape};
    graph.AddConsumer(r1->id, x4->id);
    graph.SetProducer(r1->id, gen_rot->id);
  }

  // Downstream consumers so neither rotation is a graph output.
  Value* y_sib = make_val(BHWC(1, 1, 2, 16));
  Node* c_sib = graph.NewNode();
  c_sib->operation.type = ToString(OperationType::kRelu);
  graph.AddConsumer(c_sib->id, sib_rot->id);
  graph.SetProducer(c_sib->id, y_sib->id);

  Value* y_moe = make_val(BHWC(1, 1, 2, 16));
  Node* c_moe = graph.NewNode();
  c_moe->operation.type = ToString(OperationType::kRelu);
  graph.AddConsumer(c_moe->id, gen_rot->id);
  graph.SetProducer(c_moe->id, y_moe->id);

  ASSERT_OK(FuseGenericKroneckerRotations(&graph, &ctx, &shared_tensors));
  EXPECT_TRUE(shared_tensors.empty());

  ASSERT_OK(DeduplicateKroneckerRotations(&graph));

  int rot_count = 0;
  for (const Node* n : graph.nodes()) {
    if (n->operation.type == kKroneckerRotationType) {
      ++rot_count;
    }
  }
  EXPECT_EQ(rot_count, 1);
  EXPECT_EQ(graph.FindInputs(c_sib->id)[0], sib_rot);
  EXPECT_EQ(graph.FindInputs(c_moe->id)[0], sib_rot);
}

TEST(FuseGenericKroneckerRotationsTest, FusesInlineInt8ChainInIrModel) {
  IrModel model;
  const IrTensorId x =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 1, 16))->id;
  model.add_input(x);

  const IrTensorId x0 =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 4))->id;
  {
    IrOp* r0 = model.add_op();
    r0->name = ToString(OperationType::kReshape);
    r0->attr = ReshapeAttributes{.new_shape = BHWC(1, 1, 4, 4)};
    model.AddConsumer(x, r0->id);
    model.SetProducer(x0, r0->id);
  }
  auto make_int8_attr = [](int8_t val, float scale) {
    FullyConnectedInt8Attributes attr;
    attr.weights.shape = OHWI(4, 1, 1, 4);
    attr.weights.data.assign(16, val);
    attr.scale.shape = OHWI(1, 1, 1, 1);
    attr.scale.data = {scale};
    return attr;
  };
  const IrTensorId x1 =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 4))->id;
  {
    IrOp* fc_d = model.add_op();
    fc_d->name = ToString(OperationType::kFullyConnectedInt8);
    fc_d->attr = make_int8_attr(2, 0.25f);
    model.AddConsumer(x0, fc_d->id);
    model.SetProducer(x1, fc_d->id);
  }
  const IrTensorId x2 =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 4))->id;
  {
    IrOp* t0 = model.add_op();
    t0->name = ToString(OperationType::kTranspose);
    t0->attr = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
    model.AddConsumer(x1, t0->id);
    model.SetProducer(x2, t0->id);
  }
  const IrTensorId x3 =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 4))->id;
  {
    IrOp* fc_m = model.add_op();
    fc_m->name = ToString(OperationType::kFullyConnectedInt8);
    fc_m->attr = make_int8_attr(3, 0.25f);
    model.AddConsumer(x2, fc_m->id);
    model.SetProducer(x3, fc_m->id);
  }
  const IrTensorId x4 =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 4, 4))->id;
  {
    IrOp* t1 = model.add_op();
    t1->name = ToString(OperationType::kTranspose);
    t1->attr = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
    model.AddConsumer(x3, t1->id);
    model.SetProducer(x4, t1->id);
  }
  const IrTensorId dst =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 1, 16))->id;
  {
    IrOp* r1 = model.add_op();
    r1->name = ToString(OperationType::kReshape);
    r1->attr = ReshapeAttributes{.new_shape = BHWC(1, 1, 1, 16)};
    model.AddConsumer(x4, r1->id);
    model.SetProducer(dst, r1->id);
  }
  model.add_output(dst);

  ASSERT_OK(ir::FuseGenericKroneckerRotations(&model));

  int live_ops = 0;
  const IrOp* rot_op = nullptr;
  for (const auto& op : model.ops()) {
    if (op != nullptr) {
      ++live_ops;
      rot_op = op.get();
    }
  }
  ASSERT_EQ(live_ops, 1);
  ASSERT_NE(rot_op, nullptr);
  EXPECT_EQ(rot_op->name, kKroneckerRotationType);
  EXPECT_THAT(rot_op->inputs, ::testing::ElementsAre(x));
  EXPECT_THAT(rot_op->outputs, ::testing::ElementsAre(dst));
}

TEST(FuseGenericKroneckerRotationsTest,
     FusesFlattened2DInt8SpannedChainInGraphFloat32) {
  // Matches the 2D-flattened `_stage` export pattern:
  //   Reshape([T*m, d]) -> FC_int8(spanned_data) -> Reshape([1, T, m, d]) ->
  //   Transpose(0,1,3,2) -> Reshape([T*d, m]) -> FC_int8(spanned_data) ->
  //   Reshape([1, T, d, m]) -> Transpose(0,1,3,2) -> Reshape([1, 1, T, C])
  constexpr int kTokens = 8;
  constexpr int kD = 8;
  constexpr int kM = 4;
  constexpr int kC = kD * kM;
  std::vector<int8_t> wd_raw(kD * kD, 2);
  std::vector<float> sd_raw(kD, 0.25f);
  std::vector<int32_t> zpd_raw(kD, 0);
  std::vector<int8_t> wm_raw(kM * kM, 4);
  std::vector<float> sm_raw(kM, 0.125f);
  std::vector<int32_t> zpm_raw(kM, 0);

  GraphFloat32 graph;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat16;
  x->tensor.shape = BHWC(1, 1, kTokens, kC);
  Value* x0 = graph.NewValue();
  x0->tensor.type = DataType::kFloat16;
  x0->tensor.shape = BHWC(kTokens * kM, 1, 1, kD);
  Value* x1 = graph.NewValue();
  x1->tensor.type = DataType::kFloat16;
  x1->tensor.shape = BHWC(kTokens * kM, 1, 1, kD);
  Value* x1_4d = graph.NewValue();
  x1_4d->tensor.type = DataType::kFloat16;
  x1_4d->tensor.shape = BHWC(1, kTokens, kM, kD);
  Value* x2 = graph.NewValue();
  x2->tensor.type = DataType::kFloat16;
  x2->tensor.shape = BHWC(1, kTokens, kD, kM);
  Value* x2_2d = graph.NewValue();
  x2_2d->tensor.type = DataType::kFloat16;
  x2_2d->tensor.shape = BHWC(kTokens * kD, 1, 1, kM);
  Value* x3 = graph.NewValue();
  x3->tensor.type = DataType::kFloat16;
  x3->tensor.shape = BHWC(kTokens * kD, 1, 1, kM);
  Value* x3_4d = graph.NewValue();
  x3_4d->tensor.type = DataType::kFloat16;
  x3_4d->tensor.shape = BHWC(1, kTokens, kD, kM);
  Value* x4 = graph.NewValue();
  x4->tensor.type = DataType::kFloat16;
  x4->tensor.shape = BHWC(1, kTokens, kM, kD);
  Value* dst = graph.NewValue();
  dst->tensor.type = DataType::kFloat16;
  dst->tensor.shape = BHWC(1, 1, kTokens, kC);

  auto add_reshape = [&](Value* in, Value* out) {
    Node* n = graph.NewNode();
    n->operation.type = ToString(OperationType::kReshape);
    n->operation.attributes = ReshapeAttributes{.new_shape = out->tensor.shape};
    graph.AddConsumer(n->id, in->id);
    graph.SetProducer(n->id, out->id);
  };
  auto add_transpose = [&](Value* in, Value* out) {
    Node* n = graph.NewNode();
    n->operation.type = ToString(OperationType::kTranspose);
    n->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
    graph.AddConsumer(n->id, in->id);
    graph.SetProducer(n->id, out->id);
  };
  auto add_fc_spanned = [&](Value* in, Value* out, int dim,
                            std::vector<int8_t>& w, std::vector<float>& s,
                            std::vector<int32_t>& zp) {
    Node* n = graph.NewNode();
    n->operation.type = ToString(OperationType::kFullyConnectedInt8);
    FullyConnectedInt8Attributes attr;
    attr.weights.shape = OHWI(dim, 1, 1, dim);
    attr.weights.spanned_data = absl::MakeSpan(w);
    attr.scale.shape = OHWI(dim, 1, 1, 1);
    attr.scale.spanned_data = absl::MakeSpan(s);
    attr.zero_point.shape = OHWI(dim, 1, 1, 1);
    attr.zero_point.spanned_data = absl::MakeSpan(zp);
    n->operation.attributes = std::move(attr);
    graph.AddConsumer(n->id, in->id);
    graph.SetProducer(n->id, out->id);
  };

  add_reshape(x, x0);
  add_fc_spanned(x0, x1, kD, wd_raw, sd_raw, zpd_raw);
  add_reshape(x1, x1_4d);
  add_transpose(x1_4d, x2);
  add_reshape(x2, x2_2d);
  add_fc_spanned(x2_2d, x3, kM, wm_raw, sm_raw, zpm_raw);
  add_reshape(x3, x3_4d);
  add_transpose(x3_4d, x4);
  add_reshape(x4, dst);

  // Add a sibling fused rotation with matching dequantized weights to verify
  // that CL 4 + CL 3 CSE merge them to a single op.
  Value* sibling_out = graph.NewValue();
  sibling_out->tensor.type = DataType::kFloat16;
  sibling_out->tensor.shape = BHWC(1, 1, kTokens, kC);
  Node* sib = graph.NewNode();
  sib->operation.type = std::string(kKroneckerRotationType);
  sib->operation.attributes = KroneckerRotationAttributes{
      .inner_size = kD,
      .outer_size = kM,
      .inner_weights = std::vector<float>(kD * kD, 0.5f),
      .outer_weights = std::vector<float>(kM * kM, 0.5f),
  };
  graph.AddConsumer(sib->id, x->id);
  graph.SetProducer(sib->id, sibling_out->id);

  // Use each rotation output in a separate consumer (matching `shared_expert`
  // and `moe`) so neither is a direct graph output and CSE merges them.
  Value* out_a = graph.NewValue();
  out_a->tensor.type = DataType::kFloat16;
  out_a->tensor.shape = BHWC(1, 1, kTokens, kC);
  Node* cons_a = graph.NewNode();
  cons_a->operation.type = ToString(OperationType::kRelu);
  graph.AddConsumer(cons_a->id, dst->id);
  graph.SetProducer(cons_a->id, out_a->id);

  Value* out_b = graph.NewValue();
  out_b->tensor.type = DataType::kFloat16;
  out_b->tensor.shape = BHWC(1, 1, kTokens, kC);
  Node* cons_b = graph.NewNode();
  cons_b->operation.type = ToString(OperationType::kRelu);
  graph.AddConsumer(cons_b->id, sibling_out->id);
  graph.SetProducer(cons_b->id, out_b->id);

  ASSERT_OK(FuseGenericKroneckerRotations(&graph));
  ASSERT_OK(DeduplicateKroneckerRotations(&graph));

  int rot_count = 0;
  for (const Node* n : graph.nodes()) {
    if (n->operation.type == kKroneckerRotationType) ++rot_count;
  }
  EXPECT_EQ(rot_count, 1);
  EXPECT_EQ(graph.nodes().size(), 3u);  // 1 shared rotation + 2 consumers.
}

TEST(FuseGenericKroneckerRotationsTest, FusesFlattened2DInt8ChainInIrModel) {
  constexpr int kD = 8;
  constexpr int kM = 4;
  constexpr int kC = kD * kM;
  std::vector<int8_t> wd_raw(kD * kD, 2);
  std::vector<float> sd_raw(kD, 0.25f);
  std::vector<int8_t> wm_raw(kM * kM, 4);
  std::vector<float> sm_raw(kM, 0.125f);

  IrModel model;
  const IrTensorId x =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 1, kC))->id;
  model.add_input(x);
  const IrTensorId x0 =
      model.add_tensor(DataType::kFloat16, BHWC(kM, 1, 1, kD))->id;
  const IrTensorId x1 =
      model.add_tensor(DataType::kFloat16, BHWC(kM, 1, 1, kD))->id;
  const IrTensorId x1_4d =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, kM, kD))->id;
  const IrTensorId x2 =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, kD, kM))->id;
  const IrTensorId x2_2d =
      model.add_tensor(DataType::kFloat16, BHWC(kD, 1, 1, kM))->id;
  const IrTensorId x3 =
      model.add_tensor(DataType::kFloat16, BHWC(kD, 1, 1, kM))->id;
  const IrTensorId x3_4d =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, kD, kM))->id;
  const IrTensorId x4 =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, kM, kD))->id;
  const IrTensorId dst =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 1, kC))->id;

  auto add_reshape = [&](IrTensorId in, IrTensorId out) {
    IrOp* op = model.add_op();
    op->name = ToString(OperationType::kReshape);
    op->attr =
        ReshapeAttributes{.new_shape = model.tensor(out)->desc.GetBHWCShape()};
    model.AddConsumer(in, op->id);
    model.SetProducer(out, op->id);
  };
  auto add_transpose = [&](IrTensorId in, IrTensorId out) {
    IrOp* op = model.add_op();
    op->name = ToString(OperationType::kTranspose);
    op->attr = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
    model.AddConsumer(in, op->id);
    model.SetProducer(out, op->id);
  };
  auto add_fc = [&](IrTensorId in, IrTensorId out, int dim,
                    std::vector<int8_t>& w, std::vector<float>& s) {
    IrOp* op = model.add_op();
    op->name = ToString(OperationType::kFullyConnectedInt8);
    FullyConnectedInt8Attributes attr;
    attr.weights.shape = OHWI(dim, 1, 1, dim);
    attr.weights.spanned_data = absl::MakeSpan(w);
    attr.scale.shape = OHWI(dim, 1, 1, 1);
    attr.scale.spanned_data = absl::MakeSpan(s);
    op->attr = std::move(attr);
    model.AddConsumer(in, op->id);
    model.SetProducer(out, op->id);
  };

  add_reshape(x, x0);
  add_fc(x0, x1, kD, wd_raw, sd_raw);
  add_reshape(x1, x1_4d);
  add_transpose(x1_4d, x2);
  add_reshape(x2, x2_2d);
  add_fc(x2_2d, x3, kM, wm_raw, sm_raw);
  add_reshape(x3, x3_4d);
  add_transpose(x3_4d, x4);
  add_reshape(x4, dst);
  model.add_output(dst);

  ASSERT_OK(ir::FuseGenericKroneckerRotations(&model));

  int live_ops = 0;
  const IrOp* rot_op = nullptr;
  for (const auto& op : model.ops()) {
    if (op != nullptr) {
      ++live_ops;
      rot_op = op.get();
    }
  }
  ASSERT_EQ(live_ops, 1);
  ASSERT_NE(rot_op, nullptr);
  EXPECT_EQ(rot_op->name, kKroneckerRotationType);
  EXPECT_THAT(rot_op->inputs, ::testing::ElementsAre(x));
  EXPECT_THAT(rot_op->outputs, ::testing::ElementsAre(dst));
}

TEST(FuseGenericKroneckerRotationsTest,
     FusesExternalizedSharedInt8WeightsViaCallback) {
  Int8TensorFixture rot_d_fx(/*dim=*/4, /*val=*/2, /*scale=*/0.125f);
  Int8TensorFixture rot_m_fx(/*dim=*/4, /*val=*/4, /*scale=*/0.125f);
  // Simulate externalized TFLite tensors (`raw_const == nullptr`, non-mmap).
  rot_d_fx.tensor.allocation_type = kTfLiteDynamic;
  rot_d_fx.tensor.data.raw_const = nullptr;
  rot_m_fx.tensor.allocation_type = kTfLiteDynamic;
  rot_m_fx.tensor.data.raw_const = nullptr;

  std::vector<TfLiteTensor> tflite_tensors = {rot_d_fx.tensor, rot_m_fx.tensor};
  TfLiteContext ctx{};
  ctx.tensors = tflite_tensors.data();
  ctx.tensors_size = tflite_tensors.size();

  auto ext_reader = [&](int tid) -> absl::Span<const uint8_t> {
    if (tid == 0) {
      return absl::MakeConstSpan(
          reinterpret_cast<const uint8_t*>(rot_d_fx.data.data()),
          rot_d_fx.data.size());
    }
    if (tid == 1) {
      return absl::MakeConstSpan(
          reinterpret_cast<const uint8_t*>(rot_m_fx.data.data()),
          rot_m_fx.data.size());
    }
    return {};
  };

  GraphFloat32 graph;
  SharedConstTensorsMap shared_tensors;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat16;
  x->tensor.shape = BHWC(1, 1, 1, 16);
  Value* x0 = graph.NewValue();
  x0->tensor.type = DataType::kFloat16;
  x0->tensor.shape = BHWC(1, 1, 4, 4);
  Value* x1 = graph.NewValue();
  x1->tensor.type = DataType::kFloat16;
  x1->tensor.shape = BHWC(1, 1, 4, 4);
  Value* x2 = graph.NewValue();
  x2->tensor.type = DataType::kFloat16;
  x2->tensor.shape = BHWC(1, 1, 4, 4);
  Value* x3 = graph.NewValue();
  x3->tensor.type = DataType::kFloat16;
  x3->tensor.shape = BHWC(1, 1, 4, 4);
  Value* x4 = graph.NewValue();
  x4->tensor.type = DataType::kFloat16;
  x4->tensor.shape = BHWC(1, 1, 4, 4);
  Value* dst = graph.NewValue();
  dst->tensor.type = DataType::kFloat16;
  dst->tensor.shape = BHWC(1, 1, 1, 16);
  Value* wd = graph.NewValue();
  wd->tensor.type = DataType::kInt8;
  wd->tensor.shape = BHWC(4, 1, 1, 4);
  Value* wm = graph.NewValue();
  wm->tensor.type = DataType::kInt8;
  wm->tensor.shape = BHWC(4, 1, 1, 4);
  shared_tensors.emplace(
      wd->id, SharedTfliteTensor{.tflite_tensor_id = 0, .global_id = 10});
  shared_tensors.emplace(
      wm->id, SharedTfliteTensor{.tflite_tensor_id = 1, .global_id = 11});

  Node* r0 = graph.NewNode();
  r0->operation.type = ToString(OperationType::kReshape);
  r0->operation.attributes = ReshapeAttributes{.new_shape = BHWC(1, 1, 4, 4)};
  graph.AddConsumer(r0->id, x->id);
  graph.SetProducer(r0->id, x0->id);

  Node* fc_d = graph.NewNode();
  fc_d->operation.type = ToString(OperationType::kFullyConnectedInt8);
  FullyConnectedInt8Attributes attr_d;
  attr_d.weights.shape = OHWI(4, 1, 1, 4);
  fc_d->operation.attributes = std::move(attr_d);
  graph.AddConsumer(fc_d->id, x0->id);
  graph.AddConsumer(fc_d->id, wd->id);
  graph.SetProducer(fc_d->id, x1->id);

  Node* t0 = graph.NewNode();
  t0->operation.type = ToString(OperationType::kTranspose);
  t0->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
  graph.AddConsumer(t0->id, x1->id);
  graph.SetProducer(t0->id, x2->id);

  Node* fc_m = graph.NewNode();
  fc_m->operation.type = ToString(OperationType::kFullyConnectedInt8);
  FullyConnectedInt8Attributes attr_m;
  attr_m.weights.shape = OHWI(4, 1, 1, 4);
  fc_m->operation.attributes = std::move(attr_m);
  graph.AddConsumer(fc_m->id, x2->id);
  graph.AddConsumer(fc_m->id, wm->id);
  graph.SetProducer(fc_m->id, x3->id);

  Node* t1 = graph.NewNode();
  t1->operation.type = ToString(OperationType::kTranspose);
  t1->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
  graph.AddConsumer(t1->id, x3->id);
  graph.SetProducer(t1->id, x4->id);

  Node* r1 = graph.NewNode();
  r1->operation.type = ToString(OperationType::kReshape);
  r1->operation.attributes = ReshapeAttributes{.new_shape = BHWC(1, 1, 1, 16)};
  graph.AddConsumer(r1->id, x4->id);
  graph.SetProducer(r1->id, dst->id);

  ASSERT_OK(
      FuseGenericKroneckerRotations(&graph, &ctx, &shared_tensors, ext_reader));
  ASSERT_EQ(graph.nodes().size(), 1u);
  EXPECT_EQ(graph.nodes()[0]->operation.type, kKroneckerRotationType);
  EXPECT_TRUE(shared_tensors.empty());
  EXPECT_EQ(tflite_tensors[0].allocation_type, kTfLiteNonCpu);
  EXPECT_EQ(tflite_tensors[1].allocation_type, kTfLiteNonCpu);
  const auto& fused = std::any_cast<const KroneckerRotationAttributes&>(
      graph.nodes()[0]->operation.attributes);
  EXPECT_THAT(fused.inner_weights, ::testing::Each(::testing::FloatEq(0.25f)));
  EXPECT_THAT(fused.outer_weights, ::testing::Each(::testing::FloatEq(0.5f)));
}

TEST(FuseGenericKroneckerRotationsTest, SkipsUnsupportedDataTypeGraphFloat32) {
  GraphFloat32 graph;
  auto new_int32 = [&](const BHWC& shape) {
    Value* v = graph.NewValue();
    v->tensor.type = DataType::kInt32;
    v->tensor.shape = shape;
    return v;
  };
  Value* x = new_int32(BHWC(1, 1, 1, 16));
  Value* x0 = new_int32(BHWC(1, 1, 4, 4));
  Value* x1 = new_int32(BHWC(1, 1, 4, 4));
  Value* x2 = new_int32(BHWC(1, 1, 4, 4));
  Value* x3 = new_int32(BHWC(1, 1, 4, 4));
  Value* x4 = new_int32(BHWC(1, 1, 4, 4));
  Value* dst = new_int32(BHWC(1, 1, 1, 16));

  std::vector<int8_t> wd_raw(16, 2);
  std::vector<float> sd_raw(4, 0.125f);
  std::vector<int8_t> wm_raw(16, 4);
  std::vector<float> sm_raw(4, 0.125f);

  Node* r0 = graph.NewNode();
  r0->operation.type = ToString(OperationType::kReshape);
  r0->operation.attributes = ReshapeAttributes{.new_shape = BHWC(1, 1, 4, 4)};
  graph.AddConsumer(r0->id, x->id);
  graph.SetProducer(r0->id, x0->id);

  Node* fc_d = graph.NewNode();
  fc_d->operation.type = ToString(OperationType::kFullyConnectedInt8);
  FullyConnectedInt8Attributes attr_d;
  attr_d.weights.shape = OHWI(4, 1, 1, 4);
  attr_d.weights.spanned_data = absl::MakeSpan(wd_raw);
  attr_d.scale.shape = OHWI(4, 1, 1, 1);
  attr_d.scale.spanned_data = absl::MakeSpan(sd_raw);
  fc_d->operation.attributes = std::move(attr_d);
  graph.AddConsumer(fc_d->id, x0->id);
  graph.SetProducer(fc_d->id, x1->id);

  Node* t0 = graph.NewNode();
  t0->operation.type = ToString(OperationType::kTranspose);
  t0->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
  graph.AddConsumer(t0->id, x1->id);
  graph.SetProducer(t0->id, x2->id);

  Node* fc_m = graph.NewNode();
  fc_m->operation.type = ToString(OperationType::kFullyConnectedInt8);
  FullyConnectedInt8Attributes attr_m;
  attr_m.weights.shape = OHWI(4, 1, 1, 4);
  attr_m.weights.spanned_data = absl::MakeSpan(wm_raw);
  attr_m.scale.shape = OHWI(4, 1, 1, 1);
  attr_m.scale.spanned_data = absl::MakeSpan(sm_raw);
  fc_m->operation.attributes = std::move(attr_m);
  graph.AddConsumer(fc_m->id, x2->id);
  graph.SetProducer(fc_m->id, x3->id);

  Node* t1 = graph.NewNode();
  t1->operation.type = ToString(OperationType::kTranspose);
  t1->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
  graph.AddConsumer(t1->id, x3->id);
  graph.SetProducer(t1->id, x4->id);

  Node* r1 = graph.NewNode();
  r1->operation.type = ToString(OperationType::kReshape);
  r1->operation.attributes = ReshapeAttributes{.new_shape = BHWC(1, 1, 1, 16)};
  graph.AddConsumer(r1->id, x4->id);
  graph.SetProducer(r1->id, dst->id);

  ASSERT_OK(FuseGenericKroneckerRotations(&graph));
  EXPECT_EQ(graph.nodes().size(), 6u);
  for (const Node* n : graph.nodes()) {
    EXPECT_NE(n->operation.type, kKroneckerRotationType);
  }
}

TEST(FuseGenericKroneckerRotationsTest, SkipsUnsupportedDataTypeIrModel) {
  IrModel model;
  const IrTensorId x =
      model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 16))->id;
  model.add_input(x);
  const IrTensorId x0 =
      model.add_tensor(DataType::kInt32, BHWC(1, 1, 4, 4))->id;
  const IrTensorId x1 =
      model.add_tensor(DataType::kInt32, BHWC(1, 1, 4, 4))->id;
  const IrTensorId x2 =
      model.add_tensor(DataType::kInt32, BHWC(1, 1, 4, 4))->id;
  const IrTensorId x3 =
      model.add_tensor(DataType::kInt32, BHWC(1, 1, 4, 4))->id;
  const IrTensorId x4 =
      model.add_tensor(DataType::kInt32, BHWC(1, 1, 4, 4))->id;
  const IrTensorId dst =
      model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 16))->id;

  std::vector<int8_t> wd_raw(16, 2);
  std::vector<float> sd_raw(4, 0.125f);
  std::vector<int8_t> wm_raw(16, 4);
  std::vector<float> sm_raw(4, 0.125f);

  auto add_reshape = [&](IrTensorId in, IrTensorId out, const BHWC& shape) {
    IrOp* op = model.add_op();
    op->name = ToString(OperationType::kReshape);
    op->attr = ReshapeAttributes{.new_shape = shape};
    model.AddConsumer(in, op->id);
    model.SetProducer(out, op->id);
  };
  auto add_transpose = [&](IrTensorId in, IrTensorId out) {
    IrOp* op = model.add_op();
    op->name = ToString(OperationType::kTranspose);
    op->attr = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
    model.AddConsumer(in, op->id);
    model.SetProducer(out, op->id);
  };
  auto add_fc = [&](IrTensorId in, IrTensorId out, std::vector<int8_t>& w,
                    std::vector<float>& s) {
    IrOp* op = model.add_op();
    op->name = ToString(OperationType::kFullyConnectedInt8);
    FullyConnectedInt8Attributes attr;
    attr.weights.shape = OHWI(4, 1, 1, 4);
    attr.weights.spanned_data = absl::MakeSpan(w);
    attr.scale.shape = OHWI(4, 1, 1, 1);
    attr.scale.spanned_data = absl::MakeSpan(s);
    op->attr = std::move(attr);
    model.AddConsumer(in, op->id);
    model.SetProducer(out, op->id);
  };

  add_reshape(x, x0, BHWC(1, 1, 4, 4));
  add_fc(x0, x1, wd_raw, sd_raw);
  add_transpose(x1, x2);
  add_fc(x2, x3, wm_raw, sm_raw);
  add_transpose(x3, x4);
  add_reshape(x4, dst, BHWC(1, 1, 1, 16));
  model.add_output(dst);

  ASSERT_OK(ir::FuseGenericKroneckerRotations(&model));
  int live_ops = 0;
  for (const auto& op : model.ops()) {
    if (op != nullptr) {
      ++live_ops;
      EXPECT_NE(op->name, kKroneckerRotationType);
    }
  }
  EXPECT_EQ(live_ops, 6);
}

}  // namespace
}  // namespace litert::ml_drift
