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

#include "ml_drift_delegate/delegate/composite/fuse_hc_ops.h"

#include <any>
#include <utility>
#include <variant>
#include <vector>

#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/hc_kernel.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReduceAttributes;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::SliceAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::Value;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensor;

// Builds one full Qwen4 HC block (norm -> FC_di -> swish_slice -> FC_up ->
// mix_mean -> sublayer -> inject_add -> next_norm) in GraphFloat32.
void BuildFullHcBlockGraph(GraphFloat32* graph, int seq_len, int hc_count,
                           int d, int lowrank,
                           bool elide_norm_trailing_reshape = false) {
  const int c = hc_count * d;
  auto make_val = [&](const BHWC& shape) {
    Value* v = graph->NewValue();
    v->tensor.type = DataType::kFloat32;
    v->tensor.shape = shape;
    return v;
  };
  auto add_hc_norm = [&](Value* h_in) {
    Value* h_rms = make_val(BHWC(seq_len, 1, hc_count, d));
    Node* rms = graph->NewNode();
    rms->operation.type = ToString(OperationType::kRmsNorm);
    RmsNormAttributes rms_attr;
    rms_attr.epsilon = 1e-6f;
    Tensor<Linear, DataType::kFloat32> ones;
    ones.shape = Linear(d);
    ones.data.assign(d, 2.0f);
    rms_attr.scale = ones;
    rms->operation.attributes = rms_attr;
    graph->AddConsumer(rms->id, h_in->id);
    graph->SetProducer(rms->id, h_rms->id);

    Value* h_flat = make_val(BHWC(seq_len, 1, 1, c));
    Node* r1 = graph->NewNode();
    r1->operation.type = ToString(OperationType::kReshape);
    r1->operation.attributes =
        ReshapeAttributes{.new_shape = h_flat->tensor.shape};
    graph->AddConsumer(r1->id, h_rms->id);
    graph->SetProducer(r1->id, h_flat->id);

    Value* h_scaled = make_val(BHWC(seq_len, 1, 1, c));
    Node* mul = graph->NewNode();
    mul->operation.type = ToString(OperationType::kMul);
    Tensor<Linear, DataType::kFloat32> w;
    w.shape = Linear(c);
    w.data.assign(c, 0.5f);
    mul->operation.attributes = ElementwiseAttributes{.param = w};
    graph->AddConsumer(mul->id, h_flat->id);
    graph->SetProducer(mul->id, h_scaled->id);

    if (elide_norm_trailing_reshape && seq_len == 1) {
      return h_scaled;
    }

    Value* normed = make_val(BHWC(1, 1, seq_len, c));
    Node* r2 = graph->NewNode();
    r2->operation.type = ToString(OperationType::kReshape);
    r2->operation.attributes =
        ReshapeAttributes{.new_shape = normed->tensor.shape};
    graph->AddConsumer(r2->id, h_scaled->id);
    graph->SetProducer(r2->id, normed->id);
    return normed;
  };

  Value* h0 = make_val(BHWC(seq_len, 1, hc_count, d));
  Value* normed0 = add_hc_norm(h0);

  // Mock FC_down_inject -> di[1, 1, S, lowrank + hc_count]
  Value* di = make_val(BHWC(1, 1, seq_len, lowrank + hc_count));
  Node* fc_di = graph->NewNode();
  fc_di->operation.type = ToString(OperationType::kFullyConnected);
  graph->AddConsumer(fc_di->id, normed0->id);
  graph->SetProducer(fc_di->id, di->id);

  // Slice down + SiLU
  Value* down = make_val(BHWC(1, 1, seq_len, lowrank));
  Node* sl_down = graph->NewNode();
  sl_down->operation.type = ToString(OperationType::kSlice);
  sl_down->operation.attributes = SliceAttributes{
      .starts = BHWC(0, 0, 0, 0),
      .ends = BHWC(1, 1, seq_len, lowrank),
      .strides = BHWC(1, 1, 1, 1),
  };
  graph->AddConsumer(sl_down->id, di->id);
  graph->SetProducer(sl_down->id, down->id);

  Value* sig_down = make_val(BHWC(1, 1, seq_len, lowrank));
  Node* sig_d = graph->NewNode();
  sig_d->operation.type = ToString(OperationType::kSigmoid);
  graph->AddConsumer(sig_d->id, down->id);
  graph->SetProducer(sig_d->id, sig_down->id);

  Value* swish = make_val(BHWC(1, 1, seq_len, lowrank));
  Node* mul_d = graph->NewNode();
  mul_d->operation.type = ToString(OperationType::kMul);
  graph->AddConsumer(mul_d->id, down->id);
  graph->AddConsumer(mul_d->id, sig_down->id);
  graph->SetProducer(mul_d->id, swish->id);

  // Mock FC_up -> up[1, 1, S, c]
  Value* up = make_val(BHWC(1, 1, seq_len, c));
  Node* fc_up = graph->NewNode();
  fc_up->operation.type = ToString(OperationType::kFullyConnected);
  graph->AddConsumer(fc_up->id, swish->id);
  graph->SetProducer(fc_up->id, up->id);

  // Mix mean: sigmoid(up) * normed0 -> reshape -> mean -> reshape
  Value* sig_up = make_val(BHWC(1, 1, seq_len, c));
  Node* sig_u = graph->NewNode();
  sig_u->operation.type = ToString(OperationType::kSigmoid);
  graph->AddConsumer(sig_u->id, up->id);
  graph->SetProducer(sig_u->id, sig_up->id);

  Value* gated = make_val(BHWC(1, 1, seq_len, c));
  Node* mul_u = graph->NewNode();
  mul_u->operation.type = ToString(OperationType::kMul);
  graph->AddConsumer(mul_u->id, sig_up->id);
  graph->AddConsumer(mul_u->id, normed0->id);
  graph->SetProducer(mul_u->id, gated->id);

  Value* gated4d = make_val(BHWC(1, seq_len, hc_count, d));
  Node* r_g = graph->NewNode();
  r_g->operation.type = ToString(OperationType::kReshape);
  r_g->operation.attributes =
      ReshapeAttributes{.new_shape = gated4d->tensor.shape};
  graph->AddConsumer(r_g->id, gated->id);
  graph->SetProducer(r_g->id, gated4d->id);

  Value* mean_out = make_val(BHWC(1, seq_len, 1, d));
  Node* mean = graph->NewNode();
  mean->operation.type = ToString(OperationType::kMean);
  mean->operation.attributes = ReduceAttributes{.dims = {Axis::kWidth}};
  graph->AddConsumer(mean->id, gated4d->id);
  graph->SetProducer(mean->id, mean_out->id);

  Value* mixed = make_val(BHWC(1, 1, seq_len, d));
  Node* r_m = graph->NewNode();
  r_m->operation.type = ToString(OperationType::kReshape);
  r_m->operation.attributes =
      ReshapeAttributes{.new_shape = mixed->tensor.shape};
  graph->AddConsumer(r_m->id, mean_out->id);
  graph->SetProducer(r_m->id, mixed->id);

  // Mock sublayer -> sub_out[1, 1, S, d]
  Value* sub_out = make_val(BHWC(1, 1, seq_len, d));
  Node* sub = graph->NewNode();
  sub->operation.type = ToString(OperationType::kRelu);
  graph->AddConsumer(sub->id, mixed->id);
  graph->SetProducer(sub->id, sub_out->id);

  // Inject branch: slice -> sigmoid -> mul(2.0) -> reshape -> mul(sub) ->
  // add(h0)
  Value* inj_log = make_val(BHWC(1, 1, seq_len, hc_count));
  Node* sl_inj = graph->NewNode();
  sl_inj->operation.type = ToString(OperationType::kSlice);
  sl_inj->operation.attributes = SliceAttributes{
      .starts = BHWC(0, 0, 0, lowrank),
      .ends = BHWC(1, 1, seq_len, lowrank + hc_count),
      .strides = BHWC(1, 1, 1, 1),
  };
  graph->AddConsumer(sl_inj->id, di->id);
  graph->SetProducer(sl_inj->id, inj_log->id);

  Value* inj_sig = make_val(BHWC(1, 1, seq_len, hc_count));
  Node* sig_i = graph->NewNode();
  sig_i->operation.type = ToString(OperationType::kSigmoid);
  graph->AddConsumer(sig_i->id, inj_log->id);
  graph->SetProducer(sig_i->id, inj_sig->id);

  Value* inj_w = make_val(BHWC(1, 1, seq_len, hc_count));
  Node* mul_i = graph->NewNode();
  mul_i->operation.type = ToString(OperationType::kMul);
  mul_i->operation.attributes = ElementwiseAttributes{
      .param = std::variant<float, int, unsigned int>(2.0f)};
  graph->AddConsumer(mul_i->id, inj_sig->id);
  graph->SetProducer(mul_i->id, inj_w->id);

  Value* inj3d = make_val(BHWC(seq_len, 1, hc_count, 1));
  Node* r_inj = graph->NewNode();
  r_inj->operation.type = ToString(OperationType::kReshape);
  r_inj->operation.attributes =
      ReshapeAttributes{.new_shape = inj3d->tensor.shape};
  graph->AddConsumer(r_inj->id, inj_w->id);
  graph->SetProducer(r_inj->id, inj3d->id);

  Value* sub_for_mul = sub_out;
  if (seq_len > 1) {
    sub_for_mul = make_val(BHWC(seq_len, 1, 1, d));
    Node* r_sub = graph->NewNode();
    r_sub->operation.type = ToString(OperationType::kReshape);
    r_sub->operation.attributes =
        ReshapeAttributes{.new_shape = sub_for_mul->tensor.shape};
    graph->AddConsumer(r_sub->id, sub_out->id);
    graph->SetProducer(r_sub->id, sub_for_mul->id);
  }

  Value* scaled = make_val(BHWC(seq_len, 1, hc_count, d));
  Node* mul_sub = graph->NewNode();
  mul_sub->operation.type = ToString(OperationType::kMul);
  graph->AddConsumer(mul_sub->id, sub_for_mul->id);
  graph->AddConsumer(mul_sub->id, inj3d->id);
  graph->SetProducer(mul_sub->id, scaled->id);

  Value* h1 = make_val(BHWC(seq_len, 1, hc_count, d));
  Node* add_h = graph->NewNode();
  add_h->operation.type = ToString(OperationType::kAdd);
  graph->AddConsumer(add_h->id, h0->id);
  graph->AddConsumer(add_h->id, scaled->id);
  graph->SetProducer(add_h->id, h1->id);

  // Next HC norm consuming h1 -> should fuse with inject_add into
  // `odml.hc_inject_add_norm`!
  Value* normed1 = add_hc_norm(h1);
  // Keep h1 alive as an output too (simulating next residual add).
  Node* keep_h1 = graph->NewNode();
  keep_h1->operation.type = ToString(OperationType::kRelu);
  Value* h1_out = make_val(BHWC(seq_len, 1, hc_count, d));
  graph->AddConsumer(keep_h1->id, h1->id);
  graph->SetProducer(keep_h1->id, h1_out->id);
  (void)normed1;
}

TEST(FuseHcOpsTest, FusesFullBlockDecodeAndPrefillGraphFloat32) {
  for (const auto& [seq_len, elide_r2] :
       std::vector<std::pair<int, bool>>{{1, false}, {1, true}, {128, false}}) {
    GraphFloat32 graph;
    BuildFullHcBlockGraph(&graph, seq_len, /*hc_count=*/4, /*d=*/64,
                          /*lowrank=*/32, elide_r2);

    ASSERT_TRUE(FuseHcOps(&graph).ok());

    int norm_cnt = 0;
    int swish_cnt = 0;
    int mix_cnt = 0;
    int inject_cnt = 0;
    int inject_norm_cnt = 0;
    for (Node* n : graph.nodes()) {
      if (n->operation.type == kHcNormType) ++norm_cnt;
      if (n->operation.type == kHcScaledSwishSliceType) ++swish_cnt;
      if (n->operation.type == kHcMixMeanType) ++mix_cnt;
      if (n->operation.type == kHcInjectAddType) ++inject_cnt;
      if (n->operation.type == kHcInjectAddNormType) {
        ++inject_norm_cnt;
        const auto& attr =
            std::any_cast<const HcAttributes&>(n->operation.attributes);
        EXPECT_EQ(attr.hc_count, 4);
        EXPECT_EQ(attr.inject_offset, 32);
        EXPECT_FLOAT_EQ(attr.gate_scale, 2.0f);
        ASSERT_EQ(attr.weight.size(), 256u);
        // Combined weight: rms_scale (2.0) * mul_weight (0.5) == 1.0.
        EXPECT_FLOAT_EQ(attr.weight[0], 1.0f);
        EXPECT_EQ(graph.FindInputs(n->id).size(), 3u);
        EXPECT_EQ(graph.FindOutputs(n->id).size(), 2u);
      }
    }
    EXPECT_EQ(norm_cnt, 1);         // Initial hc_norm remains standalone.
    EXPECT_EQ(swish_cnt, 1);        // Down slice + SiLU fused.
    EXPECT_EQ(mix_cnt, 1);          // Sigmoid + mul + reshape + mean fused.
    EXPECT_EQ(inject_cnt, 0);       // Absorbed into hc_inject_add_norm.
    EXPECT_EQ(inject_norm_cnt, 1);  // inject_add + second hc_norm fused!
    // Total nodes: hc_norm + fc_di + swish_slice + fc_up + mix_mean + sub +
    //              hc_inject_add_norm + keep_h1 = 8 nodes.
    EXPECT_EQ(graph.nodes().size(), 8u);
  }
}

TEST(FuseHcOpsTest, FusesFullBlockDecodeAndPrefillIrModel) {
  for (int seq_len : {1, 128}) {
    IrModel model;
    const int hc_count = 4;
    const int d = 64;
    const int c = hc_count * d;
    const int lowrank = 32;

    auto add_hc_norm = [&](IrTensor* h_in) {
      IrTensor* h_rms =
          model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, hc_count, d));
      IrOp* rms = model.add_op();
      rms->name = ToString(OperationType::kRmsNorm);
      RmsNormAttributes rms_attr;
      rms_attr.epsilon = 1e-6f;
      Tensor<Linear, DataType::kFloat32> ones;
      ones.shape = Linear(d);
      ones.data.assign(d, 2.0f);
      rms_attr.scale = ones;
      rms->attr = rms_attr;
      model.AddConsumer(h_in->id, rms->id);
      model.SetProducer(h_rms->id, rms->id);

      IrTensor* h_flat =
          model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, 1, c));
      IrOp* r1 = model.add_op();
      r1->name = ToString(OperationType::kReshape);
      r1->attr = ReshapeAttributes{.new_shape = h_flat->desc.GetBHWCShape()};
      model.AddConsumer(h_rms->id, r1->id);
      model.SetProducer(h_flat->id, r1->id);

      IrTensor* h_scaled =
          model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, 1, c));
      IrOp* mul = model.add_op();
      mul->name = ToString(OperationType::kMul);
      Tensor<Linear, DataType::kFloat32> w;
      w.shape = Linear(c);
      w.data.assign(c, 0.5f);
      mul->attr = ElementwiseAttributes{.param = w};
      model.AddConsumer(h_flat->id, mul->id);
      model.SetProducer(h_scaled->id, mul->id);

      IrTensor* normed =
          model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, c));
      IrOp* r2 = model.add_op();
      r2->name = ToString(OperationType::kReshape);
      r2->attr = ReshapeAttributes{.new_shape = normed->desc.GetBHWCShape()};
      model.AddConsumer(h_scaled->id, r2->id);
      model.SetProducer(normed->id, r2->id);
      return normed;
    };

    IrTensor* h0 =
        model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, hc_count, d));
    model.add_input(h0->id);
    IrTensor* normed0 = add_hc_norm(h0);

    IrTensor* di = model.add_tensor(DataType::kFloat32,
                                    BHWC(1, 1, seq_len, lowrank + hc_count));
    IrOp* fc_di = model.add_op();
    fc_di->name = ToString(OperationType::kFullyConnected);
    model.AddConsumer(normed0->id, fc_di->id);
    model.SetProducer(di->id, fc_di->id);

    IrTensor* down =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, lowrank));
    IrOp* sl_down = model.add_op();
    sl_down->name = ToString(OperationType::kSlice);
    sl_down->attr = SliceAttributes{
        .starts = BHWC(0, 0, 0, 0),
        .ends = BHWC(1, 1, seq_len, lowrank),
        .strides = BHWC(1, 1, 1, 1),
    };
    model.AddConsumer(di->id, sl_down->id);
    model.SetProducer(down->id, sl_down->id);

    IrTensor* sig_down =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, lowrank));
    IrOp* sig_d = model.add_op();
    sig_d->name = ToString(OperationType::kSigmoid);
    model.AddConsumer(down->id, sig_d->id);
    model.SetProducer(sig_down->id, sig_d->id);

    IrTensor* swish =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, lowrank));
    IrOp* mul_d = model.add_op();
    mul_d->name = ToString(OperationType::kMul);
    model.AddConsumer(down->id, mul_d->id);
    model.AddConsumer(sig_down->id, mul_d->id);
    model.SetProducer(swish->id, mul_d->id);

    IrTensor* up = model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, c));
    IrOp* fc_up = model.add_op();
    fc_up->name = ToString(OperationType::kFullyConnected);
    model.AddConsumer(swish->id, fc_up->id);
    model.SetProducer(up->id, fc_up->id);

    IrTensor* sig_up =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, c));
    IrOp* sig_u = model.add_op();
    sig_u->name = ToString(OperationType::kSigmoid);
    model.AddConsumer(up->id, sig_u->id);
    model.SetProducer(sig_up->id, sig_u->id);

    IrTensor* gated =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, c));
    IrOp* mul_u = model.add_op();
    mul_u->name = ToString(OperationType::kMul);
    model.AddConsumer(sig_up->id, mul_u->id);
    model.AddConsumer(normed0->id, mul_u->id);
    model.SetProducer(gated->id, mul_u->id);

    IrTensor* gated4d =
        model.add_tensor(DataType::kFloat32, BHWC(1, seq_len, hc_count, d));
    IrOp* r_g = model.add_op();
    r_g->name = ToString(OperationType::kReshape);
    r_g->attr = ReshapeAttributes{.new_shape = gated4d->desc.GetBHWCShape()};
    model.AddConsumer(gated->id, r_g->id);
    model.SetProducer(gated4d->id, r_g->id);

    IrTensor* mean_out =
        model.add_tensor(DataType::kFloat32, BHWC(1, seq_len, 1, d));
    IrOp* mean = model.add_op();
    mean->name = ToString(OperationType::kMean);
    mean->attr = ReduceAttributes{.dims = {Axis::kWidth}};
    model.AddConsumer(gated4d->id, mean->id);
    model.SetProducer(mean_out->id, mean->id);

    IrTensor* mixed =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, d));
    IrOp* r_m = model.add_op();
    r_m->name = ToString(OperationType::kReshape);
    r_m->attr = ReshapeAttributes{.new_shape = mixed->desc.GetBHWCShape()};
    model.AddConsumer(mean_out->id, r_m->id);
    model.SetProducer(mixed->id, r_m->id);

    IrTensor* sub_out =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, d));
    IrOp* sub = model.add_op();
    sub->name = ToString(OperationType::kRelu);
    model.AddConsumer(mixed->id, sub->id);
    model.SetProducer(sub_out->id, sub->id);

    IrTensor* inj_log =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, hc_count));
    IrOp* sl_inj = model.add_op();
    sl_inj->name = ToString(OperationType::kSlice);
    sl_inj->attr = SliceAttributes{
        .starts = BHWC(0, 0, 0, lowrank),
        .ends = BHWC(1, 1, seq_len, lowrank + hc_count),
        .strides = BHWC(1, 1, 1, 1),
    };
    model.AddConsumer(di->id, sl_inj->id);
    model.SetProducer(inj_log->id, sl_inj->id);

    IrTensor* inj_sig =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, hc_count));
    IrOp* sig_i = model.add_op();
    sig_i->name = ToString(OperationType::kSigmoid);
    model.AddConsumer(inj_log->id, sig_i->id);
    model.SetProducer(inj_sig->id, sig_i->id);

    IrTensor* inj_w =
        model.add_tensor(DataType::kFloat32, BHWC(1, 1, seq_len, hc_count));
    IrOp* mul_i = model.add_op();
    mul_i->name = ToString(OperationType::kMul);
    mul_i->attr = ElementwiseAttributes{
        .param = std::variant<float, int, unsigned int>(2.0f)};
    model.AddConsumer(inj_sig->id, mul_i->id);
    model.SetProducer(inj_w->id, mul_i->id);

    IrTensor* inj3d =
        model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, hc_count, 1));
    IrOp* r_inj = model.add_op();
    r_inj->name = ToString(OperationType::kReshape);
    r_inj->attr = ReshapeAttributes{.new_shape = inj3d->desc.GetBHWCShape()};
    model.AddConsumer(inj_w->id, r_inj->id);
    model.SetProducer(inj3d->id, r_inj->id);

    IrTensor* sub_for_mul = sub_out;
    if (seq_len > 1) {
      sub_for_mul =
          model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, 1, d));
      IrOp* r_sub = model.add_op();
      r_sub->name = ToString(OperationType::kReshape);
      r_sub->attr =
          ReshapeAttributes{.new_shape = sub_for_mul->desc.GetBHWCShape()};
      model.AddConsumer(sub_out->id, r_sub->id);
      model.SetProducer(sub_for_mul->id, r_sub->id);
    }

    IrTensor* scaled =
        model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, hc_count, d));
    IrOp* mul_sub = model.add_op();
    mul_sub->name = ToString(OperationType::kMul);
    model.AddConsumer(sub_for_mul->id, mul_sub->id);
    model.AddConsumer(inj3d->id, mul_sub->id);
    model.SetProducer(scaled->id, mul_sub->id);

    IrTensor* h1 =
        model.add_tensor(DataType::kFloat32, BHWC(seq_len, 1, hc_count, d));
    IrOp* add_h = model.add_op();
    add_h->name = ToString(OperationType::kAdd);
    model.AddConsumer(h0->id, add_h->id);
    model.AddConsumer(scaled->id, add_h->id);
    model.SetProducer(h1->id, add_h->id);

    IrTensor* normed1 = add_hc_norm(h1);
    model.add_output(h1->id);
    model.add_output(normed1->id);

    ASSERT_TRUE(ir::FuseHcOps(&model).ok());

    int live_ops = 0;
    int norm_cnt = 0;
    int swish_cnt = 0;
    int mix_cnt = 0;
    int inject_cnt = 0;
    int inject_norm_cnt = 0;
    for (const auto& op : model.ops()) {
      if (!op) continue;
      ++live_ops;
      if (op->name == kHcNormType) ++norm_cnt;
      if (op->name == kHcScaledSwishSliceType) ++swish_cnt;
      if (op->name == kHcMixMeanType) ++mix_cnt;
      if (op->name == kHcInjectAddType) ++inject_cnt;
      if (op->name == kHcInjectAddNormType) {
        ++inject_norm_cnt;
        EXPECT_EQ(op->inputs.size(), 3u);
        EXPECT_EQ(op->outputs.size(), 2u);
        EXPECT_EQ(op->outputs[0], h1->id);
        EXPECT_EQ(op->outputs[1], normed1->id);
      }
    }
    EXPECT_EQ(norm_cnt, 1);
    EXPECT_EQ(swish_cnt, 1);
    EXPECT_EQ(mix_cnt, 1);
    EXPECT_EQ(inject_cnt, 0);
    EXPECT_EQ(inject_norm_cnt, 1);
    EXPECT_EQ(live_ops, 7);
  }
}

TEST(FuseHcOpsTest, SkipsNonAlignedChannelsAndExtraConsumers) {
  GraphFloat32 graph;
  Value* x = graph.NewValue();
  x->tensor.type = DataType::kFloat32;
  x->tensor.shape = BHWC(1, 1, 1, 14);  // Not divisible by 4.
  Value* sig = graph.NewValue();
  sig->tensor.type = DataType::kFloat32;
  sig->tensor.shape = BHWC(1, 1, 1, 14);
  Value* out = graph.NewValue();
  out->tensor.type = DataType::kFloat32;
  out->tensor.shape = BHWC(1, 1, 1, 14);

  Node* n_sig = graph.NewNode();
  n_sig->operation.type = ToString(OperationType::kSigmoid);
  graph.AddConsumer(n_sig->id, x->id);
  graph.SetProducer(n_sig->id, sig->id);

  Node* n_mul = graph.NewNode();
  n_mul->operation.type = ToString(OperationType::kMul);
  graph.AddConsumer(n_mul->id, x->id);
  graph.AddConsumer(n_mul->id, sig->id);
  graph.SetProducer(n_mul->id, out->id);

  ASSERT_TRUE(FuseHcOps(&graph).ok());
  EXPECT_EQ(graph.nodes().size(), 2u);
}

}  // namespace
}  // namespace litert::ml_drift
