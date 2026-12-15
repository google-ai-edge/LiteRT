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

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/ir_model_util.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::BHWDC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::ml_drift::Value;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensor;
using ::testing::FloatNear;
using ::testing::Pointwise;

Value* AddGraphValue(GraphFloat32* graph, DataType type, const BHWC& shape) {
  Value* v = graph->NewValue();
  v->tensor.type = type;
  v->tensor.shape = shape;
  return v;
}

Node* AddUnaryNode(GraphFloat32* graph, OperationType op_type, Value* in,
                   Value* out) {
  Node* n = graph->NewNode();
  n->operation.type = ToString(op_type);
  graph->AddConsumer(n->id, in->id);
  graph->SetProducer(n->id, out->id);
  return n;
}

Tensor<Linear, DataType::kFloat32> MakeGamma(int channels, float offset) {
  Tensor<Linear, DataType::kFloat32> t;
  t.shape = Linear(channels);
  t.data.resize(channels);
  for (int i = 0; i < channels; ++i) {
    t.data[i] = 0.7f + 0.4f * std::sin(static_cast<float>(i + 1) * 0.13f + offset);
  }
  return t;
}

std::vector<float> MakePatternData(int n, float offset) {
  std::vector<float> out(n);
  for (int i = 0; i < n; ++i) {
    out[i] = 0.8f * std::sin(static_cast<float>(i + 1) * 0.19f + offset) -
             0.3f * std::cos(static_cast<float>(i + 2) * 0.11f);
  }
  return out;
}


absl::Status RunAndCompareGraph(
    ::ml_drift::TestExecutionEnvironment& env, const GraphFloat32& graph,
    const std::vector<TensorFloat32>& inputs, int expected_fused_nodes,
    float tol,
    CalculationsPrecision precision = CalculationsPrecision::kF32,
    TensorStorageType storage_type = TensorStorageType::kBuffer) {
  CreateGpuModelInfo create_info;
  create_info.precision = precision;
  create_info.storage_type = storage_type;
  const GpuInfo& gpu_info = env.GetGpuInfo();

  GpuModel ref_model;
  ABSL_RETURN_IF_ERROR(
      ::ml_drift::GraphToGpuModel(graph, create_info, gpu_info, &ref_model));

  GpuModel fused_model;
  LiteRtOpSelector selector(&create_info, &gpu_info);
  ABSL_RETURN_IF_ERROR(::ml_drift::GraphToGpuModel(
      graph, create_info, gpu_info, &fused_model, &selector));

  EXPECT_EQ(fused_model.nodes.size(), expected_fused_nodes);

  std::vector<TensorFloat32> ref_outs(graph.outputs().size());
  std::vector<TensorFloat32> fused_outs(graph.outputs().size());
  std::vector<TensorFloat32*> ref_ptrs;
  std::vector<TensorFloat32*> fused_ptrs;
  for (size_t i = 0; i < graph.outputs().size(); ++i) {
    ref_outs[i].shape = graph.outputs()[i]->tensor.shape;
    ref_outs[i].data.resize(ref_outs[i].shape.DimensionsProduct());
    fused_outs[i].shape = graph.outputs()[i]->tensor.shape;
    fused_outs[i].data.resize(fused_outs[i].shape.DimensionsProduct());
    ref_ptrs.push_back(&ref_outs[i]);
    fused_ptrs.push_back(&fused_outs[i]);
  }

  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(inputs, ref_ptrs, &ref_model));
  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(inputs, fused_ptrs, &fused_model));

  for (size_t i = 0; i < ref_outs.size(); ++i) {
    float max_diff = 0.0f;
    size_t worst_idx = 0;
    for (size_t j = 0; j < ref_outs[i].data.size(); ++j) {
      float diff = std::abs(fused_outs[i].data[j] - ref_outs[i].data[j]);
      if (diff > max_diff) {
        max_diff = diff;
        worst_idx = j;
      }
    }
    EXPECT_LE(max_diff, tol)
        << "out " << i << " max_diff=" << max_diff << " at idx=" << worst_idx
        << " fused=" << fused_outs[i].data[worst_idx]
        << " ref=" << ref_outs[i].data[worst_idx];
  }
  return absl::OkStatus();
}


class FusedNormKernelsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    if (!exec_env->IsStorageSupported(TensorStorageType::kBuffer,
                                      DataType::kFloat16)) {
      GTEST_SKIP() << "Float16 buffer storage not supported.";
    }
  }
};


TEST_F(FusedNormKernelsTest, FusedPostNormResidualSkipScalePreNormTwoOutputs) {
  GraphFloat32 graph;
  constexpr int kTokens = 3;
  constexpr int kChannels = 2048;
  const BHWC shape(1, 1, kTokens, kChannels);

  Value* x_in = AddGraphValue(&graph, DataType::kFloat16, shape);
  Value* res_in = AddGraphValue(&graph, DataType::kFloat16, shape);

  Value* f32_1_in = AddGraphValue(&graph, DataType::kFloat32, shape);
  AddUnaryNode(&graph, OperationType::kCast, x_in, f32_1_in);
  Value* f32_1_out = AddGraphValue(&graph, DataType::kFloat32, shape);
  Node* norm1 =
      AddUnaryNode(&graph, OperationType::kRmsNorm, f32_1_in, f32_1_out);
  RmsNormAttributes attr1;
  attr1.epsilon = 1e-6f;
  attr1.scale = MakeGamma(kChannels, 0.2f);
  norm1->operation.attributes = std::move(attr1);
  Value* f16_1_out = AddGraphValue(&graph, DataType::kFloat16, shape);
  AddUnaryNode(&graph, OperationType::kCast, f32_1_out, f16_1_out);

  Value* add_out = AddGraphValue(&graph, DataType::kFloat16, shape);
  Node* add_n = graph.NewNode();
  add_n->operation.type = ToString(OperationType::kAdd);
  graph.AddConsumer(add_n->id, res_in->id);
  graph.AddConsumer(add_n->id, f16_1_out->id);
  graph.SetProducer(add_n->id, add_out->id);

  Value* res_out = AddGraphValue(&graph, DataType::kFloat16, shape);
  Node* skip_mul = AddUnaryNode(&graph, OperationType::kMul, add_out, res_out);
  ElementwiseAttributes mul_attr;
  mul_attr.param = 0.875f;
  skip_mul->operation.attributes = std::move(mul_attr);

  // Branch 1: graph output / next-layer skip connection (`res_out` kept live).
  // Mark `res_out` as an explicit consumer via a second branch or graph output:
  // since `res_out` has a consumer (`cast2_in`), add a dummy `Copy` consumer so
  // `res_out` has fanout 2 and is preserved as a graph output.
  Value* res_copy = AddGraphValue(&graph, DataType::kFloat16, shape);
  AddUnaryNode(&graph, OperationType::kCopy, res_out, res_copy);

  // Branch 2: `Cast(F16->F32) -> RmsNorm2 -> Cast(F32->F16) -> QDQ`.
  Value* f32_2_in = AddGraphValue(&graph, DataType::kFloat32, shape);
  AddUnaryNode(&graph, OperationType::kCast, res_out, f32_2_in);
  Value* f32_2_out = AddGraphValue(&graph, DataType::kFloat32, shape);
  Node* norm2 =
      AddUnaryNode(&graph, OperationType::kRmsNorm, f32_2_in, f32_2_out);
  RmsNormAttributes attr2;
  attr2.epsilon = 1e-6f;
  attr2.scale = MakeGamma(kChannels, 1.5f);
  norm2->operation.attributes = std::move(attr2);
  Value* f16_2_out = AddGraphValue(&graph, DataType::kFloat16, shape);
  AddUnaryNode(&graph, OperationType::kCast, f32_2_out, f16_2_out);
  Value* qdq_out = AddGraphValue(&graph, DataType::kFloat16, shape);
  Node* qdq = AddUnaryNode(&graph, OperationType::kQuantizeAndDequantize,
                           f16_2_out, qdq_out);
  qdq->operation.attributes = QuantizeAndDequantizeAttributes{
      .min = -4.0f, .max = 4.0f, .scale = 4.0f / 127.0f};

  TensorFloat32 x_cpu;
  x_cpu.shape = shape;
  x_cpu.data = MakePatternData(kTokens * kChannels, 0.4f);
  TensorFloat32 r_cpu;
  r_cpu.shape = shape;
  r_cpu.data = MakePatternData(kTokens * kChannels, 1.7f);

  // Expect 1 GPU node total: our fused op produces both outputs (the dummy
  // `Copy` is folded by GpuModelBuilder).
  ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {x_cpu, r_cpu},
                               /*expected_fused_nodes=*/1, /*tol=*/1e-4f));
  // Also verify pure-FP16 mode (`kF16`), where reference ML Drift multiplies
  // gamma in FP16 instead of FP32 (so 1 FP16 ULP can cross a QDQ step).
  ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {x_cpu, r_cpu},
                               /*expected_fused_nodes=*/1, /*tol=*/0.05f,
                               CalculationsPrecision::kF16));
}

TEST_F(FusedNormKernelsTest, IrModelPostNormResidualPreNormFusesToOneNode) {
  IrModel ir_model;
  constexpr int kTokens = 2;
  constexpr int kChannels = 2048;
  const BHWDC shape(1, 1, kTokens, 1, kChannels);

  IrTensor* x_in = ir_model.add_tensor(DataType::kFloat16, shape);
  IrTensor* res_in = ir_model.add_tensor(DataType::kFloat16, shape);
  ir_model.add_input(x_in->id);
  ir_model.add_input(res_in->id);

  auto add_unary = [&](OperationType op_type, IrTensor* in, DataType out_dt) {
    IrTensor* out = ir_model.add_tensor(out_dt, shape);
    IrOp* op = ir_model.add_op();
    op->name = ToString(op_type);
    ir_model.AddConsumer(in->id, op->id);
    ir_model.SetProducer(out->id, op->id);
    return std::make_pair(op, out);
  };

  auto [c1_in, f32_1_in] = add_unary(OperationType::kCast, x_in, DataType::kFloat32);
  auto [n1, f32_1_out] =
      add_unary(OperationType::kRmsNorm, f32_1_in, DataType::kFloat32);
  RmsNormAttributes attr1;
  attr1.epsilon = 1e-6f;
  attr1.scale = MakeGamma(kChannels, 0.1f);
  n1->attr = std::move(attr1);
  auto [c1_out, f16_1_out] =
      add_unary(OperationType::kCast, f32_1_out, DataType::kFloat16);

  IrTensor* res_out = ir_model.add_tensor(DataType::kFloat16, shape);
  IrOp* add_op = ir_model.add_op();
  add_op->name = ToString(OperationType::kAdd);
  ir_model.AddConsumer(res_in->id, add_op->id);
  ir_model.AddConsumer(f16_1_out->id, add_op->id);
  ir_model.SetProducer(res_out->id, add_op->id);

  auto [c2_in, f32_2_in] =
      add_unary(OperationType::kCast, res_out, DataType::kFloat32);
  auto [n2, f32_2_out] =
      add_unary(OperationType::kRmsNorm, f32_2_in, DataType::kFloat32);
  RmsNormAttributes attr2;
  attr2.epsilon = 1e-6f;
  attr2.scale = MakeGamma(kChannels, 2.0f);
  n2->attr = std::move(attr2);
  auto [c2_out, f16_2_out] =
      add_unary(OperationType::kCast, f32_2_out, DataType::kFloat16);

  ir_model.add_output(res_out->id);
  ir_model.add_output(f16_2_out->id);

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  const GpuInfo& gpu_info = exec_env->GetGpuInfo();

  GpuModel ref_model;
  ASSERT_OK(::ml_drift::ir::IrModelToGpuModel(ir_model, create_info, gpu_info,
                                              &ref_model));
  GpuModel fused_model;
  ir::LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(::ml_drift::ir::IrModelToGpuModel(ir_model, create_info, gpu_info,
                                              &fused_model, &selector));

  EXPECT_EQ(fused_model.nodes.size(), 1);

  TensorFloat32 x_cpu;
  x_cpu.shape = BHWC(1, 1, kTokens, kChannels);
  x_cpu.data = MakePatternData(kTokens * kChannels, 0.7f);
  TensorFloat32 r_cpu;
  r_cpu.shape = BHWC(1, 1, kTokens, kChannels);
  r_cpu.data = MakePatternData(kTokens * kChannels, 2.3f);

  TensorFloat32 ref_res, ref_norm, fused_res, fused_norm;
  ref_res.shape = ref_norm.shape = fused_res.shape = fused_norm.shape =
      x_cpu.shape;
  ref_res.data.resize(x_cpu.data.size());
  ref_norm.data.resize(x_cpu.data.size());
  fused_res.data.resize(x_cpu.data.size());
  fused_norm.data.resize(x_cpu.data.size());

  ASSERT_OK(exec_env->ExecuteGpuModel(
      {x_cpu, r_cpu}, std::vector<TensorFloat32*>{&ref_res, &ref_norm},
      &ref_model));
  ASSERT_OK(exec_env->ExecuteGpuModel(
      {x_cpu, r_cpu}, std::vector<TensorFloat32*>{&fused_res, &fused_norm},
      &fused_model));

  EXPECT_THAT(fused_res.data, Pointwise(FloatNear(1e-2f), ref_res.data));
  EXPECT_THAT(fused_norm.data, Pointwise(FloatNear(1e-2f), ref_norm.data));
}


TEST_F(FusedNormKernelsTest, CoalescedPrefillPostNormResidual) {
  // Exercises the 2-D coalesced `kDCHWBC4` prefill path (`tokens >= 16`) for
  // `fused_post_norm_res_pre_norm` with non-aligned token count `tokens = 35`.
  constexpr int kTokens = 35;
  constexpr int kChannels = 512;
  GraphFloat32 graph;
  Value* x_in = AddGraphValue(&graph, DataType::kFloat16,
                              BHWC(1, 1, kTokens, kChannels));
  Value* res_in = AddGraphValue(&graph, DataType::kFloat16,
                                BHWC(1, 1, kTokens, kChannels));
  Value* f32_1_in = AddGraphValue(&graph, DataType::kFloat32,
                                  BHWC(1, 1, kTokens, kChannels));
  AddUnaryNode(&graph, OperationType::kCast, x_in, f32_1_in);
  Value* f32_1_out = AddGraphValue(&graph, DataType::kFloat32,
                                   BHWC(1, 1, kTokens, kChannels));
  Node* n1 = AddUnaryNode(&graph, OperationType::kRmsNorm, f32_1_in, f32_1_out);
  RmsNormAttributes attr1;
  attr1.epsilon = 1e-6f;
  attr1.scale = MakeGamma(kChannels, 0.4f);
  n1->operation.attributes = std::move(attr1);
  Value* f16_1_out = AddGraphValue(&graph, DataType::kFloat16,
                                   BHWC(1, 1, kTokens, kChannels));
  AddUnaryNode(&graph, OperationType::kCast, f32_1_out, f16_1_out);

  Value* res_out = AddGraphValue(&graph, DataType::kFloat16,
                                 BHWC(1, 1, kTokens, kChannels));
  Node* add_node = graph.NewNode();
  add_node->operation.type = ToString(OperationType::kAdd);
  graph.AddConsumer(add_node->id, res_in->id);
  graph.AddConsumer(add_node->id, f16_1_out->id);
  graph.SetProducer(add_node->id, res_out->id);

  Value* f32_2_in = AddGraphValue(&graph, DataType::kFloat32,
                                  BHWC(1, 1, kTokens, kChannels));
  AddUnaryNode(&graph, OperationType::kCast, res_out, f32_2_in);
  Value* f32_2_out = AddGraphValue(&graph, DataType::kFloat32,
                                   BHWC(1, 1, kTokens, kChannels));
  Node* n2 = AddUnaryNode(&graph, OperationType::kRmsNorm, f32_2_in, f32_2_out);
  RmsNormAttributes attr2;
  attr2.epsilon = 1e-6f;
  attr2.scale = MakeGamma(kChannels, 1.3f);
  n2->operation.attributes = std::move(attr2);
  Value* f16_2_out = AddGraphValue(&graph, DataType::kFloat16,
                                   BHWC(1, 1, kTokens, kChannels));
  AddUnaryNode(&graph, OperationType::kCast, f32_2_out, f16_2_out);

  TensorFloat32 x_cpu;
  x_cpu.shape = BHWC(1, 1, kTokens, kChannels);
  x_cpu.data = MakePatternData(kTokens * kChannels, 0.7f);
  TensorFloat32 r_cpu;
  r_cpu.shape = BHWC(1, 1, kTokens, kChannels);
  r_cpu.data = MakePatternData(kTokens * kChannels, 1.9f);
  ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {x_cpu, r_cpu},
                               /*expected_fused_nodes=*/1, /*tol=*/1e-2f));
  if (exec_env->IsStorageSupported(TensorStorageType::kTexture2D,
                                   DataType::kFloat16)) {
    ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {x_cpu, r_cpu},
                                 /*expected_fused_nodes=*/1, /*tol=*/1e-2f,
                                 CalculationsPrecision::kF32,
                                 TensorStorageType::kTexture2D));
  }
}

}  // namespace
}  // namespace litert::ml_drift
