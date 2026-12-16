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
#include <cstdint>
#include <cstring>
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
using ::ml_drift::Layout;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::RmsNormAttributes;
using ::ml_drift::RoPEAttributes;
using ::ml_drift::RoPEKernelType;
using ::ml_drift::Tensor;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::ml_drift::TransposeAttributes;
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
    t.data[i] =
        0.7f + 0.4f * std::sin(static_cast<float>(i + 1) * 0.13f + offset);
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

// `ExecuteGpuModel` takes `TensorFloat32` inputs and copies raw bytes directly
// into `DataType::kInt32` input tensors. Pack `int32_t` bit patterns so the
// GPU reads actual integer token positions rather than IEEE-754 float bits.
TensorFloat32 MakeInt32PosTensor(const std::vector<int32_t>& positions) {
  TensorFloat32 t;
  t.shape = BHWC(1, 1, 1, static_cast<int>(positions.size()));
  t.data.reserve(positions.size());
  for (const int32_t position : positions) {
    float bits;
    std::memcpy(&bits, &position, sizeof(bits));
    t.data.push_back(bits);
  }
  return t;
}

absl::Status RunAndCompareGraph(
    ::ml_drift::TestExecutionEnvironment& env, const GraphFloat32& graph,
    const std::vector<TensorFloat32>& inputs, int expected_fused_nodes,
    float tol, CalculationsPrecision precision = CalculationsPrecision::kF32,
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
  ABSL_RETURN_IF_ERROR(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info,
                                                   &fused_model, &selector));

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
      // NaN compares false against everything, so `diff > max_diff` alone
      // would let a NaN output pass.
      if (std::isnan(diff)) {
        max_diff = diff;
        worst_idx = j;
        break;
      }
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

void BuildQNormRopeGraph(GraphFloat32* graph, int tokens, int num_heads,
                         int head_dim, int gqa_kv_heads, float proportion,
                         bool with_mul_scalar, bool with_f32_qdq) {
  Value* src = AddGraphValue(graph, DataType::kFloat16,
                             BHWC(1, 1, tokens, num_heads * head_dim));
  Value* pos = AddGraphValue(graph, DataType::kInt32, BHWC(1, 1, 1, tokens));

  Value* reshaped = AddGraphValue(graph, DataType::kFloat16,
                                  BHWC(1, tokens, num_heads, head_dim));
  Node* r_in = AddUnaryNode(graph, OperationType::kReshape, src, reshaped);
  r_in->operation.attributes =
      ReshapeAttributes{.new_shape = BHWC(1, tokens, num_heads, head_dim)};

  Value* f32_in = AddGraphValue(graph, DataType::kFloat32,
                                BHWC(1, tokens, num_heads, head_dim));
  AddUnaryNode(graph, OperationType::kCast, reshaped, f32_in);

  Value* f32_norm = AddGraphValue(graph, DataType::kFloat32,
                                  BHWC(1, tokens, num_heads, head_dim));
  Node* norm = AddUnaryNode(graph, OperationType::kRmsNorm, f32_in, f32_norm);
  RmsNormAttributes norm_attr;
  norm_attr.epsilon = 1e-6f;
  norm_attr.scale = MakeGamma(head_dim, 0.3f);
  norm->operation.attributes = std::move(norm_attr);

  Value* f16_norm = AddGraphValue(graph, DataType::kFloat16,
                                  BHWC(1, tokens, num_heads, head_dim));
  AddUnaryNode(graph, OperationType::kCast, f32_norm, f16_norm);

  Value* ht = AddGraphValue(graph, DataType::kFloat16,
                            BHWC(1, num_heads, tokens, head_dim));
  if (tokens == 1) {
    Node* r_ht = AddUnaryNode(graph, OperationType::kReshape, f16_norm, ht);
    r_ht->operation.attributes =
        ReshapeAttributes{.new_shape = BHWC(1, num_heads, tokens, head_dim)};
  } else {
    Node* t_ht = AddUnaryNode(graph, OperationType::kTranspose, f16_norm, ht);
    t_ht->operation.attributes = TransposeAttributes{.perm = BHWC(0, 2, 1, 3)};
  }

  Value* roped = AddGraphValue(graph, DataType::kFloat16,
                               BHWC(1, num_heads, tokens, head_dim));
  Node* rope = graph->NewNode();
  rope->operation.type = ToString(OperationType::kRope);
  RoPEAttributes rope_attr;
  rope_attr.min_timescale = 1.0f;
  rope_attr.max_timescale = 10000.0f;
  rope_attr.proportion = proportion;
  rope_attr.kernel_type = RoPEKernelType::kPlanar1D;
  rope->operation.attributes = rope_attr;
  graph->AddConsumer(rope->id, ht->id);
  graph->AddConsumer(rope->id, pos->id);
  graph->SetProducer(rope->id, roped->id);

  Value* cur = roped;
  if (with_mul_scalar) {
    Value* scaled = AddGraphValue(graph, DataType::kFloat16,
                                  BHWC(1, num_heads, tokens, head_dim));
    Node* mul = AddUnaryNode(graph, OperationType::kMul, cur, scaled);
    ElementwiseAttributes mul_attr;
    mul_attr.param = 0.25f;
    mul->operation.attributes = std::move(mul_attr);
    cur = scaled;
  }

  DataType qdq_dtype = DataType::kFloat16;
  if (with_f32_qdq) {
    Value* cast_f32 = AddGraphValue(graph, DataType::kFloat32,
                                    BHWC(1, num_heads, tokens, head_dim));
    AddUnaryNode(graph, OperationType::kCast, cur, cast_f32);
    cur = cast_f32;
    qdq_dtype = DataType::kFloat32;
  }
  Value* qdq_out =
      AddGraphValue(graph, qdq_dtype, BHWC(1, num_heads, tokens, head_dim));
  Node* qdq =
      AddUnaryNode(graph, OperationType::kQuantizeAndDequantize, cur, qdq_out);
  qdq->operation.attributes = QuantizeAndDequantizeAttributes{
      .min = -4.0f, .max = 4.0f, .scale = 4.0f / 127.0f};
  cur = qdq_out;

  if (gqa_kv_heads > 0) {
    const int group_size = num_heads / gqa_kv_heads;
    Value* gqa_out = AddGraphValue(
        graph, qdq_dtype, BHWC(1, gqa_kv_heads, group_size * tokens, head_dim));
    Node* r_gqa = AddUnaryNode(graph, OperationType::kReshape, cur, gqa_out);
    r_gqa->operation.attributes = ReshapeAttributes{
        .new_shape = BHWC(1, gqa_kv_heads, group_size * tokens, head_dim)};
  }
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

TEST_F(FusedNormKernelsTest, FusedNormRopeDecodeQWithMulAndQdq) {
  GraphFloat32 graph;
  BuildQNormRopeGraph(&graph, /*tokens=*/1, /*num_heads=*/8, /*head_dim=*/256,
                      /*gqa_kv_heads=*/0, /*proportion=*/1.0f,
                      /*with_mul_scalar=*/true, /*with_f32_qdq=*/false);
  TensorFloat32 src;
  src.shape = BHWC(1, 1, 1, 8 * 256);
  src.data = MakePatternData(8 * 256, 0.1f);
  TensorFloat32 pos = MakeInt32PosTensor({7});

  ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {src, pos},
                               /*expected_fused_nodes=*/1, /*tol=*/1e-4f));
}

TEST_F(FusedNormKernelsTest, FusedNormRopePrefillQPartialRopeAndGqaReshape) {
  GraphFloat32 graph;
  BuildQNormRopeGraph(&graph, /*tokens=*/4, /*num_heads=*/8, /*head_dim=*/256,
                      /*gqa_kv_heads=*/2, /*proportion=*/0.25f,
                      /*with_mul_scalar=*/true, /*with_f32_qdq=*/false);
  TensorFloat32 src;
  src.shape = BHWC(1, 1, 4, 8 * 256);
  src.data = MakePatternData(4 * 8 * 256, 0.5f);
  TensorFloat32 pos = MakeInt32PosTensor({0, 1, 2, 3});

  ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {src, pos},
                               /*expected_fused_nodes=*/1, /*tol=*/1e-4f));
}

TEST_F(FusedNormKernelsTest, FusedNormRopeGlobalKF32Qdq) {
  GraphFloat32 graph;
  BuildQNormRopeGraph(&graph, /*tokens=*/1, /*num_heads=*/2, /*head_dim=*/256,
                      /*gqa_kv_heads=*/0, /*proportion=*/0.25f,
                      /*with_mul_scalar=*/false, /*with_f32_qdq=*/true);
  TensorFloat32 src;
  src.shape = BHWC(1, 1, 1, 2 * 256);
  src.data = MakePatternData(2 * 256, 1.2f);
  TensorFloat32 pos = MakeInt32PosTensor({2047});

  ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {src, pos},
                               /*expected_fused_nodes=*/1, /*tol=*/1e-4f));
}

TEST_F(FusedNormKernelsTest, FusedReshapeRmsNormVWithTrailingLayout) {
  GraphFloat32 graph;
  constexpr int kTokens = 1;
  constexpr int kHeads = 2;
  constexpr int kHeadDim = 256;
  Value* src = AddGraphValue(&graph, DataType::kFloat16,
                             BHWC(1, 1, kTokens, kHeads * kHeadDim));
  Value* reshaped = AddGraphValue(&graph, DataType::kFloat16,
                                  BHWC(1, kTokens, kHeads, kHeadDim));
  Node* r_in = AddUnaryNode(&graph, OperationType::kReshape, src, reshaped);
  r_in->operation.attributes =
      ReshapeAttributes{.new_shape = BHWC(1, kTokens, kHeads, kHeadDim)};
  Value* f32_in = AddGraphValue(&graph, DataType::kFloat32,
                                BHWC(1, kTokens, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, reshaped, f32_in);
  Value* f32_out = AddGraphValue(&graph, DataType::kFloat32,
                                 BHWC(1, kTokens, kHeads, kHeadDim));
  Node* norm = AddUnaryNode(&graph, OperationType::kRmsNorm, f32_in, f32_out);
  RmsNormAttributes norm_attr;
  norm_attr.epsilon = 1e-6f;
  norm_attr.scale = MakeGamma(kHeadDim, 0.9f);
  norm->operation.attributes = std::move(norm_attr);
  Value* f16_out = AddGraphValue(&graph, DataType::kFloat16,
                                 BHWC(1, kTokens, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, f32_out, f16_out);
  Value* qdq_out = AddGraphValue(&graph, DataType::kFloat16,
                                 BHWC(1, kTokens, kHeads, kHeadDim));
  Node* qdq = AddUnaryNode(&graph, OperationType::kQuantizeAndDequantize,
                           f16_out, qdq_out);
  qdq->operation.attributes = QuantizeAndDequantizeAttributes{
      .min = -4.0f, .max = 4.0f, .scale = 4.0f / 127.0f};
  Value* ht_out = AddGraphValue(&graph, DataType::kFloat16,
                                BHWC(1, kHeads, kTokens, kHeadDim));
  Node* r_out = AddUnaryNode(&graph, OperationType::kReshape, qdq_out, ht_out);
  r_out->operation.attributes =
      ReshapeAttributes{.new_shape = BHWC(1, kHeads, kTokens, kHeadDim)};

  TensorFloat32 src_cpu;
  src_cpu.shape = BHWC(1, 1, kTokens, kHeads * kHeadDim);
  src_cpu.data = MakePatternData(kHeads * kHeadDim, 2.1f);
  ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {src_cpu},
                               /*expected_fused_nodes=*/1, /*tol=*/1e-4f));
}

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

  auto [c1_in, f32_1_in] =
      add_unary(OperationType::kCast, x_in, DataType::kFloat32);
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

TEST_F(FusedNormKernelsTest, CoalescedPrefillNormRopeAndPostNormResidual) {
  // Exercises the 2-D coalesced `kDCHWBC4` prefill path (`tokens >= 16`) for
  // both `fused_norm_rope` and `fused_post_norm_res_pre_norm` with non-aligned
  // token count `tokens = 35`.
  {
    GraphFloat32 graph;
    BuildQNormRopeGraph(&graph, /*tokens=*/35, /*num_heads=*/4,
                        /*head_dim=*/256, /*gqa_kv_heads=*/2,
                        /*proportion=*/0.25f, /*with_mul_scalar=*/true,
                        /*with_f32_qdq=*/false);
    TensorFloat32 src;
    src.shape = BHWC(1, 1, 35, 4 * 256);
    src.data = MakePatternData(35 * 4 * 256, 0.35f);
    std::vector<int32_t> pos_vals(35);
    for (int i = 0; i < 35; ++i) pos_vals[i] = i;
    TensorFloat32 pos = MakeInt32PosTensor(pos_vals);

    ASSERT_OK(RunAndCompareGraph(*exec_env, graph, {src, pos},
                                 /*expected_fused_nodes=*/1, /*tol=*/1e-4f));
  }
  {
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
    Node* n1 =
        AddUnaryNode(&graph, OperationType::kRmsNorm, f32_1_in, f32_1_out);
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
    Node* n2 =
        AddUnaryNode(&graph, OperationType::kRmsNorm, f32_2_in, f32_2_out);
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
}

TEST_F(FusedNormKernelsTest, FusedQkvNormRopeGraphAndIr) {
  // Single-token decode: shared input feeds 3 sibling producers (Q, K, V)
  // whose outputs feed Q (RoPE + mul_scalar + GQA reshape), K (RoPE + Cast F32
  // + QDQ), and V (RmsNorm without gamma/RoPE + HT reshape + Cast F32 + QDQ).
  // All 3 chains must fuse into one `fused_qkv_norm_rope` dispatch.
  constexpr int kHeads = 4;
  constexpr int kHeadDim = 128;
  constexpr int kTotal = kHeads * kHeadDim;

  GraphFloat32 graph;
  Value* shared_in =
      AddGraphValue(&graph, DataType::kFloat16, BHWC(1, 1, 1, kTotal));
  Value* pos = AddGraphValue(&graph, DataType::kFloat32, BHWC(1, 1, 1, 1));

  // Create all 3 sibling producers first so topological lowering visits them
  // before the Q/K/V Reshape nodes.
  auto add_scale_producer = [&](float scale) -> Value* {
    Value* out =
        AddGraphValue(&graph, DataType::kFloat16, BHWC(1, 1, 1, kTotal));
    Node* mul = AddUnaryNode(&graph, OperationType::kMul, shared_in, out);
    ElementwiseAttributes attr;
    attr.param = scale;
    mul->operation.attributes = std::move(attr);
    return out;
  };
  Value* q_raw = add_scale_producer(1.1f);
  Value* k_raw = add_scale_producer(0.9f);
  Value* v_raw = add_scale_producer(0.75f);

  // Branch 0 (Q): Reshape -> Cast -> RmsNorm(gamma) -> Cast -> GQA Reshape ->
  // RoPE -> Mul(scalar).
  auto add_reshape = [&](Value* in, const BHWC& shape) -> Value* {
    Value* out = AddGraphValue(&graph, DataType::kFloat16, shape);
    Node* r = AddUnaryNode(&graph, OperationType::kReshape, in, out);
    r->operation.attributes = ReshapeAttributes{.new_shape = shape};
    return out;
  };
  Value* q_mid = add_reshape(q_raw, BHWC(1, 1, kHeads, kHeadDim));
  Value* q_f32_in =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, 1, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, q_mid, q_f32_in);
  Value* q_f32_out =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, 1, kHeads, kHeadDim));
  {
    Node* n =
        AddUnaryNode(&graph, OperationType::kRmsNorm, q_f32_in, q_f32_out);
    RmsNormAttributes attr;
    attr.epsilon = 1e-6f;
    attr.scale = MakeGamma(kHeadDim, 0.2f);
    n->operation.attributes = std::move(attr);
  }
  Value* q_f16 =
      AddGraphValue(&graph, DataType::kFloat16, BHWC(1, 1, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, q_f32_out, q_f16);
  Value* q_gqa = add_reshape(q_f16, BHWC(1, 2, 2, kHeadDim));
  Value* q_rope =
      AddGraphValue(&graph, DataType::kFloat16, BHWC(1, 2, 2, kHeadDim));
  {
    Node* r = graph.NewNode();
    r->operation.type = ToString(OperationType::kRope);
    RoPEAttributes attr;
    attr.kernel_type = RoPEKernelType::kPlanar1D;
    attr.min_timescale = 1.0f;
    attr.max_timescale = 10000.0f;
    attr.proportion = 0.5f;
    r->operation.attributes = attr;
    graph.AddConsumer(r->id, q_gqa->id);
    graph.AddConsumer(r->id, pos->id);
    graph.SetProducer(r->id, q_rope->id);
  }
  Value* q_out =
      AddGraphValue(&graph, DataType::kFloat16, BHWC(1, 2, 2, kHeadDim));
  {
    Node* m = AddUnaryNode(&graph, OperationType::kMul, q_rope, q_out);
    ElementwiseAttributes attr;
    attr.param = 0.0883883f;
    m->operation.attributes = std::move(attr);
  }

  // Branch 1 (K): Reshape -> Cast -> RmsNorm(gamma) -> Cast -> HT Reshape ->
  // RoPE -> Cast(F32) -> QDQ.
  Value* k_mid = add_reshape(k_raw, BHWC(1, 1, kHeads, kHeadDim));
  Value* k_f32_in =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, 1, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, k_mid, k_f32_in);
  Value* k_f32_out =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, 1, kHeads, kHeadDim));
  {
    Node* n =
        AddUnaryNode(&graph, OperationType::kRmsNorm, k_f32_in, k_f32_out);
    RmsNormAttributes attr;
    attr.epsilon = 1e-6f;
    attr.scale = MakeGamma(kHeadDim, 1.1f);
    n->operation.attributes = std::move(attr);
  }
  Value* k_f16 =
      AddGraphValue(&graph, DataType::kFloat16, BHWC(1, 1, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, k_f32_out, k_f16);
  Value* k_ht = add_reshape(k_f16, BHWC(1, kHeads, 1, kHeadDim));
  Value* k_rope =
      AddGraphValue(&graph, DataType::kFloat16, BHWC(1, kHeads, 1, kHeadDim));
  {
    Node* r = graph.NewNode();
    r->operation.type = ToString(OperationType::kRope);
    RoPEAttributes attr;
    attr.kernel_type = RoPEKernelType::kPlanar1D;
    attr.min_timescale = 1.0f;
    attr.max_timescale = 10000.0f;
    attr.proportion = 0.5f;
    r->operation.attributes = attr;
    graph.AddConsumer(r->id, k_ht->id);
    graph.AddConsumer(r->id, pos->id);
    graph.SetProducer(r->id, k_rope->id);
  }
  Value* k_f32_post =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, kHeads, 1, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, k_rope, k_f32_post);
  Value* k_out =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, kHeads, 1, kHeadDim));
  {
    Node* qdq = AddUnaryNode(&graph, OperationType::kQuantizeAndDequantize,
                             k_f32_post, k_out);
    QuantizeAndDequantizeAttributes attr;
    attr.min = -4.0f;
    attr.max = 4.0f;
    attr.scale = 8.0f / 255.0f;
    qdq->operation.attributes = attr;
  }

  // Branch 2 (V): Reshape -> Cast -> RmsNorm(no gamma) -> Cast -> HT Reshape ->
  // Cast(F32) -> QDQ.
  Value* v_mid = add_reshape(v_raw, BHWC(1, 1, kHeads, kHeadDim));
  Value* v_f32_in =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, 1, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, v_mid, v_f32_in);
  Value* v_f32_out =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, 1, kHeads, kHeadDim));
  {
    Node* n =
        AddUnaryNode(&graph, OperationType::kRmsNorm, v_f32_in, v_f32_out);
    RmsNormAttributes attr;
    attr.epsilon = 1e-6f;
    n->operation.attributes = std::move(attr);
  }
  Value* v_f16 =
      AddGraphValue(&graph, DataType::kFloat16, BHWC(1, 1, kHeads, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, v_f32_out, v_f16);
  Value* v_ht = add_reshape(v_f16, BHWC(1, kHeads, 1, kHeadDim));
  Value* v_f32_post =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, kHeads, 1, kHeadDim));
  AddUnaryNode(&graph, OperationType::kCast, v_ht, v_f32_post);
  Value* v_out =
      AddGraphValue(&graph, DataType::kFloat32, BHWC(1, kHeads, 1, kHeadDim));
  {
    Node* qdq = AddUnaryNode(&graph, OperationType::kQuantizeAndDequantize,
                             v_f32_post, v_out);
    QuantizeAndDequantizeAttributes attr;
    attr.min = -4.0f;
    attr.max = 4.0f;
    attr.scale = 8.0f / 255.0f;
    qdq->operation.attributes = attr;
  }

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  const GpuInfo& gpu_info = exec_env->GetGpuInfo();

  GpuModel ref_model;
  ASSERT_OK(
      ::ml_drift::GraphToGpuModel(graph, create_info, gpu_info, &ref_model));
  GpuModel fused_model;
  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info,
                                        &fused_model, &selector));

  int qkv_fused_count = 0;
  for (const auto& node : fused_model.nodes) {
    if (node.name == "fused_qkv_norm_rope") ++qkv_fused_count;
  }
  EXPECT_EQ(qkv_fused_count, 1);
  // 3 sibling Mul producers + 1 fused_qkv_norm_rope = 4 nodes total.
  EXPECT_EQ(fused_model.nodes.size(), 4u);

  TensorFloat32 src_cpu;
  src_cpu.shape = BHWC(1, 1, 1, kTotal);
  src_cpu.data = MakePatternData(kTotal, 0.5f);
  TensorFloat32 pos_cpu;
  pos_cpu.shape = BHWC(1, 1, 1, 1);
  pos_cpu.data = {17.0f};

  auto make_outputs = [&]() {
    std::vector<TensorFloat32> outs(3);
    outs[0].shape = BHWC(1, 2, 2, kHeadDim);
    outs[0].data.resize(kTotal);
    outs[1].shape = BHWC(1, kHeads, 1, kHeadDim);
    outs[1].data.resize(kTotal);
    outs[2].shape = BHWC(1, kHeads, 1, kHeadDim);
    outs[2].data.resize(kTotal);
    return outs;
  };
  auto ref_outs = make_outputs();
  auto fused_outs = make_outputs();

  ASSERT_OK(exec_env->ExecuteGpuModel(
      {src_cpu, pos_cpu},
      std::vector<TensorFloat32*>{&ref_outs[0], &ref_outs[1], &ref_outs[2]},
      &ref_model));
  ASSERT_OK(exec_env->ExecuteGpuModel(
      {src_cpu, pos_cpu},
      std::vector<TensorFloat32*>{&fused_outs[0], &fused_outs[1],
                                  &fused_outs[2]},
      &fused_model));

  for (int i = 0; i < 3; ++i) {
    // Branches 1 and 2 end with a step=8/255 (~0.0314) QDQ, where 1 FP32 ULP
    // in sum-of-squares reduction order can cross a quantization boundary.
    const float tol = (i == 0) ? 1e-2f : 0.035f;
    EXPECT_THAT(fused_outs[i].data,
                Pointwise(FloatNear(tol), ref_outs[i].data));
  }

  // Also verify IrModel lowering produces the exact same `fused_qkv_norm_rope`
  // fusion and matches numerically.
  IrModel ir_model;
  IrTensor* ir_in =
      ir_model.add_tensor(DataType::kFloat16, BHWDC(1, 1, 1, 1, kTotal));
  IrTensor* ir_pos =
      ir_model.add_tensor(DataType::kFloat32, BHWDC(1, 1, 1, 1, 1));
  ir_model.add_input(ir_in->id);
  ir_model.add_input(ir_pos->id);
  auto ir_unary = [&](OperationType op_type, IrTensor* in, DataType dt,
                      const BHWDC& sh) {
    IrTensor* out = ir_model.add_tensor(dt, sh);
    IrOp* op = ir_model.add_op();
    op->name = ToString(op_type);
    ir_model.AddConsumer(in->id, op->id);
    ir_model.SetProducer(out->id, op->id);
    return std::make_pair(op, out);
  };
  auto ir_mul_scale = [&](IrTensor* in, float scale) {
    auto [op, out] = ir_unary(OperationType::kMul, in, DataType::kFloat16,
                              BHWDC(1, 1, 1, 1, kTotal));
    ElementwiseAttributes attr;
    attr.param = scale;
    op->attr = std::move(attr);
    return out;
  };
  IrTensor* ir_q_raw = ir_mul_scale(ir_in, 1.1f);
  IrTensor* ir_k_raw = ir_mul_scale(ir_in, 0.9f);
  IrTensor* ir_v_raw = ir_mul_scale(ir_in, 0.75f);

  auto add_ir_branch = [&](IrTensor* raw, bool with_gamma, float gamma_off,
                           bool with_rope) -> IrTensor* {
    const BHWDC mid_sh(1, 1, kHeads, 1, kHeadDim);
    const BHWDC ht_sh(1, kHeads, 1, 1, kHeadDim);
    auto [r1, mid] =
        ir_unary(OperationType::kReshape, raw, DataType::kFloat16, mid_sh);
    r1->attr = ReshapeAttributes{.new_shape = BHWC(1, 1, kHeads, kHeadDim)};
    auto [c1, f32_in] =
        ir_unary(OperationType::kCast, mid, DataType::kFloat32, mid_sh);
    auto [n, f32_out] =
        ir_unary(OperationType::kRmsNorm, f32_in, DataType::kFloat32, mid_sh);
    RmsNormAttributes nattr;
    nattr.epsilon = 1e-6f;
    if (with_gamma) nattr.scale = MakeGamma(kHeadDim, gamma_off);
    n->attr = std::move(nattr);
    auto [c2, f16] =
        ir_unary(OperationType::kCast, f32_out, DataType::kFloat16, mid_sh);
    auto [r2, ht] =
        ir_unary(OperationType::kReshape, f16, DataType::kFloat16, ht_sh);
    r2->attr = ReshapeAttributes{.new_shape = BHWC(1, kHeads, 1, kHeadDim)};
    if (!with_rope) return ht;
    IrTensor* roped = ir_model.add_tensor(DataType::kFloat16, ht_sh);
    IrOp* rope = ir_model.add_op();
    rope->name = ToString(OperationType::kRope);
    RoPEAttributes rattr;
    rattr.kernel_type = RoPEKernelType::kPlanar1D;
    rattr.min_timescale = 1.0f;
    rattr.max_timescale = 10000.0f;
    rattr.proportion = 0.5f;
    rope->attr = rattr;
    ir_model.AddConsumer(ht->id, rope->id);
    ir_model.AddConsumer(ir_pos->id, rope->id);
    ir_model.SetProducer(roped->id, rope->id);
    return roped;
  };
  IrTensor* ir_q_out = add_ir_branch(ir_q_raw, true, 0.2f, true);
  IrTensor* ir_k_out = add_ir_branch(ir_k_raw, true, 1.1f, true);
  IrTensor* ir_v_out = add_ir_branch(ir_v_raw, false, 0.0f, false);
  ir_model.add_output(ir_q_out->id);
  ir_model.add_output(ir_k_out->id);
  ir_model.add_output(ir_v_out->id);

  GpuModel ir_ref_model;
  ASSERT_OK(::ml_drift::ir::IrModelToGpuModel(ir_model, create_info, gpu_info,
                                              &ir_ref_model));
  GpuModel ir_fused_model;
  ir::LiteRtOpSelector ir_selector(&create_info, &gpu_info);
  ASSERT_OK(::ml_drift::ir::IrModelToGpuModel(ir_model, create_info, gpu_info,
                                              &ir_fused_model, &ir_selector));
  int ir_qkv_fused_count = 0;
  for (const auto& node : ir_fused_model.nodes) {
    if (node.name == "fused_qkv_norm_rope") ++ir_qkv_fused_count;
  }
  EXPECT_EQ(ir_qkv_fused_count, 1);
  EXPECT_EQ(ir_fused_model.nodes.size(), 4u);

  std::vector<TensorFloat32> ir_ref_outs(3), ir_fused_outs(3);
  for (int i = 0; i < 3; ++i) {
    ir_ref_outs[i].shape = ir_fused_outs[i].shape =
        BHWC(1, kHeads, 1, kHeadDim);
    ir_ref_outs[i].data.resize(kTotal);
    ir_fused_outs[i].data.resize(kTotal);
  }
  ASSERT_OK(exec_env->ExecuteGpuModel(
      {src_cpu, pos_cpu},
      std::vector<TensorFloat32*>{&ir_ref_outs[0], &ir_ref_outs[1],
                                  &ir_ref_outs[2]},
      &ir_ref_model));
  ASSERT_OK(exec_env->ExecuteGpuModel(
      {src_cpu, pos_cpu},
      std::vector<TensorFloat32*>{&ir_fused_outs[0], &ir_fused_outs[1],
                                  &ir_fused_outs[2]},
      &ir_fused_model));
  for (int i = 0; i < 3; ++i) {
    EXPECT_THAT(ir_fused_outs[i].data,
                Pointwise(FloatNear(1e-2f), ir_ref_outs[i].data));
  }
}

struct ResidualNormValues {
  Value* x_in = nullptr;
  Value* res_in = nullptr;
  Value* res_out = nullptr;
  Value* norm_out = nullptr;
};

// Adds `x_in -> Cast -> RmsNorm -> Cast -> Add(res_in) -> res_out -> Cast ->
// RmsNorm -> Cast -> norm_out` to `graph`.
ResidualNormValues AddPostNormResidualPreNorm(
    GraphFloat32* graph, const BHWC& shape,
    Tensor<Linear, DataType::kFloat32> gamma1,
    Tensor<Linear, DataType::kFloat32> gamma2) {
  ResidualNormValues values;
  values.x_in = AddGraphValue(graph, DataType::kFloat16, shape);
  values.res_in = AddGraphValue(graph, DataType::kFloat16, shape);

  Value* f32_1_in = AddGraphValue(graph, DataType::kFloat32, shape);
  AddUnaryNode(graph, OperationType::kCast, values.x_in, f32_1_in);
  Value* f32_1_out = AddGraphValue(graph, DataType::kFloat32, shape);
  Node* norm1 =
      AddUnaryNode(graph, OperationType::kRmsNorm, f32_1_in, f32_1_out);
  RmsNormAttributes attr1;
  attr1.epsilon = 1e-6f;
  attr1.scale = std::move(gamma1);
  norm1->operation.attributes = std::move(attr1);
  Value* f16_1_out = AddGraphValue(graph, DataType::kFloat16, shape);
  AddUnaryNode(graph, OperationType::kCast, f32_1_out, f16_1_out);

  values.res_out = AddGraphValue(graph, DataType::kFloat16, shape);
  Node* add_node = graph->NewNode();
  add_node->operation.type = ToString(OperationType::kAdd);
  graph->AddConsumer(add_node->id, values.res_in->id);
  graph->AddConsumer(add_node->id, f16_1_out->id);
  graph->SetProducer(add_node->id, values.res_out->id);

  Value* f32_2_in = AddGraphValue(graph, DataType::kFloat32, shape);
  AddUnaryNode(graph, OperationType::kCast, values.res_out, f32_2_in);
  Value* f32_2_out = AddGraphValue(graph, DataType::kFloat32, shape);
  Node* norm2 =
      AddUnaryNode(graph, OperationType::kRmsNorm, f32_2_in, f32_2_out);
  RmsNormAttributes attr2;
  attr2.epsilon = 1e-6f;
  attr2.scale = std::move(gamma2);
  norm2->operation.attributes = std::move(attr2);
  values.norm_out = AddGraphValue(graph, DataType::kFloat16, shape);
  AddUnaryNode(graph, OperationType::kCast, f32_2_out, values.norm_out);
  return values;
}

TEST_F(FusedNormKernelsTest, CoalescedPrefillLinksElementwiseAfterFirstOutput) {
  // ML Drift links a single elementwise consumer of an op's first output into
  // that op, which only works when the op writes that output with `Write`. The
  // residual output is the first output when it is emitted, otherwise the norm
  // output is.
  constexpr int kTokens = 35;
  constexpr int kChannels = 512;
  const BHWC shape(1, 1, kTokens, kChannels);
  for (const bool emit_res_out : {true, false}) {
    SCOPED_TRACE(emit_res_out ? "residual output first" : "norm output first");
    GraphFloat32 graph;
    const ResidualNormValues values = AddPostNormResidualPreNorm(
        &graph, shape, MakeGamma(kChannels, 0.4f), MakeGamma(kChannels, 1.3f));
    Value* abs_out = AddGraphValue(&graph, DataType::kFloat16, shape);
    AddUnaryNode(&graph, OperationType::kAbs,
                 emit_res_out ? values.res_out : values.norm_out, abs_out);

    TensorFloat32 x_cpu;
    x_cpu.shape = shape;
    x_cpu.data = MakePatternData(kTokens * kChannels, 0.7f);
    TensorFloat32 r_cpu;
    r_cpu.shape = shape;
    r_cpu.data = MakePatternData(kTokens * kChannels, 1.9f);
    EXPECT_OK(RunAndCompareGraph(*exec_env, graph, {x_cpu, r_cpu},
                                 /*expected_fused_nodes=*/1, /*tol=*/1e-2f));
  }
}

TEST_F(FusedNormKernelsTest, SkipsFusionForLinearLayoutResidualInput) {
  // A caller can predefine a `(1, 1, 1, C)` graph input with `Layout::kLinear`,
  // which only accepts single-coordinate reads. ML Drift's own Add reads such a
  // tensor, but the fused kernel reads with spatial coordinates, so the chain
  // has to stay on ML Drift's ops.
  constexpr int kChannels = 2048;
  const BHWC shape(1, 1, 1, kChannels);
  GraphFloat32 graph;
  const ResidualNormValues values = AddPostNormResidualPreNorm(
      &graph, shape, MakeGamma(kChannels, 0.4f), MakeGamma(kChannels, 1.3f));

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  create_info.predefined[values.res_in->id] = TensorDescriptor(
      DataType::kFloat16, TensorStorageType::kBuffer, Layout::kLinear);
  const GpuInfo& gpu_info = exec_env->GetGpuInfo();

  GpuModel unfused_model;
  ASSERT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info,
                                        &unfused_model));
  GpuModel model;
  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info, &model,
                                        &selector));
  EXPECT_EQ(model.nodes.size(), unfused_model.nodes.size());
}

// Matches the nodes of a `GpuModel` that contains the fused post-norm +
// residual + pre-norm kernel.
auto ContainsFusedResidualNormNode() {
  return ::testing::Contains(
      ::testing::Field(&::ml_drift::GpuNode::name,
                       ::testing::HasSubstr("fused_post_norm_res_pre_norm")));
}

TEST_F(FusedNormKernelsTest, StopsTrailingQdqAbsorptionAtLinearLayoutOutput) {
  // When a trailing QDQ writes to a predefined `Layout::kLinear` tensor,
  // `AbsorbTrailingCastAndQdqs` stops before that QDQ, so the chain in front of
  // it still fuses and the QDQ stays a separate node. The second consumer of
  // `res_out` makes the residual output the first output, so ML Drift does not
  // link the QDQ into the fused kernel. Only the lowering is checked: ML
  // Drift's own QDQ cannot write a `Layout::kLinear` tensor with spatial
  // coordinates, so neither model produces a valid shader for `qdq_out`.
  constexpr int kChannels = 512;
  const BHWC shape(1, 1, 1, kChannels);
  GraphFloat32 graph;
  const ResidualNormValues values = AddPostNormResidualPreNorm(
      &graph, shape, MakeGamma(kChannels, 0.4f), MakeGamma(kChannels, 1.3f));
  Value* res_abs = AddGraphValue(&graph, DataType::kFloat16, shape);
  AddUnaryNode(&graph, OperationType::kAbs, values.res_out, res_abs);
  Value* qdq_out = AddGraphValue(&graph, DataType::kFloat16, shape);
  Node* qdq_node = AddUnaryNode(&graph, OperationType::kQuantizeAndDequantize,
                                values.norm_out, qdq_out);
  qdq_node->operation.attributes = QuantizeAndDequantizeAttributes{
      .min = -4.0f, .max = 4.0f, .scale = 8.0f / 255.0f};

  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  create_info.predefined[qdq_out->id] = TensorDescriptor(
      DataType::kFloat16, TensorStorageType::kBuffer, Layout::kLinear);
  const GpuInfo& gpu_info = exec_env->GetGpuInfo();

  GpuModel fused_model;
  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info,
                                        &fused_model, &selector));
  EXPECT_THAT(fused_model.nodes, ContainsFusedResidualNormNode());
  EXPECT_THAT(fused_model.nodes,
              ::testing::Contains(::testing::Field(
                  &::ml_drift::GpuNode::name,
                  ::testing::HasSubstr(
                      ToString(OperationType::kQuantizeAndDequantize)))));
}

TEST_F(FusedNormKernelsTest, SkipsFusionWhenFirstOutputLinksIntoLinearLayout) {
  // ML Drift links a chain of single-consumer elementwise ops that follows an
  // op's first output into that op, which then writes the last tensor of the
  // chain. The fused kernel writes with spatial coordinates, which a
  // `Layout::kLinear` tensor does not accept, so such a chain keeps ML Drift's
  // ops.
  enum class Chain { kQdqAfterNorm, kAbsAfterResidual, kAbsQdqAfterNorm };
  constexpr int kChannels = 512;
  const BHWC shape(1, 1, 1, kChannels);
  for (const Chain chain : {Chain::kQdqAfterNorm, Chain::kAbsAfterResidual,
                            Chain::kAbsQdqAfterNorm}) {
    SCOPED_TRACE(static_cast<int>(chain));
    GraphFloat32 graph;
    const ResidualNormValues values = AddPostNormResidualPreNorm(
        &graph, shape, MakeGamma(kChannels, 0.4f), MakeGamma(kChannels, 1.3f));
    Value* linear_out = AddGraphValue(&graph, DataType::kFloat16, shape);
    if (chain == Chain::kAbsAfterResidual) {
      AddUnaryNode(&graph, OperationType::kAbs, values.res_out, linear_out);
    } else {
      Value* qdq_in = values.norm_out;
      if (chain == Chain::kAbsQdqAfterNorm) {
        // The fused kernel does not absorb the Abs, so ML Drift links both
        // the Abs and the QDQ into the op that writes `norm_out`.
        qdq_in = AddGraphValue(&graph, DataType::kFloat16, shape);
        AddUnaryNode(&graph, OperationType::kAbs, values.norm_out, qdq_in);
      }
      Node* qdq_node = AddUnaryNode(
          &graph, OperationType::kQuantizeAndDequantize, qdq_in, linear_out);
      qdq_node->operation.attributes = QuantizeAndDequantizeAttributes{
          .min = -4.0f, .max = 4.0f, .scale = 8.0f / 255.0f};
    }

    CreateGpuModelInfo create_info;
    create_info.precision = CalculationsPrecision::kF32;
    create_info.storage_type = TensorStorageType::kBuffer;
    create_info.predefined[linear_out->id] = TensorDescriptor(
        DataType::kFloat16, TensorStorageType::kBuffer, Layout::kLinear);
    const GpuInfo& gpu_info = exec_env->GetGpuInfo();

    GpuModel unfused_model;
    ASSERT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info,
                                          &unfused_model));
    GpuModel model;
    LiteRtOpSelector selector(&create_info, &gpu_info);
    ASSERT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info, &model,
                                          &selector));
    EXPECT_THAT(model.nodes, ::testing::Not(ContainsFusedResidualNormNode()));
    EXPECT_EQ(model.nodes.size(), unfused_model.nodes.size());
  }
}

}  // namespace
}  // namespace litert::ml_drift
