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

#include "ml_drift_delegate/delegate/composite/fuse_fp32_sin_cos.h"

#include <any>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/ir_model_util.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/custom_transformations.h"
#include "ml_drift_delegate/delegate/composite/fp32_sin_cos_kernel.h"
#include "ml_drift_delegate/delegate/composite/ir/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/delegate_options.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::ConcatAttributes;
using ::ml_drift::ConstTensorAttributes;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GpuApi;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuVendor;
using ::ml_drift::GraphFloat32;
using ::ml_drift::half;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OperationType;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::Tensor;
using ::ml_drift::TensorFloat16;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensor;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pointwise;

GpuInfo MakeTestGpuInfo() {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;
  gpu_info.opencl_info.supports_fp16 = true;
  gpu_info.opencl_info.supports_images = true;
  gpu_info.opencl_info.compute_units_count = 4;
  gpu_info.opencl_info.max_allocation_size = 256 * 1024 * 1024;
  gpu_info.opencl_info.buffer_max_size = 256 * 1024 * 1024;
  gpu_info.opencl_info.image2d_max_width = 16384;
  gpu_info.opencl_info.image2d_max_height = 16384;
  gpu_info.opencl_info.image_buffer_max_size = 65536;
  gpu_info.opencl_info.max_work_group_size_x = 256;
  gpu_info.opencl_info.max_work_group_size_y = 256;
  gpu_info.opencl_info.max_work_group_size_z = 256;
  gpu_info.opencl_info.max_work_group_total_size = 256;
  for (auto type : {DataType::kFloat32, DataType::kFloat16, DataType::kInt32}) {
    gpu_info.opencl_info.supported_images_2d.r_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rg_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rgb_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rgba_layout.insert(type);
  }
  return gpu_info;
}

Value* AddValue(GraphFloat32& graph, DataType type, const BHWC& shape) {
  Value* v = graph.NewValue();
  v->tensor.type = type;
  v->tensor.shape = shape;
  return v;
}

Node* AddUnaryNode(GraphFloat32& graph, OperationType op_type, Value* in,
                   Value* out, std::any attr = {}) {
  Node* n = graph.NewNode();
  n->operation.type = ToString(op_type);
  if (attr.has_value()) n->operation.attributes = std::move(attr);
  graph.AddConsumer(n->id, in->id);
  graph.SetProducer(n->id, out->id);
  return n;
}

ElementwiseAttributes MakeLinearFreqAttr(const std::vector<float>& freq,
                                         bool runtime_is_second = false) {
  ElementwiseAttributes attr;
  Tensor<Linear, DataType::kFloat32> t;
  t.shape = Linear(static_cast<int>(freq.size()));
  t.data = freq;
  attr.param = std::move(t);
  attr.runtime_tensor_is_second = runtime_is_second;
  return attr;
}

void AssertAllGpuInputsDefined(const GpuModel& gpu_model) {
  absl::flat_hash_set<ValueId> defined;
  for (const auto& [in_id, ref_id] : gpu_model.input_ids_and_refs) {
    defined.insert(in_id);
  }
  for (const auto& [const_id, desc] : gpu_model.const_tensors) {
    defined.insert(const_id);
  }
  for (const auto& node : gpu_model.nodes) {
    for (ValueId out_id : node.outputs) {
      defined.insert(out_id);
    }
  }
  for (const auto& node : gpu_model.nodes) {
    for (ValueId in_id : node.inputs) {
      EXPECT_TRUE(defined.contains(in_id))
          << "Node " << node.name << " reads undefined tensor " << in_id;
    }
  }
}

TEST(FuseFp32SinCosTest, FusesGemma4DualLocalAndGlobalBranchesSharingCast) {
  GraphFloat32 graph;
  Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 128, 1));
  Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 128, 1));
  AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);

  // Local branch: MUL(4) -> RESHAPE(1, 128, 1, 4) -> SIN & COS.
  const std::vector<float> local_freq = {1.0f, 0.1f, 0.01f, 0.001f};
  Value* local_mul = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 128, 4));
  AddUnaryNode(graph, OperationType::kMul, pos_f32, local_mul,
               MakeLinearFreqAttr(local_freq));
  Value* local_angle = AddValue(graph, DataType::kFloat32, BHWC(1, 128, 1, 4));
  ReshapeAttributes local_reshape_attr;
  local_reshape_attr.new_shape = BHWC(1, 128, 1, 4);
  AddUnaryNode(graph, OperationType::kReshape, local_mul, local_angle,
               local_reshape_attr);
  Value* local_sin = AddValue(graph, DataType::kFloat32, BHWC(1, 128, 1, 4));
  Value* local_cos = AddValue(graph, DataType::kFloat32, BHWC(1, 128, 1, 4));
  AddUnaryNode(graph, OperationType::kSin, local_angle, local_sin);
  AddUnaryNode(graph, OperationType::kCos, local_angle, local_cos);

  // Global branch: MUL(8, partial RoPE with zeros) -> RESHAPE -> SIN & COS.
  const std::vector<float> global_freq = {1.0f, 1e-3f, 1e-6f, 0.0f,
                                          0.0f, 0.0f,  0.0f,  0.0f};
  Value* global_mul = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 128, 8));
  AddUnaryNode(graph, OperationType::kMul, pos_f32, global_mul,
               MakeLinearFreqAttr(global_freq));
  Value* global_angle = AddValue(graph, DataType::kFloat32, BHWC(1, 128, 1, 8));
  ReshapeAttributes global_reshape_attr;
  global_reshape_attr.new_shape = BHWC(1, 128, 1, 8);
  AddUnaryNode(graph, OperationType::kReshape, global_mul, global_angle,
               global_reshape_attr);
  Value* global_sin = AddValue(graph, DataType::kFloat32, BHWC(1, 128, 1, 8));
  Value* global_cos = AddValue(graph, DataType::kFloat32, BHWC(1, 128, 1, 8));
  AddUnaryNode(graph, OperationType::kSin, global_angle, global_sin);
  AddUnaryNode(graph, OperationType::kCos, global_angle, global_cos);

  ASSERT_OK(FuseFp32SinCos(&graph));

  // All 9 original ops collapse into 2 fused fp32_sin_cos ops.
  const auto nodes = graph.nodes();
  ASSERT_EQ(nodes.size(), 2);
  for (const Node* n : nodes) {
    EXPECT_EQ(n->operation.type, kFp32SinCosType);
    const auto inputs = graph.FindInputs(n->id);
    ASSERT_EQ(inputs.size(), 1);
    EXPECT_EQ(inputs[0]->id, pos_int->id);
    const auto outputs = graph.FindOutputs(n->id);
    ASSERT_EQ(outputs.size(), 2);
  }

  // Verify GraphToGpuModel lowering under FP16 keeps freq constant in FP32.
  const GpuInfo gpu_info = MakeTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;
  LiteRtOpSelector selector(&create_info, &gpu_info);
  GpuModel gpu_model;
  ASSERT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info,
                                        &gpu_model, &selector));
  AssertAllGpuInputsDefined(gpu_model);
  ASSERT_EQ(gpu_model.nodes.size(), 2);
  for (const auto& gpu_node : gpu_model.nodes) {
    ASSERT_EQ(gpu_node.inputs.size(), 2);
    const ValueId freq_id = gpu_node.inputs[1];
    ASSERT_TRUE(gpu_model.const_tensors.contains(freq_id));
    EXPECT_EQ(gpu_model.const_tensors.at(freq_id).GetDataType(),
              DataType::kFloat32);
    ASSERT_EQ(gpu_node.outputs.size(), 2);
    EXPECT_EQ(gpu_model.tensors.at(gpu_node.outputs[0]).GetDataType(),
              DataType::kFloat16);
    EXPECT_EQ(gpu_model.tensors.at(gpu_node.outputs[1]).GetDataType(),
              DataType::kFloat16);
  }
}

TEST(FuseFp32SinCosTest, FusesMtpDrafterReshapeAfterCastAndHfSelfConcat) {
  GraphFloat32 graph;
  // INT32[1] -> CAST -> RESHAPE -> MUL(4) -> CONCAT(x, Copy(x), C) ->
  // DIV(scalar 2.0) -> COS & SIN.
  Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 1, 1));
  Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 1));
  AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
  Value* pos_reshaped = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 1));
  AddUnaryNode(graph, OperationType::kReshape, pos_f32, pos_reshaped);

  const std::vector<float> half_freq = {1.0f, 0.25f, 0.0625f, 0.015625f};
  Value* freqs = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
  AddUnaryNode(graph, OperationType::kMul, pos_reshaped, freqs,
               MakeLinearFreqAttr(half_freq));

  // ModelBuilder inserts a kCopy for duplicate CONCAT inputs in GraphFloat32.
  Value* freqs_copy = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
  AddUnaryNode(graph, OperationType::kCopy, freqs, freqs_copy);

  Value* emb = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 8));
  Node* concat_node = graph.NewNode();
  concat_node->operation.type = ToString(OperationType::kConcat);
  ConcatAttributes cat_attr;
  cat_attr.axis = Axis::kChannels;
  concat_node->operation.attributes = cat_attr;
  graph.AddConsumer(concat_node->id, freqs->id);
  graph.AddConsumer(concat_node->id, freqs_copy->id);
  graph.SetProducer(concat_node->id, emb->id);

  Value* scaled = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 8));
  ElementwiseAttributes div_scale_attr;
  div_scale_attr.param = 2.0f;
  AddUnaryNode(graph, OperationType::kDiv, emb, scaled, div_scale_attr);

  Value* cos_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 8));
  Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 8));
  AddUnaryNode(graph, OperationType::kCos, scaled, cos_out);
  AddUnaryNode(graph, OperationType::kSin, scaled, sin_out);

  ASSERT_OK(FuseFp32SinCos(&graph));

  ASSERT_EQ(graph.nodes().size(), 1);
  const Node* fused = graph.nodes()[0];
  EXPECT_EQ(fused->operation.type, kFp32SinCosType);
  const auto& attr =
      std::any_cast<const Fp32SinCosAttributes&>(fused->operation.attributes);
  EXPECT_TRUE(attr.emit_sin);
  EXPECT_TRUE(attr.emit_cos);
  EXPECT_FALSE(attr.is_div);
  EXPECT_THAT(attr.freq, Pointwise(FloatNear(1e-6f),
                                   {0.5f, 0.125f, 0.03125f, 0.0078125f, 0.5f,
                                    0.125f, 0.03125f, 0.0078125f}));
  // Output 0 is sin, output 1 is cos regardless of original COS/SIN order.
  const auto outputs = graph.FindOutputs(fused->id);
  ASSERT_EQ(outputs.size(), 2);
  EXPECT_EQ(outputs[0]->id, sin_out->id);
  EXPECT_EQ(outputs[1]->id, cos_out->id);
}

TEST(FuseFp32SinCosTest, PreservesCastWhenOtherNonTrigConsumerExists) {
  GraphFloat32 graph;
  Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
  Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
  AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);

  // Unrelated consumer of pos_f32 (e.g. EXP).
  Value* other_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
  AddUnaryNode(graph, OperationType::kExp, pos_f32, other_out);

  // Trig branch (SIN only).
  Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
               MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
  Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kSin, mul_out, sin_out);

  ASSERT_OK(FuseFp32SinCos(&graph));

  // CAST and EXP must remain alive alongside the new fp32_sin_cos node.
  EXPECT_EQ(graph.nodes().size(), 3);
  EXPECT_NE(graph.FindProducer(pos_f32->id), nullptr);
  const Node* sin_prod = graph.FindProducer(sin_out->id);
  ASSERT_NE(sin_prod, nullptr);
  EXPECT_EQ(sin_prod->operation.type, kFp32SinCosType);
  const auto& attr = std::any_cast<const Fp32SinCosAttributes&>(
      sin_prod->operation.attributes);
  EXPECT_TRUE(attr.emit_sin);
  EXPECT_FALSE(attr.emit_cos);
}

TEST(FuseFp32SinCosTest, RejectsNonIntCastAndReversedDivAndZeroDivisor) {
  // 1. Float input to CAST (no integer position).
  {
    GraphFloat32 graph;
    Value* pos_f16 = AddValue(graph, DataType::kFloat16, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_f16, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, mul_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 2. Reversed DIV (`const / pos`, runtime_tensor_is_second == true).
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kDiv, pos_f32, div_out,
                 MakeLinearFreqAttr({1.0f, 2.0f, 4.0f, 8.0f},
                                    /*runtime_is_second=*/true));
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, div_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 3. DIV with zero divisor must not fuse.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kDiv, pos_f32, div_out,
                 MakeLinearFreqAttr({1.0f, 0.0f, 4.0f, 8.0f}));
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, div_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }
}

TEST(FuseFp32SinCosTest, FusesTwoInputConstMulDivPostScaleAndMultipleTrigs) {
  GraphFloat32 graph;
  Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
  Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
  AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);

  // Branch 1: 2-input MUL with explicit FP32 kConst + 2-input DIV scalar const
  // + 2 SIN and 1 COS consumers on the same angle (pair_count == 2).
  Value* freq_val = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
  Node* freq_const = graph.NewNode();
  freq_const->operation.type = ToString(OperationType::kConstant);
  ConstTensorAttributes freq_attr;
  TensorFloat32 freq_t;
  freq_t.shape = BHWC(1, 1, 1, 4);
  freq_t.data = {1.0f, 0.5f, 0.25f, 0.125f};
  freq_attr.tensor = std::move(freq_t);
  freq_const->operation.attributes = std::move(freq_attr);
  graph.SetProducer(freq_const->id, freq_val->id);

  Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  Node* mul_node = graph.NewNode();
  mul_node->operation.type = ToString(OperationType::kMul);
  graph.AddConsumer(mul_node->id, freq_val->id);
  graph.AddConsumer(mul_node->id, pos_f32->id);
  graph.SetProducer(mul_node->id, mul_out->id);

  Value* scale_val = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 1));
  Node* scale_const = graph.NewNode();
  scale_const->operation.type = ToString(OperationType::kConstant);
  ConstTensorAttributes scale_attr;
  TensorFloat32 scale_t;
  scale_t.shape = BHWC(1, 1, 1, 1);
  scale_t.data = {2.0f};
  scale_attr.tensor = std::move(scale_t);
  scale_const->operation.attributes = std::move(scale_attr);
  graph.SetProducer(scale_const->id, scale_val->id);

  Value* scaled = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  Node* div_node = graph.NewNode();
  div_node->operation.type = ToString(OperationType::kDiv);
  graph.AddConsumer(div_node->id, mul_out->id);
  graph.AddConsumer(div_node->id, scale_val->id);
  graph.SetProducer(div_node->id, scaled->id);

  Value* sin_a = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  Value* sin_b = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  Value* cos_a = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kSin, scaled, sin_a);
  AddUnaryNode(graph, OperationType::kSin, scaled, sin_b);
  AddUnaryNode(graph, OperationType::kCos, scaled, cos_a);

  // Branch 2: 2-input MUL with explicit FP16 kConst.
  Value* f16_val = AddValue(graph, DataType::kFloat16, BHWC(1, 1, 1, 4));
  Node* f16_const = graph.NewNode();
  f16_const->operation.type = ToString(OperationType::kConstant);
  ConstTensorAttributes f16_attr;
  TensorFloat16 f16_t;
  f16_t.shape = BHWC(1, 1, 1, 4);
  f16_t.data = {half(1.0f), half(0.5f), half(0.25f), half(0.125f)};
  f16_attr.tensor = std::move(f16_t);
  f16_const->operation.attributes = std::move(f16_attr);
  graph.SetProducer(f16_const->id, f16_val->id);

  Value* mul_f16 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  Node* mul_f16_node = graph.NewNode();
  mul_f16_node->operation.type = ToString(OperationType::kMul);
  graph.AddConsumer(mul_f16_node->id, pos_f32->id);
  graph.AddConsumer(mul_f16_node->id, f16_val->id);
  graph.SetProducer(mul_f16_node->id, mul_f16->id);

  Value* cos_b = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kCos, mul_f16, cos_b);

  ASSERT_OK(FuseFp32SinCos(&graph));

  // Branch 1 pairs (sin_a, cos_a) + (sin_b); Branch 2 emits (cos_b). All
  // intermediate ops and constant producers are pruned.
  EXPECT_EQ(graph.nodes().size(), 3);
  const Node* pair0 = graph.FindProducer(sin_a->id);
  ASSERT_NE(pair0, nullptr);
  EXPECT_EQ(pair0->operation.type, kFp32SinCosType);
  EXPECT_EQ(graph.FindProducer(cos_a->id), pair0);
  const auto& attr0 =
      std::any_cast<const Fp32SinCosAttributes&>(pair0->operation.attributes);
  EXPECT_TRUE(attr0.emit_sin);
  EXPECT_TRUE(attr0.emit_cos);
  EXPECT_THAT(attr0.freq,
              Pointwise(FloatNear(1e-6f), {0.5f, 0.25f, 0.125f, 0.0625f}));

  const Node* pair1 = graph.FindProducer(sin_b->id);
  ASSERT_NE(pair1, nullptr);
  EXPECT_NE(pair1, pair0);
  EXPECT_EQ(pair1->operation.type, kFp32SinCosType);
  const auto& attr1 =
      std::any_cast<const Fp32SinCosAttributes&>(pair1->operation.attributes);
  EXPECT_TRUE(attr1.emit_sin);
  EXPECT_FALSE(attr1.emit_cos);

  const Node* branch2 = graph.FindProducer(cos_b->id);
  ASSERT_NE(branch2, nullptr);
  EXPECT_EQ(branch2->operation.type, kFp32SinCosType);
  const auto& attr2 =
      std::any_cast<const Fp32SinCosAttributes&>(branch2->operation.attributes);
  EXPECT_FALSE(attr2.emit_sin);
  EXPECT_TRUE(attr2.emit_cos);
  EXPECT_THAT(attr2.freq,
              Pointwise(FloatNear(1e-3f), {1.0f, 0.5f, 0.25f, 0.125f}));
}

TEST(FuseFp32SinCosTest, RejectsInvalidShapesFreqsDepthAndPreservesLiveAngle) {
  // 1. Concat of two distinct tensors must not fuse.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* a = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    Value* b = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, a,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, b,
                 MakeLinearFreqAttr({2.0f, 1.0f, 0.5f, 0.25f}));
    Value* cat_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 8));
    Node* cat = graph.NewNode();
    cat->operation.type = ToString(OperationType::kConcat);
    ConcatAttributes cat_attr;
    cat_attr.axis = Axis::kChannels;
    cat->operation.attributes = cat_attr;
    graph.AddConsumer(cat->id, a->id);
    graph.AddConsumer(cat->id, b->id);
    graph.SetProducer(cat->id, cat_out->id);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 8));
    AddUnaryNode(graph, OperationType::kSin, cat_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 2. Reshape changing channels must not fuse.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    Value* reshaped = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 4, 8));
    AddUnaryNode(graph, OperationType::kReshape, mul_out, reshaped);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 4, 8));
    AddUnaryNode(graph, OperationType::kSin, reshaped, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 3. MUL with non-finite frequency (+inf or NaN) must not fuse.
  for (float bad_val : {std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                 MakeLinearFreqAttr({1.0f, bad_val, 0.25f, 0.125f}));
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, mul_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 4. Walk exceeding kMaxWalkSteps (7 reshapes before SIN) must not fuse.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* cur = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, cur,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    for (int i = 0; i < 7; ++i) {
      Value* next = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      AddUnaryNode(graph, OperationType::kReshape, cur, next);
      cur = next;
    }
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, cur, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 5. Angle with another consumer (EXP) fuses SIN while preserving MUL/CAST.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* angle = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, angle,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    Value* exp_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kExp, angle, exp_out);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, angle, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type, kFp32SinCosType);
    EXPECT_NE(graph.FindProducer(angle->id), nullptr);
    EXPECT_NE(graph.FindProducer(pos_f32->id), nullptr);
  }
}

TEST(FuseFp32SinCosIrTest, FusesGemma4DualBranchesAndLowersInIrModel) {
  IrModel model;
  IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 16, 1));
  model.add_input(pos_int->id);

  IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 16, 1));
  IrOp* cast_op = model.add_op();
  cast_op->name = ToString(OperationType::kCast);
  model.AddConsumer(pos_int->id, cast_op->id);
  model.SetProducer(pos_f32->id, cast_op->id);

  // Branch 1: MUL -> RESHAPE -> SIN & COS.
  const std::vector<float> freq1 = {1.0f, 0.1f, 0.01f, 0.001f};
  IrTensor* mul1 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 16, 4));
  IrOp* mul1_op = model.add_op();
  mul1_op->name = ToString(OperationType::kMul);
  mul1_op->attr = MakeLinearFreqAttr(freq1);
  model.AddConsumer(pos_f32->id, mul1_op->id);
  model.SetProducer(mul1->id, mul1_op->id);

  IrTensor* ang1 = model.add_tensor(DataType::kFloat32, BHWC(1, 16, 1, 4));
  IrOp* resh1_op = model.add_op();
  resh1_op->name = ToString(OperationType::kReshape);
  model.AddConsumer(mul1->id, resh1_op->id);
  model.SetProducer(ang1->id, resh1_op->id);

  IrTensor* sin1 = model.add_tensor(DataType::kFloat32, BHWC(1, 16, 1, 4));
  IrOp* sin1_op = model.add_op();
  sin1_op->name = ToString(OperationType::kSin);
  model.AddConsumer(ang1->id, sin1_op->id);
  model.SetProducer(sin1->id, sin1_op->id);

  IrTensor* cos1 = model.add_tensor(DataType::kFloat32, BHWC(1, 16, 1, 4));
  IrOp* cos1_op = model.add_op();
  cos1_op->name = ToString(OperationType::kCos);
  model.AddConsumer(ang1->id, cos1_op->id);
  model.SetProducer(cos1->id, cos1_op->id);

  // Branch 2: DIV(timescale with +inf) -> self-CONCAT(x, x, C) -> COS & SIN.
  const float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> timescale = {1.0f, 100.0f, kInf, kInf};
  IrTensor* div2 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 16, 4));
  IrOp* div2_op = model.add_op();
  div2_op->name = ToString(OperationType::kDiv);
  div2_op->attr = MakeLinearFreqAttr(timescale);
  model.AddConsumer(pos_f32->id, div2_op->id);
  model.SetProducer(div2->id, div2_op->id);

  IrTensor* cat2 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 16, 8));
  IrOp* cat2_op = model.add_op();
  cat2_op->name = ToString(OperationType::kConcat);
  ConcatAttributes cat_attr;
  cat_attr.axis = Axis::kChannels;
  cat2_op->attr = cat_attr;
  model.AddConsumer(div2->id, cat2_op->id);
  model.AddConsumer(div2->id, cat2_op->id);
  model.SetProducer(cat2->id, cat2_op->id);

  IrTensor* cos2 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 16, 8));
  IrOp* cos2_op = model.add_op();
  cos2_op->name = ToString(OperationType::kCos);
  model.AddConsumer(cat2->id, cos2_op->id);
  model.SetProducer(cos2->id, cos2_op->id);

  IrTensor* sin2 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 16, 8));
  IrOp* sin2_op = model.add_op();
  sin2_op->name = ToString(OperationType::kSin);
  model.AddConsumer(cat2->id, sin2_op->id);
  model.SetProducer(sin2->id, sin2_op->id);

  // Downstream consumer after sin1 to verify topological order is preserved.
  IrTensor* neg_out = model.add_tensor(DataType::kFloat32, BHWC(1, 16, 1, 4));
  IrOp* neg_op = model.add_op();
  neg_op->name = ToString(OperationType::kNeg);
  model.AddConsumer(sin1->id, neg_op->id);
  model.SetProducer(neg_out->id, neg_op->id);

  model.add_output(neg_out->id);
  model.add_output(cos1->id);
  model.add_output(sin2->id);
  model.add_output(cos2->id);

  const MlDriftDelegateOptions delegate_options;
  ASSERT_OK(ApplyCustomTransformations(&model, delegate_options));

  // Verify branch 1 fused in place before neg_op.
  const IrOp* fused1 = model.FindProducer(sin1->id);
  ASSERT_NE(fused1, nullptr);
  EXPECT_EQ(fused1->name, kFp32SinCosType);
  EXPECT_LT(fused1->id, neg_op->id);
  EXPECT_EQ(model.FindProducer(cos1->id), fused1);

  // Verify branch 2 fused with tiled DIV timescale.
  const IrOp* fused2 = model.FindProducer(sin2->id);
  ASSERT_NE(fused2, nullptr);
  EXPECT_EQ(fused2->name, kFp32SinCosType);
  EXPECT_EQ(model.FindProducer(cos2->id), fused2);
  const auto& attr2 = std::any_cast<const Fp32SinCosAttributes&>(fused2->attr);
  EXPECT_TRUE(attr2.is_div);
  EXPECT_THAT(attr2.freq,
              ElementsAre(1.0f, 100.0f, kInf, kInf, 1.0f, 100.0f, kInf, kInf));

  // Verify dead CAST/MUL/DIV/RESHAPE/CONCAT ops were pruned without leaking
  // extra outputs.
  EXPECT_EQ(model.outputs().size(), 4);
  int live_ops = 0;
  for (const auto& op : model.ops()) {
    if (op != nullptr) ++live_ops;
  }
  EXPECT_EQ(live_ops, 3);  // fused1, fused2, neg_op.

  // Lower through IrModelToGpuModel under FP16 and verify all inputs defined.
  const GpuInfo gpu_info = MakeTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;
  ir::LiteRtOpSelector selector(&create_info, &gpu_info);
  GpuModel gpu_model;
  ASSERT_OK(::ml_drift::ir::IrModelToGpuModel(model, create_info, gpu_info,
                                              &gpu_model, &selector));
  AssertAllGpuInputsDefined(gpu_model);
}

TEST(FuseFp32SinCosIrTest,
     FusesTwoInputConstPostScaleAndMultipleConsumersInIrModel) {
  IrModel model;
  IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
  model.add_input(pos_int->id);

  IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
  IrOp* cast_op = model.add_op();
  cast_op->name = ToString(OperationType::kCast);
  model.AddConsumer(pos_int->id, cast_op->id);
  model.SetProducer(pos_f32->id, cast_op->id);

  // 2-input MUL with explicit FP16 kConst + 2-input DIV scalar post-scale.
  IrTensor* f16_const_t =
      model.add_tensor(DataType::kFloat16, BHWC(1, 1, 1, 4));
  IrOp* f16_const_op = model.add_op();
  f16_const_op->name = ToString(OperationType::kConstant);
  ConstTensorAttributes f16_attr;
  TensorFloat16 f16_data;
  f16_data.shape = BHWC(1, 1, 1, 4);
  f16_data.data = {half(1.0f), half(0.5f), half(0.25f), half(0.125f)};
  f16_attr.tensor = std::move(f16_data);
  f16_const_op->attr = std::move(f16_attr);
  model.SetProducer(f16_const_t->id, f16_const_op->id);

  IrTensor* mul_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
  IrOp* mul_op = model.add_op();
  mul_op->name = ToString(OperationType::kMul);
  model.AddConsumer(pos_f32->id, mul_op->id);
  model.AddConsumer(f16_const_t->id, mul_op->id);
  model.SetProducer(mul_t->id, mul_op->id);

  IrTensor* scale_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 1));
  IrOp* scale_op = model.add_op();
  scale_op->name = ToString(OperationType::kConstant);
  ConstTensorAttributes scale_attr;
  TensorFloat32 scale_data;
  scale_data.shape = BHWC(1, 1, 1, 1);
  scale_data.data = {2.0f};
  scale_attr.tensor = std::move(scale_data);
  scale_op->attr = std::move(scale_attr);
  model.SetProducer(scale_t->id, scale_op->id);

  IrTensor* scaled_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
  IrOp* div_op = model.add_op();
  div_op->name = ToString(OperationType::kDiv);
  model.AddConsumer(mul_t->id, div_op->id);
  model.AddConsumer(scale_t->id, div_op->id);
  model.SetProducer(scaled_t->id, div_op->id);

  // Two SIN consumers and one COS consumer on the same angle (pair_count == 2).
  IrTensor* sin_a = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
  IrOp* sin_a_op = model.add_op();
  sin_a_op->name = ToString(OperationType::kSin);
  model.AddConsumer(scaled_t->id, sin_a_op->id);
  model.SetProducer(sin_a->id, sin_a_op->id);

  IrTensor* sin_b = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
  IrOp* sin_b_op = model.add_op();
  sin_b_op->name = ToString(OperationType::kSin);
  model.AddConsumer(scaled_t->id, sin_b_op->id);
  model.SetProducer(sin_b->id, sin_b_op->id);

  IrTensor* cos_a = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
  IrOp* cos_a_op = model.add_op();
  cos_a_op->name = ToString(OperationType::kCos);
  model.AddConsumer(scaled_t->id, cos_a_op->id);
  model.SetProducer(cos_a->id, cos_a_op->id);

  model.add_output(sin_a->id);
  model.add_output(sin_b->id);
  model.add_output(cos_a->id);

  ASSERT_OK(ir::FuseFp32SinCos(&model));

  const IrOp* pair0 = model.FindProducer(sin_a->id);
  ASSERT_NE(pair0, nullptr);
  EXPECT_EQ(pair0->name, kFp32SinCosType);
  EXPECT_EQ(model.FindProducer(cos_a->id), pair0);
  const auto& attr0 = std::any_cast<const Fp32SinCosAttributes&>(pair0->attr);
  EXPECT_TRUE(attr0.emit_sin);
  EXPECT_TRUE(attr0.emit_cos);
  EXPECT_THAT(attr0.freq,
              Pointwise(FloatNear(1e-3f), {0.5f, 0.25f, 0.125f, 0.0625f}));

  const IrOp* pair1 = model.FindProducer(sin_b->id);
  ASSERT_NE(pair1, nullptr);
  EXPECT_NE(pair1, pair0);
  EXPECT_EQ(pair1->name, kFp32SinCosType);
  const auto& attr1 = std::any_cast<const Fp32SinCosAttributes&>(pair1->attr);
  EXPECT_TRUE(attr1.emit_sin);
  EXPECT_FALSE(attr1.emit_cos);

  int live_ops = 0;
  for (const auto& op : model.ops()) {
    if (op != nullptr) ++live_ops;
  }
  EXPECT_EQ(live_ops, 2);

  const GpuInfo gpu_info = MakeTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;
  ir::LiteRtOpSelector selector(&create_info, &gpu_info);
  GpuModel gpu_model;
  ASSERT_OK(::ml_drift::ir::IrModelToGpuModel(model, create_info, gpu_info,
                                              &gpu_model, &selector));
  AssertAllGpuInputsDefined(gpu_model);
}

TEST(FuseFp32SinCosIrTest, RejectsInvalidPatternsAndPreservesGraphOutputAngle) {
  // 1. Float input to CAST must not fuse.
  {
    IrModel model;
    IrTensor* pos_f16 = model.add_tensor(DataType::kFloat16, BHWC(1, 1, 8, 1));
    model.add_input(pos_f16->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_f16->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);
    IrTensor* mul_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_op = model.add_op();
    mul_op->name = ToString(OperationType::kMul);
    mul_op->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_op->id);
    model.SetProducer(mul_t->id, mul_op->id);
    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(mul_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    EXPECT_EQ(model.FindProducer(sin_t->id)->name,
              ToString(OperationType::kSin));
  }

  // 2. Reversed DIV (`const / pos`) and zero divisor must not fuse.
  for (bool reversed : {true, false}) {
    IrModel model;
    IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    model.add_input(pos_int->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);
    IrTensor* div_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* div_op = model.add_op();
    div_op->name = ToString(OperationType::kDiv);
    div_op->attr = reversed ? MakeLinearFreqAttr({1.0f, 2.0f, 4.0f, 8.0f},
                                                 /*runtime_is_second=*/true)
                            : MakeLinearFreqAttr({1.0f, 0.0f, 4.0f, 8.0f});
    model.AddConsumer(pos_f32->id, div_op->id);
    model.SetProducer(div_t->id, div_op->id);
    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(div_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    EXPECT_EQ(model.FindProducer(sin_t->id)->name,
              ToString(OperationType::kSin));
  }

  // 3. Concat of distinct tensors and reshape changing C must not fuse.
  {
    IrModel model;
    IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    model.add_input(pos_int->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);
    IrTensor* a = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_a = model.add_op();
    mul_a->name = ToString(OperationType::kMul);
    mul_a->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_a->id);
    model.SetProducer(a->id, mul_a->id);
    IrTensor* b = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_b = model.add_op();
    mul_b->name = ToString(OperationType::kMul);
    mul_b->attr = MakeLinearFreqAttr({2.0f, 1.0f, 0.5f, 0.25f});
    model.AddConsumer(pos_f32->id, mul_b->id);
    model.SetProducer(b->id, mul_b->id);

    IrTensor* cat_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 8));
    IrOp* cat_op = model.add_op();
    cat_op->name = ToString(OperationType::kConcat);
    ConcatAttributes cat_attr;
    cat_attr.axis = Axis::kChannels;
    cat_op->attr = cat_attr;
    model.AddConsumer(a->id, cat_op->id);
    model.AddConsumer(b->id, cat_op->id);
    model.SetProducer(cat_t->id, cat_op->id);
    IrTensor* sin_cat = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 8));
    IrOp* sin_cat_op = model.add_op();
    sin_cat_op->name = ToString(OperationType::kSin);
    model.AddConsumer(cat_t->id, sin_cat_op->id);
    model.SetProducer(sin_cat->id, sin_cat_op->id);

    IrTensor* resh_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 4, 8));
    IrOp* resh_op = model.add_op();
    resh_op->name = ToString(OperationType::kReshape);
    model.AddConsumer(a->id, resh_op->id);
    model.SetProducer(resh_t->id, resh_op->id);
    IrTensor* sin_resh = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 4, 8));
    IrOp* sin_resh_op = model.add_op();
    sin_resh_op->name = ToString(OperationType::kSin);
    model.AddConsumer(resh_t->id, sin_resh_op->id);
    model.SetProducer(sin_resh->id, sin_resh_op->id);

    model.add_output(sin_cat->id);
    model.add_output(sin_resh->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    EXPECT_EQ(model.FindProducer(sin_cat->id)->name,
              ToString(OperationType::kSin));
    EXPECT_EQ(model.FindProducer(sin_resh->id)->name,
              ToString(OperationType::kSin));
  }

  // 4. Angle that is a graph output fuses SIN while keeping MUL/CAST alive.
  {
    IrModel model;
    IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    model.add_input(pos_int->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);
    IrTensor* angle = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_op = model.add_op();
    mul_op->name = ToString(OperationType::kMul);
    mul_op->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_op->id);
    model.SetProducer(angle->id, mul_op->id);
    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(angle->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(angle->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    EXPECT_EQ(model.FindProducer(sin_t->id)->name, kFp32SinCosType);
    EXPECT_NE(model.FindProducer(angle->id), nullptr);
    EXPECT_NE(model.FindProducer(pos_f32->id), nullptr);
  }
}

TEST(FuseFp32SinCosTest, RejectsReversedDivAndNonChannelSelfConcat) {
  // 1. 1-input reversed scalar post-scale DIV (`scalar / angle`).
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    ElementwiseAttributes rev_post_div;
    rev_post_div.param = 2.0f;
    rev_post_div.runtime_tensor_is_second = true;
    Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kDiv, mul_out, div_out, rev_post_div);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, div_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 2. 2-input reversed DIV: const at input 0 (`const / pos`) and
  //    `runtime_tensor_is_second == true` (swapped operands) for primary scale
  //    and post-scale.
  for (bool swapped_attr : {false, true}) {
    // Primary scale 2-input DIV.
    {
      GraphFloat32 graph;
      Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
      Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
      AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
      Value* freq_val = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 4));
      Node* freq_const = graph.NewNode();
      freq_const->operation.type = ToString(OperationType::kConstant);
      ConstTensorAttributes freq_attr;
      TensorFloat32 freq_t;
      freq_t.shape = BHWC(1, 1, 1, 4);
      freq_t.data = {1.0f, 2.0f, 4.0f, 8.0f};
      freq_attr.tensor = std::move(freq_t);
      freq_const->operation.attributes = std::move(freq_attr);
      graph.SetProducer(freq_const->id, freq_val->id);

      Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      Node* div_node = graph.NewNode();
      div_node->operation.type = ToString(OperationType::kDiv);
      if (swapped_attr) {
        ElementwiseAttributes ew;
        ew.runtime_tensor_is_second = true;
        div_node->operation.attributes = ew;
        graph.AddConsumer(div_node->id, pos_f32->id);
        graph.AddConsumer(div_node->id, freq_val->id);
      } else {
        graph.AddConsumer(div_node->id, freq_val->id);
        graph.AddConsumer(div_node->id, pos_f32->id);
      }
      graph.SetProducer(div_node->id, div_out->id);
      Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      AddUnaryNode(graph, OperationType::kSin, div_out, sin_out);

      ASSERT_OK(FuseFp32SinCos(&graph));
      EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
                ToString(OperationType::kSin));
    }
    // Post-scale 2-input DIV.
    {
      GraphFloat32 graph;
      Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
      Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
      AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
      Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                   MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
      Value* scale_val = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 1, 1));
      Node* scale_const = graph.NewNode();
      scale_const->operation.type = ToString(OperationType::kConstant);
      ConstTensorAttributes scale_attr;
      TensorFloat32 scale_t;
      scale_t.shape = BHWC(1, 1, 1, 1);
      scale_t.data = {3.0f};
      scale_attr.tensor = std::move(scale_t);
      scale_const->operation.attributes = std::move(scale_attr);
      graph.SetProducer(scale_const->id, scale_val->id);

      Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      Node* div_node = graph.NewNode();
      div_node->operation.type = ToString(OperationType::kDiv);
      if (swapped_attr) {
        ElementwiseAttributes ew;
        ew.runtime_tensor_is_second = true;
        div_node->operation.attributes = ew;
        graph.AddConsumer(div_node->id, mul_out->id);
        graph.AddConsumer(div_node->id, scale_val->id);
      } else {
        graph.AddConsumer(div_node->id, scale_val->id);
        graph.AddConsumer(div_node->id, mul_out->id);
      }
      graph.SetProducer(div_node->id, div_out->id);
      Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      AddUnaryNode(graph, OperationType::kSin, div_out, sin_out);

      ASSERT_OK(FuseFp32SinCos(&graph));
      EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
                ToString(OperationType::kSin));
    }
  }

  // 3. Self-CONCAT along a non-channel axis (Axis::kWidth) must not fuse.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 4, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 4, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 4, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    Value* mul_copy = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 4, 4));
    AddUnaryNode(graph, OperationType::kCopy, mul_out, mul_copy);
    Value* cat_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    Node* cat = graph.NewNode();
    cat->operation.type = ToString(OperationType::kConcat);
    ConcatAttributes cat_attr;
    cat_attr.axis = Axis::kWidth;
    cat->operation.attributes = cat_attr;
    graph.AddConsumer(cat->id, mul_out->id);
    graph.AddConsumer(cat->id, mul_copy->id);
    graph.SetProducer(cat->id, cat_out->id);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, cat_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }
}

TEST(FuseFp32SinCosTest,
     PrimaryDivWithPostScaleDoublePrecisionAndPreCastReshape) {
  GraphFloat32 graph;
  const float kInf = std::numeric_limits<float>::infinity();
  // Pre-CAST RESHAPE (e.g. HF v5 `position_ids[..., None].float()`).
  Value* pos_raw = AddValue(graph, DataType::kInt32, BHWC(8, 1, 1, 1));
  Value* pos_reshaped = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
  AddUnaryNode(graph, OperationType::kReshape, pos_raw, pos_reshaped);
  Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
  AddUnaryNode(graph, OperationType::kCast, pos_reshaped, pos_f32);

  // Primary DIV by timescale (including +inf) -> DIV by non-power-of-2 scalar
  // 3.0f -> MUL by 2.0f -> SIN.
  Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kDiv, pos_f32, div_out,
               MakeLinearFreqAttr({1.0f, 10.0f, 100.0f, kInf}));
  ElementwiseAttributes div_3;
  div_3.param = 3.0f;
  Value* scaled1 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kDiv, div_out, scaled1, div_3);
  ElementwiseAttributes mul_2;
  mul_2.param = 2.0f;
  Value* scaled2 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kMul, scaled1, scaled2, mul_2);
  Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
  AddUnaryNode(graph, OperationType::kSin, scaled2, sin_out);

  ASSERT_OK(FuseFp32SinCos(&graph));
  // Pre-CAST RESHAPE, CAST, DIV, DIV(3), MUL(2), SIN all collapse into 1 node.
  ASSERT_EQ(graph.nodes().size(), 1);
  const Node* fused = graph.nodes()[0];
  EXPECT_EQ(fused->operation.type, kFp32SinCosType);
  EXPECT_EQ(graph.FindInputs(fused->id)[0]->id, pos_raw->id);
  const auto& attr =
      std::any_cast<const Fp32SinCosAttributes&>(fused->operation.attributes);
  EXPECT_TRUE(attr.is_div);
  // (v / (2.0 / 3.0)) == v * 1.5 exactly in double before narrowing.
  EXPECT_EQ(attr.freq[0], 1.5f);
  EXPECT_EQ(attr.freq[1], 15.0f);
  EXPECT_EQ(attr.freq[2], 150.0f);
  EXPECT_TRUE(std::isinf(attr.freq[3]));
}

TEST(FuseFp32SinCosIrTest, ReversedDivPreCastReshapeAndLayoutGating) {
  // 1. 2-input swapped DIV (`runtime_tensor_is_second == true`) rejected in IR.
  {
    IrModel model;
    IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    model.add_input(pos_int->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);

    IrTensor* freq_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 4));
    IrOp* freq_const = model.add_op();
    freq_const->name = ToString(OperationType::kConstant);
    ConstTensorAttributes c_attr;
    TensorFloat32 t;
    t.shape = BHWC(1, 1, 1, 4);
    t.data = {1.0f, 2.0f, 4.0f, 8.0f};
    c_attr.tensor = std::move(t);
    freq_const->attr = std::move(c_attr);
    model.SetProducer(freq_t->id, freq_const->id);

    IrTensor* div_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* div_op = model.add_op();
    div_op->name = ToString(OperationType::kDiv);
    ElementwiseAttributes ew;
    ew.runtime_tensor_is_second = true;
    div_op->attr = ew;
    model.AddConsumer(pos_f32->id, div_op->id);
    model.AddConsumer(freq_t->id, div_op->id);
    model.SetProducer(div_t->id, div_op->id);

    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(div_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    EXPECT_EQ(model.FindProducer(sin_t->id)->name,
              ToString(OperationType::kSin));
  }

  // 2. Unsupported pos/dst layouts (Layout::kHW, Layout::kLinear with b > 1)
  //    and 5D (d > 1) tensors are skipped cleanly before IrModelToGpuModel.
  auto run_ir_layout_case = [](::ml_drift::Layout pos_layout, BHWC pos_shape,
                               ::ml_drift::Layout dst_layout, BHWC dst_shape,
                               int depth = 1) {
    IrModel model;
    IrTensor* pos_int = model.add_tensor(DataType::kInt32, pos_shape);
    pos_int->desc.SetLayout(pos_layout);
    if (depth > 1) {
      pos_int->desc.SetBHWDCShape(::ml_drift::BHWDC(
          pos_shape.b, pos_shape.h, pos_shape.w, depth, pos_shape.c));
    }
    model.add_input(pos_int->id);

    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, pos_shape);
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);

    IrTensor* mul_t = model.add_tensor(DataType::kFloat32, dst_shape);
    IrOp* mul_op = model.add_op();
    mul_op->name = ToString(OperationType::kMul);
    mul_op->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_op->id);
    model.SetProducer(mul_t->id, mul_op->id);

    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, dst_shape);
    sin_t->desc.SetLayout(dst_layout);
    if (depth > 1) {
      sin_t->desc.SetBHWDCShape(::ml_drift::BHWDC(
          dst_shape.b, dst_shape.h, dst_shape.w, depth, dst_shape.c));
    }
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(mul_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    EXPECT_EQ(model.FindProducer(sin_t->id)->name,
              ToString(OperationType::kSin));
  };

  run_ir_layout_case(::ml_drift::Layout::kHW, BHWC(1, 1, 8, 1),
                     ::ml_drift::Layout::kHWC, BHWC(1, 1, 8, 4));
  run_ir_layout_case(::ml_drift::Layout::kHWC, BHWC(1, 1, 8, 1),
                     ::ml_drift::Layout::kHW, BHWC(1, 1, 8, 4));
  run_ir_layout_case(::ml_drift::Layout::kLinear, BHWC(2, 1, 1, 4),
                     ::ml_drift::Layout::kHWC, BHWC(1, 1, 8, 4));
  run_ir_layout_case(::ml_drift::Layout::kHWC, BHWC(1, 1, 8, 1),
                     ::ml_drift::Layout::kHWC, BHWC(1, 1, 8, 4), /*depth=*/2);

  // 3. Mismatched sin/cos layouts (kHWC vs kBHWC) are not paired into one op.
  {
    IrModel model;
    IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    model.add_input(pos_int->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);

    IrTensor* mul_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_op = model.add_op();
    mul_op->name = ToString(OperationType::kMul);
    mul_op->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_op->id);
    model.SetProducer(mul_t->id, mul_op->id);

    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    sin_t->desc.SetLayout(::ml_drift::Layout::kHWC);
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(mul_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);

    IrTensor* cos_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    cos_t->desc.SetLayout(::ml_drift::Layout::kBHWC);
    IrOp* cos_op = model.add_op();
    cos_op->name = ToString(OperationType::kCos);
    model.AddConsumer(mul_t->id, cos_op->id);
    model.SetProducer(cos_t->id, cos_op->id);

    model.add_output(sin_t->id);
    model.add_output(cos_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    const IrOp* sin_prod = model.FindProducer(sin_t->id);
    const IrOp* cos_prod = model.FindProducer(cos_t->id);
    ASSERT_NE(sin_prod, nullptr);
    ASSERT_NE(cos_prod, nullptr);
    EXPECT_EQ(sin_prod->name, kFp32SinCosType);
    EXPECT_EQ(cos_prod->name, kFp32SinCosType);
    EXPECT_NE(sin_prod->id, cos_prod->id);
  }

  // 4. Pre-CAST RESHAPE in IR peels when input layout is supported and stops
  //    at the last supported layout otherwise.
  {
    IrModel model;
    IrTensor* pos_raw = model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 8));
    pos_raw->desc.SetLayout(::ml_drift::Layout::kLinear);
    model.add_input(pos_raw->id);
    IrTensor* pos_res = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    IrOp* res_op = model.add_op();
    res_op->name = ToString(OperationType::kReshape);
    model.AddConsumer(pos_raw->id, res_op->id);
    model.SetProducer(pos_res->id, res_op->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_res->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);
    IrTensor* mul_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_op = model.add_op();
    mul_op->name = ToString(OperationType::kMul);
    mul_op->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_op->id);
    model.SetProducer(mul_t->id, mul_op->id);
    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(mul_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    const IrOp* sin_prod = model.FindProducer(sin_t->id);
    ASSERT_NE(sin_prod, nullptr);
    EXPECT_EQ(sin_prod->name, kFp32SinCosType);
    ASSERT_EQ(sin_prod->inputs.size(), 1);
    EXPECT_EQ(sin_prod->inputs[0], pos_raw->id);
  }
  {
    IrModel model;
    IrTensor* pos_hw = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    pos_hw->desc.SetLayout(::ml_drift::Layout::kHW);
    model.add_input(pos_hw->id);
    IrTensor* pos_hwc = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    pos_hwc->desc.SetLayout(::ml_drift::Layout::kHWC);
    IrOp* res_op = model.add_op();
    res_op->name = ToString(OperationType::kReshape);
    model.AddConsumer(pos_hw->id, res_op->id);
    model.SetProducer(pos_hwc->id, res_op->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_hwc->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);
    IrTensor* mul_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_op = model.add_op();
    mul_op->name = ToString(OperationType::kMul);
    mul_op->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_op->id);
    model.SetProducer(mul_t->id, mul_op->id);
    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(mul_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    const IrOp* sin_prod = model.FindProducer(sin_t->id);
    ASSERT_NE(sin_prod, nullptr);
    EXPECT_EQ(sin_prod->name, kFp32SinCosType);
    ASSERT_EQ(sin_prod->inputs.size(), 1);
    EXPECT_EQ(sin_prod->inputs[0], pos_hwc->id);
  }
}

TEST(FuseFp32SinCosTest,
     RejectsOverflowingDivReciprocalsNegativeDimsAndPostScaleOverflow) {
  const float kInf = std::numeric_limits<float>::infinity();

  // 1. DIV with subnormal divisor whose FP32 reciprocal overflows (standalone
  //    and mixed with +inf) must not fuse in GraphFloat32 or IrModel.
  for (const std::vector<float>& bad_div : {
           std::vector<float>{1.0f, 1e-40f, 2.0f, 4.0f},
           std::vector<float>{1.0f, 1e-40f, kInf, 4.0f},
       }) {
    {
      GraphFloat32 graph;
      Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
      Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
      AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
      Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      AddUnaryNode(graph, OperationType::kDiv, pos_f32, div_out,
                   MakeLinearFreqAttr(bad_div));
      Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
      AddUnaryNode(graph, OperationType::kSin, div_out, sin_out);

      ASSERT_OK(FuseFp32SinCos(&graph));
      EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
                ToString(OperationType::kSin));
    }
    {
      IrModel model;
      IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
      model.add_input(pos_int->id);
      IrTensor* pos_f32 =
          model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
      IrOp* cast_op = model.add_op();
      cast_op->name = ToString(OperationType::kCast);
      model.AddConsumer(pos_int->id, cast_op->id);
      model.SetProducer(pos_f32->id, cast_op->id);
      IrTensor* div_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
      IrOp* div_op = model.add_op();
      div_op->name = ToString(OperationType::kDiv);
      div_op->attr = MakeLinearFreqAttr(bad_div);
      model.AddConsumer(pos_f32->id, div_op->id);
      model.SetProducer(div_t->id, div_op->id);
      IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
      IrOp* sin_op = model.add_op();
      sin_op->name = ToString(OperationType::kSin);
      model.AddConsumer(div_t->id, sin_op->id);
      model.SetProducer(sin_t->id, sin_op->id);
      model.add_output(sin_t->id);

      ASSERT_OK(ir::FuseFp32SinCos(&model));
      EXPECT_EQ(model.FindProducer(sin_t->id)->name,
                ToString(OperationType::kSin));
    }
  }

  // 2. Paired negative dimensions with positive product (e.g. b=-1, h=-1)
  //    must be rejected in GraphFloat32 before kernel lowering.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(-1, -1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(-1, -1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(-1, -1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(-1, -1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, mul_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }

  // 3. Post-scale overflowing MUL freq to +inf or underflowing DIV divisor to
  //    a subnormal with overflowing FP32 reciprocal must not fuse.
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out,
                 MakeLinearFreqAttr({1e30f, 1.0f, 0.5f, 0.25f}));
    ElementwiseAttributes scale_attr;
    scale_attr.param = 1e15f;
    Value* scaled = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, mul_out, scaled, scale_attr);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, scaled, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }
  {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* div_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kDiv, pos_f32, div_out,
                 MakeLinearFreqAttr({1e-30f, 1.0f, 10.0f, kInf}));
    ElementwiseAttributes scale_attr;
    scale_attr.param = 1e10f;
    Value* scaled = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, div_out, scaled, scale_attr);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, scaled, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    EXPECT_EQ(graph.FindProducer(sin_out->id)->operation.type,
              ToString(OperationType::kSin));
  }
}

TEST(FuseFp32SinCosTest,
     FusesBhwcBhwdcScalarAndBroadcastFreqsAndAlternateIntDtypes) {
  // 1. Tensor<BHWC, kFloat32>, Tensor<BHWDC, kFloat32>, length-1 broadcast
  //    Linear, and scalar primary freq across uint32/int16/uint16 positions.
  auto make_bhwc_attr = [](const std::vector<float>& freq) {
    ElementwiseAttributes attr;
    TensorFloat32 t;
    t.shape = BHWC(1, 1, 1, static_cast<int>(freq.size()));
    t.data = freq;
    attr.param = std::move(t);
    return attr;
  };
  auto make_bhwdc_attr = [](const std::vector<float>& freq) {
    ElementwiseAttributes attr;
    Tensor<::ml_drift::BHWDC, DataType::kFloat32> t;
    t.shape = ::ml_drift::BHWDC(1, 1, 1, 1, static_cast<int>(freq.size()));
    t.data = freq;
    attr.param = std::move(t);
    return attr;
  };
  ElementwiseAttributes scalar_attr;
  scalar_attr.param = 0.25f;

  struct Case {
    DataType pos_dtype;
    ElementwiseAttributes mul_attr;
    std::vector<float> expected_freq;
  };
  const std::vector<Case> cases = {
      {DataType::kUint32,
       make_bhwc_attr({1.0f, 0.5f, 0.25f, 0.125f}),
       {1.0f, 0.5f, 0.25f, 0.125f}},
      {DataType::kInt16,
       make_bhwdc_attr({0.5f, 0.25f, 0.125f, 0.0625f}),
       {0.5f, 0.25f, 0.125f, 0.0625f}},
      {DataType::kUint16, MakeLinearFreqAttr({0.5f}), {0.5f, 0.5f, 0.5f, 0.5f}},
      {DataType::kInt32, scalar_attr, {0.25f, 0.25f, 0.25f, 0.25f}},
  };
  for (const Case& tc : cases) {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, tc.pos_dtype, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* mul_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, mul_out, tc.mul_attr);
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, mul_out, sin_out);

    ASSERT_OK(FuseFp32SinCos(&graph));
    const Node* fused = graph.FindProducer(sin_out->id);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->operation.type, kFp32SinCosType);
    const auto& attr =
        std::any_cast<const Fp32SinCosAttributes&>(fused->operation.attributes);
    EXPECT_THAT(attr.freq, Pointwise(FloatNear(1e-6f), tc.expected_freq));
  }

  // 2. IrModel primary DIV + scalar post-scale in double precision.
  {
    IrModel model;
    const float kInf = std::numeric_limits<float>::infinity();
    IrTensor* pos_int = model.add_tensor(DataType::kUint32, BHWC(1, 1, 8, 1));
    model.add_input(pos_int->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);

    IrTensor* div_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* div_op = model.add_op();
    div_op->name = ToString(OperationType::kDiv);
    div_op->attr = MakeLinearFreqAttr({1.0f, 10.0f, 100.0f, kInf});
    model.AddConsumer(pos_f32->id, div_op->id);
    model.SetProducer(div_t->id, div_op->id);

    IrTensor* scaled_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* div_s = model.add_op();
    div_s->name = ToString(OperationType::kDiv);
    ElementwiseAttributes div_3;
    div_3.param = 3.0f;
    div_s->attr = div_3;
    model.AddConsumer(div_t->id, div_s->id);
    model.SetProducer(scaled_t->id, div_s->id);

    IrTensor* sin_t = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(scaled_t->id, sin_op->id);
    model.SetProducer(sin_t->id, sin_op->id);
    model.add_output(sin_t->id);

    ASSERT_OK(ir::FuseFp32SinCos(&model));
    const IrOp* fused = model.FindProducer(sin_t->id);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->name, kFp32SinCosType);
    const auto& attr = std::any_cast<const Fp32SinCosAttributes&>(fused->attr);
    EXPECT_TRUE(attr.is_div);
    EXPECT_EQ(attr.freq[0], 3.0f);
    EXPECT_EQ(attr.freq[1], 30.0f);
    EXPECT_EQ(attr.freq[2], 300.0f);
    EXPECT_TRUE(std::isinf(attr.freq[3]));
  }
}

TEST(FuseFp32SinCosTest,
     LowersNativeTrigOnlyOnAdrenoOpenClAndPreciseTrigOnMetal) {
  auto make_gpu_info = [](GpuApi api, GpuVendor vendor) {
    GpuInfo info = MakeTestGpuInfo();
    info.gpu_api = api;
    info.vendor = vendor;
    if (api == GpuApi::kMetal) {
      info.metal_info.buffer_max_size = 256 * 1024 * 1024;
      info.metal_info.max_work_group_size_x = 256;
      info.metal_info.max_work_group_size_y = 256;
      info.metal_info.max_work_group_size_z = 256;
    } else if (api == GpuApi::kWebGpu) {
      info.webgpu_info.supports_fp16 = true;
    } else if (api == GpuApi::kVulkan) {
      info.vulkan_info.max_storage_buffer_range = 256 * 1024 * 1024;
      info.vulkan_info.max_per_stage_descriptor_storage_buffers = 16;
      info.vulkan_info.max_compute_work_group_size_x = 256;
      info.vulkan_info.max_compute_work_group_size_y = 256;
      info.vulkan_info.max_compute_work_group_size_z = 256;
      info.vulkan_info.max_compute_work_group_invocations = 256;
    }
    return info;
  };

  auto lower_gf32_code = [](const GpuInfo& gpu_info) -> std::string {
    GraphFloat32 graph;
    Value* pos_int = AddValue(graph, DataType::kInt32, BHWC(1, 1, 8, 1));
    Value* pos_f32 = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 1));
    AddUnaryNode(graph, OperationType::kCast, pos_int, pos_f32);
    Value* angle = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kMul, pos_f32, angle,
                 MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f}));
    Value* sin_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    Value* cos_out = AddValue(graph, DataType::kFloat32, BHWC(1, 1, 8, 4));
    AddUnaryNode(graph, OperationType::kSin, angle, sin_out);
    AddUnaryNode(graph, OperationType::kCos, angle, cos_out);

    EXPECT_OK(FuseFp32SinCos(&graph));
    CreateGpuModelInfo create_info;
    create_info.precision = CalculationsPrecision::kF16;
    create_info.storage_type = TensorStorageType::kBuffer;
    LiteRtOpSelector selector(&create_info, &gpu_info);
    GpuModel gpu_model;
    EXPECT_OK(::ml_drift::GraphToGpuModel(graph, create_info, gpu_info,
                                          &gpu_model, &selector));
    if (gpu_model.nodes.size() != 1 || !gpu_model.nodes[0].gpu_operation) {
      ADD_FAILURE() << "Expected 1 lowered GraphFloat32 GPU node with a "
                       "non-null operation, got "
                    << gpu_model.nodes.size();
      return "";
    }
    return gpu_model.nodes[0].gpu_operation->code_;
  };

  auto lower_ir_code = [](const GpuInfo& gpu_info) -> std::string {
    IrModel model;
    IrTensor* pos_int = model.add_tensor(DataType::kInt32, BHWC(1, 1, 8, 1));
    model.add_input(pos_int->id);
    IrTensor* pos_f32 = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 1));
    IrOp* cast_op = model.add_op();
    cast_op->name = ToString(OperationType::kCast);
    model.AddConsumer(pos_int->id, cast_op->id);
    model.SetProducer(pos_f32->id, cast_op->id);

    IrTensor* angle = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* mul_op = model.add_op();
    mul_op->name = ToString(OperationType::kMul);
    mul_op->attr = MakeLinearFreqAttr({1.0f, 0.5f, 0.25f, 0.125f});
    model.AddConsumer(pos_f32->id, mul_op->id);
    model.SetProducer(angle->id, mul_op->id);

    IrTensor* sin_out = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* sin_op = model.add_op();
    sin_op->name = ToString(OperationType::kSin);
    model.AddConsumer(angle->id, sin_op->id);
    model.SetProducer(sin_out->id, sin_op->id);

    IrTensor* cos_out = model.add_tensor(DataType::kFloat32, BHWC(1, 1, 8, 4));
    IrOp* cos_op = model.add_op();
    cos_op->name = ToString(OperationType::kCos);
    model.AddConsumer(angle->id, cos_op->id);
    model.SetProducer(cos_out->id, cos_op->id);

    model.add_output(sin_out->id);
    model.add_output(cos_out->id);

    EXPECT_OK(ir::FuseFp32SinCos(&model));
    CreateGpuModelInfo create_info;
    create_info.precision = CalculationsPrecision::kF16;
    create_info.storage_type = TensorStorageType::kBuffer;
    ir::LiteRtOpSelector selector(&create_info, &gpu_info);
    GpuModel gpu_model;
    EXPECT_OK(::ml_drift::ir::IrModelToGpuModel(model, create_info, gpu_info,
                                                &gpu_model, &selector));
    if (gpu_model.nodes.size() != 1 || !gpu_model.nodes[0].gpu_operation) {
      ADD_FAILURE() << "Expected 1 lowered IrModel GPU node with a non-null "
                       "operation, got "
                    << gpu_model.nodes.size();
      return "";
    }
    return gpu_model.nodes[0].gpu_operation->code_;
  };

  // Adreno OpenCL must use native_sin/native_cos after Cody-Waite reduction.
  const GpuInfo adreno_cl =
      make_gpu_info(GpuApi::kOpenCl, GpuVendor::kQualcomm);
  for (const std::string& code :
       {lower_gf32_code(adreno_cl), lower_ir_code(adreno_cl)}) {
    EXPECT_THAT(code, HasSubstr("native_sin(reduced)"));
    EXPECT_THAT(code, HasSubstr("native_cos(reduced)"));
    EXPECT_THAT(code, Not(HasSubstr("precise::fma")));
    EXPECT_THAT(code, Not(HasSubstr("precise::sin")));
    EXPECT_THAT(code, Not(HasSubstr("precise::cos")));
  }

  // Non-Adreno OpenCL (e.g. Mali), Adreno WebGPU, and Adreno Vulkan keep
  // standard sin/cos without OpenCL-only native_* or Metal-only precise::*.
  for (const GpuInfo& gpu_info :
       {make_gpu_info(GpuApi::kOpenCl, GpuVendor::kMali),
        make_gpu_info(GpuApi::kWebGpu, GpuVendor::kQualcomm),
        make_gpu_info(GpuApi::kVulkan, GpuVendor::kQualcomm)}) {
    for (const std::string& code :
         {lower_gf32_code(gpu_info), lower_ir_code(gpu_info)}) {
      EXPECT_THAT(code, HasSubstr("(sin(reduced))"));
      EXPECT_THAT(code, HasSubstr("(cos(reduced))"));
      EXPECT_THAT(code, Not(HasSubstr("native_sin")));
      EXPECT_THAT(code, Not(HasSubstr("native_cos")));
      EXPECT_THAT(code, Not(HasSubstr("precise::fma")));
      EXPECT_THAT(code, Not(HasSubstr("precise::sin")));
      EXPECT_THAT(code, Not(HasSubstr("precise::cos")));
    }
  }

  // Metal keeps precise::fma and precise::sin/cos under MTLMathModeFast.
  const GpuInfo apple_metal = make_gpu_info(GpuApi::kMetal, GpuVendor::kApple);
  for (const std::string& code :
       {lower_gf32_code(apple_metal), lower_ir_code(apple_metal)}) {
    EXPECT_THAT(code, HasSubstr("precise::fma("));
    EXPECT_THAT(code, HasSubstr("precise::sin(reduced)"));
    EXPECT_THAT(code, HasSubstr("precise::cos(reduced)"));
    EXPECT_THAT(code, Not(HasSubstr("native_sin")));
    EXPECT_THAT(code, Not(HasSubstr("native_cos")));
  }
}

}  // namespace
}  // namespace litert::ml_drift
