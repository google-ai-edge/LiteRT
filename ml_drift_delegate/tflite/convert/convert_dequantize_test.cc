// Copyright 2026 The ML Drift Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <any>
#include <cstdint>
#include <memory>
#include <vector>

#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/convert/convert_testing_utils.h"
#include "ml_drift_delegate/tflite/convert/stub_delegate.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"

namespace litert::ml_drift::ir {
namespace {

class ConvertDequantizeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    delegate_ = std::unique_ptr<TfLiteDelegate, void (*)(TfLiteDelegate*)>(
        CreateStubDelegate(), DeleteStubDelegate);
  }

  std::unique_ptr<TfLiteDelegate, void (*)(TfLiteDelegate*)> delegate_ = {
      nullptr, DeleteStubDelegate};
};

struct DequantizeParam {
  TfLiteType type;
  float min;
  float max;
};

class ConvertDequantizeParamTest
    : public ConvertDequantizeTest,
      public ::testing::WithParamInterface<DequantizeParam> {};

TEST_P(ConvertDequantizeParamTest, Basic) {
  const DequantizeParam& param = GetParam();
  SingleOpInterpreterBuilder model(kTfLiteBuiltinDequantize);
  model.AddInput(param.type, {1, 2, 3, 4});

  model.AddOutput(kTfLiteFloat32, {1, 2, 3, 4});

  auto interpreter = model.Build();
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_.get()), kTfLiteOk);

  const ::ml_drift::ir::IrModel* ir_model = GetIrModel(delegate_.get());
  ASSERT_TRUE(ir_model);

  ASSERT_EQ(ir_model->ops().size(), 1);
  const ::ml_drift::ir::IrOp* op = ir_model->op(0);
  EXPECT_EQ(op->name, "quantize_and_dequantize");

  const auto* attr =
      std::any_cast<::ml_drift::QuantizeAndDequantizeAttributes>(&op->attr);
  ASSERT_TRUE(attr);
  EXPECT_FLOAT_EQ(attr->scale, 1.0f);
  EXPECT_FLOAT_EQ(attr->min, 1.0f * (param.min - 0.0f));
  EXPECT_FLOAT_EQ(attr->max, 1.0f * (param.max - 0.0f));
}

INSTANTIATE_TEST_SUITE_P(
    SupportedTypes, ConvertDequantizeParamTest,
    ::testing::Values(DequantizeParam{kTfLiteUInt8, 0.0f, 255.0f},
                      DequantizeParam{kTfLiteInt8, -128.0f, 127.0f},
                      DequantizeParam{kTfLiteUInt4, 0.0f, 15.0f},
                      DequantizeParam{kTfLiteInt4, -8.0f, 7.0f},
                      DequantizeParam{kTfLiteInt2, -2.0f, 1.0f}));

TEST_F(ConvertDequantizeTest, BasicConstantInput) {
  SingleOpInterpreterBuilder model(kTfLiteBuiltinDequantize);
  std::vector<uint8_t> data = {1, 2, 3, 4};
  model.AddConstInput(kTfLiteInt8, {1, 1, 2, 2}, data);

  model.AddOutput(kTfLiteFloat32, {1, 1, 2, 2});

  auto interpreter = model.Build();
  ASSERT_TRUE(interpreter);

  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_.get()), kTfLiteOk);

  const ::ml_drift::ir::IrModel* ir_model = GetIrModel(delegate_.get());
  ASSERT_TRUE(ir_model);

  ASSERT_EQ(ir_model->ops().size(), 1);
  const ::ml_drift::ir::IrOp* op = ir_model->op(0);
  EXPECT_EQ(op->name, "const");

  const auto* attr =
      std::any_cast<::ml_drift::ConstTensorAttributes>(&op->attr);
  ASSERT_TRUE(attr);
}

TEST_F(ConvertDequantizeTest, Float16OutputInsertsCast) {
  SingleOpInterpreterBuilder model(kTfLiteBuiltinDequantize, /*version=*/6);
  model.AddInput(kTfLiteInt8, {1, 2, 3, 4});
  model.AddOutput(kTfLiteFloat16, {1, 2, 3, 4});

  auto interpreter = model.Build();
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_.get()), kTfLiteOk);

  const ::ml_drift::ir::IrModel* ir_model = GetIrModel(delegate_.get());
  ASSERT_TRUE(ir_model);

  ASSERT_EQ(ir_model->ops().size(), 2);
  const ::ml_drift::ir::IrOp* qdq_op = ir_model->op(0);
  const ::ml_drift::ir::IrOp* cast_op = ir_model->op(1);
  EXPECT_EQ(qdq_op->name, "quantize_and_dequantize");
  EXPECT_EQ(cast_op->name, "cast");
  ASSERT_EQ(qdq_op->outputs.size(), 1);
  ASSERT_EQ(cast_op->inputs.size(), 1);
  ASSERT_EQ(cast_op->outputs.size(), 1);
  EXPECT_EQ(qdq_op->outputs[0], cast_op->inputs[0]);
  EXPECT_EQ(ir_model->tensor(qdq_op->outputs[0])->desc.GetDataType(),
            ::ml_drift::DataType::kFloat32);
  EXPECT_EQ(ir_model->tensor(cast_op->outputs[0])->desc.GetDataType(),
            ::ml_drift::DataType::kFloat16);
}

TEST_F(ConvertDequantizeTest, RuntimeFloat16ToFloat32UsesCast) {
  SingleOpInterpreterBuilder model(kTfLiteBuiltinDequantize);
  model.AddInput(kTfLiteFloat16, {1, 2, 3, 4});
  model.AddOutput(kTfLiteFloat32, {1, 2, 3, 4});

  auto interpreter = model.Build();
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_.get()), kTfLiteOk);

  const ::ml_drift::ir::IrModel* ir_model = GetIrModel(delegate_.get());
  ASSERT_TRUE(ir_model);

  ASSERT_EQ(ir_model->ops().size(), 1);
  const ::ml_drift::ir::IrOp* op = ir_model->op(0);
  EXPECT_EQ(op->name, "cast");
  ASSERT_EQ(op->inputs.size(), 1);
  ASSERT_EQ(op->outputs.size(), 1);
  const ::ml_drift::ir::IrTensor* input_tensor =
      ir_model->tensor(op->inputs[0]);
  const ::ml_drift::ir::IrTensor* output_tensor =
      ir_model->tensor(op->outputs[0]);
  ASSERT_TRUE(input_tensor);
  ASSERT_TRUE(output_tensor);
  EXPECT_EQ(input_tensor->desc.GetDataType(), ::ml_drift::DataType::kFloat16);
  EXPECT_EQ(output_tensor->desc.GetDataType(), ::ml_drift::DataType::kFloat32);
  EXPECT_FALSE(input_tensor->quant_params.has_value());
  EXPECT_FALSE(output_tensor->quant_params.has_value());
}
}  // namespace
}  // namespace litert::ml_drift::ir
