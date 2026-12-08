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

#include "ml_drift_delegate/delegate/composite/ir/l2_clip_parser.h"

#include <any>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/l2_clip_parser.h"
#include "ml_drift_delegate/tflite/convert/convert_testing_utils.h"
#include "ml_drift_delegate/tflite/convert/stub_delegate.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"

namespace litert::ml_drift::ir {
namespace {

using ::testing::Eq;
using ::testing::FloatEq;
using ::testing::SizeIs;

std::unique_ptr<::tflite::Interpreter> BuildL2Clip(
    SingleOpInterpreterBuilder& builder,
    const std::vector<std::vector<int>>& input_shapes, float threshold) {
  builder.SetCustomName("odml.l2_clip");
  for (const auto& shape : input_shapes) {
    builder.AddInput(kTfLiteFloat32, shape);
  }
  builder.AddOutput(kTfLiteFloat32, input_shapes[0]);

  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("threshold", threshold); });
  fbb.Finish();
  const auto& fbb_buf = fbb.GetBuffer();
  void* custom_data = malloc(fbb_buf.size());
  memcpy(custom_data, fbb_buf.data(), fbb_buf.size());
  builder.SetCustomData(custom_data, fbb_buf.size());
  return builder.Build();
}

class ConvertL2ClipTest : public ::testing::Test {
 protected:
  void SetUp() override {
    CustomIrOpMap custom_parsers;
    custom_parsers["odml.l2_clip"] = GetL2ClipParser();
    delegate_ = CreateStubDelegate(/*options=*/{}, std::move(custom_parsers));
    ASSERT_TRUE(delegate_);
  }

  void TearDown() override { DeleteStubDelegate(delegate_); }

  TfLiteDelegate* delegate_;
};

TEST_F(ConvertL2ClipTest, ConvertsScaledLogScaledComposite) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  auto interpreter = BuildL2Clip(
      builder, {{1, 4, 24, 128}, {1, 1, 24, 128}, {1, 4, 1, 1}}, 22.627417f);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);

  const ::ml_drift::ir::IrModel* ir_model = GetIrModel(delegate_);
  ASSERT_TRUE(ir_model);
  ASSERT_THAT(ir_model->ops(), SizeIs(1));
  const auto& op = ir_model->ops()[0];
  EXPECT_THAT(op->name, Eq("l2_clip"));
  EXPECT_THAT(op->inputs, SizeIs(3));
  EXPECT_THAT(op->outputs, SizeIs(1));
  const auto* attr =
      std::any_cast<::litert::ml_drift::L2ClipAttributes>(&op->attr);
  ASSERT_NE(attr, nullptr);
  EXPECT_THAT(attr->threshold, FloatEq(22.627417f));
}

TEST_F(ConvertL2ClipTest, RejectsNonPositiveThreshold) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  auto interpreter = BuildL2Clip(builder, {{1, 1, 8, 128}}, 0.0f);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);
  const ::ml_drift::ir::IrModel* ir_model = GetIrModel(delegate_);
  if (ir_model != nullptr) {
    EXPECT_THAT(ir_model->ops(), SizeIs(0));
  }
}

TEST_F(ConvertL2ClipTest, RejectsNanAndInfThreshold) {
  for (float bad_threshold : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()}) {
    CustomIrOpMap custom_parsers;
    custom_parsers["odml.l2_clip"] = GetL2ClipParser();
    TfLiteDelegate* local_delegate =
        CreateStubDelegate(/*options=*/{}, std::move(custom_parsers));
    ASSERT_NE(local_delegate, nullptr);
    SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
    auto interpreter = BuildL2Clip(builder, {{1, 1, 8, 128}}, bad_threshold);
    ASSERT_NE(interpreter, nullptr);
    ASSERT_EQ(interpreter->ModifyGraphWithDelegate(local_delegate), kTfLiteOk);
    EXPECT_EQ(GetIrModel(local_delegate), nullptr);
    DeleteStubDelegate(local_delegate);
  }
}

TEST_F(ConvertL2ClipTest, RejectsMalformedFlexbufferAttributes) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  builder.SetCustomName("odml.l2_clip");
  builder.AddInput(kTfLiteFloat32, {1, 1, 8, 16});
  builder.AddOutput(kTfLiteFloat32, {1, 1, 8, 16});
  // Corrupted non-FlexBuffer bytes.
  const unsigned char garbage[] = {0xff, 0xff, 0xff, 0xff};
  void* custom_data = malloc(sizeof(garbage));
  memcpy(custom_data, garbage, sizeof(garbage));
  builder.SetCustomData(custom_data, sizeof(garbage));

  auto interpreter = builder.Build();
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);
  EXPECT_EQ(GetIrModel(delegate_), nullptr);
}

TEST_F(ConvertL2ClipTest, RejectsNonNumericThresholdAttribute) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  builder.SetCustomName("odml.l2_clip");
  builder.AddInput(kTfLiteFloat32, {1, 1, 8, 16});
  builder.AddOutput(kTfLiteFloat32, {1, 1, 8, 16});
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.String("threshold", "not_a_number"); });
  fbb.Finish();
  const auto& fbb_buf = fbb.GetBuffer();
  void* custom_data = malloc(fbb_buf.size());
  memcpy(custom_data, fbb_buf.data(), fbb_buf.size());
  builder.SetCustomData(custom_data, fbb_buf.size());

  auto interpreter = builder.Build();
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);
  EXPECT_EQ(GetIrModel(delegate_), nullptr);
}

TEST_F(ConvertL2ClipTest, RejectsNonPositiveDims) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  auto interpreter = BuildL2Clip(builder, {{1, 0, 8, 16}}, 4.0f);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);
  EXPECT_EQ(GetIrModel(delegate_), nullptr);
}

TEST_F(ConvertL2ClipTest, RejectsDuplicateScaleOrTau) {
  for (const auto& shapes : std::vector<std::vector<std::vector<int>>>{
           {{1, 4, 8, 16}, {1, 1, 8, 16}, {1, 1, 8, 16}},
           {{1, 4, 8, 16}, {1, 4, 1, 1}, {1, 4, 1, 1}},
       }) {
    CustomIrOpMap custom_parsers;
    custom_parsers["odml.l2_clip"] = GetL2ClipParser();
    TfLiteDelegate* local_delegate =
        CreateStubDelegate(/*options=*/{}, std::move(custom_parsers));
    ASSERT_NE(local_delegate, nullptr);
    SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
    auto interpreter = BuildL2Clip(builder, shapes, 4.0f);
    ASSERT_NE(interpreter, nullptr);
    ASSERT_EQ(interpreter->ModifyGraphWithDelegate(local_delegate), kTfLiteOk);
    EXPECT_EQ(GetIrModel(local_delegate), nullptr);
    DeleteStubDelegate(local_delegate);
  }
}

TEST_F(ConvertL2ClipTest, RejectsAmbiguousUnitExtraInput) {
  for (const auto& extra_shape :
       std::vector<std::vector<int>>{{1, 1, 1, 1}, {1, 1, 1}}) {
    CustomIrOpMap custom_parsers;
    custom_parsers["odml.l2_clip"] = GetL2ClipParser();
    TfLiteDelegate* local_delegate =
        CreateStubDelegate(/*options=*/{}, std::move(custom_parsers));
    ASSERT_NE(local_delegate, nullptr);
    SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
    auto interpreter =
        BuildL2Clip(builder, {{1, 1, 1, 1}, extra_shape}, 4.0f);
    ASSERT_NE(interpreter, nullptr);
    ASSERT_EQ(interpreter->ModifyGraphWithDelegate(local_delegate), kTfLiteOk);
    EXPECT_EQ(GetIrModel(local_delegate), nullptr);
    DeleteStubDelegate(local_delegate);
  }
}

TEST_F(ConvertL2ClipTest, RejectsNonFloatTensors) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  builder.SetCustomName("odml.l2_clip");
  builder.AddInput(kTfLiteInt32, {1, 1, 8, 16});
  builder.AddOutput(kTfLiteInt32, {1, 1, 8, 16});
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("threshold", 4.0f); });
  fbb.Finish();
  const auto& fbb_buf = fbb.GetBuffer();
  void* custom_data = malloc(fbb_buf.size());
  memcpy(custom_data, fbb_buf.data(), fbb_buf.size());
  builder.SetCustomData(custom_data, fbb_buf.size());

  auto interpreter = builder.Build();
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);
  EXPECT_EQ(GetIrModel(delegate_), nullptr);
}

TEST_F(ConvertL2ClipTest, ConstantScaleInputGetsConstantProducerOp) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  builder.SetCustomName("odml.l2_clip");
  builder.AddInput(kTfLiteFloat32, {1, 4, 2, 4});
  const std::vector<float> scale_vals(8, 1.5f);
  const auto* scale_raw = reinterpret_cast<const uint8_t*>(scale_vals.data());
  const std::vector<uint8_t> scale_bytes(
      scale_raw, scale_raw + scale_vals.size() * sizeof(float));
  builder.AddConstInput(kTfLiteFloat32, {1, 1, 2, 4}, scale_bytes);
  builder.AddOutput(kTfLiteFloat32, {1, 4, 2, 4});

  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("threshold", 4.0f); });
  fbb.Finish();
  const auto& fbb_buf = fbb.GetBuffer();
  void* custom_data = malloc(fbb_buf.size());
  memcpy(custom_data, fbb_buf.data(), fbb_buf.size());
  builder.SetCustomData(custom_data, fbb_buf.size());

  auto interpreter = builder.Build();
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);

  const ::ml_drift::ir::IrModel* ir_model = GetIrModel(delegate_);
  ASSERT_NE(ir_model, nullptr);
  const ::ml_drift::ir::IrOp* l2_clip_op = nullptr;
  for (const auto& op : ir_model->ops()) {
    if (op->name == "l2_clip") {
      l2_clip_op = op.get();
    }
  }
  ASSERT_NE(l2_clip_op, nullptr);
  ASSERT_THAT(l2_clip_op->inputs, SizeIs(2));
  const ::ml_drift::ir::IrTensor* scale_tensor =
      ir_model->tensor(l2_clip_op->inputs[1]);
  ASSERT_NE(scale_tensor, nullptr);
  ASSERT_TRUE(scale_tensor->producer.has_value());
  const ::ml_drift::ir::IrOp* producer_op =
      ir_model->op(*scale_tensor->producer);
  ASSERT_NE(producer_op, nullptr);
  EXPECT_THAT(producer_op->name, Eq("const"));
}

TEST_F(ConvertL2ClipTest, RejectsConstantScaleWithMismatchedBytes) {
  SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  builder.SetCustomName("odml.l2_clip");
  builder.AddInput(kTfLiteFloat32, {1, 4, 2, 4});
  // Shape {1, 1, 2, 4} needs 32 bytes for float32, provide truncated 4 bytes.
  const std::vector<uint8_t> truncated_bytes(4, 0);
  builder.AddConstInput(kTfLiteFloat32, {1, 1, 2, 4}, truncated_bytes);
  builder.AddOutput(kTfLiteFloat32, {1, 4, 2, 4});

  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("threshold", 4.0f); });
  fbb.Finish();
  const auto& fbb_buf = fbb.GetBuffer();
  void* custom_data = malloc(fbb_buf.size());
  memcpy(custom_data, fbb_buf.data(), fbb_buf.size());
  builder.SetCustomData(custom_data, fbb_buf.size());

  auto interpreter = builder.Build();
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate_), kTfLiteOk);
  EXPECT_EQ(GetIrModel(delegate_), nullptr);
}

}  // namespace
}  // namespace litert::ml_drift::ir
