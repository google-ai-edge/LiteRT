// Copyright 2025 Google LLC.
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

#include <array>
#include <cstdint>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/support/stub_context.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"

// These tests indirectly verify IsNodeSupported through GetOpsToReplace,
// which in turn uses GetSupportedNodes to leverage existing matchers.
//
// Note that the functionality of tflite::delegates::GraphPartitionHelper is
// intentionally NOT tested, as that's an implementation detail and that should
// be covered by its own unit tests.

namespace litert::ml_drift::ir {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::NotNull;

// GetSupportedNodes is module-private (support.cc) and not public (support.h),
// prioritizing encapsulation over test convenience.
extern std::vector<int> GetSupportedNodes(TfLiteContext*,
                                          const IrModelBuilderOptions&);

namespace {

constexpr IrModelBuilderOptions kDefaultOptions = {};
constexpr TfLiteType kDefaultDtype = kTfLiteFloat32;
constexpr std::array<int, 4> kDefaultInputDims = {1, 2, 3, 4};
constexpr std::array<int, 1> kAxesDims = {1};
constexpr std::array<int, 3> kDefaultOutputDims = {1, 3, 4};

class ReduceOpTest : public testing::Test {
 protected:
  void SetUp() override { params_.keep_dims = false; }
  TfLiteReducerParams params_ = {};
  int32_t default_axis_ = 1;
};

TEST_F(ReduceOpTest, SupportsFp32Mean) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteFloat32, kDefaultInputDims);
  const int axes =
      context_builder.AddScalarConstTensor(kTfLiteInt32, &default_axis_);
  const int out = context_builder.AddTensor(kTfLiteFloat32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReduceOpTest, SupportsFp16Mean) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteFloat16, kDefaultInputDims);
  const int axes =
      context_builder.AddScalarConstTensor(kTfLiteInt32, &default_axis_);
  const int out = context_builder.AddTensor(kTfLiteFloat16, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReduceOpTest, SupportsInt32Mean) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int axes =
      context_builder.AddScalarConstTensor(kTfLiteInt32, &default_axis_);
  const int out = context_builder.AddTensor(kTfLiteInt32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReduceOpTest, RejectsWrongNumberOfInputs) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsWrongNumberOfOutputs) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsUnsupportedInputDType) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteBool, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kTfLiteBool, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, SupportsConstInput) {
  StubContextBuilder context_builder;
  std::vector<float> const_data(24, 1.0f);
  const int in =
      context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
  const int axes =
      context_builder.AddScalarConstTensor(kTfLiteInt32, &default_axis_);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  context->tensors[in].data.f = const_data.data();
  context->tensors[in].bytes = const_data.size() * sizeof(float);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReduceOpTest, SupportsFp16ConstInputWithFp32Output) {
  StubContextBuilder context_builder;
  std::vector<uint16_t> const_data(24, 0x3C00);
  const int in =
      context_builder.AddConstTensor(kTfLiteFloat16, kDefaultInputDims);
  const int axes =
      context_builder.AddScalarConstTensor(kTfLiteInt32, &default_axis_);
  const int out = context_builder.AddTensor(kTfLiteFloat32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  context->tensors[in].data.raw = reinterpret_cast<char*>(const_data.data());
  context->tensors[in].bytes = const_data.size() * sizeof(uint16_t);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReduceOpTest, RejectsRuntimeFp16InputWithFp32Output) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteFloat16, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kTfLiteFloat32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsMismatchedInputOutputDTypes) {
  StubContextBuilder context_builder;
  std::vector<int32_t> const_data(24, 1);
  const int in =
      context_builder.AddConstTensor(kTfLiteInt32, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kTfLiteFloat32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  context->tensors[in].data.i32 = const_data.data();
  context->tensors[in].bytes = const_data.size() * sizeof(int32_t);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsInt32ConstMean) {
  StubContextBuilder context_builder;
  std::vector<int32_t> const_data(24, 1);
  const int in =
      context_builder.AddConstTensor(kTfLiteInt32, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kTfLiteInt32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  context->tensors[in].data.i32 = const_data.data();
  context->tensors[in].bytes = const_data.size() * sizeof(int32_t);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsInvalidConstInputDataAndShape) {
  // Null data pointer.
  {
    StubContextBuilder context_builder;
    const int in =
        context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
    const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
    const int out =
        context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Zero-element constant tensor.
  {
    StubContextBuilder context_builder;
    std::vector<float> const_data(1, 1.0f);
    const int in = context_builder.AddConstTensor(kDefaultDtype, {1, 0, 3, 4});
    const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
    const int out =
        context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    context->tensors[in].data.f = const_data.data();
    context->tensors[in].bytes = 0;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Overflowing constant tensor dimensions (product exceeds INT_MAX and wraps).
  {
    StubContextBuilder context_builder;
    std::vector<float> const_data(1, 1.0f);
    const int in =
        context_builder.AddConstTensor(kDefaultDtype, {65537, 65536, 1, 1});
    const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
    const int out =
        context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    context->tensors[in].data.f = const_data.data();
    context->tensors[in].bytes = 65536 * sizeof(float);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Misaligned byte size.
  {
    StubContextBuilder context_builder;
    std::vector<float> const_data(24, 1.0f);
    const int in =
        context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
    const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
    const int out =
        context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    context->tensors[in].data.f = const_data.data();
    context->tensors[in].bytes = const_data.size() * sizeof(float) - 1;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Empty affine quantization scale/zero_point.
  {
    StubContextBuilder context_builder;
    std::vector<int8_t> const_data(24, 1);
    const int in = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/0);
    context_builder.SetConst(in);
    const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
    const int out = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultOutputDims, /*scale_size=*/1);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    context->tensors[in].data.int8 = const_data.data();
    context->tensors[in].bytes = const_data.size();
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Quantized int8 constant with unquantized int8 output.
  {
    StubContextBuilder context_builder;
    std::vector<int8_t> const_data(24, 1);
    const int in = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/1);
    context_builder.SetConst(in);
    const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
    const int out = context_builder.AddTensor(kTfLiteInt8, kDefaultOutputDims);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    context->tensors[in].data.int8 = const_data.data();
    context->tensors[in].bytes = const_data.size();
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Invalid axes constant tensor (empty bytes with non-empty dims, null data,
  // fewer bytes than dims, misaligned bytes, negative or overflowing dims).
  {
    StubContextBuilder context_builder;
    std::vector<float> const_data(24, 1.0f);
    const int in =
        context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
    const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
    const int out =
        context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    context->tensors[in].data.f = const_data.data();
    context->tensors[in].bytes = const_data.size() * sizeof(float);
    // bytes == 0 and data.i32 == nullptr with dims == {1}.
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    // bytes == 4 with data.i32 == nullptr.
    context->tensors[axes].bytes = sizeof(int32_t);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    // Misaligned bytes.
    int32_t axis = 1;
    context->tensors[axes].data.i32 = &axis;
    context->tensors[axes].bytes = sizeof(int32_t) - 1;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    // dims declares 2 elements while bytes only holds 1.
    context->tensors[axes].dims->data[0] = 2;
    context->tensors[axes].bytes = sizeof(int32_t);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    // Negative axes dim.
    context->tensors[axes].dims->data[0] = -1;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Overflowing axes tensor dimensions (product exceeds INT_MAX and wraps).
  {
    StubContextBuilder context_builder;
    std::vector<float> const_data(24, 1.0f);
    std::vector<int32_t> axes_data(1, 1);
    const int in =
        context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
    const int axes =
        context_builder.AddConstTensor(kTfLiteInt32, {65537, 65536});
    const int out =
        context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                          {out});
    TfLiteContext* context = context_builder.Build();
    ASSERT_THAT(context, NotNull());
    context->tensors[in].data.f = const_data.data();
    context->tensors[in].bytes = const_data.size() * sizeof(float);
    context->tensors[axes].data.i32 = axes_data.data();
    context->tensors[axes].bytes = 65536 * sizeof(int32_t);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
}

TEST_F(ReduceOpTest, RejectsConstInputWithRankGreaterThan4) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddConstTensor(kDefaultDtype, {1, 2, 3, 4, 5});
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kDefaultDtype, {1, 3, 4, 5});
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsSparseConstInput) {
  StubContextBuilder context_builder;
  const int in =
      context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
  context_builder.SetSparsity(in);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsUnsupportedConstInputDType) {
  StubContextBuilder context_builder;
  const int in =
      context_builder.AddConstTensor(kTfLiteInt16, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kTfLiteInt16, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsUnquantizedInt8ConstInput) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddConstTensor(kTfLiteInt8, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kTfLiteInt8, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinReduceMax, 1, &params_, {in, axes},
                        {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsNonConstAxes) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int axes = context_builder.AddTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsMissingParams) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int axes = context_builder.AddConstTensor(kTfLiteInt32, kAxesDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, nullptr, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReduceOpTest, RejectsInvalidAxisValue) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  int axis_value = 4;
  const int axes =
      context_builder.AddScalarConstTensor(kTfLiteInt32, &axis_value);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinMean, 2, &params_, {in, axes}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

}  // namespace
}  // namespace litert::ml_drift::ir
