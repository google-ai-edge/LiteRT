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
#include <tuple>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/support/stub_context.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/common.h"
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/schema/schema_generated.h"

// These tests indirectly verify IsNodeSupported through GetOpsToReplace,
// which in turn uses GetSupportedNodes to leverage existing matchers.
//
// Note that the functionality of tflite::delegates::GraphPartitionHelper is
// intentionally NOT tested, as that's an implementation detail and that should
// be covered by its own unit tests.

using ::testing::Combine;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::ValuesIn;

namespace litert::ml_drift::ir {

extern std::vector<int> GetSupportedNodes(TfLiteContext*,
                                          const IrModelBuilderOptions&);

namespace {

constexpr IrModelBuilderOptions kDefaultOptions = {};
constexpr TfLiteType kDefaultDtype = kTfLiteFloat32;
constexpr std::array<int, 3> kDefaultInputDims = {2, 3, 4};
constexpr std::array<int, 3> kDefaultOutputDims = {2, 3, 4};

// Test suite for dequantize ops for different number of I/O tensors.
using NumInputOutputTest = TestWithParam<TfLiteBuiltinOperator>;

TEST_P(NumInputOutputTest, Supports1Input1Output) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_P(NumInputOutputTest, Rejects2Inputs) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  const int b =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  const int c = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a, b}, /*outputs=*/{c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(NumInputOutputTest, Rejects0Inputs) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{}, /*outputs=*/{a});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(NumInputOutputTest, Rejects0Outputs) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(NumInputOutputTest, Rejects2Outputs) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  const int c = context_builder.AddTensor(kDefaultDtype, {1, 1, 1, 1});
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b, c});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(NumInputOutputTest, SupportsVersionsUpTo6) {
  const TfLiteBuiltinOperator op = GetParam();
  for (int version = 1; version <= 6; ++version) {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, version, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0))
        << "version=" << version;
  }
}

TEST_P(NumInputOutputTest, RejectsUnsupportedVersion) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/7, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    DequantizeOps, NumInputOutputTest,
    ValuesIn<TfLiteBuiltinOperator>({
        // clang-format off
        // go/keep-sorted start
        kTfLiteBuiltinDequantize,
        // go/keep-sorted end
        // clang-format on
    }),
    [](const TestParamInfo<NumInputOutputTest::ParamType>& info) {
      return ::tflite::EnumNamesBuiltinOperator()[info.param];
    });

// Test suite for dequantize ops x supported subject dtypes.
using SupportedDtypeTest =
    TestWithParam<std::tuple<TfLiteBuiltinOperator, /*input_dtype=*/TfLiteType,
                             /*output_dtype=*/TfLiteType>>;

TEST_P(SupportedDtypeTest, SupportsSupportedDtypes) {
  const auto [op, idtype, odtype] = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddQuantizedTensor(idtype, kDefaultInputDims);
  const int b = context_builder.AddTensor(odtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

INSTANTIATE_TEST_SUITE_P(
    DequantizeOps, SupportedDtypeTest,
    Combine(ValuesIn<TfLiteBuiltinOperator>({
                // clang-format off
                // go/keep-sorted start
                kTfLiteBuiltinDequantize,
                // go/keep-sorted end
                // clang-format on
            }),
            // input_dtype
            ValuesIn<TfLiteType>({
                // clang-format off
                // go/keep-sorted start numeric=yes
                kTfLiteInt2,
                kTfLiteInt4,
                kTfLiteInt8,
                kTfLiteUInt4,
                kTfLiteUInt8,
                // go/keep-sorted end
                // clang-format on
            }),
            // output_dtype
            ValuesIn<TfLiteType>({
                // clang-format off
                // go/keep-sorted start numeric=yes
                kTfLiteFloat16,
                kTfLiteFloat32,
                // go/keep-sorted end
                // clang-format on
            })),
    [](const TestParamInfo<SupportedDtypeTest::ParamType>& info) {
      return absl::StrCat(
          ::tflite::EnumNamesBuiltinOperator()[std::get<0>(info.param)], "_",
          TfLiteTypeGetName(std::get<1>(info.param)), "_",
          TfLiteTypeGetName(std::get<2>(info.param)));
    });

using SupportedConstDtypeTest =
    TestWithParam<std::tuple<TfLiteBuiltinOperator, /*input_dtype=*/TfLiteType,
                             /*output_dtype=*/TfLiteType>>;

TEST_P(SupportedConstDtypeTest, SupportsConstSupportedDtypes) {
  const auto [op, idtype, odtype] = GetParam();
  StubContextBuilder context_builder;
  const int a =
      (idtype == kTfLiteFloat16 || idtype == kTfLiteFloat32)
          ? context_builder.AddTensor(idtype, kDefaultInputDims)
          : context_builder.AddQuantizedTensor(idtype, kDefaultInputDims);
  context_builder.SetConst(a);
  const int b = context_builder.AddTensor(odtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

INSTANTIATE_TEST_SUITE_P(
    DequantizeOps, SupportedConstDtypeTest,
    Combine(ValuesIn<TfLiteBuiltinOperator>({
                // clang-format off
                // go/keep-sorted start
                kTfLiteBuiltinDequantize,
                // go/keep-sorted end
                // clang-format on
            }),
            // input_dtype
            ValuesIn<TfLiteType>({
                // clang-format off
                // go/keep-sorted start numeric=yes
                kTfLiteFloat16,
                kTfLiteFloat32,
                kTfLiteInt4,
                kTfLiteInt8,
                kTfLiteInt32,
                kTfLiteUInt8,
                // go/keep-sorted end
                // clang-format on
            }),
            // output_dtype
            ValuesIn<TfLiteType>({
                // clang-format off
                // go/keep-sorted start numeric=yes
                kTfLiteFloat16,
                kTfLiteFloat32,
                // go/keep-sorted end
                // clang-format on
            })),
    [](const TestParamInfo<SupportedConstDtypeTest::ParamType>& info) {
      return absl::StrCat(
          ::tflite::EnumNamesBuiltinOperator()[std::get<0>(info.param)], "_",
          TfLiteTypeGetName(std::get<1>(info.param)), "_",
          TfLiteTypeGetName(std::get<2>(info.param)));
    });

// Test suite for dequantize ops with different dims.
using DimsTest = TestWithParam<TfLiteBuiltinOperator>;

TEST_P(DimsTest, Supports4dInput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddQuantizedTensor(kTfLiteInt8, {1, 2, 3, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {1, 2, 3, 4});
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_P(DimsTest, Rejects5dInput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, {1, 1, 2, 3, 4});
  context_builder.SetConst(a);
  const int b = context_builder.AddTensor(kDefaultDtype, {1, 1, 2, 3, 4});
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(DimsTest, Rejects1dInput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddQuantizedTensor(kTfLiteInt8, {1});
  context_builder.SetConst(a);
  const int b = context_builder.AddTensor(kDefaultDtype, {1});
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(DimsTest, RejectsSparseInput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  context_builder.SetConst(a);
  context_builder.SetSparsity(a);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(DimsTest, Supports4dOutput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddQuantizedTensor(kTfLiteInt8, {1, 2, 3, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {1, 2, 3, 4});
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_P(DimsTest, RejectsRuntime5dInput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, {1, 1, 2, 3, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {1, 1, 2, 3, 4});
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(DimsTest, RejectsRuntimeNullDims) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a =
      context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  TfLiteIntArray* saved_dims = context->tensors[a].dims;
  context->tensors[a].dims = nullptr;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[a].dims = saved_dims;
}

TEST_P(DimsTest, RejectsRuntimeFloat165dInput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kTfLiteFloat16, {1, 1, 2, 3, 4});
  const int b = context_builder.AddTensor(kDefaultDtype, {1, 1, 2, 3, 4});
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(DimsTest, RejectsMismatchedInputOutputShapes) {
  const TfLiteBuiltinOperator op = GetParam();
  const std::vector<std::vector<int>> mismatched_output_dims = {
      {2, 3, 5},        // extent mismatch
      {2, 3},           // lower rank mismatch
      {1, 1, 2, 3, 4},  // 5D output vs 3D input
  };
  for (const auto& out_dims : mismatched_output_dims) {
    // Runtime unquantized FLOAT16 -> FLOAT32.
    {
      StubContextBuilder context_builder;
      const int a =
          context_builder.AddTensor(kTfLiteFloat16, kDefaultInputDims);
      const int b = context_builder.AddTensor(kTfLiteFloat32, out_dims);
      context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                            /*inputs=*/{a}, /*outputs=*/{b});
      TfLiteContext* context = context_builder.Build();
      ASSERT_TRUE(context != nullptr);
      EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    }
    // Runtime quantized INT8 -> FLOAT32.
    {
      StubContextBuilder context_builder;
      const int a =
          context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
      const int b = context_builder.AddTensor(kTfLiteFloat32, out_dims);
      context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                            /*inputs=*/{a}, /*outputs=*/{b});
      TfLiteContext* context = context_builder.Build();
      ASSERT_TRUE(context != nullptr);
      EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    }
    // Constant INT8 -> FLOAT32.
    {
      StubContextBuilder context_builder;
      const int a =
          context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
      context_builder.SetConst(a);
      const int b = context_builder.AddTensor(kTfLiteFloat32, out_dims);
      context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                            /*inputs=*/{a}, /*outputs=*/{b});
      TfLiteContext* context = context_builder.Build();
      ASSERT_TRUE(context != nullptr);
      EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    }
  }
}

TEST_P(DimsTest, RejectsNullOutputDims) {
  const TfLiteBuiltinOperator op = GetParam();
  // Runtime quantized input with null output dims.
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    TfLiteIntArray* saved_dims = context->tensors[b].dims;
    context->tensors[b].dims = nullptr;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    context->tensors[b].dims = saved_dims;
  }
  // Runtime unquantized FLOAT16 input with null output dims.
  {
    StubContextBuilder context_builder;
    const int a = context_builder.AddTensor(kTfLiteFloat16, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    TfLiteIntArray* saved_dims = context->tensors[b].dims;
    context->tensors[b].dims = nullptr;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    context->tensors[b].dims = saved_dims;
  }
  // Constant input with null output dims.
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    TfLiteIntArray* saved_dims = context->tensors[b].dims;
    context->tensors[b].dims = nullptr;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    context->tensors[b].dims = saved_dims;
  }
}

INSTANTIATE_TEST_SUITE_P(
    DequantizeOps, DimsTest,
    ValuesIn<TfLiteBuiltinOperator>({
        // clang-format off
        // go/keep-sorted start
        kTfLiteBuiltinDequantize,
        // go/keep-sorted end
        // clang-format on
    }),
    [](const TestParamInfo<NumInputOutputTest::ParamType>& info) {
      return ::tflite::EnumNamesBuiltinOperator()[info.param];
    });

// Test suite for dequantize ops with quantization parameters.
using QuantizationParamsTest = TestWithParam<TfLiteBuiltinOperator>;

TEST_P(QuantizationParamsTest, RejectsInputWithoutQuantizationParams) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kTfLiteBool, kDefaultInputDims);
  context_builder.SetConst(a);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(QuantizationParamsTest, RejectsInputWithUnsupportedScaleSize) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddQuantizedTensor(
      kTfLiteInt8, kDefaultInputDims, /*scale_size=*/2);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(QuantizationParamsTest, RejectsNonAffineRuntimeInput) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kTfLiteInt8, kDefaultInputDims);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  TfLiteBlockwiseQuantizationV2 blockwise_params = {};
  context->tensors[a].quantization.type = kTfLiteBlockwiseQuantizationV2;
  context->tensors[a].quantization.params = &blockwise_params;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[a].quantization.params = nullptr;
}

TEST_P(QuantizationParamsTest, RejectsRuntimeInputWithoutQuantizationParams) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kTfLiteInt8, kDefaultInputDims);
  const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(QuantizationParamsTest, RejectsRuntimeInputWithEmptyScaleOrZeroPoint) {
  const TfLiteBuiltinOperator op = GetParam();
  {
    StubContextBuilder context_builder;
    const int a = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/0);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    auto* q = static_cast<TfLiteAffineQuantization*>(
        context->tensors[a].quantization.params);
    TfLiteIntArray* saved_zp = q->zero_point;
    q->zero_point = nullptr;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    q->zero_point = saved_zp;
  }
}

TEST_P(QuantizationParamsTest, RejectsUnsupportedRuntimeDtypes) {
  const TfLiteBuiltinOperator op = GetParam();
  // Unsupported quantized runtime input dtype (FLOAT16).
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteFloat16, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Unsupported runtime output dtype (INT8).
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    const int b = context_builder.AddTensor(kTfLiteInt8, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
}

TEST_P(QuantizationParamsTest, RejectsNonAffineAndInt2ConstInputs) {
  const TfLiteBuiltinOperator op = GetParam();
  // Constant INT8 with blockwise v2 quantization.
  {
    StubContextBuilder context_builder;
    const int a = context_builder.AddTensor(kTfLiteInt8, kDefaultInputDims);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    TfLiteBlockwiseQuantizationV2 bw = {};
    context->tensors[a].quantization = {kTfLiteBlockwiseQuantizationV2, &bw};
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    context->tensors[a].quantization.params = nullptr;
  }
  // Constant INT2 is unsupported by CopyFloat32Data.
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt2, kDefaultInputDims);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
}

TEST_P(QuantizationParamsTest, RejectsConstInputWithUnsupportedOutputDtype) {
  const TfLiteBuiltinOperator op = GetParam();
  for (const TfLiteType bad_output_dtype : {kTfLiteInt8, kTfLiteBool}) {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    context_builder.SetConst(a);
    const int b =
        context_builder.AddTensor(bad_output_dtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
}

TEST_P(QuantizationParamsTest, ValidatesPerChannelConstQuantizationParams) {
  const TfLiteBuiltinOperator op = GetParam();
  // Valid per-channel constant input (`dims = {2, 3, 4}`, `quant_dim = 0`,
  // `scale->size == 2`, `zero_point->size == 2`).
  {
    StubContextBuilder context_builder;
    const int a = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/2);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
  }
  // Valid per-channel constant input with single broadcast zero_point.
  {
    StubContextBuilder context_builder;
    const int a = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/2);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    auto* q = static_cast<TfLiteAffineQuantization*>(
        context->tensors[a].quantization.params);
    TfLiteIntArray* saved_zp = q->zero_point;
    TfLiteIntArray* single_zp = TfLiteIntArrayCreate(1);
    single_zp->data[0] = 0;
    q->zero_point = single_zp;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
    q->zero_point = saved_zp;
    TfLiteIntArrayFree(single_zp);
  }
  // Out-of-range `quantized_dimension` (-1 and dims->size).
  for (const int bad_dim : {-1, static_cast<int>(kDefaultInputDims.size())}) {
    StubContextBuilder context_builder;
    const int a = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/2);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    auto* q = static_cast<TfLiteAffineQuantization*>(
        context->tensors[a].quantization.params);
    q->quantized_dimension = bad_dim;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Mismatched `scale->size` (5 != dims[0] == 2).
  {
    StubContextBuilder context_builder;
    const int a = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/5);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  // Mismatched `zero_point->size` (2 != 1 and 2 != scale->size == 4).
  {
    StubContextBuilder context_builder;
    const int a = context_builder.AddQuantizedTensor(
        kTfLiteInt8, kDefaultInputDims, /*scale_size=*/4);
    context_builder.SetConst(a);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    auto* q = static_cast<TfLiteAffineQuantization*>(
        context->tensors[a].quantization.params);
    q->quantized_dimension = 2;
    TfLiteIntArray* saved_zp = q->zero_point;
    TfLiteIntArray* bad_zp = TfLiteIntArrayCreate(2);
    bad_zp->data[0] = 0;
    bad_zp->data[1] = 0;
    q->zero_point = bad_zp;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    q->zero_point = saved_zp;
    TfLiteIntArrayFree(bad_zp);
  }
}

TEST_P(QuantizationParamsTest,
       SupportsRuntimeFloat16ToFloat32WithoutQuantizationParams) {
  const TfLiteBuiltinOperator op = GetParam();
  const std::vector<std::vector<int>> supported_shapes = {
      {},
      {4},
      {2, 4},
      {2, 3, 4},
      {1, 2, 3, 4},
  };
  for (const auto& shape : supported_shapes) {
    StubContextBuilder context_builder;
    const int a = context_builder.AddTensor(kTfLiteFloat16, shape);
    const int b = context_builder.AddTensor(kTfLiteFloat32, shape);
    context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
  }
}

TEST_P(QuantizationParamsTest,
       RejectsRuntimeFloat16ToFloat16WithoutQuantizationParams) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kTfLiteFloat16, kDefaultInputDims);
  const int b = context_builder.AddTensor(kTfLiteFloat16, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(QuantizationParamsTest, RejectsRuntimeFloat32WithoutQuantizationParams) {
  const TfLiteBuiltinOperator op = GetParam();
  StubContextBuilder context_builder;
  const int a = context_builder.AddTensor(kTfLiteFloat32, kDefaultInputDims);
  const int b = context_builder.AddTensor(kTfLiteFloat32, kDefaultOutputDims);
  context_builder.SetOp(op, /*version=*/1, /*params=*/nullptr,
                        /*inputs=*/{a}, /*outputs=*/{b});
  TfLiteContext* context = context_builder.Build();
  ASSERT_TRUE(context != nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(QuantizationParamsTest, RejectsRuntimeInputWithInvalidScaleOrZeroPoint) {
  const TfLiteBuiltinOperator op = GetParam();
  // Null scale with valid zero_point.
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    auto* q = static_cast<TfLiteAffineQuantization*>(
        context->tensors[a].quantization.params);
    TfLiteFloatArray* saved_scale = q->scale;
    q->scale = nullptr;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    q->scale = saved_scale;
  }
  // Empty zero_point (size 0) with valid scale (size 1).
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    auto* q = static_cast<TfLiteAffineQuantization*>(
        context->tensors[a].quantization.params);
    TfLiteIntArray* saved_zp = q->zero_point;
    TfLiteIntArray* empty_zp = TfLiteIntArrayCreate(0);
    q->zero_point = empty_zp;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    q->zero_point = saved_zp;
    TfLiteIntArrayFree(empty_zp);
  }
  // Multiple zero_points (size 2) with valid scale (size 1).
  {
    StubContextBuilder context_builder;
    const int a =
        context_builder.AddQuantizedTensor(kTfLiteInt8, kDefaultInputDims);
    const int b = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
    context_builder.SetOp(op, /*version=*/6, /*params=*/nullptr,
                          /*inputs=*/{a}, /*outputs=*/{b});
    TfLiteContext* context = context_builder.Build();
    ASSERT_TRUE(context != nullptr);
    auto* q = static_cast<TfLiteAffineQuantization*>(
        context->tensors[a].quantization.params);
    TfLiteIntArray* saved_zp = q->zero_point;
    TfLiteIntArray* multi_zp = TfLiteIntArrayCreate(2);
    multi_zp->data[0] = 0;
    multi_zp->data[1] = 0;
    q->zero_point = multi_zp;
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
    q->zero_point = saved_zp;
    TfLiteIntArrayFree(multi_zp);
  }
}

INSTANTIATE_TEST_SUITE_P(
    DequantizeOps, QuantizationParamsTest,
    ValuesIn<TfLiteBuiltinOperator>({
        // clang-format off
        // go/keep-sorted start
        kTfLiteBuiltinDequantize,
        // go/keep-sorted end
        // clang-format on
    }),
    [](const TestParamInfo<NumInputOutputTest::ParamType>& info) {
      return ::tflite::EnumNamesBuiltinOperator()[info.param];
    });

}  // namespace
}  // namespace litert::ml_drift::ir
