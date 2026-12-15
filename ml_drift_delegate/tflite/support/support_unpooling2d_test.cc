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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/support/stub_context.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/core/c/builtin_op_data.h"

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
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::ValuesIn;

extern std::vector<int> GetSupportedNodes(TfLiteContext*,
                                          const IrModelBuilderOptions&);

namespace {

std::vector<uint8_t> CreateUnpooling2dBuffer(
    TfLitePoolParams params =
        {
            .padding = kTfLitePaddingValid,
            .stride_width = 2,
            .stride_height = 2,
            .filter_width = 2,
            .filter_height = 2,
            .activation = kTfLiteActNone,
        },
    size_t buffer_size = sizeof(TfLitePoolParams)) {
  const auto* buffer_t = reinterpret_cast<const uint8_t*>(&params);
  return std::vector<uint8_t>(buffer_t, buffer_t + buffer_size);
}

constexpr IrModelBuilderOptions kDefaultOptions = {};
constexpr TfLiteType kDefaultDtype = kTfLiteFloat32;
constexpr std::array<int, 4> kDefaultInputDims = {1, 4, 4, 1};
constexpr std::array<int, 4> kDefaultOutputDims = {1, 8, 8, 1};

struct Unpooling2dSpec {
  const char* custom_name = "MaxUnpooling2D";
  TfLiteType input_dtype = kDefaultDtype;
  TfLiteType indices_dtype = kTfLiteFloat32;
  TfLiteType output_dtype = kDefaultDtype;
  bool const_indices = false;
  std::vector<int> input_dims = {1, 4, 4, 1};
  std::vector<int> indices_dims = {};
  std::vector<int> output_dims = {1, 8, 8, 1};
  std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
};

std::vector<int> GetSupportedUnpoolingNodes(const Unpooling2dSpec& spec) {
  StubContextBuilder context_builder;
  const std::vector<int>& idx_dims =
      spec.indices_dims.empty() ? spec.input_dims : spec.indices_dims;
  const int input =
      context_builder.AddTensor(spec.input_dtype, spec.input_dims);
  const int indices =
      spec.const_indices
          ? context_builder.AddConstTensor(spec.indices_dtype, idx_dims)
          : context_builder.AddTensor(spec.indices_dtype, idx_dims);
  const int output =
      context_builder.AddTensor(spec.output_dtype, spec.output_dims);
  context_builder.SetOpCustom(spec.custom_name, /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(spec.buffer.data(),
                                         spec.buffer.size());
  TfLiteContext* context = context_builder.Build();
  EXPECT_THAT(context, NotNull());
  if (context == nullptr) return {};
  return GetSupportedNodes(context, kDefaultOptions);
}

// Tests for unpooling 2d ops for different number of I/O tensors.
TEST(NumInputOutputTests, Supports2Inputs1Output) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int output =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(CustomNameTests, RejectsLegacyCustomCallPrefix) {
  EXPECT_THAT(
      GetSupportedUnpoolingNodes({.custom_name = "custom_call.MaxUnpooling2D"}),
      IsEmpty());
}

TEST(NumInputOutputTests, Rejects1Inputs) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int output =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(NumInputOutputTests, Rejects3Inputs) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int extra = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int output =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices, extra},
                              {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(NumInputOutputTests, Rejects0Outputs) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);

  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(NumInputOutputTests, Rejects2Outputs) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);

  const int output1 =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  const int output2 =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices},
                              {output1, output2});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

// Test suite for unpooling 2d op x supported subject dtypes.
using SupportedDtypeTest = TestWithParam<TfLiteType>;

TEST_P(SupportedDtypeTest, SupportedDtypes) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(GetParam(), kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int output = context_builder.AddTensor(GetParam(), kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_P(SupportedDtypeTest, SupportsMatchingFloatIndicesDtype) {
  const std::vector<int> supported =
      GetSupportedUnpoolingNodes({.input_dtype = GetParam(),
                                  .indices_dtype = GetParam(),
                                  .output_dtype = GetParam()});
  if (GetParam() == kTfLiteBFloat16) {
    EXPECT_THAT(supported, IsEmpty());
  } else {
    EXPECT_THAT(supported, ElementsAre(0));
  }
}

TEST(DtypeTests, RejectsMismatchedInputOutputDtype) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.input_dtype = kTfLiteFloat32,
                                          .output_dtype = kTfLiteFloat16}),
              IsEmpty());
}

TEST_P(SupportedDtypeTest, RejectsUnsupportedIndices) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(GetParam(), kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteNoType, kDefaultInputDims);
  const int output = context_builder.AddTensor(GetParam(), kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(SupportedDtypeTest, RejectsUnsupportedInput) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteNoType, kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int output = context_builder.AddTensor(GetParam(), kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_P(SupportedDtypeTest, RejectsUnsupportedOutput) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(GetParam(), kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int output =
      context_builder.AddTensor(kTfLiteNoType, kDefaultOutputDims);
  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    Unpooling2dOps, SupportedDtypeTest,
    ValuesIn<TfLiteType>({
        kTfLiteBFloat16,
        kTfLiteFloat16,
        kTfLiteFloat32,
    }),
    [](const TestParamInfo<SupportedDtypeTest::ParamType>& info) {
      return TfLiteTypeGetName(info.param);
    });

// Test that we reject constant inputs.
TEST(ConstantTestSuite, RejectsConstInput) {
  StubContextBuilder context_builder;
  const int input =
      context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int output =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);

  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());

  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(ConstantTestSuite, RejectsConstIndices) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.const_indices = true}), IsEmpty());
}

// Test suite for checking the number of dimensions.
TEST(DimsTest, Supports3dInputWithMatchingBatchAndChannels) {
  EXPECT_THAT(GetSupportedUnpoolingNodes(
                  {.input_dims = {1, 4, 2}, .output_dims = {1, 8, 2}}),
              ElementsAre(0));
}

TEST(DimsTest, RejectsMismatchedBatchDim) {
  EXPECT_THAT(GetSupportedUnpoolingNodes(
                  {.input_dims = {1, 4, 4, 2}, .output_dims = {2, 8, 8, 2}}),
              IsEmpty());
}

TEST(DimsTest, RejectsMismatchedChannelDim) {
  EXPECT_THAT(GetSupportedUnpoolingNodes(
                  {.input_dims = {1, 4, 4, 2}, .output_dims = {1, 8, 8, 4}}),
              IsEmpty());
}

TEST(DimsTest, RejectsZeroInputDim) {
  EXPECT_THAT(GetSupportedUnpoolingNodes(
                  {.input_dims = {1, 0, 4, 2}, .output_dims = {1, 8, 8, 2}}),
              IsEmpty());
}

TEST(DimsTest, RejectsZeroOutputDim) {
  EXPECT_THAT(GetSupportedUnpoolingNodes(
                  {.input_dims = {1, 4, 4, 2}, .output_dims = {1, 0, 8, 2}}),
              IsEmpty());
}

TEST(DimsTest, RejectsInvalidIndicesRank) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.indices_dims = {4, 4}}), IsEmpty());
}

TEST(DimsTest, RejectsInvalidOutputRank) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.output_dims = {8, 8}}), IsEmpty());
  EXPECT_THAT(GetSupportedUnpoolingNodes({.output_dims = {1, 1, 8, 8, 1}}),
              IsEmpty());
}

TEST(DimsTest, RejectsOutputRankMismatch) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.output_dims = {1, 8, 1}}),
              IsEmpty());
}

TEST(DimsTest, RejectsMismatchedOutputSpatialDims) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.output_dims = {1, 8, 6, 1}}),
              IsEmpty());
  EXPECT_THAT(GetSupportedUnpoolingNodes({.output_dims = {1, 6, 8, 1}}),
              IsEmpty());
}

TEST(DimsTest, Rejects5dInput) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.indices_dtype = kTfLiteInt32,
                                          .input_dims = {1, 2, 4, 4, 1},
                                          .output_dims = {1, 2, 8, 8, 1}}),
              IsEmpty());
}

TEST(DimsTest, Rejects6dInput) {
  StubContextBuilder context_builder;
  const int input =
      context_builder.AddTensor(kDefaultDtype, {1, 1, 4, 4, 1, 1});
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, {1, 1, 4, 4, 1, 1});
  const int output =
      context_builder.AddTensor(kDefaultDtype, {1, 1, 5, 5, 1, 1});

  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(DimsTest, Rejects2dInput) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, {4, 4});
  const int indices = context_builder.AddTensor(kTfLiteInt32, {4, 4});
  const int output = context_builder.AddTensor(kDefaultDtype, {5, 5});

  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(DimsTest, RejectsDiffDims) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, {1, 4, 4, 1});
  const int indices = context_builder.AddTensor(kTfLiteInt32, {1, 4, 4});
  const int output = context_builder.AddTensor(kDefaultDtype, {1, 8, 8, 1});

  const std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  context_builder.SetOpCustomInitialData(buffer.data(), buffer.size());
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

// Test suite for checking the params.
TEST(ParamsTest, RejectsNullParams) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int indices =
      context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int output =
      context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);

  context_builder.SetOpCustom("MaxUnpooling2D", /*version=*/1,
                              /*params=*/nullptr, {input, indices}, {output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(ParamsTest, SupportsLegacy32ByteMediaPipeParams) {
  // Legacy MediaPipe models (e.g., hair_segmentation.tflite) store 32-byte
  // TfLitePoolParams before width_offset/height_offset were added.
  EXPECT_THAT(
      GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer(
                                      {
                                          .padding = kTfLitePaddingValid,
                                          .stride_width = 2,
                                          .stride_height = 2,
                                          .filter_width = 2,
                                          .filter_height = 2,
                                          .activation = kTfLiteActNone,
                                      },
                                      /*buffer_size=*/32)}),
      ElementsAre(0));
}

TEST(ParamsTest, RejectsTruncatedParams) {
  EXPECT_THAT(
      GetSupportedUnpoolingNodes(
          {.buffer = CreateUnpooling2dBuffer(
               {
                   .padding = kTfLitePaddingValid,
                   .stride_width = 2,
                   .stride_height = 2,
                   .filter_width = 2,
                   .filter_height = 2,
                   .activation = kTfLiteActNone,
               },
               /*buffer_size=*/offsetof(TfLitePoolParams, computed) - 1)}),
      IsEmpty());
}

TEST(ParamsTest, RejectsNonPositiveFilterSize) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer({
                                              .padding = kTfLitePaddingValid,
                                              .stride_width = 0,
                                              .stride_height = 2,
                                              .filter_width = 0,
                                              .filter_height = 2,
                                              .activation = kTfLiteActNone,
                                          })}),
              IsEmpty());
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer({
                                              .padding = kTfLitePaddingValid,
                                              .stride_width = 2,
                                              .stride_height = 0,
                                              .filter_width = 2,
                                              .filter_height = 0,
                                              .activation = kTfLiteActNone,
                                          })}),
              IsEmpty());
}

TEST(ParamsTest, RejectsFilterStrideMismatch) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer({
                                              .padding = kTfLitePaddingValid,
                                              .stride_width = 2,
                                              .stride_height = 3,
                                              .filter_width = 2,
                                              .filter_height = 2,
                                              .activation = kTfLiteActNone,
                                          })}),
              IsEmpty());
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer({
                                              .padding = kTfLitePaddingValid,
                                              .stride_width = 3,
                                              .stride_height = 2,
                                              .filter_width = 2,
                                              .filter_height = 2,
                                              .activation = kTfLiteActNone,
                                          })}),
              IsEmpty());
}

TEST(ParamsTest, RejectsUnknownAndSamePadding) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer({
                                              .padding = kTfLitePaddingUnknown,
                                              .stride_width = 2,
                                              .stride_height = 2,
                                              .filter_width = 2,
                                              .filter_height = 2,
                                              .activation = kTfLiteActNone,
                                          })}),
              IsEmpty());
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer({
                                              .padding = kTfLitePaddingSame,
                                              .stride_width = 2,
                                              .stride_height = 2,
                                              .filter_width = 2,
                                              .filter_height = 2,
                                              .activation = kTfLiteActNone,
                                          })}),
              IsEmpty());
}

TEST(ParamsTest, SupportsSigmoidFusedActivation) {
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = CreateUnpooling2dBuffer({
                                              .padding = kTfLitePaddingValid,
                                              .stride_width = 2,
                                              .stride_height = 2,
                                              .filter_width = 2,
                                              .filter_height = 2,
                                              .activation = kTfLiteActSigmoid,
                                          })}),
              ElementsAre(0));
}

TEST(ParamsTest, RejectsUnsupportedFusedActivation) {
  std::vector<uint8_t> buffer = CreateUnpooling2dBuffer();
  const int invalid_activation = 7;
  std::memcpy(buffer.data() + offsetof(TfLitePoolParams, activation),
              &invalid_activation, sizeof(invalid_activation));
  EXPECT_THAT(GetSupportedUnpoolingNodes({.buffer = std::move(buffer)}),
              IsEmpty());
}

}  // namespace
}  // namespace litert::ml_drift::ir
