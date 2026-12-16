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
constexpr std::array<int, 4> kDefaultInputDims = {1, 1, 1, 8};
constexpr std::array<int, 4> kDefaultOutputDims = {1, 1, 1, 8};

class ReluOpTest : public testing::Test {};

TEST_F(ReluOpTest, SupportsFp32) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteFloat32, kDefaultInputDims);
  const int out = context_builder.AddTensor(kTfLiteFloat32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu, 2, nullptr, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReluOpTest, SupportsFp16) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteFloat16, kDefaultInputDims);
  const int out = context_builder.AddTensor(kTfLiteFloat16, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu, 2, nullptr, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReluOpTest, SupportsLeakyRelu) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  TfLiteLeakyReluParams params;
  params.alpha = 0.1f;
  context_builder.SetOp(kTfLiteBuiltinLeakyRelu, 2, &params, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReluOpTest, SupportsRelu0To1) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu0To1, 1, nullptr, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(ReluOpTest, RejectsWrongNumberOfInputs) {
  StubContextBuilder context_builder;
  const int in0 = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int in1 = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu, 2, nullptr, {in0, in1}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReluOpTest, RejectsWrongNumberOfOutputs) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu, 2, nullptr, {in}, {});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReluOpTest, RejectsUnsupportedDType) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kTfLiteInt32, kDefaultInputDims);
  const int out = context_builder.AddTensor(kTfLiteInt32, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu, 2, nullptr, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReluOpTest, RejectsConstInput) {
  StubContextBuilder context_builder;
  const int in =
      context_builder.AddConstTensor(kDefaultDtype, kDefaultInputDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu, 2, nullptr, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReluOpTest, RejectsWrongVersion) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int out = context_builder.AddTensor(kDefaultDtype, kDefaultOutputDims);
  context_builder.SetOp(kTfLiteBuiltinRelu, 3, nullptr, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST_F(ReluOpTest, RejectsMismatchedInputOutputShapes) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, kDefaultInputDims);
  const int out = context_builder.AddTensor(kDefaultDtype, {1, 1, 2, 8});
  context_builder.SetOp(kTfLiteBuiltinRelu, 2, nullptr, {in}, {out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

// Test suite for checking the number of dimensions.
class DimsTest : public testing::Test {};

TEST_F(DimsTest, Supports5d) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, {1, 2, 3, 4, 5});
  const int out = context_builder.AddTensor(kDefaultDtype, {1, 2, 3, 4, 5});
  context_builder.SetOp(kTfLiteBuiltinRelu, /*version=*/2, /*params=*/nullptr,
                        /*inputs=*/{in}, /*outputs=*/{out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(DimsTest, Supports0dScalar) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, {});
  const int out = context_builder.AddTensor(kDefaultDtype, {});
  context_builder.SetOp(kTfLiteBuiltinRelu, /*version=*/2, /*params=*/nullptr,
                        /*inputs=*/{in}, /*outputs=*/{out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST_F(DimsTest, Rejects6d) {
  StubContextBuilder context_builder;
  const int in = context_builder.AddTensor(kDefaultDtype, {1, 2, 3, 4, 5, 6});
  const int out = context_builder.AddTensor(kDefaultDtype, {1, 2, 3, 4, 5, 6});
  context_builder.SetOp(kTfLiteBuiltinRelu, /*version=*/2, /*params=*/nullptr,
                        /*inputs=*/{in}, /*outputs=*/{out});
  TfLiteContext* context = context_builder.Build();
  ASSERT_THAT(context, NotNull());
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

}  // namespace
}  // namespace litert::ml_drift::ir
