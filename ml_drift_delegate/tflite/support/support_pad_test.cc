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
#include <cstdint>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/support/stub_context.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"

namespace litert::ml_drift::ir {

extern std::vector<int> GetSupportedNodes(TfLiteContext*,
                                          const IrModelBuilderOptions&);

namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

constexpr IrModelBuilderOptions kDefaultOptions = {};

template <typename T>
void SetConstData(TfLiteContext* context, int tensor_idx,
                  std::vector<T>& data) {
  context->tensors[tensor_idx].data.data = data.data();
  context->tensors[tensor_idx].bytes = data.size() * sizeof(T);
}

void SetConstInt32Data(TfLiteContext* context, int tensor_idx,
                       std::vector<int32_t>& data) {
  SetConstData(context, tensor_idx, data);
}

//
// PAD op
//
TEST(PadSupportTest, Pad) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, Pad1D) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {1, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {7});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {1, 2};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, Pad2D) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {5, 8});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {1, 2, 3, 1};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, Pad3D) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 3, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {3, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {5, 10, 15});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {1, 2, 3, 4, 5, 6};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, Pad2DDim0Eq1ZeroBatchPadding) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 7});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 2};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, SupportsDim0Eq1NonZeroBatchPadding) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {1, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, SupportsDim0Eq1NonZeroBatchPadAfter) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, RejectsNegativePaddings) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {-1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsNegativePadAfter) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {1, -1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsMissingPaddingsData) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsTruncatedPaddingsBytes) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  context->tensors[paddings].bytes = 3 * sizeof(int32_t);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsInt64Paddings) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt64, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int64_t> paddings_data = {0, 0, 0, 0};
  SetConstData(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsNullInputDims) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  TfLiteIntArray* saved_dims = context->tensors[input].dims;
  context->tensors[input].dims = nullptr;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[input].dims = saved_dims;
}

TEST(PadSupportTest, RejectsNullPaddingsDims) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  TfLiteIntArray* saved_dims = context->tensors[paddings].dims;
  context->tensors[paddings].dims = nullptr;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[paddings].dims = saved_dims;
}

TEST(PadSupportTest, RejectsMismatchedRuntimeInputOutputDtype) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat16, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsOversizedUnalignedPaddingsBytes) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  context->tensors[paddings].bytes = 4 * sizeof(int32_t) + 1;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsZeroDim0WithBatchPadding) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {0, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsNegativeInputDimOnPadV2) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {-1, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  float const_val = 0.0f;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteFloat32, &const_val);
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsNullOutputDimsOnPad) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  TfLiteIntArray* saved_dims = context->tensors[output].dims;
  context->tensors[output].dims = nullptr;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[output].dims = saved_dims;
}

TEST(PadSupportTest, RejectsMismatchedOutputRankOnPad) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 4});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsMismatchedOutputShapeOnPad) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 4});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 9});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsOverflowingOutputShapeOnPad) {
  StubContextBuilder context_builder;
  // 2000000000 + 1500000000 + 800000000 = 4300000000 = 2^32 + 5032704, which
  // would wrap around to 5032704 in 32-bit arithmetic.
  const int input = context_builder.AddTensor(kTfLiteFloat32, {2, 2000000000});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {2, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {2, 5032704});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1500000000, 800000000};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, PadV2) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  float const_val = 0.0f;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteFloat32, &const_val);
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, PadMirror) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  TfLiteMirrorPaddingParams params = {
      .mode = kTfLiteMirrorPaddingReflect,
  };
  context_builder.SetOp(kTfLiteBuiltinMirrorPad, /*version=*/1,
                        /*params=*/&params,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, RejectsMirrorPadSymmetric) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  TfLiteMirrorPaddingParams params = {
      .mode = kTfLiteMirrorPaddingSymmetric,
  };
  context_builder.SetOp(kTfLiteBuiltinMirrorPad, /*version=*/1,
                        /*params=*/&params,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsMirrorPadOutOfBoundsPaddings) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 5, 4, 1});
  TfLiteMirrorPaddingParams params = {
      .mode = kTfLiteMirrorPaddingReflect,
  };
  context_builder.SetOp(kTfLiteBuiltinMirrorPad, /*version=*/1,
                        /*params=*/&params,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 2, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsMirrorPadPadAfterEqInputDim) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 5, 4, 1});
  TfLiteMirrorPaddingParams params = {
      .mode = kTfLiteMirrorPaddingReflect,
  };
  context_builder.SetOp(kTfLiteBuiltinMirrorPad, /*version=*/1,
                        /*params=*/&params,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 2, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsMirrorPadDimEq1NonZeroPad) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 1, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  TfLiteMirrorPaddingParams params = {
      .mode = kTfLiteMirrorPaddingReflect,
  };
  context_builder.SetOp(kTfLiteBuiltinMirrorPad, /*version=*/1,
                        /*params=*/&params,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 0, 0, 0, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsMirrorPadMismatchedOutputShape) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 8, 4, 1});
  TfLiteMirrorPaddingParams params = {
      .mode = kTfLiteMirrorPaddingReflect,
  };
  context_builder.SetOp(kTfLiteBuiltinMirrorPad, /*version=*/1,
                        /*params=*/&params,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, PadV2NoConstantValue) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, PadV2Float16ConstantValue) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat16, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  uint16_t const_val = 0;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteFloat16, &const_val);
  const int output = context_builder.AddTensor(kTfLiteFloat16, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, PadV2QuantizedInt8ConstantValue) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 2, 2, 1}, /*scale_size=*/1);
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int const_val_tensor =
      context_builder.AddQuantizedTensor(kTfLiteInt8, {1}, /*scale_size=*/1);
  context_builder.SetConst(const_val_tensor);
  const int output = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 4, 4, 1}, /*scale_size=*/1);
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  std::vector<int8_t> const_val_data = {0};
  SetConstData(context, const_val_tensor, const_val_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, RejectsPadV2UnsupportedConstantValueDtype) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteInt16, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  int16_t const_val = 0;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteInt16, &const_val);
  const int output = context_builder.AddTensor(kTfLiteInt16, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsPadV2Int32ConstantValue) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteInt32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  int32_t const_val = 0;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteInt32, &const_val);
  const int output = context_builder.AddTensor(kTfLiteInt32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsPadV2UnquantizedInt8ConstantValue) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteInt8, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  int8_t const_val = 0;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteInt8, &const_val);
  const int output = context_builder.AddTensor(kTfLiteInt8, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsPadV2PerChannelQuantizedConstantValue) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 2, 2, 1}, /*scale_size=*/1);
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int const_val_tensor =
      context_builder.AddQuantizedTensor(kTfLiteInt8, {1}, /*scale_size=*/2);
  context_builder.SetConst(const_val_tensor);
  const int output = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 4, 4, 1}, /*scale_size=*/1);
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  std::vector<int8_t> const_val_data = {0};
  SetConstData(context, const_val_tensor, const_val_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsPadV2NullConstantValueDims) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  float const_val = 0.0f;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteFloat32, &const_val);
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  TfLiteIntArray* saved_dims = context->tensors[const_val_tensor].dims;
  context->tensors[const_val_tensor].dims = nullptr;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[const_val_tensor].dims = saved_dims;
}

TEST(PadSupportTest, RejectsPadV2NegativeConstantValueDims) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int const_val_tensor =
      context_builder.AddConstTensor(kTfLiteFloat32, {-1, -1});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  std::vector<float> const_val_data = {0.0f};
  SetConstData(context, const_val_tensor, const_val_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsPadV2MissingOrWrongConstantValueBuffer) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  float const_val = 0.0f;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteFloat32, &const_val);
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  context->tensors[const_val_tensor].bytes = sizeof(float) + 4;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[const_val_tensor].bytes = sizeof(float);
  context->tensors[const_val_tensor].data.raw_const = nullptr;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, NonConstPadding) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, ConstInput) {
  StubContextBuilder context_builder;
  const int input =
      context_builder.AddConstTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<float> input_data(4, 1.0f);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, PadV2ConstInput) {
  StubContextBuilder context_builder;
  const int input =
      context_builder.AddConstTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  float const_val = 0.0f;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteFloat32, &const_val);
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<float> input_data(4, 1.0f);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, PadMirrorConstInput) {
  StubContextBuilder context_builder;
  const int input =
      context_builder.AddConstTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  TfLiteMirrorPaddingParams params = {
      .mode = kTfLiteMirrorPaddingReflect,
  };
  context_builder.SetOp(kTfLiteBuiltinMirrorPad, /*version=*/1,
                        /*params=*/&params,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<float> input_data(4, 1.0f);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, UnsupportedConstInputDtype) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddConstTensor(kTfLiteInt16, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteInt16, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int16_t> input_data(4, 1);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, MismatchedConstInputOutputDtype) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddConstTensor(kTfLiteInt32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> input_data(4, 1);
  SetConstInt32Data(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, Fp16ConstInputFp32Output) {
  StubContextBuilder context_builder;
  const int input =
      context_builder.AddConstTensor(kTfLiteFloat16, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<uint16_t> input_data(4, 0x3C00);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, QuantizedConstInput) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 2, 2, 1}, /*scale_size=*/1);
  context_builder.SetConst(input);
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 4, 4, 1}, /*scale_size=*/1);
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int8_t> input_data(4, 1);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), ElementsAre(0));
}

TEST(PadSupportTest, RejectsConstInputMissingDataOrWrongBytes) {
  StubContextBuilder context_builder;
  const int input =
      context_builder.AddConstTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());

  std::vector<float> input_data(4, 1.0f);
  SetConstData(context, input, input_data);
  context->tensors[input].bytes = 3 * sizeof(float);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, MalformedQuantizedConstInput) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddConstTensor(kTfLiteInt8, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddTensor(kTfLiteInt8, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int8_t> input_data(4, 1);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  context->tensors[input].quantization.type = kTfLiteAffineQuantization;
  context->tensors[input].quantization.params = nullptr;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsConstQuantizedInputEmptyScale) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 2, 2, 1}, /*scale_size=*/0);
  context_builder.SetConst(input);
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 4, 4, 1}, /*scale_size=*/1);
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int8_t> input_data(4, 1);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
}

TEST(PadSupportTest, RejectsConstQuantizedInputEmptyZeroPoint) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 2, 2, 1}, /*scale_size=*/1);
  context_builder.SetConst(input);
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  const int output = context_builder.AddQuantizedTensor(
      kTfLiteInt8, {1, 4, 4, 1}, /*scale_size=*/1);
  context_builder.SetOp(kTfLiteBuiltinPad, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int8_t> input_data(4, 1);
  SetConstData(context, input, input_data);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  auto* quant_params = static_cast<TfLiteAffineQuantization*>(
      context->tensors[input].quantization.params);
  TfLiteIntArray* saved_zero_point = quant_params->zero_point;
  TfLiteIntArray* empty_zero_point = TfLiteIntArrayCreate(0);
  quant_params->zero_point = empty_zero_point;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  quant_params->zero_point = saved_zero_point;
  TfLiteIntArrayFree(empty_zero_point);
}

TEST(PadSupportTest, RejectsUnquantizedIntegerPadV2ConstantValue) {
  int32_t i32_val = 7;
  uint8_t u8_val = 7;
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  {
    StubContextBuilder context_builder;
    const int input = context_builder.AddTensor(kTfLiteInt32, {1, 2, 2, 1});
    const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
    const int const_val =
        context_builder.AddScalarConstTensor(kTfLiteInt32, &i32_val);
    const int output = context_builder.AddTensor(kTfLiteInt32, {1, 4, 4, 1});
    context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/2,
                          /*params=*/nullptr,
                          /*inputs=*/{input, paddings, const_val},
                          /*outputs=*/{output});
    TfLiteContext* context = context_builder.Build();
    ASSERT_NE(context, nullptr);
    SetConstInt32Data(context, paddings, paddings_data);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
  {
    StubContextBuilder context_builder;
    const int input = context_builder.AddTensor(kTfLiteUInt8, {1, 2, 2, 1});
    const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
    const int const_val =
        context_builder.AddScalarConstTensor(kTfLiteUInt8, &u8_val);
    const int output = context_builder.AddTensor(kTfLiteUInt8, {1, 4, 4, 1});
    context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/2,
                          /*params=*/nullptr,
                          /*inputs=*/{input, paddings, const_val},
                          /*outputs=*/{output});
    TfLiteContext* context = context_builder.Build();
    ASSERT_NE(context, nullptr);
    SetConstInt32Data(context, paddings, paddings_data);
    EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  }
}

TEST(PadSupportTest, RejectsPadV2SparseConstantValue) {
  StubContextBuilder context_builder;
  const int input = context_builder.AddTensor(kTfLiteFloat32, {1, 2, 2, 1});
  const int paddings = context_builder.AddConstTensor(kTfLiteInt32, {4, 2});
  float const_val = 0.0f;
  const int const_val_tensor =
      context_builder.AddScalarConstTensor(kTfLiteFloat32, &const_val);
  const int output = context_builder.AddTensor(kTfLiteFloat32, {1, 4, 4, 1});
  context_builder.SetOp(kTfLiteBuiltinPadv2, /*version=*/1,
                        /*params=*/nullptr,
                        /*inputs=*/{input, paddings, const_val_tensor},
                        /*outputs=*/{output});
  TfLiteContext* context = context_builder.Build();
  ASSERT_NE(context, nullptr);
  std::vector<int32_t> paddings_data = {0, 0, 1, 1, 1, 1, 0, 0};
  SetConstInt32Data(context, paddings, paddings_data);
  TfLiteSparsity sparsity = {};
  context->tensors[const_val_tensor].sparsity = &sparsity;
  EXPECT_THAT(GetSupportedNodes(context, kDefaultOptions), IsEmpty());
  context->tensors[const_val_tensor].sparsity = nullptr;
}
}  // namespace
}  // namespace litert::ml_drift::ir
