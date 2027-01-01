/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include <stdint.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tflite/core/c/common.h"
#include "tflite/kernels/test_util.h"
#include "tflite/schema/schema_generated.h"

namespace tflite {
namespace ops {
namespace builtin {
namespace topk_v2 {
TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node);
}  // namespace topk_v2
}  // namespace builtin
}  // namespace ops
}  // namespace tflite

namespace tflite {
namespace {

using ::testing::ElementsAreArray;
using ::testing::IsEmpty;

using TfLiteIntArrayPtr =
    std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>;

void NoOpErrorReporter(TfLiteContext*, const char*, ...) {}

TfLiteIntArrayPtr MakeTfLiteIntArray(std::initializer_list<int> dims) {
  TfLiteIntArrayPtr array(TfLiteIntArrayCreate(dims.size()),
                          TfLiteIntArrayFree);
  int i = 0;
  for (const int dim : dims) {
    array->data[i++] = dim;
  }
  return array;
}

enum class TestType {
  kConst = 0,
  kDynamic = 1,
};

template <typename InputType>
class TopKV2OpModel : public SingleOpModel {
 public:
  TopKV2OpModel(int top_k, const std::vector<int>& input_shape,
                const std::vector<InputType>& input_data,
                TestType input_tensor_types,
                TensorType top_k_type = TensorType_INT32,
                TensorType output_index_type = TensorType_INT32,
                bool allocate_and_delegate = true) {
    input_ = AddInput(GetTensorType<InputType>());
    if (input_tensor_types == TestType::kDynamic) {
      top_k_ = AddInput(top_k_type);
    } else if (top_k_type == TensorType_INT16) {
      top_k_ =
          AddConstInput(TensorType_INT16, {static_cast<int16_t>(top_k)}, {1});
    } else if (top_k_type == TensorType_INT64) {
      top_k_ =
          AddConstInput(TensorType_INT64, {static_cast<int64_t>(top_k)}, {1});
    } else {
      top_k_ = AddConstInput(top_k_type, {top_k}, {1});
    }
    output_values_ = AddOutput(GetTensorType<InputType>());
    output_indexes_ = AddOutput(output_index_type);
    SetBuiltinOp(BuiltinOperator_TOPK_V2, BuiltinOptions_TopKV2Options, 0);
    BuildInterpreter({input_shape, {1}}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/true, allocate_and_delegate);

    if (allocate_and_delegate && !input_data.empty()) {
      PopulateTensor<InputType>(input_, input_data);
    }
    if (allocate_and_delegate && input_tensor_types == TestType::kDynamic) {
      if (top_k_type == TensorType_INT16) {
        PopulateTensor<int16_t>(top_k_, {static_cast<int16_t>(top_k)});
      } else {
        PopulateTensor<int32_t>(top_k_, {top_k});
      }
    }
  }

  std::vector<int32_t> GetIndexes() {
    return ExtractVector<int32_t>(output_indexes_);
  }
  std::vector<int16_t> GetInt16Indexes() {
    return ExtractVector<int16_t>(output_indexes_);
  }

  std::vector<InputType> GetValues() {
    return ExtractVector<InputType>(output_values_);
  }
  int input() const { return input_; }
  int top_k() const { return top_k_; }

 protected:
  int input_;
  int top_k_;
  int output_indexes_;
  int output_values_;
};

class TopKV2OpTest : public ::testing::TestWithParam<TestType> {};

// The test where the tensor dimension is equal to top.
TEST_P(TopKV2OpTest, EqualFloat) {
  TopKV2OpModel<float> m(2, {2, 2}, {-2.0, 0.2, 0.8, 0.1}, GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({1, 0, 0, 1}));
  EXPECT_THAT(m.GetValues(),
              ElementsAreArray(ArrayFloatNear({0.2, -2.0, 0.8, 0.1})));
}

// Test when internal dimension is k+1.
TEST_P(TopKV2OpTest, BorderFloat) {
  TopKV2OpModel<float> m(2, {2, 3}, {-2.0, -3.0, 0.2, 0.8, 0.1, -0.1},
                         GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({2, 0, 0, 1}));
  EXPECT_THAT(m.GetValues(),
              ElementsAreArray(ArrayFloatNear({0.2, -2.0, 0.8, 0.1})));
}
// Test when internal dimension is higher than k.
TEST_P(TopKV2OpTest, LargeFloat) {
  TopKV2OpModel<float> m(
      2, {2, 4}, {-2.0, -3.0, -4.0, 0.2, 0.8, 0.1, -0.1, -0.8}, GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({3, 0, 0, 1}));
  EXPECT_THAT(m.GetValues(),
              ElementsAreArray(ArrayFloatNear({0.2, -2.0, 0.8, 0.1})));
}

// Test 1D case.
TEST_P(TopKV2OpTest, VectorFloat) {
  TopKV2OpModel<float> m(2, {8}, {-2.0, -3.0, -4.0, 0.2, 0.8, 0.1, -0.1, -0.8},
                         GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({4, 3}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray(ArrayFloatNear({0.8, 0.2})));
}

// Check that int32_t works.
TEST_P(TopKV2OpTest, TypeInt32) {
  TopKV2OpModel<int32_t> m(2, {2, 3}, {1, 2, 3, 10251, 10250, 10249},
                           GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({2, 1, 0, 1}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray({3, 2, 10251, 10250}));
}

INSTANTIATE_TEST_SUITE_P(TopKV2OpTest, TopKV2OpTest,
                         ::testing::Values(TestType::kConst,
                                           TestType::kDynamic));

// Check that uint8_t works.
TEST_P(TopKV2OpTest, TypeUint8) {
  TopKV2OpModel<uint8_t> m(2, {2, 3}, {1, 2, 3, 251, 250, 249}, GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({2, 1, 0, 1}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray({3, 2, 251, 250}));
}

TEST_P(TopKV2OpTest, TypeInt8) {
  TopKV2OpModel<int8_t> m(2, {2, 3}, {1, 2, 3, -126, 125, -24}, GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({2, 1, 1, 2}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray({3, 2, 125, -24}));
}

// Check that int64 works.
TEST_P(TopKV2OpTest, TypeInt64) {
  TopKV2OpModel<int64_t> m(2, {2, 3}, {1, 2, 3, -1, -2, -3}, GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({2, 1, 0, 1}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray({3, 2, -1, -2}));
}

// Test case for k = 0
TEST_P(TopKV2OpTest, KIsZeroFloat) {
  TopKV2OpModel<float> m(                 // top_k = 0
      0, {2, 3},                          // input_shape
      {-2.0, -3.0, 0.2, 0.8, 0.1, -0.1},  // input_data
      GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), IsEmpty());
  EXPECT_THAT(m.GetValues(), IsEmpty());
}

// Test case for k < 0
TEST_P(TopKV2OpTest, KIsNegativeFloat) {
  TopKV2OpModel<float> m(                 // top_k = -1
      -1, {2, 3},                         // input_shape
      {-2.0, -3.0, 0.2, 0.8, 0.1, -0.1},  // input_data
      GetParam());
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), IsEmpty());
  EXPECT_THAT(m.GetValues(), IsEmpty());
}

TEST(TopKV2OpEdgeTest, Int16TopKTypeWorks) {
  TopKV2OpModel<float> m(2, {1, 3}, {1.0f, 3.0f, 2.0f}, TestType::kConst,
                         TensorType_INT16);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({1, 2}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray(ArrayFloatNear({3.0f, 2.0f})));
}

TEST(TopKV2OpEdgeTest, Int16OutputIndexesFloat) {
  TopKV2OpModel<float> m(
      2, {2, 4}, {-2.0, -3.0, -4.0, 0.2, 0.8, 0.1, -0.1, -0.8},
      TestType::kDynamic, TensorType_INT32, TensorType_INT16);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetInt16Indexes(), ElementsAreArray({3, 0, 0, 1}));
  EXPECT_THAT(m.GetValues(),
              ElementsAreArray(ArrayFloatNear({0.2, -2.0, 0.8, 0.1})));
}

TEST(TopKV2OpEdgeTest, Int16OutputIndexesWholeRowsInt8) {
  TopKV2OpModel<int8_t> m(3, {2, 3}, {5, -7, 5, 1, 2, 3}, TestType::kConst,
                          TensorType_INT32, TensorType_INT16);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetInt16Indexes(), ElementsAreArray({0, 2, 1, 2, 1, 0}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray({5, 5, -7, 3, 2, 1}));
}

TEST(TopKV2OpEdgeTest, Int16OutputIndexAtTypeLimit) {
  std::vector<float> input(32767, 0.0f);
  input[32766] = 1.0f;
  TopKV2OpModel<float> m(1, {1, 32767}, input, TestType::kDynamic,
                         TensorType_INT32, TensorType_INT16);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetInt16Indexes(), ElementsAreArray({32766}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray(ArrayFloatNear({1.0f})));
}

TEST(TopKV2OpEdgeTest, UnsupportedTopKTypeRejectedByPrepare) {
  TopKV2OpModel<float> m(1, {1, 3}, {1.0f, 3.0f, 2.0f}, TestType::kConst,
                         TensorType_INT64, TensorType_INT32,
                         /*allocate_and_delegate=*/false);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(TopKV2OpEdgeTest, Int16OutputIndexRejectsLargeNonEmptyRow) {
  std::vector<float> input(32768, 0.0f);
  input[32767] = 1.0f;
  TopKV2OpModel<float> m(1, {1, 32768}, input, TestType::kDynamic,
                         TensorType_INT32, TensorType_INT16);
  EXPECT_EQ(m.Invoke(), kTfLiteError);
}

TEST(TopKV2OpEdgeTest, Rank64SmallTensorWorks) {
  std::vector<int> input_shape(64, 1);
  input_shape.back() = 3;
  TopKV2OpModel<float> m(2, input_shape, {1.0f, 3.0f, 2.0f},
                         TestType::kDynamic);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({1, 2}));
  EXPECT_THAT(m.GetValues(), ElementsAreArray(ArrayFloatNear({3.0f, 2.0f})));
}

TEST(TopKV2OpEdgeTest, IntermediateRowProductOverflowRejected) {
  auto input_dims = MakeTfLiteIntArray(
      {std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 0, 1});
  auto top_k_dims = MakeTfLiteIntArray({1});
  auto output_dims = MakeTfLiteIntArray({0});
  auto inputs = MakeTfLiteIntArray({0, 1});
  auto outputs = MakeTfLiteIntArray({2, 3});

  float input_data = 0.0f;
  int32_t top_k = 1;
  float output_value = 0.0f;
  int32_t output_index = 0;
  TfLiteTensor tensors[4] = {};
  tensors[0].type = kTfLiteFloat32;
  tensors[0].data.f = &input_data;
  tensors[0].dims = input_dims.get();
  tensors[0].allocation_type = kTfLiteArenaRw;
  tensors[1].type = kTfLiteInt32;
  tensors[1].data.i32 = &top_k;
  tensors[1].dims = top_k_dims.get();
  tensors[1].allocation_type = kTfLiteArenaRw;
  tensors[2].type = kTfLiteFloat32;
  tensors[2].data.f = &output_value;
  tensors[2].dims = output_dims.get();
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[3].type = kTfLiteInt32;
  tensors[3].data.i32 = &output_index;
  tensors[3].dims = output_dims.get();
  tensors[3].allocation_type = kTfLiteArenaRw;

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 4;
  context.ReportError = NoOpErrorReporter;

  TfLiteNode node = {};
  node.inputs = inputs.get();
  node.outputs = outputs.get();

  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);
}

TEST(TopKV2OpEdgeTest, StaticEvalValidControlSucceeds) {
  auto input_dims = MakeTfLiteIntArray({1, 3});
  auto top_k_dims = MakeTfLiteIntArray({1});
  auto output_dims = MakeTfLiteIntArray({1, 2});
  auto inputs = MakeTfLiteIntArray({0, 1});
  auto outputs = MakeTfLiteIntArray({2, 3});

  float input_data[3] = {1.0f, 3.0f, 2.0f};
  int32_t top_k = 2;
  float output_values[2] = {0.0f, 0.0f};
  int32_t output_indexes[2] = {0, 0};
  TfLiteTensor tensors[4] = {};
  tensors[0].type = kTfLiteFloat32;
  tensors[0].data.f = input_data;
  tensors[0].bytes = sizeof(input_data);
  tensors[0].dims = input_dims.get();
  tensors[0].allocation_type = kTfLiteArenaRw;
  tensors[1].type = kTfLiteInt32;
  tensors[1].data.i32 = &top_k;
  tensors[1].bytes = sizeof(top_k);
  tensors[1].dims = top_k_dims.get();
  tensors[1].allocation_type = kTfLiteArenaRw;
  tensors[2].type = kTfLiteFloat32;
  tensors[2].data.f = output_values;
  tensors[2].bytes = sizeof(output_values);
  tensors[2].dims = output_dims.get();
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[3].type = kTfLiteInt32;
  tensors[3].data.i32 = output_indexes;
  tensors[3].bytes = sizeof(output_indexes);
  tensors[3].dims = output_dims.get();
  tensors[3].allocation_type = kTfLiteArenaRw;

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 4;
  context.ReportError = NoOpErrorReporter;

  TfLiteNode node = {};
  node.inputs = inputs.get();
  node.outputs = outputs.get();

  ASSERT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteOk);
  EXPECT_THAT(output_values, ElementsAreArray(ArrayFloatNear({3.0f, 2.0f})));
  EXPECT_THAT(output_indexes, ElementsAreArray({1, 2}));
}

TEST(TopKV2OpEdgeTest, StaticEvalRejectsInvalidTopKAndOutputBounds) {
  auto input_dims = MakeTfLiteIntArray({1, 2});
  auto non_scalar_top_k_dims = MakeTfLiteIntArray({2});
  auto overflowing_top_k_dims = MakeTfLiteIntArray({46341, 46341});
  auto scalar_top_k_dims = MakeTfLiteIntArray({1});
  auto scalar_input_dims = MakeTfLiteIntArray({});
  auto output_dims_one = MakeTfLiteIntArray({1, 1});
  auto output_dims_two = MakeTfLiteIntArray({1, 2});
  auto output_dims_zero = MakeTfLiteIntArray({0});
  auto negative_output_dims = MakeTfLiteIntArray({-1, 2});
  auto overflowing_output_dims = MakeTfLiteIntArray({46341, 46341});
  auto two_rows_input_dims = MakeTfLiteIntArray({2, 2});
  auto inputs = MakeTfLiteIntArray({0, 1});
  auto outputs = MakeTfLiteIntArray({2, 3});

  float input_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  int32_t top_k_pair[2] = {1, 1};
  float output_values[2] = {0.0f, 0.0f};
  int32_t output_indexes[2] = {0, 0};
  TfLiteTensor tensors[4] = {};
  tensors[0].type = kTfLiteFloat32;
  tensors[0].data.f = input_data;
  tensors[0].bytes = sizeof(input_data);
  tensors[0].dims = input_dims.get();
  tensors[0].allocation_type = kTfLiteArenaRw;
  tensors[1].type = kTfLiteInt32;
  tensors[1].data.i32 = top_k_pair;
  tensors[1].bytes = sizeof(top_k_pair);
  tensors[1].dims = non_scalar_top_k_dims.get();
  tensors[1].allocation_type = kTfLiteArenaRw;
  tensors[2].type = kTfLiteFloat32;
  tensors[2].data.f = output_values;
  tensors[2].bytes = sizeof(output_values);
  tensors[2].dims = output_dims_one.get();
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[3].type = kTfLiteInt32;
  tensors[3].data.i32 = output_indexes;
  tensors[3].bytes = sizeof(output_indexes);
  tensors[3].dims = output_dims_one.get();
  tensors[3].allocation_type = kTfLiteArenaRw;

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = 4;
  context.ReportError = NoOpErrorReporter;

  TfLiteNode node = {};
  node.inputs = inputs.get();
  node.outputs = outputs.get();

  // Case 1: top_k tensor with 2 elements or overflowing dims must be rejected.
  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);
  tensors[1].dims = overflowing_top_k_dims.get();
  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);

  // Case 2: k > row_size on static tensors must be rejected.
  int32_t k_too_large = 2;
  tensors[0].dims = output_dims_one.get();
  tensors[1].data.i32 = &k_too_large;
  tensors[1].dims = scalar_top_k_dims.get();
  tensors[2].dims = output_dims_two.get();
  tensors[3].dims = output_dims_two.get();
  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);

  // Case 3: output tensor element count smaller than num_rows * k, negative, or
  // overflowing int must be rejected.
  int32_t k_one = 1;
  tensors[0].dims = two_rows_input_dims.get();
  tensors[1].data.i32 = &k_one;
  tensors[2].dims = output_dims_one.get();
  tensors[3].dims = output_dims_one.get();
  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);
  tensors[2].dims = negative_output_dims.get();
  tensors[3].dims = negative_output_dims.get();
  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);
  tensors[2].dims = overflowing_output_dims.get();
  tensors[3].dims = overflowing_output_dims.get();
  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);

  // Case 4: rank-0 scalar input tensor must be rejected.
  int32_t k_zero = 0;
  tensors[0].dims = scalar_input_dims.get();
  tensors[1].data.i32 = &k_zero;
  tensors[2].dims = output_dims_zero.get();
  tensors[3].dims = output_dims_zero.get();
  EXPECT_EQ(ops::builtin::topk_v2::Eval(&context, &node), kTfLiteError);
}

TEST(TopKV2OpEdgeTest, PostPrepareTopKOrOutputMutationRejectedByInvoke) {
  // Through SingleOpModel::Invoke(), constant top_k leaves output_values
  // non-dynamic in Prepare(), so Eval() skips ResizeOutput() and relies on
  // TopKImpl() to enforce that runtime k and output metadata still match.
  TopKV2OpModel<float> m(2, {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                         TestType::kConst);
  TfLiteTensor* top_k_tensor = m.GetInputTensor(1);
  *GetTensorData<int32_t>(top_k_tensor) = 1;
  EXPECT_EQ(m.Invoke(), kTfLiteError);
  *GetTensorData<int32_t>(top_k_tensor) = 2;

  TfLiteTensor* out_values = m.GetOutputTensor(0);
  const size_t orig_bytes = out_values->bytes;
  out_values->bytes = sizeof(float);
  EXPECT_EQ(m.Invoke(), kTfLiteError);
  out_values->bytes = orig_bytes;

  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetIndexes(), ElementsAreArray({2, 1, 2, 1}));
  EXPECT_THAT(m.GetValues(),
              ElementsAreArray(ArrayFloatNear({3.0f, 2.0f, 6.0f, 5.0f})));
}

}  // namespace
}  // namespace tflite
