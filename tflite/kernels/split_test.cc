/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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
#include <sstream>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tflite/c/c_api_types.h"
#include "tflite/kernels/test_util.h"
#include "tflite/schema/schema_generated.h"

namespace tflite {
namespace {

using ::testing::ElementsAreArray;

constexpr int kAxisIsATensor = -1000;

enum class TestType {
  kConst = 0,
  kDynamic = 1,
};

class SplitOpModel : public SingleOpModel {
 public:
  SplitOpModel(const TensorData& input, int num_splits,
               int axis = kAxisIsATensor) {
    if (axis == kAxisIsATensor) {
      axis_ = AddInput({TensorType_INT32, {1}});
    } else {
      axis_ = AddConstInput(TensorType_INT32, {axis}, {1});
    }
    input_ = AddInput(input);
    for (int i = 0; i < num_splits; ++i) {
      outputs_.push_back(AddOutput(input.type));
    }
    SetBuiltinOp(BuiltinOperator_SPLIT, BuiltinOptions_SplitOptions,
                 CreateSplitOptions(builder_, num_splits).Union());
    if (axis == kAxisIsATensor) {
      BuildInterpreter({GetShape(axis_), GetShape(input_)});
    } else {
      BuildInterpreter({{}, GetShape(input_)});
    }
  }

  template <typename T>
  void SetInput(std::initializer_list<T> data) {
    PopulateTensor(input_, data);
  }
  void SetAxis(int axis) { PopulateTensor(axis_, {axis}); }

  template <typename T>
  std::vector<T> GetOutput(int i) {
    return ExtractVector<T>(outputs_[i]);
  }
  std::vector<int> GetOutputShape(int i) { return GetTensorShape(outputs_[i]); }

 private:
  int input_;
  int axis_;
  std::vector<int> outputs_;
};

class PrepareOnlySplitOpModel : public SingleOpModel {
 public:
  explicit PrepareOnlySplitOpModel(const std::vector<int>& input_shape,
                                   int axis) {
    axis_ = AddConstInput(TensorType_INT32, {axis}, {1});
    input_ = AddInput({TensorType_FLOAT32, input_shape});
    AddOutput(TensorType_FLOAT32);
    SetBuiltinOp(BuiltinOperator_SPLIT, BuiltinOptions_SplitOptions,
                 CreateSplitOptions(builder_, /*num_splits=*/1).Union());
    BuildInterpreter({{}, GetShape(input_)}, /*num_threads=*/1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  PrepareOnlySplitOpModel(const TensorData& axis_tensor,
                          const std::vector<int>& input_shape, int num_splits) {
    axis_ = AddInput(axis_tensor);
    input_ = AddInput({TensorType_FLOAT32, input_shape});
    for (int i = 0; i < num_splits; ++i) {
      AddOutput(TensorType_FLOAT32);
    }
    SetBuiltinOp(BuiltinOperator_SPLIT, BuiltinOptions_SplitOptions,
                 CreateSplitOptions(builder_, num_splits).Union());
    BuildInterpreter({GetShape(axis_), GetShape(input_)}, /*num_threads=*/1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  TfLiteStatus AllocateWithNullAxisData() {
    TfLiteTensor* t = interpreter_->tensor(axis_);
    char* saved_raw = t->data.raw;
    t->data.raw = nullptr;
    TfLiteStatus status = AllocateTensors();
    t->data.raw = saved_raw;
    return status;
  }

  struct OptionalInputTag {};

  PrepareOnlySplitOpModel(OptionalInputTag, bool omit_axis, bool omit_input) {
    axis_ = omit_axis ? AddNullInput()
                      : AddConstInput(TensorType_INT32, {0}, {1});
    input_ = omit_input ? AddNullInput() : AddInput({TensorType_FLOAT32, {4}});
    for (int i = 0; i < 2; ++i) {
      AddOutput(TensorType_FLOAT32);
    }
    SetBuiltinOp(BuiltinOperator_SPLIT, BuiltinOptions_SplitOptions,
                 CreateSplitOptions(builder_, /*num_splits=*/2).Union());
    BuildInterpreter(
        {{}, omit_input ? std::vector<int>{} : std::vector<int>{4}},
        /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
        /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  TfLiteStatus InvokeWithNullAxisData() {
    TfLiteTensor* t = interpreter_->tensor(axis_);
    char* saved_raw = t->data.raw;
    size_t saved_bytes = t->bytes;
    t->data.raw = nullptr;
    t->bytes = 0;
    TfLiteStatus status = Invoke();
    t->data.raw = saved_raw;
    t->bytes = saved_bytes;
    return status;
  }

  TfLiteStatus InvokeWithEmptyAxisShape() {
    TfLiteTensor* t = interpreter_->tensor(axis_);
    int saved_dim = t->dims->data[0];
    t->dims->data[0] = 0;
    TfLiteStatus status = Invoke();
    t->dims->data[0] = saved_dim;
    return status;
  }

 private:
  int input_;
  int axis_;
};

TEST(SplitAxisRangeTest, RejectsAxisOutsideInt16Range) {
  constexpr int kAxis = std::numeric_limits<int16_t>::max() + 1;
  const std::vector<int> input_shape(kAxis + 1, 1);
  PrepareOnlySplitOpModel const_axis_model(input_shape, kAxis);
  EXPECT_EQ(const_axis_model.AllocateTensors(), kTfLiteError);

  SplitOpModel dynamic_axis_model({TensorType_FLOAT32, input_shape},
                                  /*num_splits=*/1);
  dynamic_axis_model.SetAxis(/*axis=*/-1);
  EXPECT_EQ(dynamic_axis_model.Invoke(), kTfLiteError);
}

TEST(SplitAxisRangeTest, RejectsNonInt32OrNonScalarAxisAndZeroSplits) {
  PrepareOnlySplitOpModel int8_axis_model({TensorType_INT8, {1}}, {4},
                                          /*num_splits=*/2);
  EXPECT_EQ(int8_axis_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitOpModel multi_elem_axis_model({TensorType_INT32, {2}}, {4},
                                                /*num_splits=*/2);
  EXPECT_EQ(multi_elem_axis_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitOpModel empty_axis_model({TensorType_INT32, {0}}, {4},
                                           /*num_splits=*/2);
  EXPECT_EQ(empty_axis_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitOpModel zero_splits_model({TensorType_INT32, {1}}, {4},
                                            /*num_splits=*/0);
  EXPECT_EQ(zero_splits_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitOpModel scalar_axis_model({TensorType_INT32, {}}, {4},
                                            /*num_splits=*/2);
  EXPECT_EQ(scalar_axis_model.AllocateTensors(), kTfLiteOk);
}

TEST(SplitAxisRangeTest, RejectsNullAxisData) {
  PrepareOnlySplitOpModel const_prepare_model({4}, /*axis=*/0);
  EXPECT_EQ(const_prepare_model.AllocateWithNullAxisData(), kTfLiteError);

  PrepareOnlySplitOpModel dynamic_eval_model({TensorType_INT32, {1}}, {4},
                                             /*num_splits=*/2);
  ASSERT_EQ(dynamic_eval_model.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(dynamic_eval_model.InvokeWithNullAxisData(), kTfLiteError);

  PrepareOnlySplitOpModel const_eval_model({4}, /*axis=*/0);
  ASSERT_EQ(const_eval_model.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(const_eval_model.InvokeWithNullAxisData(), kTfLiteError);
}

TEST(SplitAxisRangeTest, RejectsOptionalRequiredInputsAndDynamicEmptyAxis) {
  PrepareOnlySplitOpModel missing_axis(
      PrepareOnlySplitOpModel::OptionalInputTag{}, /*omit_axis=*/true,
      /*omit_input=*/false);
  EXPECT_EQ(missing_axis.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitOpModel missing_input(
      PrepareOnlySplitOpModel::OptionalInputTag{}, /*omit_axis=*/false,
      /*omit_input=*/true);
  EXPECT_EQ(missing_input.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitOpModel valid(PrepareOnlySplitOpModel::OptionalInputTag{},
                                /*omit_axis=*/false, /*omit_input=*/false);
  EXPECT_EQ(valid.AllocateTensors(), kTfLiteOk);

  PrepareOnlySplitOpModel dyn_empty_axis({TensorType_INT32, {1}}, {4},
                                         /*num_splits=*/2);
  ASSERT_EQ(dyn_empty_axis.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(dyn_empty_axis.InvokeWithEmptyAxisShape(), kTfLiteError);
}

template <typename T>
void Check(TestType test_type, int axis, int num_splits,
           std::initializer_list<int> input_shape,
           std::initializer_list<int> output_shape,
           const std::initializer_list<T>& input_data,
           const std::vector<std::initializer_list<T>>& output_data,
           const TensorType& type) {
  auto debug = [&](int i) {
    std::stringstream ss;
    ss << "for output tensor " << i << " axis=" << axis
       << " and num_splits=" << num_splits;
    return ss.str();
  };
  if (test_type == TestType::kDynamic) {
    SplitOpModel m({type, input_shape}, num_splits);
    m.SetInput(input_data);
    m.SetAxis(axis);
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    for (int i = 0; i < num_splits; ++i) {
      EXPECT_THAT(m.GetOutput<T>(i), ElementsAreArray(output_data[i]))
          << debug(i);
      EXPECT_THAT(m.GetOutputShape(i), ElementsAreArray(output_shape))
          << debug(i);
    }
  } else {
    SplitOpModel const_m({type, input_shape}, num_splits, axis);
    const_m.SetInput(input_data);
    ASSERT_EQ(const_m.Invoke(), kTfLiteOk);
    for (int i = 0; i < num_splits; ++i) {
      EXPECT_THAT(const_m.GetOutput<T>(i), ElementsAreArray(output_data[i]))
          << debug(i);
      EXPECT_THAT(const_m.GetOutputShape(i), ElementsAreArray(output_shape))
          << debug(i);
    }
  }
}

template <typename T>
class SplitOpTest : public ::testing::Test {
 public:
  static std::vector<TestType> range_;
};

template <>
std::vector<TestType> SplitOpTest<TestType>::range_{TestType::kConst,
                                                    TestType::kDynamic};

using DataTypes = ::testing::Types<float, int8_t, int16_t>;
TYPED_TEST_SUITE(SplitOpTest, DataTypes);

TYPED_TEST(SplitOpTest, FourDimensional) {
  for (TestType test_type : SplitOpTest<TestType>::range_) {
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/0, /*num_splits=*/2, {2, 2, 2, 2}, {1, 2, 2, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 3, 4, 5, 6, 7, 8},
                         {9, 10, 11, 12, 13, 14, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/1, /*num_splits=*/2, {2, 2, 2, 2}, {2, 1, 2, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 3, 4, 9, 10, 11, 12},
                         {5, 6, 7, 8, 13, 14, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/2, /*num_splits=*/2, {2, 2, 2, 2}, {2, 2, 1, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 5, 6, 9, 10, 13, 14},
                         {3, 4, 7, 8, 11, 12, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/3, /*num_splits=*/2, {2, 2, 2, 2}, {2, 2, 2, 1},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 3, 5, 7, 9, 11, 13, 15},
                         {2, 4, 6, 8, 10, 12, 14, 16},
                     },
                     GetTensorType<TypeParam>());
  }
}

TYPED_TEST(SplitOpTest, FourDimensionalInt8) {
  for (TestType test_type : SplitOpTest<TestType>::range_) {
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/0, /*num_splits=*/2, {2, 2, 2, 2}, {1, 2, 2, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 3, 4, 5, 6, 7, 8},
                         {9, 10, 11, 12, 13, 14, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/1, /*num_splits=*/2, {2, 2, 2, 2}, {2, 1, 2, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 3, 4, 9, 10, 11, 12},
                         {5, 6, 7, 8, 13, 14, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/2, /*num_splits=*/2, {2, 2, 2, 2}, {2, 2, 1, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 5, 6, 9, 10, 13, 14},
                         {3, 4, 7, 8, 11, 12, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/3, /*num_splits=*/2, {2, 2, 2, 2}, {2, 2, 2, 1},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 3, 5, 7, 9, 11, 13, 15},
                         {2, 4, 6, 8, 10, 12, 14, 16},
                     },
                     GetTensorType<TypeParam>());
  }
}

TYPED_TEST(SplitOpTest, FourDimensionalInt32) {
  for (TestType test_type : SplitOpTest<TestType>::range_) {
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/0, /*num_splits=*/2, {2, 2, 2, 2}, {1, 2, 2, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 3, 4, 5, 6, 7, 8},
                         {9, 10, 11, 12, 13, 14, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/1, /*num_splits=*/2, {2, 2, 2, 2}, {2, 1, 2, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 3, 4, 9, 10, 11, 12},
                         {5, 6, 7, 8, 13, 14, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/2, /*num_splits=*/2, {2, 2, 2, 2}, {2, 2, 1, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 5, 6, 9, 10, 13, 14},
                         {3, 4, 7, 8, 11, 12, 15, 16},
                     },
                     GetTensorType<TypeParam>());
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/3, /*num_splits=*/2, {2, 2, 2, 2}, {2, 2, 2, 1},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 3, 5, 7, 9, 11, 13, 15},
                         {2, 4, 6, 8, 10, 12, 14, 16},
                     },
                     GetTensorType<TypeParam>());
  }
}

TYPED_TEST(SplitOpTest, OneDimensional) {
  for (TestType test_type : SplitOpTest<TestType>::range_) {
    Check<TypeParam>(
        /*axis_as_tensor*/ test_type,
        /*axis=*/0, /*num_splits=*/8, {8}, {1}, {1, 2, 3, 4, 5, 6, 7, 8},
        {{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}}, GetTensorType<TypeParam>());
  }
}

TYPED_TEST(SplitOpTest, NegativeAxis) {
  for (TestType test_type : SplitOpTest<TestType>::range_) {
    Check<TypeParam>(/*axis_as_tensor*/ test_type,
                     /*axis=*/-4, /*num_splits=*/2, {2, 2, 2, 2}, {1, 2, 2, 2},
                     {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {
                         {1, 2, 3, 4, 5, 6, 7, 8},
                         {9, 10, 11, 12, 13, 14, 15, 16},
                     },
                     GetTensorType<TypeParam>());
  }
}

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
void TestFloat8Split(TensorType tensor_type) {
  Check<uint8_t>(TestType::kDynamic, /*axis=*/0, /*num_splits=*/2,
                 /*input_shape=*/{4}, /*output_shape=*/{2},
                 /*input_data=*/{0x00, 0x38, 0xbc, 0x7e},
                 /*output_data=*/{{0x00, 0x38}, {0xbc, 0x7e}}, tensor_type);
}

TEST(SplitOpTest, Float8) {
  TestFloat8Split(TensorType_FLOAT8_E4M3FN);
  TestFloat8Split(TensorType_FLOAT8_E5M2);
}
#endif

}  // namespace
}  // namespace tflite
