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
  kDynamic = 0,      // Both split_sizes and axis are dynamic
  kConstAxis = 1,    // split_sizes is dynamic and axis is constant
  kConstSplits = 2,  // Both split_sizes and axis are constant
};

class SplitVOpModel : public SingleOpModel {
 public:
  SplitVOpModel(const TensorData& input, const TensorData& size_splits,
                int num_splits, int axis,
                std::initializer_list<int> size_splits_data) {
    input_ = AddInput(input);
    if (size_splits_data.size() == 0) {
      size_splits_ = AddInput(size_splits);
    } else {
      size_splits_ = AddConstInput(size_splits, size_splits_data);
    }
    if (axis == kAxisIsATensor) {
      axis_ = AddInput({TensorType_INT32, {1}});
    } else {
      axis_ = AddConstInput(TensorType_INT32, {axis}, {1});
    }
    for (int i = 0; i < num_splits; ++i) {
      outputs_.push_back(AddOutput(input.type));
    }
    SetBuiltinOp(BuiltinOperator_SPLIT_V, BuiltinOptions_SplitVOptions,
                 CreateSplitVOptions(builder_, num_splits).Union());
    if (axis == kAxisIsATensor) {
      BuildInterpreter(
          {GetShape(input_), GetShape(size_splits_), GetShape(axis_)});
    } else {
      BuildInterpreter({GetShape(input_), GetShape(size_splits_), {}});
    }
  }

  template <typename T>
  void SetInput(std::initializer_list<T> data) {
    PopulateTensor<T>(input_, data);
  }
  void SetSizeSplits(std::initializer_list<int> data) {
    PopulateTensor(size_splits_, data);
  }
  void SetAxis(int axis) { PopulateTensor(axis_, {axis}); }

  template <typename T>
  std::vector<T> GetOutput(int i) {
    return ExtractVector<T>(outputs_[i]);
  }
  std::vector<int> GetOutputShape(int i) { return GetTensorShape(outputs_[i]); }

 private:
  int input_;
  int size_splits_;
  int axis_;
  std::vector<int> outputs_;
};

class PrepareOnlySplitVOpModel : public SingleOpModel {
 public:
  explicit PrepareOnlySplitVOpModel(const std::vector<int>& input_shape,
                                    int axis) {
    input_ = AddInput({TensorType_FLOAT32, input_shape});
    size_splits_ = AddConstInput(TensorType_INT32, {1}, {1});
    axis_ = AddConstInput(TensorType_INT32, {axis}, {1});
    AddOutput(TensorType_FLOAT32);
    SetBuiltinOp(BuiltinOperator_SPLIT_V, BuiltinOptions_SplitVOptions,
                 CreateSplitVOptions(builder_, /*num_splits=*/1).Union());
    BuildInterpreter({GetShape(input_), {}, {}}, /*num_threads=*/1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  PrepareOnlySplitVOpModel(const TensorData& axis_tensor, int num_splits) {
    input_ = AddInput({TensorType_FLOAT32, {4}});
    size_splits_ = AddInput({TensorType_INT32, {num_splits}});
    axis_ = AddInput(axis_tensor);
    for (int i = 0; i < num_splits; ++i) {
      AddOutput(TensorType_FLOAT32);
    }
    SetBuiltinOp(BuiltinOperator_SPLIT_V, BuiltinOptions_SplitVOptions,
                 CreateSplitVOptions(builder_, num_splits).Union());
    BuildInterpreter(
        {GetShape(input_), GetShape(size_splits_), GetShape(axis_)},
        /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
        /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  PrepareOnlySplitVOpModel(const std::vector<int>& input_shape,
                           const std::vector<int64_t>& const_int64_splits,
                           int axis) {
    const int num_splits = static_cast<int>(const_int64_splits.size());
    input_ = AddInput({TensorType_FLOAT32, input_shape});
    size_splits_ =
        AddConstInput(TensorType_INT64, const_int64_splits, {num_splits});
    axis_ = AddConstInput(TensorType_INT32, {axis}, {1});
    for (int i = 0; i < num_splits; ++i) {
      AddOutput(TensorType_FLOAT32);
    }
    SetBuiltinOp(BuiltinOperator_SPLIT_V, BuiltinOptions_SplitVOptions,
                 CreateSplitVOptions(builder_, num_splits).Union());
    BuildInterpreter({GetShape(input_), {}, {}}, /*num_threads=*/1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  TfLiteStatus AllocateWithNullAxisData() {
    return AllocateWithNullTensor(axis_);
  }

  TfLiteStatus AllocateWithNullSizeSplitsData() {
    return AllocateWithNullTensor(size_splits_);
  }

  TfLiteStatus InvokeWithNullAxisData() {
    return InvokeWithNullTensor(axis_);
  }

  struct OptionalInputTag {};

  PrepareOnlySplitVOpModel(OptionalInputTag, bool omit_input,
                           bool omit_size_splits, bool omit_axis) {
    input_ = omit_input ? AddNullInput() : AddInput({TensorType_FLOAT32, {4}});
    size_splits_ = omit_size_splits
                       ? AddNullInput()
                       : AddConstInput(TensorType_INT32, {2, 2}, {2});
    axis_ = omit_axis ? AddNullInput()
                      : AddConstInput(TensorType_INT32, {0}, {1});
    for (int i = 0; i < 2; ++i) {
      AddOutput(TensorType_FLOAT32);
    }
    SetBuiltinOp(BuiltinOperator_SPLIT_V, BuiltinOptions_SplitVOptions,
                 CreateSplitVOptions(builder_, /*num_splits=*/2).Union());
    BuildInterpreter(
        {omit_input ? std::vector<int>{} : std::vector<int>{4}, {}, {}},
        /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
        /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  TfLiteStatus InvokeWithNullSizeSplitsData() {
    return InvokeWithNullTensor(size_splits_);
  }

  TfLiteStatus InvokeWithEmptyAxisShape() {
    TfLiteTensor* t = interpreter_->tensor(axis_);
    int saved_dim = t->dims->data[0];
    t->dims->data[0] = 0;
    TfLiteStatus status = Invoke();
    t->dims->data[0] = saved_dim;
    return status;
  }

  TfLiteStatus InvokeWithShortSizeSplitsShape() {
    TfLiteTensor* t = interpreter_->tensor(size_splits_);
    int saved_dim = t->dims->data[0];
    t->dims->data[0] = 1;
    TfLiteStatus status = Invoke();
    t->dims->data[0] = saved_dim;
    return status;
  }

 private:
  TfLiteStatus AllocateWithNullTensor(int tensor_idx) {
    TfLiteTensor* t = interpreter_->tensor(tensor_idx);
    char* saved_raw = t->data.raw;
    t->data.raw = nullptr;
    TfLiteStatus status = AllocateTensors();
    t->data.raw = saved_raw;
    return status;
  }

  TfLiteStatus InvokeWithNullTensor(int tensor_idx) {
    TfLiteTensor* t = interpreter_->tensor(tensor_idx);
    char* saved_raw = t->data.raw;
    size_t saved_bytes = t->bytes;
    t->data.raw = nullptr;
    t->bytes = 0;
    TfLiteStatus status = Invoke();
    t->data.raw = saved_raw;
    t->bytes = saved_bytes;
    return status;
  }

  int input_;
  int size_splits_;
  int axis_;
};

class Int64SplitsSplitVOpModel : public SingleOpModel {
 public:
  Int64SplitsSplitVOpModel(std::initializer_list<int> input_shape,
                           int num_splits) {
    input_ = AddInput({TensorType_FLOAT32, input_shape});
    size_splits_ = AddInput({TensorType_INT64, {num_splits}});
    axis_ = AddInput({TensorType_INT32, {1}});
    for (int i = 0; i < num_splits; ++i) {
      AddOutput(TensorType_FLOAT32);
    }
    SetBuiltinOp(BuiltinOperator_SPLIT_V, BuiltinOptions_SplitVOptions,
                 CreateSplitVOptions(builder_, num_splits).Union());
    BuildInterpreter(
        {GetShape(input_), GetShape(size_splits_), GetShape(axis_)});
  }

  void SetInput(std::initializer_list<float> data) {
    PopulateTensor<float>(input_, data);
  }
  void SetSizeSplits(std::initializer_list<int64_t> data) {
    PopulateTensor<int64_t>(size_splits_, data);
  }
  void SetAxis(int axis) { PopulateTensor<int>(axis_, {axis}); }

  TfLiteStatus InvokeWithNullSizeSplitsData() {
    TfLiteTensor* t = interpreter_->tensor(size_splits_);
    char* saved_raw = t->data.raw;
    size_t saved_bytes = t->bytes;
    t->data.raw = nullptr;
    t->bytes = 0;
    TfLiteStatus status = Invoke();
    t->data.raw = saved_raw;
    t->bytes = saved_bytes;
    return status;
  }

 private:
  int input_;
  int size_splits_;
  int axis_;
};

TEST(SplitVAxisRangeTest, RejectsAxisOutsideInt16Range) {
  constexpr int kAxis = std::numeric_limits<int16_t>::max() + 1;
  const std::vector<int> input_shape(kAxis + 1, 1);
  PrepareOnlySplitVOpModel const_axis_model(input_shape, kAxis);
  EXPECT_EQ(const_axis_model.AllocateTensors(), kTfLiteError);

  SplitVOpModel dynamic_axis_model({TensorType_FLOAT32, input_shape},
                                   {TensorType_INT32, {1}},
                                   /*num_splits=*/1, kAxisIsATensor, {});
  dynamic_axis_model.SetSizeSplits({1});
  dynamic_axis_model.SetAxis(/*axis=*/-1);
  EXPECT_EQ(dynamic_axis_model.Invoke(), kTfLiteError);
}

TEST(SplitVAxisRangeTest, RejectsNegativeSizeSplits) {
  Int64SplitsSplitVOpModel m({4}, /*num_splits=*/3);
  m.SetInput({1.0f, 2.0f, 3.0f, 4.0f});
  m.SetSizeSplits({int64_t{1} << 32, -(int64_t{1} << 32), 4});
  m.SetAxis(/*axis=*/0);
  EXPECT_EQ(m.Invoke(), kTfLiteError);
}

TEST(SplitVAxisRangeTest, RejectsInt64SizeSplitsOverflow) {
  Int64SplitsSplitVOpModel m({4}, /*num_splits=*/4);
  m.SetInput({1.0f, 2.0f, 3.0f, 4.0f});
  m.SetSizeSplits({(int64_t{1} << 62) + 2, int64_t{1} << 62, int64_t{1} << 62,
                   (int64_t{1} << 62) + 2});
  m.SetAxis(/*axis=*/0);
  EXPECT_EQ(m.Invoke(), kTfLiteError);
}

TEST(SplitVAxisRangeTest, RejectsNonInt32OrNonScalarAxisAndZeroSplits) {
  PrepareOnlySplitVOpModel int8_axis_model(TensorData{TensorType_INT8, {1}},
                                           /*num_splits=*/2);
  EXPECT_EQ(int8_axis_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitVOpModel multi_elem_axis_model(
      TensorData{TensorType_INT32, {2}}, /*num_splits=*/2);
  EXPECT_EQ(multi_elem_axis_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitVOpModel empty_axis_model(TensorData{TensorType_INT32, {0}},
                                            /*num_splits=*/2);
  EXPECT_EQ(empty_axis_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitVOpModel zero_splits_model(TensorData{TensorType_INT32, {1}},
                                             /*num_splits=*/0);
  EXPECT_EQ(zero_splits_model.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitVOpModel scalar_axis_model(TensorData{TensorType_INT32, {}},
                                             /*num_splits=*/2);
  EXPECT_EQ(scalar_axis_model.AllocateTensors(), kTfLiteOk);
}

TEST(SplitVAxisRangeTest, RejectsNullAxisAndSizeSplitsData) {
  PrepareOnlySplitVOpModel const_prepare_axis_null({1}, /*axis=*/0);
  EXPECT_EQ(const_prepare_axis_null.AllocateWithNullAxisData(), kTfLiteError);

  PrepareOnlySplitVOpModel const_prepare_int32_splits_null({1}, /*axis=*/0);
  EXPECT_EQ(const_prepare_int32_splits_null.AllocateWithNullSizeSplitsData(),
            kTfLiteError);

  PrepareOnlySplitVOpModel const_prepare_int64_splits_null({4}, {2, 2},
                                                           /*axis=*/0);
  EXPECT_EQ(const_prepare_int64_splits_null.AllocateWithNullSizeSplitsData(),
            kTfLiteError);

  PrepareOnlySplitVOpModel dyn_axis_null(TensorData{TensorType_INT32, {1}},
                                         /*num_splits=*/2);
  ASSERT_EQ(dyn_axis_null.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(dyn_axis_null.InvokeWithNullAxisData(), kTfLiteError);

  Int64SplitsSplitVOpModel dyn_int64_splits_null({4}, /*num_splits=*/2);
  dyn_int64_splits_null.SetInput({1.0f, 2.0f, 3.0f, 4.0f});
  dyn_int64_splits_null.SetAxis(/*axis=*/0);
  EXPECT_EQ(dyn_int64_splits_null.InvokeWithNullSizeSplitsData(), kTfLiteError);

  PrepareOnlySplitVOpModel const_eval_axis_null({1}, /*axis=*/0);
  ASSERT_EQ(const_eval_axis_null.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(const_eval_axis_null.InvokeWithNullAxisData(), kTfLiteError);
}

TEST(SplitVAxisRangeTest,
     RejectsOptionalRequiredInputsAndDynamicShapeMismatch) {
  PrepareOnlySplitVOpModel missing_input(
      PrepareOnlySplitVOpModel::OptionalInputTag{}, /*omit_input=*/true,
      /*omit_size_splits=*/false, /*omit_axis=*/false);
  EXPECT_EQ(missing_input.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitVOpModel missing_splits(
      PrepareOnlySplitVOpModel::OptionalInputTag{}, /*omit_input=*/false,
      /*omit_size_splits=*/true, /*omit_axis=*/false);
  EXPECT_EQ(missing_splits.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitVOpModel missing_axis(
      PrepareOnlySplitVOpModel::OptionalInputTag{}, /*omit_input=*/false,
      /*omit_size_splits=*/false, /*omit_axis=*/true);
  EXPECT_EQ(missing_axis.AllocateTensors(), kTfLiteError);

  PrepareOnlySplitVOpModel valid(PrepareOnlySplitVOpModel::OptionalInputTag{},
                                 /*omit_input=*/false,
                                 /*omit_size_splits=*/false,
                                 /*omit_axis=*/false);
  EXPECT_EQ(valid.AllocateTensors(), kTfLiteOk);

  PrepareOnlySplitVOpModel dyn_empty_axis(TensorData{TensorType_INT32, {1}},
                                          /*num_splits=*/2);
  ASSERT_EQ(dyn_empty_axis.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(dyn_empty_axis.InvokeWithEmptyAxisShape(), kTfLiteError);

  PrepareOnlySplitVOpModel dyn_short_splits(TensorData{TensorType_INT32, {1}},
                                            /*num_splits=*/2);
  ASSERT_EQ(dyn_short_splits.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(dyn_short_splits.InvokeWithShortSizeSplitsShape(), kTfLiteError);
}

template <typename T>
void Check(TestType test_type, int axis, std::initializer_list<int> input_shape,
           std::initializer_list<int> size_splits_shape,
           std::vector<std::initializer_list<int>> output_shapes,
           const std::initializer_list<T>& input_data,
           const std::initializer_list<int>& size_splits_data,
           const std::vector<std::initializer_list<T>>& output_data) {
  int num_splits = size_splits_data.size();

  switch (test_type) {
    case TestType::kDynamic: {
      SplitVOpModel m({GetTensorType<T>(), input_shape},
                      {TensorType_INT32, size_splits_shape}, num_splits,
                      kAxisIsATensor, {/*size_splits is a tensor*/});
      m.SetInput<T>(input_data);
      m.SetSizeSplits(size_splits_data);
      m.SetAxis(axis);
      ASSERT_EQ(m.Invoke(), kTfLiteOk);
      for (int i = 0; i < num_splits; ++i) {
        EXPECT_THAT(m.GetOutput<T>(i), ElementsAreArray(output_data[i]));
        EXPECT_THAT(m.GetOutputShape(i), ElementsAreArray(output_shapes[i]));
      }
    } break;
    case TestType::kConstAxis: {
      SplitVOpModel m({GetTensorType<T>(), input_shape},
                      {TensorType_INT32, size_splits_shape}, num_splits, axis,
                      {/*size_splits is a tensor*/});
      m.SetInput<T>(input_data);
      m.SetSizeSplits(size_splits_data);
      ASSERT_EQ(m.Invoke(), kTfLiteOk);
      for (int i = 0; i < num_splits; ++i) {
        EXPECT_THAT(m.GetOutput<T>(i), ElementsAreArray(output_data[i]));
        EXPECT_THAT(m.GetOutputShape(i), ElementsAreArray(output_shapes[i]));
      }
    } break;
    case TestType::kConstSplits: {
      SplitVOpModel m({GetTensorType<T>(), input_shape},
                      {TensorType_INT32, size_splits_shape}, num_splits, axis,
                      size_splits_data);
      m.SetInput<T>(input_data);
      ASSERT_EQ(m.Invoke(), kTfLiteOk);
      for (int i = 0; i < num_splits; ++i) {
        EXPECT_THAT(m.GetOutputShape(i), ElementsAreArray(output_shapes[i]));
        if (output_data[i].size() != 0) {
          EXPECT_THAT(m.GetOutput<T>(i), ElementsAreArray(output_data[i]));
        }
      }
    } break;
  }
}

template <typename T>
class SplitVOpTypedTest : public ::testing::Test {};

using DataTypes = ::testing::Types<float, uint8_t, int8_t, int16_t, int32_t>;
TYPED_TEST_SUITE(SplitVOpTypedTest, DataTypes);

#define TYPED_SPLIT_V_TEST(TestSuiteName, CaseName)                    \
  template <typename TypeParam>                                        \
  void Check##TestSuiteName##CaseName(TestType test_type);             \
                                                                       \
  TYPED_TEST(TestSuiteName, Dynamic##CaseName) {                       \
    Check##TestSuiteName##CaseName<TypeParam>(TestType::kDynamic);     \
  }                                                                    \
  TYPED_TEST(TestSuiteName, ConstAxis##CaseName) {                     \
    Check##TestSuiteName##CaseName<TypeParam>(TestType::kConstAxis);   \
  }                                                                    \
  TYPED_TEST(TestSuiteName, ConstSplits##CaseName) {                   \
    Check##TestSuiteName##CaseName<TypeParam>(TestType::kConstSplits); \
  }                                                                    \
                                                                       \
  template <typename TypeParam>                                        \
  void Check##TestSuiteName##CaseName(TestType test_type)

TYPED_SPLIT_V_TEST(SplitVOpTypedTest, TwoDimensional) {
  // Input shape: {4, 3}
  // size_splits: {1, 1, 2}
  // axis: 0
  // We should have 3 outpus with shapes respectively:
  //  output 1 : {1, 3}
  //  output 2 : {1, 3}
  //  output 3 : {2, 3}
  Check<TypeParam>(test_type,
                   /*axis=*/0, {4, 3}, {3}, {{1, 3}, {1, 3}, {2, 3}},
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {1, 1, 2},
                   {{1, 2, 3}, {4, 5, 6}, {7, 8, 9, 10, 11, 12}});
}

TYPED_SPLIT_V_TEST(SplitVOpTypedTest, FourDimensional) {
  Check<TypeParam>(test_type,
                   /*axis=*/0, {2, 2, 2, 2}, {2}, {{1, 2, 2, 2}, {1, 2, 2, 2}},
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                   {1, 1},
                   {
                       {1, 2, 3, 4, 5, 6, 7, 8},
                       {9, 10, 11, 12, 13, 14, 15, 16},
                   });
  Check<TypeParam>(test_type,
                   /*axis=*/1, {2, 2, 2, 2}, {2}, {{2, 1, 2, 2}, {2, 1, 2, 2}},
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                   {1, -1},
                   {
                       {1, 2, 3, 4, 9, 10, 11, 12},
                       {5, 6, 7, 8, 13, 14, 15, 16},
                   });
  Check<TypeParam>(test_type,
                   /*axis=*/2, {2, 2, 2, 2}, {2}, {{2, 2, 1, 2}, {2, 2, 1, 2}},
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                   {1, 1},
                   {
                       {1, 2, 5, 6, 9, 10, 13, 14},
                       {3, 4, 7, 8, 11, 12, 15, 16},
                   });
  Check<TypeParam>(test_type,
                   /*axis=*/3, {2, 2, 2, 2}, {2}, {{2, 2, 2, 1}, {2, 2, 2, 1}},
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                   {1, 1},
                   {
                       {1, 3, 5, 7, 9, 11, 13, 15},
                       {2, 4, 6, 8, 10, 12, 14, 16},
                   });
}

TYPED_SPLIT_V_TEST(SplitVOpTypedTest, OneDimensional) {
  Check<TypeParam>(test_type,
                   /*axis=*/0, {8}, {8},
                   {{1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}},
                   {1, 2, 3, 4, 5, 6, 7, 8}, {1, 1, 1, 1, 1, 1, 1, 1},
                   {{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}});
}

TYPED_SPLIT_V_TEST(SplitVOpTypedTest, OneDimensional2) {
  Check<TypeParam>(test_type,
                   /*axis=*/0, {8}, {8},
                   {{1}, {1}, {1}, {1}, {1}, {1}, {2}, {0}},
                   {1, 2, 3, 4, 5, 6, 7, 8}, {1, 1, 1, 1, 1, 1, 2, -1},
                   {{1}, {2}, {3}, {4}, {5}, {6}, {7, 8}, {}});
}

TYPED_SPLIT_V_TEST(SplitVOpTypedTest, NegativeAxis) {
  Check<TypeParam>(test_type,
                   /*axis=*/-4, {2, 2, 2, 2}, {2}, {{1, 2, 2, 2}, {1, 2, 2, 2}},
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                   {1, 1},
                   {
                       {1, 2, 3, 4, 5, 6, 7, 8},
                       {9, 10, 11, 12, 13, 14, 15, 16},
                   });
}

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
void TestFloat8SplitV(TensorType tensor_type) {
  SplitVOpModel model({tensor_type, {4}}, {TensorType_INT32, {2}},
                      /*num_splits=*/2, /*axis=*/0,
                      /*size_splits_data=*/{2, 2});
  model.SetInput<uint8_t>({0x00, 0x38, 0xbc, 0x7e});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput<uint8_t>(0), ElementsAreArray({0x00, 0x38}));
  EXPECT_THAT(model.GetOutput<uint8_t>(1), ElementsAreArray({0xbc, 0x7e}));
}

TEST(SplitVOpTest, Float8) {
  TestFloat8SplitV(TensorType_FLOAT8_E4M3FN);
  TestFloat8SplitV(TensorType_FLOAT8_E5M2);
}
#endif

}  // namespace
}  // namespace tflite
