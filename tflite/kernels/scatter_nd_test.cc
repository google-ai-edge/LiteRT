/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include <gtest/gtest.h>
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "tflite/kernels/internal/reference/reference_ops.h"
#include "tflite/kernels/test_util.h"
#include "tflite/schema/schema_generated.h"

namespace tflite {
namespace {

using ::testing::ElementsAreArray;

class ScatterNdOpModel : public SingleOpModel {
 public:
  ScatterNdOpModel(const TensorData& indices, const TensorData& updates,
                   const TensorData& shape) {
    indices_ = AddInput(indices);
    updates_ = AddInput(updates);
    shape_ = AddInput(shape);
    // The output shares the quantization parameters of the updates.
    output_ = AddOutput({updates.type,
                         {},
                         updates.min,
                         updates.max,
                         updates.scale,
                         updates.zero_point});
    SetBuiltinOp(BuiltinOperator_SCATTER_ND, BuiltinOptions_ScatterNdOptions,
                 CreateScatterNdOptions(builder_).Union());
    BuildInterpreter(
        {GetShape(indices_), GetShape(updates_), GetShape(shape_)});
  }

  template <typename T>
  void SetIndices(std::initializer_list<T> data) {
    PopulateTensor<T>(indices_, data);
  }

  template <typename T>
  void SetUpdates(std::initializer_list<T> data) {
    PopulateTensor<T>(updates_, data);
  }

  template <typename T>
  void SetShape(std::initializer_list<T> data) {
    PopulateTensor<T>(shape_, data);
  }

  template <typename T>
  std::vector<T> GetOutput() {
    return ExtractVector<T>(output_);
  }

  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }

 protected:
  int indices_;
  int updates_;
  int shape_;
  int output_;
};

TEST(ScatterNdOpTest, ScatterElementIntoVector) {
  ScatterNdOpModel m({TensorType_INT32, {4, 1}}, {TensorType_FLOAT32, {4}},
                     {TensorType_INT32, {1}});
  m.SetIndices<int32_t>({4, 3, 1, 7});
  m.SetUpdates<float>({9, 10, 11, 12});
  m.SetShape<int32_t>({8});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({8}));
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray({0, 11, 0, 10, 9, 0, 0, 12}));
}

TEST(ScatterNdOpTest, ScatterMatrixIntoRank3Tensor) {
  ScatterNdOpModel m({TensorType_INT32, {2, 1}},
                     {TensorType_FLOAT32, {2, 4, 4}}, {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({0, 2});
  m.SetUpdates<float>({5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8,
                       5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8});
  m.SetShape<int32_t>({4, 4, 4});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({4, 4, 4}));
  EXPECT_THAT(
      m.GetOutput<float>(),
      ElementsAreArray({5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
}

TEST(ScatterNdOpTest, ScatterVectorIntoMatrix) {
  ScatterNdOpModel m({TensorType_INT32, {4, 1}}, {TensorType_FLOAT32, {4, 4}},
                     {TensorType_INT32, {2}});
  m.SetIndices<int32_t>({/*0*/ 9, /*1*/ 8, /*2*/ 0, /*3*/ 1});
  m.SetUpdates<float>({/*0*/ 1, 2, 3, 4,
                       /*1*/ 5, 6, 7, 8,
                       /*2*/ 9, 10, 11, 12,
                       /*3*/ 13, 14, 15, 16});
  m.SetShape<int32_t>({10, 4});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({10, 4}));
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray({/*0*/ 9,  10, 11, 12,
                                /*1*/ 13, 14, 15, 16,
                                /*2*/ 0,  0,  0,  0,
                                /*3*/ 0,  0,  0,  0,
                                /*4*/ 0,  0,  0,  0,
                                /*5*/ 0,  0,  0,  0,
                                /*6*/ 0,  0,  0,  0,
                                /*7*/ 0,  0,  0,  0,
                                /*8*/ 5,  6,  7,  8,
                                /*9*/ 1,  2,  3,  4}));
}

TEST(ScatterNdOpTest, ScatterMatricesIntoRank4Tensor) {
  ScatterNdOpModel m({TensorType_INT32, {2, 2, 2}},
                     {TensorType_FLOAT32, {2, 2, 2, 2}},
                     {TensorType_INT32, {4}});
  m.SetIndices<int32_t>(
      {/*0,0*/ 1, 1, /*0,1*/ 0, 1, /*1,0*/ 0, 0, /*1,1*/ 1, 0});
  m.SetUpdates<float>({/*0,0*/ 1, 2, 3, 4, /*0,1*/ 5, 6, 7, 8,
                       /*1,0*/ 9, 10, 11, 12, /*1,1*/ 13, 14, 15, 16});
  m.SetShape<int32_t>({2, 2, 2, 2});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 2, 2, 2}));
  EXPECT_THAT(m.GetOutput<float>(), ElementsAreArray({/*0, 0*/ 9, 10, 11, 12,
                                                      /*0, 1*/ 5, 6, 7, 8,
                                                      /*1, 0*/ 13, 14, 15, 16,
                                                      /*1, 1*/ 1, 2, 3, 4}));
}

TEST(ScatterNdOpTest, ScatterVectorIntoRank4Tensor) {
  ScatterNdOpModel m({TensorType_INT32, {2, 2, 3}},
                     {TensorType_FLOAT32, {2, 2, 5}}, {TensorType_INT32, {4}});
  m.SetIndices<int32_t>(
      {/*0,0*/ 2, 2, 2, /*0,1*/ 1, 0, 1, /*1,0*/ 0, 2, 0, /*1,0*/ 2, 2, 0});
  m.SetUpdates<float>(
      {/*0,0*/ 1,  2,  3,  4,  5,  /*0,1*/ 6,  7,  8,  9,  10,
       /*1,0*/ 11, 12, 13, 14, 15, /*1,1*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({3, 3, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({3, 3, 3, 5}));
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray({
                  /*0, 0, 0*/ 0,  0,  0,  0,  0,
                  /*0, 0, 1*/ 0,  0,  0,  0,  0,
                  /*0, 0, 2*/ 0,  0,  0,  0,  0,
                  /*0, 1, 0*/ 0,  0,  0,  0,  0,
                  /*0, 1, 1*/ 0,  0,  0,  0,  0,
                  /*0, 1, 2*/ 0,  0,  0,  0,  0,
                  /*0, 2, 0*/ 11, 12, 13, 14, 15,
                  /*0, 2, 1*/ 0,  0,  0,  0,  0,
                  /*0, 2, 2*/ 0,  0,  0,  0,  0,
                  /*1, 0, 0*/ 0,  0,  0,  0,  0,
                  /*1, 0, 1*/ 6,  7,  8,  9,  10,
                  /*1, 0, 2*/ 0,  0,  0,  0,  0,
                  /*1, 1, 0*/ 0,  0,  0,  0,  0,
                  /*1, 1, 1*/ 0,  0,  0,  0,  0,
                  /*1, 1, 2*/ 0,  0,  0,  0,  0,
                  /*1, 2, 0*/ 0,  0,  0,  0,  0,
                  /*1, 2, 1*/ 0,  0,  0,  0,  0,
                  /*1, 2, 2*/ 0,  0,  0,  0,  0,
                  /*2, 0, 0*/ 0,  0,  0,  0,  0,
                  /*2, 0, 1*/ 0,  0,  0,  0,  0,
                  /*2, 0, 2*/ 0,  0,  0,  0,  0,
                  /*2, 1, 0*/ 0,  0,  0,  0,  0,
                  /*2, 1, 1*/ 0,  0,  0,  0,  0,
                  /*2, 1, 2*/ 0,  0,  0,  0,  0,
                  /*2, 2, 0*/ 16, 17, 18, 19, 20,
                  /*2, 2, 1*/ 0,  0,  0,  0,  0,
                  /*2, 2, 2*/ 1,  2,  3,  4,  5,
              }));
}

TEST(ScatterNdOpTest, ScatterVectorIntoRank3Tensor) {
  ScatterNdOpModel m({TensorType_INT32, {4, 2}}, {TensorType_FLOAT32, {4, 5}},
                     {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({/*0*/ 0, 0, /*1*/ 1, 0, /*2*/ 0, 2, /*3*/ 1, 2});
  m.SetUpdates<float>(
      {/*0*/ 1,  2,  3,  4,  5,  /*1*/ 6,  7,  8,  9,  10,
       /*2*/ 11, 12, 13, 14, 15, /*3*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({2, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3, 5}));
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray({/*0, 0*/ 1,  2,  3,  4,  5,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 11, 12, 13, 14, 15,
                                /*1, 0*/ 6,  7,  8,  9,  10,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 16, 17, 18, 19, 20}));
}

TEST(ScatterNdOpTest, OverlappedIndicesSummed) {
  ScatterNdOpModel m({TensorType_INT32, {4, 2}}, {TensorType_FLOAT32, {4, 5}},
                     {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({/*0*/ 1, 0, /*1*/ 0, 2, /*2*/ 0, 2, /*3*/ 1, 0});
  m.SetUpdates<float>(
      {/*0*/ 1,  2,  3,  4,  5,  /*1*/ 6,  7,  8,  9,  10,
       /*2*/ 11, 12, 13, 14, 15, /*3*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({2, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3, 5}));
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray({/*0, 0*/ 0,  0,  0,  0,  0,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 17, 19, 21, 23, 25,
                                /*1, 0*/ 17, 19, 21, 23, 25,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 0,  0,  0,  0,  0}));
}

TEST(ScatterNdOpTest, Int32IndicesUint8Updates) {
  ScatterNdOpModel m({TensorType_INT32, {4, 2}}, {TensorType_UINT8, {4, 5}},
                     {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({/*0*/ 0, 0, /*1*/ 1, 0, /*2*/ 0, 2, /*3*/ 1, 2});
  m.SetUpdates<uint8_t>(
      {/*0*/ 1,  2,  3,  4,  5,  /*1*/ 6,  7,  8,  9,  10,
       /*2*/ 11, 12, 13, 14, 15, /*3*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({2, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3, 5}));
  EXPECT_THAT(m.GetOutput<uint8_t>(),
              ElementsAreArray({/*0, 0*/ 1,  2,  3,  4,  5,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 11, 12, 13, 14, 15,
                                /*1, 0*/ 6,  7,  8,  9,  10,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 16, 17, 18, 19, 20}));
}

TEST(ScatterNdOpTest, Int32IndicesInt8Updates) {
  ScatterNdOpModel m({TensorType_INT32, {4, 2}}, {TensorType_INT8, {4, 5}},
                     {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({/*0*/ 0, 0, /*1*/ 1, 0, /*2*/ 0, 2, /*3*/ 1, 2});
  m.SetUpdates<int8_t>(
      {/*0*/ 1,  2,  3,  4,  5,  /*1*/ 6,  7,  8,  9,  10,
       /*2*/ 11, 12, 13, 14, 15, /*3*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({2, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3, 5}));
  EXPECT_THAT(m.GetOutput<int8_t>(),
              ElementsAreArray({/*0, 0*/ 1,  2,  3,  4,  5,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 11, 12, 13, 14, 15,
                                /*1, 0*/ 6,  7,  8,  9,  10,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 16, 17, 18, 19, 20}));
}

TEST(ScatterNdOpTest, QuantizedInt8UnwrittenElementsAreZeroPoint) {
  // Scale 1/255 with zero point -128 represents [0, 1].
  ScatterNdOpModel m({TensorType_INT32, {2, 1}},
                     {TensorType_INT8, {2, 4}, 0, 0, 1.0f / 255, -128},
                     {TensorType_INT32, {2}});
  m.SetIndices<int32_t>({1, 3});
  m.SetUpdates<int8_t>({-64, -64, -64, -64, 127, 127, 127, 127});
  m.SetShape<int32_t>({4, 4});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({4, 4}));
  EXPECT_THAT(m.GetOutput<int8_t>(),
              ElementsAreArray({/*0*/ -128, -128, -128, -128,
                                /*1*/ -64, -64, -64, -64,
                                /*2*/ -128, -128, -128, -128,
                                /*3*/ 127, 127, 127, 127}));
}

TEST(ScatterNdOpTest, QuantizedUint8UnwrittenElementsAreZeroPoint) {
  ScatterNdOpModel m({TensorType_INT32, {2, 1}},
                     {TensorType_UINT8, {2, 4}, 0, 0, 0.5f, 100},
                     {TensorType_INT32, {2}});
  m.SetIndices<int32_t>({1, 3});
  m.SetUpdates<uint8_t>({0, 50, 100, 150, 200, 250, 255, 1});
  m.SetShape<int32_t>({4, 4});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({4, 4}));
  EXPECT_THAT(m.GetOutput<uint8_t>(),
              ElementsAreArray({/*0*/ 100, 100, 100, 100,
                                /*1*/ 0, 50, 100, 150,
                                /*2*/ 100, 100, 100, 100,
                                /*3*/ 200, 250, 255, 1}));
}

TEST(ScatterNdOpTest, QuantizedInt8OverlappedIndicesSummed) {
  ScatterNdOpModel m({TensorType_INT32, {3, 1}},
                     {TensorType_INT8, {3, 2}, 0, 0, 0.5f, -128},
                     {TensorType_INT32, {2}});
  m.SetIndices<int32_t>({2, 0, 2});
  // With zero point -128, -118 is 10 steps above zero and -108 is 20.
  m.SetUpdates<int8_t>({/*0*/ -118, -108, /*1*/ -128, 127, /*2*/ -108, -128});
  m.SetShape<int32_t>({3, 2});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({3, 2}));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAreArray({/*0*/ -128, 127,
                                                       /*1*/ -128, -128,
                                                       /*2*/ -98, -108}));
}

class PrepareOnlyScatterNdOpModel : public SingleOpModel {
 public:
  PrepareOnlyScatterNdOpModel(const TensorData& indices,
                              const TensorData& updates,
                              const TensorData& shape) {
    indices_ = AddInput(indices);
    updates_ = AddInput(updates);
    shape_ = AddInput(shape);
    output_ = AddOutput(updates.type);
    SetBuiltinOp(BuiltinOperator_SCATTER_ND, BuiltinOptions_ScatterNdOptions,
                 CreateScatterNdOptions(builder_).Union());
    BuildInterpreter({GetShape(indices_), GetShape(updates_), GetShape(shape_)},
                     /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  struct ConstShapeTag {};

  PrepareOnlyScatterNdOpModel(ConstShapeTag, const TensorData& indices,
                              const TensorData& updates,
                              const std::vector<int32_t>& const_shape_values) {
    indices_ = AddInput(indices);
    updates_ = AddInput(updates);
    shape_ = AddConstInput(TensorType_INT32, const_shape_values,
                           {static_cast<int>(const_shape_values.size())});
    output_ = AddOutput(updates.type);
    SetBuiltinOp(BuiltinOperator_SCATTER_ND, BuiltinOptions_ScatterNdOptions,
                 CreateScatterNdOptions(builder_).Union());
    BuildInterpreter({GetShape(indices_), GetShape(updates_), {}},
                     /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false,
                     /*allocate_and_delegate=*/false);
  }

  TfLiteStatus AllocateWithNullShapeData() {
    TfLiteTensor* t = interpreter_->tensor(shape_);
    char* saved_raw = t->data.raw;
    t->data.raw = nullptr;
    TfLiteStatus status = AllocateTensors();
    t->data.raw = saved_raw;
    return status;
  }

  TfLiteStatus InvokeWithNullShapeData() {
    TfLiteTensor* t = interpreter_->tensor(shape_);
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
  int indices_;
  int updates_;
  int shape_;
  int output_;
};

TEST(ScatterNdOpTest, RejectsDynamicShapeUnsupportedIndicesTypeAndScalarRank) {
  PrepareOnlyScatterNdOpModel int64_indices({TensorType_INT64, {1, 1}},
                                            {TensorType_INT32, {1}},
                                            {TensorType_INT64, {1}});
  EXPECT_EQ(int64_indices.AllocateTensors(), kTfLiteError);

  PrepareOnlyScatterNdOpModel scalar_indices({TensorType_INT32, {}},
                                             {TensorType_INT32, {1}},
                                             {TensorType_INT32, {1}});
  EXPECT_EQ(scalar_indices.AllocateTensors(), kTfLiteError);

  PrepareOnlyScatterNdOpModel valid_dynamic({TensorType_INT32, {1, 1}},
                                            {TensorType_INT32, {1}},
                                            {TensorType_INT32, {1}});
  EXPECT_EQ(valid_dynamic.AllocateTensors(), kTfLiteOk);
}

TEST(ScatterNdOpTest, RejectsOuterDimsExceedingUpdatesRank) {
  ScatterNdOpModel m({TensorType_INT32, {1, 1, 1, 1, 1, 1, 2}},
                     {TensorType_INT32, {1, 1, 1, 1, 1}},
                     {TensorType_INT32, {2}});
  m.SetIndices<int32_t>({0, 0});
  m.SetUpdates<int32_t>({1});
  m.SetShape<int32_t>({2, 2});
  EXPECT_EQ(m.Invoke(), kTfLiteError);
}

TEST(ScatterNdReferenceTest, PreservesQuantizedZeroPointOnPartialUpdate) {
  const RuntimeShape indices_shape({1, 1});
  const RuntimeShape updates_shape({1, 2});
  const RuntimeShape output_shape({2, 2});
  const int32_t indices[1] = {1};
  const int8_t updates[2] = {-64, 127};
  int8_t output[4] = {0, 0, 0, 0};
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int8_t>(
                indices_shape, indices, updates_shape, updates, output_shape,
                output, static_cast<int8_t>(-128))),
            kTfLiteOk);
  EXPECT_THAT(output, ElementsAreArray({-128, -128, -64, 127}));
}

TEST(ScatterNdReferenceTest, AcceptsEmptySlicesWithNullStorage) {
  const RuntimeShape indices_shape({0, 1});
  const RuntimeShape updates_shape({0});
  const RuntimeShape output_shape({0});
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                indices_shape, /*indices_data=*/nullptr, updates_shape,
                /*updates_data=*/nullptr, output_shape,
                /*output_data=*/nullptr)),
            kTfLiteOk);
}

TEST(ScatterNdReferenceTest, RejectsCheckedSliceCountOverflow) {
  constexpr int kDim = 1 << 30;
  const RuntimeShape indices_shape({kDim, kDim, 16, 1});
  const RuntimeShape updates_shape({kDim, kDim, 16});
  const RuntimeShape output_shape({1});
  int32_t output = 0;
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                indices_shape, /*indices_data=*/nullptr, updates_shape,
                /*updates_data=*/nullptr, output_shape, &output)),
            kTfLiteError);
}

TEST(ScatterNdReferenceTest, RejectsOuterDimsExceedingUpdatesRank) {
  const RuntimeShape indices_shape({1, 1, 1});
  const RuntimeShape updates_shape({1});
  const RuntimeShape output_shape({1});
  const int32_t indices[1] = {0};
  const int32_t updates[1] = {7};
  int32_t output[1] = {0};
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                indices_shape, indices, updates_shape, updates, output_shape,
                output)),
            kTfLiteError);
}

TEST(ScatterNdReferenceTest, RejectsScalarIndicesShape) {
  const RuntimeShape indices_shape(0);
  const RuntimeShape updates_shape({1});
  const RuntimeShape output_shape({1});
  int32_t updates = 1;
  int32_t output = 0;
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                indices_shape, /*indices_data=*/nullptr, updates_shape,
                &updates, output_shape, &output)),
            kTfLiteError);
}

TEST(ScatterNdReferenceTest, RejectsNullIndicesDataForNonEmptySlices) {
  const RuntimeShape indices_shape({1, 1});
  const RuntimeShape updates_shape({1});
  const RuntimeShape output_shape({2});
  const int32_t updates[1] = {7};
  int32_t output[2] = {0, 0};
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                indices_shape, /*indices_data=*/nullptr, updates_shape, updates,
                output_shape, output)),
            kTfLiteError);
}

TEST(ScatterNdReferenceTest, RejectsNullUpdatesDataForNonEmptySlices) {
  const RuntimeShape indices_shape({1, 1});
  const RuntimeShape updates_shape({1});
  const RuntimeShape output_shape({2});
  const int32_t indices[1] = {0};
  int32_t output[2] = {0, 0};
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                indices_shape, indices, updates_shape,
                /*updates_data=*/nullptr, output_shape, output)),
            kTfLiteError);
}

TEST(ScatterNdReferenceTest, RejectsNullOutputDataForNonEmptySlices) {
  const RuntimeShape indices_shape({1, 1});
  const RuntimeShape updates_shape({1});
  const RuntimeShape output_shape({2});
  const int32_t indices[1] = {0};
  const int32_t updates[1] = {7};
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                indices_shape, indices, updates_shape, updates, output_shape,
                /*output_data=*/nullptr)),
            kTfLiteError);

  // Also cover the post-fill null output_data conjunct when output_flat_size is
  // zero but slices and slice_size are non-empty.
  const RuntimeShape zero_nd_indices_shape({1, 0});
  const RuntimeShape zero_output_shape({0});
  EXPECT_EQ((reference_ops::ScatterNd<int32_t, int32_t>(
                zero_nd_indices_shape, /*indices_data=*/nullptr, updates_shape,
                updates, zero_output_shape, /*output_data=*/nullptr)),
            kTfLiteError);
}

TEST(ScatterNdOpTest, RejectsNullShapeData) {
  PrepareOnlyScatterNdOpModel const_shape_model(
      PrepareOnlyScatterNdOpModel::ConstShapeTag{}, {TensorType_INT32, {2, 1}},
      {TensorType_INT32, {2, 3}}, {2, 3});
  EXPECT_EQ(const_shape_model.AllocateWithNullShapeData(), kTfLiteError);

  PrepareOnlyScatterNdOpModel dynamic_shape_model({TensorType_INT32, {2, 1}},
                                                  {TensorType_INT32, {2, 3}},
                                                  {TensorType_INT32, {2}});
  ASSERT_EQ(dynamic_shape_model.AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(dynamic_shape_model.InvokeWithNullShapeData(), kTfLiteError);
}

TEST(ScatterNdOpTest, Int32IndicesInt32Updates) {
  ScatterNdOpModel m({TensorType_INT32, {4, 2}}, {TensorType_INT32, {4, 5}},
                     {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({/*0*/ 0, 0, /*1*/ 1, 0, /*2*/ 0, 2, /*3*/ 1, 2});
  m.SetUpdates<int32_t>(
      {/*0*/ 1,  2,  3,  4,  5,  /*1*/ 6,  7,  8,  9,  10,
       /*2*/ 11, 12, 13, 14, 15, /*3*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({2, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3, 5}));
  EXPECT_THAT(m.GetOutput<int32_t>(),
              ElementsAreArray({/*0, 0*/ 1,  2,  3,  4,  5,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 11, 12, 13, 14, 15,
                                /*1, 0*/ 6,  7,  8,  9,  10,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 16, 17, 18, 19, 20}));
}

TEST(ScatterNdOpTest, Int32IndicesInt64Updates) {
  ScatterNdOpModel m({TensorType_INT32, {4, 2}}, {TensorType_INT64, {4, 5}},
                     {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({/*0*/ 0, 0, /*1*/ 1, 0, /*2*/ 0, 2, /*3*/ 1, 2});
  m.SetUpdates<int64_t>(
      {/*0*/ 1,  2,  3,  4,  5,  /*1*/ 6,  7,  8,  9,  10,
       /*2*/ 11, 12, 13, 14, 15, /*3*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({2, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3, 5}));
  EXPECT_THAT(m.GetOutput<int64_t>(),
              ElementsAreArray({/*0, 0*/ 1,  2,  3,  4,  5,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 11, 12, 13, 14, 15,
                                /*1, 0*/ 6,  7,  8,  9,  10,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 16, 17, 18, 19, 20}));
}

TEST(ScatterNdOpTest, Int32IndicesBoolUpdates) {
  ScatterNdOpModel m({TensorType_INT32, {4, 1}}, {TensorType_BOOL, {4}},
                     {TensorType_INT32, {1}});
  m.SetIndices<int32_t>({4, 3, 1, 7});
  m.SetUpdates<bool>({true, false, true, false});
  m.SetShape<int32_t>({8});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({8}));
  EXPECT_THAT(
      m.GetOutput<bool>(),
      ElementsAreArray({false, true, false, false, true, false, false, false}));
}

TEST(ScatterNdOpTest, DynamicShape) {
  ScatterNdOpModel m({TensorType_INT32, {4, 2}}, {TensorType_INT64, {4, 5}},
                     {TensorType_INT32, {3}});
  m.SetIndices<int32_t>({/*0*/ 0, 0, /*1*/ 1, 0, /*2*/ 0, 2, /*3*/ 1, 2});
  m.SetUpdates<int64_t>(
      {/*0*/ 1,  2,  3,  4,  5,  /*1*/ 6,  7,  8,  9,  10,
       /*2*/ 11, 12, 13, 14, 15, /*3*/ 16, 17, 18, 19, 20});
  m.SetShape<int32_t>({2, 3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3, 5}));
  EXPECT_THAT(m.GetOutput<int64_t>(),
              ElementsAreArray({/*0, 0*/ 1,  2,  3,  4,  5,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 11, 12, 13, 14, 15,
                                /*1, 0*/ 6,  7,  8,  9,  10,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 16, 17, 18, 19, 20}));

  m.SetIndices<int32_t>({/*0*/ 2, 3, /*1*/ 1, 0, /*2*/ 2, 0, /*3*/ 1, 2});
  m.SetShape<int32_t>({3, 4, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({3, 4, 5}));
  EXPECT_THAT(m.GetOutput<int64_t>(),
              ElementsAreArray({/*0, 0*/ 0,  0,  0,  0,  0,
                                /*0, 1*/ 0,  0,  0,  0,  0,
                                /*0, 2*/ 0,  0,  0,  0,  0,
                                /*0, 3*/ 0,  0,  0,  0,  0,
                                /*1, 0*/ 6,  7,  8,  9,  10,
                                /*1, 1*/ 0,  0,  0,  0,  0,
                                /*1, 2*/ 16, 17, 18, 19, 20,
                                /*1, 3*/ 0,  0,  0,  0,  0,
                                /*2, 0*/ 11, 12, 13, 14, 15,
                                /*2, 1*/ 0,  0,  0,  0,  0,
                                /*2, 2*/ 0,  0,  0,  0,  0,
                                /*2, 3*/ 1,  2,  3,  4,  5}));
}

TEST(ScatterNdOpTest, ReadAndWriteArrayLimits) {
  ScatterNdOpModel m({TensorType_INT32, {5, 1}}, {TensorType_INT32, {5}},
                     {TensorType_INT32, {1}});
  m.SetIndices<int32_t>({4, 3, 1, 0, 2});
  m.SetUpdates<int32_t>({1, 2, 3, 7, 9});
  m.SetShape<int32_t>({5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({5}));
  EXPECT_THAT(m.GetOutput<int32_t>(), ElementsAreArray({7, 3, 9, 2, 1}));
}

TEST(ScatterNdOpTest, OOBRead) {
  ScatterNdOpModel m({TensorType_INT32, {1, 1}}, {TensorType_INT32, {1}},
                     {TensorType_INT32, {1}});
  m.SetIndices<int32_t>({4});
  m.SetUpdates<int32_t>({1});
  m.SetShape<int32_t>({1});
  ASSERT_EQ(m.Invoke(), kTfLiteError);
}

TEST(ScatterNdOpTest, OOBWrites) {
  ScatterNdOpModel m({TensorType_INT32, {5, 1}}, {TensorType_INT32, {5}},
                     {TensorType_INT32, {1}});
  m.SetIndices<int32_t>({4, 3, 1, -0x38, 0x38});
  m.SetUpdates<int32_t>({1, 2, 3, 0x44444444, 0x55555555});
  m.SetShape<int32_t>({1});
  ASSERT_EQ(m.Invoke(), kTfLiteError);
}

}  // namespace
}  // namespace tflite
