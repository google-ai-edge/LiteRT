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

#include "litert/core/model/ops/select.h"

#include <array>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"
#include "litert/test/matchers.h"

namespace litert::internal {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

TEST(SelectOpTest, SimpleSelectSameShape) {
  LiteRtOpT op;
  // Condition, Input1, Input2 all same shape [1, 1, 1, 4]
  std::vector<Dims> input_shapes = {{1, 1, 1, 4}, {1, 1, 1, 4}, {1, 1, 1, 4}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 1, 1, 4));
}

TEST(SelectOpTest, SelectBroadcastCondition) {
  LiteRtOpT op;
  // Condition [1], Input1 [1, 2, 2, 1], Input2 [1, 2, 2, 1]
  std::vector<Dims> input_shapes = {{1}, {1, 2, 2, 1}, {1, 2, 2, 1}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 2, 1));
}

TEST(SelectOpTest, SelectBroadcastInputs) {
  LiteRtOpT op;
  // Condition [1, 2], Inputs [1, 2, 2]
  std::vector<Dims> input_shapes = {{1, 2}, {1, 2, 2}, {1, 2, 2}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // Broadcast [1, 2] vs [1, 2, 2] -> [1, 2, 2]
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 2));
}

TEST(SelectOpTest, SelectBroadcastConditionToInputs5D) {
  LiteRtOpT op;
  // Condition [1] vs Inputs [1, 2, 2, 2, 1]
  std::vector<Dims> input_shapes_5d = {{1}, {1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}};
  std::vector<Dims> output_shapes_5d(1);

  ASSERT_EQ(InferSelect(op, input_shapes_5d, output_shapes_5d),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes_5d[0], ElementsAre(1, 2, 2, 2, 1));
}

TEST(SelectOpTest, SelectScalarInputs) {
  LiteRtOpT op;
  // Condition [1], Input1 [1], Input2 [1]
  std::vector<Dims> input_shapes = {{1}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1));
}

TEST(SelectOpTest, SelectScalarConditionTensor) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{}, {1}, {1}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1));
}

TEST(SelectOpTest, SelectV2) {
  LiteRtOpT op;
  // Broadcasting: Cond [2], True [2, 2], False [2, 2]
  std::vector<Dims> input_shapes = {{2}, {2, 2}, {2, 2}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 2));
}

TEST(SelectOpTest, SelectWithDynamic) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, -1}, {1, 5}, {1, 5}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, -1));
}

TEST(SelectOpTest, SelectWithIncompatible) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 3}, {1, 5}, {1, 5}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(SelectOpTest, ReferenceSelectSameShape) {
  static constexpr std::array<bool, 4> kCond = {true, false, true, false};
  static constexpr std::array<float, 4> kA = {1.0f, 2.0f, 3.0f, 4.0f};
  static constexpr std::array<float, 4> kB = {10.0f, 20.0f, 30.0f, 40.0f};
  static constexpr std::array<int32_t, 1> kDims = {4};
  std::array<float, 4> out = {};

  EXPECT_THAT(
      ReferenceSelect(kCond.data(), kDims.data(), 1, kA.data(), kDims.data(), 1,
                      kB.data(), kDims.data(), 1, out.data(), kDims.data(), 1),
      IsOk());

  EXPECT_THAT(out, ElementsAre(1.0f, 20.0f, 3.0f, 40.0f));
}

TEST(SelectOpTest, ReferenceSelectBroadcastCondition) {
  static constexpr std::array<bool, 2> kCond = {true, false};
  static constexpr std::array<float, 4> kA = {1.0f, 2.0f, 3.0f, 4.0f};
  static constexpr std::array<float, 4> kB = {10.0f, 20.0f, 30.0f, 40.0f};
  static constexpr std::array<int32_t, 2> kCondDims = {2, 1};
  static constexpr std::array<int32_t, 2> kDataDims = {2, 2};
  static constexpr std::array<int32_t, 2> kOutDims = {2, 2};
  std::array<float, 4> out = {};

  EXPECT_THAT(ReferenceSelect(kCond.data(), kCondDims.data(), 2, kA.data(),
                              kDataDims.data(), 2, kB.data(), kDataDims.data(),
                              2, out.data(), kOutDims.data(), 2),
              IsOk());

  EXPECT_THAT(out, ElementsAre(1.0f, 2.0f, 30.0f, 40.0f));
}

TEST(SelectOpTest, RejectsInvalidOutputShapesCount) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 4}, {1, 4}, {1, 4}};

  std::vector<Dims> empty_outputs;
  EXPECT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), empty_outputs),
            kLiteRtStatusErrorInvalidArgument);

  std::vector<Dims> two_outputs(2);
  EXPECT_EQ(InferSelect(op, absl::MakeSpan(input_shapes), two_outputs),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(SelectOpTest, ReferenceSelectEmptyShapesWithNullBuffersSucceeds) {
  static constexpr std::array<int32_t, 1> kEmpty1D = {0};

  EXPECT_THAT(
      ReferenceSelect<float>(/*cond_data=*/nullptr, kEmpty1D.data(), 1,
                             /*a_data=*/nullptr, kEmpty1D.data(), 1,
                             /*b_data=*/nullptr, kEmpty1D.data(), 1,
                             /*output_data=*/nullptr, kEmpty1D.data(), 1),
      IsOk());
  EXPECT_THAT(ReferenceSelect<float>(ConstTensorView<bool>{{}, kEmpty1D},
                                     ConstTensorView<float>{{}, kEmpty1D},
                                     ConstTensorView<float>{{}, kEmpty1D},
                                     TensorView<float>{{}, kEmpty1D}),
              IsOk());
}

TEST(SelectOpTest, ReferenceSelectRejectsIncompatibleOutputShape) {
  static constexpr std::array<bool, 2> kCond = {true, false};
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 1> kB = {3.0f};
  static constexpr std::array<int32_t, 1> kDims1 = {1};
  static constexpr std::array<int32_t, 1> kDims2 = {2};
  static constexpr std::array<int32_t, 1> kDims3 = {3};
  std::array<float, 3> out = {-5.0f, -5.0f, -5.0f};

  EXPECT_THAT(ReferenceSelect<float>(kCond.data(), kDims2.data(), 1, kA.data(),
                                     kDims2.data(), 1, kB.data(), kDims1.data(),
                                     1, out.data(), kDims3.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-5.0f));
}

TEST(SelectOpTest, ReferenceSelectRejectsIncompatibleInputShapes) {
  static constexpr std::array<bool, 2> kCond = {true, false};
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 3> kB = {3.0f, 4.0f, 5.0f};
  static constexpr std::array<int32_t, 1> kDims2 = {2};
  static constexpr std::array<int32_t, 1> kDims3 = {3};
  std::array<float, 2> out = {-5.0f, -5.0f};

  EXPECT_THAT(ReferenceSelect<float>(kCond.data(), kDims2.data(), 1, kA.data(),
                                     kDims2.data(), 1, kB.data(), kDims3.data(),
                                     1, out.data(), kDims2.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-5.0f));
}

TEST(SelectOpTest, ReferenceSelectSupportsRankAboveEight) {
  static constexpr std::array<int32_t, 9> kDims = {1, 1, 1, 1, 1, 1, 1, 1, 2};
  static constexpr std::array<bool, 2> kCond = {true, false};
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 2> kB = {10.0f, 20.0f};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceSelect<float>(kCond.data(), kDims.data(), 9, kA.data(),
                                     kDims.data(), 9, kB.data(), kDims.data(),
                                     9, out.data(), kDims.data(), 9),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1.0f, 20.0f));
}

TEST(SelectOpTest, ReferenceSelectSupportsRankZeroScalar) {
  static constexpr std::array<bool, 1> kCond = {false};
  static constexpr std::array<float, 1> kA = {1.0f};
  static constexpr std::array<float, 1> kB = {2.0f};
  std::array<float, 1> out = {};

  EXPECT_THAT(ReferenceSelect<float>(
                  kCond.data(), /*cond_dims=*/nullptr, /*cond_rank=*/0,
                  kA.data(), /*a_dims=*/nullptr, /*a_rank=*/0, kB.data(),
                  /*b_dims=*/nullptr, /*b_rank=*/0, out.data(),
                  /*output_dims=*/nullptr, /*rank=*/0),
              IsOk());
  EXPECT_THAT(out, ElementsAre(2.0f));

  out = {};
  static constexpr std::array<bool, 1> kTrueCond = {true};
  EXPECT_THAT(ReferenceSelect<float>(
                  ConstTensorView<bool>{kTrueCond, /*dims=*/{}},
                  ConstTensorView<float>{kA, /*dims=*/{}},
                  ConstTensorView<float>{kB, /*dims=*/{}},
                  TensorView<float>{absl::MakeSpan(out), /*dims=*/{}}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1.0f));
}

TEST(SelectOpTest, ReferenceSelectBroadcastsAllThreeOperandsInOnePass) {
  static constexpr std::array<int32_t, 3> kCondDims = {2, 1, 1};
  static constexpr std::array<int32_t, 3> kADims = {1, 2, 1};
  static constexpr std::array<int32_t, 3> kBDims = {1, 1, 2};
  static constexpr std::array<int32_t, 3> kOutDims = {2, 2, 2};
  static constexpr std::array<bool, 2> kCond = {true, false};
  static constexpr std::array<int32_t, 2> kA = {10, 20};
  static constexpr std::array<int32_t, 2> kB = {100, 200};
  std::array<int32_t, 8> out;
  out.fill(-1);

  EXPECT_THAT(ReferenceSelect<int32_t>(
                  ConstTensorView<bool>{kCond, kCondDims},
                  ConstTensorView<int32_t>{kA, kADims},
                  ConstTensorView<int32_t>{kB, kBDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kOutDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(10, 10, 20, 20, 100, 200, 100, 200));
}

TEST(SelectOpTest, ReferenceSelectRejectsOverExpandedOutputAndSmallBuffers) {
  static constexpr std::array<int32_t, 1> kOneDim = {1};
  static constexpr std::array<int32_t, 2> kExpandedDims = {2, 3};
  static constexpr std::array<bool, 1> kCond = {true};
  static constexpr std::array<float, 1> kA = {1.0f};
  static constexpr std::array<float, 1> kB = {2.0f};
  std::array<float, 6> out;
  out.fill(-5.0f);

  EXPECT_THAT(ReferenceSelect<float>(
                  ConstTensorView<bool>{kCond, kOneDim},
                  ConstTensorView<float>{kA, kOneDim},
                  ConstTensorView<float>{kB, kOneDim},
                  TensorView<float>{absl::MakeSpan(out), kExpandedDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceSelect<float>(
                  ConstTensorView<bool>{absl::Span<const bool>(), kOneDim},
                  ConstTensorView<float>{kA, kOneDim},
                  ConstTensorView<float>{kB, kOneDim},
                  TensorView<float>{absl::MakeSpan(out), kOneDim}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceSelect<float>(
                  ConstTensorView<bool>{kCond, kOneDim},
                  ConstTensorView<float>{absl::Span<const float>(), kOneDim},
                  ConstTensorView<float>{kB, kOneDim},
                  TensorView<float>{absl::MakeSpan(out), kOneDim}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceSelect<float>(
                  ConstTensorView<bool>{kCond, kOneDim},
                  ConstTensorView<float>{kA, kOneDim},
                  ConstTensorView<float>{absl::Span<const float>(), kOneDim},
                  TensorView<float>{absl::MakeSpan(out), kOneDim}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(ConstTensorView<bool>{kCond, kOneDim},
                             ConstTensorView<float>{kA, kOneDim},
                             ConstTensorView<float>{kB, kOneDim},
                             TensorView<float>{absl::Span<float>(), kOneDim}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-5.0f));
}

TEST(SelectOpTest, ReferenceSelectLegacySupportsLeadingDim1DCondition) {
  static constexpr std::array<int32_t, 1> kCondDims = {2};
  static constexpr std::array<int32_t, 2> kDataDims = {2, 3};
  static constexpr std::array<bool, 2> kCond = {true, false};
  static constexpr std::array<int32_t, 6> kA = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 6> kB = {10, 20, 30, 40, 50, 60};
  std::array<int32_t, 6> out;
  out.fill(-1);

  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kCond, kCondDims},
                  ConstTensorView<int32_t>{kA, kDataDims},
                  ConstTensorView<int32_t>{kB, kDataDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDataDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1, 2, 3, 40, 50, 60));

  static constexpr std::array<int32_t, 3> kDataDims3D = {2, 2, 2};
  static constexpr std::array<int32_t, 8> kA3D = {1, 2, 3, 4, 5, 6, 7, 8};
  static constexpr std::array<int32_t, 8> kB3D = {10, 20, 30, 40,
                                                  50, 60, 70, 80};
  std::array<int32_t, 8> out3d;
  out3d.fill(-1);

  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kCond, kCondDims},
                  ConstTensorView<int32_t>{kA3D, kDataDims3D},
                  ConstTensorView<int32_t>{kB3D, kDataDims3D},
                  TensorView<int32_t>{absl::MakeSpan(out3d), kDataDims3D}),
              IsOk());
  EXPECT_THAT(out3d, ElementsAre(1, 2, 3, 4, 50, 60, 70, 80));
}

TEST(SelectOpTest, ReferenceSelectLegacyRejectsInvalidConditionShapes) {
  static constexpr std::array<int32_t, 2> kDataDims = {2, 3};
  static constexpr std::array<int32_t, 6> kA = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 6> kB = {10, 20, 30, 40, 50, 60};
  std::array<int32_t, 6> out;
  out.fill(-5);

  // Trailing-dimension broadcast is rejected by legacy SELECT.
  static constexpr std::array<int32_t, 2> kTrailingCondDims = {1, 3};
  static constexpr std::array<bool, 3> kTrailingCond = {true, false, true};
  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kTrailingCond, kTrailingCondDims},
                  ConstTensorView<int32_t>{kA, kDataDims},
                  ConstTensorView<int32_t>{kB, kDataDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDataDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));

  // 1D condition whose length does not match leading dimension is rejected.
  static constexpr std::array<int32_t, 1> kWrongLengthCondDims = {3};
  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kTrailingCond, kWrongLengthCondDims},
                  ConstTensorView<int32_t>{kA, kDataDims},
                  ConstTensorView<int32_t>{kB, kDataDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDataDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  static constexpr std::array<int32_t, 1> kSingletonCondDims = {1};
  static constexpr std::array<bool, 1> kSingletonCond = {true};
  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kSingletonCond, kSingletonCondDims},
                  ConstTensorView<int32_t>{kA, kDataDims},
                  ConstTensorView<int32_t>{kB, kDataDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDataDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-5));
}

TEST(SelectOpTest, ReferenceSelectLegacyEmptyLeadingDim1DConditionSucceeds) {
  static constexpr std::array<int32_t, 1> kEmptyCondDims = {0};
  static constexpr std::array<int32_t, 2> kEmptyDataDims = {0, 3};

  EXPECT_THAT(
      ReferenceSelectLegacy<int32_t>(
          ConstTensorView<bool>{absl::Span<const bool>(), kEmptyCondDims},
          ConstTensorView<int32_t>{absl::Span<const int32_t>(), kEmptyDataDims},
          ConstTensorView<int32_t>{absl::Span<const int32_t>(), kEmptyDataDims},
          TensorView<int32_t>{absl::Span<int32_t>(), kEmptyDataDims}),
      IsOk());
}

TEST(SelectOpTest, ReferenceSelectLegacySupportsEqualShapeCondition) {
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<bool, 4> kCond = {true, false, false, true};
  static constexpr std::array<int32_t, 4> kA = {1, 2, 3, 4};
  static constexpr std::array<int32_t, 4> kB = {10, 20, 30, 40};
  std::array<int32_t, 4> out;
  out.fill(-1);

  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kCond, kDims},
                  ConstTensorView<int32_t>{kA, kDims},
                  ConstTensorView<int32_t>{kB, kDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1, 20, 30, 4));
}

TEST(SelectOpTest, ReferenceSelectLegacySupportsScalarCondition) {
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<bool, 1> kCondTrue = {true};
  static constexpr std::array<bool, 1> kCondFalse = {false};
  static constexpr std::array<int32_t, 4> kA = {1, 2, 3, 4};
  static constexpr std::array<int32_t, 4> kB = {10, 20, 30, 40};
  std::array<int32_t, 4> out;
  out.fill(-1);

  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kCondTrue, {}},
                  ConstTensorView<int32_t>{kA, kDims},
                  ConstTensorView<int32_t>{kB, kDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1, 2, 3, 4));

  EXPECT_THAT(ReferenceSelectLegacy<int32_t>(
                  ConstTensorView<bool>{kCondFalse, {}},
                  ConstTensorView<int32_t>{kA, kDims},
                  ConstTensorView<int32_t>{kB, kDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(10, 20, 30, 40));

  // Rank-0 scalar data tensors with scalar condition.
  std::array<int32_t, 1> scalar_out = {-1};
  EXPECT_THAT(
      ReferenceSelectLegacy<int32_t>(
          ConstTensorView<bool>{kCondFalse, {}},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kA).first(1), {}},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kB).first(1), {}},
          TensorView<int32_t>{absl::MakeSpan(scalar_out), {}}),
      IsOk());
  EXPECT_THAT(scalar_out, ElementsAre(10));
}

TEST(SelectOpTest,
     ReferenceSelectLegacyRejectsMismatchedDataShapesAndScalarWith1DCond) {
  static constexpr std::array<int32_t, 2> kDims2x2 = {2, 2};
  static constexpr std::array<int32_t, 2> kDims2x3 = {2, 3};
  static constexpr std::array<bool, 4> kCond4 = {true, false, true, false};
  static constexpr std::array<int32_t, 6> kA = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 6> kB = {10, 20, 30, 40, 50, 60};
  std::array<int32_t, 6> out;
  out.fill(-5);

  // Mismatched a vs b shapes.
  EXPECT_THAT(
      ReferenceSelectLegacy<int32_t>(
          ConstTensorView<bool>{kCond4, kDims2x2},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kA).first(4), kDims2x2},
          ConstTensorView<int32_t>{kB, kDims2x3},
          TensorView<int32_t>{absl::MakeSpan(out).first(4), kDims2x2}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  // Mismatched output shape.
  EXPECT_THAT(
      ReferenceSelectLegacy<int32_t>(
          ConstTensorView<bool>{kCond4, kDims2x2},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kA).first(4), kDims2x2},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kB).first(4), kDims2x2},
          TensorView<int32_t>{absl::MakeSpan(out), kDims2x3}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  // Scalar (rank 0) a/b/output with 1D cond is rejected.
  static constexpr std::array<int32_t, 1> kCond1D = {1};
  static constexpr std::array<bool, 1> kCondOne = {true};
  EXPECT_THAT(
      ReferenceSelectLegacy<int32_t>(
          ConstTensorView<bool>{kCondOne, kCond1D},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kA).first(1), {}},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kB).first(1), {}},
          TensorView<int32_t>{absl::MakeSpan(out).first(1), {}}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-5));
}

TEST(SelectOpTest, ReferenceSelectRawPointersRejectInvalidRankAndNullBuffers) {
  static constexpr std::array<bool, 1> kCond = {true};
  static constexpr std::array<float, 1> kA = {1.0f};
  static constexpr std::array<float, 1> kB = {2.0f};
  static constexpr std::array<int32_t, 1> kDims = {1};
  std::array<float, 1> out = {-5.0f};

  EXPECT_THAT(
      ReferenceSelect<float>(kCond.data(), kDims.data(), /*cond_rank=*/-1,
                             kA.data(), kDims.data(), 1, kB.data(),
                             kDims.data(), 1, out.data(), kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(kCond.data(), kDims.data(), 1, kA.data(),
                             kDims.data(), /*a_rank=*/-1, kB.data(),
                             kDims.data(), 1, out.data(), kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(kCond.data(), kDims.data(), 1, kA.data(),
                             kDims.data(), 1, kB.data(), kDims.data(),
                             /*b_rank=*/-1, out.data(), kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceSelect<float>(kCond.data(), kDims.data(), 1, kA.data(),
                                     kDims.data(), 1, kB.data(), kDims.data(),
                                     1, out.data(), kDims.data(), /*rank=*/-1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(kCond.data(), /*cond_dims=*/nullptr, 1, kA.data(),
                             kDims.data(), 1, kB.data(), kDims.data(), 1,
                             out.data(), kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(
          /*cond_data=*/nullptr, kDims.data(), 1, kA.data(), kDims.data(), 1,
          kB.data(), kDims.data(), 1, out.data(), kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(kCond.data(), kDims.data(), 1, /*a_data=*/nullptr,
                             kDims.data(), 1, kB.data(), kDims.data(), 1,
                             out.data(), kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(kCond.data(), kDims.data(), 1, kA.data(),
                             kDims.data(), 1, /*b_data=*/nullptr, kDims.data(),
                             1, out.data(), kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceSelect<float>(kCond.data(), kDims.data(), 1, kA.data(),
                             kDims.data(), 1, kB.data(), kDims.data(), 1,
                             /*output_data=*/nullptr, kDims.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, ElementsAre(-5.0f));
}

}  // namespace
}  // namespace litert::internal
