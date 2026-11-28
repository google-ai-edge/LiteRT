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

#include "litert/core/model/ops/unpack.h"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/matchers.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

struct UnpackOutputBuffers {
  std::vector<std::vector<int32_t>> storage;
  std::vector<int32_t*> ptrs;
};

UnpackOutputBuffers AllocateOutputBuffers(
    const std::vector<std::vector<int32_t>>& template_outputs,
    int32_t fill_value) {
  UnpackOutputBuffers result;
  result.storage.reserve(template_outputs.size());
  result.ptrs.reserve(template_outputs.size());
  for (const std::vector<int32_t>& expected : template_outputs) {
    result.storage.emplace_back(expected.size(), fill_value);
    result.ptrs.push_back(result.storage.back().data());
  }
  return result;
}

LiteRtOpT MakeUnpackOp(int axis, int num) {
  LiteRtOpT op;
  auto options = std::make_unique<tflite::UnpackOptionsT>();
  options->axis = axis;
  options->num = num;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_UnpackOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));
  return op;
}

TEST(UnpackOpTest, ThreeOutputs) {
  LiteRtOpT op = MakeUnpackOp(0, 3);
  std::vector<Dims> input_shapes = {{3, 2}};
  std::vector<Dims> output_shapes(3);

  ASSERT_EQ(InferUnpack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(2));
  }
}

TEST(UnpackOpTest, ThreeOutputsAxisOne) {
  LiteRtOpT op = MakeUnpackOp(1, 2);
  std::vector<Dims> input_shapes = {{3, 2}};
  std::vector<Dims> output_shapes(2);

  ASSERT_EQ(InferUnpack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(3));
  }
}

TEST(UnpackOpTest, ThreeOutputsNegativeAxis) {
  LiteRtOpT op = MakeUnpackOp(-1, 2);
  std::vector<Dims> input_shapes = {{3, 2}};
  std::vector<Dims> output_shapes(2);

  ASSERT_EQ(InferUnpack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(3));
  }
}

struct UnpackErrorCase {
  std::string test_name;
  int axis;
  int num;
};

using UnpackErrorTest = ::testing::TestWithParam<UnpackErrorCase>;

TEST_P(UnpackErrorTest, RejectsNonPositiveNumAndAxisUnderflow) {
  const auto& param = GetParam();
  LiteRtOpT op = MakeUnpackOp(param.axis, param.num);
  std::vector<Dims> input_shapes = {{3, 2}};
  std::vector<Dims> output_shapes(2);
  EXPECT_EQ(InferUnpack(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

INSTANTIATE_TEST_SUITE_P(
    UnpackErrorTests, UnpackErrorTest,
    ::testing::Values(UnpackErrorCase{"NonPositiveNum", /*axis=*/0, /*num=*/0},
                      UnpackErrorCase{"AxisUnderflow",
                                      std::numeric_limits<int32_t>::min(),
                                      /*num=*/2}),
    [](const ::testing::TestParamInfo<UnpackErrorCase>& info) {
      return info.param.test_name;
    });

struct ReferenceUnpackValidCase {
  std::string test_name;
  std::vector<int32_t> input;
  std::vector<int32_t> dims;
  int32_t axis;
  std::vector<std::vector<int32_t>> expected_outputs;
};

using ReferenceUnpackValidTest =
    ::testing::TestWithParam<ReferenceUnpackValidCase>;

TEST_P(ReferenceUnpackValidTest, UnpacksSlicesAlongAxis) {
  const ReferenceUnpackValidCase& test_case = GetParam();
  UnpackOutputBuffers out =
      AllocateOutputBuffers(test_case.expected_outputs, -1);

  EXPECT_THAT(
      ReferenceUnpack<int32_t>(test_case.input.data(), test_case.dims.data(),
                               static_cast<int>(test_case.dims.size()),
                               test_case.axis, out.ptrs),
      IsOk());
  EXPECT_THAT(out.storage, ElementsAreArray(test_case.expected_outputs));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceUnpackValidTests, ReferenceUnpackValidTest,
    ::testing::Values(
        ReferenceUnpackValidCase{
            "AxisZero", {1, 2, 3, 4, 5, 6}, {2, 3}, 0, {{1, 2, 3}, {4, 5, 6}}},
        ReferenceUnpackValidCase{"NegativeLastAxis",
                                 {1, 2, 3, 4, 5, 6},
                                 {2, 3},
                                 -1,
                                 {{1, 4}, {2, 5}, {3, 6}}},
        ReferenceUnpackValidCase{"MiddleAxis3D",
                                 {1, 2, 3, 4, 5, 6, 7, 8},
                                 {2, 2, 2},
                                 1,
                                 {{1, 2, 5, 6}, {3, 4, 7, 8}}}),
    [](const ::testing::TestParamInfo<ReferenceUnpackValidCase>& info) {
      return info.param.test_name;
    });

struct ReferenceUnpackInvalidArgsCase {
  std::string test_name;
  std::vector<int32_t> dims = {2, 3};
  int input_rank = 2;
  int32_t axis = 0;
  int num_outputs = 2;
};

using ReferenceUnpackInvalidArgsTest =
    ::testing::TestWithParam<ReferenceUnpackInvalidArgsCase>;

TEST_P(ReferenceUnpackInvalidArgsTest, LeavesOutputUntouchedOnInvalidArgs) {
  const ReferenceUnpackInvalidArgsCase& test_case = GetParam();
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  std::array<int32_t, 3> out = {-44, -44, -44};
  std::vector<int32_t*> outputs(test_case.num_outputs, out.data());

  EXPECT_THAT(
      ReferenceUnpack<int32_t>(kInput.data(), test_case.dims.data(),
                               test_case.input_rank, test_case.axis, outputs),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-44));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceUnpackInvalidArgsTests, ReferenceUnpackInvalidArgsTest,
    ::testing::Values(
        ReferenceUnpackInvalidArgsCase{
            .test_name = "ZeroRank", .dims = {2, 3}, .input_rank = 0},
        ReferenceUnpackInvalidArgsCase{
            .test_name = "NegativeRank", .dims = {2, 3}, .input_rank = -1},
        ReferenceUnpackInvalidArgsCase{.test_name = "AxisOutOfBounds",
                                       .dims = {2, 3},
                                       .input_rank = 2,
                                       .axis = 5},
        ReferenceUnpackInvalidArgsCase{.test_name = "NegativeAxisOutOfBounds",
                                       .dims = {2, 3},
                                       .input_rank = 2,
                                       .axis = -3},
        ReferenceUnpackInvalidArgsCase{
            .test_name = "AxisInt32Min",
            .dims = {2, 3},
            .input_rank = 2,
            .axis = std::numeric_limits<int32_t>::min()},
        ReferenceUnpackInvalidArgsCase{
            .test_name = "NegativeInputDim", .dims = {-1, 3}, .input_rank = 2},
        ReferenceUnpackInvalidArgsCase{.test_name = "ElementCountOverflow",
                                       .dims = {65536, 65536, 65536, 65536},
                                       .input_rank = 4},
        ReferenceUnpackInvalidArgsCase{.test_name = "ShortOutputsForAxis1",
                                       .dims = {2, 3},
                                       .input_rank = 2,
                                       .axis = 1,
                                       .num_outputs = 2},
        ReferenceUnpackInvalidArgsCase{.test_name = "ShortOutputsForAxis0",
                                       .dims = {2, 3},
                                       .input_rank = 2,
                                       .axis = 0,
                                       .num_outputs = 1}),
    [](const ::testing::TestParamInfo<ReferenceUnpackInvalidArgsCase>& info) {
      return info.param.test_name;
    });

TEST(UnpackOpTest, ReferenceUnpackEmptyTensorIsNoOp) {
  static constexpr std::array<int32_t, 2> kEmptyOuterDims = {0, 2};
  std::array<int32_t, 3> out = {-44, -44, -44};
  const std::array<int32_t*, 2> outputs = {out.data(), out.data()};

  EXPECT_THAT(ReferenceUnpack<int32_t>(/*input_data=*/nullptr,
                                       kEmptyOuterDims.data(), /*input_rank=*/2,
                                       /*axis=*/1, outputs),
              IsOk());
  static constexpr std::array<int32_t, 2> kEmptyAxisDims = {2, 0};
  EXPECT_THAT(ReferenceUnpack<int32_t>(/*input_data=*/nullptr,
                                       kEmptyAxisDims.data(), /*input_rank=*/2,
                                       /*axis=*/1, /*outputs=*/{}),
              IsOk());
  static constexpr std::array<int32_t, 3> kEmptyInnerDims = {2, 2, 0};
  EXPECT_THAT(ReferenceUnpack<int32_t>(/*input_data=*/nullptr,
                                       kEmptyInnerDims.data(), /*input_rank=*/3,
                                       /*axis=*/1, outputs),
              IsOk());
  EXPECT_THAT(out, Each(-44));
}

TEST(UnpackOpTest, ReferenceUnpackNullInputDataLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 3> out = {-44, -44, -44};
  const std::array<int32_t*, 2> outputs = {out.data(), out.data()};

  EXPECT_THAT(ReferenceUnpack<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                       /*input_rank=*/2, /*axis=*/0, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-44));
}

TEST(UnpackOpTest, ReferenceUnpackNullOutputElementLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 3> out = {-44, -44, -44};
  const std::array<int32_t*, 2> outputs = {out.data(), nullptr};

  EXPECT_THAT(ReferenceUnpack<int32_t>(kInput.data(), kDims.data(),
                                       /*input_rank=*/2, /*axis=*/0, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-44));
}

}  // namespace
}  // namespace litert::internal
