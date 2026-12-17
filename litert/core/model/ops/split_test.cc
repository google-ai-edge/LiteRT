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

#include "litert/core/model/ops/split.h"

#include <array>
#include <cstddef>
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
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/test_util.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/matchers.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

void SetSplitOptions(LiteRtOpT& op, int num_splits) {
  auto options = std::make_unique<tflite::SplitOptionsT>();
  options->num_splits = num_splits;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_SplitOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));
}

TEST(SplitOpTest, TwoSplits) {
  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  op.Inputs() = {&axis_tensor, &input_tensor};

  std::vector<int32_t> axis_data = {0};
  SetWeightsFromUnownedBuffer(
      axis_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(axis_data.data()),
                                 axis_data.size() * sizeof(int32_t)));

  std::vector<Dims> input_shapes = {{}, {4, 2}};  // Axis scalar, Input
  std::vector<Dims> output_shapes(2);
  SetSplitOptions(op, 2);

  ASSERT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(2, 2));
  }
}

TEST(SplitOpTest, TwoSplitsAxisOne) {
  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  op.Inputs() = {&axis_tensor, &input_tensor};

  std::vector<int32_t> axis_data = {1};
  SetWeightsFromUnownedBuffer(
      axis_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(axis_data.data()),
                                 axis_data.size() * sizeof(int32_t)));

  std::vector<Dims> input_shapes = {{}, {4, 2}};
  std::vector<Dims> output_shapes(2);
  SetSplitOptions(op, 2);

  ASSERT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(4, 1));
  }
}

TEST(SplitOpTest, NegativeAxis) {
  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  op.Inputs() = {&axis_tensor, &input_tensor};

  std::vector<int32_t> axis_data = {-1};
  SetWeightsFromUnownedBuffer(
      axis_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(axis_data.data()),
                                 axis_data.size() * sizeof(int32_t)));

  std::vector<Dims> input_shapes = {{}, {4, 2}};
  std::vector<Dims> output_shapes(2);
  SetSplitOptions(op, 2);

  ASSERT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  for (const auto& s : output_shapes) {
    EXPECT_THAT(s, ElementsAre(4, 1));
  }
}

struct SplitErrorCase {
  std::string test_name;
  bool omit_inputs;
  int num_splits;
  int32_t axis;
};

using SplitErrorTest = ::testing::TestWithParam<SplitErrorCase>;

TEST_P(SplitErrorTest, RejectsMissingInputsNonPositiveSplitsAndAxisUnderflow) {
  const auto& param = GetParam();
  std::vector<Dims> input_shapes = {{}, {4, 2}};
  std::vector<Dims> output_shapes(2);

  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  LiteRtTensorT input_tensor;
  if (!param.omit_inputs) {
    op.Inputs() = {&axis_tensor, &input_tensor};
    SetSplitOptions(op, param.num_splits);
    SetWeightsFromOwnedBuffer(
        axis_tensor.Weights(),
        OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&param.axis),
                                 sizeof(int32_t)));
  }

  EXPECT_EQ(InferSplit(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(
    SplitErrorTests, SplitErrorTest,
    ::testing::Values(
        SplitErrorCase{"MissingInputs", /*omit_inputs=*/true, 2, 0},
        SplitErrorCase{"NonPositiveSplits", /*omit_inputs=*/false, 0, 0},
        SplitErrorCase{"AxisUnderflow", /*omit_inputs=*/false, 2,
                       std::numeric_limits<int32_t>::min()}),
    [](const ::testing::TestParamInfo<SplitErrorCase>& info) {
      return info.param.test_name;
    });

TEST(SplitOpTest, ReferenceSplitSplitsEquallyAlongNegativeAxis) {
  static constexpr std::array<int32_t, 8> kInput = {1, 2, 3, 4, 5, 6, 7, 8};
  static constexpr std::array<int32_t, 2> kDims = {2, 4};
  std::array<int32_t, 4> out0 = {-1, -1, -1, -1};
  std::array<int32_t, 4> out1 = {-1, -1, -1, -1};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(ReferenceSplit<int32_t>(kInput.data(), kDims.data(),
                                      /*input_rank=*/2, /*axis=*/-1, outputs),
              IsOk());

  EXPECT_THAT(out0, ElementsAre(1, 2, 5, 6));
  EXPECT_THAT(out1, ElementsAre(3, 4, 7, 8));
}

TEST(SplitOpTest, ReferenceSplitSplitsMiddleAxisWithInnerElements) {
  static constexpr std::array<int32_t, 8> kInput = {1, 2, 3, 4, 5, 6, 7, 8};
  static constexpr std::array<int32_t, 3> kDims = {2, 2, 2};
  std::array<int32_t, 4> out0 = {-1, -1, -1, -1};
  std::array<int32_t, 4> out1 = {-1, -1, -1, -1};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(ReferenceSplit<int32_t>(kInput.data(), kDims.data(),
                                      /*input_rank=*/3, /*axis=*/1, outputs),
              IsOk());

  EXPECT_THAT(out0, ElementsAre(1, 2, 5, 6));
  EXPECT_THAT(out1, ElementsAre(3, 4, 7, 8));
}

TEST(SplitOpTest, ReferenceSplitEmptyTensorsAllowNullBuffers) {
  static constexpr std::array<int32_t, 2> kEmptyOuterDims = {0, 4};
  static constexpr std::array<int32_t, 2> kEmptyAxisDims = {2, 0};
  const std::array<int32_t*, 2> null_outputs = {nullptr, nullptr};

  EXPECT_THAT(ReferenceSplit<int32_t>(/*input_data=*/nullptr,
                                      kEmptyOuterDims.data(), /*input_rank=*/2,
                                      /*axis=*/1, null_outputs),
              IsOk());
  EXPECT_THAT(ReferenceSplit<int32_t>(/*input_data=*/nullptr,
                                      kEmptyAxisDims.data(), /*input_rank=*/2,
                                      /*axis=*/1, null_outputs),
              IsOk());
}

TEST(SplitOpTest, ReferenceSplitVUnequalWithZeroSizedChunkAllowsNullBuffer) {
  static constexpr std::array<int32_t, 8> kInput = {1, 2, 3, 4, 5, 6, 7, 8};
  static constexpr std::array<int32_t, 2> kDims = {2, 4};
  static constexpr std::array<int32_t, 3> kSplitSizes = {1, 0, 3};
  std::array<int32_t, 2> out0 = {-1, -1};
  std::array<int32_t, 6> out2 = {-1, -1, -1, -1, -1, -1};
  const std::array<int32_t*, 3> outputs = {out0.data(), nullptr, out2.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(kInput.data(), kDims.data(),
                                       /*input_rank=*/2, /*axis=*/1,
                                       kSplitSizes, outputs),
              IsOk());

  EXPECT_THAT(out0, ElementsAre(1, 5));
  EXPECT_THAT(out2, ElementsAre(2, 3, 4, 6, 7, 8));
}

TEST(SplitOpTest, ReferenceSplitVSplitsMiddleAxisWithInnerElements) {
  static constexpr std::array<int32_t, 12> kInput = {1, 2, 3, 4,  5,  6,
                                                     7, 8, 9, 10, 11, 12};
  static constexpr std::array<int32_t, 3> kDims = {2, 3, 2};
  static constexpr std::array<int32_t, 2> kSplitSizes = {1, 2};
  std::array<int32_t, 4> out0 = {-1, -1, -1, -1};
  std::array<int32_t, 8> out1 = {-1, -1, -1, -1, -1, -1, -1, -1};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(kInput.data(), kDims.data(),
                                       /*input_rank=*/3, /*axis=*/1,
                                       kSplitSizes, outputs),
              IsOk());

  EXPECT_THAT(out0, ElementsAre(1, 2, 7, 8));
  EXPECT_THAT(out1, ElementsAre(3, 4, 5, 6, 9, 10, 11, 12));
}

struct ReferenceSplitInvalidArgsCase {
  std::string test_name;
  std::vector<int32_t> dims = {2, 3};
  int input_rank = 2;
  int32_t axis = 0;
};

using ReferenceSplitInvalidArgsTest =
    ::testing::TestWithParam<ReferenceSplitInvalidArgsCase>;

TEST_P(ReferenceSplitInvalidArgsTest, LeavesOutputsUntouchedOnInvalidArgs) {
  const ReferenceSplitInvalidArgsCase& test_case = GetParam();
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  std::array<int32_t, 3> out0 = {-99, -99, -99};
  std::array<int32_t, 3> out1 = {-99, -99, -99};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(
      ReferenceSplit<int32_t>(kInput.data(), test_case.dims.data(),
                              test_case.input_rank, test_case.axis, outputs),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out0, Each(-99));
  EXPECT_THAT(out1, Each(-99));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceSplitInvalidArgsTests, ReferenceSplitInvalidArgsTest,
    ::testing::Values(
        ReferenceSplitInvalidArgsCase{.test_name = "ZeroRank", .input_rank = 0},
        ReferenceSplitInvalidArgsCase{.test_name = "NegativeRank",
                                      .input_rank = -1},
        ReferenceSplitInvalidArgsCase{
            .test_name = "NegativeInputDim", .dims = {-2, 4}, .axis = 1},
        ReferenceSplitInvalidArgsCase{.test_name = "LayoutOverflow",
                                      .dims = {65536, 65536, 65536, 65536},
                                      .input_rank = 4,
                                      .axis = 0},
        ReferenceSplitInvalidArgsCase{
            .test_name = "AxisAtRank", .input_rank = 2, .axis = 2},
        ReferenceSplitInvalidArgsCase{
            .test_name = "AxisBelowNegRank", .input_rank = 2, .axis = -3},
        ReferenceSplitInvalidArgsCase{
            .test_name = "AxisDoubleNegRank", .input_rank = 2, .axis = -4},
        ReferenceSplitInvalidArgsCase{
            .test_name = "AxisInt32Min",
            .input_rank = 2,
            .axis = std::numeric_limits<int32_t>::min()}),
    [](const ::testing::TestParamInfo<ReferenceSplitInvalidArgsCase>& info) {
      return info.param.test_name;
    });

TEST(SplitOpTest, ReferenceSplitNonDivisibleAxisSizeLeavesOutputsUntouched) {
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 3> out0 = {-99, -99, -99};
  std::array<int32_t, 3> out1 = {-99, -99, -99};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  // Axis 1 has size 3, which is not divisible by 2 outputs.
  EXPECT_THAT(ReferenceSplit<int32_t>(kInput.data(), kDims.data(),
                                      /*input_rank=*/2, /*axis=*/1, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out0, Each(-99));
  EXPECT_THAT(out1, Each(-99));
}

TEST(SplitOpTest, ReferenceSplitNullPointersLeaveOutputsUntouched) {
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 3> out0 = {-99, -99, -99};
  std::array<int32_t, 3> out1 = {-99, -99, -99};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};
  const std::array<int32_t*, 2> partial_null_outputs = {out0.data(), nullptr};

  EXPECT_THAT(ReferenceSplit<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                      /*input_rank=*/2, /*axis=*/0, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceSplit<int32_t>(kInput.data(), kDims.data(),
                                      /*input_rank=*/2, /*axis=*/0,
                                      partial_null_outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out0, Each(-99));
  EXPECT_THAT(out1, Each(-99));
}

TEST(SplitOpTest, ReferenceSplitEmptyOutputsReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};

  EXPECT_THAT(ReferenceSplit<int32_t>(kInput.data(), kDims.data(),
                                      /*input_rank=*/2, /*axis=*/0, {}),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

struct ReferenceSplitVInvalidConfigCase {
  std::string test_name;
  std::vector<int32_t> dims = {2, 3};
  int input_rank = 2;
  int32_t axis = 1;
  std::vector<int32_t> split_sizes = {1, 2};
};

using ReferenceSplitVInvalidConfigTest =
    ::testing::TestWithParam<ReferenceSplitVInvalidConfigCase>;

TEST_P(ReferenceSplitVInvalidConfigTest, LeavesOutputsUntouchedOnInvalidArgs) {
  const ReferenceSplitVInvalidConfigCase& test_case = GetParam();
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  std::array<int32_t, 4> out0 = {-77, -77, -77, -77};
  std::array<int32_t, 4> out1 = {-77, -77, -77, -77};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(kInput.data(), test_case.dims.data(),
                                       test_case.input_rank, test_case.axis,
                                       test_case.split_sizes, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out0, Each(-77));
  EXPECT_THAT(out1, Each(-77));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceSplitVInvalidConfigTests, ReferenceSplitVInvalidConfigTest,
    ::testing::Values(
        ReferenceSplitVInvalidConfigCase{.test_name = "ZeroRank",
                                         .input_rank = 0},
        ReferenceSplitVInvalidConfigCase{.test_name = "NegativeRank",
                                         .input_rank = -1},
        ReferenceSplitVInvalidConfigCase{.test_name = "NegativeInputDim",
                                         .dims = {-1, 3}},
        ReferenceSplitVInvalidConfigCase{.test_name = "LayoutOverflow",
                                         .dims = {65536, 65536, 65536, 65536},
                                         .input_rank = 4,
                                         .axis = 0,
                                         .split_sizes = {32768, 32768}},
        ReferenceSplitVInvalidConfigCase{.test_name = "NegativeSplitSize",
                                         .dims = {2, 3},
                                         .axis = 1,
                                         .split_sizes = {-1, 4}},
        ReferenceSplitVInvalidConfigCase{.test_name = "SplitSumExceedsAxisSize",
                                         .dims = {2, 3},
                                         .axis = 1,
                                         .split_sizes = {2, 2}},
        ReferenceSplitVInvalidConfigCase{
            .test_name = "SplitSumLessThanAxisSize",
            .dims = {2, 3},
            .axis = 1,
            .split_sizes = {1, 1}},
        ReferenceSplitVInvalidConfigCase{
            .test_name = "EmptySplitSizesOnNonZeroAxis",
            .dims = {2, 3},
            .axis = 1,
            .split_sizes = {}},
        ReferenceSplitVInvalidConfigCase{
            .test_name = "SplitSumOverflow",
            .dims = {2, 3},
            .axis = 1,
            .split_sizes = {std::numeric_limits<int32_t>::max(),
                            std::numeric_limits<int32_t>::max()}},
        ReferenceSplitVInvalidConfigCase{
            .test_name = "AxisAboveRank", .input_rank = 2, .axis = 5},
        ReferenceSplitVInvalidConfigCase{
            .test_name = "AxisBelowNegRank", .input_rank = 2, .axis = -3},
        ReferenceSplitVInvalidConfigCase{
            .test_name = "AxisInt32Min",
            .input_rank = 2,
            .axis = std::numeric_limits<int32_t>::min()}),
    [](const ::testing::TestParamInfo<ReferenceSplitVInvalidConfigCase>& info) {
      return info.param.test_name;
    });

TEST(SplitOpTest, ReferenceSplitVFewerOutputsThanSplitsLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 4> out0 = {-77, -77, -77, -77};
  const std::array<int32_t*, 1> outputs = {out0.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(kInput.data(), kDims.data(),
                                       /*input_rank=*/2, /*axis=*/1,
                                       /*split_sizes=*/{1, 2}, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out0, Each(-77));
}

TEST(SplitOpTest,
     ReferenceSplitVNullOutputForNonZeroChunkLeavesOtherUntouched) {
  static constexpr std::array<int32_t, 6> kInput = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 4> out0 = {-77, -77, -77, -77};
  const std::array<int32_t*, 2> outputs = {out0.data(), nullptr};

  EXPECT_THAT(ReferenceSplitV<int32_t>(kInput.data(), kDims.data(),
                                       /*input_rank=*/2, /*axis=*/1,
                                       /*split_sizes=*/{1, 2}, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out0, Each(-77));
}

TEST(SplitOpTest, ReferenceSplitVNullInputDataLeavesOutputsUntouched) {
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 4> out0 = {-77, -77, -77, -77};
  std::array<int32_t, 4> out1 = {-77, -77, -77, -77};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                       /*input_rank=*/2, /*axis=*/1,
                                       /*split_sizes=*/{1, 2}, outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out0, Each(-77));
  EXPECT_THAT(out1, Each(-77));
}

TEST(SplitOpTest, ReferenceSplitVEmptySplitSizesOnZeroAxisIsNoOp) {
  static constexpr std::array<int32_t, 2> kDims = {2, 0};

  EXPECT_THAT(ReferenceSplitV<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                       /*input_rank=*/2, /*axis=*/1,
                                       /*split_sizes=*/{}, /*outputs=*/{}),
              IsOk());
}

TEST(SplitOpTest, ReferenceSplitVEmptyOuterDimIsNoOp) {
  static constexpr std::array<int32_t, 2> kDims = {0, 3};
  std::array<int32_t, 4> out0 = {-77, -77, -77, -77};
  std::array<int32_t, 4> out1 = {-77, -77, -77, -77};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                       /*input_rank=*/2, /*axis=*/1,
                                       /*split_sizes=*/{1, 2}, outputs),
              IsOk());

  EXPECT_THAT(out0, Each(-77));
  EXPECT_THAT(out1, Each(-77));
}

TEST(SplitOpTest, ReferenceSplitVEmptyInnerDimIsNoOp) {
  static constexpr std::array<int32_t, 3> kDims = {2, 3, 0};
  std::array<int32_t, 4> out0 = {-77, -77, -77, -77};
  std::array<int32_t, 4> out1 = {-77, -77, -77, -77};
  const std::array<int32_t*, 2> outputs = {out0.data(), out1.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                       /*input_rank=*/3, /*axis=*/1,
                                       /*split_sizes=*/{1, 2}, outputs),
              IsOk());

  EXPECT_THAT(out0, Each(-77));
  EXPECT_THAT(out1, Each(-77));
}

TEST(SplitOpTest, ReferenceSplitVZeroTotalSplitAllowsNullInput) {
  static constexpr std::array<int32_t, 2> kDims = {2, 0};
  std::array<int32_t, 2> out0 = {-77, -77};
  const std::array<int32_t*, 1> outputs = {out0.data()};

  EXPECT_THAT(ReferenceSplitV<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                       /*input_rank=*/2, /*axis=*/1,
                                       /*split_sizes=*/{0}, outputs),
              IsOk());

  EXPECT_THAT(out0, Each(-77));
}

TflOptions MakeSplitOptions(int32_t num_splits) {
  auto options = std::make_unique<tflite::SplitOptionsT>();
  options->num_splits = num_splits;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_SplitOptions;
  tfl_options.value = options.release();
  return tfl_options;
}

TflOptions MakeSplitVOptions(int32_t num_splits) {
  auto options = std::make_unique<tflite::SplitVOptionsT>();
  options->num_splits = num_splits;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_SplitVOptions;
  tfl_options.value = options.release();
  return tfl_options;
}

using TensorData = MockShapeInferenceContext::TensorData;
constexpr LiteRtElementType kF32 = kLiteRtElementTypeFloat32;
constexpr LiteRtElementType kI32 = kLiteRtElementTypeInt32;
constexpr LiteRtElementType kI64 = kLiteRtElementTypeInt64;

TEST(SplitOpTest, StatelessValidCases) {
  struct Case {
    const char* name;
    TensorData axis;
    Dims input_shape;
    std::vector<Dims> expected;
  };
  const std::vector<Case> cases = {
      {"Int64Axis",
       MakeTensorData<int64_t>({}, {1}, kI64),
       {4, 6},
       {{4, 3}, {4, 3}}},
      {"DynamicAxis", {{}, {}, kI32}, {4, 6}, {{-1, -1}, {-1, -1}}},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(kLiteRtOpCodeTflSplit,
                                  {tc.axis, {tc.input_shape, {}, kF32}},
                                  MakeSplitOptions(2), /*num_outputs=*/2);
    InferenceResult result;
    ASSERT_EQ(InferSplit(ctx, result), kLiteRtStatusOk);
    EXPECT_EQ(result.output_shapes, tc.expected);
  }
}

TEST(SplitOpTest, StatelessRejectsInvalidInputs) {
  struct Case {
    const char* name;
    TensorData axis;
    Dims input_shape;
    size_t num_outputs = 2;
  };
  const std::vector<Case> cases = {
      {"NonDivisibleDim", MakeTensorData<int32_t>({}, {1}, kI32), {4, 5}},
      {"Int64AxisOverflow",
       MakeTensorData<int64_t>({}, {int64_t{1} << 33}, kI64),
       {4, 6}},
      {"Untyped8ByteOverflow",
       MakeTensorData<int64_t>({}, {int64_t{1} << 32}, kLiteRtElementTypeNone),
       {4, 6}},
      {"MultiElemAxis", MakeTensorData<int32_t>({2}, {0, 1}, kI32), {4, 6}},
      {"FloatAxis", {{}, {}, kF32}, {4, 6}},
      {"ScalarInput", {{}, {}, kI32}, {}},
      {"NegNonAxisDim", MakeTensorData<int32_t>({}, {1}, kI32), {-2, 6}},
      {"ZeroOutputs", MakeTensorData<int32_t>({}, {1}, kI32), {4, 6}, 0},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(kLiteRtOpCodeTflSplit,
                                  {tc.axis, {tc.input_shape, {}, kF32}},
                                  MakeSplitOptions(2), tc.num_outputs);
    InferenceResult result;
    EXPECT_EQ(InferSplit(ctx, result), kLiteRtStatusErrorInvalidArgument);
  }
}

TEST(SplitVOpTest, ValidCases) {
  struct Case {
    const char* name;
    Dims input_shape;
    TensorData splits;
    TensorData axis;
    int32_t num_splits;
    std::vector<Dims> expected;
  };
  const std::vector<Case> cases = {
      {"StaticInt32",
       {2, 10, 4},
       MakeTensorData<int32_t>({3}, {2, 3, 5}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32),
       3,
       {{2, 2, 4}, {2, 3, 4}, {2, 5, 4}}},
      {"MinusOneAndNegAxisInt64",
       {2, 10},
       MakeTensorData<int64_t>({3}, {3, -1, 2}, kI64),
       MakeTensorData<int32_t>({}, {-1}, kI32),
       3,
       {{2, 3}, {2, 5}, {2, 2}}},
      {"DynamicSplitsPreservesOtherDims",
       {2, 10, 4},
       {{2}, {}, kI32},
       MakeTensorData<int32_t>({}, {1}, kI32),
       2,
       {{2, -1, 4}, {2, -1, 4}}},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(
        kLiteRtOpCodeTflSplitV,
        {{tc.input_shape, {}, kF32}, tc.splits, tc.axis},
        MakeSplitVOptions(tc.num_splits), tc.num_splits);
    InferenceResult result;
    ASSERT_EQ(InferSplitV(ctx, result), kLiteRtStatusOk);
    EXPECT_EQ(result.output_shapes, tc.expected);
  }
}

TEST(SplitVOpTest, RejectsInvalidInputs) {
  struct Case {
    const char* name;
    Dims input_shape;
    TensorData splits;
    TensorData axis;
  };
  const std::vector<Case> cases = {
      {"MultipleMinusOne",
       {2, 10},
       MakeTensorData<int32_t>({2}, {-1, -1}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"SumMismatch",
       {2, 10},
       MakeTensorData<int32_t>({2}, {4, 5}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"SplitBelowMinusOne",
       {2, 10},
       MakeTensorData<int32_t>({2}, {-2, 12}, kI32),
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"DynamicFloatSplits",
       {2, 10},
       {{2}, {}, kF32},
       MakeTensorData<int32_t>({}, {1}, kI32)},
      {"ScalarInput", {}, {{2}, {}, kI32}, {{}, {}, kI32}},
      {"Int64AxisOverflow",
       {2, 10},
       MakeTensorData<int32_t>({2}, {4, 6}, kI32),
       MakeTensorData<int64_t>({}, {int64_t{1} << 33}, kI64)},
  };
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    MockShapeInferenceContext ctx(
        kLiteRtOpCodeTflSplitV,
        {{tc.input_shape, {}, kF32}, tc.splits, tc.axis}, MakeSplitVOptions(2),
        /*num_outputs=*/2);
    InferenceResult result;
    EXPECT_EQ(InferSplitV(ctx, result), kLiteRtStatusErrorInvalidArgument);
  }
}

}  // namespace
}  // namespace litert::internal
