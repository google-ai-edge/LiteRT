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

#include "litert/core/model/ops/pad.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/test/matchers.h"

namespace litert::internal {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

template <typename T>
const T* DataOrNull(const std::optional<std::vector<T>>& values) {
  return values.has_value() ? values->data() : nullptr;
}

TEST(PadOpTest, Pad) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {3, 2}};
  std::vector<Dims> output_shapes(1);

  // Paddings tensor (input 1): [rank, 2] -> [3, 2]
  // Let's pad dim 1 by 1 on each side.

  op.Inputs().clear();
  LiteRtTensorT input0;
  LiteRtTensorT pads;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&pads);

  int32_t pads_data[] = {
      0, 0,  // dim 0
      1, 1,  // dim 1
      0, 0   // dim 2
  };
  SetWeightsFromOwnedBuffer(
      pads.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(pads_data),
                               sizeof(pads_data)));
  pads.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3, 2}));

  ASSERT_EQ(InferPad(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 4, 3));
}

TEST(PadOpTest, Padv2) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {
      {1, 2, 3}, {3, 2}, {}};  // Input, Paddings, Constant
  std::vector<Dims> output_shapes(1);

  op.Inputs().clear();
  LiteRtTensorT input0;
  LiteRtTensorT pads;
  LiteRtTensorT constant_values;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&pads);
  op.Inputs().push_back(&constant_values);  // Padv2 takes 3 inputs

  int32_t pads_data[] = {
      0, 0,  // dim 0
      1, 1,  // dim 1
      0, 0   // dim 2
  };
  SetWeightsFromOwnedBuffer(
      pads.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(pads_data),
                               sizeof(pads_data)));
  pads.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3, 2}));

  ASSERT_EQ(InferPadv2(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 4, 3));
}

TEST(PadOpTest, MirrorPad) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {3, 2}};
  std::vector<Dims> output_shapes(1);

  op.Inputs().clear();
  LiteRtTensorT input0;
  LiteRtTensorT pads;
  op.Inputs().push_back(&input0);
  op.Inputs().push_back(&pads);

  int32_t pads_data[] = {
      0, 0,  // dim 0
      1, 1,  // dim 1
      0, 0   // dim 2
  };
  SetWeightsFromOwnedBuffer(
      pads.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(pads_data),
                               sizeof(pads_data)));
  pads.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3, 2}));

  ASSERT_EQ(InferMirrorPad(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 4, 3));
}

struct PadErrorCase {
  std::string test_name;
  bool omit_inputs;
  Dims input_shape;
  std::vector<int32_t> paddings;
};

using PadErrorTest = ::testing::TestWithParam<PadErrorCase>;

TEST_P(PadErrorTest, RejectsMissingInputsNegativePaddingsAndDimensionOverflow) {
  const auto& param = GetParam();
  std::vector<Dims> input_shapes = {param.input_shape, {2, 2}};
  std::vector<Dims> output_shapes(1);

  LiteRtOpT op;
  LiteRtTensorT input0;
  LiteRtTensorT pads;
  if (!param.omit_inputs) {
    pads.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 2}));
    SetWeightsFromOwnedBuffer(
        pads.Weights(),
        OwningBufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(param.paddings.data()),
            param.paddings.size() * sizeof(int32_t)));
    op.Inputs() = {&input0, &pads};
  }

  EXPECT_EQ(InferPad(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(
    PadErrorTests, PadErrorTest,
    ::testing::Values(
        PadErrorCase{"MissingInputs", /*omit_inputs=*/true, {1, 2}, {}},
        PadErrorCase{
            "NegativePadding", /*omit_inputs=*/false, {1, 2}, {0, 0, -1, 1}},
        PadErrorCase{"PaddedDimensionOverflow",
                     /*omit_inputs=*/false,
                     {1, std::numeric_limits<int32_t>::max() - 1},
                     {0, 0, 2, 2}}),
    [](const ::testing::TestParamInfo<PadErrorCase>& info) {
      return info.param.test_name;
    });

struct ReferencePadv2ValidCase {
  std::string test_name;
  std::optional<std::vector<int32_t>> input;
  std::vector<int32_t> dims;
  std::vector<int32_t> paddings;
  int32_t constant_value = 0;
  std::vector<int32_t> expected;
};

using ReferencePadv2ValidTest =
    ::testing::TestWithParam<ReferencePadv2ValidCase>;

TEST_P(ReferencePadv2ValidTest, PadsTensorWithConstantValue) {
  const ReferencePadv2ValidCase& test_case = GetParam();
  std::vector<int32_t> out(test_case.expected.size(), -99);

  EXPECT_THAT(ReferencePadv2<int32_t>(DataOrNull(test_case.input),
                                      test_case.dims.data(),
                                      static_cast<int>(test_case.dims.size()),
                                      test_case.paddings.data(),
                                      test_case.constant_value, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferencePadv2ValidTests, ReferencePadv2ValidTest,
    ::testing::Values(
        ReferencePadv2ValidCase{
            .test_name = "Asymmetric2D",
            .input = std::vector<int32_t>{1, 2, 3, 4},
            .dims = {2, 2},
            .paddings = {1, 0, 0, 2},
            .constant_value = -5,
            .expected = {-5, -5, -5, -5, 1, 2, -5, -5, 3, 4, -5, -5}},
        ReferencePadv2ValidCase{.test_name = "EmptyInputFillsConstant",
                                .input = std::nullopt,
                                .dims = {0, 2},
                                .paddings = {1, 1, 0, 0},
                                .constant_value = 9,
                                .expected = {9, 9, 9, 9}}),
    [](const ::testing::TestParamInfo<ReferencePadv2ValidCase>& info) {
      return info.param.test_name;
    });

TEST(PadOpTest, ReferencePadv2RankZeroCopiesScalar) {
  static constexpr int32_t kInput = 77;
  int32_t out = -99;

  EXPECT_THAT(ReferencePadv2<int32_t>(&kInput, /*input_dims=*/nullptr,
                                      /*rank=*/0, /*paddings=*/nullptr,
                                      /*constant_value=*/0, &out),
              IsOk());

  EXPECT_EQ(out, 77);
}

TEST(PadOpTest, ReferencePadv2EmptyOutputIsNoOp) {
  static constexpr std::array<int32_t, 2> kDims = {0, 2};
  static constexpr std::array<int32_t, 4> kPaddings = {0, 0, 0, 0};
  std::array<int32_t, 2> out = {-88, -88};

  EXPECT_THAT(ReferencePadv2<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                      /*rank=*/2, kPaddings.data(),
                                      /*constant_value=*/0, out.data()),
              IsOk());

  EXPECT_THAT(out, Each(-88));
}

struct ReferencePadv2InvalidArgsCase {
  std::string test_name;
  std::optional<std::vector<int32_t>> dims = std::vector<int32_t>{1, 2};
  int rank = 2;
  std::optional<std::vector<int32_t>> paddings =
      std::vector<int32_t>{0, 0, 0, 0};
};

using ReferencePadv2InvalidArgsTest =
    ::testing::TestWithParam<ReferencePadv2InvalidArgsCase>;

TEST_P(ReferencePadv2InvalidArgsTest, LeavesOutputUntouchedOnInvalidArgs) {
  const ReferencePadv2InvalidArgsCase& test_case = GetParam();
  static constexpr std::array<int32_t, 2> kInput = {1, 2};
  std::array<int32_t, 2> out = {-88, -88};

  EXPECT_THAT(
      ReferencePadv2<int32_t>(kInput.data(), DataOrNull(test_case.dims),
                              test_case.rank, DataOrNull(test_case.paddings),
                              /*constant_value=*/0, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-88));
}

INSTANTIATE_TEST_SUITE_P(
    ReferencePadv2InvalidArgsTests, ReferencePadv2InvalidArgsTest,
    ::testing::Values(
        ReferencePadv2InvalidArgsCase{.test_name = "NegativeRank", .rank = -1},
        ReferencePadv2InvalidArgsCase{.test_name = "NullInputDims",
                                      .dims = std::nullopt},
        ReferencePadv2InvalidArgsCase{.test_name = "NullPaddings",
                                      .paddings = std::nullopt},
        ReferencePadv2InvalidArgsCase{.test_name = "NegativeInputDim",
                                      .dims = std::vector<int32_t>{-1, 2}},
        ReferencePadv2InvalidArgsCase{
            .test_name = "NegativeBeforePadding",
            .paddings = std::vector<int32_t>{0, 0, -1, 0}},
        ReferencePadv2InvalidArgsCase{
            .test_name = "NegativeAfterPadding",
            .paddings = std::vector<int32_t>{0, 0, 0, -1}},
        ReferencePadv2InvalidArgsCase{
            .test_name = "BeforePaddedDimOverflow",
            .dims = std::vector<int32_t>{std::numeric_limits<int32_t>::max(),
                                         1},
            .paddings = std::vector<int32_t>{1, 0, 0, 0}},
        ReferencePadv2InvalidArgsCase{
            .test_name = "AfterPaddedDimOverflow",
            .dims = std::vector<int32_t>{std::numeric_limits<int32_t>::max(),
                                         1},
            .paddings = std::vector<int32_t>{0, 1, 0, 0}},
        // Input = 2^61 int32 elems (2^63 bytes fits); output = 2^62 elems
        // (2^64 bytes overflows `out_layout`).
        ReferencePadv2InvalidArgsCase{
            .test_name = "TotalOutOverflow",
            .dims = std::vector<int32_t>{1 << 20, 1 << 20, 1 << 21},
            .rank = 3,
            .paddings = std::vector<int32_t>{0, 0, 0, 0, 1 << 20, 1 << 20}}),
    [](const ::testing::TestParamInfo<ReferencePadv2InvalidArgsCase>& info) {
      return info.param.test_name;
    });

TEST(PadOpTest, ReferencePadv2RankZeroNullPointersReturnInvalidArgument) {
  static constexpr int32_t kInput = 77;
  int32_t out = -88;

  EXPECT_THAT(ReferencePadv2<int32_t>(/*input_data=*/nullptr,
                                      /*input_dims=*/nullptr, /*rank=*/0,
                                      /*paddings=*/nullptr,
                                      /*constant_value=*/0, &out),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferencePadv2<int32_t>(&kInput, /*input_dims=*/nullptr,
                                      /*rank=*/0, /*paddings=*/nullptr,
                                      /*constant_value=*/0,
                                      /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_EQ(out, -88);
}

TEST(PadOpTest, ReferencePadv2NullInputDataLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 2> kDims = {1, 2};
  static constexpr std::array<int32_t, 4> kPaddings = {0, 0, 0, 0};
  std::array<int32_t, 2> out = {-88, -88};

  EXPECT_THAT(ReferencePadv2<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                      /*rank=*/2, kPaddings.data(),
                                      /*constant_value=*/0, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-88));
}

TEST(PadOpTest, ReferencePadv2NullOutputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 2> kInput = {1, 2};
  static constexpr std::array<int32_t, 2> kDims = {1, 2};
  static constexpr std::array<int32_t, 4> kPaddings = {0, 0, 0, 0};
  static constexpr std::array<int32_t, 2> kEmptyInDims = {0, 2};
  static constexpr std::array<int32_t, 4> kNonZeroPaddings = {1, 1, 0, 0};

  EXPECT_THAT(ReferencePadv2<int32_t>(kInput.data(), kDims.data(), /*rank=*/2,
                                      kPaddings.data(), /*constant_value=*/0,
                                      /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferencePadv2<int32_t>(/*input_data=*/nullptr, kEmptyInDims.data(),
                              /*rank=*/2, kNonZeroPaddings.data(),
                              /*constant_value=*/9,
                              /*output_data=*/nullptr),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

struct ReferenceMirrorPadValidCase {
  std::string test_name;
  std::vector<int32_t> input;
  std::vector<int32_t> dims;
  std::vector<int32_t> paddings;
  bool symmetric = false;
  std::vector<int32_t> expected;
};

using ReferenceMirrorPadValidTest =
    ::testing::TestWithParam<ReferenceMirrorPadValidCase>;

TEST_P(ReferenceMirrorPadValidTest, MirrorsElementsAccordingToMode) {
  const ReferenceMirrorPadValidCase& test_case = GetParam();
  std::vector<int32_t> out(test_case.expected.size(), -99);

  EXPECT_THAT(ReferenceMirrorPad<int32_t>(
                  test_case.input.data(), test_case.dims.data(),
                  static_cast<int>(test_case.dims.size()),
                  test_case.paddings.data(), test_case.symmetric, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceMirrorPadValidTests, ReferenceMirrorPadValidTest,
    ::testing::Values(
        ReferenceMirrorPadValidCase{.test_name = "Reflect1D",
                                    .input = {10, 20, 30},
                                    .dims = {3},
                                    .paddings = {2, 2},
                                    .symmetric = false,
                                    .expected = {30, 20, 10, 20, 30, 20, 10}},
        ReferenceMirrorPadValidCase{.test_name = "Symmetric1D",
                                    .input = {10, 20, 30},
                                    .dims = {3},
                                    .paddings = {2, 2},
                                    .symmetric = true,
                                    .expected = {20, 10, 10, 20, 30, 30, 20}},
        ReferenceMirrorPadValidCase{.test_name = "Symmetric2DWithUnitDim",
                                    .input = {5, 6},
                                    .dims = {1, 2},
                                    .paddings = {1, 0, 1, 1},
                                    .symmetric = true,
                                    .expected = {5, 5, 6, 6, 5, 5, 6, 6}}),
    [](const ::testing::TestParamInfo<ReferenceMirrorPadValidCase>& info) {
      return info.param.test_name;
    });

TEST(PadOpTest, ReferenceMirrorPadRankZeroCopiesScalar) {
  static constexpr int32_t kInput = 42;
  int32_t out = -99;

  EXPECT_THAT(ReferenceMirrorPad<int32_t>(&kInput, /*input_dims=*/nullptr,
                                          /*rank=*/0, /*paddings=*/nullptr,
                                          /*symmetric=*/false, &out),
              IsOk());

  EXPECT_EQ(out, 42);
}

TEST(PadOpTest, ReferenceMirrorPadEmptyOutputIsNoOp) {
  static constexpr std::array<int32_t, 2> kDims = {0, 2};
  static constexpr std::array<int32_t, 4> kPaddings = {0, 0, 0, 0};
  std::array<int32_t, 4> out = {-66, -66, -66, -66};

  EXPECT_THAT(ReferenceMirrorPad<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                          /*rank=*/2, kPaddings.data(),
                                          /*symmetric=*/false, out.data()),
              IsOk());

  EXPECT_THAT(out, Each(-66));
}

struct ReferenceMirrorPadInvalidArgsCase {
  std::string test_name;
  std::optional<std::vector<int32_t>> dims = std::vector<int32_t>{1, 2};
  int rank = 2;
  std::optional<std::vector<int32_t>> paddings =
      std::vector<int32_t>{0, 0, 0, 0};
  bool symmetric = false;
};

using ReferenceMirrorPadInvalidArgsTest =
    ::testing::TestWithParam<ReferenceMirrorPadInvalidArgsCase>;

TEST_P(ReferenceMirrorPadInvalidArgsTest, LeavesOutputUntouchedOnInvalidArgs) {
  const ReferenceMirrorPadInvalidArgsCase& test_case = GetParam();
  static constexpr std::array<int32_t, 2> kInput = {1, 2};
  std::array<int32_t, 4> out = {-66, -66, -66, -66};

  EXPECT_THAT(
      ReferenceMirrorPad<int32_t>(
          kInput.data(), DataOrNull(test_case.dims), test_case.rank,
          DataOrNull(test_case.paddings), test_case.symmetric, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-66));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceMirrorPadInvalidArgsTests, ReferenceMirrorPadInvalidArgsTest,
    ::testing::Values(
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "ZeroInputDimWithNonZeroPad",
            .dims = std::vector<int32_t>{0, 2},
            .paddings = std::vector<int32_t>{1, 1, 0, 0}},
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "ReflectExceedsUnitDim",
            .dims = std::vector<int32_t>{1, 2},
            .paddings = std::vector<int32_t>{1, 0, 0, 0},
            .symmetric = false},
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "ReflectEqualsDim",
            .dims = std::vector<int32_t>{2, 2},
            .paddings = std::vector<int32_t>{0, 0, 2, 0},
            .symmetric = false},
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "SymmetricExceedsDim",
            .dims = std::vector<int32_t>{2, 2},
            .paddings = std::vector<int32_t>{0, 0, 3, 0},
            .symmetric = true},
        ReferenceMirrorPadInvalidArgsCase{.test_name = "NegativeRank",
                                          .rank = -1},
        ReferenceMirrorPadInvalidArgsCase{.test_name = "NullInputDims",
                                          .dims = std::nullopt},
        ReferenceMirrorPadInvalidArgsCase{.test_name = "NullPaddings",
                                          .paddings = std::nullopt},
        ReferenceMirrorPadInvalidArgsCase{.test_name = "NegativeInputDim",
                                          .dims = std::vector<int32_t>{-1, 2}},
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "NegativeBeforePadding",
            .paddings = std::vector<int32_t>{0, 0, -1, 0}},
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "NegativeAfterPadding",
            .paddings = std::vector<int32_t>{0, 0, 0, -1}},
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "BeforePaddedDimOverflow",
            .dims = std::vector<int32_t>{std::numeric_limits<int32_t>::max(),
                                         1},
            .paddings = std::vector<int32_t>{1, 0, 0, 0}},
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "AfterPaddedDimOverflow",
            .dims = std::vector<int32_t>{std::numeric_limits<int32_t>::max(),
                                         1},
            .paddings = std::vector<int32_t>{0, 1, 0, 0}},
        // Input = 2^61 int32 elems (2^63 bytes fits) and pad = 2^20 <= dim - 1;
        // output = 2^62 elems (2^64 bytes overflows `out_layout`).
        ReferenceMirrorPadInvalidArgsCase{
            .test_name = "TotalOutOverflow",
            .dims = std::vector<int32_t>{1 << 20, 1 << 20, 1 << 21},
            .rank = 3,
            .paddings = std::vector<int32_t>{0, 0, 0, 0, 1 << 20, 1 << 20}}),
    [](const ::testing::TestParamInfo<ReferenceMirrorPadInvalidArgsCase>&
           info) { return info.param.test_name; });

TEST(PadOpTest, ReferenceMirrorPadRankZeroNullPointersReturnInvalidArgument) {
  static constexpr int32_t kInput = 42;
  int32_t out = -66;

  EXPECT_THAT(ReferenceMirrorPad<int32_t>(/*input_data=*/nullptr,
                                          /*input_dims=*/nullptr, /*rank=*/0,
                                          /*paddings=*/nullptr,
                                          /*symmetric=*/false, &out),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceMirrorPad<int32_t>(&kInput, /*input_dims=*/nullptr,
                                          /*rank=*/0, /*paddings=*/nullptr,
                                          /*symmetric=*/false,
                                          /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_EQ(out, -66);
}

TEST(PadOpTest, ReferenceMirrorPadNullInputDataLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 2> kDims = {1, 2};
  static constexpr std::array<int32_t, 4> kPaddings = {0, 0, 0, 0};
  std::array<int32_t, 4> out = {-66, -66, -66, -66};

  EXPECT_THAT(ReferenceMirrorPad<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                          /*rank=*/2, kPaddings.data(),
                                          /*symmetric=*/false, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-66));
}

TEST(PadOpTest, ReferenceMirrorPadNullOutputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 2> kInput = {1, 2};
  static constexpr std::array<int32_t, 2> kDims = {1, 2};
  static constexpr std::array<int32_t, 4> kPaddings = {0, 0, 0, 0};

  EXPECT_THAT(ReferenceMirrorPad<int32_t>(kInput.data(), kDims.data(),
                                          /*rank=*/2, kPaddings.data(),
                                          /*symmetric=*/false,
                                          /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

}  // namespace
}  // namespace litert::internal
