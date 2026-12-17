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

#include "litert/core/model/ops/broadcast_to.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"
#include "litert/test/matchers.h"

namespace litert::internal {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

const int32_t* absl_nullable DataOrNull(absl::Span<const int32_t> dims) {
  return dims.empty() ? nullptr : dims.data();
}

TEST(BroadcastToOpTest, SimpleTest) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input_tensor;
  LiteRtTensorT shape_tensor;
  op.Inputs().push_back(&input_tensor);
  op.Inputs().push_back(&shape_tensor);

  std::vector<int32_t> shape_data = {2, 2};
  SetWeightsFromUnownedBuffer(
      shape_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(shape_data.data()),
                                 shape_data.size() * sizeof(int32_t)));
  shape_tensor.SetType(MakeRankedTensorType(
      kLiteRtElementTypeInt32, {static_cast<int32_t>(shape_data.size())}));

  ASSERT_EQ(InferBroadcastTo(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 2));
}

TEST(BroadcastToOpTest, ScalarBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input_tensor;
  LiteRtTensorT shape_tensor;
  op.Inputs().push_back(&input_tensor);
  op.Inputs().push_back(&shape_tensor);

  std::vector<int32_t> shape_data = {3, 1};
  SetWeightsFromUnownedBuffer(
      shape_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(shape_data.data()),
                                 shape_data.size() * sizeof(int32_t)));
  shape_tensor.SetType(MakeRankedTensorType(
      kLiteRtElementTypeInt32, {static_cast<int32_t>(shape_data.size())}));

  ASSERT_EQ(InferBroadcastTo(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(3, 1));
}

TEST(BroadcastToOpTest, InvalidBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 2}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input_tensor;
  LiteRtTensorT shape_tensor;
  op.Inputs().push_back(&input_tensor);
  op.Inputs().push_back(&shape_tensor);

  std::vector<int32_t> shape_data = {2, 3};
  SetWeightsFromUnownedBuffer(
      shape_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(shape_data.data()),
                                 shape_data.size() * sizeof(int32_t)));
  shape_tensor.SetType(MakeRankedTensorType(
      kLiteRtElementTypeInt32, {static_cast<int32_t>(shape_data.size())}));

  EXPECT_EQ(InferBroadcastTo(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

template <typename T>
std::vector<uint8_t> ToBytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

struct BroadcastToErrorCase {
  std::string test_name;
  bool omit_inputs;
  LiteRtElementType shape_type;
  std::vector<uint8_t> shape_bytes;
};

using BroadcastToErrorTest = ::testing::TestWithParam<BroadcastToErrorCase>;

TEST_P(BroadcastToErrorTest, RejectsMissingInputTensorOrInvalidTargetDims) {
  const auto& param = GetParam();
  std::vector<Dims> input_shapes = {{1, 2}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtOpT op;
  LiteRtTensorT input_tensor;
  LiteRtTensorT shape_tensor;
  if (!param.omit_inputs) {
    shape_tensor.SetType(MakeRankedTensorType(param.shape_type, {2}));
    SetWeightsFromOwnedBuffer(
        shape_tensor.Weights(),
        OwningBufferRef<uint8_t>(param.shape_bytes.data(),
                                 param.shape_bytes.size()));
    op.Inputs() = {&input_tensor, &shape_tensor};
  }

  EXPECT_EQ(InferBroadcastTo(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

INSTANTIATE_TEST_SUITE_P(
    BroadcastToErrorTests, BroadcastToErrorTest,
    ::testing::Values(
        BroadcastToErrorCase{
            "MissingInputs", /*omit_inputs=*/true, kLiteRtElementTypeInt32, {}},
        BroadcastToErrorCase{"NegativeDimInInt32Shape", /*omit_inputs=*/false,
                             kLiteRtElementTypeInt32,
                             ToBytes<int32_t>({-2, 2})},
        BroadcastToErrorCase{
            "DimExceedingInt32MaxInInt64Shape",
            /*omit_inputs=*/false, kLiteRtElementTypeInt64,
            ToBytes<int64_t>(
                {2, static_cast<int64_t>(std::numeric_limits<int32_t>::max()) +
                        1})}),
    [](const ::testing::TestParamInfo<BroadcastToErrorCase>& info) {
      return info.param.test_name;
    });

struct ReferenceBroadcastToValidCase {
  std::string test_name;
  std::vector<int32_t> input_data;
  std::vector<int32_t> input_dims;
  std::vector<int32_t> output_dims;
  std::vector<int32_t> expected;
};

using ReferenceBroadcastToValidTest =
    ::testing::TestWithParam<ReferenceBroadcastToValidCase>;

TEST_P(ReferenceBroadcastToValidTest, BroadcastsInputToTargetShape) {
  const ReferenceBroadcastToValidCase& test_case = GetParam();
  std::vector<int32_t> raw_out(test_case.expected.size(), -1);

  EXPECT_THAT(
      ReferenceBroadcastTo<int32_t>(
          test_case.input_data.data(), DataOrNull(test_case.input_dims),
          static_cast<int>(test_case.input_dims.size()),
          DataOrNull(test_case.output_dims),
          static_cast<int>(test_case.output_dims.size()), raw_out.data()),
      IsOk());
  EXPECT_THAT(raw_out, ElementsAreArray(test_case.expected));

  std::vector<int32_t> view_out(test_case.expected.size(), -1);
  EXPECT_THAT(
      ReferenceBroadcastTo<int32_t>(
          ConstTensorView<int32_t>{test_case.input_data, test_case.input_dims},
          TensorView<int32_t>{absl::MakeSpan(view_out), test_case.output_dims}),
      IsOk());
  EXPECT_THAT(view_out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceBroadcastToValidTests, ReferenceBroadcastToValidTest,
    ::testing::Values(
        ReferenceBroadcastToValidCase{
            .test_name = "MiddleSingleton3D",
            .input_data = {1, 2, 3, 4, 5, 6},
            .input_dims = {2, 1, 3},
            .output_dims = {2, 2, 3},
            .expected = {1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6}},
        ReferenceBroadcastToValidCase{.test_name = "TrailingSingleton2D",
                                      .input_data = {10, 20},
                                      .input_dims = {2, 1},
                                      .output_dims = {2, 3},
                                      .expected = {10, 10, 10, 20, 20, 20}},
        ReferenceBroadcastToValidCase{.test_name = "RankExpansion1DTo2D",
                                      .input_data = {7, 8, 9},
                                      .input_dims = {3},
                                      .output_dims = {2, 3},
                                      .expected = {7, 8, 9, 7, 8, 9}},
        ReferenceBroadcastToValidCase{.test_name = "ScalarTo2D",
                                      .input_data = {42},
                                      .input_dims = {},
                                      .output_dims = {2, 2},
                                      .expected = {42, 42, 42, 42}},
        ReferenceBroadcastToValidCase{.test_name = "ScalarToScalar",
                                      .input_data = {42},
                                      .input_dims = {},
                                      .output_dims = {},
                                      .expected = {42}}),
    [](const ::testing::TestParamInfo<ReferenceBroadcastToValidCase>& info) {
      return info.param.test_name;
    });

TEST(BroadcastToOpTest, ReferenceBroadcastToEmptyOutputAllowsNullDataPointers) {
  static constexpr std::array<int32_t, 2> kInDims = {1, 3};
  static constexpr std::array<int32_t, 2> kOutDims = {0, 3};
  static constexpr std::array<int32_t, 3> kInData = {1, 2, 3};

  EXPECT_THAT(ReferenceBroadcastTo<int32_t>(
                  /*input_data=*/nullptr, kInDims.data(),
                  static_cast<int>(kInDims.size()), kOutDims.data(),
                  static_cast<int>(kOutDims.size()), /*output_data=*/nullptr),
              IsOk());

  // TensorView overload validates input capacity and accepts empty output span.
  EXPECT_THAT(ReferenceBroadcastTo<int32_t>(
                  ConstTensorView<int32_t>{kInData, kInDims},
                  TensorView<int32_t>{absl::Span<int32_t>(), kOutDims}),
              IsOk());
  static constexpr std::array<int32_t, 2> kEmptyInDims = {0, 3};
  EXPECT_THAT(
      ReferenceBroadcastTo<int32_t>(
          ConstTensorView<int32_t>{absl::Span<const int32_t>(), kEmptyInDims},
          TensorView<int32_t>{absl::Span<int32_t>(), kOutDims}),
      IsOk());
}

struct ReferenceBroadcastToErrorCase {
  std::string test_name;
  std::vector<int32_t> input_dims = {1, 3};
  int input_rank = 2;
  std::vector<int32_t> output_dims = {2, 3};
  int output_rank = 2;
};

using ReferenceBroadcastToErrorTest =
    ::testing::TestWithParam<ReferenceBroadcastToErrorCase>;

TEST_P(ReferenceBroadcastToErrorTest, RejectsInvalidShapeOrRankArguments) {
  const ReferenceBroadcastToErrorCase& test_case = GetParam();
  static constexpr std::array<int32_t, 6> kInputData = {1, 2, 3, 4, 5, 6};
  std::array<int32_t, 16> out;
  out.fill(-1);

  EXPECT_THAT(ReferenceBroadcastTo<int32_t>(
                  kInputData.data(), DataOrNull(test_case.input_dims),
                  test_case.input_rank, DataOrNull(test_case.output_dims),
                  test_case.output_rank, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-1));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceBroadcastToErrorTests, ReferenceBroadcastToErrorTest,
    ::testing::Values(
        ReferenceBroadcastToErrorCase{.test_name = "NegativeInputRank",
                                      .input_rank = -1},
        ReferenceBroadcastToErrorCase{.test_name = "NegativeOutputRank",
                                      .output_rank = -1},
        ReferenceBroadcastToErrorCase{
            .test_name = "NullInputDims", .input_dims = {}, .input_rank = 1},
        ReferenceBroadcastToErrorCase{
            .test_name = "NullOutputDims", .output_dims = {}, .output_rank = 2},
        ReferenceBroadcastToErrorCase{.test_name = "IncompatibleShape",
                                      .input_dims = {2, 1, 3},
                                      .input_rank = 3,
                                      .output_dims = {2, 2, 4},
                                      .output_rank = 3},
        ReferenceBroadcastToErrorCase{.test_name = "InputRankExceedsOutputRank",
                                      .input_dims = {2, 3},
                                      .input_rank = 2,
                                      .output_dims = {3},
                                      .output_rank = 1},
        ReferenceBroadcastToErrorCase{.test_name = "ByteCountOverflow",
                                      .input_dims = {},
                                      .input_rank = 0,
                                      .output_dims = {1 << 30, 1 << 30, 8},
                                      .output_rank = 3}),
    [](const ::testing::TestParamInfo<ReferenceBroadcastToErrorCase>& info) {
      return info.param.test_name;
    });

TEST(BroadcastToOpTest, ReferenceBroadcastToRejectsNullInputData) {
  static constexpr std::array<int32_t, 2> kOutDims = {2, 2};
  std::array<int32_t, 4> out = {-1, -1, -1, -1};

  EXPECT_THAT(
      ReferenceBroadcastTo<int32_t>(
          /*input_data=*/nullptr, /*input_dims=*/nullptr, /*input_rank=*/0,
          kOutDims.data(), static_cast<int>(kOutDims.size()), out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-1));
}

TEST(BroadcastToOpTest, ReferenceBroadcastToRejectsNullOutputData) {
  static constexpr std::array<int32_t, 1> kInput = {42};
  static constexpr std::array<int32_t, 2> kOutDims = {2, 2};

  EXPECT_THAT(ReferenceBroadcastTo<int32_t>(
                  kInput.data(), /*input_dims=*/nullptr, /*input_rank=*/0,
                  kOutDims.data(), static_cast<int>(kOutDims.size()),
                  /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(BroadcastToOpTest, ReferenceBroadcastToTensorViewRejectsUndersizedSpans) {
  static constexpr std::array<int32_t, 1> kInDims = {2};
  static constexpr std::array<int32_t, 2> kOutDims = {2, 2};
  static constexpr std::array<int32_t, 2> kIncompatibleOutDims = {2, 3};
  static constexpr std::array<int32_t, 2> kInData = {10, 20};
  std::array<int32_t, 6> out_data;
  out_data.fill(-1);

  EXPECT_THAT(
      ReferenceBroadcastTo<int32_t>(
          ConstTensorView<int32_t>{kInData, kInDims},
          TensorView<int32_t>{absl::MakeSpan(out_data), kIncompatibleOutDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceBroadcastTo<int32_t>(
          ConstTensorView<int32_t>{absl::MakeConstSpan(kInData).first(1),
                                   kInDims},
          TensorView<int32_t>{absl::MakeSpan(out_data).first(4), kOutDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceBroadcastTo<int32_t>(
          ConstTensorView<int32_t>{kInData, kInDims},
          TensorView<int32_t>{absl::MakeSpan(out_data).first(3), kOutDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  static constexpr std::array<int32_t, 2> kNonEmptyInDims = {1, 3};
  static constexpr std::array<int32_t, 2> kEmptyOutDims = {0, 3};
  EXPECT_THAT(ReferenceBroadcastTo<int32_t>(
                  ConstTensorView<int32_t>{kInData, kNonEmptyInDims},
                  TensorView<int32_t>{absl::Span<int32_t>(), kEmptyOutDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out_data, Each(-1));
}

TEST(BroadcastToOpTest, ReferenceBroadcastToExpandsSingletonToHigherRank) {
  static constexpr std::array<int32_t, 1> kInDims = {1};
  static constexpr std::array<int32_t, 2> kOutDims = {2, 3};
  static constexpr std::array<int32_t, 1> kInData = {7};
  std::array<int32_t, 6> out = {};

  EXPECT_THAT(ReferenceBroadcastTo<int32_t>(
                  ConstTensorView<int32_t>{kInData, kInDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kOutDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(7, 7, 7, 7, 7, 7));
}

}  // namespace
}  // namespace litert::internal
