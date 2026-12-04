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

#include "litert/core/model/ops/gather.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/core/model/model.h"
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

TEST(GatherOpTest, SimpleGatherAxis0) {
  LiteRtOpT op;
  // Input [2, 2], Indices [2]
  std::vector<Dims> input_shapes = {{2, 2}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = std::make_unique<tflite::GatherOptionsT>();
  options->axis = 0;
  options->batch_dims = 0;

  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_GatherOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferGather(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // Output: [2] + [2] = [2, 2]
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 2));
}

TEST(GatherOpTest, GatherAxis1) {
  LiteRtOpT op;
  // Input [1, 2, 3], Indices [2]
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = std::make_unique<tflite::GatherOptionsT>();
  options->axis = 1;
  options->batch_dims = 0;

  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_GatherOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferGather(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // Output: Input[:1] + Indices + Input[1+1:] -> [1] + [2] + [3] = [1, 2, 3]
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(GatherOpTest, GatherScalarIndex) {
  LiteRtOpT op;
  // Input [2, 2], Indices [] (scalar)
  std::vector<Dims> input_shapes = {{2, 2}, {}};
  std::vector<Dims> output_shapes(1);

  auto options = std::make_unique<tflite::GatherOptionsT>();
  options->axis = 0;

  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_GatherOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferGather(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // Output: Input[:0] + [] + Input[1:] -> [] + [] + [2] = [2]
  EXPECT_THAT(output_shapes[0], ElementsAre(2));
}

TEST(GatherOpTest, GatherLastAxis) {
  LiteRtOpT op;
  // Input [1, 2, 3], Indices [2]
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = std::make_unique<tflite::GatherOptionsT>();
  options->axis = 2;  // -1 or 2

  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_GatherOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferGather(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // Output: Input[:2] + Indices + Input[3:] -> [1, 2] + [2] + [] = [1, 2, 2]
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 2));
}

TEST(GatherOpTest, GatherNegativeAxis) {
  LiteRtOpT op;
  // Input [1, 2, 3], Indices [2]
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2}};
  std::vector<Dims> output_shapes(1);

  auto options = std::make_unique<tflite::GatherOptionsT>();
  options->axis = -1;

  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_GatherOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferGather(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // Output: [1, 2, 2] same as above
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 2));
}

TEST(GatherOpTest, EmbeddingLookup) {
  LiteRtOpT op;
  // Ids [2], Params [10, 5] (Lookup 2 vectors of size 5)
  std::vector<Dims> input_shapes = {{2}, {10, 5}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(
      InferEmbeddingLookup(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 5));
}

TEST(GatherOpTest, EmbeddingLookupEmptyIdsAnd3DParams) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{0}, {10, 4, 8}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(
      InferEmbeddingLookup(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(0, 4, 8));
}

struct EmbeddingLookupErrorCase {
  std::string test_name;
  std::vector<Dims> input_shapes;
  bool attach_tensors;
  LiteRtElementType ids_type;
};

using EmbeddingLookupErrorTest =
    ::testing::TestWithParam<EmbeddingLookupErrorCase>;

TEST_P(EmbeddingLookupErrorTest, RejectsInvalidRanksAndTypes) {
  const auto& param = GetParam();
  LiteRtOpT op;
  LiteRtTensorT ids_tensor;
  LiteRtTensorT params_tensor;
  if (param.attach_tensors) {
    ids_tensor.SetType(
        MakeRankedTensorType(param.ids_type, param.input_shapes[0]));
    params_tensor.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, param.input_shapes[1]));
    op.Inputs() = {&ids_tensor, &params_tensor};
  }
  std::vector<Dims> input_shapes = param.input_shapes;
  std::vector<Dims> output_shapes(1);
  EXPECT_EQ(
      InferEmbeddingLookup(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusErrorInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(
    EmbeddingLookupErrorTests, EmbeddingLookupErrorTest,
    ::testing::Values(EmbeddingLookupErrorCase{"Rank2Ids",
                                               {{2, 1}, {10, 5}},
                                               /*attach_tensors=*/false,
                                               kLiteRtElementTypeInt32},
                      EmbeddingLookupErrorCase{"Rank1Params",
                                               {{2}, {10}},
                                               /*attach_tensors=*/false,
                                               kLiteRtElementTypeInt32},
                      EmbeddingLookupErrorCase{"Float32IdsTensor",
                                               {{2}, {10, 5}},
                                               /*attach_tensors=*/true,
                                               kLiteRtElementTypeFloat32}),
    [](const ::testing::TestParamInfo<EmbeddingLookupErrorCase>& info) {
      return info.param.test_name;
    });

struct BlockwiseEmbeddingLookupShapeCase {
  std::string test_name;
  Dims params_shape;
  Dims scales_shape;
  LiteRtStatus expected_status;
  Dims expected_output_shape = {};
};

using BlockwiseEmbeddingLookupShapeTest =
    ::testing::TestWithParam<BlockwiseEmbeddingLookupShapeCase>;

TEST_P(BlockwiseEmbeddingLookupShapeTest,
       ValidatesScaleShapeAndStaticParameterContract) {
  const auto& param = GetParam();
  LiteRtOpT op;
  LiteRtTensorT ids_tensor;
  ids_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
  LiteRtTensorT params_tensor;
  params_tensor.SetType(
      MakeRankedTensorType(kLiteRtElementTypeInt4, param.params_shape));
  LiteRtTensorT scales_tensor;
  scales_tensor.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, param.scales_shape));

  params_tensor.SetQTypeId(kLiteRtQuantizationBlockWise);
  params_tensor.Qparams().second.block_wise.scales = &scales_tensor;
  params_tensor.Qparams().second.block_wise.zero_points = nullptr;
  params_tensor.Qparams().second.block_wise.block_size = 32;
  op.Inputs() = {&ids_tensor, &params_tensor};

  std::vector<Dims> input_shapes = {{2}, param.params_shape};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(
      InferEmbeddingLookup(op, absl::MakeSpan(input_shapes), output_shapes),
      param.expected_status);
  if (param.expected_status == kLiteRtStatusOk) {
    EXPECT_EQ(output_shapes[0], param.expected_output_shape);
  }
}

INSTANTIATE_TEST_SUITE_P(
    BlockwiseEmbeddingLookupShapeTests, BlockwiseEmbeddingLookupShapeTest,
    ::testing::Values(
        BlockwiseEmbeddingLookupShapeCase{
            "ScalesDimensionProductOverflow",
            /*params_shape=*/{4, 32},
            /*scales_shape=*/{1073741824, 1073741824, 1073741824, 4},
            kLiteRtStatusErrorInvalidArgument,
        },
        BlockwiseEmbeddingLookupShapeCase{
            "ZeroSizedScalesForNonEmptyParams",
            /*params_shape=*/{4, 32},
            /*scales_shape=*/{0, 1},
            kLiteRtStatusErrorInvalidArgument,
        },
        BlockwiseEmbeddingLookupShapeCase{
            "ScalarScaleSingleBlockAccepted",
            /*params_shape=*/{1, 32},
            /*scales_shape=*/{},
            kLiteRtStatusOk,
            {2, 32},
        },
        BlockwiseEmbeddingLookupShapeCase{
            "ScalarScaleTwoBlocksRejected",
            /*params_shape=*/{2, 32},
            /*scales_shape=*/{},
            kLiteRtStatusErrorInvalidArgument,
        },
        BlockwiseEmbeddingLookupShapeCase{
            "DynamicScaleDimensionRejected",
            /*params_shape=*/{2, 32},
            /*scales_shape=*/{-1},
            kLiteRtStatusErrorInvalidArgument,
        }),
    [](const ::testing::TestParamInfo<BlockwiseEmbeddingLookupShapeCase>&
           info) { return info.param.test_name; });

TEST(GatherOpTest, GatherNd) {
  LiteRtOpT op;
  // Input [2, 2], Indices [2, 1]
  std::vector<Dims> input_shapes = {{2, 2}, {2, 1}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferGatherNd(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 2));
}

TEST(GatherOpTest, GatherNdSlice) {
  LiteRtOpT op;
  // Input [2, 2], Indices [1, 2]
  std::vector<Dims> input_shapes = {{2, 2}, {1, 2}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferGatherNd(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  // Output: [1] (indices batch dim) + [] (input suffix) = [1]
  EXPECT_THAT(output_shapes[0], ElementsAre(1));
}

struct HashtableLookupCase {
  std::string test_name;
  std::vector<Dims> input_shapes;
  bool attach_string_tensors = false;
  LiteRtStatus expected_status = kLiteRtStatusOk;
  Dims expected_output0 = {};
  Dims expected_output1 = {};
};

using HashtableLookupTest = ::testing::TestWithParam<HashtableLookupCase>;

TEST_P(HashtableLookupTest, InfersShapesAndValidatesContracts) {
  const auto& param = GetParam();
  LiteRtOpT op;
  LiteRtTensorT lookup_tensor;
  LiteRtTensorT key_tensor;
  LiteRtTensorT value_tensor;
  LiteRtTensorT output_tensor;
  LiteRtTensorT hits_tensor;
  if (param.attach_string_tensors) {
    lookup_tensor.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt32, param.input_shapes[0]));
    key_tensor.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt32, param.input_shapes[1]));
    value_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeTfString,
                                              param.input_shapes[2]));
    output_tensor.SetType(
        MakeRankedTensorType(kLiteRtElementTypeTfString, {4}));
    hits_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeUInt8, {4}));
    op.Inputs() = {&lookup_tensor, &key_tensor, &value_tensor};
    op.Outputs() = {&output_tensor, &hits_tensor};
  }

  std::vector<Dims> output_shapes(2);
  ASSERT_EQ(InferHashtableLookup(op, absl::MakeSpan(param.input_shapes),
                                 output_shapes),
            param.expected_status);
  if (param.expected_status == kLiteRtStatusOk) {
    EXPECT_EQ(output_shapes[0], param.expected_output0);
    EXPECT_EQ(output_shapes[1], param.expected_output1);
  }
}

INSTANTIATE_TEST_SUITE_P(
    HashtableLookupTests, HashtableLookupTest,
    ::testing::Values(HashtableLookupCase{"Valid2DValue",
                                          {{4}, {3}, {3, 2}},
                                          /*attach_string_tensors=*/false,
                                          kLiteRtStatusOk,
                                          {4, 2},
                                          {4}},
                      HashtableLookupCase{"MismatchedKeyAndValueRowsRejected",
                                          {{4}, {3}, {5, 2}},
                                          /*attach_string_tensors=*/false,
                                          kLiteRtStatusErrorInvalidArgument},
                      HashtableLookupCase{"Rank2LookupRejected",
                                          {{4, 1}, {3}, {3, 2}},
                                          /*attach_string_tensors=*/false,
                                          kLiteRtStatusErrorInvalidArgument},
                      HashtableLookupCase{"2DStringValueRejected",
                                          {{4}, {3}, {3, 2}},
                                          /*attach_string_tensors=*/true,
                                          kLiteRtStatusErrorInvalidArgument},
                      HashtableLookupCase{"1DStringValueAccepted",
                                          {{4}, {3}, {3}},
                                          /*attach_string_tensors=*/true,
                                          kLiteRtStatusOk,
                                          {4},
                                          {4}}),
    [](const ::testing::TestParamInfo<HashtableLookupCase>& info) {
      return info.param.test_name;
    });

struct GatherOutputCountErrorCase {
  std::string test_name;
  bool is_gather_nd;
  size_t num_outputs;
};

using GatherOutputCountErrorTest =
    ::testing::TestWithParam<GatherOutputCountErrorCase>;

TEST_P(GatherOutputCountErrorTest, RejectsInvalidOutputShapesCount) {
  const auto& param = GetParam();
  LiteRtOpT op;
  std::vector<Dims> output_shapes(param.num_outputs);
  if (param.is_gather_nd) {
    std::vector<Dims> inputs = {{2, 2}, {2, 1}};
    EXPECT_EQ(InferGatherNd(op, absl::MakeSpan(inputs), output_shapes),
              kLiteRtStatusErrorInvalidArgument);
  } else {
    std::vector<Dims> inputs = {{2, 2}, {2}};
    EXPECT_EQ(InferGather(op, absl::MakeSpan(inputs), output_shapes),
              kLiteRtStatusErrorInvalidArgument);
  }
}

INSTANTIATE_TEST_SUITE_P(
    GatherOutputCountErrorTests, GatherOutputCountErrorTest,
    ::testing::Values(
        GatherOutputCountErrorCase{"GatherEmptyOutputs", false, 0},
        GatherOutputCountErrorCase{"GatherTwoOutputs", false, 2},
        GatherOutputCountErrorCase{"GatherNdEmptyOutputs", true, 0},
        GatherOutputCountErrorCase{"GatherNdTwoOutputs", true, 2}),
    [](const ::testing::TestParamInfo<GatherOutputCountErrorCase>& info) {
      return info.param.test_name;
    });

TEST(GatherOpTest, ReferenceGatherNdCopiesIndexedRowSlices) {
  static constexpr std::array<int32_t, 6> kParams = {10, 11, 20, 21, 30, 31};
  static constexpr std::array<int32_t, 2> kParamsDims = {3, 2};
  static constexpr std::array<int32_t, 2> kIndices = {2, 0};
  static constexpr std::array<int32_t, 2> kIndicesDims = {2, 1};
  std::array<int32_t, 4> out = {-1, -1, -1, -1};

  EXPECT_THAT((ReferenceGatherNd<int32_t, int32_t>(
                  kParams.data(), kParamsDims.data(), 2, kIndices.data(),
                  kIndicesDims.data(), 2, out.data())),
              IsOk());

  EXPECT_THAT(out, ElementsAre(30, 31, 10, 11));
}

TEST(GatherOpTest, ReferenceGatherNdCopiesScalarsWithInt64Indices) {
  static constexpr std::array<float, 6> kParams = {1.0f, 2.0f, 3.0f,
                                                   4.0f, 5.0f, 6.0f};
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 3};
  static constexpr std::array<int64_t, 4> kIndices = {1, 2, 0, 1};
  static constexpr std::array<int32_t, 2> kIndicesDims = {2, 2};
  std::array<float, 2> out = {-1.0f, -1.0f};

  EXPECT_THAT((ReferenceGatherNd<float, int64_t>(
                  kParams.data(), kParamsDims.data(), 2, kIndices.data(),
                  kIndicesDims.data(), 2, out.data())),
              IsOk());

  EXPECT_THAT(out, ElementsAre(6.0f, 2.0f));
}

TEST(GatherOpTest, ReferenceGatherNdRankOneIndicesProducesRankZeroScalar) {
  static constexpr std::array<int32_t, 6> kParams = {10, 11, 12, 20, 21, 22};
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 3};
  static constexpr std::array<int32_t, 2> kIndices = {1, 2};
  static constexpr std::array<int32_t, 1> kIndicesDims = {2};
  int32_t out = -1;

  EXPECT_THAT((ReferenceGatherNd<int32_t, int32_t>(
                  kParams.data(), kParamsDims.data(), 2, kIndices.data(),
                  kIndicesDims.data(), 1, &out)),
              IsOk());
  EXPECT_EQ(out, 22);
}

TEST(GatherOpTest, ReferenceGatherNdInt16IndicesHandleParamsDimAboveInt16Max) {
  // Regression test: narrowing `params_dims[0] = 40000` to `int16_t` wraps
  // negative and would erroneously treat valid index `100` as out-of-bounds.
  std::vector<int32_t> params(40000, 0);
  params[100] = 777;
  static constexpr std::array<int32_t, 2> kParamsDims = {40000, 1};
  static constexpr std::array<int16_t, 2> kIndices = {100, -1};
  static constexpr std::array<int32_t, 2> kIndicesDims = {2, 1};
  std::array<int32_t, 2> out = {-9, -9};

  EXPECT_THAT((ReferenceGatherNd<int32_t, int16_t>(
                  params.data(), kParamsDims.data(), 2, kIndices.data(),
                  kIndicesDims.data(), 2, out.data())),
              IsOk());
  EXPECT_THAT(out, ElementsAre(777, 0));
}

TEST(GatherOpTest, ReferenceGatherNdOutOfBoundsZeroFillsSlice) {
  static constexpr std::array<int32_t, 4> kParams = {10, 11, 20, 21};
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 2};
  static constexpr std::array<int32_t, 3> kIndices = {-1, 2, 1};
  static constexpr std::array<int32_t, 2> kIndicesDims = {3, 1};
  std::array<int32_t, 6> out = {99, 99, 99, 99, 99, 99};

  EXPECT_THAT((ReferenceGatherNd<int32_t, int32_t>(
                  kParams.data(), kParamsDims.data(), 2, kIndices.data(),
                  kIndicesDims.data(), 2, out.data())),
              IsOk());

  EXPECT_THAT(out, ElementsAre(0, 0, 0, 0, 20, 21));
}

TEST(GatherOpTest, ReferenceGatherNdEmptyParamsWithNonEmptyOutputZeroFills) {
  static constexpr std::array<int32_t, 2> kParamsDims = {0, 2};
  static constexpr std::array<int32_t, 1> kIndices = {0};
  static constexpr std::array<int32_t, 2> kIndicesDims = {1, 1};
  std::array<int32_t, 2> out = {99, 99};

  EXPECT_THAT((ReferenceGatherNd<int32_t, int32_t>(
                  /*params_data=*/nullptr, kParamsDims.data(), 2,
                  kIndices.data(), kIndicesDims.data(), 2, out.data())),
              IsOk());
  EXPECT_THAT(out, ElementsAre(0, 0));
}

struct ReferenceGatherNdInvalidShapeCase {
  std::string test_name;
  std::vector<int32_t> params_dims = {2, 2};
  int params_rank = 2;
  std::vector<int32_t> indices = {0};
  std::vector<int32_t> indices_dims = {1, 1};
  int indices_rank = 2;
};

using ReferenceGatherNdInvalidShapeTest =
    ::testing::TestWithParam<ReferenceGatherNdInvalidShapeCase>;

TEST_P(ReferenceGatherNdInvalidShapeTest, LeavesOutputUntouchedOnInvalidArgs) {
  const ReferenceGatherNdInvalidShapeCase& test_case = GetParam();
  static constexpr std::array<int32_t, 4> kParams = {10, 11, 20, 21};
  std::array<int32_t, 2> out = {-7, -7};

  EXPECT_THAT(
      (ReferenceGatherNd<int32_t, int32_t>(
          kParams.data(), test_case.params_dims.data(), test_case.params_rank,
          test_case.indices.data(), test_case.indices_dims.data(),
          test_case.indices_rank, out.data())),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-7));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceGatherNdInvalidShapeTests, ReferenceGatherNdInvalidShapeTest,
    ::testing::Values(
        ReferenceGatherNdInvalidShapeCase{.test_name = "ZeroParamsRank",
                                          .params_rank = 0},
        ReferenceGatherNdInvalidShapeCase{.test_name = "NegativeParamsRank",
                                          .params_rank = -1},
        ReferenceGatherNdInvalidShapeCase{.test_name = "ZeroIndicesRank",
                                          .indices_rank = 0},
        ReferenceGatherNdInvalidShapeCase{.test_name = "NegativeIndicesRank",
                                          .indices_rank = -1},
        ReferenceGatherNdInvalidShapeCase{.test_name = "ZeroIndexDepth",
                                          .indices_dims = {1, 0}},
        ReferenceGatherNdInvalidShapeCase{
            .test_name = "IndexDepthExceedsParamsRank", .indices_dims = {1, 3}},
        ReferenceGatherNdInvalidShapeCase{.test_name = "NegativeParamsDim",
                                          .params_dims = {2, -1}},
        ReferenceGatherNdInvalidShapeCase{.test_name = "NegativeIndicesDim",
                                          .indices_dims = {-1, 1}},
        ReferenceGatherNdInvalidShapeCase{
            .test_name = "NumSlicesOverflow",
            .indices_dims = {65536, 65536, 65536, 65536, 1},
            .indices_rank = 5},
        ReferenceGatherNdInvalidShapeCase{
            .test_name = "SliceSizeOverflow",
            .params_dims = {1, 65536, 65536, 65536, 65536},
            .params_rank = 5},
        ReferenceGatherNdInvalidShapeCase{.test_name = "OutputOnlyOverflow",
                                          .params_dims = {2, 1 << 24},
                                          .params_rank = 2,
                                          .indices_dims = {1 << 20, 1 << 20, 1},
                                          .indices_rank = 3},
        ReferenceGatherNdInvalidShapeCase{
            .test_name = "TotalParamsOverflow",
            .params_dims = {65536, 65536, 65536, 65536, 1},
            .params_rank = 5,
            .indices = {0, 0, 0, 0},
            .indices_dims = {1, 4}},
        ReferenceGatherNdInvalidShapeCase{
            .test_name = "ParamsStridesOverflow",
            .params_dims = {1, 65536, 65536, 65536, 65536, 1},
            .params_rank = 6,
            .indices = {0, 0, 0, 0, 0},
            .indices_dims = {1, 5}}),
    [](const ::testing::TestParamInfo<ReferenceGatherNdInvalidShapeCase>&
           info) { return info.param.test_name; });

TEST(GatherOpTest, ReferenceGatherNdEmptyIndicesIsNoOp) {
  static constexpr std::array<int32_t, 4> kParams = {10, 11, 20, 21};
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 2};
  static constexpr std::array<int32_t, 2> kIndicesDims = {0, 1};
  std::array<int32_t, 2> out = {-7, -7};

  EXPECT_THAT(
      (ReferenceGatherNd<int32_t, int32_t>(
          kParams.data(), kParamsDims.data(), 2,
          /*indices_data=*/nullptr, kIndicesDims.data(), 2, out.data())),
      IsOk());

  EXPECT_THAT(out, Each(-7));
}

TEST(GatherOpTest, ReferenceGatherNdZeroSliceSizeIsNoOp) {
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 0};
  static constexpr std::array<int32_t, 1> kIndices = {0};
  static constexpr std::array<int32_t, 2> kIndicesDims = {1, 1};
  std::array<int32_t, 2> out = {-7, -7};

  EXPECT_THAT((ReferenceGatherNd<int32_t, int32_t>(
                  /*params_data=*/nullptr, kParamsDims.data(), 2,
                  kIndices.data(), kIndicesDims.data(), 2, out.data())),
              IsOk());

  EXPECT_THAT(out, Each(-7));
}

TEST(GatherOpTest, ReferenceGatherNdNullIndicesDataLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 4> kParams = {10, 11, 20, 21};
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 2};
  static constexpr std::array<int32_t, 2> kIndicesDims = {1, 1};
  std::array<int32_t, 2> out = {-7, -7};

  EXPECT_THAT(
      (ReferenceGatherNd<int32_t, int32_t>(
          kParams.data(), kParamsDims.data(), 2,
          /*indices_data=*/nullptr, kIndicesDims.data(), 2, out.data())),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-7));
}

TEST(GatherOpTest, ReferenceGatherNdNullParamsDataLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 2};
  // Slice 0 is out-of-bounds and slice 1 is in-bounds: upfront validation must
  // reject null params without zero-filling slice 0.
  static constexpr std::array<int32_t, 2> kIndices = {-1, 0};
  static constexpr std::array<int32_t, 2> kIndicesDims = {2, 1};
  std::array<int32_t, 4> out = {-7, -7, -7, -7};

  EXPECT_THAT((ReferenceGatherNd<int32_t, int32_t>(
                  /*params_data=*/nullptr, kParamsDims.data(), 2,
                  kIndices.data(), kIndicesDims.data(), 2, out.data())),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-7));
}

TEST(GatherOpTest, ReferenceGatherNdNullOutputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 4> kParams = {10, 11, 20, 21};
  static constexpr std::array<int32_t, 2> kParamsDims = {2, 2};
  static constexpr std::array<int32_t, 1> kIndices = {0};
  static constexpr std::array<int32_t, 2> kIndicesDims = {1, 1};

  EXPECT_THAT((ReferenceGatherNd<int32_t, int32_t>(
                  kParams.data(), kParamsDims.data(), 2, kIndices.data(),
                  kIndicesDims.data(), 2, /*output_data=*/nullptr)),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

}  // namespace
}  // namespace litert::internal
