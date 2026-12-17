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

#include "litert/core/model/ops/reductions.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/reference_numeric_utils.h"
#include "litert/core/model/ops/simple_unary.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/matchers.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

struct FakeHalf {
  uint16_t bits = 0;

  constexpr FakeHalf() = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeHalf(float value) : bits(Encode(value)) {}
  explicit operator float() const { return Decode(bits); }

  static uint16_t Encode(float value) {
    uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    return static_cast<uint16_t>(raw >> 16);
  }

  static float Decode(uint16_t encoded) {
    const uint32_t raw = static_cast<uint32_t>(encoded) << 16;
    float value = 0.0f;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
  }
};

}  // namespace

template <>
struct IsFloatingPoint<FakeHalf> : std::true_type {};

namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

TEST(ReductionsOpTest, Cumsum) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {1}};  // Input, Axis
  std::vector<Dims> output_shapes(1);

  // Cumsum is actually Unary in simple_unary.h as macro, but defined there.
  // It maintains shape.
  ASSERT_EQ(InferCumsum(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(ReductionsOpTest, MeanKeepDims) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3},
                                    {2}};  // Input, Axis (const)
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);       // Input 0 placeholder
  op.Inputs().push_back(&axis_tensor);  // Input 1 (Axis)

  int32_t axis_data[] = {1, 2};
  SetWeightsFromOwnedBuffer(
      axis_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(axis_data),
                               sizeof(axis_data)));

  auto options = std::make_unique<tflite::ReducerOptionsT>();
  options->keep_dims = true;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_ReducerOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 1, 1, 3));
}

TEST(ReductionsOpTest, ArgMax) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {1}};  // Input, Axis
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);

  int32_t axis_data[] = {3};  // Axis 3
  SetWeightsFromOwnedBuffer(
      axis_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(axis_data),
                               sizeof(axis_data)));

  ASSERT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 10, 10));  // Rank reduced
}

TEST(ReductionsOpTest, ArgMin) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {1}};  // Input, Axis
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);

  int32_t axis_data[] = {3};  // Axis 3
  SetWeightsFromOwnedBuffer(
      axis_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(axis_data),
                               sizeof(axis_data)));

  ASSERT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 10, 10));  // Rank reduced
}

TEST(ReductionsOpTest, SumReduce) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 112, 112, 32}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);

  int32_t axis_data[] = {1, 2};
  SetWeightsFromOwnedBuffer(
      axis_tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(axis_data),
                               sizeof(axis_data)));

  auto options = std::make_unique<tflite::ReducerOptionsT>();
  options->keep_dims = false;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_ReducerOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 32));
}

template <typename T>
std::vector<uint8_t> ToBytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

struct ReductionsAxisCase {
  std::string test_name;
  bool omit_inputs = false;
  LiteRtElementType axis_type = kLiteRtElementTypeInt32;
  std::vector<uint8_t> axis_bytes = {};
  LiteRtStatus expected_status = kLiteRtStatusErrorInvalidArgument;
  Dims expected_output_shape = {};
};

using ReductionsAxisContractTest = ::testing::TestWithParam<ReductionsAxisCase>;

TEST_P(ReductionsAxisContractTest, ValidatesAxisContract) {
  const auto& param = GetParam();
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtOpT op;
  LiteRtTensorT axis_tensor;
  if (!param.omit_inputs) {
    axis_tensor.SetType(MakeRankedTensorType(param.axis_type, {1}));
    SetWeightsFromOwnedBuffer(
        axis_tensor.Weights(),
        OwningBufferRef<uint8_t>(param.axis_bytes.data(),
                                 param.axis_bytes.size()));
    op.Inputs() = {nullptr, &axis_tensor};
  }

  ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            param.expected_status);
  if (param.expected_status == kLiteRtStatusOk) {
    EXPECT_EQ(output_shapes[0], param.expected_output_shape);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ReductionsAxisContractTests, ReductionsAxisContractTest,
    ::testing::Values(
        ReductionsAxisCase{
            "MissingInputs",
            /*omit_inputs=*/true,
        },
        ReductionsAxisCase{
            "Int32AxisUnderflow",
            /*omit_inputs=*/false,
            kLiteRtElementTypeInt32,
            ToBytes<int32_t>({std::numeric_limits<int32_t>::min()}),
            kLiteRtStatusErrorInvalidArgument,
        },
        ReductionsAxisCase{
            "Int64AxisExceedingInt32Max",
            /*omit_inputs=*/false,
            kLiteRtElementTypeInt64,
            ToBytes<int64_t>(
                {static_cast<int64_t>(std::numeric_limits<int32_t>::max()) +
                 1}),
            kLiteRtStatusErrorInvalidArgument,
        },
        ReductionsAxisCase{
            "ValidInt64NegativeAxis",
            /*omit_inputs=*/false,
            kLiteRtElementTypeInt64,
            ToBytes<int64_t>({-1}),
            kLiteRtStatusOk,
            {1, 10, 10},
        },
        ReductionsAxisCase{
            "ShortAxisBuffer",
            /*omit_inputs=*/false,
            kLiteRtElementTypeInt32,
            {1, 2},
            kLiteRtStatusErrorUnsupported,
        },
        ReductionsAxisCase{
            "MisalignedAxisBufferSize",
            /*omit_inputs=*/false,
            kLiteRtElementTypeInt32,
            {1, 2, 3, 4, 5, 6},
            kLiteRtStatusErrorInvalidArgument,
        }),
    [](const ::testing::TestParamInfo<ReductionsAxisCase>& info) {
      return info.param.test_name;
    });

// Sets `values` as the constant data of `tensor`, typed as a 1-D tensor of
// `element_type`.
template <typename T>
void SetConstAxis(LiteRtTensorT& tensor, LiteRtElementType element_type,
                  const std::vector<T>& values) {
  SetWeightsFromOwnedBuffer(
      tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(values.data()),
                               values.size() * sizeof(T)));
  tensor.SetType(MakeRankedTensorType(element_type,
                                      {static_cast<int32_t>(values.size())}));
}

void SetReducerOptions(LiteRtOpT& op, bool keep_dims) {
  auto options = std::make_unique<tflite::ReducerOptionsT>();
  options->keep_dims = keep_dims;
  TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_ReducerOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));
}

TEST(ReductionsOpTest, ReducersDecodeInt64Axes) {
  // INT64 `{1}` was previously decoded as the two INT32 axes `{1, 0}` and
  // produced `{4}`.
  for (bool keep_dims : {false, true}) {
    LiteRtOpT op;
    std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
    std::vector<Dims> output_shapes(1);

    LiteRtTensorT axis_tensor;
    op.Inputs().push_back(nullptr);
    op.Inputs().push_back(&axis_tensor);
    SetConstAxis<int64_t>(axis_tensor, kLiteRtElementTypeInt64, {1});
    SetReducerOptions(op, keep_dims);

    ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusOk)
        << "keep_dims=" << keep_dims;
    if (keep_dims) {
      EXPECT_THAT(output_shapes[0], ElementsAre(2, 1, 4));
    } else {
      EXPECT_THAT(output_shapes[0], ElementsAre(2, 4));
    }
  }
}

TEST(ReductionsOpTest, Int32NegativeAxesKeepDims) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {-1, 0});
  SetReducerOptions(op, /*keep_dims=*/true);

  ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 3, 1));
}

TEST(ReductionsOpTest, Int32AxesTypedAndDeduplicated) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {3}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  // `1` and `-2` name the same axis; TFLite reduces it once.
  SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {1, -2, 2});
  SetReducerOptions(op, /*keep_dims=*/false);

  ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2));
}

TEST(ReductionsOpTest, ArgMaxInt64Axis) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 10, 10, 3}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int64_t>(axis_tensor, kLiteRtElementTypeInt64, {3});

  ASSERT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 10, 10));
}

TEST(ReductionsOpTest, RejectsOutOfRangeAxis) {
  for (int32_t axis : {3, -4}) {
    LiteRtOpT op;
    std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
    std::vector<Dims> output_shapes(1);

    LiteRtTensorT axis_tensor;
    op.Inputs().push_back(nullptr);
    op.Inputs().push_back(&axis_tensor);
    SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {axis});
    SetReducerOptions(op, /*keep_dims=*/false);

    EXPECT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusErrorInvalidArgument)
        << "axis=" << axis;
  }
}

TEST(ReductionsOpTest, ArgMaxNegativeInt64Axis) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int64_t>(axis_tensor, kLiteRtElementTypeInt64, {-2});

  ASSERT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 4));
}

TEST(ReductionsOpTest, ArgMaxRejectsOutOfRangeInt64Axis) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int64_t>(axis_tensor, kLiteRtElementTypeInt64, {3});

  EXPECT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(ReductionsOpTest, ArgMaxRejectsScalarInput) {
  // TFLite's arg_min_max::Prepare requires NumDimensions(input) >= 1.
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {0});

  EXPECT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(ReductionsOpTest, ArgMaxRejectsMultipleAxes) {
  // TFLite's arg_min_max::Prepare requires NumElements(axis) == 1.
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {2}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int64_t>(axis_tensor, kLiteRtElementTypeInt64, {0, 1});

  EXPECT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(ReductionsOpTest, RejectsNonIntegerAxisType) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(nullptr);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<float>(axis_tensor, kLiteRtElementTypeFloat32, {1.0f});
  SetReducerOptions(op, /*keep_dims=*/false);

  EXPECT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(ReductionsOpTest, ScalarInputReducesToScalar) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input_tensor;
  input_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(&input_tensor);
  op.Inputs().push_back(&axis_tensor);
  // TFLite's ResolveAxisForShape ignores the axes of a scalar input.
  SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {0});
  SetReducerOptions(op, /*keep_dims=*/true);

  ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre());
}

TEST(ReductionsOpTest, RejectsUnrankedInputTensor) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input_tensor;
  input_tensor.SetType(TensorType{
      kLiteRtUnrankedTensorType,
      {.unranked_tensor_type = {.element_type = kLiteRtElementTypeFloat32}}});
  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(&input_tensor);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {1});
  SetReducerOptions(op, /*keep_dims=*/false);

  EXPECT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(ReductionsOpTest, UnrankedInputWithSuppliedShapeInfersOutput) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT input_tensor;
  input_tensor.SetType(TensorType{
      kLiteRtUnrankedTensorType,
      {.unranked_tensor_type = {.element_type = kLiteRtElementTypeFloat32}}});
  LiteRtTensorT axis_tensor;
  op.Inputs().push_back(&input_tensor);
  op.Inputs().push_back(&axis_tensor);
  SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {1});
  SetReducerOptions(op, /*keep_dims=*/false);

  ASSERT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 4));

  ASSERT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(2, 4));
}

TEST(ReductionsOpTest,
     ConstantAxisWithDynamicShapeSignatureReturnsUnsupported) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{2, 3, 4}, {-1}};
  std::vector<Dims> output_shapes(1);

  LiteRtTensorT axis_tensor;
  SetConstAxis<int32_t>(axis_tensor, kLiteRtElementTypeInt32, {1});
  axis_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {-1}));
  op.Inputs() = {nullptr, &axis_tensor};
  SetReducerOptions(op, /*keep_dims=*/false);

  EXPECT_EQ(InferReduce(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorUnsupported);

  // Dimensions below -1 are still rejected as invalid arguments.
  std::vector<Dims> bad_input_shapes = {{2, 3, 4}, {-2}};
  axis_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {-2}));
  EXPECT_EQ(InferReduce(op, absl::MakeSpan(bad_input_shapes), output_shapes),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(ReductionsOpTest, ArgMaxAllowsTrailingAxisBufferStorage) {
  // TFLite's loader checks `required_bytes <= bytes` and `arg_min_max::Prepare`
  // checks `NumElements(axis) == 1` from the tensor shape, reading only element
  // 0.
  {
    LiteRtOpT op;
    std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
    std::vector<Dims> output_shapes(1);

    LiteRtTensorT axis_tensor;
    axis_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
    const int32_t axis_data[] = {1, 99};
    SetWeightsFromOwnedBuffer(
        axis_tensor.Weights(),
        OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(axis_data),
                                 sizeof(axis_data)));
    op.Inputs() = {nullptr, &axis_tensor};

    ASSERT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusOk);
    EXPECT_THAT(output_shapes[0], ElementsAre(2, 4));
  }
  {
    LiteRtOpT op;
    std::vector<Dims> input_shapes = {{2, 3, 4}, {1}};
    std::vector<Dims> output_shapes(1);

    LiteRtTensorT axis_tensor;
    axis_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt64, {1}));
    const int64_t axis_data[] = {1, 99};
    SetWeightsFromOwnedBuffer(
        axis_tensor.Weights(),
        OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(axis_data),
                                 sizeof(axis_data)));
    op.Inputs() = {nullptr, &axis_tensor};

    ASSERT_EQ(InferArgMinMax(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusOk);
    EXPECT_THAT(output_shapes[0], ElementsAre(2, 4));
  }
}

struct ReferenceArgMinMaxValidCase {
  std::string test_name;
  std::vector<float> input;
  std::vector<int32_t> dims;
  int32_t axis = 0;
  bool is_arg_max = true;
  std::vector<int32_t> expected;
};

using ReferenceArgMinMaxValidTest =
    ::testing::TestWithParam<ReferenceArgMinMaxValidCase>;

TEST_P(ReferenceArgMinMaxValidTest, FindsFirstExtremumIndexAlongAxis) {
  const ReferenceArgMinMaxValidCase& test_case = GetParam();
  std::vector<int32_t> out(test_case.expected.size(), -1);

  EXPECT_THAT(
      ReferenceArgMinMax(test_case.input.data(), test_case.dims.data(),
                         static_cast<int>(test_case.dims.size()),
                         test_case.axis, test_case.is_arg_max, out.data()),
      IsOk());
  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceArgMinMaxValidTests, ReferenceArgMinMaxValidTest,
    ::testing::Values(
        ReferenceArgMinMaxValidCase{
            .test_name = "ArgMaxNegativeLastAxisBreaksTieToFirstIndex",
            .input = {5.0f, 5.0f, 1.0f, 2.0f, 9.0f, 2.0f},
            .dims = {2, 3},
            .axis = -1,
            .is_arg_max = true,
            .expected = {0, 1}},
        ReferenceArgMinMaxValidCase{
            .test_name = "ArgMinAxis1BreaksTieToFirstIndex",
            .input = {5.0f, 5.0f, 1.0f, 2.0f, 9.0f, 2.0f},
            .dims = {2, 3},
            .axis = 1,
            .is_arg_max = false,
            .expected = {2, 0}},
        ReferenceArgMinMaxValidCase{
            .test_name = "ArgMaxAxis0SelectsRowIndices",
            .input = {5.0f, 5.0f, 1.0f, 2.0f, 9.0f, 2.0f},
            .dims = {2, 3},
            .axis = 0,
            .is_arg_max = true,
            .expected = {0, 1, 1}},
        ReferenceArgMinMaxValidCase{
            .test_name = "ArgMinAxis0SelectsRowIndices",
            .input = {5.0f, 5.0f, 1.0f, 2.0f, 9.0f, 2.0f},
            .dims = {2, 3},
            .axis = 0,
            .is_arg_max = false,
            .expected = {1, 0, 0}},
        ReferenceArgMinMaxValidCase{
            .test_name = "ArgMax3DMiddleAxisStridesOuterAndInner",
            .input = {1.0f, 8.0f, 5.0f, 2.0f, 9.0f, 3.0f, 4.0f, 7.0f},
            .dims = {2, 2, 2},
            .axis = 1,
            .is_arg_max = true,
            .expected = {1, 0, 0, 1}},
        ReferenceArgMinMaxValidCase{
            .test_name = "ArgMin3DMiddleAxisStridesOuterAndInner",
            .input = {1.0f, 8.0f, 5.0f, 2.0f, 9.0f, 3.0f, 4.0f, 7.0f},
            .dims = {2, 2, 2},
            .axis = 1,
            .is_arg_max = false,
            .expected = {0, 1, 1, 0}}),
    [](const ::testing::TestParamInfo<ReferenceArgMinMaxValidCase>& info) {
      return info.param.test_name;
    });

TEST(ReductionsOpTest, ReferenceArgMinMaxSkipsNaNsAndSupportsCustomFloat) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  static constexpr std::array<int32_t, 2> kDims = {3, 3};
  // Row 0: {NaN, 5, 1} -> max=1, min=2.
  // Row 1: {1, NaN, 5} -> max=2, min=0.
  // Row 2: {NaN, NaN, NaN} -> max=0, min=0.
  const std::array<float, 9> input = {qnan, 5.0f, 1.0f, 1.0f, qnan,
                                      5.0f, qnan, qnan, qnan};
  std::array<int32_t, 3> out = {-1, -1, -1};

  EXPECT_THAT(ReferenceArgMinMax(input.data(), kDims.data(), /*input_rank=*/2,
                                 /*axis=*/1, /*is_arg_max=*/true, out.data()),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1, 2, 0));

  out.fill(-1);
  EXPECT_THAT(ReferenceArgMinMax(input.data(), kDims.data(), /*input_rank=*/2,
                                 /*axis=*/1, /*is_arg_max=*/false, out.data()),
              IsOk());
  EXPECT_THAT(out, ElementsAre(2, 0, 0));

  // Custom 16-bit float with explicit `operator float()`.
  const std::array<FakeHalf, 3> half_in = {FakeHalf(qnan), FakeHalf(-2.0f),
                                           FakeHalf(4.0f)};
  static constexpr std::array<int32_t, 1> kHalfDims = {3};
  int32_t half_out = -1;
  EXPECT_THAT(ReferenceArgMinMax(half_in.data(), kHalfDims.data(),
                                 /*input_rank=*/1, /*axis=*/0,
                                 /*is_arg_max=*/true, &half_out),
              IsOk());
  EXPECT_EQ(half_out, 2);

  half_out = -1;
  EXPECT_THAT(ReferenceArgMinMax(half_in.data(), kHalfDims.data(),
                                 /*input_rank=*/1, /*axis=*/0,
                                 /*is_arg_max=*/false, &half_out),
              IsOk());
  EXPECT_EQ(half_out, 1);
}

TEST(ReductionsOpTest, ReferenceArgMinMaxSupportsSignedIntegerInput) {
  static constexpr std::array<int8_t, 6> kInput = {-10, 5, 5, 20, -30, 0};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 2> out = {-1, -1};

  EXPECT_THAT(ReferenceArgMinMax(kInput.data(), kDims.data(), /*input_rank=*/2,
                                 /*axis=*/1, /*is_arg_max=*/true, out.data()),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1, 0));

  out.fill(-1);
  EXPECT_THAT(ReferenceArgMinMax(kInput.data(), kDims.data(), /*input_rank=*/2,
                                 /*axis=*/1, /*is_arg_max=*/false, out.data()),
              IsOk());
  EXPECT_THAT(out, ElementsAre(0, 1));
}

TEST(ReductionsOpTest, ReferenceArgMinMaxEmptyOuterOrInnerDimSucceeds) {
  static constexpr std::array<int32_t, 2> kEmptyOuterDims = {0, 3};
  static constexpr std::array<int32_t, 2> kEmptyInnerDims = {3, 0};

  EXPECT_THAT(
      ReferenceArgMinMax<float>(/*input_data=*/nullptr, kEmptyOuterDims.data(),
                                /*input_rank=*/2, /*axis=*/1,
                                /*is_arg_max=*/true, /*output_data=*/nullptr),
      IsOk());
  EXPECT_THAT(
      ReferenceArgMinMax<float>(/*input_data=*/nullptr, kEmptyInnerDims.data(),
                                /*input_rank=*/2, /*axis=*/0,
                                /*is_arg_max=*/true, /*output_data=*/nullptr),
      IsOk());
}

struct ReferenceArgMinMaxInvalidShapeCase {
  std::string test_name;
  std::vector<int32_t> dims = {2, 3};
  int input_rank = 2;
  int32_t axis = 0;
};

using ReferenceArgMinMaxInvalidShapeTest =
    ::testing::TestWithParam<ReferenceArgMinMaxInvalidShapeCase>;

TEST_P(ReferenceArgMinMaxInvalidShapeTest, RejectsInvalidShapeOrAxis) {
  const ReferenceArgMinMaxInvalidShapeCase& test_case = GetParam();
  static constexpr std::array<float, 6> kInput = {1.0f, 1.0f, 1.0f,
                                                  1.0f, 1.0f, 1.0f};
  std::array<int32_t, 3> out = {-99, -99, -99};

  EXPECT_THAT(ReferenceArgMinMax<float>(kInput.data(), test_case.dims.data(),
                                        test_case.input_rank, test_case.axis,
                                        /*is_arg_max=*/true, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-99));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceArgMinMaxInvalidShapeTests, ReferenceArgMinMaxInvalidShapeTest,
    ::testing::Values(
        ReferenceArgMinMaxInvalidShapeCase{.test_name = "ZeroRank",
                                           .input_rank = 0},
        ReferenceArgMinMaxInvalidShapeCase{.test_name = "NegativeRank",
                                           .input_rank = -1},
        ReferenceArgMinMaxInvalidShapeCase{
            .test_name = "AxisAtRank", .input_rank = 2, .axis = 2},
        ReferenceArgMinMaxInvalidShapeCase{
            .test_name = "AxisBelowNegRank", .input_rank = 2, .axis = -3},
        ReferenceArgMinMaxInvalidShapeCase{
            .test_name = "AxisInt32Min",
            .input_rank = 2,
            .axis = std::numeric_limits<int32_t>::min()},
        ReferenceArgMinMaxInvalidShapeCase{.test_name = "NegativeInputDim",
                                           .dims = {-1, 3}},
        ReferenceArgMinMaxInvalidShapeCase{.test_name = "ElementCountOverflow",
                                           .dims = {65536, 65536, 65536, 65536},
                                           .input_rank = 4},
        ReferenceArgMinMaxInvalidShapeCase{
            .test_name = "ZeroAxisSize", .dims = {2, 0}, .axis = 1}),
    [](const ::testing::TestParamInfo<ReferenceArgMinMaxInvalidShapeCase>&
           info) { return info.param.test_name; });

TEST(ReductionsOpTest, ReferenceArgMinMaxRejectsOutputByteCountOverflow) {
  // 2^62 uint8 input bytes fit in `size_t`, while 2^62 int32 output elements
  // require 2^64 bytes and overflow `CheckedByteCount`.
  static constexpr std::array<int32_t, 4> kHugeDims = {1 << 30, 1 << 30, 4, 1};
  static constexpr std::array<uint8_t, 1> kInput = {1};
  std::array<int32_t, 1> out = {-99};

  EXPECT_THAT(ReferenceArgMinMax<uint8_t>(kInput.data(), kHugeDims.data(),
                                          /*input_rank=*/4, /*axis=*/3,
                                          /*is_arg_max=*/true, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-99));
}

TEST(ReductionsOpTest, ReferenceArgMinMaxRejectsNullInputData) {
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 3> out = {-99, -99, -99};

  EXPECT_THAT(ReferenceArgMinMax<float>(/*input_data=*/nullptr, kDims.data(),
                                        /*input_rank=*/2, /*axis=*/1,
                                        /*is_arg_max=*/true, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-99));
}

TEST(ReductionsOpTest, ReferenceArgMinMaxRejectsNullOutputData) {
  static constexpr std::array<float, 6> kInput = {1.0f, 1.0f, 1.0f,
                                                  1.0f, 1.0f, 1.0f};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};

  EXPECT_THAT(ReferenceArgMinMax<float>(kInput.data(), kDims.data(),
                                        /*input_rank=*/2, /*axis=*/1,
                                        /*is_arg_max=*/true,
                                        /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}
}  // namespace
}  // namespace litert::internal
