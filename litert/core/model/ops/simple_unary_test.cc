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

#include "litert/core/model/ops/simple_unary.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/reference_numeric_utils.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/test/matchers.h"

namespace litert::internal {
namespace {

struct FakeHalfA {
  uint16_t bits = 0;

  constexpr FakeHalfA() = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeHalfA(float value) : bits(Encode(value)) {}
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeHalfA(int value) : bits(Encode(static_cast<float>(value))) {}
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator float() const { return Decode(bits); }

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

struct FakeHalfB {
  uint16_t bits = 0;

  constexpr FakeHalfB() = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeHalfB(float value) : bits(FakeHalfA::Encode(value)) {}
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator float() const { return FakeHalfA::Decode(bits); }
};

}  // namespace

template <>
struct IsFloatingPoint<FakeHalfA> : std::true_type {};

template <>
struct IsFloatingPoint<FakeHalfB> : std::true_type {};

namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

TEST(SimpleUnaryOpTest, AbsStaticShape) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferAbs(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleUnaryOpTest, AbsDynamicShape) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{-1, 128}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferAbs(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(-1, 128));
}

// Consolidating Cast tests
TEST(SimpleUnaryOpTest, CastStaticShape) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferCast(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleUnaryOpTest, CastDynamicShape) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{-1, 128}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferCast(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(-1, 128));
}

TEST(SimpleUnaryOpTest, L2Normalization) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 128}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(
      InferL2Normalization(op, absl::MakeSpan(input_shapes), output_shapes),
      kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 128));
}

TEST(SimpleUnaryOpTest, ReverseV2) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {1}};  // Input, Axis
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferReverseV2(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleUnaryOpTest, ReferenceTanh) {
  std::vector<float> input = {0.0f, 1.0f, -1.0f};
  std::vector<float> output(3);

  ReferenceTanh(input.data(), input.size(), output.data());

  EXPECT_NEAR(output[0], 0.0f, 1e-5);
  EXPECT_NEAR(output[1], std::tanh(1.0f), 1e-5);
  EXPECT_NEAR(output[2], std::tanh(-1.0f), 1e-5);
}

TEST(SimpleUnaryOpTest, ReferenceRsqrt) {
  std::vector<float> input = {1.0f, 4.0f, 16.0f};
  std::vector<float> output(3);

  ReferenceRsqrt(input.data(), input.size(), output.data());

  EXPECT_NEAR(output[0], 1.0f, 1e-5);
  EXPECT_NEAR(output[1], 0.5f, 1e-5);
  EXPECT_NEAR(output[2], 0.25f, 1e-5);
}

TEST(SimpleUnaryOpTest, ReferenceSin) {
  std::vector<float> input = {0.0f, 1.0f, 2.0f};
  std::vector<float> output(3);

  ReferenceSin(input.data(), input.size(), output.data());

  EXPECT_NEAR(output[0], 0.0f, 1e-5);
  EXPECT_NEAR(output[1], std::sin(1.0f), 1e-5);
  EXPECT_NEAR(output[2], std::sin(2.0f), 1e-5);
}

TEST(SimpleUnaryOpTest, ReferenceCos) {
  std::vector<float> input = {0.0f, 1.0f, 2.0f};
  std::vector<float> output(3);

  ReferenceCos(input.data(), input.size(), output.data());

  EXPECT_NEAR(output[0], 1.0f, 1e-5);
  EXPECT_NEAR(output[1], std::cos(1.0f), 1e-5);
  EXPECT_NEAR(output[2], std::cos(2.0f), 1e-5);
}

TEST(SimpleUnaryOpTest, ReferenceCast) {
  std::vector<int32_t> in_i32 = {1, 2, -3};
  std::vector<float> out_f32(3);
  ReferenceCast(in_i32.data(), in_i32.size(), out_f32.data());
  EXPECT_THAT(out_f32, ElementsAre(1.0f, 2.0f, -3.0f));

  std::vector<float> in_f32 = {1.5f, 2.7f, -3.2f};
  std::vector<int32_t> out_i32(3);
  ReferenceCast(in_f32.data(), in_f32.size(), out_i32.data());
  EXPECT_THAT(out_i32, ElementsAre(1, 2, -3));
}

TEST(SimpleUnaryOpTest, ReferenceDequantize) {
  std::vector<int32_t> in = {-10, 0, 10, 20};
  std::vector<float> out(4);
  ReferenceDequantize(in.data(), in.size(), out.data(), /*scale=*/0.5f,
                      /*zero_point=*/10);
  EXPECT_THAT(out, ElementsAre(-10.0f, -5.0f, 0.0f, 5.0f));
}

TEST(SimpleUnaryOpTest, ReferenceDequantizePerChannel) {
  static constexpr std::array<int32_t, 4> kInput = {-2, 2, -1, 3};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<float, 2> kScales = {0.5f, 2.0f};
  static constexpr std::array<int64_t, 2> kZeroPoints = {0, 1};
  std::array<float, 4> out = {};
  EXPECT_THAT(
      ReferenceDequantizePerChannel(kInput.data(), kDims.data(), /*rank=*/2,
                                    /*quantized_dimension=*/0, kScales.data(),
                                    kZeroPoints.data(), out.data()),
      IsOk());
  EXPECT_THAT(out, ElementsAre(-1.0f, 1.0f, -4.0f, 4.0f));
}

TEST(SimpleUnaryOpTest, AbsEmptyInputsFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {};
  std::vector<Dims> output_shapes(1);

  EXPECT_EQ(InferAbs(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SimpleUnaryOpTest, ReferenceDequantizePreservesLargeInt32Difference) {
  static constexpr std::array<int32_t, 2> kInput = {16777217, 16777215};
  std::array<float, 2> out = {};
  ReferenceDequantize(kInput.data(), kInput.size(), out.data(), /*scale=*/1.0f,
                      /*zero_point=*/16777216);
  EXPECT_THAT(out, ElementsAre(1.0f, -1.0f));
}

TEST(SimpleUnaryOpTest, ReferenceDequantizePerChannel3DMiddleAxis) {
  // Shape [2, 2, 2], quantized along axis 1 (outer_size = 2, inner_size = 2).
  static constexpr std::array<int32_t, 8> kInput = {2, 4, 6, 8, -2, -4, -6, -8};
  static constexpr std::array<int32_t, 3> kDims = {2, 2, 2};
  static constexpr std::array<float, 2> kScales = {0.5f, 2.0f};
  static constexpr std::array<int64_t, 2> kZeroPoints = {0, 1};
  std::array<float, 8> out = {};

  EXPECT_THAT(
      ReferenceDequantizePerChannel(kInput.data(), kDims.data(), /*rank=*/3,
                                    /*quantized_dimension=*/1, kScales.data(),
                                    kZeroPoints.data(), out.data()),
      IsOk());
  EXPECT_THAT(
      out, ElementsAre(1.0f, 2.0f, 10.0f, 14.0f, -1.0f, -2.0f, -14.0f, -18.0f));
}

TEST(SimpleUnaryOpTest,
     ReferenceDequantizePerChannelScalesNegativeAxisWithNullZeroPoints) {
  static constexpr std::array<int32_t, 4> kInput = {2, 4, -2, -4};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<float, 2> kScales = {0.5f, 2.0f};
  std::array<float, 4> out = {};

  EXPECT_THAT(
      ReferenceDequantizePerChannel(kInput.data(), kDims.data(), /*rank=*/2,
                                    /*quantized_dimension=*/-1, kScales.data(),
                                    /*zero_points=*/nullptr, out.data()),
      IsOk());

  EXPECT_THAT(out, ElementsAre(1.0f, 8.0f, -1.0f, -8.0f));
}

TEST(SimpleUnaryOpTest,
     ReferenceDequantizePerChannelPreservesLargeInt32Difference) {
  // Subtracting in float32 loses precision for |val| > 2^24
  // (16777217 -> 16777216).
  static constexpr std::array<int32_t, 2> kInput = {16777217, -16777217};
  static constexpr std::array<int32_t, 1> kDims = {2};
  static constexpr std::array<float, 2> kScales = {1.0f, 0.5f};
  static constexpr std::array<int64_t, 2> kZeroPoints = {16777216, -16777215};
  std::array<float, 2> out = {};

  EXPECT_THAT(
      ReferenceDequantizePerChannel(kInput.data(), kDims.data(), /*rank=*/1,
                                    /*quantized_dimension=*/0, kScales.data(),
                                    kZeroPoints.data(), out.data()),
      IsOk());

  EXPECT_THAT(out, ElementsAre(1.0f, -1.0f));
}

struct DequantizePerChannelInvalidShapeCase {
  std::string test_name;
  std::vector<int32_t> dims = {2, 2};
  int rank = 2;
  int32_t quantized_dimension = 0;
};

using ReferenceDequantizePerChannelInvalidShapeTest =
    ::testing::TestWithParam<DequantizePerChannelInvalidShapeCase>;

TEST_P(ReferenceDequantizePerChannelInvalidShapeTest,
       LeavesOutputUntouchedOnInvalidArgs) {
  const DequantizePerChannelInvalidShapeCase& test_case = GetParam();
  static constexpr std::array<int32_t, 4> kInput = {2, 4, -2, -4};
  static constexpr std::array<float, 2> kScales = {0.5f, 2.0f};
  std::array<float, 4> out = {-5.0f, -5.0f, -5.0f, -5.0f};

  EXPECT_THAT(ReferenceDequantizePerChannel<int32_t>(
                  kInput.data(), test_case.dims.data(), test_case.rank,
                  test_case.quantized_dimension, kScales.data(),
                  /*zero_points=*/nullptr, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-5.0f));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceDequantizePerChannelInvalidShapeTests,
    ReferenceDequantizePerChannelInvalidShapeTest,
    ::testing::Values(
        DequantizePerChannelInvalidShapeCase{.test_name = "ZeroRank",
                                             .rank = 0},
        DequantizePerChannelInvalidShapeCase{.test_name = "NegativeRank",
                                             .rank = -1},
        DequantizePerChannelInvalidShapeCase{
            .test_name = "OutOfRangeQuantizedDimension",
            .quantized_dimension = 5},
        DequantizePerChannelInvalidShapeCase{
            .test_name = "NegativeOutOfRangeQuantizedDimension",
            .quantized_dimension = -3},
        DequantizePerChannelInvalidShapeCase{.test_name = "NegativeDimension",
                                             .dims = {-1, 2}}),
    [](const ::testing::TestParamInfo<DequantizePerChannelInvalidShapeCase>&
           info) { return info.param.test_name; });

TEST(SimpleUnaryOpTest,
     ReferenceDequantizePerChannelRejectsOutputByteCountOverflow) {
  // 2^30 * 2^30 * 4 = 2^62 int8 elements fit in `size_t` bytes, but `float`
  // output bytes (`2^62 * 4 = 2^64`) overflow `size_t`.
  static constexpr std::array<int32_t, 3> kHugeDims = {1 << 30, 1 << 30, 4};
  static constexpr std::array<int8_t, 1> kInput = {1};
  static constexpr std::array<float, 4> kScales = {1.0f, 1.0f, 1.0f, 1.0f};
  std::array<float, 1> out = {-5.0f};

  EXPECT_THAT(ReferenceDequantizePerChannel<int8_t>(
                  kInput.data(), kHugeDims.data(), /*rank=*/3,
                  /*quantized_dimension=*/2, kScales.data(),
                  /*zero_points=*/nullptr, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, ElementsAre(-5.0f));
}

TEST(SimpleUnaryOpTest, ReferenceDequantizePerChannelEmptyTensorIsNoOp) {
  static constexpr std::array<int32_t, 2> kDims = {0, 2};

  EXPECT_THAT(ReferenceDequantizePerChannel<int32_t>(
                  /*input_data=*/nullptr, kDims.data(), /*rank=*/2,
                  /*quantized_dimension=*/1, /*scales=*/nullptr,
                  /*zero_points=*/nullptr, /*output_data=*/nullptr),
              IsOk());

  // 0-channel empty tensor with null scales (e.g. empty std::vector::data()).
  static constexpr std::array<int32_t, 2> kZeroChannelDims = {2, 0};
  EXPECT_THAT(ReferenceDequantizePerChannel<int32_t>(
                  /*input_data=*/nullptr, kZeroChannelDims.data(), /*rank=*/2,
                  /*quantized_dimension=*/1, /*scales=*/nullptr,
                  /*zero_points=*/nullptr, /*output_data=*/nullptr),
              IsOk());
}

TEST(SimpleUnaryOpTest,
     ReferenceDequantizePerChannelNullInputDataLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<float, 2> kScales = {0.5f, 2.0f};
  std::array<float, 4> out = {-5.0f, -5.0f, -5.0f, -5.0f};

  EXPECT_THAT(ReferenceDequantizePerChannel<int32_t>(
                  /*input_data=*/nullptr, kDims.data(), /*rank=*/2,
                  /*quantized_dimension=*/0, kScales.data(),
                  /*zero_points=*/nullptr, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-5.0f));
}

TEST(SimpleUnaryOpTest,
     ReferenceDequantizePerChannelNullScalesLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 4> kInput = {2, 4, -2, -4};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  std::array<float, 4> out = {-5.0f, -5.0f, -5.0f, -5.0f};

  EXPECT_THAT(ReferenceDequantizePerChannel<int32_t>(
                  kInput.data(), kDims.data(), /*rank=*/2,
                  /*quantized_dimension=*/0, /*scales=*/nullptr,
                  /*zero_points=*/nullptr, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-5.0f));
}

TEST(SimpleUnaryOpTest,
     ReferenceDequantizePerChannelNullOutputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 4> kInput = {2, 4, -2, -4};
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<float, 2> kScales = {0.5f, 2.0f};

  EXPECT_THAT(ReferenceDequantizePerChannel<int32_t>(
                  kInput.data(), kDims.data(), /*rank=*/2,
                  /*quantized_dimension=*/0, kScales.data(),
                  /*zero_points=*/nullptr, /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SimpleUnaryOpTest, ReferenceCastSupportsCustomFloatConversions) {
  // Custom float -> custom float (would fail without intermediate float cast).
  const std::array<FakeHalfA, 3> in_a = {FakeHalfA(-0.0f), FakeHalfA(1.5f),
                                         FakeHalfA(-3.0f)};
  std::array<FakeHalfB, 3> out_b = {FakeHalfB(99.0f), FakeHalfB(99.0f),
                                    FakeHalfB(99.0f)};
  ReferenceCast<FakeHalfB>(in_a.data(), in_a.size(), out_b.data());
  EXPECT_FLOAT_EQ(static_cast<float>(out_b[0]), 0.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out_b[1]), 1.5f);
  EXPECT_FLOAT_EQ(static_cast<float>(out_b[2]), -3.0f);

  // Double -> custom float with float+int constructors (unambiguous via float).
  static constexpr std::array<double, 2> kDoubles = {2.5, -4.0};
  std::array<FakeHalfA, 2> out_a = {FakeHalfA(99.0f), FakeHalfA(99.0f)};
  ReferenceCast<FakeHalfA>(kDoubles.data(), kDoubles.size(), out_a.data());
  EXPECT_FLOAT_EQ(static_cast<float>(out_a[0]), 2.5f);
  EXPECT_FLOAT_EQ(static_cast<float>(out_a[1]), -4.0f);

  // Custom float (-0.0f) -> bool evaluates to false under IEEE-754 semantics.
  std::array<bool, 3> out_bool = {true, false, false};
  ReferenceCast<bool>(in_a.data(), in_a.size(), out_bool.data());
  EXPECT_THAT(out_bool, ElementsAre(false, true, true));
}

}  // namespace
}  // namespace litert::internal
