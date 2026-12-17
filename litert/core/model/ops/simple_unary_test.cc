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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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
#include "litert/core/util/tensor_layout_util.h"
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
using ::testing::ElementsAreArray;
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
     ReferenceLeakyReluQuantizedScalesNegativesAndRequantizes) {
  // input: scale=0.5, zp=0 -> vals = {-4.0, -1.0, 0.0, 2.0}
  // alpha = 0.25 -> {-1.0, -0.25, 0.0, 2.0}
  // output: scale=0.5, zp=1 -> round_ties_to_even(y/0.5 + 1) = {-1, 0, 1, 5}
  static constexpr std::array<int8_t, 4> kIn = {-8, -2, 0, 4};
  std::array<int8_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferenceLeakyReluQuantized(
                  kIn.data(), out.data(), kIn.size(), /*alpha=*/0.25f,
                  AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 1}),
              IsOk());

  EXPECT_THAT(out, ElementsAre(-1, 0, 1, 5));
}

TEST(SimpleUnaryOpTest, ReferenceLeakyReluFloatScalesNegativesByAlpha) {
  static constexpr std::array<float, 4> kIn = {-4.0f, -1.0f, 0.0f, 2.5f};
  std::array<float, 4> out = {-99.0f, -99.0f, -99.0f, -99.0f};

  EXPECT_THAT(
      ReferenceLeakyRelu(kIn.data(), out.data(), kIn.size(), /*alpha=*/0.25f),
      IsOk());

  EXPECT_THAT(out, ElementsAre(-1.0f, -0.25f, 0.0f, 2.5f));
}

TEST(SimpleUnaryOpTest, ReferenceLogicalNotInvertsEachBooleanElement) {
  static constexpr std::array<bool, 4> kIn = {true, false, true, false};
  std::array<bool, 4> out = {true, false, true, false};

  EXPECT_THAT(ReferenceLogicalNot(kIn.data(), out.data(), kIn.size()), IsOk());

  EXPECT_THAT(out, ElementsAre(false, true, false, true));
}

TEST(SimpleUnaryOpTest, ReferenceQuantizeFloatToInt8Saturates) {
  static constexpr std::array<float, 5> kIn = {-100.0f, -0.75f, 0.0f, 0.75f,
                                               100.0f};
  std::array<int8_t, 5> out = {-99, -99, -99, -99, -99};

  EXPECT_THAT(ReferenceQuantize(kIn.data(), kIn.size(), /*input_scale=*/1.0f,
                                /*input_zero_point=*/0, /*output_scale=*/0.5f,
                                /*output_zero_point=*/10, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(-128, 8, 10, 12, 127));
}

TEST(SimpleUnaryOpTest,
     ReferenceQuantizeInt8ToUint8AppliesDistinctScaleAndZeroPoint) {
  // real = (in - 2) * 0.5 -> {-1.0, 0.0, 1.0}; q_out = real / 0.25 + 10.
  static constexpr std::array<int8_t, 3> kIn = {0, 2, 4};
  std::array<uint8_t, 3> out = {99, 99, 99};

  EXPECT_THAT(ReferenceQuantize(kIn.data(), kIn.size(), /*input_scale=*/0.5f,
                                /*input_zero_point=*/2, /*output_scale=*/0.25f,
                                /*output_zero_point=*/10, out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAre(6, 10, 14));
}

TEST(SimpleUnaryOpTest, ReferenceQuantizeInt8ToFloatDequantizes) {
  static constexpr std::array<int8_t, 3> kIn = {-2, 0, 4};
  std::array<float, 3> out = {-99.0f, -99.0f, -99.0f};

  EXPECT_THAT((ReferenceQuantize<int8_t, float>(
                  kIn.data(), kIn.size(), /*input_scale=*/0.5f,
                  /*input_zero_point=*/2, /*output_scale=*/1.0f,
                  /*output_zero_point=*/0, out.data())),
              IsOk());

  EXPECT_THAT(out, ElementsAre(-2.0f, -1.0f, 1.0f));
}

TEST(SimpleUnaryOpTest, ReferenceQuantizeInt32PreservesFull32BitPrecision) {
  // Values > 2^24 lose precision if dequantized through float32.
  static constexpr std::array<int32_t, 4> kIn = {16777216, 16777217, -16777217,
                                                 1000000001};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT((ReferenceQuantize<int32_t, int32_t>(
                  kIn.data(), kIn.size(), /*input_scale=*/1.0f,
                  /*input_zero_point=*/0, /*output_scale=*/1.0f,
                  /*output_zero_point=*/0, out.data())),
              IsOk());

  EXPECT_THAT(out, ElementsAre(16777216, 16777217, -16777217, 1000000001));
}

TEST(SimpleUnaryOpTest, ReferenceUnaryKernelsSupportInPlaceAliasing) {
  std::array<float, 3> f_buf = {-4.0f, 0.0f, 2.0f};
  EXPECT_THAT(
      ReferenceLeakyRelu(f_buf.data(), f_buf.data(), f_buf.size(), 0.25f),
      IsOk());
  EXPECT_THAT(f_buf, ElementsAre(-1.0f, 0.0f, 2.0f));

  std::array<int8_t, 3> q_buf = {-8, 0, 4};
  EXPECT_THAT(ReferenceLeakyReluQuantized(
                  q_buf.data(), q_buf.data(), q_buf.size(), /*alpha=*/0.25f,
                  AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 1}),
              IsOk());
  EXPECT_THAT(q_buf, ElementsAre(-1, 1, 5));

  std::array<bool, 2> b_buf = {true, false};
  EXPECT_THAT(ReferenceLogicalNot(b_buf.data(), b_buf.data(), b_buf.size()),
              IsOk());
  EXPECT_THAT(b_buf, ElementsAre(false, true));

  std::array<int8_t, 3> req_buf = {0, 2, 4};
  EXPECT_THAT(ReferenceQuantize(req_buf.data(), req_buf.size(),
                                /*input_scale=*/0.5f, /*input_zero_point=*/2,
                                /*output_scale=*/0.25f,
                                /*output_zero_point=*/10, req_buf.data()),
              IsOk());
  EXPECT_THAT(req_buf, ElementsAre(6, 10, 14));
}

TEST(SimpleUnaryOpTest,
     ReferenceQuantizeAndLeakyReluQuantizedSupportCustomFloats) {
  const std::array<FakeHalfA, 3> in_half = {FakeHalfA(-4.0f), FakeHalfA(0.0f),
                                            FakeHalfA(2.0f)};
  std::array<int8_t, 3> out_i8 = {-99, -99, -99};
  EXPECT_THAT((ReferenceQuantize<FakeHalfA, int8_t>(
                  in_half.data(), in_half.size(), /*input_scale=*/1.0f,
                  /*input_zero_point=*/0, /*output_scale=*/0.5f,
                  /*output_zero_point=*/10, out_i8.data())),
              IsOk());
  EXPECT_THAT(out_i8, ElementsAre(2, 10, 14));

  std::array<FakeHalfB, 3> out_half_b = {FakeHalfB(99.0f), FakeHalfB(99.0f),
                                         FakeHalfB(99.0f)};
  EXPECT_THAT((ReferenceQuantize<FakeHalfA, FakeHalfB>(
                  in_half.data(), in_half.size(), /*input_scale=*/1.0f,
                  /*input_zero_point=*/0, /*output_scale=*/1.0f,
                  /*output_zero_point=*/0, out_half_b.data())),
              IsOk());
  EXPECT_FLOAT_EQ(static_cast<float>(out_half_b[0]), -4.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out_half_b[1]), 0.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out_half_b[2]), 2.0f);

  std::array<FakeHalfA, 3> out_half_a = {FakeHalfA(99.0f), FakeHalfA(99.0f),
                                         FakeHalfA(99.0f)};
  EXPECT_THAT(
      ReferenceLeakyReluQuantized<FakeHalfA>(
          in_half.data(), out_half_a.data(), in_half.size(),
          /*alpha=*/0.25f, AffineQuantSpec{1.0f, 0}, AffineQuantSpec{1.0f, 0}),
      IsOk());
  EXPECT_FLOAT_EQ(static_cast<float>(out_half_a[0]), -1.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out_half_a[1]), 0.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out_half_a[2]), 2.0f);
}

TEST(SimpleUnaryOpTest,
     ReferenceUnaryKernelsValidateNullPointersAndAllowZeroElements) {
  static constexpr float kFIn = 1.0f;
  static constexpr int8_t kQIn = 1;
  static constexpr bool kBIn = false;
  float f_out = -7.0f;
  int8_t q_out = -7;
  bool b_out = true;

  EXPECT_THAT(
      ReferenceLeakyRelu(/*input_data=*/nullptr, /*output_data=*/nullptr,
                         /*num_elements=*/0, /*alpha=*/0.25f),
      IsOk());
  EXPECT_THAT(ReferenceLeakyRelu(/*input_data=*/nullptr, &f_out,
                                 /*num_elements=*/1, /*alpha=*/0.25f),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceLeakyRelu(&kFIn, /*output_data=*/nullptr,
                                 /*num_elements=*/1, /*alpha=*/0.25f),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceLeakyReluQuantized<int8_t>(
          /*input_data=*/nullptr, &q_out, /*num_elements=*/1,
          /*alpha=*/0.25f, AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 0}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceLeakyReluQuantized<int8_t>(
          &kQIn, /*output_data=*/nullptr, /*num_elements=*/1,
          /*alpha=*/0.25f, AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 0}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceLogicalNot(/*input_data=*/nullptr, &b_out,
                                  /*num_elements=*/1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceLogicalNot(&kBIn, /*output_data=*/nullptr,
                                  /*num_elements=*/1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT((ReferenceQuantize<float, int8_t>(
                  /*input_data=*/nullptr, /*num_elements=*/1,
                  /*input_scale=*/1.0f, /*input_zero_point=*/0,
                  /*output_scale=*/0.5f, /*output_zero_point=*/0, &q_out)),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT((ReferenceQuantize<float, int8_t>(
                  &kFIn, /*num_elements=*/1, /*input_scale=*/1.0f,
                  /*input_zero_point=*/0, /*output_scale=*/0.5f,
                  /*output_zero_point=*/0, /*output_data=*/nullptr)),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceLeakyRelu(&f_out, &f_out,
                                 std::numeric_limits<size_t>::max(), 0.25f),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_EQ(f_out, -7.0f);
  EXPECT_EQ(q_out, -7);
  EXPECT_TRUE(b_out);
}

TEST(SimpleUnaryOpTest,
     ReferenceQuantizeAndLeakyReluQuantizedRejectBadQuantAndNanAtomically) {
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const std::array<float, 2> f_with_nan = {1.0f, nan_val};
  static constexpr std::array<int8_t, 2> kQIn = {4, -4};
  std::array<int8_t, 2> q_out = {-7, -7};

  // Invalid input/output quant specs rejected upfront.
  EXPECT_THAT(ReferenceLeakyReluQuantized<int8_t>(
                  kQIn.data(), q_out.data(), kQIn.size(), /*alpha=*/0.25f,
                  AffineQuantSpec{-0.5f, 0}, AffineQuantSpec{0.5f, 0}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceLeakyReluQuantized<int8_t>(
                  kQIn.data(), q_out.data(), kQIn.size(), /*alpha=*/0.25f,
                  AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 200}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT((ReferenceQuantize<int8_t, int8_t>(
                  kQIn.data(), kQIn.size(), /*input_scale=*/0.0f,
                  /*input_zero_point=*/0, /*output_scale=*/0.5f,
                  /*output_zero_point=*/0, q_out.data())),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT((ReferenceQuantize<float, int8_t>(
                  f_with_nan.data(), /*num_elements=*/1, /*input_scale=*/1.0f,
                  /*input_zero_point=*/0, /*output_scale=*/0.0f,
                  /*output_zero_point=*/0, q_out.data())),
              IsError(kLiteRtStatusErrorInvalidArgument));
  // Mid-array NaN must not partially mutate element 0.
  EXPECT_THAT((ReferenceQuantize<float, int8_t>(
                  f_with_nan.data(), f_with_nan.size(), /*input_scale=*/1.0f,
                  /*input_zero_point=*/0, /*output_scale=*/0.5f,
                  /*output_zero_point=*/0, q_out.data())),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceLeakyReluQuantized<int8_t>(
                  kQIn.data(), q_out.data(), kQIn.size(), /*alpha=*/nan_val,
                  AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 0}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(q_out, Each(-7));
}

struct ReferenceReverseV2AxisCase {
  std::string test_name;
  std::vector<int32_t> axes;
  std::vector<int32_t> expected;
};

using ReferenceReverseV2AxisTest =
    ::testing::TestWithParam<ReferenceReverseV2AxisCase>;

TEST_P(ReferenceReverseV2AxisTest, ReversesSpecifiedAxes) {
  const ReferenceReverseV2AxisCase& test_case = GetParam();
  static constexpr std::array<int32_t, 6> kIn = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 6> out = {-33, -33, -33, -33, -33, -33};

  EXPECT_THAT(ReferenceReverseV2(
                  kIn.data(), kDims.data(), /*rank=*/2, test_case.axes.data(),
                  static_cast<int>(test_case.axes.size()), out.data()),
              IsOk());

  EXPECT_THAT(out, ElementsAreArray(test_case.expected));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceReverseV2AxisTests, ReferenceReverseV2AxisTest,
    ::testing::Values(
        ReferenceReverseV2AxisCase{"AxisZero", {0}, {4, 5, 6, 1, 2, 3}},
        ReferenceReverseV2AxisCase{
            "NegativeLastAxis", {-1}, {3, 2, 1, 6, 5, 4}},
        ReferenceReverseV2AxisCase{"BothAxes", {0, 1}, {6, 5, 4, 3, 2, 1}},
        ReferenceReverseV2AxisCase{
            "EmptyAxesCopiesUnchanged", {}, {1, 2, 3, 4, 5, 6}}),
    [](const ::testing::TestParamInfo<ReferenceReverseV2AxisCase>& info) {
      return info.param.test_name;
    });

TEST(SimpleUnaryOpTest, ReferenceReverseV2RankZeroCopiesScalar) {
  static constexpr std::array<int32_t, 1> kScalar = {19};
  std::array<int32_t, 1> out = {-33};

  EXPECT_THAT(ReferenceReverseV2(kScalar.data(), /*input_dims=*/nullptr,
                                 /*rank=*/0, /*axes=*/nullptr, /*num_axes=*/0,
                                 out.data()),
              IsOk());
  EXPECT_THAT(out, ElementsAre(19));

  out.fill(-33);
  EXPECT_THAT(ReferenceReverseV2<int32_t>(
                  ConstTensorView<int32_t>{kScalar, /*dims=*/{}}, /*axes=*/{},
                  TensorView<int32_t>{absl::MakeSpan(out), /*dims=*/{}}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(19));
}

TEST(SimpleUnaryOpTest, ReferenceReverseV23DMiddleAxisReversesAcrossStrides) {
  // Shape [2, 3, 2], reversing middle axis 1.
  static constexpr std::array<int32_t, 3> kDims = {2, 3, 2};
  static constexpr std::array<int32_t, 1> kAxes = {1};
  static constexpr std::array<int32_t, 12> kIn = {1, 2, 3, 4,  5,  6,
                                                  7, 8, 9, 10, 11, 12};
  std::array<int32_t, 12> out;
  out.fill(-33);

  EXPECT_THAT(ReferenceReverseV2<int32_t>(
                  ConstTensorView<int32_t>{kIn, kDims}, kAxes,
                  TensorView<int32_t>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(5, 6, 3, 4, 1, 2, 11, 12, 9, 10, 7, 8));
}

TEST(SimpleUnaryOpTest,
     ReferenceReverseV2TensorViewRejectsMismatchedDimsAndUndersizedSpans) {
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  static constexpr std::array<int32_t, 2> kWrongDims = {3, 2};
  static constexpr std::array<int32_t, 2> kNegDims = {-1, 3};
  static constexpr std::array<int32_t, 2> kEmptyDims = {0, 3};
  static constexpr std::array<int32_t, 1> kAxes = {0};
  static constexpr std::array<int32_t, 1> kBadAxes = {2};
  static constexpr std::array<int32_t, 2> kDupAxes = {1, -1};
  static constexpr std::array<int32_t, 6> kIn = {1, 2, 3, 4, 5, 6};
  std::array<int32_t, 6> out = {-33, -33, -33, -33, -33, -33};

  // Valid empty TensorView succeeds without dereferencing data pointers.
  EXPECT_THAT(
      ReferenceReverseV2<int32_t>(
          ConstTensorView<int32_t>{absl::Span<const int32_t>(), kEmptyDims},
          kAxes, TensorView<int32_t>{absl::Span<int32_t>(), kEmptyDims}),
      IsOk());
  // Empty TensorView still rejects out-of-range axes.
  EXPECT_THAT(
      ReferenceReverseV2<int32_t>(
          ConstTensorView<int32_t>{absl::Span<const int32_t>(), kEmptyDims},
          kBadAxes, TensorView<int32_t>{absl::Span<int32_t>(), kEmptyDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceReverseV2<int32_t>(
                  ConstTensorView<int32_t>{kIn, kDims}, kAxes,
                  TensorView<int32_t>{absl::MakeSpan(out), kWrongDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceReverseV2<int32_t>(
                  ConstTensorView<int32_t>{kIn, kNegDims}, kAxes,
                  TensorView<int32_t>{absl::MakeSpan(out), kNegDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceReverseV2<int32_t>(
                  ConstTensorView<int32_t>{kIn, kDims}, kDupAxes,
                  TensorView<int32_t>{absl::MakeSpan(out), kDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceReverseV2<int32_t>(
          ConstTensorView<int32_t>{absl::MakeConstSpan(kIn).first(5), kDims},
          kAxes, TensorView<int32_t>{absl::MakeSpan(out), kDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceReverseV2<int32_t>(
                  ConstTensorView<int32_t>{kIn, kDims}, kAxes,
                  TensorView<int32_t>{absl::MakeSpan(out).first(5), kDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-33));
}

struct ReferenceReverseV2InvalidShapeCase {
  std::string test_name;
  std::vector<int32_t> dims = {2, 3};
  int rank = 2;
  std::vector<int32_t> axes = {0};
  int num_axes = 1;
};

using ReferenceReverseV2InvalidShapeTest =
    ::testing::TestWithParam<ReferenceReverseV2InvalidShapeCase>;

TEST_P(ReferenceReverseV2InvalidShapeTest, LeavesOutputUntouchedOnInvalidArgs) {
  const ReferenceReverseV2InvalidShapeCase& test_case = GetParam();
  static constexpr std::array<int32_t, 6> kIn = {1, 2, 3, 4, 5, 6};
  std::array<int32_t, 6> out = {-33, -33, -33, -33, -33, -33};

  EXPECT_THAT(ReferenceReverseV2<int32_t>(kIn.data(), test_case.dims.data(),
                                          test_case.rank, test_case.axes.data(),
                                          test_case.num_axes, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-33));
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceReverseV2InvalidShapeTests, ReferenceReverseV2InvalidShapeTest,
    ::testing::Values(
        ReferenceReverseV2InvalidShapeCase{.test_name = "NegativeRank",
                                           .rank = -1},
        ReferenceReverseV2InvalidShapeCase{.test_name = "NegativeDim",
                                           .dims = {-1, 3}},
        ReferenceReverseV2InvalidShapeCase{
            .test_name = "ScalarWithNonEmptyAxes", .dims = {}, .rank = 0},
        ReferenceReverseV2InvalidShapeCase{.test_name = "NegativeNumAxes",
                                           .num_axes = -1},
        ReferenceReverseV2InvalidShapeCase{
            .test_name = "PositiveOutOfRangeAxis", .axes = {2}},
        ReferenceReverseV2InvalidShapeCase{
            .test_name = "NegativeOutOfRangeAxis", .axes = {-3}},
        ReferenceReverseV2InvalidShapeCase{
            .test_name = "DuplicateNormalizedAxis",
            .axes = {1, -1},
            .num_axes = 2},
        ReferenceReverseV2InvalidShapeCase{.test_name = "ByteCountOverflow",
                                           .dims = {1 << 30, 1 << 30, 8},
                                           .rank = 3}),
    [](const ::testing::TestParamInfo<ReferenceReverseV2InvalidShapeCase>&
           info) { return info.param.test_name; });

TEST(SimpleUnaryOpTest, ReferenceReverseV2EmptyTensorIsNoOp) {
  static constexpr std::array<int32_t, 2> kDims = {0, 3};
  static constexpr std::array<int32_t, 1> kAxes = {0};

  EXPECT_THAT(ReferenceReverseV2<int32_t>(
                  /*input_data=*/nullptr, kDims.data(), /*rank=*/2,
                  kAxes.data(), /*num_axes=*/1, /*output_data=*/nullptr),
              IsOk());
}

TEST(SimpleUnaryOpTest,
     ReferenceReverseV2RankZeroNullInputLeavesOutputUntouched) {
  int32_t out = -33;

  EXPECT_THAT(
      ReferenceReverseV2<int32_t>(/*input_data=*/nullptr,
                                  /*dims=*/nullptr, /*rank=*/0,
                                  /*axes=*/nullptr, /*num_axes=*/0, &out),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_EQ(out, -33);
}

TEST(SimpleUnaryOpTest, ReferenceReverseV2NullInputDimsLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 6> kIn = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 1> kAxes = {0};
  std::array<int32_t, 6> out = {-33, -33, -33, -33, -33, -33};

  EXPECT_THAT(ReferenceReverseV2<int32_t>(kIn.data(), /*dims=*/nullptr,
                                          /*rank=*/2, kAxes.data(),
                                          /*num_axes=*/1, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-33));
}

TEST(SimpleUnaryOpTest, ReferenceReverseV2NullAxesLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 6> kIn = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  std::array<int32_t, 6> out = {-33, -33, -33, -33, -33, -33};

  EXPECT_THAT(
      ReferenceReverseV2<int32_t>(kIn.data(), kDims.data(), /*rank=*/2,
                                  /*axes=*/nullptr, /*num_axes=*/1, out.data()),
      IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-33));
}

TEST(SimpleUnaryOpTest, ReferenceReverseV2NullInputDataLeavesOutputUntouched) {
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  static constexpr std::array<int32_t, 1> kAxes = {0};
  std::array<int32_t, 6> out = {-33, -33, -33, -33, -33, -33};

  EXPECT_THAT(ReferenceReverseV2<int32_t>(/*input_data=*/nullptr, kDims.data(),
                                          /*rank=*/2, kAxes.data(),
                                          /*num_axes=*/1, out.data()),
              IsError(kLiteRtStatusErrorInvalidArgument));

  EXPECT_THAT(out, Each(-33));
}

TEST(SimpleUnaryOpTest,
     ReferenceReverseV2NullOutputDataReturnsInvalidArgument) {
  static constexpr std::array<int32_t, 6> kIn = {1, 2, 3, 4, 5, 6};
  static constexpr std::array<int32_t, 2> kDims = {2, 3};
  static constexpr std::array<int32_t, 1> kAxes = {0};

  EXPECT_THAT(ReferenceReverseV2<int32_t>(kIn.data(), kDims.data(), /*rank=*/2,
                                          kAxes.data(), /*num_axes=*/1,
                                          /*output_data=*/nullptr),
              IsError(kLiteRtStatusErrorInvalidArgument));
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
