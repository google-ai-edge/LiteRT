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

#include "litert/core/model/ops/simple_binary.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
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
#include "tflite/converter/schema/schema_generated.h"

namespace litert::internal {
namespace {

// Synthetic 16-bit float with bitwise `operator==` (like `bf16_t`) to verify
// comparison kernels evaluate custom floats under IEEE-754 float semantics.
struct FakeBf16 {
  uint16_t bits = 0;

  constexpr FakeBf16() = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  FakeBf16(float value) : bits(Encode(value)) {}
  // NOLINTNEXTLINE(google-explicit-constructor)
  operator float() const { return Decode(bits); }

  friend bool operator==(FakeBf16 lhs, FakeBf16 rhs) {
    return lhs.bits == rhs.bits;
  }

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
struct IsFloatingPoint<FakeBf16> : std::true_type {};

namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

TEST(SimpleBinaryOpTest, EqualBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, EqualDynamic) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{-1, 128}, {1, 128}};
  std::vector<Dims> output_shapes(1);

  ASSERT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);

  EXPECT_THAT(output_shapes[0], ElementsAre(-1, 128));
}

TEST(SimpleBinaryOpTest, AddBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);

  // We are testing InferAdd which is now part of simple_binary.h
  ASSERT_EQ(InferAdd(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, DivBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferDiv(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, MulBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferMul(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, SubBroadcast) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferSub(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 2, 3));
}

TEST(SimpleBinaryOpTest, FloorModSameShape) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 630, 2}, {1, 630, 2}};
  std::vector<Dims> output_shapes(1);
  ASSERT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusOk);
  EXPECT_THAT(output_shapes[0], ElementsAre(1, 630, 2));
}

TEST(SimpleBinaryOpTest, FloorModBroadcastScalarAndRank2) {
  LiteRtOpT op;
  {
    std::vector<Dims> input_shapes = {{1, 630, 2}, {}};
    std::vector<Dims> output_shapes(1);
    ASSERT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusOk);
    EXPECT_THAT(output_shapes[0], ElementsAre(1, 630, 2));
  }
  {
    std::vector<Dims> input_shapes = {{1, 630, 2}, {1, 1}};
    std::vector<Dims> output_shapes(1);
    ASSERT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
              kLiteRtStatusOk);
    EXPECT_THAT(output_shapes[0], ElementsAre(1, 630, 2));
  }
}

TEST(SimpleBinaryOpTest, FloorModIncompatibleShapesFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 630, 2}, {1, 5, 3}};
  std::vector<Dims> output_shapes(1);
  EXPECT_EQ(InferFloorMod(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SimpleBinaryOpTest, ReferenceAddWithActivation) {
  static constexpr std::array<float, 3> kA = {1.0f, -5.0f, 10.0f};
  static constexpr std::array<float, 3> kB = {2.0f, 2.0f, 2.0f};
  static constexpr std::array<int32_t, 1> kDims = {3};
  std::array<float, 3> out = {};

  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1,
                           tflite::ActivationFunctionType_RELU6),
              IsOk());

  EXPECT_THAT(out, ElementsAre(3.0f, 0.0f, 6.0f));
}

TEST(SimpleBinaryOpTest, ReferenceSubBroadcast) {
  static constexpr std::array<float, 2> kA = {10.0f, 20.0f};
  static constexpr std::array<float, 1> kB = {1.0f};
  static constexpr std::array<int32_t, 1> kADims = {2};
  static constexpr std::array<int32_t, 1> kBDims = {1};
  static constexpr std::array<int32_t, 1> kOutDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceSub(kA.data(), kADims.data(), 1, kB.data(),
                           kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(9.0f, 19.0f));
}

TEST(SimpleBinaryOpTest, ReferenceMul) {
  static constexpr std::array<float, 2> kA = {2.0f, 3.0f};
  static constexpr std::array<float, 2> kB = {4.0f, 5.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceMul(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(8.0f, 15.0f));
}

TEST(SimpleBinaryOpTest, ReferenceDiv) {
  static constexpr std::array<float, 2> kA = {10.0f, 20.0f};
  static constexpr std::array<float, 2> kB = {2.0f, 4.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceDiv(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(5.0f, 5.0f));
}

TEST(SimpleBinaryOpTest, ReferencePow) {
  static constexpr std::array<float, 2> kA = {2.0f, 3.0f};
  static constexpr std::array<float, 2> kB = {3.0f, 2.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferencePow(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(8.0f, 9.0f));
}

TEST(SimpleBinaryOpTest, ReferenceComparisonsBroadcast) {
  static constexpr std::array<float, 3> kA = {1.0f, 2.0f, 3.0f};
  static constexpr std::array<float, 1> kB = {2.0f};
  static constexpr std::array<int32_t, 1> kADims = {3};
  static constexpr std::array<int32_t, 1> kBDims = {1};
  static constexpr std::array<int32_t, 1> kOutDims = {3};
  std::array<bool, 3> out = {false, false, false};

  EXPECT_THAT(ReferenceEqual(kA.data(), kADims.data(), 1, kB.data(),
                             kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, true, false));

  out.fill(false);
  EXPECT_THAT(
      ReferenceNotEqual(kA.data(), kADims.data(), 1, kB.data(), kBDims.data(),
                        1, out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, true));

  out.fill(false);
  EXPECT_THAT(
      ReferenceGreater(kA.data(), kADims.data(), 1, kB.data(), kBDims.data(), 1,
                       out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(false, false, true));

  out.fill(false);
  EXPECT_THAT(
      ReferenceGreaterEqual(kA.data(), kADims.data(), 1, kB.data(),
                            kBDims.data(), 1, out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(false, true, true));

  out.fill(false);
  EXPECT_THAT(ReferenceLess(kA.data(), kADims.data(), 1, kB.data(),
                            kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, false));

  out.fill(false);
  EXPECT_THAT(
      ReferenceLessEqual(kA.data(), kADims.data(), 1, kB.data(), kBDims.data(),
                         1, out.data(), kOutDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(true, true, false));
}

TEST(SimpleBinaryOpTest, EqualInvalidOutputsFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {{1, 2, 3}, {2, 1}};
  std::vector<Dims> output_shapes(2);  // Invalid number of outputs

  EXPECT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SimpleBinaryOpTest, EqualInvalidInputsFailure) {
  LiteRtOpT op;
  std::vector<Dims> input_shapes = {
      {1, 2, 3}};  // Invalid number of inputs (needs 2)
  std::vector<Dims> output_shapes(1);

  EXPECT_EQ(InferEqual(op, absl::MakeSpan(input_shapes), output_shapes),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(SimpleBinaryOpTest, ReferencePreluFloatAppliesPerChannelAlphaToNegatives) {
  static constexpr std::array<int32_t, 2> kInDims = {2, 2};
  static constexpr std::array<int32_t, 2> kAlphaDims = {1, 2};
  static constexpr std::array<float, 4> kIn = {-2.0f, -4.0f, 3.0f, -8.0f};
  static constexpr std::array<float, 2> kAlpha = {0.5f, 0.25f};
  std::array<float, 4> out = {-99.0f, -99.0f, -99.0f, -99.0f};

  EXPECT_THAT(
      ReferencePrelu<float>(ConstTensorView<float>{kIn, kInDims},
                            ConstTensorView<float>{kAlpha, kAlphaDims},
                            TensorView<float>{absl::MakeSpan(out), kInDims}),
      IsOk());

  EXPECT_THAT(out, ElementsAre(-1.0f, -1.0f, 3.0f, -2.0f));
}

TEST(SimpleBinaryOpTest,
     ReferencePreluQuantizedInt8ScalesNegativesAndRequantizes) {
  // input {-4, 4} (scale=0.5, zp=0 -> -2.0, 2.0),
  // alpha {2} (scale=0.25, zp=0 -> 0.5), output (scale=0.5, zp=1).
  // y = {-1.0, 2.0} -> q = {-2 + 1 = -1, 4 + 1 = 5}.
  static constexpr std::array<int32_t, 1> kInDims = {2};
  static constexpr std::array<int32_t, 1> kAlphaDims = {1};
  static constexpr std::array<int8_t, 2> kIn = {-4, 4};
  static constexpr std::array<int8_t, 1> kAlpha = {2};
  std::array<int8_t, 2> out = {-99, -99};

  EXPECT_THAT(ReferencePrelu<int8_t>(
                  ConstTensorView<int8_t>{kIn, kInDims},
                  ConstTensorView<int8_t>{kAlpha, kAlphaDims},
                  TensorView<int8_t>{absl::MakeSpan(out), kInDims},
                  AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.25f, 0},
                  AffineQuantSpec{0.5f, 1}),
              IsOk());

  EXPECT_THAT(out, ElementsAre(-1, 5));
}

TEST(SimpleBinaryOpTest,
     ReferencePreluQuantizedInt16x8ScalesNegativesAndRequantizes) {
  // 16x8: input {100, -400} (scale=0.002, zp=0 -> 0.2, -0.8),
  // alpha {50, 25} as int8_t (scale=0.01, zp=0 -> 0.5, 0.25),
  // output (scale=0.004, zp=0) -> y={0.2, -0.2} -> q={50, -50}.
  static constexpr std::array<int32_t, 1> kInDims = {2};
  static constexpr std::array<int16_t, 2> kIn = {100, -400};
  static constexpr std::array<int8_t, 2> kAlpha = {50, 25};
  std::array<int16_t, 2> out = {-99, -99};

  EXPECT_THAT((ReferencePrelu<int16_t, int8_t>(
                  ConstTensorView<int16_t>{kIn, kInDims},
                  ConstTensorView<int8_t>{kAlpha, kInDims},
                  TensorView<int16_t>{absl::MakeSpan(out), kInDims},
                  AffineQuantSpec{0.002f, 0}, AffineQuantSpec{0.01f, 0},
                  AffineQuantSpec{0.004f, 0})),
              IsOk());
  EXPECT_THAT(out, ElementsAre(50, -50));

  // Invalid int8_t alpha zero point (outside [-128, 127]) is rejected.
  EXPECT_EQ((ReferencePrelu<int16_t, int8_t>(
                ConstTensorView<int16_t>{kIn, kInDims},
                ConstTensorView<int8_t>{kAlpha, kInDims},
                TensorView<int16_t>{absl::MakeSpan(out), kInDims},
                AffineQuantSpec{0.002f, 0}, AffineQuantSpec{0.01f, 200},
                AffineQuantSpec{0.004f, 0})),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(SimpleBinaryOpTest, ReferenceAddNFloatSumsThreeInputsElementwise) {
  static constexpr std::array<float, 2> kA = {1.0f, -2.0f};
  static constexpr std::array<float, 2> kB = {0.5f, 3.0f};
  static constexpr std::array<float, 2> kC = {-0.5f, -1.0f};
  const std::array<const float*, 3> ptrs = {kA.data(), kB.data(), kC.data()};
  std::array<float, 2> out = {-99.0f, -99.0f};

  EXPECT_THAT(ReferenceAddN<float>(ptrs, out.data(), out.size()), IsOk());

  EXPECT_THAT(out, ElementsAre(1.0f, 0.0f));
}

TEST(SimpleBinaryOpTest, ReferenceAddNQuantizedInt8SumsAndRequantizes) {
  static constexpr std::array<int8_t, 2> kA = {-2, 4};
  static constexpr std::array<int8_t, 2> kB = {-2, 2};
  const std::array<const int8_t*, 2> ptrs = {kA.data(), kB.data()};
  std::array<int8_t, 2> out = {-99, -99};

  EXPECT_THAT(
      ReferenceAddN<int8_t>(ptrs, out.data(), out.size(),
                            AffineQuantSpec{0.5f, 0}, AffineQuantSpec{1.0f, 0}),
      IsOk());

  EXPECT_THAT(out, ElementsAre(-2, 3));
}

TEST(SimpleBinaryOpTest, ReferenceAddNInt32PreservesFull32BitPrecision) {
  // Values > 2^24 lose precision if dequantized or accumulated in float32.
  static constexpr std::array<int32_t, 4> kA = {16777216, 16777217, -16777216,
                                                1000000000};
  static constexpr std::array<int32_t, 4> kB = {1, 0, -1, 1000000001};
  const std::array<const int32_t*, 2> ptrs = {kA.data(), kB.data()};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferenceAddN<int32_t>(ptrs, out.data(), out.size()), IsOk());

  EXPECT_THAT(out, ElementsAre(16777217, 16777217, -16777217, 2000000001));
}

TEST(SimpleBinaryOpTest, ReferenceAddNEmptyInputsWritesZeros) {
  std::array<float, 3> out = {-99.0f, -99.0f, -99.0f};

  EXPECT_THAT(ReferenceAddN<float>({}, out.data(), out.size()), IsOk());
  EXPECT_THAT(out, ElementsAre(0.0f, 0.0f, 0.0f));
}

TEST(SimpleBinaryOpTest,
     ReferenceFloorDivFloatFloorsTowardNegativeInfinityAcrossSigns) {
  static constexpr std::array<float, 4> kA = {-7.0f, 7.0f, -7.0f, 7.0f};
  static constexpr std::array<float, 4> kB = {3.0f, -3.0f, -3.0f, 3.0f};
  static constexpr std::array<int32_t, 1> kDims = {4};
  std::array<float, 4> out = {-99.0f, -99.0f, -99.0f, -99.0f};

  EXPECT_THAT(ReferenceFloorDiv(kA.data(), kDims.data(), 1, kB.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(-3.0f, -3.0f, 2.0f, 2.0f));
}

TEST(SimpleBinaryOpTest,
     ReferenceFloorDivFloatUsesDoublePrecisionAndRejectsZeroDivisor) {
  // Exact quotient is 3 - 1/8388609 = 2.99999988... (< 3), which rounds up to
  // 3.0f in float32 division but must floor to 2.0f matching TFLite.
  static constexpr std::array<float, 1> kA = {25165826.0f};
  static constexpr std::array<float, 1> kB = {8388609.0f};
  static constexpr std::array<int32_t, 1> kDims = {1};
  std::array<float, 1> out = {-99.0f};

  EXPECT_THAT(ReferenceFloorDiv(kA.data(), kDims.data(), 1, kB.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(2.0f));

  // Both +0.0f and -0.0f divisors are rejected without modifying output.
  static constexpr std::array<float, 2> kA2 = {5.0f, 6.0f};
  static constexpr std::array<float, 2> kBPosZero = {1.0f, 0.0f};
  static constexpr std::array<float, 2> kBNegZero = {1.0f, -0.0f};
  static constexpr std::array<int32_t, 1> kDims2 = {2};
  std::array<float, 2> out2 = {-99.0f, -99.0f};

  EXPECT_THAT(
      ReferenceFloorDiv(kA2.data(), kDims2.data(), 1, kBPosZero.data(),
                        kDims2.data(), 1, out2.data(), kDims2.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceFloorDiv(kA2.data(), kDims2.data(), 1, kBNegZero.data(),
                        kDims2.data(), 1, out2.data(), kDims2.data(), 1),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out2, Each(-99.0f));
}

TEST(SimpleBinaryOpTest, ReferenceFloorModFloatMatchesDivisorSignAcrossSigns) {
  static constexpr std::array<float, 4> kA = {-7.0f, 7.0f, -7.0f, 7.0f};
  static constexpr std::array<float, 4> kB = {3.0f, -3.0f, -3.0f, 3.0f};
  static constexpr std::array<int32_t, 1> kDims = {4};
  std::array<float, 4> out = {-99.0f, -99.0f, -99.0f, -99.0f};

  EXPECT_THAT(ReferenceFloorMod(kA.data(), kDims.data(), 1, kB.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(2.0f, -2.0f, -1.0f, 1.0f));
}

TEST(SimpleBinaryOpTest,
     ReferenceFloorModFloatAvoidsRoundingCancellationOverflowAndInfNan) {
  // Element 2: 2^126 / (3 * 2^-20) overflows float32 (> FLT_MAX), so naive
  // `a - floor(a / b) * b` yields NaN. Exact remainder:
  //   2^146 mod 3 = (-1)^146 mod 3 = 1 -> 2^126 mod (3 * 2^-20) = 2^-20.
  const float inf = std::numeric_limits<float>::infinity();
  const std::array<float, 4> a = {25165826.0f, 1e10f, 0x1p+126f, 5.0f};
  const std::array<float, 4> b = {8388609.0f, 3.0f, 0x1.8p-19f, inf};
  static constexpr std::array<int32_t, 1> kDims = {4};
  std::array<float, 4> out = {-99.0f, -99.0f, -99.0f, -99.0f};

  EXPECT_THAT(ReferenceFloorMod(a.data(), kDims.data(), 1, b.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(8388608.0f, 1.0f, 0x1p-20f, 5.0f));
}

TEST(SimpleBinaryOpTest, ReferenceFloorModFloatZeroDivisorProducesNan) {
  static constexpr std::array<float, 2> kA = {5.0f, -5.0f};
  static constexpr std::array<float, 2> kB = {0.0f, -0.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<float, 2> out = {-99.0f, -99.0f};

  EXPECT_THAT(ReferenceFloorMod(kA.data(), kDims.data(), 1, kB.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_TRUE(std::isnan(out[0]));
  EXPECT_TRUE(std::isnan(out[1]));
}

struct Int32BinaryScalarCase {
  std::string test_name;
  int32_t a;
  int32_t b;
  int32_t expected;
};

using ReferenceFloorDivInt32Test =
    ::testing::TestWithParam<Int32BinaryScalarCase>;

TEST_P(ReferenceFloorDivInt32Test, ComputesFlooredQuotientSafely) {
  const Int32BinaryScalarCase& test_case = GetParam();
  static constexpr std::array<int32_t, 1> kDims = {1};
  int32_t out = -99;

  EXPECT_THAT(ReferenceFloorDiv(&test_case.a, kDims.data(), 1, &test_case.b,
                                kDims.data(), 1, &out, kDims.data(), 1),
              IsOk());
  EXPECT_EQ(out, test_case.expected);
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceFloorDivInt32Tests, ReferenceFloorDivInt32Test,
    ::testing::Values(
        Int32BinaryScalarCase{"PositiveDividendPositiveDivisor", 7, 3, 2},
        Int32BinaryScalarCase{"NegativeDividendNegativeDivisor", -7, -3, 2},
        Int32BinaryScalarCase{"NegativeDividendPositiveDivisor", -7, 3, -3},
        Int32BinaryScalarCase{"PositiveDividendNegativeDivisor", 7, -3, -3},
        Int32BinaryScalarCase{"ExactNegativeDivision", -6, 3, -2},
        Int32BinaryScalarCase{"ExactNegativeDivisor", 6, -3, -2},
        Int32BinaryScalarCase{"Int32MinDivNegOneSaturates",
                              std::numeric_limits<int32_t>::min(), -1,
                              std::numeric_limits<int32_t>::max()},
        Int32BinaryScalarCase{"DivisorInt32MinAvoidsOverflow", 7,
                              std::numeric_limits<int32_t>::min(), -1}),
    [](const ::testing::TestParamInfo<Int32BinaryScalarCase>& info) {
      return info.param.test_name;
    });

TEST(SimpleBinaryOpTest, ReferenceFloorDivInt32ZeroDivisorReturnsError) {
  static constexpr std::array<int32_t, 2> kA = {5, 6};
  static constexpr std::array<int32_t, 2> kB = {1, 0};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<int32_t, 2> out = {-99, -99};

  EXPECT_THAT(ReferenceFloorDiv(kA.data(), kDims.data(), 1, kB.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-99));
}

using ReferenceFloorModInt32Test =
    ::testing::TestWithParam<Int32BinaryScalarCase>;

TEST_P(ReferenceFloorModInt32Test, ComputesFlooredRemainderSafely) {
  const Int32BinaryScalarCase& test_case = GetParam();
  static constexpr std::array<int32_t, 1> kDims = {1};
  int32_t out = -99;

  EXPECT_THAT(ReferenceFloorMod(&test_case.a, kDims.data(), 1, &test_case.b,
                                kDims.data(), 1, &out, kDims.data(), 1),
              IsOk());
  EXPECT_EQ(out, test_case.expected);
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceFloorModInt32Tests, ReferenceFloorModInt32Test,
    ::testing::Values(
        Int32BinaryScalarCase{"PositiveDividendPositiveDivisor", 7, 3, 1},
        Int32BinaryScalarCase{"NegativeDividendNegativeDivisor", -7, -3, -1},
        Int32BinaryScalarCase{"NegativeDividendPositiveDivisor", -7, 3, 2},
        Int32BinaryScalarCase{"PositiveDividendNegativeDivisor", 7, -3, -2},
        Int32BinaryScalarCase{"ExactNegativeDivision", -6, 3, 0},
        Int32BinaryScalarCase{"ExactNegativeDivisor", 6, -3, 0},
        Int32BinaryScalarCase{"Int32MinModNegOneReturnsZero",
                              std::numeric_limits<int32_t>::min(), -1, 0},
        Int32BinaryScalarCase{"DivisorInt32MinAvoidsOverflow", 7,
                              std::numeric_limits<int32_t>::min(),
                              std::numeric_limits<int32_t>::min() + 7}),
    [](const ::testing::TestParamInfo<Int32BinaryScalarCase>& info) {
      return info.param.test_name;
    });

TEST(SimpleBinaryOpTest, ReferenceFloorModInt32ZeroDivisorReturnsError) {
  static constexpr std::array<int32_t, 2> kA = {5, 6};
  static constexpr std::array<int32_t, 2> kB = {2, 0};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<int32_t, 2> out = {-99, -99};

  EXPECT_THAT(ReferenceFloorMod(kA.data(), kDims.data(), 1, kB.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-99));
}

TEST(SimpleBinaryOpTest, ReferenceFloorDivAndFloorModSupportUnsignedIntegers) {
  static constexpr std::array<uint32_t, 3> kA = {7, 0xFFFFFFFFu, 12};
  static constexpr std::array<uint32_t, 3> kB = {3, 2, 4};
  static constexpr std::array<int32_t, 1> kDims = {3};
  std::array<uint32_t, 3> div_out = {99, 99, 99};
  std::array<uint32_t, 3> mod_out = {99, 99, 99};

  EXPECT_THAT(ReferenceFloorDiv<uint32_t>(
                  ConstTensorView<uint32_t>{kA, kDims},
                  ConstTensorView<uint32_t>{kB, kDims},
                  TensorView<uint32_t>{absl::MakeSpan(div_out), kDims}),
              IsOk());
  EXPECT_THAT(div_out, ElementsAre(2u, 0x7FFFFFFFu, 3u));

  EXPECT_THAT(ReferenceFloorMod<uint32_t>(
                  ConstTensorView<uint32_t>{kA, kDims},
                  ConstTensorView<uint32_t>{kB, kDims},
                  TensorView<uint32_t>{absl::MakeSpan(mod_out), kDims}),
              IsOk());
  EXPECT_THAT(mod_out, ElementsAre(1u, 1u, 0u));
}

TEST(SimpleBinaryOpTest,
     ReferenceFloorDivAndFloorModBroadcastAndSupportRankZeroScalar) {
  static constexpr std::array<int32_t, 4> kA = {-7, -5, 5, 7};
  static constexpr std::array<int32_t, 1> kB = {3};
  static constexpr std::array<int32_t, 2> kADims = {2, 2};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferenceFloorDiv<int32_t>(
                  ConstTensorView<int32_t>{kA, kADims},
                  ConstTensorView<int32_t>{kB, /*dims=*/{}},
                  TensorView<int32_t>{absl::MakeSpan(out), kADims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(-3, -2, 1, 2));

  std::array<int32_t, 1> scalar_out = {-99};
  EXPECT_THAT(ReferenceFloorMod<int32_t>(
                  ConstTensorView<int32_t>{absl::MakeConstSpan(kA).first(1),
                                           /*dims=*/{}},
                  ConstTensorView<int32_t>{kB, /*dims=*/{}},
                  TensorView<int32_t>{absl::MakeSpan(scalar_out),
                                      /*dims=*/{}}),
              IsOk());
  EXPECT_THAT(scalar_out, ElementsAre(2));
}

TEST(SimpleBinaryOpTest, ReferenceLogicalAndComputesTruthTable) {
  static constexpr std::array<bool, 4> kA = {false, false, true, true};
  static constexpr std::array<bool, 4> kB = {false, true, false, true};
  static constexpr std::array<int32_t, 1> kDims = {4};
  std::array<bool, 4> out = {true, true, true, false};

  EXPECT_THAT(ReferenceLogicalAnd(kA.data(), kDims.data(), 1, kB.data(),
                                  kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(false, false, false, true));
}

TEST(SimpleBinaryOpTest, ReferenceLogicalOrComputesTruthTable) {
  static constexpr std::array<bool, 4> kA = {false, false, true, true};
  static constexpr std::array<bool, 4> kB = {false, true, false, true};
  static constexpr std::array<int32_t, 1> kDims = {4};
  std::array<bool, 4> out = {true, false, false, false};

  EXPECT_THAT(ReferenceLogicalOr(kA.data(), kDims.data(), 1, kB.data(),
                                 kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(false, true, true, true));
}

TEST(SimpleBinaryOpTest, ReferenceBitwiseXorBroadcastsScalarOperand) {
  static constexpr std::array<int32_t, 3> kA = {0b1010, 0b1100, 0b0011};
  static constexpr std::array<int32_t, 1> kB = {0b0110};
  static constexpr std::array<int32_t, 1> kADims = {3};
  static constexpr std::array<int32_t, 1> kBDims = {1};
  std::array<int32_t, 3> out = {-1, -1, -1};

  EXPECT_THAT(
      ReferenceBitwiseXor(kA.data(), kADims.data(), 1, kB.data(), kBDims.data(),
                          1, out.data(), kADims.data(), 1),
      IsOk());

  EXPECT_THAT(out, ElementsAre(0b1100, 0b1010, 0b0101));
}

TEST(SimpleBinaryOpTest, ReferenceRightShiftSignedPreservesSignBit) {
  static constexpr std::array<int32_t, 2> kA = {16, -16};
  static constexpr std::array<int32_t, 2> kB = {2, 2};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<int32_t, 2> out = {-9, -9};

  EXPECT_THAT(ReferenceRightShift(kA.data(), kDims.data(), 1, kB.data(),
                                  kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());

  EXPECT_THAT(out, ElementsAre(4, -4));
}

TEST(SimpleBinaryOpTest,
     ReferenceRightShiftSignedClampsOutOfRangeShiftCountsLikeTflite) {
  // Matches TFLite right_shift.cc clamping shift counts to [0, 31]:
  //   8 >> -1  -> 8 >> 0  = 8
  //  -8 >> 32  -> -8 >> 31 = -1
  //   8 >> 32  -> 8 >> 31  = 0
  static constexpr std::array<int32_t, 3> kA = {8, -8, 8};
  static constexpr std::array<int32_t, 3> kB = {-1, 32, 32};
  static constexpr std::array<int32_t, 1> kDims = {3};
  std::array<int32_t, 3> out = {-9, -9, -9};

  EXPECT_THAT(ReferenceRightShift(kA.data(), kDims.data(), 1, kB.data(),
                                  kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(8, -1, 0));
}

TEST(SimpleBinaryOpTest, ReferenceRightShiftUnsignedShiftsLogically) {
  static constexpr std::array<uint8_t, 2> kA = {0x80, 0x20};
  static constexpr std::array<uint8_t, 2> kB = {2, 1};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<uint8_t, 2> out = {99, 99};

  EXPECT_THAT(ReferenceRightShift(kA.data(), kDims.data(), 1, kB.data(),
                                  kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(0x20, 0x10));
}

TEST(SimpleBinaryOpTest,
     ReferenceRightShiftUnsignedClampsShiftCountAtBitWidth) {
  // Clamping uint8 shift count 8 to 7 shifts MSB 0x80 into bit 0 (1), while
  // 0x40 >> 7 yields 0.
  static constexpr std::array<uint8_t, 2> kA = {0x80, 0x40};
  static constexpr std::array<uint8_t, 2> kB = {8, 8};
  static constexpr std::array<int32_t, 1> kDims = {2};
  std::array<uint8_t, 2> out = {99, 99};

  EXPECT_THAT(ReferenceRightShift(kA.data(), kDims.data(), 1, kB.data(),
                                  kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(1, 0));
}

struct EmptyBinaryCase {
  std::string test_name;
  std::vector<int32_t> a_dims;
  std::vector<int32_t> b_dims;
  std::vector<int32_t> out_dims;
  tflite::ActivationFunctionType faf = tflite::ActivationFunctionType_NONE;
};

using ReferenceBinaryEmptyTest = ::testing::TestWithParam<EmptyBinaryCase>;

TEST_P(ReferenceBinaryEmptyTest, EmptyShapesWithNullBuffersSucceed) {
  const EmptyBinaryCase& test_case = GetParam();

  EXPECT_THAT(
      ReferenceAdd(/*a_data=*/nullptr, test_case.a_dims.data(),
                   static_cast<int>(test_case.a_dims.size()),
                   /*b_data=*/nullptr, test_case.b_dims.data(),
                   static_cast<int>(test_case.b_dims.size()),
                   /*output_data=*/nullptr, test_case.out_dims.data(),
                   static_cast<int>(test_case.out_dims.size()), test_case.faf),
      IsOk());
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceBinaryEmptyTests, ReferenceBinaryEmptyTest,
    ::testing::Values(
        EmptyBinaryCase{.test_name = "BothEmpty1DWithRelu",
                        .a_dims = {0},
                        .b_dims = {0},
                        .out_dims = {0},
                        .faf = tflite::ActivationFunctionType_RELU},
        EmptyBinaryCase{.test_name = "EmptyAndSingleton1D",
                        .a_dims = {0},
                        .b_dims = {1},
                        .out_dims = {0}},
        EmptyBinaryCase{.test_name = "EmptyBroadcast2D",
                        .a_dims = {2, 0},
                        .b_dims = {1, 0},
                        .out_dims = {2, 0}}),
    [](const ::testing::TestParamInfo<EmptyBinaryCase>& info) {
      return info.param.test_name;
    });

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericRejectsIncompatibleOutputShape) {
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 1> kB = {3.0f};
  static constexpr std::array<int32_t, 1> kADims = {2};
  static constexpr std::array<int32_t, 1> kBDims = {1};
  static constexpr std::array<int32_t, 1> kOutDims = {3};
  std::array<float, 3> out = {-7.0f, -7.0f, -7.0f};

  EXPECT_THAT(ReferenceAdd(kA.data(), kADims.data(), 1, kB.data(),
                           kBDims.data(), 1, out.data(), kOutDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-7.0f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericSupportsRankZeroScalar) {
  static constexpr std::array<float, 1> kA = {3.5f};
  static constexpr std::array<float, 1> kB = {1.5f};
  std::array<float, 1> out = {-1.0f};

  EXPECT_THAT(ReferenceAdd(kA.data(), /*a_dims=*/nullptr, /*a_rank=*/0,
                           kB.data(), /*b_dims=*/nullptr, /*b_rank=*/0,
                           out.data(), /*output_dims=*/nullptr, /*rank=*/0),
              IsOk());
  EXPECT_THAT(out, ElementsAre(5.0f));

  out.fill(-1.0f);
  EXPECT_THAT((ReferenceBinaryGeneric<float, float, float>(
                  ConstTensorView<float>{kA, /*dims=*/{}},
                  ConstTensorView<float>{kB, /*dims=*/{}},
                  TensorView<float>{absl::MakeSpan(out), /*dims=*/{}},
                  std::minus<float>())),
              IsOk());
  EXPECT_THAT(out, ElementsAre(2.0f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericSupportsHighRankAboveEight) {
  static constexpr std::array<int32_t, 9> kDims = {1, 1, 1, 1, 1, 1, 1, 1, 2};
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 2> kB = {10.0f, 20.0f};
  std::array<float, 2> out = {};

  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 9, kB.data(), kDims.data(),
                           9, out.data(), kDims.data(), 9),
              IsOk());
  EXPECT_THAT(out, ElementsAre(11.0f, 22.0f));
}

TEST(SimpleBinaryOpTest,
     ReferenceBinaryGenericAsymmetricSubPreservesOperandOrder) {
  // [2,1,4] - [1,3,1] -> [2,3,4].
  static constexpr std::array<int32_t, 3> kADims = {2, 1, 4};
  static constexpr std::array<int32_t, 3> kBDims = {1, 3, 1};
  static constexpr std::array<int32_t, 3> kOutDims = {2, 3, 4};
  static constexpr std::array<float, 8> kA = {10,  20,  30,  40,
                                              100, 200, 300, 400};
  static constexpr std::array<float, 3> kB = {1, 2, 3};
  std::array<float, 24> out = {};

  EXPECT_THAT(ReferenceSub(kA.data(), kADims.data(), 3, kB.data(),
                           kBDims.data(), 3, out.data(), kOutDims.data(), 3),
              IsOk());
  EXPECT_THAT(out,
              ElementsAre(9, 19, 29, 39, 8, 18, 28, 38, 7, 17, 27, 37, 99, 199,
                          299, 399, 98, 198, 298, 398, 97, 197, 297, 397));
}

TEST(SimpleBinaryOpTest,
     ReferenceBinaryGenericTensorViewBroadcastsDistinctTypes) {
  // [2,1,2] (int16_t) and [1,2,1] (int32_t) -> [2,2,2] (float).
  static constexpr std::array<int32_t, 3> kADims = {2, 1, 2};
  static constexpr std::array<int32_t, 3> kBDims = {1, 2, 1};
  static constexpr std::array<int32_t, 3> kOutDims = {2, 2, 2};
  static constexpr std::array<int16_t, 4> kA = {1, 2, 10, 20};
  static constexpr std::array<int32_t, 2> kB = {1, 3};
  std::array<float, 8> out = {};

  EXPECT_THAT((ReferenceBinaryGeneric<int16_t, int32_t, float>(
                  ConstTensorView<int16_t>{kA, kADims},
                  ConstTensorView<int32_t>{kB, kBDims},
                  TensorView<float>{absl::MakeSpan(out), kOutDims},
                  [](int16_t lhs, int32_t rhs) {
                    return static_cast<float>(lhs) +
                           static_cast<float>(rhs) * 0.5f;
                  })),
              IsOk());
  EXPECT_THAT(out,
              ElementsAre(1.5f, 2.5f, 2.5f, 3.5f, 10.5f, 20.5f, 11.5f, 21.5f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericEmptyNeverInvokesCallback) {
  static constexpr std::array<int32_t, 2> kADims = {2, 0};
  static constexpr std::array<int32_t, 2> kBDims = {1, 1};
  static constexpr std::array<int32_t, 2> kOutDims = {2, 0};
  static constexpr std::array<float, 1> kBVal = {1.0f};
  int call_count = 0;

  EXPECT_THAT((ReferenceBinaryGeneric<float, float, float>(
                  ConstTensorView<float>{absl::Span<const float>(), kADims},
                  ConstTensorView<float>{kBVal, kBDims},
                  TensorView<float>{absl::Span<float>(), kOutDims},
                  [&](float x, float y) {
                    ++call_count;
                    return x + y;
                  })),
              IsOk());
  EXPECT_EQ(call_count, 0);
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericRejectsOverExpandedOutput) {
  static constexpr std::array<int32_t, 1> kOneDim = {1};
  static constexpr std::array<int32_t, 2> kTargetDims = {2, 3};
  static constexpr std::array<float, 1> kA = {1.0f};
  static constexpr std::array<float, 1> kB = {2.0f};
  std::array<float, 6> out;
  out.fill(-3.0f);

  EXPECT_THAT(
      ReferenceAdd(kA.data(), kOneDim.data(), 1, kB.data(), kOneDim.data(), 1,
                   out.data(), kTargetDims.data(), 2),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-3.0f));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryGenericRejectsUndersizedSpans) {
  static constexpr std::array<int32_t, 2> kDims = {2, 2};
  static constexpr std::array<float, 4> kA = {1.0f, 2.0f, 3.0f, 4.0f};
  static constexpr std::array<float, 4> kB = {5.0f, 6.0f, 7.0f, 8.0f};
  std::array<float, 4> out = {-1.0f, -1.0f, -1.0f, -1.0f};

  EXPECT_THAT(
      (ReferenceBinaryGeneric<float, float, float>(
          ConstTensorView<float>{absl::MakeConstSpan(kA).first(3), kDims},
          ConstTensorView<float>{kB, kDims},
          TensorView<float>{absl::MakeSpan(out), kDims}, std::plus<float>())),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      (ReferenceBinaryGeneric<float, float, float>(
          ConstTensorView<float>{kA, kDims},
          ConstTensorView<float>{absl::MakeConstSpan(kB).first(3), kDims},
          TensorView<float>{absl::MakeSpan(out), kDims}, std::plus<float>())),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      (ReferenceBinaryGeneric<float, float, float>(
          ConstTensorView<float>{kA, kDims}, ConstTensorView<float>{kB, kDims},
          TensorView<float>{absl::MakeSpan(out).first(3), kDims},
          std::plus<float>())),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-1.0f));
}

TEST(SimpleBinaryOpTest, ReferencePreluMiddleAxisBroadcastAppliesPerSlice) {
  // Input [2, 3, 2] with alpha [1, 3, 1]: each alpha covers 2 elements across
  // the innermost axis and repeats across batch.
  static constexpr std::array<int32_t, 3> kInDims = {2, 3, 2};
  static constexpr std::array<int32_t, 3> kAlphaDims = {1, 3, 1};
  static constexpr std::array<float, 12> kIn = {-2,  3, -4,  -6, 5,   -8,
                                                -10, 1, -12, 2,  -14, 4};
  static constexpr std::array<float, 3> kAlpha = {0.5f, 0.25f, 0.125f};
  std::array<float, 12> out;
  out.fill(-99.0f);

  EXPECT_THAT(
      ReferencePrelu<float>(ConstTensorView<float>{kIn, kInDims},
                            ConstTensorView<float>{kAlpha, kAlphaDims},
                            TensorView<float>{absl::MakeSpan(out), kInDims}),
      IsOk());
  EXPECT_THAT(out, ElementsAre(-1.0f, 3.0f, -1.0f, -1.5f, 5.0f, -1.0f, -5.0f,
                               1.0f, -3.0f, 2.0f, -1.75f, 4.0f));
}

TEST(SimpleBinaryOpTest, ReferencePreluScalarAlphaAndQuantizedInt8) {
  static constexpr std::array<int32_t, 2> kInDims = {2, 2};
  static constexpr std::array<int8_t, 4> kIn = {-20, 0, 20, -10};
  static constexpr std::array<int8_t, 1> kAlpha = {10};  // 10 * 0.05 = 0.5
  std::array<int8_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferencePrelu<int8_t>(
                  ConstTensorView<int8_t>{kIn, kInDims},
                  ConstTensorView<int8_t>{kAlpha, {}},
                  TensorView<int8_t>{absl::MakeSpan(out), kInDims},
                  AffineQuantSpec{0.1f, 0}, AffineQuantSpec{0.05f, 0},
                  AffineQuantSpec{0.1f, 0}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(-10, 0, 20, -5));
}

TEST(SimpleBinaryOpTest, ReferencePreluEmptyOutputAllowsEmptySpans) {
  static constexpr std::array<int32_t, 2> kInDims = {0, 3};
  static constexpr std::array<int32_t, 2> kAlphaDims = {1, 3};
  static constexpr std::array<float, 3> kAlpha = {0.5f, 0.25f, 0.125f};

  EXPECT_THAT(ReferencePrelu<float>(
                  ConstTensorView<float>{absl::Span<const float>(), kInDims},
                  ConstTensorView<float>{kAlpha, kAlphaDims},
                  TensorView<float>{absl::Span<float>(), kInDims}),
              IsOk());
}

TEST(SimpleBinaryOpTest, ReferencePreluRejectsMismatchedOutputOrBadAlpha) {
  static constexpr std::array<int32_t, 2> kInDims = {1, 3};
  static constexpr std::array<int32_t, 2> kAlphaDims = {2, 3};
  static constexpr std::array<int32_t, 2> kBadAlphaDims = {1, 2};
  static constexpr std::array<float, 3> kIn = {-1.0f, 2.0f, -3.0f};
  static constexpr std::array<float, 6> kAlpha = {0.5f, 0.5f, 0.5f,
                                                  0.5f, 0.5f, 0.5f};
  std::array<float, 6> out;
  out.fill(-7.0f);

  // TFLite PReLU requires output shape to match input shape (alpha broadcasts
  // into input, not vice versa).
  EXPECT_THAT(
      ReferencePrelu<float>(ConstTensorView<float>{kIn, kInDims},
                            ConstTensorView<float>{kAlpha, kAlphaDims},
                            TensorView<float>{absl::MakeSpan(out), kAlphaDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  // Incompatible alpha shape is rejected.
  EXPECT_THAT(ReferencePrelu<float>(
                  ConstTensorView<float>{kIn, kInDims},
                  ConstTensorView<float>{absl::MakeConstSpan(kAlpha).first(2),
                                         kBadAlphaDims},
                  TensorView<float>{absl::MakeSpan(out).first(3), kInDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  // Undersized input, alpha, and output buffers are rejected.
  EXPECT_THAT(
      ReferencePrelu<float>(
          ConstTensorView<float>{absl::MakeConstSpan(kIn).first(2), kInDims},
          ConstTensorView<float>{absl::MakeConstSpan(kAlpha).first(3), kInDims},
          TensorView<float>{absl::MakeSpan(out).first(3), kInDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferencePrelu<float>(
          ConstTensorView<float>{kIn, kInDims},
          ConstTensorView<float>{absl::MakeConstSpan(kAlpha).first(2), kInDims},
          TensorView<float>{absl::MakeSpan(out).first(3), kInDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferencePrelu<float>(
          ConstTensorView<float>{kIn, kInDims},
          ConstTensorView<float>{absl::MakeConstSpan(kAlpha).first(3), kInDims},
          TensorView<float>{absl::MakeSpan(out).first(2), kInDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-7.0f));
}

TEST(SimpleBinaryOpTest, ReferenceAddNNullInputElementLeavesOutputUntouched) {
  static constexpr std::array<float, 2> kIn = {1.0f, 2.0f};
  const std::array<const float*, 2> ptrs = {kIn.data(), nullptr};
  std::array<float, 2> out = {-7.0f, -7.0f};

  EXPECT_THAT(ReferenceAddN<float>(ptrs, out.data(), /*num_elements=*/2),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-7.0f));
}

TEST(SimpleBinaryOpTest, ReferenceAddNZeroElementsAllowsNullPointers) {
  const std::array<const float*, 2> ptrs = {nullptr, nullptr};
  std::array<float, 2> out = {-7.0f, -7.0f};

  EXPECT_THAT(ReferenceAddN<float>(ptrs, out.data(), /*num_elements=*/0),
              IsOk());
  EXPECT_THAT(out, Each(-7.0f));
  EXPECT_THAT(
      ReferenceAddN<float>(ptrs, /*output_data=*/nullptr, /*num_elements=*/0),
      IsOk());
}

TEST(SimpleBinaryOpTest, ReferenceAddNNullOutputReturnsInvalidArgument) {
  static constexpr std::array<float, 2> kIn = {1.0f, 2.0f};
  const std::array<const float*, 2> ptrs = {kIn.data(), kIn.data()};

  EXPECT_THAT(
      ReferenceAddN<float>(ptrs, /*output_data=*/nullptr, /*num_elements=*/2),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SimpleBinaryOpTest, ReferenceBinaryRawPointersRejectInvalidRankAndNulls) {
  static constexpr std::array<float, 2> kA = {1.0f, 2.0f};
  static constexpr std::array<float, 2> kB = {3.0f, 4.0f};
  static constexpr std::array<int32_t, 1> kDims = {2};
  static constexpr std::array<int32_t, 1> kBadDims = {3};
  std::array<float, 2> out = {-7.0f, -7.0f};

  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), /*a_rank=*/-1, kB.data(),
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           /*b_rank=*/-1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, out.data(), kDims.data(), /*rank=*/-1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), /*a_dims=*/nullptr, 1, kB.data(),
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(/*a_data=*/nullptr, kDims.data(), 1, kB.data(),
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, /*b_data=*/nullptr,
                           kDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceAdd(kA.data(), kDims.data(), 1, kB.data(), kDims.data(),
                           1, /*output_data=*/nullptr, kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceSub(kA.data(), kDims.data(), 1, kB.data(),
                           kBadDims.data(), 1, out.data(), kDims.data(), 1),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-7.0f));
}

TEST(SimpleBinaryOpTest, FakeBf16OperatorEqualsIsBitwise) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(FakeBf16(-0.0f) == FakeBf16(0.0f));
  EXPECT_TRUE(FakeBf16(qnan) == FakeBf16(qnan));
}

TEST(SimpleBinaryOpTest, ReferenceComparisonsUseIeeeSemanticsForCustomFloat) {
  static constexpr std::array<int32_t, 1> kDims = {3};
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const std::array<FakeBf16, 3> a = {FakeBf16(-0.0f), FakeBf16(qnan),
                                     FakeBf16(1.0f)};
  const std::array<FakeBf16, 3> b = {FakeBf16(0.0f), FakeBf16(qnan),
                                     FakeBf16(2.0f)};

  std::array<bool, 3> out = {false, true, true};
  EXPECT_THAT(ReferenceEqual(a.data(), kDims.data(), 1, b.data(), kDims.data(),
                             1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, false));

  out = {true, false, false};
  EXPECT_THAT(ReferenceNotEqual(a.data(), kDims.data(), 1, b.data(),
                                kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, true, true));

  out = {true, true, true};
  EXPECT_THAT(ReferenceGreater(a.data(), kDims.data(), 1, b.data(),
                               kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, false, false));

  out = {false, true, true};
  EXPECT_THAT(
      ReferenceGreaterEqual(a.data(), kDims.data(), 1, b.data(), kDims.data(),
                            1, out.data(), kDims.data(), 1),
      IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, false));

  out = {true, true, false};
  EXPECT_THAT(ReferenceLess(a.data(), kDims.data(), 1, b.data(), kDims.data(),
                            1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, false, true));

  out = {false, true, false};
  EXPECT_THAT(ReferenceLessEqual(a.data(), kDims.data(), 1, b.data(),
                                 kDims.data(), 1, out.data(), kDims.data(), 1),
              IsOk());
  EXPECT_THAT(out, ElementsAre(true, false, true));
}

TEST(SimpleBinaryOpTest,
     ReferenceFloorDivAndFloorModTensorViewHandleEmptyAndUndersizedSpans) {
  static constexpr std::array<int32_t, 2> kEmptyDims = {0, 2};
  static constexpr std::array<int32_t, 2> kBDims = {1, 2};
  static constexpr std::array<int32_t, 2> kBZeros = {0, 0};

  // Empty output with zero divisors succeeds without division.
  EXPECT_THAT(
      ReferenceFloorDiv<int32_t>(
          ConstTensorView<int32_t>{absl::Span<const int32_t>(), kEmptyDims},
          ConstTensorView<int32_t>{kBZeros, kBDims},
          TensorView<int32_t>{absl::Span<int32_t>(), kEmptyDims}),
      IsOk());
  EXPECT_THAT(
      ReferenceFloorMod<int32_t>(
          ConstTensorView<int32_t>{absl::Span<const int32_t>(), kEmptyDims},
          ConstTensorView<int32_t>{kBZeros, kBDims},
          TensorView<int32_t>{absl::Span<int32_t>(), kEmptyDims}),
      IsOk());

  // Undersized input and output spans are rejected without modifying output.
  static constexpr std::array<int32_t, 2> kA = {7, 8};
  static constexpr std::array<int32_t, 2> kB = {3, 3};
  std::array<int32_t, 2> out = {-9, -9};
  EXPECT_THAT(
      ReferenceFloorDiv<int32_t>(
          ConstTensorView<int32_t>{absl::MakeConstSpan(kA).first(1), kBDims},
          ConstTensorView<int32_t>{kB, kBDims},
          TensorView<int32_t>{absl::MakeSpan(out), kBDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceFloorDiv<int32_t>(
          ConstTensorView<int32_t>{kA, kBDims},
          ConstTensorView<int32_t>{absl::MakeConstSpan(kB).first(1), kBDims},
          TensorView<int32_t>{absl::MakeSpan(out), kBDims}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceFloorDiv<int32_t>(
                  ConstTensorView<int32_t>{kA, kBDims},
                  ConstTensorView<int32_t>{kB, kBDims},
                  TensorView<int32_t>{absl::MakeSpan(out).first(1), kBDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-9));
}

TEST(SimpleBinaryOpTest,
     ReferenceFloorDivAndFloorModCustomFloatHandleSignZeroAndPrecision) {
  static constexpr std::array<int32_t, 1> kDims = {2};
  const std::array<FakeBf16, 2> a = {FakeBf16(-7.0f), FakeBf16(-6.0f)};
  const std::array<FakeBf16, 2> b = {FakeBf16(3.0f), FakeBf16(-3.0f)};
  std::array<FakeBf16, 2> out = {FakeBf16(99.0f), FakeBf16(99.0f)};

  EXPECT_THAT(ReferenceFloorDiv<FakeBf16>(
                  ConstTensorView<FakeBf16>{a, kDims},
                  ConstTensorView<FakeBf16>{b, kDims},
                  TensorView<FakeBf16>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_FLOAT_EQ(static_cast<float>(out[0]), -3.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 2.0f);

  // `-0.0f` divisor must be rejected under IEEE semantics even when
  // `FakeBf16::operator==` is bitwise.
  const std::array<FakeBf16, 2> b_neg_zero = {FakeBf16(2.0f), FakeBf16(-0.0f)};
  out = {FakeBf16(99.0f), FakeBf16(99.0f)};
  EXPECT_THAT(ReferenceFloorDiv<FakeBf16>(
                  ConstTensorView<FakeBf16>{a, kDims},
                  ConstTensorView<FakeBf16>{b_neg_zero, kDims},
                  TensorView<FakeBf16>{absl::MakeSpan(out), kDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_FLOAT_EQ(static_cast<float>(out[0]), 99.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 99.0f);

  // `-6.0f % -3.0f == -0.0f` must compare equal to zero under IEEE semantics
  // (not add `-3.0f`).
  out = {FakeBf16(99.0f), FakeBf16(99.0f)};
  EXPECT_THAT(ReferenceFloorMod<FakeBf16>(
                  ConstTensorView<FakeBf16>{a, kDims},
                  ConstTensorView<FakeBf16>{b, kDims},
                  TensorView<FakeBf16>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_FLOAT_EQ(static_cast<float>(out[0]), 2.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 0.0f);
}

TEST(SimpleBinaryOpTest, ReferencePreluAndAddNSupportCustomFloat) {
  static constexpr std::array<int32_t, 1> kDims = {2};
  const std::array<FakeBf16, 2> in = {FakeBf16(-4.0f), FakeBf16(3.0f)};
  const std::array<FakeBf16, 2> alpha = {FakeBf16(0.5f), FakeBf16(0.25f)};
  std::array<FakeBf16, 2> out = {FakeBf16(99.0f), FakeBf16(99.0f)};

  EXPECT_THAT(ReferencePrelu<FakeBf16>(
                  ConstTensorView<FakeBf16>{in, kDims},
                  ConstTensorView<FakeBf16>{alpha, kDims},
                  TensorView<FakeBf16>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_FLOAT_EQ(static_cast<float>(out[0]), -2.0f);
  EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 3.0f);

  const std::array<const FakeBf16*, 2> ptrs = {in.data(), alpha.data()};
  out = {FakeBf16(99.0f), FakeBf16(99.0f)};
  EXPECT_THAT(ReferenceAddN<FakeBf16>(ptrs, out.data(), out.size()), IsOk());
  EXPECT_FLOAT_EQ(static_cast<float>(out[0]), -3.5f);
  EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 3.25f);
}

TEST(SimpleBinaryOpTest, ReferencePreluAndAddNRejectInvalidQuantizationSpecs) {
  static constexpr std::array<int32_t, 1> kDims = {2};
  static constexpr std::array<int8_t, 2> kIn = {1, 2};
  static constexpr std::array<int8_t, 2> kAlpha = {1, 1};
  const std::array<const int8_t*, 2> ptrs = {kIn.data(), kAlpha.data()};
  std::array<int8_t, 2> out = {-9, -9};

  // Invalid input, alpha, and output quantization specs fail upfront.
  EXPECT_THAT(ReferencePrelu<int8_t>(
                  ConstTensorView<int8_t>{kIn, kDims},
                  ConstTensorView<int8_t>{kAlpha, kDims},
                  TensorView<int8_t>{absl::MakeSpan(out), kDims},
                  AffineQuantSpec{-0.5f, 0}, AffineQuantSpec{0.5f, 0},
                  AffineQuantSpec{0.5f, 0}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferencePrelu<int8_t>(
                  ConstTensorView<int8_t>{kIn, kDims},
                  ConstTensorView<int8_t>{kAlpha, kDims},
                  TensorView<int8_t>{absl::MakeSpan(out), kDims},
                  AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 200},
                  AffineQuantSpec{0.5f, 0}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferencePrelu<int8_t>(ConstTensorView<int8_t>{kIn, kDims},
                             ConstTensorView<int8_t>{kAlpha, kDims},
                             TensorView<int8_t>{absl::MakeSpan(out), kDims},
                             AffineQuantSpec{0.5f, 0}, AffineQuantSpec{0.5f, 0},
                             AffineQuantSpec{0.5f, 200}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceAddN<int8_t>(ptrs, out.data(), 2, AffineQuantSpec{0.0f, 0},
                            AffineQuantSpec{0.5f, 0}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceAddN<int8_t>(ptrs, out.data(), 2, AffineQuantSpec{0.5f, 0},
                            AffineQuantSpec{0.0f, 0}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-9));
}

TEST(SimpleBinaryOpTest, ReferenceLogicalTensorViewOverloadsComputeTruthTable) {
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<bool, 4> kA = {false, false, true, true};
  static constexpr std::array<bool, 4> kB = {false, true, false, true};
  std::array<bool, 4> out = {true, true, true, false};

  EXPECT_THAT(ReferenceLogicalAnd(ConstTensorView<bool>{kA, kDims},
                                  ConstTensorView<bool>{kB, kDims},
                                  TensorView<bool>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, false, false, true));

  out = {true, false, false, false};
  EXPECT_THAT(ReferenceLogicalOr(ConstTensorView<bool>{kA, kDims},
                                 ConstTensorView<bool>{kB, kDims},
                                 TensorView<bool>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(false, true, true, true));
}

TEST(SimpleBinaryOpTest, ReferenceBitwiseTensorViewOverloadsComputeResults) {
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<int32_t, 4> kA = {0b1010, 0b1100, 16, -16};
  static constexpr std::array<int32_t, 4> kB = {0b0110, 0b1010, 2, 1};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferenceBitwiseXor<int32_t>(
                  ConstTensorView<int32_t>{kA, kDims},
                  ConstTensorView<int32_t>{kB, kDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(0b1100, 0b0110, 18, -15));

  out.fill(-99);
  EXPECT_THAT(ReferenceRightShift<int32_t>(
                  ConstTensorView<int32_t>{kA, kDims},
                  ConstTensorView<int32_t>{kB, kDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kDims}),
              IsOk());
  EXPECT_THAT(out, ElementsAre(0, 0, 4, -8));
}

TEST(SimpleBinaryOpTest,
     ReferenceBitwiseAndCheckedDivTensorViewRejectIncompatibleShapes) {
  static constexpr std::array<int32_t, 1> kDims = {4};
  static constexpr std::array<int32_t, 1> kBadDims = {3};
  static constexpr std::array<int32_t, 4> kA = {0b1010, 0b1100, 16, -16};
  static constexpr std::array<int32_t, 4> kB = {0b0110, 0b1010, 2, 1};
  std::array<int32_t, 4> out = {-99, -99, -99, -99};

  EXPECT_THAT(ReferenceBitwiseXor<int32_t>(
                  ConstTensorView<int32_t>{kA, kDims},
                  ConstTensorView<int32_t>{kB, kDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kBadDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ReferenceFloorDiv<int32_t>(
                  ConstTensorView<int32_t>{kA, kDims},
                  ConstTensorView<int32_t>{kB, kDims},
                  TensorView<int32_t>{absl::MakeSpan(out), kBadDims}),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-99));
}

TEST(SimpleBinaryOpTest,
     ReferenceAddNAndPreluRejectByteOverflowAndNanQuantization) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  static constexpr std::array<int32_t, 1> kDims = {2};
  static constexpr std::array<int8_t, 2> kIn = {1, 2};
  static constexpr std::array<int8_t, 2> kAlpha = {1, 1};
  const std::array<const int8_t*, 2> ptrs = {kIn.data(), kAlpha.data()};
  std::array<int8_t, 2> out = {-9, -9};

  // CheckedByteCount overflow on num_elements.
  EXPECT_THAT(ReferenceAddN<int32_t>(
                  {}, /*output_data=*/nullptr,
                  /*num_elements=*/std::numeric_limits<size_t>::max()),
              IsError(kLiteRtStatusErrorInvalidArgument));
  // NaN input scale is rejected upfront without modifying output.
  EXPECT_THAT(
      ReferencePrelu<int8_t>(ConstTensorView<int8_t>{kIn, kDims},
                             ConstTensorView<int8_t>{kAlpha, kDims},
                             TensorView<int8_t>{absl::MakeSpan(out), kDims},
                             AffineQuantSpec{nan, 0}, AffineQuantSpec{0.5f, 0},
                             AffineQuantSpec{0.5f, 0}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(
      ReferenceAddN<int8_t>(ptrs, out.data(), 2, AffineQuantSpec{nan, 0},
                            AffineQuantSpec{0.5f, 0}),
      IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(out, Each(-9));
}

}  // namespace
}  // namespace litert::internal
