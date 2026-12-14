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

#include "litert/vendors/nvidia/compiler/rotated_linear_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia::rotated_linear_reference {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Not;
using ::testing::Pointwise;

// Values in [-1, 1), the same on every platform.
class Random {
 public:
  explicit Random(uint32_t seed) : state_(seed * 2654435761u + 7u) {}
  float Next() {
    state_ = state_ * 1664525u + 1013904223u;
    return static_cast<float>(state_ >> 8) / 8388608.0f - 1.0f;
  }
  std::vector<float> Values(size_t count, float scale = 1.0f) {
    std::vector<float> values(count);
    for (float& value : values) value = Next() * scale;
    return values;
  }

 private:
  uint32_t state_;
};

std::vector<float> Transposed(const std::vector<float>& matrix, int n) {
  std::vector<float> result(matrix.size());
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      result[static_cast<size_t>(c) * n + r] =
          matrix[static_cast<size_t>(r) * n + c];
    }
  }
  return result;
}

// An orthogonal matrix of n dimensions that is not symmetric and has exact
// entries: (R x)[o] = x[o + 1] for o < n - 1 and -x[0] for the last.
std::vector<float> Shift(int n) {
  std::vector<float> rotation(static_cast<size_t>(n) * n, 0.0f);
  for (int o = 0; o < n; ++o) {
    rotation[static_cast<size_t>(o) * n + (o + 1) % n] =
        o + 1 == n ? -1.0f : 1.0f;
  }
  return rotation;
}

// A rotation of n dimensions that is not symmetric and mixes coordinates:
// plane rotations by different angles, one after the other.
std::vector<float> Planes(int n) {
  std::vector<double> rotation(static_cast<size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) rotation[static_cast<size_t>(i) * n + i] = 1.0;
  for (int plane = 0; plane + 1 < n; ++plane) {
    const double angle = 0.3 + 0.37 * plane;
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    // Rows `plane` and `plane + 1` of G * rotation.
    for (int column = 0; column < n; ++column) {
      const double a = rotation[static_cast<size_t>(plane) * n + column];
      const double b = rotation[static_cast<size_t>(plane + 1) * n + column];
      rotation[static_cast<size_t>(plane) * n + column] = c * a - s * b;
      rotation[static_cast<size_t>(plane + 1) * n + column] = s * a + c * b;
    }
  }
  return std::vector<float>(rotation.begin(), rotation.end());
}

bool IsSymmetric(const std::vector<float>& matrix, int n) {
  return matrix == Transposed(matrix, n);
}

// A linear [outputs, features] of INT4 codes with a scale per row.
Linear Int4Linear(int features, int outputs, uint32_t seed) {
  Random random(seed);
  Linear linear;
  linear.in_features = features;
  linear.out_features = outputs;
  linear.weight.resize(static_cast<size_t>(features) * outputs);
  for (float& code : linear.weight) {
    code = std::floor(random.Next() * 8.0f);  // [-8, 7]
  }
  linear.scales.resize(outputs);
  for (int o = 0; o < outputs; ++o) {
    linear.scales[o] = 0.015625f * static_cast<float>(1 + o % 5);
  }
  return linear;
}

void SetRotation(Linear* linear, int d, bool with_m) {
  linear->d = d;
  linear->m = linear->in_features / d;
  linear->rot_d = Planes(d);
  if (with_m) {
    linear->rot_m = Planes(linear->m);
  }
}

// Whether two results differ by more than rounding.
bool Differ(const std::vector<float>& a, const std::vector<float>& b) {
  double largest = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    largest = std::max(largest, std::fabs(static_cast<double>(a[i]) - b[i]));
  }
  return largest > 1e-3;
}

MATCHER_P(Near, tolerance, "") {
  return std::fabs(std::get<0>(arg) - std::get<1>(arg)) <= tolerance;
}

TEST(RotatedLinearReferenceTest, RoundsTiesToEven) {
  EXPECT_EQ(RoundHalfToEven(0.5f), 0.0f);
  EXPECT_EQ(RoundHalfToEven(1.5f), 2.0f);
  EXPECT_EQ(RoundHalfToEven(2.5f), 2.0f);
  EXPECT_EQ(RoundHalfToEven(-0.5f), 0.0f);
  EXPECT_EQ(RoundHalfToEven(-1.5f), -2.0f);
  EXPECT_EQ(RoundHalfToEven(-2.5f), -2.0f);
  EXPECT_EQ(RoundHalfToEven(-127.5f), -128.0f);
  EXPECT_EQ(RoundHalfToEven(-126.5f), -126.0f);
  EXPECT_EQ(RoundHalfToEven(2.4f), 2.0f);
  EXPECT_EQ(RoundHalfToEven(2.6f), 3.0f);
  EXPECT_EQ(RoundHalfToEven(-2.4f), -2.0f);
  EXPECT_EQ(RoundHalfToEven(-2.6f), -3.0f);
  EXPECT_EQ(RoundHalfToEven(7.0f), 7.0f);
}

TEST(RotatedLinearReferenceTest, ReadsHalfFloats) {
  EXPECT_EQ(HalfToFloat(0x0000), 0.0f);
  EXPECT_EQ(HalfToFloat(0x3c00), 1.0f);
  EXPECT_EQ(HalfToFloat(0x3800), 0.5f);
  EXPECT_EQ(HalfToFloat(0xc000), -2.0f);
  EXPECT_EQ(HalfToFloat(0x3e00), 1.5f);
  EXPECT_EQ(HalfToFloat(0x7bff), 65504.0f);
  EXPECT_EQ(HalfToFloat(0x0001), std::ldexp(1.0f, -24));
  EXPECT_TRUE(std::isinf(HalfToFloat(0x7c00)));
  EXPECT_TRUE(std::isnan(HalfToFloat(0x7e00)));
}

TEST(RotatedLinearReferenceTest, UnpacksCodesFromTheLowBits) {
  const uint8_t int8[] = {0x80, 0xff, 0x00, 0x7f};
  EXPECT_THAT(UnpackCodes(int8, 4, 8), ElementsAre(-128, -1, 0, 127));
  // The low nibble is the first code.
  const uint8_t int4[] = {0x8f, 0x70, 0x01};
  EXPECT_THAT(UnpackCodes(int4, 5, 4), ElementsAre(-1, -8, 0, 7, 1));
  // 0b11'10'01'00: the codes 0, 1, -2, -1; then 0b01 alone.
  const uint8_t int2[] = {0xe4, 0x01};
  EXPECT_THAT(UnpackCodes(int2, 5, 2), ElementsAre(0, 1, -2, -1, 1));
}

TEST(RotatedLinearReferenceTest, DequantizesFactorsWithZeroPoints) {
  const std::vector<float> codes = {-128, 0, 127, 5, -3, 1};
  // A scale and a zero point per row.
  EXPECT_THAT(Dequantize(codes, 2, 3, {0.5f, 0.25f}, {-128, 1}),
              ElementsAre(0.0f, 64.0f, 127.5f, 1.0f, -1.0f, 0.0f));
  // One of each for the tensor.
  EXPECT_THAT(Dequantize(codes, 2, 3, {2.0f}, {3}),
              ElementsAre(-262.0f, -6.0f, 248.0f, 4.0f, -12.0f, -4.0f));
  // No zero points: zeros.
  EXPECT_THAT(Dequantize(codes, 2, 3, {1.0f, 2.0f}, {}),
              ElementsAre(-128.0f, 0.0f, 127.0f, 10.0f, -6.0f, 2.0f));
}

TEST(RotatedLinearReferenceTest, QuantizesARowOfZerosToZeros) {
  const float row[] = {0.0f, 0.0f, 0.0f};
  const DynamicInt8 q = QuantizeDynamicInt8(row, 3);
  EXPECT_EQ(q.scale, 0.0f);
  EXPECT_THAT(q.integers, ElementsAre(0.0f, 0.0f, 0.0f));
}

TEST(RotatedLinearReferenceTest, QuantizesAPositiveRowFromZero) {
  // The range [0, 127.5]: a step of 0.5, and 0 at the code -128.
  const float row[] = {0.0f, 0.5f, 1.0f, 127.5f, 64.0f};
  const DynamicInt8 q = QuantizeDynamicInt8(row, 5);
  EXPECT_EQ(q.scale, 0.5f);
  EXPECT_EQ(q.zero_point, -128.0f);
  EXPECT_THAT(q.integers, ElementsAre(0.0f, 1.0f, 2.0f, 255.0f, 128.0f));
}

TEST(RotatedLinearReferenceTest, QuantizesANegativeRowUpToZero) {
  // The range [-127.5, 0]: 0 at the code 127.
  const float row[] = {-127.5f, -1.0f, -0.5f};
  const DynamicInt8 q = QuantizeDynamicInt8(row, 3);
  EXPECT_EQ(q.scale, 0.5f);
  EXPECT_EQ(q.zero_point, 127.0f);
  EXPECT_THAT(q.integers, ElementsAre(-255.0f, -2.0f, -1.0f));
}

TEST(RotatedLinearReferenceTest, QuantizesARowAroundZero) {
  // The range [-64, 63.5]: a step of 0.5, and 0 at the code 0.
  const float row[] = {-64.0f, 63.5f, 0.0f, 0.5f, -0.5f, 10.0f};
  const DynamicInt8 q = QuantizeDynamicInt8(row, 6);
  EXPECT_EQ(q.scale, 0.5f);
  EXPECT_EQ(q.zero_point, 0.0f);
  EXPECT_THAT(q.integers,
              ElementsAre(-128.0f, 127.0f, 0.0f, 1.0f, -1.0f, 20.0f));
}

TEST(RotatedLinearReferenceTest, AnOutlierTakesTheResolutionOfTheRow) {
  // The range [-1, 100]: a step of 101 / 255, about 0.4. The zero point is
  // round(-128 + 255 / 101) = -125, and the small values collapse.
  const float row[] = {-1.0f, 0.25f, 0.5f, 100.0f, 0.0f};
  const DynamicInt8 q = QuantizeDynamicInt8(row, 5);
  EXPECT_FLOAT_EQ(q.scale, 101.0f / 255.0f);
  EXPECT_EQ(q.zero_point, -125.0f);
  EXPECT_THAT(q.integers, ElementsAre(-3.0f, 1.0f, 1.0f, 252.0f, 0.0f));
}

TEST(RotatedLinearReferenceTest, ATieGoesToTheEvenCode) {
  // A step of 0.5: 0.25 and 0.75 are halfway between two codes.
  const float row[] = {0.0f, 0.25f, 0.75f, 127.5f};
  const DynamicInt8 q = QuantizeDynamicInt8(row, 4);
  EXPECT_EQ(q.zero_point, -128.0f);
  // -127.5 rounds to -128 and -126.5 to -126. (Away from zero they would be
  // -128 and -127: the integers 0 and 1.)
  EXPECT_THAT(q.integers, ElementsAre(0.0f, 0.0f, 2.0f, 255.0f));
}

TEST(RotatedLinearReferenceTest, StaticInt8SaturatesAtBothEnds) {
  EXPECT_EQ(QuantizeStaticInt8(1000.0f, 0.5f), 127.0f);
  EXPECT_EQ(QuantizeStaticInt8(63.5f, 0.5f), 127.0f);
  EXPECT_EQ(QuantizeStaticInt8(63.75f, 0.5f), 127.0f);
  EXPECT_EQ(QuantizeStaticInt8(-1000.0f, 0.5f), -128.0f);
  EXPECT_EQ(QuantizeStaticInt8(-64.0f, 0.5f), -128.0f);
  EXPECT_EQ(QuantizeStaticInt8(-64.5f, 0.5f), -128.0f);
  EXPECT_EQ(QuantizeStaticInt8(0.75f, 0.5f), 2.0f);
  EXPECT_EQ(QuantizeStaticInt8(0.25f, 0.5f), 0.0f);
  EXPECT_EQ(QuantizeStaticInt8(-3.0f, 0.5f), -6.0f);
}

TEST(RotatedLinearReferenceTest, TheTestRotationsAreNotSymmetric) {
  for (const int n : {2, 3, 4, 8, 16}) {
    EXPECT_FALSE(IsSymmetric(Shift(n), n)) << n;
    EXPECT_FALSE(IsSymmetric(Planes(n), n)) << n;
    // And they are rotations: R R^T is the identity.
    for (const auto& rotation : {Shift(n), Planes(n)}) {
      for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
          double dot = 0.0;
          for (int k = 0; k < n; ++k) {
            dot +=
                static_cast<double>(rotation[r * n + k]) * rotation[c * n + k];
          }
          EXPECT_NEAR(dot, r == c ? 1.0 : 0.0, 1e-6) << n;
        }
      }
    }
  }
}

TEST(RotatedLinearReferenceTest, RotatesAlongDThenAlongM) {
  // Two rows of x, each [m = 2, d = 3].
  const std::vector<float> x = {1, 2, 3, 4,  5,  6,  //
                                7, 8, 9, 10, 11, 12};
  Linear linear;
  linear.in_features = 6;
  linear.d = 3;
  linear.m = 2;
  linear.rot_d = Shift(3);
  // Rd alone, on each block of 3: (Rd v) = (v1, v2, -v0).
  EXPECT_THAT(Rotate(linear, x, 2), ElementsAre(2, 3, -1, 5, 6, -4,  //
                                                8, 9, -7, 11, 12, -10));
  // Then Rm on the two blocks of a row: (Rm B) = (B1, -B0).
  linear.rot_m = Shift(2);
  EXPECT_THAT(Rotate(linear, x, 2), ElementsAre(5, 6, -4, -2, -3, 1,  //
                                                11, 12, -10, -8, -9, 7));

  // The transposed factors are other rotations: (Rd^T v) = (-v2, v0, v1) and
  // (Rm^T B) = (-B1, B0).
  Linear d_transposed = linear;
  d_transposed.rot_d = Transposed(linear.rot_d, 3);
  EXPECT_THAT(Rotate(d_transposed, x, 2), ElementsAre(-6, 4, 5, 3, -1, -2,  //
                                                      -12, 10, 11, 9, -7, -8));
  Linear m_transposed = linear;
  m_transposed.rot_m = Transposed(linear.rot_m, 2);
  EXPECT_THAT(Rotate(m_transposed, x, 2), ElementsAre(-5, -6, 4, 2, 3, -1,  //
                                                      -11, -12, 10, 8, 9, -7));
}

TEST(RotatedLinearReferenceTest, TheTwoStagesAreTheKroneckerProduct) {
  for (const bool with_m : {false, true}) {
    for (const auto [d, m] :
         {std::pair<int, int>{8, 4}, {16, 2}, {4, 16}, {32, 1}, {1, 32}}) {
      if (d == 1 && !with_m) continue;
      Linear linear = Int4Linear(d * m, 12, 3);
      SetRotation(&linear, d, with_m);
      const int rows = 3;
      const std::vector<float> x = Random(11).Values(rows * d * m);
      const std::vector<float> stepwise = Evaluate(linear, x, rows);
      EXPECT_THAT(stepwise,
                  Pointwise(Near(1e-4), EvaluateDense(linear, x, rows)))
          << d << "x" << m << " " << with_m;

      // Control: with a factor transposed the result is another.
      if (d > 1) {
        Linear other = linear;
        other.rot_d = Transposed(linear.rot_d, d);
        EXPECT_TRUE(Differ(Evaluate(other, x, rows), stepwise)) << d;
        EXPECT_THAT(Evaluate(other, x, rows),
                    Pointwise(Near(1e-4), EvaluateDense(other, x, rows)));
      }
      if (with_m && m > 1) {
        Linear other = linear;
        other.rot_m = Transposed(linear.rot_m, m);
        EXPECT_TRUE(Differ(Evaluate(other, x, rows), stepwise)) << m;
        EXPECT_THAT(Evaluate(other, x, rows),
                    Pointwise(Near(1e-4), EvaluateDense(other, x, rows)));
      }
    }
  }
}

TEST(RotatedLinearReferenceTest, WithoutAnActQuantTheFormsAreOne) {
  Linear linear = Int4Linear(32, 8, 5);
  SetRotation(&linear, 8, /*with_m=*/true);
  const std::vector<float> x = Random(2).Values(2 * 32);
  const std::vector<float> y = Evaluate(linear, x, 2, Form::kSpec);
  EXPECT_EQ(Evaluate(linear, x, 2, Form::kReference), y);
  EXPECT_EQ(Evaluate(linear, x, 2, Form::kFloat), y);
}

TEST(RotatedLinearReferenceTest, TheProductOfIntegersIsTheProductOfValues) {
  // dynamic_int8: scale * sum((q - zp) * code * s) is the product of the
  // dequantized activations scale * (q - zp) with the weight code * s.
  Linear linear = Int4Linear(32, 8, 7);
  linear.act_quant = ActQuant::kDynamicInt8;
  const int rows = 4;
  const std::vector<float> x = Random(9).Values(rows * 32, 3.0f);
  std::vector<float> dequantized(x.size());
  for (int r = 0; r < rows; ++r) {
    const DynamicInt8 q = QuantizeDynamicInt8(x.data() + r * 32, 32);
    for (int k = 0; k < 32; ++k) {
      dequantized[r * 32 + k] = q.scale * q.integers[k];
    }
  }
  Linear plain = linear;
  plain.act_quant = ActQuant::kNone;
  const std::vector<float> y = Evaluate(linear, x, rows);
  EXPECT_THAT(y, Pointwise(Near(1e-4), Evaluate(plain, dequantized, rows)));
  // The quantization is not the identity.
  EXPECT_TRUE(Differ(y, Evaluate(plain, x, rows)));
  // The float form is the composite without it.
  EXPECT_EQ(Evaluate(linear, x, rows, Form::kFloat), Evaluate(plain, x, rows));
}

TEST(RotatedLinearReferenceTest, DynamicInt8IsExactOnItsGrid) {
  // Rows on a grid of 0.5 over [-64, 63.5] quantize to themselves, so the
  // product is that of the values: 0.5 * sum(integer * code * s).
  Linear linear;
  linear.in_features = 4;
  linear.out_features = 2;
  linear.weight = {1, -2, 3, 0, -8, 7, 1, 1};
  linear.scales = {0.25f, 0.5f};
  linear.act_quant = ActQuant::kDynamicInt8;
  const std::vector<float> x = {-64.0f, 63.5f,  1.5f, -0.5f,  //
                                0.0f,   127.5f, 0.5f, 2.0f};
  // Row 0: integers (-128, 127, 3, -1). Row 1: (0, 255, 1, 4).
  EXPECT_THAT(
      Evaluate(linear, x, 2),
      ElementsAre(0.5f * 0.25f * (-128 - 254 + 9),
                  0.5f * 0.5f * (1024 + 889 + 3 - 1), 0.5f * 0.25f * (-510 + 3),
                  0.5f * 0.5f * (1785 + 1 + 4)));
  // Off the grid the float form differs: 0.3 quantizes to 0.5.
  std::vector<float> off = x;
  off[2] = 0.3f;
  EXPECT_EQ(Evaluate(linear, off, 2)[0], 0.5f * 0.25f * (-128 - 254 + 3));
  EXPECT_FLOAT_EQ(Evaluate(linear, off, 2, Form::kFloat)[0],
                  0.25f * (-64.0f - 127.0f + 0.9f));
}

TEST(RotatedLinearReferenceTest, StaticInt8QuantizesWithItsScale) {
  Linear linear;
  linear.in_features = 3;
  linear.out_features = 1;
  linear.weight = {1, 1, 1};
  linear.scales = {1.0f};
  linear.act_quant = ActQuant::kStaticInt8;
  linear.in_scale = 0.5f;
  // 0.3 -> 1 -> 0.5; 100 -> 127 -> 63.5; -0.75 -> -2 (the even code) -> -1.
  EXPECT_THAT(Evaluate(linear, {0.3f, 100.0f, -0.75f}, 1),
              ElementsAre(0.5f * (1 + 127 - 2)));
  // The form of dynamic_int8 does not change it.
  EXPECT_THAT(Evaluate(linear, {0.3f, 100.0f, -0.75f}, 1, Form::kFloat),
              ElementsAre(63.0f));
  EXPECT_THAT(Evaluate(linear, {0.3f, 100.0f, -0.75f}, 1, Form::kReference),
              ElementsAre(63.0f));
}

TEST(RotatedLinearReferenceTest, ACenteredWeightAddsHalfAScaleTimesTheSum) {
  // INT2 codes (-2, -1, 0, 1) stand for (-1.5, -0.5, 0.5, 1.5) * 0.5.
  Linear linear;
  linear.in_features = 4;
  linear.out_features = 1;
  linear.weight = {-2, -1, 0, 1};
  linear.scales = {0.5f};
  const std::vector<float> x = {1, 2, 3, 4};
  EXPECT_THAT(Evaluate(linear, x, 1), ElementsAre(0.0f));
  linear.centered = true;
  // 0.5 * (-1.5 - 1 + 1.5 + 6), or the product above plus 0.5 * 0.5 * 10.
  EXPECT_THAT(Evaluate(linear, x, 1), ElementsAre(2.5f));
  EXPECT_THAT(EvaluateDense(linear, x, 1), ElementsAre(2.5f));
}

TEST(RotatedLinearReferenceTest, TheCenteredTermSumsTheFloatActivations) {
  // With quantized activations the product reads the integers and the term
  // the float values, as the decomposition computes them.
  Linear linear;
  linear.in_features = 4;
  linear.out_features = 1;
  linear.weight = {1, 1, 1, 1};
  linear.scales = {0.5f};
  linear.centered = true;
  linear.act_quant = ActQuant::kDynamicInt8;
  // A step of 0.5 from 0: 0.3 quantizes to 0.5, the others to themselves.
  const std::vector<float> x = {0.3f, 127.5f, 1.0f, 0.0f};
  // Product: 0.5 (scale) * 0.5 (s) * (1 + 255 + 2 + 0). Term: 0.25 * 128.8.
  EXPECT_FLOAT_EQ(Evaluate(linear, x, 1)[0], 0.25f * 258.0f + 0.25f * 128.8f);
  EXPECT_FLOAT_EQ(Evaluate(linear, x, 1, Form::kFloat)[0],
                  0.5f * 128.8f + 0.25f * 128.8f);
}

TEST(RotatedLinearReferenceTest, ACenteredRotatedLinearIsTheDenseOne) {
  Random random(21);
  Linear linear;
  linear.in_features = 32;
  linear.out_features = 6;
  linear.weight.resize(32 * 6);
  for (float& code : linear.weight) {
    code = std::floor(random.Next() * 2.0f);  // [-2, 1]
  }
  linear.scales = {0.5f, 0.25f, 1.0f, 0.125f, 2.0f, 0.75f};
  linear.centered = true;
  SetRotation(&linear, 8, /*with_m=*/true);
  const std::vector<float> x = random.Values(5 * 32);
  EXPECT_THAT(Evaluate(linear, x, 5),
              Pointwise(Near(1e-4), EvaluateDense(linear, x, 5)));
  Linear symmetric = linear;
  symmetric.centered = false;
  EXPECT_TRUE(Differ(Evaluate(linear, x, 5), Evaluate(symmetric, x, 5)));
}

TEST(RotatedLinearReferenceTest, ScalesMayBePerBlockOfColumns) {
  Linear linear;
  linear.in_features = 4;
  linear.out_features = 2;
  linear.weight = {1, 2, 3, 4, -1, -2, -3, -4};
  // A scale per row and block of 2 columns.
  linear.scale_block = 2;
  linear.scales = {0.5f, 2.0f, 1.0f, 0.25f};
  EXPECT_THAT(Evaluate(linear, {1, 1, 1, 1}, 1),
              ElementsAre(0.5f * 3 + 2.0f * 7, -1.0f * 3 - 0.25f * 7));
  EXPECT_THAT(EvaluateDense(linear, {1, 1, 1, 1}, 1),
              ElementsAre(15.5f, -4.75f));
}

TEST(RotatedLinearReferenceTest, AddsTheBiasAndQuantizesTheResult) {
  Linear linear;
  linear.in_features = 2;
  linear.out_features = 3;
  linear.weight = {1, 0, 0, 1, 1, 1};
  linear.scales = {1.0f, 1.0f, 1.0f};
  linear.bias = {0.25f, -100.0f, 0.5f};
  const std::vector<float> x = {1.0f, 2.0f};
  EXPECT_THAT(Evaluate(linear, x, 1), ElementsAre(1.25f, -98.0f, 3.5f));
  // Steps of 0.5 in [-64, 63.5]: 1.25 is a tie and goes to the even code 2,
  // -98 saturates.
  linear.out_scale = 0.5f;
  EXPECT_THAT(Evaluate(linear, x, 1), ElementsAre(1.0f, -64.0f, 3.5f));
}

// The reference form is the three hybrid products of the decomposition, one
// after the other: each a dynamic_int8 linear without rotation.
TEST(RotatedLinearReferenceTest, TheReferenceFormIsThreeQuantizingProducts) {
  const int d = 8;
  const int m = 4;
  const int rows = 3;
  Linear linear = Int4Linear(d * m, 6, 13);
  linear.act_quant = ActQuant::kDynamicInt8;
  SetRotation(&linear, d, /*with_m=*/true);
  const std::vector<float> x = Random(4).Values(rows * d * m, 2.0f);

  // A float factor [n, n] as a dynamic_int8 linear.
  const auto product = [](const std::vector<float>& factor, int n) {
    Linear step;
    step.in_features = n;
    step.out_features = n;
    step.weight = factor;
    step.scales.assign(n, 1.0f);
    step.act_quant = ActQuant::kDynamicInt8;
    return step;
  };
  // [rows * m, d] by rot_d.
  const std::vector<float> by_d =
      Evaluate(product(linear.rot_d, d), x, rows * m);
  // [rows, m, d] -> [rows, d, m], by rot_m, and back.
  std::vector<float> columns(by_d.size());
  for (int r = 0; r < rows; ++r) {
    for (int j = 0; j < m; ++j) {
      for (int o = 0; o < d; ++o) {
        columns[(r * d + o) * m + j] = by_d[(r * m + j) * d + o];
      }
    }
  }
  const std::vector<float> by_m =
      Evaluate(product(linear.rot_m, m), columns, rows * d);
  std::vector<float> rotated(by_m.size());
  for (int r = 0; r < rows; ++r) {
    for (int j = 0; j < m; ++j) {
      for (int o = 0; o < d; ++o) {
        rotated[(r * m + j) * d + o] = by_m[(r * d + o) * m + j];
      }
    }
  }
  EXPECT_THAT(Rotate(linear, x, rows, Form::kReference),
              ElementsAreArray(rotated));
  Linear unrotated = linear;
  unrotated.d = 0;
  unrotated.rot_d.clear();
  unrotated.rot_m.clear();
  const std::vector<float> reference =
      Evaluate(linear, x, rows, Form::kReference);
  EXPECT_THAT(reference, ElementsAreArray(Evaluate(unrotated, rotated, rows)));

  // The three forms are three results.
  const std::vector<float> spec = Evaluate(linear, x, rows, Form::kSpec);
  const std::vector<float> real = Evaluate(linear, x, rows, Form::kFloat);
  EXPECT_THAT(reference, Not(ElementsAreArray(spec)));
  EXPECT_THAT(spec, Not(ElementsAreArray(real)));
  // And they are near: the quantization is fine against the values.
  EXPECT_THAT(reference, Pointwise(Near(0.5), real));
  EXPECT_THAT(spec, Pointwise(Near(0.5), real));
  // The spec form rotates in float.
  EXPECT_EQ(Rotate(linear, x, rows, Form::kSpec),
            Rotate(linear, x, rows, Form::kFloat));
}

TEST(RotatedLinearReferenceTest, OneFactorRotatesTheBlocksOnly) {
  Linear linear = Int4Linear(24, 4, 17);
  linear.d = 8;
  linear.m = 3;
  linear.rot_d = Planes(8);
  const std::vector<float> x = Random(6).Values(2 * 24);
  // The same as a second factor that is the identity.
  Linear with_identity = linear;
  with_identity.rot_m = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  EXPECT_EQ(Evaluate(linear, x, 2), Evaluate(with_identity, x, 2));
  EXPECT_THAT(Evaluate(linear, x, 2),
              Pointwise(Near(1e-4), EvaluateDense(linear, x, 2)));
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_reference
