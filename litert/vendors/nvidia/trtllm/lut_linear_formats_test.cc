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

#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#include <gtest/gtest.h>

namespace litert::nvidia::lut {
namespace {

TEST(LutLinearFormatsTest, E2m1TableIsTheSixteenValues) {
  constexpr float kExpected[] = {0,    0.5f,  1,  1.5f,  2,  3,  4,  6,
                                 -0.f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  const auto tables =
      MakeLutTables(LutCodeFormat::kE2m1, LutScaleFormat::kE4m3);

  for (int c = 0; c < 16; ++c) {
    EXPECT_EQ(tables.code[c], kExpected[c]) << c;
  }
  EXPECT_FALSE(std::signbit(tables.code[0]));
  EXPECT_TRUE(std::signbit(tables.code[8]));
}

TEST(LutLinearFormatsTest, E4m3TableMatchesIeeeDecode) {
  const auto fp8 = MakeLutTables(LutCodeFormat::kE4m3, LutScaleFormat::kNone);
  const auto fp4 = MakeLutTables(LutCodeFormat::kE2m1, LutScaleFormat::kE4m3);

  for (int c = 0; c < 256; ++c) {
    SCOPED_TRACE(c);
    if (c == 0x7f || c == 0xff) {
      EXPECT_TRUE(std::isnan(fp8.code[c]));
      EXPECT_TRUE(std::isnan(fp4.scale[c]));
      continue;
    }
    const double fraction = (c % 8) / 8.0;
    const int exponent = (c % 128) / 8;
    const double magnitude = exponent == 0
                                 ? fraction / 64.0
                                 : std::ldexp(1.0 + fraction, exponent - 7);
    const double expected = c >= 128 ? -magnitude : magnitude;
    EXPECT_EQ(fp8.code[c], expected);
    EXPECT_EQ(fp4.scale[c], expected);
    EXPECT_EQ(std::signbit(fp8.code[c]), c >= 128);
    EXPECT_EQ(std::signbit(fp4.scale[c]), c >= 128);
  }
}

TEST(LutLinearFormatsTest, Ue8m0TableIsPowersOfTwo) {
  const auto fp4 = MakeLutTables(LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0);
  const auto fp8 = MakeLutTables(LutCodeFormat::kE4m3, LutScaleFormat::kUe8m0);

  for (int c = 0; c < 255; ++c) {
    EXPECT_EQ(fp4.scale[c], std::ldexp(1.0, c - 127)) << c;
    EXPECT_EQ(fp8.scale[c], std::ldexp(1.0, c - 127)) << c;
  }
  EXPECT_TRUE(std::isnan(fp4.scale[255]));
  EXPECT_TRUE(std::isnan(fp8.scale[255]));
}

// Truncation to BF16 is lossless iff all discarded bits are zero.
float ThroughBf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits &= 0xffff0000u;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

TEST(LutLinearFormatsTest, EveryValidProductIsExactInBf16) {
  struct Format {
    LutCodeFormat code;
    LutScaleFormat scale;
    int codes;
    int scales;
  };
  constexpr Format kFormats[] = {
      {LutCodeFormat::kE2m1, LutScaleFormat::kE4m3, 16, 256},
      {LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0, 16, 256},
      {LutCodeFormat::kE4m3, LutScaleFormat::kUe8m0, 256, 256},
      {LutCodeFormat::kE4m3, LutScaleFormat::kNone, 256, 1},
  };
  for (const Format& format : kFormats) {
    SCOPED_TRACE(static_cast<int>(format.code));
    SCOPED_TRACE(static_cast<int>(format.scale));
    const auto tables = MakeLutTables(format.code, format.scale);
    for (int s = 0; s < format.scales; ++s) {
      if (!LutScaleCodeIsValid(format.code, format.scale, s)) continue;
      SCOPED_TRACE(s);
      const float scale = tables.scale[s];
      if (format.scale == LutScaleFormat::kNone) {
        EXPECT_EQ(scale, 1.0f);
      }
      for (int c = 0; c < format.codes; ++c) {
        if (c == 0x7f || c == 0xff) continue;  // Reserved E4M3 codes.
        const double exact = static_cast<double>(tables.code[c]) * scale;
        const float product = tables.code[c] * scale;
        EXPECT_TRUE(product == 0 || std::isnormal(product)) << c;
        EXPECT_EQ(ThroughBf16(product), exact) << c;
      }
    }
  }
}

TEST(LutLinearFormatsTest, ScaleCodeWindowRejectsOverflowAndNan) {
  for (int s = 0; s < 256; ++s) {
    SCOPED_TRACE(s);
    EXPECT_EQ(LutScaleCodeIsValid(LutCodeFormat::kE2m1, LutScaleFormat::kE4m3,
                                  s),
              s != 0x7f && s != 0xff);
    EXPECT_EQ(LutScaleCodeIsValid(LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0,
                                  s),
              s >= 2 && s <= 252);
    EXPECT_EQ(LutScaleCodeIsValid(LutCodeFormat::kE4m3, LutScaleFormat::kUe8m0,
                                  s),
              s >= 10 && s <= 246);
  }
}

}  // namespace
}  // namespace litert::nvidia::lut
