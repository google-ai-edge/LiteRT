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

#include "weight_loader/streaming/packed_expert_codec.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace weight_loader::streaming {
namespace {

using ::testing::ElementsAre;

uint32_t FloatBits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

TEST(PackedExpertCodecTest, TwoBitCodesAreLsbFirst) {
  // 0xE4 = 0b11'10'01'00: columns 0..3 hold 0, 1, 2, 3.
  // 0x1B = 0b00'01'10'11: columns 4..7 hold 3, 2, 1, 0.
  const uint8_t bytes[] = {0xE4, 0x1B};
  std::vector<uint32_t> codes;
  for (size_t c = 0; c < 8; ++c) {
    codes.push_back(UnpackCode(bytes, c, 2));
  }
  EXPECT_THAT(codes, ElementsAre(0, 1, 2, 3, 3, 2, 1, 0));
}

TEST(PackedExpertCodecTest, FourBitCodesAreLsbFirst) {
  // 0x21: column 0 holds 1 (low nibble), column 1 holds 2.
  const uint8_t bytes[] = {0x21, 0xF0, 0x8A};
  std::vector<uint32_t> codes;
  for (size_t c = 0; c < 6; ++c) {
    codes.push_back(UnpackCode(bytes, c, 4));
  }
  EXPECT_THAT(codes, ElementsAre(1, 2, 0, 15, 10, 8));
}

TEST(PackedExpertCodecTest, PackCodeIsTheInverseOfUnpackCode) {
  for (const uint32_t bits : {2u, 4u}) {
    const size_t columns = 64;
    std::vector<uint8_t> bytes(columns * bits / 8, 0xFF);
    std::vector<uint32_t> expected(columns);
    for (size_t c = 0; c < columns; ++c) {
      expected[c] = static_cast<uint32_t>((c * 7 + 3) % (1u << bits));
      PackCode(bytes.data(), c, bits, expected[c]);
    }
    for (size_t c = 0; c < columns; ++c) {
      EXPECT_EQ(UnpackCode(bytes.data(), c, bits), expected[c]) << c;
    }
    // Rewriting one column leaves its neighbors alone, and only the low bits
    // of a code are stored.
    PackCode(bytes.data(), 5, bits, 0xFFFFFFF0u | 1u);
    EXPECT_EQ(UnpackCode(bytes.data(), 4, bits), expected[4]);
    EXPECT_EQ(UnpackCode(bytes.data(), 5, bits), 1u);
    EXPECT_EQ(UnpackCode(bytes.data(), 6, bits), expected[6]);
  }
  uint8_t byte = 0;
  PackCode(&byte, 0, 2, 0);
  PackCode(&byte, 1, 2, 1);
  PackCode(&byte, 2, 2, 2);
  PackCode(&byte, 3, 2, 3);
  EXPECT_EQ(byte, 0xE4);
  byte = 0;
  PackCode(&byte, 0, 4, 1);
  PackCode(&byte, 1, 4, 2);
  EXPECT_EQ(byte, 0x21);
}

TEST(PackedExpertCodecTest, Fp16KnownValues) {
  EXPECT_EQ(Fp16ToFloat(0x0000), 0.0f);
  EXPECT_EQ(FloatBits(Fp16ToFloat(0x8000)), 0x80000000u);  // -0
  EXPECT_EQ(Fp16ToFloat(0x3C00), 1.0f);
  EXPECT_EQ(Fp16ToFloat(0xBC00), -1.0f);
  EXPECT_EQ(Fp16ToFloat(0x4000), 2.0f);
  EXPECT_EQ(Fp16ToFloat(0x3800), 0.5f);
  EXPECT_EQ(Fp16ToFloat(0x3E00), 1.5f);
  EXPECT_EQ(Fp16ToFloat(0x3555), 0.333251953125f);
  EXPECT_EQ(Fp16ToFloat(0x7BFF), 65504.0f);                 // largest
  EXPECT_EQ(Fp16ToFloat(0x0400), 6.103515625e-05f);         // smallest normal
  EXPECT_EQ(Fp16ToFloat(0x0001), 5.9604644775390625e-08f);  // 2^-24
  EXPECT_EQ(Fp16ToFloat(0x03FF), 1023.0f * 5.9604644775390625e-08f);
  EXPECT_EQ(Fp16ToFloat(0x7C00), std::numeric_limits<float>::infinity());
  EXPECT_EQ(Fp16ToFloat(0xFC00), -std::numeric_limits<float>::infinity());
  EXPECT_TRUE(std::isnan(Fp16ToFloat(0x7E00)));
  EXPECT_TRUE(std::isnan(Fp16ToFloat(0xFC01)));
}

TEST(PackedExpertCodecTest, Fp16RoundTripsEveryValue) {
  for (uint32_t h = 0; h <= 0xFFFF; ++h) {
    const float value = Fp16ToFloat(static_cast<uint16_t>(h));
    // Independent of the implementation: value == mantissa * 2^exponent.
    const uint32_t exponent = (h >> 10) & 0x1F;
    const uint32_t mantissa = h & 0x3FF;
    if (exponent == 31) {
      EXPECT_EQ(std::isnan(value), mantissa != 0) << h;
      EXPECT_EQ(std::isinf(value), mantissa == 0) << h;
      if (mantissa != 0) {
        continue;  // A NaN stays a NaN; its payload is not compared.
      }
    } else {
      const double magnitude =
          exponent == 0 ? std::ldexp(static_cast<double>(mantissa), -24)
                        : std::ldexp(static_cast<double>(mantissa + 1024),
                                     static_cast<int>(exponent) - 25);
      const double expected = (h & 0x8000) != 0 ? -magnitude : magnitude;
      ASSERT_EQ(static_cast<double>(value), expected) << h;
    }
    ASSERT_EQ(FloatToFp16(value), h) << h;
  }
}

TEST(PackedExpertCodecTest, FloatToFp16RoundsToNearestEven) {
  EXPECT_EQ(FloatToFp16(1.0f), 0x3C00);
  EXPECT_EQ(FloatToFp16(-2.0f), 0xC000);
  // 1 + 2^-11 is halfway between 0x3C00 and 0x3C01: ties go to even.
  EXPECT_EQ(FloatToFp16(1.0f + 0x1p-11f), 0x3C00);
  EXPECT_EQ(FloatToFp16(1.0f + 0x1p-11f + 0x1p-20f), 0x3C01);
  // 1 + 3 * 2^-11 is halfway between 0x3C01 and 0x3C02.
  EXPECT_EQ(FloatToFp16(1.0f + 3 * 0x1p-11f), 0x3C02);
  // A carry out of the mantissa bumps the exponent.
  EXPECT_EQ(FloatToFp16(2.0f - 0x1p-12f), 0x4000);
  // Overflow.
  EXPECT_EQ(FloatToFp16(65504.0f), 0x7BFF);
  EXPECT_EQ(FloatToFp16(65520.0f), 0x7C00);  // halfway: rounds to infinity
  EXPECT_EQ(FloatToFp16(65519.0f), 0x7BFF);
  EXPECT_EQ(FloatToFp16(1e9f), 0x7C00);
  EXPECT_EQ(FloatToFp16(-1e9f), 0xFC00);
  EXPECT_EQ(FloatToFp16(std::numeric_limits<float>::infinity()), 0x7C00);
  // Underflow.
  EXPECT_EQ(FloatToFp16(0x1p-24f), 0x0001);
  EXPECT_EQ(FloatToFp16(0x1p-25f), 0x0000);  // halfway to the smallest: even
  EXPECT_EQ(FloatToFp16(0x1p-25f + 0x1p-40f), 0x0001);
  EXPECT_EQ(FloatToFp16(0x1p-30f), 0x0000);
  EXPECT_EQ(FloatToFp16(-0x1p-30f), 0x8000);
  EXPECT_EQ(FloatToFp16(1e-40f), 0x0000);  // a float subnormal
  EXPECT_EQ(FloatToFp16(0.0f), 0x0000);
  EXPECT_EQ(FloatToFp16(-0.0f), 0x8000);
  // The largest binary16 subnormal, and halfway to the smallest normal.
  EXPECT_EQ(FloatToFp16(1023.0f * 0x1p-24f), 0x03FF);
  EXPECT_EQ(FloatToFp16(1023.5f * 0x1p-24f), 0x0400);
  const uint16_t nan = FloatToFp16(std::numeric_limits<float>::quiet_NaN());
  EXPECT_EQ(nan & 0x7C00, 0x7C00);
  EXPECT_NE(nan & 0x03FF, 0);
}

TEST(PackedExpertCodecTest, LittleEndianLoadsAndStores) {
  const uint8_t bytes[] = {0x00, 0x3C, 0x00, 0x40, 0x55, 0x35};
  EXPECT_EQ(LoadLittleEndian16(bytes), 0x3C00);
  EXPECT_EQ(LoadLittleEndian16(bytes + 1), 0x003C);  // unaligned
  EXPECT_EQ(LoadFp16Scale(bytes, 0), 1.0f);
  EXPECT_EQ(LoadFp16Scale(bytes, 1), 2.0f);
  EXPECT_EQ(LoadFp16Scale(bytes, 2), 0.333251953125f);
  uint8_t out[2] = {0, 0};
  StoreLittleEndian16(out, 0xBC00);
  EXPECT_THAT(out, ElementsAre(0x00, 0xBC));
}

TEST(PackedExpertCodecTest, DequantizeRowSubtractsTheZeroPointAndScales) {
  // 2 bits, zero point 1.5: codes 0..3 are -1.5, -0.5, 0.5, 1.5.
  const uint8_t two_bit[] = {0xE4, 0x1B, 0xE4};
  std::vector<float> out(12, -100.0f);
  DequantizeRow(two_bit, 12, 2, 1.5f, 2.0f, out.data());
  EXPECT_THAT(out, ElementsAre(-3.0f, -1.0f, 1.0f, 3.0f, 3.0f, 1.0f, -1.0f,
                               -3.0f, -3.0f, -1.0f, 1.0f, 3.0f));
  // 2 bits, zero point 2: codes 0..3 are -2, -1, 0, 1.
  DequantizeRow(two_bit, 4, 2, 2.0f, 0.5f, out.data());
  EXPECT_THAT(std::vector<float>(out.begin(), out.begin() + 4),
              ElementsAre(-1.0f, -0.5f, 0.0f, 0.5f));
  // 4 bits, zero point 8.
  const uint8_t four_bit[] = {0x80, 0xF7};
  std::vector<float> wide(4);
  DequantizeRow(four_bit, 4, 4, 8.0f, 0.25f, wide.data());
  EXPECT_THAT(wide, ElementsAre(-2.0f, 0.0f, -0.25f, 1.75f));
  // Each column agrees with UnpackCode.
  std::vector<uint8_t> row(16);
  for (size_t i = 0; i < row.size(); ++i) {
    row[i] = static_cast<uint8_t>(i * 37 + 11);
  }
  for (const uint32_t bits : {2u, 4u}) {
    const size_t columns = row.size() * 8 / bits;
    std::vector<float> decoded(columns);
    DequantizeRow(row.data(), columns, bits, 1.25f, 3.0f, decoded.data());
    for (size_t c = 0; c < columns; ++c) {
      EXPECT_EQ(
          decoded[c],
          (static_cast<float>(UnpackCode(row.data(), c, bits)) - 1.25f) * 3.0f)
          << bits << " " << c;
    }
  }
}

}  // namespace
}  // namespace weight_loader::streaming
