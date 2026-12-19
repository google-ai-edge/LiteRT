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

#include "litert/vendors/nvidia/trtllm/subbyte_gemm_scale_blocks.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/subbyte_gemm_reference.h"

namespace litert::nvidia::subbyte_gemm {
namespace {

TEST(SubbyteGemmScaleBlocksTest, BlocksAreWholeSegmentsThatDivideTheRow) {
  // Weights [7168, 6144], [6144, 4096], [36864, 6144] and [6144, 18432] with
  // scales per 256 input dims.
  EXPECT_TRUE(ScaleBlocksFit(256, 6144));
  EXPECT_TRUE(ScaleBlocksFit(256, 4096));
  EXPECT_TRUE(ScaleBlocksFit(256, 18432));
  EXPECT_EQ(ScaleBlocks(256, 6144), 24);
  EXPECT_EQ(ScaleBlocks(256, 4096), 16);
  EXPECT_EQ(ScaleBlocks(256, 18432), 72);
  // The blocks of 32 the GEMM always took, and the whole row as one block.
  EXPECT_TRUE(ScaleBlocksFit(32, 2816));
  EXPECT_TRUE(ScaleBlocksFit(32, 704));
  EXPECT_TRUE(ScaleBlocksFit(2816, 2816));
  // Segment counts that are no power of two.
  EXPECT_TRUE(ScaleBlocksFit(96, 2112));
  EXPECT_TRUE(ScaleBlocksFit(352, 704));
  // No block, parts of a segment, and blocks that leave a part of the row.
  EXPECT_FALSE(ScaleBlocksFit(0, 2816));
  EXPECT_FALSE(ScaleBlocksFit(-32, 2816));
  EXPECT_FALSE(ScaleBlocksFit(16, 2816));
  EXPECT_FALSE(ScaleBlocksFit(48, 2880));
  EXPECT_FALSE(ScaleBlocksFit(100, 6400));
  EXPECT_FALSE(ScaleBlocksFit(256, 2112));
  EXPECT_FALSE(ScaleBlocksFit(5632, 2816));
  EXPECT_FALSE(ScaleBlocksFit(256, 0));
}

TEST(SubbyteGemmScaleBlocksTest, ShiftsForPowersOfTwoOnly) {
  EXPECT_EQ(ScaleBlockSegments(32), 1);
  EXPECT_EQ(ScaleBlockSegments(256), 8);
  EXPECT_EQ(ScaleBlockSegments(96), 3);
  EXPECT_EQ(ScaleBlockShift(32), 0);
  EXPECT_EQ(ScaleBlockShift(64), 1);
  EXPECT_EQ(ScaleBlockShift(128), 2);
  EXPECT_EQ(ScaleBlockShift(256), 3);
  EXPECT_EQ(ScaleBlockShift(32768), 10);
  EXPECT_EQ(ScaleBlockShift(96), -1);
  EXPECT_EQ(ScaleBlockShift(160), -1);
  EXPECT_EQ(ScaleBlockShift(352), -1);
  EXPECT_EQ(ScaleBlockShift(0), -1);
  EXPECT_EQ(ScaleBlockShift(16), -1);
}

// The block the kernel reads for a segment is the block of each of the
// segment's input dims, for shifted and divided block sizes alike.
TEST(SubbyteGemmScaleBlocksTest, ASegmentsBlockIsTheBlockOfItsInputDims) {
  struct Layout {
    int32_t scale_block;
    int32_t input_size;
  };
  const Layout layouts[] = {
      {32, 2816},   {64, 2816},   {256, 6144},  {256, 4096},
      {256, 18432}, {96, 2112},   {352, 704},   {160, 3840},
      {1024, 4096}, {2816, 2816}, {4608, 18432},
  };
  for (const Layout& layout : layouts) {
    SCOPED_TRACE(::testing::Message() << "scale_block=" << layout.scale_block
                                      << " input_size=" << layout.input_size);
    ASSERT_TRUE(ScaleBlocksFit(layout.scale_block, layout.input_size));
    const int32_t shift = ScaleBlockShift(layout.scale_block);
    const uint32_t segments =
        static_cast<uint32_t>(ScaleBlockSegments(layout.scale_block));
    const int32_t blocks = ScaleBlocks(layout.scale_block, layout.input_size);
    for (int32_t dim = 0; dim < layout.input_size; ++dim) {
      const uint32_t block = ScaleBlockOfSegment(
          static_cast<uint32_t>(dim / kScaleSegment), shift, segments);
      ASSERT_EQ(block, static_cast<uint32_t>(dim / layout.scale_block))
          << "dim=" << dim;
      ASSERT_LT(block, static_cast<uint32_t>(blocks));
    }
  }
}

// Reading the scales of a row through the segment's block gives the scales
// repeated per 32 input dims: what the GEMM read when a row with scale blocks
// of 256 came to it as eight scales of 32 per block.
TEST(SubbyteGemmScaleBlocksTest, ReadsWhatRepeatedBlockScalesHold) {
  struct Layout {
    int32_t scale_block;
    int32_t input_size;
  };
  const Layout layouts[] = {{64, 6144}, {256, 6144}, {768, 6144}, {96, 2112}};
  for (const Layout& layout : layouts) {
    const int32_t scale_block = layout.scale_block;
    const int32_t input_size = layout.input_size;
    ASSERT_TRUE(ScaleBlocksFit(scale_block, input_size));
    const int32_t blocks = ScaleBlocks(scale_block, input_size);
    std::vector<uint16_t> scales(blocks);
    for (int32_t b = 0; b < blocks; ++b) {
      scales[b] = static_cast<uint16_t>(0x1000 + 37 * b);
    }
    std::vector<uint16_t> repeated;
    for (int32_t b = 0; b < blocks; ++b) {
      repeated.insert(repeated.end(), scale_block / kScaleSegment, scales[b]);
    }
    ASSERT_EQ(repeated.size(),
              static_cast<size_t>(input_size / kScaleSegment));
    for (uint32_t segment = 0; segment < repeated.size(); ++segment) {
      EXPECT_EQ(scales[ScaleBlockOfSegment(
                    segment, ScaleBlockShift(scale_block),
                    static_cast<uint32_t>(ScaleBlockSegments(scale_block)))],
                repeated[segment])
          << "scale_block=" << scale_block << " segment=" << segment;
    }
  }
}

// A value per FP16 bit pattern survives the conversions, so they agree on
// every FP16 value: normal, subnormal, zero of either sign and infinite.
TEST(SubbyteGemmReferenceTest, HalfBitsRoundTripEveryValue) {
  for (uint32_t bits = 0; bits < 0x10000u; ++bits) {
    const uint16_t half = static_cast<uint16_t>(bits);
    const float value = HalfValueOf(half);
    if (std::isnan(value)) {
      EXPECT_EQ(half & 0x7c00, 0x7c00);
      EXPECT_NE(half & 0x03ff, 0);
      continue;
    }
    ASSERT_EQ(HalfBitsOf(value), half) << "bits=" << bits;
  }
}

TEST(SubbyteGemmReferenceTest, HalfBitsRoundToNearestEven) {
  // Halfway between two FP16 values goes to the one with an even mantissa.
  EXPECT_EQ(HalfBitsOf(1.0f + std::ldexp(1.0f, -11)), 0x3c00);
  EXPECT_EQ(HalfBitsOf(1.0f + std::ldexp(3.0f, -11)), 0x3c02);
  EXPECT_EQ(HalfBitsOf(1.0f + std::ldexp(1.0f, -11) + std::ldexp(1.0f, -20)),
            0x3c01);
  EXPECT_EQ(HalfBitsOf(-(1.0f + std::ldexp(3.0f, -11))), 0xbc02);
  // The largest finite value, and from halfway above it infinity.
  EXPECT_EQ(HalfBitsOf(65504.0f), 0x7bff);
  EXPECT_EQ(HalfBitsOf(65519.0f), 0x7bff);
  EXPECT_EQ(HalfBitsOf(65520.0f), 0x7c00);
  EXPECT_EQ(HalfBitsOf(1.0e6f), 0x7c00);
  EXPECT_EQ(HalfBitsOf(-1.0e6f), 0xfc00);
  // Subnormals: steps of 2^-24, half a step and less goes to zero.
  EXPECT_EQ(HalfBitsOf(std::ldexp(1.0f, -24)), 0x0001);
  EXPECT_EQ(HalfBitsOf(std::ldexp(1.0f, -25)), 0x0000);
  EXPECT_EQ(HalfBitsOf(std::ldexp(1.5f, -25)), 0x0001);
  EXPECT_EQ(HalfBitsOf(std::ldexp(3.0f, -25)), 0x0002);
  EXPECT_EQ(HalfBitsOf(-std::ldexp(1.0f, -30)), 0x8000);
  EXPECT_EQ(HalfBitsOf(std::numeric_limits<float>::denorm_min()), 0x0000);
  // Halfway between the largest subnormal and the smallest normal value.
  EXPECT_EQ(HalfBitsOf(std::ldexp(1023.5f, -24)), 0x0400);
  // BF16 keeps the upper half of an FP32 value.
  EXPECT_EQ(Bf16ValueOf(0x3fc0), 1.5f);
  EXPECT_EQ(Bf16ValueOf(0xc000), -2.0f);
}

TEST(SubbyteGemmReferenceTest, ReadsSignedNibblesLowFirst) {
  const uint8_t packed[] = {0x18, 0xf7, 0x80};
  EXPECT_EQ(Int4At(packed, 0), -8);
  EXPECT_EQ(Int4At(packed, 1), 1);
  EXPECT_EQ(Int4At(packed, 2), 7);
  EXPECT_EQ(Int4At(packed, 3), -1);
  EXPECT_EQ(Int4At(packed, 4), 0);
  EXPECT_EQ(Int4At(packed, 5), -8);
}

// The BF16 bits of a value, rounded to nearest even.
uint16_t Bf16BitsOf(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

TEST(SubbyteGemmReferenceTest, ScalesARowsLargestValueBelowOne) {
  std::vector<uint16_t> row = {Bf16BitsOf(0.25f), Bf16BitsOf(-37.5f),
                               Bf16BitsOf(3.0f), Bf16BitsOf(0.0f)};
  std::vector<uint16_t> scaled(row.size());
  // 37.5 = 0.5859375 * 2^6.
  EXPECT_EQ(ScaleRowReference(row.data(), 4, scaled.data()),
            std::ldexp(1.0f, -6));
  EXPECT_EQ(HalfValueOf(scaled[0]), 0.25f / 64);
  EXPECT_EQ(HalfValueOf(scaled[1]), -0.5859375f);
  EXPECT_EQ(HalfValueOf(scaled[2]), 3.0f / 64);
  EXPECT_EQ(HalfValueOf(scaled[3]), 0.0f);
  // A power of two goes to one half; a row of zeros keeps a scale of one.
  row = {Bf16BitsOf(0.125f), Bf16BitsOf(-0.0625f)};
  EXPECT_EQ(ScaleRowReference(row.data(), 2, scaled.data()), 4.0f);
  EXPECT_EQ(HalfValueOf(scaled[0]), 0.5f);
  EXPECT_EQ(HalfValueOf(scaled[1]), -0.25f);
  row = {0, 0};
  EXPECT_EQ(ScaleRowReference(row.data(), 2, scaled.data()), 1.0f);
  EXPECT_EQ(scaled[0], 0);
  // A value 2^-20 of the row's largest is below FP16's normal range: it
  // keeps the bits above 2^-24.
  row = {Bf16BitsOf(0.75f), Bf16BitsOf(std::ldexp(0.75f, -20))};
  EXPECT_EQ(ScaleRowReference(row.data(), 2, scaled.data()), 1.0f);
  EXPECT_EQ(scaled[1], HalfBitsOf(std::ldexp(0.75f, -20)));
  EXPECT_EQ(HalfValueOf(scaled[1]), std::ldexp(12.0f, -24));
}

// Rows and weights for the references, from a seed.
struct ReferenceRow {
  std::vector<uint16_t> activation;  // BF16
  std::vector<uint8_t> packed;
  std::vector<uint16_t> scales;  // FP16
  std::vector<float> zero_points;
};

ReferenceRow MakeReferenceRow(int input_size, int scale_block, uint32_t seed,
                              float offset) {
  ReferenceRow row;
  uint32_t state = seed;
  const auto next = [&state]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  row.activation.resize(input_size);
  for (uint16_t& value : row.activation) {
    value = Bf16BitsOf(offset + 3.0f * next());
  }
  row.packed.resize(input_size / 2);
  for (uint8_t& byte : row.packed) {
    byte = static_cast<uint8_t>((next() + 1.0f) * 128.0f);
  }
  row.packed[1] = 0x88;  // -8 twice
  const int blocks = ScaleBlocks(scale_block, input_size);
  row.scales.resize(blocks);
  row.zero_points.resize(blocks);
  for (int block = 0; block < blocks; ++block) {
    row.scales[block] = HalfBitsOf(0.002f + 0.004f * std::fabs(next()));
    row.zero_points[block] = -0.25f + 7.75f * next();
  }
  return row;
}

TEST(SubbyteGemmReferenceTest, BlockSumsAddTheValuesOfEachBlock) {
  // Whole numbers of sixteenths add without rounding in any order.
  for (const int scale_block : {32, 96, 256, 3840}) {
    const int input_size = 3840;
    ASSERT_TRUE(ScaleBlocksFit(scale_block, input_size));
    const int blocks = ScaleBlocks(scale_block, input_size);
    std::vector<uint16_t> scaled(input_size);
    std::vector<float> expected(blocks, 0.0f);
    for (int k = 0; k < input_size; ++k) {
      const float value = static_cast<float>((k * 37 + 11) % 31 - 15) / 16.0f;
      scaled[k] = HalfBitsOf(value);
      expected[k / scale_block] += value;
    }
    std::vector<float> sums(blocks, -1.0f);
    BlockSumsReference(scaled.data(), input_size, scale_block, sums.data());
    EXPECT_EQ(sums, expected) << "scale_block=" << scale_block;
  }
  // Any FP16 values: within the rounding of FP32 sums of the true sum.
  const ReferenceRow row = MakeReferenceRow(6144, 256, 99u, 0.0f);
  std::vector<uint16_t> scaled(6144);
  ScaleRowReference(row.activation.data(), 6144, scaled.data());
  std::vector<float> sums(24);
  BlockSumsReference(scaled.data(), 6144, 256, sums.data());
  for (int block = 0; block < 24; ++block) {
    double sum = 0.0;
    double magnitudes = 0.0;
    for (int k = block * 256; k < (block + 1) * 256; ++k) {
      sum += HalfValueOf(scaled[k]);
      magnitudes += std::fabs(HalfValueOf(scaled[k]));
    }
    EXPECT_NEAR(sums[block], sum, 1e-6 * magnitudes) << "block=" << block;
  }
}

// The two terms the launch computes are the product they stand for:
//   sum_k x[k] * (q[k] * s) + sum_b blocksum(x)[b] * -(s[b] * z[b])
//       = sum_k x[k] * s * (q[k] - z),
// with zero points that FP16 does not hold and -8 among the weights. In FP32
// the two terms agree with the sum in double to 1e-6 of the magnitudes
// summed; the zero-point term computed the launch's way (from the block sums
// of the scaled row, then divided by the row's scale) agrees with it too.
TEST(SubbyteGemmReferenceTest, TwoTermsAreTheProductWithZeroPoints) {
  struct Layout {
    int input_size;
    int scale_block;
    float offset;  // the mean of the activations
  };
  const Layout layouts[] = {
      {6144, 256, 0.0f}, {4096, 256, 0.0f}, {18432, 256, 0.0f},
      {6144, 256, 2.0f}, {2112, 96, -1.0f}, {704, 32, 0.5f},
      {704, 704, 0.0f},
  };
  uint32_t seed = 20261219u;
  for (const Layout& layout : layouts) {
    SCOPED_TRACE(::testing::Message() << "input_size=" << layout.input_size
                                      << " scale_block=" << layout.scale_block
                                      << " offset=" << layout.offset);
    const int input_size = layout.input_size;
    const int scale_block = layout.scale_block;
    const int blocks = ScaleBlocks(scale_block, input_size);
    const ReferenceRow row =
        MakeReferenceRow(input_size, scale_block, ++seed, layout.offset);
    int not_fp16 = 0;
    for (const float zero_point : row.zero_points) {
      not_fp16 += HalfValueOf(HalfBitsOf(zero_point)) != zero_point;
    }
    EXPECT_GT(2 * not_fp16, blocks);
    EXPECT_EQ(Int4At(row.packed.data(), 2), -8);

    const double exact = AffineDotReference(
        row.activation.data(), row.packed.data(), row.scales.data(),
        row.zero_points.data(), input_size, scale_block);
    const double products = AffineDotReference(
        row.activation.data(), row.packed.data(), row.scales.data(),
        /*zero_points=*/nullptr, input_size, scale_block);
    const TwoTerms terms = TwoTermReference(
        row.activation.data(), row.packed.data(), row.scales.data(),
        row.zero_points.data(), input_size, scale_block);
    // The magnitudes each sum adds up.
    double product_magnitudes = 0.0;
    double term_magnitudes = 0.0;
    for (int k = 0; k < input_size; ++k) {
      const double x = Bf16ValueOf(row.activation[k]);
      const double scale = HalfValueOf(row.scales[k / scale_block]);
      product_magnitudes += std::fabs(x * scale * Int4At(row.packed.data(), k));
      term_magnitudes +=
          std::fabs(x * scale * row.zero_points[k / scale_block]);
    }
    EXPECT_NEAR(terms.product, products, 1e-6 * product_magnitudes);
    EXPECT_NEAR(terms.zero_point, exact - products, 1e-6 * term_magnitudes);
    EXPECT_NEAR(static_cast<double>(terms.product) + terms.zero_point, exact,
                1e-6 * (product_magnitudes + term_magnitudes));
    // The zero points move the result: the term is no rounding error.
    EXPECT_GT(std::fabs(exact - products), 1e-3 * std::fabs(products));

    // The launch's way: block sums of the scaled FP16 row, each times
    // -(s * z), the sum divided by the row's scale.
    std::vector<uint16_t> scaled(input_size);
    const float row_scale =
        ScaleRowReference(row.activation.data(), input_size, scaled.data());
    std::vector<float> sums(blocks);
    BlockSumsReference(scaled.data(), input_size, scale_block, sums.data());
    const float term = ZeroPointTermReference(sums.data(), row.scales.data(),
                                              row.zero_points.data(), blocks);
    EXPECT_NEAR(term / row_scale, exact - products, 1e-6 * term_magnitudes);

    // Without zero points the term is nothing, and zero points of zero give
    // a term of exactly zero.
    const TwoTerms without = TwoTermReference(
        row.activation.data(), row.packed.data(), row.scales.data(),
        /*zero_points=*/nullptr, input_size, scale_block);
    EXPECT_EQ(without.zero_point, 0.0f);
    EXPECT_EQ(without.product, terms.product);
    const std::vector<float> zeros(blocks, 0.0f);
    EXPECT_EQ(ZeroPointTermReference(sums.data(), row.scales.data(),
                                     zeros.data(), blocks),
              0.0f);
  }
}

// Why the launch keeps the zero points out of the FP16 weights: s * (q - z)
// rounded to FP16 per weight is off by up to 2^-11 of each weight, and the
// errors of a block all have the sign and size its zero point gives them
// wherever q repeats, so they add up over the block; the term in FP32 does
// not round per weight at all.
TEST(SubbyteGemmReferenceTest, FoldedZeroPointsWouldRoundEveryWeight) {
  const int input_size = 6144;
  const int scale_block = 256;
  const ReferenceRow row = MakeReferenceRow(input_size, scale_block, 7u, 1.5f);
  const double exact = AffineDotReference(
      row.activation.data(), row.packed.data(), row.scales.data(),
      row.zero_points.data(), input_size, scale_block);
  const double products = AffineDotReference(
      row.activation.data(), row.packed.data(), row.scales.data(),
      /*zero_points=*/nullptr, input_size, scale_block);
  // The zero-point term with the weights' part s * z rounded to FP16, as a
  // fold into the FP16 weights would leave it at best, against the term from
  // FP32 values.
  double folded_term = 0.0;
  double magnitudes = 0.0;
  for (int k = 0; k < input_size; ++k) {
    const double x = Bf16ValueOf(row.activation[k]);
    const float scale = HalfValueOf(row.scales[k / scale_block]);
    const float zero_point = row.zero_points[k / scale_block];
    folded_term -= x * HalfValueOf(HalfBitsOf(scale * zero_point));
    magnitudes += std::fabs(x * scale * zero_point);
  }
  const TwoTerms terms = TwoTermReference(
      row.activation.data(), row.packed.data(), row.scales.data(),
      row.zero_points.data(), input_size, scale_block);
  const double term_error = std::fabs(terms.zero_point - (exact - products));
  const double folded_error = std::fabs(folded_term - (exact - products));
  EXPECT_LT(term_error, 1e-6 * magnitudes);
  EXPECT_GT(folded_error, 20 * term_error);
}

}  // namespace
}  // namespace litert::nvidia::subbyte_gemm
