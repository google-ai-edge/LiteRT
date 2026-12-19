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

#include "litert/vendors/nvidia/compiler/blockwise_fc_weights.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl  // from @com_google_absl
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"

namespace litert::nvidia {
namespace {

// The facts of constant INT4 weights [rows, columns] with one scale of
// `scales_type` per `block` columns, in a tensor [rows, columns / block]. The
// model states `stated_block` (0: none). `zero_points` adds FLOAT32 zero
// points of the shape of the scales.
BlockwiseFcFacts Facts(int64_t rows, int64_t columns, int64_t block,
                       int64_t stated_block, BlockwiseFcParamType scales_type,
                       bool zero_points) {
  BlockwiseFcFacts facts;
  facts.int4 = true;
  facts.constant = true;
  facts.blockwise = true;
  facts.dims = {rows, columns};
  facts.weight_bytes = static_cast<uint64_t>(rows * columns / 2);
  facts.block_size = stated_block;
  facts.has_scales = true;
  facts.scales_constant = true;
  facts.scales_type = scales_type;
  facts.scales_dims = {rows, columns / block};
  facts.scales_bytes = static_cast<uint64_t>(rows * (columns / block)) *
                       (scales_type == BlockwiseFcParamType::kFloat16 ? 2 : 4);
  if (zero_points) {
    facts.has_zero_points = true;
    facts.zero_points_constant = true;
    facts.zero_points_type = BlockwiseFcParamType::kFloat32;
    facts.zero_points_dims = facts.scales_dims;
    facts.zero_points_bytes =
        static_cast<uint64_t>(rows * (columns / block)) * sizeof(float);
  }
  return facts;
}

BlockwiseFcFacts Fp16Facts(int64_t rows, int64_t columns, int64_t block,
                           bool zero_points) {
  return Facts(rows, columns, block, block, BlockwiseFcParamType::kFloat16,
               zero_points);
}

template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!values.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

using Halves = std::vector<uint16_t>;
using Floats = std::vector<float>;

// The bits of a positive normal FLOAT16 between 2^-10 and 1.
uint16_t RandomScaleBits(std::mt19937& rng) {
  const uint32_t exponent = 5 + rng() % 10;
  const uint32_t mantissa = rng() % 1024;
  return static_cast<uint16_t>((exponent << 10) | mantissa);
}

TEST(BlockwiseFcWeightsTest,
     AScalePer32ColumnsWithoutZeroPointsIsTheKernelForm) {
  for (const BlockwiseFcParamType type :
       {BlockwiseFcParamType::kFloat16, BlockwiseFcParamType::kFloat32}) {
    for (const int64_t stated : {int64_t{32}, int64_t{0}}) {
      const BlockwiseFcMatch match =
          MatchBlockwiseFc(Facts(6, 96, 32, stated, type, false));
      EXPECT_EQ(match.form, BlockwiseFcForm::kKernel);
      EXPECT_EQ(match.rows, 6);
      EXPECT_EQ(match.columns, 96);
      EXPECT_EQ(match.block, 32);
      EXPECT_EQ(match.scale_repeat, 1);
      EXPECT_FALSE(match.has_zero_points);
    }
  }
}

TEST(BlockwiseFcWeightsTest, AWiderBlockIsADerivedForm) {
  for (const BlockwiseFcParamType type :
       {BlockwiseFcParamType::kFloat16, BlockwiseFcParamType::kFloat32}) {
    for (const int64_t block : {int64_t{64}, int64_t{256}}) {
      // The block as the model states it, and as the shape of the scales
      // implies it.
      for (const int64_t stated : {block, int64_t{0}}) {
        const BlockwiseFcMatch match =
            MatchBlockwiseFc(Facts(4, 768, block, stated, type, false));
        EXPECT_EQ(match.form, BlockwiseFcForm::kDerived);
        EXPECT_EQ(match.rows, 4);
        EXPECT_EQ(match.columns, 768);
        EXPECT_EQ(match.block, block);
        EXPECT_EQ(match.scale_repeat, block / 32);
        EXPECT_FALSE(match.has_zero_points);
      }
    }
  }
}

TEST(BlockwiseFcWeightsTest, ABlockOfAllTheColumnsIsTaken) {
  const BlockwiseFcMatch match =
      MatchBlockwiseFc(Fp16Facts(4, 128, 128, false));
  EXPECT_EQ(match.form, BlockwiseFcForm::kDerived);
  EXPECT_EQ(match.scale_repeat, 4);
}

TEST(BlockwiseFcWeightsTest, ZeroPointsMakeADerivedFormAtAnyBlock) {
  for (const int64_t block : {int64_t{32}, int64_t{64}, int64_t{256}}) {
    for (const int64_t stated : {block, int64_t{0}}) {
      const BlockwiseFcMatch match = MatchBlockwiseFc(
          Facts(4, 768, block, stated, BlockwiseFcParamType::kFloat16, true));
      EXPECT_EQ(match.form, BlockwiseFcForm::kDerived);
      EXPECT_EQ(match.block, block);
      EXPECT_EQ(match.scale_repeat, block / 32);
      EXPECT_TRUE(match.has_zero_points);
    }
  }
}

TEST(BlockwiseFcWeightsTest, OtherWeightsAreNotTaken) {
  // Not INT4 (INT2, INT8), not constant, not blockwise.
  BlockwiseFcFacts facts = Fp16Facts(4, 768, 256, true);
  facts.int4 = false;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, true);
  facts.constant = false;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, true);
  facts.blockwise = false;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

TEST(BlockwiseFcWeightsTest, OnlyRank2WeightsOfPositiveDimsAreTaken) {
  BlockwiseFcFacts facts = Fp16Facts(4, 768, 256, false);
  facts.dims = {4 * 768};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.dims = {1, 4, 768};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.dims = {0, 768};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.dims = {4, -768};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

// Rows and columns are tensor dims: past an int32 the weights are not taken,
// whatever the byte counts say, so that no count wraps and no dim is cut.
TEST(BlockwiseFcWeightsTest, DimsPastAnInt32AreNotTaken) {
  const int64_t max_dim = std::numeric_limits<int32_t>::max();
  // The largest row count, with byte counts to match, is taken.
  BlockwiseFcFacts facts = Fp16Facts(max_dim, 32, 32, false);
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kKernel);
  EXPECT_EQ(MatchBlockwiseFc(facts).rows, max_dim);
  // One more row, with byte counts to match, is not.
  facts = Fp16Facts(max_dim + 1, 32, 32, false);
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // Rows that an int32 would cut to 4.
  facts = Fp16Facts((int64_t{1} << 32) + 4, 96, 32, true);
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // Columns past an int32.
  facts = Fp16Facts(4, int64_t{1} << 32, 256, false);
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // rows * columns wraps to 0 in 64 bits: no weight bytes would match.
  facts = Fp16Facts(4, 768, 256, false);
  facts.dims = {int64_t{1} << 33, int64_t{1} << 32};
  facts.scales_dims = {int64_t{1} << 33, int64_t{1} << 24};
  facts.weight_bytes = 0;
  facts.scales_bytes = uint64_t{1} << 58;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

TEST(BlockwiseFcWeightsTest, ABlockThatIsNoMultipleOf32IsNotTaken) {
  // 16 and 48 divide the columns; the kernels' blocks do not align with them.
  for (const int64_t block : {int64_t{16}, int64_t{48}, int64_t{24}}) {
    for (const int64_t stated : {block, int64_t{0}}) {
      EXPECT_EQ(MatchBlockwiseFc(Facts(4, 96, block, stated,
                                       BlockwiseFcParamType::kFloat16, false))
                    .form,
                BlockwiseFcForm::kNone)
          << "block " << block << " stated " << stated;
    }
  }
  BlockwiseFcFacts facts = Fp16Facts(4, 768, 256, false);
  facts.block_size = -256;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

TEST(BlockwiseFcWeightsTest, ABlockThatDoesNotDivideTheColumnsIsNotTaken) {
  // 160 columns in blocks of 64: two blocks and a half.
  BlockwiseFcFacts facts = Fp16Facts(4, 160, 32, false);
  facts.block_size = 64;
  facts.scales_dims = {4, 3};
  facts.scales_bytes = 4 * 3 * 2;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // Three scales per row of 160 columns imply no whole block.
  facts.block_size = 0;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

TEST(BlockwiseFcWeightsTest, ScalesOfAnotherShapeCountOrTypeAreNotTaken) {
  // One scale too many per row.
  BlockwiseFcFacts facts = Fp16Facts(4, 768, 256, false);
  facts.scales_dims = {4, 4};
  facts.scales_bytes = 4 * 4 * 2;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // The right count in another shape.
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_dims = {3, 4};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_dims = {12};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_dims = {4, 3, 1};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // A scale per row and block of two rows.
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_dims = {2, 3};
  facts.scales_bytes = 2 * 3 * 2;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // Bytes that are not the scales' count times their width.
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_bytes += 2;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_type = BlockwiseFcParamType::kFloat32;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // No scales, scales that are not constant, scales of another type.
  facts = Fp16Facts(4, 768, 256, false);
  facts.has_scales = false;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_constant = false;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.scales_type = BlockwiseFcParamType::kOther;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

TEST(BlockwiseFcWeightsTest, ZeroPointsOfAnotherShapeOrTypeAreNotTaken) {
  BlockwiseFcFacts facts = Fp16Facts(4, 768, 256, true);
  facts.zero_points_dims = {4, 1};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, true);
  facts.zero_points_dims = {12};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, true);
  facts.zero_points_type = BlockwiseFcParamType::kFloat16;
  facts.zero_points_bytes = 4 * 3 * 2;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, true);
  facts.zero_points_type = BlockwiseFcParamType::kOther;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, true);
  facts.zero_points_constant = false;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, true);
  facts.zero_points_bytes -= 4;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  // The same weights with a block of 32 are not the kernel form either.
  facts = Fp16Facts(4, 768, 32, true);
  facts.zero_points_dims = {4, 1};
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

TEST(BlockwiseFcWeightsTest, WeightsOfAnotherByteCountAreNotTaken) {
  // One byte per value, and a byte short of two values per byte.
  BlockwiseFcFacts facts = Fp16Facts(4, 768, 256, false);
  facts.weight_bytes = 4 * 768;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 768, 256, false);
  facts.weight_bytes -= 1;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
  facts = Fp16Facts(4, 96, 32, false);
  facts.weight_bytes += 1;
  EXPECT_EQ(MatchBlockwiseFc(facts).form, BlockwiseFcForm::kNone);
}

TEST(BlockwiseFcWeightsTest, Fp16ScalesAreUsableWhenFiniteAndPositive) {
  const auto usable = [](std::vector<uint16_t> bits) {
    const std::vector<uint8_t> bytes = Bytes(bits);
    return BlockwiseFcScalesAreUsable(bytes, BlockwiseFcParamType::kFloat16);
  };
  // 1.0, the smallest subnormal, the largest finite value.
  EXPECT_TRUE(usable(Halves{0x3C00, 0x0001, 0x7BFF}));
  EXPECT_FALSE(usable(Halves{0x3C00, 0x0000}));  // +0
  EXPECT_FALSE(usable(Halves{0x3C00, 0x8000}));  // -0
  EXPECT_FALSE(usable(Halves{0xBC00, 0x3C00}));  // -1
  EXPECT_FALSE(usable(Halves{0x3C00, 0x7C00}));  // +infinity
  EXPECT_FALSE(usable(Halves{0x3C00, 0x7E00}));  // NaN
  EXPECT_FALSE(usable(Halves{}));
  const std::vector<uint8_t> odd = {0x00, 0x3C, 0x00};
  EXPECT_FALSE(BlockwiseFcScalesAreUsable(odd, BlockwiseFcParamType::kFloat16));
}

TEST(BlockwiseFcWeightsTest, Fp32ScalesAreUsableWhenTheirFp16ValueIs) {
  const auto usable = [](std::vector<float> values) {
    const std::vector<uint8_t> bytes = Bytes(values);
    return BlockwiseFcScalesAreUsable(bytes, BlockwiseFcParamType::kFloat32);
  };
  EXPECT_TRUE(usable(Floats{1.0f, 0.001f, 65504.0f, 65519.0f}));
  // The smallest FP16 value, 2^-24.
  EXPECT_TRUE(usable(Floats{std::ldexp(1.0f, -24)}));
  // Below it the conversion to FP16 gives zero, without rounding up.
  EXPECT_FALSE(usable(Floats{1.0f, std::ldexp(1.5f, -25)}));
  EXPECT_FALSE(
      usable(Floats{1.0f, std::nextafter(std::ldexp(1.0f, -24), 0.0f)}));
  EXPECT_FALSE(usable(Floats{1.0f, std::ldexp(1.0f, -25)}));
  EXPECT_FALSE(usable(Floats{1.0f, std::ldexp(1.0f, -40)}));
  // Rounds to FP16 infinity.
  EXPECT_FALSE(usable(Floats{1.0f, 65520.0f}));
  EXPECT_FALSE(usable(Floats{1.0f, 0.0f}));
  EXPECT_FALSE(usable(Floats{1.0f, -1.0f}));
  EXPECT_FALSE(usable(Floats{1.0f, std::numeric_limits<float>::infinity()}));
  EXPECT_FALSE(usable(Floats{1.0f, std::numeric_limits<float>::quiet_NaN()}));
  EXPECT_FALSE(usable(Floats{}));
  const std::vector<uint8_t> odd = {0, 0, 0x80, 0x3F, 0};
  EXPECT_FALSE(BlockwiseFcScalesAreUsable(odd, BlockwiseFcParamType::kFloat32));
  const std::vector<uint8_t> one = Bytes(std::vector<float>{1.0f});
  EXPECT_FALSE(BlockwiseFcScalesAreUsable(one, BlockwiseFcParamType::kOther));
}

TEST(BlockwiseFcWeightsTest, ZeroPointsThatAreAllZeroCountAsNone) {
  const auto classify = [](std::vector<float> values) {
    const std::vector<uint8_t> bytes = Bytes(values);
    return ClassifyBlockwiseFcZeroPoints(bytes);
  };
  EXPECT_EQ(classify(Floats{0.0f, 0.0f, -0.0f}),
            BlockwiseFcZeroPoints::kAllZero);
  EXPECT_EQ(classify(Floats{0.0f, -0.25f, 0.0f}),
            BlockwiseFcZeroPoints::kNonZero);
  EXPECT_EQ(classify(Floats{3.0f}), BlockwiseFcZeroPoints::kNonZero);
  // The smallest subnormal is not zero.
  EXPECT_EQ(classify(Floats{0.0f, std::numeric_limits<float>::denorm_min()}),
            BlockwiseFcZeroPoints::kNonZero);
}

TEST(BlockwiseFcWeightsTest, ZeroPointsThatAreNotFiniteAreInvalid) {
  const auto classify = [](std::vector<float> values) {
    const std::vector<uint8_t> bytes = Bytes(values);
    return ClassifyBlockwiseFcZeroPoints(bytes);
  };
  EXPECT_EQ(classify(Floats{0.0f, std::numeric_limits<float>::infinity()}),
            BlockwiseFcZeroPoints::kInvalid);
  EXPECT_EQ(classify(Floats{-std::numeric_limits<float>::infinity(), 1.0f}),
            BlockwiseFcZeroPoints::kInvalid);
  EXPECT_EQ(classify(Floats{1.0f, std::numeric_limits<float>::quiet_NaN()}),
            BlockwiseFcZeroPoints::kInvalid);
  EXPECT_EQ(classify(Floats{}), BlockwiseFcZeroPoints::kInvalid);
  const std::vector<uint8_t> odd = {0, 0, 0, 0, 0, 0};
  EXPECT_EQ(ClassifyBlockwiseFcZeroPoints(odd),
            BlockwiseFcZeroPoints::kInvalid);
}

// A zero point stays below the limit that keeps scale * zero_point finite in
// FP32 for every usable scale.
TEST(BlockwiseFcWeightsTest, ZeroPointsAtOrPastTheLimitAreInvalid) {
  const auto classify = [](std::vector<float> values) {
    const std::vector<uint8_t> bytes = Bytes(values);
    return ClassifyBlockwiseFcZeroPoints(bytes);
  };
  const float limit = BlockwiseFcZeroPointLimit();
  EXPECT_EQ(limit, std::ldexp(1.0f, 111));
  EXPECT_EQ(classify(Floats{1.0f, limit}), BlockwiseFcZeroPoints::kInvalid);
  EXPECT_EQ(classify(Floats{-limit, 1.0f}), BlockwiseFcZeroPoints::kInvalid);
  EXPECT_EQ(classify(Floats{1e35f}), BlockwiseFcZeroPoints::kInvalid);
  EXPECT_EQ(classify(Floats{0.0f, std::numeric_limits<float>::max()}),
            BlockwiseFcZeroPoints::kInvalid);
  const float largest = std::nextafter(limit, 0.0f);
  EXPECT_EQ(classify(Floats{largest, -largest}),
            BlockwiseFcZeroPoints::kNonZero);
  // With the largest scale FP16 holds, 65504, the largest zero point taken
  // still gives a finite term.
  const std::vector<float> term = BuildZeroPointTerm(
      Bytes(Halves{0x7BFF, 0x7BFF}), Bytes(Floats{largest, -largest}));
  ASSERT_EQ(term.size(), 2u);
  EXPECT_TRUE(std::isfinite(term[0]));
  EXPECT_TRUE(std::isfinite(term[1]));
  EXPECT_EQ(term[0], -65504.0f * largest);
  EXPECT_EQ(term[1], 65504.0f * largest);
}

TEST(BlockwiseFcWeightsTest, ExpandBlockScalesRepeatsEveryScaleBitForBit) {
  std::mt19937 rng(7);
  for (const int64_t repeat : {int64_t{1}, int64_t{2}, int64_t{8}}) {
    // Any bit pattern, NaN payloads included.
    std::vector<uint16_t> scales(3 * 5);
    for (uint16_t& bits : scales) {
      bits = static_cast<uint16_t>(rng());
    }
    scales[4] = 0x7E01;
    const std::vector<uint8_t> bytes = Bytes(scales);
    std::vector<uint8_t> expanded = {0xAB};
    ASSERT_TRUE(ExpandBlockScales(bytes, repeat, expanded));
    ASSERT_EQ(expanded.size(), 1 + bytes.size() * repeat);
    EXPECT_EQ(expanded[0], 0xAB);
    for (size_t i = 0; i < scales.size() * repeat; ++i) {
      uint16_t bits;
      std::memcpy(&bits, expanded.data() + 1 + 2 * i, sizeof(bits));
      EXPECT_EQ(bits, scales[i / repeat]) << "repeat " << repeat << " at " << i;
    }
  }
}

TEST(BlockwiseFcWeightsTest, ExpandBlockScalesKeepsTheRowsApart) {
  // Two rows of two scales, each over three of the kernels' blocks.
  const std::vector<uint16_t> scales = {1, 2, 3, 4};
  const std::vector<uint8_t> bytes = Bytes(scales);
  std::vector<uint8_t> expanded;
  ASSERT_TRUE(ExpandBlockScales(bytes, 3, expanded));
  EXPECT_EQ(expanded,
            Bytes(std::vector<uint16_t>{1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}));
}

TEST(BlockwiseFcWeightsTest, ExpandBlockScalesRejectsWhatItCannotRepeat) {
  const std::vector<uint8_t> bytes = Bytes(std::vector<uint16_t>{1, 2});
  std::vector<uint8_t> expanded = {0xAB};
  EXPECT_FALSE(ExpandBlockScales(bytes, 0, expanded));
  EXPECT_FALSE(ExpandBlockScales(bytes, -2, expanded));
  const std::vector<uint8_t> odd = {1, 0, 2};
  EXPECT_FALSE(ExpandBlockScales(odd, 2, expanded));
  // A result whose size no vector holds, including values between
  // vector::max_size() and SIZE_MAX.
  EXPECT_FALSE(
      ExpandBlockScales(bytes, std::numeric_limits<int64_t>::max(), expanded));
  EXPECT_FALSE(ExpandBlockScales(bytes, (int64_t{1} << 62) - 1, expanded));
  EXPECT_EQ(expanded, std::vector<uint8_t>{0xAB});
  const std::vector<uint8_t> three_init = {0xAB, 0xCD, 0xEF};
  std::vector<uint8_t> three = three_init;
  EXPECT_FALSE(ExpandBlockScales(bytes, (int64_t{1} << 62) - 1, three));
  EXPECT_EQ(three, three_init);
}

TEST(BlockwiseFcWeightsTest, TheZeroPointTermIsMinusScaleTimesZeroPoint) {
  // 0.5, 2.0, 1.0 and the smallest subnormal.
  const std::vector<uint16_t> scales = {0x3800, 0x4000, 0x3C00, 0x0001};
  const std::vector<float> zero_points = {3.0f, -1.25f, 0.0f, 4.0f};
  const std::vector<uint8_t> scale_bytes = Bytes(scales);
  const std::vector<uint8_t> zero_point_bytes = Bytes(zero_points);
  const std::vector<float> term =
      BuildZeroPointTerm(scale_bytes, zero_point_bytes);
  ASSERT_EQ(term.size(), 4u);
  EXPECT_EQ(term[0], -1.5f);
  EXPECT_EQ(term[1], 2.5f);
  EXPECT_EQ(term[2], 0.0f);
  EXPECT_EQ(term[3], -std::ldexp(1.0f, -22));
}

TEST(BlockwiseFcWeightsTest, TheZeroPointTermNeedsAZeroPointPerScale) {
  const std::vector<uint8_t> scales = Bytes(std::vector<uint16_t>{0x3C00, 1});
  const std::vector<uint8_t> one = Bytes(std::vector<float>{1.0f});
  const std::vector<uint8_t> three =
      Bytes(std::vector<float>{1.0f, 2.0f, 3.0f});
  EXPECT_TRUE(BuildZeroPointTerm(scales, one).empty());
  EXPECT_TRUE(BuildZeroPointTerm(scales, three).empty());
  const std::vector<uint8_t> none;
  EXPECT_TRUE(BuildZeroPointTerm(none, none).empty());
  const std::vector<uint8_t> odd = {0, 0x3C, 1};
  EXPECT_TRUE(BuildZeroPointTerm(odd, one).empty());
}

// Finite values whose product is not: no term, rather than one with an
// infinity in it.
TEST(BlockwiseFcWeightsTest, TheZeroPointTermIsEmptyWhenAValueOverflows) {
  const std::vector<uint8_t> scales = Bytes(Halves{0x3C00, 0x7BFF});
  EXPECT_TRUE(BuildZeroPointTerm(scales, Bytes(Floats{1.0f, 1e35f})).empty());
  EXPECT_TRUE(BuildZeroPointTerm(scales, Bytes(Floats{1.0f, -1e35f})).empty());
  EXPECT_EQ(BuildZeroPointTerm(scales, Bytes(Floats{1e35f, 1.0f})),
            (Floats{-1e35f, -65504.0f}));
}

// The product as the lowering computes it against the definition of the
// weights, w[r, c] = s[r, c / block] * (q[r, c] - z[r, c / block]):
// a product over blocks of 32 columns with the expanded scales, as the kernels
// compute it, plus the zero point term over the sums of the activation in the
// model's blocks.
TEST(BlockwiseFcWeightsTest,
     KernelBlocksPlusTheTermEqualTheDequantizedProduct) {
  struct Case {
    int64_t rows;
    int64_t columns;
    int64_t block;
  };
  std::mt19937 rng(20);
  std::uniform_real_distribution<float> zero_point(-7.5f, 7.5f);
  std::uniform_real_distribution<float> activation(-3.0f, 3.0f);
  for (const Case& c : {Case{5, 512, 256}, Case{3, 384, 64}, Case{4, 96, 32},
                        Case{2, 256, 256}}) {
    const BlockwiseFcMatch match =
        MatchBlockwiseFc(Fp16Facts(c.rows, c.columns, c.block, true));
    ASSERT_EQ(match.form, BlockwiseFcForm::kDerived);
    const int64_t blocks = c.columns / c.block;
    std::vector<int> q(c.rows * c.columns);
    for (int& value : q) {
      value = static_cast<int>(rng() % 16) - 8;
    }
    std::vector<uint16_t> scales(c.rows * blocks);
    std::vector<float> zero_points(c.rows * blocks);
    for (size_t i = 0; i < scales.size(); ++i) {
      scales[i] = RandomScaleBits(rng);
      zero_points[i] = zero_point(rng);
    }
    std::vector<float> x(c.columns);
    for (float& value : x) {
      value = activation(rng);
    }

    const std::vector<uint8_t> scale_bytes = Bytes(scales);
    const std::vector<uint8_t> zero_point_bytes = Bytes(zero_points);
    ASSERT_TRUE(BlockwiseFcScalesAreUsable(scale_bytes,
                                           BlockwiseFcParamType::kFloat16));
    ASSERT_EQ(ClassifyBlockwiseFcZeroPoints(zero_point_bytes),
              BlockwiseFcZeroPoints::kNonZero);
    std::vector<uint8_t> expanded;
    ASSERT_TRUE(ExpandBlockScales(scale_bytes, match.scale_repeat, expanded));
    const int64_t kernel_blocks = c.columns / kBlockwiseFcKernelBlock;
    ASSERT_EQ(expanded.size(),
              static_cast<size_t>(c.rows * kernel_blocks) * sizeof(uint16_t));
    const std::vector<float> term =
        BuildZeroPointTerm(scale_bytes, zero_point_bytes);
    ASSERT_EQ(term.size(), static_cast<size_t>(c.rows * blocks));

    // The sums of the activation over the model's blocks, in FP32.
    std::vector<float> block_sums(blocks, 0.0f);
    for (int64_t column = 0; column < c.columns; ++column) {
      block_sums[column / c.block] += x[column];
    }
    for (int64_t row = 0; row < c.rows; ++row) {
      double reference = 0.0;
      double magnitude = 0.0;
      for (int64_t column = 0; column < c.columns; ++column) {
        const size_t block = row * blocks + column / c.block;
        const double weight =
            static_cast<double>(HalfBitsToFloat(scales[block])) *
            (static_cast<double>(q[row * c.columns + column]) -
             static_cast<double>(zero_points[block]));
        reference += weight * x[column];
        magnitude += std::abs(weight * x[column]);
      }
      double product = 0.0;
      for (int64_t b = 0; b < kernel_blocks; ++b) {
        uint16_t bits;
        std::memcpy(&bits,
                    expanded.data() + (row * kernel_blocks + b) * sizeof(bits),
                    sizeof(bits));
        double dot = 0.0;
        for (int64_t k = 0; k < kBlockwiseFcKernelBlock; ++k) {
          const int64_t column = b * kBlockwiseFcKernelBlock + k;
          dot += static_cast<double>(q[row * c.columns + column]) * x[column];
        }
        product += static_cast<double>(HalfBitsToFloat(bits)) * dot;
      }
      float correction = 0.0f;
      for (int64_t b = 0; b < blocks; ++b) {
        correction += term[row * blocks + b] * block_sums[b];
      }
      EXPECT_NEAR(product + correction, reference, 1e-5 * magnitude)
          << "rows " << c.rows << " columns " << c.columns << " block "
          << c.block << " row " << row;
    }
  }
}

// With activations and zero points of one sign the term of every block has
// the same sign and a size bounded from below, so the product without the
// term is off by more than a thousandth of the sum of its magnitudes: the
// comparison above cannot pass by leaving the term out.
TEST(BlockwiseFcWeightsTest, TheProductWithoutTheZeroPointTermIsOff) {
  std::mt19937 rng(22);
  std::uniform_real_distribution<float> zero_point(0.5f, 7.5f);
  std::uniform_real_distribution<float> activation(0.5f, 3.0f);
  const int64_t rows = 4;
  const int64_t columns = 512;
  const int64_t block = 256;
  const int64_t blocks = columns / block;
  std::vector<int> q(rows * columns);
  for (int& value : q) {
    value = static_cast<int>(rng() % 16) - 8;
  }
  std::vector<uint16_t> scales(rows * blocks);
  std::vector<float> zero_points(rows * blocks);
  for (size_t i = 0; i < scales.size(); ++i) {
    scales[i] = RandomScaleBits(rng);
    zero_points[i] = zero_point(rng);
  }
  std::vector<float> x(columns);
  for (float& value : x) {
    value = activation(rng);
  }
  const std::vector<float> term =
      BuildZeroPointTerm(Bytes(scales), Bytes(zero_points));
  ASSERT_EQ(term.size(), static_cast<size_t>(rows * blocks));
  for (int64_t row = 0; row < rows; ++row) {
    double reference = 0.0;
    double magnitude = 0.0;
    double product = 0.0;
    double correction = 0.0;
    for (int64_t column = 0; column < columns; ++column) {
      const size_t b = row * blocks + column / block;
      const double scale = HalfBitsToFloat(scales[b]);
      const double value = q[row * columns + column];
      reference += scale * (value - zero_points[b]) * x[column];
      magnitude += std::abs(scale * (value - zero_points[b]) * x[column]);
      product += scale * value * x[column];
      correction += static_cast<double>(term[b]) * x[column];
    }
    EXPECT_GT(std::abs(product - reference), 1e-3 * magnitude) << row;
    EXPECT_LT(correction, 0.0) << row;
    EXPECT_NEAR(product + correction, reference, 1e-5 * magnitude) << row;
  }
}

// Without zero points the product over the kernels' blocks with the expanded
// scales is the dequantized product itself.
TEST(BlockwiseFcWeightsTest, KernelBlocksWithExpandedScalesEqualAWiderBlock) {
  std::mt19937 rng(21);
  std::uniform_real_distribution<float> activation(-3.0f, 3.0f);
  const int64_t rows = 3;
  const int64_t columns = 512;
  const int64_t block = 128;
  const int64_t blocks = columns / block;
  const BlockwiseFcMatch match =
      MatchBlockwiseFc(Fp16Facts(rows, columns, block, false));
  ASSERT_EQ(match.form, BlockwiseFcForm::kDerived);
  ASSERT_EQ(match.scale_repeat, 4);
  std::vector<int> q(rows * columns);
  for (int& value : q) {
    value = static_cast<int>(rng() % 16) - 8;
  }
  std::vector<uint16_t> scales(rows * blocks);
  for (uint16_t& bits : scales) {
    bits = RandomScaleBits(rng);
  }
  std::vector<float> x(columns);
  for (float& value : x) {
    value = activation(rng);
  }
  std::vector<uint8_t> expanded;
  ASSERT_TRUE(ExpandBlockScales(Bytes(scales), match.scale_repeat, expanded));
  const int64_t kernel_blocks = columns / kBlockwiseFcKernelBlock;
  for (int64_t row = 0; row < rows; ++row) {
    double reference = 0.0;
    double magnitude = 0.0;
    double product = 0.0;
    for (int64_t column = 0; column < columns; ++column) {
      const double value =
          static_cast<double>(q[row * columns + column]) * x[column];
      const double model_scale =
          HalfBitsToFloat(scales[row * blocks + column / block]);
      uint16_t bits;
      std::memcpy(&bits,
                  expanded.data() +
                      (row * kernel_blocks + column / kBlockwiseFcKernelBlock) *
                          sizeof(bits),
                  sizeof(bits));
      reference += model_scale * value;
      magnitude += std::abs(model_scale * value);
      product += static_cast<double>(HalfBitsToFloat(bits)) * value;
    }
    EXPECT_NEAR(product, reference, 1e-12 * magnitude) << "row " << row;
  }
}

TEST(BlockwiseFcWeightsTest, RouteDerivedBlockwiseFcRespectsPolicyAndLogits) {
  // Derived blockwise INT4 without FP32 logits takes the native wide/ZP plugin
  // when a native kernel supports the activation row count.
  const BlockwiseFcMatch derived = MatchBlockwiseFc(Fp16Facts(4, 768, 256,
                                                              true));
  ASSERT_EQ(derived.form, BlockwiseFcForm::kDerived);
  EXPECT_EQ(RouteDerivedBlockwiseFc({derived.form, /*diffusion_policy=*/false,
                                     /*has_fp32_logits_plan=*/false,
                                     /*native_kernel_supported=*/true}),
            DerivedBlockwiseFcRoute::kNativePlugin);

  // FP32-logits owners stay on the two-term standalone path so the logits tail
  // stays FP32.
  EXPECT_EQ(RouteDerivedBlockwiseFc({derived.form, /*diffusion_policy=*/false,
                                     /*has_fp32_logits_plan=*/true,
                                     /*native_kernel_supported=*/true}),
            DerivedBlockwiseFcRoute::kStandaloneFallback);

  // Shapes or row counts the native kernels decline keep the standalone path.
  EXPECT_EQ(RouteDerivedBlockwiseFc({derived.form, /*diffusion_policy=*/false,
                                     /*has_fp32_logits_plan=*/false,
                                     /*native_kernel_supported=*/false}),
            DerivedBlockwiseFcRoute::kStandaloneFallback);

  // Diffusion policy declines derived CUDA plugin routing.
  EXPECT_EQ(RouteDerivedBlockwiseFc({derived.form, /*diffusion_policy=*/true,
                                     /*has_fp32_logits_plan=*/false,
                                     /*native_kernel_supported=*/true}),
            DerivedBlockwiseFcRoute::kNone);

  // Legacy block-32 without zero points keeps its own path (not routed here).
  const BlockwiseFcMatch legacy =
      MatchBlockwiseFc(Fp16Facts(4, 96, 32, false));
  ASSERT_EQ(legacy.form, BlockwiseFcForm::kKernel);
  EXPECT_EQ(RouteDerivedBlockwiseFc({legacy.form, /*diffusion_policy=*/false,
                                     /*has_fp32_logits_plan=*/false,
                                     /*native_kernel_supported=*/true}),
            DerivedBlockwiseFcRoute::kNone);

  // Symmetric blockwise INT8 weights are not INT4 and are never routed as
  // derived INT4, so they keep LowerBlockwiseInt8FullyConnected.
  BlockwiseFcFacts int8_facts = Fp16Facts(4, 768, 256, false);
  int8_facts.int4 = false;
  int8_facts.weight_bytes = 4 * 768;
  const BlockwiseFcMatch int8_match = MatchBlockwiseFc(int8_facts);
  EXPECT_EQ(int8_match.form, BlockwiseFcForm::kNone);
  EXPECT_EQ(
      RouteDerivedBlockwiseFc({int8_match.form, /*diffusion_policy=*/false,
                               /*has_fp32_logits_plan=*/false,
                               /*native_kernel_supported=*/true}),
      DerivedBlockwiseFcRoute::kNone);
}

}  // namespace
}  // namespace litert::nvidia
