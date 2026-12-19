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

#include "litert/vendors/nvidia/compiler/blockwise_int8_fc.h"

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

BlockwiseInt8FcFacts MakeFacts(int64_t rows, int64_t columns, int64_t block,
                               int64_t stated_block,
                               BlockwiseInt8ScaleType scale_type) {
  BlockwiseInt8FcFacts facts;
  facts.int8 = true;
  facts.constant = true;
  facts.blockwise = true;
  facts.dims = {rows, columns};
  facts.weight_bytes =
      static_cast<uint64_t>(rows) * static_cast<uint64_t>(columns);
  facts.block_size = stated_block;
  facts.has_scales = true;
  facts.scales_constant = true;
  facts.scales_type = scale_type;
  facts.scales_dims = {rows, columns / block};
  const uint64_t width = scale_type == BlockwiseInt8ScaleType::kFloat16 ? 2 : 4;
  facts.scales_bytes = static_cast<uint64_t>(rows) *
                       static_cast<uint64_t>(columns / block) * width;
  facts.has_zero_points = false;
  return facts;
}

template <typename T>
std::vector<uint8_t> ToBytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!values.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

TEST(BlockwiseInt8FcTest, AcceptsStatedAndInferredBlocksWithFp16OrFp32Scales) {
  for (const BlockwiseInt8ScaleType scale_type :
       {BlockwiseInt8ScaleType::kFloat16, BlockwiseInt8ScaleType::kFloat32}) {
    for (const int64_t block : {int64_t{16}, int64_t{32}, int64_t{64}}) {
      for (const int64_t stated : {block, int64_t{0}}) {
        const BlockwiseInt8FcMatch match = MatchBlockwiseInt8Fc(
            MakeFacts(/*rows=*/6, /*columns=*/128, block, stated, scale_type));
        EXPECT_TRUE(match.matched);
        EXPECT_EQ(match.rows, 6);
        EXPECT_EQ(match.columns, 128);
        EXPECT_EQ(match.block, block);
      }
    }
  }
}

TEST(BlockwiseInt8FcTest, RejectsNonInt8NonConstantNonBlockwiseOrZeroPoints) {
  BlockwiseInt8FcFacts facts =
      MakeFacts(4, 96, 32, 0, BlockwiseInt8ScaleType::kFloat16);
  facts.int8 = false;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 0, BlockwiseInt8ScaleType::kFloat16);
  facts.constant = false;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 0, BlockwiseInt8ScaleType::kFloat16);
  facts.blockwise = false;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 0, BlockwiseInt8ScaleType::kFloat16);
  facts.has_zero_points = true;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);
}

TEST(BlockwiseInt8FcTest, RejectsBadRanksDimsOverflowAndBlocks) {
  BlockwiseInt8FcFacts facts =
      MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.dims = {4 * 96};
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.dims = {1, 4, 96};
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.dims = {0, 96};
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.block_size = -32;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  // Block does not divide columns.
  facts = MakeFacts(4, 96, 32, 64, BlockwiseInt8ScaleType::kFloat16);
  facts.scales_dims = {4, 2};
  facts.scales_bytes = 4 * 2 * 2;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  // Inferred block does not divide columns.
  facts = MakeFacts(4, 96, 32, 0, BlockwiseInt8ScaleType::kFloat16);
  facts.scales_dims = {4, 5};
  facts.scales_bytes = 4 * 5 * 2;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  // Dimensions beyond INT32_MAX (including uint64_t wrap cases).
  const int64_t max_dim = std::numeric_limits<int32_t>::max();
  facts = MakeFacts(max_dim, 32, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  EXPECT_TRUE(MatchBlockwiseInt8Fc(facts).matched);
  facts = MakeFacts(max_dim + 1, 32, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.dims = {int64_t{1} << 32, int64_t{1} << 32};
  facts.scales_dims = {int64_t{1} << 32, int64_t{1} << 27};
  facts.weight_bytes = 0;
  facts.scales_bytes = uint64_t{1} << 60;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);
}

TEST(BlockwiseInt8FcTest, RejectsBadScaleShapeTypeOrByteCounts) {
  BlockwiseInt8FcFacts facts =
      MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.has_scales = false;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.scales_constant = false;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.scales_type = BlockwiseInt8ScaleType::kOther;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.scales_dims = {3, 3};
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.scales_bytes -= 2;
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);

  facts = MakeFacts(4, 96, 32, 32, BlockwiseInt8ScaleType::kFloat16);
  facts.weight_bytes /= 2;  // INT4 byte count instead of INT8.
  EXPECT_FALSE(MatchBlockwiseInt8Fc(facts).matched);
}

TEST(BlockwiseInt8FcTest, ValidatesFp16AndFp32ScaleUsabilityAndOverflowBounds) {
  // FP16 normal + subnormal (0x0001 = 2^-24) + max finite (0x7BFF = 65504).
  const std::vector<uint8_t> fp16_ok =
      ToBytes(std::vector<uint16_t>{0x3C00, 0x0001, 0x5FFF});  // 1, 2^-24, 511.75
  EXPECT_TRUE(BlockwiseInt8ScalesAreUsable(
      fp16_ok, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kBFloat16));
  EXPECT_TRUE(BlockwiseInt8ScalesAreUsable(
      fp16_ok, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kFloat16));
  EXPECT_TRUE(BlockwiseInt8ScalesAreUsable(
      fp16_ok, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kFloat32));

  // Scale 512.0f (0x6000): 128 * 512 = 65536 overflows FP16, OK in BF16/FP32.
  const std::vector<uint8_t> fp16_512 = ToBytes(std::vector<uint16_t>{0x6000});
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      fp16_512, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kFloat16));
  EXPECT_TRUE(BlockwiseInt8ScalesAreUsable(
      fp16_512, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kBFloat16));
  EXPECT_TRUE(BlockwiseInt8ScalesAreUsable(
      fp16_512, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kFloat32));

  // Reject zero, -0, negative, +Inf, NaN, empty, odd byte count.
  for (const uint16_t bad : {uint16_t{0x0000}, uint16_t{0x8000},
                             uint16_t{0xBC00}, uint16_t{0x7C00},
                             uint16_t{0x7E00}}) {
    const std::vector<uint8_t> bytes = ToBytes(std::vector<uint16_t>{0x3C00, bad});
    EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
        bytes, BlockwiseInt8ScaleType::kFloat16,
        BlockwiseInt8TargetType::kBFloat16));
  }
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      {}, BlockwiseInt8ScaleType::kFloat16, BlockwiseInt8TargetType::kBFloat16));
  const std::vector<uint8_t> odd = {0x00, 0x3C, 0x00};
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      odd, BlockwiseInt8ScaleType::kFloat16, BlockwiseInt8TargetType::kBFloat16));

  // FP32 scales: boundary around 2^120 for BF16/FP32 and 511.75 for FP16.
  const float limit = std::ldexp(1.0f, 120);
  EXPECT_TRUE(BlockwiseInt8ScalesAreUsable(
      ToBytes(std::vector<float>{std::nextafter(limit, 0.0f)}),
      BlockwiseInt8ScaleType::kFloat32, BlockwiseInt8TargetType::kBFloat16));
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      ToBytes(std::vector<float>{limit}), BlockwiseInt8ScaleType::kFloat32,
      BlockwiseInt8TargetType::kBFloat16));
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      ToBytes(std::vector<float>{0.0f}), BlockwiseInt8ScaleType::kFloat32,
      BlockwiseInt8TargetType::kBFloat16));
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      ToBytes(std::vector<float>{-1.0f}), BlockwiseInt8ScaleType::kFloat32,
      BlockwiseInt8TargetType::kBFloat16));
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      ToBytes(std::vector<float>{std::numeric_limits<float>::quiet_NaN()}),
      BlockwiseInt8ScaleType::kFloat32, BlockwiseInt8TargetType::kBFloat16));
  EXPECT_TRUE(BlockwiseInt8ScalesAreUsable(
      ToBytes(std::vector<float>{511.75f}), BlockwiseInt8ScaleType::kFloat32,
      BlockwiseInt8TargetType::kFloat16));
  EXPECT_FALSE(BlockwiseInt8ScalesAreUsable(
      ToBytes(std::vector<float>{std::nextafter(511.75f, 1000.0f)}),
      BlockwiseInt8ScaleType::kFloat32, BlockwiseInt8TargetType::kFloat16));
}

TEST(BlockwiseInt8FcTest, FloatToBf16BitsRoundsHalfToEven) {
  auto f32_from_bits = [](uint32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  };
  EXPECT_EQ(FloatToBf16Bits(0.0f), 0x0000u);
  EXPECT_EQ(FloatToBf16Bits(-0.0f), 0x8000u);
  EXPECT_EQ(FloatToBf16Bits(1.0f), 0x3F80u);
  EXPECT_EQ(FloatToBf16Bits(-2.5f), 0xC020u);
  // Exact halfway with even LSB (0x3F80) stays even; with odd LSB (0x3F81)
  // rounds up to even (0x3F82).
  EXPECT_EQ(FloatToBf16Bits(f32_from_bits(0x3F808000u)), 0x3F80u);
  EXPECT_EQ(FloatToBf16Bits(f32_from_bits(0x3F818000u)), 0x3F82u);
  // Strictly above halfway rounds up regardless of parity.
  EXPECT_EQ(FloatToBf16Bits(f32_from_bits(0x3F808001u)), 0x3F81u);
  // Inf and NaN preservation.
  EXPECT_EQ(FloatToBf16Bits(std::numeric_limits<float>::infinity()), 0x7F80u);
  EXPECT_EQ(FloatToBf16Bits(-std::numeric_limits<float>::infinity()), 0xFF80u);
  const uint16_t nan_bits = FloatToBf16Bits(f32_from_bits(0x7F800001u));
  EXPECT_EQ(nan_bits & 0x7F80u, 0x7F80u);
  EXPECT_NE(nan_bits & 0x007Fu, 0u);
}

TEST(BlockwiseInt8FcTest, FoldMatchesDequantizedReferenceAcrossTargetTypes) {
  constexpr int64_t kRows = 5;
  constexpr int64_t kCols = 96;
  constexpr int64_t kBlock = 32;
  constexpr int64_t kBlocks = kCols / kBlock;
  std::mt19937 rng(42);
  std::vector<int8_t> weights(kRows * kCols);
  for (int8_t& w : weights) {
    w = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
  }
  weights[0] = -128;
  weights[1] = 127;
  weights[2] = 0;

  // Include both normal FP16 scales and an FP16 subnormal scale (0x0202).
  std::vector<uint16_t> fp16_scales(kRows * kBlocks);
  for (size_t i = 0; i < fp16_scales.size(); ++i) {
    const uint32_t exp = 6 + rng() % 8;
    const uint32_t man = rng() % 1024;
    fp16_scales[i] = static_cast<uint16_t>((exp << 10) | man);
  }
  fp16_scales[0] = 0x0202u;  // FP16 subnormal ~3.06e-5.

  const BlockwiseInt8FcMatch match = MatchBlockwiseInt8Fc(
      MakeFacts(kRows, kCols, kBlock, 0, BlockwiseInt8ScaleType::kFloat16));
  ASSERT_TRUE(match.matched);

  const std::vector<uint8_t> w_bytes(
      reinterpret_cast<const uint8_t*>(weights.data()),
      reinterpret_cast<const uint8_t*>(weights.data()) + weights.size());
  const std::vector<uint8_t> s_bytes = ToBytes(fp16_scales);

  // FP32 target: bit-exact against float(q) * HalfBitsToFloat(s).
  std::vector<uint8_t> folded_fp32;
  ASSERT_TRUE(FoldBlockwiseInt8Weights(
      w_bytes, match, s_bytes, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kFloat32, folded_fp32));
  ASSERT_EQ(folded_fp32.size(), static_cast<size_t>(kRows * kCols) * 4);

  // BF16 target: exact FloatToBf16Bits rounding; subnormal scale stays normal.
  std::vector<uint8_t> folded_bf16;
  ASSERT_TRUE(FoldBlockwiseInt8Weights(
      w_bytes, match, s_bytes, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kBFloat16, folded_bf16));
  ASSERT_EQ(folded_bf16.size(), static_cast<size_t>(kRows * kCols) * 2);

  // FP16 target: exact FloatToHalfBits rounding.
  std::vector<uint8_t> folded_fp16;
  ASSERT_TRUE(FoldBlockwiseInt8Weights(
      w_bytes, match, s_bytes, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kFloat16, folded_fp16));
  ASSERT_EQ(folded_fp16.size(), static_cast<size_t>(kRows * kCols) * 2);

  for (int64_t r = 0; r < kRows; ++r) {
    for (int64_t c = 0; c < kCols; ++c) {
      const size_t idx = static_cast<size_t>(r * kCols + c);
      const float scale = HalfBitsToFloat(
          fp16_scales[static_cast<size_t>(r * kBlocks + c / kBlock)]);
      const float ref = static_cast<float>(weights[idx]) * scale;

      float got_fp32 = 0.0f;
      std::memcpy(&got_fp32, folded_fp32.data() + idx * 4, 4);
      EXPECT_EQ(got_fp32, ref) << "r=" << r << " c=" << c;

      uint16_t got_bf16 = 0;
      std::memcpy(&got_bf16, folded_bf16.data() + idx * 2, 2);
      EXPECT_EQ(got_bf16, FloatToBf16Bits(ref)) << "r=" << r << " c=" << c;
      if (weights[idx] != 0) {
        EXPECT_NE(Bf16BitsToFloat(got_bf16), 0.0f) << "r=" << r << " c=" << c;
      }

      uint16_t got_fp16 = 0;
      std::memcpy(&got_fp16, folded_fp16.data() + idx * 2, 2);
      EXPECT_EQ(got_fp16, FloatToHalfBits(ref)) << "r=" << r << " c=" << c;
    }
  }
}

TEST(BlockwiseInt8FcTest, FoldRejectsInvalidMatchAndClearsOutput) {
  const BlockwiseInt8FcMatch match = MatchBlockwiseInt8Fc(
      MakeFacts(2, 64, 32, 32, BlockwiseInt8ScaleType::kFloat16));
  ASSERT_TRUE(match.matched);
  const std::vector<uint8_t> weights(2 * 64, 1);
  // Zero scale rejected, output cleared.
  std::vector<uint8_t> out = {0xAA, 0xBB};
  const std::vector<uint8_t> bad_scales =
      ToBytes(std::vector<uint16_t>{0x3C00, 0x0000, 0x3C00, 0x3C00});
  EXPECT_FALSE(FoldBlockwiseInt8Weights(
      weights, match, bad_scales, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kBFloat16, out));
  EXPECT_TRUE(out.empty());

  // Scale 512.0 overflows FP16 target with q = -128 -> rejected.
  const std::vector<uint8_t> neg128_weights(2 * 64, 0x80u);
  const std::vector<uint8_t> scale_512 =
      ToBytes(std::vector<uint16_t>{0x6000, 0x3C00, 0x3C00, 0x3C00});
  out = {0xCC};
  EXPECT_FALSE(FoldBlockwiseInt8Weights(
      neg128_weights, match, scale_512, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kFloat16, out));
  EXPECT_TRUE(out.empty());

  // Wrong weight byte count rejected.
  const std::vector<uint8_t> ok_scales =
      ToBytes(std::vector<uint16_t>{0x3C00, 0x3C00, 0x3C00, 0x3C00});
  EXPECT_FALSE(FoldBlockwiseInt8Weights(
      absl::MakeConstSpan(weights).subspan(0, weights.size() - 1), match,
      ok_scales, BlockwiseInt8ScaleType::kFloat16,
      BlockwiseInt8TargetType::kBFloat16, out));
  EXPECT_TRUE(out.empty());
}

}  // namespace
}  // namespace litert::nvidia
