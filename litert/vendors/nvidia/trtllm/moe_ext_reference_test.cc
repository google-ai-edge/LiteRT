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

#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia::moe_ext_reference {
namespace {

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

std::vector<float> MakeIdentity(int32_t n) {
  std::vector<float> mat(static_cast<size_t>(n) * n, 0.0f);
  for (int32_t i = 0; i < n; ++i) {
    mat[static_cast<size_t>(i) * n + i] = 1.0f;
  }
  return mat;
}

std::vector<float> MakeRandomMatrix(int32_t rows, int32_t cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  std::vector<float> out(static_cast<size_t>(rows) * cols);
  for (float& v : out) v = dist(rng);
  return out;
}

std::vector<float> TransposeMatrix(const std::vector<float>& mat, int32_t n) {
  std::vector<float> out(mat.size());
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      out[static_cast<size_t>(c) * n + r] = mat[static_cast<size_t>(r) * n + c];
    }
  }
  return out;
}

void ExpectNonSymmetric(const std::vector<float>& mat, int32_t n) {
  if (n <= 1) return;
  float max_asym = 0.0f;
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = r + 1; c < n; ++c) {
      max_asym =
          std::max(max_asym, std::fabs(mat[static_cast<size_t>(r) * n + c] -
                                       mat[static_cast<size_t>(c) * n + r]));
    }
  }
  EXPECT_GT(max_asym, 1e-2f);
}

TEST(MoeExtReferenceTest, CenteredInt2GoldenVectorAndAllBytes) {
  // Golden vector: 0xE4 = 0b11_10_01_00 -> values 0, 1, -2, -1
  // Centered INT4 codes 2q + 1: 1, 3, -3 (0xD), -1 (0xF) -> bytes 0x31, 0xFD.
  const uint8_t golden = 0xE4;
  const std::vector<uint8_t> centered =
      ReencodeInt2ToInt4(&golden, 1, /*centered=*/true);
  ASSERT_EQ(centered.size(), 2u);
  EXPECT_EQ(centered[0], 0x31u);
  EXPECT_EQ(centered[1], 0xFDu);

  // Verify every byte [0..255] against scalar unpacking for both modes.
  for (int b = 0; b < 256; ++b) {
    const uint8_t raw = static_cast<uint8_t>(b);
    const std::vector<uint8_t> sym =
        ReencodeInt2ToInt4(&raw, 1, /*centered=*/false);
    const std::vector<uint8_t> cen =
        ReencodeInt2ToInt4(&raw, 1, /*centered=*/true);
    for (int i = 0; i < 4; ++i) {
      const int q = UnpackInt2(&raw, i);
      EXPECT_EQ(UnpackInt4(sym.data(), i), q);
      EXPECT_EQ(UnpackInt4(cen.data(), i), 2 * q + 1);
    }
  }
}

// The weight the INT2 experts' kernels form from a code and its block's scale
// has the bits of the widened nibble times that scale, for both mappings:
// over the scales the compact format holds with a finite maximum (an FP16
// maximum times a count of 255ths, as the kernels multiply them), zeros of
// both signs, subnormals, negative scales and random FP32 ones. The centered
// form doubles the scale, so it holds up to half the largest float, far past
// any compact scale (at most the largest FP16 value).
TEST(MoeExtReferenceTest, Int2WeightIsTheWidenedNibbleTimesTheScale) {
  int nibble[2][4];
  for (int centered = 0; centered < 2; ++centered) {
    for (int code = 0; code < 4; ++code) {
      const uint16_t widened =
          ReencodeInt2ByteToInt4(static_cast<uint8_t>(code), centered != 0);
      const uint8_t bytes[2] = {static_cast<uint8_t>(widened & 0xffu),
                                static_cast<uint8_t>(widened >> 8)};
      nibble[centered][code] = UnpackInt4(bytes, 0);
    }
  }
  EXPECT_EQ(nibble[0][2], -2);
  EXPECT_EQ(nibble[1][2], -3);
  EXPECT_EQ(nibble[1][0], 1);

  size_t checked = 0;
  size_t mismatches = 0;
  float first_scale = 0.0f;
  const auto check = [&](float s) {
    for (int centered = 0; centered < 2; ++centered) {
      // Scales the identity is not about: not finite, or centered with a
      // double that is not.
      if (!std::isfinite(s) || (centered != 0 && !std::isfinite(s + s))) {
        continue;
      }
      for (int code = 0; code < 4; ++code) {
        const float got = Int2Weight(code, centered != 0, s);
        const float want = static_cast<float>(nibble[centered][code]) * s;
        ++checked;
        if (FloatBits(got) != FloatBits(want) && mismatches++ == 0) {
          first_scale = s;
        }
      }
    }
  };
  const auto from_bits = [](uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  };

  // Compact scales: every FP16 maximum with the ends and the middle of the
  // 255ths, and every count of 255ths for a spread of maxima.
  float largest_compact = 0.0f;
  for (uint32_t max_bits = 0; max_bits < 0x10000u; ++max_bits) {
    const float row_max = HalfBitsToFloat(static_cast<uint16_t>(max_bits));
    if (std::isfinite(row_max)) {
      largest_compact = std::max(largest_compact, std::fabs(row_max));
    }
    const bool every_fraction = max_bits % 251 == 0;
    for (int fraction = 0; fraction < 256; ++fraction) {
      if (!every_fraction && fraction > 3 && fraction < 252 &&
          fraction != 127 && fraction != 128) {
        continue;
      }
      check(row_max * (1.0f / 255.0f) * static_cast<float>(fraction));
    }
  }
  // Zeros, subnormals, the smallest and largest normal scales whose double
  // is finite, of both signs.
  for (uint32_t bits : {0x00000000u, 0x00000001u, 0x00000002u, 0x007fffffu,
                        0x00800000u, 0x00800001u, 0x7effffffu, 0x7f000000u}) {
    check(from_bits(bits));
    check(from_bits(bits | 0x80000000u));
  }
  std::mt19937 rng(20261210);
  for (int i = 0; i < 2000000; ++i) {
    check(from_bits(static_cast<uint32_t>(rng())));
  }
  EXPECT_GT(checked, 10000000u);
  EXPECT_EQ(mismatches, 0u) << "first at scale " << first_scale;

  // Where the identity ends: the first float whose double is infinite, with
  // the centered code whose nibble is 1.
  const float past = from_bits(0x7f000001u);
  EXPECT_NE(FloatBits(Int2Weight(0, /*centered=*/true, past)),
            FloatBits(1.0f * past));
  EXPECT_LT(largest_compact, 0.001f * past);
}

TEST(MoeExtReferenceTest, CenteredInt2WeightsEqualReencodedInt4BitForBit) {
  constexpr size_t kRows = 16;
  constexpr size_t kCols = 64;
  constexpr size_t kScaleCols = 2;
  std::mt19937 rng(12345);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.01f, 3.5f);

  std::vector<uint8_t> int2_bytes(kRows * kCols / 4);
  for (uint8_t& b : int2_bytes) b = static_cast<uint8_t>(byte_dist(rng));

  std::vector<float> scales(kRows * kScaleCols);
  std::vector<float> half_scales(kRows * kScaleCols);
  for (size_t i = 0; i < scales.size(); ++i) {
    scales[i] = scale_dist(rng);
    half_scales[i] = scales[i] * 0.5f;
  }

  const std::vector<uint8_t> int4_centered =
      ReencodeInt2ToInt4(int2_bytes.data(), int2_bytes.size(),
                         /*centered=*/true);
  const std::vector<uint8_t> int4_sym =
      ReencodeInt2ToInt4(int2_bytes.data(), int2_bytes.size(),
                         /*centered=*/false);

  for (size_t r = 0; r < kRows; ++r) {
    for (size_t c = 0; c < kCols; ++c) {
      const float w_cen_int2 =
          DequantWeightValue(int2_bytes.data(), WeightEncoding::kCenteredInt2,
                             r, c, kCols, scales.data(), kScaleCols);
      const float w_cen_int4 =
          DequantWeightValue(int4_centered.data(), WeightEncoding::kInt4, r, c,
                             kCols, half_scales.data(), kScaleCols);
      EXPECT_EQ(FloatBits(w_cen_int2), FloatBits(w_cen_int4));

      const float w_sym_int2 =
          DequantWeightValue(int2_bytes.data(), WeightEncoding::kInt2, r, c,
                             kCols, scales.data(), kScaleCols);
      const float w_sym_int4 =
          DequantWeightValue(int4_sym.data(), WeightEncoding::kInt4, r, c,
                             kCols, scales.data(), kScaleCols);
      EXPECT_EQ(FloatBits(w_sym_int2), FloatBits(w_sym_int4));
    }
  }
}

TEST(MoeExtReferenceTest, IdentityRotationIsNoOp) {
  constexpr int32_t kRows = 3;
  constexpr int32_t kD = 8;
  constexpr int32_t kM = 4;
  constexpr int32_t kHidden = kD * kM;
  const std::vector<float> id_d = MakeIdentity(kD);
  const std::vector<float> id_m = MakeIdentity(kM);
  const std::vector<float> src = MakeRandomMatrix(kRows, kHidden, 77);

  std::vector<float> fp32_q2 = src;
  RotateHiddenFp32(fp32_q2.data(), kRows, kHidden, kD, id_d.data(), nullptr);
  for (size_t i = 0; i < src.size(); ++i) {
    EXPECT_EQ(FloatBits(fp32_q2[i]), FloatBits(src[i]));
  }

  std::vector<float> fp32_both = src;
  RotateHiddenFp32(fp32_both.data(), kRows, kHidden, kD, id_d.data(),
                   id_m.data());
  for (size_t i = 0; i < src.size(); ++i) {
    EXPECT_EQ(FloatBits(fp32_both[i]), FloatBits(src[i]));
  }

  std::vector<uint16_t> bf16_src(src.size());
  for (size_t i = 0; i < src.size(); ++i) bf16_src[i] = FloatToBf16Bits(src[i]);
  std::vector<uint16_t> bf16_rot = bf16_src;
  RotateHiddenBf16(bf16_rot.data(), kRows, kHidden, kD, id_d.data(),
                   id_m.data());
  EXPECT_EQ(bf16_rot, bf16_src);
}

// RotateHiddenBf16Fused is RotateHiddenFp32 on the row's BF16 values, rounded
// once. With one stage that is RotateHiddenBf16; with two it differs from it
// and is not further from the rotation in double precision.
TEST(MoeExtReferenceTest, FusedBf16RotationRoundsOnce) {
  const std::vector<std::pair<int32_t, int32_t>> cases = {
      {32, 3}, {8, 12}, {96, 1}, {4, 6}, {1, 24}, {7, 5}};
  constexpr int32_t kRows = 16;
  double fused_squares = 0.0;
  double staged_squares = 0.0;
  double fused_max = 0.0;
  double staged_max = 0.0;
  for (const auto& [d, m] : cases) {
    SCOPED_TRACE(testing::Message() << "d=" << d << " m=" << m);
    const int32_t hidden_dim = d * m;
    const std::vector<float> q2 = MakeRandomMatrix(d, d, 500 + d);
    const std::vector<float> q1 = MakeRandomMatrix(m, m, 600 + m);
    const std::vector<float> x = MakeRandomMatrix(kRows, hidden_dim, 700 + d);
    std::vector<uint16_t> src(x.size());
    std::vector<float> src_f(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      src[i] = FloatToBf16Bits(x[i]);
      src_f[i] = Bf16BitsToFloat(src[i]);
    }

    const std::vector<float> id_d = MakeIdentity(d);
    const std::vector<float> id_m = MakeIdentity(m);
    std::vector<uint16_t> identity = src;
    RotateHiddenBf16Fused(identity.data(), kRows, hidden_dim, d, id_d.data(),
                          id_m.data());
    EXPECT_EQ(identity, src);

    std::vector<uint16_t> fused_q2 = src;
    RotateHiddenBf16Fused(fused_q2.data(), kRows, hidden_dim, d, q2.data(),
                          nullptr);
    std::vector<uint16_t> staged_q2 = src;
    RotateHiddenBf16(staged_q2.data(), kRows, hidden_dim, d, q2.data(),
                     nullptr);
    EXPECT_EQ(fused_q2, staged_q2);

    std::vector<uint16_t> fused = src;
    RotateHiddenBf16Fused(fused.data(), kRows, hidden_dim, d, q2.data(),
                          q1.data());
    std::vector<float> wide = src_f;
    RotateHiddenFp32(wide.data(), kRows, hidden_dim, d, q2.data(), q1.data());
    for (size_t i = 0; i < wide.size(); ++i) {
      ASSERT_EQ(fused[i], FloatToBf16Bits(wide[i])) << "idx=" << i;
    }
    std::vector<uint16_t> staged = src;
    RotateHiddenBf16(staged.data(), kRows, hidden_dim, d, q2.data(), q1.data());
    EXPECT_NE(fused, staged);

    // What the launch computes: one rounding for two stages when enabled.
    for (bool enabled : {false, true}) {
      std::vector<uint16_t> launched = src;
      RotateHiddenBf16AsLaunched(launched.data(), kRows, hidden_dim, d,
                                 q2.data(), q1.data(), enabled);
      EXPECT_EQ(launched, enabled ? fused : staged);
      std::vector<uint16_t> launched_q2 = src;
      RotateHiddenBf16AsLaunched(launched_q2.data(), kRows, hidden_dim, d,
                                 q2.data(), nullptr, enabled);
      EXPECT_EQ(launched_q2, staged_q2);
    }

    std::vector<double> mid(static_cast<size_t>(hidden_dim));
    for (int32_t r = 0; r < kRows; ++r) {
      const size_t base = static_cast<size_t>(r) * hidden_dim;
      for (int32_t b = 0; b < m; ++b) {
        for (int32_t o = 0; o < d; ++o) {
          double acc = 0.0;
          for (int32_t i = 0; i < d; ++i) {
            acc += static_cast<double>(src_f[base + b * d + i]) *
                   static_cast<double>(q2[static_cast<size_t>(o) * d + i]);
          }
          mid[static_cast<size_t>(b) * d + o] = acc;
        }
      }
      for (int32_t p = 0; p < m; ++p) {
        for (int32_t j = 0; j < d; ++j) {
          double exact = 0.0;
          for (int32_t k = 0; k < m; ++k) {
            exact += static_cast<double>(q1[static_cast<size_t>(p) * m + k]) *
                     mid[static_cast<size_t>(k) * d + j];
          }
          const size_t at = base + static_cast<size_t>(p) * d + j;
          const double fused_error = std::fabs(
              static_cast<double>(Bf16BitsToFloat(fused[at])) - exact);
          const double staged_error = std::fabs(
              static_cast<double>(Bf16BitsToFloat(staged[at])) - exact);
          fused_squares += fused_error * fused_error;
          staged_squares += staged_error * staged_error;
          fused_max = std::max(fused_max, fused_error);
          staged_max = std::max(staged_max, staged_error);
        }
      }
    }
  }
  // A row too wide for one launch is rounded after each stage.
  {
    constexpr int32_t kD = 32;
    constexpr int32_t kM = kHiddenRotationFusedMaxDim / kD + 1;
    constexpr int32_t kWide = kD * kM;
    const std::vector<float> q2 = MakeRandomMatrix(kD, kD, 801);
    const std::vector<float> q1 = MakeRandomMatrix(kM, kM, 802);
    const std::vector<float> x = MakeRandomMatrix(1, kWide, 803);
    std::vector<uint16_t> src(x.size());
    for (size_t i = 0; i < x.size(); ++i) src[i] = FloatToBf16Bits(x[i]);
    std::vector<uint16_t> staged = src;
    RotateHiddenBf16(staged.data(), 1, kWide, kD, q2.data(), q1.data());
    std::vector<uint16_t> fused = src;
    RotateHiddenBf16Fused(fused.data(), 1, kWide, kD, q2.data(), q1.data());
    EXPECT_NE(fused, staged);
    std::vector<uint16_t> launched = src;
    RotateHiddenBf16AsLaunched(launched.data(), 1, kWide, kD, q2.data(),
                               q1.data(), /*fused=*/true);
    EXPECT_EQ(launched, staged);
  }
  RecordProperty("fused_squares", std::to_string(fused_squares));
  RecordProperty("staged_squares", std::to_string(staged_squares));
  RecordProperty("fused_max", std::to_string(fused_max));
  RecordProperty("staged_max", std::to_string(staged_max));
  EXPECT_LE(fused_squares, staged_squares);
  EXPECT_LE(fused_max, staged_max);
}

TEST(MoeExtReferenceTest, PermutationRotationPermutesHiddenVector) {
  constexpr int32_t kD = 4;
  constexpr int32_t kM = 3;
  constexpr int32_t kHidden = kD * kM;

  // Cyclic shift inside each block: y[b][o] = x[b][(o + 1) % d]
  // (non-symmetric).
  std::vector<float> q2(kD * kD, 0.0f);
  for (int32_t o = 0; o < kD; ++o) {
    q2[o * kD + ((o + 1) % kD)] = 1.0f;
  }
  // Cyclic block shift: z[o][j] = y[(o + 1) % m][j] (non-symmetric for m = 3).
  std::vector<float> q1(kM * kM, 0.0f);
  for (int32_t o = 0; o < kM; ++o) {
    q1[o * kM + ((o + 1) % kM)] = 1.0f;
  }
  ExpectNonSymmetric(q2, kD);
  ExpectNonSymmetric(q1, kM);

  std::vector<float> x(kHidden);
  for (int32_t i = 0; i < kHidden; ++i) x[i] = static_cast<float>(i + 1);

  std::vector<float> y_q2 = x;
  RotateHiddenFp32(y_q2.data(), 1, kHidden, kD, q2.data(), nullptr);
  for (int32_t b = 0; b < kM; ++b) {
    for (int32_t o = 0; o < kD; ++o) {
      EXPECT_EQ(y_q2[b * kD + o], x[b * kD + ((o + 1) % kD)]);
    }
  }
  // Control: transposing q2 reverses the shift and must produce a different
  // output.
  const std::vector<float> q2_t = TransposeMatrix(q2, kD);
  std::vector<float> y_q2_t = x;
  RotateHiddenFp32(y_q2_t.data(), 1, kHidden, kD, q2_t.data(), nullptr);
  EXPECT_NE(y_q2, y_q2_t);

  std::vector<float> z_both = x;
  RotateHiddenFp32(z_both.data(), 1, kHidden, kD, q2.data(), q1.data());
  for (int32_t o = 0; o < kM; ++o) {
    for (int32_t j = 0; j < kD; ++j) {
      EXPECT_EQ(z_both[o * kD + j], x[((o + 1) % kM) * kD + ((j + 1) % kD)]);
    }
  }
  // Control: transposing q1 must produce a different output.
  const std::vector<float> q1_t = TransposeMatrix(q1, kM);
  std::vector<float> z_q1_t = x;
  RotateHiddenFp32(z_q1_t.data(), 1, kHidden, kD, q2.data(), q1_t.data());
  EXPECT_NE(z_both, z_q1_t);
}

TEST(MoeExtReferenceTest, TwoStageEqualsExplicitKroneckerMatrix) {
  const std::vector<std::pair<int32_t, int32_t>> cases = {
      {32, 3}, {8, 12}, {96, 1}, {4, 6}};
  for (const auto& [d, m] : cases) {
    const int32_t hidden_dim = d * m;
    const std::vector<float> q2 = MakeRandomMatrix(d, d, 100 + d);
    const std::vector<float> q1 = MakeRandomMatrix(m, m, 200 + m);
    ExpectNonSymmetric(q2, d);
    ExpectNonSymmetric(q1, m);
    const std::vector<float> x = MakeRandomMatrix(2, hidden_dim, 300 + d + m);

    for (bool with_q1 : {false, true}) {
      const float* q1_ptr = with_q1 ? q1.data() : nullptr;
      const std::vector<float> k_mat =
          BuildExplicitKronecker(q1_ptr, m, q2.data(), d);

      std::vector<float> two_stage = x;
      RotateHiddenFp32(two_stage.data(), 2, hidden_dim, d, q2.data(), q1_ptr);

      // Control: transposing q2 (and q1 when m > 1) must change the output.
      const std::vector<float> q2_t = TransposeMatrix(q2, d);
      std::vector<float> with_q2_t = x;
      RotateHiddenFp32(with_q2_t.data(), 2, hidden_dim, d, q2_t.data(), q1_ptr);
      EXPECT_NE(two_stage, with_q2_t);
      if (with_q1 && m > 1) {
        const std::vector<float> q1_t = TransposeMatrix(q1, m);
        std::vector<float> with_q1_t = x;
        RotateHiddenFp32(with_q1_t.data(), 2, hidden_dim, d, q2.data(),
                         q1_t.data());
        EXPECT_NE(two_stage, with_q1_t);
      }

      for (int32_t r = 0; r < 2; ++r) {
        for (int32_t out_idx = 0; out_idx < hidden_dim; ++out_idx) {
          double ref = 0.0;
          for (int32_t in_idx = 0; in_idx < hidden_dim; ++in_idx) {
            ref +=
                static_cast<double>(
                    k_mat[static_cast<size_t>(out_idx) * hidden_dim + in_idx]) *
                static_cast<double>(
                    x[static_cast<size_t>(r) * hidden_dim + in_idx]);
          }
          EXPECT_NEAR(two_stage[static_cast<size_t>(r) * hidden_dim + out_idx],
                      static_cast<float>(ref), 1e-4f);
        }
      }
    }
  }
}

TEST(MoeExtReferenceTest,
     EvalMoeOpMatchesBruteForceAndCenteredInt2Equivalence) {
  constexpr int32_t kRows = 2;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kExperts = 4;
  constexpr int32_t kModelDim = 32;
  constexpr int32_t kHiddenDim = 24;
  constexpr int32_t kD = 6;
  constexpr int32_t kM = 4;

  std::mt19937 rng(999);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.05f, 0.4f);

  const std::vector<float> act = MakeRandomMatrix(kRows, kModelDim, 11);
  const std::vector<int32_t> top_indices = {0, 2, 3, 1};
  const std::vector<float> top_weights = {0.6f, 0.4f, 0.7f, 0.3f};
  const std::vector<float> per_expert_scale = {1.1f, 0.9f, 1.25f, 0.8f};
  const std::vector<float> q2 = MakeRandomMatrix(kD, kD, 22);
  const std::vector<float> q1 = MakeRandomMatrix(kM, kM, 33);
  ExpectNonSymmetric(q2, kD);
  ExpectNonSymmetric(q1, kM);
  const std::vector<float> q2_t = TransposeMatrix(q2, kD);
  const std::vector<float> q1_t = TransposeMatrix(q1, kM);

  std::vector<uint8_t> gate_w2(kHiddenDim * kExperts * kModelDim / 4);
  std::vector<uint8_t> up_w2(kHiddenDim * kExperts * kModelDim / 4);
  std::vector<uint8_t> down_w2(kModelDim * kExperts * kHiddenDim / 4);
  for (uint8_t& b : gate_w2) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : up_w2) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : down_w2) b = static_cast<uint8_t>(byte_dist(rng));

  std::vector<float> gate_s(kHiddenDim * kExperts);
  std::vector<float> up_s(kHiddenDim * kExperts);
  std::vector<float> down_s(kModelDim * kExperts);
  for (float& s : gate_s) s = scale_dist(rng);
  for (float& s : up_s) s = scale_dist(rng);
  for (float& s : down_s) s = scale_dist(rng);

  // Re-encoded INT4 with halved scales must match centered INT2 bit-for-bit.
  const std::vector<uint8_t> gate_w4 =
      ReencodeInt2ToInt4(gate_w2.data(), gate_w2.size(), /*centered=*/true);
  const std::vector<uint8_t> up_w4 =
      ReencodeInt2ToInt4(up_w2.data(), up_w2.size(), /*centered=*/true);
  const std::vector<uint8_t> down_w4 =
      ReencodeInt2ToInt4(down_w2.data(), down_w2.size(), /*centered=*/true);
  std::vector<float> gate_s_half(gate_s.size());
  std::vector<float> up_s_half(up_s.size());
  std::vector<float> down_s_half(down_s.size());
  for (size_t i = 0; i < gate_s.size(); ++i) gate_s_half[i] = gate_s[i] * 0.5f;
  for (size_t i = 0; i < up_s.size(); ++i) up_s_half[i] = up_s[i] * 0.5f;
  for (size_t i = 0; i < down_s.size(); ++i) down_s_half[i] = down_s[i] * 0.5f;

  const std::vector<float> k_mat =
      BuildExplicitKronecker(q1.data(), kM, q2.data(), kD);

  for (int32_t gate_mode : {1, 2, 3}) {
    MoeRefParams p_int2;
    p_int2.rows = kRows;
    p_int2.top_k = kTopK;
    p_int2.experts = kExperts;
    p_int2.model_dim = kModelDim;
    p_int2.hidden_dim = kHiddenDim;
    p_int2.gate_mode = gate_mode;
    p_int2.weight_encoding = WeightEncoding::kCenteredInt2;
    p_int2.hidden_rot_d = kD;
    p_int2.hidden_rot_q2 = q2.data();
    p_int2.hidden_rot_q1 = q1.data();

    MoeRefParams p_int4 = p_int2;
    p_int4.weight_encoding = WeightEncoding::kInt4;

    const std::vector<float> out_int2 =
        EvalMoeOp(p_int2, act, top_indices, top_weights, gate_w2.data(),
                  gate_s.data(), up_w2.data(), up_s.data(), down_w2.data(),
                  down_s.data(), per_expert_scale.data());
    const std::vector<float> out_int4 =
        EvalMoeOp(p_int4, act, top_indices, top_weights, gate_w4.data(),
                  gate_s_half.data(), up_w4.data(), up_s_half.data(),
                  down_w4.data(), down_s_half.data(), per_expert_scale.data());
    ASSERT_EQ(out_int2.size(), out_int4.size());
    for (size_t i = 0; i < out_int2.size(); ++i) {
      EXPECT_EQ(FloatBits(out_int2[i]), FloatBits(out_int4[i]));
    }

    // Independent brute-force float evaluation using explicit Kronecker matrix.
    std::vector<float> brute(static_cast<size_t>(kRows) * kModelDim, 0.0f);
    for (int32_t r = 0; r < kRows; ++r) {
      for (int32_t k = 0; k < kTopK; ++k) {
        const int32_t e = top_indices[r * kTopK + k];
        const double factor = static_cast<double>(top_weights[r * kTopK + k]) *
                              static_cast<double>(per_expert_scale[e]);
        std::vector<double> h(kHiddenDim, 0.0);
        for (int32_t j = 0; j < kHiddenDim; ++j) {
          const size_t wrow = static_cast<size_t>(j) * kExperts + e;
          double g = 0.0;
          double u = 0.0;
          for (int32_t c = 0; c < kModelDim; ++c) {
            const double w_g = (static_cast<double>(UnpackInt2(
                                    gate_w2.data(), wrow * kModelDim + c)) +
                                0.5) *
                               static_cast<double>(gate_s[wrow]);
            const double w_u = (static_cast<double>(UnpackInt2(
                                    up_w2.data(), wrow * kModelDim + c)) +
                                0.5) *
                               static_cast<double>(up_s[wrow]);
            g += static_cast<double>(act[r * kModelDim + c]) * w_g;
            u += static_cast<double>(act[r * kModelDim + c]) * w_u;
          }
          h[j] = GateActivate(g, gate_mode) * u;
        }
        std::vector<double> h_rot(kHiddenDim, 0.0);
        for (int32_t o = 0; o < kHiddenDim; ++o) {
          for (int32_t i = 0; i < kHiddenDim; ++i) {
            h_rot[o] += static_cast<double>(k_mat[o * kHiddenDim + i]) * h[i];
          }
        }
        for (int32_t m = 0; m < kModelDim; ++m) {
          const size_t wrow = static_cast<size_t>(m) * kExperts + e;
          double dsum = 0.0;
          for (int32_t j = 0; j < kHiddenDim; ++j) {
            const double w_d = (static_cast<double>(UnpackInt2(
                                    down_w2.data(), wrow * kHiddenDim + j)) +
                                0.5) *
                               static_cast<double>(down_s[wrow]);
            dsum += h_rot[j] * w_d;
          }
          brute[r * kModelDim + m] += static_cast<float>(factor * dsum);
        }
      }
    }
    for (size_t i = 0; i < brute.size(); ++i) {
      EXPECT_NEAR(out_int2[i], brute[i], 1e-4f);
    }

    // Control: transposing q2 or q1 must change EvalMoeOp output.
    MoeRefParams p_q2_t = p_int2;
    p_q2_t.hidden_rot_q2 = q2_t.data();
    EXPECT_NE(out_int2, EvalMoeOp(p_q2_t, act, top_indices, top_weights,
                                  gate_w2.data(), gate_s.data(), up_w2.data(),
                                  up_s.data(), down_w2.data(), down_s.data(),
                                  per_expert_scale.data()));
    MoeRefParams p_q1_t = p_int2;
    p_q1_t.hidden_rot_q1 = q1_t.data();
    EXPECT_NE(out_int2, EvalMoeOp(p_q1_t, act, top_indices, top_weights,
                                  gate_w2.data(), gate_s.data(), up_w2.data(),
                                  up_s.data(), down_w2.data(), down_s.data(),
                                  per_expert_scale.data()));
  }
}

TEST(MoeExtReferenceTest, RouteFromLogitsSelectsTopKAndRenormalizes) {
  const std::vector<float> logits = {
      1.0f,  3.0f, 2.0f, 3.0f,  // tie at indices 1 and 3 -> 1 before 3
      -1.0f, 0.5f, 4.0f, 0.0f,
  };
  std::vector<int32_t> idx;
  std::vector<float> w;
  RouteFromLogits(logits, /*rows=*/2, /*experts=*/4, /*top_k=*/2,
                  /*renormalize=*/true, /*select_bf16_prob=*/false, idx, w);
  ASSERT_EQ(idx.size(), 4u);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], 3);
  EXPECT_NEAR(w[0], 0.5f, 1e-6f);
  EXPECT_NEAR(w[1], 0.5f, 1e-6f);
  EXPECT_EQ(idx[2], 2);
  EXPECT_EQ(idx[3], 1);
  EXPECT_NEAR(w[2] + w[3], 1.0f, 1e-6f);
  EXPECT_GT(w[2], w[3]);
}

}  // namespace
}  // namespace litert::nvidia::moe_ext_reference
