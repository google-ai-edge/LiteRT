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

#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_reference.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia::rotated_linear_prologue_reference {
namespace {

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

// Deterministic LCG producing values in [-1, 1].
class DeterministicRng {
 public:
  explicit DeterministicRng(uint32_t seed) : state_(seed) {}
  float NextSigned() {
    state_ = state_ * 1664525u + 1013904223u;
    const int32_t centered =
        static_cast<int32_t>((state_ >> 8) & 0xfffu) - 2048;
    return static_cast<float>(centered) / 2048.0f;
  }

 private:
  uint32_t state_;
};

// Builds a strongly non-symmetric square matrix [n, n] so M and M^T differ
// substantially on generic inputs.
std::vector<float> MakeNonSymmetricMatrix(int32_t n, uint32_t seed) {
  DeterministicRng rng(seed);
  std::vector<float> mat(static_cast<size_t>(n) * static_cast<size_t>(n));
  const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      // Skew bias makes upper and lower triangles distinctly asymmetric.
      const float skew = r < c ? 0.65f : (r > c ? -0.45f : 0.25f);
      mat[static_cast<size_t>(r) * n + c] =
          (rng.NextSigned() * 0.5f + skew) * inv_sqrt_n;
    }
  }
  return mat;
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

// Independent double-precision Kronecker product reference:
//   y[(p, o)] = sum_{j, i} Rm[p, j] * Rd[o, i] * x[(j, i)].
std::vector<double> KroneckerDoubleReference(const uint16_t* x_bf16,
                                             int32_t input_size, int32_t d,
                                             int32_t two_stage,
                                             const float* rot_d,
                                             const float* rot_m) {
  std::vector<double> out(static_cast<size_t>(input_size), 0.0);
  if (d == 0) {
    for (int32_t k = 0; k < input_size; ++k) {
      out[static_cast<size_t>(k)] =
          static_cast<double>(Bf16BitsToFloat(x_bf16[k]));
    }
    return out;
  }
  const int32_t m = input_size / d;
  for (int32_t p = 0; p < m; ++p) {
    for (int32_t o = 0; o < d; ++o) {
      double sum = 0.0;
      for (int32_t j = 0; j < m; ++j) {
        const double rm =
            two_stage != 0
                ? static_cast<double>(rot_m[static_cast<size_t>(p) * m + j])
                : (j == p ? 1.0 : 0.0);
        if (rm == 0.0) continue;
        for (int32_t i = 0; i < d; ++i) {
          const double rd =
              static_cast<double>(rot_d[static_cast<size_t>(o) * d + i]);
          const double xv = static_cast<double>(
              Bf16BitsToFloat(x_bf16[static_cast<size_t>(j) * d + i]));
          sum += rm * rd * xv;
        }
      }
      out[static_cast<size_t>(p) * d + o] = sum;
    }
  }
  return out;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float best = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float diff = std::fabs(a[i] - b[i]);
    if (diff > best) best = diff;
  }
  return best;
}

TEST(RotatedLinearPrologueReferenceTest, SupportsChecksAllContractBounds) {
  Shape base = {4, 128, 16, 1, kQuantMain, kEmitDequantized};
  EXPECT_TRUE(Supports(base));

  // Unrotated valid iff two_stage == 0.
  Shape no_rot = {1, 7, 0, 0, kQuantNone, kEmitInteger};
  EXPECT_TRUE(Supports(no_rot));
  no_rot.two_stage = 1;
  EXPECT_FALSE(Supports(no_rot));

  // Max input_size and max factor boundaries.
  EXPECT_TRUE(Supports({1, 8192, 0, 0, kQuantMain, kEmitDequantized}));
  EXPECT_TRUE(Supports({2, 8192, 64, 1, kQuantAll, kEmitInteger}));
  EXPECT_TRUE(Supports({1, 8192, 256, 1, kQuantMain, kEmitDequantized}));
  // Single-stage allows m = I / d > 256; two-stage requires m <= 256.
  EXPECT_TRUE(Supports({1, 8192, 16, 0, kQuantAll, kEmitDequantized}));
  EXPECT_FALSE(Supports({1, 8192, 16, 1, kQuantAll, kEmitDequantized}));
  EXPECT_TRUE(Supports({1, 1, 1, 1, kQuantMain, kEmitDequantized}));

  // Reject out-of-range fields.
  Shape bad = base;
  bad.rows = 0;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.input_size = 0;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.input_size = 8193;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.d = -1;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.d = 257;
  bad.input_size = 257;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.d = 12;  // 128 % 12 != 0
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.two_stage = 2;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.quant = -1;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.quant = 3;
  EXPECT_FALSE(Supports(bad));
  bad = base;
  bad.emit = 2;
  EXPECT_FALSE(Supports(bad));
}

TEST(RotatedLinearPrologueReferenceTest, RoundHalfToEvenCanonicalizesZero) {
  EXPECT_EQ(RoundHalfToEven(-2.5f), -2.0f);
  EXPECT_EQ(RoundHalfToEven(-1.5f), -2.0f);
  EXPECT_EQ(RoundHalfToEven(-0.5f), 0.0f);
  EXPECT_EQ(FloatBits(RoundHalfToEven(-0.5f)), 0u);
  EXPECT_EQ(FloatBits(RoundHalfToEven(-0.25f)), 0u);
  EXPECT_EQ(RoundHalfToEven(0.5f), 0.0f);
  EXPECT_EQ(FloatBits(RoundHalfToEven(0.5f)), 0u);
  EXPECT_EQ(RoundHalfToEven(1.5f), 2.0f);
  EXPECT_EQ(RoundHalfToEven(2.5f), 2.0f);
}

TEST(RotatedLinearPrologueReferenceTest, DynamicInt8EdgeRows) {
  // All zeros.
  {
    const float zeros[4] = {0.0f, -0.0f, 0.0f, 0.0f};
    const DynamicInt8 q = QuantizeDynamicInt8(zeros, 4);
    EXPECT_EQ(FloatBits(q.scale), 0u);
    EXPECT_EQ(q.zero_point, -128.0f);
    for (float v : q.integers) {
      EXPECT_EQ(FloatBits(v), 0u);
    }
  }
  // All positive: rmin clamped to 0.
  {
    const float pos[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const DynamicInt8 q = QuantizeDynamicInt8(pos, 4);
    EXPECT_FLOAT_EQ(q.scale, 4.0f / 255.0f);
    EXPECT_EQ(q.zero_point, -128.0f);
    EXPECT_EQ(q.integers[3], 255.0f);
    for (float v : q.integers) {
      EXPECT_GE(v, 0.0f);
      EXPECT_LE(v, 255.0f);
    }
  }
  // All negative: rmax clamped to 0.
  {
    const float neg[4] = {-4.0f, -3.0f, -2.0f, -1.0f};
    const DynamicInt8 q = QuantizeDynamicInt8(neg, 4);
    EXPECT_FLOAT_EQ(q.scale, 4.0f / 255.0f);
    EXPECT_EQ(q.zero_point, 127.0f);
    EXPECT_EQ(q.integers[0], -255.0f);
    for (float v : q.integers) {
      EXPECT_GE(v, -255.0f);
      EXPECT_LE(v, 0.0f);
    }
  }
  // Exact ties to even: range = 255 -> scale = 1, inv = 1, zp = 0.
  {
    const float ties[8] = {-128.0f, -2.5f, -1.5f, -0.5f,
                           0.5f,    1.5f,  2.5f,  127.0f};
    const DynamicInt8 q = QuantizeDynamicInt8(ties, 8);
    EXPECT_EQ(q.scale, 1.0f);
    EXPECT_EQ(FloatBits(q.zero_point), 0u);
    const float expected[8] = {-128.0f, -2.0f, -2.0f, 0.0f,
                               0.0f,    2.0f,  2.0f,  127.0f};
    for (int i = 0; i < 8; ++i) {
      EXPECT_EQ(FloatBits(q.integers[i]), FloatBits(expected[i])) << "i=" << i;
    }
  }
}

TEST(RotatedLinearPrologueReferenceTest, MatchesKroneckerAndDetectsTranspose) {
  struct Case {
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
  };
  const Case cases[] = {
      {48, 0, 0},   {64, 64, 0},  // m == 1
      {96, 16, 0},                // 1-stage, m == 6
      {600, 2, 0},                // 1-stage, m == 300 > 256
      {128, 16, 1},               // 2-stage, m == 8
      {108, 12, 1},               // non-power-of-two 2-stage, m == 9
  };
  DeterministicRng rng(9001u);
  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message() << "I=" << c.input_size << " d=" << c.d
                                      << " two_stage=" << c.two_stage);
    std::vector<uint16_t> x(static_cast<size_t>(c.input_size));
    for (uint16_t& v : x) {
      v = FloatToBf16Bits(rng.NextSigned() * 3.0f);
    }
    const std::vector<float> rot_d =
        c.d > 0 ? MakeNonSymmetricMatrix(c.d, 101u + c.d)
                : std::vector<float>{};
    const int32_t m = c.d > 0 ? c.input_size / c.d : 0;
    const std::vector<float> rot_m = c.two_stage != 0
                                         ? MakeNonSymmetricMatrix(m, 202u + m)
                                         : std::vector<float>{};

    const Shape shape = {1,           c.input_size, c.d,
                         c.two_stage, kQuantNone,   kEmitDequantized};
    const std::vector<float> rotated =
        RotateRowInKernelOrder(x.data(), rot_d.empty() ? nullptr : rot_d.data(),
                               rot_m.empty() ? nullptr : rot_m.data(), shape);
    const std::vector<double> dense =
        KroneckerDoubleReference(x.data(), c.input_size, c.d, c.two_stage,
                                 rot_d.empty() ? nullptr : rot_d.data(),
                                 rot_m.empty() ? nullptr : rot_m.data());
    ASSERT_EQ(rotated.size(), dense.size());
    double max_mag = 0.0;
    for (size_t i = 0; i < rotated.size(); ++i) {
      max_mag = std::fmax(max_mag, std::fabs(dense[i]));
      EXPECT_NEAR(rotated[i], dense[i], 1e-4 * std::fabs(dense[i]) + 1e-5);
    }
    ASSERT_GT(max_mag, 0.1);

    // Transpose controls: swapping rot_d or rot_m with its transpose must
    // produce a materially different rotated row.
    if (c.d > 1) {
      const std::vector<float> rot_d_t = TransposeMatrix(rot_d, c.d);
      const std::vector<float> rotated_t =
          RotateRowInKernelOrder(x.data(), rot_d_t.data(),
                                 rot_m.empty() ? nullptr : rot_m.data(), shape);
      EXPECT_GT(MaxAbsDiff(rotated, rotated_t),
                0.05f * static_cast<float>(max_mag));
    }
    if (c.two_stage != 0 && m > 1) {
      const std::vector<float> rot_m_t = TransposeMatrix(rot_m, m);
      const std::vector<float> rotated_t =
          RotateRowInKernelOrder(x.data(), rot_d.data(), rot_m_t.data(), shape);
      EXPECT_GT(MaxAbsDiff(rotated, rotated_t),
                0.05f * static_cast<float>(max_mag));
    }
  }
}

TEST(RotatedLinearPrologueReferenceTest,
     EmitModesAndQuantFormsAgreeOnContract) {
  constexpr int32_t kRows = 3;
  constexpr int32_t kInput = 96;
  constexpr int32_t kD = 12;
  constexpr int32_t kM = kInput / kD;
  DeterministicRng rng(4242u);
  std::vector<uint16_t> x(static_cast<size_t>(kRows) * kInput);
  for (uint16_t& v : x) {
    v = FloatToBf16Bits(rng.NextSigned() * 4.0f);
  }
  const std::vector<float> rot_d = MakeNonSymmetricMatrix(kD, 77u);
  const std::vector<float> rot_m = MakeNonSymmetricMatrix(kM, 88u);

  // QuantNone: row_scale == 1 and emit=0/1 are bit-identical.
  const Output none_e0 =
      RunPrologue({kRows, kInput, kD, 1, kQuantNone, kEmitDequantized},
                  x.data(), rot_d.data(), rot_m.data());
  const Output none_e1 =
      RunPrologue({kRows, kInput, kD, 1, kQuantNone, kEmitInteger}, x.data(),
                  rot_d.data(), rot_m.data());
  EXPECT_EQ(none_e0.activation_bf16, none_e1.activation_bf16);
  EXPECT_EQ(none_e0.row_scale, none_e1.row_scale);
  EXPECT_EQ(none_e0.row_sum, none_e1.row_sum);
  for (float s : none_e0.row_scale) {
    EXPECT_EQ(s, 1.0f);
  }

  // QuantMain and QuantAll: row_scale and row_sum are identical across emit=0
  // and emit=1, emit=1 outputs integers in [-255, 255], and emit=0 outputs
  // bf16(emit1 * row_scale).
  for (int32_t quant : {kQuantMain, kQuantAll}) {
    const Output e0 =
        RunPrologue({kRows, kInput, kD, 1, quant, kEmitDequantized}, x.data(),
                    rot_d.data(), rot_m.data());
    const Output e1 = RunPrologue({kRows, kInput, kD, 1, quant, kEmitInteger},
                                  x.data(), rot_d.data(), rot_m.data());
    for (int32_t r = 0; r < kRows; ++r) {
      EXPECT_EQ(FloatBits(e0.row_scale[r]), FloatBits(e1.row_scale[r]));
      EXPECT_EQ(FloatBits(e0.row_sum[r]), FloatBits(e1.row_sum[r]));
      EXPECT_GT(e0.row_scale[r], 0.0f);
      for (int32_t k = 0; k < kInput; ++k) {
        const size_t idx = static_cast<size_t>(r) * kInput + k;
        const float int_val = Bf16BitsToFloat(e1.activation_bf16[idx]);
        EXPECT_EQ(std::floor(int_val), int_val);
        EXPECT_GE(int_val, -255.0f);
        EXPECT_LE(int_val, 255.0f);
        EXPECT_EQ(e0.activation_bf16[idx],
                  FloatToBf16Bits(int_val * e0.row_scale[r]));
      }
    }
  }

  // QuantAll quantizes stage inputs so its row_sum differs slightly from
  // QuantMain's (proving stage quantization is active).
  const Output main_out =
      RunPrologue({kRows, kInput, kD, 1, kQuantMain, kEmitDequantized},
                  x.data(), rot_d.data(), rot_m.data());
  const Output all_out =
      RunPrologue({kRows, kInput, kD, 1, kQuantAll, kEmitDequantized}, x.data(),
                  rot_d.data(), rot_m.data());
  EXPECT_EQ(FloatBits(main_out.row_sum[0]), FloatBits(none_e0.row_sum[0]));
  EXPECT_NE(FloatBits(all_out.row_sum[0]), FloatBits(main_out.row_sum[0]));
}

TEST(RotatedLinearPrologueReferenceTest, RotationSupportsTilesAndRanges) {
  EXPECT_TRUE(RotationSupports({1, 2048, 64, 1, kRotationOutFp32}));
  EXPECT_TRUE(RotationSupports({8, 8192, 128, 1, kRotationOutBf16}));
  EXPECT_FALSE(RotationSupports({1, 64, 0, 0, kRotationOutFp32}));
  EXPECT_FALSE(RotationSupports({1, 8192, 16, 1, kRotationOutFp32}));
  EXPECT_TRUE(RotationSupports({1, 8192, 16, 0, kRotationOutFp32}));
  EXPECT_FALSE(RotationSupports({1, 64, 8, 1, 2}));

  // Automatic tiling: rows <= 8 tiles by work, rows > 8 uses 1 tile.
  EXPECT_EQ(RotationTiles({1, 4096, 64, 1, kRotationOutFp32}), 16);
  EXPECT_EQ(RotationTiles({8, 8192, 128, 1, kRotationOutFp32}), 32);
  EXPECT_EQ(RotationTiles({9, 8192, 128, 1, kRotationOutFp32}), 1);
  EXPECT_EQ(RotationTiles({1, 15, 5, 1, kRotationOutFp32}), 1);
  EXPECT_EQ(RotationTiles({1, 15, 5, 1, kRotationOutFp32}, /*forced=*/3), 3);

  // Tile ranges reduced across all tiles recover the exact row min/max.
  DeterministicRng rng(202612u);
  const int32_t rows = 3;
  const int32_t input_size = 108;
  const int32_t d = 12;
  const int32_t m = input_size / d;
  std::vector<uint16_t> x(static_cast<size_t>(rows) * input_size);
  for (uint16_t& v : x) v = FloatToBf16Bits(rng.NextSigned() * 3.0f);
  const std::vector<float> rot_d = MakeNonSymmetricMatrix(d, 311u);
  const std::vector<float> rot_m = MakeNonSymmetricMatrix(m, 312u);

  const RotationOutput rot_fp32 =
      RunRotation({rows, input_size, d, 1, kRotationOutFp32}, x.data(),
                  rot_d.data(), rot_m.data(), /*forced_tiles=*/3);
  ASSERT_EQ(rot_fp32.tiles, 3);
  ASSERT_EQ(rot_fp32.padded_tiles, 16);
  for (int32_t r = 0; r < rows; ++r) {
    float row_min = 0.0f;
    float row_max = 0.0f;
    for (int32_t k = 0; k < input_size; ++k) {
      const float v =
          rot_fp32.output_fp32[static_cast<size_t>(r) * input_size + k];
      row_min = std::fmin(row_min, v);
      row_max = std::fmax(row_max, v);
    }
    float tile_min = 0.0f;
    float tile_max = 0.0f;
    for (int32_t t = 0; t < rot_fp32.padded_tiles; ++t) {
      const size_t idx =
          (static_cast<size_t>(r) * rot_fp32.padded_tiles + t) * 2;
      if (t >= rot_fp32.tiles) {
        EXPECT_EQ(FloatBits(rot_fp32.tile_ranges[idx + 0]), 0u);
        EXPECT_EQ(FloatBits(rot_fp32.tile_ranges[idx + 1]), 0u);
      }
      tile_min = std::fmin(tile_min, rot_fp32.tile_ranges[idx + 0]);
      tile_max = std::fmax(tile_max, rot_fp32.tile_ranges[idx + 1]);
    }
    EXPECT_EQ(FloatBits(tile_min), FloatBits(row_min));
    EXPECT_EQ(FloatBits(tile_max), FloatBits(row_max));
  }
}

TEST(RotatedLinearPrologueReferenceTest,
     CodesOffsetIsABijectionOfTheGemmTileLayout) {
  for (const int32_t rows : {128, 384, 1024}) {
    for (const int32_t input_size : {128, 384, 8192}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " input_size=" << input_size);
      const size_t total = static_cast<size_t>(rows) * input_size;
      std::vector<uint8_t> seen(total, 0);
      size_t mismatches = 0;
      size_t repeats = 0;
      for (int32_t row = 0; row < rows; ++row) {
        for (int32_t k = 0; k < input_size; ++k) {
          const size_t offset = CodesOffset(row, k, input_size);
          ASSERT_LT(offset, total) << "row=" << row << " k=" << k;
          repeats += seen[offset];
          seen[offset] = 1;
          // The GEMM prep kernel's index of the code: the row's tile, the
          // chunk of 128 input dims, the row of the tile, the dim of the
          // chunk.
          const size_t tile = static_cast<size_t>(row) / 128;
          const size_t prep = tile * 128 * input_size +
                              static_cast<size_t>(k / 128) * 16384 +
                              static_cast<size_t>(row % 128) * 128 + k % 128;
          mismatches += offset != prep ? 1 : 0;
        }
      }
      EXPECT_EQ(repeats, 0u);
      EXPECT_EQ(mismatches, 0u);
    }
  }
  // A tile's chunk holds its 128 rows' 128 dims side by side.
  EXPECT_EQ(CodesOffset(0, 0, 256), 0u);
  EXPECT_EQ(CodesOffset(0, 127, 256), 127u);
  EXPECT_EQ(CodesOffset(1, 0, 256), 128u);
  EXPECT_EQ(CodesOffset(0, 128, 256), 16384u);
  EXPECT_EQ(CodesOffset(128, 0, 256), 32768u);
  EXPECT_EQ(CodesOffset(129, 130, 256), 32768u + 16384u + 128u + 2u);
}

TEST(RotatedLinearPrologueReferenceTest,
     FusedCodesReferenceEqualsLegacyReference) {
  // The codes path stores q with the zero point as the row's offset; the
  // path it replaces stores a = q - zp in BF16 and the GEMM's prep turns it
  // into a + c with c = -128 - min(0, min a). For any weights w the GEMM's
  // integer is the same: sum q w - zp W == sum (a + c) w - c W == sum a w.
  struct Case {
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
  };
  const Case cases[] = {{128, 8, 1}, {128, 16, 0}, {256, 16, 1}, {384, 128, 0}};
  constexpr int32_t kRows = 128;
  for (const Case& c : cases) {
    SCOPED_TRACE(::testing::Message() << "I=" << c.input_size << " d=" << c.d
                                      << " two_stage=" << c.two_stage);
    const int32_t m = c.input_size / c.d;
    DeterministicRng rng(9000u + c.input_size + c.d);
    std::vector<uint16_t> x(static_cast<size_t>(kRows) * c.input_size);
    for (size_t i = 0; i < x.size(); ++i) {
      const int32_t row = static_cast<int32_t>(i / c.input_size);
      float value = rng.NextSigned() * 3.0f;
      if (i % 61 == 0) value *= 20.0f;              // outliers
      if (row % 8 == 1) value = 0.0f;               // a row of zeros
      if (row % 8 == 2) value = std::fabs(value);   // nothing below zero
      if (row % 8 == 3) value = -std::fabs(value);  // nothing above zero
      x[i] = FloatToBf16Bits(value);
    }
    x[static_cast<size_t>(c.input_size) + 3] = 0x8000u;  // -0.0 in a zero row
    const std::vector<float> rot_d = MakeNonSymmetricMatrix(c.d, 31u + c.d);
    const std::vector<float> rot_m = c.two_stage != 0
                                         ? MakeNonSymmetricMatrix(m, 47u + m)
                                         : std::vector<float>{};
    const Shape shape = {kRows,       c.input_size, c.d,
                         c.two_stage, kQuantMain,   kEmitInteger};
    const float* rot_m_ptr = c.two_stage != 0 ? rot_m.data() : nullptr;
    const Output legacy = RunPrologue(shape, x.data(), rot_d.data(), rot_m_ptr);
    const CodesOutput fused =
        RunPrologueCodes(shape, x.data(), rot_d.data(), rot_m_ptr);
    ASSERT_EQ(fused.codes.size(), x.size());
    for (int32_t r = 0; r < kRows; ++r) {
      SCOPED_TRACE(::testing::Message() << "row=" << r);
      const size_t row_at = static_cast<size_t>(r) * c.input_size;
      EXPECT_EQ(FloatBits(fused.row_scale[r]), FloatBits(legacy.row_scale[r]));
      EXPECT_EQ(FloatBits(fused.row_sum[r]), FloatBits(legacy.row_sum[r]));
      const int32_t zp = fused.row_offset[r];
      EXPECT_GE(zp, -128);
      EXPECT_LE(zp, 127);
      // The prep kernel's offset of the legacy integers.
      int32_t lowest = 0;
      for (int32_t k = 0; k < c.input_size; ++k) {
        const int32_t a = static_cast<int32_t>(
            std::lrint(Bf16BitsToFloat(legacy.activation_bf16[row_at + k])));
        lowest = a < lowest ? a : lowest;
      }
      const int32_t prep_offset = -128 - lowest;
      int64_t weight_sum = 0;
      int64_t fused_sum = 0;
      int64_t legacy_sum = 0;
      int64_t plain_sum = 0;
      size_t wrong = 0;
      for (int32_t k = 0; k < c.input_size; ++k) {
        const int32_t a = static_cast<int32_t>(
            std::lrint(Bf16BitsToFloat(legacy.activation_bf16[row_at + k])));
        const int32_t q = fused.codes[CodesOffset(r, k, c.input_size)];
        wrong += (q - zp != a) ? 1 : 0;
        const int32_t prep_code = a + prep_offset;
        wrong += (prep_code < -128 || prep_code > 127) ? 1 : 0;
        const int32_t w = static_cast<int32_t>(rng.NextSigned() * 127.0f);
        weight_sum += w;
        fused_sum += static_cast<int64_t>(q) * w;
        legacy_sum += static_cast<int64_t>(prep_code) * w;
        plain_sum += static_cast<int64_t>(a) * w;
      }
      EXPECT_EQ(wrong, 0u);
      EXPECT_EQ(fused_sum - static_cast<int64_t>(zp) * weight_sum, plain_sum);
      EXPECT_EQ(legacy_sum - static_cast<int64_t>(prep_offset) * weight_sum,
                plain_sum);
      if (r % 8 == 1) {
        // A row of zeros: range 0, scale 0, every code the zero point -128.
        EXPECT_EQ(FloatBits(fused.row_scale[r]), 0u);
        EXPECT_EQ(zp, -128);
        EXPECT_EQ(plain_sum, 0);
      }
    }
  }
}

TEST(RotatedLinearPrologueReferenceTest,
     UnrotatedCodesReferenceQuantizesTheRowsOfX) {
  constexpr int32_t kRows = 128;
  constexpr int32_t kInput = 384;
  DeterministicRng rng(9400u);
  std::vector<uint16_t> x(static_cast<size_t>(kRows) * kInput);
  for (size_t i = 0; i < x.size(); ++i) {
    const int32_t row = static_cast<int32_t>(i / kInput);
    float value = rng.NextSigned() * 3.0f;
    if (i % 61 == 0) value *= 20.0f;
    if (row % 8 == 1) value = 0.0f;
    if (row % 8 == 2) value = std::fabs(value);
    if (row % 8 == 3) value = -std::fabs(value);
    // Small integers: their sums are exact in any order.
    if (row % 8 == 4) value = std::round(value * 4.0f);
    x[i] = FloatToBf16Bits(value);
  }
  const Shape shape = {kRows, kInput, 0, 0, kQuantMain, kEmitInteger};
  const Output legacy = RunPrologue(shape, x.data(), nullptr, nullptr);
  const CodesOutput codes = RunUnrotatedCodes(kRows, kInput, x.data());
  for (int32_t r = 0; r < kRows; ++r) {
    SCOPED_TRACE(::testing::Message() << "row=" << r);
    const size_t row_at = static_cast<size_t>(r) * kInput;
    EXPECT_EQ(FloatBits(codes.row_scale[r]), FloatBits(legacy.row_scale[r]));
    size_t wrong = 0;
    double exact_sum = 0.0;
    double abs_sum = 0.0;
    for (int32_t k = 0; k < kInput; ++k) {
      const int32_t a = static_cast<int32_t>(
          std::lrint(Bf16BitsToFloat(legacy.activation_bf16[row_at + k])));
      const int32_t q = codes.codes[CodesOffset(r, k, kInput)];
      wrong += (q - codes.row_offset[r] != a) ? 1 : 0;
      const double value = Bf16BitsToFloat(x[row_at + k]);
      exact_sum += value;
      abs_sum += std::fabs(value);
    }
    EXPECT_EQ(wrong, 0u);
    // The two orders of the row sum agree to the rounding of their additions,
    // and exactly where every partial sum is exact.
    EXPECT_NEAR(codes.row_sum[r], exact_sum, 1e-6 * abs_sum + 1e-30);
    EXPECT_NEAR(legacy.row_sum[r], exact_sum, 1e-6 * abs_sum + 1e-30);
    if (r % 8 == 4 || r % 8 == 1) {
      EXPECT_EQ(FloatBits(codes.row_sum[r]), FloatBits(legacy.row_sum[r]));
      EXPECT_EQ(static_cast<double>(codes.row_sum[r]), exact_sum);
    }
  }
}

// An orthogonal matrix [n, n]: random rows made orthonormal one after the
// other, in double.
std::vector<float> MakeOrthogonalMatrix(int32_t n, uint32_t seed) {
  DeterministicRng rng(seed);
  std::vector<double> a(static_cast<size_t>(n) * n);
  for (double& value : a) {
    // A sum of uniforms: near enough a normal for the rows to have no
    // preferred direction.
    value = rng.NextSigned() + rng.NextSigned() + rng.NextSigned();
  }
  for (int32_t r = 0; r < n; ++r) {
    double* row = a.data() + static_cast<size_t>(r) * n;
    for (int pass = 0; pass < 2; ++pass) {
      for (int32_t p = 0; p < r; ++p) {
        const double* other = a.data() + static_cast<size_t>(p) * n;
        double dot = 0.0;
        for (int32_t c = 0; c < n; ++c) dot += row[c] * other[c];
        for (int32_t c = 0; c < n; ++c) row[c] -= dot * other[c];
      }
    }
    double norm = 0.0;
    for (int32_t c = 0; c < n; ++c) norm += row[c] * row[c];
    norm = std::sqrt(norm);
    for (int32_t c = 0; c < n; ++c) row[c] /= norm;
  }
  std::vector<float> out(a.size());
  for (size_t i = 0; i < a.size(); ++i) out[i] = static_cast<float>(a[i]);
  return out;
}

// The worst of the model's rows against the FP32 reference's, over the three
// shapes of the tensor-core kernel a model has.
struct ModelDeviation {
  double rms = 0.0;
  double max = 0.0;
  double scale = 0.0;
  double row_sum = 0.0;
  int32_t zero_point = 0;
  int64_t codes_differ = 0;
  int64_t codes_far = 0;
  int64_t elements = 0;
  bool zero_rows_kept = true;
};

ModelDeviation MeasureTf32Model(bool split, bool toward_zero) {
  struct Dims {
    int32_t m;
    int32_t d;
    int32_t rows;
  };
  const Dims dims[] = {{64, 128, 12}, {64, 64, 24}, {32, 64, 48}};
  ModelDeviation worst;
  for (const Dims& dim : dims) {
    const int32_t n = dim.m * dim.d;
    const std::vector<float> rot_d = MakeOrthogonalMatrix(dim.d, 9700u + dim.d);
    const std::vector<float> rot_m = MakeOrthogonalMatrix(dim.m, 9800u + dim.m);
    const Shape shape = {1, n, dim.d, 1, kQuantMain, kEmitInteger};
    DeterministicRng rng(9900u + n);
    std::vector<uint16_t> x(static_cast<size_t>(n));
    for (int32_t r = 0; r < dim.rows; ++r) {
      const float amplitude = r % 3 == 0 ? 3.0f : 1.0f;
      for (int32_t k = 0; k < n; ++k) {
        float value = (rng.NextSigned() + rng.NextSigned() + rng.NextSigned()) *
                      amplitude;
        if (r % 2 == 0 && k % 173 == 0) value *= 24.0f;  // outliers
        if (r % 12 == 5) value = 0.0f;                   // a row of zeros
        x[static_cast<size_t>(k)] = FloatToBf16Bits(value);
      }
      const std::vector<float> reference =
          RotateRowInKernelOrder(x.data(), rot_d.data(), rot_m.data(), shape);
      const std::vector<float> model = RotateRowTf32Model(
          x.data(), rot_d.data(), rot_m.data(), shape, split, toward_zero);
      const RowDeviation row =
          DeviationOfRow(model.data(), reference.data(), n);
      worst.rms = std::fmax(worst.rms, row.rms);
      worst.max = std::fmax(worst.max, row.max);
      worst.scale = std::fmax(worst.scale, row.scale);
      worst.row_sum = std::fmax(worst.row_sum, row.row_sum);
      worst.zero_point =
          row.zero_point > worst.zero_point ? row.zero_point : worst.zero_point;
      worst.codes_differ += row.codes_differ;
      worst.codes_far += row.codes_far;
      worst.elements += n;
      worst.zero_rows_kept = worst.zero_rows_kept && row.zero_row_kept;
    }
  }
  return worst;
}

TEST(RotatedLinearPrologueReferenceTest, Tf32HalvesSplitAnOperand) {
  // hi keeps 11 significant bits, rounding half away from zero; the halves
  // give the operand back to 2^-22 of it, exactly when it has no more than
  // 22 significant bits.
  EXPECT_EQ(Tf32Hi(1.0f), 1.0f);
  EXPECT_EQ(Tf32Lo(1.0f), 0.0f);
  EXPECT_EQ(Tf32Hi(-0.125f), -0.125f);
  EXPECT_EQ(Tf32Hi(0.0f), 0.0f);
  EXPECT_EQ(Tf32Hi(1.0f + 1.0f / 1024.0f), 1.0f + 1.0f / 1024.0f);
  EXPECT_EQ(Tf32Hi(1.0f + 1.0f / 2048.0f), 1.0f + 1.0f / 1024.0f);
  EXPECT_EQ(Tf32Hi(-1.0f - 1.0f / 2048.0f), -1.0f - 1.0f / 1024.0f);
  EXPECT_EQ(Tf32Hi(1.0f + 1.0f / 4096.0f), 1.0f);
  EXPECT_EQ(FloatBits(Tf32Hi(-0.0f)), 0x80000000u);
  // Non-finite values keep their class (A6): 0x7FFFFFFF must remain NaN rather
  // than overflowing into -0.0.
  auto bits_to_float = [](uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
  };
  EXPECT_TRUE(std::isnan(Tf32Hi(bits_to_float(0x7FC00000u))));
  EXPECT_TRUE(std::isnan(Tf32Hi(bits_to_float(0x7FFFFFFFu))));
  EXPECT_TRUE(std::isnan(Tf32Hi(bits_to_float(0x7F800001u))));
  EXPECT_TRUE(std::isnan(Tf32Hi(bits_to_float(0xFFFFFFFFu))));
  EXPECT_EQ(FloatBits(Tf32Hi(bits_to_float(0x7F800000u))), 0x7F800000u);
  EXPECT_EQ(FloatBits(Tf32Hi(bits_to_float(0xFF800000u))), 0xFF800000u);
  // Max normal rounds up to +inf/-inf under half-away.
  EXPECT_EQ(FloatBits(Tf32Hi(bits_to_float(0x7F7FFFFFu))), 0x7F800000u);
  EXPECT_EQ(FloatBits(Tf32Hi(bits_to_float(0xFF7FFFFFu))), 0xFF800000u);
  // BF16 values have 8 significant bits: hi is the value.
  DeterministicRng rng(9600u);
  for (int i = 0; i < 1000; ++i) {
    const float bf16 =
        Bf16BitsToFloat(FloatToBf16Bits(rng.NextSigned() * 100.0f));
    EXPECT_EQ(Tf32Hi(bf16), bf16);
    EXPECT_EQ(Tf32Lo(bf16), 0.0f);
    const float value = rng.NextSigned() * 3.0f + rng.NextSigned() * 1e-3f;
    const float hi = Tf32Hi(value);
    const float lo = Tf32Lo(value);
    EXPECT_EQ(FloatBits(hi) & 0x1FFFu, 0u);
    EXPECT_EQ(FloatBits(lo) & 0x1FFFu, 0u);
    EXPECT_LE(std::fabs(value - hi), std::fabs(value) / 2048.0f);
    EXPECT_LE(std::fabs(static_cast<double>(value) - hi - lo),
              std::fabs(static_cast<double>(value)) / 4194304.0);
    // 22 significant bits: the halves are the value.
    const float short_value = Tf32Hi(value) + Tf32Lo(value);
    EXPECT_EQ(Tf32Hi(short_value) + Tf32Lo(short_value), short_value);
  }
}

TEST(RotatedLinearPrologueReferenceTest, Tf32SplitModelMeetsBounds) {
  // The bounds the tensor-core rotation is held to on a device leave the
  // model of its arithmetic a factor of five, whether a step's sum is
  // rounded to nearest or toward zero.
  constexpr double kMargin = 5.0;
  for (const bool toward_zero : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "toward_zero=" << toward_zero);
    const ModelDeviation worst = MeasureTf32Model(/*split=*/true, toward_zero);
    EXPECT_LE(worst.rms * kMargin, kTcMaxRowRms);
    EXPECT_LE(worst.max * kMargin, kTcMaxRowMax);
    EXPECT_LE(worst.scale * kMargin, kTcMaxScale);
    EXPECT_LE(worst.row_sum * kMargin, kTcMaxRowSum);
    EXPECT_LE(worst.zero_point, 1);
    EXPECT_EQ(worst.codes_far, 0);
    EXPECT_LE(static_cast<double>(worst.codes_differ) * kMargin,
              kTcMaxCodesDiffer * static_cast<double>(worst.elements));
    EXPECT_TRUE(worst.zero_rows_kept);
    EXPECT_GE(worst.elements, 250000);
  }
}

TEST(RotatedLinearPrologueReferenceTest, SinglePassTf32ModelViolatesBounds) {
  // Without the lo products (operands rounded to TF32 once) the rows are past
  // the bound by more than a factor of ten: why the kernel multiplies them.
  for (const bool toward_zero : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "toward_zero=" << toward_zero);
    const ModelDeviation worst = MeasureTf32Model(/*split=*/false, toward_zero);
    EXPECT_GE(worst.rms, 10.0 * kTcMaxRowRms);
    EXPECT_GE(static_cast<double>(worst.codes_differ),
              10.0 * kTcMaxCodesDiffer * static_cast<double>(worst.elements));
  }
}

TEST(RotatedLinearPrologueReferenceTest, Tf32ModelIsExactWhereItsSumsAre) {
  // Signed permutations: every sum is one value of x, with its sign. Entries
  // of +-1/8 and +-1/1024 over small integers: every partial sum is exact in
  // FP32 in any order. The model then gives the FP32 chains' values, as the
  // kernel must.
  constexpr int32_t kD = 32;
  constexpr int32_t kM = 16;
  constexpr int32_t kInput = kD * kM;
  DeterministicRng rng(9950u);
  std::vector<float> perm_d(static_cast<size_t>(kD) * kD, 0.0f);
  std::vector<float> perm_m(static_cast<size_t>(kM) * kM, 0.0f);
  for (int32_t r = 0; r < kD; ++r) {
    perm_d[static_cast<size_t>(r) * kD + (r * 7 + 3) % kD] =
        rng.NextSigned() < 0.0f ? -1.0f : 1.0f;
  }
  for (int32_t r = 0; r < kM; ++r) {
    perm_m[static_cast<size_t>(r) * kM + (r * 5 + 1) % kM] =
        rng.NextSigned() < 0.0f ? -1.0f : 1.0f;
  }
  std::vector<float> dyadic_d(perm_d.size());
  std::vector<float> dyadic_m(perm_m.size());
  for (float& value : dyadic_d) {
    const float magnitude = rng.NextSigned() < 0.0f ? 0.125f : 1.0f / 1024.0f;
    value = rng.NextSigned() < 0.0f ? -magnitude : magnitude;
  }
  for (float& value : dyadic_m) {
    value = rng.NextSigned() < 0.0f ? -0.125f : 0.125f;
  }
  std::vector<uint16_t> x(static_cast<size_t>(kInput));
  std::vector<uint16_t> integers(static_cast<size_t>(kInput));
  for (int32_t k = 0; k < kInput; ++k) {
    x[static_cast<size_t>(k)] = FloatToBf16Bits(rng.NextSigned() * 5.0f);
    integers[static_cast<size_t>(k)] =
        FloatToBf16Bits(std::round(rng.NextSigned() * 15.0f));
  }
  const Shape shape = {1, kInput, kD, 1, kQuantMain, kEmitInteger};
  for (const bool toward_zero : {false, true}) {
    const std::vector<float> permuted = RotateRowTf32Model(
        x.data(), perm_d.data(), perm_m.data(), shape, true, toward_zero);
    const std::vector<float> permuted_ref =
        RotateRowInKernelOrder(x.data(), perm_d.data(), perm_m.data(), shape);
    const std::vector<float> dyadic =
        RotateRowTf32Model(integers.data(), dyadic_d.data(), dyadic_m.data(),
                           shape, true, toward_zero);
    const std::vector<float> dyadic_ref = RotateRowInKernelOrder(
        integers.data(), dyadic_d.data(), dyadic_m.data(), shape);
    size_t lo_used = 0;
    for (int32_t k = 0; k < kInput; ++k) {
      EXPECT_EQ(permuted[k], permuted_ref[k]) << "k=" << k;
      EXPECT_EQ(dyadic[k], dyadic_ref[k]) << "k=" << k;
    }
    // The dyadic rows need the lo half of stage d's results: some of them
    // have more than TF32's 11 bits.
    const Shape one_stage = {1, kInput, kD, 0, kQuantMain, kEmitInteger};
    const std::vector<float> y = RotateRowInKernelOrder(
        integers.data(), dyadic_d.data(), nullptr, one_stage);
    for (const float value : y) lo_used += Tf32Lo(value) != 0.0f ? 1 : 0;
    EXPECT_GT(lo_used, 0u);
  }
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_prologue_reference
