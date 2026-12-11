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

}  // namespace
}  // namespace litert::nvidia::rotated_linear_prologue_reference
