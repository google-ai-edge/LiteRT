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

#include "litert/vendors/nvidia/trtllm/moe_int8_reference.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia::moe_int8_reference {
namespace {

uint32_t FloatBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float BitsToFloat(uint32_t bits) {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

double BruteForceGelu(double x, int gate) {
  if (gate == 3) {
    return x / (1.0 + std::exp(-x));
  }
  if (gate == 1) {
    const double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(inner));
  }
  return 0.5 * x * (1.0 + std::erf(x * 0.70710678118654752));
}

// Independent double-precision evaluation directly from the mathematical
// definition (linear accumulation, no warp tree).
std::vector<double> BruteForceMoe(const Shape& shape, const Weights& weights,
                                  const uint16_t* activation_bf16,
                                  const int32_t* top_indices,
                                  const float* top_weights,
                                  const float* per_expert_scale) {
  std::vector<double> out(
      static_cast<size_t>(shape.rows) * static_cast<size_t>(shape.model_dim),
      0.0);
  for (int r = 0; r < shape.rows; ++r) {
    for (int j = 0; j < shape.top_k; ++j) {
      const size_t pair = static_cast<size_t>(r) * shape.top_k + j;
      const int32_t e = top_indices[pair];
      if (e < 0 || e >= shape.experts) continue;
      std::vector<double> h(static_cast<size_t>(shape.hidden_dim), 0.0);
      for (int o = 0; o < shape.hidden_dim; ++o) {
        const size_t wrow = static_cast<size_t>(o) * shape.experts + e;
        double g = 0.0;
        double u = 0.0;
        for (int k = 0; k < shape.model_dim; ++k) {
          const double x = Bf16BitsToFloat(
              activation_bf16[static_cast<size_t>(r) * shape.model_dim + k]);
          g +=
              x * static_cast<double>(weights.gate[wrow * shape.model_dim + k]);
          u += x * static_cast<double>(weights.up[wrow * shape.model_dim + k]);
        }
        g *= static_cast<double>(weights.gate_scale[wrow]);
        u *= static_cast<double>(weights.up_scale[wrow]);
        h[static_cast<size_t>(o)] = BruteForceGelu(g, shape.gate) * u;
      }
      const double w = static_cast<double>(top_weights[pair]) *
                       static_cast<double>(per_expert_scale[e]);
      for (int o = 0; o < shape.model_dim; ++o) {
        const size_t wrow = static_cast<size_t>(o) * shape.experts + e;
        double d = 0.0;
        for (int k = 0; k < shape.hidden_dim; ++k) {
          d += h[static_cast<size_t>(k)] *
               static_cast<double>(weights.down[wrow * shape.hidden_dim + k]);
        }
        d *= static_cast<double>(weights.down_scale[wrow]);
        out[static_cast<size_t>(r) * shape.model_dim + o] += w * d;
      }
    }
  }
  return out;
}

TEST(MoeInt8ReferenceTest, Bf16RoundToNearestEvenAndUlpDistance) {
  EXPECT_EQ(FloatToBf16Bits(0.0f), 0x0000u);
  EXPECT_EQ(FloatToBf16Bits(-0.0f), 0x8000u);
  EXPECT_EQ(FloatToBf16Bits(1.0f), 0x3f80u);
  EXPECT_EQ(FloatToBf16Bits(-1.0f), 0xbf80u);
  EXPECT_EQ(FloatToBf16Bits(127.0f), 0x42feu);
  EXPECT_EQ(FloatToBf16Bits(-128.0f), 0xc300u);

  // Exact ties round to even mantissa LSB.
  EXPECT_EQ(FloatToBf16Bits(BitsToFloat(0x3f808000u)), 0x3f80u);
  EXPECT_EQ(FloatToBf16Bits(BitsToFloat(0x3f818000u)), 0x3f82u);
  // Just above tie rounds up even from an even LSB.
  EXPECT_EQ(FloatToBf16Bits(BitsToFloat(0x3f808001u)), 0x3f81u);
  // Negative tie rounds to even.
  EXPECT_EQ(FloatToBf16Bits(BitsToFloat(0xbf808000u)), 0xbf80u);
  EXPECT_EQ(FloatToBf16Bits(BitsToFloat(0xbf818000u)), 0xbf82u);

  // ULP distance: signed zeros match, adjacent values differ by 1.
  EXPECT_EQ(Bf16UlpDistance(0x0000u, 0x8000u), 0);
  EXPECT_EQ(Bf16UlpDistance(0x3f80u, 0x3f81u), 1);
  EXPECT_EQ(Bf16UlpDistance(0xbf80u, 0xbf81u), 1);
  EXPECT_EQ(Bf16UlpDistance(0x0001u, 0x8001u), 2);
}

TEST(MoeInt8ReferenceTest, DotProductExactForIntegersAndExtremeCodes) {
  constexpr int kDim = 544;  // > kHiddenThreads * kChunk (512): multi-iteration
  std::vector<float> x(kDim);
  std::vector<int8_t> w(kDim);
  int64_t exact = 0;
  for (int i = 0; i < kDim; ++i) {
    const int xv = (i % 5) - 2;  // exact small integers
    const int8_t wv = (i % 4 == 0)   ? static_cast<int8_t>(-128)
                      : (i % 4 == 1) ? static_cast<int8_t>(127)
                      : (i % 4 == 2) ? static_cast<int8_t>(-1)
                                     : static_cast<int8_t>(1);
    x[static_cast<size_t>(i)] = static_cast<float>(xv);
    w[static_cast<size_t>(i)] = wv;
    exact += static_cast<int64_t>(xv) * static_cast<int64_t>(wv);
  }
  EXPECT_EQ(
      DotProductInt8InKernelOrder(x.data(), w.data(), kDim, kHiddenThreads),
      static_cast<float>(exact));
  EXPECT_EQ(
      DotProductInt8InKernelOrder(x.data(), w.data(), kDim, kDownSlotThreads),
      static_cast<float>(exact));
}

TEST(MoeInt8ReferenceTest, DotProductFollowsWarpTreeReductionOrder) {
  // Construct values that cancel cleanly in warp-tree order but would lose
  // precision if summed linearly from index 0:
  //   warp 0 (chunk 0, elem 0): +16777216.0f (2^24)
  //   warp 0 (chunk 16, elem 0): -16777216.0f (cancels at offset=16 in warp 0)
  //   warp 1 (chunk 32, elem 0): +1.0f
  // Linear sum: ((2^24 + (-2^24)) + 1) = 1, whereas if +1 is in chunk 1:
  //   chunk 0 = +2^24, chunk 1 = +1.0f, chunk 16 = -2^24.
  // Linear order: ((2^24 + 1.0f) - 2^24) = 0.0f (1.0f lost into 2^24).
  // Warp tree (offset 16 first): (chunk 0 + chunk 16) = 0.0f, then + chunk 1
  //   = 1.0f!
  constexpr int kDim = 256;
  std::vector<float> x(kDim, 0.0f);
  std::vector<int8_t> w(kDim, 1);
  x[0 * kChunk] = 16777216.0f;
  x[1 * kChunk] = 1.0f;
  x[16 * kChunk] = -16777216.0f;
  EXPECT_EQ(
      DotProductInt8InKernelOrder(x.data(), w.data(), kDim, kHiddenThreads),
      1.0f);
  EXPECT_EQ(
      DotProductInt8InKernelOrder(x.data(), w.data(), kDim, kDownSlotThreads),
      1.0f);
}

TEST(MoeInt8ReferenceTest, MatchesBruteForceAcrossGatesRowsAndExtremeCodes) {
  for (int gate : {1, 2, 3}) {
    for (int rows : {1, 3, 8, 128, 257}) {
      SCOPED_TRACE(::testing::Message() << "gate=" << gate << " rows=" << rows);
      const Shape shape{rows,
                        /*top_k=*/2,
                        /*experts=*/4,
                        /*model_dim=*/32,
                        /*hidden_dim=*/48,
                        gate};
      std::vector<int8_t> gate_w(static_cast<size_t>(shape.hidden_dim) *
                                 shape.experts * shape.model_dim);
      std::vector<int8_t> up_w(gate_w.size());
      std::vector<int8_t> down_w(static_cast<size_t>(shape.model_dim) *
                                 shape.experts * shape.hidden_dim);
      for (size_t i = 0; i < gate_w.size(); ++i) {
        if (i % 29 == 0) {
          gate_w[i] = -128;
          up_w[i] = 127;
        } else if (i % 31 == 0) {
          gate_w[i] = 127;
          up_w[i] = -128;
        } else {
          gate_w[i] =
              static_cast<int8_t>(static_cast<int>((i * 37) % 256) - 128);
          up_w[i] =
              static_cast<int8_t>(static_cast<int>((i * 53 + 11) % 256) - 128);
        }
      }
      for (size_t i = 0; i < down_w.size(); ++i) {
        if (i % 23 == 0) {
          down_w[i] = -128;
        } else if (i % 29 == 0) {
          down_w[i] = 127;
        } else {
          down_w[i] =
              static_cast<int8_t>(static_cast<int>((i * 41 + 7) % 256) - 128);
        }
      }
      std::vector<float> gate_s(static_cast<size_t>(shape.hidden_dim) *
                                shape.experts);
      std::vector<float> up_s(gate_s.size());
      std::vector<float> down_s(static_cast<size_t>(shape.model_dim) *
                                shape.experts);
      for (size_t i = 0; i < gate_s.size(); ++i) {
        gate_s[i] = 0.004f + 0.0003f * static_cast<float>(i % 19);
        up_s[i] = 0.005f + 0.0002f * static_cast<float>((i * 3) % 17);
      }
      for (size_t i = 0; i < down_s.size(); ++i) {
        down_s[i] = 0.003f + 0.0004f * static_cast<float>((i * 5) % 13);
      }
      std::vector<uint16_t> act(static_cast<size_t>(shape.rows) *
                                shape.model_dim);
      for (size_t i = 0; i < act.size(); ++i) {
        const float v =
            static_cast<float>(static_cast<int>((i * 17 + 3) % 41) - 20) / 9.0f;
        act[i] = FloatToBf16Bits(v);
      }
      std::vector<int32_t> top_indices(static_cast<size_t>(shape.rows) *
                                       shape.top_k);
      std::vector<float> top_weights(top_indices.size());
      for (int r = 0; r < shape.rows; ++r) {
        // Include duplicate experts on some rows to check independent slots.
        top_indices[static_cast<size_t>(r) * 2] = r % shape.experts;
        top_indices[static_cast<size_t>(r) * 2 + 1] =
            (r % 5 == 0) ? (r % shape.experts) : ((r + 1) % shape.experts);
        top_weights[static_cast<size_t>(r) * 2] = 0.65f;
        top_weights[static_cast<size_t>(r) * 2 + 1] = 0.35f;
      }
      const std::vector<float> expert_scale = {1.0f, 0.85f, 1.15f, 0.9f};
      const Weights weights{gate_w.data(), up_w.data(), down_w.data(),
                            gate_s.data(), up_s.data(), down_s.data()};
      const std::vector<uint16_t> ref_bf16 =
          MoeInt8EndToEndBf16(shape, weights, act.data(), top_indices.data(),
                              top_weights.data(), expert_scale.data());
      const std::vector<double> brute =
          BruteForceMoe(shape, weights, act.data(), top_indices.data(),
                        top_weights.data(), expert_scale.data());
      ASSERT_EQ(ref_bf16.size(), brute.size());
      for (size_t i = 0; i < ref_bf16.size(); ++i) {
        const uint16_t brute_bf16 =
            FloatToBf16Bits(static_cast<float>(brute[i]));
        EXPECT_LE(Bf16UlpDistance(ref_bf16[i], brute_bf16), 1) << "i=" << i;
      }
    }
  }
}

TEST(MoeInt8ReferenceTest, OutOfRangeExpertIndicesZeroHiddenAndSkipCombine) {
  const Shape shape{/*rows=*/3,       /*top_k=*/2,       /*experts=*/4,
                    /*model_dim=*/16, /*hidden_dim=*/16, /*gate=*/1};
  const std::vector<int8_t> gate_w(
      static_cast<size_t>(shape.hidden_dim) * shape.experts * shape.model_dim,
      127);
  const std::vector<int8_t> up_w(gate_w.size(), -128);
  const std::vector<int8_t> down_w(
      static_cast<size_t>(shape.model_dim) * shape.experts * shape.hidden_dim,
      1);
  const std::vector<float> gate_s(
      static_cast<size_t>(shape.hidden_dim) * shape.experts, 0.01f);
  const std::vector<float> up_s(gate_s.size(), 0.01f);
  const std::vector<float> down_s(
      static_cast<size_t>(shape.model_dim) * shape.experts, 0.01f);
  const std::vector<uint16_t> act(
      static_cast<size_t>(shape.rows) * shape.model_dim, FloatToBf16Bits(1.0f));
  // Row 0: both out of range (-1, 4).
  // Row 1: slot 0 valid (2), slot 1 out of range (99).
  // Row 2: slot 0 out of range (-5), slot 1 valid (1).
  const std::vector<int32_t> top_indices = {-1, 4, 2, 99, -5, 1};
  const float kNan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> top_weights = {kNan, kNan, 0.5f, kNan, kNan, 0.75f};
  const std::vector<float> expert_scale = {1.0f, 1.0f, 1.0f, 1.0f};
  const Weights weights{gate_w.data(), up_w.data(), down_w.data(),
                        gate_s.data(), up_s.data(), down_s.data()};

  std::vector<float> half_gu;
  const std::vector<float> hidden =
      MoeInt8Hidden(shape, weights, act.data(), top_indices.data(), &half_gu);
  ASSERT_EQ(half_gu.size(), hidden.size());
  const float expected_valid_half_gu =
      0.5f * std::fabs((16.0f * 127.0f * 0.01f) * (16.0f * -128.0f * 0.01f));
  for (int pair : {0, 1, 3, 4}) {
    for (int o = 0; o < shape.hidden_dim; ++o) {
      const size_t idx = static_cast<size_t>(pair) * shape.hidden_dim + o;
      EXPECT_EQ(FloatBits(hidden[idx]), 0x00000000u)
          << "pair=" << pair << " o=" << o;
      EXPECT_EQ(FloatBits(half_gu[idx]), 0x00000000u)
          << "pair=" << pair << " o=" << o;
    }
  }
  for (int pair : {2, 5}) {
    for (int o = 0; o < shape.hidden_dim; ++o) {
      const size_t idx = static_cast<size_t>(pair) * shape.hidden_dim + o;
      EXPECT_NE(hidden[idx], 0.0f) << "pair=" << pair << " o=" << o;
      EXPECT_FLOAT_EQ(half_gu[idx], expected_valid_half_gu)
          << "pair=" << pair << " o=" << o;
    }
  }

  // Row 0 output must be exact +0.0f even though top_weights had NaN.
  const std::vector<uint16_t> out =
      MoeInt8DownBf16(shape, weights, hidden.data(), top_indices.data(),
                      top_weights.data(), expert_scale.data());
  for (int o = 0; o < shape.model_dim; ++o) {
    EXPECT_EQ(out[static_cast<size_t>(o)], 0x0000u) << "o=" << o;
    EXPECT_NE(out[static_cast<size_t>(shape.model_dim) + o], 0x0000u);
    EXPECT_NE(out[static_cast<size_t>(2 * shape.model_dim) + o], 0x0000u);
  }
}

}  // namespace
}  // namespace litert::nvidia::moe_int8_reference
