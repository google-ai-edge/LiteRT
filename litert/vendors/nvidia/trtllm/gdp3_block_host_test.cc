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

// What odml.gdp3_block decides on the host, and its reference against closed
// forms and cases worked by hand: needs no GPU.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/gdp3_block.h"
#include "litert/vendors/nvidia/trtllm/gdp3_reference.h"

namespace {

namespace ref = litert::nvidia::gdp3_reference;
using Params = LiteRtNvidiaGdp3Params;

Params Shape(int batch, int tokens, int heads, int key_dim, int value_dim,
             int householder) {
  Params p{};
  p.batch = batch;
  p.tokens = tokens;
  p.heads = heads;
  p.key_dim = key_dim;
  p.value_dim = value_dim;
  p.householder = householder;
  p.act_type = kLiteRtNvidiaGdp3Float32;
  p.l2_eps = 0.0f;
  p.rms_eps = 0.0f;
  p.decay_min = 0.0f;
  return p;
}

size_t Width(const Params& p) {
  return static_cast<size_t>(p.heads) *
         (p.key_dim + p.householder * (p.key_dim + p.value_dim));
}

// Every operand zero.
ref::Operands Zeros(const Params& p) {
  const size_t rows = static_cast<size_t>(p.batch) * p.tokens;
  ref::Operands in;
  in.conv_out.assign(rows * Width(p), 0.0f);
  in.alpha.assign(rows * p.heads, 0.0f);
  in.beta.assign(rows * p.householder * p.heads, 0.0f);
  in.z_gate.assign(rows * p.heads * p.value_dim, 0.0f);
  in.a_neg_exp.assign(p.heads, 0.0f);
  in.dt_bias.assign(p.heads, 0.0f);
  in.o_norm.assign(static_cast<size_t>(p.heads) * p.value_dim, 0.0f);
  in.state.assign(
      static_cast<size_t>(p.batch) * p.heads * p.value_dim * p.key_dim, 0.0f);
  return in;
}

// Deterministic values in [lo, hi).
std::vector<float> Fill(size_t count, uint32_t seed, float lo, float hi) {
  std::vector<float> values(count);
  uint32_t x = seed * 2654435761u + 1;
  for (auto& value : values) {
    x = x * 1664525u + 1013904223u;
    value = lo + (hi - lo) * static_cast<float>(x >> 8) / 16777216.0f;
  }
  return values;
}

ref::Operands Random(const Params& p, uint32_t seed) {
  ref::Operands in = Zeros(p);
  in.conv_out = Fill(in.conv_out.size(), seed, -1.0f, 1.0f);
  in.alpha = Fill(in.alpha.size(), seed + 1, -2.0f, 2.0f);
  in.beta = Fill(in.beta.size(), seed + 2, -2.0f, 2.0f);
  in.z_gate = Fill(in.z_gate.size(), seed + 3, -2.0f, 2.0f);
  in.a_neg_exp = Fill(in.a_neg_exp.size(), seed + 4, -1.5f, -0.1f);
  in.dt_bias = Fill(in.dt_bias.size(), seed + 5, -1.0f, 1.0f);
  in.o_norm = Fill(in.o_norm.size(), seed + 6, 0.5f, 1.5f);
  in.state = Fill(in.state.size(), seed + 7, -0.5f, 0.5f);
  return in;
}

// The rows [begin, begin + count) of every batch row of `in`, as the operands
// of a launch of `count` tokens from `state`.
ref::Operands Rows(const Params& p, const ref::Operands& in, int begin,
                   int count, const std::vector<float>& state) {
  ref::Operands out = in;
  out.state = state;
  out.valid_len.reset();
  const auto take = [&](const std::vector<float>& values, size_t per_row) {
    std::vector<float> rows;
    for (int b = 0; b < p.batch; ++b) {
      const size_t first =
          (static_cast<size_t>(b) * p.tokens + begin) * per_row;
      rows.insert(rows.end(), values.begin() + first,
                  values.begin() + first + count * per_row);
    }
    return rows;
  };
  out.conv_out = take(in.conv_out, Width(p));
  out.alpha = take(in.alpha, p.heads);
  out.beta = take(in.beta, static_cast<size_t>(p.householder) * p.heads);
  out.z_gate = take(in.z_gate, static_cast<size_t>(p.heads) * p.value_dim);
  return out;
}

TEST(Gdp3ReferenceTest, OneTokenWorkedByHand) {
  // One head of two keys and two values, one update.
  const Params p = Shape(1, 1, 1, 2, 2, 1);
  ref::Operands in = Zeros(p);
  in.conv_out = {1.0f, 0.0f,   // q
                 3.0f, 4.0f,   // k: (0.6, 0.8) once normed
                 1.0f, 2.0f};  // v
  in.a_neg_exp = {-1.0f};      // g = -softplus(0) = -ln 2: the decay is 1/2
  in.beta = {0.0f};            // the write gate is 1/2
  in.z_gate = {1.0f, -1.0f};
  in.o_norm = {2.0f, 3.0f};
  in.state = {1.0f, 0.0f,   // the row of value 0
              0.0f, 2.0f};  // the row of value 1
  std::vector<double> out;
  std::vector<float> state;
  ref::Block(p, in, out, state);
  // Row 0: S k = 0.6, delta = (1 - 0.5 * 0.6) / 2 = 0.35,
  //        0.5 * (1, 0) + 0.35 * (0.6, 0.8) = (0.71, 0.28).
  // Row 1: S k = 1.6, delta = (2 - 0.5 * 1.6) / 2 = 0.6,
  //        0.5 * (0, 2) + 0.6 * (0.6, 0.8) = (0.36, 1.48).
  ASSERT_EQ(state.size(), 4u);
  EXPECT_NEAR(state[0], 0.71, 1e-6);
  EXPECT_NEAR(state[1], 0.28, 1e-6);
  EXPECT_NEAR(state[2], 0.36, 1e-6);
  EXPECT_NEAR(state[3], 1.48, 1e-6);
  // y = S (1, 0) / sqrt(2) = (0.71, 0.36) / sqrt(2), gated by silu(1) and
  // silu(-1); without an epsilon the rms norm drops the 1 / sqrt(2).
  const double u0 = 0.71 / (1.0 + std::exp(-1.0));
  const double u1 = -0.36 / (1.0 + std::exp(1.0));
  const double rms = std::sqrt((u0 * u0 + u1 * u1) / 2.0);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_NEAR(out[0], 2.0 * u0 / rms, 1e-12);
  EXPECT_NEAR(out[1], 3.0 * u1 / rms, 1e-12);
}

TEST(Gdp3ReferenceTest, RmsEpsilonAndQueryScale) {
  // With S = identity rows and q along key 0, y = (1 / sqrt(Dk), 0), so
  // out[0] = y0 * silu(z) / sqrt(y0^2 silu(z)^2 / 2 + eps).
  Params p = Shape(1, 1, 1, 4, 2, 1);
  p.rms_eps = 0.25f;
  p.l2_eps = 1e-12f;
  ref::Operands in = Zeros(p);
  in.conv_out[0] = 9.0f;  // q = 9 e0; k and v zero: the state stays
  in.beta = {-100.0f};
  in.z_gate = {3.0f, 3.0f};
  in.o_norm = {1.0f, 1.0f};
  in.state = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
  std::vector<double> out;
  std::vector<float> state;
  ref::Block(p, in, out, state);
  const double gated = 0.5 * 3.0 / (1.0 + std::exp(-3.0));
  EXPECT_NEAR(out[0], gated / std::sqrt(gated * gated / 2.0 + 0.25), 1e-9);
  EXPECT_EQ(out[1], 0.0);
  EXPECT_EQ(state, in.state);
}

TEST(Gdp3ReferenceTest, FullWriteWithoutDecayStoresTheValue) {
  // decay0 = 1 (a_neg_exp = 0) and beta -> 1: afterwards S k = v.
  const Params p = Shape(1, 1, 1, 4, 3, 1);
  ref::Operands in = Random(p, 11);
  in.a_neg_exp = {0.0f};
  in.beta = {100.0f};
  std::vector<double> out;
  std::vector<float> state;
  ref::Block(p, in, out, state);
  const float* k = &in.conv_out[4];
  const float* v = &in.conv_out[8];
  double norm = 0.0;
  for (int j = 0; j < 4; ++j) norm += static_cast<double>(k[j]) * k[j];
  norm = std::sqrt(norm);
  for (int i = 0; i < 3; ++i) {
    double sk = 0.0;
    for (int j = 0; j < 4; ++j) sk += state[i * 4 + j] * k[j] / norm;
    EXPECT_NEAR(sk, v[i], 1e-6) << "value " << i;
  }
}

TEST(Gdp3ReferenceTest, OnlyTheFirstUpdateDecays) {
  // Two updates with the keys e0 then e1 and full writes: the first sets
  // S e0 = v0 and halves S e1, the second (no decay) sets S e1 = v1 and
  // leaves S e0. The state ends as the columns v0, v1 whatever it was.
  Params p = Shape(1, 1, 1, 2, 2, 2);
  p.l2_eps = 1e-12f;
  p.rms_eps = 1.0f;
  ref::Operands in = Zeros(p);
  in.conv_out = {0.0f, 0.0f,   // q
                 2.0f, 0.0f,   // k of update 0
                 0.0f, 0.5f,   // k of update 1
                 5.0f, -6.0f,  // v of update 0
                 7.0f, 8.0f};  // v of update 1
  in.a_neg_exp = {-1.0f};
  in.beta = {100.0f, 100.0f};
  in.state = {3.0f, -4.0f, 9.0f, 10.0f};
  std::vector<double> out;
  std::vector<float> state;
  ref::Block(p, in, out, state);
  EXPECT_NEAR(state[0], 5.0, 1e-6);
  EXPECT_NEAR(state[1], 7.0, 1e-6);
  EXPECT_NEAR(state[2], -6.0, 1e-6);
  EXPECT_NEAR(state[3], 8.0, 1e-6);

  // With the write gates shut only the decay acts, once a token.
  in.beta = {-100.0f, -100.0f};
  ref::Block(p, in, out, state);
  EXPECT_NEAR(state[0], 1.5, 1e-6);
  EXPECT_NEAR(state[1], -2.0, 1e-6);
  EXPECT_NEAR(state[2], 4.5, 1e-6);
  EXPECT_NEAR(state[3], 5.0, 1e-6);
}

TEST(Gdp3ReferenceTest, LayoutIsUpdateMajor) {
  // Two heads, two updates, keys of 2, one value: 16 columns a row,
  //   q: 0..3, k: 4 + (2 r + h) * 2, v: 12 + 2 r + h, beta: 2 r + h.
  Params p = Shape(1, 1, 2, 2, 1, 2);
  p.l2_eps = 1e-12f;
  p.rms_eps = 1e-12f;
  ASSERT_EQ(Width(p), 16u);
  ref::Operands in = Zeros(p);
  in.conv_out[11] = 5.0f;  // k of update 1, head 1: e1
  in.conv_out[15] = 7.0f;  // v of update 1, head 1
  in.conv_out[3] = 4.0f;   // q of head 1: e1
  in.beta = {-100.0f, -100.0f, -100.0f, 100.0f};
  in.z_gate = {2.0f, 2.0f};
  in.o_norm = {11.0f, 3.0f};
  std::vector<double> out;
  std::vector<float> state;
  ref::Block(p, in, out, state);
  // Head 0 untouched; head 1: S = (0, 7).
  EXPECT_EQ(state[0], 0.0f);
  EXPECT_EQ(state[1], 0.0f);
  EXPECT_NEAR(state[2], 0.0, 1e-6);
  EXPECT_NEAR(state[3], 7.0, 1e-5);
  // One value a head: the rms norm leaves the sign, times o_norm.
  EXPECT_EQ(out[0], 0.0);
  EXPECT_NEAR(out[1], 3.0, 1e-6);
}

TEST(Gdp3ReferenceTest, DecayTable) {
  // No bound.
  EXPECT_NEAR(ref::Decay(-1.0, 0.0, 0.0, 0.0), 0.5, 1e-15);
  EXPECT_NEAR(ref::Decay(-1.0, 2.0, 1.0, 0.0), 1.0 / (1.0 + std::exp(3.0)),
              1e-15);
  EXPECT_NEAR(ref::Decay(-1.0, 30.0, 0.0, 0.0), std::exp(-30.0), 1e-25);
  // g below -80 is exp(-80).
  EXPECT_DOUBLE_EQ(ref::Decay(-10.0, 30.0, 0.0, 0.0), std::exp(-80.0));
  // A positive bound floors the decay.
  EXPECT_DOUBLE_EQ(ref::Decay(-1.0, 30.0, 0.0, 0.001), 0.001);
  EXPECT_NEAR(ref::Decay(-1.0, 0.0, 0.0, 0.001), 0.5, 1e-15);
  // A negative bound floors g.
  EXPECT_DOUBLE_EQ(ref::Decay(-1.0, 30.0, 0.0, -0.5), std::exp(-0.5));
  EXPECT_DOUBLE_EQ(ref::Decay(-1.0, 0.0, 0.0, -0.5), std::exp(-0.5));
  EXPECT_NEAR(ref::Decay(-0.25, 0.0, 0.0, -0.5), std::pow(2.0, -0.25), 1e-15);
  // A positive a_neg_exp gives g > 0, which counts as 0: no decay.
  for (const double decay_min : {0.0, 0.001, -0.5}) {
    EXPECT_EQ(ref::Decay(1.0, 3.0, 0.0, decay_min), 1.0) << decay_min;
    EXPECT_EQ(ref::Decay(0.0, 3.0, 0.0, decay_min), 1.0) << decay_min;
  }
}

TEST(Gdp3ReferenceTest, DecayScalesTheStateOfAShutWrite) {
  for (const float decay_min : {0.0f, 0.001f, -0.5f}) {
    SCOPED_TRACE(decay_min);
    Params p = Shape(1, 1, 1, 2, 2, 1);
    p.decay_min = decay_min;
    p.l2_eps = 1e-6f;
    p.rms_eps = 1e-5f;
    ref::Operands in = Zeros(p);
    in.a_neg_exp = {-2.0f};
    in.alpha = {29.0f};
    in.dt_bias = {1.0f};  // softplus(30) = 30: g = -60
    in.beta = {-100.0f};
    in.conv_out = {1.0f, 1.0f, 1.0f, -1.0f, 3.0f, 4.0f};
    in.state = {1.0f, -2.0f, 4.0f, 8.0f};
    std::vector<double> out;
    std::vector<float> state;
    ref::Block(p, in, out, state);
    const double decay = decay_min > 0.0f   ? 0.001
                         : decay_min < 0.0f ? std::exp(-0.5)
                                            : std::exp(-60.0);
    for (int i = 0; i < 4; ++i) {
      EXPECT_NEAR(state[i], decay * in.state[i], 1e-6 * decay) << i;
    }
  }
}

TEST(Gdp3ReferenceTest, SoftplusOnBothSidesOfTwenty) {
  EXPECT_DOUBLE_EQ(ref::Softplus(0.0), std::log(2.0));
  EXPECT_NEAR(ref::Softplus(-30.0), std::exp(-30.0), 1e-25);
  // log(1 + e^x) = x + log(1 + e^-x) up to and at 20; x itself above.
  EXPECT_NEAR(ref::Softplus(19.5), 19.5 + std::exp(-19.5), 1e-12);
  EXPECT_NEAR(ref::Softplus(20.0), 20.0 + std::exp(-20.0), 1e-12);
  EXPECT_GT(ref::Softplus(20.0), 20.0);
  EXPECT_EQ(ref::Softplus(20.000001), 20.000001);
  EXPECT_EQ(ref::Softplus(1000.0), 1000.0);
}

TEST(Gdp3ReferenceTest, SigmoidClampsItsArgument) {
  EXPECT_EQ(ref::Sigmoid(0.0), 0.5);
  EXPECT_NEAR(ref::Sigmoid(1.0), 1.0 / (1.0 + std::exp(-1.0)), 1e-15);
  EXPECT_EQ(ref::Sigmoid(-1000.0), 1.0 / (1.0 + std::exp(80.0)));
  EXPECT_GT(ref::Sigmoid(-1000.0), 0.0);
  EXPECT_EQ(ref::Sigmoid(1000.0), 1.0);
  EXPECT_NEAR(ref::Silu(-1.0), -1.0 / (1.0 + std::exp(1.0)), 1e-15);
  EXPECT_EQ(ref::Silu(0.0), 0.0);
}

TEST(Gdp3ReferenceTest, ZeroVectors) {
  Params p = Shape(1, 2, 2, 4, 2, 3);
  p.l2_eps = 1e-6f;
  p.rms_eps = 1e-5f;
  const ref::Operands random = Random(p, 5);
  std::vector<double> out;
  std::vector<float> state;

  // Zero q: zero output, the state as with any q.
  {
    ref::Operands in = random;
    for (int t = 0; t < 2; ++t) {
      for (int i = 0; i < 2 * 4; ++i) in.conv_out[t * Width(p) + i] = 0.0f;
    }
    std::vector<double> any_out;
    std::vector<float> any_state;
    ref::Block(p, random, any_out, any_state);
    ref::Block(p, in, out, state);
    for (const double value : out) EXPECT_EQ(value, 0.0);
    EXPECT_EQ(state, any_state);
  }
  // Zero k: no write; the state only decays, once a token.
  {
    ref::Operands in = random;
    for (int t = 0; t < 2; ++t) {
      for (int i = 0; i < 3 * 2 * 4; ++i) {
        in.conv_out[t * Width(p) + 2 * 4 + i] = 0.0f;
      }
    }
    ref::Block(p, in, out, state);
    for (int h = 0; h < 2; ++h) {
      const double decay =
          ref::Decay(in.a_neg_exp[h], in.alpha[h], in.dt_bias[h], 0.0) *
          ref::Decay(in.a_neg_exp[h], in.alpha[2 + h], in.dt_bias[h], 0.0);
      for (int i = 0; i < 2 * 4; ++i) {
        EXPECT_NEAR(state[h * 8 + i], decay * in.state[h * 8 + i], 1e-6);
      }
    }
    for (const double value : out) EXPECT_TRUE(std::isfinite(value));
  }
  // Zero z: silu(0) = 0, zero output.
  {
    ref::Operands in = random;
    in.z_gate.assign(in.z_gate.size(), 0.0f);
    ref::Block(p, in, out, state);
    for (const double value : out) EXPECT_EQ(value, 0.0);
  }
}

TEST(Gdp3ReferenceTest, ValidLengthZeroesTheRestAndKeepsTheState) {
  Params p = Shape(2, 4, 2, 4, 2, 2);
  p.l2_eps = 1e-6f;
  p.rms_eps = 1e-5f;
  const ref::Operands whole = Random(p, 21);
  std::vector<double> whole_out;
  std::vector<float> whole_state;
  ref::Block(p, whole, whole_out, whole_state);
  const size_t row_values = static_cast<size_t>(p.heads) * p.value_dim;

  const struct {
    int32_t valid_len;
    int active;
  } cases[] = {{-3, 0}, {0, 0}, {1, 1}, {4, 4}, {9, 4}};
  for (const auto& c : cases) {
    SCOPED_TRACE(c.valid_len);
    ref::Operands in = whole;
    in.valid_len = c.valid_len;
    std::vector<double> out;
    std::vector<float> state;
    ref::Block(p, in, out, state);
    ASSERT_EQ(out.size(), whole_out.size());
    for (int b = 0; b < p.batch; ++b) {
      for (int t = 0; t < p.tokens; ++t) {
        for (size_t i = 0; i < row_values; ++i) {
          const size_t at =
              (static_cast<size_t>(b) * p.tokens + t) * row_values + i;
          // A row does not depend on the rows after it.
          EXPECT_EQ(out[at], t < c.active ? whole_out[at] : 0.0);
        }
      }
    }
    if (c.active == 0) {
      EXPECT_EQ(state, whole.state);
    } else {
      Params prefix = p;
      prefix.tokens = c.active;
      std::vector<double> prefix_out;
      std::vector<float> prefix_state;
      ref::Block(prefix, Rows(p, whole, 0, c.active, whole.state), prefix_out,
                 prefix_state);
      EXPECT_EQ(state, prefix_state);
    }
  }
}

TEST(Gdp3ReferenceTest, ChunksEqualTheWhole) {
  Params p = Shape(2, 6, 3, 4, 2, 3);
  p.l2_eps = 1e-6f;
  p.rms_eps = 1e-5f;
  const ref::Operands whole = Random(p, 31);
  std::vector<double> whole_out;
  std::vector<float> whole_state;
  ref::Block(p, whole, whole_out, whole_state);

  Params first = p, second = p;
  first.tokens = 2;
  second.tokens = 4;
  std::vector<double> first_out, second_out;
  std::vector<float> first_state, second_state;
  ref::Block(first, Rows(p, whole, 0, 2, whole.state), first_out, first_state);
  ref::Block(second, Rows(p, whole, 2, 4, first_state), second_out,
             second_state);
  const size_t row_values = static_cast<size_t>(p.heads) * p.value_dim;
  for (int b = 0; b < p.batch; ++b) {
    for (int t = 0; t < p.tokens; ++t) {
      for (size_t i = 0; i < row_values; ++i) {
        const double got =
            t < 2
                ? first_out[(static_cast<size_t>(b) * 2 + t) * row_values + i]
                : second_out[(static_cast<size_t>(b) * 4 + t - 2) * row_values +
                             i];
        EXPECT_NEAR(
            got,
            whole_out[(static_cast<size_t>(b) * p.tokens + t) * row_values + i],
            1e-5);
      }
    }
  }
  ASSERT_EQ(second_state.size(), whole_state.size());
  for (size_t i = 0; i < whole_state.size(); ++i) {
    EXPECT_NEAR(second_state[i], whole_state[i], 1e-6);
  }
}

TEST(Gdp3ReferenceTest, StoredRoundsToNearestEvenAndSaturatesFloat16) {
  EXPECT_EQ(ref::HalfBitsToFloat(0x3C00), 1.0f);
  EXPECT_EQ(ref::HalfBitsToFloat(0x7BFF), 65504.0f);
  EXPECT_EQ(ref::HalfBitsToFloat(0x0001), std::ldexp(1.0f, -24));
  EXPECT_EQ(ref::FloatToHalfBits(1.0f), 0x3C00);
  // Ties go to the even mantissa.
  EXPECT_EQ(ref::FloatToHalfBits(1.0f + std::ldexp(1.0f, -11)), 0x3C00);
  EXPECT_EQ(ref::FloatToHalfBits(1.0f + 3 * std::ldexp(1.0f, -11)), 0x3C02);
  EXPECT_EQ(ref::FloatToHalfBits(65520.0f), 0x7C00);  // rounds up to infinity
  EXPECT_EQ(ref::FloatToBf16Bits(1.0f), 0x3F80);
  EXPECT_EQ(ref::FloatToBf16Bits(1.0f + std::ldexp(1.0f, -8)), 0x3F80);
  EXPECT_EQ(ref::FloatToBf16Bits(1.0f + 3 * std::ldexp(1.0f, -8)), 0x3F82);
  EXPECT_EQ(ref::Bf16BitsToFloat(0x3F82), 1.0f + std::ldexp(1.0f, -6));

  EXPECT_EQ(ref::Stored(ref::kFloat32, 1e6), 1e6f);
  // +-65500 rounds to the largest float16, 65504.
  EXPECT_EQ(ref::Stored(ref::kFloat16, 1e6), 65504.0f);
  EXPECT_EQ(ref::Stored(ref::kFloat16, -70000.0), -65504.0f);
  EXPECT_EQ(ref::Stored(ref::kFloat16, std::numeric_limits<double>::infinity()),
            65504.0f);
  EXPECT_EQ(ref::Stored(ref::kFloat16, 0.1), ref::HalfBitsToFloat(0x2E66));
  // bfloat16 does not saturate.
  EXPECT_EQ(ref::Stored(ref::kBFloat16, 1e6),
            ref::Bf16BitsToFloat(ref::FloatToBf16Bits(1e6f)));
  EXPECT_NEAR(ref::Stored(ref::kBFloat16, 1e6), 1e6, 1e6 / 256);
  EXPECT_EQ(ref::Rounded(ref::kFloat16, 1e6f),
            std::numeric_limits<float>::infinity());
  // A comparison expects the exact value, saturated for float16 alone.
  EXPECT_EQ(ref::Expected(ref::kFloat32, 1e6), 1e6);
  EXPECT_EQ(ref::Expected(ref::kBFloat16, -1e6), -1e6);
  EXPECT_EQ(ref::Expected(ref::kFloat16, 1e6), 65504.0);
  EXPECT_EQ(ref::Expected(ref::kFloat16, -1e6), -65504.0);
  EXPECT_EQ(ref::Expected(ref::kFloat16, 0.1), 0.1);
  EXPECT_EQ(static_cast<int>(kLiteRtNvidiaGdp3Float32), ref::kFloat32);
  EXPECT_EQ(static_cast<int>(kLiteRtNvidiaGdp3Float16), ref::kFloat16);
  EXPECT_EQ(static_cast<int>(kLiteRtNvidiaGdp3BFloat16), ref::kBFloat16);
}

TEST(Gdp3ParamsTest, SupportsAcceptsTheContractShapes) {
  Params p = Shape(1, 1, 24, 128, 64, 3);
  p.l2_eps = 1e-6f;
  p.rms_eps = 1e-5f;
  EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&p));
  for (const int key_dim : {64, 128, 256}) {
    for (const int value_dim : {32, 64, 128}) {
      for (const int act : {kLiteRtNvidiaGdp3Float32, kLiteRtNvidiaGdp3Float16,
                            kLiteRtNvidiaGdp3BFloat16}) {
        Params q = p;
        q.key_dim = key_dim;
        q.value_dim = value_dim;
        q.act_type = act;
        EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q))
            << key_dim << " " << value_dim << " " << act;
      }
    }
  }
  for (const int householder : {1, 2, 3, 8}) {
    Params q = p;
    q.householder = householder;
    EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q)) << householder;
  }
  for (const int tokens : {1, 2, 128, 512, 1024}) {
    Params q = p;
    q.tokens = tokens;
    q.batch = 2;
    EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q)) << tokens;
  }
  Params q = p;
  q.heads = 1;
  EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q));
  q.heads = 65535;
  EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q));
  q = p;
  q.batch = 65535;
  EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q));
  q = p;
  q.l2_eps = 0.0f;
  q.rms_eps = 0.0f;
  EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q));
  for (const float decay_min : {0.0f, 0.001f, -0.5f}) {
    q = p;
    q.decay_min = decay_min;
    EXPECT_TRUE(LiteRtNvidiaGdp3Supports(&q)) << decay_min;
  }
}

TEST(Gdp3ParamsTest, SupportsRefusesEverythingElse) {
  Params good = Shape(1, 1, 24, 128, 64, 3);
  ASSERT_TRUE(LiteRtNvidiaGdp3Supports(&good));
  EXPECT_FALSE(LiteRtNvidiaGdp3Supports(nullptr));
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const auto refuses = [&](void (*change)(Params*)) {
    Params p = good;
    change(&p);
    return !LiteRtNvidiaGdp3Supports(&p);
  };
  EXPECT_TRUE(refuses([](Params* p) { p->batch = 0; }));
  EXPECT_TRUE(refuses([](Params* p) { p->batch = 65536; }));
  EXPECT_TRUE(refuses([](Params* p) { p->tokens = 0; }));
  EXPECT_TRUE(refuses([](Params* p) { p->tokens = -1; }));
  EXPECT_TRUE(refuses([](Params* p) { p->heads = 0; }));
  EXPECT_TRUE(refuses([](Params* p) { p->heads = 65536; }));
  EXPECT_TRUE(refuses([](Params* p) { p->key_dim = 32; }));
  EXPECT_TRUE(refuses([](Params* p) { p->key_dim = 96; }));
  EXPECT_TRUE(refuses([](Params* p) { p->key_dim = 512; }));
  EXPECT_TRUE(refuses([](Params* p) { p->value_dim = 16; }));
  EXPECT_TRUE(refuses([](Params* p) { p->value_dim = 48; }));
  EXPECT_TRUE(refuses([](Params* p) { p->value_dim = 256; }));
  EXPECT_TRUE(refuses([](Params* p) { p->householder = 0; }));
  EXPECT_TRUE(refuses([](Params* p) { p->householder = 9; }));
  EXPECT_TRUE(refuses([](Params* p) { p->act_type = -1; }));
  EXPECT_TRUE(refuses([](Params* p) { p->act_type = 3; }));
  EXPECT_TRUE(refuses([](Params* p) { p->l2_eps = -1e-6f; }));
  EXPECT_TRUE(refuses([](Params* p) { p->rms_eps = -1e-6f; }));
  for (const float bad : {nan, inf, -inf}) {
    Params p = good;
    p.l2_eps = bad;
    EXPECT_FALSE(LiteRtNvidiaGdp3Supports(&p)) << bad;
    p = good;
    p.rms_eps = bad;
    EXPECT_FALSE(LiteRtNvidiaGdp3Supports(&p)) << bad;
    p = good;
    p.decay_min = bad;
    EXPECT_FALSE(LiteRtNvidiaGdp3Supports(&p)) << bad;
  }
}

TEST(Gdp3ParamsTest, NoWorkspace) {
  Params p = Shape(2, 1024, 24, 128, 64, 3);
  EXPECT_EQ(LiteRtNvidiaGdp3WorkspaceBytes(&p), 0u);
  p.key_dim = 256;
  p.value_dim = 128;
  p.householder = 8;
  EXPECT_EQ(LiteRtNvidiaGdp3WorkspaceBytes(&p), 0u);
  EXPECT_EQ(LiteRtNvidiaGdp3WorkspaceBytes(nullptr), 0u);
}

}  // namespace
