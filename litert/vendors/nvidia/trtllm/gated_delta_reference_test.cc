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

// The host references the Gated DeltaNet kernels are tested against
// (gated_delta_reference.h), held to what the composites' decompositions
// say of them in closed form and of one run against another. Runs without a
// GPU.

#include "litert/vendors/nvidia/trtllm/gated_delta_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace {

namespace ref = litert::nvidia::gated_delta_reference;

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

void ExpectNear(const std::vector<float>& got, const std::vector<float>& want,
                const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], 1e-5f * (1.0f + std::fabs(want[i])))
        << what << " " << i;
  }
}

// The rows [from, from + count) of `rows`, each of `width` values.
std::vector<float> Rows(const std::vector<float>& rows, size_t width, int from,
                        int count) {
  return std::vector<float>(rows.begin() + from * width,
                            rows.begin() + (from + count) * width);
}

LiteRtNvidiaGatedDeltaBlockParams Params(int tokens, int key_heads,
                                         int value_heads, int key_dim,
                                         int value_dim) {
  LiteRtNvidiaGatedDeltaBlockParams p = {};
  p.tokens = tokens;
  p.key_heads = key_heads;
  p.value_heads = value_heads;
  p.key_dim = key_dim;
  p.value_dim = value_dim;
  p.eps = 1e-6f;
  p.norm_eps = 1e-5f;
  return p;
}

size_t ConvWidth(const LiteRtNvidiaGatedDeltaBlockParams& p) {
  return 2 * static_cast<size_t>(p.key_heads) * p.key_dim +
         static_cast<size_t>(p.value_heads) * p.value_dim;
}

size_t GateWidth(const LiteRtNvidiaGatedDeltaBlockParams& p) {
  return static_cast<size_t>(p.value_heads) * (p.value_dim + 2);
}

ref::BlockOperands RandomOperands(const LiteRtNvidiaGatedDeltaBlockParams& p,
                                  uint32_t seed) {
  ref::BlockOperands in;
  in.conv_out = Fill(p.tokens * ConvWidth(p), seed, -1.0f, 1.0f);
  in.zba = Fill(p.tokens * GateWidth(p), seed + 1, -3.0f, 3.0f);
  in.a_log = Fill(p.value_heads, seed + 2, -2.0f, 0.5f);
  in.dt_bias = Fill(p.value_heads, seed + 3, -1.0f, 1.0f);
  in.norm_weight = Fill(p.value_dim, seed + 4, 0.5f, 1.5f);
  in.state = Fill(static_cast<size_t>(p.value_heads) * p.key_dim * p.value_dim,
                  seed + 5, -0.5f, 0.5f);
  return in;
}

// One head of one key and one value over one row is a scalar recurrence:
//   q = sign(x_q) / 1, k = sign(x_k) (for a negligible eps), and
//   s' = e^g s + k (v - e^g s k) beta, o = s' q,
//   out = o / sqrt(o^2 + norm_eps) * weight * silu(z).
TEST(GatedDeltaReferenceTest, BlockOfScalarsIsTheScalarRecurrence) {
  for (const int sigmoid_gate : {0, 1}) {
    LiteRtNvidiaGatedDeltaBlockParams p = Params(1, 1, 1, 1, 1);
    p.eps = 1e-12f;
    p.sigmoid_gate = sigmoid_gate;
    ref::BlockOperands in;
    in.conv_out = {-0.7f, 0.4f, 1.3f};  // q, k, v
    in.zba = {0.6f, -0.3f, 0.9f};       // z, b, a
    in.a_log = {-0.5f};
    in.dt_bias = {0.2f};
    in.norm_weight = {1.25f};
    in.state = {0.8f};
    std::vector<float> out, state;
    ref::Block(p, in, out, state);

    const double beta = 1.0 / (1.0 + std::exp(0.3));
    const double g = -std::exp(-0.5) * std::log1p(std::exp(0.9 + 0.2));
    const double decayed = std::exp(g) * 0.8;
    const double want_state = decayed + (1.3 - decayed) * beta;  // k = 1
    const double o = -want_state;                                // q = -1
    const double gate = sigmoid_gate != 0 ? 1.0 / (1.0 + std::exp(-0.6))
                                          : 0.6 / (1.0 + std::exp(-0.6));
    const double want_out = o / std::sqrt(o * o + 1e-5) * 1.25 * gate;
    ASSERT_EQ(state.size(), 1u);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_NEAR(state[0], want_state, 1e-6);
    EXPECT_NEAR(out[0], want_out, 1e-6);
  }
}

// The l2 norms: q comes out of norm 1 / sqrt(key_dim) and k of norm 1, so
// with a zero state, a rate of one half and a single row,
//   s' = k v^T / 2 and o = v (k . q) / 2 = v cos(q, k) / (2 sqrt(key_dim)).
TEST(GatedDeltaReferenceTest, BlockNormalizesItsKeysAndQueries) {
  LiteRtNvidiaGatedDeltaBlockParams p = Params(1, 1, 1, 4, 3);
  p.eps = 1e-12f;
  p.norm_eps = 0.0f;
  ref::BlockOperands in;
  in.conv_out = {3.0f, 0.0f,  4.0f, 0.0f,  // q, of norm 5
                 0.0f, 0.0f,  2.0f, 0.0f,  // k, of norm 2
                 0.5f, -1.0f, 2.0f};       // v
  in.zba = {1.0f, 1.0f, 1.0f, /*b=*/0.0f, /*a=*/0.0f};
  in.a_log = {0.0f};
  in.dt_bias = {0.0f};
  in.norm_weight = {1.0f, 1.0f, 1.0f};
  in.state.assign(4 * 3, 0.0f);
  std::vector<float> out, state;
  ref::Block(p, in, out, state);
  // The state's row of key 2 is v / 2, the other rows stay zero.
  const float v[3] = {0.5f, -1.0f, 2.0f};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_NEAR(state[i * 3 + j], i == 2 ? v[j] / 2 : 0.0f, 1e-6)
          << i << "," << j;
    }
  }
  // o = v * (4 / 5) / (2 * 2); the rms norm of o then leaves v's direction,
  // of rms sqrt(5.25 / 3), times silu(1).
  const double silu = 1.0 / (1.0 + std::exp(-1.0));
  const double rms = std::sqrt((0.25 + 1.0 + 4.0) / 3.0);
  for (int j = 0; j < 3; ++j) {
    EXPECT_NEAR(out[j], v[j] / rms * silu, 1e-6) << j;
  }
}

// A value head reads the key head of its group, the heads of a group share
// nothing else, and the output keeps the heads in order.
TEST(GatedDeltaReferenceTest, BlockValueHeadsReadTheKeyHeadOfTheirGroup) {
  const LiteRtNvidiaGatedDeltaBlockParams p = Params(5, 2, 4, 6, 3);
  const ref::BlockOperands in = RandomOperands(p, 7);
  std::vector<float> out, state;
  ref::Block(p, in, out, state);
  // Each value head alone, on its key head, is a block of one head.
  const LiteRtNvidiaGatedDeltaBlockParams one = Params(5, 1, 1, 6, 3);
  for (int h = 0; h < 4; ++h) {
    const int key_head = h / 2;
    ref::BlockOperands part;
    for (int t = 0; t < 5; ++t) {
      const float* row = &in.conv_out[t * ConvWidth(p)];
      const float* gates = &in.zba[t * GateWidth(p)];
      part.conv_out.insert(part.conv_out.end(), row + key_head * 6,
                           row + key_head * 6 + 6);  // q
      part.conv_out.insert(part.conv_out.end(), row + 12 + key_head * 6,
                           row + 12 + key_head * 6 + 6);  // k
      part.conv_out.insert(part.conv_out.end(), row + 24 + h * 3,
                           row + 24 + h * 3 + 3);                         // v
      part.zba.insert(part.zba.end(), gates + h * 3, gates + h * 3 + 3);  // z
      part.zba.push_back(gates[12 + h]);                                  // b
      part.zba.push_back(gates[16 + h]);                                  // a
    }
    part.a_log = {in.a_log[h]};
    part.dt_bias = {in.dt_bias[h]};
    part.norm_weight = in.norm_weight;
    part.state = Rows(in.state, 6 * 3, h, 1);
    std::vector<float> part_out, part_state;
    ref::Block(one, part, part_out, part_state);
    ASSERT_NO_FATAL_FAILURE(
        ExpectNear(Rows(state, 6 * 3, h, 1), part_state, "state"));
    for (int t = 0; t < 5; ++t) {
      for (int j = 0; j < 3; ++j) {
        ASSERT_NEAR(out[(t * 4 + h) * 3 + j], part_out[t * 3 + j], 1e-5)
            << "head " << h << " row " << t << " value " << j;
      }
    }
  }
}

// The recurrence carries nothing but the state from row to row: a chunk is
// its rows one step at a time.
TEST(GatedDeltaReferenceTest, BlockOverAChunkIsItsRowsInTurn) {
  const LiteRtNvidiaGatedDeltaBlockParams p = Params(6, 1, 2, 4, 3);
  const ref::BlockOperands in = RandomOperands(p, 11);
  std::vector<float> out, state;
  ref::Block(p, in, out, state);
  LiteRtNvidiaGatedDeltaBlockParams step = p;
  step.tokens = 1;
  ref::BlockOperands row = in;
  for (int t = 0; t < 6; ++t) {
    row.conv_out = Rows(in.conv_out, ConvWidth(p), t, 1);
    row.zba = Rows(in.zba, GateWidth(p), t, 1);
    std::vector<float> row_out, row_state;
    ref::Block(step, row, row_out, row_state);
    ASSERT_NO_FATAL_FAILURE(ExpectNear(Rows(out, 2 * 3, t, 1), row_out, "out"));
    row.state = row_state;
  }
  ASSERT_NO_FATAL_FAILURE(ExpectNear(state, row.state, "state"));
}

// A row the mask drops outputs zeros and leaves the state alone, whether it
// pads the chunk or sits between rows the mask keeps: the block over the
// chunk is the block over the rows it keeps.
TEST(GatedDeltaReferenceTest, BlockSkipsTheRowsItsMaskDrops) {
  const LiteRtNvidiaGatedDeltaBlockParams p = Params(8, 1, 2, 4, 3);
  ref::BlockOperands in = RandomOperands(p, 13);
  for (const std::vector<float>& mask :
       {std::vector<float>{1, 1, 1, 1, 1, 0, 0, 0},
        std::vector<float>{1, 0, 1, 1, 0, 0, 1, 0},
        std::vector<float>{0, 0, 0, 0, 0, 0, 0, 0},
        std::vector<float>{1, 1, 1, 1, 1, 1, 1, 1}}) {
    in.mask = mask;
    std::vector<float> out, state;
    ref::Block(p, in, out, state);
    // The rows the mask keeps, as a chunk without a mask.
    ref::BlockOperands kept = in;
    kept.mask.reset();
    kept.conv_out.clear();
    kept.zba.clear();
    std::vector<int> rows;
    for (int t = 0; t < 8; ++t) {
      if (mask[t] == 0.0f) continue;
      rows.push_back(t);
      const auto conv = Rows(in.conv_out, ConvWidth(p), t, 1);
      const auto gates = Rows(in.zba, GateWidth(p), t, 1);
      kept.conv_out.insert(kept.conv_out.end(), conv.begin(), conv.end());
      kept.zba.insert(kept.zba.end(), gates.begin(), gates.end());
    }
    std::vector<float> kept_out, kept_state = in.state;
    if (!rows.empty()) {
      LiteRtNvidiaGatedDeltaBlockParams fewer = p;
      fewer.tokens = static_cast<int32_t>(rows.size());
      ref::Block(fewer, kept, kept_out, kept_state);
    }
    ASSERT_NO_FATAL_FAILURE(ExpectNear(state, kept_state, "state"));
    std::vector<float> want(out.size(), 0.0f);
    for (size_t r = 0; r < rows.size(); ++r) {
      std::copy(kept_out.begin() + r * 6, kept_out.begin() + (r + 1) * 6,
                want.begin() + rows[r] * 6);
    }
    ASSERT_NO_FATAL_FAILURE(ExpectNear(out, want, "out"));
  }
}

// A masked single row takes no valid length, and comes out the same.
TEST(GatedDeltaReferenceTest, BlockDropsAMaskedSingleRow) {
  const LiteRtNvidiaGatedDeltaBlockParams p = Params(1, 1, 2, 4, 3);
  ref::BlockOperands in = RandomOperands(p, 17);
  in.mask = std::vector<float>{0.0f};
  std::vector<float> out, state;
  ref::Block(p, in, out, state);
  EXPECT_EQ(state, in.state);
  EXPECT_EQ(out, std::vector<float>(out.size(), 0.0f));
}

// The two layouts of the short convolution's state and weight hold the same
// convolution.
TEST(GatedDeltaReferenceTest, ShortConvLayoutsAgree) {
  const int channels = 5, tokens = 7, taps = 4, history = taps - 1;
  const auto x = Fill(static_cast<size_t>(tokens) * channels, 1, -2.0f, 2.0f);
  const auto state = Fill(static_cast<size_t>(channels) * history, 2, -2.0f,
                          2.0f);  // [channels][history]
  const auto weight =
      Fill(static_cast<size_t>(channels) * taps, 3, -1.0f, 1.0f);
  // [entries][channels] of [channels][entries].
  const auto transposed = [channels](const std::vector<float>& rows,
                                     int entries) {
    std::vector<float> columns(rows.size());
    for (int c = 0; c < channels; ++c) {
      for (int j = 0; j < entries; ++j) {
        columns[j * channels + c] = rows[c * entries + j];
      }
    }
    return columns;
  };
  for (const int silu : {0, 1}) {
    for (const std::optional<int32_t> valid :
         {std::optional<int32_t>(), std::optional<int32_t>(2),
          std::optional<int32_t>(5), std::optional<int32_t>(0)}) {
      std::vector<float> y_first, state_first, y_last, state_last;
      ref::ShortConv({channels, tokens, taps, silu, 0}, x, state, weight, valid,
                     y_first, state_first);
      ref::ShortConv({channels, tokens, taps, silu, 1}, x,
                     transposed(state, history), transposed(weight, taps),
                     valid, y_last, state_last);
      EXPECT_EQ(y_first, y_last);
      EXPECT_EQ(transposed(state_first, history), state_last);
    }
  }
}

// A channels-last convolution whose oldest tap alone is one delays its input
// by its history: the rows of state ++ x, of which the state keeps the last
// before the padding.
TEST(GatedDeltaReferenceTest, ShortConvOfItsOldestTapDelays) {
  const int channels = 3, tokens = 5, taps = 4, history = taps - 1;
  const auto x = Fill(static_cast<size_t>(tokens) * channels, 4, -2.0f, 2.0f);
  const auto state =
      Fill(static_cast<size_t>(history) * channels, 5, -2.0f, 2.0f);
  std::vector<float> weight(static_cast<size_t>(taps) * channels, 0.0f);
  std::fill(weight.begin(), weight.begin() + channels, 1.0f);
  std::vector<float> window = state;
  window.insert(window.end(), x.begin(), x.end());
  for (const int valid : {5, 4, 1, 0}) {
    std::vector<float> y, new_state;
    ref::ShortConv({channels, tokens, taps, 0, 1}, x, state, weight, valid, y,
                   new_state);
    EXPECT_EQ(y, Rows(window, channels, 0, tokens)) << valid;
    EXPECT_EQ(new_state, Rows(window, channels, valid, history)) << valid;
  }
}

TEST(GatedDeltaReferenceTest, ShortConvResidualScaleAndLagIndexedDynamicTaps) {
  constexpr int kChannels = 8;
  constexpr int kNumHeads = 2;
  constexpr int kTokens = 4;
  constexpr int kTaps = 4;
  constexpr int kHistory = kTaps - 1;
  constexpr float kScale = 0.3333333f;

  const auto x =
      Fill(static_cast<size_t>(kTokens) * kChannels, 71, -2.0f, 2.0f);
  const auto state =
      Fill(static_cast<size_t>(kHistory) * kChannels, 72, -2.0f, 2.0f);
  const std::vector<float> zero_weight(static_cast<size_t>(kTaps) * kChannels,
                                       0.0f);
  std::vector<float> window = state;
  window.insert(window.end(), x.begin(), x.end());

  // Non-symmetric dyn_weight [1, T, H, taps]:
  //   head 0: lag 0 (current token) = 1.0, others = 0 -> acc = x[t]
  //   head 1: lag taps - 1 (oldest) = 1.0, others = 0 -> acc = window[t]
  std::vector<float> dyn_weight(
      static_cast<size_t>(kTokens) * kNumHeads * kTaps, 0.0f);
  for (int t = 0; t < kTokens; ++t) {
    dyn_weight[(t * kNumHeads + 0) * kTaps + 0] = 1.0f;
    dyn_weight[(t * kNumHeads + 1) * kTaps + (kTaps - 1)] = 1.0f;
  }
  const LiteRtNvidiaShortConvParams p = {
      kChannels,           kTokens, kTaps,    /*silu=*/0,
      /*channels_last=*/1, kScale,  kNumHeads};
  std::vector<float> y, new_state;
  ref::ShortConv(p, x, state, zero_weight, /*valid_len=*/2, y, new_state,
                 &dyn_weight);
  for (int t = 0; t < kTokens; ++t) {
    for (int c = 0; c < kChannels; ++c) {
      const float cur = x[t * kChannels + c];
      const float conv = (c < kChannels / 2) ? cur : window[t * kChannels + c];
      const float expected = (conv + cur) * kScale;
      EXPECT_NEAR(y[t * kChannels + c], expected, 1e-6f)
          << "t=" << t << " c=" << c;
    }
  }
  EXPECT_EQ(new_state, Rows(window, kChannels, 2, kHistory));
}

}  // namespace
