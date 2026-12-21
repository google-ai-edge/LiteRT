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

#include "weight_loader/streaming/windowed_router.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_op_schema.h"

namespace weight_loader::streaming {
namespace {

using stream_testing::SyntheticRandom;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

WindowedRouterParams Params(int32_t experts, int32_t window, int32_t rows = 1) {
  WindowedRouterParams params;
  params.num_experts = experts;
  params.window_size = window;
  params.rows = rows;
  return params;
}

// The outputs of one call.
struct Result {
  std::vector<int32_t> state;  // [K + 1]
  std::vector<int32_t> trace;  // [rows, K + 1]
  std::vector<float> weights;  // [rows, K]
};

Result Route(const WindowedRouterParams& params,
             const std::vector<float>& logits,
             const std::vector<int32_t>& state_in, size_t logits_stride = 0) {
  const size_t window = params.window_size;
  Result result;
  result.state.assign(window + 1, -7);
  result.trace.assign(params.rows * (window + 1), -7);
  result.weights.assign(params.rows * window, -7.0f);
  WindowedRouterSelect(params, logits.data(),
                       logits_stride == 0 ? params.num_experts : logits_stride,
                       state_in.data(), result.state.data(),
                       result.trace.data(), result.weights.data());
  return result;
}

// The router written from its definition, as plainly as possible: a bitmap of
// the protected ids, a scan with a strict >, and weights in double.
struct Brute {
  std::vector<int32_t> ids;
  uint32_t step = 0;
  std::vector<double> weights;  // of the last row

  Brute(const WindowedRouterParams& params, const int32_t* state)
      : ids(params.window_size) {
    step = static_cast<uint32_t>(state[params.window_size]);
    for (int k = 0; k < params.window_size; ++k) {
      if (step == 0) {
        ids[k] = params.initial_window_ids.empty()
                     ? k
                     : params.initial_window_ids[k];
      } else {
        ids[k] = std::min(std::max(state[k], 0), params.num_experts - 1);
      }
    }
  }

  void Row(const WindowedRouterParams& params, const float* row) {
    const int window = params.window_size;
    const int slot = static_cast<int>(step % static_cast<uint32_t>(window));
    std::vector<char> is_protected(params.num_experts, 0);
    for (int i = 0; i < window; ++i) {
      if (i != slot) is_protected[ids[i]] = 1;
    }
    int best = -1;
    double best_key = 0;
    for (int e = 0; e < params.num_experts; ++e) {
      if (is_protected[e]) continue;
      const double key = std::isnan(row[e]) ? -HUGE_VAL : row[e];
      if (best < 0 || key > best_key) {
        best = e;
        best_key = key;
      }
    }
    ids[slot] = best;
    weights.assign(window, 0.0);
    double max_u = -HUGE_VAL;
    for (int k = 0; k < window; ++k) {
      max_u = std::max<double>(max_u, row[ids[k]]);
    }
    double sum = 0;
    for (int k = 0; k < window; ++k) {
      sum += std::exp(static_cast<double>(row[ids[k]]) - max_u);
    }
    for (int k = 0; k < window; ++k) {
      const double u = row[ids[k]];
      switch (params.combine) {
        case WindowedRouterParams::kSqrtSoftmax:
          weights[k] = std::sqrt(std::exp(u - max_u) / sum);
          break;
        case WindowedRouterParams::kSoftmax:
          weights[k] = std::exp(u - max_u) / sum;
          break;
        case WindowedRouterParams::kSigmoid:
          weights[k] = 1.0 / (1.0 + std::exp(-u));
          break;
      }
    }
    ++step;
  }
};

// Compares a call with the brute-force router, row by row.
void ExpectMatchesBrute(const WindowedRouterParams& params,
                        const std::vector<float>& logits,
                        const std::vector<int32_t>& state_in,
                        bool compare_weights = true) {
  const int window = params.window_size;
  const Result result = Route(params, logits, state_in);
  Brute brute(params, state_in.data());
  for (int r = 0; r < params.rows; ++r) {
    brute.Row(params, logits.data() + size_t{1} * r * params.num_experts);
    const int32_t* trace = result.trace.data() + r * (window + 1);
    for (int k = 0; k < window; ++k) {
      ASSERT_EQ(trace[k], brute.ids[k]) << "row " << r << " slot " << k;
      if (compare_weights) {
        const double expected = brute.weights[k];
        ASSERT_NEAR(result.weights[r * window + k], expected,
                    1e-5 * std::max(1.0, std::fabs(expected)))
            << "row " << r << " slot " << k;
      }
    }
    ASSERT_EQ(static_cast<uint32_t>(trace[window]), brute.step) << "row " << r;
  }
  for (int k = 0; k < window; ++k) {
    ASSERT_EQ(result.state[k], brute.ids[k]);
  }
  ASSERT_EQ(static_cast<uint32_t>(result.state[window]), brute.step);
}

std::vector<float> RandomLogits(SyntheticRandom& random, size_t count,
                                float low = -4.0f, float high = 4.0f) {
  std::vector<float> logits(count);
  for (float& value : logits) {
    value = random.NextFloat(low, high);
  }
  return logits;
}

TEST(WindowedRouterTest, ZeroStateUsesInitialWindow) {
  // E = 16, K = 4. A zero state is a new session: the window is 0, 1, 2, 3
  // and the first row replaces slot 0.
  const WindowedRouterParams params = Params(16, 4);
  std::vector<float> logits(16, 0.0f);
  logits[9] = 5.0f;
  const Result result = Route(params, logits, {0, 0, 0, 0, 0});
  EXPECT_THAT(result.state, ElementsAre(9, 1, 2, 3, 1));
  EXPECT_THAT(result.trace, ElementsAre(9, 1, 2, 3, 1));

  // Only the step makes a state fresh: ids next to a zero step are ignored.
  const Result ignored = Route(params, logits, {7, 7, 12, 15, 0});
  EXPECT_THAT(ignored.state, ElementsAre(9, 1, 2, 3, 1));
  EXPECT_EQ(ignored.weights, result.weights);

  // A state that is not fresh is used as it is.
  const Result resumed = Route(params, logits, {7, 8, 12, 15, 4});
  EXPECT_THAT(resumed.state, ElementsAre(9, 8, 12, 15, 5));
}

TEST(WindowedRouterTest, ConfigurableInitialWindow) {
  WindowedRouterParams params = Params(16, 4);
  params.initial_window_ids = {3, 0, 1, 2};
  std::vector<float> logits(16, 0.0f);
  logits[10] = 2.0f;
  Result result = Route(params, logits, {0, 0, 0, 0, 0});
  EXPECT_THAT(result.state, ElementsAre(10, 0, 1, 2, 1));

  // The expert in slot 0 of the initial window, 3, is not protected at step
  // 0, and 0, 1 and 2 are.
  logits.assign(16, 0.0f);
  logits[0] = 9.0f;
  logits[1] = 8.0f;
  logits[2] = 7.0f;
  logits[3] = 6.0f;
  result = Route(params, logits, {0, 0, 0, 0, 0});
  EXPECT_THAT(result.state, ElementsAre(3, 0, 1, 2, 1));

  params.initial_window_ids = {12, 5, 9, 14};
  logits.assign(16, 0.0f);
  logits[12] = -1.0f;
  logits[7] = 1.0f;
  result = Route(params, logits, {0, 0, 0, 0, 0});
  EXPECT_THAT(result.state, ElementsAre(7, 5, 9, 14, 1));
  // The second step replaces slot 1 of that window.
  result = Route(params, logits, result.state);
  EXPECT_THAT(result.state, ElementsAre(7, 0, 9, 14, 2));
}

TEST(WindowedRouterTest, ProtectsOnlyTheOtherKMinusOneSlots) {
  const WindowedRouterParams params = Params(16, 4);
  // Window 4, 5, 6, 7 at step 6: slot 2 (expert 6) is replaced; 4, 5 and 7
  // are protected.
  std::vector<float> logits(16, 0.0f);
  logits[4] = 100.0f;
  logits[5] = 90.0f;
  logits[7] = 80.0f;
  logits[11] = 3.0f;
  logits[6] = 2.0f;
  Result result = Route(params, logits, {4, 5, 6, 7, 6});
  // The three best experts are in the window already and cannot be picked
  // again: the best of the rest is.
  EXPECT_THAT(result.state, ElementsAre(4, 5, 11, 7, 7));
  // They stay in the window, and get the weights of their logits.
  EXPECT_GT(result.weights[0], result.weights[1]);
  EXPECT_GT(result.weights[1], result.weights[3]);
  EXPECT_GT(result.weights[3], result.weights[2]);

  // The same logits one step later: slot 3 (expert 7) is replaced, and 7 is
  // the best expert that is not in the other slots.
  result = Route(params, logits, result.state);
  EXPECT_THAT(result.state, ElementsAre(4, 5, 11, 7, 8));

  // No expert is ever in two slots.
  SyntheticRandom random(11);
  std::vector<int32_t> state = {0, 0, 0, 0, 0};
  for (int step = 0; step < 200; ++step) {
    result = Route(params, RandomLogits(random, 16), state);
    state = result.state;
    const std::set<int32_t> distinct(state.begin(), state.begin() + 4);
    ASSERT_EQ(distinct.size(), 4) << "step " << step;
  }
}

TEST(WindowedRouterTest, EvictionSlotOccupantCanBeReselected) {
  const WindowedRouterParams params = Params(16, 4);
  std::vector<float> logits(16, 0.0f);
  logits[6] = 9.0f;  // The occupant of the slot that step 6 replaces.
  logits[11] = 3.0f;
  const Result result = Route(params, logits, {4, 5, 6, 7, 6});
  // The window is unchanged (nothing to load); only the step counts.
  EXPECT_THAT(result.state, ElementsAre(4, 5, 6, 7, 7));
  EXPECT_THAT(result.trace, ElementsAre(4, 5, 6, 7, 7));

  // Over many steps with constant logits the window settles on the best K
  // experts and then re-selects them for ever.
  SyntheticRandom random(5);
  const std::vector<float> constant = RandomLogits(random, 16);
  std::vector<int32_t> state = {0, 0, 0, 0, 0};
  for (int step = 0; step < 8; ++step) {
    state = Route(params, constant, state).state;
  }
  std::vector<int32_t> order(16);
  for (int e = 0; e < 16; ++e) order[e] = e;
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return constant[a] > constant[b]; });
  const std::set<int32_t> best4(order.begin(), order.begin() + 4);
  EXPECT_EQ(std::set<int32_t>(state.begin(), state.begin() + 4), best4);
  for (int step = 0; step < 12; ++step) {
    const std::vector<int32_t> next = Route(params, constant, state).state;
    EXPECT_TRUE(std::equal(next.begin(), next.begin() + 4, state.begin()));
    EXPECT_EQ(next[4], state[4] + 1);
    state = next;
  }
}

TEST(WindowedRouterTest, TiesGoToLowestExpertId) {
  const WindowedRouterParams params = Params(16, 4);
  // Every logit equal: the lowest id that is not protected.
  std::vector<float> logits(16, 1.0f);
  Result result = Route(params, logits, {0, 0, 0, 0, 0});
  EXPECT_THAT(result.state, ElementsAre(0, 1, 2, 3, 1));
  result = Route(params, logits, {8, 9, 10, 11, 5});  // slot 1
  EXPECT_THAT(result.state, ElementsAre(8, 0, 10, 11, 6));
  result = Route(params, logits, {0, 1, 2, 3, 7});  // slot 3; 0, 1, 2 protected
  EXPECT_THAT(result.state, ElementsAre(0, 1, 2, 3, 8));

  // A tie for the maximum among some experts.
  logits.assign(16, 0.0f);
  logits[13] = 2.5f;
  logits[6] = 2.5f;
  logits[9] = 2.5f;
  result = Route(params, logits, {0, 1, 2, 3, 4});  // slot 0
  EXPECT_THAT(result.state, ElementsAre(6, 1, 2, 3, 5));
  // With the lowest of them protected, the next lowest.
  result = Route(params, logits, {0, 6, 2, 3, 4});
  EXPECT_THAT(result.state, ElementsAre(9, 6, 2, 3, 5));
  // -0 and +0 are equal.
  logits.assign(16, -1.0f);
  logits[12] = 0.0f;
  logits[5] = -0.0f;
  result = Route(params, logits, {0, 1, 2, 3, 4});
  EXPECT_THAT(result.state, ElementsAre(5, 1, 2, 3, 5));
  // Infinite logits tie as well.
  logits.assign(16, 0.0f);
  logits[14] = kInf;
  logits[7] = kInf;
  result = Route(params, logits, {0, 1, 2, 3, 4});
  EXPECT_EQ(result.state[0], 7);
}

TEST(WindowedRouterTest, SlotIsStepModK) {
  for (const int window : {1, 3, 4, 7}) {
    SCOPED_TRACE(window);
    const WindowedRouterParams params = Params(32, window);
    SyntheticRandom random(100 + window);
    std::vector<int32_t> state(window + 1, 0);
    for (int step = 0; step < 5 * window + 3; ++step) {
      // The window before this step (the initial window at step 0).
      std::vector<int32_t> before(state.begin(), state.begin() + window);
      if (step == 0) {
        for (int k = 0; k < window; ++k) before[k] = k;
      }
      // Logits that favor an expert outside the window, so that the slot
      // visibly changes.
      std::vector<float> logits = RandomLogits(random, 32);
      for (int e = 31; e >= 0; --e) {
        if (std::find(before.begin(), before.end(), e) == before.end()) {
          logits[e] = 10.0f;
          break;
        }
      }
      const Result result = Route(params, logits, state);
      ASSERT_EQ(result.state[window], step + 1);
      for (int k = 0; k < window; ++k) {
        if (k == step % window) {
          ASSERT_NE(result.state[k], before[k]) << "step " << step;
        } else {
          ASSERT_EQ(result.state[k], before[k]) << "step " << step;
        }
      }
      // The slot is recoverable from the trace.
      ASSERT_EQ(static_cast<uint32_t>(result.trace[window] - 1) % window,
                static_cast<uint32_t>(step % window));
      state = result.state;
    }
  }
  // The step is an unsigned 32-bit count: a negative state step is a large
  // one. 0xFFFFFFFE mod 4 = 2, then 0xFFFFFFFF mod 4 = 3, then it wraps to 0,
  // which is a fresh state.
  const WindowedRouterParams params = Params(16, 4);
  std::vector<float> logits(16, 0.0f);
  logits[15] = 1.0f;
  Result result = Route(params, logits, {4, 5, 6, 7, -2});
  EXPECT_THAT(result.state, ElementsAre(4, 5, 15, 7, -1));
  logits[15] = 0.0f;
  logits[14] = 1.0f;
  result = Route(params, logits, result.state);
  EXPECT_THAT(result.state, ElementsAre(4, 5, 15, 14, 0));
  // K = 3 at step 0x80000000 (INT32_MIN): 2147483648 mod 3 = 2.
  const WindowedRouterParams three = Params(16, 3);
  result = Route(three, logits, {4, 5, 6, std::numeric_limits<int32_t>::min()});
  EXPECT_THAT(result.state,
              ElementsAre(4, 5, 14, std::numeric_limits<int32_t>::min() + 1));
}

TEST(WindowedRouterTest, SqrtSoftmaxWeightsHaveUnitSquareSum) {
  SyntheticRandom random(21);
  for (const int window : {1, 2, 4, 8, 64, 256}) {
    const int experts = window * 4 + 3;
    const int rows = 25;
    WindowedRouterParams params = Params(experts, window, rows);
    params.combine = WindowedRouterParams::kSqrtSoftmax;
    // Wide logits: some weights are tiny.
    const std::vector<float> logits =
        RandomLogits(random, size_t{1} * rows * experts, -30.0f, 30.0f);
    const Result result =
        Route(params, logits, std::vector<int32_t>(window + 1, 0));
    for (int r = 0; r < rows; ++r) {
      double sum_of_squares = 0;
      for (int k = 0; k < window; ++k) {
        const double w = result.weights[r * window + k];
        ASSERT_GE(w, 0.0);
        ASSERT_LE(w, 1.0 + 1e-6);
        sum_of_squares += w * w;
      }
      ASSERT_LE(std::fabs(sum_of_squares - 1.0), 1e-5)
          << "K=" << window << " row " << r;
    }
  }
  // Exact values: logits ln(4) and 0 in a window of two give weights
  // sqrt(4/5) and sqrt(1/5).
  WindowedRouterParams params = Params(4, 2);
  std::vector<float> logits = {std::log(4.0f), 0.0f, -50.0f, -60.0f};
  Result result = Route(params, logits, {0, 1, 1});  // slot 1 keeps expert 1
  EXPECT_THAT(result.state, ElementsAre(0, 1, 2));
  EXPECT_NEAR(result.weights[0], std::sqrt(0.8), 1e-6);
  EXPECT_NEAR(result.weights[1], std::sqrt(0.2), 1e-6);
  // Equal logits give equal weights 1 / sqrt(K).
  logits = {1.5f, 1.5f, 1.5f, 1.5f};
  params = Params(4, 3);
  result = Route(params, logits, {0, 1, 2, 5});
  for (int k = 0; k < 3; ++k) {
    EXPECT_NEAR(result.weights[k], 1.0 / std::sqrt(3.0), 1e-6);
  }
  // K = 1: the one expert has weight 1.
  params = Params(4, 1);
  result = Route(params, {0.25f, -3.0f, 7.0f, 1.0f}, {0, 0});
  EXPECT_THAT(result.state, ElementsAre(2, 1));
  EXPECT_EQ(result.weights[0], 1.0f);
}

TEST(WindowedRouterTest, SoftmaxAndSigmoidCombine) {
  // Window 0, 1 kept by the logits; u = (ln 3, 0).
  const std::vector<float> logits = {std::log(3.0f), 0.0f, -50.0f, -60.0f};
  WindowedRouterParams params = Params(4, 2);
  params.combine = WindowedRouterParams::kSoftmax;
  Result result = Route(params, logits, {0, 1, 1});
  EXPECT_THAT(result.state, ElementsAre(0, 1, 2));
  EXPECT_NEAR(result.weights[0], 0.75, 1e-6);
  EXPECT_NEAR(result.weights[1], 0.25, 1e-6);

  params.combine = WindowedRouterParams::kSigmoid;
  result = Route(params, logits, {0, 1, 1});
  EXPECT_NEAR(result.weights[0], 0.75, 1e-6);  // 1 / (1 + 1/3)
  EXPECT_NEAR(result.weights[1], 0.5, 1e-6);

  SyntheticRandom random(31);
  for (const auto combine :
       {WindowedRouterParams::kSoftmax, WindowedRouterParams::kSigmoid}) {
    for (const int window : {1, 5, 32}) {
      const int experts = 100;
      const int rows = 10;
      params = Params(experts, window, rows);
      params.combine = combine;
      const std::vector<float> logits_rows =
          RandomLogits(random, size_t{1} * rows * experts, -8.0f, 8.0f);
      result = Route(params, logits_rows, std::vector<int32_t>(window + 1, 0));
      for (int r = 0; r < rows; ++r) {
        const float* row = logits_rows.data() + r * experts;
        const int32_t* ids = result.trace.data() + r * (window + 1);
        double sum = 0;
        double total = 0;
        for (int k = 0; k < window; ++k) {
          sum += std::exp(static_cast<double>(row[ids[k]]));
          total += result.weights[r * window + k];
        }
        for (int k = 0; k < window; ++k) {
          const double u = row[ids[k]];
          const double expected = combine == WindowedRouterParams::kSoftmax
                                      ? std::exp(u) / sum
                                      : 1.0 / (1.0 + std::exp(-u));
          ASSERT_NEAR(result.weights[r * window + k], expected, 1e-5);
        }
        if (combine == WindowedRouterParams::kSoftmax) {
          ASSERT_NEAR(total, 1.0, 1e-5);
        }
      }
    }
  }
}

TEST(WindowedRouterTest, MultiRowEqualsRepeatedSingleRow) {
  SyntheticRandom random(41);
  for (const auto combine :
       {WindowedRouterParams::kSqrtSoftmax, WindowedRouterParams::kSoftmax,
        WindowedRouterParams::kSigmoid}) {
    const int experts = 50;
    const int window = 6;
    const int rows = 17;
    // Rows that are further apart than E floats.
    const size_t stride = experts + 5;
    std::vector<float> logits(rows * stride, kNan);
    for (int r = 0; r < rows; ++r) {
      for (int e = 0; e < experts; ++e) {
        logits[r * stride + e] = random.NextFloat(-3.0f, 3.0f);
      }
    }
    WindowedRouterParams multi = Params(experts, window, rows);
    multi.combine = combine;
    multi.initial_window_ids = {5, 0, 1, 2, 3, 4};
    const std::vector<int32_t> start = {9, 8, 7, 6, 5, 4, 3};
    const Result all = Route(multi, logits, start, stride);

    WindowedRouterParams single = multi;
    single.rows = 1;
    std::vector<int32_t> state = start;
    for (int r = 0; r < rows; ++r) {
      const std::vector<float> row(logits.begin() + r * stride,
                                   logits.begin() + r * stride + experts);
      const Result one = Route(single, row, state);
      // For one row the trace is the new state.
      ASSERT_EQ(one.trace, one.state);
      // Row r of the multi-row call is bit for bit the single step.
      ASSERT_THAT(
          one.state,
          ElementsAreArray(all.trace.data() + r * (window + 1), window + 1));
      ASSERT_EQ(0,
                std::memcmp(one.weights.data(), all.weights.data() + r * window,
                            window * sizeof(float)));
      state = one.state;
    }
    // The state after all rows is the last row of the trace.
    EXPECT_EQ(all.state, state);
    EXPECT_THAT(all.state,
                ElementsAreArray(all.trace.data() + (rows - 1) * (window + 1),
                                 window + 1));
  }
  // From a zero state, too: the initial window is used once, by row 0.
  WindowedRouterParams multi = Params(20, 4, 9);
  const std::vector<float> logits = RandomLogits(random, 9 * 20);
  const Result all = Route(multi, logits, {0, 0, 0, 0, 0});
  WindowedRouterParams single = Params(20, 4, 1);
  std::vector<int32_t> state = {0, 0, 0, 0, 0};
  for (int r = 0; r < 9; ++r) {
    state = Route(single,
                  std::vector<float>(logits.begin() + r * 20,
                                     logits.begin() + (r + 1) * 20),
                  state)
                .state;
  }
  EXPECT_EQ(all.state, state);
  EXPECT_EQ(all.state[4], 9);
}

TEST(WindowedRouterTest, MatchesBruteForceOnRandomInputs) {
  SyntheticRandom random(51);
  for (int trial = 0; trial < 300; ++trial) {
    const int experts = 2 + static_cast<int>(random.Next() % 300);
    const int window = 1 + static_cast<int>(random.Next() % (experts - 1));
    const int rows = 1 + static_cast<int>(random.Next() % 12);
    WindowedRouterParams params = Params(experts, window, rows);
    params.combine =
        static_cast<WindowedRouterParams::Combine>(random.Next() % 3);
    if (random.Next() % 2 == 0) {
      // A random set of K distinct ids, in random order.
      std::vector<int32_t> all(experts);
      for (int e = 0; e < experts; ++e) all[e] = e;
      for (int k = 0; k < window; ++k) {
        std::swap(all[k], all[k + random.Next() % (experts - k)]);
      }
      params.initial_window_ids.assign(all.begin(), all.begin() + window);
    }
    // Logits on a coarse grid, so that ties are common.
    std::vector<float> logits(size_t{1} * rows * experts);
    const bool coarse = random.Next() % 2 == 0;
    for (float& value : logits) {
      value = coarse ? static_cast<float>(random.Next() % 7) - 3.0f
                     : random.NextFloat(-5.0f, 5.0f);
    }
    // A state from a zero step, a step in the middle, or garbage ids (which
    // are clamped, and may repeat).
    std::vector<int32_t> state(window + 1, 0);
    switch (random.Next() % 3) {
      case 0:
        break;
      case 1:
        for (int k = 0; k < window; ++k) state[k] = (k * 7 + trial) % experts;
        state[window] = 1 + static_cast<int32_t>(random.Next() % 1000);
        break;
      default:
        for (int k = 0; k < window; ++k) {
          state[k] =
              static_cast<int32_t>(random.Next() % (3 * experts)) - experts;
        }
        state[window] = static_cast<int32_t>(random.Next());
        if (state[window] == 0) state[window] = 1;
        break;
    }
    SCOPED_TRACE(testing::Message() << "trial " << trial << " E=" << experts
                                    << " K=" << window << " T=" << rows);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesBrute(params, logits, state));
  }
}

TEST(WindowedRouterTest, NanLogitsNeverWin) {
  const WindowedRouterParams params = Params(16, 4);
  // NaN everywhere but for a few finite logits, some of them very low.
  std::vector<float> logits(16, kNan);
  logits[4] = 0.0f;  // in the window
  logits[5] = 0.0f;  // in the window
  logits[6] = 0.0f;  // in the window
  logits[7] = 0.0f;  // in the window
  logits[13] = -1e30f;
  logits[10] = -2e30f;
  Result result = Route(params, logits, {4, 5, 6, 7, 5});  // slot 1
  // 5 itself is the best candidate; without it, 13 beats every NaN.
  EXPECT_THAT(result.state, ElementsAre(4, 5, 6, 7, 6));
  logits[5] = kNan;
  result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_THAT(result.state, ElementsAre(4, 13, 6, 7, 6));
  // A NaN at id 0, where an ascending scan starts, does not stick.
  logits[13] = kNan;
  logits[10] = -kInf;
  logits[12] = -3e38f;
  result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_THAT(result.state, ElementsAre(4, 12, 6, 7, 6));
  // A NaN counts as -infinity: among NaNs and -infinity, the lowest id.
  logits[12] = kNan;
  result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_THAT(result.state, ElementsAre(4, 0, 6, 7, 6));
  // Negative NaN and NaNs with payloads are NaNs too.
  uint32_t bits = 0xFFC12345u;
  float negative_nan;
  std::memcpy(&negative_nan, &bits, sizeof(negative_nan));
  logits.assign(16, negative_nan);
  logits[4] = logits[6] = logits[7] = 0.0f;
  logits[9] = -100.0f;
  result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_THAT(result.state, ElementsAre(4, 9, 6, 7, 6));

  // Random rows with many NaNs, against the brute-force router. The weights
  // are not compared: a NaN that is already in the window has no weight.
  SyntheticRandom random(61);
  for (int trial = 0; trial < 100; ++trial) {
    const int experts = 40;
    const int window = 1 + trial % 8;
    const int rows = 6;
    std::vector<float> rows_logits(rows * experts);
    for (float& value : rows_logits) {
      value = random.Next() % 3 == 0 ? kNan : random.NextFloat(-2.0f, 2.0f);
    }
    WindowedRouterParams random_params = Params(experts, window, rows);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesBrute(
        random_params, rows_logits, std::vector<int32_t>(window + 1, 0),
        /*compare_weights=*/false));
    // A NaN is selected only when every candidate is a NaN.
    const Result checked =
        Route(random_params, rows_logits, std::vector<int32_t>(window + 1, 0));
    std::vector<int32_t> ids(window);
    for (int k = 0; k < window; ++k) ids[k] = k;
    for (int r = 0; r < rows; ++r) {
      const float* row = rows_logits.data() + r * experts;
      const int slot = r % window;
      const int32_t picked = checked.trace[r * (window + 1) + slot];
      if (std::isnan(row[picked])) {
        for (int e = 0; e < experts; ++e) {
          bool is_protected = false;
          for (int k = 0; k < window; ++k) {
            is_protected |= k != slot && ids[k] == e;
          }
          ASSERT_TRUE(is_protected || std::isnan(row[e]))
              << "trial " << trial << " row " << r << ": NaN expert " << picked
              << " won over finite expert " << e;
        }
      }
      ids[slot] = picked;
    }
  }
}

TEST(WindowedRouterTest, LargeWindowAndExpertCounts) {
  // K = 256, E = 100000.
  {
    const int experts = 100000;
    const int window = 256;
    const int rows = window + 37;  // Every slot is replaced at least once.
    SyntheticRandom random(71);
    WindowedRouterParams params = Params(experts, window, rows);
    const std::vector<float> logits =
        RandomLogits(random, size_t{1} * rows * experts, -6.0f, 6.0f);
    const std::vector<int32_t> zero(window + 1, 0);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesBrute(params, logits, zero));
    const Result result = Route(params, logits, zero);
    EXPECT_EQ(result.state[window], rows);
    for (int r = 0; r < rows; ++r) {
      const int32_t* trace = result.trace.data() + r * (window + 1);
      const std::set<int32_t> distinct(trace, trace + window);
      ASSERT_EQ(distinct.size(), window) << "row " << r;
      ASSERT_GE(*distinct.begin(), 0);
      ASSERT_LT(*distinct.rbegin(), experts);
      double sum_of_squares = 0;
      for (int k = 0; k < window; ++k) {
        const double w = result.weights[r * window + k];
        sum_of_squares += w * w;
      }
      ASSERT_LE(std::fabs(sum_of_squares - 1.0), 1e-5) << "row " << r;
    }
    // Ids above 65535 are selected: nothing is 16 bits wide.
    EXPECT_GT(
        *std::max_element(result.state.begin(), result.state.begin() + window),
        65535);
  }
  // The best expert is the last one, E - 1, at E = 65536, 65537 and 100000,
  // with a window that starts at the top ids.
  for (const int experts : {65536, 65537, 100000}) {
    SCOPED_TRACE(experts);
    const int window = 256;
    WindowedRouterParams params = Params(experts, window);
    params.initial_window_ids.resize(window);
    for (int k = 0; k < window; ++k) {
      params.initial_window_ids[k] = experts - 2 - k;
    }
    std::vector<float> logits(experts, 0.0f);
    logits[experts - 1] = 1.0f;
    std::vector<int32_t> state(window + 1, 0);
    Result result = Route(params, logits, state);
    EXPECT_EQ(result.state[0], experts - 1);
    EXPECT_EQ(result.state[1], experts - 3);
    EXPECT_EQ(result.state[window], 1);
    // Then every logit equal: slot 1 gets the lowest id, 0.
    logits.assign(experts, 0.0f);
    result = Route(params, logits, result.state);
    EXPECT_EQ(result.state[0], experts - 1);
    EXPECT_EQ(result.state[1], 0);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesBrute(params, logits, state));
  }
  // The largest window of all: K = E - 1.
  {
    const int experts = 1000;
    const int window = 999;
    SyntheticRandom random(73);
    WindowedRouterParams params = Params(experts, window, 40);
    ASSERT_NO_FATAL_FAILURE(
        ExpectMatchesBrute(params, RandomLogits(random, 40 * experts),
                           std::vector<int32_t>(window + 1, 0)));
  }
}

TEST(WindowedRouterTest, StateIdsAreClamped) {
  const WindowedRouterParams params = Params(16, 4);
  std::vector<float> logits(16, 0.0f);
  logits[9] = 1.0f;
  // Ids out of [0, E) in a state that is not fresh are clamped into it.
  const Result result = Route(params, logits, {-5, 100, 6, 1 << 30, 5});
  EXPECT_THAT(result.state, ElementsAre(0, 9, 6, 15, 6));
}

TEST(WindowedRouterTest, StateOutMayBeStateIn) {
  const WindowedRouterParams params = Params(16, 4, 3);
  SyntheticRandom random(81);
  const std::vector<float> logits = RandomLogits(random, 3 * 16);
  const std::vector<int32_t> start = {4, 5, 6, 7, 2};
  const Result separate = Route(params, logits, start);
  std::vector<int32_t> state = start;
  std::vector<int32_t> trace(3 * 5);
  std::vector<float> weights(3 * 4);
  WindowedRouterSelect(params, logits.data(), 16, state.data(), state.data(),
                       trace.data(), weights.data());
  EXPECT_EQ(state, separate.state);
  EXPECT_EQ(trace, separate.trace);
  EXPECT_EQ(weights, separate.weights);
}

TEST(WindowedRouterTest, MaxActiveExpertsKeepsTheTopSlots) {
  WindowedRouterParams params = Params(16, 4);
  params.max_active_experts = 2;
  params.combine = WindowedRouterParams::kSoftmax;
  std::vector<float> logits(16, -20.0f);
  logits[4] = std::log(3.0f);
  logits[5] = -1.0f;
  logits[6] = 0.0f;
  logits[7] = -2.0f;
  // Slot 1 keeps expert 5. The two largest logits of the window are in slots
  // 0 and 2: only they get a weight, and the softmax is over the two.
  Result result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_THAT(result.state, ElementsAre(4, 5, 6, 7, 6));
  EXPECT_NEAR(result.weights[0], 0.75, 1e-6);
  EXPECT_EQ(result.weights[1], 0.0f);
  EXPECT_NEAR(result.weights[2], 0.25, 1e-6);
  EXPECT_EQ(result.weights[3], 0.0f);

  params.combine = WindowedRouterParams::kSqrtSoftmax;
  result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_NEAR(result.weights[0], std::sqrt(0.75), 1e-6);
  EXPECT_EQ(result.weights[1], 0.0f);
  EXPECT_NEAR(result.weights[2], 0.5, 1e-6);
  EXPECT_EQ(result.weights[3], 0.0f);

  params.combine = WindowedRouterParams::kSigmoid;
  result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_NEAR(result.weights[0], 0.75, 1e-6);
  EXPECT_EQ(result.weights[1], 0.0f);
  EXPECT_NEAR(result.weights[2], 0.5, 1e-6);
  EXPECT_EQ(result.weights[3], 0.0f);

  // Among equal logits the lowest slots are active.
  logits[4] = logits[5] = logits[6] = logits[7] = 1.0f;
  params.combine = WindowedRouterParams::kSoftmax;
  result = Route(params, logits, {4, 5, 6, 7, 5});
  EXPECT_THAT(result.weights, ElementsAre(0.5f, 0.5f, 0.0f, 0.0f));

  // M = K and M = 0 are the same: every slot is active.
  params.max_active_experts = 4;
  const Result all = Route(params, logits, {4, 5, 6, 7, 5});
  params.max_active_experts = 0;
  EXPECT_EQ(Route(params, logits, {4, 5, 6, 7, 5}).weights, all.weights);
  EXPECT_THAT(all.weights, ElementsAre(0.25f, 0.25f, 0.25f, 0.25f));
  // The selection does not depend on M.
  SyntheticRandom random(91);
  const std::vector<float> rows = RandomLogits(random, 20 * 16);
  WindowedRouterParams every = Params(16, 4, 20);
  WindowedRouterParams top1 = every;
  top1.max_active_experts = 1;
  const Result a = Route(every, rows, {0, 0, 0, 0, 0});
  const Result b = Route(top1, rows, {0, 0, 0, 0, 0});
  EXPECT_EQ(a.trace, b.trace);
  for (int r = 0; r < 20; ++r) {
    int active = 0;
    for (int k = 0; k < 4; ++k) {
      active += b.weights[r * 4 + k] != 0.0f ? 1 : 0;
    }
    EXPECT_EQ(active, 1);
  }
}

// Route() with the window frozen.
Result RouteFrozen(const WindowedRouterParams& params,
                   const std::vector<float>& logits,
                   const std::vector<int32_t>& state_in) {
  const size_t window = params.window_size;
  Result result;
  result.state.assign(window + 1, -7);
  result.trace.assign(params.rows * (window + 1), -7);
  result.weights.assign(params.rows * window, -7.0f);
  WindowedRouterSelect(params, logits.data(), params.num_experts,
                       state_in.data(), result.state.data(),
                       result.trace.data(), result.weights.data(),
                       /*freeze_window=*/true);
  return result;
}

// The weights of the experts `ids` for one row of logits, from the
// definition, in double.
std::vector<double> WeightsOf(const WindowedRouterParams& params,
                              const float* row,
                              const std::vector<int32_t>& ids) {
  double max_u = -HUGE_VAL;
  for (const int32_t id : ids) {
    max_u = std::max<double>(max_u, row[id]);
  }
  double sum = 0;
  for (const int32_t id : ids) {
    sum += std::exp(static_cast<double>(row[id]) - max_u);
  }
  std::vector<double> weights;
  for (const int32_t id : ids) {
    const double u = row[id];
    switch (params.combine) {
      case WindowedRouterParams::kSqrtSoftmax:
        weights.push_back(std::sqrt(std::exp(u - max_u) / sum));
        break;
      case WindowedRouterParams::kSoftmax:
        weights.push_back(std::exp(u - max_u) / sum);
        break;
      case WindowedRouterParams::kSigmoid:
        weights.push_back(1.0 / (1.0 + std::exp(-u)));
        break;
    }
  }
  return weights;
}

// An expert that is not among `ids`, starting the search at `from`.
int32_t ExpertOutside(const std::vector<int32_t>& ids, int32_t from,
                      int32_t experts) {
  int32_t expert = from % experts;
  while (std::find(ids.begin(), ids.end(), expert) != ids.end()) {
    expert = (expert + 1) % experts;
  }
  return expert;
}

// The frozen window (a control for measurements): every slot keeps its
// expert, whatever the logits say; the weights are those of the experts that
// stay; the step counts as usual.
TEST(WindowedRouterTest, FreezeWindowKeepsTheWindow) {
  constexpr int kExperts = 40;
  constexpr int kWindow = 6;
  SyntheticRandom random(77);
  for (const WindowedRouterParams::Combine combine :
       {WindowedRouterParams::kSqrtSoftmax, WindowedRouterParams::kSoftmax,
        WindowedRouterParams::kSigmoid}) {
    SCOPED_TRACE(static_cast<int>(combine));
    WindowedRouterParams params = Params(kExperts, kWindow);
    params.combine = combine;
    params.initial_window_ids = {31, 4, 17, 9, 22, 0};

    // One row at a time from the zero state, the state fed back: the window
    // stays the initial one for all of the steps.
    const std::vector<int32_t> initial = params.initial_window_ids;
    std::vector<int32_t> state(kWindow + 1, 0);
    for (int step = 0; step < 50; ++step) {
      SCOPED_TRACE(step);
      std::vector<float> logits = RandomLogits(random, kExperts);
      // The best candidate is outside the window: a router that is not frozen
      // puts it in the slot of this step.
      const int32_t outside = ExpertOutside(initial, step * 7 + 1, kExperts);
      logits[outside] = 9.0f;
      const Result moved = Route(params, logits, state);
      EXPECT_EQ(moved.state[step % kWindow], outside);

      const Result frozen = RouteFrozen(params, logits, state);
      const std::vector<double> expected =
          WeightsOf(params, logits.data(), initial);
      double sum = 0;
      double square_sum = 0;
      for (int k = 0; k < kWindow; ++k) {
        // The ids never change, in the state and in the trace.
        ASSERT_EQ(frozen.state[k], initial[k]) << k;
        ASSERT_EQ(frozen.trace[k], initial[k]) << k;
        // The weights are those of the experts that stayed.
        ASSERT_NEAR(frozen.weights[k], expected[k],
                    1e-5 * std::max(1.0, std::fabs(expected[k])))
            << k;
        sum += frozen.weights[k];
        square_sum += double{frozen.weights[k]} * frozen.weights[k];
      }
      if (combine == WindowedRouterParams::kSqrtSoftmax) {
        EXPECT_NEAR(square_sum, 1.0, 1e-5);
      } else if (combine == WindowedRouterParams::kSoftmax) {
        EXPECT_NEAR(sum, 1.0, 1e-5);
      }
      // The step counts as usual, so the slot that a consumer treats as the
      // arriving one rotates as usual.
      ASSERT_EQ(frozen.state[kWindow], step + 1);
      ASSERT_EQ(frozen.trace[kWindow], step + 1);
      state = frozen.state;
    }

    // Several rows, from a state that is not zero and holds other ids (one
    // of them to clamp): the same ids in every row, the step counted per row,
    // and the same as the rows one by one.
    constexpr int kRows = 5;
    params.rows = kRows;
    const std::vector<int32_t> state_in = {3, 8, 35, 12, 99, 19, 1234};
    const std::vector<int32_t> ids = {3, 8, 35, 12, kExperts - 1, 19};
    std::vector<float> rows = RandomLogits(random, kRows * kExperts);
    for (int r = 0; r < kRows; ++r) {
      rows[r * kExperts + ExpertOutside(ids, 11 * r, kExperts)] = 9.0f;
    }
    const Result frozen = RouteFrozen(params, rows, state_in);
    WindowedRouterParams one_row = params;
    one_row.rows = 1;
    std::vector<int32_t> fed_back = state_in;
    for (int r = 0; r < kRows; ++r) {
      SCOPED_TRACE(r);
      const float* row = rows.data() + r * kExperts;
      const std::vector<double> expected = WeightsOf(params, row, ids);
      const int32_t* trace = frozen.trace.data() + r * (kWindow + 1);
      const Result single = RouteFrozen(
          one_row, std::vector<float>(row, row + kExperts), fed_back);
      for (int k = 0; k < kWindow; ++k) {
        ASSERT_EQ(trace[k], ids[k]) << k;
        ASSERT_NEAR(frozen.weights[r * kWindow + k], expected[k],
                    1e-5 * std::max(1.0, std::fabs(expected[k])))
            << k;
        ASSERT_EQ(single.trace[k], trace[k]) << k;
        // Bit for bit.
        ASSERT_EQ(
            0, std::memcmp(&single.weights[k], &frozen.weights[r * kWindow + k],
                           sizeof(float)))
            << k;
      }
      ASSERT_EQ(trace[kWindow], 1234 + r + 1);
      ASSERT_EQ(single.trace[kWindow], trace[kWindow]);
      fed_back = single.state;
    }
    EXPECT_THAT(frozen.state,
                ElementsAre(3, 8, 35, 12, kExperts - 1, 19, 1234 + kRows));

    // Where the router would keep the window by itself (the occupant of the
    // slot of each row is the best candidate), frozen and not frozen are the
    // same bit for bit.
    std::vector<float> keep = RandomLogits(random, kRows * kExperts);
    for (int r = 0; r < kRows; ++r) {
      const int slot = (1234 + r) % kWindow;
      keep[r * kExperts + ids[slot]] = 20.0f;
    }
    const Result kept = Route(params, keep, state_in);
    const Result kept_frozen = RouteFrozen(params, keep, state_in);
    EXPECT_EQ(kept.state, kept_frozen.state);
    EXPECT_EQ(kept.trace, kept_frozen.trace);
    ASSERT_EQ(kept.weights.size(), kept_frozen.weights.size());
    EXPECT_EQ(0, std::memcmp(kept.weights.data(), kept_frozen.weights.data(),
                             kept.weights.size() * sizeof(float)));

    // Without the argument, and with it false, the router is the router: the
    // same as before for inputs that move the window.
    Result explicit_false;
    explicit_false.state.assign(kWindow + 1, -7);
    explicit_false.trace.assign(kRows * (kWindow + 1), -7);
    explicit_false.weights.assign(kRows * kWindow, -7.0f);
    WindowedRouterSelect(params, rows.data(), kExperts, state_in.data(),
                         explicit_false.state.data(),
                         explicit_false.trace.data(),
                         explicit_false.weights.data(),
                         /*freeze_window=*/false);
    const Result by_default = Route(params, rows, state_in);
    EXPECT_EQ(by_default.state, explicit_false.state);
    EXPECT_EQ(by_default.trace, explicit_false.trace);
    EXPECT_EQ(
        0, std::memcmp(by_default.weights.data(), explicit_false.weights.data(),
                       by_default.weights.size() * sizeof(float)));
    EXPECT_NE(by_default.trace, frozen.trace);
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesBrute(params, rows, state_in));

    // The frozen router may write its state in place too.
    std::vector<int32_t> in_place = state_in;
    std::vector<int32_t> trace(kRows * (kWindow + 1));
    std::vector<float> weights(kRows * kWindow);
    WindowedRouterSelect(params, rows.data(), kExperts, in_place.data(),
                         in_place.data(), trace.data(), weights.data(),
                         /*freeze_window=*/true);
    EXPECT_EQ(in_place, frozen.state);
    EXPECT_EQ(trace, frozen.trace);
  }
}

}  // namespace
}  // namespace weight_loader::streaming
