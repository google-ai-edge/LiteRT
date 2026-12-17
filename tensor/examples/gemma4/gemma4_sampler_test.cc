/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/examples/gemma4/gemma4_sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/utils/matchers.h"

namespace litert::tensor::examples::gemma4 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(ArgMaxTest, ReturnsTheFirstLargestLogit) {
  EXPECT_EQ(ArgMax(std::vector<float>{1.0f, 3.0f, 2.0f, 3.0f}), 1);
  // Longer than the vectorized lanes, with the maximum in the tail.
  std::vector<float> logits(37, -1.0f);
  logits[36] = 5.0f;
  EXPECT_EQ(ArgMax(logits), 36);
  logits[20] = 5.0f;
  EXPECT_EQ(ArgMax(logits), 20);
}

TEST(ArgMaxTest, IgnoresNaN) {
  // `absl::c_max_element` returns 0 here: every comparison with NaN is false.
  EXPECT_EQ(ArgMax(std::vector<float>{kNaN, 1.0f, 2.0f, kNaN}), 2);
  std::vector<float> logits(40, kNaN);
  logits[33] = -kInf;
  EXPECT_EQ(ArgMax(logits), 33);
  EXPECT_EQ(ArgMax(std::vector<float>(40, kNaN)), 0);
  EXPECT_EQ(ArgMax({}), 0);
  EXPECT_EQ(ArgMax(std::vector<float>{-kInf, -kInf}), 0);
}

TEST(SamplerOptionsTest, Validates) {
  EXPECT_THAT(SamplerOptions{}.Validate(), IsOk());
  EXPECT_THAT((SamplerOptions{.temperature = kNaN}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.temperature = kInf}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.temperature = -kInf}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.top_k = -1}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.top_p = 0.0f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.top_p = 1.5f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.top_p = kNaN}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.top_p = 1.0f, .min_p = 1.0f}).Validate(),
              IsOk());
  EXPECT_THAT((SamplerOptions{.min_p = -0.1f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.min_p = kNaN}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplerOptions{.min_p = 1.5f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(Gemma4Sampler::Create({.top_p = 2.0f}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Gemma4SamplerTest, GreedyPicksTheLargestLogit) {
  const std::vector<float> logits = {kNaN, 0.5f, 4.0f, 1.0f};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler greedy,
                                  Gemma4Sampler::Create({}));
  EXPECT_EQ(greedy.Sample(logits), 2);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler top_1,
      Gemma4Sampler::Create({.temperature = 1.0f, .top_k = 1}));
  EXPECT_EQ(top_1.Sample(logits), 2);
}

// Draws `num_draws` tokens and returns how often each one was drawn. Fails if
// a token is out of range.
absl::StatusOr<std::vector<int>> Histogram(Gemma4Sampler& sampler,
                                           const absl::Span<const float> logits,
                                           const int num_draws) {
  std::vector<int> counts(logits.size(), 0);
  for (int i = 0; i < num_draws; ++i) {
    const int32_t token = sampler.Sample(logits);
    if (token < 0 || token >= static_cast<int32_t>(logits.size())) {
      return absl::OutOfRangeError(absl::StrCat("token out of range: ", token));
    }
    ++counts[token];
  }
  return counts;
}

// Returns softmax(logits / temperature).
std::vector<double> Softmax(const std::vector<float>& logits,
                            const double temperature) {
  std::vector<double> probs(logits.size());
  const double max = *std::max_element(logits.begin(), logits.end());
  for (size_t i = 0; i < logits.size(); ++i) {
    probs[i] = std::exp((logits[i] - max) / temperature);
  }
  const double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
  for (double& p : probs) {
    p /= sum;
  }
  return probs;
}

TEST(Gemma4SamplerTest, FollowsTheTemperatureScaledSoftmax) {
  const std::vector<float> logits = {1.0f, 2.0f, 0.0f, 1.5f};
  constexpr int kDraws = 40000;
  for (const float temperature : {0.5f, 1.0f, 2.0f}) {
    SCOPED_TRACE(temperature);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        Gemma4Sampler sampler,
        Gemma4Sampler::Create({.temperature = temperature, .seed = 7}));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                    Histogram(sampler, logits, kDraws));
    const std::vector<double> probs = Softmax(logits, temperature);
    for (size_t i = 0; i < logits.size(); ++i) {
      EXPECT_NEAR(static_cast<double>(counts[i]) / kDraws, probs[i], 0.01)
          << "token " << i;
    }
  }
}

TEST(Gemma4SamplerTest, TopKOnlyDrawsTheMostLikelyTokens) {
  const std::vector<float> logits = {1.0f, 2.0f, 0.0f, 1.5f, 1.5f};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler sampler,
      Gemma4Sampler::Create({.temperature = 1.0f, .top_k = 2}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                  Histogram(sampler, logits, 20000));
  // Tokens 1 and 3 (the first of the tied 1.5 logits).
  EXPECT_EQ(counts[0], 0);
  EXPECT_EQ(counts[2], 0);
  EXPECT_EQ(counts[4], 0);
  const std::vector<double> probs = Softmax({2.0f, 1.5f}, 1.0);
  EXPECT_NEAR(counts[1] / 20000.0, probs[0], 0.015);
}

TEST(Gemma4SamplerTest, TopPKeepsTheSmallestNucleus) {
  // Probabilities 0.5, 0.3 and 0.2.
  const std::vector<float> logits = {std::log(0.5f), std::log(0.3f),
                                     std::log(0.2f)};
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        Gemma4Sampler sampler,
        Gemma4Sampler::Create({.temperature = 1.0f, .top_p = 0.6f}));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                    Histogram(sampler, logits, 20000));
    EXPECT_EQ(counts[2], 0);
    EXPECT_NEAR(counts[0] / 20000.0, 0.5 / 0.8, 0.015);
  }
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        Gemma4Sampler sampler,
        Gemma4Sampler::Create({.temperature = 1.0f, .top_p = 0.45f}));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                    Histogram(sampler, logits, 1000));
    EXPECT_EQ(counts[0], 1000);
  }
}

TEST(Gemma4SamplerTest, MinPDropsUnlikelyTokens) {
  // Probabilities 0.6, 0.3 and 0.1: min_p 0.2 keeps p >= 0.12.
  const std::vector<float> logits = {std::log(0.6f), std::log(0.3f),
                                     std::log(0.1f)};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler sampler,
      Gemma4Sampler::Create({.temperature = 1.0f, .min_p = 0.2f}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                  Histogram(sampler, logits, 20000));
  EXPECT_EQ(counts[2], 0);
  EXPECT_NEAR(counts[0] / 20000.0, 0.6 / 0.9, 0.015);
}

TEST(Gemma4SamplerTest, NeverDrawsNaNLogits) {
  const std::vector<float> logits = {kNaN, 0.0f, kNaN, 0.0f, kNaN};
  for (const int top_k : {0, 2, 4}) {
    for (const float top_p : {1.0f, 0.9f}) {
      SCOPED_TRACE(testing::Message()
                   << "top_k=" << top_k << " top_p=" << top_p);
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          Gemma4Sampler sampler,
          Gemma4Sampler::Create(
              {.temperature = 1.0f, .top_k = top_k, .top_p = top_p}));
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                      Histogram(sampler, logits, 2000));
      EXPECT_EQ(counts[0] + counts[2] + counts[4], 0);
    }
  }
  // All NaN: falls back to token 0 instead of reading garbage.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler sampler,
                                  Gemma4Sampler::Create({.temperature = 1.0f}));
  EXPECT_EQ(sampler.Sample(std::vector<float>(5, kNaN)), 0);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler top_2,
      Gemma4Sampler::Create({.temperature = 1.0f, .top_k = 2}));
  EXPECT_EQ(top_2.Sample(std::vector<float>(5, kNaN)), 0);
}

TEST(Gemma4SamplerTest, EmptyLogitsGiveTokenZero) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler sampler,
                                  Gemma4Sampler::Create({.temperature = 1.0f}));
  EXPECT_EQ(sampler.Sample({}), 0);
}

TEST(Gemma4SamplerTest, InfiniteLogitsAreHandled) {
  for (const int top_k : {0, 2}) {
    for (const float top_p : {1.0f, 0.9f}) {
      SCOPED_TRACE(testing::Message()
                   << "top_k=" << top_k << " top_p=" << top_p);
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          Gemma4Sampler sampler,
          Gemma4Sampler::Create(
              {.temperature = 1.0f, .top_k = top_k, .top_p = top_p}));
      // `+inf` takes all the probability, the first one on ties.
      const std::vector<float> plus_inf = {0.0f, kInf, 1.0f, kInf};
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> plus_inf_counts,
                                      Histogram(sampler, plus_inf, 100));
      EXPECT_EQ(plus_inf_counts[1], 100);
      // `-inf` is never drawn, even when `top_k` keeps it.
      const std::vector<float> minus_inf = {-kInf, 0.0f, -kInf, 0.5f};
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> minus_inf_counts,
                                      Histogram(sampler, minus_inf, 2000));
      EXPECT_EQ(minus_inf_counts[0] + minus_inf_counts[2], 0);
      // Nothing to draw from: the first token.
      EXPECT_EQ(sampler.Sample(std::vector<float>(4, -kInf)), 0);
    }
  }
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler top_3,
      Gemma4Sampler::Create({.temperature = 1.0f, .top_k = 3}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const std::vector<int> counts,
      Histogram(top_3, std::vector<float>{-kInf, 0.0f, -kInf, 0.5f}, 2000));
  EXPECT_EQ(counts[0] + counts[2], 0);
}

TEST(Gemma4SamplerTest, MinPOfOneOnlyKeepsTheTiedMostLikelyTokens) {
  const std::vector<float> logits = {1.0f, 2.0f, 2.0f, 0.0f};
  for (const int top_k : {0, 3}) {
    for (const float top_p : {1.0f, 0.99f}) {
      SCOPED_TRACE(testing::Message()
                   << "top_k=" << top_k << " top_p=" << top_p);
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          Gemma4Sampler sampler, Gemma4Sampler::Create({.temperature = 1.0f,
                                                        .top_k = top_k,
                                                        .top_p = top_p,
                                                        .min_p = 1.0f}));
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                      Histogram(sampler, logits, 2000));
      EXPECT_EQ(counts[0] + counts[3], 0);
      EXPECT_GT(counts[1], 0);
      EXPECT_GT(counts[2], 0);
    }
  }
}

TEST(Gemma4SamplerTest, MinPThenTopPTruncate) {
  // Probabilities 0.5, 0.3, 0.15 and 0.05. `min_p = 0.2` keeps p >= 0.1, then
  // `top_p = 0.7` keeps the first two tokens, relative to all the tokens or to
  // the `top_k = 3` ones.
  const std::vector<float> logits = {std::log(0.5f), std::log(0.3f),
                                     std::log(0.15f), std::log(0.05f)};
  for (const int top_k : {0, 3}) {
    SCOPED_TRACE(testing::Message() << "top_k=" << top_k);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler sampler,
                                    Gemma4Sampler::Create({.temperature = 1.0f,
                                                           .top_k = top_k,
                                                           .top_p = 0.7f,
                                                           .min_p = 0.2f}));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<int> counts,
                                    Histogram(sampler, logits, 20000));
    EXPECT_EQ(counts[2] + counts[3], 0);
    EXPECT_NEAR(counts[0] / 20000.0, 0.5 / 0.8, 0.015);
  }
}

TEST(Gemma4SamplerTest, SameSeedSameTokens) {
  std::vector<float> logits(100);
  std::iota(logits.begin(), logits.end(), 0.0f);
  for (float& logit : logits) {
    logit = std::sin(logit);
  }
  const SamplerOptions options = {.temperature = 1.0f, .seed = 42};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler a,
                                  Gemma4Sampler::Create(options));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Gemma4Sampler b,
                                  Gemma4Sampler::Create(options));
  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(a.Sample(logits), b.Sample(logits));
  }
}

// Every token of the nucleus can be drawn, and no other.
TEST(Gemma4SamplerTest, TopPDrawsTheWholeNucleus) {
  // Close logits, so that many tokens share a probability bin and the nucleus
  // ends inside a bin.
  constexpr int kVocabSize = 1000;
  std::vector<float> logits(kVocabSize);
  for (int i = 0; i < kVocabSize; ++i) {
    logits[i] = 0.5f * static_cast<float>((i * 7919) % kVocabSize) / kVocabSize;
  }
  constexpr float kTopP = 0.5f;
  std::vector<int32_t> order(kVocabSize);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
  });
  const std::vector<double> probs = Softmax(logits, 1.0);
  absl::flat_hash_set<int32_t> nucleus;
  double cumulative = 0.0;
  for (const int32_t id : order) {
    nucleus.insert(id);
    cumulative += probs[id];
    if (cumulative >= kTopP) {
      break;
    }
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler sampler,
      Gemma4Sampler::Create({.temperature = 1.0f, .top_p = kTopP}));
  absl::flat_hash_set<int32_t> drawn;
  // Every token has a probability above 7e-4: 30000 draws miss one of the
  // nucleus with a probability below 1e-7.
  for (int i = 0; i < 30000; ++i) {
    drawn.insert(sampler.Sample(logits));
  }
  EXPECT_EQ(drawn, nucleus);
}

// On a Gemma sized vocabulary, every drawn token must belong to the set the
// options allow, computed by brute force over the fully sorted logits.
TEST(Gemma4SamplerTest, LargeVocabularyMatchesBruteForceSupport) {
  constexpr int kVocabSize = 262144;
  std::mt19937 rng(3);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  std::vector<float> logits(kVocabSize);
  for (float& logit : logits) {
    logit = normal(rng);
  }
  struct Case {
    int top_k;
    float top_p;
    float min_p;
  };
  for (const Case c :
       {Case{0, 0.9f, 0.0f}, Case{64, 0.95f, 0.0f}, Case{0, 1.0f, 0.05f},
        Case{40, 0.8f, 0.01f}, Case{0, 0.5f, 0.001f}}) {
    SCOPED_TRACE(testing::Message() << "top_k=" << c.top_k << " top_p="
                                    << c.top_p << " min_p=" << c.min_p);
    const float temperature = 0.8f;
    // Brute force: sort everything, then apply top_k, min_p and top_p.
    std::vector<int32_t> order(kVocabSize);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    if (c.top_k > 0) {
      order.resize(c.top_k);
    }
    const double max = logits[order[0]];
    std::vector<double> weights;
    double normalizer = 0.0;
    for (const int32_t id : order) {
      weights.push_back(std::exp((logits[id] - max) / temperature));
      normalizer += weights.back();
    }
    absl::flat_hash_set<int32_t> allowed;
    double cumulative = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
      if (weights[i] < c.min_p) {
        break;
      }
      allowed.insert(order[i]);
      cumulative += weights[i];
      if (cumulative >= c.top_p * normalizer) {
        break;
      }
    }

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        Gemma4Sampler sampler,
        Gemma4Sampler::Create({.temperature = temperature,
                               .top_k = c.top_k,
                               .top_p = c.top_p,
                               .min_p = c.min_p}));
    for (int i = 0; i < 200; ++i) {
      const int32_t token = sampler.Sample(logits);
      EXPECT_TRUE(allowed.contains(token)) << "token " << token;
    }
  }
}

TEST(Gemma4SamplerTest, SubnormalTemperatureFallsBackToArgMax) {
  const std::vector<float> logits = {1.0f, 3.0f, 2.0f};
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      Gemma4Sampler sampler,
      Gemma4Sampler::Create(
          {.temperature = std::numeric_limits<float>::denorm_min()}));
  EXPECT_EQ(sampler.Sample(logits), 1);
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4
