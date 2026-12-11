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

#include "tensor/models/common/sampler.h"

#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AnyOf;

TEST(SamplerTest, ValidatesSamplingOptions) {
  EXPECT_THAT(SamplingOptions{}.Validate(), IsOk());
  EXPECT_THAT((SamplingOptions{.temperature = 0.8f,
                               .top_k = 40,
                               .top_p = 0.9f,
                               .min_p = 0.05f,
                               .repetition_penalty = 1.1f})
                  .Validate(),
              IsOk());

  EXPECT_THAT((SamplingOptions{.top_p = 0.0f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplingOptions{.top_p = 1.5f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplingOptions{.min_p = -0.1f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplingOptions{.min_p = 1.1f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT((SamplingOptions{.repetition_penalty = 0.0f}).Validate(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      (SamplingOptions{.temperature = std::numeric_limits<float>::quiet_NaN()})
          .Validate(),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SamplerTest, GreedyAndRepetitionPenalty) {
  const std::vector<float> logits = {1.0f, 5.0f, 4.0f, -2.0f};
  Sampler greedy(SamplingOptions{.temperature = 0.0f});
  EXPECT_TRUE(greedy.options().IsPureGreedy());
  EXPECT_EQ(greedy.Sample(logits), 1);

  // With `repetition_penalty = 2.0f` and token 1 in history, `logits[1]` is
  // divided by 2.0 -> `2.5f`, so token 2 (`4.0f`) becomes the new argmax.
  Sampler penalized(
      SamplingOptions{.temperature = 0.0f, .repetition_penalty = 2.0f});
  EXPECT_FALSE(penalized.options().IsPureGreedy());
  EXPECT_EQ(penalized.Sample(logits, /*history=*/{1}), 2);
}

TEST(SamplerTest, TopKMinPAndTopPRestrictCandidatesDeterministically) {
  // Token 2 has logit 10.0, token 0 has 9.5, token 1 has 0.0, token 3 has -5.0.
  const std::vector<float> logits = {9.5f, 0.0f, 10.0f, -5.0f};

  // Top-K = 2 restricts sampling strictly to tokens {0, 2}.
  Sampler top2(SamplingOptions{.temperature = 1.0f, .top_k = 2, .seed = 12345});
  Sampler top2_clone(
      SamplingOptions{.temperature = 1.0f, .top_k = 2, .seed = 12345});
  absl::flat_hash_set<int> observed;
  for (int i = 0; i < 64; ++i) {
    const int s1 = top2.Sample(logits);
    const int s2 = top2_clone.Sample(logits);
    EXPECT_EQ(s1, s2);
    EXPECT_THAT(s1, AnyOf(0, 2));
    observed.insert(s1);
  }
  EXPECT_TRUE(observed.contains(0));
  EXPECT_TRUE(observed.contains(2));

  // `min_p = 0.8f` drops token 0 (`exp(-0.5) / (1 + exp(-0.5))` < 0.8 * max_p),
  // leaving only token 2.
  Sampler min_p_sampler(
      SamplingOptions{.temperature = 1.0f, .min_p = 0.8f, .seed = 42});
  for (int i = 0; i < 16; ++i) {
    EXPECT_EQ(min_p_sampler.Sample(logits), 2);
  }

  // `top_p = 0.5f` keeps only the highest-probability token (token 2, whose
  // probability is `1 / (1 + exp(-0.5)) ~= 0.622 >= 0.5`).
  Sampler top_p_sampler(
      SamplingOptions{.temperature = 1.0f, .top_p = 0.5f, .seed = 42});
  for (int i = 0; i < 16; ++i) {
    EXPECT_EQ(top_p_sampler.Sample(logits), 2);
  }
}

// `SampleTopK` over the sorted top-k logits draws what `Sample` draws over
// all of them, step by step from the same seed (ties by smaller token ID).
TEST(SamplerTest, SampleTopKMatchesSampleOverAllLogits) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  std::vector<float> logits(1000);
  for (float& v : logits) v = std::round(dist(rng) * 8.0f) / 8.0f;  // Ties.
  for (const SamplingOptions& options :
       {SamplingOptions{.temperature = 1.0f, .top_k = 64, .seed = 3},
        SamplingOptions{
            .temperature = 0.7f, .top_k = 40, .top_p = 0.9f, .seed = 5},
        SamplingOptions{
            .temperature = 1.3f, .top_k = 16, .min_p = 0.05f, .seed = 9},
        SamplingOptions{.temperature = 0.0f, .top_k = 16},
        SamplingOptions{.temperature = 1.0f, .top_k = 1}}) {
    std::vector<int> order(logits.size());
    absl::c_iota(order, 0);
    absl::c_stable_sort(order,
                        [&](int a, int b) { return logits[a] > logits[b]; });
    order.resize(options.top_k);
    std::vector<float> top_logits;
    for (const int token : order) top_logits.push_back(logits[token]);
    Sampler full(options);
    Sampler top_k(options);
    for (int i = 0; i < 200; ++i) {
      ASSERT_EQ(top_k.SampleTopK(top_logits, order), full.Sample(logits))
          << "draw " << i << ", top_k " << options.top_k;
    }
  }
}

// `SampleTopK` returns the first (highest) candidate without drawing when
// either `top_k == 1` or a non-positive temperature asks for greedy decoding.
TEST(SamplerTest, SampleTopKIsGreedyForTopKOneOrNonPositiveTemperature) {
  // Tied logits: a draw would return either token.
  const std::vector<float> top_logits = {1.0f, 1.0f};
  const std::vector<int> top_tokens = {7, 3};
  for (const SamplingOptions& options :
       {SamplingOptions{.temperature = 1.0f, .top_k = 1, .seed = 11},
        SamplingOptions{.temperature = -1.0f, .top_k = 2, .seed = 11}}) {
    Sampler sampler(options);
    for (int i = 0; i < 64; ++i) {
      ASSERT_EQ(sampler.SampleTopK(top_logits, top_tokens), 7)
          << "draw " << i << ", temperature " << options.temperature
          << ", top_k " << options.top_k;
    }
  }
}

}  // namespace
}  // namespace litert::tensor::models::common
