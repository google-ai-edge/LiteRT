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

#include "litert/vendors/nvidia/compiler/logits_rows.h"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(LogitsRowsTest, LastAxisRowsAcceptsValidShapesUpToCap) {
  EXPECT_EQ(LastAxisRows(std::vector<int32_t>{128}), 1);
  EXPECT_EQ(LastAxisRows(std::vector<int32_t>{1, 128}), 1);
  EXPECT_EQ(LastAxisRows(std::vector<int32_t>{5, 128}), 5);
  EXPECT_EQ(LastAxisRows(std::vector<int32_t>{1, 1, 128}), 1);
  EXPECT_EQ(LastAxisRows(std::vector<int32_t>{1, 6, 128}), 6);
  EXPECT_EQ(LastAxisRows(std::vector<int32_t>{1, 1, 8, 128}), 8);
  EXPECT_EQ(LastAxisRows(std::vector<int32_t>{1, kMaxUnnamedLogitsRows, 128}),
            kMaxUnnamedLogitsRows);
}

TEST(LogitsRowsTest, LastAxisRowsRejectsDynamicLeadingBatchAndPrefill) {
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{}).has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{0}).has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{-1}).has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{1, 0, 128}).has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{1, -1, 128}).has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{1, 4, -1}).has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{2, 1, 128}).has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{1, 2, 4, 128}).has_value());
  EXPECT_FALSE(
      LastAxisRows(std::vector<int32_t>{1, kMaxUnnamedLogitsRows + 1, 128})
          .has_value());
  EXPECT_FALSE(LastAxisRows(std::vector<int32_t>{1, 128, 128}).has_value());
}

TEST(LogitsRowsTest, OneRowMatchesFloatAndQuantizedWeights) {
  const std::vector<int32_t> emb = {1, 1, 64};
  const std::vector<int32_t> out = {1, 1, 200};
  const std::vector<int32_t> weights = {200, 64};
  EXPECT_TRUE(
      UnnamedLogitsCandidate(emb, out, weights, /*float_weights=*/false));
  EXPECT_TRUE(
      UnnamedLogitsCandidate(emb, out, weights, /*float_weights=*/true));
  // Rank-1 embedding and rank-3 1-row output still both have 1 row.
  EXPECT_TRUE(UnnamedLogitsCandidate(std::vector<int32_t>{64}, out, weights,
                                     /*float_weights=*/false));
}

TEST(LogitsRowsTest, MultiRowRequiresFloatWeightsAndEqualRowCount) {
  const std::vector<int32_t> emb = {1, 5, 64};
  const std::vector<int32_t> out = {1, 5, 200};
  const std::vector<int32_t> weights = {200, 64};
  EXPECT_TRUE(
      UnnamedLogitsCandidate(emb, out, weights, /*float_weights=*/true));
  EXPECT_FALSE(
      UnnamedLogitsCandidate(emb, out, weights, /*float_weights=*/false));

  // Boundary at kMaxUnnamedLogitsRows vs +1.
  EXPECT_TRUE(UnnamedLogitsCandidate(
      std::vector<int32_t>{1, kMaxUnnamedLogitsRows, 64},
      std::vector<int32_t>{1, kMaxUnnamedLogitsRows, 200}, weights,
      /*float_weights=*/true));
  EXPECT_FALSE(UnnamedLogitsCandidate(
      std::vector<int32_t>{1, kMaxUnnamedLogitsRows + 1, 64},
      std::vector<int32_t>{1, kMaxUnnamedLogitsRows + 1, 200}, weights,
      /*float_weights=*/true));

  // Row count mismatch between embeddings and output.
  EXPECT_FALSE(UnnamedLogitsCandidate(std::vector<int32_t>{1, 1, 64}, out,
                                      weights, /*float_weights=*/true));
  EXPECT_FALSE(UnnamedLogitsCandidate(emb, std::vector<int32_t>{1, 4, 200},
                                      weights, /*float_weights=*/true));
}

TEST(LogitsRowsTest, RejectsOddEmbeddingWidthOrMismatchedWeights) {
  EXPECT_FALSE(UnnamedLogitsCandidate(
      std::vector<int32_t>{1, 4, 63}, std::vector<int32_t>{1, 4, 200},
      std::vector<int32_t>{200, 63}, /*float_weights=*/true));
  EXPECT_FALSE(UnnamedLogitsCandidate(
      std::vector<int32_t>{1, 4, 64}, std::vector<int32_t>{1, 4, 200},
      std::vector<int32_t>{200, 32}, /*float_weights=*/true));
  EXPECT_FALSE(UnnamedLogitsCandidate(
      std::vector<int32_t>{1, 4, 64}, std::vector<int32_t>{1, 4, 200},
      std::vector<int32_t>{199, 64}, /*float_weights=*/true));
  EXPECT_FALSE(UnnamedLogitsCandidate(
      std::vector<int32_t>{1, 4, 64}, std::vector<int32_t>{1, 4, 200},
      std::vector<int32_t>{1, 200, 64}, /*float_weights=*/true));
}

}  // namespace
}  // namespace litert::nvidia
