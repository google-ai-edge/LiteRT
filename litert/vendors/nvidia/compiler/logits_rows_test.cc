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

using Dims = std::vector<int32_t>;

TEST(LogitsRowsTest, PrefixConcatAcceptsLogitsThenHiddenOnLastAxis) {
  // The decode output of an omni bundle: vocabulary logits followed by the
  // final hidden state.
  const Dims logits = {1, 1, 248168};
  const std::vector<Dims> others = {{1, 1, 2048}};
  const Dims out = {1, 1, 250216};
  EXPECT_EQ(LogitsPrefixConcatAxis(logits, others, out, 2), 2);
  EXPECT_EQ(LogitsPrefixConcatAxis(logits, others, out, -1), 2);
}

TEST(LogitsRowsTest, PrefixConcatAcceptsOtherRanksAndRowCountsUpToCap) {
  EXPECT_EQ(
      LogitsPrefixConcatAxis(Dims{100}, std::vector<Dims>{{28}}, Dims{128}, 0),
      0);
  EXPECT_EQ(
      LogitsPrefixConcatAxis(Dims{100}, std::vector<Dims>{{28}}, Dims{128}, -1),
      0);
  EXPECT_EQ(LogitsPrefixConcatAxis(Dims{4, 100}, std::vector<Dims>{{4, 28}},
                                   Dims{4, 128}, 1),
            1);
  EXPECT_EQ(LogitsPrefixConcatAxis(Dims{1, 1, 8, 100},
                                   std::vector<Dims>{{1, 1, 8, 28}},
                                   Dims{1, 1, 8, 128}, -1),
            3);
  EXPECT_EQ(
      LogitsPrefixConcatAxis(Dims{1, kMaxUnnamedLogitsRows, 100},
                             std::vector<Dims>{{1, kMaxUnnamedLogitsRows, 28}},
                             Dims{1, kMaxUnnamedLogitsRows, 128}, 2),
      2);
}

TEST(LogitsRowsTest, PrefixConcatAcceptsOneToFourOthers) {
  const Dims logits = {1, 1, 100};
  EXPECT_EQ(LogitsPrefixConcatAxis(
                logits, std::vector<Dims>{{1, 1, 8}, {1, 1, 4}, {1, 1, 16}},
                Dims{1, 1, 128}, 2),
            2);
  const std::vector<Dims> four(kMaxLogitsConcatOthers, Dims{1, 1, 7});
  EXPECT_EQ(LogitsPrefixConcatAxis(logits, four, Dims{1, 1, 128}, 2), 2);
}

TEST(LogitsRowsTest, PrefixConcatRejectsZeroOrMoreThanFourOthers) {
  const Dims logits = {1, 1, 100};
  EXPECT_FALSE(
      LogitsPrefixConcatAxis(logits, std::vector<Dims>{}, Dims{1, 1, 100}, 2)
          .has_value());
  const std::vector<Dims> five(kMaxLogitsConcatOthers + 1, Dims{1, 1, 7});
  EXPECT_FALSE(
      LogitsPrefixConcatAxis(logits, five, Dims{1, 1, 135}, 2).has_value());
}

TEST(LogitsRowsTest, PrefixConcatRejectsNonLastAxis) {
  // [1, 1, 64] and [1, 1, 64] joined on the row axis give [1, 2, 64].
  const Dims logits = {1, 1, 64};
  const std::vector<Dims> others = {{1, 1, 64}};
  for (const int32_t axis : {0, 1, -2, -3}) {
    EXPECT_FALSE(LogitsPrefixConcatAxis(logits, others, Dims{1, 2, 64}, axis)
                     .has_value())
        << "axis " << axis;
    EXPECT_FALSE(LogitsPrefixConcatAxis(logits, others, Dims{1, 1, 128}, axis)
                     .has_value())
        << "axis " << axis;
  }
  // Out of range on either side.
  for (const int32_t axis : {3, -4, 5, -100}) {
    EXPECT_FALSE(LogitsPrefixConcatAxis(logits, others, Dims{1, 1, 128}, axis)
                     .has_value())
        << "axis " << axis;
  }
}

TEST(LogitsRowsTest, PrefixConcatRejectsRankMismatch) {
  const Dims out = {1, 1, 128};
  // Logits of another rank.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 100},
                                      std::vector<Dims>{{1, 1, 28}}, out, 2)
                   .has_value());
  // An other operand of another rank.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, 100},
                                      std::vector<Dims>{{1, 28}}, out, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, 100},
                                      std::vector<Dims>{{1, 1, 1, 28}}, out, 2)
                   .has_value());
  EXPECT_FALSE(
      LogitsPrefixConcatAxis(Dims{1, 1, 100}, std::vector<Dims>{{}}, out, 2)
          .has_value());
  // An output of another rank.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, 100},
                                      std::vector<Dims>{{1, 1, 28}},
                                      Dims{1, 128}, 1)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{}, std::vector<Dims>{{}}, Dims{}, 0)
                   .has_value());
}

TEST(LogitsRowsTest, PrefixConcatRejectsLeadingDimMismatch) {
  // Rows differ between the logits and the other operand.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 4, 100},
                                      std::vector<Dims>{{1, 1, 28}},
                                      Dims{1, 4, 128}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, 100},
                                      std::vector<Dims>{{1, 4, 28}},
                                      Dims{1, 4, 128}, 2)
                   .has_value());
  // Rows differ between the operands and the output.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 4, 100},
                                      std::vector<Dims>{{1, 4, 28}},
                                      Dims{1, 2, 128}, 2)
                   .has_value());
  // Only the second of two other operands differs.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 4, 100},
                                      std::vector<Dims>{{1, 4, 20}, {1, 2, 8}},
                                      Dims{1, 4, 128}, 2)
                   .has_value());
  // A batch above one is not a row block.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{2, 1, 100},
                                      std::vector<Dims>{{2, 1, 28}},
                                      Dims{2, 1, 128}, 2)
                   .has_value());
}

TEST(LogitsRowsTest, PrefixConcatRejectsDynamicOrEmptyDims) {
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, -1, 100},
                                      std::vector<Dims>{{1, -1, 28}},
                                      Dims{1, -1, 128}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{-1, 1, 100},
                                      std::vector<Dims>{{-1, 1, 28}},
                                      Dims{-1, 1, 128}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, -1},
                                      std::vector<Dims>{{1, 1, 28}},
                                      Dims{1, 1, -1}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, 100},
                                      std::vector<Dims>{{1, 1, -1}},
                                      Dims{1, 1, 99}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, 128},
                                      std::vector<Dims>{{1, 1, 0}},
                                      Dims{1, 1, 128}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1, 0},
                                      std::vector<Dims>{{1, 1, 128}},
                                      Dims{1, 1, 128}, 2)
                   .has_value());
}

TEST(LogitsRowsTest, PrefixConcatRejectsMoreThanThirtyTwoRows) {
  EXPECT_FALSE(LogitsPrefixConcatAxis(
                   Dims{1, kMaxUnnamedLogitsRows + 1, 100},
                   std::vector<Dims>{{1, kMaxUnnamedLogitsRows + 1, 28}},
                   Dims{1, kMaxUnnamedLogitsRows + 1, 128}, 2)
                   .has_value());
  // A prefill-sized output.
  EXPECT_FALSE(LogitsPrefixConcatAxis(Dims{1, 1024, 100},
                                      std::vector<Dims>{{1, 1024, 28}},
                                      Dims{1, 1024, 128}, 2)
                   .has_value());
}

TEST(LogitsRowsTest, PrefixConcatRejectsWidthMismatch) {
  const Dims logits = {1, 1, 248168};
  const std::vector<Dims> others = {{1, 1, 2048}};
  EXPECT_FALSE(LogitsPrefixConcatAxis(logits, others, Dims{1, 1, 250215}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(logits, others, Dims{1, 1, 250217}, 2)
                   .has_value());
  EXPECT_FALSE(LogitsPrefixConcatAxis(logits, others, Dims{1, 1, 248168}, 2)
                   .has_value());
  // Widths whose sum does not fit in 32 bits never match an output width.
  EXPECT_FALSE(
      LogitsPrefixConcatAxis(Dims{1, 1, 2147483647},
                             std::vector<Dims>{{1, 1, 2147483647}, {1, 1, 2}},
                             Dims{1, 1, 2147483647}, 2)
          .has_value());
  EXPECT_FALSE(
      LogitsPrefixConcatAxis(Dims{1, 1, 2147483647},
                             std::vector<Dims>{{1, 1, 2147483647}, {1, 1, 4}},
                             Dims{1, 1, 2}, 2)
          .has_value());
}

}  // namespace
}  // namespace litert::nvidia
