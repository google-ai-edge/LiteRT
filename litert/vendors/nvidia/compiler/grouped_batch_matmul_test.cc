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

#include "litert/vendors/nvidia/compiler/grouped_batch_matmul.h"

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(GroupedBatchMatmulTest, AcceptsSingleLeadingBatchBothAdjY) {
  {
    const auto plan = PlanGroupedBatchMatmul(std::vector<int64_t>{5, 8, 1, 64},
                                             std::vector<int64_t>{8, 64, 128},
                                             /*adj_x=*/false, /*adj_y=*/false);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->m, 5);
    EXPECT_EQ(plan->g, 8);
    EXPECT_EQ(plan->r, 1);
    EXPECT_EQ(plan->k, 64);
    EXPECT_EQ(plan->n, 128);
  }
  {
    const auto plan = PlanGroupedBatchMatmul(
        std::vector<int64_t>{5, 8, 1, 64}, std::vector<int64_t>{1, 8, 128, 64},
        /*adj_x=*/false, /*adj_y=*/true);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->m, 5);
    EXPECT_EQ(plan->g, 8);
    EXPECT_EQ(plan->r, 1);
    EXPECT_EQ(plan->k, 64);
    EXPECT_EQ(plan->n, 128);
  }
}

TEST(GroupedBatchMatmulTest, AcceptsMultipleLeadingDimsAndMultiRow) {
  const auto plan = PlanGroupedBatchMatmul(
      std::vector<int64_t>{2, 3, 4, 5, 32},
      std::vector<int64_t>{1, 1, 4, 32, 48}, /*adj_x=*/false, /*adj_y=*/false);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->m, 6);
  EXPECT_EQ(plan->g, 4);
  EXPECT_EQ(plan->r, 5);
  EXPECT_EQ(plan->k, 32);
  EXPECT_EQ(plan->n, 48);

  // Leading 1s mixed with >1 batch dims still give M > 1.
  const auto mixed = PlanGroupedBatchMatmul(
      std::vector<int64_t>{1, 4, 1, 6, 3, 16}, std::vector<int64_t>{6, 24, 16},
      /*adj_x=*/false, /*adj_y=*/true);
  ASSERT_TRUE(mixed.has_value());
  EXPECT_EQ(mixed->m, 4);
  EXPECT_EQ(mixed->g, 6);
  EXPECT_EQ(mixed->r, 3);
  EXPECT_EQ(mixed->k, 16);
  EXPECT_EQ(mixed->n, 24);
}

TEST(GroupedBatchMatmulTest, RejectsUnitBatchAndAttentionShapes) {
  // Decode (M == 1) and attention ([1, H, n, D] x [1, H, S, D]^T) do not match.
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{1, 8, 1, 64},
                                      std::vector<int64_t>{8, 64, 128}, false,
                                      false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{1, 1, 8, 1, 64},
                                      std::vector<int64_t>{1, 8, 64, 128},
                                      false, false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{1, 4, 16, 128},
                                      std::vector<int64_t>{1, 4, 512, 128},
                                      false, true)
                   .has_value());
}

TEST(GroupedBatchMatmulTest, RejectsAdjXAndRankTwoRhs) {
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{4, 8, 64, 1},
                                      std::vector<int64_t>{8, 64, 128},
                                      /*adj_x=*/true, false)
                   .has_value());
  // Rank-2 RHS (e.g. vision pooler) and rank-3 LHS do not match.
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{1, 8, 64},
                                      std::vector<int64_t>{64, 128}, false,
                                      false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{4, 8, 1, 64},
                                      std::vector<int64_t>{64, 128}, false,
                                      false)
                   .has_value());
}

TEST(GroupedBatchMatmulTest, RejectsRhsBatchOrMismatchedGroupOrContractedDim) {
  // RHS has its own non-unit batch dimension.
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{4, 8, 1, 64},
                                      std::vector<int64_t>{4, 8, 64, 128},
                                      false, false)
                   .has_value());
  // Mismatched G.
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{4, 8, 1, 64},
                                      std::vector<int64_t>{4, 64, 128}, false,
                                      false)
                   .has_value());
  // Mismatched K (adj_y = false and true).
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{4, 8, 1, 64},
                                      std::vector<int64_t>{8, 32, 128}, false,
                                      false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{4, 8, 1, 64},
                                      std::vector<int64_t>{8, 128, 32}, false,
                                      true)
                   .has_value());
}

TEST(GroupedBatchMatmulTest, RejectsHigherRankRhs) {
  // Broadcast output would have rhs_dims.size() > lhs_dims.size(); keep the
  // standard lowering so leading 1 axes are not dropped.
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{5, 8, 1, 64},
                                      std::vector<int64_t>{1, 1, 8, 64, 128},
                                      false, false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{5, 8, 1, 64},
                                      std::vector<int64_t>{1, 1, 8, 128, 64},
                                      false, true)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{2, 3, 8, 1, 64},
                                      std::vector<int64_t>{1, 1, 1, 8, 64, 128},
                                      false, false)
                   .has_value());
}

TEST(GroupedBatchMatmulTest, RejectsDynamicAndOverflowingDimensions) {
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{-1, 8, 1, 64},
                                      std::vector<int64_t>{8, 64, 128}, false,
                                      false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{4, 8, 1, 64},
                                      std::vector<int64_t>{8, 64, -1}, false,
                                      false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{0, 8, 1, 64},
                                      std::vector<int64_t>{8, 64, 128}, false,
                                      false)
                   .has_value());
  const int64_t big = (std::numeric_limits<int64_t>::max() / 2) + 1;
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{2, big, 8, 1, 64},
                                      std::vector<int64_t>{8, 64, 128}, false,
                                      false)
                   .has_value());
  EXPECT_FALSE(PlanGroupedBatchMatmul(std::vector<int64_t>{2, 8, big, 64},
                                      std::vector<int64_t>{8, 64, 128}, false,
                                      false)
                   .has_value());
}

}  // namespace
}  // namespace litert::nvidia
