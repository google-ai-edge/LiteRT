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

#include "litert/vendors/nvidia/dispatch/moe_stream_budget.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia::moe_stream_budget {
namespace {

constexpr uint64_t kMiB = 1ull << 20;

TEST(MoeStreamBudgetTest, MinimumSlotsIsTwoLaunchesOfEightRows) {
  EXPECT_EQ(MinimumSlots(1), 64);
  EXPECT_EQ(MinimumSlots(4), 64);
  EXPECT_EQ(MinimumSlots(5), 80);
  EXPECT_EQ(MinimumSlots(32), 512);
}

TEST(MoeStreamBudgetTest, AutoBudgetKeepsTheReserve) {
  auto slots = ResolveSlots(4, 3 * kMiB, -1, 1024 * kMiB, 64 * kMiB, kMiB);
  ASSERT_TRUE(slots);
  EXPECT_EQ(*slots, 149);  // (1024 - 512 - 64) / 3, rounded down.
  slots = ResolveSlots(4, 3 * kMiB, -1, 1024 * kMiB, 64 * kMiB, 768 * kMiB);
  ASSERT_TRUE(slots);
  EXPECT_EQ(*slots, 64);
  EXPECT_FALSE(ResolveSlots(4, kMiB, -1, kMiB, UINT64_MAX));
}

TEST(MoeStreamBudgetTest, SessionsShareInProportionToTheirBanks) {
  auto bytes = ShareBytes(400, {{1, 64}, {3, 64}});
  ASSERT_TRUE(bytes);
  EXPECT_EQ(*bytes, (std::vector<uint64_t>{100, 300}));
  // The first needs 64, more than its proportional share. The other two
  // split the remaining 300 in the ratio 1:2, not just the surplus.
  bytes = ShareBytes(364, {{1, 64}, {10, 64}, {20, 64}});
  ASSERT_TRUE(bytes);
  EXPECT_EQ(*bytes, (std::vector<uint64_t>{64, 100, 200}));
  EXPECT_FALSE(ShareBytes(127, {{1, 64}, {2, 64}}));
  bytes = ShareBytes(400, {{UINT64_MAX, 64}, {UINT64_MAX, 64}});
  ASSERT_TRUE(bytes);
  EXPECT_EQ(*bytes, (std::vector<uint64_t>{200, 200}));
}

TEST(MoeStreamBudgetTest, BorrowedSlotsUseThreeQuartersOfTheIdleArena) {
  EXPECT_EQ(BorrowedSlots(1024 * kMiB, 512 * kMiB, 3 * kMiB), 128);
  EXPECT_EQ(BorrowedSlots(1024 * kMiB - 1, 512 * kMiB, 3 * kMiB), 127);
  EXPECT_EQ(BorrowedSlots(3, 4, 1), 0);
  EXPECT_EQ(BorrowedSlots(UINT64_MAX, 0, 1), (3ull << 62) - 1);
}

TEST(MoeStreamBudgetTest, BelowMinimumFailsWithAMessage) {
  auto slots = ResolveSlots(8, kMiB, 128 * kMiB - 1, 4096 * kMiB);
  ASSERT_FALSE(slots);
  EXPECT_NE(std::string(slots.Error().Message()).find("minimum is 128"),
            std::string::npos);
}

TEST(MoeStreamBudgetTest, ZeroMeansTheMinimum) {
  auto slots = ResolveSlots(8, kMiB, 0, 4096 * kMiB);
  ASSERT_TRUE(slots);
  EXPECT_EQ(*slots, 128);
}

}  // namespace
}  // namespace litert::nvidia::moe_stream_budget
