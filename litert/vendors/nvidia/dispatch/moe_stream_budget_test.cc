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

TEST(MoeStreamBudgetTest, FixedBudgetSharesWhenDrafterRegistersBeforeBase) {
  ProcessBudget budget;
  int base_tag = 0;
  int drafter_tag = 0;
  const uint64_t fixed = 16000 * kMiB;
  budget.Update(&base_tag, 48000 * kMiB, 640 * kMiB);
  budget.Update(&drafter_tag, 2000 * kMiB, 128 * kMiB);

  auto base_share = budget.ComputeFixedShare(&base_tag, fixed);
  ASSERT_TRUE(base_share.HasValue()) << base_share.Error().Message();
  EXPECT_EQ(*base_share, 15360 * kMiB);
  // Simulate rounding down to whole slots on base.
  const uint64_t base_actual = 15350 * kMiB;
  budget.MarkAllocated(&base_tag, base_actual);

  auto drafter_share = budget.ComputeFixedShare(&drafter_tag, fixed);
  ASSERT_TRUE(drafter_share.HasValue()) << drafter_share.Error().Message();
  EXPECT_EQ(*drafter_share, fixed - base_actual);
  EXPECT_LE(base_actual + *drafter_share, fixed);

  // Small drafter whose proportional share is below its minimum gets clamped
  // up to its minimum before base allocates.
  ProcessBudget clamped;
  clamped.Update(&base_tag, 48000 * kMiB, 640 * kMiB);
  clamped.Update(&drafter_tag, 50 * kMiB, 128 * kMiB);
  auto clamped_base = clamped.ComputeFixedShare(&base_tag, fixed);
  ASSERT_TRUE(clamped_base.HasValue()) << clamped_base.Error().Message();
  EXPECT_EQ(*clamped_base, fixed - 128 * kMiB);
  clamped.MarkAllocated(&base_tag, *clamped_base);
  auto clamped_drafter = clamped.ComputeFixedShare(&drafter_tag, fixed);
  ASSERT_TRUE(clamped_drafter.HasValue()) << clamped_drafter.Error().Message();
  EXPECT_EQ(*clamped_drafter, 128 * kMiB);
}

TEST(MoeStreamBudgetTest, FixedBudgetHandlesDrafterRegisteredAfterBase) {
  int base_tag = 0;
  int drafter_tag = 0;
  const uint64_t fixed = 16000 * kMiB;

  // Base leaves enough room for the late-arriving drafter.
  {
    ProcessBudget budget;
    budget.Update(&base_tag, 48000 * kMiB, 640 * kMiB);
    auto base_share = budget.ComputeFixedShare(&base_tag, fixed);
    ASSERT_TRUE(base_share.HasValue());
    EXPECT_EQ(*base_share, fixed);
    budget.MarkAllocated(&base_tag, 14000 * kMiB);

    budget.Update(&drafter_tag, 2000 * kMiB, 128 * kMiB);
    auto drafter_share = budget.ComputeFixedShare(&drafter_tag, fixed);
    ASSERT_TRUE(drafter_share.HasValue()) << drafter_share.Error().Message();
    EXPECT_EQ(*drafter_share, 2000 * kMiB);
  }

  // Base takes the entire fixed budget (or leaves less than drafter minimum):
  // late drafter fails with "cannot fit the minimum" instead of doubling.
  {
    ProcessBudget budget;
    budget.Update(&base_tag, 48000 * kMiB, 640 * kMiB);
    budget.MarkAllocated(&base_tag, fixed - 64 * kMiB);

    budget.Update(&drafter_tag, 2000 * kMiB, 128 * kMiB);
    auto drafter_share = budget.ComputeFixedShare(&drafter_tag, fixed);
    ASSERT_FALSE(drafter_share.HasValue());
    EXPECT_EQ(drafter_share.Error().Status(),
              kLiteRtStatusErrorMemoryAllocationFailure);
    EXPECT_NE(std::string(drafter_share.Error().Message())
                  .find("cannot fit the minimum"),
              std::string::npos);

    // Unregistering base reclaims its bytes for the drafter.
    budget.Unregister(&base_tag);
    auto reclaimed = budget.ComputeFixedShare(&drafter_tag, fixed);
    ASSERT_TRUE(reclaimed.HasValue());
    EXPECT_EQ(*reclaimed, fixed);
  }
}

TEST(MoeStreamBudgetTest, FixedBudgetBelowSumOfMinimumsFails) {
  ProcessBudget budget;
  int base_tag = 0;
  int drafter_tag = 0;
  budget.Update(&base_tag, 48000 * kMiB, 640 * kMiB);
  budget.Update(&drafter_tag, 2000 * kMiB, 128 * kMiB);
  auto share = budget.ComputeFixedShare(&base_tag, 767 * kMiB);
  ASSERT_FALSE(share.HasValue());
  EXPECT_EQ(share.Error().Status(), kLiteRtStatusErrorMemoryAllocationFailure);
  EXPECT_NE(
      std::string(share.Error().Message()).find("cannot fit the minimum"),
      std::string::npos);
}

TEST(MoeStreamBudgetTest, AutoBudgetIsUnchangedByAllocatedByteTracking) {
  ProcessBudget budget;
  int base_tag = 0;
  int drafter_tag = 0;
  budget.Update(&base_tag, 3000 * kMiB, 64 * kMiB);
  budget.Update(&drafter_tag, 1000 * kMiB, 64 * kMiB);

  // Before either allocates, auto shares available VRAM proportionally.
  auto base_share = budget.ComputeAutoShare(&base_tag, 4000 * kMiB);
  ASSERT_TRUE(base_share.HasValue());
  EXPECT_EQ(*base_share, 3000 * kMiB);
  budget.MarkAllocated(&base_tag, 3000 * kMiB);

  // After base allocates, cudaMemGetInfo already reflects base's VRAM, so
  // ComputeAutoShare gives the sole remaining owner all of available_bytes
  // without subtracting base's allocated_bytes a second time.
  auto drafter_share = budget.ComputeAutoShare(&drafter_tag, 1000 * kMiB);
  ASSERT_TRUE(drafter_share.HasValue());
  EXPECT_EQ(*drafter_share, 1000 * kMiB);
}

}  // namespace
}  // namespace litert::nvidia::moe_stream_budget
