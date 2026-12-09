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

#include "litert/vendors/nvidia/compiler/moe_placement.h"

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

TEST(MoePlacementTest, AllFitOnDevice) {
  const MoePlacementBudget budget{
      /*free_bytes=*/16 * kGiB,
      /*total_bytes=*/24 * kGiB,
      /*headroom_bytes=*/512 * kMiB,
      /*need_after_bytes=*/0,
  };
  const std::vector<uint64_t> arenas(4, 256 * kMiB);
  uint64_t free_after = 0;
  const std::vector<uint8_t> plan =
      PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
  EXPECT_EQ(plan, (std::vector<uint8_t>{1, 1, 1, 1}));
  EXPECT_EQ(free_after, 15 * kGiB);
}

TEST(MoePlacementTest, NoneFitOnDevice) {
  const MoePlacementBudget budget{
      /*free_bytes=*/600 * kMiB,
      /*total_bytes=*/16 * kGiB,
      /*headroom_bytes=*/512 * kMiB,
      /*need_after_bytes=*/0,
  };
  const std::vector<uint64_t> arenas(3, 100 * kMiB);
  uint64_t free_after = 0;
  const std::vector<uint8_t> plan =
      PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
  EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0, 0}));
  EXPECT_EQ(free_after, 600 * kMiB);
}

TEST(MoePlacementTest, FirstKOfNEqualArenasAtExactBoundaryAndOneByteLess) {
  constexpr uint64_t kArena = 300 * kMiB;
  constexpr uint64_t kReserve = 512 * kMiB;
  constexpr int kTotalArenas = 6;
  const std::vector<uint64_t> arenas(kTotalArenas, kArena);

  for (int k = 1; k <= kTotalArenas; ++k) {
    // Exact boundary: free == k * A + reserve -> first k on device.
    {
      const MoePlacementBudget budget{
          /*free_bytes=*/static_cast<uint64_t>(k) * kArena + kReserve,
          /*total_bytes=*/16 * kGiB,
          /*headroom_bytes=*/kReserve,
          /*need_after_bytes=*/0,
      };
      uint64_t free_after = 0;
      const std::vector<uint8_t> plan = PlanMoePlacement(
          budget, MoePlacementForce::kNone, arenas, &free_after);
      std::vector<uint8_t> expected(kTotalArenas, 0);
      for (int i = 0; i < k; ++i) expected[i] = 1;
      EXPECT_EQ(plan, expected) << "exact boundary k=" << k;
      EXPECT_EQ(free_after, kReserve) << "exact boundary k=" << k;
    }
    // One byte under: free == k * A + reserve - 1 -> first k - 1 on device.
    {
      const MoePlacementBudget budget{
          /*free_bytes=*/static_cast<uint64_t>(k) * kArena + kReserve - 1,
          /*total_bytes=*/16 * kGiB,
          /*headroom_bytes=*/kReserve,
          /*need_after_bytes=*/0,
      };
      uint64_t free_after = 0;
      const std::vector<uint8_t> plan = PlanMoePlacement(
          budget, MoePlacementForce::kNone, arenas, &free_after);
      std::vector<uint8_t> expected(kTotalArenas, 0);
      for (int i = 0; i < k - 1; ++i) expected[i] = 1;
      EXPECT_EQ(plan, expected) << "one byte under k=" << k;
      EXPECT_EQ(free_after, kArena + kReserve - 1) << "one byte under k=" << k;
    }
  }
}

TEST(MoePlacementTest, UnequalSizesFollowGreedyLoadOrder) {
  // Arena 0 (300 MiB) does not fit (250 < 300 + 100), arena 1 (100 MiB) fits
  // (250 >= 200, leaving 150), arena 2 (200 MiB) does not fit (150 < 300),
  // arena 3 (50 MiB) fits (150 >= 150, leaving 100).
  const MoePlacementBudget budget{
      /*free_bytes=*/250 * kMiB,
      /*total_bytes=*/16 * kGiB,
      /*headroom_bytes=*/100 * kMiB,
      /*need_after_bytes=*/0,
  };
  const std::vector<uint64_t> arenas = {
      300 * kMiB,
      100 * kMiB,
      200 * kMiB,
      50 * kMiB,
  };
  uint64_t free_after = 0;
  const std::vector<uint8_t> plan =
      PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
  EXPECT_EQ(plan, (std::vector<uint8_t>{0, 1, 0, 1}));
  EXPECT_EQ(free_after, 100 * kMiB);
}

TEST(MoePlacementTest, ForcedHostAndForcedDevice) {
  const std::vector<uint64_t> arenas = {256 * kMiB, 256 * kMiB, 256 * kMiB};

  // Forced host puts nothing on device even when everything fits.
  {
    const MoePlacementBudget budget{16 * kGiB, 24 * kGiB, 512 * kMiB, 0};
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kHost, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0, 0}));
    EXPECT_EQ(free_after, 16 * kGiB);
  }

  // Forced device puts everything on device and subtracts normally when free
  // covers the sum.
  {
    const MoePlacementBudget budget{1 * kGiB, 16 * kGiB, 2 * kGiB, 0};
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan = PlanMoePlacement(
        budget, MoePlacementForce::kDevice, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{1, 1, 1}));
    EXPECT_EQ(free_after, 256 * kMiB);
  }

  // Forced device saturates free_after at 0 when arenas exceed free_bytes.
  {
    const MoePlacementBudget budget{500 * kMiB, 16 * kGiB, 512 * kMiB, 0};
    uint64_t free_after = 12345;
    const std::vector<uint8_t> plan = PlanMoePlacement(
        budget, MoePlacementForce::kDevice, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{1, 1, 1}));
    EXPECT_EQ(free_after, 0u);
  }
}

TEST(MoePlacementTest, NeedAfterMovesCeilDeficitLayers) {
  constexpr uint64_t kArena = 200 * kMiB;
  constexpr uint64_t kHeadroom = 512 * kMiB;
  constexpr uint64_t kSpare = 100 * kMiB;
  constexpr int kLayers = 8;
  const std::vector<uint64_t> arenas(kLayers, kArena);
  const uint64_t free_bytes = kLayers * kArena + kHeadroom + kSpare;

  struct Case {
    uint64_t deficit;
    int expected_host;
  };
  const Case cases[] = {
      {0, 0},
      {1, 1},
      {kArena - 1, 1},
      {kArena, 1},
      {kArena + 1, 2},
      {3 * kArena, 3},
      {3 * kArena + 1, 4},
      {kLayers * kArena, kLayers},
      {kLayers * kArena + 10 * kGiB, kLayers},
  };
  for (const Case& c : cases) {
    const MoePlacementBudget budget{
        free_bytes,
        /*total_bytes=*/16 * kGiB,
        kHeadroom,
        /*need_after_bytes=*/kSpare + c.deficit,
    };
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
    const int expected_device = kLayers - c.expected_host;
    std::vector<uint8_t> expected(kLayers, 0);
    for (int i = 0; i < expected_device; ++i) expected[i] = 1;
    EXPECT_EQ(plan, expected) << "deficit=" << c.deficit;
    EXPECT_EQ(free_after,
              free_bytes - static_cast<uint64_t>(expected_device) * kArena)
        << "deficit=" << c.deficit;
  }
}

TEST(MoePlacementTest, SaturationAndOverflowGuards) {
  const std::vector<uint64_t> arenas = {100 * kMiB, 100 * kMiB};

  // Headroom = UINT64_MAX places nothing (no wrap in arena + reserve).
  {
    const MoePlacementBudget budget{16 * kGiB, 24 * kGiB, kMaxU64, 0};
    uint64_t free_after = 0;
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, arenas, &free_after);
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(free_after, 16 * kGiB);
    EXPECT_EQ(MoePlacementReserveBytes(budget), kMaxU64);
  }

  // Headroom + need_after exceeding UINT64_MAX rejects even a 0-byte arena
  // when free_bytes == UINT64_MAX.
  {
    const MoePlacementBudget budget{kMaxU64, kMaxU64, kMaxU64 - 10, 100};
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, {0, 1});
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(MoePlacementReserveBytes(budget), kMaxU64);
  }

  // Exact UINT64_MAX boundary: free == headroom == UINT64_MAX fits 0, not 1.
  {
    const MoePlacementBudget budget{kMaxU64, kMaxU64, kMaxU64, 0};
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, {1, 0});
    EXPECT_EQ(plan, (std::vector<uint8_t>{0, 1}));
  }

  // Huge arena size does not wrap arena + reserve.
  {
    const MoePlacementBudget budget{16 * kGiB, 24 * kGiB, 512 * kMiB, 0};
    const std::vector<uint8_t> plan =
        PlanMoePlacement(budget, MoePlacementForce::kNone, {kMaxU64});
    EXPECT_EQ(plan, (std::vector<uint8_t>{0}));
  }

  // Helpers: saturating add and MiB-to-bytes conversion.
  EXPECT_EQ(MoePlacementSatAdd(10, 20), 30u);
  EXPECT_EQ(MoePlacementSatAdd(kMaxU64 - 5, 5), kMaxU64);
  EXPECT_EQ(MoePlacementSatAdd(kMaxU64 - 5, 6), kMaxU64);

  EXPECT_EQ(MoePlacementMbToBytes(std::numeric_limits<int64_t>::min()), 0u);
  EXPECT_EQ(MoePlacementMbToBytes(-1), 0u);
  EXPECT_EQ(MoePlacementMbToBytes(0), 0u);
  EXPECT_EQ(MoePlacementMbToBytes(512), 512 * kMiB);
  EXPECT_EQ(MoePlacementMbToBytes(1048576), uint64_t{1} << 40);
  constexpr int64_t kMaxExactMb = static_cast<int64_t>(kMaxU64 >> 20);
  EXPECT_EQ(MoePlacementMbToBytes(kMaxExactMb),
            static_cast<uint64_t>(kMaxExactMb) << 20);
  EXPECT_EQ(MoePlacementMbToBytes(kMaxExactMb + 1), kMaxU64);
  EXPECT_EQ(MoePlacementMbToBytes(std::numeric_limits<int64_t>::max()),
            kMaxU64);

  EXPECT_EQ(ParseMoePlacementForce(nullptr), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce(""), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce("auto"), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce("HOST"), MoePlacementForce::kNone);
  EXPECT_EQ(ParseMoePlacementForce("host"), MoePlacementForce::kHost);
  EXPECT_EQ(ParseMoePlacementForce("device"), MoePlacementForce::kDevice);
}

TEST(MoePlacementTest, EmptyArenasAndNullFreeAfter) {
  const MoePlacementBudget budget{8 * kGiB, 16 * kGiB, 512 * kMiB, 0};
  uint64_t free_after = 0;
  EXPECT_TRUE(
      PlanMoePlacement(budget, MoePlacementForce::kNone, {}, &free_after)
          .empty());
  EXPECT_EQ(free_after, 8 * kGiB);

  EXPECT_EQ(PlanMoePlacement(budget, MoePlacementForce::kNone, {kGiB}, nullptr),
            (std::vector<uint8_t>{1}));
  EXPECT_EQ(PlanMoePlacement(budget, MoePlacementForce::kHost, {kGiB}, nullptr),
            (std::vector<uint8_t>{0}));
  EXPECT_EQ(
      PlanMoePlacement(budget, MoePlacementForce::kDevice, {kGiB}, nullptr),
      (std::vector<uint8_t>{1}));
}

}  // namespace
}  // namespace litert::nvidia
