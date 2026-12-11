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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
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

// Brute-force 2^N reference oracle for PlanMoePlacementV2 (N <= 14 unpinned).
MoePlacementResult BruteForcePlanV2(const MoePlacementBudgetV2& budget,
                                    const std::vector<MoeArenaCost>& arenas) {
  const size_t n = arenas.size();
  const uint64_t reserve =
      std::max(budget.headroom_bytes, budget.post_alloc_bytes);
  std::vector<uint8_t> pinned_only(n, 0);
  std::vector<size_t> unpinned;
  for (size_t i = 0; i < n; ++i) {
    if (arenas[i].pinned_device != 0) {
      pinned_only[i] = 1;
    } else {
      unpinned.push_back(i);
    }
  }

  auto eval = [&](const std::vector<uint8_t>& mask, uint64_t* dev_out,
                  uint64_t* stage_out, uint64_t* cost_out, size_t* hosted_out) {
    uint64_t dev = 0;
    uint64_t stage = 0;
    uint64_t max_pf = 0;
    uint64_t cost = 0;
    size_t hosted = 0;
    for (size_t i = 0; i < n; ++i) {
      if (mask[i] != 0) {
        if (arenas[i].pinned_device == 0) {
          dev +=
              MoePlacementRoundUp(arenas[i].device_bytes, budget.granule_bytes);
        }
      } else {
        ++hosted;
        cost += arenas[i].host_cost;
        stage += MoePlacementRoundUp(arenas[i].host_stage_bytes,
                                     budget.granule_bytes);
        max_pf =
            std::max(max_pf, MoePlacementRoundUp(arenas[i].host_prefetch_bytes,
                                                 budget.granule_bytes));
      }
    }
    *dev_out = dev;
    *stage_out = stage + max_pf;
    *cost_out = cost;
    *hosted_out = hosted;
  };

  auto build = [&](std::vector<uint8_t> mask) {
    MoePlacementResult r;
    size_t hosted = 0;
    eval(mask, &r.device_bytes, &r.stage_bytes, &r.host_cost, &hosted);
    const uint64_t avail = budget.free_bytes + budget.slack_bytes;
    const uint64_t used = r.device_bytes + r.stage_bytes;
    r.free_after = avail >= used ? avail - used : 0;
    r.on_device = std::move(mask);
    r.exact = true;
    return r;
  };

  if (budget.free_bytes + budget.slack_bytes < reserve) {
    return build(pinned_only);
  }
  const uint64_t cap = budget.free_bytes + budget.slack_bytes - reserve;

  bool found = false;
  uint64_t best_cost = kMaxU64;
  size_t best_hosted = n + 1;
  std::vector<uint8_t> best_mask = pinned_only;

  const size_t m = unpinned.size();
  const uint64_t limit = uint64_t{1} << m;
  std::vector<uint8_t> cand(n, 0);
  for (uint64_t bits = 0; bits < limit; ++bits) {
    cand = pinned_only;
    for (size_t j = 0; j < m; ++j) {
      if ((bits & (uint64_t{1} << j)) != 0) {
        cand[unpinned[j]] = 1;
      }
    }
    uint64_t dev = 0, stage = 0, cost = 0;
    size_t hosted = 0;
    eval(cand, &dev, &stage, &cost, &hosted);
    if (dev + stage > cap) continue;
    bool better = false;
    if (!found || cost < best_cost ||
        (cost == best_cost && hosted < best_hosted)) {
      better = true;
    } else if (cost == best_cost && hosted == best_hosted) {
      for (size_t i = 0; i < n; ++i) {
        if (cand[i] != best_mask[i]) {
          better = cand[i] > best_mask[i];
          break;
        }
      }
    }
    if (better) {
      found = true;
      best_cost = cost;
      best_hosted = hosted;
      best_mask = cand;
    }
  }
  return build(best_mask);
}

TEST(MoePlacementTest, V2MatchesBruteForce) {
  std::mt19937 rng(20260410);
  for (int trial = 0; trial < 200; ++trial) {
    const int n = 1 + static_cast<int>(rng() % 14);
    const int num_classes = 1 + static_cast<int>(rng() % 5);  // <= 6 classes
    std::vector<MoeArenaCost> proto(num_classes);
    for (int c = 0; c < num_classes; ++c) {
      const uint64_t dev =
          (10 + (rng() % 60)) * kMiB + (rng() % 3) * 512 * 1024;
      const uint64_t cost = (10 + (rng() % 80)) * kMiB;
      const uint64_t stage = (rng() % 6) * kMiB + (rng() % 2) * 512 * 1024;
      const uint64_t pf = (rng() % 2 == 0) ? dev : (dev / 2);
      proto[c] = MoeArenaCost{dev, cost, stage, pf, /*pinned_device=*/0};
    }

    std::vector<MoeArenaCost> arenas(n);
    uint64_t total_dev = 0;
    for (int i = 0; i < n; ++i) {
      arenas[i] = proto[rng() % num_classes];
      if (trial % 5 == 0 && (rng() % 4 == 0)) {
        arenas[i].pinned_device = 1;
      }
      total_dev += arenas[i].device_bytes;
    }

    const uint64_t granule = (trial % 3 == 0) ? 2 * kMiB : 0;
    const uint64_t headroom = (rng() % 40) * kMiB;
    const uint64_t post_alloc = (rng() % 50) * kMiB;
    const uint64_t slack = (trial % 4 == 0) ? (rng() % 40) * kMiB : 0;
    // Sweep from below-zero capacity through partial fit to full fit.
    const uint64_t free_bytes =
        (trial % 10 == 0)
            ? (rng() % (std::max(headroom, post_alloc) + 1))
            : (rng() %
               (total_dev + std::max(headroom, post_alloc) + 32 * kMiB));

    const MoePlacementBudgetV2 budget{free_bytes, headroom, post_alloc, slack,
                                      granule};
    const MoePlacementResult got =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    const MoePlacementResult ref = BruteForcePlanV2(budget, arenas);

    ASSERT_TRUE(got.exact) << "trial=" << trial;
    EXPECT_EQ(got.on_device, ref.on_device) << "trial=" << trial;
    EXPECT_EQ(got.device_bytes, ref.device_bytes) << "trial=" << trial;
    EXPECT_EQ(got.stage_bytes, ref.stage_bytes) << "trial=" << trial;
    EXPECT_EQ(got.host_cost, ref.host_cost) << "trial=" << trial;
    EXPECT_EQ(got.free_after, ref.free_after) << "trial=" << trial;
  }
}

TEST(MoePlacementTest, V2WorkloadSweep) {
  constexpr uint64_t kGranule = 2 * kMiB;
  constexpr uint64_t kInt4Bytes = 409 * kMiB + 512 * 1024;  // 409.5 MiB
  constexpr uint64_t kInt2Bytes = 217 * kMiB + 512 * 1024;  // 217.5 MiB
  constexpr uint64_t kInt4Stage = 13 * kMiB + 128 * 1024;
  constexpr uint64_t kInt2Stage = 6 * kMiB + 900 * 1024;

  // 23 INT4 + 17 INT2 arenas (interleaved as in a mixed-precision model).
  auto build_workload = [&](bool native_int2_host) {
    std::vector<MoeArenaCost> arenas;
    arenas.reserve(40);
    int int4_left = 23;
    int int2_left = 17;
    while (int4_left > 0 || int2_left > 0) {
      if (int4_left > 0) {
        arenas.push_back(
            MoeArenaCost{kInt4Bytes, kInt4Bytes, kInt4Stage, kInt4Bytes, 0});
        --int4_left;
      }
      if (int2_left > 0) {
        if (native_int2_host) {
          arenas.push_back(
              MoeArenaCost{kInt2Bytes, kInt2Bytes, kInt2Stage, kInt2Bytes, 0});
        } else {
          // Widened INT2 on host doubles bus traffic and prefetch buffer.
          arenas.push_back(
              MoeArenaCost{kInt2Bytes, kInt4Bytes, kInt4Stage, kInt4Bytes, 0});
        }
        --int2_left;
      }
    }
    return arenas;
  };

  // Native INT2 on host: total device bytes (rounded to 2 MiB) =
  // 23 * 410 + 17 * 218 = 9430 + 3706 = 13136 MiB.
  const std::vector<MoeArenaCost> native_arenas = build_workload(true);
  uint64_t prev_cost = kMaxU64;
  for (uint64_t cap_mb = 0; cap_mb <= 14500; cap_mb += 250) {
    const MoePlacementBudgetV2 budget{cap_mb * kMiB, 0, 0, 0, kGranule};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, native_arenas);
    ASSERT_TRUE(res.exact) << "cap_mb=" << cap_mb;
    EXPECT_LE(res.host_cost, prev_cost) << "cap_mb=" << cap_mb;
    prev_cost = res.host_cost;
    if (cap_mb >= 13136) {
      EXPECT_EQ(res.host_cost, 0u) << "cap_mb=" << cap_mb;
      EXPECT_EQ(res.stage_bytes, 0u) << "cap_mb=" << cap_mb;
      EXPECT_EQ(res.device_bytes, 13136 * kMiB) << "cap_mb=" << cap_mb;
    } else if (cap_mb >= 1000) {
      EXPECT_LE(res.device_bytes + res.stage_bytes, cap_mb * kMiB)
          << "cap_mb=" << cap_mb;
    }
  }

  // Small deficit with native INT2 on host: INT2-only host set wins because
  // its shared prefetch buffer is 218 MiB instead of 410 MiB.
  {
    const MoePlacementBudgetV2 budget{12800 * kMiB, 0, 0, 0, kGranule};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, native_arenas);
    ASSERT_TRUE(res.exact);
    EXPECT_LE(res.device_bytes + res.stage_bytes, 12800 * kMiB);
    int hosted_int4 = 0;
    int hosted_int2 = 0;
    for (size_t i = 0; i < native_arenas.size(); ++i) {
      if (res.on_device[i] == 0) {
        if (native_arenas[i].device_bytes == kInt4Bytes) {
          ++hosted_int4;
        } else {
          ++hosted_int2;
        }
      }
    }
    EXPECT_EQ(hosted_int4, 0);
    EXPECT_GE(hosted_int2, 2);
  }

  // Widened INT2 on host: INT4 arenas go to host first (same 409.5 MiB bus
  // cost while freeing 410 MiB vs 218 MiB on device).
  {
    const std::vector<MoeArenaCost> widened_arenas = build_workload(false);
    const MoePlacementBudgetV2 budget{12000 * kMiB, 0, 0, 0, kGranule};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, widened_arenas);
    ASSERT_TRUE(res.exact);
    EXPECT_LE(res.device_bytes + res.stage_bytes, 12000 * kMiB);
    int hosted_int4 = 0;
    int hosted_int2 = 0;
    for (size_t i = 0; i < widened_arenas.size(); ++i) {
      if (res.on_device[i] == 0) {
        if (widened_arenas[i].device_bytes == kInt4Bytes) {
          ++hosted_int4;
        } else {
          ++hosted_int2;
        }
      }
    }
    EXPECT_GT(hosted_int4, 0);
    EXPECT_EQ(hosted_int2, 0);
  }
}

TEST(MoePlacementTest, V2CostAware) {
  // 1. Same device size, different host cost: keeps higher host_cost on device.
  {
    const std::vector<MoeArenaCost> arenas = {
        {200 * kMiB, 100 * kMiB, 0, 0, 0},
        {200 * kMiB, 500 * kMiB, 0, 0, 0},
        {200 * kMiB, 300 * kMiB, 0, 0, 0},
    };
    const MoePlacementBudgetV2 budget{400 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 1, 1}));
    EXPECT_EQ(res.host_cost, 100 * kMiB);
  }

  // 2. Tied host_cost: prefers fewer hosted arenas.
  {
    const std::vector<MoeArenaCost> arenas = {
        {100 * kMiB, 50 * kMiB, 0, 0, 0},
        {100 * kMiB, 50 * kMiB, 0, 0, 0},
        {200 * kMiB, 100 * kMiB, 0, 0, 0},
    };
    // Capacity 200 MiB: hosting {0, 1} costs 100 MiB (2 hosted); hosting {2}
    // costs 100 MiB (1 hosted) -> {0, 1} on device, {2} hosted wins.
    const MoePlacementBudgetV2 budget{200 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0}));
    EXPECT_EQ(res.host_cost, 100 * kMiB);
  }

  // 3. Tied host_cost and hosted_count within a class: earliest stay on device.
  {
    const std::vector<MoeArenaCost> arenas(5,
                                           {100 * kMiB, 100 * kMiB, 0, 0, 0});
    const MoePlacementBudgetV2 budget{300 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 0, 0}));
  }

  // 4. Greedy fallback (> 6 classes): sets exact = false and prioritizes
  // highest host_cost / device_bytes ratio.
  {
    std::vector<MoeArenaCost> arenas;
    for (int i = 0; i < 8; ++i) {
      arenas.push_back(MoeArenaCost{
          100 * kMiB, static_cast<uint64_t>(i + 1) * 50 * kMiB, 0, 0, 0});
    }
    const MoePlacementBudgetV2 budget{300 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_FALSE(res.exact);
    // Top 3 ratios are indices 7, 6, 5.
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 0, 0, 0, 0, 1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 300 * kMiB);
    EXPECT_EQ(res.host_cost, (50 + 100 + 150 + 200 + 250) * kMiB);
  }

  // 5. Greedy fallback (> 2^20 combinations with <= 6 classes): 6 classes of
  // 10 arenas each => 11^6 = 1,771,561 > 2^20.
  {
    std::vector<MoeArenaCost> arenas;
    for (int c = 0; c < 6; ++c) {
      for (int i = 0; i < 10; ++i) {
        arenas.push_back(MoeArenaCost{
            100 * kMiB, static_cast<uint64_t>(c + 1) * 100 * kMiB, 0, 0, 0});
      }
    }
    const MoePlacementBudgetV2 budget{1500 * kMiB, 0, 0, 0, 0};
    const MoePlacementResult res =
        PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
    EXPECT_FALSE(res.exact);
    EXPECT_LE(res.device_bytes + res.stage_bytes, 1500 * kMiB);
    // Class 5 (all 10) and 5 arenas of Class 4 should stay on device.
    int device_count = 0;
    for (uint8_t v : res.on_device) device_count += v;
    EXPECT_EQ(device_count, 15);
  }
}

TEST(MoePlacementTest, V2SharedBuffer) {
  // Four identical 400 MiB arenas with 12 MiB decode stage and 400 MiB shared
  // prefill prefetch buffer.
  // - 0 hosted: 1600 MiB
  // - 1 hosted: 1200 + 12 + 400 = 1612 MiB (worse than 0 hosted!)
  // - 2 hosted: 800 + 24 + 400 = 1224 MiB
  // So 1 hosted arena plus a buffer of its size is never chosen.
  const std::vector<MoeArenaCost> arenas(
      4, {400 * kMiB, 400 * kMiB, 12 * kMiB, 400 * kMiB, 0});

  // Capacity 1600 MiB -> all 4 on device.
  {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{1600 * kMiB, 0, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.stage_bytes, 0u);
  }

  // Capacity 1599 MiB -> 1 hosted (1612 MiB) is infeasible; jumps straight to 2
  // hosted sharing one 400 MiB prefetch buffer (total 1224 MiB).
  {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{1599 * kMiB, 0, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 800 * kMiB);
    EXPECT_EQ(res.stage_bytes, 424 * kMiB);  // 2 * 12 + max(400, 400)
    EXPECT_EQ(res.host_cost, 800 * kMiB);
    EXPECT_EQ(res.free_after, (1599 - 1224) * kMiB);
  }

  // Mixed prefetch sizes: hosting two 200 MiB arenas (shared buffer 200 MiB)
  // beats hosting one 400 MiB arena (buffer 400 MiB, infeasible anyway) or
  // mixing one 400 + one 200 (buffer 400 MiB).
  {
    const std::vector<MoeArenaCost> mixed = {
        {400 * kMiB, 400 * kMiB, 10 * kMiB, 400 * kMiB, 0},
        {400 * kMiB, 400 * kMiB, 10 * kMiB, 400 * kMiB, 0},
        {200 * kMiB, 200 * kMiB, 5 * kMiB, 200 * kMiB, 0},
        {200 * kMiB, 200 * kMiB, 5 * kMiB, 200 * kMiB, 0},
    };
    // All on device = 1200 MiB. With C = 1050 MiB:
    // Hosting {2, 3}: dev=800, stage=10+200=210, total=1010 <= 1050, cost=400.
    // Hosting {0, 2}: dev=600, stage=15+400=415, total=1015 <= 1050, cost=600.
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{1050 * kMiB, 0, 0, 0, 0},
                           MoePlacementForce::kNone, mixed);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 800 * kMiB);
    EXPECT_EQ(res.stage_bytes, 210 * kMiB);
    EXPECT_EQ(res.host_cost, 400 * kMiB);
  }
}

TEST(MoePlacementTest, V2GranuleAndSaturation) {
  // Granule rounding: 0 stays 0; exact multiples unchanged; +1 rounds up.
  EXPECT_EQ(MoePlacementRoundUp(0, 2 * kMiB), 0u);
  EXPECT_EQ(MoePlacementRoundUp(2 * kMiB, 2 * kMiB), 2 * kMiB);
  EXPECT_EQ(MoePlacementRoundUp(2 * kMiB + 1, 2 * kMiB), 4 * kMiB);
  EXPECT_EQ(MoePlacementRoundUp(409 * kMiB + 512 * 1024, 2 * kMiB), 410 * kMiB);
  EXPECT_EQ(MoePlacementRoundUp(12345, 0), 12345u);
  EXPECT_EQ(MoePlacementRoundUp(kMaxU64, 2 * kMiB), kMaxU64);

  // Two 101 MiB arenas: exact fits in 202 MiB; with 2 MiB granule each rounds
  // to 102 MiB (sum 204 MiB), so only 1 fits in 202 MiB.
  {
    const std::vector<MoeArenaCost> arenas(2,
                                           {101 * kMiB, 101 * kMiB, 0, 0, 0});
    const MoePlacementResult exact_res = PlanMoePlacementV2(
        MoePlacementBudgetV2{202 * kMiB, 0, 0, 0, /*granule_bytes=*/0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(exact_res.on_device, (std::vector<uint8_t>{1, 1}));
    EXPECT_EQ(exact_res.device_bytes, 202 * kMiB);

    const MoePlacementResult gran_res = PlanMoePlacementV2(
        MoePlacementBudgetV2{202 * kMiB, 0, 0, 0, /*granule_bytes=*/2 * kMiB},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(gran_res.on_device, (std::vector<uint8_t>{1, 0}));
    EXPECT_EQ(gran_res.device_bytes, 102 * kMiB);
    EXPECT_EQ(gran_res.free_after, 100 * kMiB);
  }

  // Capacity uses max(headroom, post_alloc), not their sum.
  {
    const std::vector<MoeArenaCost> arenas = {
        {200 * kMiB, 200 * kMiB, 0, 0, 0}};
    // free=500, headroom=300, post_alloc=250 => C = 500 - max(300, 250) = 200.
    const MoePlacementResult r1 = PlanMoePlacementV2(
        MoePlacementBudgetV2{500 * kMiB, 300 * kMiB, 250 * kMiB, 0, 0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(r1.on_device, (std::vector<uint8_t>{1}));

    // free=500, headroom=250, post_alloc=301 => C = 500 - 301 = 199 < 200.
    const MoePlacementResult r2 = PlanMoePlacementV2(
        MoePlacementBudgetV2{500 * kMiB, 250 * kMiB, 301 * kMiB, 0, 0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(r2.on_device, (std::vector<uint8_t>{0}));
  }

  // Saturation and overflow guards:
  // 1. free < reserve (below zero) rejects even a 0-byte arena.
  {
    const std::vector<MoeArenaCost> arenas = {{0, 10, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{99, 100, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0}));
  }
  // 2. free == reserve (C == 0) fits a 0-byte arena, not a 1-byte arena.
  {
    const std::vector<MoeArenaCost> arenas = {{1, 10, 0, 0, 0},
                                              {0, 10, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{kMaxU64, kMaxU64, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 1}));
  }
  // 3. Two arenas whose sum overflows uint64_t do not both fit in UINT64_MAX.
  {
    const uint64_t over_half = (kMaxU64 / 2) + 100;
    const std::vector<MoeArenaCost> arenas = {{over_half, 100, 0, 0, 0},
                                              {over_half, 100, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{kMaxU64, 0, 0, 0, 0},
                           MoePlacementForce::kNone, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 0}));
  }
  // 4. Huge free + slack with reserve == UINT64_MAX preserves slack cleanly.
  {
    const std::vector<MoeArenaCost> arenas = {{50, 100, 0, 0, 0}};
    const MoePlacementResult res = PlanMoePlacementV2(
        MoePlacementBudgetV2{kMaxU64, kMaxU64, 0, /*slack_bytes=*/50, 0},
        MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1}));
  }
  // 5. Huge arena near UINT64_MAX with granule rounding does not wrap to 0.
  {
    const std::vector<MoeArenaCost> arenas = {{kMaxU64 - 1, 100, 0, 0, 0}};
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{kMaxU64, 0, 0, 0, 2 * kMiB},
                           MoePlacementForce::kNone, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0}));
  }
}

TEST(MoePlacementTest, V2ForcedAndEmpty) {
  // Empty arenas.
  for (MoePlacementForce force :
       {MoePlacementForce::kNone, MoePlacementForce::kHost,
        MoePlacementForce::kDevice}) {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{8 * kGiB, 512 * kMiB, 1 * kGiB,
                                                64 * kMiB, 2 * kMiB},
                           force, {});
    EXPECT_TRUE(res.on_device.empty());
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 8 * kGiB + 64 * kMiB);
    EXPECT_TRUE(res.exact);
  }

  const std::vector<MoeArenaCost> arenas = {
      {256 * kMiB, 256 * kMiB, 10 * kMiB, 256 * kMiB, 0},
      {256 * kMiB, 256 * kMiB, 10 * kMiB, 256 * kMiB, 0},
      {256 * kMiB, 256 * kMiB, 10 * kMiB, 256 * kMiB, 0},
  };

  // Forced host ignores ample VRAM.
  {
    const MoePlacementResult res =
        PlanMoePlacementV2(MoePlacementBudgetV2{16 * kGiB, 512 * kMiB, 0, 0, 0},
                           MoePlacementForce::kHost, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{0, 0, 0}));
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.stage_bytes, 286 * kMiB);
    EXPECT_EQ(res.host_cost, 768 * kMiB);
    EXPECT_EQ(res.free_after, 16 * kGiB - 286 * kMiB);
  }

  // Forced device ignores insufficient VRAM and saturates free_after at 0.
  {
    const MoePlacementResult res = PlanMoePlacementV2(
        MoePlacementBudgetV2{500 * kMiB, 512 * kMiB, 1 * kGiB, 0, 0},
        MoePlacementForce::kDevice, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 768 * kMiB);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 0u);
  }

  // Pinned arenas stay on device even when capacity is strictly below zero.
  {
    std::vector<MoeArenaCost> with_pin = arenas;
    with_pin[0].pinned_device = 1;
    const MoePlacementResult res = PlanMoePlacementV2(
        MoePlacementBudgetV2{100 * kMiB, 512 * kMiB, 0, 0, 0},
        MoePlacementForce::kNone, with_pin);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.host_cost, 512 * kMiB);
  }
}

TEST(MoePlacementTest, PromotionOnlyMovesHostArenas) {
  constexpr uint64_t kGranule = 2 * kMiB;
  const std::vector<MoeArenaCost> arenas = {
      {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
       409 * kMiB + 512 * 1024, 0},
      {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
       409 * kMiB + 512 * 1024, 0},
      {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
       217 * kMiB + 512 * 1024, 0},
      {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
       217 * kMiB + 512 * 1024, 0},
  };
  // Initially arenas 0 and 2 are on device, arenas 1 and 3 are hosted.
  // Currently allocated for host arenas (rounded to 2 MiB):
  // stage(1)=14 MiB + stage(3)=8 MiB + max(prefetch(1)=410, prefetch(3)=218)
  // = 22 + 410 = 432 MiB.
  const std::vector<uint8_t> initial = {1, 0, 1, 0};

  // 1. Zero free VRAM and huge positive final_free: NEVER demotes 0 or 2.
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/0, /*final_free_bytes=*/static_cast<int64_t>(4 * kGiB),
        kGranule, initial, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, initial);
    EXPECT_EQ(res.device_bytes, 0u);
  }

  // 2. Reclaimed staging + shared prefetch buffer (432 MiB) lets BOTH hosted
  // arenas (410 + 218 = 628 MiB) promote with only 260 MiB free and +64 MiB
  // final_free (260 + 432 - 64 = 628 >= 628)!
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/260 * kMiB,
        /*final_free_bytes=*/static_cast<int64_t>(64 * kMiB), kGranule, initial,
        arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 628 * kMiB);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 64 * kMiB);
  }

  // 3. Partial promotion with 3 hosted arenas (1 INT4 + 2 INT2) + 1 pinned
  // device arena: currently allocated for host = 14 + 8 + 8 + 410 = 440 MiB.
  // Promoting all 3 needs 410 + 218 + 218 = 846 MiB; promoting only the INT4
  // drops the shared prefetch buffer from 410 to 218 MiB (needs 410 + 8 + 8 +
  // 218 = 644 MiB). With F = 270 MiB and +64 MiB final_free, capacity is
  // 270 + 440 - 64 = 646 MiB: only the INT4 promotes while the 2 INT2s stay
  // hosted and the already-on-device arena stays pinned!
  {
    const std::vector<MoeArenaCost> partial_arenas = {
        {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
         409 * kMiB + 512 * 1024, 0},
        {409 * kMiB + 512 * 1024, 409 * kMiB + 512 * 1024, 13 * kMiB,
         409 * kMiB + 512 * 1024, 0},
        {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
         217 * kMiB + 512 * 1024, 0},
        {217 * kMiB + 512 * 1024, 217 * kMiB + 512 * 1024, 7 * kMiB,
         217 * kMiB + 512 * 1024, 0},
    };
    const std::vector<uint8_t> partial_init = {1, 0, 0, 0};
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/270 * kMiB,
        /*final_free_bytes=*/static_cast<int64_t>(64 * kMiB), kGranule,
        partial_init, partial_arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 0, 0}));
    EXPECT_EQ(res.device_bytes, 410 * kMiB);
    EXPECT_EQ(res.stage_bytes, 234 * kMiB);  // 8 + 8 + 218
    EXPECT_EQ(res.host_cost, 2 * (217 * kMiB + 512 * 1024));
    EXPECT_EQ(res.free_after, (270 + 440 - 644) * kMiB);
  }

  // 4. Negative final_free_bytes (-128 MiB, Windows default):
  // F = 100 MiB, released = 432 MiB, final_free = -128 MiB =>
  // capacity = 100 + 432 + 128 = 660 >= 628 -> promotes both 1 and 3!
  // Physical free_after = sat_sub(100 + 432, 628) = 0 (not inflated by 128).
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/100 * kMiB,
        /*final_free_bytes=*/-static_cast<int64_t>(128 * kMiB), kGranule,
        initial, arenas);
    EXPECT_TRUE(res.exact);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.device_bytes, 628 * kMiB);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.free_after, 0u);
  }

  // 5. INT64_MIN final_free_bytes does not trigger signed overflow.
  {
    const MoePlacementResult res = PlanMoePromotion(
        /*free_bytes=*/0, std::numeric_limits<int64_t>::min(), kGranule,
        initial, arenas);
    EXPECT_EQ(res.on_device, (std::vector<uint8_t>{1, 1, 1, 1}));
    EXPECT_EQ(res.free_after, 0u);
  }

  // 6. All already on device and empty arenas are no-ops.
  {
    const std::vector<uint8_t> all_dev(4, 1);
    const MoePlacementResult res = PlanMoePromotion(
        512 * kMiB, static_cast<int64_t>(64 * kMiB), kGranule, all_dev, arenas);
    EXPECT_EQ(res.on_device, all_dev);
    EXPECT_EQ(res.device_bytes, 0u);
    EXPECT_EQ(res.stage_bytes, 0u);
    EXPECT_EQ(res.host_cost, 0u);
    EXPECT_EQ(res.free_after, 512 * kMiB);
  }
  {
    const MoePlacementResult res = PlanMoePromotion(
        512 * kMiB, static_cast<int64_t>(64 * kMiB), kGranule, {}, {});
    EXPECT_TRUE(res.on_device.empty());
    EXPECT_EQ(res.free_after, 512 * kMiB);
  }
}

TEST(MoePlacementTest, PrefillPassTrackerInvariants) {
  // 1. Deterministic two-pass trace: [0(dev), 1(host), 2(dev), 3(host),
  // 4(host)].
  {
    MoePrefillPassTracker tracker;
    EXPECT_FALSE(tracker.HasPending());

    // Pass 1 (learning): no prefetches, hosted arenas copy inline.
    const std::vector<std::pair<int32_t, bool>> pass = {
        {0, false}, {1, true}, {2, false}, {3, true}, {4, true},
    };
    for (const auto& [id, on_host] : pass) {
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
      EXPECT_EQ(s.arena_action, on_host ? MoePrefetchAction::kCopyInline
                                        : MoePrefetchAction::kNone);
      EXPECT_FALSE(s.join_stale);
      EXPECT_EQ(s.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());
    }

    // Pass 2 (learned): prefetches overlap device layers and join at consumers.
    {
      const MoePrefillStep s0 = tracker.OnEnqueue(0, false);
      EXPECT_EQ(s0.arena_action, MoePrefetchAction::kNone);
      EXPECT_FALSE(s0.join_stale);
      EXPECT_EQ(s0.prefetch_next, 1);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s1 = tracker.OnEnqueue(1, true);
      EXPECT_EQ(s1.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_FALSE(s1.join_stale);
      EXPECT_EQ(s1.prefetch_next, 3);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s2 = tracker.OnEnqueue(2, false);
      EXPECT_EQ(s2.arena_action, MoePrefetchAction::kNone);
      EXPECT_FALSE(s2.join_stale);
      EXPECT_EQ(s2.prefetch_next, -1);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s3 = tracker.OnEnqueue(3, true);
      EXPECT_EQ(s3.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_FALSE(s3.join_stale);
      EXPECT_EQ(s3.prefetch_next, 4);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep s4 = tracker.OnEnqueue(4, true);
      EXPECT_EQ(s4.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_FALSE(s4.join_stale);
      EXPECT_EQ(s4.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());
    }

    // Pass 3 interrupted mid-pass: joins stale pending copy and relearns.
    {
      const MoePrefillStep s0 = tracker.OnEnqueue(0, false);
      EXPECT_EQ(s0.prefetch_next, 1);
      EXPECT_TRUE(tracker.HasPending());

      // Unexpected arena 3 (instead of 1): must join stale and copy inline.
      const MoePrefillStep bad = tracker.OnEnqueue(3, true);
      EXPECT_TRUE(bad.join_stale);
      EXPECT_EQ(bad.arena_action, MoePrefetchAction::kCopyInline);
      EXPECT_EQ(bad.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());

      // After a mid-pass deviation, prefetching and learning stay disabled for
      // the rest of the irregular pass until the pass-start anchor (0) arrives
      // again; one complete clean pass [0, 3, 4] then relearns the new order,
      // and the following pass resumes prefetching cleanly.
      const MoePrefillStep tail4 = tracker.OnEnqueue(4, true);
      EXPECT_FALSE(tail4.join_stale);
      EXPECT_EQ(tail4.arena_action, MoePrefetchAction::kCopyInline);
      EXPECT_EQ(tail4.prefetch_next, -1);

      // Clean relearn pass [0, 3, 4]: no prefetches issued yet.
      EXPECT_EQ(tracker.OnEnqueue(0, false).prefetch_next, -1);
      EXPECT_EQ(tracker.OnEnqueue(3, true).arena_action,
                MoePrefetchAction::kCopyInline);
      EXPECT_EQ(tracker.OnEnqueue(4, true).arena_action,
                MoePrefetchAction::kCopyInline);
      EXPECT_FALSE(tracker.HasPending());

      // Next pass [0, 3, 4] closes learning and resumes prefetching cleanly.
      const MoePrefillStep next0 = tracker.OnEnqueue(0, false);
      EXPECT_FALSE(next0.join_stale);
      EXPECT_EQ(next0.arena_action, MoePrefetchAction::kNone);
      EXPECT_EQ(next0.prefetch_next, 3);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep next3 = tracker.OnEnqueue(3, true);
      EXPECT_FALSE(next3.join_stale);
      EXPECT_EQ(next3.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_EQ(next3.prefetch_next, 4);
      EXPECT_TRUE(tracker.HasPending());

      const MoePrefillStep next4 = tracker.OnEnqueue(4, true);
      EXPECT_FALSE(next4.join_stale);
      EXPECT_EQ(next4.arena_action, MoePrefetchAction::kJoinPrefetched);
      EXPECT_EQ(next4.prefetch_next, -1);
      EXPECT_FALSE(tracker.HasPending());
    }

    // Reset clears pending state and learned order.
    EXPECT_EQ(tracker.OnEnqueue(0, false).prefetch_next, 3);
    EXPECT_TRUE(tracker.HasPending());
    tracker.Reset();
    EXPECT_FALSE(tracker.HasPending());
    const MoePrefillStep after_reset = tracker.OnEnqueue(0, false);
    EXPECT_FALSE(after_reset.join_stale);
    EXPECT_EQ(after_reset.arena_action, MoePrefetchAction::kNone);
    EXPECT_EQ(after_reset.prefetch_next, -1);
  }

  // 2. First arena hosted, single arena, all device, placement flip.
  {
    MoePrefillPassTracker tracker;
    // Pass [0(host), 1(dev), 2(host)].
    tracker.OnEnqueue(0, true);
    tracker.OnEnqueue(1, false);
    tracker.OnEnqueue(2, true);

    const MoePrefillStep s0 = tracker.OnEnqueue(0, true);
    EXPECT_EQ(s0.arena_action, MoePrefetchAction::kCopyInline);
    EXPECT_EQ(s0.prefetch_next, 2);
    const MoePrefillStep s1 = tracker.OnEnqueue(1, false);
    EXPECT_EQ(s1.arena_action, MoePrefetchAction::kNone);
    EXPECT_EQ(s1.prefetch_next, -1);
    // Placement flip at arena 2 (promoted to device): must join stale!
    const MoePrefillStep s2_flip = tracker.OnEnqueue(2, false);
    EXPECT_TRUE(s2_flip.join_stale);
    EXPECT_EQ(s2_flip.arena_action, MoePrefetchAction::kNone);
    EXPECT_EQ(s2_flip.prefetch_next, -1);
    EXPECT_FALSE(tracker.HasPending());
  }

  // 3. Randomized sequence fuzzing against all Spec 3.4 invariants:
  //    - no prefetch while one is pending;
  //    - no join of a copy not issued in the current pass;
  //    - nothing pending at the end of any pass following the learned order.
  std::mt19937 rng(987654);
  for (int trial = 0; trial < 200; ++trial) {
    MoePrefillPassTracker tracker;
    const int num_layers = 1 + static_cast<int>(rng() % 12);
    std::vector<std::pair<int32_t, bool>> nominal(num_layers);
    for (int i = 0; i < num_layers; ++i) {
      nominal[i] = {i, (rng() % 2) != 0};
    }

    int32_t shadow_pending = -1;
    int32_t pending_pass_id = -1;
    int32_t current_pass_id = 0;

    auto step_and_check = [&](int32_t id, bool on_host) {
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);

      // Mutually exclusive join modes.
      EXPECT_FALSE(s.join_stale &&
                   s.arena_action == MoePrefetchAction::kJoinPrefetched)
          << "trial=" << trial;

      if (s.join_stale) {
        ASSERT_GE(shadow_pending, 0) << "stale join with nothing pending";
        shadow_pending = -1;
        pending_pass_id = -1;
      }

      if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
        ASSERT_TRUE(on_host);
        ASSERT_EQ(shadow_pending, id) << "joined wrong or unissued arena";
        EXPECT_EQ(pending_pass_id, current_pass_id)
            << "joined copy from a previous pass";
        shadow_pending = -1;
        pending_pass_id = -1;
      } else if (on_host) {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
      } else {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kNone);
      }

      if (s.prefetch_next >= 0) {
        ASSERT_EQ(shadow_pending, -1) << "issued prefetch while one pending";
        shadow_pending = s.prefetch_next;
        pending_pass_id = current_pass_id;
      }

      EXPECT_EQ(tracker.HasPending(), shadow_pending >= 0);
    };

    for (int pass = 0; pass < 10; ++pass) {
      ++current_pass_id;
      const int mode = static_cast<int>(rng() % 10);
      if (mode < 6) {
        // Complete in-order pass.
        for (const auto& [id, on_host] : nominal) {
          step_and_check(id, on_host);
        }
        // Nothing may remain pending after a complete in-order pass.
        EXPECT_FALSE(tracker.HasPending())
            << "trial=" << trial << " pass=" << pass;
        EXPECT_EQ(shadow_pending, -1);
      } else if (mode < 8) {
        // Truncated or mid-pass-deviating pass starting from nominal[0]: any
        // lingering prefetch must be cleared via join_stale on the next
        // mismatched enqueue, never joined via kJoinPrefetched in a later pass.
        const int prefix = 1 + static_cast<int>(rng() % num_layers);
        for (int k = 0; k < prefix; ++k) {
          if (k > 0 && k + 1 == prefix && (rng() % 2 == 0)) {
            const int32_t bad_id =
                static_cast<int32_t>((nominal[k].first + 1) % (num_layers + 1));
            step_and_check(bad_id, (rng() % 2) != 0);
          } else {
            step_and_check(nominal[k].first, nominal[k].second);
          }
        }
      } else {
        // Mutate the nominal pass (placement change) and run two clean passes
        // to confirm clean relearning (anchored to nominal[0]) and empty
        // pending state.
        for (auto& entry : nominal) {
          entry.second = (rng() % 2) != 0;
        }
        for (int repeat = 0; repeat < 2; ++repeat) {
          ++current_pass_id;
          for (const auto& [id, on_host] : nominal) {
            step_and_check(id, on_host);
          }
          EXPECT_FALSE(tracker.HasPending());
          EXPECT_EQ(shadow_pending, -1);
        }
      }
    }
  }

  // 4. Purely arbitrary random enqueue streams (plus occasional Resets):
  //    verify no overlapping prefetches, no unmatched joins, accurate
  //    HasPending(), and clean recovery after Reset on ordered passes.
  for (int trial = 0; trial < 200; ++trial) {
    MoePrefillPassTracker tracker;
    int32_t shadow_pending = -1;
    const int ids = 1 + static_cast<int>(rng() % 8);
    for (int step_idx = 0; step_idx < 80; ++step_idx) {
      if (rng() % 25 == 0) {
        tracker.Reset();
        shadow_pending = -1;
        EXPECT_FALSE(tracker.HasPending());
        continue;
      }
      const int32_t id = static_cast<int32_t>(rng() % ids);
      const bool on_host = (rng() % 2) != 0;
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
      EXPECT_FALSE(s.join_stale &&
                   s.arena_action == MoePrefetchAction::kJoinPrefetched);
      if (s.join_stale) {
        ASSERT_GE(shadow_pending, 0);
        shadow_pending = -1;
      }
      if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
        ASSERT_TRUE(on_host);
        ASSERT_EQ(shadow_pending, id);
        shadow_pending = -1;
      } else if (on_host) {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
      } else {
        EXPECT_EQ(s.arena_action, MoePrefetchAction::kNone);
      }
      if (s.prefetch_next >= 0) {
        ASSERT_EQ(shadow_pending, -1);
        shadow_pending = s.prefetch_next;
      }
      EXPECT_EQ(tracker.HasPending(), shadow_pending >= 0);
    }
    // Reset and run two clean passes to confirm empty pending state.
    tracker.Reset();
    shadow_pending = -1;
    for (int repeat = 0; repeat < 2; ++repeat) {
      for (int id = 0; id < ids; ++id) {
        const bool on_host = (id % 2) == 1;
        const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
        if (s.join_stale ||
            s.arena_action == MoePrefetchAction::kJoinPrefetched) {
          shadow_pending = -1;
        }
        if (s.prefetch_next >= 0) shadow_pending = s.prefetch_next;
      }
      EXPECT_FALSE(tracker.HasPending());
      EXPECT_EQ(shadow_pending, -1);
    }
  }

  // 5. Explicit regression tests for repeats (in pass 1 and after learning),
  //    late starts, skipped first arena, and anchor repeats: must never learn
  //    a rotated cycle or leave a pending prefetch at the end of a regular
  //    pass.
  {
    const std::vector<std::pair<int32_t, bool>> kPass = {
        {0, false}, {1, true}, {2, false}, {3, true}};

    auto check_recovery = [&](const char* label, int warmup_passes,
                              const std::vector<std::pair<int32_t, bool>>& bad,
                              int trailing_passes) {
      SCOPED_TRACE(label);
      MoePrefillPassTracker tracker;
      int32_t shadow_pending = -1;
      int32_t pending_pass = -1;
      int32_t cur_pass = 0;

      auto run_step = [&](int32_t id, bool on_host, MoePrefillStep* out) {
        const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
        EXPECT_FALSE(s.join_stale &&
                     s.arena_action == MoePrefetchAction::kJoinPrefetched);
        if (s.join_stale) {
          ASSERT_GE(shadow_pending, 0);
          shadow_pending = -1;
          pending_pass = -1;
        }
        if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
          ASSERT_TRUE(on_host);
          ASSERT_EQ(shadow_pending, id);
          EXPECT_EQ(pending_pass, cur_pass)
              << "cross-pass join in pass " << cur_pass;
          shadow_pending = -1;
          pending_pass = -1;
        } else if (on_host) {
          EXPECT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
        } else {
          EXPECT_EQ(s.arena_action, MoePrefetchAction::kNone);
        }
        if (s.prefetch_next >= 0) {
          ASSERT_EQ(shadow_pending, -1);
          shadow_pending = s.prefetch_next;
          pending_pass = cur_pass;
        }
        EXPECT_EQ(tracker.HasPending(), shadow_pending >= 0);
        if (out != nullptr) *out = s;
      };

      for (int p = 0; p < warmup_passes; ++p) {
        ++cur_pass;
        for (const auto& [id, h] : kPass) run_step(id, h, nullptr);
        EXPECT_FALSE(tracker.HasPending());
      }
      ++cur_pass;
      for (const auto& [id, h] : bad) run_step(id, h, nullptr);

      int joined_on_last = 0;
      for (int p = 0; p < trailing_passes; ++p) {
        ++cur_pass;
        int joins_in_pass = 0;
        for (const auto& [id, h] : kPass) {
          MoePrefillStep s;
          run_step(id, h, &s);
          if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
            ++joins_in_pass;
          }
        }
        EXPECT_FALSE(tracker.HasPending()) << "pass=" << p;
        EXPECT_EQ(shadow_pending, -1) << "pass=" << p;
        if (p + 1 == trailing_passes) joined_on_last = joins_in_pass;
      }
      // By the final regular pass, prefetching must have recovered cleanly.
      EXPECT_EQ(joined_on_last, 2);
    };

    check_recovery("repeat_after_learning", 2,
                   {{0, false}, {1, true}, {1, true}, {2, false}, {3, true}},
                   6);
    check_recovery("repeat_first_pass", 0,
                   {{0, false}, {1, true}, {1, true}, {2, false}, {3, true}},
                   6);
    check_recovery("late_start_after_learning", 2, {{2, false}, {3, true}}, 6);
    check_recovery("first_skipped_after_learning", 2,
                   {{1, true}, {2, false}, {3, true}}, 6);
    check_recovery("repeat_anchor_mid_pass", 2,
                   {{0, false}, {1, true}, {0, false}, {2, false}, {3, true}},
                   6);
    check_recovery("repeat_anchor_first_pass", 0,
                   {{0, false}, {0, false}, {1, true}, {2, false}, {3, true}},
                   6);
  }

  // 6. 3,000-trial recovery fuzz across all irregularity kinds (repeat, late
  //    start, skipped first arena, swapped neighbors, truncated pass, placement
  //    flip) followed by 7 regular passes: zero rotated cycles, zero cross-pass
  //    joins, nothing pending at the end of any trailing regular pass.
  std::mt19937 recovery_rng(20261210);
  for (int trial = 0; trial < 3000; ++trial) {
    const int n = 3 + static_cast<int>(recovery_rng() % 8);
    std::vector<std::pair<int32_t, bool>> pass(n);
    bool any_host = false;
    for (int i = 0; i < n; ++i) {
      const bool h = (recovery_rng() % 2) != 0;
      pass[i] = {i, h};
      any_host = any_host || h;
    }
    if (!any_host) pass[n - 1].second = true;

    const int kind = trial % 6;
    // Kinds 0 (repeat), 3 (swap), 4 (truncation) can also occur in pass 1;
    // late start (1), first-skipped (2), and placement-flip (5) follow at least
    // one regular pass so the pass-start anchor is established.
    const int warmup = (kind == 1 || kind == 2 || kind == 5)
                           ? (1 + static_cast<int>(recovery_rng() % 2))
                           : static_cast<int>(recovery_rng() % 3);

    std::vector<std::pair<int32_t, bool>> irregular = pass;
    if (kind == 0) {
      // Repeat an arena (index 0..n-1).
      const int pos = static_cast<int>(recovery_rng() % n);
      irregular.insert(irregular.begin() + pos, pass[pos]);
    } else if (kind == 1) {
      // Late start: drop first 1..n-1 entries.
      const int drop = 1 + static_cast<int>(recovery_rng() % (n - 1));
      irregular.assign(pass.begin() + drop, pass.end());
    } else if (kind == 2) {
      // First arena skipped.
      irregular.assign(pass.begin() + 1, pass.end());
    } else if (kind == 3) {
      // Swap two neighbors (preserving index 0 if warmup == 0).
      const int min_pos = warmup == 0 ? 1 : 0;
      const int pos =
          min_pos + static_cast<int>(recovery_rng() % (n - 1 - min_pos));
      std::swap(irregular[pos], irregular[pos + 1]);
    } else if (kind == 4) {
      // Truncated pass (keep prefix 1..n-1).
      const int keep = 1 + static_cast<int>(recovery_rng() % (n - 1));
      irregular.resize(keep);
    } else {
      // Placement flip on one random arena in the pass.
      const int pos = static_cast<int>(recovery_rng() % n);
      irregular[pos].second = !irregular[pos].second;
    }

    MoePrefillPassTracker tracker;
    int32_t shadow_pending = -1;
    int32_t pending_pass = -1;
    int32_t cur_pass = 0;

    auto step_checked = [&](int32_t id, bool on_host) {
      const MoePrefillStep s = tracker.OnEnqueue(id, on_host);
      ASSERT_FALSE(s.join_stale &&
                   s.arena_action == MoePrefetchAction::kJoinPrefetched)
          << "trial=" << trial << " kind=" << kind;
      if (s.join_stale) {
        ASSERT_GE(shadow_pending, 0) << "trial=" << trial << " kind=" << kind;
        shadow_pending = -1;
        pending_pass = -1;
      }
      if (s.arena_action == MoePrefetchAction::kJoinPrefetched) {
        ASSERT_TRUE(on_host);
        ASSERT_EQ(shadow_pending, id) << "trial=" << trial << " kind=" << kind;
        ASSERT_EQ(pending_pass, cur_pass)
            << "cross-pass join trial=" << trial << " kind=" << kind;
        shadow_pending = -1;
        pending_pass = -1;
      } else if (on_host) {
        ASSERT_EQ(s.arena_action, MoePrefetchAction::kCopyInline);
      } else {
        ASSERT_EQ(s.arena_action, MoePrefetchAction::kNone);
      }
      if (s.prefetch_next >= 0) {
        ASSERT_EQ(shadow_pending, -1) << "trial=" << trial << " kind=" << kind;
        shadow_pending = s.prefetch_next;
        pending_pass = cur_pass;
      }
      ASSERT_EQ(tracker.HasPending(), shadow_pending >= 0);
    };

    for (int p = 0; p < warmup; ++p) {
      ++cur_pass;
      for (const auto& [id, h] : pass) {
        ASSERT_NO_FATAL_FAILURE(step_checked(id, h));
      }
      ASSERT_FALSE(tracker.HasPending());
    }
    ++cur_pass;
    for (const auto& [id, h] : irregular) {
      ASSERT_NO_FATAL_FAILURE(step_checked(id, h));
    }
    for (int p = 0; p < 7; ++p) {
      ++cur_pass;
      for (const auto& [id, h] : pass) {
        ASSERT_NO_FATAL_FAILURE(step_checked(id, h));
      }
      ASSERT_FALSE(tracker.HasPending())
          << "trial=" << trial << " kind=" << kind << " pass=" << p;
      ASSERT_EQ(shadow_pending, -1);
    }
  }
}

TEST(MoePlacementTest, V2GreedyFindsFeasiblePlanWhenAllHostedInfeasible) {
  // 10 distinct classes (> 6 -> forces greedy fallback) where all-on-device
  // (180 MiB) and all-hosted (180 MiB) both exceed capacity (140 MiB), but
  // hosting the two large low-stage arenas and keeping the eight small
  // high-stage arenas on device fits exactly (80 + 10 + 50 = 140 MiB).
  const auto mib = [](int64_t mb) { return MoePlacementMbToBytes(mb); };
  std::vector<MoeArenaCost> arenas;
  for (int i = 0; i < 8; ++i) {
    arenas.push_back(MoeArenaCost{mib(10), mib(10 + i), mib(15), mib(10 + i),
                                  /*pinned_device=*/0});
  }
  arenas.push_back(MoeArenaCost{mib(50), mib(50), mib(5), mib(50), 0});
  arenas.push_back(MoeArenaCost{mib(50), mib(51), mib(5), mib(49), 0});

  const MoePlacementBudgetV2 budget = {mib(140), 0, 0, 0, 0};
  const MoePlacementResult res =
      PlanMoePlacementV2(budget, MoePlacementForce::kNone, arenas);
  EXPECT_FALSE(res.exact);
  EXPECT_LE(res.device_bytes + res.stage_bytes, mib(140));
  EXPECT_LT(res.host_cost, mib(160));
}

}  // namespace
}  // namespace litert::nvidia
