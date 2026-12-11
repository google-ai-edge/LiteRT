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

#include "litert/vendors/nvidia/dispatch/draft_chain.h"

#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(DraftChainTest, ParsesDepthEnvWithClampingAndDefaults) {
  EXPECT_EQ(ParseDraftChainDepth(nullptr), kDraftFeedDepth);
  EXPECT_EQ(ParseDraftChainDepth(""), kDraftFeedDepth);
  EXPECT_EQ(ParseDraftChainDepth("0"), 0);
  EXPECT_EQ(ParseDraftChainDepth("1"), 1);
  EXPECT_EQ(ParseDraftChainDepth("3"), 3);
  EXPECT_EQ(ParseDraftChainDepth("7"), 7);
  EXPECT_EQ(ParseDraftChainDepth("8"), kDraftFeedDepth);
  EXPECT_EQ(ParseDraftChainDepth("999"), kDraftFeedDepth);
  EXPECT_EQ(ParseDraftChainDepth("-1"), 0);
  EXPECT_EQ(ParseDraftChainDepth("abc"), kDraftFeedDepth);
  EXPECT_EQ(ParseDraftChainDepth("2x"), kDraftFeedDepth);
}

TEST(DraftChainTest, LearnsRoundLengthAfterTwoEqualRounds) {
  DraftChainState chain;
  chain.Configure(kDraftFeedDepth);

  // Round 1: 4 steps.
  chain.OnHostStep(/*position_written=*/true);
  EXPECT_EQ(chain.round_steps(), 1u);
  EXPECT_EQ(chain.round_length(), 0u);
  EXPECT_FALSE(chain.CanLaunch());
  for (int step = 2; step <= 4; ++step) {
    chain.OnHostStep(/*position_written=*/false);
    EXPECT_EQ(chain.round_steps(), static_cast<uint32_t>(step));
    EXPECT_EQ(chain.round_length(), 0u);
  }

  // Round 2: 4 steps (records last_round = 4 at start, still unlearned).
  chain.OnHostStep(/*position_written=*/true);
  EXPECT_EQ(chain.last_round(), 4u);
  EXPECT_EQ(chain.round_length(), 0u);
  for (int step = 2; step <= 4; ++step) {
    chain.OnHostStep(/*position_written=*/false);
  }

  // Round 3 start: two consecutive 4-step rounds -> round_length = 4!
  chain.OnHostStep(/*position_written=*/true);
  EXPECT_EQ(chain.round_steps(), 1u);
  EXPECT_EQ(chain.round_length(), 4u);
  EXPECT_TRUE(chain.CanLaunch());
  EXPECT_EQ(chain.StepsToLaunch(), 3);
}

TEST(DraftChainTest, DoesNotLearnSingleStepRounds) {
  DraftChainState chain;
  chain.Configure(kDraftFeedDepth);

  for (int round = 0; round < 4; ++round) {
    chain.OnHostStep(/*position_written=*/true);
    EXPECT_EQ(chain.round_length(), 0u);
    EXPECT_FALSE(chain.CanLaunch());
  }
}

TEST(DraftChainTest, BurstLaunchesFullRoundAndTakesOldestSlotPerStep) {
  DraftChainState chain;
  chain.Configure(kDraftFeedDepth);

  // Teach round_length = 4.
  for (int r = 0; r < 2; ++r) {
    chain.OnHostStep(true);
    chain.OnHostStep(false);
    chain.OnHostStep(false);
    chain.OnHostStep(false);
  }

  // Round 3 step 1.
  chain.OnHostStep(true);
  const int step1_set = chain.AcquireHostHandoff();
  ASSERT_EQ(chain.round_length(), 4u);
  ASSERT_EQ(chain.StepsToLaunch(), 3);

  // First Taken bursts steps 2, 3, 4 back-to-back.
  std::vector<DraftLaunchPlan> plans;
  while (chain.CanLaunch()) {
    DraftLaunchPlan plan = chain.PrepareLaunch();
    chain.CommitLaunch(plan, /*token_enqueued=*/true);
    plans.push_back(plan);
  }
  ASSERT_EQ(plans.size(), 3u);
  EXPECT_EQ(chain.in_flight(), 3);
  EXPECT_EQ(chain.speculated(), 3u);

  // Step 2 feeds from sampler->device_result (-1); steps 3 & 4 chain from the
  // prior step's device token set.
  EXPECT_EQ(plans[0].slot_index, 0);
  EXPECT_EQ(plans[0].source_token_set, -1);
  EXPECT_EQ(plans[1].slot_index, 1);
  EXPECT_EQ(plans[1].source_token_set, plans[0].handoff_set);
  EXPECT_EQ(plans[2].slot_index, 2);
  EXPECT_EQ(plans[2].source_token_set, plans[1].handoff_set);

  // Host set and all in-flight handoff/snapshot sets are pairwise disjoint.
  std::unordered_set<int> sets = {step1_set};
  for (const auto& p : plans) {
    EXPECT_TRUE(sets.insert(p.handoff_set).second);
  }

  // Per-step takes pop oldest slot in FIFO order; no extra steps launch.
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(chain.head(), plans[i].slot_index);
    const int taken = chain.OnTaken();
    EXPECT_EQ(taken, plans[i].handoff_set);
    EXPECT_EQ(chain.host_handoff(), taken);
    EXPECT_TRUE(chain.host_has_device_token());
    EXPECT_EQ(chain.in_flight(), 2 - i);
    EXPECT_FALSE(chain.CanLaunch());
  }
  EXPECT_EQ(chain.hits(), 3u);
  EXPECT_EQ(chain.round_steps(), 4u);
  EXPECT_EQ(chain.tail(), -1);
}

TEST(DraftChainTest, DepthOneMatchesLegacyOneStepAheadBehavior) {
  DraftChainState chain;
  chain.Configure(1);
  EXPECT_EQ(chain.handoff_count(), 3);

  for (int r = 0; r < 2; ++r) {
    chain.OnHostStep(true);
    chain.OnHostStep(false);
    chain.OnHostStep(false);
    chain.OnHostStep(false);
  }

  // Round 3 step 1.
  chain.OnHostStep(true);
  const int step1_set = chain.AcquireHostHandoff();
  EXPECT_EQ(chain.StepsToLaunch(), 1);

  // Step 1 Taken launches only step 2.
  DraftLaunchPlan p2 = chain.PrepareLaunch();
  EXPECT_EQ(p2.slot_index, 0);
  EXPECT_EQ(p2.source_token_set, -1);
  EXPECT_NE(p2.handoff_set, step1_set);
  chain.CommitLaunch(p2, /*token_enqueued=*/true);
  EXPECT_EQ(chain.in_flight(), 1);
  EXPECT_FALSE(chain.CanLaunch());

  // Take step 2, then Taken launches only step 3 reading step 2's device token.
  EXPECT_EQ(chain.OnTaken(), p2.handoff_set);
  EXPECT_EQ(chain.in_flight(), 0);
  EXPECT_EQ(chain.StepsToLaunch(), 1);
  DraftLaunchPlan p3 = chain.PrepareLaunch();
  EXPECT_EQ(p3.slot_index, 0);
  EXPECT_EQ(p3.source_token_set, p2.handoff_set);
  EXPECT_NE(p3.handoff_set, p2.handoff_set);
  chain.CommitLaunch(p3, /*token_enqueued=*/true);
  EXPECT_FALSE(chain.CanLaunch());

  // Take step 3, launch step 4, take step 4 -> round complete.
  EXPECT_EQ(chain.OnTaken(), p3.handoff_set);
  DraftLaunchPlan p4 = chain.PrepareLaunch();
  EXPECT_EQ(p4.source_token_set, p3.handoff_set);
  chain.CommitLaunch(p4, /*token_enqueued=*/true);
  EXPECT_EQ(chain.OnTaken(), p4.handoff_set);
  EXPECT_FALSE(chain.CanLaunch());
  EXPECT_EQ(chain.hits(), 3u);
}

TEST(DraftChainTest, PartialDepthRefillsReadingTailDeviceToken) {
  DraftChainState chain;
  chain.Configure(2);

  // Teach round_length = 5.
  for (int r = 0; r < 2; ++r) {
    chain.OnHostStep(true);
    for (int s = 2; s <= 5; ++s) chain.OnHostStep(false);
  }

  chain.OnHostStep(true);
  chain.AcquireHostHandoff();
  EXPECT_EQ(chain.StepsToLaunch(), 2);

  // Burst steps 2 and 3.
  DraftLaunchPlan p2 = chain.PrepareLaunch();
  chain.CommitLaunch(p2, true);
  DraftLaunchPlan p3 = chain.PrepareLaunch();
  EXPECT_EQ(p3.source_token_set, p2.handoff_set);
  chain.CommitLaunch(p3, true);
  EXPECT_FALSE(chain.CanLaunch());

  // Take step 2 -> step 3 is still in flight; refill launches step 4 reading
  // step 3's device token (NOT step 2's!).
  EXPECT_EQ(chain.OnTaken(), p2.handoff_set);
  EXPECT_EQ(chain.in_flight(), 1);
  EXPECT_EQ(chain.StepsToLaunch(), 1);
  DraftLaunchPlan p4 = chain.PrepareLaunch();
  EXPECT_EQ(p4.source_token_set, p3.handoff_set);
  EXPECT_NE(p4.handoff_set, p2.handoff_set);
  EXPECT_NE(p4.handoff_set, p3.handoff_set);
  chain.CommitLaunch(p4, true);

  // Take step 3 -> refill launches step 5 reading step 4's device token.
  EXPECT_EQ(chain.OnTaken(), p3.handoff_set);
  DraftLaunchPlan p5 = chain.PrepareLaunch();
  EXPECT_EQ(p5.source_token_set, p4.handoff_set);
  chain.CommitLaunch(p5, true);

  // Take steps 4 and 5.
  EXPECT_EQ(chain.OnTaken(), p4.handoff_set);
  EXPECT_EQ(chain.OnTaken(), p5.handoff_set);
  EXPECT_EQ(chain.in_flight(), 0);
  EXPECT_EQ(chain.round_steps(), 5u);
}

TEST(DraftChainTest, MidRoundMissDropsAllInFlightSlotsAndRelearns) {
  DraftChainState chain;
  chain.Configure(kDraftFeedDepth);

  // Teach round_length = 4.
  for (int r = 0; r < 2; ++r) {
    chain.OnHostStep(true);
    for (int s = 2; s <= 4; ++s) chain.OnHostStep(false);
  }

  // Round 3: burst steps 2, 3, 4; take step 2; miss on step 3.
  chain.OnHostStep(true);
  chain.AcquireHostHandoff();
  while (chain.CanLaunch()) {
    chain.CommitLaunch(chain.PrepareLaunch(), true);
  }
  EXPECT_EQ(chain.in_flight(), 3);
  chain.OnTaken();  // step 2 hit
  EXPECT_EQ(chain.in_flight(), 2);

  // Miss at step 3 drops BOTH steps 3 and 4 as one miss and unlearns length.
  EXPECT_FALSE(chain.OnMiss());
  EXPECT_EQ(chain.in_flight(), 0);
  EXPECT_EQ(chain.head(), 0);
  EXPECT_EQ(chain.misses(), 1u);
  EXPECT_EQ(chain.round_length(), 0u);
  EXPECT_FALSE(chain.CanLaunch());

  // Host runs step 3 and step 4 directly (same round, position not written).
  chain.OnHostStep(false);
  chain.OnHostStep(false);
  EXPECT_EQ(chain.round_steps(), 4u);

  // Round 4 starts with position written -> round_length = 4 relearned!
  chain.OnHostStep(true);
  EXPECT_EQ(chain.round_length(), 4u);
  EXPECT_EQ(chain.StepsToLaunch(), 3);
}

TEST(DraftChainTest, EarlyStopDropsRemainingStepsAndRelearnsShorterRound) {
  DraftChainState chain;
  chain.Configure(kDraftFeedDepth);

  // Teach round_length = 4.
  for (int r = 0; r < 2; ++r) {
    chain.OnHostStep(true);
    for (int s = 2; s <= 4; ++s) chain.OnHostStep(false);
  }

  // Round 3 stops early after step 2 (steps 3 & 4 remain in flight).
  chain.OnHostStep(true);
  chain.AcquireHostHandoff();
  while (chain.CanLaunch()) {
    chain.CommitLaunch(chain.PrepareLaunch(), true);
  }
  chain.OnTaken();  // step 2 taken; round_steps = 2, in_flight = 2.

  // Round 4 begins with a position write -> mismatch drops steps 3 & 4, then
  // OnHostStep(true) sees previous round had 2 steps (differs from 4).
  EXPECT_FALSE(chain.OnMiss());
  chain.OnHostStep(true);
  EXPECT_EQ(chain.last_round(), 2u);
  EXPECT_EQ(chain.round_length(), 0u);
  EXPECT_FALSE(chain.CanLaunch());

  // Round 4 finishes after 2 steps.
  chain.OnHostStep(false);
  EXPECT_EQ(chain.round_steps(), 2u);

  // Round 5 begins -> two 2-step rounds in a row -> relearns round_length = 2!
  chain.OnHostStep(true);
  EXPECT_EQ(chain.round_length(), 2u);
  EXPECT_EQ(chain.StepsToLaunch(), 1);
}

TEST(DraftChainTest, MissingArgmaxHaltsBurstLaunch) {
  DraftChainState chain;
  chain.Configure(kDraftFeedDepth);

  for (int r = 0; r < 2; ++r) {
    chain.OnHostStep(true);
    for (int s = 2; s <= 4; ++s) chain.OnHostStep(false);
  }

  chain.OnHostStep(true);
  chain.AcquireHostHandoff();
  ASSERT_EQ(chain.StepsToLaunch(), 3);

  // First drafted step fails to enqueue its fused argmax: burst must stop.
  chain.CommitLaunch(chain.PrepareLaunch(), /*token_enqueued=*/false);
  EXPECT_EQ(chain.in_flight(), 1);
  EXPECT_FALSE(chain.tail_token_enqueued());
  EXPECT_EQ(chain.StepsToLaunch(), 0);
  EXPECT_FALSE(chain.CanLaunch());

  // Once that step is dropped or taken, tail_token_enqueued resets.
  EXPECT_FALSE(chain.OnMiss());
  EXPECT_TRUE(chain.tail_token_enqueued());
}

TEST(DraftChainTest, StopsAfterExcessiveMissesOrLaunchError) {
  // Early stop: 4 misses with fewer hits than misses.
  {
    DraftChainState chain;
    chain.Configure(kDraftFeedDepth);
    for (uint64_t i = 0; i < kDraftFeedMaxMisses - 1; ++i) {
      EXPECT_FALSE(chain.OnMiss());
      EXPECT_FALSE(chain.stopped());
    }
    EXPECT_TRUE(chain.OnMiss());
    EXPECT_TRUE(chain.stopped());
    EXPECT_FALSE(chain.CanLaunch());
  }

  // Steady-state stop: >3% misses once window >= 64.
  {
    DraftChainState chain;
    chain.Configure(kDraftFeedDepth);
    for (int r = 0; r < 2; ++r) {
      chain.OnHostStep(true);
      chain.OnHostStep(false);
    }
    // Accumulate 62 hits.
    for (int i = 0; i < 62; ++i) {
      chain.OnHostStep(true);
      chain.AcquireHostHandoff();
      chain.CommitLaunch(chain.PrepareLaunch(), true);
      chain.OnTaken();
    }
    // 2 misses -> 2/64 = 3.125% -> 2 * 100 = 200 > 64 * 3 = 192 -> stops!
    EXPECT_FALSE(chain.OnMiss());
    EXPECT_TRUE(chain.OnMiss());
    EXPECT_TRUE(chain.stopped());
  }

  // Launch error stops immediately and clears in-flight count.
  {
    DraftChainState chain;
    chain.Configure(kDraftFeedDepth);
    for (int r = 0; r < 2; ++r) {
      chain.OnHostStep(true);
      chain.OnHostStep(false);
      chain.OnHostStep(false);
    }
    chain.OnHostStep(true);
    chain.AcquireHostHandoff();
    chain.CommitLaunch(chain.PrepareLaunch(), true);
    chain.OnLaunchError();
    EXPECT_TRUE(chain.stopped());
    EXPECT_EQ(chain.in_flight(), 0);
    EXPECT_FALSE(chain.CanLaunch());
  }
}

TEST(DraftChainTest, DepthZeroDisablesLaunches) {
  DraftChainState chain;
  chain.Configure(0);
  for (int r = 0; r < 3; ++r) {
    chain.OnHostStep(true);
    chain.OnHostStep(false);
    chain.OnHostStep(false);
  }
  EXPECT_EQ(chain.round_length(), 3u);
  EXPECT_EQ(chain.StepsToLaunch(), 0);
  EXPECT_FALSE(chain.CanLaunch());
}

TEST(DraftChainTest, MaxDepthEightStepRoundNeverCollidesHandoffSets) {
  DraftChainState chain;
  chain.Configure(kDraftFeedDepth);
  EXPECT_EQ(chain.handoff_count(), kDraftHandoffCount);

  // Teach max round_length = 8 (1 host step + 7 chained ahead).
  for (int r = 0; r < 2; ++r) {
    chain.OnHostStep(true);
    for (int s = 2; s <= 8; ++s) chain.OnHostStep(false);
  }

  for (int round = 0; round < 10; ++round) {
    chain.OnHostStep(true);
    const int host_set = chain.AcquireHostHandoff();
    ASSERT_EQ(chain.StepsToLaunch(), 7);
    std::unordered_set<int> live = {host_set};
    while (chain.CanLaunch()) {
      DraftLaunchPlan plan = chain.PrepareLaunch();
      EXPECT_TRUE(live.insert(plan.handoff_set).second)
          << "round=" << round << " collision on set " << plan.handoff_set;
      chain.CommitLaunch(plan, true);
    }
    EXPECT_EQ(chain.in_flight(), 7);
    for (int s = 2; s <= 8; ++s) {
      const int taken = chain.OnTaken();
      EXPECT_NE(taken, -1);
    }
    EXPECT_EQ(chain.in_flight(), 0);
  }
}

}  // namespace
}  // namespace litert::nvidia
