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

#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

using std::chrono::milliseconds;

// Exercises the full protocol sequence on a mailbox of `k` slots.
void RunProtocolSuiteForWindow(uint32_t k) {
  std::vector<int32_t> init(k);
  for (uint32_t i = 0; i < k; ++i) {
    init[i] = static_cast<int32_t>(i * 3 + 1);
  }

  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, k, /*record_stride=*/4096,
                       /*wait_timeout_ticks=*/10, /*stale_poll_limit=*/128,
                       init.data());
  MoeStreamInitShadow(&sh, k, init.data(), /*initial_request_seq=*/0);

  // Posting the same initial ids must neither touch host memory nor ring.
  int changed = 0;
  for (uint32_t i = 0; i < k; ++i) {
    // Sentinel in mailbox to detect unnecessary writes.
    mb.want_id[i] = -777;
    changed |= MoeStreamPostSlot(&mb, &sh, i, init[i]);
    EXPECT_EQ(mb.want_id[i], -777);
  }
  EXPECT_EQ(changed, 0);
  MoeStreamRing(&mb, &sh, changed, /*step=*/1, /*primary=*/1);
  EXPECT_EQ(mb.request_seq, 0u);
  EXPECT_EQ(mb.stat_doorbells, 0u);
  EXPECT_EQ(mb.stat_bypassed, 1u);

  // Repeat post (primary=0) does not count another bypass.
  MoeStreamRing(&mb, &sh, /*changed=*/0, /*step=*/1, /*primary=*/0);
  EXPECT_EQ(mb.stat_bypassed, 1u);

  // Restore mailbox want_ids and change only the last slot.
  for (uint32_t i = 0; i < k; ++i) {
    mb.want_id[i] = init[i];
  }
  const uint32_t target_slot = k - 1;
  const int32_t new_expert = 1000 + static_cast<int32_t>(k);
  // Put sentinels in all unchanged slots.
  for (uint32_t i = 0; i + 1 < k; ++i) {
    mb.want_id[i] = -999;
  }
  changed = 0;
  for (uint32_t i = 0; i < k; ++i) {
    const int32_t id = (i == target_slot) ? new_expert : init[i];
    changed |= MoeStreamPostSlot(&mb, &sh, i, id);
  }
  EXPECT_EQ(changed, 1);
  for (uint32_t i = 0; i + 1 < k; ++i) {
    EXPECT_EQ(mb.want_id[i], -999);
  }
  EXPECT_EQ(mb.want_id[target_slot], new_expert);
  EXPECT_EQ(sh.source[target_slot], -1);

  MoeStreamRing(&mb, &sh, changed, /*step=*/2, /*primary=*/1);
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(sh.request_seq, 1u);
  EXPECT_EQ(mb.device_step, 2u);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(mb.stat_bypassed, 1u);

  // Publish device ring for even slots and host-only for odd slots.
  std::vector<uint32_t> plan(k, kLiteRtNvidiaMoeStreamPlanDeferred);
  std::vector<uint32_t> stalls(k, 0u);
  for (uint32_t i = 0; i < k; ++i) {
    const int32_t id = (i == target_slot) ? new_expert : init[i];
    MoeStreamHostPublishHostSlot(&mb, i, id);
    if ((i & 1u) == 0u) {
      MoeStreamHostPublishDeviceSlot(&mb, i, id);
    }
  }
  for (uint32_t i = 0; i < k; ++i) {
    const int32_t id = (i == target_slot) ? new_expert : init[i];
    plan[i] = MoeStreamAcquire(&mb, &sh, i, id, &stalls[i]);
    EXPECT_EQ(stalls[i], 0u);
    if ((i & 1u) == 0u) {
      EXPECT_EQ(plan[i], kLiteRtNvidiaMoeStreamPlanDevice);
      EXPECT_EQ(sh.source[i], kLiteRtNvidiaMoeStreamPlanDevice);
    } else {
      EXPECT_EQ(plan[i], kLiteRtNvidiaMoeStreamPlanHost);
      EXPECT_EQ(sh.source[i], kLiteRtNvidiaMoeStreamPlanHost);
    }
  }
  MoeStreamCommitShadowed(&mb, &sh, plan.data(), stalls.data(), k);
  EXPECT_EQ(mb.device_status, 0u);
  EXPECT_EQ(mb.stat_stalls, 0u);
  EXPECT_EQ(mb.stat_host_reads, k / 2);

  // Even slots are confirmed on device ring: null mailbox still succeeds.
  for (uint32_t i = 0; i < k; i += 2) {
    const int32_t id = (i == target_slot) ? new_expert : init[i];
    uint32_t ticks = 99u;
    EXPECT_EQ(MoeStreamAcquire(/*mb=*/nullptr, &sh, i, id, &ticks),
              kLiteRtNvidiaMoeStreamPlanDevice);
    EXPECT_EQ(ticks, 0u);
  }

  // Promote odd slots to device ring; next acquire picks up device ring.
  for (uint32_t i = 1; i < k; i += 2) {
    const int32_t id = (i == target_slot) ? new_expert : init[i];
    MoeStreamHostPublishDeviceSlot(&mb, i, id);
    uint32_t ticks = 99u;
    EXPECT_EQ(MoeStreamAcquire(&mb, &sh, i, id, &ticks),
              kLiteRtNvidiaMoeStreamPlanDevice);
    EXPECT_EQ(ticks, 0u);
    EXPECT_EQ(sh.source[i], kLiteRtNvidiaMoeStreamPlanDevice);
  }

  // Invalidate last slot, set host_status, verify failure and sticky latching.
  MoeStreamPostSlot(&mb, &sh, target_slot, new_expert + 1);
  MoeStreamHostSetHostStatus(&mb, kLiteRtNvidiaMoeStreamIoError, target_slot);
  uint32_t fail_ticks = 0u;
  const uint32_t fail_plan =
      MoeStreamAcquire(&mb, &sh, target_slot, new_expert + 1, &fail_ticks);
  EXPECT_EQ(fail_plan, kLiteRtNvidiaMoeStreamPlanErrorBase +
                           kLiteRtNvidiaMoeStreamHostFailed);
  MoeStreamCommitSlotShadowed(&mb, &sh, target_slot, fail_plan, fail_ticks);
  EXPECT_EQ(MoeStreamStatusError(mb.device_status),
            kLiteRtNvidiaMoeStreamHostFailed);
  EXPECT_EQ(MoeStreamStatusSlot(mb.device_status), target_slot);

  // Full-window MoeStreamCommitShadowed cases at size k (incl. k = 256):
  // several failing slots -> lowest slot wins; second commit is sticky;
  // fail-fast acquire on an already-published slot returns the latched error.
  {
    LiteRtNvidiaMoeStreamMailbox mb_c{};
    LiteRtNvidiaMoeStreamShadow sh_c{};
    MoeStreamInitMailbox(&mb_c, k, /*record_stride=*/4096,
                         /*wait_timeout_ticks=*/10, /*stale_poll_limit=*/128,
                         init.data());
    MoeStreamInitShadow(&sh_c, k, init.data(), /*initial_request_seq=*/0);

    std::vector<uint32_t> multi_plan(k, kLiteRtNvidiaMoeStreamPlanDevice);
    std::vector<uint32_t> multi_stalls(k, 0u);
    const uint32_t low_fail_slot = k > 3 ? 3u : 0u;
    const uint32_t mid_fail_slot = k / 2;
    const uint32_t high_fail_slot = k - 1;
    multi_plan[high_fail_slot] =
        kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamHostDead;
    multi_plan[mid_fail_slot] =
        kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamHostFailed;
    multi_plan[low_fail_slot] =
        kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamTimeout;
    if (k > 1) {
      multi_plan[0] = kLiteRtNvidiaMoeStreamPlanHost;
      multi_stalls[0] = 2u;
    }

    MoeStreamCommitShadowed(&mb_c, &sh_c, multi_plan.data(),
                            multi_stalls.data(), k);
    EXPECT_EQ(MoeStreamStatusError(mb_c.device_status),
              kLiteRtNvidiaMoeStreamTimeout);
    EXPECT_EQ(MoeStreamStatusSlot(mb_c.device_status), low_fail_slot);
    if (k > 1) {
      EXPECT_EQ(mb_c.stat_host_reads, 1u);
      EXPECT_EQ(mb_c.stat_stalls, 1u);
      EXPECT_EQ(mb_c.stat_stall_ticks, 2u);
    }

    // Second commit with an even lower slot (slot 0) must NOT overwrite.
    std::vector<uint32_t> second_plan(k, kLiteRtNvidiaMoeStreamPlanDevice);
    second_plan[0] =
        kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamHostDead;
    MoeStreamCommitShadowed(&mb_c, &sh_c, second_plan.data(), nullptr, k);
    EXPECT_EQ(MoeStreamStatusError(mb_c.device_status),
              kLiteRtNvidiaMoeStreamTimeout);
    EXPECT_EQ(MoeStreamStatusSlot(mb_c.device_status), low_fail_slot);

    // Fail-fast acquire on an already-published slot (both host and device).
    MoeStreamHostPublishHostSlot(&mb_c, 0, init[0]);
    MoeStreamHostPublishDeviceSlot(&mb_c, 0, init[0]);
    uint32_t ff_ticks = 99u;
    EXPECT_EQ(MoeStreamAcquire(&mb_c, &sh_c, 0, init[0], &ff_ticks),
              kLiteRtNvidiaMoeStreamPlanErrorBase +
                  kLiteRtNvidiaMoeStreamTimeout);
    EXPECT_EQ(ff_ticks, 0u);
  }

  // Also test HostDead and Timeout on the highest slot (k - 1 = 255).
  LiteRtNvidiaMoeStreamMailbox mb_dead{};
  LiteRtNvidiaMoeStreamShadow sh_dead{};
  MoeStreamInitMailbox(&mb_dead, k, /*record_stride=*/4096,
                       /*wait_timeout_ticks=*/100, /*stale_poll_limit=*/32,
                       init.data());
  MoeStreamInitShadow(&sh_dead, k, init.data(), /*initial_request_seq=*/0);
  EXPECT_EQ(MoeStreamAcquire(&mb_dead, &sh_dead, target_slot, init[target_slot],
                             &fail_ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamHostDead);

  LiteRtNvidiaMoeStreamMailbox mb_to{};
  LiteRtNvidiaMoeStreamShadow sh_to{};
  MoeStreamInitMailbox(&mb_to, k, /*record_stride=*/4096,
                       /*wait_timeout_ticks=*/4, /*stale_poll_limit=*/1u << 29,
                       init.data());
  MoeStreamInitShadow(&sh_to, k, init.data(), /*initial_request_seq=*/0);
  std::atomic<bool> stop_to{false};
  std::thread ticker([&] {
    while (!stop_to.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(milliseconds(1));
      MoeStreamHostIncrementHeartbeat(&mb_to);
    }
  });
  const uint32_t to_res = MoeStreamAcquire(&mb_to, &sh_to, target_slot,
                                           init[target_slot], &fail_ticks);
  stop_to.store(true, std::memory_order_release);
  ticker.join();
  EXPECT_EQ(to_res, kLiteRtNvidiaMoeStreamPlanErrorBase +
                        kLiteRtNvidiaMoeStreamTimeout);
}

TEST(MoeStreamProtocolTest, MailboxIs3264BytesInOnePage) {
  static_assert(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS == 256);
  static_assert(sizeof(LiteRtNvidiaMoeStreamMailbox) == 3264);
  static_assert(sizeof(LiteRtNvidiaMoeStreamMailbox) <= 4096);
  static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, magic) == 0);
  static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, heartbeat) == 64);
  static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, request_seq) == 128);
  static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, want_id) == 192);
  static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, host_id) == 1216);
  static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, device_id) == 2240);
  static_assert(sizeof(LiteRtNvidiaMoeStreamShadow) == 64 + 2 * 256 * 4);

  EXPECT_EQ(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS, 256);
  EXPECT_EQ(sizeof(LiteRtNvidiaMoeStreamMailbox), 3264u);
  EXPECT_LE(sizeof(LiteRtNvidiaMoeStreamMailbox), 4096u);
  EXPECT_EQ(offsetof(LiteRtNvidiaMoeStreamMailbox, magic), 0u);
  EXPECT_EQ(offsetof(LiteRtNvidiaMoeStreamMailbox, heartbeat), 64u);
  EXPECT_EQ(offsetof(LiteRtNvidiaMoeStreamMailbox, request_seq), 128u);
  EXPECT_EQ(offsetof(LiteRtNvidiaMoeStreamMailbox, want_id), 192u);
  EXPECT_EQ(offsetof(LiteRtNvidiaMoeStreamMailbox, host_id), 1216u);
  EXPECT_EQ(offsetof(LiteRtNvidiaMoeStreamMailbox, device_id), 2240u);
}

TEST(MoeStreamProtocolTest, DoorbellRingsOnlyWhenAWantedIdChanges) {
  const int32_t init[4] = {10, 20, 30, 40};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 4, 4096, 100, 1000, init);
  MoeStreamInitShadow(&sh, 4, init, 0);

  // Identical window: no doorbell, primary counts bypass.
  int changed = 0;
  for (uint32_t k = 0; k < 4; ++k) {
    changed |= MoeStreamPostSlot(&mb, &sh, k, init[k]);
  }
  EXPECT_EQ(changed, 0);
  MoeStreamRing(&mb, &sh, changed, /*step=*/1, /*primary=*/1);
  EXPECT_EQ(mb.request_seq, 0u);
  EXPECT_EQ(mb.stat_doorbells, 0u);
  EXPECT_EQ(mb.stat_bypassed, 1u);

  // Change slot 2: doorbell rings once.
  changed = 0;
  changed |= MoeStreamPostSlot(&mb, &sh, 0, 10);
  changed |= MoeStreamPostSlot(&mb, &sh, 1, 20);
  changed |= MoeStreamPostSlot(&mb, &sh, 2, 99);
  changed |= MoeStreamPostSlot(&mb, &sh, 3, 40);
  EXPECT_EQ(changed, 1);
  MoeStreamRing(&mb, &sh, changed, /*step=*/2, /*primary=*/1);
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(sh.request_seq, 1u);
  EXPECT_EQ(mb.device_step, 2u);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(mb.stat_bypassed, 1u);

  // Re-post the updated window: no doorbell, bypass increments.
  changed = 0;
  changed |= MoeStreamPostSlot(&mb, &sh, 0, 10);
  changed |= MoeStreamPostSlot(&mb, &sh, 1, 20);
  changed |= MoeStreamPostSlot(&mb, &sh, 2, 99);
  changed |= MoeStreamPostSlot(&mb, &sh, 3, 40);
  EXPECT_EQ(changed, 0);
  MoeStreamRing(&mb, &sh, changed, /*step=*/3, /*primary=*/1);
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(mb.stat_bypassed, 2u);
}

TEST(MoeStreamProtocolTest, PostWritesOnlyChangedSlotsToHostMemory) {
  const int32_t init[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 8, 4096, 100, 1000, init);
  MoeStreamInitShadow(&sh, 8, init, 0);

  // Overwrite mailbox want_ids with distinct sentinels while leaving shadow
  // intact; only slots whose id differs from shadow may be written to mb.
  for (uint32_t k = 0; k < 8; ++k) {
    mb.want_id[k] = -100 - static_cast<int32_t>(k);
    sh.source[k] = kLiteRtNvidiaMoeStreamPlanDevice;
  }

  EXPECT_EQ(MoeStreamPostSlot(&mb, &sh, 0, 1), 0);
  EXPECT_EQ(MoeStreamPostSlot(&mb, &sh, 3, 42), 1);
  EXPECT_EQ(MoeStreamPostSlot(&mb, &sh, 7, 8), 0);

  EXPECT_EQ(mb.want_id[0], -100);
  EXPECT_EQ(mb.want_id[3], 42);
  EXPECT_EQ(mb.want_id[7], -107);
  EXPECT_EQ(sh.source[0], kLiteRtNvidiaMoeStreamPlanDevice);
  EXPECT_EQ(sh.source[3], -1);
  EXPECT_EQ(sh.source[7], kLiteRtNvidiaMoeStreamPlanDevice);
}

TEST(MoeStreamProtocolTest, RepeatPostDoesNotCountABypass) {
  const int32_t init[4] = {0, 1, 2, 3};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 4, 4096, 100, 1000, init);
  MoeStreamInitShadow(&sh, 4, init, 0);

  // Router changes slot 0 and rings as primary.
  int changed = MoeStreamPostSlot(&mb, &sh, 0, 17);
  EXPECT_EQ(changed, 1);
  MoeStreamRing(&mb, &sh, changed, /*step=*/1, /*primary=*/1);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(mb.stat_bypassed, 0u);

  // Gate repeats the post as non-primary (primary=0): unchanged, must NOT
  // increment stat_bypassed or stat_doorbells.
  changed = 0;
  changed |= MoeStreamPostSlot(&mb, &sh, 0, 17);
  changed |= MoeStreamPostSlot(&mb, &sh, 1, 1);
  changed |= MoeStreamPostSlot(&mb, &sh, 2, 2);
  changed |= MoeStreamPostSlot(&mb, &sh, 3, 3);
  EXPECT_EQ(changed, 0);
  MoeStreamRing(&mb, &sh, changed, /*step=*/1, /*primary=*/0);
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(mb.stat_bypassed, 0u);

  // A genuinely unchanged primary post (re-select) DOES count a bypass.
  MoeStreamRing(&mb, &sh, /*changed=*/0, /*step=*/2, /*primary=*/1);
  EXPECT_EQ(mb.stat_bypassed, 1u);
}

TEST(MoeStreamProtocolTest, AcquirePrefersDeviceThenHost) {
  const int32_t init[4] = {5, 6, 7, 8};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 4, 4096, 100, 1000, init);
  MoeStreamInitShadow(&sh, 4, init, 0);

  // Slot 0 has BOTH host and device ready -> must pick device (0).
  MoeStreamHostPublishHostSlot(&mb, 0, 5);
  MoeStreamHostPublishDeviceSlot(&mb, 0, 5);
  uint32_t ticks = 99u;
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 0, 5, &ticks),
            kLiteRtNvidiaMoeStreamPlanDevice);
  EXPECT_EQ(ticks, 0u);
  EXPECT_EQ(sh.source[0], kLiteRtNvidiaMoeStreamPlanDevice);

  // Slot 1 has ONLY host ready -> picks host (1).
  MoeStreamHostPublishHostSlot(&mb, 1, 6);
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 1, 6, &ticks),
            kLiteRtNvidiaMoeStreamPlanHost);
  EXPECT_EQ(ticks, 0u);
  EXPECT_EQ(sh.source[1], kLiteRtNvidiaMoeStreamPlanHost);

  // Once device catches up on slot 1, next acquire promotes to device (0).
  MoeStreamHostPublishDeviceSlot(&mb, 1, 6);
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 1, 6, &ticks),
            kLiteRtNvidiaMoeStreamPlanDevice);
  EXPECT_EQ(ticks, 0u);
  EXPECT_EQ(sh.source[1], kLiteRtNvidiaMoeStreamPlanDevice);

  // Slot 2 has stale device id (99) and matching host id (7) -> picks host (1).
  MoeStreamHostPublishDeviceSlot(&mb, 2, 99);
  MoeStreamHostPublishHostSlot(&mb, 2, 7);
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 2, 7, &ticks),
            kLiteRtNvidiaMoeStreamPlanHost);
  EXPECT_EQ(ticks, 0u);
}

TEST(MoeStreamProtocolTest, ConfirmedDeviceSlotNeedsNoHostAccess) {
  const int32_t init[4] = {11, 12, 13, 14};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 4, 4096, 100, 1000, init);
  MoeStreamInitShadow(&sh, 4, init, 0);

  MoeStreamHostPublishDeviceSlot(&mb, 2, 13);
  uint32_t ticks = 99u;
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 2, 13, &ticks),
            kLiteRtNvidiaMoeStreamPlanDevice);
  EXPECT_EQ(sh.source[2], kLiteRtNvidiaMoeStreamPlanDevice);

  // Passing a nullptr mailbox proves MoeStreamAcquire does not dereference
  // host memory at all once the shadow confirms device residency.
  ticks = 99u;
  EXPECT_EQ(MoeStreamAcquire(/*mb=*/nullptr, &sh, 2, 13, &ticks),
            kLiteRtNvidiaMoeStreamPlanDevice);
  EXPECT_EQ(ticks, 0u);

  // Changing the wanted id via MoeStreamPostSlot invalidates the shadow source.
  EXPECT_EQ(MoeStreamPostSlot(&mb, &sh, 2, 99), 1);
  EXPECT_EQ(sh.source[2], -1);
  EXPECT_EQ(MoeStreamAcquire(/*mb=*/nullptr, &sh, 2, 99, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);
}

TEST(MoeStreamProtocolTest, AcquireFailsOnHostStatus) {
  const int32_t init[4] = {1, 2, 3, 4};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 4, 4096, 100, 1000000, init);
  MoeStreamInitShadow(&sh, 4, init, 0);

  // Already-set host_status fails immediately on first poll.
  MoeStreamHostSetHostStatus(&mb, kLiteRtNvidiaMoeStreamIoError, /*slot=*/1);
  uint32_t ticks = 0u;
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 1, 2, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamHostFailed);

  // Also test asynchronous host_status arrival while device is waiting.
  LiteRtNvidiaMoeStreamMailbox mb2{};
  LiteRtNvidiaMoeStreamShadow sh2{};
  MoeStreamInitMailbox(&mb2, 4, 4096, 10000, 100000000u, init);
  MoeStreamInitShadow(&sh2, 4, init, 0);

  std::atomic<bool> done{false};
  std::thread host([&] {
    for (int i = 0; i < 5 && !done.load(std::memory_order_acquire); ++i) {
      std::this_thread::sleep_for(milliseconds(1));
      MoeStreamHostIncrementHeartbeat(&mb2);
    }
    MoeStreamHostSetHostStatus(&mb2, kLiteRtNvidiaMoeStreamBadRecord,
                               /*slot=*/3);
  });

  const uint32_t result = MoeStreamAcquire(&mb2, &sh2, 3, 4, &ticks);
  done.store(true, std::memory_order_release);
  host.join();
  EXPECT_EQ(result, kLiteRtNvidiaMoeStreamPlanErrorBase +
                        kLiteRtNvidiaMoeStreamHostFailed);
}

TEST(MoeStreamProtocolTest, AcquireTimesOutAfterTimeoutTicks) {
  const int32_t init[2] = {0, 1};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 2, 4096, /*wait_timeout_ticks=*/5,
                       /*stale_poll_limit=*/1u << 29, init);
  MoeStreamInitShadow(&sh, 2, init, 0);

  std::atomic<bool> stop{false};
  std::thread host([&] {
    while (!stop.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(milliseconds(1));
      MoeStreamHostIncrementHeartbeat(&mb);
    }
  });

  uint32_t ticks = 0u;
  const uint32_t result = MoeStreamAcquire(&mb, &sh, 0, 0, &ticks);
  stop.store(true, std::memory_order_release);
  host.join();

  EXPECT_EQ(result, kLiteRtNvidiaMoeStreamPlanErrorBase +
                        kLiteRtNvidiaMoeStreamTimeout);
  EXPECT_GE(mb.heartbeat, 5u);
}

TEST(MoeStreamProtocolTest, AcquireDetectsStoppedHeartbeat) {
  const int32_t init[2] = {0, 1};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 2, 4096, /*wait_timeout_ticks=*/100,
                       /*stale_poll_limit=*/64, init);
  MoeStreamInitShadow(&sh, 2, init, 0);

  // Nobody advances heartbeat: Acquire must return HostDead promptly.
  uint32_t ticks = 0u;
  const uint32_t result = MoeStreamAcquire(&mb, &sh, 0, 0, &ticks);
  EXPECT_EQ(result, kLiteRtNvidiaMoeStreamPlanErrorBase +
                        kLiteRtNvidiaMoeStreamHostDead);
}

TEST(MoeStreamProtocolTest, FailureIsStickyAndFailsFast) {
  const int32_t init[4] = {0, 1, 2, 3};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 4, 4096, /*wait_timeout_ticks=*/100,
                       /*stale_poll_limit=*/32, init);
  MoeStreamInitShadow(&sh, 4, init, 0);

  // Simulate slots 1 and 3 both failing in one gate launch.
  uint32_t plan[4] = {
      kLiteRtNvidiaMoeStreamPlanDevice,
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamTimeout,
      kLiteRtNvidiaMoeStreamPlanHost,
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamHostDead,
  };
  uint32_t stall_ticks[4] = {0u, 0u, 3u, 0u};
  MoeStreamCommitShadowed(&mb, &sh, plan, stall_ticks, 4);

  // Lowest failing slot (slot 1, Timeout) must be latched.
  EXPECT_EQ(MoeStreamStatusError(mb.device_status),
            kLiteRtNvidiaMoeStreamTimeout);
  EXPECT_EQ(MoeStreamStatusSlot(mb.device_status), 1u);
  EXPECT_EQ(mb.stat_host_reads, 1u);
  EXPECT_EQ(mb.stat_stalls, 1u);
  EXPECT_EQ(mb.stat_stall_ticks, 3u);

  // A subsequent commit with a different error must NOT overwrite device_status.
  uint32_t plan2[4] = {
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamHostDead,
      kLiteRtNvidiaMoeStreamPlanDevice,
      kLiteRtNvidiaMoeStreamPlanDevice,
      kLiteRtNvidiaMoeStreamPlanDevice,
  };
  MoeStreamCommitShadowed(&mb, &sh, plan2, nullptr, 4);
  EXPECT_EQ(MoeStreamStatusError(mb.device_status),
            kLiteRtNvidiaMoeStreamTimeout);
  EXPECT_EQ(MoeStreamStatusSlot(mb.device_status), 1u);

  // Even when a slot IS ready in host_id/device_id, a non-confirmed Acquire
  // fails fast with the sticky error instead of returning ready.
  MoeStreamHostPublishHostSlot(&mb, 0, 0);
  MoeStreamHostPublishDeviceSlot(&mb, 0, 0);
  uint32_t ticks = 0u;
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 0, 0, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamTimeout);
}

TEST(MoeStreamProtocolTest, Window256) {
  RunProtocolSuiteForWindow(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS);
}

TEST(MoeStreamProtocolTest, HeartbeatWraparoundAndConcurrentPublish) {
  const int32_t init[2] = {10, 20};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 2, 4096, /*wait_timeout_ticks=*/4,
                       /*stale_poll_limit=*/1u << 29, init);
  MoeStreamInitShadow(&sh, 2, init, 0);
  mb.heartbeat = 0xFFFFFFFEu;  // Will wrap past 0 in 2 ticks.

  std::atomic<bool> stop{false};
  std::thread host([&] {
    while (!stop.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(milliseconds(1));
      MoeStreamHostIncrementHeartbeat(&mb);
    }
  });
  uint32_t ticks = 0u;
  const uint32_t res = MoeStreamAcquire(&mb, &sh, 0, 10, &ticks);
  stop.store(true, std::memory_order_release);
  host.join();
  EXPECT_EQ(res, kLiteRtNvidiaMoeStreamPlanErrorBase +
                     kLiteRtNvidiaMoeStreamTimeout);

  // Concurrent publish with payload check (verifies acquire/release ordering)
  // synchronized by an explicit handshake rather than a sleep duration.
  LiteRtNvidiaMoeStreamMailbox mb2{};
  LiteRtNvidiaMoeStreamShadow sh2{};
  MoeStreamInitMailbox(&mb2, 2, 4096, /*wait_timeout_ticks=*/1000,
                       /*stale_poll_limit=*/1u << 29, init);
  MoeStreamInitShadow(&sh2, 2, init, 0);
  uint32_t payload = 0u;
  std::atomic<bool> acquirer_ready{false};
  std::atomic<bool> done{false};
  std::thread publisher([&] {
    while (!acquirer_ready.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    MoeStreamHostIncrementHeartbeat(&mb2);
    payload = 0xCAFEBABEu;
    MoeStreamHostPublishHostSlot(&mb2, 1, 20);
    while (!done.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(milliseconds(1));
      MoeStreamHostIncrementHeartbeat(&mb2);
    }
  });
  ticks = 0u;
  acquirer_ready.store(true, std::memory_order_release);
  const uint32_t plan = MoeStreamAcquire(&mb2, &sh2, 1, 20, &ticks);
  done.store(true, std::memory_order_release);
  publisher.join();
  EXPECT_EQ(plan, kLiteRtNvidiaMoeStreamPlanHost);
  EXPECT_EQ(payload, 0xCAFEBABEu);
  EXPECT_LE(ticks, 1000u);
}

TEST(MoeStreamProtocolTest, AcquireOfUnpostedIdIsProtocolError) {
  const int32_t init[4] = {10, 20, 30, 40};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 4, 4096, 100, 1000, init);
  MoeStreamInitShadow(&sh, 4, init, 0);

  // Confirm slot 1 (expert 20) on device ring so the fast path is active.
  MoeStreamHostPublishDeviceSlot(&mb, 1, 20);
  uint32_t ticks = 99u;
  ASSERT_EQ(MoeStreamAcquire(&mb, &sh, 1, 20, &ticks),
            kLiteRtNvidiaMoeStreamPlanDevice);
  ASSERT_EQ(sh.source[1], kLiteRtNvidiaMoeStreamPlanDevice);

  // Acquiring a different expert id (21) on slot 1 without posting it first
  // must fail with Protocol instead of taking the confirmed-device fast path.
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 1, 21, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);
  EXPECT_EQ(MoeStreamAcquire(/*mb=*/nullptr, &sh, 1, 21, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);

  // Even if the mailbox happens to publish expert 99 on an unposted slot,
  // shadow mismatch must still be rejected as a protocol error.
  LiteRtNvidiaMoeStreamShadow unposted{};
  MoeStreamInitShadow(&unposted, 4, /*initial_want_ids=*/nullptr, 0);
  MoeStreamHostPublishHostSlot(&mb, 2, 99);
  MoeStreamHostPublishDeviceSlot(&mb, 2, 99);
  EXPECT_EQ(MoeStreamAcquire(&mb, &unposted, 2, 99, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);

  // Verify 8-bit masking in MoeStreamPlanError (16 + 256 never latches 0).
  EXPECT_EQ(MoeStreamPlanError(kLiteRtNvidiaMoeStreamPlanErrorBase + 256u),
            kLiteRtNvidiaMoeStreamProtocol);
  EXPECT_EQ(MoeStreamPlanError(
                kLiteRtNvidiaMoeStreamPlanErrorBase + 256u +
                kLiteRtNvidiaMoeStreamTimeout),
            kLiteRtNvidiaMoeStreamTimeout);
}

TEST(MoeStreamProtocolTest, WantIsPublishedPerSlot) {
  // Server polls per-slot want_id directly without waiting for request_seq
  // (verifies release/acquire ordering on want_id under TSan).
  constexpr uint32_t kSlots = 8;
  constexpr int32_t kRounds = 256;
  const int32_t init[kSlots] = {0, 1, 2, 3, 4, 5, 6, 7};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, kSlots, 4096, /*wait_timeout_ticks=*/1u << 26,
                       /*stale_poll_limit=*/1u << 29, init);
  MoeStreamInitShadow(&sh, kSlots, init, 0);

  std::vector<uint32_t> host_ring(kSlots, 0u);
  for (uint32_t k = 0; k < kSlots; ++k) {
    host_ring[k] = static_cast<uint32_t>(init[k]) ^ 0xA5A50000u;
    MoeStreamHostPublishHostSlot(&mb, k, init[k]);
  }

  std::atomic<bool> stop{false};
  std::thread server([&] {
    std::vector<int32_t> served(init, init + kSlots);
    while (!stop.load(std::memory_order_acquire)) {
      MoeStreamHostIncrementHeartbeat(&mb);
      bool worked = false;
      for (uint32_t k = 0; k < kSlots; ++k) {
        const int32_t want = MoeStreamHostLoadWantId(&mb, k);
        if (want >= 0 && want != served[k]) {
          MoeStreamHostInvalidateSlot(&mb, k);
          host_ring[k] = static_cast<uint32_t>(want) ^ 0xA5A50000u;
          MoeStreamHostPublishHostSlot(&mb, k, want);
          served[k] = want;
          worked = true;
        }
      }
      if (!worked) std::this_thread::yield();
    }
  });
  struct JoinGuard {
    std::atomic<bool>& stop_flag;
    std::thread& t;
    ~JoinGuard() {
      stop_flag.store(true, std::memory_order_release);
      if (t.joinable()) t.join();
    }
  } guard{stop, server};

  for (int32_t r = 1; r <= kRounds; ++r) {
    const uint32_t slot = static_cast<uint32_t>(r) % kSlots;
    const int32_t expert = r * 16 + static_cast<int32_t>(slot);
    // Read old slot contents BEFORE changing want_id (I4).
    ASSERT_EQ(MoeStreamPostSlot(&mb, &sh, slot, expert), 1);
    MoeStreamRing(&mb, &sh, /*changed=*/1, static_cast<uint32_t>(r),
                  /*primary=*/1);
    uint32_t ticks = 0u;
    const uint32_t plan = MoeStreamAcquire(&mb, &sh, slot, expert, &ticks);
    ASSERT_EQ(plan, kLiteRtNvidiaMoeStreamPlanHost) << "round=" << r;
    EXPECT_EQ(host_ring[slot], static_cast<uint32_t>(expert) ^ 0xA5A50000u);
  }
}

TEST(MoeStreamProtocolTest, AcquireRejectsBadProtocolState) {
  const int32_t init[2] = {0, 1};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, 2, 4096, 10, 100, init);
  MoeStreamInitShadow(&sh, 2, init, 0);

  uint32_t ticks = 0u;
  // Out-of-bounds slot.
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 2, 0, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);
  // Negative expert id.
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 0, -1, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);
  // Bad magic.
  mb.magic = 0x12345678u;
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 0, 0, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);
  mb.magic = LITERT_NVIDIA_MOE_STREAM_MAGIC;
  // Bad layout.
  mb.layout = 99u;
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 0, 0, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamProtocol);
}

TEST(MoeStreamProtocolTest, PoolMailboxRingAckBypassAndFailureBounds) {
  LiteRtNvidiaMoePoolMailbox mb{};
  MoePoolInitMailbox(&mb, /*num_experts=*/16, /*pool_slots=*/4,
                     /*record_stride=*/4096, /*wait_timeout_ticks=*/1000000,
                     /*stale_poll_limit=*/100000000);
  EXPECT_EQ(sizeof(mb), 4288u);

  // Bypass increments stat_bypassed without ringing request_seq.
  MoePoolRecordBypass(&mb);
  EXPECT_EQ(mb.stat_bypassed, 1u);
  EXPECT_EQ(mb.stat_doorbells, 0u);
  EXPECT_EQ(mb.request_seq, 0u);

  // Live host services request_seq -> ack_seq.
  std::atomic<bool> stop{false};
  std::thread server([&] {
    uint32_t seen = 0u;
    while (!stop.load(std::memory_order_acquire)) {
      MoePoolHostIncrementHeartbeat(&mb);
      const uint32_t req = MoePoolHostLoadRequestSeq(&mb);
      if (req != seen) {
        seen = req;
        MoePoolHostStoreAckSeq(&mb, req);
      }
      std::this_thread::yield();
    }
  });
  while (MoeStreamLoadAcquireU32(&mb.heartbeat) == 0u) {
    std::this_thread::yield();
  }

  const int32_t ids[4] = {0, 3, 7, 11};
  EXPECT_EQ(MoePoolRingAndWait(&mb, ids, 4), kLiteRtNvidiaMoeStreamOk);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(mb.count, 4u);

  // Host error fails wait and latches device_status.
  stop.store(true, std::memory_order_release);
  server.join();

  LiteRtNvidiaMoePoolMailbox mb_err{};
  MoePoolInitMailbox(&mb_err, 16, 4, 4096, 5, 100);
  MoePoolHostSetHostStatus(&mb_err, kLiteRtNvidiaMoeStreamIoError, 9);
  EXPECT_EQ(MoePoolRingAndWait(&mb_err, ids, 4),
            kLiteRtNvidiaMoeStreamHostFailed);
  EXPECT_EQ(MoeStreamStatusError(mb_err.device_status),
            kLiteRtNvidiaMoeStreamHostFailed);

  // Stopped heartbeat hits HostDead.
  LiteRtNvidiaMoePoolMailbox mb_dead{};
  MoePoolInitMailbox(&mb_dead, 16, 4, 4096, 100, 10);
  EXPECT_EQ(MoePoolRingAndWait(&mb_dead, ids, 4),
            kLiteRtNvidiaMoeStreamHostDead);
  EXPECT_EQ(MoeStreamStatusError(mb_dead.device_status),
            kLiteRtNvidiaMoeStreamHostDead);
  // Sticky fail-fast: subsequent call returns immediately without ringing.
  const uint32_t bells_before = mb_dead.stat_doorbells;
  EXPECT_EQ(MoePoolRingAndWait(&mb_dead, ids, 4),
            kLiteRtNvidiaMoeStreamHostDead);
  EXPECT_EQ(mb_dead.stat_doorbells, bells_before);

  // Live heartbeat without ack hits watchdog timeout.
  LiteRtNvidiaMoePoolMailbox mb_to{};
  MoePoolInitMailbox(&mb_to, 16, 4, 4096, 4, 100000000);
  std::atomic<bool> stop_hb{false};
  std::thread hb([&] {
    while (!stop_hb.load(std::memory_order_acquire)) {
      MoePoolHostIncrementHeartbeat(&mb_to);
      std::this_thread::yield();
    }
  });
  while (MoeStreamLoadAcquireU32(&mb_to.heartbeat) == 0u) {
    std::this_thread::yield();
  }
  EXPECT_EQ(MoePoolRingAndWait(&mb_to, ids, 4), kLiteRtNvidiaMoeStreamTimeout);
  stop_hb.store(true, std::memory_order_release);
  hb.join();
  EXPECT_EQ(MoeStreamStatusError(mb_to.device_status),
            kLiteRtNvidiaMoeStreamTimeout);
}

// A router whose window is frozen posts the same window at every step (the
// control of LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW): the host never hears of
// it.
TEST(MoeStreamProtocolTest, FrozenWindowNeverRingsTheDoorbell) {
  constexpr uint32_t kWindow = 8;
  constexpr uint32_t kSteps = 100;
  const int32_t ids[kWindow] = {5, 1, 12, 7, 3, 30, 22, 9};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, kWindow, 4096, 100, 1000, ids);
  MoeStreamInitShadow(&sh, kWindow, ids, 0);
  // Marks in the mailbox, to see every write to the host: the device knows
  // what it posted from its shadow.
  for (uint32_t k = 0; k < kWindow; ++k) {
    mb.want_id[k] = -100 - static_cast<int32_t>(k);
  }

  for (uint32_t step = 1; step <= kSteps; ++step) {
    // One row: the router posts the window as the primary poster, and the MoE
    // gate posts it again.
    int changed = 0;
    for (uint32_t k = 0; k < kWindow; ++k) {
      changed |= MoeStreamPostSlot(&mb, &sh, k, ids[k]);
    }
    ASSERT_EQ(changed, 0) << step;
    MoeStreamRing(&mb, &sh, changed, step, /*primary=*/1);
    changed = 0;
    for (uint32_t k = 0; k < kWindow; ++k) {
      changed |= MoeStreamPostSlot(&mb, &sh, k, ids[k]);
    }
    ASSERT_EQ(changed, 0) << step;
    MoeStreamRing(&mb, &sh, changed, step, /*primary=*/0);
  }
  // No doorbell, no request, no write of a wanted id; one bypass per step.
  EXPECT_EQ(mb.request_seq, 0u);
  EXPECT_EQ(sh.request_seq, 0u);
  EXPECT_EQ(mb.stat_doorbells, 0u);
  EXPECT_EQ(mb.stat_bypassed, kSteps);
  EXPECT_EQ(mb.device_step, 0u);
  for (uint32_t k = 0; k < kWindow; ++k) {
    EXPECT_EQ(mb.want_id[k], -100 - static_cast<int32_t>(k)) << k;
    EXPECT_EQ(sh.want_id[k], ids[k]) << k;
  }

  // Several rows in one launch: the gate is the primary poster of each row,
  // and each row is a bypass.
  for (uint32_t row = 0; row < 16; ++row) {
    int changed = 0;
    for (uint32_t k = 0; k < kWindow; ++k) {
      changed |= MoeStreamPostSlot(&mb, &sh, k, ids[k]);
    }
    MoeStreamRing(&mb, &sh, changed, kSteps + row + 1, /*primary=*/1);
  }
  EXPECT_EQ(mb.request_seq, 0u);
  EXPECT_EQ(mb.stat_doorbells, 0u);
  EXPECT_EQ(mb.stat_bypassed, kSteps + 16);

  // A window that moves, as that of a router that is not frozen does, rings.
  int changed = 0;
  for (uint32_t k = 0; k < kWindow; ++k) {
    changed |= MoeStreamPostSlot(&mb, &sh, k, k == 3 ? 41 : ids[k]);
  }
  EXPECT_EQ(changed, 1);
  MoeStreamRing(&mb, &sh, changed, kSteps + 17, /*primary=*/1);
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(mb.stat_bypassed, kSteps + 16);
  EXPECT_EQ(mb.want_id[3], 41);
}

// A doorbell says what it changed: the one slot, or that it was more than
// one. A host that reads the hint of the doorbell it is serving reads one
// wanted id instead of the window.
TEST(MoeStreamProtocolTest, ChangedSlotHintNamesTheOneSlotThatChanged) {
  static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, changed_slot_hint) ==
                    160,
                "the hint is in the device-owned line");
  constexpr uint32_t kWindow = 8;
  const int32_t init[kWindow] = {0, 1, 2, 3, 4, 5, 6, 7};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, kWindow, 4096, 100, 1000, init);
  MoeStreamInitShadow(&sh, kWindow, init, 0);
  // A zeroed hint says nothing, for any request.
  EXPECT_EQ(mb.changed_slot_hint, 0u);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 0u, kWindow), -1);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 1u, kWindow), -1);

  // Posts `ids` as the kernels do: every slot, counting those that changed.
  const auto post = [&](const int32_t* ids, uint32_t step) {
    int changed = 0;
    uint32_t count = 0;
    uint32_t last = 0;
    for (uint32_t k = 0; k < kWindow; ++k) {
      if (MoeStreamPostSlot(&mb, &sh, k, ids[k])) {
        changed = 1;
        ++count;
        last = k;
      }
    }
    MoeStreamRingHinted(&mb, &sh, changed, step, /*primary=*/1,
                        MoeStreamHintCode(count, last));
  };

  // One slot: (seq << 9) | slot + 1.
  int32_t ids[kWindow] = {0, 1, 2, 3, 4, 20, 6, 7};
  post(ids, /*step=*/1);
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(mb.changed_slot_hint, (1u << 9) | 6u);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 1u, kWindow), 5);
  EXPECT_EQ(mb.device_step, 1u);
  // It is the hint of that doorbell and of no other.
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 0u, kWindow), -1);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 2u, kWindow), -1);
  // And names a slot of this window: a window that does not have it reads
  // every slot.
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 1u, 6u), 5);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 1u, 5u), -1);

  // The first slot and the last one.
  ids[0] = 21;
  post(ids, 2);
  EXPECT_EQ(mb.changed_slot_hint, (2u << 9) | 1u);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 2u, kWindow), 0);
  ids[7] = 22;
  post(ids, 3);
  EXPECT_EQ(mb.changed_slot_hint, (3u << 9) | 8u);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 3u, kWindow), 7);

  // Several slots: the hint says many, and names none.
  ids[1] = 23;
  ids[6] = 24;
  post(ids, 4);
  EXPECT_EQ(mb.request_seq, 4u);
  EXPECT_EQ(mb.changed_slot_hint,
            (4u << 9) | LITERT_NVIDIA_MOE_STREAM_HINT_MANY);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 4u, kWindow), -1);

  // Nothing changed: no doorbell, and nothing is written, the hint neither.
  mb.changed_slot_hint = 0xABCDEF01u;
  mb.device_step = 77u;
  post(ids, 5);
  EXPECT_EQ(mb.request_seq, 4u);
  EXPECT_EQ(mb.changed_slot_hint, 0xABCDEF01u);
  EXPECT_EQ(mb.device_step, 77u);
  EXPECT_EQ(mb.stat_bypassed, 1u);

  // A caller that does not say what changed: the hint of its doorbell says
  // nothing.
  ids[2] = 25;
  int changed = 0;
  for (uint32_t k = 0; k < kWindow; ++k) {
    changed |= MoeStreamPostSlot(&mb, &sh, k, ids[k]);
  }
  MoeStreamRing(&mb, &sh, changed, /*step=*/6, /*primary=*/1);
  EXPECT_EQ(mb.request_seq, 5u);
  EXPECT_EQ(mb.changed_slot_hint,
            (5u << 9) | LITERT_NVIDIA_MOE_STREAM_HINT_NONE);
  EXPECT_EQ(MoeStreamHintedSlot(mb.changed_slot_hint, 5u, kWindow), -1);

  // The code of a count and a slot.
  EXPECT_EQ(MoeStreamHintCode(0, 0), LITERT_NVIDIA_MOE_STREAM_HINT_NONE);
  EXPECT_EQ(MoeStreamHintCode(0, 9), LITERT_NVIDIA_MOE_STREAM_HINT_NONE);
  EXPECT_EQ(MoeStreamHintCode(1, 0), 1u);
  EXPECT_EQ(MoeStreamHintCode(1, 255), 256u);
  EXPECT_EQ(MoeStreamHintCode(1, 256), LITERT_NVIDIA_MOE_STREAM_HINT_MANY);
  EXPECT_EQ(MoeStreamHintCode(2, 3), LITERT_NVIDIA_MOE_STREAM_HINT_MANY);
  EXPECT_EQ(MoeStreamHintCode(256, 255), LITERT_NVIDIA_MOE_STREAM_HINT_MANY);
  // Every slot of the largest window has a code of its own, apart from the
  // two that name no slot.
  for (uint32_t k = 0; k < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS; ++k) {
    const uint32_t code = MoeStreamHintCode(1, k);
    ASSERT_NE(code, LITERT_NVIDIA_MOE_STREAM_HINT_NONE);
    ASSERT_NE(code, LITERT_NVIDIA_MOE_STREAM_HINT_MANY);
    ASSERT_EQ(MoeStreamHintedSlot(MoeStreamPackHint(123u, code), 123u,
                                  LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS),
              static_cast<int32_t>(k));
  }
  // The hint carries the low 23 bits of the sequence number: beyond them it
  // still matches its own doorbell, and not the ones next to it.
  for (const uint32_t seq : {0x7FFFFFu, 0x800000u, 0x800001u, 0xFFFFFFFFu}) {
    const uint32_t hint = MoeStreamPackHint(seq, 3u);
    EXPECT_EQ(MoeStreamHintedSlot(hint, seq, kWindow), 2) << seq;
    EXPECT_EQ(MoeStreamHintedSlot(hint, seq + 1u, kWindow), -1) << seq;
    EXPECT_EQ(MoeStreamHintedSlot(hint, seq - 1u, kWindow), -1) << seq;
  }
}

// The device never reads the words of the mailbox that it owns: it keeps
// them in the shadow and writes through. Whatever those words of the mailbox
// hold, what the device writes next is right.
TEST(MoeStreamProtocolTest, DeviceOwnedWordsAreWriteThrough) {
  constexpr uint32_t kWindow = 4;
  constexpr uint32_t kGarbage = 0xDEADBEEFu;
  const int32_t init[kWindow] = {0, 1, 2, 3};
  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  MoeStreamInitMailbox(&mb, kWindow, 4096, /*wait_timeout_ticks=*/100,
                       /*stale_poll_limit=*/64, init);
  MoeStreamInitShadow(&sh, kWindow, init, 0);
  EXPECT_EQ(sh.device_status, 0u);
  // Overwrites every device-owned word of the mailbox but the wanted ids.
  const auto scribble = [&] {
    mb.request_seq = kGarbage;
    mb.device_status = kGarbage;
    mb.device_step = kGarbage;
    mb.stat_doorbells = kGarbage;
    mb.stat_bypassed = kGarbage;
    mb.stat_stalls = kGarbage;
    mb.stat_stall_ticks = kGarbage;
    mb.stat_host_reads = kGarbage;
    mb.changed_slot_hint = kGarbage;
  };

  // Two bypasses, then a doorbell.
  scribble();
  MoeStreamRingHinted(&mb, &sh, /*changed=*/0, /*step=*/1, /*primary=*/1,
                      LITERT_NVIDIA_MOE_STREAM_HINT_NONE);
  EXPECT_EQ(mb.stat_bypassed, 1u);
  EXPECT_EQ(sh.stat_bypassed, 1u);
  scribble();
  MoeStreamRing(&mb, &sh, /*changed=*/0, /*step=*/2, /*primary=*/1);
  EXPECT_EQ(mb.stat_bypassed, 2u);
  // A bypass writes that statistic and nothing else.
  EXPECT_EQ(mb.request_seq, kGarbage);
  EXPECT_EQ(mb.stat_doorbells, kGarbage);
  scribble();
  ASSERT_EQ(MoeStreamPostSlot(&mb, &sh, 1, 9), 1);
  MoeStreamRingHinted(&mb, &sh, /*changed=*/1, /*step=*/3, /*primary=*/1,
                      MoeStreamHintCode(1, 1));
  EXPECT_EQ(mb.request_seq, 1u);
  EXPECT_EQ(sh.request_seq, 1u);
  EXPECT_EQ(mb.device_step, 3u);
  EXPECT_EQ(mb.changed_slot_hint, (1u << 9) | 2u);
  EXPECT_EQ(mb.stat_doorbells, 1u);
  EXPECT_EQ(sh.stat_doorbells, 1u);
  // A doorbell does not write the other statistics.
  EXPECT_EQ(mb.stat_bypassed, kGarbage);

  // The record is published; the acquire does not look at the status word
  // of the mailbox, which holds garbage.
  MoeStreamHostPublishHostSlot(&mb, 1, 9);
  scribble();
  uint32_t ticks = 0u;
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 1, 9, &ticks),
            kLiteRtNvidiaMoeStreamPlanHost);
  EXPECT_EQ(MoeStreamDeviceStatus(&mb, &sh), 0u);

  // A commit of a launch: a host read, and a stall of 3 ticks.
  const uint32_t plan[kWindow] = {
      kLiteRtNvidiaMoeStreamPlanDevice, kLiteRtNvidiaMoeStreamPlanHost,
      kLiteRtNvidiaMoeStreamPlanDevice, kLiteRtNvidiaMoeStreamPlanDeferred};
  const uint32_t stalls[kWindow] = {0u, 3u, 0u, 0u};
  scribble();
  MoeStreamCommitShadowed(&mb, &sh, plan, stalls, kWindow);
  EXPECT_EQ(mb.stat_host_reads, 1u);
  EXPECT_EQ(mb.stat_stalls, 1u);
  EXPECT_EQ(mb.stat_stall_ticks, 3u);
  // No failure: the status is not written.
  EXPECT_EQ(mb.device_status, kGarbage);
  EXPECT_EQ(sh.device_status, 0u);
  // The commit of the arriving slot: another host read, a stall of 2 ticks.
  scribble();
  MoeStreamCommitSlotShadowed(&mb, &sh, 3, kLiteRtNvidiaMoeStreamPlanHost, 2u);
  EXPECT_EQ(mb.stat_host_reads, 2u);
  EXPECT_EQ(mb.stat_stalls, 2u);
  EXPECT_EQ(mb.stat_stall_ticks, 5u);
  EXPECT_EQ(sh.stat_host_reads, 2u);
  EXPECT_EQ(sh.stat_stalls, 2u);
  EXPECT_EQ(sh.stat_stall_ticks, 5u);

  // A failure is latched in both, whatever the mailbox held.
  scribble();
  MoeStreamCommitSlotShadowed(
      &mb, &sh, 2,
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamTimeout, 0u);
  const uint32_t latched =
      MoeStreamPackStatus(kLiteRtNvidiaMoeStreamTimeout, 2u);
  EXPECT_EQ(mb.device_status, latched);
  EXPECT_EQ(sh.device_status, latched);
  EXPECT_EQ(MoeStreamDeviceStatus(&mb, &sh), latched);
  // It is sticky: a later failure does not replace it, and the device keeps
  // failing fast when the word of the mailbox is lost.
  const uint32_t plan2[kWindow] = {
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamHostDead,
      kLiteRtNvidiaMoeStreamPlanDevice, kLiteRtNvidiaMoeStreamPlanDevice,
      kLiteRtNvidiaMoeStreamPlanDevice};
  MoeStreamCommitShadowed(&mb, &sh, plan2, nullptr, kWindow);
  EXPECT_EQ(mb.device_status, latched);
  mb.device_status = 0u;
  EXPECT_EQ(MoeStreamDeviceStatus(&mb, &sh), latched);
  MoeStreamHostPublishDeviceSlot(&mb, 0, 0);
  EXPECT_EQ(MoeStreamAcquire(&mb, &sh, 0, 0, &ticks),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamTimeout);

  // A caller that has no shadow adds to what the mailbox holds, and its
  // status is in the mailbox only.
  LiteRtNvidiaMoeStreamMailbox mb2{};
  MoeStreamInitMailbox(&mb2, kWindow, 4096, 100, 64, init);
  mb2.stat_host_reads = 10u;
  mb2.stat_stalls = 20u;
  mb2.stat_stall_ticks = 30u;
  MoeStreamCommitShadowed(&mb2, /*sh=*/nullptr, plan, stalls, kWindow);
  EXPECT_EQ(mb2.stat_host_reads, 11u);
  EXPECT_EQ(mb2.stat_stalls, 21u);
  EXPECT_EQ(mb2.stat_stall_ticks, 33u);
  MoeStreamCommitSlotShadowed(&mb2, /*sh=*/nullptr, 3,
                              kLiteRtNvidiaMoeStreamPlanHost, 2u);
  EXPECT_EQ(mb2.stat_host_reads, 12u);
  EXPECT_EQ(mb2.stat_stall_ticks, 35u);
  EXPECT_EQ(MoeStreamDeviceStatus(&mb2, nullptr), 0u);
  MoeStreamCommitShadowed(&mb2, /*sh=*/nullptr, plan2, nullptr, kWindow);
  EXPECT_EQ(MoeStreamDeviceStatus(&mb2, nullptr),
            MoeStreamPackStatus(kLiteRtNvidiaMoeStreamHostDead, 0u));
  MoeStreamCommitSlotShadowed(
      &mb2, /*sh=*/nullptr, 2,
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamTimeout, 0u);
  EXPECT_EQ(MoeStreamDeviceStatus(&mb2, nullptr),
            MoeStreamPackStatus(kLiteRtNvidiaMoeStreamHostDead, 0u));
}

// --- Device ready table -----------------------------------------------------

// A mailbox, a shadow and a ready table of a group of `k` slots that is
// attached with the window `init`, as a session makes them.
struct ReadyTableGroup {
  ReadyTableGroup(uint32_t k, const int32_t* init)
      : ready(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS) {
    MoeStreamInitMailbox(&mb, k, /*record_stride=*/4096,
                         /*wait_timeout_ticks=*/10, /*stale_poll_limit=*/64,
                         init);
    MoeStreamInitShadow(&sh, k, init, /*initial_request_seq=*/0);
    for (uint32_t s = 0; s < ready.size(); ++s) {
      ready[s] = MoeStreamReadyPack(0u, s < k ? init[s] : -1, 0u);
    }
  }

  // The device posts `id` for slot `slot` and rings: one doorbell.
  void Post(uint32_t slot, int32_t id, bool with_table = true) {
    const int changed =
        with_table ? MoeStreamPostSlotReady(&mb, &sh, ready.data(), slot, id)
                   : MoeStreamPostSlot(&mb, &sh, slot, id);
    MoeStreamRing(&mb, &sh, changed, /*step=*/sh.request_seq + 1u,
                  /*primary=*/1);
  }

  // The host publishes that the record of request (`epoch`, `id`) is in slot
  // `phys` of the device ring. Returns whether the word took it.
  bool Publish(uint32_t slot, uint32_t epoch, int32_t id, uint32_t phys) {
    return MoeStreamReadyCas(&ready[slot], MoeStreamReadyPack(epoch, id, 0u),
                             MoeStreamReadyPack(epoch, id, phys + 1u)) != 0;
  }

  // What a kernel that has no mailbox gets for `want` in slot `slot`: the
  // device plan if the table has the record, else an error.
  uint32_t AcquireFromTable(uint32_t slot, int32_t want,
                            uint32_t* phys = nullptr) {
    uint32_t ticks = 99u;
    const uint32_t plan = MoeStreamAcquireReady(
        /*mb=*/nullptr, &sh, ready.data(), slot, want, &ticks, phys);
    EXPECT_EQ(ticks, 0u);
    return plan;
  }

  LiteRtNvidiaMoeStreamMailbox mb{};
  LiteRtNvidiaMoeStreamShadow sh{};
  std::vector<uint64_t> ready;
};

constexpr uint32_t kNotInTheTable =
    kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamProtocol;

TEST(MoeStreamProtocolTest, ReadyWordPacksEpochExpertAndSlot) {
  const uint64_t word = MoeStreamReadyPack(0x89abcdefu, 0x1234, 7u);
  EXPECT_EQ(word, 0x89abcdef12340007ull);
  EXPECT_EQ(MoeStreamReadyPhys1(word), 7u);
  EXPECT_TRUE(MoeStreamReadyIsFor(word, 0x1234));
  EXPECT_FALSE(MoeStreamReadyIsFor(word, 0x1235));
  // Nothing is ready in a word whose slot field is 0, whatever it names.
  EXPECT_FALSE(MoeStreamReadyIsFor(MoeStreamReadyPack(5u, 0x1234, 0u), 0x1234));
  // "No expert" is all ones in the 16 bits of the id.
  EXPECT_EQ(MoeStreamReadyPack(0u, -1, 0u), 0x00000000ffff0000ull);
  // The slot field holds every slot of the largest window, plus one.
  EXPECT_EQ(MoeStreamReadyPhys1(MoeStreamReadyPack(
                1u, 2, LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS)),
            uint32_t{LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS});

  // The compare-and-swap of the host replaces exactly the expected word.
  uint64_t cell = MoeStreamReadyPack(3u, 9, 0u);
  EXPECT_EQ(MoeStreamReadyCas(&cell, MoeStreamReadyPack(2u, 9, 0u),
                              MoeStreamReadyPack(2u, 9, 1u)),
            0);
  EXPECT_EQ(cell, MoeStreamReadyPack(3u, 9, 0u));
  EXPECT_EQ(MoeStreamReadyCas(&cell, MoeStreamReadyPack(3u, 9, 0u),
                              MoeStreamReadyPack(3u, 9, 1u)),
            1);
  EXPECT_EQ(cell, MoeStreamReadyPack(3u, 9, 1u));
  EXPECT_EQ(MoeStreamReadyLoad(&cell), cell);
  MoeStreamReadyExchange(&cell, 42u);
  EXPECT_EQ(cell, 42u);
}

TEST(MoeStreamProtocolTest, ReadyTableFastPathNeedsNoMailbox) {
  const int32_t init[4] = {10, 11, 12, 13};
  ReadyTableGroup g(4, init);

  // Nothing is on the device yet: without a mailbox there is nothing to
  // wait on.
  uint32_t phys = 99u;
  EXPECT_EQ(g.AcquireFromTable(1, 11, &phys), kNotInTheTable);
  EXPECT_EQ(g.sh.source[1], -1);

  // The host publishes the copy of slot 1. A kernel finds the record with
  // no mailbox at all.
  ASSERT_TRUE(g.Publish(1, /*epoch=*/0, 11, /*phys=*/1));
  EXPECT_EQ(g.AcquireFromTable(1, 11, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 1u);
  EXPECT_EQ(g.sh.source[1], kLiteRtNvidiaMoeStreamPlanDevice);
  // The others are still not there.
  EXPECT_EQ(g.AcquireFromTable(0, 10), kNotInTheTable);
  EXPECT_EQ(g.AcquireFromTable(2, 12), kNotInTheTable);

  // With a mailbox it is not read either: one that would fail every acquire
  // that looked at it changes nothing.
  ASSERT_TRUE(g.Publish(2, /*epoch=*/0, 12, /*phys=*/2));
  g.mb.magic = 0u;
  g.mb.host_status = MoeStreamPackStatus(kLiteRtNvidiaMoeStreamIoError, 2u);
  uint32_t ticks = 99u;
  phys = 99u;
  EXPECT_EQ(MoeStreamAcquireReady(&g.mb, &g.sh, g.ready.data(), 2, 12, &ticks,
                                  &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(ticks, 0u);
  EXPECT_EQ(phys, 2u);
  // A slot that the table does not have does look at it.
  EXPECT_EQ(MoeStreamAcquireReady(&g.mb, &g.sh, g.ready.data(), 0, 10, &ticks,
                                  &phys),
            kNotInTheTable);

  // The word says where the record is: here in slot 0 of the ring, for
  // slot 3 of the window. A later acquire of the confirmed slot says so too.
  ASSERT_TRUE(g.Publish(3, /*epoch=*/0, 13, /*phys=*/0));
  phys = 99u;
  EXPECT_EQ(g.AcquireFromTable(3, 13, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 0u);
  phys = 99u;
  EXPECT_EQ(g.AcquireFromTable(3, 13, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 0u);
  // A caller that takes the record from the slot of its index asks for no
  // place.
  EXPECT_EQ(g.AcquireFromTable(1, 11, /*phys=*/nullptr),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});

  // An id that the slot was not posted with is refused before the table is
  // looked at.
  EXPECT_EQ(g.AcquireFromTable(1, 12), kNotInTheTable);
}

TEST(MoeStreamProtocolTest, ReadyTableReportsTheSlotOfARecordFromTheMailbox) {
  // A record that the mailbox says is on the device ring, and of which the
  // table says nothing, is in the slot of its index.
  const int32_t init[2] = {5, 6};
  ReadyTableGroup g(2, init);
  MoeStreamHostPublishHostSlot(&g.mb, 1, 6);
  MoeStreamHostPublishDeviceSlot(&g.mb, 1, 6);
  uint32_t ticks = 99u;
  uint32_t phys = 99u;
  EXPECT_EQ(MoeStreamAcquireReady(&g.mb, &g.sh, g.ready.data(), 1, 6, &ticks,
                                  &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 1u);
  EXPECT_EQ(ticks, 0u);
  // And a record that is on the host ring only.
  MoeStreamHostPublishHostSlot(&g.mb, 0, 5);
  phys = 99u;
  EXPECT_EQ(MoeStreamAcquireReady(&g.mb, &g.sh, g.ready.data(), 0, 5, &ticks,
                                  &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanHost});
  EXPECT_EQ(phys, 0u);
  // The table is looked at again when the record was on the host ring: the
  // copy that is published in it later is found without the mailbox.
  ASSERT_TRUE(g.Publish(0, /*epoch=*/0, 5, /*phys=*/0));
  EXPECT_EQ(g.AcquireFromTable(0, 5),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
}

TEST(MoeStreamProtocolTest, ReadyTableIsPolledWhileWaiting) {
  // A kernel that waits for a record finds it in the table when the host
  // publishes it there and nowhere else. If the wait did not look at the
  // table it would end with a timeout, after 2000 ticks.
  const int32_t init[2] = {5, 6};
  ReadyTableGroup g(2, init);
  g.mb.stale_poll_limit = 1u << 30;
  g.mb.wait_timeout_ticks = 2000u;
  std::atomic<bool> done{false};
  std::thread host([&] {
    std::this_thread::sleep_for(milliseconds(5));
    EXPECT_TRUE(g.Publish(1, /*epoch=*/0, 6, /*phys=*/1));
    while (!done.load(std::memory_order_acquire)) {
      MoeStreamHostIncrementHeartbeat(&g.mb);
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  });
  uint32_t ticks = 0u;
  uint32_t phys = 99u;
  const uint32_t plan = MoeStreamAcquireReady(&g.mb, &g.sh, g.ready.data(), 1,
                                              6, &ticks, &phys);
  done.store(true, std::memory_order_release);
  host.join();
  EXPECT_EQ(plan, uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 1u);
  EXPECT_EQ(g.sh.source[1], kLiteRtNvidiaMoeStreamPlanDevice);
  // The mailbox never said so.
  EXPECT_EQ(MoeStreamLoadAcquireI32(&g.mb.device_id[1]), -1);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&g.mb.host_id[1]), -1);
}

TEST(MoeStreamProtocolTest, ReadyTablePostClearsReadiness) {
  const int32_t init[2] = {10, 11};
  ReadyTableGroup g(2, init);
  ASSERT_TRUE(g.Publish(1, /*epoch=*/0, 11, /*phys=*/1));
  ASSERT_EQ(g.AcquireFromTable(1, 11),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});

  // To post what the slot wants already changes nothing.
  EXPECT_EQ(MoeStreamPostSlotReady(&g.mb, &g.sh, g.ready.data(), 1, 11), 0);
  EXPECT_EQ(g.ready[1], MoeStreamReadyPack(0u, 11, 2u));
  EXPECT_EQ(g.AcquireFromTable(1, 11),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});

  // Another id: the word is that of the new request, with nothing ready,
  // before the doorbell is rung, and it names the doorbell that follows.
  EXPECT_EQ(MoeStreamPostSlotReady(&g.mb, &g.sh, g.ready.data(), 1, 20), 1);
  EXPECT_EQ(g.ready[1], MoeStreamReadyPack(1u, 20, 0u));
  EXPECT_EQ(g.mb.request_seq, 0u);
  EXPECT_EQ(g.mb.want_id[1], 20);
  EXPECT_EQ(g.sh.source[1], -1);
  MoeStreamRing(&g.mb, &g.sh, /*changed=*/1, /*step=*/1, /*primary=*/1);
  EXPECT_EQ(g.mb.request_seq, 1u);
  EXPECT_EQ(g.AcquireFromTable(1, 20), kNotInTheTable);
  // The slot that was not posted keeps its word.
  EXPECT_EQ(g.ready[0], MoeStreamReadyPack(0u, 10, 0u));

  // Two slots posted before one doorbell name the same doorbell.
  EXPECT_EQ(MoeStreamPostSlotReady(&g.mb, &g.sh, g.ready.data(), 0, 30), 1);
  EXPECT_EQ(MoeStreamPostSlotReady(&g.mb, &g.sh, g.ready.data(), 1, 31), 1);
  EXPECT_EQ(g.ready[0], MoeStreamReadyPack(2u, 30, 0u));
  EXPECT_EQ(g.ready[1], MoeStreamReadyPack(2u, 31, 0u));
  MoeStreamRing(&g.mb, &g.sh, /*changed=*/1, /*step=*/2, /*primary=*/1);
  EXPECT_EQ(g.mb.request_seq, 2u);

  // A group without a mailbox still resets its table.
  EXPECT_EQ(MoeStreamPostSlotReady(/*mb=*/nullptr, &g.sh, g.ready.data(), 0,
                                   40),
            1);
  EXPECT_EQ(g.ready[0], MoeStreamReadyPack(3u, 40, 0u));
}

TEST(MoeStreamProtocolTest, ReadyTableStalePublishOfSameExpertFails) {
  constexpr int32_t kA = 3;
  constexpr int32_t kB = 7;
  const int32_t init[1] = {kA};
  {
    // The copy of A for request 0 is in flight. The slot goes to B and back
    // to A: the copy, torn or not, is not that of the request that the slot
    // has now, though it is of the same expert.
    ReadyTableGroup g(1, init);
    g.Post(0, kB);
    g.Post(0, kA);
    EXPECT_EQ(g.ready[0], MoeStreamReadyPack(2u, kA, 0u));
    EXPECT_FALSE(g.Publish(0, /*epoch=*/0, kA, /*phys=*/0));
    EXPECT_EQ(g.ready[0], MoeStreamReadyPack(2u, kA, 0u));
    EXPECT_EQ(g.AcquireFromTable(0, kA), kNotInTheTable);
    // The copy that was made for the request of now is published.
    EXPECT_TRUE(g.Publish(0, /*epoch=*/2, kA, /*phys=*/0));
    EXPECT_EQ(g.AcquireFromTable(0, kA),
              uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  }
  {
    // The copy of A was published, and the slot goes to B and back to A.
    // What was ready for A then says nothing of the slot now, to which the
    // copy of B may be on its way.
    ReadyTableGroup g(1, init);
    ASSERT_TRUE(g.Publish(0, /*epoch=*/0, kA, /*phys=*/0));
    ASSERT_EQ(g.AcquireFromTable(0, kA),
              uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
    g.Post(0, kB);
    EXPECT_EQ(g.AcquireFromTable(0, kB), kNotInTheTable);
    g.Post(0, kA);
    EXPECT_EQ(g.AcquireFromTable(0, kA), kNotInTheTable);
    // Publishing it once more for the old request fails too.
    EXPECT_FALSE(g.Publish(0, /*epoch=*/0, kA, /*phys=*/0));
    EXPECT_EQ(g.AcquireFromTable(0, kA), kNotInTheTable);
  }
}

TEST(MoeStreamProtocolTest, ReadyTablePublishAfterRepostFails) {
  constexpr int32_t kA = 3;
  constexpr int32_t kB = 7;
  const int32_t init[1] = {kA};
  ReadyTableGroup g(1, init);
  // The slot was posted again before the copy of A was complete.
  g.Post(0, kB);
  EXPECT_FALSE(g.Publish(0, /*epoch=*/0, kA, /*phys=*/0));
  EXPECT_EQ(g.ready[0], MoeStreamReadyPack(1u, kB, 0u));
  EXPECT_EQ(g.AcquireFromTable(0, kB), kNotInTheTable);
  // The request of now is one doorbell and one expert: a publication for
  // the same doorbell and another expert, or the same expert and another
  // doorbell, fails.
  EXPECT_FALSE(g.Publish(0, /*epoch=*/1, kA, /*phys=*/0));
  EXPECT_FALSE(g.Publish(0, /*epoch=*/0, kB, /*phys=*/0));
  EXPECT_FALSE(g.Publish(0, /*epoch=*/2, kB, /*phys=*/0));
  EXPECT_EQ(g.ready[0], MoeStreamReadyPack(1u, kB, 0u));
  EXPECT_TRUE(g.Publish(0, /*epoch=*/1, kB, /*phys=*/0));
  // And once: what is published is not published again over.
  EXPECT_FALSE(g.Publish(0, /*epoch=*/1, kB, /*phys=*/0));
  EXPECT_EQ(g.ready[0], MoeStreamReadyPack(1u, kB, 1u));
}

TEST(MoeStreamProtocolTest, ReadyTableKillSwitchIsLegacy) {
  // A group without a table (null) runs as the functions that know no table
  // do: the same sequence leaves the same mailbox and the same shadow, and
  // a table that exists but is not passed is not touched.
  const int32_t init[4] = {10, 11, 12, 13};
  ReadyTableGroup with(4, init);
  ReadyTableGroup without(4, init);
  const std::vector<uint64_t> table_before = with.ready;
  const int32_t windows[][4] = {
      {10, 11, 12, 20}, {10, 21, 12, 20}, {10, 21, 12, 20}, {22, 23, 24, 25}};
  uint32_t step = 0;
  for (const auto& window : windows) {
    ++step;
    int changed_with = 0;
    int changed_without = 0;
    for (uint32_t k = 0; k < 4; ++k) {
      changed_with |= MoeStreamPostSlotReady(&with.mb, &with.sh,
                                             /*ready=*/nullptr, k, window[k]);
      changed_without |=
          MoeStreamPostSlot(&without.mb, &without.sh, k, window[k]);
    }
    EXPECT_EQ(changed_with, changed_without);
    MoeStreamRing(&with.mb, &with.sh, changed_with, step, /*primary=*/1);
    MoeStreamRing(&without.mb, &without.sh, changed_without, step,
                  /*primary=*/1);
    for (ReadyTableGroup* g : {&with, &without}) {
      for (uint32_t k = 0; k < 4; ++k) {
        MoeStreamHostPublishHostSlot(&g->mb, k, window[k]);
        if ((k & 1u) == 0u) {
          MoeStreamHostPublishDeviceSlot(&g->mb, k, window[k]);
        }
      }
    }
    uint32_t plan_with[4];
    uint32_t plan_without[4];
    uint32_t stalls[4] = {0, 0, 0, 0};
    for (uint32_t k = 0; k < 4; ++k) {
      uint32_t phys = 99u;
      plan_with[k] = MoeStreamAcquireReady(&with.mb, &with.sh,
                                           /*ready=*/nullptr, k, window[k],
                                           &stalls[k], &phys);
      EXPECT_EQ(phys, k);
      plan_without[k] = MoeStreamAcquire(&without.mb, &without.sh, k,
                                         window[k], &stalls[k]);
      EXPECT_EQ(plan_with[k], plan_without[k]);
      EXPECT_EQ(plan_with[k], (k & 1u) == 0u
                                  ? uint32_t{kLiteRtNvidiaMoeStreamPlanDevice}
                                  : uint32_t{kLiteRtNvidiaMoeStreamPlanHost});
    }
    MoeStreamCommitShadowed(&with.mb, &with.sh, plan_with, stalls, 4);
    MoeStreamCommitShadowed(&without.mb, &without.sh, plan_without, stalls, 4);
    EXPECT_EQ(std::memcmp(&with.mb, &without.mb, sizeof(with.mb)), 0);
    EXPECT_EQ(std::memcmp(&with.sh, &without.sh, sizeof(with.sh)), 0);
  }
  EXPECT_EQ(with.ready, table_before);
  EXPECT_EQ(without.ready, table_before);
}

// A failure that was committed for one slot fails the next acquisition of
// another: at once, with the error that was latched, and from the shadow
// alone, with no mailbox to read it from.
TEST(MoeStreamProtocolTest, LatchedFailureFailsTheNextAcquireWithoutMailbox) {
  const int32_t init[4] = {10, 11, 12, 13};
  constexpr uint32_t kTimedOut =
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamTimeout;
  ReadyTableGroup g(4, init);
  // Slot 1 is confirmed on the device ring before the failure; the record of
  // slot 2 is published in the table and not acquired yet.
  ASSERT_TRUE(g.Publish(1, /*epoch=*/0, 11, /*phys=*/1));
  ASSERT_EQ(g.AcquireFromTable(1, 11),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  ASSERT_TRUE(g.Publish(2, /*epoch=*/0, 12, /*phys=*/2));
  EXPECT_EQ(MoeStreamDeviceStatus(/*mb=*/nullptr, &g.sh), 0u);

  MoeStreamCommitSlotShadowed(&g.mb, &g.sh, 0, kTimedOut, 0u);
  const uint32_t latched =
      MoeStreamPackStatus(kLiteRtNvidiaMoeStreamTimeout, 0u);
  EXPECT_EQ(MoeStreamDeviceStatus(/*mb=*/nullptr, &g.sh), latched);
  EXPECT_EQ(g.mb.device_status, latched);

  // Another slot, with no mailbox: whether the table has its record (slot
  // 2), has not (slot 3), or there is no table.
  uint32_t phys = 99u;
  EXPECT_EQ(g.AcquireFromTable(2, 12, &phys), kTimedOut);
  EXPECT_EQ(g.sh.source[2], -1);
  EXPECT_EQ(g.AcquireFromTable(3, 13), kTimedOut);
  uint32_t ticks = 99u;
  EXPECT_EQ(MoeStreamAcquireReady(/*mb=*/nullptr, &g.sh, /*ready=*/nullptr, 3,
                                  13, &ticks, /*phys=*/nullptr),
            kTimedOut);
  EXPECT_EQ(ticks, 0u);
  // With a mailbox that lost the word and has the record: the same.
  g.mb.device_status = 0u;
  MoeStreamHostPublishHostSlot(&g.mb, 3, 13);
  MoeStreamHostPublishDeviceSlot(&g.mb, 3, 13);
  EXPECT_EQ(MoeStreamAcquire(&g.mb, &g.sh, 3, 13, &ticks), kTimedOut);
  EXPECT_EQ(ticks, 0u);
  // A slot that was confirmed on the device ring before the failure still
  // costs nothing: the launch that reads it is told of the failure by the
  // status.
  EXPECT_EQ(g.AcquireFromTable(1, 11),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});

  // The same when the failure was committed with the window of a launch.
  ReadyTableGroup w(4, init);
  ASSERT_TRUE(w.Publish(3, /*epoch=*/0, 13, /*phys=*/3));
  const uint32_t plan[4] = {
      kLiteRtNvidiaMoeStreamPlanDevice,
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamHostDead,
      kLiteRtNvidiaMoeStreamPlanDevice, kLiteRtNvidiaMoeStreamPlanDeferred};
  MoeStreamCommitShadowed(&w.mb, &w.sh, plan, nullptr, 4);
  EXPECT_EQ(MoeStreamDeviceStatus(/*mb=*/nullptr, &w.sh),
            MoeStreamPackStatus(kLiteRtNvidiaMoeStreamHostDead, 1u));
  EXPECT_EQ(w.AcquireFromTable(3, 13),
            kLiteRtNvidiaMoeStreamPlanErrorBase +
                kLiteRtNvidiaMoeStreamHostDead);
}

// --- Every interleaving of a slot that goes from A to B and back to A -------
//
// The device has slot 0 at expert A (request 0), posts B (request 1), then A
// again (request 2), and looks for the record of what it wants once in each
// of the three periods. The host has one copy of A on its way to the device
// slot for request 0, when the device starts, and makes one more, for the
// request that it reads A for after the slot came back to it. In between it
// overwrites the host slot that the copies are made from.
//
// The events, each one atomic step:
//   device  LOOK0 DONE0 POST_B LOOK1 DONE1 POST_A LOOK2 DONE2    (in order)
//   stream  OLD_START OLD_END OLD_PUBLISH NEW_START NEW_END NEW_PUBLISH
//                                                               (in order)
//   reader  OVERWRITE REWRITTEN                                 (in order)
// with OVERWRITE after POST_B (the host rewrites a host slot only once it
// has seen that the device wants another expert), REWRITTEN after POST_A
// (it reads A again for the request of POST_A) and NEW_START after
// REWRITTEN (a record is copied once it was read).
//
// A LOOK is MoeStreamAcquireReady() without a mailbox: it takes the record
// from the device slot if the table says that it is there, and keeps using
// it until its DONE. The model has the bytes of the device slot: those of an
// expert, or torn (a copy is writing them, or the copy that wrote them was
// of a host slot that was overwritten meanwhile).
//
// What must hold in every order of the events (§3.4): a LOOK that finds the
// record ready finds the bytes of the expert that the device wants, and no
// copy starts to write the device slot while a LOOK uses it.

enum class TableEvent {
  kLook0,
  kDone0,
  kPostB,
  kLook1,
  kDone1,
  kPostA,
  kLook2,
  kDone2,
  kOldStart,
  kOldEnd,
  kOldPublish,
  kNewStart,
  kNewEnd,
  kNewPublish,
  kOverwrite,
  kRewritten,
};

// How the two sides of the table behave in a run of the model.
enum class TableVariant {
  // As moe_stream_mailbox.h has them.
  kProtocol,
  // The host stores "ready" without comparing.
  kPublishIsAStore,
  // The device posts without resetting the word.
  kPostDoesNotReset,
};

struct TableModelResult {
  int orders = 0;
  // Orders in which a LOOK found a record ready whose bytes were not those
  // of the wanted expert, or in which a copy started under a LOOK.
  int wrong_bytes = 0;
  int copy_under_use = 0;
  // The LOOKs of each period that found the record ready.
  int ready_looks[3] = {0, 0, 0};
};

class TableModel {
 public:
  static constexpr int32_t kA = 3;
  static constexpr int32_t kB = 7;
  static constexpr int32_t kTorn = -2;
  static constexpr int32_t kNothing = -1;

  // `new_tag`: the request that the host publishes its second copy for. It
  // read A for request 2; any request that it could have seen by then is
  // tried.
  TableModel(TableVariant variant, uint32_t new_tag)
      : variant_(variant), new_tag_(new_tag) {}

  TableModelResult Run() {
    order_.clear();
    Extend(/*device=*/0, /*stream=*/0, /*reader=*/0);
    return result_;
  }

 private:
  static constexpr TableEvent kDevice[] = {
      TableEvent::kLook0, TableEvent::kDone0, TableEvent::kPostB,
      TableEvent::kLook1, TableEvent::kDone1, TableEvent::kPostA,
      TableEvent::kLook2, TableEvent::kDone2};
  static constexpr TableEvent kStream[] = {
      TableEvent::kOldStart,   TableEvent::kOldEnd,   TableEvent::kOldPublish,
      TableEvent::kNewStart,   TableEvent::kNewEnd,   TableEvent::kNewPublish};
  static constexpr TableEvent kReader[] = {TableEvent::kOverwrite,
                                           TableEvent::kRewritten};

  // Every order of the events that are left that keeps the three sequences
  // and the conditions between them.
  void Extend(size_t device, size_t stream, size_t reader) {
    bool extended = false;
    if (device < std::size(kDevice)) {
      extended = true;
      order_.push_back(kDevice[device]);
      Extend(device + 1, stream, reader);
      order_.pop_back();
    }
    // POST_B is the third event of the device, POST_A its sixth.
    const bool posted_b = device > 2;
    const bool posted_a = device > 5;
    if (stream < std::size(kStream) &&
        (kStream[stream] != TableEvent::kNewStart || reader == 2)) {
      extended = true;
      order_.push_back(kStream[stream]);
      Extend(device, stream + 1, reader);
      order_.pop_back();
    }
    if (reader < std::size(kReader) &&
        (reader == 0 ? posted_b : posted_a)) {
      extended = true;
      order_.push_back(kReader[reader]);
      Extend(device, stream, reader + 1);
      order_.pop_back();
    }
    if (!extended) {
      ASSERT_EQ(order_.size(), 16u);
      Simulate();
    }
  }

  void Simulate() {
    const int32_t init[1] = {kA};
    ReadyTableGroup g(1, init);
    int32_t host_bytes = kA;        // the host slot
    int32_t device_bytes = kNothing;  // the device slot
    bool copying = false;
    bool copy_torn = false;
    int32_t copy_bytes = kNothing;
    bool in_use = false;
    bool wrong_bytes = false;
    bool copy_under_use = false;
    bool ready[3] = {false, false, false};

    const auto post = [&](int32_t id) {
      g.Post(0, id, variant_ != TableVariant::kPostDoesNotReset);
    };
    const auto look = [&](int period, int32_t want) {
      if (g.AcquireFromTable(0, want) != kLiteRtNvidiaMoeStreamPlanDevice) {
        return;
      }
      ready[period] = true;
      in_use = true;
      if (copying || device_bytes != want) wrong_bytes = true;
    };
    const auto start_copy = [&] {
      if (in_use) copy_under_use = true;
      copying = true;
      copy_bytes = host_bytes;
      copy_torn = host_bytes == kTorn;
      device_bytes = kTorn;
    };
    const auto end_copy = [&] {
      copying = false;
      device_bytes = copy_torn ? kTorn : copy_bytes;
    };
    const auto publish = [&](uint32_t tag) {
      if (variant_ == TableVariant::kPublishIsAStore) {
        MoeStreamReadyExchange(&g.ready[0], MoeStreamReadyPack(tag, kA, 1u));
      } else {
        g.Publish(0, tag, kA, /*phys=*/0);
      }
    };

    for (const TableEvent event : order_) {
      switch (event) {
        case TableEvent::kLook0:
          look(0, kA);
          break;
        case TableEvent::kLook1:
          look(1, kB);
          break;
        case TableEvent::kLook2:
          look(2, kA);
          break;
        case TableEvent::kDone0:
        case TableEvent::kDone1:
        case TableEvent::kDone2:
          in_use = false;
          break;
        case TableEvent::kPostB:
          post(kB);
          break;
        case TableEvent::kPostA:
          post(kA);
          break;
        case TableEvent::kOldStart:
        case TableEvent::kNewStart:
          start_copy();
          break;
        case TableEvent::kOldEnd:
        case TableEvent::kNewEnd:
          end_copy();
          break;
        case TableEvent::kOldPublish:
          publish(/*tag=*/0u);
          break;
        case TableEvent::kNewPublish:
          publish(new_tag_);
          break;
        case TableEvent::kOverwrite:
          // The host slot is being written from now on, and a copy that is
          // reading it is torn.
          host_bytes = kTorn;
          if (copying) copy_torn = true;
          break;
        case TableEvent::kRewritten:
          host_bytes = kA;
          if (copying) copy_torn = true;
          break;
      }
    }
    ++result_.orders;
    if (wrong_bytes) ++result_.wrong_bytes;
    if (copy_under_use) ++result_.copy_under_use;
    for (int period = 0; period < 3; ++period) {
      if (ready[period]) ++result_.ready_looks[period];
    }
  }

  const TableVariant variant_;
  const uint32_t new_tag_;
  std::vector<TableEvent> order_;
  TableModelResult result_;
};

TEST(MoeStreamProtocolTest, ReadyTableInterleavingsAreSafe) {
  int orders = 0;
  for (uint32_t new_tag = 0; new_tag <= 2; ++new_tag) {
    SCOPED_TRACE(testing::Message() << "new_tag=" << new_tag);
    TableModel model(TableVariant::kProtocol, new_tag);
    const TableModelResult result = model.Run();
    if (testing::Test::HasFatalFailure()) return;
    // Every order of the 16 events that the conditions allow.
    EXPECT_EQ(result.orders, 14190);
    orders = result.orders;
    // The theorem.
    EXPECT_EQ(result.wrong_bytes, 0);
    EXPECT_EQ(result.copy_under_use, 0);
    // The table is of use: the first copy is found in the first period when
    // it was published by then, and the second in the third when the host
    // had its request right. No copy of B is made here, so none is found.
    EXPECT_GT(result.ready_looks[0], 0);
    EXPECT_LT(result.ready_looks[0], result.orders);
    EXPECT_EQ(result.ready_looks[1], 0);
    if (new_tag == 2) {
      EXPECT_GT(result.ready_looks[2], 0);
      EXPECT_LT(result.ready_looks[2], result.orders);
    } else {
      EXPECT_EQ(result.ready_looks[2], 0);
    }
  }

  // The model does find what the two rules are for. A host that stores
  // without comparing publishes a torn copy; a device that posts without
  // resetting takes what was ready for A before for the record of A now,
  // under the copy that is on its way.
  {
    TableModel model(TableVariant::kPublishIsAStore, /*new_tag=*/2);
    const TableModelResult result = model.Run();
    EXPECT_EQ(result.orders, orders);
    EXPECT_GT(result.wrong_bytes, 0);
  }
  {
    TableModel model(TableVariant::kPostDoesNotReset, /*new_tag=*/2);
    const TableModelResult result = model.Run();
    EXPECT_EQ(result.orders, orders);
    EXPECT_GT(result.wrong_bytes + result.copy_under_use, 0);
    EXPECT_GT(result.copy_under_use, 0);
  }
}

// A device thread and a host thread on one slot, for the sanitizers. The
// device posts expert after expert and, when the table says that the record
// is there, reads it: a block of words that all name the expert. The host
// copies the record of each request that it sees, then publishes it. It
// writes the block only after it saw the request, when the device has done
// with the record before, and the device reads it only once the publication
// took: so no block is read while it is written, and a copy that a post
// overtook is not read at all.
TEST(MoeStreamProtocolTest, ReadyTableConcurrentPostAndPublish) {
  constexpr int kWords = 256;
  constexpr int kRequests = 5000;
  const int32_t init[1] = {0};
  ReadyTableGroup g(1, init);
  std::vector<uint32_t> device_slot(kWords, 0xffffffffu);
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> published{0};
  std::atomic<uint64_t> overtaken{0};

  std::thread host([&] {
    uint32_t seen = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const uint32_t req = MoeStreamHostLoadRequestSeq(&g.mb);
      if (req == seen) {
        std::this_thread::yield();
        continue;
      }
      // The request is known only if this is the one doorbell since the
      // last look.
      const bool exact = req == seen + 1u;
      seen = req;
      const int32_t want = MoeStreamHostLoadWantId(&g.mb, 0);
      if (!exact) continue;
      for (int i = 0; i < kWords; ++i) {
        device_slot[i] = static_cast<uint32_t>(want);
      }
      if (g.Publish(0, req, want, /*phys=*/0)) {
        published.fetch_add(1, std::memory_order_relaxed);
      } else {
        overtaken.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  uint64_t read_from_table = 0;
  for (int r = 1; r <= kRequests; ++r) {
    const int32_t want = r % 1000 + 1;
    g.Post(0, want);
    // Some requests are waited for, some are overtaken at once.
    const int looks = (r % 3 == 0) ? 1 : 200;
    for (int look = 0; look < looks; ++look) {
      if (g.AcquireFromTable(0, want) == kLiteRtNvidiaMoeStreamPlanDevice) {
        ++read_from_table;
        for (int i = 0; i < kWords; ++i) {
          ASSERT_EQ(device_slot[i], static_cast<uint32_t>(want))
              << "request " << r << " word " << i;
        }
        break;
      }
      std::this_thread::yield();
    }
  }
  stop.store(true, std::memory_order_release);
  host.join();
  EXPECT_GT(read_from_table, 0u);
  EXPECT_LE(read_from_table, published.load());
}

TEST(MoeStreamProtocolTest, HostReadyTableAcquireAndPlanPacking) {
  // Plan packing encodes (code, phys) in one 32-bit word while keeping error
  // codes bare (>= kLiteRtNvidiaMoeStreamPlanErrorBase).
  EXPECT_EQ(MoeStreamPlanCode(MoeStreamPackPlan(
                kLiteRtNvidiaMoeStreamPlanDevice, 0u)),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(MoeStreamPlanPhys(MoeStreamPackPlan(
                kLiteRtNvidiaMoeStreamPlanDevice, 0u)),
            0u);
  EXPECT_EQ(MoeStreamPlanCode(MoeStreamPackPlan(
                kLiteRtNvidiaMoeStreamPlanDevice, 4351u)),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(MoeStreamPlanPhys(MoeStreamPackPlan(
                kLiteRtNvidiaMoeStreamPlanDevice, 4351u)),
            4351u);
  EXPECT_EQ(MoeStreamPlanCode(MoeStreamPackPlan(
                kLiteRtNvidiaMoeStreamPlanHost, 17u)),
            uint32_t{kLiteRtNvidiaMoeStreamPlanHost});
  EXPECT_EQ(MoeStreamPlanPhys(MoeStreamPackPlan(
                kLiteRtNvidiaMoeStreamPlanHost, 17u)),
            17u);
  EXPECT_EQ(MoeStreamPlanCode(MoeStreamPackPlan(
                kLiteRtNvidiaMoeStreamPlanDeferred, 0u)),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDeferred});
  const uint32_t err_plan =
      kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamTimeout;
  EXPECT_EQ(MoeStreamPackPlan(err_plan, 9u), err_plan);
  EXPECT_EQ(MoeStreamPlanCode(MoeStreamPackPlan(err_plan, 9u)), err_plan);
  EXPECT_EQ(MoeStreamPlanError(MoeStreamPlanCode(err_plan)),
            uint32_t{kLiteRtNvidiaMoeStreamTimeout});

  // Host ready word packing / unpacking.
  const uint64_t hw = MoeStreamHostReadyPack(/*expert=*/42, /*phys1=*/7u);
  EXPECT_EQ(MoeStreamHostReadyPhys1(hw), 7u);
  EXPECT_TRUE(MoeStreamHostReadyIsFor(hw, 42));
  EXPECT_FALSE(MoeStreamHostReadyIsFor(hw, 43));
  EXPECT_FALSE(MoeStreamHostReadyIsFor(0ull, 0));

  // MoeStreamAcquireEx with host_ready != nullptr uses host_ready[k] INSTEAD
  // of mb->host_id[k] and returns the physical host slot index.
  const int32_t init[4] = {10, 11, 12, 13};
  ReadyTableGroup g(4, init);
  std::vector<uint64_t> host_ready(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS, 0ull);

  // Even if mb->host_id[1] holds 11, host_ready[1] == 0 means not ready until
  // host_ready[1] is published (here at non-identity physical slot 6).
  MoeStreamHostPublishHostSlot(&g.mb, 1, 11);
  g.mb.stale_poll_limit = 1u << 30;
  g.mb.wait_timeout_ticks = 2000u;
  std::atomic<bool> done{false};
  std::thread host([&] {
    std::this_thread::sleep_for(milliseconds(5));
    MoeStreamHostPublishHostReady(host_ready.data(), /*slot=*/1u,
                                  /*expert=*/11, /*phys=*/6u);
    while (!done.load(std::memory_order_acquire)) {
      MoeStreamHostIncrementHeartbeat(&g.mb);
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  });
  uint32_t ticks = 0u;
  uint32_t phys = 99u;
  const uint32_t plan = MoeStreamAcquireEx(
      &g.mb, &g.sh, g.ready.data(), host_ready.data(), /*k=*/1u, /*want=*/11,
      &ticks, &phys);
  done.store(true, std::memory_order_release);
  host.join();
  EXPECT_EQ(plan, uint32_t{kLiteRtNvidiaMoeStreamPlanHost});
  EXPECT_EQ(phys, 6u);

  // Device ready table still takes precedence over host_ready and returns the
  // device physical slot index.
  ASSERT_TRUE(g.Publish(/*slot=*/1u, /*epoch=*/0u, /*expert=*/11, /*phys=*/5u));
  phys = 99u;
  EXPECT_EQ(MoeStreamAcquireEx(&g.mb, &g.sh, g.ready.data(), host_ready.data(),
                               /*k=*/1u, /*want=*/11, &ticks, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 5u);

  // Clearing host_ready resets the word to 0.
  MoeStreamHostClearHostReady(host_ready.data(), 1u);
  EXPECT_EQ(MoeStreamHostReadyLoad(&host_ready[1]), 0ull);
}

}  // namespace
