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

#include "litert/vendors/nvidia/dispatch/fused_topk_registry.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

constexpr int32_t kMaxK = 1024;

TEST(FusedTopKRegistryTest, RegistrationEligibilityRules) {
  // Never with the fusion off, without rows, or for a row a step feed serves.
  EXPECT_FALSE(ShouldRegisterFusedTopK(/*fused_enabled=*/false, 5,
                                       /*fed=*/false, /*host_newer=*/false));
  EXPECT_FALSE(ShouldRegisterFusedTopK(/*fused_enabled=*/false, 1,
                                       /*fed=*/false, /*host_newer=*/false));
  EXPECT_FALSE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 0, /*fed=*/false,
                                       /*host_newer=*/false));
  EXPECT_FALSE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 5, /*fed=*/true,
                                       /*host_newer=*/false));
  EXPECT_FALSE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 1, /*fed=*/true,
                                       /*host_newer=*/false));
  // Several rows register, also after a host write to the logits.
  EXPECT_TRUE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 2, /*fed=*/false,
                                      /*host_newer=*/false));
  EXPECT_TRUE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 5, /*fed=*/false,
                                      /*host_newer=*/false));
  EXPECT_TRUE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 5, /*fed=*/false,
                                      /*host_newer=*/true));
  // One row registers unless the host rewrote its logits.
  EXPECT_TRUE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 1, /*fed=*/false,
                                      /*host_newer=*/false));
  EXPECT_FALSE(ShouldRegisterFusedTopK(/*fused_enabled=*/true, 1, /*fed=*/false,
                                       /*host_newer=*/true));
}

TEST(FusedTopKRegistryTest, FirstCallMissesThenSteadyStateTakesOncePerInvoke) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  void* ctx = &ctx_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0x10000});
  const size_t bytes = 5 * 262144 * sizeof(float);

  // Round 1: unregistered -> miss (not counted as fallback), then register.
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 262144, 64, false, false, false),
            FusedTopKTakeResult::kMiss);
  FusedTopKEntry reg;
  reg.context = ctx;
  reg.rows = 5;
  reg.count = 262144;
  reg.k = 64;
  reg.fp16 = false;
  reg.fresh = false;
  registry.Register(logits, reg);

  // Registered but not yet produced by an invocation -> fallback.
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 262144, 64, false, false, false),
            FusedTopKTakeResult::kFallback);

  // Round 2: invocation enqueues, syncs, marks fresh -> taken once.
  FusedTopKEntry enqueued;
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, &enqueued));
  EXPECT_EQ(enqueued.context, ctx);
  EXPECT_EQ(enqueued.rows, 5u);
  EXPECT_EQ(enqueued.count, 262144u);
  EXPECT_EQ(enqueued.k, 64);
  EXPECT_FALSE(enqueued.fp16);
  EXPECT_FALSE(enqueued.fresh);

  // Not yet marked fresh (before stream sync) -> fallback.
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 262144, 64, false, false, false),
            FusedTopKTakeResult::kFallback);

  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 262144, 64, false, false, false),
            FusedTopKTakeResult::kTaken);

  // Second take without another invocation -> fallback.
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 262144, 64, false, false, false),
            FusedTopKTakeResult::kFallback);
}

TEST(FusedTopKRegistryTest, HostWriteAndInconsistentFlagFallBackAndClearFresh) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  void* ctx = &ctx_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0x20000});
  const size_t bytes = 5 * 4096 * sizeof(float);

  FusedTopKEntry reg;
  reg.context = ctx;
  reg.rows = 5;
  reg.count = 4096;
  reg.k = 64;
  reg.fp16 = false;
  reg.fresh = false;
  registry.Register(logits, reg);

  // Host write triggers fallback and consumes fresh state.
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 64, false,
                               /*host_newer=*/true, /*inconsistent=*/false),
            FusedTopKTakeResult::kFallback);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 64, false,
                               /*host_newer=*/false, /*inconsistent=*/false),
            FusedTopKTakeResult::kFallback);

  // Inconsistent row flag triggers fallback and consumes fresh state.
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 64, false,
                               /*host_newer=*/false, /*inconsistent=*/true),
            FusedTopKTakeResult::kFallback);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 64, false,
                               /*host_newer=*/false, /*inconsistent=*/false),
            FusedTopKTakeResult::kFallback);
}

TEST(FusedTopKRegistryTest, ShapeOrKOrDtypeChangeFallsBackAndReRegisters) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  void* ctx = &ctx_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0x30000});
  const size_t f32_bytes = 5 * 4096 * sizeof(float);
  const size_t f16_bytes = 5 * 4096 * sizeof(uint16_t);

  FusedTopKEntry reg;
  reg.context = ctx;
  reg.rows = 5;
  reg.count = 4096;
  reg.k = 64;
  reg.fp16 = false;
  registry.Register(logits, reg);

  // Changed k -> fallback.
  ASSERT_TRUE(registry.BeginEnqueue(logits, f32_bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 32, false, false, false),
            FusedTopKTakeResult::kFallback);

  // Re-register with k=32 -> next invocation produces k=32 and takes.
  reg.k = 32;
  registry.Register(logits, reg);
  FusedTopKEntry enqueued;
  ASSERT_TRUE(
      registry.BeginEnqueue(logits, f32_bytes, false, kMaxK, &enqueued));
  EXPECT_EQ(enqueued.k, 32);
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 32, false, false, false),
            FusedTopKTakeResult::kTaken);

  // Changed rows, count, or fp16 -> fallback.
  ASSERT_TRUE(registry.BeginEnqueue(logits, f32_bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 4, 4096, 32, false, false, false),
            FusedTopKTakeResult::kFallback);

  ASSERT_TRUE(registry.BeginEnqueue(logits, f32_bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 2048, 32, false, false, false),
            FusedTopKTakeResult::kFallback);

  ASSERT_TRUE(registry.BeginEnqueue(logits, f32_bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 32, true, false, false),
            FusedTopKTakeResult::kFallback);

  // Re-register as fp16 -> accepts f16_bytes and takes.
  reg.fp16 = true;
  registry.Register(logits, reg);
  ASSERT_TRUE(registry.BeginEnqueue(logits, f16_bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 32, true, false, false),
            FusedTopKTakeResult::kTaken);
}

TEST(FusedTopKRegistryTest, SkipsStepFeedLogitsPortAndUndersizedOutputs) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  void* ctx = &ctx_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0x40000});
  const size_t bytes = 5 * 4096 * sizeof(float);

  FusedTopKEntry reg;
  reg.context = ctx;
  reg.rows = 5;
  reg.count = 4096;
  reg.k = 64;
  reg.fp16 = false;
  registry.Register(logits, reg);

  // First mark fresh, then verify step_feed_logits_port declines AND clears
  // stale fresh bit.
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_FALSE(registry.BeginEnqueue(logits, bytes,
                                     /*step_feed_logits_port=*/true, kMaxK,
                                     nullptr));
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kFallback);

  // Undersized output buffer declines AND clears fresh bit.
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_FALSE(registry.BeginEnqueue(logits, bytes - 4, false, kMaxK, nullptr));
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kFallback);

  // Overflow check in FusedTopKRequiredBytes.
  FusedTopKEntry overflow_entry = reg;
  overflow_entry.rows = std::numeric_limits<size_t>::max() / 2;
  overflow_entry.count = 4;
  EXPECT_EQ(FusedTopKRequiredBytes(overflow_entry, kMaxK), 0u);
}

TEST(FusedTopKRegistryTest, InvalidateForgetContextAndForgetRange) {
  FusedTopKRegistry registry;
  int ctx_a_storage = 0;
  int ctx_b_storage = 0;
  void* ctx_a = &ctx_a_storage;
  void* ctx_b = &ctx_b_storage;

  const auto* base = reinterpret_cast<const void*>(uintptr_t{0x50000});
  const auto* view = reinterpret_cast<const void*>(uintptr_t{0x50100});
  const auto* after = reinterpret_cast<const void*>(uintptr_t{0x60000});
  const size_t bytes = 5 * 1024 * sizeof(float);

  FusedTopKEntry entry_a;
  entry_a.context = ctx_a;
  entry_a.rows = 5;
  entry_a.count = 1024;
  entry_a.k = 16;
  registry.Register(view, entry_a);

  FusedTopKEntry entry_b = entry_a;
  entry_b.context = ctx_b;
  registry.Register(after, entry_b);

  // Another context sees kMiss and does not disturb ctx_a's entry.
  ASSERT_TRUE(registry.BeginEnqueue(view, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(view, ctx_a);
  EXPECT_EQ(registry.TakeFresh(view, ctx_b, 5, 1024, 16, false, false, false),
            FusedTopKTakeResult::kMiss);
  // Invalidate clears fresh while keeping registration.
  registry.Invalidate(view);
  EXPECT_EQ(registry.TakeFresh(view, ctx_a, 5, 1024, 16, false, false, false),
            FusedTopKTakeResult::kFallback);
  ASSERT_TRUE(registry.BeginEnqueue(view, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(view, ctx_a);

  // ForgetRange covers offset views inside [base, base + 0x10000) and leaves
  // entries at or beyond base + 0x10000 intact.
  ASSERT_TRUE(registry.BeginEnqueue(after, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(after, ctx_b);
  registry.ForgetRange(base, 0x10000);
  EXPECT_EQ(registry.TakeFresh(view, ctx_a, 5, 1024, 16, false, false, false),
            FusedTopKTakeResult::kMiss);
  // MarkFresh after ForgetRange is a no-op.
  registry.MarkFresh(view, ctx_a);
  EXPECT_EQ(registry.TakeFresh(view, ctx_a, 5, 1024, 16, false, false, false),
            FusedTopKTakeResult::kMiss);
  // `after` is untouched.
  EXPECT_EQ(registry.TakeFresh(after, ctx_b, 5, 1024, 16, false, false, false),
            FusedTopKTakeResult::kTaken);

  // ForgetContext removes ctx_b's entries only.
  registry.Register(view, entry_a);
  ASSERT_TRUE(registry.BeginEnqueue(view, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(view, ctx_a);
  ASSERT_TRUE(registry.BeginEnqueue(after, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(after, ctx_b);
  registry.ForgetContext(ctx_b);
  EXPECT_EQ(registry.TakeFresh(after, ctx_b, 5, 1024, 16, false, false, false),
            FusedTopKTakeResult::kMiss);
  EXPECT_EQ(registry.TakeFresh(view, ctx_a, 5, 1024, 16, false, false, false),
            FusedTopKTakeResult::kTaken);
}

TEST(FusedTopKRegistryTest, FreshIsExclusivePerContextAcrossMultipleBuffers) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  int other_ctx_storage = 0;
  void* ctx = &ctx_storage;
  void* other_ctx = &other_ctx_storage;

  const auto* logits_a = reinterpret_cast<const void*>(uintptr_t{0x70000});
  const auto* logits_b = reinterpret_cast<const void*>(uintptr_t{0x80000});
  const auto* logits_other = reinterpret_cast<const void*>(uintptr_t{0x90000});
  const size_t bytes = 5 * 4096 * sizeof(float);

  FusedTopKEntry reg;
  reg.context = ctx;
  reg.rows = 5;
  reg.count = 4096;
  reg.k = 64;
  reg.fp16 = false;
  registry.Register(logits_a, reg);
  registry.Register(logits_b, reg);

  FusedTopKEntry other_reg = reg;
  other_reg.context = other_ctx;
  registry.Register(logits_other, other_reg);

  // Produce A and other_ctx's buffer; both are fresh.
  ASSERT_TRUE(registry.BeginEnqueue(logits_a, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits_a, ctx);
  ASSERT_TRUE(
      registry.BeginEnqueue(logits_other, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits_other, other_ctx);

  // Enqueueing B for the same context must immediately stale A (without
  // disturbing other_ctx).
  ASSERT_TRUE(registry.BeginEnqueue(logits_b, bytes, false, kMaxK, nullptr));
  EXPECT_EQ(registry.TakeFresh(logits_a, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kFallback);
  registry.MarkFresh(logits_b, ctx);
  EXPECT_EQ(registry.TakeFresh(logits_b, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kTaken);
  EXPECT_EQ(registry.TakeFresh(logits_other, other_ctx, 5, 4096, 64, false,
                               false, false),
            FusedTopKTakeResult::kTaken);

  // Even if one invocation enqueues both A and B on the same context and marks
  // them fresh in sequence, only the last-written buffer (B) remains fresh.
  ASSERT_TRUE(registry.BeginEnqueue(logits_a, bytes, false, kMaxK, nullptr));
  ASSERT_TRUE(registry.BeginEnqueue(logits_b, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits_a, ctx);
  registry.MarkFresh(logits_b, ctx);
  EXPECT_EQ(registry.TakeFresh(logits_a, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kFallback);
  EXPECT_EQ(registry.TakeFresh(logits_b, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kTaken);

  // A direct selection call on another buffer calls InvalidateContext(ctx),
  // which clears fresh on A while keeping A registered and other_ctx fresh.
  ASSERT_TRUE(registry.BeginEnqueue(logits_a, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits_a, ctx);
  ASSERT_TRUE(
      registry.BeginEnqueue(logits_other, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits_other, other_ctx);
  registry.InvalidateContext(ctx);
  EXPECT_EQ(registry.TakeFresh(logits_a, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kFallback);
  EXPECT_EQ(registry.TakeFresh(logits_other, other_ctx, 5, 4096, 64, false,
                               false, false),
            FusedTopKTakeResult::kTaken);
  // A is still registered for the next invocation.
  ASSERT_TRUE(registry.BeginEnqueue(logits_a, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits_a, ctx);
  EXPECT_EQ(registry.TakeFresh(logits_a, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kTaken);
}

TEST(FusedTopKRegistryTest, HostWriteUploadedByAnotherReaderForgetsEntry) {
  FusedTopKRegistry registry;
  int owner_storage = 0;
  int reader_storage = 0;
  void* owner = &owner_storage;
  void* reader = &reader_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0xa0000});
  const size_t bytes = 5 * 4096 * sizeof(float);

  FusedTopKEntry reg;
  reg.context = owner;
  reg.rows = 5;
  reg.count = 4096;
  reg.k = 64;
  registry.Register(logits, reg);
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, owner);

  // Another selector (or a FUSED_TOPK=0 reader) sees kMiss, uploads the host
  // write, and calls ForgetRange. The owner must NOT subsequently see kTaken
  // once host_newer has been cleared by the upload.
  EXPECT_EQ(registry.TakeFresh(logits, reader, 5, 4096, 64, false, true, false),
            FusedTopKTakeResult::kMiss);
  registry.ForgetRange(logits, bytes);
  EXPECT_EQ(registry.TakeFresh(logits, owner, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kMiss);
}

// An entry of `rows` rows of 4096 FP32 logits and k = 64 for `context`.
FusedTopKEntry EntryOfRows(void* context, size_t rows) {
  FusedTopKEntry entry;
  entry.context = context;
  entry.rows = rows;
  entry.count = 4096;
  entry.k = 64;
  return entry;
}

TEST(FusedTopKRegistryTest, SingleRowKeepsFusingWhileItsCandidatesAreAskedFor) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  void* ctx = &ctx_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0xb0000});
  const size_t bytes = 4096 * sizeof(float);
  registry.Register(logits, EntryOfRows(ctx, 1));

  // A decode loop: every invocation selects, every selection call takes.
  for (int step = 0; step < 8; ++step) {
    FusedTopKEntry enqueued;
    ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, &enqueued));
    EXPECT_EQ(enqueued.rows, 1u);
    registry.MarkFresh(logits, ctx);
    EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false, false, false),
              FusedTopKTakeResult::kTaken);
  }

  // A call that falls back (a host write here) asked for them all the same.
  for (int step = 0; step < 4; ++step) {
    ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
    registry.MarkFresh(logits, ctx);
    EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false,
                                 /*host_newer=*/true, /*inconsistent=*/false),
              FusedTopKTakeResult::kFallback);
  }

  // One invocation's candidates unasked for, then a call: the count starts
  // over, round after round.
  for (int round = 0; round < 4; ++round) {
    ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
    registry.MarkFresh(logits, ctx);
    ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
    registry.MarkFresh(logits, ctx);
    EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false, false, false),
              FusedTopKTakeResult::kTaken);
  }

  // Invocations whose selection was not launched (never marked fresh) leave
  // nothing unasked for.
  for (int step = 0; step < 4; ++step) {
    ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  }
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false, false, false),
            FusedTopKTakeResult::kTaken);
}

TEST(FusedTopKRegistryTest, SingleRowStopsFusingOnceItsCandidatesGoUnaskedFor) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  int other_ctx_storage = 0;
  void* ctx = &ctx_storage;
  void* other_ctx = &other_ctx_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0xc0000});
  const size_t bytes = 4096 * sizeof(float);
  ASSERT_EQ(kMaxUntakenSingleRowRuns, 2u);
  registry.Register(logits, EntryOfRows(ctx, 1));

  // Two invocations select and nobody asks: the third does not select, and
  // the entry is gone.
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  // Another context's call is not the owner's.
  EXPECT_EQ(
      registry.TakeFresh(logits, other_ctx, 1, 4096, 64, false, false, false),
      FusedTopKTakeResult::kMiss);
  EXPECT_FALSE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false, false, false),
            FusedTopKTakeResult::kMiss);
  // Nor does a later invocation select, or mark anything fresh.
  EXPECT_FALSE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false, false, false),
            FusedTopKTakeResult::kMiss);

  // The selector's next direct call registers the logits again, and the
  // count starts over.
  registry.Register(logits, EntryOfRows(ctx, 1));
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false, false, false),
            FusedTopKTakeResult::kTaken);

  // An invocation that declines the logits (a step feed's port, an output too
  // small) neither selects nor counts, however many there are.
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  for (int step = 0; step < 4; ++step) {
    EXPECT_FALSE(registry.BeginEnqueue(logits, bytes,
                                       /*step_feed_logits_port=*/true, kMaxK,
                                       nullptr));
    EXPECT_FALSE(
        registry.BeginEnqueue(logits, bytes - 4, false, kMaxK, nullptr));
  }
  // Still registered: one more unasked-for selection, and the next is the
  // last.
  ASSERT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  registry.MarkFresh(logits, ctx);
  EXPECT_FALSE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 1, 4096, 64, false, false, false),
            FusedTopKTakeResult::kMiss);
}

TEST(FusedTopKRegistryTest, SeveralRowsKeepFusingWhenUnaskedFor) {
  FusedTopKRegistry registry;
  int ctx_storage = 0;
  void* ctx = &ctx_storage;
  const auto* logits = reinterpret_cast<const void*>(uintptr_t{0xd0000});
  const size_t bytes = 5 * 4096 * sizeof(float);
  registry.Register(logits, EntryOfRows(ctx, 5));

  for (int step = 0; step < 8; ++step) {
    EXPECT_TRUE(registry.BeginEnqueue(logits, bytes, false, kMaxK, nullptr));
    registry.MarkFresh(logits, ctx);
  }
  EXPECT_EQ(registry.TakeFresh(logits, ctx, 5, 4096, 64, false, false, false),
            FusedTopKTakeResult::kTaken);
}

}  // namespace
}  // namespace litert::nvidia
