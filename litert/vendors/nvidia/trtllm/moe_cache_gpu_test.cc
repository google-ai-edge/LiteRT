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

#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_gpu_test_util.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_cache::test {
namespace {

TEST_F(MoeCacheGpuTest, SlowHostWithHeartbeatIsNotDead) {
  CheckConcurrentPublication(/*delay_ms=*/300);
}

TEST_F(MoeCacheGpuTest, PlanMatchesHostReferenceBitExact) {
  constexpr int kPlans = 20000;
  constexpr int kTopK = 4;
  constexpr int kPairs = kTopK * kCacheRows;
  constexpr int kMinimum = 2 * kPairs;
  for (int experts : {64, 512}) {
    SCOPED_TRACE(experts);
    std::mt19937 rng(813);
    std::vector<int32_t> routes(kPlans * kPairs);
    for (auto& e : routes) e = rng() % experts;
    Buffer<int32_t> device_routes;
    ASSERT_NO_FATAL_FAILURE(device_routes.Allocate(routes.size()));
    ASSERT_NO_FATAL_FAILURE(device_routes.Upload(routes.data(), routes.size()));
    for (int slots : {kMinimum, 3 * kMinimum}) {
      SCOPED_TRACE(slots);
      Cache c;
      ASSERT_NO_FATAL_FAILURE(c.Create(experts, slots, 16));
      ASSERT_NO_FATAL_FAILURE(c.PinAll());
      for (int i = 0; i < kPlans; ++i) {
        const int rows = 1 + i % 8, layer = i % 3;
        ASSERT_EQ(LaunchPlan(c.gpu, layer, device_routes.data + i * kPairs,
                             rows, kTopK, c.plan.data, nullptr), cudaSuccess);
        ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(c.Reference(layer, routes.data() + i * kPairs,
                                            rows, kTopK));
        if ((i + 1) % 256 == 0 || i == kPlans - 1) {
          SCOPED_TRACE(i);
          ASSERT_NO_FATAL_FAILURE(c.Compare());
        }
      }
    }
  }
}

// The pool of a deep model, kept full: every plan of every layer evicts, and
// every array of the pool is compared with the host's after each one.
TEST_F(MoeCacheGpuTest, FullPoolPlanMatchesHostReferenceAfterEveryPlan) {
  constexpr int kLayers = 28;
  constexpr int kExperts = 512;
  constexpr int kTopK = 10;
  constexpr int kPairs = kTopK * kCacheRows;
  constexpr int kPlans = 10080;
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(kExperts, 1024, 16, 16, kLayers));
  ASSERT_NO_FATAL_FAILURE(c.PinAll());
  std::mt19937 rng(2718);
  std::vector<int32_t> route(kPairs);
  for (int i = 0; i < kPlans; ++i) {
    // A hot set that hits and a tail that evicts. One step in eight is a
    // short batch; the others decode one row.
    for (auto& e : route) e = rng() % 3 ? rng() % 24 : rng() % kExperts;
    const int rows = i % 8 == 7 ? 2 + rng() % 7 : 1;
    const int layer = i % kLayers;
    c.ids.Upload(route.data(), kPairs);
    ASSERT_EQ(LaunchPlan(c.gpu, layer, c.ids.data, rows, kTopK, c.plan.data,
                         nullptr),
              cudaSuccess);
    ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(c.Reference(layer, route.data(), rows, kTopK));
    SCOPED_TRACE(i);
    ASSERT_NO_FATAL_FAILURE(c.Compare());
    if (HasFailure()) return;
  }
  // The trace filled the pool and evicted from it, and it hit.
  EXPECT_EQ(c.cpu.control->n_filled, 1024);
  EXPECT_GT(c.cpu.control->evictions, 1000u);
  EXPECT_GT(c.cpu.control->cache_hits, 1000u);
}

// Layers whose experts are not a whole number of warps, routes with more
// pairs than the plan has threads, duplicate routes, and a wrap of the stamp.
TEST_F(MoeCacheGpuTest, PlanMatchesHostReferenceForOddGeometries) {
  struct Geometry {
    int experts, top_k;
  };
  for (const Geometry& g : {Geometry{5, 5}, Geometry{33, 8}, Geometry{40, 8},
                            Geometry{100, 8}, Geometry{1, 1}}) {
    SCOPED_TRACE(g.experts);
    const int pairs = g.top_k * kCacheRows;
    // No more slots than two plans' worth: the pool is full at once.
    const int slots = 2 * std::min(pairs, g.experts) + 1;
    Cache c;
    ASSERT_NO_FATAL_FAILURE(c.Create(g.experts, slots, 1));
    ASSERT_NO_FATAL_FAILURE(c.PinAll());
    // Five plans before the stamp wraps, on both sides.
    const uint32_t stamp = UINT32_MAX - 5;
    c.cpu.control->stamp = stamp;
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<uint8_t*>(c.gpu.control) +
                             offsetof(Control, stamp),
                         &stamp, sizeof(stamp), cudaMemcpyHostToDevice),
              cudaSuccess);
    std::mt19937 rng(97 + g.experts);
    std::vector<int32_t> route(pairs);
    for (int i = 0; i < 600; ++i) {
      for (auto& e : route) e = rng() % g.experts;
      const int rows = 1 + rng() % kCacheRows;
      const int layer = rng() % 3;
      c.ids.Upload(route.data(), pairs);
      ASSERT_EQ(LaunchPlan(c.gpu, layer, c.ids.data, rows, g.top_k,
                           c.plan.data, nullptr),
                cudaSuccess);
      ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
      ASSERT_NO_FATAL_FAILURE(c.Reference(layer, route.data(), rows, g.top_k));
      SCOPED_TRACE(i);
      ASSERT_NO_FATAL_FAILURE(c.Compare());
      if (HasFailure()) return;
    }
    // The stamp wrapped and went on.
    EXPECT_LT(c.cpu.control->stamp, 1000u);
  }
}

// A pool with fewer slots than a plan selects fails the plan as the host
// reference does: nothing is planned or requested, and the pool is latched.
TEST_F(MoeCacheGpuTest, UndersizedPoolFailsThePlanAndLatches) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 2, 2));
  const int32_t route[] = {6, 0, 3};
  c.ids.Upload(route, 3);
  std::vector<int32_t> expected(16);
  EXPECT_FALSE(Plan(c.cpu, 0, route, 1, 3, expected.data()));
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 3, c.plan.data, nullptr),
            cudaSuccess);
  EXPECT_EQ(Read(c.plan.data, 16), std::vector<int32_t>(16, -1));
  EXPECT_EQ(c.mail->device_status, kProtocol);
  EXPECT_EQ(c.mail->request_seq, 0);
  // The two experts that found a slot hold it on both sides.
  EXPECT_EQ(Read(c.gpu.key_of, 2), std::vector<int32_t>({0, 3}));
  EXPECT_EQ(std::vector<int32_t>(c.cpu.key_of, c.cpu.key_of + 2),
            std::vector<int32_t>({0, 3}));
  const auto control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].fill_count, c.cpu.control->fill_count);
  EXPECT_EQ(control[0].seq, c.cpu.control->seq);
  EXPECT_EQ(control[0].stamp, c.cpu.control->stamp);
}

// The wait of a decode step leaves the plan as it is and writes the tables of
// the miss pass and the combine, split or merged.
TEST_F(MoeCacheGpuTest, WaitPlanWritesTheTablesAndKeepsThePlan) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4, 16384));
  ASSERT_NO_FATAL_FAILURE(c.PinAll());
  Buffer<int32_t> tables, token;
  ASSERT_NO_FATAL_FAILURE(tables.Allocate(16));
  ASSERT_NO_FATAL_FAILURE(token.Allocate(1));
  const std::vector<int32_t> junk(16, 0x5a5a5a5a);
  // Experts 1 and 2 are loaded and ready; then 2 hits and 5 and 7 miss.
  const int32_t first[] = {1, 2}, second[] = {7, 2, 5};
  c.ids.Upload(first, 2);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
  c.ids.Upload(second, 3);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 3, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
  const std::vector<int32_t> plan = {-1, -1, 1,  -1, -1, -1, -1, -1,
                                     -1, -1, -1, -1, -1, 2,  -1, 3};
  ASSERT_EQ(Read(c.plan.data, 16), plan);
  for (bool merge : {false, true}) {
    SCOPED_TRACE(merge);
    tables.Upload(junk.data(), 16);
    token.Upload(junk.data(), 1);
    ASSERT_EQ(LaunchWaitPlan(c.gpu, 0, c.plan.data, tables.data, merge,
                             nullptr, token.data),
              cudaSuccess);
    EXPECT_EQ(Read(tables.data, 16),
              merge ? std::vector<int32_t>({-1, -1, 1,  -1, -1, 2,  -1, 3,
                                            -1, -1, -1, -1, -1, -1, -1, -1})
                    : plan);
    EXPECT_EQ(Read(c.plan.data, 16), plan);
    EXPECT_EQ(Read(token.data, 1)[0], 0);
  }
  EXPECT_EQ(c.mail->device_status, 0);
  EXPECT_EQ(Read(c.gpu.control, 1)[0].stalls, 0);
}

// A miss that does not arrive is masked in the tables, not in the plan, and
// latches the pool; the hits and the misses that arrived stay.
TEST_F(MoeCacheGpuTest, WaitPlanMasksAMissThatDoesNotArrive) {
  for (bool merge : {false, true}) {
    SCOPED_TRACE(merge);
    Cache c;
    ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4, 16384));
    ASSERT_NO_FATAL_FAILURE(c.PinAll());
    c.mail->stale_poll_limit = 16;
    Buffer<int32_t> tables;
    ASSERT_NO_FATAL_FAILURE(tables.Allocate(16));
    const int32_t first[] = {1, 2}, second[] = {2, 5};
    c.ids.Upload(first, 2);
    ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr),
              cudaSuccess);
    ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
    // Expert 5 rings a host that is not there.
    c.ids.Upload(second, 2);
    ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr,
                         /*token=*/nullptr, /*inline_fills=*/false),
              cudaSuccess);
    const std::vector<int32_t> plan = {-1, -1, 1,  -1, -1, -1, -1, -1,
                                       -1, -1, -1, -1, -1, 2,  -1, -1};
    ASSERT_EQ(Read(c.plan.data, 16), plan);
    ASSERT_EQ(LaunchWaitPlan(c.gpu, 0, c.plan.data, tables.data, merge,
                             nullptr),
              cudaSuccess);
    EXPECT_EQ(Read(tables.data, 16),
              std::vector<int32_t>({-1, -1, 1,  -1, -1, -1, -1, -1,
                                    -1, -1, -1, -1, -1, -1, -1, -1}));
    EXPECT_EQ(Read(c.plan.data, 16), plan);
    EXPECT_EQ(c.mail->device_status, (2u << 8) | kHostDead);
    EXPECT_EQ(c.mail->request_seq, 1);
  }
}

TEST_F(MoeCacheGpuTest, PlanMatchesHostReferenceAsCapturedGraph) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(64, 64, 8));
  ASSERT_NO_FATAL_FAILURE(c.PinAll());
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(LaunchPlan(c.gpu, 1, c.ids.data, 8, 4, c.plan.data, stream),
            cudaSuccess);
  ASSERT_EQ(LaunchFill(c.gpu, stream), cudaSuccess);
  ASSERT_EQ(LaunchWait(c.gpu, 1, c.plan.data + 64, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  std::mt19937 rng(191);
  for (int i = 0; i < 512; ++i) {
    int32_t route[32];
    for (auto& e : route) e = rng() % 64;
    c.ids.Upload(route, 32);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(c.Reference(1, route, 8, 4));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(c.Compare());
  }
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(MoeCacheGpuTest, DetachAttachMatchHostReference) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(16, 12, 4));
  const int32_t route[] = {0, 2, 1, 3};
  c.ids.Upload(route, 4);
  uint8_t* borrowed = c.arena.data + 8 * c.cpu.slot_stride;
  // A region change is allowed only before any consumer of the old region.
  ASSERT_EQ(LaunchInit(c.gpu, nullptr), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(c.PinAll());
  ASSERT_EQ(LaunchSetRegions(c.gpu, c.arena.data, 8, borrowed, 4, true, nullptr,
                             kMaxFills), cudaSuccess);
  DetachRange(c.cpu, 8, 12);
  c.cpu.control->base[1] = borrowed;
  c.cpu.control->slots[0] = 8;
  c.cpu.control->slots[1] = 4;
  c.cpu.control->borrow = 1;
  for (int i = 0; i < 2; ++i) {
    AttachRange(c.cpu, 8, 12);
    ASSERT_NO_FATAL_FAILURE(c.Reference(0, route, 1, 4));
    ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 4, c.plan.data, nullptr),
              cudaSuccess);
    ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(c.Compare());
    EXPECT_EQ(c.cpu.slot_of[0], 8);
    ASSERT_EQ(LaunchDetach(c.gpu, 8, 12, nullptr), cudaSuccess);
    DetachRange(c.cpu, 8, 12);
    c.cpu.control->borrow = 0;
    ASSERT_NO_FATAL_FAILURE(c.Compare());
    ASSERT_EQ(LaunchSetRegions(c.gpu, c.arena.data, 8, borrowed, 4, true, nullptr,
                               kMaxFills), cudaSuccess);
    c.cpu.control->borrow = 1;
  }
}

TEST_F(MoeCacheGpuTest, FillCopiesFromMappedHostAndPublishesReady) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4, 16384));
  ASSERT_EQ(LaunchPublishHost(c.gpu, 3, c.source, nullptr), cudaSuccess);
  const int32_t id = 3;
  c.ids.Upload(&id, 1);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 1, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
  ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr), cudaSuccess);
  ASSERT_EQ(LaunchMerge(c.gpu, c.plan.data, nullptr), cudaSuccess);
  EXPECT_EQ(Read(c.plan.data, 16)[3], 0);
  EXPECT_EQ(Read(c.plan.data, 16)[11], -1);
  EXPECT_EQ(Read(c.gpu.ready, 1)[0], ReadyWord(1, 3, kReady));
  const auto bytes = Read(c.arena.data, 16384);
  EXPECT_EQ(std::memcmp(c.record, bytes.data(), bytes.size()), 0);
  EXPECT_EQ(c.mail->request_seq, 0);
  EXPECT_EQ(Read(c.gpu.fill_arrivals, 8), std::vector<uint32_t>(8, 0u));
}

// Striped inline fill across 1..64 CTAs: per-miss split keeps the first
// inline_fill_max mapped fills, copies every stripe, resets per-slot arrival
// counters before publishing, and handles slot reuse across rounds.
TEST_F(MoeCacheGpuTest, FillStripesAcrossCtasAndResetsArrivals) {
  for (const int stride : {4096, 131072}) {
    for (const int fill_ctas : {1, 4, 16, 64}) {
      SCOPED_TRACE(testing::Message()
                   << "stride=" << stride << " fill_ctas=" << fill_ctas);
      Cache c;
      ASSERT_NO_FATAL_FAILURE(c.Create(8, 4, 4, stride));
      EXPECT_EQ(LaunchFill(c.gpu, nullptr, 0), cudaErrorInvalidValue);
      EXPECT_EQ(LaunchFill(c.gpu, nullptr, kMaxFillCtas + 1),
                cudaErrorInvalidValue);
      ASSERT_EQ(LaunchSetRegions(c.gpu, c.arena.data, 4, nullptr, 0, false,
                                 nullptr, /*inline_fill_max=*/2),
                cudaSuccess);
      // Pin keys 1, 3, 5; leave key 2 unmapped.
      for (int k : {1, 3, 5}) {
        ASSERT_EQ(LaunchPublishHost(c.gpu, k, c.source, nullptr), cudaSuccess);
      }
      const std::vector<uint8_t> sentinel_a(4 * stride, 0xa5);
      c.arena.Upload(sentinel_a.data(), sentinel_a.size());
      const int32_t round1[] = {5, 2, 3, 1};
      c.ids.Upload(round1, 4);
      ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 4, c.plan.data, nullptr),
                cudaSuccess);
      ASSERT_EQ(LaunchFill(c.gpu, nullptr, fill_ctas), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      // Keys 1 (slot 0) and 3 (slot 2) filled inline; 2 (slot 1) and 5 (slot 3)
      // went to the host.
      auto ctrl = Read(c.gpu.control, 1);
      EXPECT_EQ(ctrl[0].inline_count, 2);
      EXPECT_EQ(ctrl[0].inline_fills, 2u);
      ASSERT_EQ(c.mail->request_seq, 1u);
      ASSERT_EQ(c.mail->count, 2u);
      EXPECT_EQ(c.mail->fills[0].key, 2);
      EXPECT_EQ(c.mail->fills[1].key, 5);
      EXPECT_EQ(Read(c.gpu.fill_arrivals, 4), std::vector<uint32_t>(4, 0u));
      const auto ready1 = Read(c.gpu.ready, 4);
      EXPECT_EQ(ready1[0], ReadyWord(1, 1, kReady));
      EXPECT_EQ(ready1[1], ReadyWord(2, 2, kPending));
      EXPECT_EQ(ready1[2], ReadyWord(3, 3, kReady));
      EXPECT_EQ(ready1[3], ReadyWord(4, 5, kPending));
      const auto arena1 = Read(c.arena.data, 4 * stride);
      for (int s : {0, 2}) {
        EXPECT_EQ(std::memcmp(c.record, arena1.data() + s * stride, stride), 0)
            << "slot " << s;
      }
      for (int s : {1, 3}) {
        EXPECT_EQ(std::memcmp(sentinel_a.data(),
                              arena1.data() + s * stride, stride),
                  0)
            << "slot " << s;
      }

      // Publish the host fills, then evict and refill all 4 slots inline to
      // verify arrival counters were cleanly reset before reuse.
      ASSERT_EQ(LaunchPublish(c.gpu, c.mail->fills[0], nullptr), cudaSuccess);
      ASSERT_EQ(LaunchPublish(c.gpu, c.mail->fills[1], nullptr), cudaSuccess);
      ASSERT_EQ(LaunchSetRegions(c.gpu, c.arena.data, 4, nullptr, 0, false,
                                 nullptr, /*inline_fill_max=*/4),
                cudaSuccess);
      for (int k : {0, 4, 6, 7}) {
        ASSERT_EQ(LaunchPublishHost(c.gpu, k, c.source, nullptr), cudaSuccess);
      }
      const std::vector<uint8_t> sentinel_b(4 * stride, 0x5a);
      c.arena.Upload(sentinel_b.data(), sentinel_b.size());
      const int32_t round2[] = {7, 6, 4, 0};
      c.ids.Upload(round2, 4);
      ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 4, c.plan.data, nullptr),
                cudaSuccess);
      ASSERT_EQ(LaunchFill(c.gpu, nullptr, fill_ctas), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      ctrl = Read(c.gpu.control, 1);
      EXPECT_EQ(ctrl[0].inline_count, 4);
      EXPECT_EQ(ctrl[0].inline_fills, 6u);
      EXPECT_EQ(c.mail->request_seq, 1u);
      EXPECT_EQ(Read(c.gpu.fill_arrivals, 4), std::vector<uint32_t>(4, 0u));
      const auto ready2 = Read(c.gpu.ready, 4);
      for (int s = 0; s < 4; ++s) {
        EXPECT_EQ(GetState(ready2[s]), kReady) << s;
      }
      const auto arena2 = Read(c.arena.data, 4 * stride);
      for (int s = 0; s < 4; ++s) {
        EXPECT_EQ(std::memcmp(c.record, arena2.data() + s * stride, stride), 0)
            << "round 2 slot " << s;
      }
    }
  }
}

// A plan that is told that no fill kernel follows keeps nothing for one, in
// a pool whose limit and directory would let it copy every miss itself.
TEST_F(MoeCacheGpuTest, PlanWithoutInlineFillsRingsTheHost) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4, 16384));
  ASSERT_NO_FATAL_FAILURE(c.PinAll());
  const int32_t route[] = {3, 5};
  c.ids.Upload(route, 2);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr,
                       /*token=*/nullptr, /*inline_fills=*/false),
            cudaSuccess);
  // Harmless if launched anyway: there is nothing for it to copy.
  ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].inline_fill_max, kMaxFills);
  EXPECT_EQ(control[0].fill_count, 2);
  EXPECT_EQ(control[0].inline_count, 0);
  EXPECT_EQ(control[0].inline_fills, 0);
  EXPECT_EQ(control[0].doorbells, 1);
  EXPECT_EQ(control[0].bypassed_doorbells, 0);
  ASSERT_EQ(c.mail->request_seq, 1);
  ASSERT_EQ(c.mail->count, 2);
  EXPECT_EQ(c.mail->flags, 0u);  // The request of a decode step.
  EXPECT_EQ(c.mail->fills[0].key, 3);
  EXPECT_EQ(c.mail->fills[1].key, 5);
  EXPECT_EQ(Read(c.gpu.ready, 2),
            std::vector<uint64_t>({ReadyWord(1, 3, kPending),
                                   ReadyWord(2, 5, kPending)}));
  EXPECT_EQ(Read(c.plan.data, 16),
            std::vector<int32_t>({-1, -1, -1, -1, -1, -1, -1, -1,
                                  -1, -1, -1, 0, -1, 1, -1, -1}));

  // The host serves them; a plan with inline fills then copies its own.
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  {
    HostFillServer server(c.gpu, c.mail, c.arena.data, device,
                          [&c](int) { return c.record; });
    ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    server.Stop();
    EXPECT_TRUE(server.ok());
    EXPECT_EQ(server.requests(), 1);
    EXPECT_EQ(server.fills(), 2);
  }
  EXPECT_EQ(c.mail->device_status, 0);
  EXPECT_EQ(Read(c.gpu.ready, 2),
            std::vector<uint64_t>({ReadyWord(1, 3, kReady),
                                   ReadyWord(2, 5, kReady)}));
  const auto bytes = Read(c.arena.data + 16384, 16384);
  EXPECT_EQ(std::memcmp(c.record, bytes.data(), bytes.size()), 0);
  const int32_t next[] = {6, 7};
  c.ids.Upload(next, 2);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
  ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr), cudaSuccess);
  control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].inline_count, 2);
  EXPECT_EQ(control[0].inline_fills, 2);
  EXPECT_EQ(control[0].doorbells, 1);
  EXPECT_EQ(c.mail->request_seq, 1);
  EXPECT_EQ(c.mail->device_status, 0);
}

// The plan and the wait write a streamed plugin's ordering token themselves,
// also when they fail.
TEST_F(MoeCacheGpuTest, PlanWaitAndBankPlanWriteTheToken) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4, 16384));
  ASSERT_NO_FATAL_FAILURE(c.PinAll());
  Buffer<int32_t> token;
  ASSERT_NO_FATAL_FAILURE(token.Allocate(2));
  const int32_t junk[] = {0x5a5a5a5a, 0x77777777};
  const auto stain = [&] { token.Upload(junk, 2); };
  // Only the first word is the token; the second is never written.
  const auto expect_written = [&](const char* what) {
    EXPECT_EQ(Read(token.data, 2), std::vector<int32_t>({0, 0x77777777}))
        << what;
  };
  const int32_t route[] = {1, 2};
  c.ids.Upload(route, 2);

  stain();
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr,
                       token.data),
            cudaSuccess);
  expect_written("plan");
  ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
  stain();
  ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr, token.data),
            cudaSuccess);
  expect_written("wait");
  EXPECT_EQ(Read(c.plan.data + 8, 8),
            std::vector<int32_t>({-1, 0, 1, -1, -1, -1, -1, -1}));
  EXPECT_EQ(c.mail->device_status, 0);

  std::vector<int32_t> many(12);
  for (int i = 0; i < 12; ++i) many[i] = i % 8;
  c.ids.Upload(many.data(), 12);
  stain();
  ASSERT_EQ(LaunchBankPlan(c.gpu, 0, c.ids.data, 12, 1, nullptr, token.data),
            cudaSuccess);
  expect_written("bank plan");

  // A route outside the layer fails the plan and latches the pool. The token
  // is written all the same, by this plan and by every later launch.
  const int32_t bad[] = {1, 8};
  c.ids.Upload(bad, 2);
  stain();
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr,
                       token.data),
            cudaSuccess);
  expect_written("failed plan");
  EXPECT_EQ(Read(c.plan.data, 16), std::vector<int32_t>(16, -1));
  EXPECT_EQ(c.mail->device_status, kProtocol);
  stain();
  ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr, token.data),
            cudaSuccess);
  expect_written("wait after failure");
  stain();
  ASSERT_EQ(LaunchBankPlan(c.gpu, 0, c.ids.data, 12, 1, nullptr, token.data),
            cudaSuccess);
  expect_written("bank plan after failure");
}

TEST_F(MoeCacheGpuTest, PublishCasIgnoresStaleRequest) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4));
  const int32_t id = 3;
  c.ids.Upload(&id, 1);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 1, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(c.mail->request_seq, 1);
  ASSERT_EQ(c.mail->count, 1);
  const Fill f = c.mail->fills[0];
  ASSERT_EQ(f.key, id);
  ASSERT_EQ(f.slot, 0);
  ASSERT_EQ(LaunchPublish(c.gpu, {id, 0, ReadyWord(0, id, kPending)}, nullptr),
            cudaSuccess);
  EXPECT_EQ(Read(c.gpu.ready, 1)[0], ReadyWord(1, id, kPending));
  ASSERT_EQ(LaunchPublish(c.gpu, f, nullptr), cudaSuccess);
  EXPECT_EQ(Read(c.gpu.ready, 1)[0], ReadyWord(1, id, kReady));
}

TEST_F(MoeCacheGpuTest, PushCopiesFromMappedHostAndIgnoresStale) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4, 16384));
  const int32_t id = 3;
  c.ids.Upload(&id, 1);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 1, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(c.mail->request_seq, 1);
  ASSERT_EQ(c.mail->count, 1);
  const Fill f = c.mail->fills[0];
  ASSERT_EQ(f.key, id);
  ASSERT_EQ(f.slot, 0);

  // A stale push must neither overwrite device bytes nor publish READY.
  uint8_t* alt_host = nullptr;
  uint8_t* alt_dev = nullptr;
  ASSERT_EQ(cudaHostAlloc(reinterpret_cast<void**>(&alt_host), 16384,
                          cudaHostAllocMapped),
            cudaSuccess);
  ASSERT_EQ(cudaHostGetDevicePointer(reinterpret_cast<void**>(&alt_dev),
                                     alt_host, 0),
            cudaSuccess);
  std::memset(alt_host, 0xA5, 16384);
  ASSERT_EQ(
      LaunchPush(c.gpu, {id, 0, ReadyWord(0, id, kPending)}, alt_dev, nullptr),
      cudaSuccess);
  EXPECT_EQ(Read(c.gpu.ready, 1)[0], ReadyWord(1, id, kPending));

  // The matching push copies every byte from mapped host memory and publishes.
  ASSERT_EQ(LaunchPush(c.gpu, f, c.source, nullptr), cudaSuccess);
  EXPECT_EQ(Read(c.gpu.ready, 1)[0], ReadyWord(1, id, kReady));
  const auto bytes = Read(c.arena.data, 16384);
  EXPECT_EQ(std::memcmp(c.record, bytes.data(), bytes.size()), 0);

  // A stale push after READY must leave the published slot untouched.
  ASSERT_EQ(LaunchPush(c.gpu, f, alt_dev, nullptr), cudaSuccess);
  EXPECT_EQ(Read(c.gpu.ready, 1)[0], ReadyWord(1, id, kReady));
  const auto after = Read(c.arena.data, 16384);
  EXPECT_EQ(std::memcmp(c.record, after.data(), after.size()), 0);
  EXPECT_EQ(cudaFreeHost(alt_host), cudaSuccess);
}

TEST_F(MoeCacheGpuTest, PendingAndSelectedSlotsAreNeverVictims) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(4, 3, 2));
  const int32_t first[] = {0, 1, 2}, second[] = {3, 1};
  c.ids.Upload(first, 3);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 3, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(c.mail->count, 3);
  ASSERT_EQ(LaunchPublish(c.gpu, c.mail->fills[1], nullptr), cudaSuccess);
  ASSERT_EQ(LaunchPublish(c.gpu, c.mail->fills[2], nullptr), cudaSuccess);
  c.ids.Upload(second, 2);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr),
            cudaSuccess);
  EXPECT_EQ(Read(c.gpu.key_of, 3), std::vector<int32_t>({0, 1, 3}));
  EXPECT_EQ(Read(c.plan.data, 8),
            std::vector<int32_t>({-1, 1, -1, -1, -1, -1, -1, 2}));
}

TEST_F(MoeCacheGpuTest, WaitIsBoundedAndLatchesStatus) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4));
  c.mail->stale_poll_limit = 16;
  const int32_t id = 1;
  c.ids.Upload(&id, 1);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 1, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr), cudaSuccess);
  EXPECT_EQ(Read(c.plan.data, 16)[9], -1);
  EXPECT_EQ(c.mail->device_status, kHostDead);
  c.mail->host_status = kHostStopped;
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 1, c.plan.data, nullptr),
            cudaSuccess);
  EXPECT_EQ(Read(c.plan.data, 16), std::vector<int32_t>(16, -1));
  EXPECT_EQ(c.mail->device_status, kHostDead);
  EXPECT_EQ(c.mail->request_seq, 1);
}

TEST_F(MoeCacheGpuTest, LatchedStatusEndsOtherWaitsAtOnce) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4));
  c.mail->wait_timeout_ticks = 5000;
  const int32_t route[] = {1, 3};
  c.ids.Upload(route, 2);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 2, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(c.mail->count, 2);
  const Fill f0 = c.mail->fills[0];
  const Fill f1 = c.mail->fills[1];
  ASSERT_EQ(f0.key, 1);
  ASSERT_EQ(f1.key, 3);
  // Make the first miss's ready word carry the wrong key so its waiter latches
  // kProtocol at once; the host publishes neither fill and keeps ticking.
  const uint64_t bad_word = ReadyWord(1, 0, kPending);
  ASSERT_EQ(cudaMemcpy(c.gpu.ready + f0.slot, &bad_word, sizeof(bad_word),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  TestService service(c.mail, device, [](const std::atomic<bool>&) {});
  ASSERT_EQ(service.status(), cudaSuccess);
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  const auto elapsed = std::chrono::steady_clock::now() - t0;
  service.Stop();
  EXPECT_LT(elapsed, std::chrono::milliseconds(200));
  const auto plan = Read(c.plan.data, 16);
  EXPECT_EQ(plan[8 + 1], -1);
  EXPECT_EQ(plan[8 + 3], -1);
  const uint32_t expected_status =
      (static_cast<uint32_t>(f0.slot) << 8) | kProtocol;
  EXPECT_EQ(c.mail->device_status, expected_status);
  EXPECT_EQ(Read(c.gpu.control, 1)[0].device_status, expected_status);
}

// Fails, naming the first 32-bit word of [begin, end) of the control block in
// which the device and the host differ, if there is one.
void ExpectSameControlWords(const uint8_t* reference, const uint8_t* actual,
                            size_t begin, size_t end) {
  for (size_t at = begin; at < end; at += sizeof(uint32_t)) {
    uint32_t host = 0;
    uint32_t device = 0;
    std::memcpy(&host, reference + at, sizeof(host));
    std::memcpy(&device, actual + at, sizeof(device));
    if (host != device) {
      ADD_FAILURE() << "Control word at offset " << at << ": the device has "
                    << device << ", the host " << host;
      return;
    }
  }
}

// The pool on the device and the host's, bit for bit, after a batch: the
// control words, every array, the fills and the tables. Not the telemetry of
// waits (stalls, stall_ticks): a wait that finds a record still on its way
// counts a stall, and the host's planner does not wait.
void ExpectSamePool(const Cache& c) {
  const auto actual = Read(c.storage.data, c.bytes);
  const auto* reference = reinterpret_cast<const uint8_t*>(c.host.data());
  ExpectSameControlWords(reference, actual.data(), 0,
                         offsetof(Control, stalls));
  ExpectSameControlWords(reference, actual.data(),
                         offsetof(Control, bank_hits),
                         offsetof(Control, bank_hits) + sizeof(uint64_t));
  const size_t start = sizeof(Control);
  if (std::memcmp(reference + start, actual.data() + start, c.bytes - start)) {
    const auto first = std::mismatch(actual.begin() + start, actual.end(),
                                     reference + start);
    FAIL() << "First differing cache byte: " << first.first - actual.begin();
  }
}

// What the device does with the fills of a wave, on the host's pool: they go
// to the host with one doorbell, if there are any.
int SendOnHost(const Cache& c, Fill* fills) {
  const int count = SendBankFills(c.cpu, fills);
  if (count) {
    ++c.cpu.control->doorbells;
    ++c.cpu.control->request_seq;
  }
  return count;
}

// A cold batch of seven experts in a bank of four slots: four waves of two,
// in the two halves of the bank in turn, as the host plans them.
TEST_F(MoeCacheGpuTest, BankPlanAlternatesTheHalvesOfANarrowBank) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 6, 4));
  ASSERT_EQ(Waves(8, 4), 4);
  const int32_t route[] = {4, 2, 6, 7, 5, 2, 4, 3, 7, 1, 1, 5};
  c.ids.Upload(route, 12);
  Buffer<int32_t> plan;
  ASSERT_NO_FATAL_FAILURE(plan.Allocate(16));
  const std::vector<int32_t> junk(16, 0x5a5a5a5a);
  plan.Upload(junk.data(), 16);
  ASSERT_EQ(LaunchBankPlan(c.gpu, 1, c.ids.data, 12, 1, nullptr,
                           /*token=*/nullptr, plan.data),
            cudaSuccess);
  // The plan output of a prefetch, which a batch does not use, is zeroed.
  EXPECT_EQ(Read(plan.data, 16), std::vector<int32_t>(16, 0));
  std::fill_n(c.cpu.wave_tables, 5 * 8, -1);
  ASSERT_EQ(PlanBank(c.cpu, 1, route, 12, c.cpu.wave_tables), 4);
  Fill expected[kMaxFills];
  for (int w = 0; w < 4; ++w) {
    SCOPED_TRACE(w);
    if (w > 0) {
      ASSERT_EQ(LaunchBankPost(c.gpu, 1, w, nullptr), cudaSuccess);
      PostBankWave(c.cpu, 1, w);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const int count = SendOnHost(c, expected);
    ASSERT_EQ(count, w == 3 ? 1 : 2);
    EXPECT_EQ(c.mail->request_seq, w + 1);
    ASSERT_EQ(c.mail->count, count);
    EXPECT_EQ(c.mail->flags, kRequestBank);
    ASSERT_NO_FATAL_FAILURE(ExpectSamePool(c));
    const auto tables = Read(c.gpu.wave_tables, 5 * 8);
    for (int e = 0; e < 8; ++e) {
      EXPECT_EQ(tables[e], -1) << e;  // No hits in a cold pool.
      // Experts 1..7 in pairs; odd waves in the second half of the bank.
      const bool selected = e > 0 && (e - 1) / 2 == w;
      EXPECT_EQ(tables[(1 + w) * 8 + e],
                selected ? (w & 1 ? 2 : 0) + (e - 1) % 2 : -1)
          << e;
    }
    for (int i = 0; i < count; ++i) {
      const auto fill = c.mail->fills[i];
      EXPECT_EQ(fill.key, 8 + 1 + 2 * w + i);
      EXPECT_EQ(fill.slot, (w & 1 ? 2 : 0) + i);
      EXPECT_EQ(fill.ready_word, expected[i].ready_word);
      ASSERT_EQ(LaunchPublish(c.gpu, fill, nullptr), cudaSuccess);
      c.cpu.ready[fill.slot] = Published(fill.ready_word);
    }
    ASSERT_EQ(LaunchWait(c.gpu, 1, c.gpu.wave_tables + (1 + w) * 8, nullptr),
              cudaSuccess);
  }
  ASSERT_NO_FATAL_FAILURE(ExpectSamePool(c));
  // No decayed frequency or clock changed. Each slot of the bank holds the
  // last expert that a wave put there: 5 and 6, then 7 and (from wave 1) 4.
  EXPECT_EQ(Read(c.gpu.clock, 3), std::vector<int64_t>(3, 0));
  EXPECT_EQ(Read(c.gpu.crf, 24), std::vector<float>(24, 0));
  EXPECT_EQ(Read(c.gpu.key_of, 4), std::vector<int32_t>({13, 14, 15, 12}));
  EXPECT_EQ(c.mail->device_status, 0);
  const auto control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].bank_fills, 7);
  EXPECT_EQ(control[0].bank_hits, 0);
  EXPECT_EQ(control[0].doorbells, 4);
  // A wave outside the batch is not a launch.
  EXPECT_EQ(LaunchBankPost(c.gpu, 1, 0, nullptr), cudaErrorInvalidValue);
  EXPECT_EQ(LaunchBankPost(c.gpu, 1, 4, nullptr), cudaErrorInvalidValue);
}

// A batch reuses the records that the pool holds: they are its hits, without
// a request, and decode steps find the pool as they left it.
TEST_F(MoeCacheGpuTest, BankPlanReusesReadyRecordsAndDetachesNothing) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 16, 8, 16384));
  ASSERT_NO_FATAL_FAILURE(c.PinAll());
  ASSERT_EQ(Waves(8, 8), 1);
  // Decode loads experts 1, 2 and 3 of layer 1, inline.
  const int32_t decode[] = {1, 2, 3};
  c.ids.Upload(decode, 3);
  ASSERT_EQ(LaunchPlan(c.gpu, 1, c.ids.data, 1, 3, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchFill(c.gpu, nullptr), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(c.Reference(1, decode, 1, 3));
  ASSERT_NO_FATAL_FAILURE(c.Compare());

  // A batch over experts 2..6: two hits, three misses in one wave.
  std::vector<int32_t> route(20);
  for (int i = 0; i < 20; ++i) route[i] = 2 + i % 5;
  c.ids.Upload(route.data(), 20);
  ASSERT_EQ(LaunchBankPlan(c.gpu, 1, c.ids.data, 10, 2, nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::fill_n(c.cpu.wave_tables, 2 * 8, -1);
  ASSERT_EQ(PlanBank(c.cpu, 1, route.data(), 20, c.cpu.wave_tables), 1);
  Fill expected[kMaxFills];
  ASSERT_EQ(SendOnHost(c, expected), 3);
  ASSERT_NO_FATAL_FAILURE(ExpectSamePool(c));
  EXPECT_EQ(Read(c.gpu.wave_tables, 16),
            std::vector<int32_t>({-1, -1, 1, 2, -1, -1, -1, -1,
                                  -1, -1, -1, -1, 3, 4, 5, -1}));
  ASSERT_EQ(c.mail->request_seq, 1);
  ASSERT_EQ(c.mail->count, 3);
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  {
    HostFillServer server(c.gpu, c.mail, c.arena.data, device,
                          [&c](int) { return c.record; });
    ASSERT_EQ(LaunchWait(c.gpu, 1, c.gpu.wave_tables + 8, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    server.Stop();
    EXPECT_TRUE(server.ok());
    EXPECT_EQ(server.fills(), 3);
  }
  for (int i = 0; i < 3; ++i) {
    c.cpu.ready[expected[i].slot] = Published(expected[i].ready_word);
  }
  auto control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].bank_hits, 2);
  EXPECT_EQ(control[0].bank_fills, 3);
  EXPECT_EQ(control[0].n_filled, 6);
  EXPECT_EQ(control[0].evictions, 0);
  // The wait of each of the three misses may have found its record still on
  // its way: a stall each, at most.
  EXPECT_LE(control[0].stalls, 3u);

  // The same batch again is all hits: no request.
  ASSERT_EQ(LaunchBankPlan(c.gpu, 1, c.ids.data, 10, 2, nullptr), cudaSuccess);
  ASSERT_EQ(LaunchWait(c.gpu, 1, c.gpu.wave_tables + 8, nullptr), cudaSuccess);
  std::fill_n(c.cpu.wave_tables, 2 * 8, -1);
  ASSERT_EQ(PlanBank(c.cpu, 1, route.data(), 20, c.cpu.wave_tables), 1);
  ASSERT_EQ(SendOnHost(c, expected), 0);
  ASSERT_NO_FATAL_FAILURE(ExpectSamePool(c));
  EXPECT_EQ(Read(c.gpu.wave_tables, 16),
            std::vector<int32_t>({-1, -1, 1, 2, 3, 4, 5, -1,
                                  -1, -1, -1, -1, -1, -1, -1, -1}));
  EXPECT_EQ(c.mail->request_seq, 1);
  control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].bank_hits, 7);
  EXPECT_EQ(control[0].bank_fills, 3);

  // Decode finds its three records where it left them: three hits.
  c.ids.Upload(decode, 3);
  ASSERT_EQ(LaunchPlan(c.gpu, 1, c.ids.data, 1, 3, c.plan.data, nullptr),
            cudaSuccess);
  EXPECT_EQ(Read(c.plan.data, 16),
            std::vector<int32_t>({-1, 0, 1, 2, -1, -1, -1, -1,
                                  -1, -1, -1, -1, -1, -1, -1, -1}));
  control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].cache_hits, 3);
  EXPECT_EQ(control[0].cache_misses, 3);
  EXPECT_EQ(c.mail->request_seq, 1);
  EXPECT_EQ(c.mail->device_status, 0);
}

// A batch needs a bank of two slots for a layer of several experts, and a
// bad route latches the pool with every table empty.
TEST_F(MoeCacheGpuTest, BankPlanRejectsAOneSlotBankAndLatchesABadRoute) {
  Cache narrow;
  ASSERT_NO_FATAL_FAILURE(narrow.Create(8, 6, 1));
  EXPECT_EQ(LaunchBankPlan(narrow.gpu, 0, narrow.ids.data, 12, 1, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LaunchBankPost(narrow.gpu, 0, 1, nullptr), cudaErrorInvalidValue);

  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 6, 4));
  std::vector<int32_t> route(12, 3);
  route[7] = 8;
  c.ids.Upload(route.data(), 12);
  ASSERT_EQ(LaunchBankPlan(c.gpu, 0, c.ids.data, 12, 1, nullptr), cudaSuccess);
  EXPECT_EQ(Read(c.gpu.wave_tables, 5 * 8), std::vector<int32_t>(40, -1));
  EXPECT_EQ(c.mail->device_status, kProtocol);
  EXPECT_EQ(c.mail->request_seq, 0);
  EXPECT_EQ(Read(c.gpu.control, 1)[0].fill_count, 0);
}

}  // namespace
}  // namespace litert::nvidia::moe_cache::test
