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

TEST_F(MoeCacheGpuTest, BankPlanWavesCoverEveryUsedExpertOnce) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 6, 3));
  const int32_t route[] = {4, 2, 6, 7, 5, 2, 4, 3, 7, 1, 1, 5};
  c.ids.Upload(route, 12);
  ASSERT_EQ(LaunchBankPlan(c.gpu, 1, c.ids.data, 12, 1, nullptr), cudaSuccess);
  const auto waves = Read(c.gpu.wave_tables, 3 * 8);
  for (int w = 0; w < 3; ++w) {
    SCOPED_TRACE(w);
    if (w > 0) {
      ASSERT_EQ(LaunchBankPost(c.gpu, 1, w, nullptr), cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(c.mail->request_seq, w + 1);
    ASSERT_EQ(c.mail->count, w == 2 ? 1 : 3);
    for (int e = 0; e < 8; ++e) {
      const bool selected = e > 0 && (e - 1) / 3 == w;
      EXPECT_EQ(waves[w * 8 + e], selected ? 3 + (e - 1) % 3 : -1) << e;
    }
    for (int i = 0; i < c.mail->count; ++i) {
      const auto fill = c.mail->fills[i];
      EXPECT_EQ(fill.key, 8 + 1 + 3 * w + i);
      EXPECT_EQ(fill.slot, 3 + i);
      ASSERT_EQ(LaunchPublish(c.gpu, fill, nullptr), cudaSuccess);
    }
    ASSERT_EQ(LaunchWait(c.gpu, 1, c.gpu.wave_tables + w * 8, nullptr),
              cudaSuccess);
  }
  EXPECT_EQ(Read(c.gpu.clock, 3), std::vector<int64_t>(3, 0));
  EXPECT_EQ(Read(c.gpu.crf, 24), std::vector<float>(24, 0));
  ASSERT_EQ(LaunchPlan(c.gpu, 1, c.ids.data, 1, 1, c.plan.data, nullptr),
            cudaSuccess);
  EXPECT_EQ(Read(c.gpu.slot_of + 8 + 4, 1)[0], 3);
  EXPECT_EQ(c.mail->device_status, 0);
}

}  // namespace
}  // namespace litert::nvidia::moe_cache::test
