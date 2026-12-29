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

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_budget.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_cache.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"
#include "litert/vendors/nvidia/trtllm/lut_moe.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/memory_availability.h"
#include "weight_loader/streaming/testing/direct_io_probe.h"
#include "weight_loader/streaming/testing/fake_expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/weight_file_range.h"

namespace litert::nvidia {
namespace {

using std::chrono::microseconds;
using std::chrono::milliseconds;
using std::chrono::steady_clock;
using weight_loader::streaming::ExpertRecordLayout;
using weight_loader::streaming::ExpertRecordSource;
using weight_loader::streaming::IoExecutor;
using weight_loader::streaming::stream_testing::FakeExpertRecordSource;
using weight_loader::streaming::stream_testing::MakeSyntheticExpertRecord;

constexpr uint64_t kSeed = 0xCAFEBABE12345678ull;

template <typename T>
T Must(Expected<T> value_or) {
  EXPECT_TRUE(value_or.HasValue())
      << (value_or.HasValue() ? "" : value_or.Error().Message());
  return std::move(value_or.Value());
}

template <typename Pred>
bool WaitUntil(Pred&& pred, milliseconds timeout = milliseconds(5000)) {
  const auto deadline = steady_clock::now() + timeout;
  while (steady_clock::now() < deadline) {
    if (pred()) return true;
    std::this_thread::sleep_for(microseconds(200));
  }
  return pred();
}

MoeStreamSession::GroupSpec MakeSpec(uint32_t buffer_id, uint32_t experts,
                                     int32_t window,
                                     uint32_t record_alignment = 4096) {
  MoeStreamSession::GroupSpec spec;
  spec.external_buffer_id = buffer_id;
  spec.window = window;
  spec.layout = ExpertRecordLayout::Canonical(
      experts, /*ffw_dim=*/64, /*latent_dim=*/64, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f, record_alignment);
  spec.bank_length = spec.layout.bank_bytes();
  return spec;
}

TEST(MoeStreamSessionGpuTest, PromotesHostRingToDeviceRing) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  auto session_or = MoeStreamSession::Create(
      cfg, factory, CreateCudaMoeStreamDeviceBackend());
  ASSERT_TRUE(session_or.HasValue()) << session_or.Error().Message();
  auto session = *session_or;

  const auto spec = MakeSpec(/*buffer_id=*/1, /*experts=*/16, /*window=*/4);
  auto handle_or = session->AttachGroup(spec);
  ASSERT_TRUE(handle_or.HasValue()) << handle_or.Error().Message();
  auto handle = *handle_or;
  ASSERT_TRUE(handle.has_device_ring());
  ASSERT_NE(handle.device_ring(), nullptr);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
    }
    return true;
  }));

  // Copy back every device slot and compare byte-for-byte against the bank.
  std::vector<uint8_t> device_copy(spec.layout.record_stride);
  for (int k = 0; k < 4; ++k) {
    const uint8_t* dev_slot =
        handle.device_ring() + size_t{static_cast<uint32_t>(k)} * spec.layout.record_stride;
    ASSERT_EQ(cudaMemcpy(device_copy.data(), dev_slot,
                         spec.layout.record_stride, cudaMemcpyDeviceToHost),
              cudaSuccess);
    const auto expected = MakeSyntheticExpertRecord(spec.layout, kSeed, k);
    EXPECT_EQ(device_copy, expected) << "slot=" << k;
  }

  // Trigger a doorbell changing slot 1 -> expert 13 and verify device copy.
  MoeStreamStoreRelaxedI32(&mb->want_id[1], 13);
  MOE_STREAM_FENCE();
  MoeStreamStoreReleaseU32(&mb->request_seq, 1u);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireI32(&mb->device_id[1]) == 13;
  }));
  const uint8_t* dev_slot1 = handle.device_ring() + spec.layout.record_stride;
  ASSERT_EQ(cudaMemcpy(device_copy.data(), dev_slot1, spec.layout.record_stride,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(device_copy, MakeSyntheticExpertRecord(spec.layout, kSeed, 13));
}

TEST(MoeStreamSessionGpuTest, DeviceRingSlotsHonorRecordAlignment) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateCudaMoeStreamDeviceBackend()));

  uint32_t id = 10;
  for (const uint32_t alignment : {4096u, 16384u, 65536u}) {
    const auto spec = MakeSpec(id++, /*experts=*/8, /*window=*/4, alignment);
    auto handle_or = session->AttachGroup(spec);
    ASSERT_TRUE(handle_or.HasValue())
        << "alignment=" << alignment << ": " << handle_or.Error().Message();
    auto handle = *handle_or;
    ASSERT_TRUE(handle.has_device_ring());

    const uintptr_t host_base = reinterpret_cast<uintptr_t>(handle.host_ring());
    const uintptr_t dev_host_base =
        reinterpret_cast<uintptr_t>(handle.device_host_ring());
    const uintptr_t dev_base =
        reinterpret_cast<uintptr_t>(handle.device_ring());
    for (int k = 0; k < spec.window; ++k) {
      const size_t off =
          size_t{static_cast<uint32_t>(k)} * spec.layout.record_stride;
      EXPECT_EQ((host_base + off) % alignment, 0u);
      EXPECT_EQ((dev_host_base + off) % alignment, 0u);
      EXPECT_EQ((dev_base + off) % alignment, 0u);
    }
  }
}

TEST(MoeStreamSessionGpuTest, HostRingOnlyWhenDeviceBudgetIsZero) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.device_cache_bytes = 0;
  cfg.io_threads = 2;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateCudaMoeStreamDeviceBackend()));

  const auto spec = MakeSpec(/*buffer_id=*/20, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  EXPECT_FALSE(handle.has_device_ring());
  EXPECT_EQ(handle.device_ring(), nullptr);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->host_id[k]) != k) return false;
    }
    return true;
  }));
  for (int k = 0; k < 4; ++k) {
    EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[k]), -1);
  }
  const auto metrics = session->SnapshotMetrics();
  EXPECT_EQ(metrics.device_bytes, 0);
  EXPECT_EQ(metrics.h2d_copies, 0);
  EXPECT_EQ(metrics.pinned_host_bytes,
            static_cast<int64_t>(spec.window * spec.layout.record_stride));
}

TEST(MoeStreamSessionGpuTest, CalibratesStalePollLimit) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 1;
  cfg.heartbeat_period_us = 1000;
  cfg.enable_calibration = true;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateCudaMoeStreamDeviceBackend()));

  const auto spec = MakeSpec(/*buffer_id=*/30, /*experts=*/8, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(session->WaitForCalibrationForTest(milliseconds(5000)));
  EXPECT_TRUE(session->calibration_ran());
  EXPECT_GT(session->last_calibration_polls(), 0u);

  const uint32_t limit = session->calibrated_stale_poll_limit();
  EXPECT_GE(limit, 1u << 12);
  EXPECT_LE(limit, 1u << 26);
  EXPECT_EQ(MoeStreamLoadAcquireU32(&handle.host_mailbox()->stale_poll_limit),
            limit);
}

TEST(MoeStreamSessionGpuTest, CreateDestroy20TimesReturnsDeviceMemory) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };
  // Use a non-trivial ring size (4 MiB per iteration -> 80 MiB over 20 rounds)
  // so any leak exceeds the 32 MiB threshold immediately.
  MoeStreamSession::GroupSpec spec;
  spec.external_buffer_id = 40;
  spec.window = 64;
  spec.layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/128, /*ffw_dim=*/256, /*latent_dim=*/256,
      /*weight_bits=*/4, /*zero_point_offset=*/8.0f,
      /*record_alignment=*/65536);
  spec.bank_length = spec.layout.bank_bytes();

  auto run_once = [&] {
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    auto session_or = MoeStreamSession::Create(
        cfg, factory, CreateCudaMoeStreamDeviceBackend());
    ASSERT_TRUE(session_or.HasValue()) << session_or.Error().Message();
    auto session = *session_or;
    auto handle_or = session->AttachGroup(spec);
    ASSERT_TRUE(handle_or.HasValue()) << handle_or.Error().Message();
    auto handle = *handle_or;
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitUntil([&] {
      return MoeStreamLoadAcquireI32(&mb->device_id[0]) == 0 &&
             MoeStreamLoadAcquireI32(&mb->device_id[spec.window - 1]) ==
                 spec.window - 1;
    }));
  };

  // Warm up CUDA context once before recording baseline free memory.
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  run_once();

  size_t free_before = 0;
  size_t total_bytes = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_before, &total_bytes), cudaSuccess);

  for (int i = 0; i < 20; ++i) {
    run_once();
  }

  size_t free_after = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_after, &total_bytes), cudaSuccess);
  const size_t loss = free_before > free_after ? (free_before - free_after) : 0;
  EXPECT_LE(loss, size_t{32} * 1024 * 1024)
      << "free_before=" << free_before << " free_after=" << free_after;
}

// The events that tell the end of a copy are reused: many copies, one after
// the other, create no more events than copies were ever in flight at once.
TEST(MoeStreamSessionGpuTest, EventsArePooled) {
  constexpr int kWindow = 4;
  constexpr int kMoreCopies = 40;
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  // The calibration takes an event of its own; without it every event is
  // that of a copy.
  cfg.enable_calibration = false;
  auto backend = CreateCudaMoeStreamDeviceBackend();
  ASSERT_NE(backend, nullptr);
  const MoeStreamDeviceBackend* raw_backend = backend.get();
  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  const auto spec = MakeSpec(/*buffer_id=*/50, /*experts=*/64, kWindow);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < kWindow; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
    }
    return true;
  }));
  // One record after the other, each on the device before the next is asked
  // for.
  uint32_t seq = 0;
  for (int i = 0; i < kMoreCopies; ++i) {
    const int slot = i % kWindow;
    const int32_t expert = kWindow + i;
    MoeStreamStoreRelaxedI32(&mb->want_id[slot], expert);
    MOE_STREAM_FENCE();
    MoeStreamStoreReleaseU32(&mb->request_seq, ++seq);
    ASSERT_TRUE(WaitUntil([&] {
      return MoeStreamLoadAcquireI32(&mb->device_id[slot]) == expert;
    })) << "copy " << i;
  }
  ASSERT_TRUE(WaitUntil([&] {
    return session->SnapshotMetrics().h2d_copies == kWindow + kMoreCopies;
  }));

  const MoeStreamDeviceBackendStats stats = raw_backend->DebugStats();
  EXPECT_EQ(stats.copies_started, static_cast<uint64_t>(kWindow + kMoreCopies));
  // The initial window may be in flight at once; after it, one copy is.
  EXPECT_GE(stats.peak_copies_in_flight, 1u);
  EXPECT_LE(stats.peak_copies_in_flight, static_cast<uint64_t>(kWindow));
  EXPECT_GE(stats.events_created, 1u);
  EXPECT_LE(stats.events_created, stats.peak_copies_in_flight);
  // Nothing is in flight now: every event that was created is kept.
  EXPECT_EQ(stats.events_pooled, stats.events_created);
  EXPECT_TRUE(session->CheckStatus().HasValue());

  // Stopping destroys them with the stream.
  session->Stop();
  const MoeStreamDeviceBackendStats stopped = raw_backend->DebugStats();
  EXPECT_EQ(stopped.events_pooled, 0u);
  EXPECT_EQ(stopped.events_created, stats.events_created);
}

// The device ready table of a group on a device: the backend has the kernel
// that publishes to it, the copies of the window that the group is attached
// with are published in it, and a copy is published for the request that it
// was made for and for no other.
TEST(MoeStreamSessionGpuTest, ReadyTableIsPublishedOnTheDevice) {
  constexpr int kWindow = 4;
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto backend = CreateCudaMoeStreamDeviceBackend();
  ASSERT_NE(backend, nullptr);
  const MoeStreamDeviceBackend* raw_backend = backend.get();
  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  // The kernel was loaded, and did on this device what it is for.
  ASSERT_TRUE(raw_backend->SupportsReadyTable());
  ASSERT_TRUE(session->debug_options().vram_ready_table)
      << "LITERT_NVIDIA_MOE_STREAM_VRAM_READY_TABLE=0 in the environment";
  const auto spec = MakeSpec(/*buffer_id=*/60, /*experts=*/64, kWindow);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  uint64_t* ready = handle.device_ready();
  ASSERT_NE(ready, nullptr);

  const auto table = [&] {
    std::vector<uint64_t> words(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS);
    EXPECT_EQ(cudaMemcpy(words.data(), ready, words.size() * sizeof(uint64_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return words;
  };
  const auto wait_for_device = [&](int slot, int32_t expert) {
    return WaitUntil([&] {
      return MoeStreamLoadAcquireI32(
                 &handle.host_mailbox()->device_id[slot]) == expert;
    });
  };

  // The mailbox is told of a copy after its publication ran: once it says
  // that the window is on the device, the table says so too, each record in
  // the slot of its index, for request 0.
  for (int k = 0; k < kWindow; ++k) {
    ASSERT_TRUE(wait_for_device(k, k)) << k;
  }
  std::vector<uint64_t> words = table();
  for (uint32_t s = 0; s < words.size(); ++s) {
    const uint64_t expected =
        s < kWindow ? MoeStreamReadyPack(0u, static_cast<int32_t>(s), s + 1u)
                    : MoeStreamReadyPack(0u, -1, 0u);
    EXPECT_EQ(words[s], expected) << "slot " << s;
  }
  EXPECT_EQ(raw_backend->DebugStats().ready_publishes, uint64_t{kWindow});

  // A post as a kernel makes it: the word of slot 1 becomes that of request
  // 1 for expert 13, then the wanted id and the doorbell. The copy of 13 is
  // published for that request.
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  const uint64_t posted = MoeStreamReadyPack(1u, 13, 0u);
  ASSERT_EQ(cudaMemcpy(ready + 1, &posted, sizeof(posted),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  MoeStreamStoreRelaxedI32(&mb->want_id[1], 13);
  MOE_STREAM_FENCE();
  MoeStreamStoreReleaseU32(&mb->request_seq, 1u);
  ASSERT_TRUE(wait_for_device(1, 13));
  words = table();
  EXPECT_EQ(words[1], MoeStreamReadyPack(1u, 13, 2u));
  EXPECT_EQ(words[0], MoeStreamReadyPack(0u, 0, 1u));
  EXPECT_EQ(raw_backend->DebugStats().ready_publishes, uint64_t{kWindow} + 1u);

  // A copy whose request is not the one of the word changes nothing in the
  // table: here the word of slot 2 says request 9, and the copy of expert 20
  // is made for request 2. The mailbox is told as ever.
  const uint64_t other = MoeStreamReadyPack(9u, 20, 0u);
  ASSERT_EQ(cudaMemcpy(ready + 2, &other, sizeof(other),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  MoeStreamStoreRelaxedI32(&mb->want_id[2], 20);
  MOE_STREAM_FENCE();
  MoeStreamStoreReleaseU32(&mb->request_seq, 2u);
  ASSERT_TRUE(wait_for_device(2, 20));
  words = table();
  EXPECT_EQ(words[2], other);
  EXPECT_EQ(words[1], MoeStreamReadyPack(1u, 13, 2u));
  EXPECT_EQ(raw_backend->DebugStats().ready_publishes, uint64_t{kWindow} + 2u);
  EXPECT_TRUE(session->CheckStatus().HasValue());

  // Without the switch the group has no table and nothing is published.
  MoeStreamSessionConfig off = cfg;
  off.debug.vram_ready_table = false;
  auto backend_off = CreateCudaMoeStreamDeviceBackend();
  ASSERT_NE(backend_off, nullptr);
  const MoeStreamDeviceBackend* raw_off = backend_off.get();
  auto session_off =
      Must(MoeStreamSession::Create(off, factory, std::move(backend_off)));
  if (!session_off->debug_options().vram_ready_table) {
    auto handle_off = Must(session_off->AttachGroup(spec));
    EXPECT_EQ(handle_off.device_ready(), nullptr);
    ASSERT_TRUE(WaitUntil([&] {
      return session_off->SnapshotMetrics().h2d_copies == kWindow;
    }));
    EXPECT_EQ(raw_off->DebugStats().ready_publishes, 0u);
  }
}

// --- LUT MoE cache group GPU tests (Phase C4 / G-C6) -------------------------

namespace streaming = weight_loader::streaming;
using streaming::DirectIoMode;
using streaming::LutMoeRecordLayout;
using streaming::MemoryAvailability;
using streaming::RecordGeometry;

struct DeviceBuffer {
  void* ptr = nullptr;
  size_t bytes = 0;

  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) : bytes(n) {
    if (n > 0) {
      EXPECT_EQ(cudaMalloc(&ptr, n), cudaSuccess);
    }
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) static_cast<void>(cudaFree(ptr));
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

struct CudaStreamGuard {
  cudaStream_t stream = nullptr;
  CudaStreamGuard() {
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
  }
  ~CudaStreamGuard() {
    if (stream != nullptr) static_cast<void>(cudaStreamDestroy(stream));
  }
};

struct CudaEventGuard {
  cudaEvent_t ev = nullptr;
  CudaEventGuard() {
    EXPECT_EQ(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming),
              cudaSuccess);
  }
  ~CudaEventGuard() {
    if (ev != nullptr) static_cast<void>(cudaEventDestroy(ev));
  }
};

uint32_t Mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

std::vector<uint8_t> MakeLutBankBytes(const LutMoeRecordLayout& layout,
                                      uint32_t seed) {
  std::vector<uint8_t> bank(layout.bank_bytes(), 0);
  streaming::SerializeLutMoeBankHeader(layout, bank.data());
  if (layout.has_tensor_scales()) {
    std::vector<float> scales(2 * layout.num_experts);
    for (uint32_t i = 0; i < scales.size(); ++i) {
      const uint32_t m = Mix32(seed ^ (i * 0x9e3779b9u));
      scales[i] = 0.25f + static_cast<float>(m & 15u) * 0.0625f;
    }
    std::memcpy(bank.data() + layout.tensor_scales_offset, scales.data(),
                scales.size() * sizeof(float));
  }
  const bool ue8m0 = layout.scale_format == streaming::kLutMoeScaleFormatUe8m0;
  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    uint8_t* rec = bank.data() + layout.record_offset(e);
    const uint32_t eseed = Mix32(seed + e * 2654435761u);
    for (uint64_t i = 0; i < layout.up_codes_bytes(); ++i) {
      rec[layout.up_codes_offset + i] =
          static_cast<uint8_t>(Mix32(eseed + static_cast<uint32_t>(i)) & 0xffu);
    }
    for (uint64_t i = 0; i < layout.down_codes_bytes(); ++i) {
      rec[layout.down_codes_offset + i] = static_cast<uint8_t>(
          Mix32(eseed + 0x100000u + static_cast<uint32_t>(i)) & 0xffu);
    }
    auto make_scale = [&](uint32_t idx) -> uint8_t {
      const uint32_t m = Mix32(eseed + idx);
      if (ue8m0) {
        return static_cast<uint8_t>(122u + (m % 9u));  // [122, 130], valid BF16
      }
      // Valid positive E4M3 normal scales (exponent 4..8, never NaN 0x7f).
      return static_cast<uint8_t>(0x20u + (m % 0x20u));
    };
    for (uint64_t i = 0; i < layout.up_scales_bytes(); ++i) {
      rec[layout.up_scales_offset + i] =
          make_scale(0x200000u + static_cast<uint32_t>(i));
    }
    for (uint64_t i = 0; i < layout.down_scales_bytes(); ++i) {
      rec[layout.down_scales_offset + i] =
          make_scale(0x300000u + static_cast<uint32_t>(i));
    }
  }
  return bank;
}

std::vector<float> MakeInputActivation(int rows, int model_dim, uint32_t seed) {
  std::vector<float> x(static_cast<size_t>(rows) * model_dim);
  for (size_t i = 0; i < x.size(); ++i) {
    const uint32_t m = Mix32(seed + static_cast<uint32_t>(i));
    x[i] = (static_cast<float>(static_cast<int32_t>(m % 33u) - 16)) * 0.0625f;
  }
  return x;
}

LiteRtNvidiaLutMoeShape MakeLutShape(const LutMoeRecordLayout& layout, int rows,
                                     int top_k) {
  LiteRtNvidiaLutMoeShape shape{};
  shape.rows = rows;
  shape.top_k = top_k;
  shape.experts = static_cast<int32_t>(layout.num_experts);
  shape.model_dim = static_cast<int32_t>(layout.model_dim);
  shape.hidden_dim = static_cast<int32_t>(layout.hidden_dim);
  shape.activation_fn = static_cast<int32_t>(layout.activation);
  shape.activation_limit = layout.activation_limit;
  return shape;
}

LiteRtNvidiaLutTables MakeTablesForLayout(const LutMoeRecordLayout& layout) {
  return lut::MakeLutTables(
      static_cast<lut::LutCodeFormat>(layout.code_format),
      static_cast<lut::LutScaleFormat>(layout.scale_format));
}

// Runs the contiguous resident GPU kernel over `bank` for comparison.
std::vector<float> ComputeResidentGpuOutput(const LutMoeRecordLayout& layout,
                                            const std::vector<uint8_t>& bank,
                                            int rows, int top_k,
                                            const std::vector<float>& x,
                                            const std::vector<int32_t>& ids,
                                            const std::vector<float>& weights,
                                            cudaStream_t stream) {
  const uint64_t records_bytes =
      uint64_t{layout.num_experts} * layout.record_stride;
  DeviceBuffer arena_dev(records_bytes);
  EXPECT_EQ(cudaMemcpyAsync(arena_dev.ptr, bank.data() + layout.header_bytes,
                            records_bytes, cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  DeviceBuffer scales_dev(layout.has_tensor_scales()
                              ? 2 * layout.num_experts * sizeof(float)
                              : 0);
  if (layout.has_tensor_scales()) {
    EXPECT_EQ(cudaMemcpyAsync(scales_dev.ptr,
                              bank.data() + layout.tensor_scales_offset,
                              scales_dev.bytes, cudaMemcpyHostToDevice, stream),
              cudaSuccess);
  }
  DeviceBuffer x_dev(x.size() * sizeof(float));
  DeviceBuffer ids_dev(ids.size() * sizeof(int32_t));
  DeviceBuffer w_dev(weights.size() * sizeof(float));
  DeviceBuffer out_dev(static_cast<size_t>(rows) * layout.model_dim *
                       sizeof(float));
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, rows, top_k);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  EXPECT_EQ(cudaMemcpyAsync(x_dev.ptr, x.data(), x_dev.bytes,
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpyAsync(ids_dev.ptr, ids.data(), ids_dev.bytes,
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpyAsync(w_dev.ptr, weights.data(), w_dev.bytes,
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  LiteRtNvidiaLutMoeWeights wdesc{};
  const uint8_t* base = arena_dev.as<uint8_t>();
  wdesc.up_codes = base + layout.up_codes_offset;
  wdesc.up_scales = base + layout.up_scales_offset;
  wdesc.down_codes = base + layout.down_codes_offset;
  wdesc.down_scales = base + layout.down_scales_offset;
  wdesc.expert_stride = layout.record_stride;
  wdesc.up_tensor_scale =
      layout.has_tensor_scales() ? scales_dev.as<float>() : nullptr;
  wdesc.down_tensor_scale =
      layout.has_tensor_scales()
          ? scales_dev.as<float>() + layout.num_experts
          : nullptr;
  wdesc.code_bits = static_cast<int32_t>(layout.code_bits());
  wdesc.block = static_cast<int32_t>(layout.block);
  const LiteRtNvidiaLutTables tables = MakeTablesForLayout(layout);
  EXPECT_EQ(LiteRtNvidiaLaunchLutMoe(
                &shape, &wdesc, &tables, x_dev.ptr, kLiteRtNvidiaLutFloat32,
                ids_dev.as<int32_t>(), w_dev.as<float>(), out_dev.ptr,
                kLiteRtNvidiaLutFloat32, ws_dev.ptr, stream),
            cudaSuccess);
  std::vector<float> out(static_cast<size_t>(rows) * layout.model_dim);
  EXPECT_EQ(cudaMemcpyAsync(out.data(), out_dev.ptr, out_dev.bytes,
                            cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  return out;
}

LiteRtNvidiaLutMoeSlotArena MakeSlotArena(
    const MoeStreamSession::CacheGroupHandle& handle, int layer) {
  const LutMoeRecordLayout layout = handle.layout();
  const moe_cache::View v = handle.view();
  LiteRtNvidiaLutMoeSlotArena arena{};
  arena.base = v.control->base;
  arena.slots = v.control->slots;
  arena.slot_stride = layout.record_stride;
  arena.up_codes = layout.up_codes_offset;
  arena.up_scales = layout.up_scales_offset;
  arena.down_codes = layout.down_codes_offset;
  arena.down_scales = layout.down_scales_offset;
  if (layout.has_tensor_scales()) {
    const float* scales = handle.device_tensor_scales(layer);
    arena.up_tensor_scale = scales;
    arena.down_tensor_scale = scales + layout.num_experts;
  }
  arena.code_bits = static_cast<int32_t>(layout.code_bits());
  arena.block = static_cast<int32_t>(layout.block);
  return arena;
}

// Runs one streamed GPU step (cache mode for rows <= 8, bank/wave mode for
// rows > 8) and returns the FP32 output [rows * model_dim].
std::vector<float> RunStreamedStep(
    const MoeStreamSession::CacheGroupHandle& handle, int layer, int rows,
    int top_k, const std::vector<float>& x, const std::vector<int32_t>& ids,
    const std::vector<float>& weights, cudaStream_t main_stream,
    cudaStream_t fill_stream, cudaEvent_t plan_ready, cudaEvent_t fills_done,
    int32_t* plan_dev, void* ws_dev) {
  const LutMoeRecordLayout layout = handle.layout();
  const moe_cache::View v = handle.view();
  const int experts = static_cast<int>(layout.num_experts);
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, rows, top_k);
  const LiteRtNvidiaLutMoeSlotArena arena = MakeSlotArena(handle, layer);
  const LiteRtNvidiaLutTables tables = MakeTablesForLayout(layout);

  DeviceBuffer x_dev(x.size() * sizeof(float));
  DeviceBuffer ids_dev(ids.size() * sizeof(int32_t));
  DeviceBuffer w_dev(weights.size() * sizeof(float));
  DeviceBuffer out_dev(static_cast<size_t>(rows) * layout.model_dim *
                       sizeof(float));
  EXPECT_EQ(cudaMemcpyAsync(x_dev.ptr, x.data(), x_dev.bytes,
                            cudaMemcpyHostToDevice, main_stream),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpyAsync(ids_dev.ptr, ids.data(), ids_dev.bytes,
                            cudaMemcpyHostToDevice, main_stream),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpyAsync(w_dev.ptr, weights.data(), w_dev.bytes,
                            cudaMemcpyHostToDevice, main_stream),
            cudaSuccess);

  if (rows <= moe_cache::kCacheRows) {
    EXPECT_EQ(moe_cache::LaunchPlan(v, layer, ids_dev.as<int32_t>(), rows,
                                    top_k, plan_dev, main_stream),
              cudaSuccess);
    EXPECT_EQ(cudaEventRecord(plan_ready, main_stream), cudaSuccess);
    EXPECT_EQ(cudaStreamWaitEvent(fill_stream, plan_ready, 0), cudaSuccess);
    EXPECT_EQ(moe_cache::LaunchFill(v, fill_stream), cudaSuccess);
    EXPECT_EQ(cudaEventRecord(fills_done, fill_stream), cudaSuccess);

    EXPECT_EQ(LiteRtNvidiaLaunchLutMoePass(
                  &shape, &arena, &tables, x_dev.ptr, kLiteRtNvidiaLutFloat32,
                  ids_dev.as<int32_t>(), w_dev.as<float>(), plan_dev, ws_dev,
                  main_stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamWaitEvent(main_stream, fills_done, 0), cudaSuccess);
    EXPECT_EQ(moe_cache::LaunchWait(v, layer, plan_dev + experts, main_stream),
              cudaSuccess);
    EXPECT_EQ(LiteRtNvidiaLaunchLutMoePass(
                  &shape, &arena, &tables, x_dev.ptr, kLiteRtNvidiaLutFloat32,
                  ids_dev.as<int32_t>(), w_dev.as<float>(), plan_dev + experts,
                  ws_dev, main_stream),
              cudaSuccess);
    EXPECT_EQ(LiteRtNvidiaLaunchLutMoeCombine(
                  &shape, ids_dev.as<int32_t>(), plan_dev, 2, ws_dev,
                  out_dev.ptr, kLiteRtNvidiaLutFloat32, main_stream),
              cudaSuccess);
  } else {
    // As the stream plugin: the hits (table 0) at once, then for each wave
    // its wait, the post of the next wave, and its pass.
    const int waves = moe_cache::Waves(experts, v.bank_width);
    EXPECT_EQ(moe_cache::LaunchBankPlan(v, layer, ids_dev.as<int32_t>(), rows,
                                        top_k, main_stream),
              cudaSuccess);
    EXPECT_EQ(LiteRtNvidiaLaunchLutMoePass(
                  &shape, &arena, &tables, x_dev.ptr, kLiteRtNvidiaLutFloat32,
                  ids_dev.as<int32_t>(), w_dev.as<float>(), v.wave_tables,
                  ws_dev, main_stream),
              cudaSuccess);
    for (int w = 0; w < waves; ++w) {
      int32_t* wave_table =
          v.wave_tables + static_cast<size_t>(1 + w) * experts;
      EXPECT_EQ(moe_cache::LaunchWait(v, layer, wave_table, main_stream),
                cudaSuccess);
      if (w + 1 < waves) {
        EXPECT_EQ(moe_cache::LaunchBankPost(v, layer, w + 1, main_stream),
                  cudaSuccess);
      }
      EXPECT_EQ(LiteRtNvidiaLaunchLutMoePass(
                    &shape, &arena, &tables, x_dev.ptr, kLiteRtNvidiaLutFloat32,
                    ids_dev.as<int32_t>(), w_dev.as<float>(), wave_table,
                    ws_dev, main_stream),
                cudaSuccess);
    }
    EXPECT_EQ(LiteRtNvidiaLaunchLutMoeCombine(
                  &shape, ids_dev.as<int32_t>(), v.wave_tables, 1 + waves,
                  ws_dev, out_dev.ptr, kLiteRtNvidiaLutFloat32, main_stream),
              cudaSuccess);
  }

  // M16: synchronize the compute stream before any pageable D2H copy so the
  // calling thread never holds the CUDA driver lock while LaunchWait spins.
  EXPECT_EQ(cudaStreamSynchronize(main_stream), cudaSuccess);
  std::vector<float> out(static_cast<size_t>(rows) * layout.model_dim);
  EXPECT_EQ(cudaMemcpy(out.data(), out_dev.ptr, out_dev.bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return out;
}

MoeStreamSession::CacheSourceFactory MakeMemoryCacheFactory(
    std::shared_ptr<std::unordered_map<uint32_t, std::vector<uint8_t>>> banks) {
  return [banks](uint32_t id, const RecordGeometry& geometry, uint64_t,
                 IoExecutor* executor, DirectIoMode)
             -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto it = banks->find(id);
    if (it == banks->end()) {
      return Error(kLiteRtStatusErrorNotFound, "Missing synthetic bank");
    }
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(geometry, it->second,
                                                 executor));
  };
}

void DumpCacheFailureDiagnostics(
    const char* label, MoeStreamSession* session,
    const MoeStreamSession::CacheGroupHandle* handle) {
  std::fprintf(stderr, "=== [CACHE_GPU_DIAG:%s] ===\n", label);
  if (session == nullptr) {
    std::fprintf(stderr, "  session=nullptr\n");
    std::fflush(stderr);
    return;
  }
  const auto status = session->CheckStatus();
  std::fprintf(stderr, "  CheckStatus: ok=%d msg=%s\n",
               status.HasValue() ? 1 : 0,
               status.HasValue() ? "OK" : status.Error().Message().c_str());

  if (handle != nullptr && static_cast<bool>(*handle)) {
    const moe_cache::Mailbox* mb = handle->host_mailbox();
    const moe_cache::View v = handle->view();
    uint32_t mb_req = 0;
    uint32_t mb_served = 0;
    uint32_t mb_count = 0;
    uint32_t mb_dev_st = 0;
    uint32_t mb_host_st = 0;
    uint32_t mb_hb = 0;
    if (mb != nullptr) {
      mb_req = MoeStreamLoadAcquireU32(&mb->request_seq);
      mb_served = MoeStreamLoadAcquireU32(&mb->served_seq);
      mb_count = MoeStreamLoadAcquireU32(&mb->count);
      mb_dev_st = MoeStreamLoadAcquireU32(&mb->device_status);
      mb_host_st = MoeStreamLoadAcquireU32(&mb->host_status);
      mb_hb = MoeStreamLoadAcquireU32(&mb->heartbeat);
      std::fprintf(stderr,
                   "  mailbox: request_seq=%u served_seq=%u count=%u "
                   "device_status=0x%08x(err=%u,slot=%u) "
                   "host_status=0x%08x(err=%u) heartbeat=%u\n",
                   mb_req, mb_served, mb_count, mb_dev_st, mb_dev_st & 0xffu,
                   mb_dev_st >> 8, mb_host_st, mb_host_st & 0xffu, mb_hb);
    }

    moe_cache::Control ctrl{};
    const cudaError_t ctrl_err =
        cudaMemcpy(&ctrl, v.control, sizeof(ctrl), cudaMemcpyDeviceToHost);
    if (ctrl_err == cudaSuccess) {
      std::fprintf(
          stderr,
          "  control: request_seq=%u seq=%u "
          "device_status=0x%08x(err=%u,slot=%u) doorbells=%" PRIu64
          " stalls=%" PRIu64 " stall_ticks=%" PRIu64
          " fill_count=%d inline_count=%d n_filled=%d bank_active=%d\n",
          ctrl.request_seq, ctrl.seq, ctrl.device_status,
          ctrl.device_status & 0xffu, ctrl.device_status >> 8, ctrl.doorbells,
          ctrl.stalls, ctrl.stall_ticks, ctrl.fill_count, ctrl.inline_count,
          ctrl.n_filled, ctrl.bank_active);
    } else {
      std::fprintf(stderr, "  control: cudaMemcpy failed: %s\n",
                   cudaGetErrorString(ctrl_err));
      static_cast<void>(cudaGetLastError());
    }

    std::vector<uint64_t> ready_words(static_cast<size_t>(v.num_slots), 0u);
    const cudaError_t ready_err = cudaMemcpy(
        ready_words.data(), v.ready, ready_words.size() * sizeof(uint64_t),
        cudaMemcpyDeviceToHost);
    if (ready_err != cudaSuccess) {
      std::fprintf(stderr, "  ready: cudaMemcpy failed: %s\n",
                   cudaGetErrorString(ready_err));
      static_cast<void>(cudaGetLastError());
    }
    if (mb != nullptr && mb_count > 0u) {
      const uint32_t show = std::min<uint32_t>(mb_count, 8u);
      for (uint32_t i = 0; i < show; ++i) {
        const moe_cache::Fill f = mb->fills[i];
        uint64_t rw = 0;
        if (ready_err == cudaSuccess && f.slot >= 0 && f.slot < v.num_slots) {
          rw = ready_words[static_cast<size_t>(f.slot)];
        }
        std::fprintf(
            stderr,
            "  mailbox.fill[%u]: key=%d slot=%d expected_ready=0x%016" PRIx64
            " dev_ready=0x%016" PRIx64 "(seq=%u,key=%d,state=%u)\n",
            i, f.key, f.slot, f.ready_word, rw,
            static_cast<unsigned>(rw >> 32), moe_cache::Key(rw),
            static_cast<unsigned>(moe_cache::GetState(rw)));
      }
    } else if (ctrl_err == cudaSuccess && ctrl.fill_count > 0) {
      const int show = std::min<int>(ctrl.fill_count, 8);
      std::vector<moe_cache::Fill> dev_fills(static_cast<size_t>(show));
      if (cudaMemcpy(dev_fills.data(), v.fills,
                     dev_fills.size() * sizeof(moe_cache::Fill),
                     cudaMemcpyDeviceToHost) == cudaSuccess) {
        for (int i = 0; i < show; ++i) {
          const moe_cache::Fill f = dev_fills[static_cast<size_t>(i)];
          uint64_t rw = 0;
          if (ready_err == cudaSuccess && f.slot >= 0 && f.slot < v.num_slots) {
            rw = ready_words[static_cast<size_t>(f.slot)];
          }
          std::fprintf(
              stderr,
              "  dev.fill[%d]: key=%d slot=%d expected_ready=0x%016" PRIx64
              " dev_ready=0x%016" PRIx64 "(seq=%u,key=%d,state=%u)\n",
              i, f.key, f.slot, f.ready_word, rw,
              static_cast<unsigned>(rw >> 32), moe_cache::Key(rw),
              static_cast<unsigned>(moe_cache::GetState(rw)));
        }
      } else {
        static_cast<void>(cudaGetLastError());
      }
    }
  }

  const MoeStreamMetricsSnapshot m = session->SnapshotMetrics();
  std::fprintf(
      stderr,
      "  metrics: hits=%" PRId64 " misses=%" PRId64 " evictions=%" PRId64
      " reads=%" PRId64 " io_wait_us=%" PRId64 " h2d_copies=%" PRId64
      " inline_fills=%" PRId64 " bank_fills=%" PRId64 " doorbells=%" PRId64
      " bypassed=%" PRId64 " stalls=%" PRId64 " stall_us=%" PRId64
      " errors=%" PRId64 " direct_io=%" PRId64 "\n",
      m.cache_hits, m.cache_misses, m.evictions, m.reads, m.io_wait_us,
      m.h2d_copies, m.inline_fills, m.bank_fills, m.doorbells,
      m.bypassed_doorbells, m.stalls, m.stall_us, m.errors, m.direct_io);

  const MoeStreamDeviceBackendStats b = session->backend_stats_for_test();
  std::fprintf(
      stderr,
      "  backend: copies_started=%" PRIu64 " copies_completed=%" PRIu64
      " peak_in_flight=%" PRIu64 " ready_publishes=%" PRIu64
      " max_start_publish_us=%" PRIu64 " max_poll_copy_us=%" PRIu64
      " max_alloc_mapped_us=%" PRIu64 " preloaded=%d self_tested=%d\n",
      b.copies_started, b.copies_completed, b.peak_copies_in_flight,
      b.ready_publishes, b.max_start_publish_us, b.max_poll_copy_us,
      b.max_alloc_mapped_us, b.kernels_preloaded ? 1 : 0,
      b.publish_self_tested ? 1 : 0);

  const auto print_fill = [](const char* tag,
                             const SlowestCacheFillTiming& t) {
    std::fprintf(
        stderr,
        "  %s: seq=%u key=%d slot=%d done=%d total_us=%" PRIu64
        " seen=(hb=%u,us=%" PRIu64 ")"
        " read_done=(ok=%d,hb=%u,us=%" PRIu64 ")"
        " pub_call=(ok=%d,hb=%u,us=%" PRIu64 ")"
        " copy_done=(ok=%d,hb=%u,us=%" PRIu64 ")\n",
        tag, t.request_seq, t.key, t.slot, t.completed ? 1 : 0, t.total_us,
        t.seen_hb, t.seen_us, t.has_read_done ? 1 : 0, t.read_done_hb,
        t.read_done_us, t.has_publish_call ? 1 : 0, t.publish_call_hb,
        t.publish_call_us, t.completed ? 1 : 0, t.copy_done_hb, t.copy_done_us);
  };
  print_fill("slowest_fill", session->slowest_cache_fill_for_test());
  print_fill("latest_fill", session->latest_cache_fill_for_test());

  const auto r = session->cache_ring_stats_for_test();
  std::fprintf(
      stderr,
      "  ring: capacity=%" PRIu64 " in_flight=%" PRIu64 " peak=%" PRIu64
      " acquisitions=%" PRIu64 " failed_acq=%" PRIu64 " releases=%" PRIu64
      "\n",
      r.capacity_bytes, r.bytes_in_flight, r.peak_bytes_in_flight,
      r.acquisitions, r.failed_acquisitions, r.releases);
  std::fflush(stderr);
}

struct CacheFailureDumpGuard {
  const char* label = nullptr;
  MoeStreamSession* session = nullptr;
  const MoeStreamSession::CacheGroupHandle* handle = nullptr;
  bool dumped = false;

  CacheFailureDumpGuard(const char* label_in, MoeStreamSession* session_in,
                        const MoeStreamSession::CacheGroupHandle* handle_in)
      : label(label_in), session(session_in), handle(handle_in) {}

  ~CacheFailureDumpGuard() {
    if (!dumped && ::testing::Test::HasFailure()) {
      dumped = true;
      DumpCacheFailureDiagnostics(label, session, handle);
    }
  }
};

// M14: the CUDA backend calls both preloads and runs its transfer-stream
// publish self-test (matching + stale CAS) at session init before serving.
TEST(CacheGroupGpuTest, PreloadsAndSelfTestsBeforeServing) {
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      /*num_experts=*/64, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);
  auto banks =
      std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
  (*banks)[100] = MakeLutBankBytes(layout, 1001u);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.host_staging_bytes = 0;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto backend = CreateCudaMoeStreamDeviceBackend();
  ASSERT_NE(backend, nullptr);
  const MoeStreamDeviceBackend* raw_backend = backend.get();
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, std::move(backend), MakeMemoryCacheFactory(banks)));

  const MoeStreamDeviceBackendStats stats = raw_backend->DebugStats();
  EXPECT_TRUE(stats.kernels_preloaded);
  EXPECT_TRUE(stats.publish_self_tested);
  EXPECT_TRUE(raw_backend->SupportsReadyTable());

  // Verify the very first cache-group launch (with LaunchWait spinning behind
  // Plan) completes cleanly without lazy-loading deadlock (M14).
  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{100, layout.bank_bytes()}};
  spec.top_k = 2;
  spec.n0 = moe_stream_budget::MinimumSlots(spec.top_k);
  auto handle = Must(session->AttachCacheGroup(spec));
  CacheFailureDumpGuard diag("PreloadsAndSelfTestsBeforeServing", session.get(),
                             &handle);

  CudaStreamGuard main_s, fill_s;
  CudaEventGuard ev_plan, ev_fill;
  DeviceBuffer plan_dev(2 * layout.num_experts * sizeof(int32_t));
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, 1, 2);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  const std::vector<float> x = MakeInputActivation(1, 64, 7u);
  const std::vector<int32_t> ids = {3, 19};
  const std::vector<float> weights = {0.6f, 0.4f};

  const std::vector<float> actual = RunStreamedStep(
      handle, 0, 1, 2, x, ids, weights, main_s.stream, fill_s.stream,
      ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
  const std::vector<float> expected = ComputeResidentGpuOutput(
      layout, (*banks)[100], 1, 2, x, ids, weights, main_s.stream);
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(),
                        actual.size() * sizeof(float)),
            0);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

// M4: across 10,000 consecutive host-push rounds with continuous eviction and
// slot overwrite, every reader seeing READY observes the complete new record.
TEST(CacheGroupGpuTest, HostPushPublishesAfterCopy) {
  constexpr uint32_t kExperts = 128;
  constexpr int kRounds = 10000;
  constexpr int kBatch = 200;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);
  auto banks =
      std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
  (*banks)[200] = MakeLutBankBytes(layout, 2002u);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.host_staging_bytes = 0;  // Ring-only: every miss is an H2D host push.
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateCudaMoeStreamDeviceBackend(),
      MakeMemoryCacheFactory(banks)));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{200, layout.bank_bytes()}};
  spec.top_k = 1;
  spec.n0 = moe_stream_budget::MinimumSlots(1);  // 64 < 128 -> evicts every
                                                 // round once warm.
  spec.inline_fill_max = 0;
  auto handle = Must(session->AttachCacheGroup(spec));
  CacheFailureDumpGuard diag("HostPushPublishesAfterCopy", session.get(),
                             &handle);

  CudaStreamGuard stream;
  const std::vector<float> x = MakeInputActivation(1, 64, 42u);
  const std::vector<float> w = {1.0f};
  // Precompute the resident GPU output for each of the 128 experts.
  std::vector<std::vector<float>> ref(kExperts);
  for (uint32_t e = 0; e < kExperts; ++e) {
    ref[e] = ComputeResidentGpuOutput(
        layout, (*banks)[200], 1, 1, x, {static_cast<int32_t>(e)}, w,
        stream.stream);
  }
  // Sanity: experts produce distinct outputs so stale bytes would fail memcmp.
  ASSERT_NE(std::memcmp(ref[0].data(), ref[64].data(), 64 * sizeof(float)), 0);

  DeviceBuffer x_dev(64 * sizeof(float));
  DeviceBuffer w_dev(sizeof(float));
  DeviceBuffer ids_dev(kBatch * sizeof(int32_t));
  DeviceBuffer plan_dev(2 * kExperts * sizeof(int32_t));
  DeviceBuffer out_dev(kBatch * 64 * sizeof(float));
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, 1, 1);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  ASSERT_EQ(cudaMemcpy(x_dev.ptr, x.data(), x_dev.bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(w_dev.ptr, w.data(), w_dev.bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  const moe_cache::View v = handle.view();
  const LiteRtNvidiaLutMoeSlotArena arena = MakeSlotArena(handle, 0);
  const LiteRtNvidiaLutTables tables = MakeTablesForLayout(layout);
  std::vector<int32_t> batch_ids(kBatch);
  std::vector<float> batch_out(kBatch * 64);

  for (int base = 0; base < kRounds; base += kBatch) {
    for (int i = 0; i < kBatch; ++i) {
      batch_ids[i] = (base + i) % static_cast<int>(kExperts);
    }
    ASSERT_EQ(cudaMemcpyAsync(ids_dev.ptr, batch_ids.data(), ids_dev.bytes,
                              cudaMemcpyHostToDevice, stream.stream),
              cudaSuccess);
    for (int i = 0; i < kBatch; ++i) {
      const int32_t* id_ptr = ids_dev.as<int32_t>() + i;
      float* out_ptr = out_dev.as<float>() + i * 64;
      ASSERT_EQ(moe_cache::LaunchPlan(v, 0, id_ptr, 1, 1, plan_dev.as<int32_t>(),
                                      stream.stream),
                cudaSuccess);
      ASSERT_EQ(moe_cache::LaunchWait(v, 0, plan_dev.as<int32_t>() + kExperts,
                                      stream.stream),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchLutMoePass(
                    &shape, &arena, &tables, x_dev.ptr, kLiteRtNvidiaLutFloat32,
                    id_ptr, w_dev.as<float>(),
                    plan_dev.as<int32_t>() + kExperts, ws_dev.ptr,
                    stream.stream),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchLutMoeCombine(
                    &shape, id_ptr, plan_dev.as<int32_t>(), 2, ws_dev.ptr,
                    out_ptr, kLiteRtNvidiaLutFloat32, stream.stream),
                cudaSuccess);
    }
    // M16: synchronize before pageable D2H so the driver lock is never held
    // behind a spinning LaunchWait kernel.
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(batch_out.data(), out_dev.ptr, out_dev.bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int i = 0; i < kBatch; ++i) {
      const int e = batch_ids[i];
      ASSERT_EQ(std::memcmp(batch_out.data() + i * 64, ref[e].data(),
                            64 * sizeof(float)),
                0)
          << "round=" << (base + i) << " expert=" << e;
    }
  }

  ASSERT_TRUE(session->CheckStatus().HasValue());
  const MoeStreamMetricsSnapshot m = session->SnapshotMetrics();
  EXPECT_EQ(m.doorbells, kRounds);
  EXPECT_EQ(m.cache_misses, kRounds);
  EXPECT_EQ(m.evictions, kRounds - spec.n0);
  EXPECT_EQ(m.errors, 0);
}

// Write-once pinned host tier publishes t1_dir; once warm, steady-state misses
// within inline_fill_max are served by F1 in-graph fills with zero doorbells.
TEST(CacheGroupGpuTest, PinnedPoolServesInlineFillsWithoutDoorbells) {
  constexpr uint32_t kExperts = 80;
  constexpr int kLayers = 2;
  constexpr int kTopK = 4;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);
  auto banks =
      std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
  (*banks)[300] = MakeLutBankBytes(layout, 3001u);
  (*banks)[301] = MakeLutBankBytes(layout, 3002u);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateCudaMoeStreamDeviceBackend(),
      MakeMemoryCacheFactory(banks)));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{300, layout.bank_bytes()}, {301, layout.bank_bytes()}};
  spec.top_k = kTopK;
  spec.n0 = moe_stream_budget::MinimumSlots(kTopK);  // 64 < 160 total keys.
  spec.inline_fill_max = 8;
  // Abundant host RAM -> write-once pinned T1 holds all 160 records.
  spec.memory = MemoryAvailability{128ull << 30, 100ull << 30};
  auto handle = Must(session->AttachCacheGroup(spec));
  CacheFailureDumpGuard diag("PinnedPoolServesInlineFillsWithoutDoorbells",
                             session.get(), &handle);

  CudaStreamGuard main_s, fill_s;
  CudaEventGuard ev_plan, ev_fill;
  DeviceBuffer plan_dev(2 * kExperts * sizeof(int32_t));
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, 1, kTopK);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  const std::vector<float> x = MakeInputActivation(1, 64, 99u);
  const std::vector<float> w = {0.4f, 0.3f, 0.2f, 0.1f};

  // Warm-up: touch every key across both layers so every t1_dir[key] is
  // published before its ready CAS completes.
  for (int l = 0; l < kLayers; ++l) {
    for (uint32_t e = 0; e < kExperts; e += kTopK) {
      std::vector<int32_t> ids = {
          static_cast<int32_t>(e), static_cast<int32_t>(e + 1),
          static_cast<int32_t>(e + 2), static_cast<int32_t>(e + 3)};
      (void)RunStreamedStep(handle, l, 1, kTopK, x, ids, w, main_s.stream,
                            fill_s.stream, ev_plan.ev, ev_fill.ev,
                            plan_dev.as<int32_t>(), ws_dev.ptr);
    }
  }
  ASSERT_TRUE(session->CheckStatus().HasValue());

  // Wait until every key is in T1, all t1_dir entries are published on device,
  // and all warm-up uploads have settled on the transfer thread.
  const moe_cache::View v = handle.view();
  ASSERT_TRUE(WaitUntil([&] {
    const MoeStreamMetricsSnapshot m = session->SnapshotMetrics();
    if (m.reads < kLayers * kExperts ||
        m.h2d_copies + m.inline_fills != m.cache_misses) {
      return false;
    }
    std::vector<uint64_t> dir(kLayers * kExperts, 0);
    if (cudaMemcpy(dir.data(), v.t1_dir, dir.size() * sizeof(uint64_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      return false;
    }
    return std::all_of(dir.begin(), dir.end(),
                       [](uint64_t addr) { return addr != 0; });
  }));
  const MoeStreamMetricsSnapshot before = session->SnapshotMetrics();

  // Steady-state misses: layer 0 experts 0..39 were evicted from the 64-slot
  // T0 by layer 1's 80 experts, so each step has 4 misses <= inline_fill_max.
  for (int step = 0; step < 10; ++step) {
    const int base = step * kTopK;
    const std::vector<int32_t> ids = {base, base + 1, base + 2, base + 3};
    const std::vector<float> actual = RunStreamedStep(
        handle, 0, 1, kTopK, x, ids, w, main_s.stream, fill_s.stream,
        ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
    const std::vector<float> expected = ComputeResidentGpuOutput(
        layout, (*banks)[300], 1, kTopK, x, ids, w, main_s.stream);
    ASSERT_EQ(std::memcmp(actual.data(), expected.data(),
                          actual.size() * sizeof(float)),
              0)
        << "step=" << step;
  }

  const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
  EXPECT_EQ(after.doorbells - before.doorbells, 0);
  EXPECT_EQ(after.bypassed_doorbells - before.bypassed_doorbells, 10);
  EXPECT_EQ(after.inline_fills - before.inline_fills, 40);
  EXPECT_EQ(after.reads - before.reads, 0);
  EXPECT_EQ(after.h2d_copies - before.h2d_copies, 0);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

// Ring-only mode with > 64 MiB of misses in a single doorbell exercises ring
// backpressure and event-gated span reuse without corrupting any record.
TEST(CacheGroupGpuTest, RingSpanIsReusedOnlyAfterUploadEvent) {
  // 557,056 B per record -> 1 granule (2 MiB) in the 64 MiB ring = 32 spans.
  // A single 8-row x top_k=8 launch posts 64 distinct misses (128 MiB of ring
  // spans > 64 MiB capacity), forcing span reuse strictly after upload events.
  constexpr uint32_t kExperts = 96;
  constexpr int kRows = 8;
  constexpr int kTopK = 8;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/256, /*hidden_dim=*/2048,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);
  ASSERT_EQ(layout.record_stride, 557056u);

  auto banks =
      std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
  (*banks)[400] = MakeLutBankBytes(layout, 4001u);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 4;
  cfg.host_staging_bytes = 0;  // Ring-only.
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateCudaMoeStreamDeviceBackend(),
      MakeMemoryCacheFactory(banks)));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{400, layout.bank_bytes()}};
  spec.top_k = kTopK;
  spec.n0 = moe_stream_budget::MinimumSlots(kTopK);  // 128 slots.
  spec.inline_fill_max = 0;
  auto handle = Must(session->AttachCacheGroup(spec));
  CacheFailureDumpGuard diag("RingSpanIsReusedOnlyAfterUploadEvent",
                             session.get(), &handle);

  CudaStreamGuard main_s, fill_s;
  CudaEventGuard ev_plan, ev_fill;
  DeviceBuffer plan_dev(2 * kExperts * sizeof(int32_t));
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, kRows, kTopK);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  const std::vector<float> x = MakeInputActivation(kRows, 256, 77u);
  std::vector<float> w(kRows * kTopK, 0.125f);

  // Batch 1: 64 distinct experts [0..63] in one doorbell (> 32 ring spans).
  // Batch 2: 64 distinct experts [32..95] (32 hits + 32 new misses).
  for (int start : {0, 32}) {
    std::vector<int32_t> ids(kRows * kTopK);
    for (int i = 0; i < kRows * kTopK; ++i) ids[i] = start + i;
    const std::vector<float> actual = RunStreamedStep(
        handle, 0, kRows, kTopK, x, ids, w, main_s.stream, fill_s.stream,
        ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
    const std::vector<float> expected = ComputeResidentGpuOutput(
        layout, (*banks)[400], kRows, kTopK, x, ids, w, main_s.stream);
    ASSERT_EQ(std::memcmp(actual.data(), expected.data(),
                          actual.size() * sizeof(float)),
              0)
        << "start=" << start;
  }

  ASSERT_TRUE(WaitUntil([&] {
    return session->cache_ring_stats_for_test().releases >= kExperts;
  }));
  const auto rstats = session->cache_ring_stats_for_test();
  EXPECT_EQ(rstats.capacity_bytes, 64ull << 20);
  EXPECT_LE(rstats.peak_bytes_in_flight, rstats.capacity_bytes);
  EXPECT_EQ(rstats.acquisitions, kExperts);
  EXPECT_EQ(rstats.releases, kExperts);
  EXPECT_EQ(rstats.bytes_in_flight, 0u);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

// Direct I/O (io_uring where supported) and buffered file reads of the same
// LUT bank produce bit-identical GPU outputs across decode and prefill waves.
TEST(CacheGroupGpuTest, DirectIoBankIsBitIdenticalToBufferedBank) {
  const std::string dir = testing::TempDir();
  const bool direct_io_supported =
      streaming::stream_testing::DirectorySupportsDirectIo(dir);
  if (!direct_io_supported &&
      streaming::stream_testing::RequireDirectIoEnv()) {
    FAIL() << "LITERT_WEIGHT_STREAMING_TEST_REQUIRE_DIRECT_IO=1 set, but "
              "directory does not support O_DIRECT: "
           << dir;
  }

  constexpr uint32_t kExperts = 96;
  constexpr int kTopK = 4;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/128,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  const std::vector<uint8_t> bank = MakeLutBankBytes(layout, 5001u);

  const std::string path = dir + "/gpu_lut_moe_direct_io_bank.bin";
  std::FILE* fp = std::fopen(path.c_str(), "wb");
  ASSERT_NE(fp, nullptr);
  ASSERT_EQ(std::fwrite(bank.data(), 1, bank.size(), fp), bank.size());
  ASSERT_EQ(std::fclose(fp), 0);

  auto run_mode = [&](DirectIoMode mode, const char* label,
                      bool* out_used_uring, int64_t* out_direct_io,
                      int64_t* out_reads) -> std::vector<std::vector<float>> {
    bool used_uring = false;
    auto factory = [path, &used_uring](
                       uint32_t, const RecordGeometry& geometry,
                       uint64_t length, IoExecutor* executor,
                       DirectIoMode dio)
        -> Expected<std::unique_ptr<ExpertRecordSource>> {
      weight_loader::WeightFileRange range;
      range.path = path.c_str();
      range.offset = 0;
      range.length = length;
      streaming::FileSourceOptions opts;
      opts.direct_io = dio;
      opts.executor = executor;
      bool uring_now = false;
      auto src = OpenCacheRecordSource(range, geometry, opts,
                                       /*use_io_uring=*/true, &uring_now);
      if (uring_now) used_uring = true;
      return src;
    };

    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.host_staging_bytes = 0;  // Force storage reads through the ring.
    cfg.enable_calibration = false;
    cfg.prefetch_initial_window = false;
    auto session = Must(MoeStreamSession::Create(
        cfg, {}, CreateCudaMoeStreamDeviceBackend(), factory));

    MoeStreamSession::CacheGroupSpec spec;
    spec.banks = {{500, layout.bank_bytes()}};
    spec.top_k = kTopK;
    // A bank of top_k slots for 96 experts: a batch that misses more than
    // four experts takes them two at a time.
    spec.n0 = moe_stream_budget::MinimumSlots(kTopK);
    spec.direct_io = mode;
    auto handle = Must(session->AttachCacheGroup(spec));
    CacheFailureDumpGuard diag(label, session.get(), &handle);

    CudaStreamGuard main_s, fill_s;
    CudaEventGuard ev_plan, ev_fill;
    DeviceBuffer plan_dev(2 * kExperts * sizeof(int32_t));
    const LiteRtNvidiaLutMoeShape max_shape = MakeLutShape(layout, 12, kTopK);
    DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&max_shape));

    std::vector<std::vector<float>> outputs;
    // 8 decode steps (rows = 1..4) + 1 prefill step (rows = 12, wave mode).
    for (int step = 0; step < 8; ++step) {
      const int rows = (step % 4) + 1;
      const std::vector<float> x = MakeInputActivation(rows, 64, 5100u + step);
      std::vector<int32_t> ids(rows * kTopK);
      std::vector<float> w(rows * kTopK);
      for (int i = 0; i < rows * kTopK; ++i) {
        ids[i] = (step * 7 + i * 5) % static_cast<int>(kExperts);
        w[i] = 0.25f;
      }
      outputs.push_back(RunStreamedStep(
          handle, 0, rows, kTopK, x, ids, w, main_s.stream, fill_s.stream,
          ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr));
    }
    {
      const int rows = 12;
      const std::vector<float> x = MakeInputActivation(rows, 64, 5999u);
      std::vector<int32_t> ids(rows * kTopK);
      std::vector<float> w(rows * kTopK, 0.25f);
      for (int i = 0; i < rows * kTopK; ++i) {
        ids[i] = (i * 3) % static_cast<int>(kExperts);
      }
      outputs.push_back(RunStreamedStep(
          handle, 0, rows, kTopK, x, ids, w, main_s.stream, fill_s.stream,
          ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr));
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
    const MoeStreamMetricsSnapshot m = session->SnapshotMetrics();
    *out_used_uring = used_uring;
    *out_direct_io = m.direct_io;
    *out_reads = m.reads;
    return outputs;
  };

  bool dio_uring = false;
  int64_t dio_flag = 0;
  int64_t dio_reads = 0;
  const DirectIoMode primary_mode =
      direct_io_supported ? DirectIoMode::kRequired : DirectIoMode::kAuto;
  const auto dio_out = run_mode(primary_mode, "DirectIoBank:primary",
                                &dio_uring, &dio_flag, &dio_reads);
  EXPECT_EQ(dio_flag, direct_io_supported ? 1 : 0);
  EXPECT_GT(dio_reads, 0);
  if (const char* req =
          std::getenv("LITERT_WEIGHT_STREAMING_TEST_REQUIRE_IO_URING");
      req != nullptr && std::strcmp(req, "1") == 0) {
    EXPECT_TRUE(dio_uring);
  }

  bool buf_uring = false;
  int64_t buf_flag = 0;
  int64_t buf_reads = 0;
  const auto buf_out = run_mode(DirectIoMode::kOff, "DirectIoBank:buffered",
                                &buf_uring, &buf_flag, &buf_reads);
  EXPECT_EQ(buf_flag, 0);
  EXPECT_GT(buf_reads, 0);

  ASSERT_EQ(dio_out.size(), buf_out.size());
  for (size_t s = 0; s < dio_out.size(); ++s) {
    ASSERT_EQ(dio_out[s].size(), buf_out[s].size());
    EXPECT_EQ(std::memcmp(dio_out[s].data(), buf_out[s].data(),
                          dio_out[s].size() * sizeof(float)),
              0)
        << "step=" << s;
  }
}

// Minimum device cache slots with continuous eviction across two layers stays
// bit-identical to the contiguous resident kernel (including clamped relu^2).
TEST(CacheGroupGpuTest, EvictionAtMinimumSlotsIsBitIdentical) {
  constexpr uint32_t kExperts = 96;
  constexpr int kTopK = 4;
  LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/128,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);
  layout.activation = streaming::kLutMoeActivationReluSquare;
  layout.activation_limit = 16.0f;

  auto banks =
      std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
  (*banks)[600] = MakeLutBankBytes(layout, 6001u);
  (*banks)[601] = MakeLutBankBytes(layout, 6002u);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateCudaMoeStreamDeviceBackend(),
      MakeMemoryCacheFactory(banks)));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{600, layout.bank_bytes()}, {601, layout.bank_bytes()}};
  spec.top_k = kTopK;
  spec.n0 = moe_stream_budget::MinimumSlots(kTopK);  // 64 < 192 total keys.
  // Small LRU host tier (memory-poor policy) exercises both T0 & T1 eviction.
  spec.memory = MemoryAvailability{32ull << 30, 12ull << 30};
  spec.total_bank_bytes = 20ull << 30;
  auto handle = Must(session->AttachCacheGroup(spec));
  CacheFailureDumpGuard diag("EvictionAtMinimumSlotsIsBitIdentical",
                             session.get(), &handle);

  CudaStreamGuard main_s, fill_s;
  CudaEventGuard ev_plan, ev_fill;
  DeviceBuffer plan_dev(2 * kExperts * sizeof(int32_t));
  const LiteRtNvidiaLutMoeShape max_shape = MakeLutShape(layout, 8, kTopK);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&max_shape));

  for (int step = 0; step < 50; ++step) {
    const int layer = step % 2;
    const int rows = (step % 8) + 1;
    const std::vector<float> x = MakeInputActivation(rows, 64, 6100u + step);
    std::vector<int32_t> ids(rows * kTopK);
    std::vector<float> w(rows * kTopK);
    for (int i = 0; i < rows * kTopK; ++i) {
      ids[i] = static_cast<int32_t>(
          Mix32(static_cast<uint32_t>(step * 97 + i * 13)) % kExperts);
      w[i] = 0.125f + 0.0625f * static_cast<float>(i % 4);
    }
    const std::vector<float> actual = RunStreamedStep(
        handle, layer, rows, kTopK, x, ids, w, main_s.stream, fill_s.stream,
        ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
    const std::vector<float> expected = ComputeResidentGpuOutput(
        layout, (*banks)[600 + layer], rows, kTopK, x, ids, w, main_s.stream);
    ASSERT_EQ(std::memcmp(actual.data(), expected.data(),
                          actual.size() * sizeof(float)),
              0)
        << "step=" << step << " layer=" << layer << " rows=" << rows;
  }

  ASSERT_TRUE(session->CheckStatus().HasValue());
  const MoeStreamMetricsSnapshot m = session->SnapshotMetrics();
  EXPECT_GT(m.evictions, 100);
  EXPECT_EQ(m.errors, 0);
}

// An invalid block scale code fails the read without publishing, zeroes the
// failed expert's contribution, and latches a sticky error on the session.
TEST(CacheGroupGpuTest, BadScaleCodeFailsTheStepAndIsSticky) {
  constexpr uint32_t kExperts = 72;
  constexpr int kTopK = 2;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  auto banks =
      std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
  std::vector<uint8_t> bank = MakeLutBankBytes(layout, 7001u);
  // Inject E4M3 NaN scale code (0x7f) into expert 5's up_scales.
  bank[layout.record_offset(5) + layout.up_scales_offset] = 0x7fu;
  (*banks)[700] = bank;

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.host_staging_bytes = 0;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateCudaMoeStreamDeviceBackend(),
      MakeMemoryCacheFactory(banks)));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{700, layout.bank_bytes()}};
  spec.top_k = kTopK;
  spec.n0 = moe_stream_budget::MinimumSlots(kTopK);
  auto handle = Must(session->AttachCacheGroup(spec));
  CacheFailureDumpGuard diag("BadScaleCodeFailsTheStepAndIsSticky",
                             session.get(), &handle);

  CudaStreamGuard main_s, fill_s;
  CudaEventGuard ev_plan, ev_fill;
  DeviceBuffer plan_dev(2 * kExperts * sizeof(int32_t));
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, 1, kTopK);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  const std::vector<float> x = MakeInputActivation(1, 64, 701u);
  const std::vector<float> w = {0.5f, 0.5f};

  // Step 1: good experts succeed cleanly.
  const std::vector<float> good_out = RunStreamedStep(
      handle, 0, 1, kTopK, x, {0, 1}, w, main_s.stream, fill_s.stream,
      ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
  const std::vector<float> good_ref = ComputeResidentGpuOutput(
      layout, bank, 1, kTopK, x, {0, 1}, w, main_s.stream);
  ASSERT_EQ(std::memcmp(good_out.data(), good_ref.data(),
                        good_out.size() * sizeof(float)),
            0);
  ASSERT_TRUE(session->CheckStatus().HasValue());

  // Step 2: expert 0 is a hit, expert 5 is a bad-scale miss -> expert 5 must
  // contribute exact zeros while status latches as sticky error.
  const std::vector<float> bad_out = RunStreamedStep(
      handle, 0, 1, kTopK, x, {0, 5}, w, main_s.stream, fill_s.stream,
      ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
  const std::vector<float> hit_only_ref = ComputeResidentGpuOutput(
      layout, bank, 1, 1, x, {0}, {0.5f}, main_s.stream);
  EXPECT_EQ(std::memcmp(bad_out.data(), hit_only_ref.data(),
                        bad_out.size() * sizeof(float)),
            0);

  const uint32_t hstat =
      MoeStreamLoadAcquireU32(&handle.host_mailbox()->host_status);
  EXPECT_EQ(hstat & 0xffu, static_cast<uint32_t>(moe_cache::kBadRecord));
  EXPECT_NE(MoeStreamLoadAcquireU32(&handle.host_mailbox()->device_status), 0u);
  EXPECT_FALSE(session->CheckStatus().HasValue());
  EXPECT_FALSE(session->CheckStatus().HasValue());  // Sticky.
}

// Pausing the server trips the bounded GPU wait within watchdog_timeout_ms +
// 1 s, latches the error, and makes the next step fail immediately.
TEST(CacheGroupGpuTest, WatchdogFailsTheStepWhenServerIsPaused) {
  constexpr uint32_t kExperts = 64;
  constexpr int kTopK = 2;
  constexpr int kWatchdogMs = 250;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);
  auto banks =
      std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
  (*banks)[800] = MakeLutBankBytes(layout, 8001u);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.host_staging_bytes = 0;
  cfg.watchdog_timeout_ms = kWatchdogMs;
  cfg.heartbeat_period_us = 1000;
  cfg.enable_calibration = true;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateCudaMoeStreamDeviceBackend(),
      MakeMemoryCacheFactory(banks)));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{800, layout.bank_bytes()}};
  spec.top_k = kTopK;
  spec.n0 = moe_stream_budget::MinimumSlots(kTopK);
  auto handle = Must(session->AttachCacheGroup(spec));
  CacheFailureDumpGuard diag("WatchdogFailsTheStepWhenServerIsPaused",
                             session.get(), &handle);
  ASSERT_TRUE(session->WaitForCalibrationForTest(milliseconds(5000)));
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireU32(&handle.host_mailbox()->heartbeat) > 0u;
  }));

  CudaStreamGuard main_s, fill_s;
  CudaEventGuard ev_plan, ev_fill;
  DeviceBuffer plan_dev(2 * kExperts * sizeof(int32_t));
  const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, 1, kTopK);
  DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  const std::vector<float> x = MakeInputActivation(1, 64, 801u);
  const std::vector<float> w = {0.5f, 0.5f};

  session->PauseServerForTest(true);
  const auto t0 = steady_clock::now();
  const std::vector<float> out1 = RunStreamedStep(
      handle, 0, 1, kTopK, x, {0, 1}, w, main_s.stream, fill_s.stream,
      ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
  const auto elapsed = steady_clock::now() - t0;

  EXPECT_LT(elapsed, milliseconds(kWatchdogMs + 1000));
  for (float val : out1) EXPECT_EQ(val, 0.0f);
  EXPECT_NE(MoeStreamLoadAcquireU32(&handle.host_mailbox()->device_status), 0u);
  EXPECT_FALSE(session->CheckStatus().HasValue());

  // Unpause: the next step must fail immediately (sticky latched status).
  session->PauseServerForTest(false);
  const auto t1 = steady_clock::now();
  const std::vector<float> out2 = RunStreamedStep(
      handle, 0, 1, kTopK, x, {2, 3}, w, main_s.stream, fill_s.stream,
      ev_plan.ev, ev_fill.ev, plan_dev.as<int32_t>(), ws_dev.ptr);
  EXPECT_LT(steady_clock::now() - t1, milliseconds(200));
  for (float val : out2) EXPECT_EQ(val, 0.0f);
  EXPECT_FALSE(session->CheckStatus().HasValue());
}

// M17: two chained launches captured into one CUDA graph (records of 8 KiB and
// ~3 MiB, with and without a device-to-device copy node between the launches).
// Every variant completes under 1 s and bit-identical with the default kernel
// push mover; the legacy copy-engine mover is run and logged for comparison.
TEST(CacheGroupGpuTest, HostPushLandsInsideACapturedGraph) {
  struct ScopedPushEnv {
    bool had_prev = false;
    std::string prev;
    explicit ScopedPushEnv(const char* value) {
      if (const char* cur = std::getenv(kMoeStreamEnvPush); cur != nullptr) {
        had_prev = true;
        prev = cur;
      }
      Set(value);
    }
    ~ScopedPushEnv() { Set(had_prev ? prev.c_str() : nullptr); }
    static void Set(const char* value) {
#ifdef _WIN32
      _putenv_s(kMoeStreamEnvPush, value != nullptr ? value : "");
#else
      if (value != nullptr) {
        setenv(kMoeStreamEnvPush, value, 1);
      } else {
        unsetenv(kMoeStreamEnvPush);
      }
#endif
    }
  };

  struct SizeCase {
    const char* name;
    int model_dim;
    int hidden_dim;
    uint32_t expected_min_stride;
  };
  const SizeCase size_cases[] = {
      {"8KiB", 64, 64, 8192u},
      {"3MiB", 768, 4096, 3u << 20},
  };
  constexpr uint32_t kExperts = 16;
  constexpr int kTopK = 2;

  for (size_t si = 0; si < std::size(size_cases); ++si) {
    const SizeCase& sc = size_cases[si];
    const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
        kExperts, sc.model_dim, sc.hidden_dim,
        streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0,
        32);
    ASSERT_GE(layout.record_stride, sc.expected_min_stride);

    auto banks =
        std::make_shared<std::unordered_map<uint32_t, std::vector<uint8_t>>>();
    const uint32_t ext0 = 910u + static_cast<uint32_t>(si) * 2u;
    const uint32_t ext1 = ext0 + 1u;
    (*banks)[ext0] = MakeLutBankBytes(layout, 9101u + static_cast<uint32_t>(si));
    (*banks)[ext1] = MakeLutBankBytes(layout, 9201u + static_cast<uint32_t>(si));

    const std::vector<float> x =
        MakeInputActivation(1, sc.model_dim, 9300u + static_cast<uint32_t>(si));
    const std::vector<float> w0 = {0.6f, 0.4f};
    const std::vector<float> w1 = {0.3f, 0.7f};
    const std::vector<int32_t> launch_ids0[2] = {{0, 1}, {4, 5}};
    const std::vector<int32_t> launch_ids1[2] = {{2, 3}, {6, 7}};

    CudaStreamGuard ref_stream;
    std::vector<float> ref_out[2];
    for (int l = 0; l < 2; ++l) {
      const std::vector<float> mid = ComputeResidentGpuOutput(
          layout, (*banks)[ext0], 1, kTopK, x, launch_ids0[l], w0,
          ref_stream.stream);
      ref_out[l] = ComputeResidentGpuOutput(layout, (*banks)[ext1], 1, kTopK,
                                            mid, launch_ids1[l], w1,
                                            ref_stream.stream);
    }

    for (bool mover_copy : {false, true}) {
      ScopedPushEnv push_env(mover_copy ? "copy" : nullptr);
      const char* mover_name = mover_copy ? "copy" : "default";
      for (bool with_d2d : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << "mover=" << mover_name << " size=" << sc.name
                     << " d2d_node=" << (with_d2d ? 1 : 0));

        MoeStreamSessionConfig cfg;
        cfg.io_threads = 2;
        cfg.host_staging_bytes = 0;  // Ring-only F2 host push.
        cfg.watchdog_timeout_ms = mover_copy ? 2000 : 5000;
        cfg.enable_calibration = false;
        cfg.prefetch_initial_window = false;
        auto session = Must(MoeStreamSession::Create(
            cfg, {}, CreateCudaMoeStreamDeviceBackend(),
            MakeMemoryCacheFactory(banks)));

        MoeStreamSession::CacheGroupSpec spec;
        spec.banks = {{ext0, layout.bank_bytes()}, {ext1, layout.bank_bytes()}};
        spec.top_k = kTopK;
        spec.n0 = moe_stream_budget::MinimumSlots(kTopK);
        spec.inline_fill_max = 0;
        auto handle = Must(session->AttachCacheGroup(spec));
        std::unique_ptr<CacheFailureDumpGuard> diag;
        if (!mover_copy) {
          diag = std::make_unique<CacheFailureDumpGuard>(
              "HostPushLandsInsideACapturedGraph", session.get(), &handle);
        }

        CudaStreamGuard main_s;
        const LiteRtNvidiaLutMoeShape shape = MakeLutShape(layout, 1, kTopK);
        const LiteRtNvidiaLutTables tables = MakeTablesForLayout(layout);
        const LiteRtNvidiaLutMoeSlotArena arena0 = MakeSlotArena(handle, 0);
        const LiteRtNvidiaLutMoeSlotArena arena1 = MakeSlotArena(handle, 1);
        const moe_cache::View v = handle.view();

        DeviceBuffer x_dev(x.size() * sizeof(float));
        DeviceBuffer ids0_dev(kTopK * sizeof(int32_t));
        DeviceBuffer w0_dev(kTopK * sizeof(float));
        DeviceBuffer ids1_dev(kTopK * sizeof(int32_t));
        DeviceBuffer w1_dev(kTopK * sizeof(float));
        DeviceBuffer plan0_dev(2 * kExperts * sizeof(int32_t));
        DeviceBuffer plan_copy_dev(2 * kExperts * sizeof(int32_t));
        DeviceBuffer plan1_dev(2 * kExperts * sizeof(int32_t));
        DeviceBuffer mid_dev(static_cast<size_t>(sc.model_dim) * sizeof(float));
        DeviceBuffer out_dev(static_cast<size_t>(sc.model_dim) * sizeof(float));
        DeviceBuffer ws_dev(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));

        ASSERT_EQ(cudaMemcpy(x_dev.ptr, x.data(), x_dev.bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(w0_dev.ptr, w0.data(), w0_dev.bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(w1_dev.ptr, w1.data(), w1_dev.bytes,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);

        // Capture two chained launches (Plan -> Wait -> Pass -> Combine) with
        // an optional D2D copy node between them into a single CUDA graph.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(
            cudaStreamBeginCapture(main_s.stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
        ASSERT_EQ(moe_cache::LaunchPlan(v, 0, ids0_dev.as<int32_t>(), 1, kTopK,
                                        plan0_dev.as<int32_t>(), main_s.stream),
                  cudaSuccess);
        ASSERT_EQ(moe_cache::LaunchWait(v, 0,
                                        plan0_dev.as<int32_t>() + kExperts,
                                        main_s.stream),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchLutMoePass(
                      &shape, &arena0, &tables, x_dev.ptr,
                      kLiteRtNvidiaLutFloat32, ids0_dev.as<int32_t>(),
                      w0_dev.as<float>(), plan0_dev.as<int32_t>() + kExperts,
                      ws_dev.ptr, main_s.stream),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchLutMoeCombine(
                      &shape, ids0_dev.as<int32_t>(), plan0_dev.as<int32_t>(),
                      2, ws_dev.ptr, mid_dev.ptr, kLiteRtNvidiaLutFloat32,
                      main_s.stream),
                  cudaSuccess);
        if (with_d2d) {
          ASSERT_EQ(cudaMemcpyAsync(plan_copy_dev.ptr, plan0_dev.ptr,
                                    plan0_dev.bytes, cudaMemcpyDeviceToDevice,
                                    main_s.stream),
                    cudaSuccess);
        }
        ASSERT_EQ(moe_cache::LaunchPlan(v, 1, ids1_dev.as<int32_t>(), 1, kTopK,
                                        plan1_dev.as<int32_t>(), main_s.stream),
                  cudaSuccess);
        ASSERT_EQ(moe_cache::LaunchWait(v, 1,
                                        plan1_dev.as<int32_t>() + kExperts,
                                        main_s.stream),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchLutMoePass(
                      &shape, &arena1, &tables, mid_dev.ptr,
                      kLiteRtNvidiaLutFloat32, ids1_dev.as<int32_t>(),
                      w1_dev.as<float>(), plan1_dev.as<int32_t>() + kExperts,
                      ws_dev.ptr, main_s.stream),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchLutMoeCombine(
                      &shape, ids1_dev.as<int32_t>(), plan1_dev.as<int32_t>(),
                      2, ws_dev.ptr, out_dev.ptr, kLiteRtNvidiaLutFloat32,
                      main_s.stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamEndCapture(main_s.stream, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

        const int num_launches = mover_copy ? 1 : 2;
        for (int launch = 0; launch < num_launches; ++launch) {
          ASSERT_EQ(cudaMemcpy(ids0_dev.ptr, launch_ids0[launch].data(),
                               ids0_dev.bytes, cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(ids1_dev.ptr, launch_ids1[launch].data(),
                               ids1_dev.bytes, cudaMemcpyHostToDevice),
                    cudaSuccess);
          const auto t0 = steady_clock::now();
          ASSERT_EQ(cudaGraphLaunch(exec, main_s.stream), cudaSuccess);
          // M16: synchronize compute stream before pageable D2H copy.
          ASSERT_EQ(cudaStreamSynchronize(main_s.stream), cudaSuccess);
          const double elapsed_ms =
              std::chrono::duration<double, std::milli>(steady_clock::now() - t0)
                  .count();
          std::vector<float> actual(static_cast<size_t>(sc.model_dim));
          ASSERT_EQ(cudaMemcpy(actual.data(), out_dev.ptr, out_dev.bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          const bool ok = session->CheckStatus().HasValue();
          std::fprintf(
              stderr,
              "[M17_GRAPH_PUSH] mover=%s size=%s(%uB) d2d_node=%d launch=%d "
              "elapsed_ms=%.2f status_ok=%d\n",
              mover_name, sc.name, layout.record_stride, with_d2d ? 1 : 0,
              launch, elapsed_ms, ok ? 1 : 0);
          std::fflush(stderr);
          if (!mover_copy) {
            EXPECT_LT(elapsed_ms, 1000.0)
                << "size=" << sc.name << " d2d=" << with_d2d
                << " launch=" << launch;
            EXPECT_TRUE(ok) << "size=" << sc.name << " d2d=" << with_d2d
                            << " launch=" << launch;
            EXPECT_EQ(std::memcmp(actual.data(), ref_out[launch].data(),
                                  actual.size() * sizeof(float)),
                      0)
                << "size=" << sc.name << " d2d=" << with_d2d
                << " launch=" << launch;
          }
        }

        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      }
    }
  }
}

}  // namespace
}  // namespace litert::nvidia
