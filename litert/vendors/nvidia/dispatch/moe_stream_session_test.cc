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

#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"

#if defined(__linux__)
#include <dirent.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>  // NOLINT(build/c++11)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <optional>
#include <set>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/base/attributes.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/async_expert_bank_reader.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/testing/fake_expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "weight_loader/streaming/windowed_router.h"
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

constexpr uint64_t kSeed = 0x123456789ABCDEF0ull;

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
                                     uint32_t record_alignment = 4096,
                                     std::vector<int32_t> initial_ids = {}) {
  MoeStreamSession::GroupSpec spec;
  spec.external_buffer_id = buffer_id;
  spec.window = window;
  spec.layout = ExpertRecordLayout::Canonical(
      experts, /*ffw_dim=*/32, /*latent_dim=*/32, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f, record_alignment);
  spec.bank_length = spec.layout.bank_bytes();
  spec.initial_ids = std::move(initial_ids);
  return spec;
}

// Simulates a device posting a full window and ringing the doorbell.
void SimulateDeviceWindow(LiteRtNvidiaMoeStreamMailbox* mb,
                          LiteRtNvidiaMoeStreamShadow* sh,
                          const std::vector<int32_t>& ids, uint32_t step) {
  int changed = 0;
  for (uint32_t k = 0; k < ids.size(); ++k) {
    changed |= MoeStreamPostSlot(mb, sh, k, ids[k]);
  }
  MoeStreamRing(mb, sh, changed, step, /*primary=*/1);
}

// The same with a doorbell that says which slot changed when it is one, as
// the doorbells of the kernels do.
void SimulateDeviceWindowHinted(LiteRtNvidiaMoeStreamMailbox* mb,
                                LiteRtNvidiaMoeStreamShadow* sh,
                                const std::vector<int32_t>& ids,
                                uint32_t step) {
  int changed = 0;
  uint32_t count = 0;
  uint32_t last = 0;
  for (uint32_t k = 0; k < ids.size(); ++k) {
    if (MoeStreamPostSlot(mb, sh, k, ids[k])) {
      changed = 1;
      ++count;
      last = k;
    }
  }
  MoeStreamRingHinted(mb, sh, changed, step, /*primary=*/1,
                      MoeStreamHintCode(count, last));
}

#if defined(__linux__)
int CountDirEntries(const char* path) {
  DIR* dir = opendir(path);
  if (dir == nullptr) return -1;
  int count = 0;
  while (struct dirent* entry = readdir(dir)) {
    if (std::strcmp(entry->d_name, ".") == 0 ||
        std::strcmp(entry->d_name, "..") == 0) {
      continue;
    }
    ++count;
  }
  closedir(dir);
  return count;
}
#endif

// Recording decorator around HostMoeStreamDeviceBackend to prove the server
// thread never makes a single device/backend call (Invariant I3).
class ThreadRecordingBackend final : public MoeStreamDeviceBackend {
 public:
  explicit ThreadRecordingBackend(
      std::unique_ptr<MoeStreamDeviceBackend> inner)
      : inner_(std::move(inner)) {}

  Expected<void> InitTransferThread() override {
    Record();
    return inner_->InitTransferThread();
  }
  void ShutdownTransferThread() override {
    Record();
    inner_->ShutdownTransferThread();
  }
  bool SupportsDeviceTier() const override {
    return inner_->SupportsDeviceTier();
  }
  Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) override {
    Record();
    return inner_->AllocateMapped(size, alignment);
  }
  void FreeMapped(const MoeStreamMappedAllocation& alloc) override {
    Record();
    inner_->FreeMapped(alloc);
  }
  Expected<MoeStreamDeviceAllocation> AllocateDevice(
      size_t size, size_t alignment) override {
    Record();
    return inner_->AllocateDevice(size, alignment);
  }
  void FreeDevice(const MoeStreamDeviceAllocation& alloc) override {
    Record();
    inner_->FreeDevice(alloc);
  }
  Expected<void> UploadInitial(void* dst_device, const void* src_host,
                               size_t bytes) override {
    Record();
    return inner_->UploadInitial(dst_device, src_host, bytes);
  }
  Expected<MoeStreamAsyncCopyHandle> StartH2D(void* dst_device,
                                              const void* src_host,
                                              size_t bytes) override {
    Record();
    return inner_->StartH2D(dst_device, src_host, bytes);
  }
  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) override {
    Record();
    return inner_->PollCopyComplete(handle);
  }
  Expected<uint32_t> CalibrateHeartbeatPolls(
      const void* mailbox_heartbeat_dev, uint32_t target_ticks,
      uint32_t max_polls, uint32_t* measured_ticks) override {
    Record();
    return inner_->CalibrateHeartbeatPolls(mailbox_heartbeat_dev, target_ticks,
                                           max_polls, measured_ticks);
  }

  std::set<std::thread::id> calling_threads() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return threads_;
  }

 private:
  void Record() const {
    std::lock_guard<std::mutex> lock(mutex_);
    threads_.insert(std::this_thread::get_id());
  }

  std::unique_ptr<MoeStreamDeviceBackend> inner_;
  mutable std::mutex mutex_;
  mutable std::set<std::thread::id> threads_;
};

TEST(MoeStreamSessionTest, PrefetchesInitialWindow) {
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = true;
  cfg.enable_calibration = false;

  auto session_or = MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true));
  ASSERT_TRUE(session_or.HasValue()) << session_or.Error().Message();
  auto session = *session_or;

  const std::vector<int32_t> init = {7, 2, 5, 1};
  const auto spec = MakeSpec(/*buffer_id=*/10, /*experts=*/16, /*window=*/4,
                             4096, init);
  auto handle_or = session->AttachGroup(spec);
  ASSERT_TRUE(handle_or.HasValue()) << handle_or.Error().Message();
  auto handle = *handle_or;

  // Idempotent re-attach returns the same mailbox.
  auto handle2_or = session->AttachGroup(spec);
  ASSERT_TRUE(handle2_or.HasValue());
  EXPECT_EQ(handle2_or->host_mailbox(), handle.host_mailbox());

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->host_id[k]) != init[k] ||
          MoeStreamLoadAcquireI32(&mb->device_id[k]) != init[k]) {
        return false;
      }
    }
    return true;
  }));

  // Verify both host ring and device ring bytes match the synthetic bank.
  for (int k = 0; k < 4; ++k) {
    const auto expected =
        MakeSyntheticExpertRecord(spec.layout, kSeed, init[k]);
    const uint8_t* host_slot =
        handle.host_ring() + size_t{static_cast<uint32_t>(k)} * spec.layout.record_stride;
    const uint8_t* dev_slot =
        handle.device_ring() + size_t{static_cast<uint32_t>(k)} * spec.layout.record_stride;
    EXPECT_EQ(std::memcmp(host_slot, expected.data(), expected.size()), 0);
    EXPECT_EQ(std::memcmp(dev_slot, expected.data(), expected.size()), 0);
  }
  EXPECT_EQ(raw_source->counters().reads, 4u);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, ServesADoorbellIntoTheHostRing) {
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.device_cache_bytes = 0;  // Host ring only.
  cfg.enable_calibration = false;

  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true)));
  const auto spec = MakeSpec(/*buffer_id=*/1, /*experts=*/32, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  EXPECT_FALSE(handle.has_device_ring());
  EXPECT_EQ(handle.device_ring(), nullptr);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->host_id[k]) != k) return false;
    }
    return true;
  }));

  // Replace slot 2 with expert 27 via doorbell.
  SimulateDeviceWindow(mb, sh, {0, 1, 27, 3}, /*step=*/1);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireI32(&mb->host_id[2]) == 27;
  }));

  const auto expected = MakeSyntheticExpertRecord(spec.layout, kSeed, 27);
  const uint8_t* host_slot = handle.host_ring() + 2 * size_t{spec.layout.record_stride};
  EXPECT_EQ(std::memcmp(host_slot, expected.data(), expected.size()), 0);
  EXPECT_EQ(MoeStreamLoadAcquireU32(&mb->served_seq), 1u);
}

TEST(MoeStreamSessionTest, ReselectDoesNoIo) {
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  const auto spec = MakeSpec(/*buffer_id=*/2, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
    }
    return true;
  }));
  const uint64_t reads_after_init = raw_source->counters().reads;
  EXPECT_EQ(reads_after_init, 4u);

  // Re-select via device protocol (bypasses doorbell) AND force a host
  // doorbell with identical want_ids: neither may issue any storage read.
  for (uint32_t step = 1; step <= 8; ++step) {
    SimulateDeviceWindow(mb, sh, {0, 1, 2, 3}, step);
  }
  EXPECT_EQ(MoeStreamLoadAcquireU32(&mb->stat_doorbells), 0u);
  EXPECT_EQ(MoeStreamLoadAcquireU32(&mb->stat_bypassed), 8u);

  // Also explicitly bump request_seq with identical ids to test server-side
  // WindowSlotTable zero-I/O reselect.
  MoeStreamStoreReleaseU32(&mb->request_seq, 1u);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireU32(&mb->served_seq) == 1u;
  }));
  EXPECT_EQ(raw_source->counters().reads, reads_after_init);
}

TEST(MoeStreamSessionTest, ResetReloadsAtMostKPerGroup) {
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  const auto spec = MakeSpec(/*buffer_id=*/3, /*experts=*/32, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
    }
    return true;
  }));

  // Advance window completely away from initial {0, 1, 2, 3} -> {10, 11, 12, 13}.
  SimulateDeviceWindow(mb, sh, {10, 11, 12, 13}, /*step=*/1);
  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != 10 + k) return false;
    }
    return true;
  }));
  const uint64_t reads_before_reset = raw_source->counters().reads;

  // Reset to initial window {0, 1, 2, 3}: at most K=4 reads.
  SimulateDeviceWindow(mb, sh, {0, 1, 2, 3}, /*step=*/0);
  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
    }
    return true;
  }));
  const uint64_t reads_for_reset =
      raw_source->counters().reads - reads_before_reset;
  EXPECT_LE(reads_for_reset, 4u);
  EXPECT_EQ(reads_for_reset, 4u);
}

TEST(MoeStreamSessionTest, SupersededLoadIsNotPublished) {
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = false;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/false)));
  const auto spec = MakeSpec(/*buffer_id=*/4, /*experts=*/16, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  // Block reads before requesting expert 5 in slot 0.
  raw_source->BlockReads();
  SimulateDeviceWindow(mb, sh, {5, 1}, /*step=*/1);
  ASSERT_TRUE(raw_source->WaitForBlockedReads(1));
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireU32(&mb->served_seq) == 1u;
  }));

  // While expert 5 is still blocked, supersede slot 0 with expert 9.
  SimulateDeviceWindow(mb, sh, {9, 1}, /*step=*/2);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireU32(&mb->served_seq) == 2u;
  }));

  // Observe mailbox continuously while releasing reads: expert 5 must NEVER be
  // published to host_id[0]; only expert 9 may appear.
  std::atomic<bool> saw_stale_5{false};
  std::atomic<bool> done{false};
  std::thread observer([&] {
    while (!done.load(std::memory_order_acquire)) {
      if (MoeStreamLoadAcquireI32(&mb->host_id[0]) == 5) {
        saw_stale_5.store(true, std::memory_order_release);
      }
    }
  });

  raw_source->ReleaseReads();
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireI32(&mb->host_id[0]) == 9 &&
           MoeStreamLoadAcquireI32(&mb->host_id[1]) == 1;
  }));
  done.store(true, std::memory_order_release);
  observer.join();

  EXPECT_FALSE(saw_stale_5.load(std::memory_order_acquire));
  const auto expected = MakeSyntheticExpertRecord(spec.layout, kSeed, 9);
  EXPECT_EQ(std::memcmp(handle.host_ring(), expected.data(), expected.size()),
            0);
}

TEST(MoeStreamSessionTest, ReadErrorSetsHostStatus) {
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    src->FailExpert(11);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  const auto spec = MakeSpec(/*buffer_id=*/42, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->host_id[k]) != k) return false;
    }
    return true;
  }));

  // Trigger a failing read of expert 11 into slot 2.
  SimulateDeviceWindow(mb, sh, {0, 1, 11, 3}, /*step=*/1);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamHostLoadHostStatus(mb) != 0u;
  }));

  const uint32_t hstat = MoeStreamHostLoadHostStatus(mb);
  EXPECT_EQ(MoeStreamStatusError(hstat), kLiteRtNvidiaMoeStreamIoError);
  EXPECT_EQ(MoeStreamStatusSlot(hstat), 2u);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->host_id[2]), -1);

  // CheckStatus surfaces the error with group/slot/expert and stays sticky.
  auto status1 = session->CheckStatus();
  ASSERT_FALSE(status1.HasValue());
  EXPECT_EQ(status1.Error().Status(), kLiteRtStatusErrorFileIO);
  EXPECT_NE(status1.Error().Message().find("42"), std::string::npos);
  EXPECT_NE(status1.Error().Message().find("slot=2"), std::string::npos);
  EXPECT_NE(status1.Error().Message().find("expert=11"), std::string::npos);

  auto status2 = session->CheckStatus();
  ASSERT_FALSE(status2.HasValue());
  EXPECT_EQ(status2.Error().Status(), kLiteRtStatusErrorFileIO);
  EXPECT_GE(raw_source->counters().read_errors, 1u);
}

TEST(MoeStreamSessionTest, TruncatedBankFailsAttach) {
  auto truncated_factory = [](uint32_t, const ExpertRecordLayout&, uint64_t,
                              IoExecutor*)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return Error(kLiteRtStatusErrorFileIO, "bank file shorter than expected");
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 1;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, truncated_factory, CreateHostMoeStreamDeviceBackend()));

  // 1. Source factory reports truncated file -> AttachGroup fails with FileIO.
  const auto valid_spec = MakeSpec(/*buffer_id=*/5, /*experts=*/8, /*window=*/2);
  auto res1 = session->AttachGroup(valid_spec);
  ASSERT_FALSE(res1.HasValue());
  EXPECT_EQ(res1.Error().Status(), kLiteRtStatusErrorFileIO);

  // 2. Truncated bank_length in GroupSpec itself fails validation immediately.
  auto bad_len_spec = valid_spec;
  bad_len_spec.bank_length -= 4096;
  auto res2 = session->AttachGroup(bad_len_spec);
  ASSERT_FALSE(res2.HasValue());
  EXPECT_EQ(res2.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

TEST(MoeStreamSessionTest, PausedServerStopsHeartbeat) {
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 1;
  cfg.heartbeat_period_us = 1000;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  const auto spec = MakeSpec(/*buffer_id=*/6, /*experts=*/8, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();

  // Heartbeat advances while running.
  const uint32_t beat0 = MoeStreamLoadAcquireU32(&mb->heartbeat);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireU32(&mb->heartbeat) >= beat0 + 5;
  }));

  // Pausing the server thread stops heartbeat increments.
  session->PauseServerForTest(true);
  std::this_thread::sleep_for(milliseconds(10));
  const uint32_t paused_beat = MoeStreamLoadAcquireU32(&mb->heartbeat);
  std::this_thread::sleep_for(milliseconds(25));
  EXPECT_EQ(MoeStreamLoadAcquireU32(&mb->heartbeat), paused_beat);

  // Unpausing resumes heartbeat increments.
  session->PauseServerForTest(false);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireU32(&mb->heartbeat) >= paused_beat + 5;
  }));
}

TEST(MoeStreamSessionTest, ServerThreadMakesNoDeviceCalls) {
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  auto recorder = std::make_unique<ThreadRecordingBackend>(
      CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true));
  ThreadRecordingBackend* raw_recorder = recorder.get();

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(cfg, factory, std::move(recorder)));
  const std::thread::id server_tid = session->server_thread_id_for_test();
  EXPECT_NE(server_tid, std::thread::id());

  const auto spec = MakeSpec(/*buffer_id=*/7, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < 4; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
    }
    return true;
  }));

  SimulateDeviceWindow(mb, sh, {12, 1, 2, 3}, /*step=*/1);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireI32(&mb->device_id[0]) == 12;
  }));

  const auto device_tids = raw_recorder->calling_threads();
  EXPECT_FALSE(device_tids.empty());
  EXPECT_EQ(device_tids.count(server_tid), 0u);
}

TEST(MoeStreamSessionTest, CreateDestroy100TimesLeavesNoThreadsOrDescriptors) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };
  const auto spec = MakeSpec(/*buffer_id=*/8, /*experts=*/8, /*window=*/2);

  auto run_once = [&] {
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    auto session_or = MoeStreamSession::Create(
        cfg, factory, CreateHostMoeStreamDeviceBackend());
    ASSERT_TRUE(session_or.HasValue());
    auto session = *session_or;
    auto handle_or = session->AttachGroup(spec);
    ASSERT_TRUE(handle_or.HasValue());
    auto handle = *handle_or;
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitUntil([&] {
      return MoeStreamLoadAcquireI32(&mb->device_id[0]) == 0 &&
             MoeStreamLoadAcquireI32(&mb->device_id[1]) == 1;
    }));
  };

  // Warm up thread pool/runtime caches once before measuring baseline.
  run_once();

#if defined(__linux__)
  const int baseline_threads = CountDirEntries("/proc/self/task");
  const int baseline_fds = CountDirEntries("/proc/self/fd");
  ASSERT_GT(baseline_threads, 0);
  ASSERT_GT(baseline_fds, 0);
#endif

  for (int i = 0; i < 100; ++i) {
    run_once();
  }

#if defined(__linux__)
  const int after_threads = CountDirEntries("/proc/self/task");
  const int after_fds = CountDirEntries("/proc/self/fd");
  EXPECT_EQ(after_threads, baseline_threads);
  EXPECT_EQ(after_fds, baseline_fds);
#endif
}

TEST(MoeStreamSessionTest, RingSlotsHonorRecordAlignment) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));

  uint32_t next_id = 100;
  for (const uint32_t alignment : {4096u, 16384u, 65536u}) {
    const auto spec =
        MakeSpec(next_id++, /*experts=*/8, /*window=*/4, alignment);
    auto handle_or = session->AttachGroup(spec);
    ASSERT_TRUE(handle_or.HasValue())
        << "alignment=" << alignment << ": " << handle_or.Error().Message();
    auto handle = *handle_or;

    const uintptr_t host_base = reinterpret_cast<uintptr_t>(handle.host_ring());
    const uintptr_t dev_base =
        reinterpret_cast<uintptr_t>(handle.device_ring());
    for (int k = 0; k < spec.window; ++k) {
      const uintptr_t host_slot =
          host_base + size_t{static_cast<uint32_t>(k)} * spec.layout.record_stride;
      const uintptr_t dev_slot =
          dev_base + size_t{static_cast<uint32_t>(k)} * spec.layout.record_stride;
      EXPECT_EQ(host_slot % alignment, 0u)
          << "alignment=" << alignment << " slot=" << k;
      EXPECT_EQ(dev_slot % alignment, 0u)
          << "alignment=" << alignment << " slot=" << k;
    }

    // Confirm reads succeed (FakeExpertRecordSource rejects misaligned dst).
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitUntil([&] {
      for (int k = 0; k < spec.window; ++k) {
        if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
      }
      return true;
    }));
  }
}

TEST(MoeStreamSessionTest, Window256) {
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 4;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));

  constexpr int32_t kWindow = LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS;
  const auto spec = MakeSpec(/*buffer_id=*/256, /*experts=*/512, kWindow, 4096);
  auto handle_or = session->AttachGroup(spec);
  ASSERT_TRUE(handle_or.HasValue()) << handle_or.Error().Message();
  auto handle = *handle_or;
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  ASSERT_TRUE(WaitUntil([&] {
    for (int k = 0; k < kWindow; ++k) {
      if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != k) return false;
    }
    return true;
  }));
  EXPECT_EQ(raw_source->counters().reads, static_cast<uint64_t>(kWindow));

  // Evict slot 255 -> expert 500 via doorbell and verify bytes.
  std::vector<int32_t> next_window(kWindow);
  for (int k = 0; k < kWindow; ++k) next_window[k] = k;
  next_window[kWindow - 1] = 500;
  SimulateDeviceWindow(mb, sh, next_window, /*step=*/1);

  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireI32(&mb->device_id[kWindow - 1]) == 500;
  }));
  const auto expected = MakeSyntheticExpertRecord(spec.layout, kSeed, 500);
  const uint8_t* dev_slot =
      handle.device_ring() +
      size_t{static_cast<uint32_t>(kWindow - 1)} * spec.layout.record_stride;
  EXPECT_EQ(std::memcmp(dev_slot, expected.data(), expected.size()), 0);
}

TEST(MoeStreamSessionTest, HostStagingBudgetRejectsOversizedGroup) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  const auto spec = MakeSpec(/*buffer_id=*/99, /*experts=*/8, /*window=*/4);
  MoeStreamSessionConfig cfg;
  cfg.host_staging_bytes =
      static_cast<int64_t>(spec.window * spec.layout.record_stride) - 1;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  auto res = session->AttachGroup(spec);
  ASSERT_FALSE(res.HasValue());
  EXPECT_EQ(res.Error().Status(), kLiteRtStatusErrorMemoryAllocationFailure);
}

TEST(MoeStreamSessionTest, ConcurrentAttachAndStopNeverDeadlocks) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  const auto spec = MakeSpec(/*buffer_id=*/42, /*experts=*/8, /*window=*/4);
  for (int iter = 0; iter < 64; ++iter) {
    MoeStreamSessionConfig cfg;
    cfg.heartbeat_period_us = 1000;
    cfg.watchdog_timeout_ms = 2000;
    cfg.enable_calibration = false;
    auto session = Must(MoeStreamSession::Create(
        cfg, factory, CreateHostMoeStreamDeviceBackend()));

    std::atomic<bool> go{false};
    std::thread attacher([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      auto handle = session->AttachGroup(spec);
      static_cast<void>(handle);
    });
    std::thread stopper([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if ((iter % 4) == 0) {
        session->PauseServerForTest(true);
      }
      session->Stop();
    });
    go.store(true, std::memory_order_release);
    attacher.join();
    stopper.join();
  }
}

// Controllable transfer backend whose H2D copies and calibration complete only
// when explicitly released by the test (for verifying Invariant I10). With
// `ready_table` it publishes to the device ready table of a group, when a
// copy completes, as a device does at the end of the copy on its stream.
class ControllableTransferBackend final : public MoeStreamDeviceBackend {
 public:
  struct CopyRecord {
    uint64_t token = 0;
    void* dst_device = nullptr;
    size_t bytes = 0;
    std::vector<uint8_t> payload;
    bool released = false;
    bool completed = false;
    bool fail = false;
    // The publication that the session asked for with the copy, if any, and
    // whether the table took it.
    bool publish = false;
    void* ready_table = nullptr;
    uint32_t ready_index = 0;
    uint64_t ready_expected = 0;
    uint64_t ready_desired = 0;
    bool publish_took = false;
  };

  explicit ControllableTransferBackend(bool hold_copies = true,
                                       bool hold_calibration = false,
                                       bool ready_table = false)
      : inner_(CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true)),
        hold_copies_(hold_copies),
        hold_calibration_(hold_calibration),
        ready_table_(ready_table) {}

  Expected<void> InitTransferThread() override {
    return inner_->InitTransferThread();
  }
  void ShutdownTransferThread() override { inner_->ShutdownTransferThread(); }
  bool SupportsDeviceTier() const override { return true; }

  Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) override {
    return inner_->AllocateMapped(size, alignment);
  }
  void FreeMapped(const MoeStreamMappedAllocation& alloc) override {
    inner_->FreeMapped(alloc);
  }
  Expected<MoeStreamDeviceAllocation> AllocateDevice(
      size_t size, size_t alignment) override {
    return inner_->AllocateDevice(size, alignment);
  }
  void FreeDevice(const MoeStreamDeviceAllocation& alloc) override {
    inner_->FreeDevice(alloc);
  }
  Expected<void> UploadInitial(void* dst_device, const void* src_host,
                               size_t bytes) override {
    return inner_->UploadInitial(dst_device, src_host, bytes);
  }

  Expected<MoeStreamAsyncCopyHandle> StartH2D(void* dst_device,
                                              const void* src_host,
                                              size_t bytes) override {
    return StartCopy(dst_device, src_host, bytes, CopyRecord());
  }

  bool SupportsReadyTable() const override { return ready_table_; }

  Expected<MoeStreamAsyncCopyHandle> StartH2DAndPublish(
      void* dst_device, const void* src_host, size_t bytes, void* ready_table,
      uint32_t index, uint64_t expected, uint64_t desired) override {
    CopyRecord rec;
    rec.publish = true;
    rec.ready_table = ready_table;
    rec.ready_index = index;
    rec.ready_expected = expected;
    rec.ready_desired = desired;
    return StartCopy(dst_device, src_host, bytes, std::move(rec));
  }

  Expected<MoeStreamAsyncCopyHandle> StartCopy(void* dst_device,
                                               const void* src_host,
                                               size_t bytes, CopyRecord rec) {
    if (bytes != 0 && (dst_device == nullptr || src_host == nullptr)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null pointer in ControllableTransferBackend::StartH2D");
    }
    rec.dst_device = dst_device;
    rec.bytes = bytes;
    rec.payload.resize(bytes);
    if (bytes != 0) {
      std::memcpy(rec.payload.data(), src_host, bytes);
    }
    uint64_t token = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      token = next_token_++;
      rec.token = token;
      rec.released = !hold_copies_;
      if (bytes != 0) {
        auto poison_it = poison_next_by_dst_.find(dst_device);
        if (poison_it != poison_next_by_dst_.end()) {
          std::memset(rec.payload.data(), poison_it->second, bytes);
          poison_next_by_dst_.erase(poison_it);
        }
      }
      start_counts_by_dst_[dst_device] += 1;
      tokens_by_dst_[dst_device].push_back(token);
      copies_.emplace(token, std::move(rec));
    }
    cv_.notify_all();
    return MoeStreamAsyncCopyHandle{token};
  }

  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = copies_.find(handle.token);
    if (it == copies_.end()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Unknown copy handle in ControllableTransferBackend");
    }
    if (!it->second.released) return false;
    const bool fail = it->second.fail;
    if (!fail) {
      if (it->second.bytes != 0) {
        std::memcpy(it->second.dst_device, it->second.payload.data(),
                    it->second.bytes);
      }
      if (it->second.publish) {
        // After the copy, and only if the word is the expected one.
        it->second.publish_took =
            MoeStreamReadyCas(static_cast<uint64_t*>(it->second.ready_table) +
                                  it->second.ready_index,
                              it->second.ready_expected,
                              it->second.ready_desired) != 0;
      }
    }
    it->second.completed = true;
    cv_.notify_all();
    if (fail) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "Injected H2D failure");
    }
    return true;
  }

  Expected<uint32_t> CalibrateHeartbeatPolls(
      const void* /*mailbox_heartbeat_dev*/, uint32_t /*target_ticks*/,
      uint32_t /*max_polls*/, uint32_t* measured_ticks) override {
    if (measured_ticks != nullptr) *measured_ticks = 0u;
    std::unique_lock<std::mutex> lock(mutex_);
    calibration_entered_ = true;
    cv_.notify_all();
    cv_.wait(lock, [this] { return !hold_calibration_; });
    return 0u;
  }

  size_t StartH2DCountForDst(const void* dst_device) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = start_counts_by_dst_.find(dst_device);
    return it == start_counts_by_dst_.end() ? 0u : it->second;
  }

  std::vector<uint64_t> TokensForDst(const void* dst_device) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tokens_by_dst_.find(dst_device);
    return it == tokens_by_dst_.end() ? std::vector<uint64_t>{} : it->second;
  }

  // The copy of `token` as it is now; one that has no token if there is no
  // such copy.
  CopyRecord CopyOf(uint64_t token) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = copies_.find(token);
    return it == copies_.end() ? CopyRecord() : it->second;
  }

  bool WaitForStartH2DCount(const void* dst_device, size_t min_count,
                             milliseconds timeout = milliseconds(2000)) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [&] {
      auto it = start_counts_by_dst_.find(dst_device);
      return it != start_counts_by_dst_.end() && it->second >= min_count;
    });
  }

  bool WaitForCalibrationEntered(milliseconds timeout = milliseconds(2000)) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [this] { return calibration_entered_; });
  }

  void PoisonNextCopyForDst(const void* dst_device, uint8_t byte) {
    std::lock_guard<std::mutex> lock(mutex_);
    poison_next_by_dst_[dst_device] = byte;
  }

  void ReleaseCopy(uint64_t token, bool fail = false) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = copies_.find(token);
      if (it != copies_.end()) {
        it->second.fail = fail;
        it->second.released = true;
      }
    }
    cv_.notify_all();
  }

  void ReleaseCalibration() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      hold_calibration_ = false;
    }
    cv_.notify_all();
  }

 private:
  std::unique_ptr<MoeStreamDeviceBackend> inner_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool hold_copies_ = true;
  bool hold_calibration_ = false;
  const bool ready_table_ = false;
  bool calibration_entered_ = false;
  uint64_t next_token_ = 1;
  std::unordered_map<const void*, uint8_t> poison_next_by_dst_;
  std::unordered_map<uint64_t, CopyRecord> copies_;
  std::unordered_map<const void*, size_t> start_counts_by_dst_;
  std::unordered_map<const void*, std::vector<uint64_t>> tokens_by_dst_;
};

TEST(MoeStreamSessionTest,
     RetargetDuringPromotionIsServedWithoutTheTransferBackend) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  auto backend = std::make_unique<ControllableTransferBackend>(
      /*hold_copies=*/true, /*hold_calibration=*/false);
  ControllableTransferBackend* raw_backend = backend.get();

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = true;
  cfg.enable_calibration = false;

  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  const auto spec = MakeSpec(/*buffer_id=*/301, /*experts=*/128, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  ASSERT_NE(handle.device_ring(), nullptr);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  const void* slot0_dev = handle.device_ring();

  // Wait for the initial window to land in the host ring and slot 0's first
  // promotion to start (and stay held forever: no copy ever completes).
  ASSERT_TRUE(WaitUntil(
      [&] {
        for (int k = 0; k < 4; ++k) {
          if (MoeStreamLoadAcquireI32(&mb->host_id[k]) != k) return false;
        }
        return true;
      },
      milliseconds(1000)));
  ASSERT_TRUE(raw_backend->WaitForStartH2DCount(slot0_dev, 1u,
                                                milliseconds(1000)));
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);

  // Re-target slot 0 100 times while its H2D promotion never completes.
  for (int iter = 0; iter < 100; ++iter) {
    const int32_t next_expert = 4 + iter;
    SimulateDeviceWindow(mb, sh, {next_expert, 1, 2, 3},
                         static_cast<uint32_t>(iter + 1));
    ASSERT_TRUE(WaitUntil(
        [&] { return MoeStreamLoadAcquireI32(&mb->host_id[0]) == next_expert; },
        milliseconds(1000)))
        << "slot 0 was not served for iter=" << iter
        << " expert=" << next_expert;
    EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);
  }

  const auto expected = MakeSyntheticExpertRecord(spec.layout, kSeed, 103);
  EXPECT_EQ(std::memcmp(handle.host_ring(), expected.data(), expected.size()),
            0);
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot0_dev), 1u);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);
  EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 0);
}

TEST(MoeStreamSessionTest, StalePromotionIsNeverPublished) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  auto backend = std::make_unique<ControllableTransferBackend>(
      /*hold_copies=*/true, /*hold_calibration=*/false);
  ControllableTransferBackend* raw_backend = backend.get();

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = false;
  cfg.enable_calibration = false;

  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  const auto spec = MakeSpec(/*buffer_id=*/302, /*experts=*/16, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  ASSERT_NE(handle.device_ring(), nullptr);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  const void* slot0_dev = handle.device_ring();

  constexpr int32_t kExpertA = 3;
  constexpr int32_t kExpertB = 7;

  // Poison the first H2D copy of slot 0 (simulating torn bytes overwritten on
  // the host ring before the stale DMA lands).
  raw_backend->PoisonNextCopyForDst(slot0_dev, 0xEE);

  // Step 1: load A into slot 0 and hold its H2D promotion in flight.
  SimulateDeviceWindow(mb, sh, {kExpertA, 1}, /*step=*/1);
  ASSERT_TRUE(WaitUntil(
      [&] {
        return MoeStreamLoadAcquireI32(&mb->host_id[0]) == kExpertA &&
               MoeStreamLoadAcquireI32(&mb->host_id[1]) == 1;
      },
      milliseconds(1000)));
  ASSERT_TRUE(raw_backend->WaitForStartH2DCount(slot0_dev, 1u,
                                                milliseconds(1000)));
  const auto tokens_before = raw_backend->TokensForDst(slot0_dev);
  ASSERT_EQ(tokens_before.size(), 1u);
  const uint64_t stale_token = tokens_before[0];
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);

  // Step 2: re-target slot 0 A -> B while the first copy of A is still held.
  SimulateDeviceWindow(mb, sh, {kExpertB, 1}, /*step=*/2);
  ASSERT_TRUE(WaitUntil(
      [&] { return MoeStreamLoadAcquireI32(&mb->host_id[0]) == kExpertB; },
      milliseconds(1000)));
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);

  // Step 3: re-target slot 0 B -> A so the resident expert id matches the
  // stale copy's expert id, while its generation is strictly newer.
  SimulateDeviceWindow(mb, sh, {kExpertA, 1}, /*step=*/3);
  ASSERT_TRUE(WaitUntil(
      [&] { return MoeStreamLoadAcquireI32(&mb->host_id[0]) == kExpertA; },
      milliseconds(1000)));
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot0_dev), 1u);

  // Release the stale copy of the first A: it must publish nothing despite the
  // matching expert id, and the session must immediately start a fresh copy
  // for the current generation.
  raw_backend->ReleaseCopy(stale_token);
  ASSERT_TRUE(raw_backend->WaitForStartH2DCount(slot0_dev, 2u,
                                                milliseconds(1000)));
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);
  EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 0);

  // Release the fresh copy: it must publish A and overwrite the device slot
  // with A's exact bytes.
  const auto tokens_after = raw_backend->TokensForDst(slot0_dev);
  ASSERT_EQ(tokens_after.size(), 2u);
  raw_backend->ReleaseCopy(tokens_after[1]);
  ASSERT_TRUE(WaitUntil(
      [&] { return MoeStreamLoadAcquireI32(&mb->device_id[0]) == kExpertA; },
      milliseconds(1000)));
  EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 1);

  const auto expected_a =
      MakeSyntheticExpertRecord(spec.layout, kSeed, kExpertA);
  EXPECT_EQ(
      std::memcmp(handle.device_ring(), expected_a.data(), expected_a.size()),
      0);
}

TEST(MoeStreamSessionTest, BlockedCalibrationDoesNotDelayReads) {
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  auto backend = std::make_unique<ControllableTransferBackend>(
      /*hold_copies=*/true, /*hold_calibration=*/true);
  ControllableTransferBackend* raw_backend = backend.get();

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = false;
  cfg.enable_calibration = true;

  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  // Unblock calibration before session teardown joins the transfer thread.
  struct CalibrationReleaseGuard {
    ControllableTransferBackend* backend;
    ~CalibrationReleaseGuard() { backend->ReleaseCalibration(); }
  } release_guard{raw_backend};

  const auto spec = MakeSpec(/*buffer_id=*/303, /*experts=*/32, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());

  ASSERT_TRUE(raw_backend->WaitForCalibrationEntered(milliseconds(2000)));
  EXPECT_FALSE(session->calibration_ran());

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  // First doorbell miss (cold slots) is served on the host ring within 1 s
  // while calibration stays blocked on the transfer thread.
  SimulateDeviceWindow(mb, sh, {17, 1, 2, 3}, /*step=*/1);
  ASSERT_TRUE(WaitUntil(
      [&] {
        return MoeStreamLoadAcquireI32(&mb->host_id[0]) == 17 &&
               MoeStreamLoadAcquireI32(&mb->host_id[1]) == 1 &&
               MoeStreamLoadAcquireI32(&mb->host_id[2]) == 2 &&
               MoeStreamLoadAcquireI32(&mb->host_id[3]) == 3;
      },
      milliseconds(1000)));

  // Subsequent re-target miss is also served on the host ring within 1 s.
  SimulateDeviceWindow(mb, sh, {23, 1, 2, 3}, /*step=*/2);
  ASSERT_TRUE(WaitUntil(
      [&] { return MoeStreamLoadAcquireI32(&mb->host_id[0]) == 23; },
      milliseconds(1000)));
  const auto expected = MakeSyntheticExpertRecord(spec.layout, kSeed, 23);
  EXPECT_EQ(std::memcmp(handle.host_ring(), expected.data(), expected.size()),
            0);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);
  EXPECT_EQ(raw_backend->StartH2DCountForDst(handle.device_ring()), 0u);
  EXPECT_FALSE(session->calibration_ran());
}

// In-memory ExpertRecordSource serving synthetic "odml.moe_expert_records.v1"
// records with optional per-expert error injection for pool session CPU tests.
class FakeMoePoolRecordSource final : public ExpertRecordSource {
 public:
  FakeMoePoolRecordSource(const ExpertRecordLayout& layout,
                          std::vector<uint8_t> bank, IoExecutor* executor)
      : layout_(layout), bank_(std::move(bank)), executor_(executor) {}

  void FailExpert(uint32_t expert, LiteRtStatus status) {
    fail_expert_.store(static_cast<int32_t>(expert), std::memory_order_release);
    fail_status_.store(status, std::memory_order_release);
  }

  const ExpertRecordLayout& layout() const override { return layout_; }
  bool direct_io() const override { return false; }

  // The reads of a prefix of a record that were asked for: a session reads
  // the records of a pool whole.
  uint64_t prefix_reads() const {
    return prefix_reads_.load(std::memory_order_relaxed);
  }

  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override {
    return Read(expert, dst, layout_.record_stride);
  }

  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override {
    if (executor_ == nullptr) {
      done(ReadRecord(expert, dst));
      return;
    }
    executor_->Submit(
        [this, expert, dst, done = std::move(done)](bool cancelled) {
          done(cancelled ? kLiteRtStatusCancelled : ReadRecord(expert, dst));
        });
  }

  // A prefix is read as one: the first `bytes` of the record and no more.
  LiteRtStatus ReadRecordPrefix(
      uint32_t expert, void* dst, uint32_t bytes,
      weight_loader::streaming::ReadObserver*) override {
    prefix_reads_.fetch_add(1, std::memory_order_relaxed);
    return Read(expert, dst, bytes);
  }

  void ReadRecordPrefixAsync(uint32_t expert, void* dst, uint32_t bytes,
                             std::function<void(LiteRtStatus)> done) override {
    prefix_reads_.fetch_add(1, std::memory_order_relaxed);
    if (executor_ == nullptr) {
      done(Read(expert, dst, bytes));
      return;
    }
    executor_->Submit(
        [this, expert, dst, bytes, done = std::move(done)](bool cancelled) {
          done(cancelled ? kLiteRtStatusCancelled : Read(expert, dst, bytes));
        });
  }

  weight_loader::streaming::StreamCounters counters() const override {
    weight_loader::streaming::StreamCounters c;
    c.reads = reads_.load(std::memory_order_relaxed);
    c.bytes_read = bytes_read_.load(std::memory_order_relaxed);
    c.read_errors = read_errors_.load(std::memory_order_relaxed);
    return c;
  }

 private:
  // Reads the first `bytes` of the record of `expert`.
  LiteRtStatus Read(uint32_t expert, void* dst, uint32_t bytes) {
    if (expert >= layout_.num_experts || dst == nullptr ||
        reinterpret_cast<uintptr_t>(dst) % layout_.record_alignment != 0 ||
        bytes > layout_.record_stride) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (static_cast<int32_t>(expert) ==
        fail_expert_.load(std::memory_order_acquire)) {
      read_errors_.fetch_add(1, std::memory_order_relaxed);
      return fail_status_.load(std::memory_order_acquire);
    }
    const size_t off = static_cast<size_t>(expert) * layout_.record_stride;
    std::memcpy(dst, bank_.data() + off, bytes);
    reads_.fetch_add(1, std::memory_order_relaxed);
    bytes_read_.fetch_add(bytes, std::memory_order_relaxed);
    return kLiteRtStatusOk;
  }

  ExpertRecordLayout layout_;
  std::vector<uint8_t> bank_;
  IoExecutor* executor_;
  std::atomic<uint64_t> prefix_reads_{0};
  std::atomic<int32_t> fail_expert_{-1};
  std::atomic<LiteRtStatus> fail_status_{kLiteRtStatusOk};
  std::atomic<uint64_t> reads_{0};
  std::atomic<uint64_t> bytes_read_{0};
  std::atomic<uint64_t> read_errors_{0};
};

TEST(MoeStreamSessionTest, HostEvictsOnlyUnlistedEntries) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 64;
  constexpr int32_t kHidden = 32;
  constexpr int32_t kPoolSlots = 4;  // minimum pool size == top_k
  // Per-expert raw fields: gate_w=1024, gate_s=256, up_w=1024, up_s=256,
  // down_w=1024, down_s=256 -> payload=3840 -> stride=4096.
  constexpr uint32_t kRecordStride = 4096;

  std::vector<uint8_t> bank(static_cast<size_t>(kExperts) * kRecordStride, 0);
  for (int32_t e = 0; e < kExperts; ++e) {
    uint8_t* rec = bank.data() + static_cast<size_t>(e) * kRecordStride;
    // Tag gate weights byte 0..1023 uniquely per expert so we can verify bytes.
    std::memset(rec, static_cast<uint8_t>(0x20 + e), 1024);
    // Valid FP32 scales at offset 1024 (64 floats), 2304 (64 floats), 3584 (64 floats).
    const float s_val = 0.05f * static_cast<float>(e + 1);
    for (uint32_t off : {1024u, 2304u, 3584u}) {
      for (int i = 0; i < 64; ++i) {
        std::memcpy(rec + off + i * 4, &s_val, sizeof(s_val));
      }
    }
  }

  FakeMoePoolRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeMoePoolRecordSource>(layout, bank, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.heartbeat_period_us = 1000;
  cfg.watchdog_timeout_ms = 2000;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));

  MoeStreamSession::PoolGroupSpec spec;
  spec.external_buffer_id = 77;
  spec.bank_length = static_cast<uint64_t>(kExperts) * kRecordStride;
  spec.experts = kExperts;
  spec.top_k = kTopK;
  spec.model_dim = kDim;
  spec.hidden_dim = kHidden;
  spec.scale_type = 0;
  spec.weight_encoding = 0;
  spec.record_stride = kRecordStride;
  spec.record_alignment = 4096;
  spec.pool_slots = kPoolSlots;

  auto handle = Must(session->AttachPoolGroup(spec));
  LiteRtNvidiaMoePoolMailbox* mb = handle.host_mailbox();
  const int32_t* pool_slot = handle.host_pool_slot();
  const uint8_t* pool_records = handle.host_pool_records();
  const uint64_t slot_stride = handle.pool_slot_stride();

  // Wait for heartbeat to be live.
  ASSERT_TRUE(
      WaitUntil([&] { return MoeStreamLoadAcquireU32(&mb->heartbeat) > 0u; }));

  // Doorbell 1: fill all 4 slots with {0, 1, 2, 3}.
  const int32_t set1[4] = {0, 1, 2, 3};
  ASSERT_EQ(MoePoolRingAndWait(mb, set1, 4), kLiteRtNvidiaMoeStreamOk);
  int32_t slot0_before = MoePoolLoadSlot(pool_slot, 0);
  ASSERT_GE(slot0_before, 0);
  for (int32_t e : set1) {
    const int32_t s = MoePoolLoadSlot(pool_slot, e);
    ASSERT_GE(s, 0);
    ASSERT_LT(s, kPoolSlots);
    EXPECT_EQ(pool_records[static_cast<size_t>(s) * slot_stride],
              static_cast<uint8_t>(0x20 + e));
  }

  // Doorbell 2: keep expert 0 (even though it is the oldest LRU entry!) and
  // load 3 new experts {5, 6, 7}. Host MUST NOT evict listed expert 0, and
  // MUST evict and revoke all 3 unlisted entries {1, 2, 3} before ack.
  const int32_t set2[4] = {0, 5, 6, 7};
  ASSERT_EQ(MoePoolRingAndWait(mb, set2, 4), kLiteRtNvidiaMoeStreamOk);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 0), slot0_before);
  EXPECT_EQ(pool_records[static_cast<size_t>(slot0_before) * slot_stride],
            static_cast<uint8_t>(0x20 + 0));
  for (int32_t evicted : {1, 2, 3}) {
    EXPECT_EQ(MoePoolLoadSlot(pool_slot, evicted), -1);
  }
  for (int32_t kept : set2) {
    const int32_t s = MoePoolLoadSlot(pool_slot, kept);
    ASSERT_GE(s, 0);
    ASSERT_LT(s, kPoolSlots);
    EXPECT_EQ(pool_records[static_cast<size_t>(s) * slot_stride],
              static_cast<uint8_t>(0x20 + kept));
  }

  // Doorbell 3: keep {5, 7} and load {10, 11}; only unlisted {0, 6} evicted.
  const int32_t slot5_before = MoePoolLoadSlot(pool_slot, 5);
  const int32_t slot7_before = MoePoolLoadSlot(pool_slot, 7);
  const int32_t set3[4] = {5, 7, 10, 11};
  ASSERT_EQ(MoePoolRingAndWait(mb, set3, 4), kLiteRtNvidiaMoeStreamOk);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 5), slot5_before);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 7), slot7_before);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 0), -1);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 6), -1);
  EXPECT_GE(MoePoolLoadSlot(pool_slot, 10), 0);
  EXPECT_GE(MoePoolLoadSlot(pool_slot, 11), 0);
  EXPECT_TRUE(session->CheckStatus().HasValue());

  // Error injection: failing expert 14 sets host_status, never publishes
  // pool_slot[14], wakes device with HostFailed, and CheckStatus() fails.
  ASSERT_NE(raw_source, nullptr);
  raw_source->FailExpert(14, kLiteRtStatusErrorFileIO);
  const int32_t set4[4] = {5, 7, 10, 14};
  EXPECT_EQ(MoePoolRingAndWait(mb, set4, 4), kLiteRtNvidiaMoeStreamHostFailed);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 14), -1);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 5), slot5_before);
  EXPECT_EQ(MoePoolLoadSlot(pool_slot, 7), slot7_before);
  auto st = session->CheckStatus();
  ASSERT_FALSE(st.HasValue());
  EXPECT_EQ(st.Error().Status(), kLiteRtStatusErrorFileIO);
}

TEST(MoeStreamSessionTest, MultiLayerPoolBudgetSplitsAcrossExpectedGroups) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 64;
  constexpr int32_t kHidden = 32;
  constexpr uint32_t kRecordStride = 4096;
  // Raw payload 3840 + compact scales/max 512 -> rounded up to 4096 = 8192 B.
  constexpr uint64_t kSlotStride = 8192;

  std::vector<uint8_t> bank(static_cast<size_t>(kExperts) * kRecordStride, 0);
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeMoePoolRecordSource>(layout, bank, exec));
  };

  // Budget holds exactly 2 * top_k = 8 slots across 2 layers.
  MoeStreamSessionConfig cfg;
  cfg.host_staging_bytes = static_cast<int64_t>(8 * kSlotStride);
  cfg.expected_pool_groups = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));

  auto make_pool_spec = [](uint32_t ext_id) {
    MoeStreamSession::PoolGroupSpec spec;
    spec.external_buffer_id = ext_id;
    spec.bank_length = static_cast<uint64_t>(kExperts) * kRecordStride;
    spec.experts = kExperts;
    spec.top_k = kTopK;
    spec.model_dim = kDim;
    spec.hidden_dim = kHidden;
    spec.scale_type = 0;
    spec.weight_encoding = 0;
    spec.record_stride = kRecordStride;
    spec.record_alignment = 4096;
    spec.pool_slots = 0;  // auto-sized from host_staging_bytes
    return spec;
  };

  auto h0 = Must(session->AttachPoolGroup(make_pool_spec(10)));
  auto h1 = Must(session->AttachPoolGroup(make_pool_spec(11)));
  EXPECT_EQ(h0.pool_slot_stride(), kSlotStride);
  EXPECT_EQ(h1.pool_slot_stride(), kSlotStride);
  EXPECT_EQ(h0.pool_slots(), kTopK);
  EXPECT_EQ(h1.pool_slots(), kTopK);
  EXPECT_EQ(session->SnapshotMetrics().pinned_host_bytes,
            static_cast<int64_t>(8 * kSlotStride));
}

TEST(MoeStreamSessionTest, WindowedAndPoolGroupsRejectCollidingIds) {
  constexpr int32_t kExperts = 16;
  constexpr uint32_t kRecordStride = 4096;
  std::vector<uint8_t> pool_bank(static_cast<size_t>(kExperts) * kRecordStride,
                                 0);
  auto factory = [&](uint32_t id, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    if (id == 50 || id == 51) {
      return std::unique_ptr<ExpertRecordSource>(
          std::make_unique<FakeMoePoolRecordSource>(layout, pool_bank, exec));
    }
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));

  auto make_pool = [](uint32_t id) {
    MoeStreamSession::PoolGroupSpec s;
    s.external_buffer_id = id;
    s.bank_length = static_cast<uint64_t>(kExperts) * kRecordStride;
    s.experts = kExperts;
    s.top_k = 4;
    s.model_dim = 64;
    s.hidden_dim = 32;
    s.scale_type = 0;
    s.weight_encoding = 0;
    s.record_stride = kRecordStride;
    s.record_alignment = 4096;
    s.pool_slots = 4;
    return s;
  };

  // Pool first, then windowed with same id -> rejected.
  ASSERT_TRUE(session->AttachPoolGroup(make_pool(50)).HasValue());
  auto w_collide = session->AttachGroup(MakeSpec(/*buffer_id=*/50, 8, 4));
  ASSERT_FALSE(w_collide.HasValue());
  EXPECT_EQ(w_collide.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  // Windowed first, then pool with same id -> rejected.
  ASSERT_TRUE(session->AttachGroup(MakeSpec(/*buffer_id=*/60, 8, 4)).HasValue());
  auto p_collide = session->AttachPoolGroup(make_pool(60));
  ASSERT_FALSE(p_collide.HasValue());
  EXPECT_EQ(p_collide.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

TEST(MoeStreamSessionTest, PoolRejectsNonFiniteRawScaleAsBadRecord) {
  constexpr int32_t kExperts = 8;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kDim = 64;
  constexpr int32_t kHidden = 32;
  constexpr uint32_t kRecordStride = 4096;

  std::vector<uint8_t> bank(static_cast<size_t>(kExperts) * kRecordStride, 0);
  // Write a quiet NaN into expert 3's gate scale (offset 1024).
  const uint32_t nan_bits = 0x7FC00000u;
  std::memcpy(bank.data() + static_cast<size_t>(3) * kRecordStride + 1024,
              &nan_bits, sizeof(nan_bits));

  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeMoePoolRecordSource>(layout, bank, exec));
  };

  MoeStreamSessionConfig cfg;
  cfg.heartbeat_period_us = 1000;
  cfg.watchdog_timeout_ms = 2000;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));

  MoeStreamSession::PoolGroupSpec spec;
  spec.external_buffer_id = 88;
  spec.bank_length = static_cast<uint64_t>(kExperts) * kRecordStride;
  spec.experts = kExperts;
  spec.top_k = kTopK;
  spec.model_dim = kDim;
  spec.hidden_dim = kHidden;
  spec.scale_type = 0;
  spec.weight_encoding = 0;
  spec.record_stride = kRecordStride;
  spec.record_alignment = 4096;
  spec.pool_slots = 4;

  auto handle = Must(session->AttachPoolGroup(spec));
  LiteRtNvidiaMoePoolMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(
      WaitUntil([&] { return MoeStreamLoadAcquireU32(&mb->heartbeat) > 0u; }));

  const int32_t ids[2] = {0, 3};
  EXPECT_EQ(MoePoolRingAndWait(mb, ids, 2), kLiteRtNvidiaMoeStreamHostFailed);
  EXPECT_EQ(MoePoolLoadSlot(handle.host_pool_slot(), 3), -1);
  EXPECT_EQ(MoeStreamStatusError(MoePoolHostLoadHostStatus(mb)),
            kLiteRtNvidiaMoeStreamBadRecord);
  auto st = session->CheckStatus();
  ASSERT_FALSE(st.HasValue());
  EXPECT_EQ(st.Error().Status(), kLiteRtStatusErrorFileIO);
}

// --- Trace and I/O totals ---------------------------------------------------

using Json = nlohmann::json;

#if defined(_WIN32)
int setenv(const char* name, const char* value, int) {
  return _putenv_s(name, value);
}
int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif  // defined(_WIN32)

// Sets an environment variable, or removes it (null), until the end of the
// scope, and then puts back what was there.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      previous_ = previous;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const std::string name_;
  std::optional<std::string> previous_;
};

bool FileExists(const std::string& path) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file != nullptr) {
    std::fclose(file);
  }
  return file != nullptr;
}

// The JSON of the file at `path`: a discarded value if the file is not there
// or does not hold JSON.
Json ReadJsonFile(const std::string& path) {
  std::string text;
  if (std::FILE* file = std::fopen(path.c_str(), "rb")) {
    char chunk[4096];
    size_t read = 0;
    while ((read = std::fread(chunk, 1, sizeof(chunk), file)) > 0) {
      text.append(chunk, read);
    }
    std::fclose(file);
  }
  return Json::parse(text, /*cb=*/nullptr, /*allow_exceptions=*/false);
}

// The events of `trace` with `name`, in the order of the trace.
std::vector<Json> EventsNamed(const Json& trace, const std::string& name) {
  std::vector<Json> events;
  for (const Json& event : trace["traceEvents"]) {
    if (event["name"] == name) {
      events.push_back(event);
    }
  }
  return events;
}

// A factory of sources that read the synthetic bank with kSeed from the file
// at `bank_path`: their reads are reads of the operating system.
MoeStreamSession::SourceFactory FileSourceFactory(std::string bank_path) {
  return
      [bank_path = std::move(bank_path)](
          uint32_t, const ExpertRecordLayout& layout, uint64_t bank_length,
          IoExecutor* exec) -> Expected<std::unique_ptr<ExpertRecordSource>> {
        weight_loader::WeightFileRange range;
        range.path = bank_path.c_str();
        range.length = bank_length;
        weight_loader::streaming::FileSourceOptions options;
        options.executor = exec;
        return weight_loader::streaming::OpenFileExpertRecordSource(
            range, layout, options);
      };
}

// A factory of sources that make the synthetic bank with kSeed up: no file.
MoeStreamSession::SourceFactory FakeSourceFactory() {
  return [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
            IoExecutor* exec) -> Expected<std::unique_ptr<ExpertRecordSource>> {
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec));
  };
}

// Writes the synthetic bank of `spec` to a file of the test and returns its
// path.
std::string WriteBankFile(const MoeStreamSession::GroupSpec& spec,
                          const std::string& name) {
  const std::string path = testing::TempDir() + "/" + name;
  EXPECT_TRUE(
      weight_loader::streaming::stream_testing::WriteSyntheticExpertBankFile(
          path, spec.layout, kSeed));
  return path;
}

// Waits until slot k of the window holds ids[k], in the host ring and, with
// `device`, in the device ring.
bool WaitForWindow(LiteRtNvidiaMoeStreamMailbox* mb,
                   const std::vector<int32_t>& ids, bool device) {
  return WaitUntil([&] {
    for (size_t k = 0; k < ids.size(); ++k) {
      if (MoeStreamLoadAcquireI32(&mb->host_id[k]) != ids[k] ||
          (device && MoeStreamLoadAcquireI32(&mb->device_id[k]) != ids[k])) {
        return false;
      }
    }
    return true;
  });
}

TEST(MoeStreamSessionTest, TraceDumpHasEveryEventAndConsistentTotals) {
  constexpr int kWindow = 4;
  const auto spec = MakeSpec(/*buffer_id=*/21, /*experts=*/16, kWindow);
  const std::string bank_path = WriteBankFile(spec, "trace_dump_bank.bin");

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.debug.trace_path = testing::TempDir() + "/trace_dump.json";
  auto session = Must(MoeStreamSession::Create(
      cfg, FileSourceFactory(bank_path),
      CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true)));
  EXPECT_EQ(session->debug_options().trace_path, cfg.debug.trace_path);
  const std::string trace_path = session->trace_output_path();
  ASSERT_EQ(
      trace_path.compare(0, cfg.debug.trace_path.size(), cfg.debug.trace_path),
      0)
      << trace_path;
  std::remove(trace_path.c_str());

  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  // The initial window, then one doorbell that puts expert 13 in slot 2.
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
  SimulateDeviceWindow(mb, sh, {0, 1, 13, 3}, /*step=*/7);
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 13, 3}, /*device=*/true));
  ASSERT_TRUE(WaitUntil(
      [&] { return session->SnapshotMetrics().h2d_copies == kWindow + 1; }));
  const MoeStreamMetricsSnapshot totals = session->SnapshotMetrics();
  const uint32_t h2d_bytes_per_copy = handle.h2d_bytes_per_copy();

  // Nothing is written while the session serves.
  EXPECT_FALSE(FileExists(trace_path));
  session->Stop();
  ASSERT_TRUE(FileExists(trace_path));
  const Json trace = ReadJsonFile(trace_path);
  ASSERT_FALSE(trace.is_discarded());

  EXPECT_TRUE(trace["clock_sync"].contains("mono_raw_ns"));
  EXPECT_TRUE(trace["clock_sync"].contains("mono_ns"));
  const uint64_t start_ns = trace["clock_sync"]["mono_raw_ns"].get<uint64_t>();

  // Every event has what a trace viewer and an analyzer need, and happened
  // after the session started.
  const Json& events = trace["traceEvents"];
  ASSERT_TRUE(events.is_array());
  for (const Json& event : events) {
    ASSERT_TRUE(event.contains("name"));
    EXPECT_EQ(event["cat"], "moe_stream");
    ASSERT_TRUE(event.contains("ph"));
    ASSERT_TRUE(event.contains("ts"));
    EXPECT_GE(event["ts"].get<double>(), 0.0);
    EXPECT_TRUE(event.contains("pid"));
    EXPECT_TRUE(event.contains("tid"));
    ASSERT_TRUE(event["args"].contains("ts_ns"));
    EXPECT_GE(event["args"]["ts_ns"].get<uint64_t>(), start_ns);
    EXPECT_EQ(event["args"]["group"], 21);
  }

  const std::vector<Json> doorbells = EventsNamed(trace, "doorbell_seen");
  const std::vector<Json> reads = EventsNamed(trace, "io_read");
  const std::vector<Json> host_publishes = EventsNamed(trace, "host_publish");
  const std::vector<Json> queue_waits = EventsNamed(trace, "h2d_queue_wait");
  const std::vector<Json> transfers = EventsNamed(trace, "h2d_transfer");
  const std::vector<Json> device_publishes =
      EventsNamed(trace, "device_publish");
  // One read, one publication and one copy per record: the K of the initial
  // window and the one of the doorbell.
  ASSERT_EQ(doorbells.size(), 1);
  ASSERT_EQ(reads.size(), kWindow + 1);
  ASSERT_EQ(host_publishes.size(), kWindow + 1);
  ASSERT_EQ(queue_waits.size(), kWindow + 1);
  ASSERT_EQ(transfers.size(), kWindow + 1);
  ASSERT_EQ(device_publishes.size(), kWindow + 1);
  EXPECT_EQ(events.size(), 5 * (kWindow + 1) + 1);

  // The totals of the summary are those of the session, and they agree with
  // the events.
  const Json& summary = trace["summary"];
  EXPECT_EQ(summary["total_reads"], kWindow + 1);
  EXPECT_EQ(summary["total_os_read_syscalls"], kWindow + 1);
  EXPECT_EQ(summary["total_short_reads"], 0);
  EXPECT_EQ(summary["total_bytes_read"],
            (kWindow + 1) * uint64_t{spec.layout.record_stride});
  EXPECT_EQ(summary["total_h2d_copies"], kWindow + 1);
  ASSERT_EQ(summary["groups"].size(), 1);
  const Json& group = summary["groups"][0];
  EXPECT_EQ(group["h2d_bytes_per_copy"], h2d_bytes_per_copy);
  EXPECT_EQ(summary["total_h2d_bytes"].get<uint64_t>(),
            summary["total_h2d_copies"].get<uint64_t>() *
                group["h2d_bytes_per_copy"].get<uint64_t>());
  EXPECT_EQ(summary["total_reads"], totals.reads);
  EXPECT_EQ(summary["total_os_read_syscalls"], totals.os_read_syscalls);
  EXPECT_EQ(summary["total_short_reads"], totals.short_reads);
  EXPECT_EQ(summary["total_bytes_read"], totals.bytes_read);
  EXPECT_EQ(summary["total_h2d_copies"], totals.h2d_copies);
  EXPECT_EQ(summary["total_h2d_bytes"], totals.h2d_bytes);
  EXPECT_EQ(summary["direct_io"], totals.direct_io);
  EXPECT_EQ(summary["record_stride"], spec.layout.record_stride);
  EXPECT_EQ(summary["active_payload_bytes"],
            spec.layout.active_payload_bytes());
  EXPECT_EQ(summary["num_events"], events.size());
  EXPECT_EQ(summary["dropped_events"], 0);
  EXPECT_EQ(summary["env_flags"]["LITERT_NVIDIA_MOE_STREAM_TRACE_PATH"], 1);
  EXPECT_EQ(group["group"], 21);
  EXPECT_EQ(group["window"], kWindow);
  EXPECT_EQ(group["num_experts"], 16);
  EXPECT_EQ(group["record_stride"], spec.layout.record_stride);
  EXPECT_EQ(group["active_payload_bytes"], spec.layout.active_payload_bytes());
  EXPECT_EQ(group["direct_io"], totals.direct_io);
  EXPECT_EQ(group["device_ring"], 1);

  // The doorbell: the request of the device, at its step, started one read.
  EXPECT_EQ(doorbells[0]["ph"], "i");
  EXPECT_EQ(doorbells[0]["args"]["seq"], 1);
  EXPECT_EQ(doorbells[0]["args"]["step"], 7);
  EXPECT_EQ(doorbells[0]["args"]["num_actions"], 1);
  const Json server_tid = doorbells[0]["tid"];

  // Every read is one read call that returned all of the record, on a reader
  // thread.
  std::set<int> read_experts;
  for (const Json& read : reads) {
    EXPECT_EQ(read["ph"], "X");
    EXPECT_EQ(read["args"]["syscalls"], 1);
    EXPECT_EQ(read["args"]["short_reads"], 0);
    EXPECT_EQ(read["args"]["status"], 0);
    EXPECT_EQ(read["args"]["bytes"], spec.layout.record_stride);
    EXPECT_EQ(read["args"]["record_stride"], spec.layout.record_stride);
    EXPECT_EQ(read["args"]["direct_io"], totals.direct_io);
    // The read from storage and the check of the scales are inside the span.
    EXPECT_GE(read["args"]["pread_us"].get<double>(), 0.0);
    EXPECT_GE(read["args"]["validate_scales_us"].get<double>(), 0.0);
    EXPECT_LE(read["args"]["pread_us"].get<double>() +
                  read["args"]["validate_scales_us"].get<double>(),
              read["dur"].get<double>() + 0.0015);
    EXPECT_NE(read["tid"], server_tid);
    read_experts.insert(read["args"]["expert"].get<int>());
  }
  EXPECT_EQ(read_experts, (std::set<int>{0, 1, 2, 3, 13}));

  // The server publishes; one other thread copies.
  const Json transfer_tid = transfers[0]["tid"];
  EXPECT_NE(transfer_tid, server_tid);
  for (const Json& event : host_publishes) {
    EXPECT_EQ(event["ph"], "i");
    EXPECT_EQ(event["tid"], server_tid);
  }
  for (const Json& event : device_publishes) {
    EXPECT_EQ(event["ph"], "i");
    EXPECT_EQ(event["tid"], server_tid);
  }
  for (const Json& event : queue_waits) {
    EXPECT_EQ(event["ph"], "X");
    EXPECT_EQ(event["tid"], transfer_tid);
    EXPECT_EQ(event["args"]["bytes"], h2d_bytes_per_copy);
  }
  for (const Json& event : transfers) {
    EXPECT_EQ(event["ph"], "X");
    EXPECT_EQ(event["tid"], transfer_tid);
    EXPECT_EQ(event["args"]["bytes"], h2d_bytes_per_copy);
    EXPECT_EQ(event["args"]["payload_bytes"], spec.layout.payload_bytes());
    EXPECT_EQ(event["args"]["record_stride"], spec.layout.record_stride);
    EXPECT_EQ(event["args"]["status"], 0);
  }

  // The record of the doorbell goes through the stages in their order.
  const auto of_expert_13 = [](const std::vector<Json>& stage) {
    for (const Json& event : stage) {
      if (event["args"]["expert"] == 13) {
        EXPECT_EQ(event["args"]["slot"], 2);
        return event["args"]["ts_ns"].get<uint64_t>();
      }
    }
    ADD_FAILURE() << "no event for expert 13";
    return uint64_t{0};
  };
  const uint64_t doorbell_ns = doorbells[0]["args"]["ts_ns"].get<uint64_t>();
  const uint64_t read_ns = of_expert_13(reads);
  const uint64_t host_publish_ns = of_expert_13(host_publishes);
  const uint64_t queue_ns = of_expert_13(queue_waits);
  const uint64_t transfer_ns = of_expert_13(transfers);
  const uint64_t device_publish_ns = of_expert_13(device_publishes);
  EXPECT_LE(doorbell_ns, read_ns);
  EXPECT_LE(read_ns, host_publish_ns);
  EXPECT_LE(host_publish_ns, queue_ns);
  EXPECT_LE(queue_ns, transfer_ns);
  EXPECT_LE(transfer_ns, device_publish_ns);

  // Stopping again writes nothing again.
  std::remove(trace_path.c_str());
  session->Stop();
  EXPECT_FALSE(FileExists(trace_path));
}

TEST(MoeStreamSessionTest, NoTraceFileByDefault) {
  if (MoeStreamEnvValue(kMoeStreamEnvTracePath)[0] != '\0') {
    GTEST_SKIP() << kMoeStreamEnvTracePath << " is set for this run";
  }
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  EXPECT_TRUE(cfg.debug.trace_path.empty());

  // A traced session before and one after, to see what the session between
  // them leaves behind.
  MoeStreamSessionConfig traced_cfg = cfg;
  traced_cfg.debug.trace_path = testing::TempDir() + "/no_trace_default.json";
  auto before = Must(MoeStreamSession::Create(
      traced_cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));

  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  EXPECT_TRUE(session->debug_options().trace_path.empty());
  EXPECT_EQ(session->trace_output_path(), "");
  const auto spec = MakeSpec(/*buffer_id=*/22, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                            /*device=*/handle.has_device_ring()));
  session->Stop();
  EXPECT_EQ(session->trace_output_path(), "");

  auto after = Must(MoeStreamSession::Create(
      traced_cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  // The session without a trace is not counted among the traced ones: the
  // files of the two traced sessions are consecutive.
  const std::string first = before->trace_output_path();
  const std::string second = after->trace_output_path();
  const std::string& base = traced_cfg.debug.trace_path;
  const uint64_t first_n =
      first == base
          ? 0
          : std::strtoull(first.c_str() + base.size() + 1, nullptr, 10);
  EXPECT_EQ(second, base + "." + std::to_string(first_n + 1));
  before->Stop();
  after->Stop();
  EXPECT_TRUE(FileExists(first));
  EXPECT_TRUE(FileExists(second));
}

TEST(MoeStreamSessionTest, EnvTurnsOnTheTrace) {
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  const std::string env_path = testing::TempDir() + "/env_trace.json";
  std::shared_ptr<MoeStreamSession> traced;
  {
    ScopedEnv env(kMoeStreamEnvTracePath, env_path.c_str());
    traced = Must(MoeStreamSession::Create(cfg, FakeSourceFactory(),
                                           CreateHostMoeStreamDeviceBackend()));
    // The configuration that was passed is not rewritten: the options in
    // effect say what the environment added.
    EXPECT_TRUE(traced->config().debug.trace_path.empty());
    EXPECT_EQ(traced->debug_options().trace_path, env_path);
    EXPECT_EQ(traced->trace_output_path().compare(0, env_path.size(), env_path),
              0)
        << traced->trace_output_path();

    // A path of the configuration goes before that of the environment.
    MoeStreamSessionConfig own = cfg;
    own.debug.trace_path = testing::TempDir() + "/own_trace.json";
    auto session = Must(MoeStreamSession::Create(
        own, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    EXPECT_EQ(session->debug_options().trace_path, own.debug.trace_path);
    EXPECT_EQ(session->trace_output_path().compare(
                  0, own.debug.trace_path.size(), own.debug.trace_path),
              0)
        << session->trace_output_path();
  }
  {
    // The environment is read when a session is created: the next session of
    // the process, without the variable, is not traced, and neither is one
    // with an empty value.
    ScopedEnv unset(kMoeStreamEnvTracePath, nullptr);
    auto session = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    EXPECT_TRUE(session->debug_options().trace_path.empty());
    EXPECT_EQ(session->trace_output_path(), "");
    ScopedEnv empty(kMoeStreamEnvTracePath, "");
    auto other = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    EXPECT_EQ(other->trace_output_path(), "");

    // The session that was created with the variable is still traced.
    const std::string trace_path = traced->trace_output_path();
    std::remove(trace_path.c_str());
    const auto spec = MakeSpec(/*buffer_id=*/23, /*experts=*/16, /*window=*/4);
    auto handle = Must(traced->AttachGroup(spec));
    ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                              /*device=*/handle.has_device_ring()));
    traced->Stop();
    const Json trace = ReadJsonFile(trace_path);
    ASSERT_FALSE(trace.is_discarded());
    EXPECT_EQ(
        trace["summary"]["env_flags"]["LITERT_NVIDIA_MOE_STREAM_TRACE_PATH"],
        1);
    // A source that reads no file makes no read call: its reads are in the
    // trace without any.
    const std::vector<Json> reads = EventsNamed(trace, "io_read");
    ASSERT_EQ(reads.size(), 4);
    for (const Json& read : reads) {
      EXPECT_EQ(read["args"]["syscalls"], 0);
      EXPECT_EQ(read["args"]["status"], 0);
    }
    EXPECT_EQ(trace["summary"]["total_reads"], 4);
    EXPECT_EQ(trace["summary"]["total_os_read_syscalls"], 0);
  }
}

TEST(MoeStreamSessionTest, TwoTracedSessionsWriteTwoFiles) {
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.debug.trace_path = testing::TempDir() + "/two_sessions.json";
  auto first = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  auto second = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  const std::string first_path = first->trace_output_path();
  const std::string second_path = second->trace_output_path();
  // The same path was asked for; the n-th traced session of the process
  // writes it with ".<n>" (the first one of all, plainly).
  const std::string& base = cfg.debug.trace_path;
  EXPECT_NE(first_path, second_path);
  const uint64_t first_n =
      first_path == base
          ? 0
          : std::strtoull(first_path.c_str() + base.size() + 1, nullptr, 10);
  EXPECT_EQ(first_path,
            first_n == 0 ? base : base + "." + std::to_string(first_n));
  EXPECT_EQ(second_path, base + "." + std::to_string(first_n + 1));
  std::remove(first_path.c_str());
  std::remove(second_path.c_str());

  // Each has its own events: the second one served a group, the first none.
  const auto spec = MakeSpec(/*buffer_id=*/24, /*experts=*/16, /*window=*/4);
  auto handle = Must(second->AttachGroup(spec));
  ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                            /*device=*/handle.has_device_ring()));
  second->Stop();
  EXPECT_TRUE(FileExists(second_path));
  EXPECT_FALSE(FileExists(first_path));
  first->Stop();
  const Json first_trace = ReadJsonFile(first_path);
  const Json second_trace = ReadJsonFile(second_path);
  ASSERT_FALSE(first_trace.is_discarded());
  ASSERT_FALSE(second_trace.is_discarded());
  // A session without a group has a trace too, an empty one.
  EXPECT_EQ(first_trace["traceEvents"].size(), 0);
  EXPECT_EQ(first_trace["summary"]["groups"].size(), 0);
  EXPECT_EQ(first_trace["summary"]["total_reads"], 0);
  EXPECT_EQ(EventsNamed(second_trace, "io_read").size(), 4);
  EXPECT_EQ(second_trace["summary"]["groups"].size(), 1);
}

// A trace that cannot be written does not keep a session from stopping.
TEST(MoeStreamSessionTest, TraceToAMissingDirectoryStillStops) {
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.debug.trace_path =
      testing::TempDir() + "/no_such_directory/session_trace.json";
  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  const auto spec = MakeSpec(/*buffer_id=*/25, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                            /*device=*/handle.has_device_ring()));
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
  EXPECT_FALSE(FileExists(session->trace_output_path()));
  // Stopped as any session: the mailbox says so.
  EXPECT_NE(MoeStreamHostLoadHostStatus(handle.host_mailbox()), 0u);
}

// A traced session that is stopped while reads are in flight writes a trace
// that is whole.
TEST(MoeStreamSessionTest, TraceOfASessionStoppedWithReadsInFlight) {
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory =
      [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
          IoExecutor* exec) -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    src->BlockReads();
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.debug.trace_path = testing::TempDir() + "/in_flight_trace.json";
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  const std::string trace_path = session->trace_output_path();
  std::remove(trace_path.c_str());
  const auto spec = MakeSpec(/*buffer_id=*/26, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  // Two of the four reads of the initial window hold both reader threads;
  // the other two wait for a thread.
  ASSERT_NE(raw_source, nullptr);
  ASSERT_TRUE(raw_source->WaitForBlockedReads(2));
  std::thread releaser([&] {
    std::this_thread::sleep_for(milliseconds(50));
    raw_source->ReleaseReads();
  });
  session->Stop();
  releaser.join();
  const Json trace = ReadJsonFile(trace_path);
  ASSERT_FALSE(trace.is_discarded());
  // The reads that ran are in the trace; those that were cancelled before
  // they started are not.
  const size_t reads = EventsNamed(trace, "io_read").size();
  EXPECT_GE(reads, 2);
  EXPECT_LE(reads, 4);
  EXPECT_EQ(trace["summary"]["num_events"], trace["traceEvents"].size());
  EXPECT_EQ(trace["summary"]["total_reads"], reads);
}

TEST(MoeStreamSessionTest, SnapshotCountsOsReadSyscalls) {
  constexpr int kWindow = 4;
  const auto spec = MakeSpec(/*buffer_id=*/27, /*experts=*/16, kWindow);
  const std::string bank_path = WriteBankFile(spec, "snapshot_bank.bin");
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  {
    // Sources that read a file: one read call per record.
    auto session = Must(MoeStreamSession::Create(
        cfg, FileSourceFactory(bank_path),
        CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true)));
    MoeStreamMetricsSnapshot totals = session->SnapshotMetrics();
    EXPECT_EQ(totals.os_read_syscalls, 0);
    EXPECT_EQ(totals.short_reads, 0);
    EXPECT_EQ(totals.h2d_bytes, 0);
    auto handle = Must(session->AttachGroup(spec));
    ASSERT_TRUE(handle.has_device_ring());
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
    ASSERT_TRUE(WaitUntil(
        [&] { return session->SnapshotMetrics().h2d_copies == kWindow; }));
    totals = session->SnapshotMetrics();
    EXPECT_EQ(totals.reads, kWindow);
    EXPECT_EQ(totals.os_read_syscalls, kWindow);
    EXPECT_EQ(totals.short_reads, 0);
    EXPECT_EQ(totals.h2d_copies, kWindow);
    EXPECT_GT(handle.h2d_bytes_per_copy(), 0u);
    EXPECT_LE(handle.h2d_bytes_per_copy(), spec.layout.record_stride);
    EXPECT_EQ(totals.h2d_bytes, int64_t{kWindow} * handle.h2d_bytes_per_copy());

    // Two more records by a doorbell.
    SimulateDeviceWindow(mb, handle.device_shadow(), {9, 1, 2, 12},
                         /*step=*/1);
    ASSERT_TRUE(WaitForWindow(mb, {9, 1, 2, 12}, /*device=*/true));
    ASSERT_TRUE(WaitUntil(
        [&] { return session->SnapshotMetrics().h2d_copies == kWindow + 2; }));
    totals = session->SnapshotMetrics();
    EXPECT_EQ(totals.reads, kWindow + 2);
    EXPECT_EQ(totals.os_read_syscalls, kWindow + 2);
    EXPECT_EQ(totals.short_reads, 0);
    EXPECT_EQ(totals.h2d_bytes,
              int64_t{kWindow + 2} * handle.h2d_bytes_per_copy());
    EXPECT_TRUE(session->CheckStatus().HasValue());
  }
  {
    // A source that reads no file makes no read call, and without a device
    // ring nothing is copied.
    MoeStreamSessionConfig host_only = cfg;
    host_only.device_cache_bytes = 0;
    auto session = Must(MoeStreamSession::Create(
        host_only, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    auto handle = Must(session->AttachGroup(spec));
    EXPECT_FALSE(handle.has_device_ring());
    ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                              /*device=*/false));
    const MoeStreamMetricsSnapshot totals = session->SnapshotMetrics();
    EXPECT_EQ(totals.reads, kWindow);
    EXPECT_EQ(totals.os_read_syscalls, 0);
    EXPECT_EQ(totals.short_reads, 0);
    EXPECT_EQ(totals.h2d_copies, 0);
    EXPECT_EQ(totals.h2d_bytes, 0);
  }
}

// The NVTX switch is an option of the session like the others. In a build
// without CUDA, as this test is, it emits nothing; the session serves the same.
TEST(MoeStreamSessionTest, NvtxSwitchComesFromConfigOrEnvironment) {
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  const auto nvtx_of = [](const MoeStreamSessionConfig& config) {
    auto session = Must(MoeStreamSession::Create(
        config, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    return session->debug_options().nvtx;
  };
  {
    ScopedEnv unset(kMoeStreamEnvNvtx, nullptr);
    EXPECT_FALSE(nvtx_of(cfg));
    MoeStreamSessionConfig on = cfg;
    on.debug.nvtx = true;
    EXPECT_TRUE(nvtx_of(on));
  }
  {
    ScopedEnv one(kMoeStreamEnvNvtx, "1");
    EXPECT_TRUE(nvtx_of(cfg));
  }
  // Only "1" is on.
  for (const char* off : {"", "0", "1 ", "01", "true", "yes"}) {
    ScopedEnv set(kMoeStreamEnvNvtx, off);
    EXPECT_FALSE(nvtx_of(cfg)) << "'" << off << "'";
    // The configuration turns it on whatever the environment says.
    MoeStreamSessionConfig on = cfg;
    on.debug.nvtx = true;
    EXPECT_TRUE(nvtx_of(on));
  }

  // A session with the switch on, traced: it serves its window and a
  // doorbell, and its trace says that the switch was on.
  ScopedEnv one(kMoeStreamEnvNvtx, "1");
  MoeStreamSessionConfig traced = cfg;
  traced.io_threads = 2;
  traced.debug.trace_path = testing::TempDir() + "/nvtx_trace.json";
  const auto spec = MakeSpec(/*buffer_id=*/28, /*experts=*/16, /*window=*/4);
  auto session = Must(MoeStreamSession::Create(
      traced, FileSourceFactory(WriteBankFile(spec, "nvtx_bank.bin")),
      CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true)));
  EXPECT_TRUE(session->debug_options().nvtx);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
  SimulateDeviceWindow(mb, handle.device_shadow(), {0, 11, 2, 3}, /*step=*/1);
  ASSERT_TRUE(WaitForWindow(mb, {0, 11, 2, 3}, /*device=*/true));
  const auto expected = MakeSyntheticExpertRecord(spec.layout, kSeed, 11);
  EXPECT_EQ(std::memcmp(handle.host_ring() + spec.layout.record_stride,
                        expected.data(), expected.size()),
            0);
  EXPECT_TRUE(session->CheckStatus().HasValue());
  const std::string trace_path = session->trace_output_path();
  session->Stop();
  const Json trace = ReadJsonFile(trace_path);
  ASSERT_FALSE(trace.is_discarded());
  EXPECT_EQ(trace["summary"]["env_flags"]["LITERT_NVIDIA_MOE_STREAM_NVTX"], 1);
  EXPECT_EQ(EventsNamed(trace, "io_read").size(), 5);
}

// --- Payload-only copies and the fast poll ----------------------------------

// The host backend, noting what the session asks of StartH2D.
class H2dRecordingBackend final : public MoeStreamDeviceBackend {
 public:
  struct Copy {
    const void* dst_device = nullptr;
    const void* src_host = nullptr;
    size_t bytes = 0;
  };

  H2dRecordingBackend()
      : inner_(
            CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true)) {}

  Expected<void> InitTransferThread() override {
    return inner_->InitTransferThread();
  }
  void ShutdownTransferThread() override { inner_->ShutdownTransferThread(); }
  bool SupportsDeviceTier() const override { return true; }
  Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) override {
    return inner_->AllocateMapped(size, alignment);
  }
  void FreeMapped(const MoeStreamMappedAllocation& alloc) override {
    inner_->FreeMapped(alloc);
  }
  Expected<MoeStreamDeviceAllocation> AllocateDevice(
      size_t size, size_t alignment) override {
    return inner_->AllocateDevice(size, alignment);
  }
  void FreeDevice(const MoeStreamDeviceAllocation& alloc) override {
    inner_->FreeDevice(alloc);
  }
  Expected<void> UploadInitial(void* dst_device, const void* src_host,
                               size_t bytes) override {
    return inner_->UploadInitial(dst_device, src_host, bytes);
  }
  Expected<MoeStreamAsyncCopyHandle> StartH2D(void* dst_device,
                                              const void* src_host,
                                              size_t bytes) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      copies_.push_back(Copy{dst_device, src_host, bytes});
    }
    return inner_->StartH2D(dst_device, src_host, bytes);
  }
  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) override {
    return inner_->PollCopyComplete(handle);
  }
  Expected<uint32_t> CalibrateHeartbeatPolls(
      const void* mailbox_heartbeat_dev, uint32_t target_ticks,
      uint32_t max_polls, uint32_t* measured_ticks) override {
    return inner_->CalibrateHeartbeatPolls(mailbox_heartbeat_dev, target_ticks,
                                           max_polls, measured_ticks);
  }

  std::vector<Copy> copies() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return copies_;
  }

 private:
  const std::unique_ptr<MoeStreamDeviceBackend> inner_;
  mutable std::mutex mutex_;
  std::vector<Copy> copies_;
};

// The bytes that a session reads from storage and copies to the device for a
// record of a windowed group: its payload rounded up to 4096 bytes
// (ExpertRecordLayout::aligned_payload_bytes()) by default, and all of the
// record with the switch off. The environment decides when it says "0" or
// "1", the configuration when the environment says nothing.
TEST(MoeStreamSessionTest, PayloadOnlyIsTheDefaultAndTrimsReadAndCopy) {
  constexpr int kWindow = 4;
  constexpr uint8_t kStale = 0xEE;
  struct Case {
    const char* name;
    ExpertRecordLayout layout;
  };
  // Records of 16 KiB. The canonical layout has its payload in the first
  // block; the other one has the gate codes last, after a gap, so that its
  // payload ends in the second block.
  Case canonical{
      "canonical",
      MakeSpec(1, /*experts=*/16, kWindow, /*record_alignment=*/16384).layout};
  Case reordered{"gate codes last", canonical.layout};
  reordered.layout.down_packed_offset = 0;
  reordered.layout.gate_scale_offset = 256;
  reordered.layout.down_scale_offset = 320;
  reordered.layout.gate_packed_offset = 5000;
  ASSERT_EQ(canonical.layout.record_stride, 16384);
  ASSERT_EQ(canonical.layout.payload_bytes(), 640);
  ASSERT_EQ(canonical.layout.aligned_payload_bytes(), 4096);
  ASSERT_EQ(reordered.layout.payload_bytes(), 5256);
  ASSERT_EQ(reordered.layout.aligned_payload_bytes(), 8192);

  // How the switch is set, and whether records are trimmed then.
  struct Mode {
    const char* name;
    const char* env;  // null: not set
    bool set_config;
    bool config;
    bool trimmed;
  };
  const Mode modes[] = {
      {"default", nullptr, false, false, true},
      {"configuration off", nullptr, true, false, false},
      {"configuration on", nullptr, true, true, true},
      {"environment 0", "0", false, false, false},
      {"environment 0, configuration on", "0", true, true, false},
      {"environment 1, configuration off", "1", true, false, true},
  };

  uint32_t buffer_id = 400;
  for (const Case& c : {canonical, reordered}) {
    const ExpertRecordLayout& layout = c.layout;
    const size_t stride = layout.record_stride;
    const uint32_t aligned = layout.aligned_payload_bytes();
    ASSERT_LT(aligned, stride);
    for (const Mode& mode : modes) {
      SCOPED_TRACE(testing::Message() << c.name << ", " << mode.name);
      ScopedEnv env(kMoeStreamEnvH2dPayloadOnly, mode.env);
      MoeStreamSessionConfig cfg;
      cfg.io_threads = 2;
      cfg.enable_calibration = false;
      if (mode.set_config) {
        cfg.debug.h2d_payload_only = mode.config;
      }
      FakeExpertRecordSource* raw_source = nullptr;
      auto factory = [&](uint32_t, const ExpertRecordLayout& source_layout,
                         uint64_t, IoExecutor* exec)
          -> Expected<std::unique_ptr<ExpertRecordSource>> {
        auto src = std::make_unique<FakeExpertRecordSource>(source_layout,
                                                            kSeed, exec);
        raw_source = src.get();
        return std::unique_ptr<ExpertRecordSource>(std::move(src));
      };
      auto backend = std::make_unique<H2dRecordingBackend>();
      H2dRecordingBackend* raw_backend = backend.get();
      auto session =
          Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
      ASSERT_EQ(session->debug_options().h2d_payload_only, mode.trimmed);
      // What one read asks of the source, and what one copy carries.
      const size_t bytes = mode.trimmed ? aligned : stride;

      MoeStreamSession::GroupSpec spec;
      spec.external_buffer_id = buffer_id++;
      spec.window = kWindow;
      spec.layout = layout;
      spec.bank_length = layout.bank_bytes();
      auto handle = Must(session->AttachGroup(spec));
      ASSERT_TRUE(handle.has_device_ring());
      ASSERT_NE(raw_source, nullptr);
      EXPECT_EQ(handle.read_bytes_per_record(), bytes);
      EXPECT_EQ(handle.h2d_bytes_per_copy(), bytes);
      EXPECT_EQ(handle.record_stride(), stride);

      LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
      ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
      ASSERT_TRUE(WaitUntil(
          [&] { return session->SnapshotMetrics().h2d_copies == kWindow; }));
      // Nothing is read or copied now. Mark what follows the aligned payload
      // in slot 1 of both rings, to see whether the next read and the next
      // copy into the slot reach it.
      uint8_t* host_slot_1 = const_cast<uint8_t*>(handle.host_ring()) + stride;
      uint8_t* device_slot_1 =
          const_cast<uint8_t*>(handle.device_ring()) + stride;
      std::memset(host_slot_1 + aligned, kStale, stride - aligned);
      std::memset(device_slot_1 + aligned, kStale, stride - aligned);
      SimulateDeviceWindow(mb, handle.device_shadow(), {0, 9, 2, 3},
                           /*step=*/1);
      ASSERT_TRUE(WaitForWindow(mb, {0, 9, 2, 3}, /*device=*/true));
      ASSERT_TRUE(WaitUntil([&] {
        return session->SnapshotMetrics().h2d_copies == kWindow + 1;
      }));

      // Every read asked the source for the bytes of the mode.
      std::vector<uint32_t> read = raw_source->read_log();
      std::sort(read.begin(), read.end());
      EXPECT_EQ(read, (std::vector<uint32_t>{0, 1, 2, 3, 9}));
      EXPECT_EQ(raw_source->read_bytes_log(),
                std::vector<uint32_t>(kWindow + 1,
                                      static_cast<uint32_t>(bytes)));
      // Every copy is of the same bytes, from the host slot to the device
      // slot of the same index: the slots stay a stride apart.
      const std::vector<H2dRecordingBackend::Copy> copies =
          raw_backend->copies();
      ASSERT_EQ(copies.size(), kWindow + 1);
      std::vector<int> copies_of_slot(kWindow, 0);
      for (const H2dRecordingBackend::Copy& copy : copies) {
        EXPECT_EQ(copy.bytes, bytes);
        const ptrdiff_t offset =
            static_cast<const uint8_t*>(copy.dst_device) - handle.device_ring();
        ASSERT_GE(offset, 0);
        ASSERT_EQ(offset % stride, 0);
        const size_t slot = static_cast<size_t>(offset) / stride;
        ASSERT_LT(slot, kWindow);
        ++copies_of_slot[slot];
        EXPECT_EQ(static_cast<const uint8_t*>(copy.src_host),
                  handle.host_ring() + slot * stride);
      }
      EXPECT_EQ(copies_of_slot, (std::vector<int>{1, 2, 1, 1}));

      // Every slot of both rings holds what was read of its record, which
      // has every field of it.
      const int32_t ids[kWindow] = {0, 9, 2, 3};
      for (int k = 0; k < kWindow; ++k) {
        const auto record = MakeSyntheticExpertRecord(layout, kSeed, ids[k]);
        ASSERT_GE(bytes, layout.payload_bytes());
        EXPECT_EQ(
            std::memcmp(handle.host_ring() + k * stride, record.data(), bytes),
            0)
            << "slot " << k;
        EXPECT_EQ(std::memcmp(handle.device_ring() + k * stride, record.data(),
                              bytes),
                  0)
            << "slot " << k;
      }
      // What follows the aligned payload in slot 1: a trimmed read and a
      // trimmed copy left the marks; the read and the copy of the record put
      // the padding of the record (zeros) there.
      for (size_t i = aligned; i < stride; ++i) {
        ASSERT_EQ(host_slot_1[i], mode.trimmed ? kStale : 0) << "byte " << i;
        ASSERT_EQ(device_slot_1[i], mode.trimmed ? kStale : 0) << "byte " << i;
      }

      const MoeStreamMetricsSnapshot totals = session->SnapshotMetrics();
      EXPECT_EQ(totals.reads, kWindow + 1);
      EXPECT_EQ(totals.bytes_read, int64_t{kWindow + 1} * bytes);
      EXPECT_EQ(totals.h2d_copies, kWindow + 1);
      EXPECT_EQ(totals.h2d_bytes, int64_t{kWindow + 1} * bytes);
      EXPECT_EQ(totals.errors, 0);
      EXPECT_TRUE(session->CheckStatus().HasValue());
    }
  }
}

// A record whose payload ends in its last block is read and copied whole,
// trimmed or not: there is nothing to leave out.
TEST(MoeStreamSessionTest, PayloadOnlyReadsAndCopiesAFullRecordWhole) {
  ScopedEnv env(kMoeStreamEnvH2dPayloadOnly, nullptr);
  ExpertRecordLayout layout = MakeSpec(1, /*experts=*/16, /*window=*/4).layout;
  layout.down_packed_offset = 0;
  layout.gate_scale_offset = 256;
  layout.down_scale_offset = 320;
  layout.gate_packed_offset = layout.record_stride - 256 - 10;
  ASSERT_EQ(layout.payload_bytes(), layout.record_stride - 10);
  ASSERT_EQ(layout.aligned_payload_bytes(), layout.record_stride);
  // Also the canonical layout in records of one block, which every other test
  // of this file reads: its 640 bytes of payload take the block.
  const ExpertRecordLayout small =
      MakeSpec(1, /*experts=*/16, /*window=*/4).layout;
  ASSERT_EQ(small.aligned_payload_bytes(), small.record_stride);

  uint32_t buffer_id = 410;
  for (const ExpertRecordLayout& l : {layout, small}) {
    MoeStreamSessionConfig cfg;
    cfg.enable_calibration = false;
    cfg.debug.h2d_payload_only = true;
    FakeExpertRecordSource* raw_source = nullptr;
    auto factory = [&](uint32_t, const ExpertRecordLayout& source_layout,
                       uint64_t, IoExecutor* exec)
        -> Expected<std::unique_ptr<ExpertRecordSource>> {
      auto src =
          std::make_unique<FakeExpertRecordSource>(source_layout, kSeed, exec);
      raw_source = src.get();
      return std::unique_ptr<ExpertRecordSource>(std::move(src));
    };
    auto backend = std::make_unique<H2dRecordingBackend>();
    H2dRecordingBackend* raw_backend = backend.get();
    auto session =
        Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
    ASSERT_TRUE(session->debug_options().h2d_payload_only);
    MoeStreamSession::GroupSpec spec;
    spec.external_buffer_id = buffer_id++;
    spec.window = 4;
    spec.layout = l;
    spec.bank_length = l.bank_bytes();
    auto handle = Must(session->AttachGroup(spec));
    EXPECT_EQ(handle.h2d_bytes_per_copy(), l.record_stride);
    EXPECT_EQ(handle.read_bytes_per_record(), l.record_stride);
    ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                              /*device=*/true));
    ASSERT_TRUE(
        WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 4; }));
    ASSERT_NE(raw_source, nullptr);
    EXPECT_EQ(raw_source->read_bytes_log(),
              std::vector<uint32_t>(4, l.record_stride));
    for (const H2dRecordingBackend::Copy& copy : raw_backend->copies()) {
      EXPECT_EQ(copy.bytes, l.record_stride);
    }
    for (int k = 0; k < 4; ++k) {
      const auto record = MakeSyntheticExpertRecord(l, kSeed, k);
      EXPECT_EQ(std::memcmp(handle.device_ring() + k * l.record_stride,
                            record.data(), record.size()),
                0);
    }
  }
}

// The source of a pool group has a layout that stands for its records, not
// one that describes them: its payload says nothing about theirs. So a pool
// record is read whole, also when the records of windowed groups are trimmed.
TEST(MoeStreamSessionTest, PoolGroupsAlwaysReadWholeRecords) {
  ScopedEnv env(kMoeStreamEnvH2dPayloadOnly, nullptr);
  constexpr int32_t kExperts = 8;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;
  // Raw fields of an expert, INT4 codes and FP32 scales: gate codes 4096
  // bytes at 0, gate scales 1024 at 4096, up codes 4096 at 5120, up scales
  // 1024 at 9216, down codes 4096 at 10240, down scales 1024 at 14336: 15360
  // bytes of payload in a record of four blocks.
  constexpr uint32_t kRecordStride = 16384;
  constexpr size_t kCodeOffsets[3] = {0, 5120, 10240};
  constexpr size_t kScaleOffsets[3] = {4096, 9216, 14336};

  std::vector<uint8_t> bank(static_cast<size_t>(kExperts) * kRecordStride, 0);
  for (int32_t e = 0; e < kExperts; ++e) {
    uint8_t* rec = bank.data() + static_cast<size_t>(e) * kRecordStride;
    for (int p = 0; p < 3; ++p) {
      // Codes that tell the expert, the field and the byte.
      for (size_t i = 0; i < 4096; ++i) {
        rec[kCodeOffsets[p] + i] =
            static_cast<uint8_t>(0x11 * (e + 1) + 0x40 * p + i * 7);
      }
      const float scale = 0.05f * static_cast<float>(e + 1);
      for (size_t i = 0; i < 1024 / sizeof(scale); ++i) {
        std::memcpy(rec + kScaleOffsets[p] + i * sizeof(scale), &scale,
                    sizeof(scale));
      }
    }
  }

  FakeMoePoolRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeMoePoolRecordSource>(layout, bank, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  // Windowed records are trimmed in this session.
  ASSERT_TRUE(session->debug_options().h2d_payload_only);

  MoeStreamSession::PoolGroupSpec spec;
  spec.external_buffer_id = 78;
  spec.bank_length = static_cast<uint64_t>(kExperts) * kRecordStride;
  spec.experts = kExperts;
  spec.top_k = kTopK;
  spec.model_dim = kDim;
  spec.hidden_dim = kHidden;
  spec.scale_type = 0;
  spec.weight_encoding = 0;
  spec.record_stride = kRecordStride;
  spec.record_alignment = 4096;
  spec.pool_slots = kTopK;
  auto handle = Must(session->AttachPoolGroup(spec));
  ASSERT_NE(raw_source, nullptr);
  // The layout that the source was given would trim these records to their
  // first block, were it taken for theirs.
  ASSERT_LT(raw_source->layout().aligned_payload_bytes(), kRecordStride);

  LiteRtNvidiaMoePoolMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(
      WaitUntil([&] { return MoeStreamLoadAcquireU32(&mb->heartbeat) > 0u; }));
  const int32_t ids[kTopK] = {0, 3, 5, 7};
  ASSERT_EQ(MoePoolRingAndWait(mb, ids, kTopK), kLiteRtNvidiaMoeStreamOk);

  // Every read was of a whole record, and none of a prefix of one.
  EXPECT_EQ(raw_source->prefix_reads(), 0u);
  const auto counters = raw_source->counters();
  EXPECT_EQ(counters.reads, static_cast<uint64_t>(kTopK));
  EXPECT_EQ(counters.bytes_read, uint64_t{kTopK} * kRecordStride);
  // And the codes of every field are in the pool, also those of the fields
  // that lie beyond the first block of the record. (INT4 codes are used
  // where they were read.)
  const uint8_t* pool_records = handle.host_pool_records();
  const uint64_t slot_stride = handle.pool_slot_stride();
  for (const int32_t e : ids) {
    const int32_t slot = MoePoolLoadSlot(handle.host_pool_slot(), e);
    ASSERT_GE(slot, 0);
    const uint8_t* got = pool_records + static_cast<size_t>(slot) * slot_stride;
    const uint8_t* want = bank.data() + static_cast<size_t>(e) * kRecordStride;
    for (int p = 0; p < 3; ++p) {
      EXPECT_EQ(
          std::memcmp(got + kCodeOffsets[p], want + kCodeOffsets[p], 4096), 0)
          << "expert " << e << " field " << p;
    }
  }
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

// The transfer thread publishes the copies that are complete when it first
// looks and the copies that take long, whether it looks again at once after
// a copy started (`fast_poll`, the default) or sleeps between its looks.
void ExpectFastAndSlowCopiesArePublished(bool fast_poll, uint32_t buffer_id) {
  constexpr int kWindow = 4;
  ScopedEnv env(kMoeStreamEnvFastH2dPoll, nullptr);
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.debug.fast_h2d_poll = fast_poll;
  const auto spec = MakeSpec(buffer_id, /*experts=*/32, kWindow);
  const size_t stride = spec.layout.record_stride;
  const auto device_slot_holds = [&](const MoeStreamSession::GroupHandle& h,
                                     int slot, int32_t expert) {
    const auto record = MakeSyntheticExpertRecord(spec.layout, kSeed, expert);
    return std::memcmp(h.device_ring() + slot * stride, record.data(),
                       h.h2d_bytes_per_copy()) == 0;
  };
  {
    // Copies that are complete the first time they are polled.
    auto session = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(),
        std::make_unique<ControllableTransferBackend>(/*hold_copies=*/false)));
    EXPECT_EQ(session->debug_options().fast_h2d_poll, fast_poll);
    auto handle = Must(session->AttachGroup(spec));
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
    SimulateDeviceWindow(mb, handle.device_shadow(), {20, 1, 2, 21},
                         /*step=*/1);
    ASSERT_TRUE(WaitForWindow(mb, {20, 1, 2, 21}, /*device=*/true));
    ASSERT_TRUE(WaitUntil(
        [&] { return session->SnapshotMetrics().h2d_copies == kWindow + 2; }));
    const int32_t ids[kWindow] = {20, 1, 2, 21};
    for (int k = 0; k < kWindow; ++k) {
      EXPECT_TRUE(device_slot_holds(handle, k, ids[k])) << k;
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
  }
  {
    // Copies that complete when the test says.
    auto backend =
        std::make_unique<ControllableTransferBackend>(/*hold_copies=*/true);
    ControllableTransferBackend* raw_backend = backend.get();
    auto session = Must(
        MoeStreamSession::Create(cfg, FakeSourceFactory(), std::move(backend)));
    auto handle = Must(session->AttachGroup(spec));
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/false));
    const auto device_slot = [&](int slot) -> const void* {
      return handle.device_ring() + slot * stride;
    };
    for (int k = 0; k < kWindow; ++k) {
      ASSERT_TRUE(raw_backend->WaitForStartH2DCount(device_slot(k), 1u));
      EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[k]), -1);
    }
    // One that is let go as soon as it has started: published.
    raw_backend->ReleaseCopy(raw_backend->TokensForDst(device_slot(0))[0]);
    ASSERT_TRUE(WaitUntil(
        [&] { return MoeStreamLoadAcquireI32(&mb->device_id[0]) == 0; }));
    EXPECT_TRUE(device_slot_holds(handle, 0, 0));
    // One that is held for far longer than the fast poll lasts: not
    // published while it is held, and published when it completes.
    std::this_thread::sleep_for(milliseconds(5));
    EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[1]), -1);
    raw_backend->ReleaseCopy(raw_backend->TokensForDst(device_slot(1))[0]);
    ASSERT_TRUE(WaitUntil(
        [&] { return MoeStreamLoadAcquireI32(&mb->device_id[1]) == 1; }));
    EXPECT_TRUE(device_slot_holds(handle, 1, 1));
    // A copy that starts after the thread went back to its usual period.
    std::this_thread::sleep_for(milliseconds(5));
    SimulateDeviceWindow(mb, handle.device_shadow(), {25, 1, 2, 3},
                         /*step=*/1);
    ASSERT_TRUE(raw_backend->WaitForStartH2DCount(device_slot(0), 2u));
    raw_backend->ReleaseCopy(raw_backend->TokensForDst(device_slot(0))[1]);
    ASSERT_TRUE(WaitUntil(
        [&] { return MoeStreamLoadAcquireI32(&mb->device_id[0]) == 25; }));
    EXPECT_TRUE(device_slot_holds(handle, 0, 25));
    EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 3);
    EXPECT_TRUE(session->CheckStatus().HasValue());

    // Two copies never complete: stopping does not wait for them.
    EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[2]), -1);
    EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[3]), -1);
    session->Stop();
    EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[2]), -1);
    EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 3);
  }
}

TEST(MoeStreamSessionTest, FastH2dPollPublishesFastAndSlowCopies) {
  ExpectFastAndSlowCopiesArePublished(/*fast_poll=*/true, /*buffer_id=*/420);
}

TEST(MoeStreamSessionTest, SleepingH2dPollPublishesFastAndSlowCopies) {
  ExpectFastAndSlowCopiesArePublished(/*fast_poll=*/false, /*buffer_id=*/421);
}

// A copy that is still queued when its slot is asked for another record is
// not started: it would carry bytes that are being overwritten, to a slot
// that waits for another record. Only the copy of the record that the slot
// ends up with reaches the backend.
TEST(MoeStreamSessionTest, SupersededQueuedCopyIsNotStarted) {
  ScopedEnv env(kMoeStreamEnvH2dPayloadOnly, nullptr);
  // The transfer thread is held in the calibration, so that copies queue up
  // behind it; copies complete as soon as they are polled.
  auto backend = std::make_unique<ControllableTransferBackend>(
      /*hold_copies=*/false, /*hold_calibration=*/true);
  ControllableTransferBackend* raw_backend = backend.get();
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = false;
  cfg.enable_calibration = true;
  auto session = Must(MoeStreamSession::Create(cfg, FakeSourceFactory(),
                                               std::move(backend)));
  const auto spec = MakeSpec(/*buffer_id=*/303, /*experts=*/16, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  ASSERT_TRUE(raw_backend->WaitForCalibrationEntered());
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  const size_t stride = spec.layout.record_stride;
  const void* slot0_dev = handle.device_ring();
  const void* slot1_dev = handle.device_ring() + stride;
  constexpr int32_t kExpertA = 3;
  constexpr int32_t kExpertB = 7;
  constexpr int32_t kExpertC = 11;

  // A and 1 are read and published on the host ring; their copies queue.
  SimulateDeviceWindow(mb, sh, {kExpertA, 1}, /*step=*/1);
  ASSERT_TRUE(WaitForWindow(mb, {kExpertA, 1}, /*device=*/false));
  // Slot 0 is asked for B, and then for C, while the copy of A is queued.
  SimulateDeviceWindow(mb, sh, {kExpertB, 1}, /*step=*/2);
  ASSERT_TRUE(WaitForWindow(mb, {kExpertB, 1}, /*device=*/false));
  SimulateDeviceWindow(mb, sh, {kExpertC, 1}, /*step=*/3);
  ASSERT_TRUE(WaitForWindow(mb, {kExpertC, 1}, /*device=*/false));
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot0_dev), 0u);
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot1_dev), 0u);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[1]), -1);

  // The transfer thread comes back: the device ring gets C and 1.
  raw_backend->ReleaseCalibration();
  ASSERT_TRUE(WaitForWindow(mb, {kExpertC, 1}, /*device=*/true));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 2; }));
  // One copy into each slot: the queued copy of A never started, and there
  // never was one of B.
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot0_dev), 1u);
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot1_dev), 1u);
  const MoeStreamMetricsSnapshot totals = session->SnapshotMetrics();
  EXPECT_EQ(totals.h2d_copies, 2);
  EXPECT_EQ(totals.h2d_bytes, 2 * int64_t{handle.h2d_bytes_per_copy()});
  EXPECT_EQ(totals.errors, 0);
  const auto record_c = MakeSyntheticExpertRecord(spec.layout, kSeed, kExpertC);
  const auto record_1 = MakeSyntheticExpertRecord(spec.layout, kSeed, 1);
  EXPECT_EQ(std::memcmp(handle.device_ring(), record_c.data(),
                        handle.h2d_bytes_per_copy()),
            0);
  EXPECT_EQ(std::memcmp(handle.device_ring() + stride, record_1.data(),
                        handle.h2d_bytes_per_copy()),
            0);
  EXPECT_TRUE(session->CheckStatus().HasValue());

  // The slot is promoted again after that, as any other.
  SimulateDeviceWindow(mb, sh, {kExpertA, 1}, /*step=*/4);
  ASSERT_TRUE(WaitForWindow(mb, {kExpertA, 1}, /*device=*/true));
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot0_dev), 2u);
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 3; }));
}

// Pauses the server thread of `session` and gives it the time to see that:
// what is posted after this is not looked at until the server is resumed.
void PauseServerAndWait(MoeStreamSession* session) {
  session->PauseServerForTest(true);
  std::this_thread::sleep_for(milliseconds(2));
}

// What a session did with a sequence of windows, for a comparison of two
// sessions that got the same sequence.
struct ServedWindows {
  std::vector<uint32_t> reads;  // the experts read, sorted
  MoeStreamMetricsSnapshot totals;
  std::vector<int32_t> final_host_ids;
};

// The windows of HintedDoorbellEqualsFullScan: 300 windows of 6 slots over
// 40 experts. Most steps change one slot, some change several, some change
// none, and some bring back an expert that the window held before.
std::vector<std::vector<int32_t>> RandomWindows() {
  constexpr int kWindow = 6;
  constexpr int kExperts = 40;
  weight_loader::streaming::stream_testing::SyntheticRandom random(0x51D);
  std::vector<int32_t> window = {0, 1, 2, 3, 4, 5};
  std::vector<std::vector<int32_t>> windows;
  const auto fresh_expert = [&] {
    for (;;) {
      const int32_t e = static_cast<int32_t>(random.Next() % kExperts);
      if (std::find(window.begin(), window.end(), e) == window.end()) {
        return e;
      }
    }
  };
  for (int step = 0; step < 300; ++step) {
    const uint64_t kind = random.Next() % 10;
    const int changes =
        kind < 6 ? 1 : kind < 8 ? 2 + static_cast<int>(random.Next() % 3) : 0;
    for (int c = 0; c < changes; ++c) {
      window[random.Next() % kWindow] = fresh_expert();
    }
    windows.push_back(window);
  }
  return windows;
}

// Serves `windows` with a session of its own. `hinted`: the doorbells say
// which slot changed, as those of the kernels do; otherwise they say nothing
// and the server reads every wanted id. Every `coalesce_every`-th step (0:
// never) the server is paused while two windows are posted, so that it sees
// two doorbells as one.
void ServeWindows(const std::vector<std::vector<int32_t>>& windows, bool hinted,
                  int coalesce_every, uint32_t buffer_id, ServedWindows* out) {
  constexpr int kWindow = 6;
  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  const auto spec = MakeSpec(buffer_id, /*experts=*/40, kWindow);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3, 4, 5}, /*device=*/true));

  const auto post = [&](const std::vector<int32_t>& ids, uint32_t step) {
    if (hinted) {
      SimulateDeviceWindowHinted(mb, sh, ids, step);
    } else {
      SimulateDeviceWindow(mb, sh, ids, step);
    }
  };
  for (size_t i = 0; i < windows.size(); ++i) {
    const bool coalesce = coalesce_every > 0 && i + 1 < windows.size() &&
                          i % coalesce_every == coalesce_every - 1;
    if (coalesce) {
      // Two doorbells while the server does not look: it sees the second
      // sequence number, and the hint of the second doorbell alone.
      PauseServerAndWait(session.get());
      post(windows[i], static_cast<uint32_t>(i + 1));
      ++i;
      post(windows[i], static_cast<uint32_t>(i + 1));
      session->PauseServerForTest(false);
    } else {
      post(windows[i], static_cast<uint32_t>(i + 1));
    }
    // The window is served before the next one is posted, so that both
    // sessions see the same doorbells.
    ASSERT_TRUE(WaitForWindow(mb, windows[i], /*device=*/true)) << "step " << i;
    ASSERT_TRUE(WaitUntil([&] {
      return MoeStreamLoadAcquireU32(&mb->served_seq) ==
             MoeStreamLoadAcquireU32(&mb->request_seq);
    })) << "step " << i;
  }
  ASSERT_TRUE(session->CheckStatus().HasValue());
  ASSERT_NE(raw_source, nullptr);
  out->reads = raw_source->read_log();
  std::sort(out->reads.begin(), out->reads.end());
  out->totals = session->SnapshotMetrics();
  for (int k = 0; k < kWindow; ++k) {
    out->final_host_ids.push_back(MoeStreamLoadAcquireI32(&mb->host_id[k]));
  }
}

// A server that reads the one wanted id that a doorbell names does what a
// server that reads the window does: the same reads, the same counters, the
// same windows. When doorbells run together, or a hint is not that of the
// doorbell, it reads the window.
TEST(MoeStreamSessionTest, HintedDoorbellEqualsFullScan) {
  const std::vector<std::vector<int32_t>> windows = RandomWindows();
  ServedWindows full_scan;
  ServedWindows hinted;
  ServedWindows hinted_coalesced;
  ASSERT_NO_FATAL_FAILURE(ServeWindows(windows, /*hinted=*/false,
                                       /*coalesce_every=*/0, 440, &full_scan));
  ASSERT_NO_FATAL_FAILURE(ServeWindows(windows, /*hinted=*/true,
                                       /*coalesce_every=*/0, 441, &hinted));
  ASSERT_NO_FATAL_FAILURE(ServeWindows(windows, /*hinted=*/true,
                                       /*coalesce_every=*/7, 442,
                                       &hinted_coalesced));

  // How many doorbells the windows ring, and how many of them change one
  // slot.
  int64_t doorbells = 0;
  int64_t single_slot_doorbells = 0;
  std::vector<int32_t> previous = {0, 1, 2, 3, 4, 5};
  for (const std::vector<int32_t>& window : windows) {
    int changed = 0;
    for (size_t k = 0; k < window.size(); ++k) {
      changed += window[k] != previous[k] ? 1 : 0;
    }
    doorbells += changed > 0 ? 1 : 0;
    single_slot_doorbells += changed == 1 ? 1 : 0;
    previous = window;
  }
  ASSERT_GT(single_slot_doorbells, 100);
  ASSERT_GT(doorbells, single_slot_doorbells + 20);

  // Without hints every doorbell is a scan of the window; with them, every
  // doorbell that changed one slot read that slot alone.
  EXPECT_EQ(full_scan.totals.doorbells, doorbells);
  EXPECT_EQ(full_scan.totals.hinted_doorbells, 0);
  EXPECT_EQ(hinted.totals.doorbells, doorbells);
  EXPECT_EQ(hinted.totals.hinted_doorbells, single_slot_doorbells);

  // The same was served.
  EXPECT_EQ(hinted.reads, full_scan.reads);
  EXPECT_EQ(hinted.final_host_ids, full_scan.final_host_ids);
  EXPECT_EQ(hinted.final_host_ids, windows.back());
  EXPECT_EQ(hinted.totals.reads, full_scan.totals.reads);
  EXPECT_EQ(hinted.totals.prefetches, full_scan.totals.prefetches);
  EXPECT_EQ(hinted.totals.cache_hits, full_scan.totals.cache_hits);
  EXPECT_EQ(hinted.totals.cache_misses, full_scan.totals.cache_misses);
  EXPECT_EQ(hinted.totals.reselect_hits, full_scan.totals.reselect_hits);
  EXPECT_EQ(hinted.totals.bypassed_doorbells,
            full_scan.totals.bypassed_doorbells);
  EXPECT_EQ(hinted.totals.h2d_copies, full_scan.totals.h2d_copies);
  EXPECT_EQ(hinted.totals.errors, 0);

  // Doorbells that ran together were served by scans, and the window that
  // the device ends with is the same. (An expert that came and went between
  // two looks of the server is not read: fewer reads, never others.)
  EXPECT_EQ(hinted_coalesced.final_host_ids, windows.back());
  EXPECT_EQ(hinted_coalesced.totals.doorbells, doorbells);
  EXPECT_LT(hinted_coalesced.totals.hinted_doorbells,
            hinted.totals.hinted_doorbells);
  EXPECT_GT(hinted_coalesced.totals.hinted_doorbells, 0);
  EXPECT_LE(hinted_coalesced.totals.reads, full_scan.totals.reads);
  EXPECT_EQ(hinted_coalesced.totals.errors, 0);
}

// A hint that is not that of the doorbell being served is not used: the
// server reads the window. Here the hint word names slots that did not
// change, with the sequence number of another doorbell, with no sequence
// number, and with a slot that the window does not have.
TEST(MoeStreamSessionTest, ForeignHintIsNotUsed) {
  constexpr int kWindow = 4;
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  const auto spec = MakeSpec(/*buffer_id=*/443, /*experts=*/32, kWindow);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));

  // Rings doorbell `seq`, which changes slot 2 to `expert`, with `hint` in
  // the hint word.
  const auto ring = [&](uint32_t seq, int32_t expert, uint32_t hint) {
    MoeStreamStoreRelaxedI32(&mb->want_id[2], expert);
    MoeStreamStoreRelaxedU32(&mb->changed_slot_hint, hint);
    MOE_STREAM_FENCE();
    MoeStreamStoreReleaseU32(&mb->request_seq, seq);
  };
  // The hint of doorbell 1 says slot 0, which did not change.
  ring(1, 10, MoeStreamPackHint(1u, 1u));
  // A host that trusts it reads slot 0 and does not see slot 2. That is what
  // the hint is for when it is true: here it is not, and this is the one
  // case in which the window is not served. The device never writes such a
  // hint; the cases below are the ones that it can write.
  ASSERT_TRUE(WaitUntil(
      [&] { return MoeStreamLoadAcquireU32(&mb->served_seq) == 1u; }));
  EXPECT_EQ(session->SnapshotMetrics().hinted_doorbells, 1);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->host_id[2]), 2);

  // The hint of another doorbell (an old one, or one that is not yet rung).
  ring(2, 11, MoeStreamPackHint(1u, 1u));
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 11, 3}, /*device=*/true));
  ring(3, 12, MoeStreamPackHint(4u, 1u));
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 12, 3}, /*device=*/true));
  // No hint, and a hint that says many.
  ring(4, 13, 0u);
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 13, 3}, /*device=*/true));
  ring(5, 14, MoeStreamPackHint(5u, LITERT_NVIDIA_MOE_STREAM_HINT_MANY));
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 14, 3}, /*device=*/true));
  // A slot that the window does not have.
  ring(6, 15, MoeStreamPackHint(6u, kWindow + 1));
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 15, 3}, /*device=*/true));
  ring(7, 16, MoeStreamPackHint(7u, 256u));
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 16, 3}, /*device=*/true));
  // Two doorbells in one look, the second with a hint of its own.
  PauseServerAndWait(session.get());
  ring(8, 17, MoeStreamPackHint(8u, 3u));
  MoeStreamStoreRelaxedI32(&mb->want_id[0], 20);
  MoeStreamStoreRelaxedU32(&mb->changed_slot_hint, MoeStreamPackHint(9u, 1u));
  MOE_STREAM_FENCE();
  MoeStreamStoreReleaseU32(&mb->request_seq, 9u);
  session->PauseServerForTest(false);
  ASSERT_TRUE(WaitForWindow(mb, {20, 1, 17, 3}, /*device=*/true));
  // None of these was served from a hint.
  EXPECT_EQ(session->SnapshotMetrics().hinted_doorbells, 1);
  // The true hint of one doorbell is.
  ring(10, 18, MoeStreamPackHint(10u, 3u));
  ASSERT_TRUE(WaitForWindow(mb, {20, 1, 18, 3}, /*device=*/true));
  EXPECT_EQ(session->SnapshotMetrics().hinted_doorbells, 2);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

// How long the server thread spins comes from the configuration, or from the
// environment, which has to give a number of microseconds.
TEST(MoeStreamSessionTest, ServerSpinEnv) {
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  const auto create = [](const MoeStreamSessionConfig& config) {
    return MoeStreamSession::Create(config, FakeSourceFactory(),
                                    CreateHostMoeStreamDeviceBackend());
  };
  const auto spin_of = [&](const MoeStreamSessionConfig& config) {
    return Must(create(config))->debug_options().server_spin_us;
  };
  MoeStreamSessionConfig no_spin = cfg;
  no_spin.debug.server_spin_us = 0;
  MoeStreamSessionConfig short_spin = cfg;
  short_spin.debug.server_spin_us = 250;
  {
    ScopedEnv unset(kMoeStreamEnvServerSpinUs, nullptr);
    EXPECT_EQ(MoeStreamDebugOptions().server_spin_us, 100000);
    EXPECT_EQ(spin_of(cfg), 100000);
    EXPECT_EQ(spin_of(no_spin), 0);
    EXPECT_EQ(spin_of(short_spin), 250);
    // The configuration is checked as the environment is.
    MoeStreamSessionConfig bad = cfg;
    bad.debug.server_spin_us = -1;
    auto negative = create(bad);
    ASSERT_FALSE(negative.HasValue());
    EXPECT_EQ(negative.Error().Status(), kLiteRtStatusErrorInvalidArgument);
    bad.debug.server_spin_us = kMoeStreamMaxServerSpinUs + 1;
    EXPECT_FALSE(create(bad).HasValue());
    bad.debug.server_spin_us = kMoeStreamMaxServerSpinUs;
    EXPECT_EQ(spin_of(bad), kMoeStreamMaxServerSpinUs);
  }
  // A number in the environment replaces the configuration.
  struct Valid {
    const char* value;
    int32_t spin_us;
  };
  for (const Valid& v : {Valid{"0", 0}, Valid{"1", 1}, Valid{"5000", 5000},
                         Valid{"010", 10}, Valid{"60000000", 60000000}}) {
    SCOPED_TRACE(v.value);
    ScopedEnv env(kMoeStreamEnvServerSpinUs, v.value);
    EXPECT_EQ(spin_of(cfg), v.spin_us);
    EXPECT_EQ(spin_of(no_spin), v.spin_us);
    EXPECT_EQ(spin_of(short_spin), v.spin_us);
  }
  // Anything else fails the session: a value that is not what was meant
  // must not run as if it were.
  for (const char* value : {
#if !defined(_WIN32)
           // An empty value: where the test can set one.
           "",
#endif
           "abc", "-1", "+5", "5 ", " 5", "1e3", "0x10", "5us", "1.5",
           "60000001", "99999999999999999999"}) {
    SCOPED_TRACE(testing::Message() << "'" << value << "'");
    ScopedEnv env(kMoeStreamEnvServerSpinUs, value);
    auto session = create(cfg);
    ASSERT_FALSE(session.HasValue());
    EXPECT_EQ(session.Error().Status(), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(session.Error().Message().find(kMoeStreamEnvServerSpinUs),
              std::string::npos);
  }

  // A session serves its windows with either policy, and its trace says
  // which it had.
  uint32_t buffer_id = 450;
  for (const char* value : {"0", "20000"}) {
    SCOPED_TRACE(value);
    ScopedEnv env(kMoeStreamEnvServerSpinUs, value);
    MoeStreamSessionConfig traced = cfg;
    traced.io_threads = 2;
    traced.debug.trace_path =
        testing::TempDir() + "/server_spin_trace_" + value + ".json";
    auto session = Must(create(traced));
    const auto spec = MakeSpec(buffer_id++, /*experts=*/32, /*window=*/4);
    auto handle = Must(session->AttachGroup(spec));
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
    // Twenty doorbells that change one slot each.
    std::vector<int32_t> ids = {0, 1, 2, 3};
    for (int step = 0; step < 20; ++step) {
      ids[step % 4] = 4 + step;
      SimulateDeviceWindowHinted(mb, handle.device_shadow(), ids,
                                 static_cast<uint32_t>(step + 1));
      ASSERT_TRUE(WaitForWindow(mb, ids, /*device=*/true)) << step;
      // Longer than the spin of the second session, now and then, so that
      // its thread goes to sleep and comes back.
      if (step % 5 == 4) {
        std::this_thread::sleep_for(milliseconds(30));
      }
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
    const std::string trace_path = session->trace_output_path();
    session->Stop();
    const Json trace = ReadJsonFile(trace_path);
    ASSERT_FALSE(trace.is_discarded());
    EXPECT_EQ(trace["summary"]["server_spin_us"], std::atoi(value));
    EXPECT_EQ(trace["summary"]["total_hinted_doorbells"], 20);
  }
}

// Each mover of LUT cache records has two names, the default that divides
// the records between them has one, and no other value runs as if it were
// one of them: "0" once measured the default against itself.
TEST(MoeStreamSessionTest, PushEnvIsParsedStrictly) {
  for (const char* value : {static_cast<const char*>(nullptr), "", "auto"}) {
    SCOPED_TRACE(testing::Message() << "'" << (value ? value : "(unset)")
                                    << "'");
    auto mode = ParseMoeStreamPushMode(value);
    ASSERT_TRUE(mode.HasValue()) << mode.Error().Message();
    EXPECT_EQ(*mode, MoeStreamPushMode::kAuto);
  }
  for (const char* value : {"kernel", "1"}) {
    SCOPED_TRACE(value);
    auto mode = ParseMoeStreamPushMode(value);
    ASSERT_TRUE(mode.HasValue()) << mode.Error().Message();
    EXPECT_EQ(*mode, MoeStreamPushMode::kKernel);
  }
  EXPECT_STREQ(MoeStreamPushModeName(MoeStreamPushMode::kAuto), "auto");
  EXPECT_STREQ(MoeStreamPushModeName(MoeStreamPushMode::kKernel), "kernel");
  EXPECT_STREQ(MoeStreamPushModeName(MoeStreamPushMode::kCopyEngine), "copy");
  for (const char* value : {"copy", "0"}) {
    SCOPED_TRACE(value);
    auto mode = ParseMoeStreamPushMode(value);
    ASSERT_TRUE(mode.HasValue()) << mode.Error().Message();
    EXPECT_EQ(*mode, MoeStreamPushMode::kCopyEngine);
  }
  const char* const kBad[] = {"Copy",  "COPY", "Kernel", "2",    "-1", "Auto",
                              "01",    "00",   "copy ",  " copy", "kernel\n",
                              "true",  "off",  "dma",    "copy,kernel"};
  for (const char* value : kBad) {
    SCOPED_TRACE(testing::Message() << "'" << value << "'");
    auto mode = ParseMoeStreamPushMode(value);
    ASSERT_FALSE(mode.HasValue());
    EXPECT_EQ(mode.Error().Status(), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(mode.Error().Message().find(kMoeStreamEnvPush),
              std::string::npos);
    EXPECT_NE(mode.Error().Message().find(value), std::string::npos);
  }

  // A session is not created with a value that selects nothing, whatever its
  // backend; it is with every value that selects a mover.
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  const auto create = [&cfg] {
    return MoeStreamSession::Create(cfg, FakeSourceFactory(),
                                    CreateHostMoeStreamDeviceBackend());
  };
  for (const char* value : kBad) {
    SCOPED_TRACE(testing::Message() << "'" << value << "'");
    ScopedEnv env(kMoeStreamEnvPush, value);
    auto session = create();
    ASSERT_FALSE(session.HasValue());
    EXPECT_EQ(session.Error().Status(), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(session.Error().Message().find(kMoeStreamEnvPush),
              std::string::npos);
  }
  for (const char* value : {static_cast<const char*>(nullptr), "", "auto",
                            "kernel", "1", "copy", "0"}) {
    SCOPED_TRACE(testing::Message() << "'" << (value ? value : "(unset)")
                                    << "'");
    ScopedEnv env(kMoeStreamEnvPush, value);
    auto session = create();
    EXPECT_TRUE(session.HasValue());
  }
}

// The geometry of the cache I/O ring and of the host tier's chunks is checked
// when the session is created.
TEST(MoeStreamSessionTest, CacheRingAndChunkConfigIsValidated) {
  MoeStreamSessionConfig base;
  base.enable_calibration = false;
  EXPECT_EQ(base.cache_ring_bytes, 0);
  EXPECT_EQ(base.cache_ring_granule_bytes, 256 << 10);
  EXPECT_EQ(base.cache_host_chunk_bytes, 128 << 20);
  EXPECT_EQ(base.cache_host_grow_duty_pct, 100);
  EXPECT_EQ(base.cache_host_grow_idle_us, 50000);
  EXPECT_EQ(base.cache_host_grow_retry_ms, 1000);
  const auto create = [](const MoeStreamSessionConfig& config) {
    return MoeStreamSession::Create(config, FakeSourceFactory(),
                                    CreateHostMoeStreamDeviceBackend());
  };
  struct Case {
    int64_t ring;
    int32_t granule;
    int64_t chunk;
    bool ok;
  };
  for (const Case& c : {Case{0, 256 << 10, 32 << 20, true},
                        Case{0, 4096, 1, true},
                        Case{4096, 4096, 4096, true},
                        Case{int64_t{8} << 30, 2 << 20, int64_t{4} << 30, true},
                        Case{0, 2048, 32 << 20, false},
                        Case{0, 4 << 20, 32 << 20, false},
                        Case{0, 12288, 32 << 20, false},
                        Case{0, 0, 32 << 20, false},
                        Case{0, -4096, 32 << 20, false},
                        Case{-1, 256 << 10, 32 << 20, false},
                        Case{4096, 8192, 32 << 20, false},
                        Case{0, 256 << 10, 0, false},
                        Case{0, 256 << 10, -1, false}}) {
    SCOPED_TRACE(testing::Message() << "ring=" << c.ring << " granule="
                                    << c.granule << " chunk=" << c.chunk);
    MoeStreamSessionConfig config = base;
    config.cache_ring_bytes = c.ring;
    config.cache_ring_granule_bytes = c.granule;
    config.cache_host_chunk_bytes = c.chunk;
    auto session = create(config);
    EXPECT_EQ(session.HasValue(), c.ok);
    if (!session.HasValue()) {
      EXPECT_EQ(session.Error().Status(), kLiteRtStatusErrorInvalidArgument);
    }
  }
  // How a host tier grows: its share of the time, the idle time that lifts
  // it, and the first wait after a chunk that could not be pinned.
  struct Growth {
    int32_t duty;
    int64_t idle_us;
    int32_t retry_ms;
    bool ok;
  };
  for (const Growth& g :
       {Growth{25, 50000, 1000, true}, Growth{1, 0, 1, true},
        Growth{100, int64_t{1} << 40, 60000, true},
        Growth{0, 50000, 1000, false}, Growth{101, 50000, 1000, false},
        Growth{-25, 50000, 1000, false}, Growth{25, -1, 1000, false},
        Growth{25, 50000, 0, false}, Growth{25, 50000, -1000, false}}) {
    SCOPED_TRACE(testing::Message() << "duty=" << g.duty << " idle_us="
                                    << g.idle_us << " retry_ms=" << g.retry_ms);
    MoeStreamSessionConfig config = base;
    config.cache_host_grow_duty_pct = g.duty;
    config.cache_host_grow_idle_us = g.idle_us;
    config.cache_host_grow_retry_ms = g.retry_ms;
    auto session = create(config);
    EXPECT_EQ(session.HasValue(), g.ok);
    if (!session.HasValue()) {
      EXPECT_EQ(session.Error().Status(), kLiteRtStatusErrorInvalidArgument);
    }
  }
}

// One line with the counters, the backend, the ring and the switches, also
// for a session that has no cache group to report.
TEST(MoeStreamSessionTest, DebugMetricsLineWithoutCacheGroups) {
  ScopedEnv no_spin(kMoeStreamEnvServerSpinUs, nullptr);
  ScopedEnv no_push(kMoeStreamEnvPush, nullptr);
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.debug.server_spin_us = 250;
  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  const std::string line = session->DebugMetricsLine();
  EXPECT_EQ(line.find('\n'), std::string::npos) << line;
  // The host backend has no push kernel: it copies.
  for (const char* part :
       {"reads=0 bytes_read=0 ", " hits=0 misses=0 evictions=0 bank_hits=0 "
                                 "bank_fills=0 inline_fills=0 ",
        " | backend: started=0 completed=0 ",
        " push_kernel=0 push_copy=0 | ring: ",
        " | ring: cap=0 granule=0 inflight=0 ",
        " | cfg: push=copy server_spin_us=250 host_chunk=134217728 "
        "grow_duty=100 "
        "inline_fill_max=- n0=- "
        "bank_width=-"}) {
    EXPECT_NE(line.find(part), std::string::npos) << part << "\nin: " << line;
  }
  // The same after Stop(): nothing that it reads is gone.
  session->Stop();
  EXPECT_NE(session->DebugMetricsLine().find(" | cfg: push=copy "),
            std::string::npos);
}

// The switches of reads and copies have defaults (on). Each comes from the
// environment when it says "0" or "1", and from the configuration when the
// environment says anything else or nothing.
TEST(MoeStreamSessionTest, TristateEnvSwitches) {
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  const auto options_of = [](const MoeStreamSessionConfig& config) {
    auto session = Must(MoeStreamSession::Create(
        config, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    return session->debug_options();
  };
  // A switch: its variable, and its value in the options of a session.
  struct Switch {
    const char* name;
    const char* env;
    bool MoeStreamDebugOptions::* field;
  };
  const Switch switches[] = {
      {"payload only", kMoeStreamEnvH2dPayloadOnly,
       &MoeStreamDebugOptions::h2d_payload_only},
      {"fast poll", kMoeStreamEnvFastH2dPoll,
       &MoeStreamDebugOptions::fast_h2d_poll},
      {"ready table", kMoeStreamEnvVramReadyTable,
       &MoeStreamDebugOptions::vram_ready_table},
#if defined(__linux__)
      {"use io_uring", kMoeStreamEnvUseIoUring,
       &MoeStreamDebugOptions::use_io_uring},
#endif
  };
  {
    ScopedEnv no_payload(kMoeStreamEnvH2dPayloadOnly, nullptr);
    ScopedEnv no_poll(kMoeStreamEnvFastH2dPoll, nullptr);
    ScopedEnv no_table(kMoeStreamEnvVramReadyTable, nullptr);
    ScopedEnv no_uring(kMoeStreamEnvUseIoUring, nullptr);
    for (const Switch& s : switches) {
      SCOPED_TRACE(s.name);
      // The switch after this one: a switch changes no other.
      const Switch& other =
          switches[(&s - &switches[0] + 1) % std::size(switches)];
      MoeStreamSessionConfig off = cfg;
      off.debug.*s.field = false;
      // What the environment says about a switch that it does not set.
      EXPECT_EQ(MoeStreamEnvTristate(s.env), -1);
      // The default, and the configuration.
      EXPECT_TRUE(MoeStreamDebugOptions().*s.field);
      EXPECT_TRUE(options_of(cfg).*s.field);
      EXPECT_FALSE(options_of(off).*s.field);
      EXPECT_TRUE(options_of(off).*other.field);
      {
        // "1" turns the switch on, whatever the configuration.
        ScopedEnv on(s.env, "1");
        EXPECT_EQ(MoeStreamEnvTristate(s.env), 1);
        EXPECT_TRUE(options_of(cfg).*s.field);
        EXPECT_TRUE(options_of(off).*s.field);
        EXPECT_TRUE(options_of(cfg).*other.field);
      }
      {
        // "0" turns it off, whatever the configuration, and no other switch.
        ScopedEnv zero(s.env, "0");
        EXPECT_EQ(MoeStreamEnvTristate(s.env), 0);
        EXPECT_FALSE(options_of(cfg).*s.field);
        EXPECT_FALSE(options_of(off).*s.field);
        EXPECT_TRUE(options_of(cfg).*other.field);
      }
      // Anything else says nothing: the configuration holds.
      for (const char* nothing : {"", "1 ", " 0", "01", "00", "2", "true",
                                  "false"}) {
        SCOPED_TRACE(testing::Message() << "'" << nothing << "'");
        ScopedEnv garbage(s.env, nothing);
        EXPECT_EQ(MoeStreamEnvTristate(s.env), -1);
        EXPECT_TRUE(options_of(cfg).*s.field);
        EXPECT_FALSE(options_of(off).*s.field);
      }
      // Unset again: the next session is as before.
      EXPECT_TRUE(options_of(cfg).*s.field);
    }
  }

  // The trace of a session says which of them were on, and what its reads
  // and copies carried: here records of 16 KiB with one block of payload.
  uint32_t buffer_id = 430;
  for (const char* value : {static_cast<const char*>(nullptr), "0"}) {
    const bool on = value == nullptr;
    SCOPED_TRACE(on ? "default" : "environment 0");
    ScopedEnv payload(kMoeStreamEnvH2dPayloadOnly, value);
    ScopedEnv poll(kMoeStreamEnvFastH2dPoll, value);
    ScopedEnv table(kMoeStreamEnvVramReadyTable, value);
    ScopedEnv uring(kMoeStreamEnvUseIoUring, value);
    MoeStreamSessionConfig traced = cfg;
    traced.debug.trace_path = testing::TempDir() + "/h2d_switches_trace_" +
                              (on ? "default" : "off") + ".json";
    auto session = Must(MoeStreamSession::Create(
        traced, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    const auto spec = MakeSpec(buffer_id++, /*experts=*/16, /*window=*/4,
                               /*record_alignment=*/16384);
    const uint32_t stride = spec.layout.record_stride;
    const uint32_t aligned = spec.layout.aligned_payload_bytes();
    ASSERT_EQ(stride, 16384);
    ASSERT_EQ(aligned, 4096);
    const uint32_t bytes = on ? aligned : stride;
    auto handle = Must(session->AttachGroup(spec));
    ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                              /*device=*/true));
    ASSERT_TRUE(
        WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 4; }));
    const std::string trace_path = session->trace_output_path();
    session->Stop();
    const Json trace = ReadJsonFile(trace_path);
    ASSERT_FALSE(trace.is_discarded());
    const Json& flags = trace["summary"]["env_flags"];
    EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_H2D_PAYLOAD_ONLY"], on ? 1 : 0);
    EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_FAST_H2D_POLL"], on ? 1 : 0);
    EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_VRAM_READY_TABLE"], on ? 1 : 0);
#if defined(__linux__)
    EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_USE_IO_URING"], on ? 1 : 0);
#else
    EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_USE_IO_URING"], 0);
#endif
    const Json& group = trace["summary"]["groups"][0];
    EXPECT_EQ(group["device_ready_table"], on ? 1 : 0);
    EXPECT_EQ(group["record_stride"], stride);
    EXPECT_EQ(group["read_bytes_per_record"], bytes);
    EXPECT_EQ(group["h2d_bytes_per_copy"], bytes);
    EXPECT_EQ(trace["summary"]["total_bytes_read"], 4 * uint64_t{bytes});
    EXPECT_EQ(trace["summary"]["total_h2d_bytes"], 4 * uint64_t{bytes});
    const std::vector<Json> reads = EventsNamed(trace, "io_read");
    EXPECT_EQ(reads.size(), 4);
    for (const Json& read : reads) {
      EXPECT_EQ(read["args"]["bytes"], bytes);
      EXPECT_EQ(read["args"]["record_stride"], stride);
    }
    const std::vector<Json> transfers = EventsNamed(trace, "h2d_transfer");
    EXPECT_EQ(transfers.size(), 4);
    for (const Json& transfer : transfers) {
      EXPECT_EQ(transfer["args"]["bytes"], bytes);
      EXPECT_EQ(transfer["args"]["record_stride"], stride);
    }
  }
}

// --- Frozen window ----------------------------------------------------------

// The reference router drives the mailbox of a session, as the router kernel
// does on a device, with logits that bring a new expert at every step. With
// the window frozen the session has nothing to do: no doorbell, no read, no
// copy. The same logits without the freeze read a record per step.
TEST(MoeStreamSessionTest, FrozenWindowDoesNoIo) {
  constexpr int kWindow = 4;
  constexpr int kExperts = 32;
  constexpr int kSteps = 20;
  uint32_t buffer_id = 500;
  for (const bool freeze : {true, false}) {
    SCOPED_TRACE(freeze);
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    auto session = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(),
        CreateHostMoeStreamDeviceBackend(/*supports_device_tier=*/true)));
    const auto spec = MakeSpec(buffer_id++, kExperts, kWindow);
    auto handle = Must(session->AttachGroup(spec));
    ASSERT_TRUE(handle.has_device_ring());
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
    // The initial window is loaded, as it is in either arm of a comparison.
    ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
    ASSERT_TRUE(WaitUntil(
        [&] { return session->SnapshotMetrics().h2d_copies == kWindow; }));
    const MoeStreamMetricsSnapshot before = session->SnapshotMetrics();
    EXPECT_EQ(before.reads, kWindow);
    EXPECT_EQ(before.doorbells, 0);

    weight_loader::streaming::WindowedRouterParams params;
    params.num_experts = kExperts;
    params.window_size = kWindow;
    params.rows = 1;
    std::vector<int32_t> state(kWindow + 1, 0);
    std::vector<int32_t> trace(kWindow + 1, 0);
    std::vector<float> weights(kWindow, 0.0f);
    for (int step = 0; step < kSteps; ++step) {
      // The best candidate is an expert that no window held.
      std::vector<float> logits(kExperts, -5.0f);
      logits[kWindow + step] = 10.0f;
      weight_loader::streaming::WindowedRouterSelect(
          params, logits.data(), kExperts, state.data(), state.data(),
          trace.data(), weights.data(), freeze);
      const std::vector<int32_t> window(trace.begin(), trace.begin() + kWindow);
      SimulateDeviceWindow(mb, sh, window,
                           static_cast<uint32_t>(trace[kWindow]));
      if (!freeze) {
        ASSERT_EQ(window[step % kWindow], kWindow + step);
        ASSERT_TRUE(WaitForWindow(mb, window, /*device=*/true));
      }
    }
    EXPECT_EQ(state[kWindow], kSteps);

    if (freeze) {
      // Time for a server that had something to do to do it.
      std::this_thread::sleep_for(milliseconds(20));
      const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
      EXPECT_EQ(after.reads - before.reads, 0);
      EXPECT_EQ(after.bytes_read - before.bytes_read, 0);
      EXPECT_EQ(after.h2d_copies - before.h2d_copies, 0);
      EXPECT_EQ(after.h2d_bytes - before.h2d_bytes, 0);
      EXPECT_EQ(after.doorbells - before.doorbells, 0);
      EXPECT_EQ(after.prefetches - before.prefetches, 0);
      EXPECT_EQ(after.cache_misses - before.cache_misses, 0);
      EXPECT_EQ(after.host_reads - before.host_reads, 0);
      // Every step is a bypass: the device found the window it wanted.
      EXPECT_EQ(after.bypassed_doorbells - before.bypassed_doorbells, kSteps);
      EXPECT_EQ(after.reselect_hits - before.reselect_hits, kSteps);
      EXPECT_EQ(after.errors, 0);
      // The window is the initial one: in the state, in what the device
      // wants, and in both rings.
      EXPECT_EQ(MoeStreamLoadAcquireU32(&mb->request_seq), 0u);
      for (int k = 0; k < kWindow; ++k) {
        EXPECT_EQ(state[k], k);
        EXPECT_EQ(MoeStreamHostLoadWantId(mb, static_cast<uint32_t>(k)), k);
        EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->host_id[k]), k);
        EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[k]), k);
      }
    } else {
      ASSERT_TRUE(WaitUntil([&] {
        return session->SnapshotMetrics().h2d_copies == kWindow + kSteps;
      }));
      const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
      EXPECT_EQ(after.reads - before.reads, kSteps);
      EXPECT_EQ(after.doorbells - before.doorbells, kSteps);
      EXPECT_EQ(after.prefetches - before.prefetches, kSteps);
      EXPECT_EQ(after.h2d_copies - before.h2d_copies, kSteps);
      EXPECT_EQ(after.bypassed_doorbells - before.bypassed_doorbells, 0);
      EXPECT_EQ(after.errors, 0);
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
  }
}

// --- Plugin enqueues in the trace -------------------------------------------

// What a plugin reports of its enqueue() through its binder ends up in the
// trace of the session as a span of the thread that enqueued.
TEST(MoeStreamSessionTest, PluginEnqueueEventsAreInTheTrace) {
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.debug.trace_path = testing::TempDir() + "/plugin_enqueue_trace.json";
  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  const std::string trace_path = session->trace_output_path();
  std::remove(trace_path.c_str());
  const auto spec = MakeSpec(/*buffer_id=*/600, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                            /*device=*/handle.has_device_ring()));

  const uint64_t t0 = MoeStreamMonotonicRawNs();
  using Plugin = MoeStreamSession::EnqueuedPlugin;
  session->RecordPluginEnqueue(Plugin::kRouterSelect, 600, t0, t0 + 1500);
  session->RecordPluginEnqueue(Plugin::kWindowedMoe, 600, t0 + 2000,
                               t0 + 52000);
  // From another thread, for another group.
  std::thread other([&] {
    session->RecordPluginEnqueue(Plugin::kWindowedMoe, 601, t0 + 60000,
                                 t0 + 60007);
  });
  other.join();
  // An end that is not after its beginning is a span of no length.
  session->RecordPluginEnqueue(Plugin::kRouterSelect, 600, t0 + 70000,
                               t0 + 69000);
  session->Stop();
  // After the session stopped a report is dropped.
  session->RecordPluginEnqueue(Plugin::kRouterSelect, 600, t0 + 80000,
                               t0 + 81000);

  const Json trace = ReadJsonFile(trace_path);
  ASSERT_FALSE(trace.is_discarded());
  const std::vector<Json> router = EventsNamed(trace, "router_enqueue");
  const std::vector<Json> moe = EventsNamed(trace, "moe_enqueue");
  ASSERT_EQ(router.size(), 2);
  ASSERT_EQ(moe.size(), 2);
  for (const std::vector<Json>* events : {&router, &moe}) {
    for (const Json& event : *events) {
      EXPECT_EQ(event["ph"], "X");
      EXPECT_EQ(event["cat"], "moe_stream");
      EXPECT_EQ(event["args"].size(), 2);  // ts_ns and group
    }
  }
  EXPECT_EQ(router[0]["args"]["ts_ns"].get<uint64_t>(), t0);
  EXPECT_EQ(router[0]["args"]["group"], 600);
  EXPECT_DOUBLE_EQ(router[0]["dur"].get<double>(), 1.5);
  EXPECT_EQ(router[1]["args"]["ts_ns"].get<uint64_t>(), t0 + 70000);
  EXPECT_DOUBLE_EQ(router[1]["dur"].get<double>(), 0.0);
  EXPECT_EQ(moe[0]["args"]["ts_ns"].get<uint64_t>(), t0 + 2000);
  EXPECT_EQ(moe[0]["args"]["group"], 600);
  EXPECT_DOUBLE_EQ(moe[0]["dur"].get<double>(), 50.0);
  EXPECT_EQ(moe[1]["args"]["group"], 601);
  EXPECT_DOUBLE_EQ(moe[1]["dur"].get<double>(), 0.007);
  // The thread that reported is the thread of the event.
  EXPECT_EQ(router[0]["tid"], moe[0]["tid"]);
  EXPECT_NE(moe[1]["tid"], moe[0]["tid"]);
  // The events of the session itself are there as before.
  EXPECT_EQ(EventsNamed(trace, "io_read").size(), 4);

  // A session without a trace takes the report and does nothing with it.
  MoeStreamSessionConfig plain;
  plain.enable_calibration = false;
  auto untraced = Must(MoeStreamSession::Create(
      plain, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  untraced->RecordPluginEnqueue(Plugin::kRouterSelect, 600, t0, t0 + 1);
  untraced->Stop();
  untraced->RecordPluginEnqueue(Plugin::kWindowedMoe, 600, t0, t0 + 1);
}

// --- Device ready table -----------------------------------------------------

// Posts a window as the kernels of a group that has a ready table do: the
// word of every slot whose wanted id changes is reset before the doorbell.
// `hinted`: the doorbell says which slot changed when it is one.
void SimulateDeviceWindowReady(LiteRtNvidiaMoeStreamMailbox* mb,
                               LiteRtNvidiaMoeStreamShadow* sh,
                               uint64_t* ready,
                               const std::vector<int32_t>& ids, uint32_t step,
                               bool hinted = true) {
  int changed = 0;
  uint32_t count = 0;
  uint32_t last = 0;
  for (uint32_t k = 0; k < ids.size(); ++k) {
    if (MoeStreamPostSlotReady(mb, sh, ready, k, ids[k])) {
      changed = 1;
      ++count;
      last = k;
    }
  }
  MoeStreamRingHinted(mb, sh, changed, step, /*primary=*/1,
                      hinted ? MoeStreamHintCode(count, last)
                             : uint32_t{LITERT_NVIDIA_MOE_STREAM_HINT_NONE});
}

// What a kernel that is given no mailbox gets for `want` in slot `slot`: the
// device plan if the table has the record, an error if it has not.
uint32_t AcquireFromTable(const MoeStreamSession::GroupHandle& handle,
                          uint32_t slot, int32_t want,
                          uint32_t* phys = nullptr) {
  uint32_t ticks = 0u;
  return MoeStreamAcquireReady(/*mb=*/nullptr, handle.device_shadow(),
                               handle.device_ready(), slot, want, &ticks,
                               phys);
}

constexpr uint32_t kNotInTheTable =
    kLiteRtNvidiaMoeStreamPlanErrorBase + kLiteRtNvidiaMoeStreamProtocol;

uint64_t ReadyWord(const MoeStreamSession::GroupHandle& handle,
                   uint32_t slot) {
  return MoeStreamReadyLoad(&handle.device_ready()[slot]);
}

TEST(MoeStreamSessionTest, ReadyTableIsPublishedThroughTheBackend) {
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto backend = CreateHostMoeStreamDeviceBackend();
  MoeStreamDeviceBackend* raw_backend = backend.get();
  ASSERT_TRUE(raw_backend->SupportsReadyTable());
  auto session = Must(
      MoeStreamSession::Create(cfg, FakeSourceFactory(), std::move(backend)));
  EXPECT_TRUE(session->debug_options().vram_ready_table);
  const auto spec = MakeSpec(/*buffer_id=*/460, /*experts=*/16, /*window=*/4);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  ASSERT_NE(handle.device_ready(), nullptr);
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  const uint32_t stride = spec.layout.record_stride;
  const uint32_t copied = handle.h2d_bytes_per_copy();

  // The window that the group is attached with is request 0. Each of its
  // records is published in the table when its copy is complete, in the slot
  // of its index.
  ASSERT_TRUE(WaitUntil([&] {
    for (uint32_t s = 0; s < 4; ++s) {
      if (ReadyWord(handle, s) !=
          MoeStreamReadyPack(0u, static_cast<int32_t>(s), s + 1u)) {
        return false;
      }
    }
    return true;
  }));
  ASSERT_TRUE(WaitUntil(
      [&] { return raw_backend->DebugStats().ready_publishes == 4; }));
  // The slots that the window does not have want nothing.
  for (uint32_t s = 4; s < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS; ++s) {
    ASSERT_EQ(ReadyWord(handle, s), MoeStreamReadyPack(0u, -1, 0u)) << s;
  }
  // A kernel finds every record without the mailbox, where the word says.
  for (uint32_t s = 0; s < 4; ++s) {
    uint32_t phys = 99u;
    EXPECT_EQ(AcquireFromTable(handle, s, static_cast<int32_t>(s), &phys),
              uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
    EXPECT_EQ(phys, s);
    const auto record = MakeSyntheticExpertRecord(spec.layout, kSeed, s);
    EXPECT_EQ(
        std::memcmp(handle.device_ring() + s * stride, record.data(), copied),
        0);
  }

  // One slot wants another expert: its word is that of the new request at
  // once, with nothing ready, and the record is published in it when it is
  // on the device.
  SimulateDeviceWindowReady(mb, sh, handle.device_ready(), {0, 1, 9, 3},
                            /*step=*/1);
  EXPECT_EQ(ReadyWord(handle, 2) >> 16, MoeStreamReadyPack(1u, 9, 0u) >> 16);
  ASSERT_TRUE(WaitUntil([&] {
    return ReadyWord(handle, 2) == MoeStreamReadyPack(1u, 9, 3u);
  }));
  uint32_t phys = 99u;
  EXPECT_EQ(AcquireFromTable(handle, 2, 9, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 2u);
  const auto record = MakeSyntheticExpertRecord(spec.layout, kSeed, 9);
  EXPECT_EQ(
      std::memcmp(handle.device_ring() + 2 * stride, record.data(), copied),
      0);
  // The other words are as they were, and the mailbox is told as before.
  EXPECT_EQ(ReadyWord(handle, 0), MoeStreamReadyPack(0u, 0, 1u));
  EXPECT_EQ(ReadyWord(handle, 1), MoeStreamReadyPack(0u, 1, 2u));
  EXPECT_EQ(ReadyWord(handle, 3), MoeStreamReadyPack(0u, 3, 4u));
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 9, 3}, /*device=*/true));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 5; }));
  EXPECT_EQ(raw_backend->DebugStats().ready_publishes, 5u);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, ReadyTableOnlyWhereItCanBe) {
  struct Case {
    const char* name;
    bool configured;
    const char* env;
    bool backend_publishes;
    bool host_ring_only;
    uint32_t experts;
    bool expect_table;
  };
  const Case cases[] = {
      {"default", true, nullptr, true, false, 16, true},
      {"configured off", false, nullptr, true, false, 16, false},
      {"environment 0", true, "0", true, false, 16, false},
      {"environment 1", false, "1", true, false, 16, true},
      {"backend that cannot publish", true, nullptr, false, false, 16, false},
      {"no device ring", true, nullptr, true, true, 16, false},
      // A word has 16 bits of the id, of which all ones is no id.
      {"most experts", true, nullptr, true, false, 0xffff, true},
      {"too many experts", true, nullptr, true, false, 0x10000, false},
  };
  uint32_t buffer_id = 470;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    ScopedEnv env(kMoeStreamEnvVramReadyTable, c.env);
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.host_ring_only = c.host_ring_only;
    cfg.debug.vram_ready_table = c.configured;
    cfg.debug.trace_path = testing::TempDir() + "/ready_table_" +
                           std::to_string(buffer_id) + ".json";
    std::unique_ptr<MoeStreamDeviceBackend> backend;
    if (c.backend_publishes) {
      backend = CreateHostMoeStreamDeviceBackend();
    } else {
      backend = std::make_unique<ControllableTransferBackend>(
          /*hold_copies=*/false);
    }
    MoeStreamDeviceBackend* raw_backend = backend.get();
    EXPECT_EQ(raw_backend->SupportsReadyTable(), c.backend_publishes);
    auto session = Must(MoeStreamSession::Create(cfg, FakeSourceFactory(),
                                                 std::move(backend)));
    const bool on = c.env != nullptr ? c.env[0] == '1' : c.configured;
    EXPECT_EQ(session->debug_options().vram_ready_table, on);
    const auto spec = MakeSpec(buffer_id++, c.experts, /*window=*/4);
    auto handle = Must(session->AttachGroup(spec));
    EXPECT_EQ(handle.has_device_ring(), !c.host_ring_only);
    EXPECT_EQ(handle.device_ready() != nullptr, c.expect_table);
    // With or without the table the window is served, and the mailbox says
    // where its records are.
    ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                              /*device=*/!c.host_ring_only));
    SimulateDeviceWindowReady(handle.host_mailbox(), handle.device_shadow(),
                              handle.device_ready(), {0, 1, 2, 7}, /*step=*/1);
    ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 7},
                              /*device=*/!c.host_ring_only));
    const uint64_t copies = c.host_ring_only ? 0u : 5u;
    ASSERT_TRUE(WaitUntil([&] {
      return static_cast<uint64_t>(session->SnapshotMetrics().h2d_copies) ==
             copies;
    }));
    if (c.backend_publishes) {
      // Every copy is published in the table of a group that has one, and
      // none where there is none.
      const uint64_t publishes = c.expect_table ? 5u : 0u;
      ASSERT_TRUE(WaitUntil([&] {
        return raw_backend->DebugStats().ready_publishes == publishes;
      }));
    }
    if (c.expect_table) {
      ASSERT_TRUE(WaitUntil([&] {
        return ReadyWord(handle, 3) == MoeStreamReadyPack(1u, 7, 4u);
      }));
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
    // The trace says whether the switch was on, and whether the group has a
    // table.
    const std::string trace_path = session->trace_output_path();
    session->Stop();
    const Json trace = ReadJsonFile(trace_path);
    ASSERT_FALSE(trace.is_discarded());
    EXPECT_EQ(trace["summary"]["env_flags"]
                   ["LITERT_NVIDIA_MOE_STREAM_VRAM_READY_TABLE"],
              on ? 1 : 0);
    EXPECT_EQ(trace["summary"]["groups"][0]["device_ready_table"],
              c.expect_table ? 1 : 0);
  }
}

TEST(MoeStreamSessionTest, ReadyTableIsNotPublishedForAStalePromotion) {
  auto backend = std::make_unique<ControllableTransferBackend>(
      /*hold_copies=*/true, /*hold_calibration=*/false, /*ready_table=*/true);
  ControllableTransferBackend* raw_backend = backend.get();

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = false;
  cfg.enable_calibration = false;
  auto session = Must(
      MoeStreamSession::Create(cfg, FakeSourceFactory(), std::move(backend)));
  const auto spec = MakeSpec(/*buffer_id=*/480, /*experts=*/16, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  uint64_t* ready = handle.device_ready();
  ASSERT_NE(ready, nullptr);
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  const void* slot0_dev = handle.device_ring();

  constexpr int32_t kExpertA = 3;
  constexpr int32_t kExpertB = 7;
  // A group that is attached without its window wants nothing yet.
  EXPECT_EQ(ReadyWord(handle, 0), MoeStreamReadyPack(0u, -1, 0u));

  // The first copy of slot 0 brings torn bytes: the host slot is overwritten
  // while it is made.
  raw_backend->PoisonNextCopyForDst(slot0_dev, 0xEE);

  // Request 1: A into slot 0. Its copy is held in flight; it is to be
  // published for request 1.
  SimulateDeviceWindowReady(mb, sh, ready, {kExpertA, 1}, /*step=*/1);
  EXPECT_EQ(ReadyWord(handle, 0), MoeStreamReadyPack(1u, kExpertA, 0u));
  ASSERT_TRUE(WaitForWindow(mb, {kExpertA, 1}, /*device=*/false));
  ASSERT_TRUE(raw_backend->WaitForStartH2DCount(slot0_dev, 1u));
  const auto tokens_before = raw_backend->TokensForDst(slot0_dev);
  ASSERT_EQ(tokens_before.size(), 1u);
  const uint64_t stale_token = tokens_before[0];
  {
    const auto copy = raw_backend->CopyOf(stale_token);
    EXPECT_TRUE(copy.publish);
    EXPECT_EQ(copy.ready_table, ready);
    EXPECT_EQ(copy.ready_index, 0u);
    EXPECT_EQ(copy.ready_expected, MoeStreamReadyPack(1u, kExpertA, 0u));
    EXPECT_EQ(copy.ready_desired, MoeStreamReadyPack(1u, kExpertA, 1u));
  }

  // Requests 2 and 3: the slot goes to B and back to A while the copy is
  // held.
  SimulateDeviceWindowReady(mb, sh, ready, {kExpertB, 1}, /*step=*/2);
  ASSERT_TRUE(WaitForWindow(mb, {kExpertB, 1}, /*device=*/false));
  SimulateDeviceWindowReady(mb, sh, ready, {kExpertA, 1}, /*step=*/3);
  ASSERT_TRUE(WaitForWindow(mb, {kExpertA, 1}, /*device=*/false));
  EXPECT_EQ(ReadyWord(handle, 0), MoeStreamReadyPack(3u, kExpertA, 0u));
  EXPECT_EQ(raw_backend->StartH2DCountForDst(slot0_dev), 1u);

  // The stale copy lands, and its publication with it: for request 1, of
  // the expert that the slot wants again. The word does not take it, and a
  // kernel does not find the torn bytes.
  raw_backend->ReleaseCopy(stale_token);
  ASSERT_TRUE(raw_backend->WaitForStartH2DCount(slot0_dev, 2u));
  {
    const auto copy = raw_backend->CopyOf(stale_token);
    EXPECT_TRUE(copy.completed);
    EXPECT_FALSE(copy.publish_took);
  }
  EXPECT_EQ(static_cast<const uint8_t*>(slot0_dev)[0], 0xEE);
  EXPECT_EQ(ReadyWord(handle, 0), MoeStreamReadyPack(3u, kExpertA, 0u));
  EXPECT_EQ(AcquireFromTable(handle, 0, kExpertA), kNotInTheTable);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);
  EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 0);

  // The copy that the session makes next is for request 3, and is published.
  const auto tokens_after = raw_backend->TokensForDst(slot0_dev);
  ASSERT_EQ(tokens_after.size(), 2u);
  {
    const auto copy = raw_backend->CopyOf(tokens_after[1]);
    EXPECT_TRUE(copy.publish);
    EXPECT_EQ(copy.ready_expected, MoeStreamReadyPack(3u, kExpertA, 0u));
    EXPECT_EQ(copy.ready_desired, MoeStreamReadyPack(3u, kExpertA, 1u));
  }
  raw_backend->ReleaseCopy(tokens_after[1]);
  ASSERT_TRUE(WaitUntil([&] {
    return ReadyWord(handle, 0) == MoeStreamReadyPack(3u, kExpertA, 1u);
  }));
  EXPECT_TRUE(raw_backend->CopyOf(tokens_after[1]).publish_took);
  uint32_t phys = 99u;
  EXPECT_EQ(AcquireFromTable(handle, 0, kExpertA, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 0u);
  const auto expected_a =
      MakeSyntheticExpertRecord(spec.layout, kSeed, kExpertA);
  EXPECT_EQ(std::memcmp(handle.device_ring(), expected_a.data(),
                        handle.h2d_bytes_per_copy()),
            0);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireI32(&mb->device_id[0]) == kExpertA;
  }));
  EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 1);
}

TEST(MoeStreamSessionTest, ReadyTableInvalidTagOnCoalescedDoorbells) {
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.prefetch_initial_window = false;
  cfg.enable_calibration = false;
  auto backend = CreateHostMoeStreamDeviceBackend();
  MoeStreamDeviceBackend* raw_backend = backend.get();
  auto session = Must(
      MoeStreamSession::Create(cfg, FakeSourceFactory(), std::move(backend)));
  const auto spec = MakeSpec(/*buffer_id=*/481, /*experts=*/16, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  uint64_t* ready = handle.device_ready();
  ASSERT_NE(ready, nullptr);
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();

  // Two doorbells while the server does not look: {5, 6}, then {5, 7}. It
  // sees the second sequence number and cannot tell which doorbell announced
  // which wanted id.
  PauseServerAndWait(session.get());
  SimulateDeviceWindowReady(mb, sh, ready, {5, 6}, /*step=*/1);
  SimulateDeviceWindowReady(mb, sh, ready, {5, 7}, /*step=*/2);
  session->PauseServerForTest(false);
  // The records are served and copied, and the mailbox says so.
  ASSERT_TRUE(WaitForWindow(mb, {5, 7}, /*device=*/true));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 2; }));
  // Nothing was published in the table, where the requests are as the
  // device posted them: 5 with doorbell 1, 7 with doorbell 2.
  EXPECT_EQ(raw_backend->DebugStats().ready_publishes, 0u);
  EXPECT_EQ(ReadyWord(handle, 0), MoeStreamReadyPack(1u, 5, 0u));
  EXPECT_EQ(ReadyWord(handle, 1), MoeStreamReadyPack(2u, 7, 0u));
  EXPECT_EQ(AcquireFromTable(handle, 0, 5), kNotInTheTable);
  // A kernel learns from the mailbox that they are on the device.
  uint32_t ticks = 99u;
  uint32_t phys = 99u;
  EXPECT_EQ(MoeStreamAcquireReady(mb, sh, ready, 0, 5, &ticks, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 0u);

  // The next doorbell is seen alone: its request is known, and published.
  // One that names its slot, then one that does not.
  SimulateDeviceWindowReady(mb, sh, ready, {8, 7}, /*step=*/3);
  ASSERT_TRUE(WaitUntil(
      [&] { return ReadyWord(handle, 0) == MoeStreamReadyPack(3u, 8, 1u); }));
  ASSERT_TRUE(WaitUntil(
      [&] { return raw_backend->DebugStats().ready_publishes == 1; }));
  // The slot that did not change keeps the request that nobody could
  // publish.
  EXPECT_EQ(ReadyWord(handle, 1), MoeStreamReadyPack(2u, 7, 0u));
  SimulateDeviceWindowReady(mb, sh, ready, {8, 9}, /*step=*/4,
                            /*hinted=*/false);
  ASSERT_TRUE(WaitUntil(
      [&] { return ReadyWord(handle, 1) == MoeStreamReadyPack(4u, 9, 2u); }));
  EXPECT_EQ(AcquireFromTable(handle, 1, 9, &phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanDevice});
  EXPECT_EQ(phys, 1u);
  ASSERT_TRUE(WaitForWindow(mb, {8, 9}, /*device=*/true));
  EXPECT_EQ(session->SnapshotMetrics().hinted_doorbells, 1);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, ReadyTableOfAGroupPostedBeforeTheServerSawIt) {
  // A group is attached while the server is paused, and the device posts
  // before the server has taken the group in. The window that the group was
  // attached with is request 0, and what the device posted is request 1:
  // the record of request 1 is published in the table as that.
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  PauseServerAndWait(session.get());
  const auto spec = MakeSpec(/*buffer_id=*/482, /*experts=*/16, /*window=*/2);
  auto handle = Must(session->AttachGroup(spec));
  uint64_t* ready = handle.device_ready();
  ASSERT_NE(ready, nullptr);
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  EXPECT_EQ(ReadyWord(handle, 0), MoeStreamReadyPack(0u, 0, 0u));
  EXPECT_EQ(ReadyWord(handle, 1), MoeStreamReadyPack(0u, 1, 0u));
  SimulateDeviceWindowReady(mb, sh, ready, {5, 1}, /*step=*/1);
  session->PauseServerForTest(false);

  ASSERT_TRUE(WaitUntil(
      [&] { return ReadyWord(handle, 0) == MoeStreamReadyPack(1u, 5, 1u); }));
  ASSERT_TRUE(WaitUntil(
      [&] { return ReadyWord(handle, 1) == MoeStreamReadyPack(0u, 1, 2u); }));
  const auto record = MakeSyntheticExpertRecord(spec.layout, kSeed, 5);
  EXPECT_EQ(std::memcmp(handle.device_ring(), record.data(),
                        handle.h2d_bytes_per_copy()),
            0);
  ASSERT_TRUE(WaitForWindow(mb, {5, 1}, /*device=*/true));
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

// Reads `size` bytes that another thread may be writing, as a device reads
// the host memory that it copies: not an access for a race detector to
// judge. What a copy of a host slot that is being overwritten brings is torn
// bytes, which a session publishes nowhere.
ABSL_ATTRIBUTE_NO_SANITIZE_THREAD void ReadAsADeviceDoes(const void* src,
                                                         uint8_t* dst,
                                                         size_t size) {
  const volatile uint8_t* bytes = static_cast<const volatile uint8_t*>(src);
  for (size_t i = 0; i < size; ++i) {
    dst[i] = bytes[i];
  }
}

// A backend whose copies take a while and are complete in the order in which
// they were started, as on a stream of a device: each one reads its host
// bytes when it is started, and writes the device bytes and publishes when
// it is complete. The writes of the device bytes are ordinary writes, which
// a race detector sees.
class StreamLikeBackend final : public MoeStreamDeviceBackend {
 public:
  explicit StreamLikeBackend(microseconds max_delay)
      : inner_(CreateHostMoeStreamDeviceBackend()), max_delay_(max_delay) {}

  Expected<void> InitTransferThread() override {
    return inner_->InitTransferThread();
  }
  void ShutdownTransferThread() override { inner_->ShutdownTransferThread(); }
  bool SupportsDeviceTier() const override { return true; }
  bool SupportsReadyTable() const override { return true; }
  Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) override {
    return inner_->AllocateMapped(size, alignment);
  }
  void FreeMapped(const MoeStreamMappedAllocation& alloc) override {
    inner_->FreeMapped(alloc);
  }
  Expected<MoeStreamDeviceAllocation> AllocateDevice(
      size_t size, size_t alignment) override {
    return inner_->AllocateDevice(size, alignment);
  }
  void FreeDevice(const MoeStreamDeviceAllocation& alloc) override {
    inner_->FreeDevice(alloc);
  }
  Expected<void> UploadInitial(void* dst_device, const void* src_host,
                               size_t bytes) override {
    return inner_->UploadInitial(dst_device, src_host, bytes);
  }

  Expected<MoeStreamAsyncCopyHandle> StartH2D(void* dst_device,
                                              const void* src_host,
                                              size_t bytes) override {
    return Start(dst_device, src_host, bytes, /*table=*/nullptr, 0u, 0u, 0u);
  }
  Expected<MoeStreamAsyncCopyHandle> StartH2DAndPublish(
      void* dst_device, const void* src_host, size_t bytes, void* ready_table,
      uint32_t index, uint64_t expected, uint64_t desired) override {
    return Start(dst_device, src_host, bytes,
                 static_cast<uint64_t*>(ready_table), index, expected,
                 desired);
  }

  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) override {
    if (pending_.empty() || pending_.front().token != handle.token ||
        steady_clock::now() < pending_.front().due) {
      return false;
    }
    Copy& copy = pending_.front();
    if (!copy.bytes.empty()) {
      std::memcpy(copy.dst, copy.bytes.data(), copy.bytes.size());
    }
    if (copy.table != nullptr) {
      if (MoeStreamReadyCas(copy.table + copy.index, copy.expected,
                            copy.desired) != 0) {
        published_.fetch_add(1, std::memory_order_relaxed);
      } else {
        refused_.fetch_add(1, std::memory_order_relaxed);
      }
    }
    pending_.pop_front();
    return true;
  }

  Expected<uint32_t> CalibrateHeartbeatPolls(
      const void*, uint32_t, uint32_t, uint32_t* measured_ticks) override {
    if (measured_ticks != nullptr) *measured_ticks = 0u;
    return 0u;
  }

  // The publications that the table took, and those that it refused.
  uint64_t published() const {
    return published_.load(std::memory_order_relaxed);
  }
  uint64_t refused() const { return refused_.load(std::memory_order_relaxed); }

 private:
  struct Copy {
    uint64_t token = 0;
    void* dst = nullptr;
    std::vector<uint8_t> bytes;
    uint64_t* table = nullptr;
    uint32_t index = 0;
    uint64_t expected = 0;
    uint64_t desired = 0;
    steady_clock::time_point due;
  };

  Expected<MoeStreamAsyncCopyHandle> Start(void* dst_device,
                                           const void* src_host, size_t bytes,
                                           uint64_t* table, uint32_t index,
                                           uint64_t expected,
                                           uint64_t desired) {
    Copy copy;
    copy.token = next_token_++;
    copy.dst = dst_device;
    copy.bytes.resize(bytes);
    if (bytes != 0) {
      ReadAsADeviceDoes(src_host, copy.bytes.data(), bytes);
    }
    copy.table = table;
    copy.index = index;
    copy.expected = expected;
    copy.desired = desired;
    // Every few copies one that is complete at once; the others take up to
    // max_delay_.
    delay_state_ =
        delay_state_ * 6364136223846793005ull + 1442695040888963407ull;
    const uint64_t draw = delay_state_ >> 33;
    const auto delay = (draw % 4 == 0)
                           ? microseconds(0)
                           : microseconds(draw % (max_delay_.count() + 1));
    // A copy is not complete before the one that was started before it.
    copy.due = steady_clock::now() + delay;
    if (!pending_.empty() && copy.due < pending_.back().due) {
      copy.due = pending_.back().due;
    }
    pending_.push_back(std::move(copy));
    return MoeStreamAsyncCopyHandle{pending_.back().token};
  }

  // The copies and what follows are touched by the transfer thread only.
  std::unique_ptr<MoeStreamDeviceBackend> inner_;
  const microseconds max_delay_;
  std::deque<Copy> pending_;
  uint64_t next_token_ = 1;
  uint64_t delay_state_ = 0x9e3779b97f4a7c15ull;
  std::atomic<uint64_t> published_{0};
  std::atomic<uint64_t> refused_{0};
};

// A device and a session at work for two seconds: the device has a window of
// four slots and gives one of them another expert at every step, often the
// one that the slot had before; the reads of the session take a while and
// its copies longer. The device takes every record from where the protocol
// says that it is (the table first), and every record that it takes is that
// of the expert that it wants, whole. Under the thread sanitizer no write of
// a slot of the device ring meets a read of it.
TEST(MoeStreamSessionTest, ReadyTableStressEveryAcquiredRecordIsTheWantedOne) {
  constexpr int kWindow = 4;
  constexpr int kExperts = 24;
  auto backend = std::make_unique<StreamLikeBackend>(microseconds(400));
  StreamLikeBackend* raw_backend = backend.get();
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto source = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    source->SetDelay(microseconds(40));
    return std::unique_ptr<ExpertRecordSource>(std::move(source));
  };
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 3;
  cfg.enable_calibration = false;
  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  const auto spec = MakeSpec(/*buffer_id=*/490, kExperts, kWindow);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  uint64_t* ready = handle.device_ready();
  ASSERT_NE(ready, nullptr);
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  // This thread polls as a device does, only much faster, and without the
  // calibration the stale limit is a number of polls. On a busy Windows
  // machine the server thread can be off the processor for that many polls,
  // and the acquire below would report a dead host. This test is not about
  // the watchdog, so the limit is put out of reach.
  MoeStreamHostUpdateTiming(
      mb, MoeStreamLoadRelaxedU32(&mb->wait_timeout_ticks), UINT32_MAX);
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  const uint32_t stride = spec.layout.record_stride;
  const uint32_t copied = handle.h2d_bytes_per_copy();
  ASSERT_EQ(copied, handle.read_bytes_per_record());

  std::vector<std::vector<uint8_t>> records;
  for (int e = 0; e < kExperts; ++e) {
    records.push_back(MakeSyntheticExpertRecord(spec.layout, kSeed, e));
  }

  std::vector<int32_t> window = {0, 1, 2, 3};
  std::vector<int32_t> before = {-1, -1, -1, -1};
  uint64_t rng = 0x243f6a8885a308d3ull;
  const auto draw = [&rng](uint32_t n) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>((rng >> 33) % n);
  };
  const auto in_window = [&window](int32_t expert) {
    return std::find(window.begin(), window.end(), expert) != window.end();
  };
  uint64_t steps = 0;
  uint64_t from_table = 0;
  uint64_t from_mailbox_device = 0;
  uint64_t from_host = 0;
  const auto deadline = steady_clock::now() + milliseconds(2000);
  // Two seconds, and longer where they are too few for the steps that the
  // test expects: on Windows a sleep lasts a timer tick.
  while (steady_clock::now() < deadline || steps <= 200) {
    ++steps;
    // One slot gets another expert: the one that it had before this one,
    // half of the time, else any that the window does not have.
    const uint32_t slot = draw(kWindow);
    int32_t expert = before[slot];
    if (expert < 0 || in_window(expert) || draw(2) == 0) {
      do {
        expert = static_cast<int32_t>(draw(kExperts));
      } while (in_window(expert));
    }
    before[slot] = window[slot];
    window[slot] = expert;
    SimulateDeviceWindowReady(mb, sh, ready, window,
                              static_cast<uint32_t>(steps));

    uint32_t plans[kWindow];
    uint32_t stalls[kWindow];
    for (uint32_t k = 0; k < kWindow; ++k) {
      uint32_t phys = 99u;
      plans[k] = MoeStreamAcquireReady(mb, sh, ready, k, window[k], &stalls[k],
                                       &phys);
      ASSERT_LT(plans[k], uint32_t{kLiteRtNvidiaMoeStreamPlanErrorBase})
          << "step " << steps << " slot " << k;
      ASSERT_EQ(phys, k);
      const bool device = plans[k] == kLiteRtNvidiaMoeStreamPlanDevice;
      const uint8_t* bytes =
          (device ? handle.device_ring() : handle.host_ring()) + k * stride;
      ASSERT_EQ(std::memcmp(bytes, records[window[k]].data(), copied), 0)
          << "step " << steps << " slot " << k << " expert " << window[k]
          << (device ? " device" : " host");
      if (!device) {
        ++from_host;
      } else if (MoeStreamReadyIsFor(MoeStreamReadyLoad(&ready[k]),
                                     window[k])) {
        ++from_table;
      } else {
        ++from_mailbox_device;
      }
    }
    MoeStreamCommitShadowed(mb, sh, plans, stalls, kWindow);
  }
  EXPECT_TRUE(session->CheckStatus().HasValue());
  EXPECT_EQ(MoeStreamLoadRelaxedU32(&mb->device_status), 0u);
  EXPECT_EQ(session->SnapshotMetrics().errors, 0);
  // The run did what it is for: many steps, records taken from the device
  // ring on the word of the table, and from the host ring before they were
  // there.
  EXPECT_GT(steps, 200u);
  EXPECT_GT(from_table, 0u);
  EXPECT_GT(from_host, 0u);
  EXPECT_GT(raw_backend->published(), 0u);
  // What the run was made of, for the log of the test.
  testing::Test::RecordProperty("steps", std::to_string(steps));
  testing::Test::RecordProperty("from_table", std::to_string(from_table));
  testing::Test::RecordProperty("from_mailbox_device",
                                std::to_string(from_mailbox_device));
  testing::Test::RecordProperty("from_host", std::to_string(from_host));
  testing::Test::RecordProperty("published",
                                std::to_string(raw_backend->published()));
  testing::Test::RecordProperty("refused",
                                std::to_string(raw_backend->refused()));
}

// --- Resident scale table (format 2) ----------------------------------------

MoeStreamSession::GroupSpec MakeV2Spec(uint32_t buffer_id, uint32_t experts,
                                       int32_t window, uint32_t ffw = 32,
                                       uint32_t latent = 32,
                                       uint32_t record_alignment = 4096) {
  MoeStreamSession::GroupSpec spec;
  spec.external_buffer_id = buffer_id;
  spec.window = window;
  spec.layout = ExpertRecordLayout::CanonicalV2(
      experts, ffw, latent, /*weight_bits=*/2, /*zero_point_offset=*/1.5f,
      record_alignment);
  spec.bank_length = spec.layout.bank_bytes();
  return spec;
}

TEST(MoeStreamSessionTest, V2ResidentScaleTableLoadsMultiChunkAndCountsGauge) {
  // E = 3000, F = 128, L = 128 -> scale_entry_bytes = 512,
  // scale_table_bytes = 1,536,000 (> 1 MiB, exercises multi-chunk loading).
  const auto spec = MakeV2Spec(/*buffer_id=*/501, /*experts=*/3000,
                               /*window=*/4, /*ffw=*/128, /*latent=*/128);
  ASSERT_GT(spec.layout.scale_table_bytes(), uint64_t{1} << 20);
  const uint64_t ring_bytes =
      uint64_t{static_cast<uint32_t>(spec.window)} * spec.layout.record_stride;
  const uint64_t expected_dev_scale_bytes =
      (spec.layout.scale_table_bytes() + 63u) & ~uint64_t{63u};

  // Device ring budget fits the ring exactly: scale table must NOT be charged
  // against device_cache_bytes so the device ring is still allocated.
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.device_cache_bytes = static_cast<int64_t>(ring_bytes);

  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  ASSERT_NE(handle.resident_scales(), nullptr);
  EXPECT_EQ(handle.scale_entry_bytes(), spec.layout.scale_entry_bytes());

  const std::vector<uint8_t> expected_table =
      weight_loader::streaming::stream_testing::MakeSyntheticExpertScaleTable(
          spec.layout, kSeed);
  EXPECT_EQ(std::memcmp(handle.resident_scales(), expected_table.data(),
                        spec.layout.scale_table_bytes()),
            0);

  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_EQ(snap.device_bytes,
            static_cast<int64_t>(ring_bytes + expected_dev_scale_bytes));
  EXPECT_EQ(snap.pinned_host_bytes, static_cast<int64_t>(ring_bytes));

  // Initial window weight records stream cleanly into host and device rings.
  ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                            /*device=*/true));
  for (uint32_t k = 0; k < 4; ++k) {
    const auto rec = MakeSyntheticExpertRecord(spec.layout, kSeed, k);
    EXPECT_EQ(std::memcmp(handle.device_ring() + k * spec.layout.record_stride,
                          rec.data(), handle.h2d_bytes_per_copy()),
              0);
  }
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, V2HostRingOnlyKeepsPinnedScaleTable) {
  const auto spec = MakeV2Spec(/*buffer_id=*/502, /*experts=*/24, /*window=*/4,
                               /*ffw=*/64, /*latent=*/64);
  const uint64_t ring_bytes =
      uint64_t{static_cast<uint32_t>(spec.window)} * spec.layout.record_stride;
  const std::string bank_path = WriteBankFile(spec, "v2_host_ring_only.bin");

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.host_ring_only = true;
  auto session = Must(MoeStreamSession::Create(
      cfg, FileSourceFactory(bank_path), CreateHostMoeStreamDeviceBackend()));
  auto handle = Must(session->AttachGroup(spec));
  EXPECT_FALSE(handle.has_device_ring());
  EXPECT_EQ(handle.device_ring(), nullptr);
  ASSERT_NE(handle.resident_scales(), nullptr);
  EXPECT_EQ(handle.scale_entry_bytes(), spec.layout.scale_entry_bytes());

  const std::vector<uint8_t> expected_table =
      weight_loader::streaming::stream_testing::MakeSyntheticExpertScaleTable(
          spec.layout, kSeed);
  EXPECT_EQ(std::memcmp(handle.resident_scales(), expected_table.data(),
                        spec.layout.scale_table_bytes()),
            0);

  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_EQ(snap.device_bytes, 0);
  EXPECT_EQ(snap.pinned_host_bytes,
            static_cast<int64_t>(ring_bytes +
                                 spec.layout.weights_base_offset()));
  ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                            /*device=*/false));
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, V2AttachGroupFailsOnNanScaleAndHonorsSkipCheck) {
  const auto spec = MakeV2Spec(/*buffer_id=*/503, /*experts=*/16, /*window=*/4,
                               /*ffw=*/64, /*latent=*/64);
  std::vector<uint8_t> bank =
      weight_loader::streaming::stream_testing::MakeSyntheticExpertBank(
          spec.layout, kSeed);
  // Corrupt one binary16 scale in region 0 to NaN (0x7E00).
  const uint16_t kNan = 0x7E00u;
  std::memcpy(bank.data() + 3 * spec.layout.scale_entry_bytes(), &kNan,
              sizeof(kNan));
  const std::string path = testing::TempDir() + "/v2_nan_attach.bin";
  std::FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr);
  ASSERT_EQ(std::fwrite(bank.data(), 1, bank.size(), f), bank.size());
  ASSERT_EQ(std::fclose(f), 0);

  auto make_factory =
      [&](bool validate_scales) -> MoeStreamSession::SourceFactory {
    return [path, validate_scales](
               uint32_t, const ExpertRecordLayout& layout, uint64_t length,
               IoExecutor* exec)
               -> Expected<std::unique_ptr<ExpertRecordSource>> {
      weight_loader::WeightFileRange range;
      range.path = path.c_str();
      range.offset = 0;
      range.length = length;
      weight_loader::streaming::FileSourceOptions opts;
      opts.direct_io = weight_loader::streaming::DirectIoMode::kAuto;
      opts.executor = exec;
      opts.validate_scales = validate_scales;
      return weight_loader::streaming::OpenFileExpertRecordSource(range, layout,
                                                                  opts);
    };
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;

  // With validation on: AttachGroup fails before any step, gauges stay 0.
  {
    auto session = Must(MoeStreamSession::Create(
        cfg, make_factory(/*validate_scales=*/true),
        CreateHostMoeStreamDeviceBackend()));
    auto attached = session->AttachGroup(spec);
    ASSERT_FALSE(attached.HasValue());
    EXPECT_EQ(attached.Error().Status(), kLiteRtStatusErrorFileIO);
    const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
    EXPECT_EQ(snap.device_bytes, 0);
    EXPECT_EQ(snap.pinned_host_bytes, 0);
  }
  // With validation off (SKIP_SCALE_CHECK): attaches cleanly.
  {
    auto session = Must(MoeStreamSession::Create(
        cfg, make_factory(/*validate_scales=*/false),
        CreateHostMoeStreamDeviceBackend()));
    auto handle = Must(session->AttachGroup(spec));
    ASSERT_NE(handle.resident_scales(), nullptr);
    ASSERT_TRUE(WaitForWindow(handle.host_mailbox(), {0, 1, 2, 3},
                              /*device=*/true));
  }
}

TEST(MoeStreamSessionTest, V1AllocatesNoScaleTableAndRejectsV2Collision) {
  const auto v1_spec = MakeSpec(/*buffer_id=*/504, /*experts=*/16,
                                /*window=*/4);
  const auto v2_spec = MakeV2Spec(/*buffer_id=*/504, /*experts=*/16,
                                  /*window=*/4);
  const uint64_t v1_ring =
      uint64_t{static_cast<uint32_t>(v1_spec.window)} *
      v1_spec.layout.record_stride;

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  auto handle = Must(session->AttachGroup(v1_spec));
  EXPECT_EQ(handle.resident_scales(), nullptr);
  EXPECT_EQ(handle.scale_entry_bytes(), 0u);
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_EQ(snap.device_bytes, static_cast<int64_t>(v1_ring));
  EXPECT_EQ(snap.pinned_host_bytes, static_cast<int64_t>(v1_ring));

  // Same external_buffer_id attached as v2 must fail.
  auto conflict = session->AttachGroup(v2_spec);
  ASSERT_FALSE(conflict.HasValue());
  EXPECT_EQ(conflict.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

// --- LRU victim caches (Deliverable 4) --------------------------------------

bool WaitForHostReadyWindow(const MoeStreamSession::GroupHandle& handle,
                            const std::vector<int32_t>& ids) {
  return WaitUntil([&] {
    for (size_t k = 0; k < ids.size(); ++k) {
      if (handle.host_ready() != nullptr) {
        const uint64_t hw = MoeStreamHostReadyLoad(&handle.host_ready()[k]);
        if (!MoeStreamHostReadyIsFor(hw, ids[k])) return false;
      } else {
        if (MoeStreamLoadAcquireI32(&handle.host_mailbox()->host_id[k]) !=
            ids[k]) {
          return false;
        }
      }
    }
    return true;
  });
}

bool WaitForDeviceReadyWindow(const MoeStreamSession::GroupHandle& handle,
                              const std::vector<int32_t>& ids) {
  return WaitUntil([&] {
    for (size_t k = 0; k < ids.size(); ++k) {
      if (handle.device_ready() != nullptr &&
          MoeStreamReadyIsFor(MoeStreamReadyLoad(&handle.device_ready()[k]),
                              ids[k])) {
        continue;
      }
      if (MoeStreamLoadAcquireI32(&handle.host_mailbox()->device_id[k]) ==
          ids[k]) {
        continue;
      }
      return false;
    }
    return true;
  });
}

TEST(MoeStreamSessionTest, VictimCachesOffIsTodaysBehaviour) {
  constexpr int kWindow = 4;
  const auto spec = MakeSpec(/*buffer_id=*/610, /*experts=*/16, kWindow);
  const uint64_t expected_ring =
      uint64_t{kWindow} * spec.layout.record_stride;

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  EXPECT_EQ(cfg.host_victim_slots, 0);
  EXPECT_EQ(cfg.device_victim_slots, 0);

  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  auto handle = Must(session->AttachGroup(spec));
  EXPECT_EQ(handle.host_ready(), nullptr);
  EXPECT_EQ(handle.device_host_ready(), nullptr);
  EXPECT_EQ(handle.host_victim_slots(), 0);
  EXPECT_EQ(handle.device_victim_slots(), 0);

  const MoeStreamMetricsSnapshot snap0 = session->SnapshotMetrics();
  EXPECT_EQ(snap0.pinned_host_bytes, static_cast<int64_t>(expected_ring));
  EXPECT_EQ(snap0.device_bytes, static_cast<int64_t>(expected_ring));
  EXPECT_EQ(snap0.victim_host_hits, 0);
  EXPECT_EQ(snap0.victim_vram_hits, 0);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
  SimulateDeviceWindowReady(mb, sh, handle.device_ready(), {10, 1, 2, 3}, 1u);
  ASSERT_TRUE(WaitForWindow(mb, {10, 1, 2, 3}, /*device=*/true));
  SimulateDeviceWindowReady(mb, sh, handle.device_ready(), {0, 1, 2, 3}, 2u);
  ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
  ASSERT_TRUE(WaitUntil([&] {
    return session->SnapshotMetrics().h2d_copies == kWindow + 2;
  }));
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_EQ(snap.reads, kWindow + 2);
  EXPECT_EQ(snap.h2d_copies, kWindow + 2);
  EXPECT_EQ(snap.victim_host_hits, 0);
  EXPECT_EQ(snap.victim_vram_hits, 0);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, HostVictimHitNeedsNoReadAndNoCopy) {
  constexpr int kWindow = 4;
  constexpr uint32_t kExperts = 16;
  const auto spec = MakeSpec(/*buffer_id=*/611, kExperts, kWindow);
  const uint32_t stride = spec.layout.record_stride;

  FakeExpertRecordSource* raw_source = nullptr;
  auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                     IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.host_ring_only = true;
  cfg.host_victim_slots = 2;
  cfg.device_victim_slots = 0;

  auto session = Must(MoeStreamSession::Create(
      cfg, factory, CreateHostMoeStreamDeviceBackend()));
  session->SetVictimInvariantCheckForTest(true);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_NE(handle.host_ready(), nullptr);
  EXPECT_EQ(handle.host_victim_slots(), 2);
  EXPECT_EQ(handle.device_victim_slots(), 0);
  EXPECT_EQ(session->SnapshotMetrics().pinned_host_bytes,
            int64_t{kWindow + 2} * stride);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  ASSERT_TRUE(WaitForHostReadyWindow(handle, {0, 1, 2, 3}));
  ASSERT_EQ(raw_source->counters().reads, 4u);

  const uint32_t orig_phys_0 =
      MoeStreamHostReadyPhys1(MoeStreamHostReadyLoad(&handle.host_ready()[0])) -
      1u;
  EXPECT_EQ(orig_phys_0, 0u);
  const uint8_t* orig_ptr_0 = handle.host_ring() + orig_phys_0 * stride;
  const auto rec0 = MakeSyntheticExpertRecord(spec.layout, kSeed, 0);

  // Replace slot 0: 0 -> 10 (miss: 1 read; 0 stays intact at orig_phys_0).
  SimulateDeviceWindow(mb, sh, {10, 1, 2, 3}, /*step=*/1);
  ASSERT_TRUE(WaitForHostReadyWindow(handle, {10, 1, 2, 3}));
  EXPECT_EQ(raw_source->counters().reads, 5u);
  const uint32_t phys_10 =
      MoeStreamHostReadyPhys1(MoeStreamHostReadyLoad(&handle.host_ready()[0])) -
      1u;
  EXPECT_NE(phys_10, orig_phys_0);
  // R4: non-identity slot leaves mb->host_id[0] == -1.
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->host_id[0]), -1);
  // Expert 0's bytes never moved or got overwritten.
  EXPECT_EQ(
      std::memcmp(orig_ptr_0, rec0.data(), handle.read_bytes_per_record()), 0);

  // Return slot 0: 10 -> 0 (host victim hit: 0 reads, 0 copies, same phys).
  SimulateDeviceWindow(mb, sh, {0, 1, 2, 3}, /*step=*/2);
  ASSERT_TRUE(WaitForHostReadyWindow(handle, {0, 1, 2, 3}));
  EXPECT_EQ(raw_source->counters().reads, 5u);
  const uint32_t hit_phys_0 =
      MoeStreamHostReadyPhys1(MoeStreamHostReadyLoad(&handle.host_ready()[0])) -
      1u;
  EXPECT_EQ(hit_phys_0, orig_phys_0);
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->host_id[0]), 0);
  EXPECT_EQ(session->SnapshotMetrics().victim_host_hits, 1);

  // Two-pass doorbell: expert 1 leaves slot 1 and enters slot 2 in ONE
  // doorbell -> host victim hit, only the new expert 11 is read.
  SimulateDeviceWindow(mb, sh, {0, 11, 1, 3}, /*step=*/3);
  ASSERT_TRUE(WaitForHostReadyWindow(handle, {0, 11, 1, 3}));
  EXPECT_EQ(raw_source->counters().reads, 6u);
  EXPECT_EQ(session->SnapshotMetrics().victim_host_hits, 2);
  uint32_t ticks = 0u;
  uint32_t acq_phys = 99u;
  EXPECT_EQ(MoeStreamAcquireEx(mb, sh, handle.device_ready(),
                               handle.host_ready(), 2u, 1, &ticks, &acq_phys),
            uint32_t{kLiteRtNvidiaMoeStreamPlanHost});
  const auto rec1 = MakeSyntheticExpertRecord(spec.layout, kSeed, 1);
  EXPECT_EQ(std::memcmp(handle.host_ring() + acq_phys * stride, rec1.data(),
                        handle.read_bytes_per_record()),
            0);
  EXPECT_EQ(session->victim_invariant_violations_for_test(), 0u);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, VramVictimHitNeedsNoH2d) {
  constexpr int kWindow = 4;
  const auto spec = MakeSpec(/*buffer_id=*/612, /*experts=*/16, kWindow);
  const uint32_t stride = spec.layout.record_stride;

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.host_victim_slots = 2;
  cfg.device_victim_slots = 2;

  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  session->SetVictimInvariantCheckForTest(true);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_TRUE(handle.has_device_ring());
  ASSERT_NE(handle.device_ready(), nullptr);
  ASSERT_NE(handle.host_ready(), nullptr);
  EXPECT_EQ(handle.host_victim_slots(), 2);
  EXPECT_EQ(handle.device_victim_slots(), 2);
  EXPECT_EQ(session->SnapshotMetrics().device_bytes,
            int64_t{kWindow + 2} * stride);

  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  uint64_t* ready = handle.device_ready();
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {0, 1, 2, 3}));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 4; }));
  // Initial window reads complete across IoExecutor threads in arbitrary order,
  // so record whichever physical device slot expert 0 landed in.
  const uint32_t orig_dev_phys_0 =
      MoeStreamReadyPhys1(MoeStreamReadyLoad(&ready[0])) - 1u;

  // Step 1: 0 -> 10 (miss on host & dev -> +1 read, +1 H2D into a victim slot).
  SimulateDeviceWindowReady(mb, sh, ready, {10, 1, 2, 3}, /*step=*/1);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {10, 1, 2, 3}));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 5; }));
  const uint32_t dev_phys_10 =
      MoeStreamReadyPhys1(MoeStreamReadyLoad(&ready[0])) - 1u;
  EXPECT_NE(dev_phys_10, orig_dev_phys_0);
  EXPECT_GE(dev_phys_10, uint32_t{kWindow});
  EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->device_id[0]), -1);  // R4

  // Step 2: 10 -> 0 (ABA: host victim hit + VRAM victim hit, ZERO H2D copy!).
  SimulateDeviceWindowReady(mb, sh, ready, {0, 1, 2, 3}, /*step=*/2);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {0, 1, 2, 3}));
  const uint32_t dev_phys_0 =
      MoeStreamReadyPhys1(MoeStreamReadyLoad(&ready[0])) - 1u;
  EXPECT_EQ(dev_phys_0, orig_dev_phys_0);
  const auto rec0 = MakeSyntheticExpertRecord(spec.layout, kSeed, 0);
  EXPECT_EQ(std::memcmp(handle.device_ring() + dev_phys_0 * stride, rec0.data(),
                        handle.h2d_bytes_per_copy()),
            0);
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_EQ(snap.reads, 5);
  EXPECT_EQ(snap.h2d_copies, 5);
  EXPECT_EQ(snap.victim_host_hits, 1);
  EXPECT_EQ(snap.victim_vram_hits, 1);

  // Step 3: 0 -> 10 (10 is ALSO a VRAM victim at dev_phys_10 -> ZERO H2D!).
  SimulateDeviceWindowReady(mb, sh, ready, {10, 1, 2, 3}, /*step=*/3);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {10, 1, 2, 3}));
  EXPECT_EQ(MoeStreamReadyPhys1(MoeStreamReadyLoad(&ready[0])) - 1u,
            dev_phys_10);
  const auto rec10 = MakeSyntheticExpertRecord(spec.layout, kSeed, 10);
  EXPECT_EQ(std::memcmp(handle.device_ring() + dev_phys_10 * stride,
                        rec10.data(), handle.h2d_bytes_per_copy()),
            0);
  const MoeStreamMetricsSnapshot snap2 = session->SnapshotMetrics();
  EXPECT_EQ(snap2.reads, 5);
  EXPECT_EQ(snap2.h2d_copies, 5);
  EXPECT_EQ(snap2.victim_host_hits, 2);
  EXPECT_EQ(snap2.victim_vram_hits, 2);
  EXPECT_EQ(session->victim_invariant_violations_for_test(), 0u);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, LruEvictsTheOldestVictim) {
  constexpr int kWindow = 2;
  const auto spec = MakeSpec(/*buffer_id=*/613, /*experts=*/16, kWindow);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.host_victim_slots = 2;
  cfg.device_victim_slots = 2;

  auto session = Must(MoeStreamSession::Create(
      cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
  session->SetVictimInvariantCheckForTest(true);
  auto handle = Must(session->AttachGroup(spec));
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  uint64_t* ready = handle.device_ready();
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {0, 1}));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 2; }));

  // Evict 0, then 10, then 11 from slot 0 into 2-slot victim cache:
  // After 0->10: victims = [0]
  // After 10->11: victims = [10, 0]
  // After 11->12: 0 is LRU -> evicted; victims = [11, 10]
  SimulateDeviceWindowReady(mb, sh, ready, {10, 1}, /*step=*/1);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {10, 1}));
  SimulateDeviceWindowReady(mb, sh, ready, {11, 1}, /*step=*/2);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {11, 1}));
  SimulateDeviceWindowReady(mb, sh, ready, {12, 1}, /*step=*/3);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {12, 1}));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 5; }));
  EXPECT_EQ(session->SnapshotMetrics().victim_host_hits, 0);
  EXPECT_EQ(session->SnapshotMetrics().victim_vram_hits, 0);

  // Touch 10 (the older of {11, 10}): HIT! Victims become [12, 11].
  SimulateDeviceWindowReady(mb, sh, ready, {10, 1}, /*step=*/4);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {10, 1}));
  EXPECT_EQ(session->SnapshotMetrics().reads, 5);
  EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 5);
  EXPECT_EQ(session->SnapshotMetrics().victim_host_hits, 1);
  EXPECT_EQ(session->SnapshotMetrics().victim_vram_hits, 1);

  // Now bring in 13 (miss): 11 is LRU -> evicted! Victims become [10, 12].
  SimulateDeviceWindowReady(mb, sh, ready, {13, 1}, /*step=*/5);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {13, 1}));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 6; }));

  // 12 must STILL be a hit, while 11 (evicted as LRU) must miss.
  SimulateDeviceWindowReady(mb, sh, ready, {12, 1}, /*step=*/6);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {12, 1}));
  EXPECT_EQ(session->SnapshotMetrics().victim_host_hits, 2);
  EXPECT_EQ(session->SnapshotMetrics().victim_vram_hits, 2);
  EXPECT_EQ(session->SnapshotMetrics().reads, 6);
  EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 6);

  SimulateDeviceWindowReady(mb, sh, ready, {11, 1}, /*step=*/7);
  ASSERT_TRUE(WaitForDeviceReadyWindow(handle, {11, 1}));
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 7; }));
  EXPECT_EQ(session->SnapshotMetrics().reads, 7);
  EXPECT_EQ(session->SnapshotMetrics().victim_host_hits, 2);
  EXPECT_EQ(session->SnapshotMetrics().victim_vram_hits, 2);
  EXPECT_EQ(session->victim_invariant_violations_for_test(), 0u);
}

TEST(MoeStreamSessionTest, BudgetsShrinkVictims) {
  constexpr int kWindow = 4;
  const auto spec = MakeSpec(/*buffer_id=*/614, /*experts=*/32, kWindow);
  const uint64_t stride = spec.layout.record_stride;

  // Budget fits K + 3 host slots and K + 1 device slots (requesting 8 and 8).
  {
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.host_victim_slots = 8;
    cfg.device_victim_slots = 8;
    cfg.host_staging_bytes = static_cast<int64_t>((kWindow + 3) * stride);
    cfg.device_cache_bytes = static_cast<int64_t>((kWindow + 1) * stride);
    auto session = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    auto handle = Must(session->AttachGroup(spec));
    EXPECT_EQ(handle.host_victim_slots(), 3);
    EXPECT_EQ(handle.device_victim_slots(), 1);
    const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
    EXPECT_EQ(snap.pinned_host_bytes,
              static_cast<int64_t>((kWindow + 3) * stride));
    EXPECT_EQ(snap.device_bytes, static_cast<int64_t>((kWindow + 1) * stride));
  }
  // Budget fits ONLY K slots: shrinks victims to 0 cleanly without failing.
  {
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.host_victim_slots = 8;
    cfg.device_victim_slots = 8;
    cfg.host_staging_bytes = static_cast<int64_t>(kWindow * stride);
    cfg.device_cache_bytes = static_cast<int64_t>(kWindow * stride);
    auto session = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    auto handle = Must(session->AttachGroup(spec));
    EXPECT_EQ(handle.host_victim_slots(), 0);
    EXPECT_EQ(handle.device_victim_slots(), 0);
    EXPECT_EQ(handle.host_ready(), nullptr);
  }
  // device_victim_slots > host_victim_slots is clamped to host_victim_slots
  // and logged.
  {
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.host_victim_slots = 2;
    cfg.device_victim_slots = 6;
    auto session = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    testing::internal::CaptureStderr();
    auto handle = Must(session->AttachGroup(spec));
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(handle.host_victim_slots(), 2);
    EXPECT_EQ(handle.device_victim_slots(), 2);
    EXPECT_NE(log.find("clamping device_victim_slots"), std::string::npos);
  }
  // Clamped to E - K when requested > E - K.
  {
    const auto small_spec = MakeSpec(/*buffer_id=*/615, /*experts=*/6, kWindow);
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.host_victim_slots = 10;
    cfg.device_victim_slots = 10;
    auto session = Must(MoeStreamSession::Create(
        cfg, FakeSourceFactory(), CreateHostMoeStreamDeviceBackend()));
    auto handle = Must(session->AttachGroup(small_spec));
    EXPECT_EQ(handle.host_victim_slots(), 2);
    EXPECT_EQ(handle.device_victim_slots(), 2);
  }
}

TEST(MoeStreamSessionTest, DeviceVictimsNeedTheReadyTable) {
  constexpr int kWindow = 4;
  struct Case {
    const char* name;
    bool ready_table_on;
    bool backend_supports_ready;
    bool host_ring_only;
    uint32_t experts;
    bool expect_dev_victims;
  };
  const Case cases[] = {
      {"ready table off", false, true, false, 16, false},
      {"backend no ready table", true, false, false, 16, false},
      {"host ring only", true, true, true, 16, false},
      {"too many experts for ready table", true, true, false, 0x10000, false},
      {"ready table active", true, true, false, 16, true},
  };
  uint32_t buf_id = 620;
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    ScopedEnv env(kMoeStreamEnvVramReadyTable, nullptr);
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.host_ring_only = c.host_ring_only;
    cfg.host_victim_slots = 3;
    cfg.device_victim_slots = 3;
    cfg.debug.vram_ready_table = c.ready_table_on;
    std::unique_ptr<MoeStreamDeviceBackend> backend;
    if (c.backend_supports_ready) {
      backend = CreateHostMoeStreamDeviceBackend();
    } else {
      backend = std::make_unique<ControllableTransferBackend>(
          /*hold_copies=*/false, /*hold_calibration=*/false,
          /*ready_table=*/false);
    }
    auto session = Must(MoeStreamSession::Create(cfg, FakeSourceFactory(),
                                                 std::move(backend)));
    const auto spec = MakeSpec(buf_id++, c.experts, kWindow);
    auto handle = Must(session->AttachGroup(spec));
    EXPECT_EQ(handle.host_victim_slots(), 3);
    EXPECT_NE(handle.host_ready(), nullptr);
    EXPECT_EQ(handle.device_victim_slots(), c.expect_dev_victims ? 3 : 0);
    ASSERT_TRUE(WaitForHostReadyWindow(handle, {0, 1, 2, 3}));
    EXPECT_TRUE(session->CheckStatus().HasValue());
  }
}

TEST(MoeStreamSessionTest, VictimStateMachineInvariants) {
  constexpr int kWindow = 4;
  constexpr int kExperts = 12;
  constexpr int kSteps = 10000;
  auto backend = std::make_unique<StreamLikeBackend>(microseconds(10));
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    src->SetDelay(microseconds(2));
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.host_victim_slots = 3;
  cfg.device_victim_slots = 2;
  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  session->SetVictimInvariantCheckForTest(true);
  const auto spec = MakeSpec(/*buffer_id=*/630, kExperts, kWindow);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_EQ(handle.host_victim_slots(), 3);
  ASSERT_EQ(handle.device_victim_slots(), 2);
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  // This thread polls as a device does, only much faster, and without the
  // calibration the stale limit is a number of polls. On a busy Windows
  // machine the server thread can be off the processor for that many polls,
  // and the acquire below would report a dead host. This test is not about
  // the watchdog, so the limit is put out of reach.
  MoeStreamHostUpdateTiming(
      mb, MoeStreamLoadRelaxedU32(&mb->wait_timeout_ticks), UINT32_MAX);
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  uint64_t* ready = handle.device_ready();
  const uint64_t* host_ready = handle.host_ready();
  const uint32_t stride = spec.layout.record_stride;
  const uint32_t copied = handle.h2d_bytes_per_copy();

  std::vector<std::vector<uint8_t>> records;
  records.reserve(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    records.push_back(MakeSyntheticExpertRecord(spec.layout, kSeed, e));
  }

  std::vector<int32_t> window = {0, 1, 2, 3};
  uint64_t rng = 0xfeedfacecafebeefull;
  const auto draw = [&rng](uint32_t n) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>((rng >> 33) % n);
  };
  const auto in_window = [&window](int32_t expert) {
    return std::find(window.begin(), window.end(), expert) != window.end();
  };

  for (int step = 1; step <= kSteps; ++step) {
    // Change 1 or 2 slots (sometimes moving an expert between slots in one
    // doorbell to exercise Pass 1 + Pass 2a).
    const uint32_t mode = draw(10);
    if (mode == 0) {
      std::swap(window[draw(kWindow)], window[draw(kWindow)]);
    } else {
      const uint32_t changes = mode < 8 ? 1u : 2u;
      for (uint32_t c = 0; c < changes; ++c) {
        const uint32_t s = draw(kWindow);
        int32_t e = 0;
        do {
          e = static_cast<int32_t>(draw(kExperts));
        } while (in_window(e));
        window[s] = e;
      }
    }
    SimulateDeviceWindowReady(mb, sh, ready, window,
                              static_cast<uint32_t>(step),
                              /*hinted=*/(step % 7 != 0));
    uint32_t plans[kWindow];
    uint32_t stalls[kWindow];
    for (uint32_t k = 0; k < kWindow; ++k) {
      uint32_t phys = 99u;
      plans[k] = MoeStreamAcquireEx(mb, sh, ready, host_ready, k, window[k],
                                    &stalls[k], &phys);
      ASSERT_LT(plans[k], uint32_t{kLiteRtNvidiaMoeStreamPlanErrorBase})
          << "step " << step << " slot " << k;
      const bool device = plans[k] == kLiteRtNvidiaMoeStreamPlanDevice;
      const uint32_t cap = static_cast<uint32_t>(
          kWindow + (device ? handle.device_victim_slots()
                            : handle.host_victim_slots()));
      ASSERT_LT(phys, cap) << "step " << step << " slot " << k;
      const uint8_t* bytes =
          (device ? handle.device_ring() : handle.host_ring()) + phys * stride;
      ASSERT_EQ(std::memcmp(bytes, records[window[k]].data(), copied), 0)
          << "step " << step << " slot " << k << " expert " << window[k]
          << (device ? " device" : " host") << " phys " << phys;
    }
    MoeStreamCommitShadowed(mb, sh, plans, stalls, kWindow);
  }
  EXPECT_EQ(session->victim_invariant_violations_for_test(), 0u);
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_GT(snap.victim_host_hits, 0);
  EXPECT_GT(snap.victim_vram_hits, 0);
  EXPECT_EQ(snap.errors, 0);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

TEST(MoeStreamSessionTest, VictimCacheStressTSan) {
  constexpr int kWindow = 4;
  constexpr int kExperts = 12;
  auto backend = std::make_unique<StreamLikeBackend>(microseconds(300));
  auto factory = [](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                    IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(layout, kSeed, exec);
    src->SetDelay(microseconds(40));
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 3;
  cfg.enable_calibration = false;
  cfg.host_victim_slots = 2;
  cfg.device_victim_slots = 2;
  auto session =
      Must(MoeStreamSession::Create(cfg, factory, std::move(backend)));
  session->SetVictimInvariantCheckForTest(true);
  const auto spec = MakeSpec(/*buffer_id=*/631, kExperts, kWindow);
  auto handle = Must(session->AttachGroup(spec));
  ASSERT_EQ(handle.host_victim_slots(), 2);
  ASSERT_EQ(handle.device_victim_slots(), 2);
  LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  // This thread polls as a device does, only much faster, and without the
  // calibration the stale limit is a number of polls. On a busy Windows
  // machine the server thread can be off the processor for that many polls,
  // and the acquire below would report a dead host. This test is not about
  // the watchdog, so the limit is put out of reach.
  MoeStreamHostUpdateTiming(
      mb, MoeStreamLoadRelaxedU32(&mb->wait_timeout_ticks), UINT32_MAX);
  LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
  uint64_t* ready = handle.device_ready();
  const uint64_t* host_ready = handle.host_ready();
  const uint32_t stride = spec.layout.record_stride;
  const uint32_t copied = handle.h2d_bytes_per_copy();

  std::vector<std::vector<uint8_t>> records;
  for (int e = 0; e < kExperts; ++e) {
    records.push_back(MakeSyntheticExpertRecord(spec.layout, kSeed, e));
  }

  std::vector<int32_t> window = {0, 1, 2, 3};
  std::vector<int32_t> before = {-1, -1, -1, -1};
  uint64_t rng = 0x13579bdf2468ace0ull;
  const auto draw = [&rng](uint32_t n) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>((rng >> 33) % n);
  };
  const auto in_window = [&window](int32_t expert) {
    return std::find(window.begin(), window.end(), expert) != window.end();
  };

  uint64_t steps = 0;
  uint64_t from_device = 0;
  uint64_t from_host = 0;
  const auto deadline = steady_clock::now() + milliseconds(2000);
  // Two seconds, and longer where they are too few for the steps that the
  // test expects: on Windows a sleep lasts a timer tick.
  while (steady_clock::now() < deadline || steps <= 100) {
    ++steps;
    const uint32_t slot = draw(kWindow);
    int32_t expert = before[slot];
    if (expert < 0 || in_window(expert) || draw(2) == 0) {
      do {
        expert = static_cast<int32_t>(draw(kExperts));
      } while (in_window(expert));
    }
    before[slot] = window[slot];
    window[slot] = expert;
    SimulateDeviceWindowReady(mb, sh, ready, window,
                              static_cast<uint32_t>(steps));
    uint32_t plans[kWindow];
    uint32_t stalls[kWindow];
    for (uint32_t k = 0; k < kWindow; ++k) {
      uint32_t phys = 99u;
      plans[k] = MoeStreamAcquireEx(mb, sh, ready, host_ready, k, window[k],
                                    &stalls[k], &phys);
      ASSERT_LT(plans[k], uint32_t{kLiteRtNvidiaMoeStreamPlanErrorBase})
          << "step " << steps << " slot " << k;
      const bool device = plans[k] == kLiteRtNvidiaMoeStreamPlanDevice;
      const uint8_t* bytes =
          (device ? handle.device_ring() : handle.host_ring()) + phys * stride;
      ASSERT_EQ(std::memcmp(bytes, records[window[k]].data(), copied), 0)
          << "step " << steps << " slot " << k << " expert " << window[k]
          << (device ? " device" : " host") << " phys " << phys;
      if (device) {
        ++from_device;
      } else {
        ++from_host;
      }
    }
    MoeStreamCommitShadowed(mb, sh, plans, stalls, kWindow);
  }
  EXPECT_GT(steps, 100u);
  EXPECT_GT(from_device, 0u);
  EXPECT_GT(from_host, 0u);
  EXPECT_EQ(session->victim_invariant_violations_for_test(), 0u);
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_GT(snap.victim_host_hits, 0);
  EXPECT_GT(snap.victim_vram_hits, 0);
  EXPECT_EQ(snap.errors, 0);
  EXPECT_TRUE(session->CheckStatus().HasValue());
}

// --- Deliverable 5: io_uring polling integration & ResolveIoThreads ---------

TEST(MoeStreamSessionTest, ResolveIoThreadsDefault) {
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/0, /*hw=*/0), 2);
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/0, /*hw=*/1), 1);
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/0, /*hw=*/4), 4);
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/0, /*hw=*/16),
            16);
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/0, /*hw=*/24),
            16);
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/0, /*hw=*/64),
            16);
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/3, /*hw=*/64),
            3);
  EXPECT_EQ(ResolveMoeStreamIoThreadsForHardware(/*requested=*/32, /*hw=*/8),
            32);
}

// Synthetic polling ExpertRecordSource that records which thread submits and
// polls async reads, verifies HintDestinationRange(), and supports gating
// completions to exercise Stop() draining.
class FakePollingRecordSource final : public ExpertRecordSource {
 public:
  FakePollingRecordSource(const ExpertRecordLayout& layout, uint64_t seed)
      : layout_(layout), seed_(seed) {}

  const ExpertRecordLayout& layout() const override { return layout_; }
  bool direct_io() const override { return true; }
  bool is_polling() const override { return true; }

  void HintDestinationRange(void* base, size_t bytes) override {
    std::lock_guard<std::mutex> lock(mu_);
    hint_base_ = base;
    hint_bytes_ = bytes;
    ++hint_calls_;
  }

  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override {
    blocking_calls_.fetch_add(1, std::memory_order_relaxed);
    return ReadRecordPrefix(expert, dst, layout_.record_stride, nullptr);
  }

  LiteRtStatus ReadRecordPrefix(
      uint32_t expert, void* dst, uint32_t bytes,
      weight_loader::streaming::ReadObserver* /*observer*/) override {
    blocking_calls_.fetch_add(1, std::memory_order_relaxed);
    const auto rec = MakeSyntheticExpertRecord(layout_, seed_, expert);
    std::memcpy(dst, rec.data(), bytes);
    return kLiteRtStatusOk;
  }

  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override {
    ReadRecordPrefixAsync(expert, dst, layout_.record_stride, std::move(done));
  }

  void ReadRecordPrefixAsync(uint32_t expert, void* dst, uint32_t bytes,
                             std::function<void(LiteRtStatus)> done) override {
    std::lock_guard<std::mutex> lock(mu_);
    submit_threads_.insert(std::this_thread::get_id());
    pending_.push_back(Pending{expert, dst, bytes, std::move(done)});
  }

  size_t PollCompletions() override {
    std::vector<Pending> ready;
    {
      std::lock_guard<std::mutex> lock(mu_);
      poll_threads_.insert(std::this_thread::get_id());
      if (hold_completions_ || pending_.empty()) return 0u;
      ready.swap(pending_);
    }
    for (Pending& op : ready) {
      const auto rec = MakeSyntheticExpertRecord(layout_, seed_, op.expert);
      std::memcpy(op.dst, rec.data(), op.bytes);
      {
        std::lock_guard<std::mutex> lock(mu_);
        counters_.reads += 1;
        counters_.bytes_read += op.bytes;
        counters_.os_read_syscalls += 1;
        callback_threads_.insert(std::this_thread::get_id());
      }
      op.done(kLiteRtStatusOk);
    }
    return ready.size();
  }

  size_t in_flight() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return pending_.size();
  }

  weight_loader::streaming::StreamCounters counters() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return counters_;
  }

  void SetHoldCompletions(bool hold) {
    std::lock_guard<std::mutex> lock(mu_);
    hold_completions_ = hold;
  }

  void* hint_base() const {
    std::lock_guard<std::mutex> lock(mu_);
    return hint_base_;
  }
  size_t hint_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return hint_bytes_;
  }
  int hint_calls() const {
    std::lock_guard<std::mutex> lock(mu_);
    return hint_calls_;
  }
  int blocking_calls() const {
    return blocking_calls_.load(std::memory_order_relaxed);
  }
  std::set<std::thread::id> submit_threads() const {
    std::lock_guard<std::mutex> lock(mu_);
    return submit_threads_;
  }
  std::set<std::thread::id> callback_threads() const {
    std::lock_guard<std::mutex> lock(mu_);
    return callback_threads_;
  }

 private:
  struct Pending {
    uint32_t expert = 0;
    void* dst = nullptr;
    uint32_t bytes = 0;
    std::function<void(LiteRtStatus)> done;
  };

  ExpertRecordLayout layout_;
  uint64_t seed_ = 0;
  mutable std::mutex mu_;
  std::vector<Pending> pending_;
  bool hold_completions_ = false;
  void* hint_base_ = nullptr;
  size_t hint_bytes_ = 0;
  int hint_calls_ = 0;
  weight_loader::streaming::StreamCounters counters_;
  std::set<std::thread::id> submit_threads_;
  std::set<std::thread::id> poll_threads_;
  std::set<std::thread::id> callback_threads_;
  std::atomic<int> blocking_calls_{0};
};

TEST(MoeStreamSessionTest, PollingSourceCompletesOnTheServerThread) {
  constexpr int kWindow = 4;
  constexpr uint32_t kExperts = 16;
  const auto spec = MakeSpec(/*buffer_id=*/701, kExperts, kWindow,
                             /*record_alignment=*/16384);
  for (const bool traced : {false, true}) {
    SCOPED_TRACE(traced ? "traced" : "untraced");
    FakePollingRecordSource* raw_source = nullptr;
    auto factory = [&](uint32_t, const ExpertRecordLayout& layout, uint64_t,
                       IoExecutor*)
        -> Expected<std::unique_ptr<ExpertRecordSource>> {
      auto src = std::make_unique<FakePollingRecordSource>(layout, kSeed);
      raw_source = src.get();
      return std::unique_ptr<ExpertRecordSource>(std::move(src));
    };

    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.host_victim_slots = 2;
    if (traced) {
      cfg.debug.trace_path =
          testing::TempDir() + "/polling_source_trace.json";
    }
    auto session = Must(MoeStreamSession::Create(
        cfg, factory, CreateHostMoeStreamDeviceBackend()));
    const std::string trace_path = session->trace_output_path();
    if (!trace_path.empty()) std::remove(trace_path.c_str());

    auto handle = Must(session->AttachGroup(spec));
    ASSERT_NE(raw_source, nullptr);
    // HintDestinationRange received the full host ring (including victims).
    EXPECT_EQ(raw_source->hint_calls(), 1);
    EXPECT_EQ(raw_source->hint_base(), handle.host_ring());
    EXPECT_EQ(raw_source->hint_bytes(),
              size_t{kWindow + 2} * spec.layout.record_stride);

    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    LiteRtNvidiaMoeStreamShadow* sh = handle.device_shadow();
    ASSERT_TRUE(WaitForHostReadyWindow(handle, {0, 1, 2, 3}));
    SimulateDeviceWindowReady(mb, sh, handle.device_ready(), {10, 1, 11, 3},
                              /*step=*/1);
    ASSERT_TRUE(WaitForHostReadyWindow(handle, {10, 1, 11, 3}));

    const std::thread::id server_tid = session->server_thread_id_for_test();
    EXPECT_EQ(raw_source->submit_threads(),
              (std::set<std::thread::id>{server_tid}));
    EXPECT_EQ(raw_source->callback_threads(),
              (std::set<std::thread::id>{server_tid}));
    // Traced mode kept the async polling path (zero blocking ReadRecord calls).
    EXPECT_EQ(raw_source->blocking_calls(), 0);
    EXPECT_EQ(raw_source->counters().reads, 6u);

    // Gate a new read and verify Stop() drains in-flight polling reads cleanly.
    raw_source->SetHoldCompletions(true);
    SimulateDeviceWindowReady(mb, sh, handle.device_ready(), {12, 1, 11, 3},
                              /*step=*/2);
    ASSERT_TRUE(WaitUntil([&] { return raw_source->in_flight() == 1u; }));
    std::thread releaser([&] {
      std::this_thread::sleep_for(milliseconds(20));
      raw_source->SetHoldCompletions(false);
    });
    session->Stop();
    releaser.join();
    EXPECT_EQ(raw_source->in_flight(), 0u);
    EXPECT_EQ(raw_source->counters().reads, 7u);

    if (traced) {
      const Json trace = ReadJsonFile(trace_path);
      ASSERT_FALSE(trace.is_discarded());
      EXPECT_EQ(EventsNamed(trace, "io_read").size(), 7u);
    }
  }
}

TEST(MoeStreamSessionTest, FallsBackWhenIoUringIsUnsupported) {
  constexpr int kWindow = 4;
  constexpr uint32_t kExperts = 16;
  const auto spec = MakeSpec(/*buffer_id=*/702, kExperts, kWindow);
  const std::string bank_path = WriteBankFile(spec, "uring_fallback_bank.bin");

  weight_loader::WeightFileRange range;
  range.path = bank_path.c_str();
  range.offset = 0;
  range.length = spec.bank_length;

  IoExecutor executor(2);
  // 1. DirectIoMode::kOff forces io_uring -> Unsupported; fallback succeeds.
  {
    weight_loader::streaming::FileSourceOptions opts;
    opts.direct_io = weight_loader::streaming::DirectIoMode::kOff;
    opts.executor = &executor;
    bool used_io_uring = true;
    std::string fallback_reason;
    auto src_or = OpenWindowedExpertRecordSource(
        range, spec.layout, opts, /*use_io_uring=*/true, /*queue_depth=*/64,
        &used_io_uring, &fallback_reason);
    ASSERT_TRUE(src_or.HasValue()) << src_or.Error().Message();
    EXPECT_FALSE(used_io_uring);
    EXPECT_FALSE(fallback_reason.empty());
    EXPECT_FALSE((*src_or)->is_polling());
  }

  // 2. use_io_uring == false skips io_uring completely (no fallback reason).
  {
    weight_loader::streaming::FileSourceOptions opts;
    opts.direct_io = weight_loader::streaming::DirectIoMode::kAuto;
    opts.executor = &executor;
    bool used_io_uring = true;
    std::string fallback_reason = "sentinel";
    auto src_or = OpenWindowedExpertRecordSource(
        range, spec.layout, opts, /*use_io_uring=*/false, /*queue_depth=*/64,
        &used_io_uring, &fallback_reason);
    ASSERT_TRUE(src_or.HasValue()) << src_or.Error().Message();
    EXPECT_FALSE(used_io_uring);
    EXPECT_TRUE(fallback_reason.empty());
  }

  // 3. Real I/O error (truncated bank) propagates instead of falling back.
  {
    const std::string short_path =
        testing::TempDir() + "/uring_truncated_bank.bin";
    std::FILE* f = std::fopen(short_path.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    std::vector<uint8_t> small(4096, 0);
    ASSERT_EQ(std::fwrite(small.data(), 1, small.size(), f), small.size());
    ASSERT_EQ(std::fclose(f), 0);
    weight_loader::WeightFileRange bad_range;
    bad_range.path = short_path.c_str();
    bad_range.offset = 0;
    bad_range.length = spec.bank_length;
    weight_loader::streaming::FileSourceOptions opts;
    opts.direct_io = weight_loader::streaming::DirectIoMode::kAuto;
    opts.executor = &executor;
    auto bad_or = OpenWindowedExpertRecordSource(
        bad_range, spec.layout, opts, /*use_io_uring=*/true);
    ASSERT_FALSE(bad_or.HasValue());
    EXPECT_EQ(bad_or.Error().Status(), kLiteRtStatusErrorFileIO);
  }

  // 4. End-to-end session using OpenWindowedExpertRecordSource works whether
  //    the host kernel supports io_uring or falls back to thread-pool reads.
  {
    auto factory = [&](uint32_t, const ExpertRecordLayout& layout,
                       uint64_t length, IoExecutor* exec)
        -> Expected<std::unique_ptr<ExpertRecordSource>> {
      weight_loader::WeightFileRange r;
      r.path = bank_path.c_str();
      r.offset = 0;
      r.length = length;
      weight_loader::streaming::FileSourceOptions opts;
      opts.direct_io = weight_loader::streaming::DirectIoMode::kAuto;
      opts.executor = exec;
      return OpenWindowedExpertRecordSource(r, layout, opts,
                                            /*use_io_uring=*/true);
    };
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    auto session = Must(MoeStreamSession::Create(
        cfg, factory, CreateHostMoeStreamDeviceBackend()));
    auto handle = Must(session->AttachGroup(spec));
    LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
    ASSERT_TRUE(WaitForWindow(mb, {0, 1, 2, 3}, /*device=*/true));
    SimulateDeviceWindowReady(mb, handle.device_shadow(), handle.device_ready(),
                              {9, 1, 2, 14}, /*step=*/1);
    ASSERT_TRUE(WaitForWindow(mb, {9, 1, 2, 14}, /*device=*/true));
    const auto rec9 = MakeSyntheticExpertRecord(spec.layout, kSeed, 9);
    EXPECT_EQ(std::memcmp(handle.device_ring(), rec9.data(),
                          handle.h2d_bytes_per_copy()),
              0);
    EXPECT_TRUE(session->CheckStatus().HasValue());
  }
}

}  // namespace
}  // namespace litert::nvidia
