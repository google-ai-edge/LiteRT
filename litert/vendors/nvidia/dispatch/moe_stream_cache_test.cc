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

#include "litert/vendors/nvidia/dispatch/moe_stream_cache.h"

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <random>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_cache_test_device.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"
#include "litert/vendors/nvidia/trtllm/lut_moe_reference.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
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

namespace streaming = weight_loader::streaming;
using std::chrono::microseconds;
using std::chrono::milliseconds;
using std::chrono::steady_clock;
using streaming::DirectIoMode;
using streaming::ExpertRecordLayout;
using streaming::ExpertRecordSource;
using streaming::FileSourceOptions;
using streaming::IoExecutor;
using streaming::LutMoeRecordLayout;
using streaming::MemoryAvailability;
using streaming::RecordGeometry;
using streaming::stream_testing::FakeExpertRecordSource;
using streaming::stream_testing::MakeSyntheticExpertRecord;

constexpr uint64_t kGiB = uint64_t{1} << 30;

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

bool RequireIoUring() {
  const char* value =
      std::getenv("LITERT_WEIGHT_STREAMING_TEST_REQUIRE_IO_URING");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

std::vector<uint8_t> BuildLutBank(const LutMoeRecordLayout& layout,
                                  uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> bank(static_cast<size_t>(layout.bank_bytes()), 0);
  streaming::SerializeLutMoeBankHeader(layout, bank.data());

  if (layout.has_tensor_scales()) {
    std::vector<float> scales(2 * layout.num_experts);
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      scales[e] = 0.5f + 0.01f * static_cast<float>((e + seed) % 17 + 1);
      scales[layout.num_experts + e] =
          0.25f + 0.01f * static_cast<float>((e * 3 + seed) % 19 + 1);
    }
    std::memcpy(bank.data() + layout.tensor_scales_offset, scales.data(),
                scales.size() * sizeof(float));
  }

  const auto code_fmt = static_cast<lut::LutCodeFormat>(layout.code_format);
  const auto scale_fmt = static_cast<lut::LutScaleFormat>(layout.scale_format);
  auto next_code = [&]() -> uint8_t {
    if (code_fmt == lut::LutCodeFormat::kE2m1) {
      return static_cast<uint8_t>(rng() & 0xffu);
    }
    // Avoid E4M3 NaN (0x7f, 0xff) and keep magnitudes well-conditioned.
    uint8_t v = static_cast<uint8_t>(rng() & 0x7eu);
    if (rng() & 1u) v |= 0x80u;
    return v;
  };
  auto next_scale = [&]() -> uint8_t {
    if (scale_fmt == lut::LutScaleFormat::kE4m3) {
      // Positive finite E4M3 scales in [0x10, 0x48].
      const uint8_t v = static_cast<uint8_t>(0x10u + (rng() % 0x38u));
      EXPECT_TRUE(lut::LutScaleCodeIsValid(code_fmt, scale_fmt, v));
      return v;
    }
    // UE8M0 scales around 2^-3 .. 2^2 (valid for both E2M1 and E4M3).
    const uint8_t v = static_cast<uint8_t>(124u + (rng() % 6u));
    EXPECT_TRUE(lut::LutScaleCodeIsValid(code_fmt, scale_fmt, v));
    return v;
  };

  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    uint8_t* rec = bank.data() + layout.record_offset(e);
    for (uint64_t i = 0; i < layout.up_codes_bytes(); ++i) {
      rec[layout.up_codes_offset + i] = next_code();
    }
    for (uint64_t i = 0; i < layout.down_codes_bytes(); ++i) {
      rec[layout.down_codes_offset + i] = next_code();
    }
    for (uint64_t i = 0; i < layout.up_scales_bytes(); ++i) {
      rec[layout.up_scales_offset + i] = next_scale();
    }
    for (uint64_t i = 0; i < layout.down_scales_bytes(); ++i) {
      rec[layout.down_scales_offset + i] = next_scale();
    }
  }
  return bank;
}

lut::LutMoeReference MakeReference(const LutMoeRecordLayout& layout, int rows,
                                   int top_k, const float* up_scale,
                                   const float* down_scale) {
  lut::LutMoeReference ref{};
  ref.rows = rows;
  ref.top_k = top_k;
  ref.experts = static_cast<int>(layout.num_experts);
  ref.model_dim = static_cast<int>(layout.model_dim);
  ref.hidden_dim = static_cast<int>(layout.hidden_dim);
  ref.code_bits = static_cast<int>(layout.code_bits());
  ref.block = static_cast<int>(layout.block);
  ref.up_codes = layout.up_codes_offset;
  ref.up_scales = layout.up_scales_offset;
  ref.down_codes = layout.down_codes_offset;
  ref.down_scales = layout.down_scales_offset;
  ref.relu_square = layout.activation == streaming::kLutMoeActivationReluSquare;
  ref.activation_limit = layout.activation_limit;
  ref.up_tensor_scale = up_scale;
  ref.down_tensor_scale = down_scale;
  return ref;
}

std::vector<float> RunResident(const LutMoeRecordLayout& layout,
                               const std::vector<uint8_t>& bank, int rows,
                               int top_k, const float* x,
                               const int32_t* top_indices,
                               const float* top_weights) {
  std::vector<float> scales(2 * layout.num_experts, 1.0f);
  if (layout.has_tensor_scales()) {
    std::memcpy(scales.data(), bank.data() + layout.tensor_scales_offset,
                scales.size() * sizeof(float));
  }
  const auto tables = lut::MakeLutTables(
      static_cast<lut::LutCodeFormat>(layout.code_format),
      static_cast<lut::LutScaleFormat>(layout.scale_format));
  const auto ref = MakeReference(layout, rows, top_k, scales.data(),
                                 scales.data() + layout.num_experts);
  std::vector<const uint8_t*> records(layout.num_experts);
  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    records[e] = bank.data() + layout.record_offset(e);
  }
  std::vector<float> partial(
      static_cast<size_t>(rows) * top_k * layout.model_dim, 0.0f);
  std::vector<float> output(static_cast<size_t>(rows) * layout.model_dim, 0.0f);
  ref.Pass(tables, x, top_indices, top_weights, records.data(),
           /*slot_of=*/nullptr, partial.data());
  ref.Combine(top_indices, /*slot_tables=*/nullptr, 0, partial.data(),
              output.data());
  return output;
}

void ExpectBitIdentical(const std::vector<float>& actual,
                        const std::vector<float>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    uint32_t a = 0;
    uint32_t b = 0;
    std::memcpy(&a, &actual[i], sizeof(a));
    std::memcpy(&b, &expected[i], sizeof(b));
    ASSERT_EQ(a, b) << "Bit mismatch at index " << i << " (" << actual[i]
                    << " vs " << expected[i] << ")";
  }
}

struct FakeBankStore {
  std::unordered_map<uint32_t, std::vector<uint8_t>> banks;
  std::mutex mu;  // NOLINT(build/c++11)
  std::unordered_map<uint32_t, std::vector<FakeExpertRecordSource*>> opened;
  std::function<void(uint32_t, FakeExpertRecordSource*)> on_open;

  MoeStreamCacheSourceFactory MakeFactory() {
    return [this](uint32_t id, const RecordGeometry& geometry, uint64_t,
                  IoExecutor* executor, DirectIoMode)
               -> Expected<std::unique_ptr<ExpertRecordSource>> {
      auto it = banks.find(id);
      if (it == banks.end()) {
        return Error(kLiteRtStatusErrorNotFound, "Unknown fake LUT bank");
      }
      auto src =
          std::make_unique<FakeExpertRecordSource>(geometry, it->second,
                                                   executor);
      if (executor != nullptr) {
        std::lock_guard<std::mutex> lock(mu);  // NOLINT(build/c++11)
        opened[id].push_back(src.get());
        if (on_open) on_open(id, src.get());
      }
      return std::unique_ptr<ExpertRecordSource>(std::move(src));
    };
  }
};

// Wraps the host backend to return a fixed calibration count so tests verify
// session stale_poll_limit calibration without CUDA.
class CalibratingHostBackend : public MoeStreamDeviceBackend {
 public:
  CalibratingHostBackend(uint32_t polls, uint32_t ticks)
      : inner_(CreateHostMoeStreamDeviceBackend()),
        polls_(polls),
        ticks_(ticks) {}

  Expected<void> InitTransferThread() override {
    return inner_->InitTransferThread();
  }
  void ShutdownTransferThread() override { inner_->ShutdownTransferThread(); }
  bool SupportsDeviceTier() const override {
    return inner_->SupportsDeviceTier();
  }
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
    return inner_->StartH2D(dst_device, src_host, bytes);
  }
  bool SupportsReadyTable() const override {
    return inner_->SupportsReadyTable();
  }
  Expected<MoeStreamAsyncCopyHandle> StartH2DAndPublish(
      void* dst_device, const void* src_host, size_t bytes, void* ready_table,
      uint32_t index, uint64_t expected, uint64_t desired) override {
    return inner_->StartH2DAndPublish(dst_device, src_host, bytes, ready_table,
                                      index, expected, desired);
  }
  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) override {
    return inner_->PollCopyComplete(handle);
  }
  Expected<uint32_t> CalibrateHeartbeatPolls(
      const void*, uint32_t, uint32_t, uint32_t* measured_ticks) override {
    if (measured_ticks != nullptr) *measured_ticks = ticks_;
    return polls_;
  }
  bool ReadCacheControl(const moe_cache::Control* device,
                        moe_cache::Control* host) override {
    return inner_->ReadCacheControl(device, host);
  }
  MoeStreamDeviceBackendStats DebugStats() const override {
    return inner_->DebugStats();
  }

 protected:
  std::unique_ptr<MoeStreamDeviceBackend> inner_;

 private:
  uint32_t polls_;
  uint32_t ticks_;
};

// The host backend, with a record of what each push of a cache record was
// told that its fill is: of a wave of a prefill batch, or of a decode step.
class PushKindBackend final : public CalibratingHostBackend {
 public:
  PushKindBackend() : CalibratingHostBackend(/*polls=*/1, /*ticks=*/1) {}

  Expected<MoeStreamAsyncCopyHandle> StartCachePush(
      const moe_cache::View& view, const moe_cache::Fill& fill,
      void* dst_device, const void* src_host, const void* src_mapped_device,
      size_t bytes, bool bank) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);  // NOLINT(build/c++11)
      (bank ? bank_keys_ : decode_keys_).push_back(fill.key);
    }
    return inner_->StartCachePush(view, fill, dst_device, src_host,
                                  src_mapped_device, bytes, bank);
  }

  // The keys pushed so far, in ascending order.
  std::vector<int32_t> Keys(bool bank) const {
    std::lock_guard<std::mutex> lock(mutex_);  // NOLINT(build/c++11)
    std::vector<int32_t> keys = bank ? bank_keys_ : decode_keys_;
    std::sort(keys.begin(), keys.end());
    return keys;
  }

 private:
  mutable std::mutex mutex_;  // NOLINT(build/c++11)
  std::vector<int32_t> bank_keys_;
  std::vector<int32_t> decode_keys_;
};

// Wraps the host backend for the tests of the server's I/O policy. A copy to
// the device completes only once the test lets it (so that its ring span or
// host slot stays in use), and every pinned allocation is recorded with the
// number of copies that were under way when it was made.
class GatedHostBackend final : public MoeStreamDeviceBackend {
 public:
  struct Allocation {
    size_t bytes;
    size_t alignment;
    int copies_in_flight;
    // When the allocation was asked for and when it was there.
    steady_clock::time_point begin;
    steady_clock::time_point end;
  };
  struct Shared {
    std::atomic<bool> hold_copies{false};
    std::atomic<int> copies_started{0};
    std::atomic<int> copies_completed{0};
    std::atomic<int> frees{0};
    // An allocation of at least this many bytes fails. Zero: none does.
    std::atomic<size_t> fail_allocations_from{0};
    // An allocation of exactly this many bytes fails (zero: none does), and
    // when each one that failed was asked for.
    std::atomic<size_t> fail_bytes{0};
    std::vector<steady_clock::time_point> failures;
    // An allocation of exactly slow_bytes takes this long.
    std::atomic<size_t> slow_bytes{0};
    std::atomic<int> slow_ms{0};
    // An allocation of exactly this many bytes waits until the test lets it.
    std::atomic<size_t> gated_bytes{0};
    std::atomic<bool> gate_open{true};
    std::atomic<int> gated_waiting{0};
    std::mutex mu;  // NOLINT(build/c++11)
    std::vector<Allocation> allocations;

    int CountAllocations(size_t bytes) {
      std::lock_guard<std::mutex> lock(mu);  // NOLINT(build/c++11)
      int count = 0;
      for (const Allocation& a : allocations) count += a.bytes == bytes;
      return count;
    }
    int MostCopiesDuringAllocation(size_t bytes) {
      std::lock_guard<std::mutex> lock(mu);  // NOLINT(build/c++11)
      int most = 0;
      for (const Allocation& a : allocations) {
        if (a.bytes == bytes) most = std::max(most, a.copies_in_flight);
      }
      return most;
    }
    int successful_allocations() {
      std::lock_guard<std::mutex> lock(mu);  // NOLINT(build/c++11)
      return static_cast<int>(allocations.size());
    }
    // The allocations of `bytes` bytes, in their order.
    std::vector<Allocation> AllocationsOf(size_t bytes) {
      std::lock_guard<std::mutex> lock(mu);  // NOLINT(build/c++11)
      std::vector<Allocation> found;
      for (const Allocation& a : allocations) {
        if (a.bytes == bytes) found.push_back(a);
      }
      return found;
    }
    std::vector<steady_clock::time_point> Failures() {
      std::lock_guard<std::mutex> lock(mu);  // NOLINT(build/c++11)
      return failures;
    }
  };

  explicit GatedHostBackend(std::shared_ptr<Shared> shared)
      : inner_(CreateHostMoeStreamDeviceBackend()), s_(std::move(shared)) {}

  Expected<void> InitTransferThread() override {
    return inner_->InitTransferThread();
  }
  void ShutdownTransferThread() override { inner_->ShutdownTransferThread(); }
  bool SupportsDeviceTier() const override {
    return inner_->SupportsDeviceTier();
  }
  Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) override {
    const auto begin = steady_clock::now();
    const size_t limit = s_->fail_allocations_from.load();
    if (limit != 0 && size >= limit) {
      return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                   "The test host cannot pin this much");
    }
    if (size == s_->fail_bytes.load()) {
      std::lock_guard<std::mutex> lock(s_->mu);  // NOLINT(build/c++11)
      s_->failures.push_back(begin);
      return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                   "The test host cannot pin this now");
    }
    if (size == s_->slow_bytes.load()) {
      std::this_thread::sleep_for(milliseconds(s_->slow_ms.load()));
    }
    if (size == s_->gated_bytes.load()) {
      s_->gated_waiting.fetch_add(1);
      while (!s_->gate_open.load()) {
        std::this_thread::sleep_for(microseconds(100));
      }
    }
    auto allocation = inner_->AllocateMapped(size, alignment);
    if (allocation) {
      std::lock_guard<std::mutex> lock(s_->mu);  // NOLINT(build/c++11)
      s_->allocations.push_back(
          {size, alignment,
           s_->copies_started.load() - s_->copies_completed.load(), begin,
           steady_clock::now()});
    }
    return allocation;
  }
  void FreeMapped(const MoeStreamMappedAllocation& alloc) override {
    s_->frees.fetch_add(1);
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
    return inner_->StartH2D(dst_device, src_host, bytes);
  }
  bool SupportsReadyTable() const override {
    return inner_->SupportsReadyTable();
  }
  // The record is on the "device" and published at once, as with the host
  // backend. What the test holds back is the completion that the session
  // waits for before it reuses the source of the copy.
  Expected<MoeStreamAsyncCopyHandle> StartH2DAndPublish(
      void* dst_device, const void* src_host, size_t bytes, void* ready_table,
      uint32_t index, uint64_t expected, uint64_t desired) override {
    auto handle = inner_->StartH2DAndPublish(dst_device, src_host, bytes,
                                             ready_table, index, expected,
                                             desired);
    if (handle && bytes != 0) {
      std::lock_guard<std::mutex> lock(s_->mu);  // NOLINT(build/c++11)
      copies_.insert(handle->token);
      s_->copies_started.fetch_add(1);
    }
    return handle;
  }
  Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) override {
    bool is_copy;
    {
      std::lock_guard<std::mutex> lock(s_->mu);  // NOLINT(build/c++11)
      is_copy = copies_.count(handle.token) != 0;
    }
    if (is_copy && s_->hold_copies.load()) return false;
    auto done = inner_->PollCopyComplete(handle);
    if (done && *done && is_copy) {
      std::lock_guard<std::mutex> lock(s_->mu);  // NOLINT(build/c++11)
      copies_.erase(handle.token);
      s_->copies_completed.fetch_add(1);
    }
    return done;
  }
  Expected<uint32_t> CalibrateHeartbeatPolls(
      const void*, uint32_t, uint32_t, uint32_t* measured_ticks) override {
    if (measured_ticks != nullptr) *measured_ticks = 0u;
    return 0u;
  }
  bool ReadCacheControl(const moe_cache::Control* device,
                        moe_cache::Control* host) override {
    return inner_->ReadCacheControl(device, host);
  }
  MoeStreamDeviceBackendStats DebugStats() const override {
    return inner_->DebugStats();
  }

 private:
  std::unique_ptr<MoeStreamDeviceBackend> inner_;
  std::shared_ptr<Shared> s_;
  std::unordered_set<uint64_t> copies_;
};

// Minimal pool record source for MixedWindowedPoolAndCacheGroups.
class FakePoolSource final : public ExpertRecordSource {
 public:
  FakePoolSource(const ExpertRecordLayout& layout, std::vector<uint8_t> bank,
                 IoExecutor* executor)
      : layout_(layout), bank_(std::move(bank)), executor_(executor) {}

  const ExpertRecordLayout& layout() const override { return layout_; }
  bool direct_io() const override { return false; }

  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override {
    if (expert >= layout_.num_experts || dst == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const size_t off = static_cast<size_t>(expert) * layout_.record_stride;
    std::memcpy(dst, bank_.data() + off, layout_.record_stride);
    reads_.fetch_add(1, std::memory_order_relaxed);
    bytes_.fetch_add(layout_.record_stride, std::memory_order_relaxed);
    return kLiteRtStatusOk;
  }

  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override {
    if (executor_ == nullptr) {
      done(ReadRecord(expert, dst));
      return;
    }
    executor_->Submit([this, expert, dst, done = std::move(done)](bool c) {
      done(c ? kLiteRtStatusCancelled : ReadRecord(expert, dst));
    });
  }

  streaming::StreamCounters counters() const override {
    streaming::StreamCounters sc;
    sc.reads = reads_.load(std::memory_order_relaxed);
    sc.bytes_read = bytes_.load(std::memory_order_relaxed);
    return sc;
  }

 private:
  ExpertRecordLayout layout_;
  std::vector<uint8_t> bank_;
  IoExecutor* executor_;
  std::atomic<uint64_t> reads_{0};
  std::atomic<uint64_t> bytes_{0};
};

TEST(MoeStreamCacheTest, StreamedIsBitIdenticalToResidentReference) {
  struct FormatCase {
    uint32_t code_format;
    uint32_t scale_format;
    uint32_t block;
    float activation_limit;
  };
  const FormatCase cases[] = {
      {streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16,
       0.0f},
      {streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32,
       4.0f},
      {streaming::kLutMoeCodeFormatE4m3, streaming::kLutMoeScaleFormatUe8m0, 32,
       0.0f},
  };

  for (size_t ci = 0; ci < std::size(cases); ++ci) {
    SCOPED_TRACE(testing::Message() << "format_case=" << ci);
    constexpr uint32_t kExperts = 40;
    constexpr int kTopK = 4;
    constexpr int kN0 = 64;
    constexpr int kNb = 16;
    LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
        kExperts, /*model_dim=*/64, /*hidden_dim=*/64, cases[ci].code_format,
        cases[ci].scale_format, cases[ci].block);
    layout.activation = streaming::kLutMoeActivationReluSquare;
    layout.activation_limit = cases[ci].activation_limit;

    FakeBankStore store;
    const uint32_t seed_off = static_cast<uint32_t>(ci);
    store.banks[100] = BuildLutBank(layout, /*seed=*/101 + seed_off);
    store.banks[101] = BuildLutBank(layout, /*seed=*/202 + seed_off);
    // Mismatched layout bank for validation check.
    LutMoeRecordLayout other = LutMoeRecordLayout::Canonical(
        kExperts, /*model_dim=*/128, /*hidden_dim=*/64, cases[ci].code_format,
        cases[ci].scale_format, cases[ci].block);
    store.banks[102] = BuildLutBank(other, /*seed=*/303);

    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.prefetch_initial_window = false;
    auto session = Must(MoeStreamSession::Create(
        cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));

    // Header mismatch across banks fails cleanly with no partial state.
    MoeStreamSession::CacheGroupSpec bad_spec;
    bad_spec.banks = {{100, store.banks[100].size()},
                      {102, store.banks[102].size()}};
    bad_spec.top_k = kTopK;
    bad_spec.n0 = kN0;
    EXPECT_FALSE(session->AttachCacheGroup(bad_spec).HasValue());
    EXPECT_FALSE(session->FindCacheGroup(100).HasValue());

    // Below minimum n0 fails with a clear message.
    MoeStreamSession::CacheGroupSpec tiny_spec;
    tiny_spec.banks = {{100, store.banks[100].size()}};
    tiny_spec.top_k = kTopK;
    tiny_spec.n0 = 63;
    auto tiny_res = session->AttachCacheGroup(tiny_spec);
    ASSERT_FALSE(tiny_res.HasValue());
    EXPECT_NE(tiny_res.Error().Message().find("64"), std::string::npos);

    MoeStreamSession::CacheGroupSpec spec;
    spec.banks = {{100, store.banks[100].size()},
                  {101, store.banks[101].size()}};
    spec.top_k = kTopK;
    spec.n0 = kN0;
    spec.nb_max = kNb;
    spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
    auto handle = Must(session->AttachCacheGroup(spec));

    // Idempotent re-attach returns the same group; FindCacheGroup finds both.
    auto again = Must(session->AttachCacheGroup(spec));
    EXPECT_EQ(again.owner(), handle.owner());
    EXPECT_EQ(Must(session->FindCacheGroup(100)).layer(100), 0);
    EXPECT_EQ(Must(session->FindCacheGroup(101)).layer(101), 1);
    EXPECT_EQ(handle.n0(), kN0);
    EXPECT_EQ(handle.num_slots(), kN0 + kNb);
    // Nothing beyond the minimum of 64 slots: a bank of one row's experts.
    EXPECT_EQ(handle.bank_width(), kTopK);
    EXPECT_EQ(handle.record_stride(), layout.record_stride);

    // Attach borrowed region and exercise both cache mode (two-pass and merged)
    // and multi-wave bank mode.
    std::vector<uint8_t> borrowed_buf(
        static_cast<size_t>(kNb) * layout.record_stride + 256, 0);
    uint8_t* borrowed_ptr = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(borrowed_buf.data()) + 255) &
        ~uintptr_t{255});
    ASSERT_TRUE(handle.SetBorrowedRegion(borrowed_ptr, kNb).HasValue());
    moe_cache_test::SetRegions(handle.view(), handle.dedicated(), kN0,
                               borrowed_ptr, kNb, /*borrow=*/true,
                               spec.inline_fill_max);

    const auto tables = lut::MakeLutTables(
        static_cast<lut::LutCodeFormat>(layout.code_format),
        static_cast<lut::LutScaleFormat>(layout.scale_format));
    std::mt19937 rng(4242 + static_cast<uint32_t>(ci));
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> w_dist(0.1f, 0.9f);

    const int row_counts[] = {1, 4, 8, 12, 2};
    for (size_t step = 0; step < std::size(row_counts); ++step) {
      const int rows = row_counts[step];
      const int layer = static_cast<int>(step % 2);
      const uint32_t bank_id = layer == 0 ? 100u : 101u;
      if (rows > moe_cache::kCacheRows) {
        moe_cache_test::Detach(handle.view(), kN0, kN0 + kNb);
        ASSERT_TRUE(handle.SetBorrowedRegion(nullptr, 0).HasValue());
      } else if (step == 4) {
        ASSERT_TRUE(handle.SetBorrowedRegion(borrowed_ptr, kNb).HasValue());
        moe_cache_test::SetRegions(handle.view(), handle.dedicated(), kN0,
                                   borrowed_ptr, kNb, /*borrow=*/true,
                                   spec.inline_fill_max);
      }

      std::vector<float> x(static_cast<size_t>(rows) * layout.model_dim);
      for (float& v : x) v = x_dist(rng);
      std::vector<int32_t> ids(static_cast<size_t>(rows) * kTopK);
      std::vector<float> weights(static_cast<size_t>(rows) * kTopK);
      for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < kTopK; ++k) {
          ids[r * kTopK + k] =
              static_cast<int32_t>((r * 7 + k * 5 + step * 11) % kExperts);
          weights[r * kTopK + k] = w_dist(rng);
        }
      }

      const float* scales = handle.device_tensor_scales(layer);
      const auto ref = MakeReference(layout, rows, kTopK, scales,
                                     scales + layout.num_experts);
      std::vector<float> actual(static_cast<size_t>(rows) * layout.model_dim);
      const bool two_pass = (step % 2 == 0);
      ASSERT_EQ(moe_cache_test::RunLayer(handle.view(), layer, ref, tables,
                                         x.data(), ids.data(), weights.data(),
                                         actual.data(), two_pass),
                moe_cache::kOk);

      const auto expected = RunResident(layout, store.banks[bank_id], rows,
                                        kTopK, x.data(), ids.data(),
                                        weights.data());
      ExpectBitIdentical(actual, expected);
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
    ASSERT_TRUE(WaitUntil([&] {
      return session->slowest_cache_fill_for_test().completed &&
             session->latest_cache_fill_for_test().completed;
    }));
    const SlowestCacheFillTiming slowest =
        session->slowest_cache_fill_for_test();
    EXPECT_GT(slowest.request_seq, 0u);
    EXPECT_GE(slowest.key, 0);
    EXPECT_GE(slowest.slot, 0);
    EXPECT_TRUE(slowest.has_read_done);
    EXPECT_TRUE(slowest.has_publish_call);
    EXPECT_TRUE(slowest.completed);
    EXPECT_LE(slowest.seen_us, slowest.read_done_us);
    EXPECT_LE(slowest.read_done_us, slowest.publish_call_us);
    EXPECT_LE(slowest.publish_call_us, slowest.copy_done_us);
    const SlowestCacheFillTiming latest = session->latest_cache_fill_for_test();
    EXPECT_GE(latest.request_seq, slowest.request_seq);
    EXPECT_TRUE(latest.completed);
    session->Stop();
  }
}

TEST(MoeStreamCacheTest, LruHostTierServesWithoutStorageRead) {
  constexpr uint32_t kExperts = 80;
  constexpr int kTopK = 4;
  constexpr int kN0 = 64;
  constexpr int kT1Slots = 72;  // Larger than T0 (64), smaller than bank (80).
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);

  FakeBankStore store;
  store.banks[1] = BuildLutBank(layout, /*seed=*/505);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  cfg.host_staging_bytes =
      static_cast<int64_t>(kT1Slots) * layout.record_stride;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{1, store.banks[1].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  spec.inline_fill_max = 8;
  // RAM-poor (20 GiB > 1.2 * 10 GiB) with >= 4 GiB available so T1 grows LRU.
  spec.memory = MemoryAvailability{32 * kGiB, 10 * kGiB};
  spec.total_bank_bytes = 20 * kGiB;
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View view = handle.view();
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kUe8m0);

  const std::vector<float> x(64, 0.5f);
  const std::vector<float> weights(kTopK, 0.25f);
  const auto ref =
      MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                    handle.device_tensor_scales(0) + kExperts);

  // Fill T0 (0..63) and then load 64..71 so experts 0..7 are evicted from T0
  // while remaining resident in the 72-slot LRU T1.
  for (int base = 0; base < 72; base += kTopK) {
    const int32_t ids[kTopK] = {base, base + 1, base + 2, base + 3};
    std::vector<float> out(64);
    ASSERT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), ids,
                                       weights.data(), out.data()),
              moe_cache::kOk);
  }

  // LRU host tier must never publish t1_dir entries.
  for (uint32_t e = 0; e < kExperts; ++e) {
    EXPECT_EQ(MoeStreamReadyLoad(view.t1_dir + e), 0u) << "expert=" << e;
  }
  ASSERT_EQ(view.slot_of[0], -1);  // Evicted from T0.

  ASSERT_TRUE(WaitUntil(
      [&] { return session->SnapshotMetrics().h2d_copies == 72; }));
  const MoeStreamMetricsSnapshot before = session->SnapshotMetrics();
  EXPECT_EQ(before.reads, 72);
  EXPECT_EQ(before.victim_host_hits, 0);
  EXPECT_EQ(before.h2d_copies, 72);

  // Request experts 0..3: all four miss T0, hit LRU T1 -> zero storage reads.
  const int32_t replay_ids[kTopK] = {0, 1, 2, 3};
  std::vector<float> actual(64);
  ASSERT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), replay_ids,
                                     weights.data(), actual.data()),
            moe_cache::kOk);
  const auto expected = RunResident(layout, store.banks[1], /*rows=*/1, kTopK,
                                    x.data(), replay_ids, weights.data());
  ExpectBitIdentical(actual, expected);

  ASSERT_TRUE(WaitUntil([&] {
    return session->SnapshotMetrics().h2d_copies == 72 + kTopK;
  })) << "h2d_copies=" << session->SnapshotMetrics().h2d_copies;
  const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
  EXPECT_EQ(after.reads, before.reads);  // Served without storage read.
  EXPECT_EQ(after.victim_host_hits, before.victim_host_hits + kTopK);
  EXPECT_EQ(after.h2d_copies, 72 + kTopK);
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
}

TEST(MoeStreamCacheTest, WriteOnceHostTierNeverRewritesAPublishedSlot) {
  constexpr uint32_t kExperts = 72;
  constexpr int kTopK = 4;
  constexpr int kN0 = 64;
  constexpr int kT1Slots = 4;  // Only 4 write-once slots; rest stream via ring.
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);

  FakeBankStore store;
  store.banks[2] = BuildLutBank(layout, /*seed=*/606);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  cfg.host_staging_bytes =
      static_cast<int64_t>(kT1Slots) * layout.record_stride;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{2, store.banks[2].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  spec.inline_fill_max = 8;
  // RAM-rich host -> write-once T1 with t1_dir publication.
  spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View view = handle.view();
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kE4m3);
  const std::vector<float> x(64, 0.25f);
  const std::vector<float> weights(kTopK, 0.25f);
  const auto ref =
      MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                    handle.device_tensor_scales(0) + kExperts);

  // First 4 misses occupy the 4 write-once T1 slots and publish t1_dir[0..3].
  const int32_t first_ids[kTopK] = {0, 1, 2, 3};
  std::vector<float> out(64);
  ASSERT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), first_ids,
                                     weights.data(), out.data()),
            moe_cache::kOk);

  uint64_t published_addrs[kT1Slots];
  std::vector<uint8_t> snapshots[kT1Slots];
  for (int e = 0; e < kT1Slots; ++e) {
    published_addrs[e] = MoeStreamReadyLoad(view.t1_dir + e);
    ASSERT_NE(published_addrs[e], 0u) << "expert=" << e;
    const auto* ptr = reinterpret_cast<const uint8_t*>(
        static_cast<uintptr_t>(published_addrs[e]));
    snapshots[e].assign(ptr, ptr + layout.record_stride);
  }

  // Stream the remaining 68 experts through the pinned ring, evicting 0..3
  // from T0. Published T1 slots must never be rewritten or revoked.
  for (int base = 4; base < static_cast<int>(kExperts); base += kTopK) {
    const int32_t ids[kTopK] = {base, base + 1, base + 2, base + 3};
    ASSERT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), ids,
                                       weights.data(), out.data()),
              moe_cache::kOk);
  }

  for (int e = 0; e < kT1Slots; ++e) {
    EXPECT_EQ(MoeStreamReadyLoad(view.t1_dir + e), published_addrs[e]);
    const auto* ptr = reinterpret_cast<const uint8_t*>(
        static_cast<uintptr_t>(published_addrs[e]));
    EXPECT_EQ(std::memcmp(ptr, snapshots[e].data(), layout.record_stride), 0);
  }
  for (uint32_t e = kT1Slots; e < kExperts; ++e) {
    EXPECT_EQ(MoeStreamReadyLoad(view.t1_dir + e), 0u);
  }
  ASSERT_EQ(view.slot_of[0], -1);

  // Re-requesting 0..3 now completes via F1 inline fills directly from t1_dir
  // with zero additional doorbells and zero storage reads.
  const MoeStreamMetricsSnapshot before = session->SnapshotMetrics();
  ASSERT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), first_ids,
                                     weights.data(), out.data()),
            moe_cache::kOk);
  const auto expected = RunResident(layout, store.banks[2], /*rows=*/1, kTopK,
                                    x.data(), first_ids, weights.data());
  ExpectBitIdentical(out, expected);

  const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
  EXPECT_EQ(after.reads, before.reads);
  EXPECT_EQ(after.doorbells, before.doorbells);
  EXPECT_EQ(after.victim_host_hits, before.victim_host_hits + kT1Slots);
  EXPECT_EQ(view.control->inline_fills, static_cast<uint64_t>(kT1Slots));
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();

  // Verify write-once background warming populates t1_dir without a doorbell.
  MoeStreamSessionConfig warm_cfg = cfg;
  warm_cfg.prefetch_initial_window = true;
  auto warm_session = Must(MoeStreamSession::Create(
      warm_cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));
  auto warm_handle = Must(warm_session->AttachCacheGroup(spec));
  const moe_cache::View warm_view = warm_handle.view();
  ASSERT_TRUE(WaitUntil([&] {
    for (int e = 0; e < kT1Slots; ++e) {
      if (MoeStreamReadyLoad(warm_view.t1_dir + e) == 0u) return false;
    }
    return true;
  }));
  const auto warm_ref = MakeReference(
      layout, /*rows=*/1, kTopK, warm_handle.device_tensor_scales(0),
      warm_handle.device_tensor_scales(0) + kExperts);
  std::vector<float> warm_out(64);
  ASSERT_EQ(moe_cache_test::RunLayer(warm_view, 0, warm_ref, tables, x.data(),
                                     first_ids, weights.data(),
                                     warm_out.data()),
            moe_cache::kOk);
  ExpectBitIdentical(warm_out, expected);
  EXPECT_EQ(warm_view.control->doorbells, 0u);
  EXPECT_EQ(warm_view.control->inline_fills, static_cast<uint64_t>(kT1Slots));
  EXPECT_TRUE(warm_session->CheckStatus().HasValue());
  warm_session->Stop();
}

// A layer whose plugin launches no fill kernel plans without inline fills. A
// miss whose record the directory maps then rings the host too, which serves
// it from its pinned copy: no storage read, and nothing left for a fill that
// will not run. The pool's own inline limit stays nonzero throughout, so the
// plan obeys the caller, not the limit.
TEST(MoeStreamCacheTest, PlanWithoutInlineFillsRingsTheHostForMappedRecords) {
  constexpr uint32_t kExperts = 76;
  constexpr int kTopK = 4;
  constexpr int kN0 = 64;
  constexpr int kT1Slots = 12;  // Experts 0..11 get pinned, mapped records.
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  FakeBankStore store;
  store.banks[2] = BuildLutBank(layout, /*seed=*/909);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  cfg.host_staging_bytes =
      static_cast<int64_t>(kT1Slots) * layout.record_stride;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));
  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{2, store.banks[2].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  spec.inline_fill_max = 8;
  spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View view = handle.view();
  ASSERT_EQ(view.control->inline_fill_max, 8);
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kE4m3);
  const std::vector<float> x(64, 0.25f);
  const std::vector<float> weights(kTopK, 0.25f);
  const auto ref =
      MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                    handle.device_tensor_scales(0) + kExperts);
  std::vector<float> out(64);
  const auto run = [&](int first, bool two_pass, bool inline_fills) {
    const int32_t ids[kTopK] = {first, first + 1, first + 2, first + 3};
    const auto status = moe_cache_test::RunLayer(
        view, 0, ref, tables, x.data(), ids, weights.data(), out.data(),
        two_pass, /*stale_limit_override=*/0, inline_fills);
    if (status == moe_cache::kOk) {
      ExpectBitIdentical(out, RunResident(layout, store.banks[2], /*rows=*/1,
                                          kTopK, x.data(), ids,
                                          weights.data()));
    }
    return status;
  };

  // The first misses take the pinned host slots, which the directory maps.
  // The other 64 experts then fill the pool and evict them from the device.
  for (int first = 0; first < static_cast<int>(kExperts); first += kTopK) {
    ASSERT_EQ(run(first, /*two_pass=*/true, /*inline_fills=*/false),
              moe_cache::kOk);
  }
  for (int e = 0; e < static_cast<int>(kExperts); ++e) {
    EXPECT_EQ(MoeStreamReadyLoad(view.t1_dir + e) != 0u, e < kT1Slots) << e;
    EXPECT_EQ(view.slot_of[e] < 0, e < kT1Slots) << e;
  }
  EXPECT_EQ(view.control->inline_fills, 0u);
  EXPECT_EQ(view.control->doorbells, uint64_t{kExperts / kTopK});

  // Mapped and few enough for the pool's limit, yet the host's: one doorbell
  // per plan and no read, with and without the hit pass.
  for (int first : {0, 4}) {
    SCOPED_TRACE(first);
    const MoeStreamMetricsSnapshot before = session->SnapshotMetrics();
    ASSERT_EQ(run(first, /*two_pass=*/first == 0, /*inline_fills=*/false),
              moe_cache::kOk);
    const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
    EXPECT_EQ(after.reads, before.reads);
    EXPECT_EQ(after.doorbells, before.doorbells + 1);
    EXPECT_EQ(after.victim_host_hits, before.victim_host_hits + kTopK);
    EXPECT_EQ(after.inline_fills, 0);
    EXPECT_EQ(view.control->inline_count, 0);
  }
  // The same kind of plan with inline fills keeps all four for the device.
  const MoeStreamMetricsSnapshot before = session->SnapshotMetrics();
  ASSERT_EQ(run(8, /*two_pass=*/true, /*inline_fills=*/true), moe_cache::kOk);
  const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
  EXPECT_EQ(after.reads, before.reads);
  EXPECT_EQ(after.doorbells, before.doorbells);
  EXPECT_EQ(after.inline_fills, kTopK);
  EXPECT_TRUE(session->CheckStatus().HasValue());

  // The metrics line reports this group's switches and counters.
  const std::string line = session->DebugMetricsLine();
  EXPECT_EQ(line.find('\n'), std::string::npos) << line;
  for (const std::string& part :
       {std::string("reads="), std::string(" inline_fills=4 "),
        std::string(" | backend: started="), std::string(" | ring: cap="),
        std::string(" | cfg: push=copy server_spin_us="),
        " inline_fill_max=8 n0=64 bank_width=" +
            std::to_string(handle.bank_width())}) {
    EXPECT_NE(line.find(part), std::string::npos) << part << "\nin: " << line;
  }
  EXPECT_EQ(line.find("ring: cap=0 "), std::string::npos) << line;
  session->Stop();
}

// Per-miss inline split: when a plan misses more experts than inline_fill_max,
// the first inline_fill_max mapped misses stay inline while unmapped misses
// and mapped misses past the cap go to the host in the same step.
TEST(MoeStreamCacheTest, PerMissInlineFillSplitServesMappedAndHostTogether) {
  constexpr uint32_t kExperts = 76;
  constexpr int kTopK = 4;
  constexpr int kN0 = 64;
  constexpr int kT1Slots = 8;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  FakeBankStore store;
  store.banks[3] = BuildLutBank(layout, /*seed=*/5432);
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  cfg.host_staging_bytes = kT1Slots * layout.record_stride;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));
  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{3, store.banks[3].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  spec.inline_fill_max = 2;
  spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View view = handle.view();
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kE4m3);
  const std::vector<float> x(64, 0.25f);
  const std::vector<float> weights(kTopK, 0.25f);
  const auto ref =
      MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                    handle.device_tensor_scales(0) + kExperts);
  std::vector<float> out(64);
  const auto run_ids = [&](const int32_t ids[kTopK], bool inline_fills) {
    const auto status = moe_cache_test::RunLayer(
        view, 0, ref, tables, x.data(), ids, weights.data(), out.data(),
        /*two_pass=*/true, /*stale_limit_override=*/0, inline_fills);
    if (status == moe_cache::kOk) {
      ExpectBitIdentical(out, RunResident(layout, store.banks[3], /*rows=*/1,
                                          kTopK, x.data(), ids,
                                          weights.data()));
    }
    return status;
  };

  // Warm 0..71: 0..7 land in write-once T1 and are then evicted from T0 by
  // 8..71; 72..75 remain unmapped and absent from T0.
  for (int first = 0; first < 72; first += kTopK) {
    const int32_t ids[kTopK] = {first, first + 1, first + 2, first + 3};
    ASSERT_EQ(run_ids(ids, /*inline_fills=*/false), moe_cache::kOk);
  }
  for (int e : {0, 1, 2}) {
    ASSERT_NE(MoeStreamReadyLoad(view.t1_dir + e), 0u) << e;
    ASSERT_LT(view.slot_of[e], 0) << e;
  }
  ASSERT_EQ(MoeStreamReadyLoad(view.t1_dir + 72), 0u);
  ASSERT_LT(view.slot_of[72], 0);

  // Wait for the server to finish accounting all 72 warm-up copies.
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 72; }));

  // 4 misses > inline_fill_max (2): 0 and 1 fill inline, 2 (mapped, past cap)
  // and 72 (unmapped) go to the host in one doorbell.
  const MoeStreamMetricsSnapshot before = session->SnapshotMetrics();
  const int32_t mixed[kTopK] = {72, 2, 0, 1};
  ASSERT_EQ(run_ids(mixed, /*inline_fills=*/true), moe_cache::kOk);
  ASSERT_TRUE(
      WaitUntil([&] { return session->SnapshotMetrics().h2d_copies == 74; }));
  const MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
  EXPECT_EQ(after.inline_fills - before.inline_fills, 2);
  EXPECT_EQ(view.control->inline_count, 2);
  EXPECT_EQ(after.doorbells - before.doorbells, 1);
  EXPECT_EQ(after.h2d_copies - before.h2d_copies, 2);
  EXPECT_EQ(after.reads - before.reads, 1);
  // victim_host_hits includes both the 2 inline fills and the 1 host-pushed T1
  // hit (expert 2); only unmapped expert 72 required a storage read.
  EXPECT_EQ(after.victim_host_hits - before.victim_host_hits, 3);
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
}

// A prefill batch asks the host only for the experts that the pool does not
// hold. What the decode steps loaded stays where it is, READY and with its
// history, and a second batch over the same experts asks for nothing.
TEST(MoeStreamCacheTest, PrefillBatchRequestsOnlyItsMisses) {
  constexpr uint32_t kExperts = 40;
  constexpr int kTopK = 4;
  constexpr int kN0 = 96;  // 32 slots beyond the minimum: the bank.
  constexpr int kRows = 12;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  FakeBankStore store;
  store.banks[7] = BuildLutBank(layout, /*seed=*/1212);
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));
  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{7, store.banks[7].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  spec.inline_fill_max = 0;
  spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View view = handle.view();
  ASSERT_EQ(handle.bank_width(), 32);
  ASSERT_EQ(moe_cache::Waves(kExperts, 32), 3);
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kE4m3);
  const float* scales = handle.device_tensor_scales(0);
  const auto run = [&](int rows, const std::vector<int32_t>& ids) {
    std::vector<float> x(static_cast<size_t>(rows) * 64);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.01f * (i % 37) - 0.2f;
    const std::vector<float> weights(ids.size(), 0.25f);
    std::vector<float> out(x.size());
    const auto ref = MakeReference(layout, rows, kTopK, scales,
                                   scales + kExperts);
    const auto status = moe_cache_test::RunLayer(
        view, 0, ref, tables, x.data(), ids.data(), weights.data(), out.data(),
        /*two_pass=*/true, /*stale_limit_override=*/0, /*inline_fills=*/false);
    if (status == moe_cache::kOk) {
      ExpectBitIdentical(out, RunResident(layout, store.banks[7], rows, kTopK,
                                          x.data(), ids.data(),
                                          weights.data()));
    }
    return status;
  };

  // Three decode steps load experts 0..11.
  for (int first : {0, 4, 8}) {
    ASSERT_EQ(run(1, {first, first + 1, first + 2, first + 3}),
              moe_cache::kOk);
  }
  const std::vector<int32_t> slots(view.slot_of, view.slot_of + kExperts);
  const std::vector<float> crf(view.crf, view.crf + kExperts);
  const std::vector<int64_t> last_use(view.last_use, view.last_use + kExperts);
  const int64_t clock = view.clock[0];
  const uint64_t decode_hits = view.control->cache_hits;
  const uint64_t decode_misses = view.control->cache_misses;

  // A batch over experts 4..23: eight of them are held, twelve are not.
  std::vector<int32_t> batch(kRows * kTopK);
  for (size_t i = 0; i < batch.size(); ++i) {
    batch[i] = static_cast<int32_t>(4 + i % 20);
  }
  MoeStreamMetricsSnapshot before = session->SnapshotMetrics();
  ASSERT_EQ(run(kRows, batch), moe_cache::kOk);
  MoeStreamMetricsSnapshot after = session->SnapshotMetrics();
  EXPECT_EQ(after.bank_hits - before.bank_hits, 8);
  EXPECT_EQ(after.bank_fills - before.bank_fills, 12);
  EXPECT_EQ(after.doorbells - before.doorbells, 1);
  EXPECT_EQ(after.reads - before.reads, 12);
  EXPECT_EQ(after.evictions, before.evictions);
  // The batch is no decode step: no hit, miss, frequency or clock of one.
  EXPECT_EQ(view.control->cache_hits, decode_hits);
  EXPECT_EQ(view.control->cache_misses, decode_misses);
  EXPECT_EQ(view.clock[0], clock);
  for (int e = 0; e < static_cast<int>(kExperts); ++e) {
    SCOPED_TRACE(e);
    EXPECT_EQ(view.crf[e], crf[e]);
    EXPECT_EQ(view.last_use[e], last_use[e]);
    // The decode steps' records are where they were, and READY.
    if (e < 12) {
      EXPECT_EQ(view.slot_of[e], slots[e]);
      EXPECT_EQ(moe_cache::GetState(MoeStreamReadyLoad(view.ready + slots[e])),
                moe_cache::kReady);
    }
    EXPECT_EQ(view.slot_of[e] >= 0, e < 24);
  }
  EXPECT_EQ(view.control->n_filled, 24);

  // The same batch again: twenty hits, and nothing for the host to do.
  before = after;
  ASSERT_EQ(run(kRows, batch), moe_cache::kOk);
  after = session->SnapshotMetrics();
  EXPECT_EQ(after.bank_hits - before.bank_hits, 20);
  EXPECT_EQ(after.bank_fills, before.bank_fills);
  EXPECT_EQ(after.doorbells, before.doorbells);
  EXPECT_EQ(after.reads, before.reads);

  // Decode goes on as if no batch had run: its first records are hits.
  before = after;
  ASSERT_EQ(run(1, {0, 1, 2, 3}), moe_cache::kOk);
  after = session->SnapshotMetrics();
  EXPECT_EQ(after.cache_hits - before.cache_hits, 4);
  EXPECT_EQ(after.cache_misses, before.cache_misses);
  EXPECT_EQ(after.doorbells, before.doorbells);

  // A batch over every expert of the layer: the 24 that the pool holds are
  // hits, and the other 16 fit the bank and arrive in one wave.
  std::vector<int32_t> wide(kRows * kTopK);
  for (size_t i = 0; i < wide.size(); ++i) {
    wide[i] = static_cast<int32_t>((i * 7) % kExperts);
  }
  before = after;
  ASSERT_EQ(run(kRows, wide), moe_cache::kOk);
  after = session->SnapshotMetrics();
  EXPECT_EQ(after.bank_hits - before.bank_hits, 24);
  EXPECT_EQ(after.bank_fills - before.bank_fills, 16);
  EXPECT_EQ(after.doorbells - before.doorbells, 1);
  EXPECT_EQ(view.control->n_filled, 40);
  EXPECT_TRUE(session->CheckStatus().HasValue());
  EXPECT_NE(session->DebugMetricsLine().find(" bank_hits=52 bank_fills=28 "),
            std::string::npos)
      << session->DebugMetricsLine();
  session->Stop();
}

// The fixture of the tests of the server's I/O policy: one bank of 72 experts
// behind a backend whose copies and pinned allocations the test controls.
struct IoPolicyFixture {
  static constexpr uint32_t kExperts = 72;
  static constexpr int kTopK = 4;
  static constexpr int kN0 = 64;

  IoPolicyFixture()
      : layout(LutMoeRecordLayout::Canonical(
            kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
            streaming::kLutMoeCodeFormatE2m1,
            streaming::kLutMoeScaleFormatE4m3, 16)),
        stride(layout.record_stride),
        shared(std::make_shared<GatedHostBackend::Shared>()),
        tables(lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                  lut::LutScaleFormat::kE4m3)) {
    store.banks[9] = BuildLutBank(layout, /*seed=*/777);
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.prefetch_initial_window = false;
  }

  Expected<MoeStreamSession::CacheGroupHandle> Attach() {
    auto created = MoeStreamSession::Create(
        cfg, {}, std::make_unique<GatedHostBackend>(shared),
        store.MakeFactory());
    if (!created) return created.Error();
    session = *created;
    MoeStreamSession::CacheGroupSpec spec;
    spec.banks = {{9, store.banks[9].size()}};
    spec.top_k = kTopK;
    spec.n0 = kN0;
    spec.inline_fill_max = 0;
    spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
    auto attached = session->AttachCacheGroup(spec);
    if (attached) {
      handle = *attached;
      view = handle.view();
    }
    return attached;
  }

  // Plans one decode step for the four experts from `first` on and returns
  // without waiting: every miss rings the host.
  void Plan(int first) {
    const int32_t ids[kTopK] = {first, first + 1, first + 2, first + 3};
    Plan(ids);
  }
  void Plan(const int32_t* ids) {
    plan.assign(2 * kExperts, -1);
    moe_cache_test::Plan(view, 0, ids, /*rows=*/1, kTopK, plan.data(),
                         /*inline_fills=*/false);
  }
  moe_cache::Error Wait() {
    return moe_cache_test::Wait(view, 0, plan.data() + kExperts);
  }
  moe_cache::State StateOf(int expert) const {
    const int slot = view.slot_of[expert];
    if (slot < 0) return moe_cache::kEmpty;
    return moe_cache::GetState(MoeStreamReadyLoad(view.ready + slot));
  }
  // A whole decode step, checked against the resident computation.
  moe_cache::Error Run(int first) {
    const int32_t ids[kTopK] = {first, first + 1, first + 2, first + 3};
    const std::vector<float> x(64, 0.25f);
    const std::vector<float> weights(kTopK, 0.25f);
    std::vector<float> out(64);
    const float* scales = handle.device_tensor_scales(0);
    const auto ref = MakeReference(layout, /*rows=*/1, kTopK, scales,
                                   scales + kExperts);
    const auto status = moe_cache_test::RunLayer(
        view, 0, ref, tables, x.data(), ids, weights.data(), out.data(),
        /*two_pass=*/true, /*stale_limit_override=*/0, /*inline_fills=*/false);
    if (status == moe_cache::kOk) {
      ExpectBitIdentical(out, RunResident(layout, store.banks[9], /*rows=*/1,
                                          kTopK, x.data(), ids,
                                          weights.data()));
    }
    return status;
  }
  MoeStreamSession::CacheRingStats ring() const {
    return session->cache_ring_stats_for_test();
  }

  const LutMoeRecordLayout layout;
  const size_t stride;
  std::shared_ptr<GatedHostBackend::Shared> shared;
  const LiteRtNvidiaLutTables tables;
  FakeBankStore store;
  MoeStreamSessionConfig cfg;
  std::shared_ptr<MoeStreamSession> session;
  MoeStreamSession::CacheGroupHandle handle;
  moe_cache::View view{};
  std::vector<int32_t> plan;
};

// A ring without room is asked again only after a span was released: once
// per release, however long the server spins on the fills that wait for it.
// A request tells the host whether its fills are a wave of a prefill batch,
// and the server tells the backend with each record it pushes: the backend
// chooses the mover by it. A decode step after a batch is a decode step.
TEST(MoeStreamCacheTest, PushesTellTheBackendWhetherTheyAreOfABatch) {
  constexpr uint32_t kExperts = 40;
  constexpr int kTopK = 4;
  constexpr int kRows = 12;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  FakeBankStore store;
  store.banks[7] = BuildLutBank(layout, /*seed=*/1313);
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto backend = std::make_unique<PushKindBackend>();
  PushKindBackend* pushes = backend.get();
  auto session = Must(MoeStreamSession::Create(cfg, {}, std::move(backend),
                                               store.MakeFactory()));
  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{7, store.banks[7].size()}};
  spec.top_k = kTopK;
  spec.n0 = 96;
  spec.inline_fill_max = 0;
  spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View view = handle.view();
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kE4m3);
  const float* scales = handle.device_tensor_scales(0);
  const auto run = [&](int rows, const std::vector<int32_t>& ids) {
    std::vector<float> x(static_cast<size_t>(rows) * 64);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.01f * (i % 37) - 0.2f;
    const std::vector<float> weights(ids.size(), 0.25f);
    std::vector<float> out(x.size());
    const auto ref =
        MakeReference(layout, rows, kTopK, scales, scales + kExperts);
    return moe_cache_test::RunLayer(
        view, 0, ref, tables, x.data(), ids.data(), weights.data(), out.data(),
        /*two_pass=*/true, /*stale_limit_override=*/0, /*inline_fills=*/false);
  };
  const auto range = [](int first, int limit) {
    std::vector<int32_t> keys;
    for (int k = first; k < limit; ++k) keys.push_back(k);
    return keys;
  };

  // Three decode steps load experts 0..11.
  for (int first : {0, 4, 8}) {
    ASSERT_EQ(run(1, {first, first + 1, first + 2, first + 3}),
              moe_cache::kOk);
  }
  EXPECT_EQ(view.mailbox->flags, 0u);
  EXPECT_EQ(pushes->Keys(/*bank=*/false), range(0, 12));
  EXPECT_TRUE(pushes->Keys(/*bank=*/true).empty());

  // A batch over experts 4..23 misses 12..23: one wave.
  std::vector<int32_t> batch(kRows * kTopK);
  for (size_t i = 0; i < batch.size(); ++i) {
    batch[i] = static_cast<int32_t>(4 + i % 20);
  }
  ASSERT_EQ(run(kRows, batch), moe_cache::kOk);
  EXPECT_EQ(view.mailbox->flags, moe_cache::kRequestBank);
  EXPECT_EQ(pushes->Keys(/*bank=*/true), range(12, 24));
  EXPECT_EQ(pushes->Keys(/*bank=*/false), range(0, 12));

  // A decode step after the batch: its request is not a batch's.
  ASSERT_EQ(run(1, {30, 31, 32, 33}), moe_cache::kOk);
  EXPECT_EQ(view.mailbox->flags, 0u);
  EXPECT_EQ(pushes->Keys(/*bank=*/true), range(12, 24));
  std::vector<int32_t> decode = range(0, 12);
  for (int k = 30; k < 34; ++k) decode.push_back(k);
  EXPECT_EQ(pushes->Keys(/*bank=*/false), decode);

  // The host backend has one mover, and counts what it moved.
  const std::string line = session->DebugMetricsLine();
  EXPECT_NE(line.find(" push_kernel=0 push_copy=28 | ring: "),
            std::string::npos)
      << line;
  EXPECT_NE(line.find(" | cfg: push=copy "), std::string::npos) << line;
  session->Stop();
}

TEST(MoeStreamCacheTest, FullRingIsAskedAgainOnlyAfterARelease) {
  IoPolicyFixture f;
  f.cfg.host_staging_bytes = 0;  // No host tier: every record takes the ring.
  f.cfg.cache_ring_granule_bytes = 4096;
  f.cfg.cache_ring_bytes = 4 * f.stride;  // Four records in flight.
  f.cfg.debug.server_spin_us = 1000000;
  ASSERT_TRUE(f.Attach().HasValue());
  ASSERT_EQ(f.ring().capacity_bytes, 4 * f.stride);
  ASSERT_EQ(f.ring().granule_bytes, 4096u);

  // Two plans of four misses, the first of which keeps the ring: its copies
  // do not complete.
  f.shared->hold_copies = true;
  f.Plan(0);
  ASSERT_TRUE(WaitUntil([&] { return f.shared->copies_started == 4; }));
  ASSERT_EQ(f.Wait(), moe_cache::kOk);
  f.Plan(4);
  std::this_thread::sleep_for(milliseconds(100));
  auto ring = f.ring();
  EXPECT_EQ(ring.acquisitions, 4u);
  EXPECT_EQ(ring.releases, 0u);
  EXPECT_EQ(ring.bytes_in_flight, ring.capacity_bytes);
  // Four fills wait, and the server has spun for 100 ms: one failure.
  EXPECT_EQ(ring.failed_acquisitions, 1u);
  EXPECT_EQ(f.shared->copies_started.load(), 4);
  for (int e = 4; e < 8; ++e) EXPECT_EQ(f.StateOf(e), moe_cache::kPending) << e;

  // The copies complete, the spans are released, and the others go through.
  f.shared->hold_copies = false;
  ASSERT_EQ(f.Wait(), moe_cache::kOk);
  ASSERT_TRUE(WaitUntil([&] { return f.ring().releases == 8u; }));
  ring = f.ring();
  EXPECT_EQ(ring.acquisitions, 8u);
  EXPECT_EQ(ring.bytes_in_flight, 0u);
  // At most one failure for the first wait and one after each release.
  EXPECT_LE(ring.failed_acquisitions, 1u + 4u);
  EXPECT_EQ(f.Run(0), moe_cache::kOk);
  EXPECT_EQ(f.Run(4), moe_cache::kOk);
  EXPECT_TRUE(f.session->CheckStatus().HasValue());
  f.session->Stop();
}

// A fill whose record a host slot holds is a copy without a read. It starts
// although a fill before it waits for the ring.
TEST(MoeStreamCacheTest, HostTierCopiesOvertakeAFillThatWaitsForTheRing) {
  IoPolicyFixture f;
  f.cfg.host_staging_bytes = 2 * f.stride;  // Two pinned host slots.
  f.cfg.cache_ring_granule_bytes = 4096;
  f.cfg.cache_ring_bytes = f.stride;  // One record in flight.
  ASSERT_TRUE(f.Attach().HasValue());
  ASSERT_EQ(f.ring().capacity_bytes, f.stride);

  // Experts 5 and 6 take the host slots; 7 and 8 share the ring, one after
  // the other. Wait until the server has released the ring again: it does
  // so a moment after a copy completes.
  ASSERT_EQ(f.Run(5), moe_cache::kOk);
  ASSERT_TRUE(WaitUntil([&] {
    return f.shared->copies_completed == 4 && f.ring().releases == 2u;
  }));
  EXPECT_EQ(f.ring().acquisitions, 2u);
  EXPECT_EQ(f.ring().failed_acquisitions, 1u);
  EXPECT_EQ(f.session->SnapshotMetrics().reads, 4);

  // The device forgets every record. The host tier keeps its two.
  moe_cache::DetachRange(f.view, 0, IoPolicyFixture::kN0);
  moe_cache::AttachRange(f.view, 0, IoPolicyFixture::kN0);
  ASSERT_EQ(f.view.control->n_filled, 0);

  // Fills for 0, 1, 5 and 6, in this order, with copies that do not
  // complete: 0 takes the ring, 1 waits for it, and 5 and 6 are copied from
  // their host slots meanwhile.
  f.shared->hold_copies = true;
  const int32_t ids[] = {5, 0, 6, 1};
  f.Plan(ids);
  ASSERT_TRUE(WaitUntil([&] { return f.shared->copies_started == 7; }));
  std::this_thread::sleep_for(milliseconds(50));
  EXPECT_EQ(f.shared->copies_started.load(), 7);
  EXPECT_EQ(f.StateOf(0), moe_cache::kReady);
  EXPECT_EQ(f.StateOf(1), moe_cache::kPending);
  EXPECT_EQ(f.StateOf(5), moe_cache::kReady);
  EXPECT_EQ(f.StateOf(6), moe_cache::kReady);
  EXPECT_EQ(f.ring().acquisitions, 3u);
  EXPECT_EQ(f.ring().failed_acquisitions, 2u);
  // Two copies from host slots, and one read: of expert 0.
  MoeStreamMetricsSnapshot metrics = f.session->SnapshotMetrics();
  EXPECT_EQ(metrics.victim_host_hits, 2);
  EXPECT_EQ(metrics.reads, 5);

  f.shared->hold_copies = false;
  ASSERT_EQ(f.Wait(), moe_cache::kOk);
  ASSERT_TRUE(WaitUntil([&] { return f.shared->copies_completed == 8; }));
  EXPECT_EQ(f.session->SnapshotMetrics().reads, 6);
  EXPECT_EQ(f.Run(0), moe_cache::kOk);
  EXPECT_TRUE(f.session->CheckStatus().HasValue());
  f.session->Stop();
}

// The host tier is pinned a small chunk at a time: ahead of need, when less
// than a chunk of it is free, and never starting while a fill is under way.
TEST(MoeStreamCacheTest, HostTierGrowsAheadOfNeedButNotDuringFills) {
  IoPolicyFixture f;
  const size_t chunk = 2 * f.stride;
  ASSERT_NE(chunk, sizeof(moe_cache::Mailbox));
  f.cfg.host_staging_bytes = 8 * f.stride;  // Eight host slots: four chunks.
  f.cfg.cache_host_chunk_bytes = chunk;
  ASSERT_TRUE(f.Attach().HasValue());
  // The first chunk is pinned with the group. A whole chunk is free: enough.
  EXPECT_EQ(f.shared->CountAllocations(chunk), 1);
  std::this_thread::sleep_for(milliseconds(30));
  EXPECT_EQ(f.shared->CountAllocations(chunk), 1);

  // Four misses use up the chunk (two host slots, two through the ring).
  // While their copies are under way, no chunk is pinned.
  f.shared->hold_copies = true;
  f.Plan(0);
  ASSERT_TRUE(WaitUntil([&] { return f.shared->copies_started == 4; }));
  std::this_thread::sleep_for(milliseconds(100));
  EXPECT_EQ(f.shared->CountAllocations(chunk), 1);
  // Once they are done, the next chunk is: one, since it is free.
  f.shared->hold_copies = false;
  ASSERT_EQ(f.Wait(), moe_cache::kOk);
  ASSERT_TRUE(
      WaitUntil([&] { return f.shared->CountAllocations(chunk) == 2; }));
  std::this_thread::sleep_for(milliseconds(30));
  EXPECT_EQ(f.shared->CountAllocations(chunk), 2);

  // Each further step takes two host slots, and the tier grows by a chunk
  // after it, up to its eight slots.
  ASSERT_EQ(f.Run(4), moe_cache::kOk);
  ASSERT_TRUE(
      WaitUntil([&] { return f.shared->CountAllocations(chunk) == 3; }));
  ASSERT_EQ(f.Run(8), moe_cache::kOk);
  ASSERT_TRUE(
      WaitUntil([&] { return f.shared->CountAllocations(chunk) == 4; }));
  ASSERT_EQ(f.Run(12), moe_cache::kOk);
  ASSERT_EQ(f.Run(16), moe_cache::kOk);
  ASSERT_TRUE(WaitUntil([&] { return f.shared->copies_completed == 20; }));
  std::this_thread::sleep_for(milliseconds(30));
  EXPECT_EQ(f.shared->CountAllocations(chunk), 4);
  // No chunk was pinned with a copy under way.
  EXPECT_EQ(f.shared->MostCopiesDuringAllocation(chunk), 0);
  // Eight experts are in host slots: asked for again, they need no read.
  moe_cache::DetachRange(f.view, 0, IoPolicyFixture::kN0);
  moe_cache::AttachRange(f.view, 0, IoPolicyFixture::kN0);
  const int64_t reads = f.session->SnapshotMetrics().reads;
  EXPECT_EQ(reads, 20);
  ASSERT_EQ(f.Run(0), moe_cache::kOk);
  ASSERT_EQ(f.Run(12), moe_cache::kOk);
  // 0, 1, 4, 5, 8, 9, 12 and 13 took the slots: 2, 3, 14 and 15 are read.
  EXPECT_EQ(f.session->SnapshotMetrics().reads, reads + 4);
  EXPECT_TRUE(f.session->CheckStatus().HasValue());
  f.session->Stop();
}

// A session that stops while a chunk is being pinned waits for it and frees
// it with everything else.
TEST(MoeStreamCacheTest, StopWhileAChunkIsBeingPinnedFreesIt) {
  IoPolicyFixture f;
  const size_t chunk = 2 * f.stride;
  f.cfg.host_staging_bytes = 8 * f.stride;
  f.cfg.cache_host_chunk_bytes = chunk;
  f.shared->gated_bytes = chunk;
  ASSERT_TRUE(f.Attach().HasValue());
  ASSERT_EQ(f.shared->gated_waiting.load(), 1);  // The group's first chunk.
  f.shared->gate_open = false;
  ASSERT_EQ(f.Run(0), moe_cache::kOk);
  // The second chunk is being pinned, and stays so.
  ASSERT_TRUE(WaitUntil([&] { return f.shared->gated_waiting == 2; }));
  std::thread stopper([&] { f.session->Stop(); });
  std::this_thread::sleep_for(milliseconds(50));
  EXPECT_EQ(f.shared->CountAllocations(chunk), 1);
  f.shared->gate_open = true;
  stopper.join();
  EXPECT_EQ(f.shared->CountAllocations(chunk), 2);
  // Nothing pinned outlives the session and its group.
  f.handle = {};
  f.view = {};
  f.session.reset();
  EXPECT_EQ(f.shared->frees.load(), f.shared->successful_allocations());
}

// A group in use spends no more than its share of the time pinning: after a
// chunk, the next one starts no sooner than three times as long later, at
// the default of a quarter.
TEST(MoeStreamCacheTest, HostTierPinsForNoMoreThanItsShareOfTheTime) {
  IoPolicyFixture f;
  const size_t chunk = 2 * f.stride;
  f.cfg.host_staging_bytes = 8 * f.stride;  // Eight host slots: four chunks.
  f.cfg.cache_host_chunk_bytes = chunk;
  // The group counts as in use for the whole test, however slow the test.
  f.cfg.cache_host_grow_idle_us = int64_t{3600} * 1000 * 1000;
  f.cfg.cache_host_grow_duty_pct = 25;
  ASSERT_TRUE(f.Attach().HasValue());
  f.shared->slow_bytes = chunk;
  f.shared->slow_ms = 20;
  // Every step misses (72 experts in turn, 64 device slots) and takes two
  // host slots while there are any.
  for (int step = 0; f.shared->CountAllocations(chunk) < 4; ++step) {
    ASSERT_LT(step, 20000);
    ASSERT_EQ(f.Run(4 * (step % 18)), moe_cache::kOk);
  }
  const auto chunks = f.shared->AllocationsOf(chunk);
  ASSERT_EQ(chunks.size(), 4u);
  // The first chunk came with the group. From the second on, each waited
  // for three times as long as the one before it took.
  for (size_t i = 1; i + 1 < chunks.size(); ++i) {
    SCOPED_TRACE(i);
    const auto took = chunks[i].end - chunks[i].begin;
    EXPECT_GE(took, milliseconds(20));
    EXPECT_GE(chunks[i + 1].begin - chunks[i].end, 3 * took);
  }
  EXPECT_TRUE(f.session->CheckStatus().HasValue());
  f.session->Stop();
}

// A share of 100 percent pins the chunks one after the other, and a group
// that has had no request for a while does not wait for its share either.
TEST(MoeStreamCacheTest, HostTierDoesNotWaitAtFullShareOrWhenIdle) {
  for (const bool idle : {false, true}) {
    SCOPED_TRACE(idle);
    IoPolicyFixture f;
    const size_t chunk = 2 * f.stride;
    f.cfg.host_staging_bytes = 6 * f.stride;  // Three chunks.
    f.cfg.cache_host_chunk_bytes = chunk;
    // At one percent the third chunk would wait 99 times the second's 50 ms.
    f.cfg.cache_host_grow_duty_pct = idle ? 1 : 100;
    f.cfg.cache_host_grow_idle_us = idle ? 20 * 1000 : int64_t{1} << 40;
    ASSERT_TRUE(f.Attach().HasValue());
    f.shared->slow_bytes = chunk;
    f.shared->slow_ms = 50;
    // Two steps use up the first chunk and then the second: each asks for
    // the next one. Then no request comes.
    ASSERT_EQ(f.Run(0), moe_cache::kOk);
    ASSERT_TRUE(
        WaitUntil([&] { return f.shared->CountAllocations(chunk) == 2; }));
    ASSERT_EQ(f.Run(4), moe_cache::kOk);
    ASSERT_TRUE(
        WaitUntil([&] { return f.shared->CountAllocations(chunk) == 3; },
                  milliseconds(20000)));
    const auto chunks = f.shared->AllocationsOf(chunk);
    ASSERT_EQ(chunks.size(), 3u);
    const auto took = chunks[1].end - chunks[1].begin;
    EXPECT_GE(took, milliseconds(50));
    EXPECT_LT(chunks[2].begin - chunks[1].end, 99 * took);
    f.session->Stop();
  }
}

// A chunk that cannot be pinned is not the end of the tier: it is tried
// again, after waits that double, and the tier reaches its capacity once the
// host can pin again. The same holds for the group's first chunk.
TEST(MoeStreamCacheTest, HostTierTriesAgainAfterAChunkThatCouldNotBePinned) {
  for (const bool first_chunk_fails : {false, true}) {
    SCOPED_TRACE(first_chunk_fails);
    IoPolicyFixture f;
    const size_t chunk = 2 * f.stride;
    f.cfg.host_staging_bytes = 8 * f.stride;  // Four chunks.
    f.cfg.cache_host_chunk_bytes = chunk;
    f.cfg.cache_host_grow_duty_pct = 100;
    f.cfg.cache_host_grow_retry_ms = 20;
    if (first_chunk_fails) f.shared->fail_bytes = chunk;
    ASSERT_TRUE(f.Attach().HasValue());
    EXPECT_EQ(f.shared->CountAllocations(chunk), first_chunk_fails ? 0 : 1);
    f.shared->fail_bytes = chunk;
    // The steps are served, through the ring where the tier has no slot,
    // while the chunk fails again and again.
    for (int step = 0; f.shared->Failures().size() < 5; ++step) {
      ASSERT_LT(step, 20000);
      ASSERT_EQ(f.Run(4 * (step % 18)), moe_cache::kOk);
    }
    EXPECT_EQ(f.shared->CountAllocations(chunk), first_chunk_fails ? 0 : 1);
    // 20 ms after the first failure, then 40, 80 and 160.
    const auto failures = f.shared->Failures();
    for (size_t i = 0; i + 1 < 5; ++i) {
      SCOPED_TRACE(i);
      EXPECT_GE(failures[i + 1] - failures[i], milliseconds(20 << i));
    }
    // The host can pin again: the tier grows to all of its four chunks.
    f.shared->fail_bytes = 0;
    for (int step = 0; f.shared->CountAllocations(chunk) < 4; ++step) {
      ASSERT_LT(step, 20000);
      ASSERT_EQ(f.Run(4 * (step % 18)), moe_cache::kOk);
    }
    EXPECT_EQ(f.shared->Failures().size(), failures.size());
    EXPECT_TRUE(f.session->CheckStatus().HasValue());
    f.session->Stop();
  }
}

// The wait after a failed chunk doubles up to thirty times the first one,
// and a session that stops during it does not wait for it.
TEST(MoeStreamCacheTest, StopDuringTheWaitForAChunkDoesNotWait) {
  IoPolicyFixture f;
  const size_t chunk = 2 * f.stride;
  f.cfg.host_staging_bytes = 8 * f.stride;
  f.cfg.cache_host_chunk_bytes = chunk;
  f.cfg.cache_host_grow_retry_ms = 60 * 1000;  // A minute.
  ASSERT_TRUE(f.Attach().HasValue());
  f.shared->fail_bytes = chunk;
  ASSERT_EQ(f.Run(0), moe_cache::kOk);
  ASSERT_TRUE(WaitUntil([&] { return f.shared->Failures().size() == 1; }));
  ASSERT_EQ(f.Run(4), moe_cache::kOk);
  const auto begin = steady_clock::now();
  f.session->Stop();
  EXPECT_LT(steady_clock::now() - begin, milliseconds(30000));
  EXPECT_EQ(f.shared->Failures().size(), 1u);
  f.handle = {};
  f.view = {};
  f.session.reset();
  EXPECT_EQ(f.shared->frees.load(), f.shared->successful_allocations());
}

// The ring is what the configuration says, 128 MiB in granules of 256 KiB by
// default, and the 64 MiB of before where the host budget, or the host,
// does not hold the default. A record that does not fit the ring fails the
// attachment.
TEST(MoeStreamCacheTest, RingSizeFollowsTheConfigurationAndFallsBack) {
  constexpr uint64_t kMiB = uint64_t{1} << 20;
  struct Case {
    const char* name;
    int64_t ring_bytes;
    int32_t granule_bytes;
    int64_t host_staging_bytes;
    size_t fail_allocations_from;
    uint64_t capacity;  // Zero: the attachment fails.
  };
  const Case cases[] = {
      {"default", 0, 256 << 10, -1, 0, 128 * kMiB},
      {"budget of no host tier", 0, 256 << 10, 0, 0, 64 * kMiB},
      {"budget below the ring", 0, 256 << 10, 100 << 20, 0, 64 * kMiB},
      {"budget above the ring", 0, 256 << 10, 512 << 20, 0, 128 * kMiB},
      {"explicit ring in a small budget", 8 << 20, 4096, 0, 0, 8 * kMiB},
      {"explicit ring of 1 MiB granules", 96 << 20, 1 << 20, -1, 0, 96 * kMiB},
      {"host cannot pin the default", 0, 256 << 10, -1, 100 << 20, 64 * kMiB},
      {"host cannot pin the explicit ring", 128 << 20, 256 << 10, -1,
       100 << 20, 0},
      {"ring smaller than a record", 4096, 4096, -1, 0, 0},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    IoPolicyFixture f;
    ASSERT_GT(f.stride, 4096u);
    f.cfg.cache_ring_bytes = c.ring_bytes;
    f.cfg.cache_ring_granule_bytes = c.granule_bytes;
    f.cfg.host_staging_bytes = c.host_staging_bytes;
    f.shared->fail_allocations_from = c.fail_allocations_from;
    // The result holds the group: keep only what the checks need of it.
    bool attached = false;
    std::string error;
    {
      auto result = f.Attach();
      attached = result.HasValue();
      if (!attached) error = result.Error().Message();
    }
    if (c.capacity == 0) {
      ASSERT_FALSE(attached);
      if (c.fail_allocations_from == 0) {
        EXPECT_NE(error.find("does not fit the cache I/O ring of 4096 bytes"),
                  std::string::npos)
            << error;
      }
      // The failed attachment kept nothing pinned, and the session goes on.
      EXPECT_EQ(f.ring().capacity_bytes, 0u);
      EXPECT_TRUE(f.session->CheckStatus().HasValue());
    } else {
      ASSERT_TRUE(attached) << error;
      EXPECT_EQ(f.ring().capacity_bytes, c.capacity);
      EXPECT_EQ(f.ring().granule_bytes,
                static_cast<uint64_t>(c.granule_bytes));
      EXPECT_EQ(f.Run(0), moe_cache::kOk);
      EXPECT_NE(f.session->DebugMetricsLine().find(
                    " | ring: cap=" + std::to_string(c.capacity) +
                    " granule=" + std::to_string(c.granule_bytes) + " "),
                std::string::npos)
          << f.session->DebugMetricsLine();
    }
    f.session->Stop();
    f.handle = {};
    f.session.reset();
    EXPECT_EQ(f.shared->frees.load(), f.shared->successful_allocations());
  }
}

TEST(MoeStreamCacheTest, BadScaleCodeIsStickyBadRecord) {
  constexpr uint32_t kExperts = 16;
  constexpr int kTopK = 2;
  constexpr int kN0 = 64;
  // Test both scale pieces (up_scales with E4M3 NaN, down_scales with UE8M0
  // out-of-range code).
  for (int piece = 0; piece < 2; ++piece) {
    SCOPED_TRACE(testing::Message() << "piece=" << piece);
    const bool up_piece = piece == 0;
    const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
        kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
        streaming::kLutMoeCodeFormatE2m1,
        up_piece ? streaming::kLutMoeScaleFormatE4m3
                 : streaming::kLutMoeScaleFormatUe8m0,
        up_piece ? 16u : 32u);

    FakeBankStore store;
    store.banks[10] = BuildLutBank(layout, /*seed=*/707 + piece);
    // Corrupt one scale byte in expert 5.
    uint8_t* bad_rec = store.banks[10].data() + layout.record_offset(5);
    if (up_piece) {
      bad_rec[layout.up_scales_offset + 3] = 0x7fu;  // E4M3 NaN.
    } else {
      bad_rec[layout.down_scales_offset + 5] = 0x01u;  // UE8M0 < 2.
    }

    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.prefetch_initial_window = false;
    auto session = Must(MoeStreamSession::Create(
        cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));

    MoeStreamSession::CacheGroupSpec spec;
    spec.banks = {{10, store.banks[10].size()}};
    spec.top_k = kTopK;
    spec.n0 = kN0;
    auto handle = Must(session->AttachCacheGroup(spec));
    const moe_cache::View view = handle.view();
    const auto tables = lut::MakeLutTables(
        static_cast<lut::LutCodeFormat>(layout.code_format),
        static_cast<lut::LutScaleFormat>(layout.scale_format));

    // Warm good expert 0 in T0 first so launch 2 deterministically computes
    // expert 0 on the hit pass while failing on bad expert 5 in the miss pass.
    const std::vector<float> x(64, 0.5f);
    const int32_t warm_ids[kTopK] = {0, 1};
    const float weights[kTopK] = {0.5f, 0.5f};
    const auto ref =
        MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                      handle.device_tensor_scales(0) + kExperts);
    std::vector<float> warm_out(64, 0.0f);
    ASSERT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), warm_ids,
                                       weights, warm_out.data()),
              moe_cache::kOk);

    const int32_t ids[kTopK] = {0, 5};
    std::vector<float> actual(64, -1.0f);
    const moe_cache::Error wait_err = moe_cache_test::RunLayer(
        view, 0, ref, tables, x.data(), ids, weights, actual.data());
    EXPECT_EQ(wait_err, moe_cache::kHostFailed);

    // Bad expert slot must never be published as READY and contributes zeros
    // while good expert 0 retains its exact resident contribution.
    const int bad_slot = view.slot_of[5];
    ASSERT_GE(bad_slot, 0);
    EXPECT_EQ(moe_cache::GetState(MoeStreamReadyLoad(view.ready + bad_slot)),
              moe_cache::kPending);
    const int32_t good_only_ids[kTopK] = {0, -1};
    ExpectBitIdentical(
        actual, RunResident(layout, store.banks[10], /*rows=*/1, kTopK,
                            x.data(), good_only_ids, weights));

    // Host status is kBadRecord, CheckStatus fails with FileIO and is sticky.
    const uint32_t hstat =
        MoeStreamLoadAcquireU32(&handle.host_mailbox()->host_status);
    EXPECT_EQ(MoeStreamStatusError(hstat), moe_cache::kBadRecord);
    auto st1 = session->CheckStatus();
    ASSERT_FALSE(st1.HasValue());
    EXPECT_EQ(st1.Error().Status(), kLiteRtStatusErrorFileIO);
    EXPECT_NE(st1.Error().Message().find("bad_record"), std::string::npos);
    auto st2 = session->CheckStatus();
    ASSERT_FALSE(st2.HasValue());
    EXPECT_EQ(st2.Error().Status(), kLiteRtStatusErrorFileIO);
    EXPECT_GE(session->SnapshotMetrics().errors, 1);
    session->Stop();
  }
}

TEST(MoeStreamCacheTest, ShortReadIsStickyIoError) {
  constexpr uint32_t kExperts = 16;
  constexpr int kTopK = 2;
  constexpr int kN0 = 64;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);

  FakeBankStore store;
  store.banks[11] = BuildLutBank(layout, /*seed=*/808);
  store.on_open = [](uint32_t, FakeExpertRecordSource* src) {
    src->ShortReadExpert(7);
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{11, store.banks[11].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View view = handle.view();
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kUe8m0);

  const std::vector<float> x(64, 0.5f);
  const int32_t ids[kTopK] = {1, 7};
  const float weights[kTopK] = {0.5f, 0.5f};
  const auto ref =
      MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                    handle.device_tensor_scales(0) + kExperts);

  std::vector<float> actual(64, -1.0f);
  EXPECT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), ids,
                                     weights, actual.data()),
            moe_cache::kHostFailed);

  const int short_slot = view.slot_of[7];
  ASSERT_GE(short_slot, 0);
  EXPECT_EQ(moe_cache::GetState(MoeStreamReadyLoad(view.ready + short_slot)),
            moe_cache::kPending);
  EXPECT_EQ(MoeStreamStatusError(
                MoeStreamLoadAcquireU32(&handle.host_mailbox()->host_status)),
            moe_cache::kIoError);

  auto st1 = session->CheckStatus();
  ASSERT_FALSE(st1.HasValue());
  EXPECT_EQ(st1.Error().Status(), kLiteRtStatusErrorFileIO);
  EXPECT_NE(st1.Error().Message().find("io_error"), std::string::npos);
  auto st2 = session->CheckStatus();
  ASSERT_FALSE(st2.HasValue());
  EXPECT_EQ(st2.Error().Status(), kLiteRtStatusErrorFileIO);
  EXPECT_GE(session->SnapshotMetrics().errors, 1);
  session->Stop();
}

TEST(MoeStreamCacheTest, ServerPausedTripsTheWatchdog) {
  constexpr uint32_t kExperts = 16;
  constexpr int kTopK = 2;
  constexpr int kN0 = 64;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);

  FakeBankStore store;
  store.banks[12] = BuildLutBank(layout, /*seed=*/909);

  // Calibrate stale_poll_limit to kMinStalePollLimit (4096) via backend hook.
  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.heartbeat_period_us = 1000;
  cfg.watchdog_timeout_ms = 500;
  cfg.enable_calibration = true;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {},
      std::make_unique<CalibratingHostBackend>(/*polls=*/4, /*ticks=*/4),
      store.MakeFactory()));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{12, store.banks[12].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  auto handle = Must(session->AttachCacheGroup(spec));
  ASSERT_TRUE(session->WaitForCalibrationForTest());
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireU32(&handle.host_mailbox()->stale_poll_limit) ==
           session->calibrated_stale_poll_limit();
  }));
  EXPECT_EQ(session->calibrated_stale_poll_limit(), 4096u);

  // Pause the server thread so heartbeat stops advancing. The thread finishes
  // the pass it is in, which may tick once more.
  session->PauseServerForTest(true);
  std::this_thread::sleep_for(milliseconds(10));
  const uint32_t beat_at_pause =
      MoeStreamLoadAcquireU32(&handle.host_mailbox()->heartbeat);
  std::this_thread::sleep_for(milliseconds(5));
  ASSERT_EQ(MoeStreamLoadAcquireU32(&handle.host_mailbox()->heartbeat),
            beat_at_pause);

  const moe_cache::View view = handle.view();
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kUe8m0);
  const std::vector<float> x(64, 1.0f);
  const int32_t ids[kTopK] = {0, 1};
  const float weights[kTopK] = {1.0f, 1.0f};
  const auto ref =
      MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                    handle.device_tensor_scales(0) + kExperts);

  std::vector<float> actual(64, -1.0f);
  EXPECT_EQ(moe_cache_test::RunLayer(view, 0, ref, tables, x.data(), ids,
                                     weights, actual.data()),
            moe_cache::kHostDead);
  // Failed experts must contribute exact zeros.
  for (float v : actual) EXPECT_EQ(v, 0.0f);

  const uint32_t dstat =
      MoeStreamLoadAcquireU32(&handle.host_mailbox()->device_status);
  EXPECT_EQ(MoeStreamStatusError(dstat), moe_cache::kHostDead);

  session->PauseServerForTest(false);
  auto st1 = session->CheckStatus();
  ASSERT_FALSE(st1.HasValue());
  EXPECT_EQ(st1.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_NE(st1.Error().Message().find("host_heartbeat_stopped"),
            std::string::npos);
  EXPECT_FALSE(session->CheckStatus().HasValue());
  EXPECT_GE(session->SnapshotMetrics().errors, 1);
  session->Stop();

  // Also verify tick-based watchdog timeout when storage reads stall while
  // the server heartbeat stays alive.
  FakeBankStore slow_store;
  slow_store.banks[12] = store.banks[12];
  std::vector<FakeExpertRecordSource*> slow_sources;
  slow_store.on_open = [&](uint32_t, FakeExpertRecordSource* src) {
    slow_sources.push_back(src);
  };
  MoeStreamSessionConfig timeout_cfg;
  timeout_cfg.io_threads = 1;
  timeout_cfg.heartbeat_period_us = 1000;
  timeout_cfg.watchdog_timeout_ms = 20;
  timeout_cfg.enable_calibration = false;
  timeout_cfg.prefetch_initial_window = false;
  auto timeout_session = Must(MoeStreamSession::Create(
      timeout_cfg, {}, CreateHostMoeStreamDeviceBackend(),
      slow_store.MakeFactory()));
  auto timeout_handle = Must(timeout_session->AttachCacheGroup(spec));
  ASSERT_FALSE(slow_sources.empty());
  for (auto* src : slow_sources) src->BlockReads();

  const auto timeout_ref = MakeReference(
      layout, /*rows=*/1, kTopK, timeout_handle.device_tensor_scales(0),
      timeout_handle.device_tensor_scales(0) + kExperts);
  std::vector<float> timeout_out(64, -1.0f);
  EXPECT_EQ(moe_cache_test::RunLayer(timeout_handle.view(), 0, timeout_ref,
                                     tables, x.data(), ids, weights,
                                     timeout_out.data()),
            moe_cache::kTimeout);
  for (float v : timeout_out) EXPECT_EQ(v, 0.0f);
  auto timeout_st = timeout_session->CheckStatus();
  ASSERT_FALSE(timeout_st.HasValue());
  EXPECT_EQ(timeout_st.Error().Status(), kLiteRtStatusErrorTimeoutExpired);
  for (auto* src : slow_sources) src->ReleaseReads();
  timeout_session->Stop();
}

TEST(MoeStreamCacheTest, StopWhileWaitingReturnsHostStopped) {
  constexpr uint32_t kExperts = 16;
  constexpr int kTopK = 2;
  constexpr int kN0 = 64;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);

  FakeBankStore store;
  store.banks[13] = BuildLutBank(layout, /*seed=*/1010);
  FakeExpertRecordSource* raw_source = nullptr;
  store.on_open = [&](uint32_t, FakeExpertRecordSource* src) {
    raw_source = src;
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.heartbeat_period_us = 1000;
  cfg.watchdog_timeout_ms = 5000;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{13, store.banks[13].size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  spec.memory = MemoryAvailability{32 * kGiB, 10 * kGiB};
  spec.total_bank_bytes = 20 * kGiB;
  auto handle = Must(session->AttachCacheGroup(spec));
  ASSERT_NE(raw_source, nullptr);

  raw_source->BlockReads();
  const moe_cache::View view = handle.view();
  const int32_t ids[kTopK] = {2, 3};
  std::vector<int32_t> plan(2 * kExperts, -1);
  moe_cache_test::Plan(view, 0, ids, /*rows=*/1, kTopK, plan.data());
  ASSERT_TRUE(raw_source->WaitForBlockedReads(1));

  // Start Wait on a worker thread, then Stop() concurrently. Stop() sets
  // kHostStopped in step 1 before blocking on IoExecutor teardown, so Wait
  // returns immediately; releasing reads then lets Stop() complete cleanly.
  moe_cache::Error wait_err = moe_cache::kOk;
  std::thread waiter([&] {
    wait_err = moe_cache_test::Wait(view, 0, plan.data() + kExperts);
  });
  std::thread stopper([&] { session->Stop(); });

  waiter.join();
  raw_source->ReleaseReads();
  stopper.join();

  EXPECT_EQ(wait_err, moe_cache::kHostFailed);
  EXPECT_EQ(plan[kExperts + 2], -1);
  EXPECT_EQ(plan[kExperts + 3], -1);
  EXPECT_EQ(MoeStreamStatusError(
                MoeStreamLoadAcquireU32(&handle.host_mailbox()->host_status)),
            moe_cache::kHostStopped);
  auto st = session->CheckStatus();
  ASSERT_FALSE(st.HasValue());
  EXPECT_EQ(st.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_NE(st.Error().Message().find("host_stopped"), std::string::npos);
}

TEST(MoeStreamCacheTest, MixedWindowedPoolAndCacheGroups) {
  constexpr uint32_t kWinId = 10;
  constexpr uint32_t kPoolId = 20;
  constexpr uint32_t kCacheId0 = 30;
  constexpr uint32_t kCacheId1 = 31;

  // Prepare pool bank (8 experts, 4 KiB stride).
  constexpr int32_t kPoolExperts = 8;
  constexpr uint32_t kPoolStride = 4096;
  std::vector<uint8_t> pool_bank(
      static_cast<size_t>(kPoolExperts) * kPoolStride, 0);
  for (int32_t e = 0; e < kPoolExperts; ++e) {
    uint8_t* rec = pool_bank.data() + static_cast<size_t>(e) * kPoolStride;
    std::memset(rec, static_cast<uint8_t>(0x30 + e), 1024);
    const float s = 0.1f * static_cast<float>(e + 1);
    for (int off : {1024, 2304, 3584}) {
      for (int i = 0; i < 64; ++i) {
        std::memcpy(rec + off + i * 4, &s, sizeof(float));
      }
    }
  }

  auto legacy_factory = [&](uint32_t id, const ExpertRecordLayout& layout,
                            uint64_t, IoExecutor* exec)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    if (id == kPoolId) {
      return std::unique_ptr<ExpertRecordSource>(
          std::make_unique<FakePoolSource>(layout, pool_bank, exec));
    }
    return std::unique_ptr<ExpertRecordSource>(
        std::make_unique<FakeExpertRecordSource>(layout, /*seed=*/77u, exec));
  };

  const LutMoeRecordLayout lut_layout = LutMoeRecordLayout::Canonical(
      /*num_experts=*/16, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  FakeBankStore cache_store;
  cache_store.banks[kCacheId0] = BuildLutBank(lut_layout, /*seed=*/111);
  cache_store.banks[kCacheId1] = BuildLutBank(lut_layout, /*seed=*/222);

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  auto session = Must(MoeStreamSession::Create(
      cfg, legacy_factory, CreateHostMoeStreamDeviceBackend(),
      cache_store.MakeFactory()));

  // Attach windowed group.
  MoeStreamSession::GroupSpec win_spec;
  win_spec.external_buffer_id = kWinId;
  win_spec.window = 2;
  win_spec.layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/8, /*ffw_dim=*/32, /*latent_dim=*/32, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f);
  win_spec.bank_length = win_spec.layout.bank_bytes();
  auto win = Must(session->AttachGroup(win_spec));

  // Attach pool group.
  MoeStreamSession::PoolGroupSpec pool_spec;
  pool_spec.external_buffer_id = kPoolId;
  pool_spec.bank_length = pool_bank.size();
  pool_spec.experts = kPoolExperts;
  pool_spec.top_k = 2;
  pool_spec.model_dim = 64;
  pool_spec.hidden_dim = 32;
  pool_spec.record_stride = kPoolStride;
  pool_spec.record_alignment = 4096;
  pool_spec.pool_slots = 4;
  auto pool = Must(session->AttachPoolGroup(pool_spec));

  // Attach 2-layer cache group.
  MoeStreamSession::CacheGroupSpec cache_spec;
  cache_spec.banks = {{kCacheId0, cache_store.banks[kCacheId0].size()},
                      {kCacheId1, cache_store.banks[kCacheId1].size()}};
  cache_spec.top_k = 2;
  cache_spec.n0 = 64;
  auto cache = Must(session->AttachCacheGroup(cache_spec));

  // Cross-kind ID collisions are rejected in every direction.
  MoeStreamSession::CacheGroupSpec collide_cache = cache_spec;
  collide_cache.banks = {{kWinId, cache_store.banks[kCacheId0].size()}};
  EXPECT_FALSE(session->AttachCacheGroup(collide_cache).HasValue());
  collide_cache.banks = {{kPoolId, cache_store.banks[kCacheId0].size()}};
  EXPECT_FALSE(session->AttachCacheGroup(collide_cache).HasValue());
  MoeStreamSession::GroupSpec collide_win = win_spec;
  collide_win.external_buffer_id = kCacheId0;
  EXPECT_FALSE(session->AttachGroup(collide_win).HasValue());
  MoeStreamSession::PoolGroupSpec collide_pool = pool_spec;
  collide_pool.external_buffer_id = kCacheId1;
  EXPECT_FALSE(session->AttachPoolGroup(collide_pool).HasValue());

  // 1. Serve windowed group.
  int changed =
      MoeStreamPostSlot(win.host_mailbox(), win.device_shadow(), 0, 3);
  changed |= MoeStreamPostSlot(win.host_mailbox(), win.device_shadow(), 1, 5);
  MoeStreamRing(win.host_mailbox(), win.device_shadow(), changed, /*step=*/1,
                /*primary=*/1);
  ASSERT_TRUE(WaitUntil([&] {
    return MoeStreamLoadAcquireI32(&win.host_mailbox()->device_id[0]) == 3 &&
           MoeStreamLoadAcquireI32(&win.host_mailbox()->device_id[1]) == 5;
  }));
  const auto win_rec3 = MakeSyntheticExpertRecord(win_spec.layout, 77u, 3);
  EXPECT_EQ(std::memcmp(win.device_ring(), win_rec3.data(),
                        win.h2d_bytes_per_copy()),
            0);

  // 2. Serve pool group.
  const int32_t pool_ids[2] = {2, 6};
  ASSERT_EQ(MoePoolRingAndWait(pool.host_mailbox(), pool_ids, 2),
            kLiteRtNvidiaMoeStreamOk);
  const int32_t slot6 = MoePoolLoadSlot(pool.host_pool_slot(), 6);
  ASSERT_GE(slot6, 0);
  EXPECT_EQ(pool.host_pool_records()[static_cast<size_t>(slot6) *
                                     pool.pool_slot_stride()],
            static_cast<uint8_t>(0x30 + 6));

  // 3. Serve both layers of the cache group.
  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kE4m3);
  const std::vector<float> x(64, 0.5f);
  const int32_t cache_ids[2] = {4, 9};
  const float cache_w[2] = {0.6f, 0.4f};
  for (int layer = 0; layer < 2; ++layer) {
    const uint32_t id = layer == 0 ? kCacheId0 : kCacheId1;
    const float* scales = cache.device_tensor_scales(layer);
    const auto ref =
        MakeReference(lut_layout, /*rows=*/1, /*top_k=*/2, scales, scales + 16);
    std::vector<float> out(64);
    ASSERT_EQ(moe_cache_test::RunLayer(cache.view(), layer, ref, tables,
                                       x.data(), cache_ids, cache_w,
                                       out.data()),
              moe_cache::kOk);
    ExpectBitIdentical(out, RunResident(lut_layout, cache_store.banks[id], 1, 2,
                                        x.data(), cache_ids, cache_w));
  }

  ASSERT_TRUE(WaitUntil([&] {
    return session->SnapshotMetrics().h2d_copies >= 6;
  })) << "h2d_copies=" << session->SnapshotMetrics().h2d_copies;
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_GE(snap.reads, 8);  // 2 windowed + 2 pool + 4 cache.
  EXPECT_GT(snap.bytes_read, 0);
  EXPECT_GE(snap.h2d_copies, 6);
  EXPECT_GT(snap.device_bytes, 0);
  EXPECT_GT(snap.pinned_host_bytes, 0);
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
}

TEST(MoeStreamCacheTest, FuzzAgainstTheHostPlan) {
  constexpr int kLayers = 4;
  constexpr int kExperts = 32;
  constexpr int kTopK = 4;
  constexpr int kN0 = 64;
  constexpr int kNbMax = 16;
  constexpr int kNumSlots = kN0 + kNbMax;
  constexpr int kLaunches = 10000;

  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);

  FakeBankStore store;
  std::vector<MoeStreamCacheBank> banks;
  for (int l = 0; l < kLayers; ++l) {
    const uint32_t id = 200u + static_cast<uint32_t>(l);
    store.banks[id] = BuildLutBank(layout, /*seed=*/3000u + l);
    banks.push_back({id, store.banks[id].size()});
  }

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  // Half the keys fit in write-once T1 so both F1 inline fills and F2 host
  // pushes (T1 + ring) are exercised across the 10,000 launches.
  cfg.host_staging_bytes =
      static_cast<int64_t>(kLayers * kExperts / 2) * layout.record_stride;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), store.MakeFactory()));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = banks;
  spec.top_k = kTopK;
  spec.n0 = kN0;
  spec.nb_max = kNbMax;
  spec.inline_fill_max = 4;
  spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
  auto handle = Must(session->AttachCacheGroup(spec));
  const moe_cache::View dev = handle.view();

  // Build an independent reference host plan view with identical initial state.
  const size_t storage_bytes =
      moe_cache::StorageBytes(kLayers, kExperts, kNumSlots, dev.bank_width);
  ASSERT_GT(storage_bytes, 0u);
  std::vector<moe_cache::Control> ref_buf(
      (storage_bytes + sizeof(moe_cache::Control) - 1) /
      sizeof(moe_cache::Control));
  float ref_decay[moe_cache::kDecaySize];
  moe_cache::InitDecay(ref_decay);
  moe_cache::Mailbox ref_mailbox{};
  moe_cache::View host = moe_cache::MakeView(
      ref_buf.data(), kLayers, kExperts, kNumSlots, dev.bank_width,
      layout.record_stride, ref_decay, &ref_mailbox);
  moe_cache::Init(host);
  moe_cache::DetachRange(host, kN0, kNumSlots);
  host.control->base[0] = handle.dedicated();
  host.control->slots[0] = kN0;
  host.control->inline_fill_max = spec.inline_fill_max;

  std::vector<uint8_t> borrowed_buf(
      static_cast<size_t>(kNbMax) * layout.record_stride + 256, 0);
  uint8_t* borrowed_ptr = reinterpret_cast<uint8_t*>(
      (reinterpret_cast<uintptr_t>(borrowed_buf.data()) + 255) &
      ~uintptr_t{255});

  auto check_tables_equal = [&](int launch) {
    const int keys = kLayers * kExperts;
    ASSERT_EQ(std::memcmp(dev.slot_of, host.slot_of, keys * sizeof(int32_t)), 0)
        << "slot_of mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.key_of, host.key_of, kNumSlots * sizeof(int32_t)),
              0)
        << "key_of mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.prev, host.prev, kNumSlots * sizeof(int32_t)), 0)
        << "prev mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.next, host.next, kNumSlots * sizeof(int32_t)), 0)
        << "next mismatch at launch " << launch;
    ASSERT_EQ(
        std::memcmp(dev.list_of, host.list_of, kNumSlots * sizeof(int32_t)), 0)
        << "list_of mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.head, host.head,
                          moe_cache::kClasses * sizeof(int32_t)),
              0)
        << "head mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.tail, host.tail,
                          moe_cache::kClasses * sizeof(int32_t)),
              0)
        << "tail mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.crf, host.crf, keys * sizeof(float)), 0)
        << "crf bit mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.last_use, host.last_use, keys * sizeof(int64_t)),
              0)
        << "last_use mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.clock, host.clock, kLayers * sizeof(int64_t)), 0)
        << "clock mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.seen, host.seen, keys * sizeof(uint32_t)), 0)
        << "seen mismatch at launch " << launch;
    ASSERT_EQ(std::memcmp(dev.ready, host.ready, kNumSlots * sizeof(uint64_t)),
              0)
        << "ready mismatch at launch " << launch;
    EXPECT_EQ(dev.control->n_filled, host.control->n_filled);
    EXPECT_EQ(dev.control->seq, host.control->seq);
    EXPECT_EQ(dev.control->cache_hits, host.control->cache_hits);
    EXPECT_EQ(dev.control->cache_misses, host.control->cache_misses);
    EXPECT_EQ(dev.control->evictions, host.control->evictions);
    EXPECT_EQ(dev.control->bank_fills, host.control->bank_fills);
    EXPECT_EQ(dev.control->bank_hits, host.control->bank_hits);
  };

  std::mt19937 rng(0xC3F022u);
  std::vector<int32_t> dev_plan(2 * kExperts, -1);
  std::vector<int32_t> host_plan(2 * kExperts, -1);
  bool borrowed_on = false;
  int bank_launches = 0;

  for (int launch = 0; launch < kLaunches; ++launch) {
    const int layer = static_cast<int>(rng() % kLayers);

    // Periodically toggle borrowed region and run bank-mode waves.
    if (launch % 500 == 100) {
      borrowed_on = !borrowed_on;
      if (borrowed_on) {
        ASSERT_TRUE(handle.SetBorrowedRegion(borrowed_ptr, kNbMax).HasValue());
        moe_cache_test::SetRegions(dev, handle.dedicated(), kN0, borrowed_ptr,
                                   kNbMax, true, spec.inline_fill_max);
        moe_cache_test::SetRegions(host, handle.dedicated(), kN0, borrowed_ptr,
                                   kNbMax, true, spec.inline_fill_max);
      } else {
        moe_cache_test::Detach(dev, kN0, kNumSlots);
        moe_cache_test::Detach(host, kN0, kNumSlots);
        ASSERT_TRUE(handle.SetBorrowedRegion(nullptr, 0).HasValue());
      }
    }

    if (launch % 400 == 250) {
      // A prefill batch (rows > 8): its hits stay, and its misses arrive in
      // waves, each in half of the bank. Every other batch runs with the
      // borrowed region attached, if it is, and takes victims from it too.
      if (borrowed_on && launch % 800 == 250) {
        moe_cache_test::Detach(dev, kN0, kNumSlots);
        moe_cache_test::Detach(host, kN0, kNumSlots);
        ASSERT_TRUE(handle.SetBorrowedRegion(nullptr, 0).HasValue());
        borrowed_on = false;
      }
      constexpr int kPrefillRows = 10;
      std::vector<int32_t> ids(kPrefillRows * kTopK);
      for (int32_t& id : ids) id = static_cast<int32_t>(rng() % kExperts);

      moe_cache_test::BankPlan(dev, layer, ids.data(), kPrefillRows, kTopK);
      moe_cache_test::BankPlan(host, layer, ids.data(), kPrefillRows, kTopK);
      const int waves = moe_cache::Waves(kExperts, dev.bank_width);
      // The whole plan: the hits and every wave.
      ASSERT_EQ(std::memcmp(dev.wave_tables, host.wave_tables,
                            (1 + waves) * kExperts * sizeof(int32_t)),
                0)
          << "bank tables mismatch at launch " << launch;
      for (int w = 0; w < waves; ++w) {
        int32_t* dev_wave =
            dev.wave_tables + static_cast<size_t>(1 + w) * kExperts;
        int32_t* host_wave =
            host.wave_tables + static_cast<size_t>(1 + w) * kExperts;
        ASSERT_EQ(moe_cache_test::Wait(dev, layer, dev_wave), moe_cache::kOk);
        for (int e = 0; e < kExperts; ++e) {
          const int s = host_wave[e];
          if (s >= 0) host.ready[s] = moe_cache::Published(host.ready[s]);
        }
        if (w + 1 < waves) {
          moe_cache_test::BankPost(dev, layer, w + 1);
          moe_cache_test::BankPost(host, layer, w + 1);
          ASSERT_EQ(std::memcmp(dev_wave + kExperts, host_wave + kExperts,
                                kExperts * sizeof(int32_t)),
                    0);
        }
      }
      ++bank_launches;
      check_tables_equal(launch);
      continue;
    }

    // Skewed routing so hot/cold classes and evictions both trigger heavily.
    const int rows = 1 + static_cast<int>(rng() % 4);
    std::vector<int32_t> ids(static_cast<size_t>(rows) * kTopK);
    for (int32_t& id : ids) {
      id = (rng() % 3 == 0) ? static_cast<int32_t>(rng() % 8)
                            : static_cast<int32_t>(rng() % kExperts);
    }

    moe_cache_test::Plan(dev, layer, ids.data(), rows, kTopK, dev_plan.data());
    moe_cache_test::Fill(dev);
    ASSERT_EQ(moe_cache_test::Wait(dev, layer, dev_plan.data() + kExperts),
              moe_cache::kOk);

    // Advance host reference identically.
    if (host.control->borrow && host.control->slots[1] &&
        host.list_of[host.control->slots[0]] < 0) {
      moe_cache::AttachRange(host, host.control->slots[0],
                             host.control->slots[0] + host.control->slots[1]);
    }
    ASSERT_TRUE(moe_cache::Plan(host, layer, ids.data(), rows, kTopK,
                                host_plan.data()));
    for (int i = 0; i < host.control->fill_count; ++i) {
      const moe_cache::Fill f = host.fills[i];
      host.ready[f.slot] = moe_cache::Published(f.ready_word);
    }

    ASSERT_EQ(dev_plan, host_plan) << "plan mismatch at launch " << launch;
    if (launch % 500 == 0 || launch == kLaunches - 1) {
      check_tables_equal(launch);
    }
  }

  EXPECT_GT(dev.control->evictions, 0u);
  EXPECT_GT(dev.control->cache_hits, 0u);
  EXPECT_GT(dev.control->cache_misses, 0u);
  EXPECT_GT(dev.control->inline_fills, 0u);
  // The batches reused what the pool held and fetched the rest.
  EXPECT_EQ(bank_launches, kLaunches / 400);
  EXPECT_GT(dev.control->bank_hits, 0u);
  EXPECT_GT(dev.control->bank_fills, 0u);
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
}

// A sidecar LUT bank whose header disagrees with the layer it is offered to
// (experts, record stride, or bank length) is ignored with a warning rather
// than used, while a corrupt non-LUT file still fails cleanly.
TEST(MoeStreamCacheTest, MismatchedSidecarBankHeaderIsIgnored) {
  const LutMoeRecordLayout base_layout = LutMoeRecordLayout::Canonical(
      /*num_experts=*/16, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3,
      /*block=*/16, /*record_alignment=*/4096);
  const LutMoeRecordLayout wider_stride_layout = LutMoeRecordLayout::Canonical(
      /*num_experts=*/16, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3,
      /*block=*/16, /*record_alignment=*/16384);
  ASSERT_NE(base_layout.record_stride, wider_stride_layout.record_stride);

  FakeBankStore store;
  store.banks[50] = BuildLutBank(base_layout, /*seed=*/9001);
  // Corrupt bank (invalid magic) of valid page-multiple length.
  store.banks[51] = std::vector<uint8_t>(base_layout.bank_bytes(), 0xCC);
  // Same bank_length (278,528 B) as a 33-expert bank with 8 KiB stride, while
  // the header carries 16 experts and 16 KiB stride.
  const LutMoeRecordLayout half_stride_33e = LutMoeRecordLayout::Canonical(
      /*num_experts=*/33, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3,
      /*block=*/16, /*record_alignment=*/8192);
  ASSERT_EQ(half_stride_33e.bank_bytes(), wider_stride_layout.bank_bytes());
  store.banks[52] = BuildLutBank(wider_stride_layout, /*seed=*/9002);
  // Cloned base sidecar sliced to a smaller drafter buffer length.
  const uint64_t drafter_len =
      base_layout.bank_bytes() - base_layout.record_stride;
  ASSERT_EQ(drafter_len % 4096u, 0u);
  store.banks[53] = std::vector<uint8_t>(
      store.banks[50].begin(), store.banks[50].begin() + drafter_len);
  auto factory = store.MakeFactory();

  // Exact match succeeds and returns the parsed layout.
  {
    LutBankLayerExpectation expected;
    expected.experts = base_layout.num_experts;
    expected.record_stride = base_layout.record_stride;
    expected.model_dim = base_layout.model_dim;
    expected.hidden_dim = base_layout.hidden_dim;
    expected.code_format = base_layout.code_format;
    expected.scale_format = base_layout.scale_format;
    expected.block = base_layout.block;
    auto probed = ProbeSidecarCacheBank({50, store.banks[50].size()}, factory,
                                        expected, "moe_bank_0");
    ASSERT_TRUE(probed.HasValue()) << probed.Error().Message();
    ASSERT_TRUE(probed->has_value());
    EXPECT_EQ((*probed)->num_experts, base_layout.num_experts);
    EXPECT_EQ((*probed)->record_stride, base_layout.record_stride);
  }

  // Mismatched experts: ignored (nullopt).
  {
    LutBankLayerExpectation expected;
    expected.experts = 8;
    expected.record_stride = base_layout.record_stride;
    auto probed = ProbeSidecarCacheBank({50, store.banks[50].size()}, factory,
                                        expected, "moe_bank_0");
    ASSERT_TRUE(probed.HasValue()) << probed.Error().Message();
    EXPECT_FALSE(probed->has_value());
  }

  // Mismatched record_stride with matching experts: ignored (nullopt).
  {
    LutBankLayerExpectation expected;
    expected.experts = base_layout.num_experts;
    expected.record_stride = wider_stride_layout.record_stride;
    auto probed = ProbeSidecarCacheBank({50, store.banks[50].size()}, factory,
                                        expected, "moe_bank_0");
    ASSERT_TRUE(probed.HasValue()) << probed.Error().Message();
    EXPECT_FALSE(probed->has_value());
  }

  // Mismatched bank_length (cloned base sidecar offered to a drafter with a
  // different expected buffer size, even before layer geometry is known):
  // ignored (nullopt).
  {
    auto probed = ProbeSidecarCacheBank({53, drafter_len}, factory,
                                        LutBankLayerExpectation{},
                                        "moe_bank_0");
    ASSERT_TRUE(probed.HasValue()) << probed.Error().Message();
    EXPECT_FALSE(probed->has_value());
  }

  // Same total bank_bytes() (34 * 4096) but different experts and
  // record_stride: ignored (nullopt).
  {
    LutBankLayerExpectation expected;
    expected.experts = half_stride_33e.num_experts;
    expected.record_stride = half_stride_33e.record_stride;
    auto probed = ProbeSidecarCacheBank({52, store.banks[52].size()}, factory,
                                        expected, "moe_bank_0");
    ASSERT_TRUE(probed.HasValue()) << probed.Error().Message();
    EXPECT_FALSE(probed->has_value());
  }

  // Corrupt header (not a valid LUT bank): still returns an error.
  {
    auto probed = ProbeSidecarCacheBank({51, store.banks[51].size()}, factory,
                                        LutBankLayerExpectation{}, "moe_bank_0");
    EXPECT_FALSE(probed.HasValue());
  }
}

TEST(MoeStreamCacheTest, RealFileDirectIoThroughTheRing) {
  const std::string dir = testing::TempDir();
  const bool dio_supported =
      streaming::stream_testing::DirectorySupportsDirectIo(dir);
  if (!dio_supported && streaming::stream_testing::RequireDirectIoEnv()) {
    FAIL() << "LITERT_WEIGHT_STREAMING_TEST_REQUIRE_DIRECT_IO=1 but direct I/O "
              "is unsupported in "
           << dir;
  }
  constexpr uint32_t kExperts = 72;
  constexpr int kTopK = 4;
  constexpr int kN0 = 64;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatE4m3, 16);
  const std::vector<uint8_t> bank = BuildLutBank(layout, /*seed=*/2026);
  const std::string path = testing::TempDir() + "/lut_cache_real_ring.bin";
  {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    ASSERT_NE(f, nullptr) << path;
    ASSERT_EQ(std::fwrite(bank.data(), 1, bank.size(), f), bank.size());
    ASSERT_EQ(std::fclose(f), 0);
  }

  std::atomic<bool> used_uring{false};
  auto factory = [&](uint32_t, const RecordGeometry& geometry, uint64_t length,
                     IoExecutor* executor, DirectIoMode direct_io)
      -> Expected<std::unique_ptr<ExpertRecordSource>> {
    weight_loader::WeightFileRange range{};
    range.struct_size = sizeof(range);
    range.path = path.c_str();
    range.offset = 0;
    range.length = length;
    FileSourceOptions opts;
    opts.direct_io = direct_io;
    opts.executor = executor;
    bool uring = false;
    auto src = OpenCacheRecordSource(range, geometry, opts,
                                     /*use_io_uring=*/true, &uring);
    if (uring) used_uring.store(true, std::memory_order_release);
    return src;
  };

  MoeStreamSessionConfig cfg;
  cfg.io_threads = 2;
  cfg.enable_calibration = false;
  cfg.prefetch_initial_window = false;
  // Zero host tier budget forces every fill through PinnedIoRing.
  cfg.host_staging_bytes = 0;
  cfg.debug.use_io_uring = true;
  auto session = Must(MoeStreamSession::Create(
      cfg, {}, CreateHostMoeStreamDeviceBackend(), factory));

  MoeStreamSession::CacheGroupSpec spec;
  spec.banks = {{500, bank.size()}};
  spec.top_k = kTopK;
  spec.n0 = kN0;
  // RAM-poor policy selects direct I/O for ring reads under kAuto.
  spec.direct_io = DirectIoMode::kAuto;
  spec.memory = MemoryAvailability{32 * kGiB, 10 * kGiB};
  spec.total_bank_bytes = 20 * kGiB;
  auto handle = Must(session->AttachCacheGroup(spec));

  const auto tables = lut::MakeLutTables(lut::LutCodeFormat::kE2m1,
                                         lut::LutScaleFormat::kE4m3);
  const std::vector<float> x(64, 0.5f);
  const std::vector<float> weights(kTopK, 0.25f);
  const auto ref =
      MakeReference(layout, /*rows=*/1, kTopK, handle.device_tensor_scales(0),
                    handle.device_tensor_scales(0) + kExperts);

  // Stream all 72 experts through the pinned ring (forcing T0 evictions too).
  for (int base = 0; base < static_cast<int>(kExperts); base += kTopK) {
    const int32_t ids[kTopK] = {base, base + 1, base + 2, base + 3};
    std::vector<float> actual(64);
    ASSERT_EQ(moe_cache_test::RunLayer(handle.view(), 0, ref, tables, x.data(),
                                       ids, weights.data(), actual.data()),
              moe_cache::kOk);
    ExpectBitIdentical(actual, RunResident(layout, bank, 1, kTopK, x.data(),
                                           ids, weights.data()));
  }

  ASSERT_TRUE(WaitUntil([&] {
    return session->SnapshotMetrics().h2d_copies ==
           static_cast<int64_t>(kExperts);
  })) << "h2d_copies=" << session->SnapshotMetrics().h2d_copies;
  const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
  EXPECT_EQ(snap.reads, static_cast<int64_t>(kExperts));
  EXPECT_EQ(snap.h2d_copies, static_cast<int64_t>(kExperts));
  EXPECT_TRUE(session->CheckStatus().HasValue());

  const bool uring_ok = used_uring.load(std::memory_order_acquire);
  if (!uring_ok) {
    session->Stop();
    std::remove(path.c_str());
    ASSERT_FALSE(RequireIoUring())
        << "LITERT_WEIGHT_STREAMING_TEST_REQUIRE_IO_URING=1 but io_uring did "
           "not open";
    GTEST_SKIP() << "io_uring unavailable in this environment";
  }

  EXPECT_EQ(snap.direct_io, dio_supported ? 1 : 0);
  std::printf("direct_io=%d io_uring=%d\n", snap.direct_io ? 1 : 0,
              uring_ok ? 1 : 0);
  std::fflush(stdout);
  session->Stop();
  std::remove(path.c_str());
}

TEST(MoeStreamCacheTest, MalformedRequestIsStickyProtocolError) {
  constexpr uint32_t kExperts = 16;
  constexpr int kTopK = 2;
  constexpr int kN0 = 64;
  constexpr int kNbMax = 16;
  constexpr int kPartialBorrowed = 4;
  const LutMoeRecordLayout layout = LutMoeRecordLayout::Canonical(
      kExperts, /*model_dim=*/64, /*hidden_dim=*/64,
      streaming::kLutMoeCodeFormatE2m1, streaming::kLutMoeScaleFormatUe8m0, 32);

  enum class MalformedKind {
    kCountZero,
    kCountTooLarge,
    kKeyOutOfRange,
    kSlotOutOfRange,
    kReadyWrongState,
    kReadyWrongKey,
    kBorrowedUnmirroredSingle,
    kBorrowedUnmirroredMixed,
    kBorrowedBeyondPartialRegion,
  };
  const MalformedKind kinds[] = {
      MalformedKind::kCountZero,
      MalformedKind::kCountTooLarge,
      MalformedKind::kKeyOutOfRange,
      MalformedKind::kSlotOutOfRange,
      MalformedKind::kReadyWrongState,
      MalformedKind::kReadyWrongKey,
      MalformedKind::kBorrowedUnmirroredSingle,
      MalformedKind::kBorrowedUnmirroredMixed,
      MalformedKind::kBorrowedBeyondPartialRegion,
  };

  for (MalformedKind kind : kinds) {
    SCOPED_TRACE(testing::Message() << "kind=" << static_cast<int>(kind));
    const bool with_borrowed_cap =
        kind == MalformedKind::kBorrowedUnmirroredSingle ||
        kind == MalformedKind::kBorrowedUnmirroredMixed ||
        kind == MalformedKind::kBorrowedBeyondPartialRegion;
    FakeBankStore store;
    store.banks[600] = BuildLutBank(layout, /*seed=*/4040);

    auto backend = CreateHostMoeStreamDeviceBackend();
    MoeStreamDeviceBackend* raw_backend = backend.get();
    MoeStreamSessionConfig cfg;
    cfg.io_threads = 2;
    cfg.enable_calibration = false;
    cfg.prefetch_initial_window = false;
    auto session = Must(MoeStreamSession::Create(
        cfg, {}, std::move(backend), store.MakeFactory()));

    MoeStreamSession::CacheGroupSpec spec;
    spec.banks = {{600, store.banks[600].size()}};
    spec.top_k = kTopK;
    spec.n0 = kN0;
    if (with_borrowed_cap) {
      spec.nb_max = kNbMax;
      // RAM-rich host so write-once T1 is enabled and would publish t1_dir if
      // any read erroneously started for the malformed batch.
      spec.memory = MemoryAvailability{128 * kGiB, 100 * kGiB};
    }
    auto handle = Must(session->AttachCacheGroup(spec));
    const moe_cache::View view = handle.view();
    moe_cache::Mailbox* mb = handle.host_mailbox();

    // Paint dedicated memory, optional partial borrowed memory, and ready table
    // with sentinels to verify nothing is copied or published.
    constexpr uint8_t kByteSentinel = 0xA5;
    constexpr uint64_t kReadySentinel = 0xDEADBEEFull;
    std::memset(handle.dedicated(), kByteSentinel, layout.record_stride);
    MoeStreamReadyExchange(view.ready, kReadySentinel);

    std::vector<uint8_t> borrowed_storage;
    uint8_t* borrowed_ptr = nullptr;
    if (with_borrowed_cap) {
      MoeStreamReadyExchange(view.ready + kN0, kReadySentinel);
      MoeStreamReadyExchange(view.ready + kN0 + kPartialBorrowed,
                             kReadySentinel);
    }
    if (kind == MalformedKind::kBorrowedBeyondPartialRegion) {
      borrowed_storage.assign(
          static_cast<size_t>(kPartialBorrowed) * layout.record_stride + 64,
          kByteSentinel);
      const uintptr_t addr =
          reinterpret_cast<uintptr_t>(borrowed_storage.data());
      borrowed_ptr = reinterpret_cast<uint8_t*>((addr + 15u) & ~uintptr_t{15u});
      ASSERT_TRUE(
          handle.SetBorrowedRegion(borrowed_ptr, kPartialBorrowed).HasValue());
    }

    switch (kind) {
      case MalformedKind::kCountZero:
        mb->count = 0;
        break;
      case MalformedKind::kCountTooLarge:
        mb->count = moe_cache::kMaxFills + 1;
        break;
      case MalformedKind::kKeyOutOfRange:
        mb->count = 1;
        mb->fills[0] = {static_cast<int32_t>(kExperts), 0,
                        moe_cache::ReadyWord(1, kExperts, moe_cache::kPending)};
        break;
      case MalformedKind::kSlotOutOfRange:
        mb->count = 1;
        mb->fills[0] = {0, kN0,
                        moe_cache::ReadyWord(1, 0, moe_cache::kPending)};
        break;
      case MalformedKind::kReadyWrongState:
        mb->count = 1;
        mb->fills[0] = {1, 0, moe_cache::ReadyWord(1, 1, moe_cache::kReady)};
        break;
      case MalformedKind::kReadyWrongKey:
        mb->count = 1;
        mb->fills[0] = {1, 0, moe_cache::ReadyWord(1, 2, moe_cache::kPending)};
        break;
      case MalformedKind::kBorrowedUnmirroredSingle:
        mb->count = 1;
        mb->fills[0] = {1, kN0,
                        moe_cache::ReadyWord(1, 1, moe_cache::kPending)};
        break;
      case MalformedKind::kBorrowedUnmirroredMixed:
        mb->count = 2;
        mb->fills[0] = {0, 0, moe_cache::ReadyWord(1, 0, moe_cache::kPending)};
        mb->fills[1] = {1, kN0,
                        moe_cache::ReadyWord(2, 1, moe_cache::kPending)};
        break;
      case MalformedKind::kBorrowedBeyondPartialRegion:
        mb->count = 2;
        mb->fills[0] = {0, kN0,
                        moe_cache::ReadyWord(1, 0, moe_cache::kPending)};
        mb->fills[1] = {1, kN0 + kPartialBorrowed,
                        moe_cache::ReadyWord(2, 1, moe_cache::kPending)};
        break;
    }
    MoeStreamStoreReleaseU32(&mb->request_seq, 1u);

    ASSERT_TRUE(WaitUntil(
        [&] { return MoeStreamLoadAcquireU32(&mb->host_status) != 0u; }));
    EXPECT_EQ(MoeStreamStatusError(MoeStreamLoadAcquireU32(&mb->host_status)),
              moe_cache::kProtocol);
    EXPECT_EQ(MoeStreamLoadAcquireU32(&mb->served_seq), 0u);
    EXPECT_EQ(session->SnapshotMetrics().h2d_copies, 0);
    EXPECT_EQ(raw_backend->DebugStats().ready_publishes, 0u);
    EXPECT_EQ(MoeStreamReadyLoad(view.ready), kReadySentinel);
    if (with_borrowed_cap) {
      EXPECT_EQ(MoeStreamReadyLoad(view.ready + kN0), kReadySentinel);
      EXPECT_EQ(MoeStreamReadyLoad(view.ready + kN0 + kPartialBorrowed),
                kReadySentinel);
    }
    for (uint32_t e = 0; e < kExperts; ++e) {
      EXPECT_EQ(MoeStreamReadyLoad(view.t1_dir + e), 0u) << "expert=" << e;
    }
    for (uint32_t i = 0; i < layout.record_stride; ++i) {
      ASSERT_EQ(handle.dedicated()[i], kByteSentinel) << "byte=" << i;
    }
    if (borrowed_ptr != nullptr) {
      for (uint32_t i = 0; i < layout.record_stride; ++i) {
        ASSERT_EQ(borrowed_ptr[i], kByteSentinel) << "borrowed byte=" << i;
      }
    }

    auto st1 = session->CheckStatus();
    ASSERT_FALSE(st1.HasValue());
    EXPECT_EQ(st1.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
    EXPECT_NE(st1.Error().Message().find("protocol_error"), std::string::npos);
    EXPECT_FALSE(session->CheckStatus().HasValue());
    session->Stop();
  }
}

}  // namespace
}  // namespace litert::nvidia
