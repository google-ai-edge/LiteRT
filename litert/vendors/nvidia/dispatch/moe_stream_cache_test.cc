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
class CalibratingHostBackend final : public MoeStreamDeviceBackend {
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

 private:
  std::unique_ptr<MoeStreamDeviceBackend> inner_;
  uint32_t polls_;
  uint32_t ticks_;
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
    EXPECT_EQ(handle.bank_width(), kTopK);  // clamp(64 - 64, 4, 40) = 4.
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
  };

  std::mt19937 rng(0xC3F022u);
  std::vector<int32_t> dev_plan(2 * kExperts, -1);
  std::vector<int32_t> host_plan(2 * kExperts, -1);
  bool borrowed_on = false;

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
      // Bank mode launch (rows > 8) detaches bank_width slots and runs waves.
      if (borrowed_on) {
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
      const int waves = (kExperts + dev.bank_width - 1) / dev.bank_width;
      for (int w = 0; w < waves; ++w) {
        int32_t* dev_wave = dev.wave_tables + static_cast<size_t>(w) * kExperts;
        int32_t* host_wave =
            host.wave_tables + static_cast<size_t>(w) * kExperts;
        ASSERT_EQ(std::memcmp(dev_wave, host_wave, kExperts * sizeof(int32_t)),
                  0);
        ASSERT_EQ(moe_cache_test::Wait(dev, layer, dev_wave), moe_cache::kOk);
        for (int e = 0; e < kExperts; ++e) {
          const int s = host_wave[e];
          if (s >= 0) host.ready[s] = moe_cache::Published(host.ready[s]);
        }
        if (w + 1 < waves) {
          moe_cache_test::BankPost(dev, layer, w + 1);
          moe_cache_test::BankPost(host, layer, w + 1);
        }
      }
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
    if (host.control->bank_active) {
      moe_cache::AttachRange(host, host.control->slots[0] - host.bank_width,
                             host.control->slots[0]);
      host.control->bank_active = 0;
    }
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
  EXPECT_TRUE(session->CheckStatus().HasValue());
  session->Stop();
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
