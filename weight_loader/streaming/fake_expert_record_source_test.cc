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

#include "weight_loader/streaming/testing/fake_expert_record_source.h"

#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/packed_expert_codec.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"

namespace weight_loader::streaming::stream_testing {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

ExpertRecordLayout Layout(uint32_t experts = 12, uint32_t alignment = 4096) {
  return ExpertRecordLayout::Canonical(experts, 16, 8, 2, 1.5f, alignment);
}

TEST(SyntheticExpertBankTest, RecordsAreDeterministicAndDistinct) {
  const ExpertRecordLayout layout = Layout();
  const std::vector<uint8_t> a = MakeSyntheticExpertRecord(layout, 1, 3);
  EXPECT_EQ(a, MakeSyntheticExpertRecord(layout, 1, 3));
  EXPECT_NE(a, MakeSyntheticExpertRecord(layout, 1, 4));
  EXPECT_NE(a, MakeSyntheticExpertRecord(layout, 2, 3));
  ASSERT_EQ(a.size(), layout.record_stride);
  // The same bytes on every platform (SplitMix64 and exact arithmetic).
  SyntheticRandom random(0);
  EXPECT_EQ(random.Next(), 0xE220A8397B1DCDAFull);
  EXPECT_EQ(random.Next(), 0x6E789E6AA1B965F4ull);
  // Padding is zero.
  for (size_t i = layout.payload_bytes(); i < a.size(); ++i) {
    ASSERT_EQ(a[i], 0) << i;
  }
  // The bank is the records in order.
  const std::vector<uint8_t> bank = MakeSyntheticExpertBank(layout, 1);
  ASSERT_EQ(bank.size(), layout.bank_bytes());
  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    ASSERT_EQ(0, std::memcmp(bank.data() + size_t{e} * layout.record_stride,
                             MakeSyntheticExpertRecord(layout, 1, e).data(),
                             layout.record_stride))
        << e;
  }
}

TEST(SyntheticExpertBankTest, ScalesAreFiniteAndPositive) {
  for (const uint32_t bits : {2u, 4u}) {
    const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
        5, 64, 32, bits, DefaultWeightZeroPointOffset(bits));
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      const std::vector<uint8_t> record =
          MakeSyntheticExpertRecord(layout, 9, e);
      const DenseExpert dense = DecodeDenseExpert(layout, record.data());
      ASSERT_EQ(dense.gate.size(), 64u * 32u);
      ASSERT_EQ(dense.down.size(), 32u * 64u);
      for (uint32_t f = 0; f < layout.ffw_dim; ++f) {
        const float scale =
            LoadFp16Scale(record.data() + layout.gate_scale_offset, f);
        ASSERT_TRUE(std::isfinite(scale));
        ASSERT_GT(scale, 0.0f);
      }
      for (uint32_t l = 0; l < layout.latent_dim; ++l) {
        const float scale =
            LoadFp16Scale(record.data() + layout.down_scale_offset, l);
        ASSERT_TRUE(std::isfinite(scale));
        ASSERT_GT(scale, 0.0f);
      }
      // Dense weights agree with the codec helpers.
      const float gate00 =
          (static_cast<float>(
               UnpackCode(record.data() + layout.gate_packed_offset, 0, bits)) -
           layout.weight_zero_point_offset) *
          LoadFp16Scale(record.data() + layout.gate_scale_offset, 0);
      ASSERT_EQ(dense.gate[0], gate00);
    }
  }
}

TEST(SyntheticExpertBankTest, WritesBankFilesWithFiller) {
  const ExpertRecordLayout layout = Layout(5);
  const std::string path = testing::TempDir() + "/synthetic_bank.bin";
  ASSERT_TRUE(WriteSyntheticExpertBankFile(path, layout, 77, /*leading=*/100,
                                           /*trailing=*/9));
  std::FILE* file = std::fopen(path.c_str(), "rb");
  ASSERT_NE(file, nullptr);
  std::vector<uint8_t> contents(100 + layout.bank_bytes() + 9 + 1);
  const size_t size = std::fread(contents.data(), 1, contents.size(), file);
  std::fclose(file);
  ASSERT_EQ(size, 100 + layout.bank_bytes() + 9);
  contents.resize(size);
  for (size_t i = 0; i < 100; ++i) {
    ASSERT_EQ(contents[i], kSyntheticBankFillByte);
  }
  EXPECT_EQ(0, std::memcmp(contents.data() + 100,
                           MakeSyntheticExpertBank(layout, 77).data(),
                           layout.bank_bytes()));
  for (size_t i = size - 9; i < size; ++i) {
    ASSERT_EQ(contents[i], kSyntheticBankFillByte);
  }
  EXPECT_FALSE(WriteSyntheticExpertBankFile(
      testing::TempDir() + "/no/such/directory/bank.bin", layout, 77));
  std::remove(path.c_str());
}

TEST(SyntheticExpertBankTest, AlignedBufferIsAligned) {
  for (const size_t alignment : {4096u, 16384u, 65536u}) {
    AlignedBuffer buffer(3 * alignment, alignment);
    ASSERT_NE(buffer.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer.data()) % alignment, 0);
    EXPECT_EQ(buffer.size(), 3 * alignment);
    EXPECT_EQ(buffer.data()[0], 0);
    EXPECT_EQ(buffer.data()[3 * alignment - 1], 0);
    AlignedBuffer moved = std::move(buffer);
    EXPECT_EQ(buffer.data(), nullptr);  // NOLINT(bugprone-use-after-move)
    EXPECT_EQ(moved.size(), 3 * alignment);
    AlignedBuffer assigned;
    assigned = std::move(moved);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(assigned.data()) % alignment, 0);
  }
}

TEST(FakeExpertRecordSourceTest, ReadsSyntheticRecords) {
  const ExpertRecordLayout layout = Layout();
  FakeExpertRecordSource source(layout, /*seed=*/5);
  EXPECT_EQ(source.layout().record_stride, layout.record_stride);
  EXPECT_FALSE(source.direct_io());
  source.set_direct_io(true);
  EXPECT_TRUE(source.direct_io());
  AlignedBuffer dst(layout.record_stride, layout.record_alignment);
  for (const uint32_t expert : {0u, 7u, 11u, 7u}) {
    std::memset(dst.data(), 0xCC, dst.size());
    ASSERT_EQ(source.ReadRecord(expert, dst.data()), kLiteRtStatusOk);
    EXPECT_EQ(0,
              std::memcmp(dst.data(),
                          MakeSyntheticExpertRecord(layout, 5, expert).data(),
                          layout.record_stride));
    EXPECT_EQ(source.ExpectedRecord(expert),
              MakeSyntheticExpertRecord(layout, 5, expert));
  }
  EXPECT_THAT(source.read_log(), ElementsAre(0, 7, 11, 7));
  EXPECT_EQ(source.reads_of(7), 2);
  EXPECT_EQ(source.reads_of(3), 0);
  const StreamCounters counters = source.counters();
  EXPECT_EQ(counters.reads, 4);
  EXPECT_EQ(counters.bytes_read, 4u * layout.record_stride);
  EXPECT_EQ(counters.read_errors, 0);
}

TEST(FakeExpertRecordSourceTest, ReadsAGivenBank) {
  const ExpertRecordLayout layout = Layout(3);
  std::vector<uint8_t> bank(layout.bank_bytes());
  for (size_t i = 0; i < bank.size(); ++i) {
    bank[i] = static_cast<uint8_t>(i / layout.record_stride * 16 + i % 13);
  }
  FakeExpertRecordSource source(layout, bank);
  AlignedBuffer dst(layout.record_stride, layout.record_alignment);
  ASSERT_EQ(source.ReadRecord(2, dst.data()), kLiteRtStatusOk);
  EXPECT_EQ(0, std::memcmp(dst.data(), bank.data() + 2 * layout.record_stride,
                           layout.record_stride));
}

TEST(FakeExpertRecordSourceTest, ChecksItsArguments) {
  for (const uint32_t alignment : {4096u, 16384u, 65536u}) {
    SCOPED_TRACE(alignment);
    const ExpertRecordLayout layout = Layout(12, alignment);
    ASSERT_EQ(layout.record_stride, alignment);
    FakeExpertRecordSource source(layout, /*seed=*/5);
    AlignedBuffer dst(2 * layout.record_stride, layout.record_alignment);
    EXPECT_EQ(source.ReadRecord(12, dst.data()),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(source.ReadRecord(0xFFFFFFFFu, dst.data()),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(source.ReadRecord(0, nullptr), kLiteRtStatusErrorInvalidArgument);
    // A destination that is aligned to 4096 but not to the record alignment.
    EXPECT_EQ(source.ReadRecord(0, dst.data() + 1),
              kLiteRtStatusErrorInvalidArgument);
    if (alignment > 4096) {
      EXPECT_EQ(source.ReadRecord(0, dst.data() + 4096),
                kLiteRtStatusErrorInvalidArgument);
    }
    // Rejected reads are not reads.
    EXPECT_THAT(source.read_log(), IsEmpty());
    EXPECT_EQ(source.counters().read_errors, 0);
    EXPECT_EQ(source.ReadRecord(11, dst.data() + layout.record_stride),
              kLiteRtStatusOk);
    EXPECT_EQ(
        0, std::memcmp(dst.data() + layout.record_stride,
                       source.ExpectedRecord(11).data(), layout.record_stride));
  }
}

TEST(FakeExpertRecordSourceTest, InjectsFailuresAndShortReads) {
  const ExpertRecordLayout layout = Layout();
  FakeExpertRecordSource source(layout, /*seed=*/5);
  AlignedBuffer dst(layout.record_stride, layout.record_alignment);
  source.FailExpert(3);
  source.ShortReadExpert(4);
  std::memset(dst.data(), 0xCC, dst.size());
  EXPECT_EQ(source.ReadRecord(3, dst.data()), kLiteRtStatusErrorFileIO);
  // A failed read wrote nothing.
  for (size_t i = 0; i < dst.size(); ++i) {
    ASSERT_EQ(dst.data()[i], 0xCC);
  }
  // A short read wrote the first half only.
  EXPECT_EQ(source.ReadRecord(4, dst.data()), kLiteRtStatusErrorFileIO);
  const std::vector<uint8_t> expected = source.ExpectedRecord(4);
  EXPECT_EQ(0, std::memcmp(dst.data(), expected.data(), dst.size() / 2));
  for (size_t i = dst.size() / 2; i < dst.size(); ++i) {
    ASSERT_EQ(dst.data()[i], 0xCC);
  }
  // Other experts still read.
  EXPECT_EQ(source.ReadRecord(5, dst.data()), kLiteRtStatusOk);
  StreamCounters counters = source.counters();
  EXPECT_EQ(counters.reads, 1);
  EXPECT_EQ(counters.read_errors, 2);
  EXPECT_EQ(counters.bytes_read, layout.record_stride);
  EXPECT_THAT(source.read_log(), ElementsAre(3, 4, 5));
  source.ClearFaults();
  EXPECT_EQ(source.ReadRecord(3, dst.data()), kLiteRtStatusOk);
  EXPECT_EQ(source.ReadRecord(4, dst.data()), kLiteRtStatusOk);
}

TEST(FakeExpertRecordSourceTest, DelaysReads) {
  const ExpertRecordLayout layout = Layout();
  FakeExpertRecordSource source(layout, /*seed=*/5);
  AlignedBuffer dst(layout.record_stride, layout.record_alignment);
  source.SetDelay(std::chrono::milliseconds(30));
  const auto start = std::chrono::steady_clock::now();
  ASSERT_EQ(source.ReadRecord(1, dst.data()), kLiteRtStatusOk);
  EXPECT_GE(std::chrono::steady_clock::now() - start,
            std::chrono::milliseconds(30));
  EXPECT_GE(source.counters().io_wait_us, 30000);
}

TEST(FakeExpertRecordSourceTest, BlocksReadsUntilReleased) {
  const ExpertRecordLayout layout = Layout();
  FakeExpertRecordSource source(layout, /*seed=*/5);
  AlignedBuffer a(layout.record_stride, layout.record_alignment);
  AlignedBuffer b(layout.record_stride, layout.record_alignment);
  source.BlockReads();
  std::atomic<int> done{0};
  std::thread first([&] {
    EXPECT_EQ(source.ReadRecord(1, a.data()), kLiteRtStatusOk);
    ++done;
  });
  std::thread second([&] {
    EXPECT_EQ(source.ReadRecord(2, b.data()), kLiteRtStatusOk);
    ++done;
  });
  ASSERT_TRUE(source.WaitForBlockedReads(2));
  EXPECT_EQ(done, 0);
  EXPECT_EQ(source.counters().reads, 0);
  // Nothing more arrives: waiting for a third read times out.
  EXPECT_FALSE(source.WaitForBlockedReads(3, std::chrono::milliseconds(20)));
  source.ReleaseReads();
  first.join();
  second.join();
  EXPECT_EQ(done, 2);
  EXPECT_EQ(source.counters().reads, 2);
  EXPECT_EQ(0,
            std::memcmp(a.data(), source.ExpectedRecord(1).data(), a.size()));
  EXPECT_EQ(0,
            std::memcmp(b.data(), source.ExpectedRecord(2).data(), b.size()));
  // Released: reads no longer block.
  EXPECT_EQ(source.ReadRecord(3, a.data()), kLiteRtStatusOk);
}

TEST(FakeExpertRecordSourceTest, AsyncWithoutExecutorCompletesInline) {
  const ExpertRecordLayout layout = Layout();
  FakeExpertRecordSource source(layout, /*seed=*/5);
  AlignedBuffer dst(layout.record_stride, layout.record_alignment);
  int calls = 0;
  LiteRtStatus status = kLiteRtStatusErrorUnknown;
  source.ReadRecordAsync(6, dst.data(), [&](LiteRtStatus s) {
    ++calls;
    status = s;
  });
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(status, kLiteRtStatusOk);
  EXPECT_EQ(
      0, std::memcmp(dst.data(), source.ExpectedRecord(6).data(), dst.size()));
  source.FailExpert(6);
  source.ReadRecordAsync(6, dst.data(), [&](LiteRtStatus s) {
    ++calls;
    status = s;
  });
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(status, kLiteRtStatusErrorFileIO);
  source.ReadRecordAsync(99, dst.data(), [&](LiteRtStatus s) {
    ++calls;
    status = s;
  });
  EXPECT_EQ(calls, 3);
  EXPECT_EQ(status, kLiteRtStatusErrorInvalidArgument);
}

TEST(FakeExpertRecordSourceTest, AsyncOnAnExecutor) {
  const ExpertRecordLayout layout = Layout();
  const int kReads = 200;
  std::vector<AlignedBuffer> buffers;
  for (int i = 0; i < kReads; ++i) {
    buffers.emplace_back(layout.record_stride, layout.record_alignment);
  }
  std::mutex mutex;
  std::vector<LiteRtStatus> statuses(kReads, kLiteRtStatusErrorUnknown);
  std::vector<int> calls(kReads, 0);
  FakeExpertRecordSource* source_pointer = nullptr;
  std::unique_ptr<FakeExpertRecordSource> source;
  const std::thread::id test_thread = std::this_thread::get_id();
  std::atomic<int> on_test_thread{0};
  {
    IoExecutor executor(4);
    source =
        std::make_unique<FakeExpertRecordSource>(layout, /*seed=*/5, &executor);
    source_pointer = source.get();
    source_pointer->FailExpert(4);
    for (int i = 0; i < kReads; ++i) {
      source_pointer->ReadRecordAsync(
          i % layout.num_experts, buffers[i].data(), [&, i](LiteRtStatus s) {
            if (std::this_thread::get_id() == test_thread) ++on_test_thread;
            std::lock_guard<std::mutex> lock(mutex);
            statuses[i] = s;
            ++calls[i];
          });
    }
  }
  // The executor is gone: every callback ran, exactly once, on its threads.
  EXPECT_EQ(on_test_thread, 0);
  for (int i = 0; i < kReads; ++i) {
    const uint32_t expert = i % layout.num_experts;
    ASSERT_EQ(calls[i], 1) << i;
    if (statuses[i] == kLiteRtStatusCancelled) {
      continue;  // The executor shut down before the read started.
    }
    if (expert == 4) {
      ASSERT_EQ(statuses[i], kLiteRtStatusErrorFileIO) << i;
    } else {
      ASSERT_EQ(statuses[i], kLiteRtStatusOk) << i;
      ASSERT_EQ(0, std::memcmp(buffers[i].data(),
                               source->ExpectedRecord(expert).data(),
                               layout.record_stride))
          << i;
    }
  }
}

TEST(FakeExpertRecordSourceTest, ShutdownCancelsPendingAsyncReads) {
  const ExpertRecordLayout layout = Layout();
  const int kReads = 20;
  std::vector<AlignedBuffer> buffers;
  for (int i = 0; i < kReads; ++i) {
    buffers.emplace_back(layout.record_stride, layout.record_alignment);
  }
  std::mutex mutex;
  std::vector<LiteRtStatus> statuses;
  std::unique_ptr<FakeExpertRecordSource> source;
  std::thread releaser;
  {
    IoExecutor executor(2);
    source =
        std::make_unique<FakeExpertRecordSource>(layout, /*seed=*/5, &executor);
    source->BlockReads();
    for (int i = 0; i < kReads; ++i) {
      source->ReadRecordAsync(i % layout.num_experts, buffers[i].data(),
                              [&](LiteRtStatus s) {
                                std::lock_guard<std::mutex> lock(mutex);
                                statuses.push_back(s);
                              });
    }
    // Two reads are in flight (blocked), eighteen are queued.
    ASSERT_TRUE(source->WaitForBlockedReads(2));
    releaser = std::thread([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      source->ReleaseReads();
    });
    // The executor is destroyed while the two are blocked.
  }
  releaser.join();
  ASSERT_EQ(statuses.size(), kReads);
  int ok = 0;
  int cancelled = 0;
  for (const LiteRtStatus status : statuses) {
    ok += status == kLiteRtStatusOk ? 1 : 0;
    cancelled += status == kLiteRtStatusCancelled ? 1 : 0;
  }
  EXPECT_EQ(ok, 2);
  EXPECT_EQ(cancelled, 18);
  // Only the two reads that started touched the source.
  EXPECT_EQ(source->read_log().size(), 2);
}

// The fake reads the start of a record as a file source does: the bytes that
// are asked for and nothing after them, with the same checks.
TEST(FakeExpertRecordSourceTest, ReadsPrefixesOfRecords) {
  // Records of 16 KiB with 4480 bytes of payload.
  const ExpertRecordLayout layout =
      ExpertRecordLayout::Canonical(12, 64, 128, 2, 1.5f, 16384);
  const uint32_t stride = layout.record_stride;
  const uint32_t aligned = layout.aligned_payload_bytes();
  ASSERT_EQ(stride, 16384);
  ASSERT_EQ(layout.payload_bytes(), 4480);
  ASSERT_EQ(aligned, 8192);
  FakeExpertRecordSource source(layout, /*seed=*/11);
  AlignedBuffer buffer(stride, layout.record_alignment);
  const auto tail_is = [&](uint32_t from, uint8_t value) {
    for (uint32_t i = from; i < stride; ++i) {
      if (buffer.data()[i] != value) return false;
    }
    return true;
  };

  for (const uint32_t bytes : {layout.payload_bytes(), aligned, stride}) {
    std::memset(buffer.data(), 0xCC, buffer.size());
    ASSERT_EQ(source.ReadRecordPrefix(5, buffer.data(), bytes, nullptr),
              kLiteRtStatusOk)
        << bytes;
    EXPECT_EQ(0, std::memcmp(buffer.data(), source.ExpectedRecord(5).data(),
                             bytes));
    EXPECT_TRUE(tail_is(bytes, 0xCC)) << bytes;
  }
  // The read of a record is the prefix that is all of it.
  ASSERT_EQ(source.ReadRecord(6, buffer.data()), kLiteRtStatusOk);
  EXPECT_THAT(source.read_log(), ElementsAre(5, 5, 5, 6));
  EXPECT_THAT(source.read_bytes_log(),
              ElementsAre(4480, aligned, stride, stride));
  EXPECT_EQ(source.counters().reads, 4);
  EXPECT_EQ(source.counters().bytes_read,
            uint64_t{4480} + aligned + stride + stride);

  // Less than the payload and more than the record are not prefixes.
  std::memset(buffer.data(), 0xCC, buffer.size());
  for (const uint32_t bytes : {0u, 4479u, stride + 1, stride + 4096}) {
    EXPECT_EQ(source.ReadRecordPrefix(5, buffer.data(), bytes, nullptr),
              kLiteRtStatusErrorInvalidArgument)
        << bytes;
  }
  // With direct I/O a prefix is a multiple of 4096 bytes.
  source.set_direct_io(true);
  EXPECT_EQ(source.ReadRecordPrefix(5, buffer.data(), 4480, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(source.ReadRecordPrefix(5, buffer.data(), aligned + 512, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_TRUE(tail_is(0, 0xCC));
  EXPECT_EQ(source.read_log().size(), 4);
  EXPECT_EQ(source.counters().read_errors, 0);
  ASSERT_EQ(source.ReadRecordPrefix(5, buffer.data(), aligned, nullptr),
            kLiteRtStatusOk);
  source.set_direct_io(false);

  // A read that stops short writes half of what was asked, and fails.
  source.ShortReadExpert(7);
  std::memset(buffer.data(), 0xCC, buffer.size());
  EXPECT_EQ(source.ReadRecordPrefix(7, buffer.data(), aligned, nullptr),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ(0, std::memcmp(buffer.data(), source.ExpectedRecord(7).data(),
                           aligned / 2));
  EXPECT_TRUE(tail_is(aligned / 2, 0xCC));
  source.ClearFaults();

  // On an executor, as ReadRecordAsync().
  std::atomic<int> calls{0};
  std::atomic<int> status{kLiteRtStatusErrorUnknown};
  std::memset(buffer.data(), 0xCC, buffer.size());
  {
    IoExecutor executor(1);
    FakeExpertRecordSource async(layout, /*seed=*/11, &executor);
    async.ReadRecordPrefixAsync(8, buffer.data(), aligned,
                                [&](LiteRtStatus s) {
                                  status = s;
                                  ++calls;
                                });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (calls.load() == 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_THAT(async.read_bytes_log(), ElementsAre(aligned));
  }
  EXPECT_EQ(calls.load(), 1);
  EXPECT_EQ(status.load(), kLiteRtStatusOk);
  EXPECT_EQ(0, std::memcmp(buffer.data(), source.ExpectedRecord(8).data(),
                           aligned));
  EXPECT_TRUE(tail_is(aligned, 0xCC));
}

TEST(FakeExpertRecordSourceTest, ReadsV2RecordsAndScaleTable) {
  const ExpertRecordLayout v1 = ExpertRecordLayout::Canonical(
      /*num_experts=*/12, /*ffw_dim=*/32, /*latent_dim=*/32, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f);
  const ExpertRecordLayout v2 = ExpertRecordLayout::CanonicalV2(
      /*num_experts=*/12, /*ffw_dim=*/32, /*latent_dim=*/32, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f);
  ASSERT_EQ(v2.scale_entry_bytes(), 128u);
  ASSERT_EQ(v2.weights_base_offset(), 4096u);

  // Format-1 source returns Unsupported on ReadScaleTable().
  FakeExpertRecordSource v1_src(v1, /*seed=*/77);
  AlignedBuffer table_buf(4096, 4096);
  EXPECT_EQ(v1_src.ReadScaleTable(0, table_buf.data(), 64),
            kLiteRtStatusErrorUnsupported);

  // Seed-generated v2 source carries the exact same codes and scales as v1.
  FakeExpertRecordSource v2_seed(v2, /*seed=*/77);
  ASSERT_EQ(v2_seed.ReadScaleTable(0, table_buf.data(),
                                   v2.weights_base_offset()),
            kLiteRtStatusOk);
  EXPECT_EQ(v2_seed.counters().reads, 0u);
  EXPECT_EQ(v2_seed.counters().bytes_read, v2.weights_base_offset());

  AlignedBuffer rec_buf(v2.record_stride, v2.record_alignment);
  for (uint32_t e = 0; e < v2.num_experts; ++e) {
    ASSERT_EQ(v2_seed.ReadRecord(e, rec_buf.data()), kLiteRtStatusOk);
    const std::vector<uint8_t> v1_rec =
        MakeSyntheticExpertRecord(v1, /*seed=*/77, e);
    EXPECT_EQ(std::memcmp(rec_buf.data() + v2.gate_packed_offset,
                          v1_rec.data() + v1.gate_packed_offset,
                          v2.gate_packed_bytes()),
              0);
    EXPECT_EQ(std::memcmp(rec_buf.data() + v2.down_packed_offset,
                          v1_rec.data() + v1.down_packed_offset,
                          v2.down_packed_bytes()),
              0);
    const uint8_t* scale_entry =
        table_buf.data() + size_t{e} * v2.scale_entry_bytes();
    EXPECT_EQ(std::memcmp(scale_entry + v2.gate_scale_offset,
                          v1_rec.data() + v1.gate_scale_offset,
                          v2.gate_scale_bytes()),
              0);
    EXPECT_EQ(std::memcmp(scale_entry + v2.down_scale_offset,
                          v1_rec.data() + v1.down_scale_offset,
                          v2.down_scale_bytes()),
              0);
  }

  // Bank-backed v2 source with NaN in scale table rejects unless disabled.
  std::vector<uint8_t> bank = MakeSyntheticExpertBank(v2, /*seed=*/77);
  StoreLittleEndian16(bank.data() + 2 * v2.scale_entry_bytes(), 0x7E00u);
  FakeExpertRecordSource v2_nan(v2, bank);
  EXPECT_EQ(v2_nan.ReadScaleTable(0, table_buf.data(), 4096),
            kLiteRtStatusErrorFileIO);
  v2_nan.set_validate_scales(false);
  EXPECT_EQ(v2_nan.ReadScaleTable(0, table_buf.data(), 4096), kLiteRtStatusOk);
  v2_nan.FailScaleTable();
  EXPECT_EQ(v2_nan.ReadScaleTable(0, table_buf.data(), 4096),
            kLiteRtStatusErrorFileIO);
}

// A bank that has a geometry and no layout of the windowed MoE op is served
// as a file source that was opened by geometry serves it.
TEST(FakeExpertRecordSourceTest, ServesABankByGeometry) {
  RecordGeometry geometry;
  geometry.base_offset = 8192;
  geometry.record_stride = 8192;
  geometry.num_records = 5;
  geometry.read_bytes = 4096;
  std::vector<uint8_t> bank(geometry.bank_bytes());
  for (size_t i = 0; i < bank.size(); ++i) {
    bank[i] = static_cast<uint8_t>(i / 4096 * 7 + i % 251);
  }
  FakeExpertRecordSource source(geometry, bank);
  EXPECT_EQ(source.geometry().base_offset, 8192u);
  EXPECT_EQ(source.geometry().num_records, 5u);
  EXPECT_EQ(source.layout().num_experts, 5u);
  EXPECT_EQ(source.layout().record_stride, 8192u);
  EXPECT_EQ(source.layout().ffw_dim, 0u);

  AlignedBuffer dst(8192, 4096);
  for (uint32_t r = 0; r < 5; ++r) {
    ASSERT_EQ(source.ReadRecord(r, dst.data()), kLiteRtStatusOk);
    EXPECT_EQ(0, std::memcmp(dst.data(), bank.data() + 8192 + r * 8192, 8192));
  }
  // A prefix of the content of a record, and no less.
  std::memset(dst.data(), 0xCC, dst.size());
  ASSERT_EQ(source.ReadRecordPrefix(4, dst.data(), 4096, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(0, std::memcmp(dst.data(), bank.data() + 8192 + 4 * 8192, 4096));
  EXPECT_EQ(dst.data()[4096], 0xCC);
  EXPECT_EQ(source.ReadRecordPrefix(4, dst.data(), 2048, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(source.ReadRecord(5, dst.data()),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(source.read_log(), ElementsAre(0, 1, 2, 3, 4, 4));

  // Region 0, and what fails a read of it.
  ASSERT_EQ(source.ReadRegionZero(4096, dst.data(), 4096), kLiteRtStatusOk);
  EXPECT_EQ(0, std::memcmp(dst.data(), bank.data() + 4096, 4096));
  EXPECT_EQ(source.ReadRegionZero(4096, dst.data(), 8192),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(source.ReadRegionZero(0, nullptr, 4096),
            kLiteRtStatusErrorInvalidArgument);
  source.set_direct_io(true);
  EXPECT_EQ(source.ReadRegionZero(128, dst.data(), 4096),
            kLiteRtStatusErrorInvalidArgument);
  source.set_direct_io(false);
  ASSERT_EQ(source.ReadRegionZero(128, dst.data(), 512), kLiteRtStatusOk);
  EXPECT_EQ(0, std::memcmp(dst.data(), bank.data() + 128, 512));
  source.FailScaleTable();
  EXPECT_EQ(source.ReadRegionZero(0, dst.data(), 4096),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ(source.ReadScaleTable(0, dst.data(), 4096),
            kLiteRtStatusErrorUnsupported);

  // A bank of the windowed MoE op that is generated has no region 0 to give;
  // one that was given as bytes has its table of scales there.
  FakeExpertRecordSource synthetic(Layout(3), /*seed=*/1);
  EXPECT_EQ(synthetic.ReadRegionZero(0, dst.data(), 0),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(synthetic.geometry().base_offset, 0u);
  EXPECT_EQ(synthetic.geometry().read_bytes, Layout(3).payload_bytes());
}

}  // namespace
}  // namespace weight_loader::streaming::stream_testing
