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

#include "weight_loader/streaming/async_expert_bank_reader.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif  // defined(_WIN32)

#include <algorithm>
#include <atomic>
#include <chrono>              // NOLINT(build/c++11)
#include <condition_variable>  // NOLINT(build/c++11)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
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
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {
namespace {

using stream_testing::AlignedBuffer;
using stream_testing::MakeSyntheticExpertBank;
using stream_testing::MakeSyntheticExpertRecord;
using stream_testing::MakeSyntheticExpertScaleTable;
using stream_testing::SyntheticRandom;
using stream_testing::WriteSyntheticExpertBankFile;

constexpr uint64_t kSeed = 20;

// E = 24 experts, one 4096-byte record each.
ExpertRecordLayout SmallLayout(uint32_t alignment = 4096,
                               uint32_t experts = 24) {
  return ExpertRecordLayout::Canonical(experts, 16, 8, 2, 1.5f, alignment);
}

// A bank with records of two blocks (8192 bytes).
ExpertRecordLayout TwoBlockLayout(uint32_t experts = 12) {
  const ExpertRecordLayout layout =
      ExpertRecordLayout::Canonical(experts, 64, 128, 2, 1.5f);
  EXPECT_EQ(layout.record_stride, 8192);
  return layout;
}

// A file that holds `leading` filler bytes, then the synthetic bank of
// `layout`, then `trailing` filler bytes.
struct BankFile {
  std::string path;
  ExpertRecordLayout layout;
  uint64_t offset = 0;

  // The range of the bank, by path.
  WeightFileRange range() const {
    WeightFileRange range;
    range.path = path.c_str();
    range.offset = offset;
    range.length = layout.bank_bytes();
    return range;
  }
};

BankFile WriteBank(const std::string& name, const ExpertRecordLayout& layout,
                   uint64_t leading = 0, uint64_t trailing = 0) {
  BankFile bank;
  bank.path = testing::TempDir() + "/" + name;
  bank.layout = layout;
  bank.offset = leading;
  EXPECT_TRUE(WriteSyntheticExpertBankFile(bank.path, layout, kSeed, leading,
                                           trailing));
  return bank;
}

// Cuts the file at `path` to `size` bytes.
void TruncateFile(const std::string& path, uint64_t size) {
#if defined(_WIN32)
  const HANDLE handle =
      CreateFileA(path.c_str(), GENERIC_WRITE,
                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  ASSERT_NE(handle, INVALID_HANDLE_VALUE);
  LARGE_INTEGER end;
  end.QuadPart = static_cast<LONGLONG>(size);
  ASSERT_TRUE(SetFilePointerEx(handle, end, nullptr, FILE_BEGIN));
  ASSERT_TRUE(SetEndOfFile(handle));
  CloseHandle(handle);
#else
  ASSERT_EQ(truncate(path.c_str(), static_cast<off_t>(size)), 0);
#endif
}

std::unique_ptr<ExpertRecordSource> OpenOrDie(
    const WeightFileRange& range, const ExpertRecordLayout& layout,
    const FileSourceOptions& options = {}) {
  auto source = OpenFileExpertRecordSource(range, layout, options);
  EXPECT_TRUE(source.HasValue());
  if (!source.HasValue()) {
    ADD_FAILURE() << source.Error().Message();
    return nullptr;
  }
  return std::move(*source);
}

LiteRtStatus OpenStatus(const WeightFileRange& range,
                        const ExpertRecordLayout& layout,
                        const FileSourceOptions& options = {}) {
  auto source = OpenFileExpertRecordSource(range, layout, options);
  return source.HasValue() ? kLiteRtStatusOk : source.Error().Status();
}

FileSourceOptions Mode(DirectIoMode mode) {
  FileSourceOptions options;
  options.direct_io = mode;
  return options;
}

// Reads every record of the bank and compares it with the generator's.
void ExpectEveryRecord(ExpertRecordSource& source,
                       const ExpertRecordLayout& layout) {
  AlignedBuffer buffer(layout.record_stride, layout.record_alignment);
  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    std::memset(buffer.data(), 0xCC, buffer.size());
    ASSERT_EQ(source.ReadRecord(e, buffer.data()), kLiteRtStatusOk) << e;
    ASSERT_EQ(0, std::memcmp(buffer.data(),
                             MakeSyntheticExpertRecord(layout, kSeed, e).data(),
                             layout.record_stride))
        << "record " << e;
  }
}

TEST(AsyncExpertBankReaderTest, ReadsEveryRecordOfASyntheticBank) {
  struct Case {
    const char* name;
    ExpertRecordLayout layout;
    uint64_t leading;
  };
  const Case cases[] = {
      {"reads_whole_file.bin", SmallLayout(), 0},
      {"reads_section.bin", SmallLayout(), 3 * 4096},
      {"reads_two_block.bin", TwoBlockLayout(), 4096},
      {"reads_int4.bin", ExpertRecordLayout::Canonical(7, 32, 16, 4, 8.0f),
       16384},
  };
  for (const Case& c : cases) {
    for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
      SCOPED_TRACE(testing::Message()
                   << c.name << " mode " << static_cast<int>(mode));
      const BankFile bank = WriteBank(c.name, c.layout, c.leading, 777);
      auto source = OpenOrDie(bank.range(), c.layout, Mode(mode));
      ASSERT_NE(source, nullptr);
      EXPECT_EQ(source->layout().record_stride, c.layout.record_stride);
      EXPECT_EQ(source->layout().num_experts, c.layout.num_experts);
      if (mode == DirectIoMode::kOff) {
        EXPECT_FALSE(source->direct_io());
      }
      ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*source, c.layout));
      // In another order, and each record twice.
      AlignedBuffer buffer(c.layout.record_stride, c.layout.record_alignment);
      for (uint32_t i = 0; i < 2 * c.layout.num_experts; ++i) {
        const uint32_t e =
            (c.layout.num_experts - 1 - i % c.layout.num_experts);
        ASSERT_EQ(source->ReadRecord(e, buffer.data()), kLiteRtStatusOk);
        ASSERT_EQ(
            0, std::memcmp(buffer.data(),
                           MakeSyntheticExpertRecord(c.layout, kSeed, e).data(),
                           c.layout.record_stride));
      }
      const StreamCounters counters = source->counters();
      EXPECT_EQ(counters.reads, 3 * c.layout.num_experts);
      EXPECT_EQ(counters.bytes_read,
                uint64_t{3} * c.layout.num_experts * c.layout.record_stride);
      EXPECT_EQ(counters.read_errors, 0);

      // Bad arguments read nothing.
      EXPECT_EQ(source->ReadRecord(c.layout.num_experts, buffer.data()),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source->ReadRecord(0xFFFFFFFFu, buffer.data()),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source->ReadRecord(0, nullptr),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source->counters().reads, counters.reads);
      EXPECT_EQ(source->counters().read_errors, 0);

      // Without an executor an asynchronous read completes at once, here.
      int calls = 0;
      LiteRtStatus status = kLiteRtStatusErrorUnknown;
      const std::thread::id self = std::this_thread::get_id();
      bool inline_call = false;
      source->ReadRecordAsync(1, buffer.data(), [&](LiteRtStatus s) {
        ++calls;
        status = s;
        inline_call = std::this_thread::get_id() == self;
      });
      EXPECT_EQ(calls, 1);
      EXPECT_TRUE(inline_call);
      EXPECT_EQ(status, kLiteRtStatusOk);
      EXPECT_EQ(
          0, std::memcmp(buffer.data(),
                         MakeSyntheticExpertRecord(c.layout, kSeed, 1).data(),
                         c.layout.record_stride));
    }
  }
}

// Direct I/O depends on the file system under the test's temporary directory.
// Where it is there, kAuto uses it and the records are right; where it is
// not, kAuto reads buffered and kRequired fails.
TEST(AsyncExpertBankReaderTest, UsesDirectIoWhereTheFileSystemHasIt) {
  const ExpertRecordLayout layout = TwoBlockLayout();
  const BankFile bank = WriteBank("direct_where_possible.bin", layout, 8192);
  auto required = OpenFileExpertRecordSource(bank.range(), layout,
                                             Mode(DirectIoMode::kRequired));
  auto automatic = OpenOrDie(bank.range(), layout, Mode(DirectIoMode::kAuto));
  ASSERT_NE(automatic, nullptr);
  EXPECT_EQ(automatic->direct_io(), required.HasValue());
  if (!required.HasValue()) {
    EXPECT_EQ(required.Error().Status(), kLiteRtStatusErrorFileIO);
    std::printf("No direct I/O in %s: buffered fallback checked.\n",
                testing::TempDir().c_str());
  } else {
    std::printf("Direct I/O in %s.\n", testing::TempDir().c_str());
    EXPECT_TRUE((*required)->direct_io());
    ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(**required, layout));
  }
  ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*automatic, layout));
}

TEST(AsyncExpertBankReaderTest, DirectIoFallsBackWhenOffsetIsMisaligned) {
  const ExpertRecordLayout layout = SmallLayout();
  for (const uint64_t leading : {1u, 100u, 512u, 4096u + 2048u, 65536u + 7u}) {
    SCOPED_TRACE(leading);
    const BankFile bank = WriteBank("misaligned.bin", layout, leading, 33);
    // The records are not at multiples of 4096 in the file: no direct I/O,
    // and the reads are still right.
    auto source = OpenOrDie(bank.range(), layout, Mode(DirectIoMode::kAuto));
    ASSERT_NE(source, nullptr);
    EXPECT_FALSE(source->direct_io());
    ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*source, layout));
    EXPECT_EQ(source->counters().read_errors, 0);
  }
}

TEST(AsyncExpertBankReaderTest, DirectIoRequiredFailsWhenUnavailable) {
  const ExpertRecordLayout layout = SmallLayout();
  // A bank whose records are not at multiples of 4096 cannot be read with
  // direct I/O on any file system.
  for (const uint64_t leading : {1u, 100u, 512u, 4096u + 2048u}) {
    SCOPED_TRACE(leading);
    const BankFile bank = WriteBank("required.bin", layout, leading);
    auto source = OpenFileExpertRecordSource(bank.range(), layout,
                                             Mode(DirectIoMode::kRequired));
    ASSERT_FALSE(source.HasValue());
    EXPECT_EQ(source.Error().Status(), kLiteRtStatusErrorFileIO);
    // The same bank opens when direct I/O is only preferred, or off.
    EXPECT_EQ(OpenStatus(bank.range(), layout, Mode(DirectIoMode::kAuto)),
              kLiteRtStatusOk);
    EXPECT_EQ(OpenStatus(bank.range(), layout, Mode(DirectIoMode::kOff)),
              kLiteRtStatusOk);
  }
  // With an aligned bank kRequired either opens with direct I/O or fails:
  // it never hands out a source that reads buffered.
  const BankFile aligned = WriteBank("required_aligned.bin", layout, 4096);
  auto source = OpenFileExpertRecordSource(aligned.range(), layout,
                                           Mode(DirectIoMode::kRequired));
  if (source.HasValue()) {
    EXPECT_TRUE((*source)->direct_io());
  } else {
    EXPECT_EQ(source.Error().Status(), kLiteRtStatusErrorFileIO);
  }
}

TEST(AsyncExpertBankReaderTest, TruncatedFileFailsAtOpen) {
  const ExpertRecordLayout layout = SmallLayout();
  const uint64_t kLeading = 8192;
  const uint64_t end = kLeading + layout.bank_bytes();
  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    // One byte short, half of the last record, only the first record, only
    // the filler, nothing at all.
    for (const uint64_t size :
         {end - 1, end - 2048, kLeading + 4096, kLeading, uint64_t{0}}) {
      SCOPED_TRACE(size);
      const BankFile bank = WriteBank("truncated.bin", layout, kLeading);
      ASSERT_NO_FATAL_FAILURE(TruncateFile(bank.path, size));
      auto source =
          OpenFileExpertRecordSource(bank.range(), layout, Mode(mode));
      ASSERT_FALSE(source.HasValue());
      EXPECT_EQ(source.Error().Status(), kLiteRtStatusErrorFileIO);
    }
    // A file that ends exactly where the bank ends is whole.
    const BankFile exact = WriteBank("exact.bin", layout, kLeading);
    EXPECT_EQ(OpenStatus(exact.range(), layout, Mode(mode)), kLiteRtStatusOk);
  }

  const BankFile bank = WriteBank("open_errors.bin", layout, kLeading, 4096);
  // A file that is not there.
  const std::string missing = testing::TempDir() + "/no_such_bank.bin";
  WeightFileRange missing_range = bank.range();
  missing_range.path = missing.c_str();
  EXPECT_EQ(OpenStatus(missing_range, layout), kLiteRtStatusErrorFileIO);
  // A range that names no file.
  WeightFileRange nameless = bank.range();
  nameless.path = "";
  EXPECT_EQ(OpenStatus(nameless, layout), kLiteRtStatusErrorInvalidArgument);
  // A range that is not E * record_stride bytes.
  for (const uint64_t length :
       {uint64_t{0}, layout.bank_bytes() - 1, layout.bank_bytes() + 1,
        layout.bank_bytes() - 4096, layout.bank_bytes() + 4096}) {
    WeightFileRange wrong = bank.range();
    wrong.length = length;
    EXPECT_EQ(OpenStatus(wrong, layout), kLiteRtStatusErrorInvalidArgument)
        << length;
  }
  // A layout that is not valid.
  ExpertRecordLayout bad_alignment = layout;
  bad_alignment.record_alignment = 12288;
  bad_alignment.record_stride = 12288;
  WeightFileRange range = bank.range();
  range.length = bad_alignment.bank_bytes();
  EXPECT_EQ(OpenStatus(range, bad_alignment),
            kLiteRtStatusErrorInvalidArgument);
  ExpertRecordLayout overlapping = layout;
  overlapping.down_packed_offset = 1;
  EXPECT_EQ(OpenStatus(bank.range(), overlapping),
            kLiteRtStatusErrorInvalidArgument);
  // A bank that would end beyond the last 64-bit offset.
  WeightFileRange wrapping = bank.range();
  wrapping.offset = ~uint64_t{0} - 4095;
  EXPECT_EQ(OpenStatus(wrapping, layout), kLiteRtStatusErrorInvalidArgument);
  // The bank itself opens.
  EXPECT_EQ(OpenStatus(bank.range(), layout), kLiteRtStatusOk);
}

TEST(AsyncExpertBankReaderTest, ShortReadFailsTheRead) {
  const ExpertRecordLayout layout = TwoBlockLayout();
  const uint64_t kLeading = 4096;
  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    // The file is cut after it was opened: in the middle of a block of
    // record 5, at the block boundary inside record 5, at its start.
    for (const uint64_t cut :
         {uint64_t{100}, uint64_t{4096}, uint64_t{4196}, uint64_t{0}}) {
      SCOPED_TRACE(testing::Message()
                   << "mode " << static_cast<int>(mode) << " cut " << cut);
      const BankFile bank = WriteBank("short_read.bin", layout, kLeading);
      auto source = OpenOrDie(bank.range(), layout, Mode(mode));
      ASSERT_NE(source, nullptr);
      ASSERT_NO_FATAL_FAILURE(TruncateFile(
          bank.path, kLeading + 5 * uint64_t{layout.record_stride} + cut));

      AlignedBuffer buffer(layout.record_stride, layout.record_alignment);
      // Records before the cut still read.
      for (const uint32_t e : {0u, 4u}) {
        ASSERT_EQ(source->ReadRecord(e, buffer.data()), kLiteRtStatusOk) << e;
        ASSERT_EQ(
            0, std::memcmp(buffer.data(),
                           MakeSyntheticExpertRecord(layout, kSeed, e).data(),
                           layout.record_stride));
      }
      // The record that is cut short is an error, not a partial success; so
      // are the records after it.
      for (const uint32_t e : {5u, 6u, 11u}) {
        EXPECT_EQ(source->ReadRecord(e, buffer.data()),
                  kLiteRtStatusErrorFileIO)
            << e;
      }
      const StreamCounters counters = source->counters();
      EXPECT_EQ(counters.reads, 2);
      EXPECT_EQ(counters.read_errors, 3);
      EXPECT_EQ(counters.bytes_read, 2u * layout.record_stride);
      // The asynchronous read reports the same.
      LiteRtStatus status = kLiteRtStatusOk;
      source->ReadRecordAsync(5, buffer.data(),
                              [&](LiteRtStatus s) { status = s; });
      EXPECT_EQ(status, kLiteRtStatusErrorFileIO);
      // And the source keeps working for what is left.
      EXPECT_EQ(source->ReadRecord(3, buffer.data()), kLiteRtStatusOk);
    }
  }
}

TEST(AsyncExpertBankReaderTest, NonFiniteScaleIsRejected) {
  const ExpertRecordLayout layout = SmallLayout();
  std::vector<uint8_t> bytes = MakeSyntheticExpertBank(layout, kSeed);
  const auto record = [&](uint32_t e) {
    return bytes.data() + size_t{e} * layout.record_stride;
  };
  // +infinity in a gate scale, a NaN in the last down scale, -infinity in the
  // first gate scale, a NaN with only its lowest mantissa bit.
  StoreLittleEndian16(record(3) + layout.gate_scale_offset + 2 * 1, 0x7C00);
  StoreLittleEndian16(
      record(5) + layout.down_scale_offset + 2 * (layout.latent_dim - 1),
      0x7E01);
  StoreLittleEndian16(record(7) + layout.gate_scale_offset, 0xFC00);
  StoreLittleEndian16(record(9) + layout.down_scale_offset, 0x7C01);
  // The largest finite scale, zero and a subnormal are finite.
  StoreLittleEndian16(record(11) + layout.gate_scale_offset, 0x7BFF);
  StoreLittleEndian16(record(11) + layout.gate_scale_offset + 2, 0x0000);
  StoreLittleEndian16(record(11) + layout.down_scale_offset, 0x8001);
  // Bytes that look like infinities outside the scale fields do not matter.
  std::memset(record(13) + layout.gate_packed_offset, 0x7C,
              layout.gate_packed_bytes());
  std::memset(record(13) + layout.payload_bytes(), 0xFF,
              layout.record_stride - layout.payload_bytes());

  const std::string path = testing::TempDir() + "/non_finite.bin";
  std::FILE* file = std::fopen(path.c_str(), "wb");
  ASSERT_NE(file, nullptr);
  ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file), bytes.size());
  ASSERT_EQ(std::fclose(file), 0);
  WeightFileRange range;
  range.path = path.c_str();
  range.length = bytes.size();

  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    auto source = OpenOrDie(range, layout, Mode(mode));
    ASSERT_NE(source, nullptr);
    AlignedBuffer buffer(layout.record_stride, layout.record_alignment);
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      const bool bad = e == 3 || e == 5 || e == 7 || e == 9;
      EXPECT_EQ(source->ReadRecord(e, buffer.data()),
                bad ? kLiteRtStatusErrorFileIO : kLiteRtStatusOk)
          << e;
      if (!bad) {
        EXPECT_EQ(0,
                  std::memcmp(buffer.data(), record(e), layout.record_stride))
            << e;
      }
    }
    EXPECT_EQ(source->counters().read_errors, 4);
    EXPECT_EQ(source->counters().reads, layout.num_experts - 4);

    // Without validation the records are handed out as they are.
    FileSourceOptions unchecked = Mode(mode);
    unchecked.validate_scales = false;
    auto raw = OpenOrDie(range, layout, unchecked);
    ASSERT_NE(raw, nullptr);
    for (const uint32_t e : {3u, 5u, 7u, 9u}) {
      ASSERT_EQ(raw->ReadRecord(e, buffer.data()), kLiteRtStatusOk) << e;
      EXPECT_EQ(0, std::memcmp(buffer.data(), record(e), layout.record_stride));
    }
  }
}

TEST(AsyncExpertBankReaderTest, ConcurrentReadsAreCorrect) {
  constexpr int kThreads = 8;
  constexpr int kReadsPerThread = 1300;  // 10400 reads per mode
  const ExpertRecordLayout layout = SmallLayout(4096, 64);
  const BankFile bank = WriteBank("concurrent.bin", layout, 4096);
  const std::vector<uint8_t> expected = MakeSyntheticExpertBank(layout, kSeed);
  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    auto source = OpenOrDie(bank.range(), layout, Mode(mode));
    ASSERT_NE(source, nullptr);
    std::vector<int> failures(kThreads, 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        AlignedBuffer buffer(layout.record_stride, layout.record_alignment);
        SyntheticRandom random(1000 + t);
        for (int i = 0; i < kReadsPerThread; ++i) {
          const uint32_t e =
              static_cast<uint32_t>(random.Next() % layout.num_experts);
          if (source->ReadRecord(e, buffer.data()) != kLiteRtStatusOk ||
              std::memcmp(buffer.data(),
                          expected.data() + size_t{e} * layout.record_stride,
                          layout.record_stride) != 0) {
            ++failures[t];
          }
        }
      });
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    for (int t = 0; t < kThreads; ++t) {
      EXPECT_EQ(failures[t], 0) << "thread " << t;
    }
    const StreamCounters counters = source->counters();
    EXPECT_EQ(counters.reads, kThreads * kReadsPerThread);
    EXPECT_GE(counters.reads, 10000);
    EXPECT_EQ(counters.bytes_read,
              uint64_t{kThreads} * kReadsPerThread * layout.record_stride);
    EXPECT_EQ(counters.read_errors, 0);
  }

  // The same through an executor: many asynchronous reads in flight.
  IoExecutor executor(kThreads);
  FileSourceOptions options;
  options.executor = &executor;
  auto source = OpenOrDie(bank.range(), layout, options);
  ASSERT_NE(source, nullptr);
  constexpr int kAsyncReads = 512;
  std::vector<AlignedBuffer> buffers;
  for (int i = 0; i < kAsyncReads; ++i) {
    buffers.emplace_back(layout.record_stride, layout.record_alignment);
  }
  std::mutex mutex;
  std::condition_variable all_done;
  int done = 0;
  int bad = 0;
  for (int i = 0; i < kAsyncReads; ++i) {
    const uint32_t e = static_cast<uint32_t>((i * 37) % layout.num_experts);
    source->ReadRecordAsync(e, buffers[i].data(), [&, i, e](LiteRtStatus s) {
      const bool ok =
          s == kLiteRtStatusOk &&
          std::memcmp(buffers[i].data(),
                      expected.data() + size_t{e} * layout.record_stride,
                      layout.record_stride) == 0;
      std::lock_guard<std::mutex> lock(mutex);
      bad += ok ? 0 : 1;
      if (++done == kAsyncReads) {
        all_done.notify_all();
      }
    });
  }
  {
    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(all_done.wait_for(lock, std::chrono::seconds(120),
                                  [&] { return done == kAsyncReads; }));
  }
  EXPECT_EQ(bad, 0);
  EXPECT_EQ(source->counters().reads, kAsyncReads);
}

TEST(AsyncExpertBankReaderTest, ShutdownCompletesEveryPendingCallback) {
  const ExpertRecordLayout layout = SmallLayout();
  const BankFile bank = WriteBank("shutdown.bin", layout, 4096);
  constexpr int kReads = 100;
  std::vector<AlignedBuffer> buffers;
  for (int i = 0; i < kReads; ++i) {
    buffers.emplace_back(layout.record_stride, layout.record_alignment);
  }
  std::mutex mutex;
  std::condition_variable changed;
  bool gate_open = false;
  int at_gate = 0;
  std::vector<int> calls(kReads, 0);
  std::vector<LiteRtStatus> statuses(kReads, kLiteRtStatusErrorUnknown);
  std::vector<std::thread::id> callers(kReads);
  std::unique_ptr<ExpertRecordSource> source;
  std::thread opener;
  const std::thread::id test_thread = std::this_thread::get_id();
  {
    IoExecutor executor(2);
    FileSourceOptions options;
    options.executor = &executor;
    source = OpenOrDie(bank.range(), layout, options);
    ASSERT_NE(source, nullptr);
    // Both threads of the executor are held at a gate, so that every read
    // below is still queued when the executor shuts down.
    for (int i = 0; i < 2; ++i) {
      executor.Submit([&](bool) {
        std::unique_lock<std::mutex> lock(mutex);
        ++at_gate;
        changed.notify_all();
        changed.wait(lock, [&] { return gate_open; });
      });
    }
    {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] { return at_gate == 2; });
    }
    for (int i = 0; i < kReads; ++i) {
      source->ReadRecordAsync(i % layout.num_experts, buffers[i].data(),
                              [&, i](LiteRtStatus s) {
                                std::lock_guard<std::mutex> lock(mutex);
                                ++calls[i];
                                statuses[i] = s;
                                callers[i] = std::this_thread::get_id();
                              });
    }
    opener = std::thread([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      std::lock_guard<std::mutex> lock(mutex);
      gate_open = true;
      changed.notify_all();
    });
    // The executor is destroyed here, with one hundred reads pending.
  }
  opener.join();
  // Every callback ran, exactly once, on an executor thread, and reported
  // the cancellation; no read was started.
  for (int i = 0; i < kReads; ++i) {
    ASSERT_EQ(calls[i], 1) << i;
    EXPECT_EQ(statuses[i], kLiteRtStatusCancelled) << i;
    EXPECT_NE(callers[i], test_thread) << i;
  }
  EXPECT_EQ(source->counters().reads, 0);
  EXPECT_EQ(source->counters().read_errors, 0);

  // Reads that are in flight when the executor shuts down complete as well:
  // with the record, or cancelled, but never not at all.
  std::fill(calls.begin(), calls.end(), 0);
  {
    IoExecutor executor(4);
    FileSourceOptions options;
    options.executor = &executor;
    auto racing = OpenOrDie(bank.range(), layout, options);
    ASSERT_NE(racing, nullptr);
    for (int i = 0; i < kReads; ++i) {
      racing->ReadRecordAsync(i % layout.num_experts, buffers[i].data(),
                              [&, i](LiteRtStatus s) {
                                std::lock_guard<std::mutex> lock(mutex);
                                ++calls[i];
                                statuses[i] = s;
                              });
    }
    // `racing` outlives the executor: its callbacks run before it goes.
    std::unique_ptr<ExpertRecordSource> keep = std::move(racing);
    source = std::move(keep);
  }
  for (int i = 0; i < kReads; ++i) {
    ASSERT_EQ(calls[i], 1) << i;
    if (statuses[i] == kLiteRtStatusOk) {
      EXPECT_EQ(0, std::memcmp(buffers[i].data(),
                               MakeSyntheticExpertRecord(layout, kSeed,
                                                         i % layout.num_experts)
                                   .data(),
                               layout.record_stride))
          << i;
    } else {
      EXPECT_EQ(statuses[i], kLiteRtStatusCancelled) << i;
    }
  }
}

TEST(AsyncExpertBankReaderTest, HonorsRecordAlignment) {
  for (const uint32_t alignment : {4096u, 16384u, 65536u}) {
    for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
      SCOPED_TRACE(testing::Message()
                   << alignment << " mode " << static_cast<int>(mode));
      const ExpertRecordLayout layout = SmallLayout(alignment, 6);
      ASSERT_EQ(layout.record_alignment, alignment);
      ASSERT_EQ(layout.record_stride, alignment);
      const BankFile bank = WriteBank("alignment.bin", layout, alignment);
      auto source = OpenOrDie(bank.range(), layout, Mode(mode));
      ASSERT_NE(source, nullptr);

      AlignedBuffer buffer(3 * size_t{alignment}, alignment);
      std::memset(buffer.data(), 0xCC, buffer.size());
      // Destinations that are not multiples of the record alignment are
      // rejected, also when they are multiples of 4096.
      std::vector<size_t> misaligned = {1, 512, 2048};
      if (alignment > 4096) {
        misaligned.push_back(4096);
        misaligned.push_back(alignment / 2);
        misaligned.push_back(alignment + 4096);
      }
      for (const size_t shift : misaligned) {
        EXPECT_EQ(source->ReadRecord(2, buffer.data() + shift),
                  kLiteRtStatusErrorInvalidArgument)
            << shift;
      }
      EXPECT_EQ(source->ReadRecord(2, nullptr),
                kLiteRtStatusErrorInvalidArgument);
      // Nothing was read, and nothing was written.
      EXPECT_EQ(source->counters().reads, 0);
      EXPECT_EQ(source->counters().read_errors, 0);
      for (size_t i = 0; i < buffer.size(); ++i) {
        ASSERT_EQ(buffer.data()[i], 0xCC) << i;
      }
      // Aligned destinations read the record.
      for (const size_t slot : {0u, 1u, 2u}) {
        uint8_t* dst = buffer.data() + slot * alignment;
        ASSERT_EQ(source->ReadRecord(static_cast<uint32_t>(slot + 3), dst),
                  kLiteRtStatusOk);
        ASSERT_EQ(
            0, std::memcmp(dst,
                           MakeSyntheticExpertRecord(
                               layout, kSeed, static_cast<uint32_t>(slot + 3))
                               .data(),
                           layout.record_stride));
      }
      EXPECT_EQ(source->counters().reads, 3);
      // An asynchronous read checks the destination the same way.
      LiteRtStatus status = kLiteRtStatusOk;
      source->ReadRecordAsync(1, buffer.data() + 2048,
                              [&](LiteRtStatus s) { status = s; });
      EXPECT_EQ(status, kLiteRtStatusErrorInvalidArgument);
    }
  }
}

// Every record read of a bank is one read call to the operating system, and
// none of them comes back short.
TEST(AsyncExpertBankReaderTest, CountsOneSyscallPerRecordRead) {
  struct Case {
    const char* name;
    ExpertRecordLayout layout;
  };
  const Case cases[] = {
      {"syscalls_one_block.bin", SmallLayout()},
      {"syscalls_two_blocks.bin", TwoBlockLayout()},
  };
  for (const Case& c : cases) {
    const ExpertRecordLayout& layout = c.layout;
    const BankFile bank = WriteBank(c.name, layout, 8192, 100);
    for (const DirectIoMode mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
      SCOPED_TRACE(testing::Message()
                   << c.name << " mode " << static_cast<int>(mode));
      // Read on the calling thread.
      auto source = OpenOrDie(bank.range(), layout, Mode(mode));
      ASSERT_NE(source, nullptr);
      // Opening the file, with the read that it may try, is not counted.
      EXPECT_EQ(source->counters().os_read_syscalls, 0);
      EXPECT_EQ(source->counters().short_reads, 0);
      ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*source, layout));
      StreamCounters counters = source->counters();
      EXPECT_EQ(counters.reads, layout.num_experts);
      EXPECT_EQ(counters.os_read_syscalls, counters.reads);
      EXPECT_EQ(counters.short_reads, 0);
      EXPECT_EQ(counters.read_errors, 0);
      // A read that is refused reaches no file.
      AlignedBuffer buffer(layout.record_stride, layout.record_alignment);
      EXPECT_EQ(source->ReadRecord(layout.num_experts, buffer.data()),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source->ReadRecord(0, nullptr),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source->counters().os_read_syscalls, layout.num_experts);

      // Read on an executor, several records at a time.
      IoExecutor executor(3);
      FileSourceOptions options = Mode(mode);
      options.executor = &executor;
      auto async_source = OpenOrDie(bank.range(), layout, options);
      ASSERT_NE(async_source, nullptr);
      std::vector<AlignedBuffer> buffers;
      for (uint32_t e = 0; e < layout.num_experts; ++e) {
        buffers.emplace_back(layout.record_stride, layout.record_alignment);
      }
      std::mutex mutex;
      std::condition_variable all_done;
      uint32_t done = 0;
      uint32_t failed = 0;
      for (uint32_t e = 0; e < layout.num_experts; ++e) {
        async_source->ReadRecordAsync(e, buffers[e].data(),
                                      [&](LiteRtStatus s) {
                                        std::lock_guard<std::mutex> lock(mutex);
                                        failed += s == kLiteRtStatusOk ? 0 : 1;
                                        if (++done == layout.num_experts) {
                                          all_done.notify_all();
                                        }
                                      });
      }
      {
        std::unique_lock<std::mutex> lock(mutex);
        ASSERT_TRUE(all_done.wait_for(lock, std::chrono::seconds(120), [&] {
          return done == layout.num_experts;
        }));
      }
      EXPECT_EQ(failed, 0);
      for (uint32_t e = 0; e < layout.num_experts; ++e) {
        ASSERT_EQ(
            0, std::memcmp(buffers[e].data(),
                           MakeSyntheticExpertRecord(layout, kSeed, e).data(),
                           layout.record_stride))
            << "record " << e;
      }
      counters = async_source->counters();
      EXPECT_EQ(counters.reads, layout.num_experts);
      EXPECT_EQ(counters.os_read_syscalls, counters.reads);
      EXPECT_EQ(counters.short_reads, 0);
      EXPECT_EQ(counters.read_errors, 0);
    }
  }
}

// Writes down what a source reports of the reads that it follows.
class RecordingReadObserver : public ReadObserver {
 public:
  void OnStorageReadBegin() override { Note('R'); }
  void OnStorageReadEnd(const OsReadStats& stats,
                        LiteRtStatus status) override {
    Note('r');
    stats_ = stats;
    storage_status_ = status;
  }
  void OnValidateScalesBegin() override { Note('V'); }
  void OnValidateScalesEnd(bool finite) override {
    Note('v');
    finite_ = finite;
  }

  // The calls in their order: R and r around the read from storage, V and v
  // around the check of the scales.
  const std::string& phases() const { return phases_; }
  // Whether every call came from `thread`.
  bool AllOn(std::thread::id thread) const {
    for (const std::thread::id caller : callers_) {
      if (caller != thread) {
        return false;
      }
    }
    return true;
  }
  const OsReadStats& stats() const { return stats_; }
  LiteRtStatus storage_status() const { return storage_status_; }
  bool finite() const { return finite_; }

 private:
  void Note(char phase) {
    phases_.push_back(phase);
    callers_.push_back(std::this_thread::get_id());
  }

  std::string phases_;
  std::vector<std::thread::id> callers_;
  OsReadStats stats_;
  LiteRtStatus storage_status_ = kLiteRtStatusErrorUnknown;
  bool finite_ = false;
};

// A source that has nothing to report of its reads: it keeps the
// ReadRecordObserved() of ExpertRecordSource.
class SilentSource : public ExpertRecordSource {
 public:
  explicit SilentSource(const ExpertRecordLayout& layout) : layout_(layout) {}

  const ExpertRecordLayout& layout() const override { return layout_; }
  bool direct_io() const override { return false; }
  LiteRtStatus ReadRecord(uint32_t expert, void* dst) override {
    last_expert_ = expert;
    last_dst_ = dst;
    return kLiteRtStatusErrorFileIO;
  }
  void ReadRecordAsync(uint32_t expert, void* dst,
                       std::function<void(LiteRtStatus)> done) override {
    done(ReadRecord(expert, dst));
  }
  StreamCounters counters() const override { return StreamCounters(); }

  uint32_t last_expert() const { return last_expert_; }
  const void* last_dst() const { return last_dst_; }

 private:
  const ExpertRecordLayout layout_;
  uint32_t last_expert_ = 0;
  const void* last_dst_ = nullptr;
};

TEST(AsyncExpertBankReaderTest, ObserverSeesEachPhaseOnce) {
  const ExpertRecordLayout layout = TwoBlockLayout();
  std::vector<uint8_t> bytes = MakeSyntheticExpertBank(layout, kSeed);
  // Record 4 has a scale that is not finite.
  StoreLittleEndian16(bytes.data() + size_t{4} * layout.record_stride +
                          layout.gate_scale_offset,
                      0x7C00);
  const std::string path = testing::TempDir() + "/observed.bin";
  std::FILE* file = std::fopen(path.c_str(), "wb");
  ASSERT_NE(file, nullptr);
  ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file), bytes.size());
  ASSERT_EQ(std::fclose(file), 0);
  WeightFileRange range;
  range.path = path.c_str();
  range.length = bytes.size();
  const auto record = [&](uint32_t e) {
    return bytes.data() + size_t{e} * layout.record_stride;
  };
  const std::thread::id self = std::this_thread::get_id();
  AlignedBuffer buffer(layout.record_stride, layout.record_alignment);

  for (const DirectIoMode mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto source = OpenOrDie(range, layout, Mode(mode));
    ASSERT_NE(source, nullptr);

    // A record that is read and checked: both phases, once each, in order,
    // on the thread that reads.
    {
      RecordingReadObserver observer;
      std::memset(buffer.data(), 0xCC, buffer.size());
      ASSERT_EQ(source->ReadRecordObserved(2, buffer.data(), &observer),
                kLiteRtStatusOk);
      EXPECT_EQ(0, std::memcmp(buffer.data(), record(2), layout.record_stride));
      EXPECT_EQ(observer.phases(), "RrVv");
      EXPECT_TRUE(observer.AllOn(self));
      EXPECT_EQ(observer.storage_status(), kLiteRtStatusOk);
      EXPECT_EQ(observer.stats().syscalls, 1);
      EXPECT_EQ(observer.stats().short_reads, 0);
      EXPECT_TRUE(observer.finite());
      // What the observer was told is what the source counted.
      const StreamCounters counters = source->counters();
      EXPECT_EQ(counters.reads, 1);
      EXPECT_EQ(counters.os_read_syscalls, 1);
      EXPECT_EQ(counters.short_reads, 0);
    }
    // On another thread the calls come from that thread.
    {
      RecordingReadObserver observer;
      LiteRtStatus status = kLiteRtStatusErrorUnknown;
      std::thread::id reader_id;
      std::thread reader([&] {
        reader_id = std::this_thread::get_id();
        status = source->ReadRecordObserved(3, buffer.data(), &observer);
      });
      reader.join();
      EXPECT_EQ(status, kLiteRtStatusOk);
      EXPECT_EQ(observer.phases(), "RrVv");
      EXPECT_TRUE(observer.AllOn(reader_id));
      EXPECT_FALSE(observer.AllOn(self));
    }
    // A scale that is not finite: the storage read was fine, the check says
    // no, and the caller has no record.
    {
      RecordingReadObserver observer;
      EXPECT_EQ(source->ReadRecordObserved(4, buffer.data(), &observer),
                kLiteRtStatusErrorFileIO);
      EXPECT_EQ(observer.phases(), "RrVv");
      EXPECT_EQ(observer.storage_status(), kLiteRtStatusOk);
      EXPECT_EQ(observer.stats().syscalls, 1);
      EXPECT_FALSE(observer.finite());
      const StreamCounters counters = source->counters();
      EXPECT_EQ(counters.reads, 2);
      EXPECT_EQ(counters.read_errors, 1);
      // The failed read reached the file: its call counts.
      EXPECT_EQ(counters.os_read_syscalls, 3);
    }
    // A read that is refused reports nothing.
    {
      RecordingReadObserver observer;
      EXPECT_EQ(source->ReadRecordObserved(layout.num_experts, buffer.data(),
                                           &observer),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source->ReadRecordObserved(0, nullptr, &observer),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(observer.phases(), "");
      EXPECT_EQ(source->counters().os_read_syscalls, 3);
    }
    // Without an observer it is ReadRecord().
    {
      std::memset(buffer.data(), 0xCC, buffer.size());
      ASSERT_EQ(source->ReadRecordObserved(5, buffer.data(), nullptr),
                kLiteRtStatusOk);
      EXPECT_EQ(0, std::memcmp(buffer.data(), record(5), layout.record_stride));
      EXPECT_EQ(source->ReadRecordObserved(4, buffer.data(), nullptr),
                kLiteRtStatusErrorFileIO);
      const StreamCounters counters = source->counters();
      EXPECT_EQ(counters.reads, 3);
      EXPECT_EQ(counters.read_errors, 2);
      EXPECT_EQ(counters.os_read_syscalls, 5);
      EXPECT_EQ(counters.bytes_read, 3u * layout.record_stride);
    }

    // A source that does not check scales has no such phase, whatever the
    // record holds.
    FileSourceOptions unchecked = Mode(mode);
    unchecked.validate_scales = false;
    auto raw = OpenOrDie(range, layout, unchecked);
    ASSERT_NE(raw, nullptr);
    for (const uint32_t e : {2u, 4u}) {
      RecordingReadObserver observer;
      ASSERT_EQ(raw->ReadRecordObserved(e, buffer.data(), &observer),
                kLiteRtStatusOk);
      EXPECT_EQ(0, std::memcmp(buffer.data(), record(e), layout.record_stride));
      EXPECT_EQ(observer.phases(), "Rr");
      EXPECT_EQ(observer.storage_status(), kLiteRtStatusOk);
      EXPECT_EQ(observer.stats().syscalls, 1);
    }

    // A storage read that fails: the file is cut after it was opened, at the
    // start of record 6. No check of scales follows.
    auto cut = OpenOrDie(range, layout, Mode(mode));
    ASSERT_NE(cut, nullptr);
    ASSERT_NO_FATAL_FAILURE(
        TruncateFile(path, uint64_t{6} * layout.record_stride));
    {
      RecordingReadObserver observer;
      EXPECT_EQ(cut->ReadRecordObserved(7, buffer.data(), &observer),
                kLiteRtStatusErrorFileIO);
      EXPECT_EQ(observer.phases(), "Rr");
      EXPECT_TRUE(observer.AllOn(self));
      EXPECT_EQ(observer.storage_status(), kLiteRtStatusErrorFileIO);
      EXPECT_EQ(observer.stats().syscalls, 1);
      EXPECT_EQ(observer.stats().short_reads, 0);
      const StreamCounters counters = cut->counters();
      EXPECT_EQ(counters.reads, 0);
      EXPECT_EQ(counters.read_errors, 1);
      EXPECT_EQ(counters.os_read_syscalls, 1);
    }
    // The file is whole again for the other mode.
    file = std::fopen(path.c_str(), "wb");
    ASSERT_NE(file, nullptr);
    ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file), bytes.size());
    ASSERT_EQ(std::fclose(file), 0);
  }

  // A source that reports nothing reads as ReadRecord() and calls nothing.
  SilentSource silent(layout);
  RecordingReadObserver observer;
  EXPECT_EQ(silent.ReadRecordObserved(9, buffer.data(), &observer),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ(silent.last_expert(), 9);
  EXPECT_EQ(silent.last_dst(), static_cast<const void*>(buffer.data()));
  EXPECT_EQ(observer.phases(), "");
}

// Records of four blocks whose payload ends in the second one: 2 * 2048
// bytes of codes and 384 of scales.
ExpertRecordLayout FourBlockLayout(uint32_t experts = 12) {
  const ExpertRecordLayout layout =
      ExpertRecordLayout::Canonical(experts, 64, 128, 2, 1.5f, 16384);
  EXPECT_EQ(layout.record_stride, 16384);
  EXPECT_EQ(layout.payload_bytes(), 4480);
  EXPECT_EQ(layout.aligned_payload_bytes(), 8192);
  return layout;
}

// Whether the `size` bytes at `data` are all `value`.
bool AllBytesAre(const uint8_t* data, size_t size, uint8_t value) {
  for (size_t i = 0; i < size; ++i) {
    if (data[i] != value) {
      return false;
    }
  }
  return true;
}

// A consumer that needs the fields of a record and not its padding reads the
// start of the record: the bytes that it asks for, from where the record is,
// and nothing of what follows them.
TEST(AsyncExpertBankReaderTest, ReadRecordPrefixReadsTheStartOfTheRecord) {
  const ExpertRecordLayout layout = FourBlockLayout();
  const uint32_t stride = layout.record_stride;
  const uint32_t aligned = layout.aligned_payload_bytes();
  // The bank ends with the file: the last record has nothing after it.
  const BankFile bank = WriteBank("prefix.bin", layout, /*leading=*/16384);
  AlignedBuffer buffer(stride, layout.record_alignment);
  const auto record = [&](uint32_t e) {
    return MakeSyntheticExpertRecord(layout, kSeed, e);
  };

  for (const DirectIoMode mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
    auto source = OpenOrDie(bank.range(), layout, Mode(mode));
    ASSERT_NE(source, nullptr);
    const bool direct = source->direct_io();
    SCOPED_TRACE(direct ? "direct" : "buffered");

    // The aligned payload of every record, the last one of the bank too.
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      std::memset(buffer.data(), 0xCC, buffer.size());
      ASSERT_EQ(source->ReadRecordPrefix(e, buffer.data(), aligned, nullptr),
                kLiteRtStatusOk)
          << e;
      ASSERT_EQ(0, std::memcmp(buffer.data(), record(e).data(), aligned)) << e;
      ASSERT_TRUE(AllBytesAre(buffer.data() + aligned, stride - aligned, 0xCC))
          << e;
    }
    StreamCounters counters = source->counters();
    EXPECT_EQ(counters.reads, layout.num_experts);
    EXPECT_EQ(counters.bytes_read, uint64_t{layout.num_experts} * aligned);
    EXPECT_EQ(counters.read_errors, 0);
    EXPECT_EQ(counters.os_read_syscalls, layout.num_experts);

    // Any multiple of the block from there to the record, which is the read
    // of the record.
    for (const uint32_t bytes : {aligned + 4096, stride}) {
      std::memset(buffer.data(), 0xCC, buffer.size());
      ASSERT_EQ(source->ReadRecordPrefix(7, buffer.data(), bytes, nullptr),
                kLiteRtStatusOk)
          << bytes;
      EXPECT_EQ(0, std::memcmp(buffer.data(), record(7).data(), bytes));
      EXPECT_TRUE(AllBytesAre(buffer.data() + bytes, stride - bytes, 0xCC));
    }
    EXPECT_EQ(source->counters().bytes_read,
              counters.bytes_read + aligned + 4096 + stride);
    counters = source->counters();

    // A length that is no multiple of the block: buffered reads take it, a
    // direct read cannot, and then nothing is read.
    for (const uint32_t bytes :
         {layout.payload_bytes(), layout.payload_bytes() + 1, aligned - 1,
          aligned + 512}) {
      std::memset(buffer.data(), 0xCC, buffer.size());
      const LiteRtStatus status =
          source->ReadRecordPrefix(3, buffer.data(), bytes, nullptr);
      if (direct) {
        EXPECT_EQ(status, kLiteRtStatusErrorInvalidArgument) << bytes;
        EXPECT_TRUE(AllBytesAre(buffer.data(), stride, 0xCC)) << bytes;
      } else {
        EXPECT_EQ(status, kLiteRtStatusOk) << bytes;
        EXPECT_EQ(0, std::memcmp(buffer.data(), record(3).data(), bytes));
        EXPECT_TRUE(AllBytesAre(buffer.data() + bytes, stride - bytes, 0xCC))
            << bytes;
        counters.reads += 1;
        counters.bytes_read += bytes;
      }
    }
    EXPECT_EQ(source->counters().reads, counters.reads);
    EXPECT_EQ(source->counters().bytes_read, counters.bytes_read);

    // Less than the payload is not the fields of a record, and more than the
    // record is not a record: nothing is read, whatever the file.
    std::memset(buffer.data(), 0xCC, buffer.size());
    for (const uint32_t bytes :
         {0u, 4096u, layout.payload_bytes() - 1, stride + 1, stride + 4096,
          0xFFFFF000u}) {
      EXPECT_EQ(source->ReadRecordPrefix(3, buffer.data(), bytes, nullptr),
                kLiteRtStatusErrorInvalidArgument)
          << bytes;
    }
    // The other arguments are those of ReadRecord().
    EXPECT_EQ(source->ReadRecordPrefix(layout.num_experts, buffer.data(),
                                       aligned, nullptr),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(source->ReadRecordPrefix(0, nullptr, aligned, nullptr),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(source->ReadRecordPrefix(0, buffer.data() + 4096, aligned,
                                       nullptr),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_TRUE(AllBytesAre(buffer.data(), stride, 0xCC));
    EXPECT_EQ(source->counters().reads, counters.reads);
    EXPECT_EQ(source->counters().bytes_read, counters.bytes_read);
    EXPECT_EQ(source->counters().read_errors, 0);
    EXPECT_EQ(source->counters().os_read_syscalls, counters.reads);

    // The phases of a prefix are those of a record: one read from storage
    // and one check of the scales, which are part of the payload.
    RecordingReadObserver observer;
    ASSERT_EQ(source->ReadRecordPrefix(5, buffer.data(), aligned, &observer),
              kLiteRtStatusOk);
    EXPECT_EQ(observer.phases(), "RrVv");
    EXPECT_EQ(observer.storage_status(), kLiteRtStatusOk);
    EXPECT_EQ(observer.stats().syscalls, 1);
    EXPECT_TRUE(observer.finite());

    // Without an executor an asynchronous read completes at once, here.
    int calls = 0;
    LiteRtStatus async_status = kLiteRtStatusErrorUnknown;
    std::memset(buffer.data(), 0xCC, buffer.size());
    source->ReadRecordPrefixAsync(9, buffer.data(), aligned,
                                  [&](LiteRtStatus s) {
                                    ++calls;
                                    async_status = s;
                                  });
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(async_status, kLiteRtStatusOk);
    EXPECT_EQ(0, std::memcmp(buffer.data(), record(9).data(), aligned));
    EXPECT_TRUE(AllBytesAre(buffer.data() + aligned, stride - aligned, 0xCC));
    source->ReadRecordPrefixAsync(9, buffer.data(), stride + 1,
                                  [&](LiteRtStatus s) {
                                    ++calls;
                                    async_status = s;
                                  });
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(async_status, kLiteRtStatusErrorInvalidArgument);
  }
}

// The reads of prefixes on an executor, many at once, each into its own
// buffer: every one completes once, with the start of its record.
TEST(AsyncExpertBankReaderTest, ReadRecordPrefixAsyncRunsOnTheExecutor) {
  const ExpertRecordLayout layout = FourBlockLayout(/*experts=*/32);
  const uint32_t stride = layout.record_stride;
  const uint32_t aligned = layout.aligned_payload_bytes();
  const BankFile bank = WriteBank("prefix_async.bin", layout);
  const std::thread::id self = std::this_thread::get_id();

  for (const DirectIoMode mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
    SCOPED_TRACE(static_cast<int>(mode));
    std::vector<AlignedBuffer> buffers;
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      buffers.emplace_back(stride, layout.record_alignment);
      std::memset(buffers.back().data(), 0xCC, stride);
    }
    std::mutex mutex;
    std::condition_variable done_cv;
    std::vector<int> calls(layout.num_experts, 0);
    std::vector<LiteRtStatus> statuses(layout.num_experts,
                                       kLiteRtStatusErrorUnknown);
    int inline_calls = 0;
    uint32_t completed = 0;
    {
      IoExecutor executor(4);
      FileSourceOptions options = Mode(mode);
      options.executor = &executor;
      auto source = OpenOrDie(bank.range(), layout, options);
      ASSERT_NE(source, nullptr);
      for (uint32_t e = 0; e < layout.num_experts; ++e) {
        source->ReadRecordPrefixAsync(
            e, buffers[e].data(), aligned, [&, e](LiteRtStatus status) {
              std::lock_guard<std::mutex> lock(mutex);
              ++calls[e];
              statuses[e] = status;
              inline_calls += std::this_thread::get_id() == self ? 1 : 0;
              ++completed;
              done_cv.notify_all();
            });
      }
      std::unique_lock<std::mutex> lock(mutex);
      ASSERT_TRUE(done_cv.wait_for(lock, std::chrono::seconds(30), [&] {
        return completed == layout.num_experts;
      }));
      lock.unlock();
      const StreamCounters counters = source->counters();
      EXPECT_EQ(counters.reads, layout.num_experts);
      EXPECT_EQ(counters.bytes_read, uint64_t{layout.num_experts} * aligned);
    }
    EXPECT_EQ(inline_calls, 0);
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      EXPECT_EQ(calls[e], 1) << e;
      EXPECT_EQ(statuses[e], kLiteRtStatusOk) << e;
      EXPECT_EQ(0, std::memcmp(buffers[e].data(),
                               MakeSyntheticExpertRecord(layout, kSeed, e)
                                   .data(),
                               aligned))
          << e;
      EXPECT_TRUE(
          AllBytesAre(buffers[e].data() + aligned, stride - aligned, 0xCC))
          << e;
    }
  }
}

// A scale that is not finite fails the read of a prefix as it fails the read
// of the record: the scales are in the payload, and are checked.
TEST(AsyncExpertBankReaderTest, ReadRecordPrefixChecksTheScales) {
  const ExpertRecordLayout layout = FourBlockLayout();
  const uint32_t aligned = layout.aligned_payload_bytes();
  std::vector<uint8_t> bytes = MakeSyntheticExpertBank(layout, kSeed);
  const auto record = [&](uint32_t e) {
    return bytes.data() + size_t{e} * layout.record_stride;
  };
  // A NaN in the last down scale of record 4, the last bytes of its payload.
  StoreLittleEndian16(
      record(4) + layout.down_scale_offset + 2 * (layout.latent_dim - 1),
      0x7E01);
  // What looks like one in the padding of record 6 does not matter, read or
  // not.
  std::memset(record(6) + layout.payload_bytes(), 0xFF,
              layout.record_stride - layout.payload_bytes());
  const std::string path = testing::TempDir() + "/prefix_non_finite.bin";
  std::FILE* file = std::fopen(path.c_str(), "wb");
  ASSERT_NE(file, nullptr);
  ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file), bytes.size());
  ASSERT_EQ(std::fclose(file), 0);
  WeightFileRange range;
  range.path = path.c_str();
  range.length = bytes.size();

  AlignedBuffer buffer(layout.record_stride, layout.record_alignment);
  for (const DirectIoMode mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
    auto source = OpenOrDie(range, layout, Mode(mode));
    ASSERT_NE(source, nullptr);
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      RecordingReadObserver observer;
      EXPECT_EQ(source->ReadRecordPrefix(e, buffer.data(), aligned, &observer),
                e == 4 ? kLiteRtStatusErrorFileIO : kLiteRtStatusOk)
          << e;
      EXPECT_EQ(observer.phases(), "RrVv") << e;
      EXPECT_EQ(observer.finite(), e != 4) << e;
      if (e != 4) {
        EXPECT_EQ(0, std::memcmp(buffer.data(), record(e), aligned)) << e;
      }
    }
    EXPECT_EQ(source->counters().read_errors, 1);
    EXPECT_EQ(source->counters().reads, layout.num_experts - 1);
    // Without the check the record is handed out as it is.
    FileSourceOptions unchecked = Mode(mode);
    unchecked.validate_scales = false;
    auto raw = OpenOrDie(range, layout, unchecked);
    ASSERT_NE(raw, nullptr);
    ASSERT_EQ(raw->ReadRecordPrefix(4, buffer.data(), aligned, nullptr),
              kLiteRtStatusOk);
    EXPECT_EQ(0, std::memcmp(buffer.data(), record(4), aligned));
  }
}

// A source that knows nothing of prefixes reads the record: the two calls
// fall back to the reads that every source has.
TEST(AsyncExpertBankReaderTest, ReadRecordPrefixDefaultsToTheRecord) {
  const ExpertRecordLayout layout = FourBlockLayout();
  AlignedBuffer buffer(layout.record_stride, layout.record_alignment);
  SilentSource silent(layout);
  RecordingReadObserver observer;
  EXPECT_EQ(silent.ReadRecordPrefix(9, buffer.data(),
                                    layout.aligned_payload_bytes(), &observer),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ(silent.last_expert(), 9);
  EXPECT_EQ(silent.last_dst(), static_cast<const void*>(buffer.data()));
  EXPECT_EQ(observer.phases(), "");
  int calls = 0;
  silent.ReadRecordPrefixAsync(11, buffer.data(),
                               layout.aligned_payload_bytes(),
                               [&](LiteRtStatus status) {
                                 ++calls;
                                 EXPECT_EQ(status, kLiteRtStatusErrorFileIO);
                               });
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(silent.last_expert(), 11);
}

#if !defined(_WIN32)

TEST(AsyncExpertBankReaderTest, LeavesCallersDescriptorUntouched) {
  const ExpertRecordLayout layout = TwoBlockLayout();
  const BankFile bank = WriteBank("callers_fd.bin", layout, 8192, 100);
  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    SCOPED_TRACE(static_cast<int>(mode));
    // The descriptor that a weight loader hands out, with a position and
    // flags of its own.
    const int fd = open(bank.path.c_str(), O_RDONLY);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(lseek(fd, 7, SEEK_SET), 7);
    const int flags = fcntl(fd, F_GETFL);
    const int descriptor_flags = fcntl(fd, F_GETFD);
    ASSERT_NE(flags, -1);

    WeightFileRange range;
    range.fd = fd;  // A descriptor only: no path.
    range.offset = bank.offset;
    range.length = layout.bank_bytes();
    {
      auto source = OpenOrDie(range, layout, Mode(mode));
      ASSERT_NE(source, nullptr);
      ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*source, layout));
      // Opening and reading left the caller's descriptor as it was: the same
      // position, the same status flags (no O_DIRECT put on it), the same
      // descriptor flags.
      EXPECT_EQ(lseek(fd, 0, SEEK_CUR), 7);
      EXPECT_EQ(fcntl(fd, F_GETFL), flags);
      EXPECT_EQ(fcntl(fd, F_GETFD), descriptor_flags);
    }
    // Destroying the source did not close it either.
    char byte = 0;
    EXPECT_EQ(read(fd, &byte, 1), 1);
    EXPECT_EQ(static_cast<uint8_t>(byte),
              stream_testing::kSyntheticBankFillByte);
    EXPECT_EQ(lseek(fd, 0, SEEK_CUR), 8);
    EXPECT_EQ(close(fd), 0);
  }

  // The source does not depend on the caller's descriptor after it is opened:
  // the caller may close it.
  const int fd = open(bank.path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  WeightFileRange range;
  range.fd = fd;
  range.offset = bank.offset;
  range.length = layout.bank_bytes();
  auto source = OpenOrDie(range, layout);
  ASSERT_NE(source, nullptr);
  ASSERT_EQ(close(fd), 0);
  ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*source, layout));
}

#else  // defined(_WIN32)

TEST(AsyncExpertBankReaderTest, LeavesCallersDescriptorUntouched) {
  const ExpertRecordLayout layout = TwoBlockLayout();
  const BankFile bank = WriteBank("callers_handle.bin", layout, 8192, 100);
  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    // The handle that a weight loader hands out, with a file pointer of its
    // own.
    const HANDLE handle =
        CreateFileA(bank.path.c_str(), GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    ASSERT_NE(handle, INVALID_HANDLE_VALUE);
    LARGE_INTEGER seven;
    seven.QuadPart = 7;
    ASSERT_TRUE(SetFilePointerEx(handle, seven, nullptr, FILE_BEGIN));

    WeightFileRange range;
    range.os_file_handle = handle;  // A handle only: no path.
    range.offset = bank.offset;
    range.length = layout.bank_bytes();
    {
      auto source = OpenOrDie(range, layout, Mode(mode));
      ASSERT_NE(source, nullptr);
      ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*source, layout));
      LARGE_INTEGER zero;
      zero.QuadPart = 0;
      LARGE_INTEGER position;
      position.QuadPart = -1;
      ASSERT_TRUE(SetFilePointerEx(handle, zero, &position, FILE_CURRENT));
      EXPECT_EQ(position.QuadPart, 7);
    }
    // Destroying the source did not close the handle.
    char byte = 0;
    DWORD read = 0;
    EXPECT_TRUE(ReadFile(handle, &byte, 1, &read, nullptr));
    EXPECT_EQ(read, 1);
    EXPECT_TRUE(CloseHandle(handle));
  }
}

#endif  // !defined(_WIN32)

TEST(AsyncExpertBankReaderTest, ReadsV2BankWeightRecordsAndScaleTable) {
  // E = 20, F = 64, L = 64, 2-bit: scale_entry_bytes = 256,
  // scale_table_bytes = 5120, weights_base_offset = 8192 (two 4 KiB blocks,
  // second block contains 1024 B of scales + 3072 B of padding).
  const ExpertRecordLayout v2 =
      ExpertRecordLayout::CanonicalV2(/*num_experts=*/20, /*ffw_dim=*/64,
                                      /*latent_dim=*/64, /*weight_bits=*/2,
                                      /*zero_point_offset=*/1.5f);
  ASSERT_EQ(v2.scale_table_bytes(), 5120u);
  ASSERT_EQ(v2.weights_base_offset(), 8192u);
  const std::vector<uint8_t> expected_table =
      MakeSyntheticExpertScaleTable(v2, kSeed);
  ASSERT_EQ(expected_table.size(), 8192u);

  // Put NaN bytes into the padding after scale_table_bytes(): readers must not
  // inspect padding.
  std::vector<uint8_t> bank_bytes = MakeSyntheticExpertBank(v2, kSeed);
  for (uint64_t off = v2.scale_table_bytes(); off < v2.weights_base_offset();
       off += 2) {
    StoreLittleEndian16(bank_bytes.data() + off, 0x7E01u);
  }
  const std::string path = testing::TempDir() + "/v2_bank_read.bin";
  std::FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr);
  const std::vector<uint8_t> leading(4096,
                                     stream_testing::kSyntheticBankFillByte);
  ASSERT_EQ(std::fwrite(leading.data(), 1, leading.size(), f), leading.size());
  ASSERT_EQ(std::fwrite(bank_bytes.data(), 1, bank_bytes.size(), f),
            bank_bytes.size());
  ASSERT_EQ(std::fclose(f), 0);

  WeightFileRange range;
  range.path = path.c_str();
  range.offset = 4096;
  range.length = v2.bank_bytes();

  for (DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    SCOPED_TRACE(mode == DirectIoMode::kAuto ? "auto" : "buffered");
    auto source = OpenOrDie(range, v2, Mode(mode));
    ASSERT_NE(source, nullptr);

    // Whole region 0 read + chunked 4 KiB reads.
    AlignedBuffer whole(v2.weights_base_offset(), 4096);
    ASSERT_EQ(source->ReadScaleTable(0, whole.data(), whole.size()),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(whole.data(), expected_table.data(),
                          v2.scale_table_bytes()),
              0);
    // Scale-table read counts bytes_read, not record reads.
    StreamCounters c = source->counters();
    EXPECT_EQ(c.reads, 0u);
    EXPECT_EQ(c.bytes_read, v2.weights_base_offset());

    AlignedBuffer chunk(4096, 4096);
    ASSERT_EQ(source->ReadScaleTable(0, chunk.data(), 4096), kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(chunk.data(), expected_table.data(), 4096), 0);
    ASSERT_EQ(source->ReadScaleTable(4096, chunk.data(), 4096),
              kLiteRtStatusOk);
    EXPECT_EQ(std::memcmp(chunk.data(), expected_table.data() + 4096,
                          v2.scale_table_bytes() - 4096),
              0);

    // Every weight record matches.
    ASSERT_NO_FATAL_FAILURE(ExpectEveryRecord(*source, v2));
    c = source->counters();
    EXPECT_EQ(c.reads, v2.num_experts);
    EXPECT_EQ(c.bytes_read,
              2 * v2.weights_base_offset() +
                  uint64_t{v2.num_experts} * v2.record_stride);
    EXPECT_EQ(c.read_errors, 0u);
  }
}

TEST(AsyncExpertBankReaderTest, V2ScaleTableRejectsNonFiniteScales) {
  const ExpertRecordLayout v2 =
      ExpertRecordLayout::CanonicalV2(/*num_experts=*/20, /*ffw_dim=*/64,
                                      /*latent_dim=*/64, /*weight_bits=*/2,
                                      /*zero_point_offset=*/1.5f);
  std::vector<uint8_t> bank_bytes = MakeSyntheticExpertBank(v2, kSeed);
  // Corrupt the last binary16 scale in the table (in the second 4 KiB chunk).
  StoreLittleEndian16(bank_bytes.data() + v2.scale_table_bytes() - 2, 0x7E00u);
  // Also fill expert 0's weight record with 0xFF bytes: v2 record reads must
  // NOT inspect weight records for binary16 NaN patterns.
  std::memset(bank_bytes.data() + v2.record_offset(0), 0xFF, v2.record_stride);

  const std::string path = testing::TempDir() + "/v2_bank_nan.bin";
  std::FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr);
  ASSERT_EQ(std::fwrite(bank_bytes.data(), 1, bank_bytes.size(), f),
            bank_bytes.size());
  ASSERT_EQ(std::fclose(f), 0);

  WeightFileRange range;
  range.path = path.c_str();
  range.offset = 0;
  range.length = v2.bank_bytes();

  auto checked = OpenOrDie(range, v2, Mode(DirectIoMode::kAuto));
  ASSERT_NE(checked, nullptr);
  AlignedBuffer chunk(4096, 4096);
  EXPECT_EQ(checked->ReadScaleTable(0, chunk.data(), 4096), kLiteRtStatusOk);
  EXPECT_EQ(checked->ReadScaleTable(4096, chunk.data(), 4096),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ(checked->counters().read_errors, 1u);
  // Weight record 0 filled with 0xFF still reads cleanly under v2.
  AlignedBuffer rec(v2.record_stride, v2.record_alignment);
  EXPECT_EQ(checked->ReadRecord(0, rec.data()), kLiteRtStatusOk);

  // validate_scales = false accepts the NaN scale.
  FileSourceOptions unchecked_opts;
  unchecked_opts.direct_io = DirectIoMode::kAuto;
  unchecked_opts.validate_scales = false;
  auto unchecked = OpenOrDie(range, v2, unchecked_opts);
  ASSERT_NE(unchecked, nullptr);
  EXPECT_EQ(unchecked->ReadScaleTable(4096, chunk.data(), 4096),
            kLiteRtStatusOk);

  // Buffered odd-offset read on all-finite 0x007C table must not misalign into
  // a false 0x7C00 (+inf) failure.
  std::vector<uint8_t> tricky = MakeSyntheticExpertBank(v2, kSeed);
  for (uint64_t off = 0; off < v2.scale_table_bytes(); off += 2) {
    StoreLittleEndian16(tricky.data() + off, 0x007Cu);
  }
  const std::string tricky_path = testing::TempDir() + "/v2_bank_odd.bin";
  f = std::fopen(tricky_path.c_str(), "wb");
  ASSERT_NE(f, nullptr);
  ASSERT_EQ(std::fwrite(tricky.data(), 1, tricky.size(), f), tricky.size());
  ASSERT_EQ(std::fclose(f), 0);
  WeightFileRange tricky_range = range;
  tricky_range.path = tricky_path.c_str();
  auto buffered = OpenOrDie(tricky_range, v2, Mode(DirectIoMode::kOff));
  ASSERT_NE(buffered, nullptr);
  std::vector<uint8_t> small_buf(64, 0);
  EXPECT_EQ(buffered->ReadScaleTable(0, small_buf.data(), 32), kLiteRtStatusOk);
  EXPECT_EQ(buffered->ReadScaleTable(1, small_buf.data(), 32), kLiteRtStatusOk);
}

TEST(AsyncExpertBankReaderTest, V2ScaleTableArgumentChecksAndV1Unsupported) {
  const BankFile v1_file = WriteBank("v1_scale_unsupported.bin", SmallLayout());
  auto v1_src = OpenOrDie(v1_file.range(), v1_file.layout,
                          Mode(DirectIoMode::kOff));
  ASSERT_NE(v1_src, nullptr);
  std::vector<uint8_t> buf(4096, 0);
  EXPECT_EQ(v1_src->ReadScaleTable(0, buf.data(), 64),
            kLiteRtStatusErrorUnsupported);

  const ExpertRecordLayout v2 =
      ExpertRecordLayout::CanonicalV2(/*num_experts=*/8, /*ffw_dim=*/32,
                                      /*latent_dim=*/32, /*weight_bits=*/2,
                                      /*zero_point_offset=*/1.5f);
  const BankFile v2_file = WriteBank("v2_scale_args.bin", v2);
  auto v2_src = OpenOrDie(v2_file.range(), v2, Mode(DirectIoMode::kAuto));
  ASSERT_NE(v2_src, nullptr);
  EXPECT_EQ(v2_src->ReadScaleTable(0, nullptr, 0), kLiteRtStatusOk);
  EXPECT_EQ(v2_src->ReadScaleTable(0, nullptr, 4096),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(v2_src->ReadScaleTable(v2.weights_base_offset() + 1, buf.data(), 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(v2_src->ReadScaleTable(0, buf.data(), v2.weights_base_offset() + 1),
            kLiteRtStatusErrorInvalidArgument);
  if (v2_src->direct_io()) {
    AlignedBuffer aligned_buf(4096, 4096);
    EXPECT_EQ(v2_src->ReadScaleTable(0, aligned_buf.data(), 512),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(v2_src->ReadScaleTable(512, aligned_buf.data(), 512),
              kLiteRtStatusErrorInvalidArgument);
  }
}

// A bank that has a geometry and no layout of the windowed MoE op: a header
// region, then records of arbitrary bytes.
struct GeometryBank {
  std::string path;
  RecordGeometry geometry;
  uint64_t offset = 0;
  std::vector<uint8_t> bytes;  // The bank, without what precedes it.

  WeightFileRange range() const {
    WeightFileRange range;
    range.path = path.c_str();
    range.offset = offset;
    range.length = geometry.bank_bytes();
    return range;
  }
};

GeometryBank WriteGeometryBank(const std::string& name, uint32_t records,
                               uint64_t base_offset, uint32_t stride,
                               uint32_t read_bytes, uint64_t leading = 0,
                               uint32_t alignment = 4096) {
  GeometryBank bank;
  bank.path = testing::TempDir() + "/" + name;
  bank.geometry.base_offset = base_offset;
  bank.geometry.record_stride = stride;
  bank.geometry.record_alignment = alignment;
  bank.geometry.num_records = records;
  bank.geometry.read_bytes = read_bytes;
  bank.offset = leading;
  bank.bytes.resize(bank.geometry.bank_bytes());
  SyntheticRandom random(kSeed + records);
  for (uint8_t& byte : bank.bytes) {
    byte = static_cast<uint8_t>(random.Next());
  }
  std::FILE* file = std::fopen(bank.path.c_str(), "wb");
  EXPECT_NE(file, nullptr);
  if (file != nullptr) {
    const std::vector<uint8_t> filler(leading, 0x5A);
    EXPECT_EQ(std::fwrite(filler.data(), 1, filler.size(), file),
              filler.size());
    EXPECT_EQ(std::fwrite(bank.bytes.data(), 1, bank.bytes.size(), file),
              bank.bytes.size());
    EXPECT_EQ(std::fclose(file), 0);
  }
  return bank;
}

// A source opened by geometry reads the records after region 0 as they are,
// whole or a prefix, and region 0 itself.
TEST(AsyncExpertBankReaderTest, GeometrySourceReadsRecordsAfterRegionZero) {
  for (const DirectIoMode mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
    for (const uint64_t leading : {uint64_t{0}, uint64_t{8192}}) {
      const GeometryBank bank = WriteGeometryBank(
          "geometry_bank.bin", /*records=*/9, /*base_offset=*/8192,
          /*stride=*/12288, /*read_bytes=*/8192, leading);
      auto opened =
          OpenFileRecordSource(bank.range(), bank.geometry, Mode(mode));
      ASSERT_TRUE(opened.HasValue()) << opened.Error().Message();
      ExpertRecordSource& source = **opened;

      // It says its geometry, and a layout that stands for it and no more.
      const RecordGeometry geometry = source.geometry();
      EXPECT_EQ(geometry.base_offset, 8192u);
      EXPECT_EQ(geometry.record_stride, 12288u);
      EXPECT_EQ(geometry.num_records, 9u);
      EXPECT_EQ(geometry.read_bytes, 8192u);
      EXPECT_EQ(source.layout().num_experts, 9u);
      EXPECT_EQ(source.layout().record_stride, 12288u);
      EXPECT_EQ(source.layout().ffw_dim, 0u);

      AlignedBuffer buffer(12288, 4096);
      for (uint32_t r = 0; r < 9; ++r) {
        std::memset(buffer.data(), 0xCC, buffer.size());
        ASSERT_EQ(source.ReadRecord(r, buffer.data()), kLiteRtStatusOk) << r;
        ASSERT_EQ(0, std::memcmp(buffer.data(),
                                 bank.bytes.data() + 8192 + r * 12288, 12288))
            << "record " << r;
        // A prefix: the bytes that carry content, and nothing beyond them.
        std::memset(buffer.data(), 0xCC, buffer.size());
        ASSERT_EQ(source.ReadRecordPrefix(r, buffer.data(), 8192, nullptr),
                  kLiteRtStatusOk);
        ASSERT_EQ(0, std::memcmp(buffer.data(),
                                 bank.bytes.data() + 8192 + r * 12288, 8192));
        for (size_t i = 8192; i < 12288; ++i) {
          ASSERT_EQ(buffer.data()[i], 0xCC) << i;
        }
      }
      // Less than the content of a record, more than a record, a record that
      // is not there, and memory that is not aligned.
      EXPECT_EQ(source.ReadRecordPrefix(0, buffer.data(), 4096, nullptr),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source.ReadRecordPrefix(0, buffer.data(), 16384, nullptr),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source.ReadRecord(9, buffer.data()),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source.ReadRecord(0, buffer.data() + 512),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source.ReadRecord(0, nullptr),
                kLiteRtStatusErrorInvalidArgument);

      // Region 0, in blocks (what direct I/O can read).
      AlignedBuffer region(8192, 4096);
      ASSERT_EQ(source.ReadRegionZero(0, region.data(), 8192), kLiteRtStatusOk);
      EXPECT_EQ(0, std::memcmp(region.data(), bank.bytes.data(), 8192));
      ASSERT_EQ(source.ReadRegionZero(4096, region.data(), 4096),
                kLiteRtStatusOk);
      EXPECT_EQ(0, std::memcmp(region.data(), bank.bytes.data() + 4096, 4096));
      EXPECT_EQ(source.ReadRegionZero(0, region.data(), 0), kLiteRtStatusOk);
      // Not beyond it, and not into nothing.
      EXPECT_EQ(source.ReadRegionZero(4096, region.data(), 8192),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source.ReadRegionZero(8193, region.data(), 0),
                kLiteRtStatusErrorInvalidArgument);
      EXPECT_EQ(source.ReadRegionZero(0, nullptr, 4096),
                kLiteRtStatusErrorInvalidArgument);
      // It has no table of scales of the windowed MoE op.
      EXPECT_EQ(source.ReadScaleTable(0, region.data(), 4096),
                kLiteRtStatusErrorUnsupported);

      // 9 records, 9 prefixes: the reads of region 0 count as bytes only.
      const StreamCounters counters = source.counters();
      EXPECT_EQ(counters.reads, 18u);
      EXPECT_EQ(counters.bytes_read,
                9u * 12288 + 9u * 8192 + 8192 + 4096);
      EXPECT_EQ(counters.read_errors, 0u);
    }
  }
}

// What a record holds is not checked: bytes that would be scales that are not
// finite in a bank of the windowed MoE op are read as they are.
TEST(AsyncExpertBankReaderTest, GeometrySourceDoesNotInterpretRecords) {
  GeometryBank bank = WriteGeometryBank("geometry_raw.bin", /*records=*/3,
                                        /*base_offset=*/0, /*stride=*/4096,
                                        /*read_bytes=*/4096);
  // All ones: every binary16 of it is a NaN.
  {
    std::FILE* file = std::fopen(bank.path.c_str(), "wb");
    ASSERT_NE(file, nullptr);
    std::fill(bank.bytes.begin(), bank.bytes.end(), 0xFF);
    ASSERT_EQ(std::fwrite(bank.bytes.data(), 1, bank.bytes.size(), file),
              bank.bytes.size());
    ASSERT_EQ(std::fclose(file), 0);
  }
  FileSourceOptions options;
  options.validate_scales = true;
  auto opened = OpenFileRecordSource(bank.range(), bank.geometry, options);
  ASSERT_TRUE(opened.HasValue()) << opened.Error().Message();
  AlignedBuffer buffer(4096, 4096);
  for (uint32_t r = 0; r < 3; ++r) {
    ASSERT_EQ((*opened)->ReadRecord(r, buffer.data()), kLiteRtStatusOk);
    EXPECT_EQ(buffer.data()[0], 0xFF);
    EXPECT_EQ(buffer.data()[4095], 0xFF);
  }
  // A bank without region 0 has none to read.
  EXPECT_EQ((*opened)->ReadRegionZero(0, buffer.data(), 4096),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ((*opened)->ReadRegionZero(0, buffer.data(), 0), kLiteRtStatusOk);
}

TEST(AsyncExpertBankReaderTest, GeometrySourceChecksGeometryLengthAndFile) {
  const GeometryBank bank = WriteGeometryBank(
      "geometry_checks.bin", /*records=*/4, /*base_offset=*/4096,
      /*stride=*/8192, /*read_bytes=*/4096);
  const auto status = [](RecordGeometry geometry, WeightFileRange range) {
    auto opened = OpenFileRecordSource(range, geometry, FileSourceOptions());
    return opened.HasValue() ? kLiteRtStatusOk : opened.Error().Status();
  };
  ASSERT_EQ(status(bank.geometry, bank.range()), kLiteRtStatusOk);

  // A geometry that is not valid.
  RecordGeometry bad = bank.geometry;
  bad.record_stride = 8192 + 512;
  EXPECT_EQ(status(bad, bank.range()), kLiteRtStatusErrorInvalidArgument);
  bad = bank.geometry;
  bad.read_bytes = 0;
  EXPECT_EQ(status(bad, bank.range()), kLiteRtStatusErrorInvalidArgument);
  bad = bank.geometry;
  bad.base_offset = 100;
  EXPECT_EQ(status(bad, bank.range()), kLiteRtStatusErrorInvalidArgument);
  // A range that is not the bank of the geometry: a record more, a record
  // less, and no length at all.
  bad = bank.geometry;
  bad.num_records = 5;
  EXPECT_EQ(status(bad, bank.range()), kLiteRtStatusErrorInvalidArgument);
  bad.num_records = 3;
  EXPECT_EQ(status(bad, bank.range()), kLiteRtStatusErrorInvalidArgument);
  WeightFileRange no_length = bank.range();
  no_length.length = 0;
  EXPECT_EQ(status(bank.geometry, no_length),
            kLiteRtStatusErrorInvalidArgument);
  // A file that is shorter than the range fails when it is opened.
  ASSERT_NO_FATAL_FAILURE(
      TruncateFile(bank.path, bank.geometry.bank_bytes() - 1));
  EXPECT_EQ(status(bank.geometry, bank.range()), kLiteRtStatusErrorFileIO);
  // And one that is not there.
  WeightFileRange missing = bank.range();
  const std::string missing_path = testing::TempDir() + "/no_geometry_bank.bin";
  missing.path = missing_path.c_str();
  EXPECT_EQ(status(bank.geometry, missing), kLiteRtStatusErrorFileIO);
}

}  // namespace
}  // namespace weight_loader::streaming
