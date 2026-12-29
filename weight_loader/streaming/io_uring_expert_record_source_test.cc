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

#include "weight_loader/streaming/io_uring_expert_record_source.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif  // defined(_WIN32)

#if defined(__linux__)
#include <sys/syscall.h>
#endif  // defined(__linux__)

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/async_expert_bank_reader.h"
#include "weight_loader/streaming/direct_io_file.h"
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
using stream_testing::WriteSyntheticExpertBankFile;

constexpr uint64_t kSeed = 99;

ExpertRecordLayout SmallLayout(uint32_t alignment = 4096,
                               uint32_t experts = 24) {
  return ExpertRecordLayout::Canonical(experts, 16, 8, 2, 1.5f, alignment);
}

ExpertRecordLayout TwoBlockLayout(uint32_t experts = 16) {
  const ExpertRecordLayout layout =
      ExpertRecordLayout::Canonical(experts, 64, 128, 2, 1.5f);
  EXPECT_EQ(layout.record_stride, 8192);
  return layout;
}

struct BankFile {
  std::string path;
  ExpertRecordLayout layout;
  uint64_t offset = 0;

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

void WriteRawFile(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr) << path;
  if (!bytes.empty()) {
    ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), f), bytes.size());
  }
  ASSERT_EQ(std::fclose(f), 0);
}

// Builds a deterministic v2 bank directly from a canonical v1 layout so v2
// io_uring tests stay decoupled from the converter library target.
std::vector<uint8_t> BuildSyntheticV2Bank(const ExpertRecordLayout& v2,
                                          uint64_t seed) {
  const ExpertRecordLayout v1 = ExpertRecordLayout::Canonical(
      v2.num_experts, v2.ffw_dim, v2.latent_dim, v2.weight_bits,
      v2.weight_zero_point_offset, v2.record_alignment);
  std::vector<uint8_t> bank(static_cast<size_t>(v2.bank_bytes()), 0);
  for (uint32_t e = 0; e < v2.num_experts; ++e) {
    const std::vector<uint8_t> rec = MakeSyntheticExpertRecord(v1, seed, e);
    uint8_t* scale_dst =
        bank.data() + static_cast<size_t>(e) * v2.scale_entry_bytes();
    std::memcpy(scale_dst + v2.gate_scale_offset,
                rec.data() + v1.gate_scale_offset, v1.gate_scale_bytes());
    std::memcpy(scale_dst + v2.down_scale_offset,
                rec.data() + v1.down_scale_offset, v1.down_scale_bytes());
    uint8_t* weight_dst =
        bank.data() + static_cast<size_t>(v2.record_offset(e));
    std::memcpy(weight_dst + v2.gate_packed_offset,
                rec.data() + v1.gate_packed_offset, v1.gate_packed_bytes());
    std::memcpy(weight_dst + v2.down_packed_offset,
                rec.data() + v1.down_packed_offset, v1.down_packed_bytes());
  }
  return bank;
}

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

// Opens an io_uring source using real O_DIRECT when the test filesystem
// supports it, or falls back to allow_buffered_for_testing when the test
// directory is tmpfs so real io_uring ring mechanics are still exercised.
litert::Expected<std::unique_ptr<IoUringExpertRecordSource>> OpenRealRing(
    const WeightFileRange& range, const ExpertRecordLayout& layout,
    const FileSourceOptions& options = {}, uint32_t queue_depth = 64) {
  auto direct =
      OpenIoUringExpertRecordSource(range, layout, options, queue_depth);
  if (direct.HasValue()) {
    return direct;
  }
  io_uring_internal::TestHooks hooks;
  hooks.allow_buffered_for_testing = true;
  return io_uring_internal::OpenIoUringExpertRecordSourceForTesting(
      range, layout, options, queue_depth, hooks);
}

void PollUntilDrained(IoUringExpertRecordSource& source) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (source.in_flight() > 0) {
    source.PollCompletions();
    if (source.in_flight() > 0) {
      std::this_thread::yield();
      ASSERT_LT(std::chrono::steady_clock::now(), deadline)
          << "Timed out waiting for io_uring completions, in_flight="
          << source.in_flight();
    }
  }
}

bool RequireIoUring() {
  const char* value =
      std::getenv("LITERT_WEIGHT_STREAMING_TEST_REQUIRE_IO_URING");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

#define SKIP_IF_NO_IO_URING()                                             \
  do {                                                                    \
    int probe_errno = 0;                                                  \
    if (!io_uring_internal::ProbeIoUringSupport(&probe_errno)) {          \
      ASSERT_FALSE(RequireIoUring()) << "io_uring required: "             \
                                     << std::strerror(probe_errno);        \
      GTEST_SKIP() << "io_uring_setup unsupported on this kernel (errno=" \
                   << probe_errno << ": " << std::strerror(probe_errno)   \
                   << ")";                                                \
    }                                                                     \
  } while (0)

TEST(IoUringExpertRecordSourceTest, NonLinuxStubReturnsUnsupported) {
  auto stub = io_uring_internal::OpenIoUringUnsupportedStub();
  ASSERT_FALSE(stub.HasValue());
  EXPECT_EQ(stub.Error().Status(), kLiteRtStatusErrorUnsupported);
}

TEST(IoUringExpertRecordSourceTest, DirectIoFileNativeFd) {
  const ExpertRecordLayout layout = SmallLayout();
  const BankFile bank = WriteBank("uring_native_fd.bin", layout, 4096);
  auto file = DirectIoFile::Open(bank.range(), DirectIoMode::kOff);
  ASSERT_TRUE(file.HasValue());
#if defined(_WIN32)
  EXPECT_EQ((*file)->native_fd(), -1);
#else
  EXPECT_GE((*file)->native_fd(), 0);
#endif
}

TEST(IoUringExpertRecordSourceTest, InjectedSetupFailureReturnsUnsupported) {
  const ExpertRecordLayout layout = SmallLayout();
  const BankFile bank = WriteBank("uring_inject_fail.bin", layout, 4096);
  static int g_injected_errno = ENOSYS;
  auto failing_setup = [](uint32_t /*entries*/, void* /*params*/,
                          int* err_out) -> int {
    *err_out = g_injected_errno;
    return -1;
  };
  for (const int err : {ENOSYS, EPERM, EINVAL, ENOMEM, EMFILE}) {
    SCOPED_TRACE(err);
    g_injected_errno = err;
    io_uring_internal::TestHooks hooks;
    hooks.setup_fn = failing_setup;
    hooks.allow_buffered_for_testing = true;
    auto source = io_uring_internal::OpenIoUringExpertRecordSourceForTesting(
        bank.range(), layout, FileSourceOptions{}, 32, hooks);
    ASSERT_FALSE(source.HasValue());
    EXPECT_EQ(source.Error().Status(), kLiteRtStatusErrorUnsupported);
  }
}

TEST(IoUringExpertRecordSourceTest, RejectsInvalidOpenArgsAndNonDirectIo) {
  const ExpertRecordLayout layout = SmallLayout();
  const BankFile bank = WriteBank("uring_open_validation.bin", layout, 4096);

#if !defined(__linux__)
  auto non_linux = OpenIoUringExpertRecordSource(bank.range(), layout, {});
  ASSERT_FALSE(non_linux.HasValue());
  EXPECT_EQ(non_linux.Error().Status(), kLiteRtStatusErrorUnsupported);
#else
  // DirectIoMode::kOff must return Unsupported so caller falls back.
  FileSourceOptions off_opts;
  off_opts.direct_io = DirectIoMode::kOff;
  auto off_res = OpenIoUringExpertRecordSource(bank.range(), layout, off_opts);
  ASSERT_FALSE(off_res.HasValue());
  EXPECT_EQ(off_res.Error().Status(), kLiteRtStatusErrorUnsupported);

  // Misaligned bank offset has no direct I/O -> Unsupported.
  const BankFile misaligned = WriteBank("uring_misaligned.bin", layout, 100);
  auto mis_res = OpenIoUringExpertRecordSource(misaligned.range(), layout, {});
  ASSERT_FALSE(mis_res.HasValue());
  EXPECT_EQ(mis_res.Error().Status(), kLiteRtStatusErrorUnsupported);

  // The checks below need the io_uring source itself. Where it is not there
  // (kernel headers without io_uring, or a kernel that refuses
  // io_uring_setup), every open is Unsupported.
  SKIP_IF_NO_IO_URING();

  // Wrong range length -> InvalidArgument.
  WeightFileRange wrong_len = bank.range();
  wrong_len.length -= 4096;
  auto len_res = OpenIoUringExpertRecordSource(wrong_len, layout, {});
  ASSERT_FALSE(len_res.HasValue());
  EXPECT_EQ(len_res.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  // Overflowing offset + length -> InvalidArgument.
  WeightFileRange overflow = bank.range();
  overflow.offset = ~uint64_t{0} - 4095;
  auto ovf_res = OpenIoUringExpertRecordSource(overflow, layout, {});
  ASSERT_FALSE(ovf_res.HasValue());
  EXPECT_EQ(ovf_res.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  // Truncated file -> FileIO.
  const BankFile trunc = WriteBank("uring_trunc_open.bin", layout, 4096);
  ASSERT_NO_FATAL_FAILURE(
      TruncateFile(trunc.path, 4096 + layout.bank_bytes() - 1));
  auto trunc_res = OpenIoUringExpertRecordSource(trunc.range(), layout, {});
  ASSERT_FALSE(trunc_res.HasValue());
  EXPECT_EQ(trunc_res.Error().Status(), kLiteRtStatusErrorFileIO);
#endif
}

TEST(IoUringExpertRecordSourceTest, ChecksGeometryBeforeOpening) {
  RecordGeometry geometry{4096, 8192, 4096, 2, 4096};
  WeightFileRange range;
  range.length = geometry.bank_bytes();
#if defined(__linux__)
  // The checks below need the io_uring source itself. Where it is not there
  // (kernel headers without io_uring, or a kernel that refuses
  // io_uring_setup), every open is Unsupported.
  SKIP_IF_NO_IO_URING();
  geometry.read_bytes = 8193;
  auto bad = OpenIoUringRecordSource(range, geometry, {});
  ASSERT_FALSE(bad.HasValue());
  EXPECT_EQ(bad.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  geometry.read_bytes = 4096;
  range.length = 0;
  auto empty = OpenIoUringRecordSource(range, geometry, {});
  ASSERT_FALSE(empty.HasValue());
  EXPECT_EQ(empty.Error().Status(), kLiteRtStatusErrorInvalidArgument);
#else
  auto stub = OpenIoUringRecordSource(range, geometry, {});
  ASSERT_FALSE(stub.HasValue());
  EXPECT_EQ(stub.Error().Status(), kLiteRtStatusErrorUnsupported);
#endif
}

TEST(IoUringExpertRecordSourceTest, ReadsRawRegionAndPrefixesByGeometry) {
  SKIP_IF_NO_IO_URING();
  const RecordGeometry geometry{4096, 8192, 4096, 2, 4096};
  const std::string path = testing::TempDir() + "/uring_geometry.bin";
  WeightFileRange range;
  range.path = path.c_str();
  range.offset = 4096;
  range.length = geometry.bank_bytes();
  std::vector<uint8_t> bytes(range.offset + range.length, 0xAA);
  // The region and second record contain nonfinite binary16 bit patterns.
  std::memset(bytes.data() + range.offset, 0xFF, geometry.base_offset);
  std::memset(bytes.data() + range.offset + geometry.record_offset(1), 0xFE,
              geometry.record_stride);
  ASSERT_NO_FATAL_FAILURE(WriteRawFile(path, bytes));
  for (auto mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    SCOPED_TRACE(static_cast<int>(mode));
    FileSourceOptions options;
    options.direct_io = mode;
    AlignedBuffer dst(geometry.record_stride, geometry.record_alignment);
    LiteRtStatus result = kLiteRtStatusErrorUnknown;
    auto source = OpenIoUringRecordSource(range, geometry, options, 8);
    ASSERT_TRUE(source.HasValue()) << source.Error().Message();
    EXPECT_EQ((*source)->geometry().base_offset, 4096);
    EXPECT_EQ((*source)->geometry().read_bytes, 4096);
    EXPECT_EQ((*source)->layout().num_experts, 2);
    EXPECT_EQ((*source)->layout().record_stride, 8192);
    EXPECT_EQ((*source)->ReadScaleTable(0, dst.data(), 4096),
              kLiteRtStatusErrorUnsupported);
    EXPECT_EQ((*source)->ReadRegionZero(1, dst.data(), 4096),
              kLiteRtStatusErrorInvalidArgument);
    ASSERT_EQ((*source)->ReadRegionZero(0, dst.data(), 4096), kLiteRtStatusOk);
    EXPECT_EQ(dst.data()[0], 0xFF);
    EXPECT_EQ((*source)->ReadRecordPrefix(0, dst.data(), 4095, nullptr),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ((*source)->ReadRecord(2, dst.data()),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ((*source)->ReadRecord(1, dst.data() + 1),
              kLiteRtStatusErrorInvalidArgument);
    ASSERT_EQ((*source)->ReadRecord(0, dst.data()), kLiteRtStatusOk);
    EXPECT_EQ(dst.data()[0], 0xAA);
    (*source)->HintDestinationRange(dst.data(), dst.size());
    (*source)->ReadRecordPrefixAsync(1, dst.data(), 4096,
                                     [&](LiteRtStatus s) { result = s; });
    EXPECT_EQ((*source)->in_flight(), 1);
    ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**source));
    ASSERT_EQ(result, kLiteRtStatusOk);
    EXPECT_EQ(dst.data()[0], 0xFE);
    EXPECT_EQ(dst.data()[4095], 0xFE);
    EXPECT_EQ(dst.data()[4096], 0xAA);
    EXPECT_EQ((*source)->counters().reads, 2);
    EXPECT_EQ((*source)->counters().bytes_read, 16384);
  }
}

TEST(IoUringExpertRecordSourceTest, EveryExpertMatchesPread) {
  SKIP_IF_NO_IO_URING();
  const ExpertRecordLayout layout = TwoBlockLayout(/*experts=*/16);
  const BankFile bank = WriteBank("uring_match_pread.bin", layout, 8192, 512);

  auto pread_source =
      OpenFileExpertRecordSource(bank.range(), layout, FileSourceOptions{});
  ASSERT_TRUE(pread_source.HasValue()) << pread_source.Error().Message();

  for (const bool use_registered_buffer : {false, true}) {
    SCOPED_TRACE(use_registered_buffer ? "READ_FIXED" : "READV");
    auto uring_source = OpenRealRing(bank.range(), layout);
    ASSERT_TRUE(uring_source.HasValue()) << uring_source.Error().Message();

    AlignedBuffer ring_buf(layout.record_stride, layout.record_alignment);
    AlignedBuffer ref_buf(layout.record_stride, layout.record_alignment);
    if (use_registered_buffer) {
      (*uring_source)->HintDestinationRange(ring_buf.data(), ring_buf.size());
    }

    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      std::memset(ring_buf.data(), 0xCC, ring_buf.size());
      std::memset(ref_buf.data(), 0x55, ref_buf.size());

      ASSERT_EQ((*pread_source)->ReadRecord(e, ref_buf.data()), kLiteRtStatusOk)
          << e;

      LiteRtStatus async_status = kLiteRtStatusErrorUnknown;
      int callbacks = 0;
      (*uring_source)
          ->ReadRecordAsync(e, ring_buf.data(), [&](LiteRtStatus s) {
            async_status = s;
            ++callbacks;
          });
      EXPECT_EQ((*uring_source)->in_flight(), 1u);
      ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**uring_source));
      EXPECT_EQ(callbacks, 1);
      EXPECT_EQ(async_status, kLiteRtStatusOk) << e;
      ASSERT_EQ(0, std::memcmp(ring_buf.data(), ref_buf.data(),
                               layout.record_stride))
          << "expert " << e;
    }

    // Also verify blocking ReadRecord on the io_uring source.
    std::memset(ring_buf.data(), 0xCC, ring_buf.size());
    ASSERT_EQ((*uring_source)->ReadRecord(3, ring_buf.data()), kLiteRtStatusOk);
    ASSERT_EQ(0, std::memcmp(ring_buf.data(),
                             MakeSyntheticExpertRecord(layout, kSeed, 3).data(),
                             layout.record_stride));

    // v1 source rejects ReadScaleTable with Unsupported.
    EXPECT_EQ((*uring_source)->ReadScaleTable(0, ring_buf.data(), 4096),
              kLiteRtStatusErrorUnsupported);

    const StreamCounters c = (*uring_source)->counters();
    EXPECT_EQ(c.reads, layout.num_experts + 1);
    EXPECT_EQ(c.bytes_read,
              uint64_t{layout.num_experts + 1} * layout.record_stride);
    EXPECT_EQ(c.read_errors, 0);
    EXPECT_GT(c.os_read_syscalls, 0);
  }
}

TEST(IoUringExpertRecordSourceTest, ConcurrentWindowRequestsAndOverflowQueue) {
  SKIP_IF_NO_IO_URING();
  const ExpertRecordLayout layout = SmallLayout(4096, /*experts=*/48);
  const BankFile bank = WriteBank("uring_concurrent.bin", layout, 4096);

  // Use a small queue_depth (8) and submit 32 requests at once to verify both
  // batched submission and software overflow queue promotion.
  auto source = OpenRealRing(bank.range(), layout, FileSourceOptions{},
                             /*queue_depth=*/8);
  ASSERT_TRUE(source.HasValue()) << source.Error().Message();

  constexpr size_t kWindow = 32;
  AlignedBuffer host_ring(kWindow * layout.record_stride,
                          layout.record_alignment);
  (*source)->HintDestinationRange(host_ring.data(), host_ring.size());

  std::vector<int> calls(kWindow, 0);
  std::vector<LiteRtStatus> statuses(kWindow, kLiteRtStatusErrorUnknown);
  for (size_t s = 0; s < kWindow; ++s) {
    const uint32_t expert = static_cast<uint32_t>((s * 7) % layout.num_experts);
    uint8_t* dst = host_ring.data() + s * layout.record_stride;
    (*source)->ReadRecordAsync(expert, dst, [&, s](LiteRtStatus st) {
      ++calls[s];
      statuses[s] = st;
    });
  }
  EXPECT_EQ((*source)->in_flight(), kWindow);

  // Exercise concurrent reader of counters/blocking ReadRecord under TSan.
  std::atomic<bool> stop_observer{false};
  std::atomic<int> observer_failures{0};
  std::thread observer([&] {
    AlignedBuffer tmp(layout.record_stride, layout.record_alignment);
    while (!stop_observer.load(std::memory_order_acquire)) {
      (void)(*source)->counters();
      (void)(*source)->in_flight();
      if ((*source)->ReadRecord(0, tmp.data()) != kLiteRtStatusOk) {
        observer_failures.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**source));
  stop_observer.store(true, std::memory_order_release);
  observer.join();

  EXPECT_EQ(observer_failures.load(), 0);
  for (size_t s = 0; s < kWindow; ++s) {
    const uint32_t expert = static_cast<uint32_t>((s * 7) % layout.num_experts);
    ASSERT_EQ(calls[s], 1) << s;
    EXPECT_EQ(statuses[s], kLiteRtStatusOk) << s;
    const uint8_t* got = host_ring.data() + s * layout.record_stride;
    ASSERT_EQ(0, std::memcmp(got,
                             MakeSyntheticExpertRecord(layout, kSeed, expert)
                                 .data(),
                             layout.record_stride))
        << "slot " << s;
  }
}

TEST(IoUringExpertRecordSourceTest, PrefixReadsPreserveSentinelAndCheckScales) {
  SKIP_IF_NO_IO_URING();
  // 16 KiB stride, payload < 4 KiB -> 4 KiB prefix trims 12 KiB.
  const ExpertRecordLayout layout = SmallLayout(/*alignment=*/16384, 12);
  ASSERT_EQ(layout.record_stride, 16384u);
  ASSERT_LE(layout.payload_bytes(), 4096u);
  const BankFile bank = WriteBank("uring_prefix.bin", layout, 16384);

  auto source = OpenRealRing(bank.range(), layout);
  ASSERT_TRUE(source.HasValue()) << source.Error().Message();

  AlignedBuffer buf(layout.record_stride, layout.record_alignment);
  (*source)->HintDestinationRange(buf.data(), buf.size());

  constexpr uint32_t kPrefixBytes = 4096;
  std::memset(buf.data(), 0xCC, buf.size());
  LiteRtStatus status = kLiteRtStatusErrorUnknown;
  (*source)->ReadRecordPrefixAsync(5, buf.data(), kPrefixBytes,
                                   [&](LiteRtStatus s) { status = s; });
  ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**source));
  ASSERT_EQ(status, kLiteRtStatusOk);

  const std::vector<uint8_t> expected =
      MakeSyntheticExpertRecord(layout, kSeed, 5);
  ASSERT_EQ(0, std::memcmp(buf.data(), expected.data(), kPrefixBytes));
  for (size_t i = kPrefixBytes; i < buf.size(); ++i) {
    ASSERT_EQ(buf.data()[i], 0xCC) << "sentinel overwritten at byte " << i;
  }
  EXPECT_EQ((*source)->counters().bytes_read, kPrefixBytes);

  // Blocking prefix read preserves sentinel too.
  std::memset(buf.data(), 0xDD, buf.size());
  ASSERT_EQ((*source)->ReadRecordPrefix(11, buf.data(), kPrefixBytes, nullptr),
            kLiteRtStatusOk);
  const std::vector<uint8_t> expected_last =
      MakeSyntheticExpertRecord(layout, kSeed, 11);
  ASSERT_EQ(0, std::memcmp(buf.data(), expected_last.data(), kPrefixBytes));
  for (size_t i = kPrefixBytes; i < buf.size(); ++i) {
    ASSERT_EQ(buf.data()[i], 0xDD) << "sentinel overwritten at byte " << i;
  }

  // Invalid prefix lengths fail with InvalidArgument without modifying buffer.
  LiteRtStatus bad_status = kLiteRtStatusOk;
  (*source)->ReadRecordPrefixAsync(0, buf.data(), layout.payload_bytes() - 1,
                                   [&](LiteRtStatus s) { bad_status = s; });
  EXPECT_EQ(bad_status, kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ((*source)->in_flight(), 0u);

  EXPECT_EQ((*source)->ReadRecordPrefix(0, buf.data(),
                                        layout.record_stride + 4096, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  if ((*source)->direct_io()) {
    EXPECT_EQ((*source)->ReadRecordPrefix(0, buf.data(), 4095, nullptr),
              kLiteRtStatusErrorInvalidArgument);
  }

  // Non-finite scale rejection on the async io_uring path.
  std::vector<uint8_t> bad_bank = MakeSyntheticExpertBank(layout, kSeed);
  StoreLittleEndian16(bad_bank.data() + size_t{2} * layout.record_stride +
                          layout.gate_scale_offset,
                      0x7C00u);  // +inf
  const std::string bad_path = testing::TempDir() + "/uring_bad_scale.bin";
  ASSERT_NO_FATAL_FAILURE(WriteRawFile(bad_path, bad_bank));
  WeightFileRange bad_range;
  bad_range.path = bad_path.c_str();
  bad_range.length = bad_bank.size();

  auto checked = OpenRealRing(bad_range, layout);
  ASSERT_TRUE(checked.HasValue()) << checked.Error().Message();
  LiteRtStatus scale_status = kLiteRtStatusOk;
  (*checked)->ReadRecordAsync(2, buf.data(),
                              [&](LiteRtStatus s) { scale_status = s; });
  ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**checked));
  EXPECT_EQ(scale_status, kLiteRtStatusErrorFileIO);
  EXPECT_EQ((*checked)->counters().read_errors, 1u);

  FileSourceOptions unchecked_opts;
  unchecked_opts.validate_scales = false;
  auto unchecked = OpenRealRing(bad_range, layout, unchecked_opts);
  ASSERT_TRUE(unchecked.HasValue()) << unchecked.Error().Message();
  scale_status = kLiteRtStatusErrorUnknown;
  (*unchecked)->ReadRecordAsync(2, buf.data(),
                                [&](LiteRtStatus s) { scale_status = s; });
  ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**unchecked));
  EXPECT_EQ(scale_status, kLiteRtStatusOk);
}

TEST(IoUringExpertRecordSourceTest, ShortFileReturnsError) {
  SKIP_IF_NO_IO_URING();
  const ExpertRecordLayout layout = TwoBlockLayout(/*experts=*/10);
  const uint64_t kLeading = 4096;

  for (const bool with_executor : {false, true}) {
    SCOPED_TRACE(with_executor ? "with_executor" : "inline_fallback");
    const BankFile bank = WriteBank("uring_short_file.bin", layout, kLeading);
    IoExecutor executor(2);
    FileSourceOptions opts;
    if (with_executor) {
      opts.executor = &executor;
    }
    auto source = OpenRealRing(bank.range(), layout, opts);
    ASSERT_TRUE(source.HasValue()) << source.Error().Message();

    // Truncate in the middle of expert 4 (after 4096 bytes of its 8192 record).
    ASSERT_NO_FATAL_FAILURE(
        TruncateFile(bank.path, kLeading + 4u * layout.record_stride + 4096));

    AlignedBuffer buf(layout.record_stride, layout.record_alignment);
    // Expert 3 before the cut succeeds.
    LiteRtStatus st = kLiteRtStatusErrorUnknown;
    (*source)->ReadRecordAsync(3, buf.data(), [&](LiteRtStatus s) { st = s; });
    ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**source));
    EXPECT_EQ(st, kLiteRtStatusOk);

    // Experts 4 (short) and 5 (EOF) fail cleanly with FileIO.
    for (const uint32_t bad_e : {4u, 5u}) {
      std::atomic<int> called{0};
      std::atomic<LiteRtStatus> bad_st{kLiteRtStatusOk};
      (*source)->ReadRecordAsync(bad_e, buf.data(), [&](LiteRtStatus s) {
        bad_st.store(s, std::memory_order_release);
        called.fetch_add(1, std::memory_order_release);
      });
      ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**source));
      EXPECT_EQ(called.load(), 1);
      EXPECT_EQ(bad_st.load(), kLiteRtStatusErrorFileIO) << bad_e;
    }
    EXPECT_EQ((*source)->counters().reads, 1u);
    EXPECT_EQ((*source)->counters().read_errors, 2u);
  }
}

TEST(IoUringExpertRecordSourceTest, DestructionWithRequestsInFlightDrains) {
  SKIP_IF_NO_IO_URING();
  const ExpertRecordLayout layout = TwoBlockLayout(/*experts=*/16);
  const BankFile bank = WriteBank("uring_destroy_inflight.bin", layout, 4096);

  constexpr size_t kRequests = 24;
  AlignedBuffer ring_buf(kRequests * layout.record_stride,
                         layout.record_alignment);
  std::vector<std::atomic<int>> calls(kRequests);
  std::vector<LiteRtStatus> statuses(kRequests, kLiteRtStatusErrorUnknown);
  for (auto& c : calls) {
    c.store(0, std::memory_order_relaxed);
  }

  {
    auto source = OpenRealRing(bank.range(), layout, FileSourceOptions{},
                               /*queue_depth=*/8);
    ASSERT_TRUE(source.HasValue()) << source.Error().Message();
    (*source)->HintDestinationRange(ring_buf.data(), ring_buf.size());

    // Queue requests without polling, then submit only the first batch, then
    // queue more — leaving both submitted in-flight and queued requests at
    // destruction time.
    for (size_t i = 0; i < kRequests / 2; ++i) {
      const uint32_t e = static_cast<uint32_t>(i % layout.num_experts);
      (*source)->ReadRecordAsync(
          e, ring_buf.data() + i * layout.record_stride,
          [&, i](LiteRtStatus s) {
            statuses[i] = s;
            calls[i].fetch_add(1, std::memory_order_release);
          });
    }
    // Single poll submits the first wave (may or may not reap any yet).
    (*source)->PollCompletions();
    for (size_t i = kRequests / 2; i < kRequests; ++i) {
      const uint32_t e = static_cast<uint32_t>(i % layout.num_experts);
      (*source)->ReadRecordAsync(
          e, ring_buf.data() + i * layout.record_stride,
          [&, i](LiteRtStatus s) {
            statuses[i] = s;
            calls[i].fetch_add(1, std::memory_order_release);
          });
    }
    // Source is destroyed here while requests are in flight / queued.
  }

  // Every callback must have run exactly once before the destructor returned.
  for (size_t i = 0; i < kRequests; ++i) {
    const uint32_t e = static_cast<uint32_t>(i % layout.num_experts);
    ASSERT_EQ(calls[i].load(std::memory_order_acquire), 1) << i;
    EXPECT_EQ(statuses[i], kLiteRtStatusOk) << i;
    ASSERT_EQ(0, std::memcmp(ring_buf.data() + i * layout.record_stride,
                             MakeSyntheticExpertRecord(layout, kSeed, e).data(),
                             layout.record_stride))
        << i;
  }
}

TEST(IoUringExpertRecordSourceTest, DoneCanTouchSourceDuringDestruction) {
  SKIP_IF_NO_IO_URING();
  const ExpertRecordLayout layout = SmallLayout(4096, /*experts=*/12);
  const BankFile bank = WriteBank("uring_reentrant_dtor.bin", layout, 4096);

  constexpr size_t kRequests = 8;
  AlignedBuffer ring_buf(kRequests * layout.record_stride,
                         layout.record_alignment);
  AlignedBuffer extra_buf(layout.record_stride, layout.record_alignment);
  std::atomic<int> completed{0};
  std::atomic<int> cancelled_requeue{0};

  auto source = OpenRealRing(bank.range(), layout);
  ASSERT_TRUE(source.HasValue()) << source.Error().Message();
  IoUringExpertRecordSource* raw = source->get();

  for (size_t i = 0; i < kRequests; ++i) {
    raw->ReadRecordAsync(
        static_cast<uint32_t>(i), ring_buf.data() + i * layout.record_stride,
        [&, raw](LiteRtStatus s) {
          EXPECT_EQ(s, kLiteRtStatusOk);
          // Re-entering the source from a destructor-driven callback must not
          // dereference null `impl_` or deadlock; new async reads are refused
          // with Cancelled.
          (void)raw->in_flight();
          (void)raw->counters();
          EXPECT_EQ(raw->PollCompletions(), 0u);
          raw->ReadRecordAsync(0, extra_buf.data(), [&](LiteRtStatus rs) {
            if (rs == kLiteRtStatusCancelled) {
              cancelled_requeue.fetch_add(1, std::memory_order_relaxed);
            }
          });
          completed.fetch_add(1, std::memory_order_relaxed);
        });
  }
  // Destroy with all requests queued (no prior PollCompletions).
  source->reset();

  EXPECT_EQ(completed.load(), static_cast<int>(kRequests));
  EXPECT_EQ(cancelled_requeue.load(), static_cast<int>(kRequests));
}

TEST(IoUringExpertRecordSourceTest, V2BankRecordOffsetsAndScaleTable) {
  SKIP_IF_NO_IO_URING();
  // E=18, F=64, L=128, 2-bit -> S=384, E*S=6912, alignment=4096 -> B=8192
  // (2 blocks, with padding bytes [6912, 8192)), W=4096.
  const ExpertRecordLayout v2 =
      ExpertRecordLayout::CanonicalV2(18, 64, 128, 2, 1.5f, 4096);
  ASSERT_EQ(v2.scale_entry_bytes(), 384u);
  ASSERT_EQ(v2.scale_table_bytes(), 6912u);
  ASSERT_EQ(v2.weights_base_offset(), 8192u);
  ASSERT_EQ(v2.record_stride, 4096u);

  constexpr uint64_t kLeading = 4096;
  std::vector<uint8_t> v2_bank = BuildSyntheticV2Bank(v2, kSeed);
  // Fill region 0 padding [6912, 8192) with NaN/Inf patterns (0xFF): scale
  // table validation must ignore padding bytes.
  std::memset(v2_bank.data() + v2.scale_table_bytes(), 0xFF,
              static_cast<size_t>(v2.weights_base_offset() -
                                  v2.scale_table_bytes()));
  // Fill expert 0's weight codes with 0xFF: v2 records have no scales, so
  // record reads must succeed even with validate_scales=true.
  std::memset(v2_bank.data() + v2.record_offset(0), 0xFF, v2.record_stride);

  std::vector<uint8_t> file_bytes(kLeading, 0xA5u);
  file_bytes.insert(file_bytes.end(), v2_bank.begin(), v2_bank.end());
  const std::string path = testing::TempDir() + "/uring_v2_bank.bin";
  ASSERT_NO_FATAL_FAILURE(WriteRawFile(path, file_bytes));

  WeightFileRange range;
  range.path = path.c_str();
  range.offset = kLeading;
  range.length = v2.bank_bytes();

  // A v1-sized range must be rejected for a v2 layout.
  WeightFileRange wrong_len = range;
  wrong_len.length = uint64_t{v2.num_experts} * v2.record_stride;
  auto bad_open = OpenRealRing(wrong_len, v2);
  ASSERT_FALSE(bad_open.HasValue());
  EXPECT_EQ(bad_open.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  auto source = OpenRealRing(range, v2);
  ASSERT_TRUE(source.HasValue()) << source.Error().Message();

  // Read every v2 weight record via READ_FIXED (registered ring) and blocking.
  AlignedBuffer ring(v2.num_experts * v2.record_stride, v2.record_alignment);
  (*source)->HintDestinationRange(ring.data(), ring.size());
  std::vector<LiteRtStatus> statuses(v2.num_experts, kLiteRtStatusErrorUnknown);
  for (uint32_t e = 0; e < v2.num_experts; ++e) {
    (*source)->ReadRecordAsync(
        e, ring.data() + static_cast<size_t>(e) * v2.record_stride,
        [&, e](LiteRtStatus s) { statuses[e] = s; });
  }
  ASSERT_NO_FATAL_FAILURE(PollUntilDrained(**source));
  for (uint32_t e = 0; e < v2.num_experts; ++e) {
    ASSERT_EQ(statuses[e], kLiteRtStatusOk) << e;
    ASSERT_EQ(0, std::memcmp(ring.data() + static_cast<size_t>(e) * v2.record_stride,
                             v2_bank.data() + v2.record_offset(e),
                             v2.record_stride))
        << "v2 expert " << e;
  }

  // ReadScaleTable: whole region 0 and 4 KiB chunks both succeed (padding NaNs
  // ignored) and match the file bytes.
  AlignedBuffer table(static_cast<size_t>(v2.weights_base_offset()), 4096);
  ASSERT_EQ((*source)->ReadScaleTable(0, table.data(), table.size()),
            kLiteRtStatusOk);
  ASSERT_EQ(0, std::memcmp(table.data(), v2_bank.data(), table.size()));

  std::memset(table.data(), 0, table.size());
  ASSERT_EQ((*source)->ReadScaleTable(0, table.data(), 4096), kLiteRtStatusOk);
  ASSERT_EQ((*source)->ReadScaleTable(4096, table.data() + 4096, 4096),
            kLiteRtStatusOk);
  ASSERT_EQ(0, std::memcmp(table.data(), v2_bank.data(), table.size()));

  // Invalid ReadScaleTable arguments.
  EXPECT_EQ((*source)->ReadScaleTable(0, nullptr, 4096),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ((*source)->ReadScaleTable(v2.weights_base_offset(), table.data(),
                                      4096),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ((*source)->ReadScaleTable(0, table.data(), 0), kLiteRtStatusOk);

  // Inject a NaN at the very last scale entry (inside the second 4 KiB chunk
  // that also holds padding) -> fails with FileIO when validate_scales=true,
  // succeeds when validate_scales=false.
  std::vector<uint8_t> nan_file = file_bytes;
  StoreLittleEndian16(
      nan_file.data() + kLeading + v2.scale_table_bytes() - 2, 0x7E01u);
  const std::string nan_path = testing::TempDir() + "/uring_v2_nan.bin";
  ASSERT_NO_FATAL_FAILURE(WriteRawFile(nan_path, nan_file));
  WeightFileRange nan_range = range;
  nan_range.path = nan_path.c_str();

  auto checked_nan = OpenRealRing(nan_range, v2);
  ASSERT_TRUE(checked_nan.HasValue()) << checked_nan.Error().Message();
  EXPECT_EQ((*checked_nan)->ReadScaleTable(0, table.data(), 4096),
            kLiteRtStatusOk);
  EXPECT_EQ((*checked_nan)->ReadScaleTable(4096, table.data(), 4096),
            kLiteRtStatusErrorFileIO);

  FileSourceOptions unchecked_opts;
  unchecked_opts.validate_scales = false;
  auto unchecked_nan = OpenRealRing(nan_range, v2, unchecked_opts);
  ASSERT_TRUE(unchecked_nan.HasValue()) << unchecked_nan.Error().Message();
  EXPECT_EQ((*unchecked_nan)->ReadScaleTable(4096, table.data(), 4096),
            kLiteRtStatusOk);

  // Buffered odd-offset ReadScaleTable on an all-finite 0x007C table must not
  // mis-align byte pairs into false 0x7C00 (+inf) detections.
  std::vector<uint8_t> tricky_file = file_bytes;
  for (uint64_t off = 0; off < v2.scale_table_bytes(); off += 2) {
    StoreLittleEndian16(tricky_file.data() + kLeading + off, 0x007Cu);
  }
  const std::string tricky_path = testing::TempDir() + "/uring_v2_odd.bin";
  ASSERT_NO_FATAL_FAILURE(WriteRawFile(tricky_path, tricky_file));
  WeightFileRange tricky_range = range;
  tricky_range.path = tricky_path.c_str();

  FileSourceOptions buffered_opts;
  buffered_opts.direct_io = DirectIoMode::kOff;
  io_uring_internal::TestHooks buffered_hooks;
  buffered_hooks.allow_buffered_for_testing = true;
  auto buffered = io_uring_internal::OpenIoUringExpertRecordSourceForTesting(
      tricky_range, v2, buffered_opts, 16, buffered_hooks);
  ASSERT_TRUE(buffered.HasValue()) << buffered.Error().Message();
  std::vector<uint8_t> odd_buf(64, 0);
  EXPECT_EQ((*buffered)->ReadScaleTable(0, odd_buf.data(), 32),
            kLiteRtStatusOk);
  EXPECT_EQ((*buffered)->ReadScaleTable(1, odd_buf.data(), 32),
            kLiteRtStatusOk);
}

#if defined(__linux__) && defined(__NR_io_uring_enter)
TEST(IoUringExpertRecordSourceTest,
     HardEnterFailureFailsUnsubmittedAndDrainsSubmitted) {
  SKIP_IF_NO_IO_URING();
  const ExpertRecordLayout layout = TwoBlockLayout(/*experts=*/12);
  const BankFile bank = WriteBank("uring_enter_fail.bin", layout, 4096);

  static std::atomic<bool> g_fail_enter{false};
  auto hooked_enter = [](int ring_fd, uint32_t to_submit, uint32_t min_complete,
                         uint32_t flags, int* err_out) -> int {
    if (g_fail_enter.load(std::memory_order_acquire)) {
      *err_out = EBADF;
      return -1;
    }
    const int ret = static_cast<int>(syscall(__NR_io_uring_enter, ring_fd,
                                             to_submit, min_complete, flags,
                                             nullptr, size_t{0}));
    if (ret < 0) {
      *err_out = errno;
    }
    return ret;
  };

  io_uring_internal::TestHooks hooks;
  hooks.enter_fn = hooked_enter;
  hooks.allow_buffered_for_testing = true;

  // Case 1: Permanent io_uring_enter failure before submission ->
  // PollCompletions immediately fails all unsubmitted requests (no spin).
  g_fail_enter.store(true, std::memory_order_release);
  {
    auto source = io_uring_internal::OpenIoUringExpertRecordSourceForTesting(
        bank.range(), layout, FileSourceOptions{}, 8, hooks);
    ASSERT_TRUE(source.HasValue()) << source.Error().Message();
    constexpr size_t kCount = 12;  // > ring size, exercises pending_queue_ too.
    AlignedBuffer buf(kCount * layout.record_stride, layout.record_alignment);
    std::vector<LiteRtStatus> st(kCount, kLiteRtStatusOk);
    for (size_t i = 0; i < kCount; ++i) {
      (*source)->ReadRecordAsync(
          static_cast<uint32_t>(i), buf.data() + i * layout.record_stride,
          [&, i](LiteRtStatus s) { st[i] = s; });
    }
    EXPECT_EQ((*source)->PollCompletions(), kCount);
    EXPECT_EQ((*source)->in_flight(), 0u);
    EXPECT_EQ((*source)->counters().read_errors, kCount);
    for (size_t i = 0; i < kCount; ++i) {
      EXPECT_EQ(st[i], kLiteRtStatusErrorFileIO) << i;
    }
  }

  // Case 2: Submit real requests first, THEN inject permanent EBADF, queue
  // extra unsubmitted requests, and destroy. Submitted requests must still
  // complete from the CQ ring with real data (never failed early), while
  // unsubmitted requests fail immediately with FileIO.
  g_fail_enter.store(false, std::memory_order_release);
  constexpr size_t kSubmitted = 4;
  constexpr size_t kUnsubmitted = 2;
  AlignedBuffer buf((kSubmitted + kUnsubmitted) * layout.record_stride,
                    layout.record_alignment);
  std::vector<LiteRtStatus> st(kSubmitted + kUnsubmitted,
                               kLiteRtStatusErrorUnknown);
  {
    auto source = io_uring_internal::OpenIoUringExpertRecordSourceForTesting(
        bank.range(), layout, FileSourceOptions{}, 16, hooks);
    ASSERT_TRUE(source.HasValue()) << source.Error().Message();
    for (size_t i = 0; i < kSubmitted; ++i) {
      (*source)->ReadRecordAsync(
          static_cast<uint32_t>(i), buf.data() + i * layout.record_stride,
          [&, i](LiteRtStatus s) { st[i] = s; });
    }
    // Submit the first batch to the kernel cleanly.
    (*source)->PollCompletions();
    // Flip enter to permanent EBADF and queue 2 unsubmitted reads.
    g_fail_enter.store(true, std::memory_order_release);
    for (size_t i = kSubmitted; i < kSubmitted + kUnsubmitted; ++i) {
      (*source)->ReadRecordAsync(
          static_cast<uint32_t>(i), buf.data() + i * layout.record_stride,
          [&, i](LiteRtStatus s) { st[i] = s; });
    }
    // Poll fails the 2 unsubmitted immediately; destructor drains any
    // remaining submitted requests from the CQ ring.
    (*source)->PollCompletions();
    for (size_t i = kSubmitted; i < kSubmitted + kUnsubmitted; ++i) {
      EXPECT_EQ(st[i], kLiteRtStatusErrorFileIO) << i;
    }
  }
  g_fail_enter.store(false, std::memory_order_release);
  for (size_t i = 0; i < kSubmitted; ++i) {
    EXPECT_EQ(st[i], kLiteRtStatusOk) << i;
    ASSERT_EQ(
        0, std::memcmp(buf.data() + i * layout.record_stride,
                       MakeSyntheticExpertRecord(layout, kSeed,
                                                 static_cast<uint32_t>(i))
                           .data(),
                       layout.record_stride))
        << i;
  }
}
#endif  // defined(__linux__) && defined(__NR_io_uring_enter)

}  // namespace
}  // namespace weight_loader::streaming
