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

#include "weight_loader/streaming/overlapped_expert_record_source.h"

#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <thread>  // NOLINT(build/c++11)

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {
namespace {

#if defined(_WIN32)
using stream_testing::AlignedBuffer;

constexpr RecordGeometry kGeometry{4096, 8192, 4096, 2, 4096};

// A region zero and two records, each with its own byte pattern.
WeightFileRange WriteBank(const std::string& path, uint64_t offset) {
  std::ofstream file(path, std::ios::binary);
  file << std::string(offset, 'p') << std::string(4096, 'h')
       << std::string(8192, 'a') << std::string(8192, 'b');
  file.close();
  EXPECT_TRUE(file.good()) << path;
  WeightFileRange range;
  range.path = path.c_str();
  range.offset = offset;
  range.length = kGeometry.bank_bytes();
  return range;
}

TEST(OverlappedRecordSourceTest, PollsPrefixesAndOverflowQueue) {
  const std::string path = testing::TempDir() + "/overlapped.bin";
  const auto range = WriteBank(path, 4096);
  for (auto mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
    SCOPED_TRACE(static_cast<int>(mode));
    FileSourceOptions options;
    options.direct_io = mode;
    AlignedBuffer dst(2 * kGeometry.record_stride, 4096);
    int callbacks = 0;
    auto source = OpenOverlappedRecordSource(range, kGeometry, options, 1);
    ASSERT_TRUE(source.HasValue()) << source.Error().Message();
    auto& reader = **source;
    EXPECT_TRUE(reader.is_polling());
    EXPECT_EQ(reader.PollCompletions(), 0);
    EXPECT_EQ(reader.geometry().base_offset, 4096);
    EXPECT_EQ(reader.layout().num_experts, 2);
    EXPECT_EQ(reader.ReadRegionZero(1, dst.data(), 4096),
              kLiteRtStatusErrorInvalidArgument);
    ASSERT_EQ(reader.ReadRegionZero(0, dst.data(), 4096), kLiteRtStatusOk);
    EXPECT_EQ(dst.data()[0], 'h');
    ASSERT_EQ(reader.ReadRecord(0, dst.data()), kLiteRtStatusOk);
    reader.ReadRecordPrefixAsync(1, dst.data(), 4096, [&](LiteRtStatus status) {
      EXPECT_EQ(status, kLiteRtStatusOk);
      EXPECT_GT(reader.counters().reads, 1);
      ++callbacks;
    });
    reader.ReadRecordAsync(0, dst.data() + 8192, [&](LiteRtStatus status) {
      EXPECT_EQ(status, kLiteRtStatusOk);
      ++callbacks;
    });
    EXPECT_EQ(callbacks, 0);
    EXPECT_EQ(reader.in_flight(), 2);
    size_t polled = 0;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (reader.in_flight() && std::chrono::steady_clock::now() < deadline) {
      polled += reader.PollCompletions();
      std::this_thread::yield();
    }
    ASSERT_EQ(reader.in_flight(), 0);
    EXPECT_EQ(polled, 2);
    EXPECT_EQ(callbacks, 2);
    EXPECT_EQ(dst.data()[4095], 'b');
    EXPECT_EQ(dst.data()[4096], 'a');  // Prefix did not overwrite the tail.
    EXPECT_EQ(dst.data()[16383], 'a');
    EXPECT_EQ(reader.counters().reads, 3);
    EXPECT_EQ(reader.counters().bytes_read, 24576);
    EXPECT_EQ(reader.counters().read_errors, 0);
  }
}

TEST(OverlappedRecordSourceTest, ShortCompletionFailsTheRead) {
  const std::string path = testing::TempDir() + "/overlapped_short.bin";
  const auto range = WriteBank(path, 0);
  FileSourceOptions options;
  options.direct_io = DirectIoMode::kOff;
  AlignedBuffer dst(8192, 4096);
  LiteRtStatus result = kLiteRtStatusErrorUnknown;
  auto source = OpenOverlappedRecordSource(range, kGeometry, options);
  ASSERT_TRUE(source.HasValue()) << source.Error().Message();
  std::ofstream truncated(path, std::ios::binary | std::ios::trunc);
  truncated << std::string(16384, 'x');  // Half of the last record is missing.
  truncated.close();
  ASSERT_TRUE(truncated.good());
  (*source)->ReadRecordAsync(1, dst.data(),
                             [&](LiteRtStatus status) { result = status; });
  source->reset();
  EXPECT_EQ(result, kLiteRtStatusErrorFileIO);
}

TEST(OverlappedRecordSourceTest, UnalignedBankFallsBackUnlessRequired) {
  const std::string path = testing::TempDir() + "/overlapped_unaligned.bin";
  const auto range = WriteBank(path, 1);
  FileSourceOptions required;
  required.direct_io = DirectIoMode::kRequired;
  auto direct = OpenOverlappedRecordSource(range, kGeometry, required);
  ASSERT_FALSE(direct.HasValue());
  EXPECT_EQ(direct.Error().Status(), kLiteRtStatusErrorFileIO);
  auto source = OpenOverlappedRecordSource(range, kGeometry, {});
  ASSERT_TRUE(source.HasValue()) << source.Error().Message();
  EXPECT_FALSE((*source)->direct_io());
  AlignedBuffer dst(8192, 4096);
  LiteRtStatus result = kLiteRtStatusErrorUnknown;
  (*source)->ReadRecordPrefixAsync(1, dst.data(), 4095,
                                   [&](LiteRtStatus s) { result = s; });
  EXPECT_EQ(result, kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ((*source)->in_flight(), 0);
  (*source)->ReadRecordAsync(1, dst.data(),
                             [&](LiteRtStatus s) { result = s; });
  source->reset();  // Destruction drains even an unsubmitted read.
  ASSERT_EQ(result, kLiteRtStatusOk);
  EXPECT_EQ(dst.data()[8191], 'b');
}

#else

TEST(OverlappedRecordSourceTest, StubReturnsUnsupportedOffWindows) {
  auto source = OpenOverlappedRecordSource({}, {}, {});
  ASSERT_FALSE(source.HasValue());
  EXPECT_EQ(source.Error().Status(), kLiteRtStatusErrorUnsupported);
}

#endif  // defined(_WIN32)

}  // namespace
}  // namespace weight_loader::streaming
