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

#include "weight_loader/streaming/direct_io_file.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif  // defined(_WIN32)

#include <algorithm>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {
namespace {

using stream_testing::AlignedBuffer;

// The byte at `offset` of every test file.
uint8_t ByteAt(uint64_t offset) {
  return static_cast<uint8_t>((offset * 131 + (offset >> 8) * 7 + 3) & 0xFF);
}

// Writes a file of `size` bytes and returns its path.
std::string WriteFile(const std::string& name, size_t size) {
  const std::string path = testing::TempDir() + "/" + name;
  std::vector<uint8_t> bytes(size);
  for (size_t i = 0; i < size; ++i) {
    bytes[i] = ByteAt(i);
  }
  std::FILE* file = std::fopen(path.c_str(), "wb");
  EXPECT_NE(file, nullptr);
  if (file != nullptr) {
    EXPECT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file), bytes.size());
    EXPECT_EQ(std::fclose(file), 0);
  }
  return path;
}

WeightFileRange PathRange(const std::string& path, uint64_t offset = 0) {
  WeightFileRange range;
  range.path = path.c_str();
  range.offset = offset;
  return range;
}

// Expects the `size` bytes at `dst` to be those at `offset` of a test file.
void ExpectBytes(const uint8_t* dst, uint64_t offset, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    ASSERT_EQ(dst[i], ByteAt(offset + i)) << "at offset " << offset + i;
  }
}

constexpr size_t kFileSize = 64 * 4096 + 1000;

TEST(DirectIoFileTest, BufferedReadsAtAnyOffsetAndSize) {
  const std::string path = WriteFile("direct_io_buffered.bin", kFileSize);
  auto file = DirectIoFile::Open(PathRange(path), DirectIoMode::kOff);
  ASSERT_TRUE(file.HasValue());
  EXPECT_FALSE((*file)->direct_io());
  EXPECT_EQ((*file)->size(), kFileSize);

  // Read into an odd address: buffered reads have no alignment to keep.
  std::vector<uint8_t> buffer(3 * 4096 + 17, 0xCC);
  struct Read {
    uint64_t offset;
    size_t size;
  };
  for (const Read& read :
       {Read{0, 1}, Read{3, 10}, Read{4095, 2}, Read{4096, 4096},
        Read{8191, 4097}, Read{12345, buffer.size() - 1},
        Read{kFileSize - 1, 1}, Read{kFileSize - 1000, 1000}}) {
    SCOPED_TRACE(read.offset);
    ASSERT_EQ((*file)->ReadAt(read.offset, buffer.data() + 1, read.size),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(
        ExpectBytes(buffer.data() + 1, read.offset, read.size));
  }
  // A read of nothing reads nothing.
  EXPECT_EQ((*file)->ReadAt(5, buffer.data(), 0), kLiteRtStatusOk);
  EXPECT_EQ((*file)->ReadAt(0, nullptr, 16), kLiteRtStatusErrorInvalidArgument);
}

TEST(DirectIoFileTest, AReadPastTheEndFails) {
  const std::string path = WriteFile("direct_io_end.bin", kFileSize);
  auto file = DirectIoFile::Open(PathRange(path), DirectIoMode::kOff);
  ASSERT_TRUE(file.HasValue());
  std::vector<uint8_t> buffer(8192, 0xCC);
  // The last bytes of the file, and one more: not a short success.
  EXPECT_EQ((*file)->ReadAt(kFileSize - 10, buffer.data(), 11),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ((*file)->ReadAt(kFileSize, buffer.data(), 1),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ((*file)->ReadAt(kFileSize + 4096, buffer.data(), 4096),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ((*file)->ReadAt(uint64_t{1} << 40, buffer.data(), 4096),
            kLiteRtStatusErrorFileIO);
  // Up to the end is fine.
  EXPECT_EQ((*file)->ReadAt(kFileSize - 10, buffer.data(), 10),
            kLiteRtStatusOk);
}

TEST(DirectIoFileTest, OpenErrors) {
  // A range that names no file.
  WeightFileRange nothing;
  auto none = DirectIoFile::Open(nothing, DirectIoMode::kAuto);
  ASSERT_FALSE(none.HasValue());
  EXPECT_EQ(none.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  // A path that does not exist.
  const std::string missing = testing::TempDir() + "/no_such_file.bin";
  for (const DirectIoMode mode :
       {DirectIoMode::kAuto, DirectIoMode::kRequired, DirectIoMode::kOff}) {
    auto file = DirectIoFile::Open(PathRange(missing), mode);
    ASSERT_FALSE(file.HasValue());
    EXPECT_EQ(file.Error().Status(), kLiteRtStatusErrorFileIO);
  }
#if !defined(_WIN32)
  // A directory is not a file of records.
  const std::string directory = testing::TempDir();
  for (const DirectIoMode mode :
       {DirectIoMode::kAuto, DirectIoMode::kRequired, DirectIoMode::kOff}) {
    auto file = DirectIoFile::Open(PathRange(directory), mode);
    ASSERT_FALSE(file.HasValue());
    EXPECT_EQ(file.Error().Status(), kLiteRtStatusErrorFileIO);
  }
  // Neither is a pipe.
  int pipe_fds[2];
  ASSERT_EQ(pipe(pipe_fds), 0);
  WeightFileRange pipe_range;
  pipe_range.fd = pipe_fds[0];
  auto from_pipe = DirectIoFile::Open(pipe_range, DirectIoMode::kAuto);
  ASSERT_FALSE(from_pipe.HasValue());
  EXPECT_EQ(from_pipe.Error().Status(), kLiteRtStatusErrorFileIO);
  EXPECT_EQ(close(pipe_fds[0]), 0);
  EXPECT_EQ(close(pipe_fds[1]), 0);
  // A descriptor that is not open.
  WeightFileRange bad_fd;
  bad_fd.fd = 987654;
  auto closed = DirectIoFile::Open(bad_fd, DirectIoMode::kAuto);
  ASSERT_FALSE(closed.HasValue());
  EXPECT_EQ(closed.Error().Status(), kLiteRtStatusErrorFileIO);
#endif
}

TEST(DirectIoFileTest, OffIsNeverDirect) {
  const std::string path = WriteFile("direct_io_off.bin", kFileSize);
  auto file = DirectIoFile::Open(PathRange(path), DirectIoMode::kOff);
  ASSERT_TRUE(file.HasValue());
  EXPECT_FALSE((*file)->direct_io());
}

TEST(DirectIoFileTest, AMisalignedRangeIsNeverDirect) {
  const std::string path = WriteFile("direct_io_misaligned.bin", kFileSize);
  for (const uint64_t offset : {1u, 100u, 512u, 4095u, 4097u, 8192u + 2048u}) {
    SCOPED_TRACE(offset);
    // The reads of a bank at this offset cannot be direct: with kAuto they
    // are buffered, with kRequired opening fails.
    auto file =
        DirectIoFile::Open(PathRange(path, offset), DirectIoMode::kAuto);
    ASSERT_TRUE(file.HasValue());
    EXPECT_FALSE((*file)->direct_io());
    std::vector<uint8_t> buffer(4096);
    ASSERT_EQ((*file)->ReadAt(offset, buffer.data(), buffer.size()),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), offset, buffer.size()));

    auto required =
        DirectIoFile::Open(PathRange(path, offset), DirectIoMode::kRequired);
    ASSERT_FALSE(required.HasValue());
    EXPECT_EQ(required.Error().Status(), kLiteRtStatusErrorFileIO);
  }
}

// Direct I/O depends on the file system under the test's temporary directory
// (a memory file system has none). Where it is there, it must read right and
// insist on whole blocks; where it is not, kAuto must fall back and kRequired
// must fail.
TEST(DirectIoFileTest, DirectReadsWhereTheFileSystemHasThem) {
  const std::string path = WriteFile("direct_io_direct.bin", kFileSize);
  for (const uint64_t offset : {0u, 4096u, 16u * 4096u}) {
    SCOPED_TRACE(offset);
    auto required =
        DirectIoFile::Open(PathRange(path, offset), DirectIoMode::kRequired);
    auto automatic =
        DirectIoFile::Open(PathRange(path, offset), DirectIoMode::kAuto);
    ASSERT_TRUE(automatic.HasValue());
    // kAuto gets direct I/O exactly when kRequired can have it.
    EXPECT_EQ((*automatic)->direct_io(), required.HasValue());
    if (!required.HasValue()) {
      EXPECT_EQ(required.Error().Status(), kLiteRtStatusErrorFileIO);
      std::printf("No direct I/O in %s: buffered fallback checked.\n",
                  testing::TempDir().c_str());
      continue;
    }
    std::printf("Direct I/O in %s.\n", testing::TempDir().c_str());
    DirectIoFile& file = **required;
    EXPECT_TRUE(file.direct_io());
    EXPECT_EQ(file.size(), kFileSize);
    AlignedBuffer buffer(4 * 4096, 4096);
    // Whole blocks at block offsets into block-aligned memory.
    ASSERT_EQ(file.ReadAt(offset, buffer.data(), 4096), kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), offset, 4096));
    ASSERT_EQ(file.ReadAt(offset + 8192, buffer.data() + 4096, 3 * 4096),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(
        ExpectBytes(buffer.data() + 4096, offset + 8192, 3 * 4096));
    // Anything else is refused, not read through some slower path.
    EXPECT_EQ(file.ReadAt(offset + 1, buffer.data(), 4096),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(file.ReadAt(offset, buffer.data() + 1, 4096),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(file.ReadAt(offset, buffer.data() + 512, 4096),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(file.ReadAt(offset, buffer.data(), 4095),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(file.ReadAt(offset, buffer.data(), 512),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(file.ReadAt(offset, nullptr, 4096),
              kLiteRtStatusErrorInvalidArgument);
    // The last block of the file is cut short: the read fails.
    EXPECT_EQ(file.ReadAt(64 * 4096, buffer.data(), 4096),
              kLiteRtStatusErrorFileIO);
    EXPECT_EQ(file.ReadAt(65 * 4096, buffer.data(), 4096),
              kLiteRtStatusErrorFileIO);
  }
}

TEST(DirectIoFileTest, ManyThreadsReadAtOnce) {
  const std::string path = WriteFile("direct_io_threads.bin", kFileSize);
  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    auto opened = DirectIoFile::Open(PathRange(path), mode);
    ASSERT_TRUE(opened.HasValue());
    DirectIoFile* file = opened->get();
    std::vector<int> failures(8, 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([file, t, &failures] {
        AlignedBuffer buffer(4096, 4096);
        for (int i = 0; i < 500; ++i) {
          const uint64_t offset = uint64_t{4096} * ((i * 7 + t * 13) % 64);
          if (file->ReadAt(offset, buffer.data(), 4096) != kLiteRtStatusOk) {
            ++failures[t];
            continue;
          }
          for (size_t b = 0; b < 4096; ++b) {
            if (buffer.data()[b] != ByteAt(offset + b)) {
              ++failures[t];
              break;
            }
          }
        }
      });
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    for (int t = 0; t < 8; ++t) {
      EXPECT_EQ(failures[t], 0) << "thread " << t;
    }
  }
}

// A range that starts where the file has no whole block (at its cut last
// block, past its end, or so far out that the end of the block does not fit
// 64 bits) is opened like any other, without a read to try; reads there fail.
TEST(DirectIoFileTest, ARangeWithoutABlockOpensAndItsReadsFail) {
  const std::string path = WriteFile("direct_io_no_block.bin", kFileSize);
  const bool has_direct_io =
      DirectIoFile::Open(PathRange(path), DirectIoMode::kRequired).HasValue();
  constexpr uint64_t kLastBlockOf64Bits = ~uint64_t{0} - 4095;
  for (const uint64_t offset :
       {uint64_t{64} * 4096, uint64_t{1} << 40, kLastBlockOf64Bits}) {
    SCOPED_TRACE(offset);
    auto automatic =
        DirectIoFile::Open(PathRange(path, offset), DirectIoMode::kAuto);
    ASSERT_TRUE(automatic.HasValue());
    EXPECT_EQ((*automatic)->direct_io(), has_direct_io);
    EXPECT_EQ((*automatic)->size(), kFileSize);
    auto required =
        DirectIoFile::Open(PathRange(path, offset), DirectIoMode::kRequired);
    EXPECT_EQ(required.HasValue(), has_direct_io);
    auto buffered =
        DirectIoFile::Open(PathRange(path, offset), DirectIoMode::kOff);
    ASSERT_TRUE(buffered.HasValue());
    AlignedBuffer buffer(4096, 4096);
    EXPECT_EQ((*automatic)->ReadAt(offset, buffer.data(), 4096),
              kLiteRtStatusErrorFileIO);
    EXPECT_EQ((*buffered)->ReadAt(offset, buffer.data(), 4096),
              kLiteRtStatusErrorFileIO);
    // What the file has is still read.
    ASSERT_EQ((*automatic)->ReadAt(0, buffer.data(), 4096), kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), 0, 4096));
  }
}

// The handle pool of the platforms whose handles do one read at a time, with
// integers for handles.
using IntPool = direct_io_internal::ExclusiveHandlePool<int>;

// Runs `threads` threads that each take and return a handle `rounds` times,
// and counts the times a thread got a handle that another one held.
int CountSharedHandles(IntPool* pool, int max_handle, int threads, int rounds) {
  std::vector<std::atomic<bool>> held(max_handle + 1);
  for (std::atomic<bool>& flag : held) {
    flag.store(false);
  }
  std::atomic<int> shared{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&] {
      for (int i = 0; i < rounds; ++i) {
        const int handle = pool->Acquire();
        if (handle < 0 || handle > max_handle || held[handle].exchange(true)) {
          ++shared;
        } else {
          std::this_thread::yield();
          held[handle].store(false);
        }
        pool->Release(handle);
      }
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return shared.load();
}

TEST(DirectIoFileTest, HandlePoolGivesEachThreadAHandleOfItsOwn) {
  // Handle 0 and up to three more; after that, opening fails.
  std::atomic<int> opened{0};
  std::atomic<int> open_calls{0};
  IntPool pool(0, [&](int* handle) {
    ++open_calls;
    const int next = ++opened;
    if (next > 3) {
      return false;
    }
    *handle = next;
    return true;
  });
  EXPECT_EQ(CountSharedHandles(&pool, /*max_handle=*/3, /*threads=*/8,
                               /*rounds=*/2000),
            0);
  // The handles are distinct, the first one is among them, and there are no
  // more than could be opened.
  std::vector<int> handles = pool.handles();
  std::sort(handles.begin(), handles.end());
  ASSERT_FALSE(handles.empty());
  ASSERT_LE(handles.size(), 4u);
  for (size_t i = 0; i < handles.size(); ++i) {
    EXPECT_EQ(handles[i], static_cast<int>(i));
  }
  // Once opening has failed it is not tried again.
  const int calls = open_calls.load();
  EXPECT_EQ(CountSharedHandles(&pool, 3, 8, 200), 0);
  if (calls > 3) {
    EXPECT_EQ(open_calls.load(), calls);
  }
  EXPECT_LE(pool.handles().size(), 4u);
}

TEST(DirectIoFileTest, HandlePoolWithOneHandleMakesReadersWait) {
  // No second handle can be opened: the readers take turns with the first.
  std::atomic<int> open_calls{0};
  IntPool pool(7, [&](int* /*handle*/) {
    ++open_calls;
    return false;
  });

  // While this thread holds the handle, another one finds that it cannot
  // open a second and waits; it gets the handle when it is returned.
  ASSERT_EQ(pool.Acquire(), 7);
  std::atomic<int> got{-1};
  std::thread waiter([&] {
    got.store(pool.Acquire());
    pool.Release(7);
  });
  while (open_calls.load() == 0) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(got.load(), -1);
  pool.Release(7);
  waiter.join();
  EXPECT_EQ(got.load(), 7);
  EXPECT_EQ(open_calls.load(), 1);

  // Many readers: never two with the handle, and no more attempts to open.
  EXPECT_EQ(CountSharedHandles(&pool, /*max_handle=*/7, /*threads=*/8,
                               /*rounds=*/1000),
            0);
  EXPECT_THAT(pool.handles(), testing::ElementsAre(7));
  EXPECT_EQ(open_calls.load(), 1);
}

// A pool that can always open: a thread that finds no idle handle gets a new
// one, and returned handles are used again.
TEST(DirectIoFileTest, HandlePoolReusesReturnedHandles) {
  std::atomic<int> opened{0};
  IntPool pool(0, [&](int* handle) {
    *handle = ++opened;
    return true;
  });
  EXPECT_EQ(pool.Acquire(), 0);
  EXPECT_EQ(pool.Acquire(), 1);
  EXPECT_EQ(pool.Acquire(), 2);
  pool.Release(1);
  EXPECT_EQ(pool.Acquire(), 1);
  pool.Release(0);
  pool.Release(2);
  pool.Release(1);
  EXPECT_THAT(pool.handles(), testing::ElementsAre(0, 1, 2));
  EXPECT_EQ(opened.load(), 2);
}

// Statistics that a read must overwrite, whatever it does.
OsReadStats StaleStats() {
  OsReadStats stats;
  stats.syscalls = 77;
  stats.short_reads = 77;
  return stats;
}

// A read of whole blocks at a block offset is one call to the operating
// system, buffered or direct.
TEST(DirectIoFileTest, AlignedReadIsOneSyscall) {
  const std::string path = WriteFile("direct_io_syscalls.bin", kFileSize);
  for (const DirectIoMode mode : {DirectIoMode::kOff, DirectIoMode::kAuto}) {
    auto opened = DirectIoFile::Open(PathRange(path), mode);
    ASSERT_TRUE(opened.HasValue());
    DirectIoFile& file = **opened;
    SCOPED_TRACE(testing::Message() << "mode " << static_cast<int>(mode)
                                    << " direct " << file.direct_io());
    AlignedBuffer buffer(8 * 4096, 4096);
    for (const size_t blocks : {size_t{1}, size_t{2}, size_t{8}}) {
      SCOPED_TRACE(blocks);
      std::memset(buffer.data(), 0xCC, buffer.size());
      OsReadStats stats = StaleStats();
      ASSERT_EQ(file.ReadAt(4096, buffer.data(), blocks * 4096, &stats),
                kLiteRtStatusOk);
      ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), 4096, blocks * 4096));
      EXPECT_EQ(stats.syscalls, 1);
      EXPECT_EQ(stats.short_reads, 0);
    }
    // A read of nothing and a read that is refused make no call.
    OsReadStats stats = StaleStats();
    EXPECT_EQ(file.ReadAt(4096, buffer.data(), 0, &stats), kLiteRtStatusOk);
    EXPECT_EQ(stats.syscalls, 0);
    EXPECT_EQ(stats.short_reads, 0);
    stats = StaleStats();
    EXPECT_EQ(file.ReadAt(4096, nullptr, 4096, &stats),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(stats.syscalls, 0);
    EXPECT_EQ(stats.short_reads, 0);
    // The statistics are optional: no pointer, and the read without one.
    std::memset(buffer.data(), 0xCC, buffer.size());
    ASSERT_EQ(file.ReadAt(8192, buffer.data(), 4096, nullptr), kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), 8192, 4096));
    ASSERT_EQ(file.ReadAt(12288, buffer.data() + 4096, 8192), kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data() + 4096, 12288, 8192));
  }
}

TEST(DirectIoFileTest, FailedReadReportsItsSyscalls) {
  const std::string path = WriteFile("direct_io_failed.bin", kFileSize);
  auto buffered = DirectIoFile::Open(PathRange(path), DirectIoMode::kOff);
  ASSERT_TRUE(buffered.HasValue());
  std::vector<uint8_t> bytes(8192, 0xCC);
  // The last ten bytes of the file and one more: one call gets the ten, the
  // next one meets the end of the file.
  OsReadStats stats = StaleStats();
  EXPECT_EQ((*buffered)->ReadAt(kFileSize - 10, bytes.data(), 11, &stats),
            kLiteRtStatusErrorFileIO);
  EXPECT_EQ(stats.syscalls, 2);
  EXPECT_EQ(stats.short_reads, 1);
  // At the end of the file, and beyond it: the one call that found nothing.
  for (const uint64_t offset : {uint64_t{kFileSize}, uint64_t{1} << 40}) {
    SCOPED_TRACE(offset);
    stats = StaleStats();
    EXPECT_EQ((*buffered)->ReadAt(offset, bytes.data(), 4096, &stats),
              kLiteRtStatusErrorFileIO);
    EXPECT_EQ(stats.syscalls, 1);
    EXPECT_EQ(stats.short_reads, 0);
  }

  // With direct I/O, where the file system has it: the last block of the file
  // is cut short.
  auto direct = DirectIoFile::Open(PathRange(path), DirectIoMode::kRequired);
  if (direct.HasValue()) {
    AlignedBuffer block(4096, 4096);
    for (const uint64_t offset : {uint64_t{64} * 4096, uint64_t{65} * 4096}) {
      SCOPED_TRACE(offset);
      stats = StaleStats();
      EXPECT_EQ((*direct)->ReadAt(offset, block.data(), 4096, &stats),
                kLiteRtStatusErrorFileIO);
      EXPECT_GE(stats.syscalls, 1);
      EXPECT_LE(stats.syscalls, 2);
      EXPECT_LE(stats.short_reads, 1);
    }
  }
}

// One read call of a scripted operating system: what it was asked.
struct ScriptedCall {
  uint64_t offset;
  size_t size;

  bool operator==(const ScriptedCall& other) const {
    return offset == other.offset && size == other.size;
  }
};

// Runs ReadFully() for `size` bytes at offset 100 of a test file against read
// calls that return `script`, one entry each. Returns its result, and the
// calls it made in `calls`.
bool ReadScripted(const std::vector<int64_t>& script, size_t size,
                  size_t max_chunk, std::vector<uint8_t>* dst,
                  OsReadStats* stats, std::vector<ScriptedCall>* calls) {
  size_t next = 0;
  dst->assign(size + 1, 0xCC);
  calls->clear();
  return direct_io_internal::ReadFully(
      [&](uint64_t offset, void* to, size_t n) -> int64_t {
        calls->push_back({offset, n});
        if (next >= script.size()) {
          ADD_FAILURE() << "read call " << next << " is not in the script";
          return direct_io_internal::kReadFailed;
        }
        const int64_t result = script[next++];
        for (int64_t i = 0; i < result && i < static_cast<int64_t>(n); ++i) {
          static_cast<uint8_t*>(to)[i] = ByteAt(offset + i);
        }
        return result;
      },
      100, dst->data(), size, max_chunk, stats);
}

// The accounting of ReadFully(), which every platform's file reads through:
// each row of the table at its declaration.
TEST(DirectIoFileTest, ReadFullyCountsShortAndInterruptedReads) {
  constexpr int64_t kFailed = direct_io_internal::kReadFailed;
  constexpr int64_t kInterrupted = direct_io_internal::kReadInterrupted;
  constexpr size_t kNoLimit = ~size_t{0};
  struct Case {
    const char* name;
    size_t size;
    size_t max_chunk;
    std::vector<int64_t> script;
    bool ok;
    uint32_t syscalls;
    uint32_t short_reads;
    std::vector<ScriptedCall> calls;
  };
  const Case cases[] = {
      {"all at once", 4096, kNoLimit, {4096}, true, 1, 0, {{100, 4096}}},
      {"a short read, then the rest",
       4096,
       kNoLimit,
       {1000, 3096},
       true,
       2,
       1,
       {{100, 4096}, {1100, 3096}}},
      {"two short reads",
       4096,
       kNoLimit,
       {1, 4094, 1},
       true,
       3,
       2,
       {{100, 4096}, {101, 4095}, {4195, 1}}},
      {"interrupted, then repeated",
       4096,
       kNoLimit,
       {kInterrupted, 4096},
       true,
       2,
       0,
       {{100, 4096}, {100, 4096}}},
      {"interrupted twice around a short read",
       4096,
       kNoLimit,
       {kInterrupted, 96, kInterrupted, 4000},
       true,
       4,
       1,
       {{100, 4096}, {100, 4096}, {196, 4000}, {196, 4000}}},
      {"the end of the file", 4096, kNoLimit, {0}, false, 1, 0, {{100, 4096}}},
      {"an error", 4096, kNoLimit, {kFailed}, false, 1, 0, {{100, 4096}}},
      {"a short read, then the end of the file",
       4096,
       kNoLimit,
       {1000, 0},
       false,
       2,
       1,
       {{100, 4096}, {1100, 3096}}},
      {"a short read, then an error",
       4096,
       kNoLimit,
       {1000, kFailed},
       false,
       2,
       1,
       {{100, 4096}, {1100, 3096}}},
      {"interrupted, then an error",
       4096,
       kNoLimit,
       {kInterrupted, kFailed},
       false,
       2,
       0,
       {{100, 4096}, {100, 4096}}},
      {"more bytes than asked is no read",
       4096,
       kNoLimit,
       {4097},
       false,
       1,
       0,
       {{100, 4096}}},
      // No call asks for more than the chunk, and a full chunk is not a short
      // read.
      {"split in chunks",
       10000,
       4096,
       {4096, 4096, 1808},
       true,
       3,
       0,
       {{100, 4096}, {4196, 4096}, {8292, 1808}}},
      {"a short read inside a chunk",
       8192,
       4096,
       {4096, 100, 3996},
       true,
       3,
       1,
       {{100, 4096}, {4196, 4096}, {4296, 3996}}},
      {"a chunk of the size of the read",
       4096,
       4096,
       {4096},
       true,
       1,
       0,
       {{100, 4096}}},
      {"nothing to read", 0, kNoLimit, {}, true, 0, 0, {}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    std::vector<uint8_t> dst;
    std::vector<ScriptedCall> calls;
    OsReadStats stats = StaleStats();
    EXPECT_EQ(ReadScripted(c.script, c.size, c.max_chunk, &dst, &stats, &calls),
              c.ok);
    EXPECT_EQ(stats.syscalls, c.syscalls);
    EXPECT_EQ(stats.short_reads, c.short_reads);
    EXPECT_EQ(calls, c.calls);
    // Every entry of the script was used.
    EXPECT_EQ(calls.size(), c.script.size());
    if (c.ok) {
      ASSERT_NO_FATAL_FAILURE(ExpectBytes(dst.data(), 100, c.size));
    }
    // Nothing is written beyond the bytes that were asked for.
    EXPECT_EQ(dst[c.size], 0xCC);

    // Without statistics the read is the same.
    std::vector<ScriptedCall> calls_without;
    EXPECT_EQ(ReadScripted(c.script, c.size, c.max_chunk, &dst,
                           /*stats=*/nullptr, &calls_without),
              c.ok);
    EXPECT_EQ(calls_without, c.calls);
    if (c.ok) {
      ASSERT_NO_FATAL_FAILURE(ExpectBytes(dst.data(), 100, c.size));
    }
  }
}

#if !defined(_WIN32)

// The loader's descriptor: this class must read through its own.
TEST(DirectIoFileTest, OpensFromADescriptorWithoutTouchingIt) {
  const std::string path = WriteFile("direct_io_fd.bin", kFileSize);
  for (const DirectIoMode mode : {DirectIoMode::kAuto, DirectIoMode::kOff}) {
    const int fd = open(path.c_str(), O_RDONLY);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(lseek(fd, 7, SEEK_SET), 7);
    const int flags = fcntl(fd, F_GETFL);
    ASSERT_NE(flags, -1);

    WeightFileRange range;
    range.fd = fd;  // No path.
    range.offset = 4096;
    auto opened = DirectIoFile::Open(range, mode);
    ASSERT_TRUE(opened.HasValue());
    EXPECT_EQ((*opened)->size(), kFileSize);
    AlignedBuffer buffer(8192, 4096);
    ASSERT_EQ((*opened)->ReadAt(4096, buffer.data(), 8192), kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), 4096, 8192));

    // The descriptor that was passed in: same position, same flags (no
    // O_DIRECT sneaked onto it), still open.
    EXPECT_EQ(lseek(fd, 0, SEEK_CUR), 7);
    EXPECT_EQ(fcntl(fd, F_GETFL), flags);
    // The file reads on after the caller closes its descriptor.
    ASSERT_EQ(close(fd), 0);
    std::memset(buffer.data(), 0xCC, 8192);
    ASSERT_EQ((*opened)->ReadAt(8192, buffer.data(), 4096), kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), 8192, 4096));
  }
}

TEST(DirectIoFileTest, ClosingTheFileLeavesTheCallersDescriptorOpen) {
  const std::string path = WriteFile("direct_io_fd_close.bin", kFileSize);
  const int fd = open(path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  {
    WeightFileRange range;
    range.fd = fd;
    auto opened = DirectIoFile::Open(range, DirectIoMode::kAuto);
    ASSERT_TRUE(opened.HasValue());
  }
  uint8_t byte = 0;
  EXPECT_EQ(pread(fd, &byte, 1, 5), 1);
  EXPECT_EQ(byte, ByteAt(5));
  EXPECT_EQ(close(fd), 0);
}

// A path that cannot be opened falls back to the descriptor.
TEST(DirectIoFileTest, FallsBackFromThePathToTheDescriptor) {
  const std::string path = WriteFile("direct_io_fd_fallback.bin", kFileSize);
  const int fd = open(path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  const std::string missing = testing::TempDir() + "/no_such_file.bin";
  WeightFileRange range;
  range.path = missing.c_str();
  range.fd = fd;
  auto opened = DirectIoFile::Open(range, DirectIoMode::kOff);
  ASSERT_TRUE(opened.HasValue());
  std::vector<uint8_t> buffer(100);
  ASSERT_EQ((*opened)->ReadAt(1234, buffer.data(), 100), kLiteRtStatusOk);
  ASSERT_NO_FATAL_FAILURE(ExpectBytes(buffer.data(), 1234, 100));
  EXPECT_EQ(close(fd), 0);
}

#endif  // !defined(_WIN32)

}  // namespace
}  // namespace weight_loader::streaming
