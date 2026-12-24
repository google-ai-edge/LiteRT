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

// The zero-copy scatter kernel on a device: what it writes is what the host
// memory it reads in place holds, byte for byte, and nothing around it.

#include "litert/vendors/nvidia/dispatch/zero_copy_scatter_kernel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"

namespace {

// What the device buffer holds where nothing was written, and the bytes kept
// free on both sides of every destination.
constexpr uint8_t kFill = 0xA5;
constexpr size_t kGuard = 64;

// One entry of a launch: its bytes, and what its destination's and its
// source's addresses are modulo 16.
struct Piece {
  size_t bytes;
  size_t dst_misalignment;
  size_t src_misalignment;
};

size_t AlignUp(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Where the pieces lie in a buffer whose address is a multiple of 64: each at
// its misalignment past a multiple of 64, at least kGuard bytes from the
// buffer's ends and from the next. `total` is the bytes of the buffer.
std::vector<size_t> Layout(const std::vector<Piece>& pieces, bool destinations,
                           size_t* total) {
  std::vector<size_t> offsets;
  size_t cursor = kGuard;
  for (const Piece& piece : pieces) {
    const size_t offset =
        AlignUp(cursor, 64) +
        (destinations ? piece.dst_misalignment : piece.src_misalignment);
    offsets.push_back(offset);
    cursor = offset + piece.bytes + kGuard;
  }
  *total = AlignUp(cursor, 64);
  return offsets;
}

// Pseudo-random bytes, none of them kFill: a written byte never looks like
// one that was not.
void FillPattern(uint8_t* bytes, size_t count, uint32_t seed) {
  uint32_t state = seed * 2654435761u + 12345u;
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    const uint8_t value = static_cast<uint8_t>(state >> 24);
    bytes[i] = value == kFill ? static_cast<uint8_t>(~kFill) : value;
  }
}

::testing::AssertionResult SameBytes(const std::vector<uint8_t>& actual,
                                     const std::vector<uint8_t>& expected) {
  if (actual.size() != expected.size()) {
    return ::testing::AssertionFailure()
           << actual.size() << " bytes for " << expected.size();
  }
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] != expected[i] && mismatches++ == 0) first = i;
  }
  if (mismatches == 0) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << mismatches << " of " << actual.size()
         << " bytes differ, the first at offset " << first << ": "
         << static_cast<int>(actual[first]) << " for "
         << static_cast<int>(expected[first]);
}

LiteRtNvidiaZeroCopyScatterEntry Entry(void* dst, const void* src,
                                       size_t bytes) {
  LiteRtNvidiaZeroCopyScatterEntry entry;
  entry.dst = dst;
  entry.src = src;
  entry.bytes = static_cast<uint32_t>(bytes);
  entry.reserved = 0;
  return entry;
}

// A decode step's five inputs with an attention mask of `mask` bytes: two
// embeddings, the mask, the position and the cache parameter.
std::vector<Piece> DecodeStep(size_t mask) {
  return {{8192, 0, 0}, {8192, 0, 0}, {mask, 0, 0}, {4, 0, 0}, {28, 0, 0}};
}

// What a host function on the stream does to a source once the test lets it.
struct SourceRewrite {
  std::atomic<bool> go{false};
  std::atomic<bool> done{false};
  uint8_t* source = nullptr;
  const uint8_t* replacement = nullptr;
  size_t bytes = 0;
};

void CUDART_CB RewriteSource(void* data) {
  auto* rewrite = static_cast<SourceRewrite*>(data);
  // Not for ever: a test that never lets it go fails on what it checks.
  for (int i = 0; i < 30000 && !rewrite->go.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::memcpy(rewrite->source, rewrite->replacement, rewrite->bytes);
  rewrite->done.store(true);
}

class ZeroCopyScatterKernelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device = 0;
    int major = 0;
    int can_map = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               device) != cudaSuccess ||
        cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device) !=
            cudaSuccess ||
        major < 8 || can_map == 0) {
      static_cast<void>(cudaGetLastError());
      GTEST_SKIP() << "Requires a device of compute capability 8.0 or newer "
                      "that maps host memory.";
    }
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
              cudaSuccess);
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
      EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
    if (device_ != nullptr) cudaFree(device_);
    if (host_ != nullptr) cudaFreeHost(host_);
  }

  // A device buffer of at least `device_bytes` and mapped host memory of at
  // least `host_bytes`, both at addresses that are multiples of 64.
  void Reserve(size_t device_bytes, size_t host_bytes) {
    if (device_bytes > device_bytes_) {
      if (device_ != nullptr) ASSERT_EQ(cudaFree(device_), cudaSuccess);
      device_ = nullptr;
      device_bytes_ = 0;
      void* pointer = nullptr;
      ASSERT_EQ(cudaMalloc(&pointer, device_bytes), cudaSuccess);
      device_ = static_cast<uint8_t*>(pointer);
      device_bytes_ = device_bytes;
      ASSERT_EQ(reinterpret_cast<uintptr_t>(device_) % 64, 0u);
    }
    if (host_bytes > host_bytes_) {
      if (host_ != nullptr) ASSERT_EQ(cudaFreeHost(host_), cudaSuccess);
      host_ = nullptr;
      host_device_ = nullptr;
      host_bytes_ = 0;
      void* pointer = nullptr;
      ASSERT_EQ(cudaHostAlloc(&pointer, host_bytes, cudaHostAllocMapped),
                cudaSuccess);
      host_ = static_cast<uint8_t*>(pointer);
      host_bytes_ = host_bytes;
      void* device_pointer = nullptr;
      ASSERT_EQ(cudaHostGetDevicePointer(&device_pointer, host_, 0),
                cudaSuccess);
      ASSERT_NE(device_pointer, nullptr);
      host_device_ = static_cast<const uint8_t*>(device_pointer);
      ASSERT_EQ(reinterpret_cast<uintptr_t>(host_) % 64, 0u);
      ASSERT_EQ(reinterpret_cast<uintptr_t>(host_device_) % 64, 0u);
    }
  }

  // Fills the first `bytes` of the device buffer with kFill, on the stream.
  void FillDevice(size_t bytes) {
    ASSERT_EQ(cudaMemsetAsync(device_, kFill, bytes, stream_), cudaSuccess);
  }

  // The first `bytes` of the device buffer, once the stream is done.
  std::vector<uint8_t> ReadDevice(size_t bytes) {
    std::vector<uint8_t> actual(bytes, 0);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(actual.data(), device_, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    return actual;
  }

  // One launch of the pieces, from mapped host memory of a pattern of `seed`
  // into a device buffer of kFill: the pieces hold the pattern and every other
  // byte of the buffer, the guards on both sides of each piece among them,
  // holds kFill. With `pending_error`, an earlier call of the thread has left
  // an error behind when the launch is made: the launch succeeds all the
  // same, and leaves none.
  void LaunchAndCheck(const std::vector<Piece>& pieces, uint32_t seed,
                      bool pending_error = false) {
    size_t dst_total = 0;
    size_t src_total = 0;
    const std::vector<size_t> dst_offsets =
        Layout(pieces, /*destinations=*/true, &dst_total);
    const std::vector<size_t> src_offsets =
        Layout(pieces, /*destinations=*/false, &src_total);
    ASSERT_NO_FATAL_FAILURE(Reserve(dst_total, src_total));
    FillPattern(host_, src_total, seed);
    ASSERT_NO_FATAL_FAILURE(FillDevice(dst_total));
    std::vector<uint8_t> expected(dst_total, kFill);
    std::vector<LiteRtNvidiaZeroCopyScatterEntry> entries;
    for (size_t i = 0; i < pieces.size(); ++i) {
      ASSERT_EQ(reinterpret_cast<uintptr_t>(device_ + dst_offsets[i]) % 16,
                pieces[i].dst_misalignment);
      ASSERT_EQ(reinterpret_cast<uintptr_t>(host_device_ + src_offsets[i]) % 16,
                pieces[i].src_misalignment);
      entries.push_back(Entry(device_ + dst_offsets[i],
                              host_device_ + src_offsets[i], pieces[i].bytes));
      std::memcpy(expected.data() + dst_offsets[i], host_ + src_offsets[i],
                  pieces[i].bytes);
    }
    if (pending_error) {
      ASSERT_EQ(cudaMalloc(nullptr, 16), cudaErrorInvalidValue);
      ASSERT_EQ(cudaPeekAtLastError(), cudaErrorInvalidValue);
    }
    ASSERT_EQ(
        LiteRtNvidiaLaunchZeroCopyScatter(
            entries.data(), static_cast<int32_t>(entries.size()), stream_),
        cudaSuccess);
    if (pending_error) {
      EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
    EXPECT_TRUE(SameBytes(ReadDevice(dst_total), expected));
  }

  cudaStream_t stream_ = nullptr;
  uint8_t* device_ = nullptr;
  size_t device_bytes_ = 0;
  uint8_t* host_ = nullptr;
  // The device's address of host_.
  const uint8_t* host_device_ = nullptr;
  size_t host_bytes_ = 0;
};

// K1: every size around the 16-byte vectors and the 4-byte words, at
// destinations and sources that are multiples of 16, of 4 only, and odd.
TEST_F(ZeroCopyScatterKernelTest, CopiesEverySizeAtEveryAlignment) {
  uint32_t seed = 1;
  for (const size_t bytes :
       {size_t{1}, size_t{3}, size_t{4}, size_t{7}, size_t{15}, size_t{16},
        size_t{17}, size_t{28}, size_t{31}, size_t{32}, size_t{33}, size_t{255},
        size_t{4096}, size_t{8192}, size_t{65536}}) {
    for (const size_t dst_misalignment :
         {size_t{0}, size_t{1}, size_t{4}, size_t{13}}) {
      for (const size_t src_misalignment :
           {size_t{0}, size_t{1}, size_t{4}, size_t{13}}) {
        SCOPED_TRACE(::testing::Message()
                     << bytes << " bytes, destination at " << dst_misalignment
                     << " and source at " << src_misalignment << " modulo 16");
        ASSERT_NO_FATAL_FAILURE(LaunchAndCheck(
            {{bytes, dst_misalignment, src_misalignment}}, seed++));
      }
    }
  }
}

// K2: the inputs of a decode step, at contexts of 2k to 256k tokens, in one
// launch each.
TEST_F(ZeroCopyScatterKernelTest, CopiesADecodeStepInOneLaunch) {
  uint32_t seed = 1000;
  for (const size_t mask :
       {size_t{2048}, size_t{65536}, size_t{131072}, size_t{262144}}) {
    SCOPED_TRACE(::testing::Message() << "mask of " << mask << " bytes");
    ASSERT_NO_FATAL_FAILURE(LaunchAndCheck(DecodeStep(mask), seed++));
  }
}

// K2: as many entries as a launch holds, of every size and alignment.
TEST_F(ZeroCopyScatterKernelTest, CopiesSixteenMixedEntriesInOneLaunch) {
  const size_t sizes[kLiteRtNvidiaZeroCopyScatterMaxEntries] = {
      1, 3, 4, 7, 15, 16, 17, 28, 31, 32, 33, 255, 4096, 8192, 65536, 100003};
  const size_t misalignments[4] = {0, 1, 4, 13};
  std::vector<Piece> pieces;
  for (int i = 0; i < kLiteRtNvidiaZeroCopyScatterMaxEntries; ++i) {
    pieces.push_back({sizes[i], misalignments[i % 4], misalignments[i / 4]});
  }
  ASSERT_NO_FATAL_FAILURE(LaunchAndCheck(pieces, 2000));
  // And the largest first: the blocks are the largest entry's, wherever it
  // is.
  std::reverse(pieces.begin(), pieces.end());
  ASSERT_NO_FATAL_FAILURE(LaunchAndCheck(pieces, 2001));
}

// K3: one entry over several blocks (65,536 bytes: 4), over as many as a
// launch has (262,144 bytes: 16), and over more than that (1,048,581 bytes),
// by vectors, by words and by bytes.
TEST_F(ZeroCopyScatterKernelTest, CopiesLargeEntriesOverSeveralBlocks) {
  uint32_t seed = 3000;
  for (const size_t bytes : {size_t{65536}, size_t{262144}, size_t{1048581}}) {
    for (const Piece& piece : {Piece{bytes, 0, 0}, Piece{bytes, 4, 8},
                               Piece{bytes, 1, 13}, Piece{bytes, 13, 13}}) {
      SCOPED_TRACE(::testing::Message()
                   << piece.bytes << " bytes, destination at "
                   << piece.dst_misalignment << " and source at "
                   << piece.src_misalignment << " modulo 16");
      ASSERT_NO_FATAL_FAILURE(LaunchAndCheck({piece}, seed++));
    }
  }
}

// K4.
TEST_F(ZeroCopyScatterKernelTest, RejectsInvalidArgumentsAndWritesNothing) {
  constexpr size_t kBytes = 4096;
  ASSERT_NO_FATAL_FAILURE(Reserve(kBytes, kBytes));
  FillPattern(host_, kBytes, 4000);
  ASSERT_NO_FATAL_FAILURE(FillDevice(kBytes));
  const auto expect_invalid =
      [this](const std::vector<LiteRtNvidiaZeroCopyScatterEntry>& entries,
             int32_t count) {
        EXPECT_EQ(
            LiteRtNvidiaLaunchZeroCopyScatter(entries.data(), count, stream_),
            cudaErrorInvalidValue);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
      };
  const auto valid = [this](size_t index) {
    return Entry(device_ + 64 + index * 64, host_device_ + index * 64, 16);
  };

  {
    SCOPED_TRACE("a negative count");
    expect_invalid({valid(0)}, -1);
  }
  {
    SCOPED_TRACE("more entries than a launch holds");
    std::vector<LiteRtNvidiaZeroCopyScatterEntry> entries;
    for (int i = 0; i <= kLiteRtNvidiaZeroCopyScatterMaxEntries; ++i) {
      entries.push_back(valid(static_cast<size_t>(i)));
    }
    expect_invalid(entries, kLiteRtNvidiaZeroCopyScatterMaxEntries + 1);
  }
  {
    SCOPED_TRACE("no entries for a count");
    EXPECT_EQ(LiteRtNvidiaLaunchZeroCopyScatter(nullptr, 1, stream_),
              cudaErrorInvalidValue);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }
  {
    SCOPED_TRACE("a null destination");
    expect_invalid({valid(0), Entry(nullptr, host_device_ + 64, 16)}, 2);
  }
  {
    SCOPED_TRACE("a null source");
    expect_invalid({valid(0), Entry(device_ + 128, nullptr, 16)}, 2);
  }
  {
    SCOPED_TRACE("an empty entry");
    expect_invalid({valid(0), Entry(device_ + 128, host_device_ + 64, 0)}, 2);
    expect_invalid({Entry(device_ + 128, host_device_ + 64, 0)}, 1);
  }
  {
    SCOPED_TRACE("an entry of more bytes than the kernel counts");
    LiteRtNvidiaZeroCopyScatterEntry huge = valid(1);
    huge.bytes = kLiteRtNvidiaZeroCopyScatterMaxEntryBytes + 1u;
    expect_invalid({valid(0), huge}, 2);
    huge.bytes = 0xffffffffu;
    expect_invalid({huge}, 1);
  }
  {
    SCOPED_TRACE("destinations that share one byte");
    expect_invalid({Entry(device_ + 64, host_device_, 64),
                    Entry(device_ + 127, host_device_ + 64, 64)},
                   2);
    expect_invalid({Entry(device_ + 127, host_device_ + 64, 64),
                    Entry(device_ + 64, host_device_, 64)},
                   2);
  }
  {
    SCOPED_TRACE("the same destination twice");
    expect_invalid({Entry(device_ + 64, host_device_, 64),
                    Entry(device_ + 64, host_device_ + 64, 64)},
                   2);
  }
  {
    SCOPED_TRACE("a destination within another, the third of three");
    expect_invalid({Entry(device_ + 64, host_device_, 256),
                    Entry(device_ + 1024, host_device_ + 256, 16),
                    Entry(device_ + 100, host_device_ + 512, 1)},
                   3);
  }
  {
    SCOPED_TRACE("a source that is its destination");
    expect_invalid({Entry(device_ + 256, device_ + 256, 64)}, 1);
  }
  {
    SCOPED_TRACE("a source that ends in its destination");
    expect_invalid({Entry(device_ + 256, device_ + 256 - 63, 64)}, 1);
    expect_invalid({Entry(device_ + 256, device_ + 256 + 63, 64)}, 1);
  }
  {
    SCOPED_TRACE("a source in the destination of another entry");
    expect_invalid({Entry(device_ + 512, host_device_, 64),
                    Entry(device_ + 1024, device_ + 512 + 48, 64)},
                   2);
    expect_invalid({Entry(device_ + 1024, device_ + 512 + 48, 64),
                    Entry(device_ + 512, host_device_, 64)},
                   2);
  }
  // Nothing was launched: no byte of the device buffer changed.
  EXPECT_TRUE(
      SameBytes(ReadDevice(kBytes), std::vector<uint8_t>(kBytes, kFill)));

  // No entry is no launch, and no error.
  EXPECT_EQ(LiteRtNvidiaLaunchZeroCopyScatter(nullptr, 0, stream_),
            cudaSuccess);
  const LiteRtNvidiaZeroCopyScatterEntry unused = valid(0);
  EXPECT_EQ(LiteRtNvidiaLaunchZeroCopyScatter(&unused, 0, stream_),
            cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_TRUE(
      SameBytes(ReadDevice(kBytes), std::vector<uint8_t>(kBytes, kFill)));

  // What is next to a destination is not in it: destinations that touch, and
  // a source in device memory that ends where a destination starts, are one
  // launch.
  std::vector<uint8_t> expected(kBytes, kFill);
  ASSERT_EQ(cudaMemcpyAsync(device_ + 2048, host_, 64, cudaMemcpyHostToDevice,
                            stream_),
            cudaSuccess);
  std::memcpy(expected.data() + 2048, host_, 64);
  const LiteRtNvidiaZeroCopyScatterEntry touching[2] = {
      Entry(device_ + 2112, host_device_ + 64, 64),
      Entry(device_ + 3000, device_ + 2048, 64),
  };
  ASSERT_EQ(LiteRtNvidiaLaunchZeroCopyScatter(touching, 2, stream_),
            cudaSuccess);
  std::memcpy(expected.data() + 2112, host_ + 64, 64);
  std::memcpy(expected.data() + 3000, host_, 64);
  EXPECT_TRUE(SameBytes(ReadDevice(kBytes), expected));
}

// K5: the source is read when the kernel runs, not when it is launched. A
// host function ahead of the launch on the stream holds the stream until the
// launch has returned, and then rewrites the source.
TEST_F(ZeroCopyScatterKernelTest, ReadsTheSourceWhenItRuns) {
  for (const size_t bytes : {size_t{28}, size_t{8192}, size_t{65536}}) {
    SCOPED_TRACE(::testing::Message() << bytes << " bytes");
    const size_t total = AlignUp(bytes + 2 * kGuard, 64);
    ASSERT_NO_FATAL_FAILURE(Reserve(total, total));
    FillPattern(host_, total, 5000);
    std::vector<uint8_t> replacement(bytes);
    FillPattern(replacement.data(), bytes, 5001);
    ASSERT_NE(std::memcmp(host_ + kGuard, replacement.data(), bytes), 0);
    const std::vector<uint8_t> launched(host_ + kGuard, host_ + kGuard + bytes);

    SourceRewrite rewrite;
    rewrite.source = host_ + kGuard;
    rewrite.replacement = replacement.data();
    rewrite.bytes = bytes;
    ASSERT_NO_FATAL_FAILURE(FillDevice(total));
    ASSERT_EQ(cudaLaunchHostFunc(stream_, RewriteSource, &rewrite),
              cudaSuccess);
    const LiteRtNvidiaZeroCopyScatterEntry entry =
        Entry(device_ + kGuard, host_device_ + kGuard, bytes);
    const cudaError_t status =
        LiteRtNvidiaLaunchZeroCopyScatter(&entry, 1, stream_);
    // The launch has returned, and the source is what it was.
    EXPECT_FALSE(rewrite.done.load());
    EXPECT_EQ(std::memcmp(host_ + kGuard, launched.data(), bytes), 0);
    rewrite.go.store(true);
    // Before anything else: the host function uses what this scope owns.
    const cudaError_t synchronized = cudaStreamSynchronize(stream_);
    ASSERT_EQ(status, cudaSuccess);
    ASSERT_EQ(synchronized, cudaSuccess);
    EXPECT_TRUE(rewrite.done.load());

    std::vector<uint8_t> expected(total, kFill);
    std::memcpy(expected.data() + kGuard, replacement.data(), bytes);
    EXPECT_TRUE(SameBytes(ReadDevice(total), expected));
  }
}

// K6: launches on one stream run in their order, so the later of two that
// write the same bytes wins.
TEST_F(ZeroCopyScatterKernelTest, TheLaterLaunchToTheSameBytesWins) {
  constexpr size_t kBytes = 1024;
  ASSERT_NO_FATAL_FAILURE(Reserve(kBytes, kBytes));
  FillPattern(host_, kBytes, 6000);
  ASSERT_NO_FATAL_FAILURE(FillDevice(kBytes));
  std::vector<uint8_t> expected(kBytes, kFill);

  // [64, 164) from the first source, then [114, 214) from the second.
  const LiteRtNvidiaZeroCopyScatterEntry first =
      Entry(device_ + 64, host_device_, 100);
  const LiteRtNvidiaZeroCopyScatterEntry second =
      Entry(device_ + 114, host_device_ + 256, 100);
  ASSERT_EQ(LiteRtNvidiaLaunchZeroCopyScatter(&first, 1, stream_), cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchZeroCopyScatter(&second, 1, stream_),
            cudaSuccess);
  std::memcpy(expected.data() + 64, host_, 100);
  std::memcpy(expected.data() + 114, host_ + 256, 100);

  // The same 64 bytes three times: the third source stays.
  for (size_t i = 0; i < 3; ++i) {
    const LiteRtNvidiaZeroCopyScatterEntry same =
        Entry(device_ + 512, host_device_ + 512 + i * 64, 64);
    ASSERT_EQ(LiteRtNvidiaLaunchZeroCopyScatter(&same, 1, stream_),
              cudaSuccess);
  }
  std::memcpy(expected.data() + 512, host_ + 512 + 2 * 64, 64);
  EXPECT_TRUE(SameBytes(ReadDevice(kBytes), expected));
}

// K8: the status of a launch is its own. An error that an earlier runtime
// call of the thread left pending (here an allocation without a pointer for
// its result) is not the launch's, and is not left pending either.
TEST_F(ZeroCopyScatterKernelTest, AnErrorPendingOnTheThreadIsNotTheLaunchs) {
  uint32_t seed = 8000;
  for (const size_t mask : {size_t{2048}, size_t{262144}}) {
    SCOPED_TRACE(::testing::Message() << "mask of " << mask << " bytes");
    ASSERT_NO_FATAL_FAILURE(
        LaunchAndCheck(DecodeStep(mask), seed++, /*pending_error=*/true));
  }
  // And a launch with none pending leaves none.
  ASSERT_NO_FATAL_FAILURE(LaunchAndCheck(DecodeStep(2048), seed));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// K7: what a decode step's uploads cost as five copies and as one launch,
// each with the wait for the stream. Printed, never asserted, and only when
// LITERT_NVIDIA_ZERO_COPY_SCATTER_TIMING is set.
TEST_F(ZeroCopyScatterKernelTest, TimesADecodeStepAgainstItsCopies) {
  const char* timing = std::getenv("LITERT_NVIDIA_ZERO_COPY_SCATTER_TIMING");
  if (timing == nullptr || timing[0] == '\0') return;
  constexpr int kWarmups = 50;
  constexpr int kRounds = 400;
  for (const size_t mask :
       {size_t{2048}, size_t{65536}, size_t{131072}, size_t{262144}}) {
    const std::vector<Piece> pieces = DecodeStep(mask);
    size_t dst_total = 0;
    size_t src_total = 0;
    const std::vector<size_t> dst_offsets =
        Layout(pieces, /*destinations=*/true, &dst_total);
    const std::vector<size_t> src_offsets =
        Layout(pieces, /*destinations=*/false, &src_total);
    ASSERT_NO_FATAL_FAILURE(Reserve(dst_total, src_total));
    FillPattern(host_, src_total, 7000);
    ASSERT_NO_FATAL_FAILURE(FillDevice(dst_total));
    std::vector<LiteRtNvidiaZeroCopyScatterEntry> entries;
    size_t bytes = 0;
    for (size_t i = 0; i < pieces.size(); ++i) {
      entries.push_back(Entry(device_ + dst_offsets[i],
                              host_device_ + src_offsets[i], pieces[i].bytes));
      bytes += pieces[i].bytes;
    }
    std::vector<double> copies_us;
    std::vector<double> scatter_us;
    for (int round = 0; round < kWarmups + kRounds; ++round) {
      const auto copies_start = std::chrono::steady_clock::now();
      for (size_t i = 0; i < pieces.size(); ++i) {
        ASSERT_EQ(
            cudaMemcpyAsync(device_ + dst_offsets[i], host_ + src_offsets[i],
                            pieces[i].bytes, cudaMemcpyHostToDevice, stream_),
            cudaSuccess);
      }
      ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
      const auto scatter_start = std::chrono::steady_clock::now();
      ASSERT_EQ(
          LiteRtNvidiaLaunchZeroCopyScatter(
              entries.data(), static_cast<int32_t>(entries.size()), stream_),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
      const auto scatter_end = std::chrono::steady_clock::now();
      if (round < kWarmups) continue;
      copies_us.push_back(std::chrono::duration<double, std::micro>(
                              scatter_start - copies_start)
                              .count());
      scatter_us.push_back(
          std::chrono::duration<double, std::micro>(scatter_end - scatter_start)
              .count());
    }
    // The medians: a round that the system interrupted does not count.
    std::sort(copies_us.begin(), copies_us.end());
    std::sort(scatter_us.begin(), scatter_us.end());
    std::printf(
        "ZERO_COPY_SCATTER_BENCH bytes=%zu copies_us=%.2f "
        "scatter_us=%.2f\n",
        bytes, copies_us[copies_us.size() / 2],
        scatter_us[scatter_us.size() / 2]);
    std::fflush(stdout);
  }
}

}  // namespace
