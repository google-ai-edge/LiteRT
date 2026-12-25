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

#include "litert/runtime/ahwb_buffer.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_event_type.h"
#include "litert/runtime/ahwb_wrapper.h"
#include "litert/runtime/event.h"

#if LITERT_HAS_SYNC_FENCE_SUPPORT
#include <fcntl.h>
#include <unistd.h>
#endif  // LITERT_HAS_SYNC_FENCE_SUPPORT

namespace litert::internal {
namespace {

constexpr size_t kBufferSize = 64;

// AHardwareBuffer_lock() takes ownership of its acquire fence fd and closes
// it. AhwbBuffer::Lock() must not hand over the fd that `event` owns, or
// ~LiteRtEventT closes the fd a second time (b/577170510).
TEST(AhwbBufferTest, LockKeepsEventFenceFdOpen) {
#if !LITERT_HAS_SYNC_FENCE_SUPPORT
  GTEST_SKIP() << "Sync fences are not supported on this platform";
#else
  if (!AhwbBuffer::IsSupported()) {
    GTEST_SKIP() << "AHardwareBuffers are not supported on this platform";
  }
  auto buffer = AhwbBuffer::Alloc(kBufferSize);
  ASSERT_TRUE(buffer.HasValue()) << buffer.Error().Message();

  // Use the read end of a pipe whose write end is closed as the event fd.
  // poll() reports it as ready at once, so a fence wait does not block.
  int pipe_fds[2];
  ASSERT_EQ(pipe(pipe_fds), 0);
  ASSERT_EQ(close(pipe_fds[1]), 0);

  LiteRtEventT event;
  event.type = LiteRtEventTypeSyncFenceFd;
  event.fd = pipe_fds[0];
  event.owns_fd = true;

  // The pipe fd is not a real sync fence, so the lock can fail. The fence
  // passed to AHardwareBuffer_lock() is consumed in both cases.
  auto host_addr = AhwbBuffer::Lock(buffer->ahwb, &event,
                                    kLiteRtTensorBufferLockModeReadWrite);
  if (host_addr.HasValue()) {
    EXPECT_TRUE(AhwbBuffer::Unlock(buffer->ahwb).HasValue());
  }

  EXPECT_NE(fcntl(event.fd, F_GETFD), -1)
      << "AhwbBuffer::Lock() let the event fence fd get closed";

  AhwbBuffer::Free(buffer->ahwb);
#endif  // !LITERT_HAS_SYNC_FENCE_SUPPORT
}

// A sync fence event with fd == -1 has no fence to wait for. dup(-1) fails, so
// AhwbBuffer::Lock() must pass -1 to AHardwareBuffer_lock() and succeed.
TEST(AhwbBufferTest, LockWithNoFenceEventSucceeds) {
  if (!AhwbBuffer::IsSupported()) {
    GTEST_SKIP() << "AHardwareBuffers are not supported on this platform";
  }
  auto buffer = AhwbBuffer::Alloc(kBufferSize);
  ASSERT_TRUE(buffer.HasValue()) << buffer.Error().Message();

  LiteRtEventT event = {.type = LiteRtEventTypeSyncFenceFd};

  auto host_addr = AhwbBuffer::Lock(buffer->ahwb, &event,
                                    kLiteRtTensorBufferLockModeReadWrite);
  ASSERT_TRUE(host_addr.HasValue()) << host_addr.Error().Message();
  EXPECT_NE(*host_addr, nullptr);
  EXPECT_TRUE(AhwbBuffer::Unlock(buffer->ahwb).HasValue());

  AhwbBuffer::Free(buffer->ahwb);
}

TEST(AhwbBufferTest, LockModesWriteReadAndReadWrite) {
  if (!AhwbBuffer::IsSupported()) {
    GTEST_SKIP() << "AHardwareBuffers are not supported on this platform";
  }
  auto buffer = AhwbBuffer::Alloc(kBufferSize);
  ASSERT_TRUE(buffer.HasValue()) << buffer.Error().Message();

  uint8_t expected[kBufferSize];
  for (size_t i = 0; i < kBufferSize; ++i) {
    expected[i] = static_cast<uint8_t>(i + 1);
  }

  auto write_addr = AhwbBuffer::Lock(buffer->ahwb, /*event=*/nullptr,
                                     kLiteRtTensorBufferLockModeWrite);
  ASSERT_TRUE(write_addr.HasValue()) << write_addr.Error().Message();
  ASSERT_NE(*write_addr, nullptr);
  std::memcpy(*write_addr, expected, kBufferSize);
  ASSERT_TRUE(AhwbBuffer::Unlock(buffer->ahwb).HasValue());

  auto read_addr = AhwbBuffer::Lock(buffer->ahwb, /*event=*/nullptr,
                                    kLiteRtTensorBufferLockModeRead);
  ASSERT_TRUE(read_addr.HasValue()) << read_addr.Error().Message();
  ASSERT_NE(*read_addr, nullptr);
  EXPECT_EQ(std::memcmp(*read_addr, expected, kBufferSize), 0);
  ASSERT_TRUE(AhwbBuffer::Unlock(buffer->ahwb).HasValue());

  auto rw_addr = AhwbBuffer::Lock(buffer->ahwb, /*event=*/nullptr,
                                  kLiteRtTensorBufferLockModeReadWrite);
  ASSERT_TRUE(rw_addr.HasValue()) << rw_addr.Error().Message();
  ASSERT_NE(*rw_addr, nullptr);
  EXPECT_EQ(std::memcmp(*rw_addr, expected, kBufferSize), 0);
  auto* rw_bytes = static_cast<uint8_t*>(*rw_addr);
  for (size_t i = 0; i < kBufferSize; ++i) {
    rw_bytes[i] ^= 0x5A;
    expected[i] ^= 0x5A;
  }
  ASSERT_TRUE(AhwbBuffer::Unlock(buffer->ahwb).HasValue());

  auto verify_addr = AhwbBuffer::Lock(buffer->ahwb, /*event=*/nullptr,
                                      kLiteRtTensorBufferLockModeRead);
  ASSERT_TRUE(verify_addr.HasValue()) << verify_addr.Error().Message();
  ASSERT_NE(*verify_addr, nullptr);
  EXPECT_EQ(std::memcmp(*verify_addr, expected, kBufferSize), 0);
  ASSERT_TRUE(AhwbBuffer::Unlock(buffer->ahwb).HasValue());

  AhwbBuffer::Free(buffer->ahwb);
}

TEST(AhwbBufferTest, ResolveLockUsagePreservesCachedUsageAndDirection) {
  const uint64_t cached_rw = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                             AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                             AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(cached_rw, kLiteRtTensorBufferLockModeRead),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN));
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(cached_rw, kLiteRtTensorBufferLockModeWrite),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(cached_rw,
                                         kLiteRtTensorBufferLockModeReadWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                                  AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN));
}

TEST(AhwbBufferTest, ResolveLockUsagePreservesRarelyUsageAndFallsBack) {
  const uint64_t rarely_rw = AHARDWAREBUFFER_USAGE_CPU_READ_RARELY |
                             AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY |
                             AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(rarely_rw, kLiteRtTensorBufferLockModeRead),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_RARELY));
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(rarely_rw, kLiteRtTensorBufferLockModeWrite),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(rarely_rw,
                                         kLiteRtTensorBufferLockModeReadWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_RARELY |
                                  AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));

  const uint64_t gpu_only = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(gpu_only, kLiteRtTensorBufferLockModeRead),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_RARELY));
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(gpu_only, kLiteRtTensorBufferLockModeWrite),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(gpu_only,
                                         kLiteRtTensorBufferLockModeReadWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_RARELY |
                                  AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));
}

TEST(AhwbBufferTest, ResolveLockUsageResolvesEachDirectionIndependently) {
  const uint64_t read_often_only = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                                   AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(read_often_only,
                                         kLiteRtTensorBufferLockModeRead),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(read_often_only,
                                         kLiteRtTensorBufferLockModeWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(read_often_only,
                                         kLiteRtTensorBufferLockModeReadWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                                  AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));

  const uint64_t write_often_only = AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                                    AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(write_often_only,
                                         kLiteRtTensorBufferLockModeRead),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_RARELY));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(write_often_only,
                                         kLiteRtTensorBufferLockModeWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(write_often_only,
                                         kLiteRtTensorBufferLockModeReadWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_RARELY |
                                  AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN));

  const uint64_t mixed_rw = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                            AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY |
                            AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(mixed_rw, kLiteRtTensorBufferLockModeRead),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN));
  EXPECT_EQ(
      AhwbBuffer::ResolveLockUsage(mixed_rw, kLiteRtTensorBufferLockModeWrite),
      static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));
  EXPECT_EQ(AhwbBuffer::ResolveLockUsage(mixed_rw,
                                         kLiteRtTensorBufferLockModeReadWrite),
            static_cast<uint64_t>(AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                                  AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY));
}

}  // namespace
}  // namespace litert::internal
