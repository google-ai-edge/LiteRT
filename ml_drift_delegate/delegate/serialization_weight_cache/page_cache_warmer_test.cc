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

#include "ml_drift_delegate/delegate/serialization_weight_cache/page_cache_warmer.h"

#include <fcntl.h>  // IWYU pragma: keep b/332641196

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>  // NOLINT(build/c++11): matches the other delegate tests.

#include "testing/base/public/gunit.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/file_util.h"

namespace ml_drift {
namespace {

// Larger than the chunks that the warmer reads, so that ranges span chunks.
constexpr size_t kFileSize = 10 * 1024 * 1024 + 123;

// Creates a file of `kFileSize` bytes and returns a descriptor to it, or an
// invalid descriptor on failure.
FileDescriptor CreateTestFile(const std::string& name) {
  const std::string path = testing::TempDir() + name;
  FileDescriptor fd =
      FileDescriptor::Open(path.c_str(),
                           O_CREAT | O_TRUNC | O_RDWR,  // NOLINT: b/332641196
                           0644);
  if (!fd.IsValid()) {
    return FileDescriptor();
  }
  const std::string data(kFileSize, 'x');
  if (!fd.Write(data.data(), data.size())) {
    return FileDescriptor();
  }
  return fd;
}

TEST(PageCacheWarmerTest, ReadsAllRanges) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = 100},
                    {.offset = 4096, .size = 9 * 1024 * 1024}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), 100 + 9 * 1024 * 1024);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, StopsReadingAtEndOfFile) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = kFileSize - 10, .size = 1000},
                    {.offset = 0, .size = 100}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  // The first range ends the read when it reaches the end of the file.
  EXPECT_EQ(warmer.bytes_read(), 10);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, IgnoresOffsetExceedingOffTMax) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd,
               {{.offset = std::numeric_limits<uint64_t>::max(), .size = 100}});
  warmer.Wait();

  EXPECT_EQ(warmer.bytes_read(), 0);
}

TEST(PageCacheWarmerTest, LeavesFileCursorUntouched) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  ASSERT_EQ(fd.SetPos(1234), 1234);
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), kFileSize);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
  EXPECT_EQ(fd.GetPos(), 1234);
}

TEST(PageCacheWarmerTest, KeepsReadingAfterCallerClosesFile) {
  FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  fd.Close();
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), kFileSize);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, StartRestartsFromZero) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;
  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Wait();
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  ASSERT_EQ(warmer.bytes_read(), kFileSize);
#else
  ASSERT_EQ(warmer.bytes_read(), 0);
#endif

  warmer.Start(fd, {{.offset = 0, .size = 50}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), 50);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, StartRestartsActiveRead) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Start(fd, {{.offset = 0, .size = 50}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), 50);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, StartAfterStopReadsAllRanges) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Stop();
  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), kFileSize);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, EmptyRangesResetsAndDoesNothing) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = 100}});
  warmer.Wait();
  warmer.Start(fd, {});
  warmer.Wait();

  EXPECT_EQ(warmer.bytes_read(), 0);
}

TEST(PageCacheWarmerTest, EnqueueAppendsWithoutCancellingActiveRead) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Enqueue(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Enqueue(fd, {{.offset = 0, .size = 50}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), kFileSize + 50);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, EnqueueAfterCompletedReadStartsNewWorker) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Enqueue(fd, {{.offset = 0, .size = 100}});
  warmer.Wait();
  warmer.Enqueue(fd, {{.offset = 100, .size = 200}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), 300);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, EnqueueAfterStopStartsNewWorker) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Stop();
  const uint64_t before = warmer.bytes_read();

  warmer.Enqueue(fd, {{.offset = 0, .size = 100}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), before + 100);
#else
  EXPECT_EQ(before, 0);
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, EnqueueEmptyOrInvalidIsIgnored) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = 100}});
  warmer.Wait();
  warmer.Enqueue(fd, {});
  warmer.Enqueue(FileDescriptor(), {{.offset = 0, .size = 50}});
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), 100);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST(PageCacheWarmerTest, StopEndsReadInProgress) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  warmer.Stop();

  // The read may or may not have finished before it was stopped.
  EXPECT_LE(warmer.bytes_read(), kFileSize);
}

TEST(PageCacheWarmerTest, DestructorEndsReadInProgress) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());

  PageCacheWarmer warmer;
  warmer.Start(fd, {{.offset = 0, .size = kFileSize}});
  // The test passes if destroying `warmer` doesn't crash or hang.
}

TEST(PageCacheWarmerTest, InvalidFileIsIgnored) {
  PageCacheWarmer warmer;

  warmer.Start(FileDescriptor(), {{.offset = 0, .size = 100}});
  warmer.Wait();

  EXPECT_EQ(warmer.bytes_read(), 0);
}

TEST(PageCacheWarmerTest, StopAndWaitWithoutStartDoNothing) {
  PageCacheWarmer warmer;

  warmer.Stop();
  warmer.Wait();

  EXPECT_EQ(warmer.bytes_read(), 0);
}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
TEST(PageCacheWarmerTest, ConcurrentStartEnqueueAndStopAreThreadSafe) {
  const FileDescriptor fd = CreateTestFile(__FUNCTION__);
  ASSERT_TRUE(fd.IsValid());
  PageCacheWarmer warmer;

  std::thread t1([&] {
    for (int i = 0; i < 30; ++i) {
      warmer.Start(fd, {{.offset = 0, .size = 1024 * 1024}});
      warmer.Enqueue(fd, {{.offset = 0, .size = 4096}});
    }
  });
  std::thread t2([&] {
    for (int i = 0; i < 30; ++i) {
      warmer.Stop();
      (void)warmer.bytes_read();
    }
  });
  t1.join();
  t2.join();
  warmer.Stop();
}
#endif  // !defined(_WIN32) && !defined(__EMSCRIPTEN__)

}  // namespace
}  // namespace ml_drift
