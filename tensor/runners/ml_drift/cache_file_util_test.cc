/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/runners/ml_drift/cache_file_util.h"

#include <string>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl

namespace litert::tensor {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::MatchesRegex;
using ::testing::Ne;

TEST(CacheFileUtilTest, RandomTempSuffixIsRandomHex) {
  const std::string a = RandomTempSuffix();
  EXPECT_THAT(a, MatchesRegex("[0-9a-f]{32}"));
  EXPECT_THAT(RandomTempSuffix(), Ne(a));
}

#if !defined(_WIN32)
// A fresh directory under the test's temporary directory.
std::string MakeTestDir(const std::string& name, mode_t mode) {
  const std::string dir = absl::StrCat(::testing::TempDir(), "/", name);
  mkdir(dir.c_str(), 0700);
  chmod(dir.c_str(), mode);
  return dir;
}

void WriteFile(const std::string& path, mode_t mode) {
  const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, mode);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "data", 4), 4);
  close(fd);
  chmod(path.c_str(), mode);
}

TEST(CacheFileUtilTest, OpensAPrivateDirectoryAndRegularFile) {
  const std::string dir = MakeTestDir("private", 0700);
  const std::string path = absl::StrCat(dir, "/cache.bin");
  WriteFile(path, 0600);
  absl::StatusOr<ValidatedParentDir> parent = OpenValidatedParentDir(path);
  ASSERT_THAT(parent, IsOk());
  EXPECT_EQ(parent->file_name, "cache.bin");
  absl::StatusOr<int> fd =
      OpenValidatedCacheFileForRead(parent->fd, parent->file_name, path);
  ASSERT_THAT(fd, IsOk());
  close(*fd);
  EXPECT_THAT(OpenValidatedCacheFileForRead(parent->fd, "missing.bin", path),
              StatusIs(absl::StatusCode::kNotFound));
  close(parent->fd);
}

TEST(CacheFileUtilTest, RejectsADirectoryWritableByOtherUsers) {
  const std::string dir = MakeTestDir("world_writable", 0777);
  EXPECT_THAT(OpenValidatedParentDir(absl::StrCat(dir, "/cache.bin")),
              StatusIs(absl::StatusCode::kPermissionDenied));
  // A sticky directory (like `/tmp`) is fine.
  chmod(dir.c_str(), 01777);
  absl::StatusOr<ValidatedParentDir> parent =
      OpenValidatedParentDir(absl::StrCat(dir, "/cache.bin"));
  ASSERT_THAT(parent, IsOk());
  close(parent->fd);
}

TEST(CacheFileUtilTest, RejectsSymlinksFifosAndSharedFiles) {
  const std::string dir = MakeTestDir("files", 0700);
  const std::string target = absl::StrCat(dir, "/target.bin");
  WriteFile(target, 0600);
  const std::string link = absl::StrCat(dir, "/link.bin");
  ASSERT_EQ(symlink(target.c_str(), link.c_str()), 0);
  const std::string fifo = absl::StrCat(dir, "/fifo.bin");
  ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
  const std::string shared = absl::StrCat(dir, "/shared.bin");
  WriteFile(shared, 0666);

  absl::StatusOr<ValidatedParentDir> parent = OpenValidatedParentDir(link);
  ASSERT_THAT(parent, IsOk());
  EXPECT_THAT(OpenValidatedCacheFileForRead(parent->fd, "link.bin", link),
              StatusIs(absl::StatusCode::kPermissionDenied));
  // Doesn't block on the FIFO.
  EXPECT_THAT(OpenValidatedCacheFileForRead(parent->fd, "fifo.bin", fifo),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_THAT(OpenValidatedCacheFileForRead(parent->fd, "shared.bin", shared),
              StatusIs(absl::StatusCode::kPermissionDenied));
  close(parent->fd);
}

TEST(CacheFileUtilTest, RejectsInvalidPaths) {
  EXPECT_THAT(OpenValidatedParentDir(absl::StrCat(::testing::TempDir(), "/")),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(OpenValidatedParentDir(
                  absl::StrCat(::testing::TempDir(), "/missing/cache.bin")),
              StatusIs(absl::StatusCode::kNotFound));
}
#endif  // !defined(_WIN32)

}  // namespace
}  // namespace litert::tensor
