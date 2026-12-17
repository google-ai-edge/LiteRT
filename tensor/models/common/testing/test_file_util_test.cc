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

#include "tensor/models/common/testing/test_file_util.h"

#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17)
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl

namespace litert::tensor::models::common::testing {
namespace {

namespace fs = std::filesystem;

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

TEST(TestFileUtilTest, JoinPathJoinsTwoAndThreeSegments) {
  EXPECT_EQ(JoinPath("a", "b"), (fs::path("a") / "b").string());
  EXPECT_EQ(JoinPath("a", "b", "c"), (fs::path("a") / "b" / "c").string());
}

TEST(TestFileUtilTest, WriteAndReadBinaryRoundTrip) {
  const std::string path = JoinPath(::testing::TempDir(), "roundtrip.bin");
  std::string payload("ab\0cd\r\n\xff", 8);
  ASSERT_THAT(WriteFileContents(path, payload), IsOk());
  EXPECT_THAT(ReadFileContents(path), IsOkAndHolds(payload));
}

TEST(TestFileUtilTest, ReadRejectsDirectoryAndMissingFile) {
  const std::string dir = JoinPath(::testing::TempDir(), "subdir");
  fs::create_directories(dir);
  EXPECT_THAT(ReadFileContents(dir),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ReadFileContents(JoinPath(dir, "missing.txt")),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(TestFileUtilTest, WriteFailsOnNonExistentParentDir) {
  const std::string path =
      JoinPath(::testing::TempDir(), "no_such_parent_dir", "out.bin");
  EXPECT_THAT(WriteFileContents(path, "data"),
              StatusIs(absl::StatusCode::kInternal));
}

#if !defined(_WIN32)
TEST(TestFileUtilTest, TestSrcPathResolvesWithAndWithoutWorkspace) {
  const fs::path root = fs::path(::testing::TempDir()) / "srcdir_probe";
  const fs::path target = root / "tensor/models/foo/bar.txt";
  fs::create_directories(target.parent_path());
  ASSERT_THAT(WriteFileContents(target.string(), "ok"), IsOk());

  auto save_env = [](const char* name) -> std::optional<std::string> {
    const char* v = std::getenv(name);
    if (v == nullptr) return std::nullopt;
    return std::string(v);
  };
  const auto prev_srcdir = save_env("TEST_SRCDIR");
  const auto prev_ws = save_env("TEST_WORKSPACE");
  absl::Cleanup restore = [&]() {
    if (prev_srcdir.has_value()) {
      setenv("TEST_SRCDIR", prev_srcdir->c_str(), 1);
    } else {
      unsetenv("TEST_SRCDIR");
    }
    if (prev_ws.has_value()) {
      setenv("TEST_WORKSPACE", prev_ws->c_str(), 1);
    } else {
      unsetenv("TEST_WORKSPACE");
    }
  };

  // Absolute paths pass through unchanged.
  EXPECT_EQ(TestSrcPath(target.string()), target.string());

  // TEST_SRCDIR without TEST_WORKSPACE still checks tensor/models/<rel>.
  setenv("TEST_SRCDIR", root.c_str(), 1);
  unsetenv("TEST_WORKSPACE");
  EXPECT_EQ(TestSrcPath("foo/bar.txt"), target.string());

  // TEST_SRCDIR + TEST_WORKSPACE resolves under srcdir/workspace/tensor/models.
  const fs::path ws_target = root / "ws" / "tensor/models/foo/baz.txt";
  fs::create_directories(ws_target.parent_path());
  ASSERT_THAT(WriteFileContents(ws_target.string(), "ok"), IsOk());
  setenv("TEST_WORKSPACE", "ws", 1);
  EXPECT_EQ(TestSrcPath("foo/baz.txt"), ws_target.string());
}
#endif

}  // namespace
}  // namespace litert::tensor::models::common::testing
