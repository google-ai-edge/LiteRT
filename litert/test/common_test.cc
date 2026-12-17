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

#include "litert/test/common.h"

#include <cstdlib>
#include <filesystem>  // NOLINT
#include <fstream>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/test/matchers.h"

namespace litert::testing {
namespace {

using ::testing::EndsWith;
using ::testing::Eq;

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name_)) {
      had_old_ = true;
      old_value_ = old;
    }
    if (value != nullptr) {
      SetEnv(name_, value);
    } else {
      UnsetEnv(name_);
    }
  }

  ~ScopedEnvVar() {
    if (had_old_) {
      SetEnv(name_, old_value_.c_str());
    } else {
      UnsetEnv(name_);
    }
  }

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  static void SetEnv(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, /*overwrite=*/1);
#endif
  }

  static void UnsetEnv(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
  }

  const char* name_;
  bool had_old_ = false;
  std::string old_value_;
};

std::filesystem::path ExpectedRunfilesPath(const std::filesystem::path& srcdir,
                                           absl::string_view rel_path) {
  if constexpr (!IsOss()) {
    // This use of g3 is OK because it is inside !IsOss.
    const char* const g3 =
        "google"
        "3";
    return srcdir / g3 / "third_party" / "odml" / "litert" / "litert" /
           rel_path;
  } else {
    return srcdir / "litert" / "litert" / rel_path;
  }
}

std::filesystem::path ExpectedFallbackPath(absl::string_view rel_path) {
#ifdef __ANDROID__
  const std::filesystem::path base_dir = "/data/local/tmp/runfiles";
#else
  const std::filesystem::path base_dir;
#endif
  std::filesystem::path fallback;
  if constexpr (!IsOss()) {
    fallback =
        base_dir / "third_party" / "odml" / "litert" / "litert" / rel_path;
  } else {
    fallback = base_dir / "litert" / rel_path;
  }
  return std::filesystem::absolute(fallback);
}

TEST(CommonTest, GetTestFilePathResolvesExistingRunfilesData) {
  const std::string path = GetTestFilePath("simple_model.tflite");

  EXPECT_TRUE(std::filesystem::exists(path));
  EXPECT_THAT(std::filesystem::path(path).generic_string(),
              EndsWith("litert/test/testdata/simple_model.tflite"));
}

TEST(CommonTest, GetLiteRtPathUsesTestSrcDirWhenFileExists) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto tmp_dir, UniqueTestDirectory::Create());
  const std::filesystem::path srcdir(tmp_dir.Str());
  constexpr absl::string_view kRelPath = "test/testdata/dummy_model.tflite";
  const std::filesystem::path expected = ExpectedRunfilesPath(srcdir, kRelPath);
  std::filesystem::create_directories(expected.parent_path());
  {
    std::ofstream ofs(expected);
    ASSERT_TRUE(ofs.good());
  }

  const std::string srcdir_str = srcdir.string();
  ScopedEnvVar env("TEST_SRCDIR", srcdir_str.c_str());

  EXPECT_THAT(std::filesystem::path(GetLiteRtPath(kRelPath)),
              Eq(std::filesystem::absolute(expected)));
  EXPECT_THAT(std::filesystem::path(GetTestFilePath("dummy_model.tflite")),
              Eq(std::filesystem::absolute(expected)));
}

TEST(CommonTest, GetLiteRtPathFallsBackWhenFileMissingFromRunfiles) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto tmp_dir, UniqueTestDirectory::Create());
  const std::string srcdir(tmp_dir.Str());
  ScopedEnvVar env("TEST_SRCDIR", srcdir.c_str());
  constexpr absl::string_view kRelPath = "test/testdata/non_existent.tflite";

  EXPECT_THAT(std::filesystem::path(GetLiteRtPath(kRelPath)),
              Eq(ExpectedFallbackPath(kRelPath)));
  EXPECT_THAT(std::filesystem::path(GetTestFilePath("non_existent.tflite")),
              Eq(ExpectedFallbackPath(kRelPath)));
}

TEST(CommonTest, GetLiteRtPathFallsBackWhenTestSrcDirUnset) {
  ScopedEnvVar env("TEST_SRCDIR", nullptr);
  constexpr absl::string_view kRelPath = "test/testdata/non_existent.tflite";

  EXPECT_THAT(std::filesystem::path(GetLiteRtPath(kRelPath)),
              Eq(ExpectedFallbackPath(kRelPath)));
  EXPECT_THAT(std::filesystem::path(GetTestFilePath("non_existent.tflite")),
              Eq(ExpectedFallbackPath(kRelPath)));
}

TEST(CommonTest, GetLiteRtPathFallsBackWhenTestSrcDirEmpty) {
  ScopedEnvVar env("TEST_SRCDIR", "");
  constexpr absl::string_view kRelPath = "test/testdata/non_existent.tflite";

  EXPECT_THAT(std::filesystem::path(GetLiteRtPath(kRelPath)),
              Eq(ExpectedFallbackPath(kRelPath)));
  EXPECT_THAT(std::filesystem::path(GetTestFilePath("non_existent.tflite")),
              Eq(ExpectedFallbackPath(kRelPath)));
}

}  // namespace
}  // namespace litert::testing
