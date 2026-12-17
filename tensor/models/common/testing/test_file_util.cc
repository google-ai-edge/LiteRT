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

#include <cstddef>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <ios>
#include <optional>
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::models::common::testing {
namespace {

namespace fs = std::filesystem;

bool PathExists(const fs::path& path) {
  std::error_code ec;
  return fs::exists(path, ec);
}

std::optional<std::string> TryRoot(const fs::path& root, const fs::path& rel) {
  for (const fs::path& candidate : {
           root / "tensor/models" / rel,
           root / "third_party/odml/litert/tensor/models" / rel,
           root / rel,
       }) {
    if (PathExists(candidate)) {
      return candidate.string();
    }
  }
  return std::nullopt;
}

}  // namespace

std::string JoinPath(absl::string_view a, absl::string_view b) {
  return (fs::path(a.begin(), a.end()) / fs::path(b.begin(), b.end())).string();
}

std::string JoinPath(absl::string_view a, absl::string_view b,
                     absl::string_view c) {
  return (fs::path(a.begin(), a.end()) / fs::path(b.begin(), b.end()) /
          fs::path(c.begin(), c.end()))
      .string();
}

std::string TestSrcPath(absl::string_view rel_path) {
  const fs::path rel(rel_path.begin(), rel_path.end());
  if (rel.is_absolute()) {
    return rel.string();
  }

  const char* test_srcdir = std::getenv("TEST_SRCDIR");
  const char* test_workspace = std::getenv("TEST_WORKSPACE");
  if (test_srcdir != nullptr && test_srcdir[0] != '\0') {
    const fs::path srcdir(test_srcdir);
    if (test_workspace != nullptr && test_workspace[0] != '\0') {
      if (auto found = TryRoot(srcdir / test_workspace, rel);
          found.has_value()) {
        return *std::move(found);
      }
    }
    if (auto found = TryRoot(srcdir, rel); found.has_value()) {
      return *std::move(found);
    }
  }

  const char* runfiles_dir = std::getenv("RUNFILES_DIR");
  if (runfiles_dir != nullptr && runfiles_dir[0] != '\0') {
    const fs::path rfdir(runfiles_dir);
    if (test_workspace != nullptr && test_workspace[0] != '\0') {
      if (auto found = TryRoot(rfdir / test_workspace, rel);
          found.has_value()) {
        return *std::move(found);
      }
    }
    if (auto found = TryRoot(rfdir, rel); found.has_value()) {
      return *std::move(found);
    }
  }

  if (auto found = TryRoot(fs::path(), rel); found.has_value()) {
    return *std::move(found);
  }

  if (test_srcdir != nullptr && test_srcdir[0] != '\0') {
    const fs::path srcdir(test_srcdir);
    if (test_workspace != nullptr && test_workspace[0] != '\0') {
      return (srcdir / test_workspace / "tensor/models" / rel).string();
    }
    return (srcdir / rel).string();
  }
  return (fs::path("tensor/models") / rel).string();
}

absl::StatusOr<std::string> ReadFileContents(absl::string_view path) {
  const fs::path fs_path(path.begin(), path.end());
  std::error_code ec;
  if (fs::is_directory(fs_path, ec)) {
    return absl::InvalidArgumentError(
        absl::StrCat("cannot read directory ", path));
  }
  std::ifstream in(fs_path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return absl::NotFoundError(absl::StrCat("failed to open ", path));
  }
  std::string contents;
  char buf[4096];
  while (in.read(buf, sizeof(buf)) || in.gcount() > 0) {
    contents.append(buf, static_cast<size_t>(in.gcount()));
  }
  if (in.bad() || (!in.eof() && in.fail())) {
    return absl::InternalError(absl::StrCat("failed to read ", path));
  }
  return contents;
}

absl::Status WriteFileContents(absl::string_view path,
                               absl::string_view contents) {
  std::ofstream out(std::string(path),
                    std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return absl::InternalError(absl::StrCat("failed to open ", path));
  }
  out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  out.close();
  if (!out.good()) {
    return absl::InternalError(absl::StrCat("failed to write ", path));
  }
  return absl::OkStatus();
}

}  // namespace litert::tensor::models::common::testing
