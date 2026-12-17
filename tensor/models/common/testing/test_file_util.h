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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEST_FILE_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEST_FILE_UTIL_H_

#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::models::common::testing {

// Joins path segments using std::filesystem::path.
std::string JoinPath(absl::string_view a, absl::string_view b);
std::string JoinPath(absl::string_view a, absl::string_view b,
                     absl::string_view c);

// Resolves a test runfile path in both internal and OSS Bazel environments.
// `rel_path` is normally relative to `tensor/models/` (e.g.
// `"gemma4/testdata/gemma4_e2b_config.json"`), and workspace-relative or
// TEST_SRCDIR-relative paths are also checked as fallbacks.
std::string TestSrcPath(absl::string_view rel_path);

// Reads the entire file at `path` in binary mode.
absl::StatusOr<std::string> ReadFileContents(absl::string_view path);

// Writes `contents` to `path` in binary mode, truncating any existing file.
absl::Status WriteFileContents(absl::string_view path,
                               absl::string_view contents);

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEST_FILE_UTIL_H_
