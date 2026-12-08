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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_CACHE_FILE_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_CACHE_FILE_UTIL_H_

// Helpers to read and write on-disk caches (e.g. persisted GPU weights or
// compiled pipelines) in directories that other local users may be able to
// write to, without following attacker-controlled symlinks or loading files
// other users could have modified.

#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor {

// A random 128-bit hex suffix for temporary file names, so other users of a
// sticky directory can't pre-create them.
std::string RandomTempSuffix();

#if !defined(_WIN32)
// The validated parent directory of a cache path, and the cache file name in
// it. The caller owns (and must `close()`) `fd`.
struct ValidatedParentDir {
  int fd = -1;
  std::string file_name;
};

// Opens and validates the parent directory of `path`. The cache file, its
// temporary files and the final rename should be resolved relative to the
// returned descriptor (`openat()`, `renameat()`), so swapping a path component
// after validation can't redirect them. The directory is resolved one
// component at a time with `O_NOFOLLOW`, and every directory on the way must
// be owned by a trusted user and not be writable by other users (unless
// sticky). A symlink is only followed if it is owned by root or the current
// user, by walking its target through the same checks (at most 40 symlinks,
// like the kernel). The parent itself must be owned by the current user or
// root. Returns `NotFound` if a directory on the way doesn't exist.
absl::StatusOr<ValidatedParentDir> OpenValidatedParentDir(
    absl::string_view path);

// Opens the existing cache file `name` in the validated parent directory
// `dir_fd` (see `OpenValidatedParentDir`) for reading, without following a
// symlink or blocking on a FIFO. The file must be a regular file owned by the
// current user and not be writable by other users. `path` is only used in
// error messages. Returns `NotFound` if the file doesn't exist. The caller
// owns (and must `close()`) the returned descriptor.
absl::StatusOr<int> OpenValidatedCacheFileForRead(int dir_fd,
                                                  const std::string& name,
                                                  absl::string_view path);
#endif  // !defined(_WIN32)

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_CACHE_FILE_UTIL_H_
