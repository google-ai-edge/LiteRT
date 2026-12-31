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

#include <cstddef>
#include <cstdint>
#include <string>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#endif

#include "absl/random/distributions.h"  // from @com_google_absl
#include "absl/random/random.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor {

std::string RandomTempSuffix() {
  absl::BitGen gen;
  return absl::StrCat(
      absl::Hex(absl::Uniform<uint64_t>(gen), absl::kZeroPad16),
      absl::Hex(absl::Uniform<uint64_t>(gen), absl::kZeroPad16));
}

#if !defined(_WIN32)
namespace {

// The buffer size for paths read with `getcwd()` and `readlinkat()` (at
// least `PATH_MAX` on Linux and Apple platforms).
constexpr size_t kMaxPathBytes = 4096;

// Flags to open a directory only to resolve paths relative to it, so that it
// needs search (`x`) permission rather than read permission (e.g. Android's
// `/data` and iOS container ancestors aren't readable by apps).
#if defined(O_PATH)
constexpr int kSearchDirFlags = O_PATH | O_DIRECTORY | O_CLOEXEC;
#elif defined(O_SEARCH)
constexpr int kSearchDirFlags = O_SEARCH | O_DIRECTORY | O_CLOEXEC;
#else
constexpr int kSearchDirFlags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
#endif

#if defined(__ANDROID__)
// Android IDs (`android_filesystem_config.h`) of the system user and group,
// which own `/data`, `/data/data` and `/data/user`.
constexpr uid_t kAndroidSystemId = 1000;

// The group of the current app's cache directories (e.g. `u0_a123_cache`),
// which only that app belongs to, or `getegid()` outside an app.
gid_t AndroidAppCacheGid() {
  constexpr uid_t kUserOffset = 100000;
  constexpr uid_t kAppStart = 10000;
  constexpr uid_t kAppEnd = 19999;
  constexpr uid_t kCacheGidStart = 20000;
  const uid_t uid = geteuid();
  const uid_t app_id = uid % kUserOffset;
  if (app_id < kAppStart || app_id > kAppEnd) return getegid();
  return uid / kUserOffset * kUserOffset + kCacheGidStart +
         (app_id - kAppStart);
}
#endif

// Whether a directory owned by `uid` can be trusted: the current user, root,
// or (for Android's system directories on the way to the app's data) the
// system user.
bool IsTrustedOwner(uid_t uid, bool is_ancestor) {
  if (uid == geteuid() || uid == 0) return true;
#if defined(__ANDROID__)
  if (is_ancestor && uid == kAndroidSystemId) return true;
#else
  (void)is_ancestor;
#endif
  return false;
}

// Whether other users may add, remove or replace entries of the directory
// `st`. A sticky directory (like `/tmp`) only lets them change their own
// entries. A group-writable directory is only trusted for the root group, the
// current user's private groups on Android (per-app, never shared), or
// Android's system group on ancestors.
bool IsWritableByOtherUsers(const struct stat& st, bool is_ancestor) {
  if ((st.st_mode & S_ISVTX) != 0) return false;
  if ((st.st_mode & S_IWOTH) != 0) return true;
  if ((st.st_mode & S_IWGRP) == 0) return false;
  if (is_ancestor && st.st_gid == 0) return false;
#if defined(__ANDROID__)
  if (st.st_gid == getegid() || st.st_gid == AndroidAppCacheGid()) {
    return false;
  }
  if (is_ancestor && st.st_gid == kAndroidSystemId) return false;
#endif
  // Even the user's primary group may be shared (e.g. `staff` on macOS).
  return true;
}

absl::Status ParentDirError(absl::string_view dir, int err) {
  if (err == ENOENT) {
    return absl::NotFoundError(absl::StrCat("No cache directory ", dir));
  }
  if (err == EACCES || err == EPERM || err == ENOTDIR || err == ELOOP) {
    return absl::PermissionDeniedError(absl::StrCat(
        "Can't open the cache directory ", dir, ": ", std::strerror(err)));
  }
  return absl::UnavailableError(absl::StrCat("Can't open the cache directory ",
                                             dir, ": ", std::strerror(err)));
}

}  // namespace

absl::StatusOr<ValidatedParentDir> OpenValidatedParentDir(
    absl::string_view path) {
  constexpr int kMaxSymlinks = 40;
  const size_t slash = path.find_last_of('/');
  ValidatedParentDir result;
  result.file_name = std::string(
      slash == absl::string_view::npos ? path : path.substr(slash + 1));
  if (result.file_name.empty() || result.file_name == "." ||
      result.file_name == "..") {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid cache path ", path));
  }
  const absl::string_view dir = slash == absl::string_view::npos
                                    ? absl::string_view(".")
                                : slash == 0 ? absl::string_view("/")
                                             : path.substr(0, slash);
  // A relative path is resolved from `/` through the working directory too, so
  // that the working directory's ancestors are validated as well.
  std::string absolute_dir(dir);
  if (absolute_dir[0] != '/') {
    std::string cwd(kMaxPathBytes, '\0');
    if (getcwd(cwd.data(), cwd.size()) == nullptr) {
      return ParentDirError(dir, errno);
    }
    cwd.resize(std::strlen(cwd.c_str()));
    absolute_dir = absl::StrCat(cwd, "/", absolute_dir);
  }
  int fd = open("/", kSearchDirFlags);
  if (fd < 0) return ParentDirError(dir, errno);
  // Path components left to resolve, the next one at the back.
  std::vector<std::string> parts;
  for (absl::string_view part :
       absl::StrSplit(absolute_dir, '/', absl::SkipEmpty())) {
    parts.emplace(parts.begin(), part);
  }
  int symlinks = 0;
  struct stat st;
  while (!parts.empty()) {
    if (fstat(fd, &st) != 0 ||
        !IsTrustedOwner(st.st_uid, /*is_ancestor=*/true) ||
        IsWritableByOtherUsers(st, /*is_ancestor=*/true)) {
      close(fd);
      return absl::PermissionDeniedError(
          absl::StrCat("A directory on the cache path ", dir,
                       " is not owned by the current user or root, or is "
                       "writable by other users"));
    }
    const std::string name = std::move(parts.back());
    parts.pop_back();
    if (name == ".") continue;
    const int next = openat(fd, name.c_str(), kSearchDirFlags | O_NOFOLLOW);
    if (next >= 0) {
      close(fd);
      fd = next;
      continue;
    }
    const int err = errno;
    struct stat link_st;
    if ((err != ELOOP && err != ENOTDIR) ||
        fstatat(fd, name.c_str(), &link_st, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISLNK(link_st.st_mode)) {
      close(fd);
      return ParentDirError(dir, err);
    }
    if (link_st.st_uid != 0 && link_st.st_uid != geteuid()) {
      close(fd);
      return absl::PermissionDeniedError(
          absl::StrCat("Cache directory ", dir,
                       " goes through a symlink owned by another user"));
    }
    std::string target(kMaxPathBytes, '\0');
    const ssize_t len =
        readlinkat(fd, name.c_str(), target.data(), target.size());
    if (++symlinks > kMaxSymlinks || len <= 0 ||
        static_cast<size_t>(len) >= target.size()) {
      close(fd);
      return ParentDirError(dir, len <= 0 ? errno : ELOOP);
    }
    target.resize(static_cast<size_t>(len));
    if (target[0] == '/') {
      const int root = open("/", kSearchDirFlags);
      close(fd);
      if (root < 0) return ParentDirError(dir, errno);
      fd = root;
    }
    std::vector<std::string> target_parts;
    for (absl::string_view part :
         absl::StrSplit(target, '/', absl::SkipEmpty())) {
      target_parts.emplace_back(part);
    }
    parts.insert(parts.end(), target_parts.rbegin(), target_parts.rend());
  }
  absl::Status status = absl::OkStatus();
  if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
    status = absl::PermissionDeniedError(
        absl::StrCat("Cache directory ", dir, " is not a directory"));
  } else if (!IsTrustedOwner(st.st_uid, /*is_ancestor=*/false)) {
    status = absl::PermissionDeniedError(absl::StrCat(
        "Cache directory ", dir, " is not owned by the current user"));
  } else if (IsWritableByOtherUsers(st, /*is_ancestor=*/false)) {
    status = absl::PermissionDeniedError(
        absl::StrCat("Cache directory ", dir, " is writable by other users"));
  }
  if (!status.ok()) {
    close(fd);
    return status;
  }
  result.fd = fd;
  return result;
}

absl::StatusOr<int> OpenValidatedCacheFileForRead(int dir_fd,
                                                  const std::string& name,
                                                  absl::string_view path) {
  // `O_NONBLOCK` keeps `openat()` from blocking on a FIFO at the cache path
  // (which is then rejected as not a regular file); it doesn't affect regular
  // files.
  const int fd = openat(dir_fd, name.c_str(),
                        O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0) {
    const int err = errno;
    if (err == ENOENT) {
      return absl::NotFoundError(absl::StrCat("No cache file ", path));
    }
    if (err == ELOOP) {
      return absl::PermissionDeniedError(
          absl::StrCat("Cache file ", path, " must not be a symlink"));
    }
    // An existing file we may not read (e.g. another user's) or an unopenable
    // special file (socket, device node) must not be replaced by a rebuild.
    if (err == EACCES || err == EPERM
#if defined(EOPNOTSUPP)
        || err == EOPNOTSUPP
#endif
#if defined(ENXIO)
        || err == ENXIO
#endif
#if defined(ENODEV)
        || err == ENODEV
#endif
    ) {
      return absl::PermissionDeniedError(absl::StrCat(
          "Can't open the cache file ", path, ": ", std::strerror(err)));
    }
    return absl::UnavailableError(absl::StrCat("Can't open the cache file ",
                                               path, ": ", std::strerror(err)));
  }
  struct stat st;
  absl::Status status = absl::OkStatus();
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    status = absl::PermissionDeniedError(
        absl::StrCat("Cache file ", path, " is not a regular file"));
  } else if (st.st_uid != geteuid()) {
    status = absl::PermissionDeniedError(
        absl::StrCat("Cache file ", path, " is not owned by the current user"));
  } else if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
    status = absl::PermissionDeniedError(
        absl::StrCat("Cache file ", path, " is writable by other users"));
  }
  if (!status.ok()) {
    close(fd);
    return status;
  }
  return fd;
}
#endif  // !defined(_WIN32)

}  // namespace litert::tensor
