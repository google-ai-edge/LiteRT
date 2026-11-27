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

#include "tensor/runners/ml_drift/persistent_weight_cache.h"

#include <fcntl.h>
#include <sys/stat.h>

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#include <windows.h>

#include <atomic>
#else
#if defined(__APPLE__)
#include <sys/clonefile.h>
#endif
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/random/distributions.h"  // from @com_google_absl
#include "absl/random/random.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/serialization_weight_cache/cache_builder.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/file_util.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "farmhash.h"

namespace litert::tensor {
namespace {

// Entry id of the base index (name -> entry id, CRC32Cs and location of every
// weight). Incremental appends add delta indexes under `kIndexId - gen`
// (`gen = 1..kMaxDeltaIndexes`) so existing bytes stay untouched.
constexpr uint32_t kIndexId = 0xFFFFFFFFu;
constexpr uint32_t kMaxDeltaIndexes = 1024;
// First entry id of the padding entries (in the id space of the index).
constexpr uint32_t kFirstPaddingId = 0x80000000u;
// Padding id space reserved for incremental appends so each delta uses distinct
// ids below `kIndexId - kMaxDeltaIndexes`.
constexpr uint32_t kFirstDeltaPaddingId = 0xC0000000u;
constexpr uint32_t kMaxPaddingPerDelta = 100000u;
// The minimum alignment of `SerializationWeightCache` entries in the file
// (page-aligned on Apple platforms).
constexpr uint64_t kBuilderAlignment = ::ml_drift::kMinAlignment;

#if defined(_WIN32)
constexpr int kOpenFlags = O_BINARY;
int64_t Seek(int fd, int64_t offset, int whence) {
  return _lseeki64(fd, offset, whence);
}
#else
// `O_NONBLOCK` keeps `open()` from blocking on a FIFO at the cache path (which
// is then rejected as not a regular file); it doesn't affect regular files.
constexpr int kOpenFlags = O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW;
int64_t Seek(int fd, int64_t offset, int whence) {
  return lseek(fd, offset, whence);
}
#endif

uint64_t AlignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

uint32_t Crc32c(absl::Span<const uint8_t> data) {
  constexpr size_t kParallelThreshold = 8ULL << 20;
  if (data.size() < kParallelThreshold) {
    return static_cast<uint32_t>(absl::ComputeCrc32c(absl::string_view(
        reinterpret_cast<const char*>(data.data()), data.size())));
  }
  const size_t max_threads =
      std::max<size_t>(1, std::thread::hardware_concurrency());
  const size_t num_chunks = std::min<size_t>(
      {4, max_threads,
       (data.size() + (kParallelThreshold / 2) - 1) / (kParallelThreshold / 2)});
  const size_t chunk_size = (data.size() + num_chunks - 1) / num_chunks;
  std::vector<absl::crc32c_t> crcs(num_chunks);
  std::vector<size_t> lens(num_chunks, 0);
  auto run_chunk = [&](size_t idx) {
    const size_t off = idx * chunk_size;
    if (off >= data.size()) return;
    const size_t len = std::min(chunk_size, data.size() - off);
    lens[idx] = len;
    crcs[idx] = absl::ComputeCrc32c(absl::string_view(
        reinterpret_cast<const char*>(data.data() + off), len));
  };
  {
    std::vector<std::thread> workers;
    workers.reserve(num_chunks - 1);
    // Joins every started worker even if starting a later one fails.
    const absl::Cleanup join_workers = [&workers] {
      for (std::thread& t : workers) t.join();
    };
    for (size_t i = 1; i < num_chunks; ++i) {
      workers.emplace_back(run_chunk, i);
    }
    run_chunk(0);
  }
  absl::crc32c_t combined = crcs[0];
  for (size_t i = 1; i < num_chunks; ++i) {
    if (lens[i] > 0) {
      combined = absl::ConcatCrc32c(combined, crcs[i], lens[i]);
    }
  }
  return static_cast<uint32_t>(combined);
}

// CRC32C of the first and last `kSampleBytes` of `data` (all of it if small).
uint32_t SampleCrc32c(absl::Span<const uint8_t> data) {
  constexpr size_t kSample = PersistentWeightCache::kSampleBytes;
  if (data.size() <= 2 * kSample) return Crc32c(data);
  const absl::crc32c_t head = absl::ComputeCrc32c(
      absl::string_view(reinterpret_cast<const char*>(data.data()), kSample));
  return static_cast<uint32_t>(absl::ExtendCrc32c(
      head, absl::string_view(reinterpret_cast<const char*>(data.data()) +
                                  data.size() - kSample,
                              kSample)));
}

template <typename T>
void Append(std::vector<uint8_t>& out, T v) {
  const size_t pos = out.size();
  out.resize(pos + sizeof(v));
  std::memcpy(out.data() + pos, &v, sizeof(v));
}

struct IndexEntry {
  std::string name;
  PersistentWeightCache::IndexValue value;
};

struct Index {
  // End of the last weight's data in the file.
  uint64_t data_end = 0;
  std::vector<IndexEntry> entries;
};

std::vector<uint8_t> SerializeIndex(const Index& index) {
  std::vector<uint8_t> out;
  Append<uint32_t>(out, PersistentWeightCache::kFormatVersion);
  Append<uint32_t>(out, static_cast<uint32_t>(index.entries.size()));
  Append<uint64_t>(out, index.data_end);
  for (const IndexEntry& e : index.entries) {
    Append<uint32_t>(out, e.value.id);
    Append<uint32_t>(out, e.value.crc);
    Append<uint32_t>(out, e.value.sample_crc);
    Append<uint64_t>(out, e.value.offset);
    Append<uint64_t>(out, e.value.size);
    Append<uint32_t>(out, static_cast<uint32_t>(e.name.size()));
    out.insert(out.end(), e.name.begin(), e.name.end());
  }
  // The index checks itself too.
  Append<uint32_t>(out, Crc32c(out));
  return out;
}

// Checks that every weight of `index` is one region with a unique id and name,
// and that the regions are aligned and fit in `data_end` without overlapping,
// so a crafted index can't make one region load (or be copied by `Append()`)
// many times.
absl::Status ValidateIndexEntries(const Index& index) {
  absl::flat_hash_set<uint32_t> ids;
  absl::flat_hash_set<absl::string_view> names;
  ids.reserve(index.entries.size());
  names.reserve(index.entries.size());
  // (offset, size) of every entry.
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  ranges.reserve(index.entries.size());
  for (const IndexEntry& e : index.entries) {
    if (e.value.id >= kFirstPaddingId || !ids.insert(e.value.id).second ||
        !names.insert(e.name).second) {
      return absl::DataLossError("Invalid weight cache index entry");
    }
    ranges.emplace_back(e.value.offset, e.value.size);
  }
  // Entries are non-empty, start at `kEntryAlignment` (as `InsertRaw()` writes
  // them), and don't overlap, so `Append()` writes at most about the size of
  // the input file.
  std::sort(ranges.begin(), ranges.end());
  uint64_t prev_end = 0;
  for (const auto& [offset, size] : ranges) {
    if (size == 0 || offset % PersistentWeightCache::kEntryAlignment != 0 ||
        offset < prev_end || offset > index.data_end ||
        size > index.data_end - offset) {
      return absl::DataLossError("Invalid weight cache index entry");
    }
    prev_end = offset + size;
  }
  return absl::OkStatus();
}

absl::StatusOr<Index> ParseIndex(absl::Span<const uint8_t> data) {
  // Version, entry count, `data_end` and CRC of an empty index.
  constexpr size_t kMinIndexBytes = 3 * sizeof(uint32_t) + sizeof(uint64_t);
  if (data.size() < kMinIndexBytes) {
    return absl::DataLossError("Truncated weight cache index");
  }
  uint32_t crc = 0;
  std::memcpy(&crc, data.data() + data.size() - sizeof(crc), sizeof(crc));
  data.remove_suffix(sizeof(crc));
  if (Crc32c(data) != crc) {
    return absl::DataLossError("Corrupt weight cache index");
  }
  size_t pos = 0;
  auto read = [&](auto* v) {
    if (data.size() - pos < sizeof(*v)) return false;
    std::memcpy(v, data.data() + pos, sizeof(*v));
    pos += sizeof(*v);
    return true;
  };
  uint32_t version = 0;
  if (!read(&version)) {
    return absl::DataLossError("Truncated weight cache index");
  }
  if (version != PersistentWeightCache::kFormatVersion) {
    return absl::FailedPreconditionError(
        absl::StrCat("Weight cache format version ", version, ", expected ",
                     PersistentWeightCache::kFormatVersion));
  }
  uint32_t count = 0;
  Index index;
  if (!read(&count) || !read(&index.data_end)) {
    return absl::DataLossError("Truncated weight cache index");
  }
  using IndexValue = PersistentWeightCache::IndexValue;
  constexpr size_t kMinEntryBytes =
      sizeof(IndexValue::id) + sizeof(IndexValue::crc) +
      sizeof(IndexValue::sample_crc) + sizeof(IndexValue::offset) +
      sizeof(IndexValue::size) + sizeof(uint32_t);
  if (count > (data.size() - pos) / kMinEntryBytes) {
    return absl::DataLossError("Truncated weight cache index");
  }
  index.entries.resize(count);
  for (IndexEntry& e : index.entries) {
    uint32_t len = 0;
    if (!read(&e.value.id) || !read(&e.value.crc) ||
        !read(&e.value.sample_crc) || !read(&e.value.offset) ||
        !read(&e.value.size) || !read(&len) || data.size() - pos < len) {
      return absl::DataLossError("Truncated weight cache index");
    }
    e.name.assign(reinterpret_cast<const char*>(data.data() + pos), len);
    pos += len;
  }
  if (pos != data.size()) {
    return absl::DataLossError("Trailing bytes in weight cache index");
  }
  if (absl::Status status = ValidateIndexEntries(index); !status.ok()) {
    return status;
  }
  return index;
}

// Checks that the descriptor of a cached weight is well-formed and that its
// `data_size` bytes of data cover the memory it describes: the descriptor
// comes from the cache file and isn't covered by the index CRCs, so a corrupt
// one must make the cache rebuild instead of failing the GPU upload later.
absl::Status ValidateWeightDescriptor(absl::string_view name,
                                      const ::ml_drift::TensorDescriptor& desc,
                                      size_t data_size) {
  const absl::Status invalid = absl::DataLossError(
      absl::StrCat("Invalid descriptor of weight cache entry '", name, "'"));
  const ::ml_drift::BHWDC& shape = desc.GetBHWDCShape();
  if (desc.GetStorageType() == ::ml_drift::TensorStorageType::kUnknown ||
      shape.b <= 0 || shape.h <= 0 || shape.w <= 0 || shape.d <= 0 ||
      shape.c <= 0) {
    return invalid;
  }
  uint64_t bytes = static_cast<uint64_t>(desc.GetElementSize()) *
                   ::ml_drift::SizeOf(desc.GetDataType());
  const std::vector<uint64_t> dims = desc.GetStorageDims();
  if (bytes == 0 || dims.empty()) return invalid;
  for (const uint64_t dim : dims) {
    if (dim == 0 || bytes > std::numeric_limits<uint64_t>::max() / dim) {
      return invalid;
    }
    bytes *= dim;
  }
  if (data_size < bytes) return invalid;
  return absl::OkStatus();
}

// Unmaps a weight mapped by a successful `SerializationWeightCache::LookUp`
// (which always sets `release`).
struct Mapping {
  explicit Mapping(::ml_drift::ReleaseDataCallback release)
      : release(std::move(release)) {}
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  ~Mapping() { (*release)(); }
  ::ml_drift::ReleaseDataCallback release;
};

#if !defined(_WIN32)
std::string RandomTempSuffix();
#endif

std::string MakeUniqueTempPath(absl::string_view path) {
#if defined(_WIN32)
  static std::atomic<uint64_t> counter{0};
  return absl::StrCat(path, ".tmp.", _getpid(), ".",
                      counter.fetch_add(1, std::memory_order_relaxed));
#else
  // Random, so other users of a sticky directory can't pre-create it.
  return absl::StrCat(path, ".tmp.", RandomTempSuffix());
#endif
}

// The path of the file `name` next to `path`, whose final component is
// `path_name`.
std::string SiblingPath(const std::string& path, const std::string& path_name,
                        absl::string_view name) {
  return absl::StrCat(
      absl::string_view(path).substr(0, path.size() - path_name.size()), name);
}

// `OpenInDir`, `RemoveInDir` and `ReplaceFileAtomically` operate on a file in
// the weight cache directory: on POSIX, on `name` relative to the validated
// parent directory `dir_fd` (see `OpenValidatedParentDir`); on Windows, on
// `path`.
int OpenInDir(const std::string& path, int dir_fd, const std::string& name,
              int flags, int mode = 0) {
#if defined(_WIN32)
  (void)dir_fd;
  (void)name;
  return open(path.c_str(), flags, mode);
#else
  (void)path;
  return openat(dir_fd, name.c_str(), flags, mode);
#endif
}

void RemoveInDir(const std::string& path, int dir_fd, const std::string& name) {
#if defined(_WIN32)
  (void)dir_fd;
  (void)name;
  std::remove(path.c_str());
#else
  (void)path;
  unlinkat(dir_fd, name.c_str(), 0);
#endif
}

absl::Status ReplaceFileAtomically(int dir_fd, const std::string& tmp_path,
                                   const std::string& tmp_name,
                                   const std::string& dst_path,
                                   const std::string& dst_name) {
#if defined(_WIN32)
  (void)dir_fd;
  (void)tmp_name;
  (void)dst_name;
  if (!MoveFileExA(tmp_path.c_str(), dst_path.c_str(),
                   MOVEFILE_REPLACE_EXISTING)) {
    return absl::UnavailableError(absl::StrCat(
        "Can't move ", tmp_path, " to ", dst_path, ": error ", GetLastError()));
  }
#else
  if (renameat(dir_fd, tmp_name.c_str(), dir_fd, dst_name.c_str()) != 0) {
    return absl::UnavailableError(absl::StrCat("Can't rename ", tmp_path,
                                               " to ", dst_path, ": ",
                                               std::strerror(errno)));
  }
#endif
  return absl::OkStatus();
}

#if !defined(_WIN32)
// The validated parent directory of a cache path, and the cache file name in
// it.
struct ValidatedParentDir {
  int fd = -1;
  std::string file_name;
};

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
    return absl::NotFoundError(absl::StrCat("No weight cache directory ", dir));
  }
  if (err == EACCES || err == EPERM || err == ENOTDIR || err == ELOOP) {
    return absl::PermissionDeniedError(
        absl::StrCat("Can't open the weight cache directory ", dir, ": ",
                     std::strerror(err)));
  }
  return absl::UnavailableError(absl::StrCat(
      "Can't open the weight cache directory ", dir, ": ", std::strerror(err)));
}

// Opens and validates the parent directory of `path`. The cache file, its
// temporary files and the final rename are resolved relative to the returned
// descriptor, so swapping a path component after validation can't redirect
// them. The directory is resolved one component at a time with `O_NOFOLLOW`,
// and every directory on the way must be owned by a trusted user and not be
// writable by other users (unless sticky). A symlink is only followed if it is
// owned by root or the current user, by walking its target through the same
// checks (at most 40 symlinks, like the kernel). The parent itself must be
// owned by the current user or root.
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
        absl::StrCat("Invalid weight cache path ", path));
  }
  const absl::string_view dir = slash == absl::string_view::npos
                                    ? absl::string_view(".")
                                : slash == 0 ? absl::string_view("/")
                                             : path.substr(0, slash);
  // A relative path is resolved from `/` through the working directory too, so
  // that the working directory's ancestors are validated as well.
  std::string absolute_dir(dir);
  if (absolute_dir[0] != '/') {
    std::string cwd(PATH_MAX, '\0');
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
          absl::StrCat("A directory on the weight cache path ", dir,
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
          absl::StrCat("Weight cache directory ", dir,
                       " goes through a symlink owned by another user"));
    }
    std::string target(PATH_MAX, '\0');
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
        absl::StrCat("Weight cache directory ", dir, " is not a directory"));
  } else if (!IsTrustedOwner(st.st_uid, /*is_ancestor=*/false)) {
    status = absl::PermissionDeniedError(absl::StrCat(
        "Weight cache directory ", dir, " is not owned by the current user"));
  } else if (IsWritableByOtherUsers(st, /*is_ancestor=*/false)) {
    status = absl::PermissionDeniedError(absl::StrCat(
        "Weight cache directory ", dir, " is writable by other users"));
  }
  if (!status.ok()) {
    close(fd);
    return status;
  }
  result.fd = fd;
  return result;
}

// A random 128-bit hex suffix for temporary file names, so other users of a
// sticky directory can't pre-create them.
std::string RandomTempSuffix() {
  absl::BitGen gen;
  return absl::StrCat(
      absl::Hex(absl::Uniform<uint64_t>(gen), absl::kZeroPad16),
      absl::Hex(absl::Uniform<uint64_t>(gen), absl::kZeroPad16));
}
#endif

// Opens the cache file `path`; on POSIX, as `name` relative to the validated
// parent directory `dir_fd` (see `OpenValidatedParentDir`).
absl::StatusOr<int> OpenValidatedCacheFd(const std::string& path, int dir_fd,
                                         const std::string& name) {
#if defined(_WIN32)
  (void)dir_fd;
  (void)name;
  const int fd = open(path.c_str(), O_RDONLY | kOpenFlags);
#else
  const int fd = openat(dir_fd, name.c_str(), O_RDONLY | kOpenFlags);
#endif
  if (fd < 0) {
    // Only a missing file is `NotFound` (built without a warning).
    if (errno == ENOENT) {
      return absl::NotFoundError(absl::StrCat("No weight cache at ", path));
    }
    if (errno == ELOOP) {
      return absl::PermissionDeniedError(
          absl::StrCat("Weight cache ", path, " must not be a symlink"));
    }
    // An existing file we may not read (e.g. another user's) or an unopenable
    // special file (socket, device node) must not be replaced by a rebuild.
    if (errno == EACCES || errno == EPERM
#if defined(EOPNOTSUPP)
        || errno == EOPNOTSUPP
#endif
#if defined(ENXIO)
        || errno == ENXIO
#endif
#if defined(ENODEV)
        || errno == ENODEV
#endif
    ) {
      return absl::PermissionDeniedError(absl::StrCat(
          "Can't open the weight cache ", path, ": ", std::strerror(errno)));
    }
    return absl::UnavailableError(absl::StrCat(
        "Can't open the weight cache ", path, ": ", std::strerror(errno)));
  }
#if !defined(_WIN32)
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return absl::PermissionDeniedError(
        absl::StrCat("Weight cache ", path, " is not a regular file"));
  }
  if (st.st_uid != geteuid()) {
    close(fd);
    return absl::PermissionDeniedError(absl::StrCat(
        "Weight cache ", path, " is not owned by the current user"));
  }
  // Other users could modify (or truncate) a group- or world-writable file
  // while it is mapped.
  if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
    close(fd);
    return absl::PermissionDeniedError(
        absl::StrCat("Weight cache ", path, " is writable by other users"));
  }
#endif
  return fd;
}

absl::Status OpenValidatedCache(
    const std::string& path, int dir_fd, const std::string& name,
    uint64_t identifier,
    std::unique_ptr<::ml_drift::SerializationWeightCache>* out_cache,
    Index* out_index, uint32_t* out_next_delta_gen = nullptr,
    uint32_t* out_next_entry_id = nullptr) {
  const absl::StatusOr<int> fd = OpenValidatedCacheFd(path, dir_fd, name);
  if (!fd.ok()) return fd.status();
  const int64_t file_size = Seek(*fd, 0, SEEK_END);
  Seek(*fd, 0, SEEK_SET);
  auto cache = std::make_unique<::ml_drift::SerializationWeightCache>();
  // Owns `*fd` from here.
  if (absl::Status status = cache->Load(*fd, identifier); !status.ok()) {
    // `NotFound` here means the file is for another identifier.
    if (absl::IsNotFound(status)) {
      return absl::FailedPreconditionError(
          absl::StrCat("Stale weight cache ", path, ": ", status.message()));
    }
    return status;
  }
  ::ml_drift::TensorDescriptor index_desc;
  absl::Status status = cache->LookUp(
      kIndexId, /*is_quantization_param_tensor=*/true, index_desc);
  absl::StatusOr<Index> index =
      status.ok() ? ParseIndex(index_desc.GetData()) : status;
  if (!index.ok()) return index.status();

  uint32_t last_delta_gen = 0;
  for (uint32_t gen = 1; gen <= kMaxDeltaIndexes; ++gen) {
    if (!cache->Contains(kIndexId - gen,
                         /*is_quantization_param_tensor=*/true)) {
      break;
    }
    ::ml_drift::TensorDescriptor delta_desc;
    if (absl::Status delta_status = cache->LookUp(
            kIndexId - gen, /*is_quantization_param_tensor=*/true, delta_desc);
        !delta_status.ok()) {
      return delta_status;
    }
    absl::StatusOr<Index> delta = ParseIndex(delta_desc.GetData());
    if (!delta.ok()) return delta.status();
    index->data_end = std::max(index->data_end, delta->data_end);
    index->entries.insert(index->entries.end(),
                          std::make_move_iterator(delta->entries.begin()),
                          std::make_move_iterator(delta->entries.end()));
    last_delta_gen = gen;
  }
  // Each index was validated on its own; the merged set must be too, so that
  // delta indexes can't repeat ids, names or bytes of earlier generations.
  if (last_delta_gen > 0) {
    if (absl::Status merged_status = ValidateIndexEntries(*index);
        !merged_status.ok()) {
      return merged_status;
    }
  }
  if (file_size < 0 || index->data_end > static_cast<uint64_t>(file_size)) {
    return absl::DataLossError("Truncated weight cache");
  }
  uint32_t next_entry_id = 0;
  for (const IndexEntry& e : index->entries) {
    if (e.value.id >= next_entry_id) {
      next_entry_id = e.value.id + 1;
    }
  }
  if (out_next_delta_gen != nullptr) *out_next_delta_gen = last_delta_gen + 1;
  if (out_next_entry_id != nullptr) *out_next_entry_id = next_entry_id;
  *out_cache = std::move(cache);
  *out_index = *std::move(index);
  return absl::OkStatus();
}

using WeightEntryRef =
    const std::pair<std::string, ::ml_drift::TensorDescriptor>*;

// Appends `to_add` and a delta index (`kIndexId - delta_gen`) to an existing
// cloned/copied cache file at `tmp_path` without rewriting prior weight bytes.
absl::Status AppendIncrementalToFile(const std::string& tmp_path, int dir_fd,
                                     const std::string& tmp_name,
                                     uint64_t identifier,
                                     absl::Span<const WeightEntryRef> to_add,
                                     uint32_t next_entry_id,
                                     uint32_t delta_gen) {
  ::ml_drift::MLDriftCacheHeader header{};
  {
    const int hdr_fd =
        OpenInDir(tmp_path, dir_fd, tmp_name, O_RDONLY | kOpenFlags);
    if (hdr_fd < 0) {
      return absl::UnavailableError(
          absl::StrCat("Can't open cloned weight cache ", tmp_path, ": ",
                       std::strerror(errno)));
    }
    const auto n = read(hdr_fd, &header, sizeof(header));
    close(hdr_fd);
    if (n != static_cast<decltype(n)>(sizeof(header))) {
      return absl::DataLossError(
          absl::StrCat("Truncated weight cache header in ", tmp_path));
    }
  }
  ::ml_drift::CacheBuilder builder;
#if defined(_WIN32)
  (void)dir_fd;
  if (absl::Status status = builder.Start(tmp_path, identifier,
                                          /*append=*/true);
      !status.ok()) {
    return status;
  }
#else
  const int build_fd = openat(dir_fd, tmp_name.c_str(), O_RDWR | kOpenFlags);
  if (build_fd < 0) {
    return absl::UnavailableError(
        absl::StrCat("Can't open cloned weight cache ", tmp_path, ": ",
                     std::strerror(errno)));
  }
  // Owns `build_fd` from here.
  if (absl::Status status =
          builder.Start(::ml_drift::FileDescriptor(build_fd), identifier,
                        /*append=*/true);
      !status.ok()) {
    return status;
  }
#endif
  if (absl::Status status = builder.StartBuildStep(identifier); !status.ok()) {
    return status;
  }
  const uint64_t header_base_offset =
      AlignUp(sizeof(::ml_drift::MLDriftCacheHeader), kBuilderAlignment);
  uint64_t cur_pos = header.buffer_list_offset;
  const uint32_t pad_id_base =
      kFirstDeltaPaddingId + (delta_gen - 1) * kMaxPaddingPerDelta;
  uint32_t pad_idx = 0;
  Index delta_index;
  delta_index.entries.reserve(to_add.size());
  static constexpr uint8_t kEmptyByte = 0;

  for (const WeightEntryRef entry : to_add) {
    const uint64_t next = AlignUp(cur_pos, kBuilderAlignment);
    if (next % PersistentWeightCache::kEntryAlignment != 0) {
      if (pad_idx >= kMaxPaddingPerDelta) {
        return absl::ResourceExhaustedError(
            "Exceeded padding id budget for incremental weight cache append");
      }
      const size_t padding = PersistentWeightCache::kEntryAlignment -
                             next % PersistentWeightCache::kEntryAlignment;
      ::ml_drift::TensorDescriptor padding_desc(
          ::ml_drift::DataType::kUint8, ::ml_drift::TensorStorageType::kBuffer,
          ::ml_drift::Layout::kLinear);
      padding_desc.SetBHWCShape(
          ::ml_drift::BHWC(1, 1, 1, static_cast<int>(padding)));
      std::vector<uint8_t> zeros(padding, 0);
      ::ml_drift::BufferLocation pad_loc;
      if (absl::Status status = builder.Append(
              pad_id_base + pad_idx++, /*is_quantization_param_tensor=*/true,
              padding_desc, zeros.data(), zeros.size(), pad_loc);
          !status.ok()) {
        return status;
      }
      cur_pos = header_base_offset + pad_loc.offset + pad_loc.size;
    }
    ::ml_drift::TensorDescriptor meta_desc;
    entry->second.CopyWithoutData(&meta_desc);
    const absl::Span<const uint8_t> data = entry->second.GetData();
    ::ml_drift::BufferLocation loc;
    const uint32_t id = next_entry_id++;
    if (absl::Status status = builder.Append(
            id, /*is_quantization_param_tensor=*/false, meta_desc,
            data.empty() ? &kEmptyByte : data.data(), data.size(), loc);
        !status.ok()) {
      return status;
    }
    const uint64_t file_offset = header_base_offset + loc.offset;
    cur_pos = file_offset + loc.size;
    delta_index.data_end =
        std::max(delta_index.data_end, file_offset + data.size());
    delta_index.entries.push_back(IndexEntry{
        .name = entry->first,
        .value =
            PersistentWeightCache::IndexValue{.id = id,
                                              .crc = Crc32c(data),
                                              .sample_crc = SampleCrc32c(data),
                                              .offset = file_offset,
                                              .size = data.size()}});
  }

  std::vector<uint8_t> serialized = SerializeIndex(delta_index);
  ::ml_drift::TensorDescriptor index_desc(
      ::ml_drift::DataType::kUint8, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kLinear);
  index_desc.SetBHWCShape(
      ::ml_drift::BHWC(1, 1, 1, static_cast<int>(serialized.size())));
  ::ml_drift::BufferLocation index_loc;
  if (absl::Status status = builder.Append(
          kIndexId - delta_gen, /*is_quantization_param_tensor=*/true,
          index_desc, serialized.data(), serialized.size(), index_loc);
      !status.ok()) {
    return status;
  }
  return builder.StopBuildStep();
}

// Copies the rest of `src_fd` (read from `src_path`) to `dst_fd`.
absl::Status CopyFileContents(int src_fd, int dst_fd,
                              const std::string& src_path) {
  std::vector<uint8_t> buf(65536);
  while (true) {
    const auto n = read(src_fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      return absl::UnavailableError(absl::StrCat(
          "Read failed while copying ", src_path, ": ", std::strerror(errno)));
    }
    if (n == 0) return absl::OkStatus();
    size_t written = 0;
    while (written < static_cast<size_t>(n)) {
      const auto w =
          write(dst_fd, buf.data() + written, static_cast<size_t>(n) - written);
      if (w < 0) {
        if (errno == EINTR) continue;
        return absl::UnavailableError(
            absl::StrCat("Write failed while copying ", src_path, ": ",
                         std::strerror(errno)));
      }
      written += static_cast<size_t>(w);
    }
  }
}

absl::Status CopyFileToNewTemp(const std::string& src_path, int dir_fd,
                               const std::string& src_name,
                               std::string* out_tmp_path,
                               std::string* out_tmp_name) {
  const int src_fd =
      OpenInDir(src_path, dir_fd, src_name, O_RDONLY | kOpenFlags);
  if (src_fd < 0) {
    return absl::UnavailableError(
        absl::StrCat("Can't open ", src_path, ": ", std::strerror(errno)));
  }
  const absl::Cleanup close_src = [src_fd] { close(src_fd); };
  int dst_fd = -1;
  std::string tmp_path;
  std::string tmp_name;
  for (int attempt = 0; attempt < 16 && dst_fd < 0; ++attempt) {
    tmp_name = MakeUniqueTempPath(src_name);
    tmp_path = SiblingPath(src_path, src_name, tmp_name);
    dst_fd = OpenInDir(tmp_path, dir_fd, tmp_name,
                       O_RDWR | O_CREAT | O_EXCL | kOpenFlags, 0644);
    if (dst_fd < 0 && errno != EEXIST) break;
  }
  if (dst_fd < 0) {
    return absl::UnavailableError(
        absl::StrCat("Can't create temporary copy for ", src_path, ": ",
                     std::strerror(errno)));
  }
  absl::Status status = CopyFileContents(src_fd, dst_fd, src_path);
  // Closed before `std::remove`, which can't delete open files on Windows.
  close(dst_fd);
  if (!status.ok()) {
    RemoveInDir(tmp_path, dir_fd, tmp_name);
    return status;
  }
  *out_tmp_path = std::move(tmp_path);
  *out_tmp_name = std::move(tmp_name);
  return absl::OkStatus();
}

}  // namespace

PersistentWeightCache::PersistentWeightCache() = default;
PersistentWeightCache::~PersistentWeightCache() {
  if (building_) {
    cache_.reset();
    RemoveTmpFile();
  }
#if !defined(_WIN32)
  if (dir_fd_ >= 0) close(dir_fd_);
#endif
}

absl::Status PersistentWeightCache::OpenParentDir() {
#if !defined(_WIN32)
  if (dir_fd_ >= 0) return absl::OkStatus();
  absl::StatusOr<ValidatedParentDir> dir = OpenValidatedParentDir(path_);
  if (!dir.ok()) return dir.status();
  dir_fd_ = dir->fd;
  file_name_ = std::move(dir->file_name);
#endif
  return absl::OkStatus();
}

void PersistentWeightCache::RemoveTmpFile() {
  if (tmp_path_.empty()) return;
#if defined(_WIN32)
  std::remove(tmp_path_.c_str());
#else
  unlinkat(dir_fd_, tmp_name_.c_str(), 0);
#endif
}

absl::StatusOr<std::unique_ptr<PersistentWeightCache>>
PersistentWeightCache::Open(absl::string_view path, uint64_t identifier,
                            const Options& options) {
  std::unique_ptr<PersistentWeightCache> cache(new PersistentWeightCache());
  cache->path_ = std::string(path);
  if (!options.force_rebuild) {
    const absl::Status load_status = cache->Load(identifier, options);
    if (load_status.ok()) return cache;
    if (absl::IsPermissionDenied(load_status) || options.load_only) {
      return load_status;
    }
    if (!absl::IsNotFound(load_status)) {
      ABSL_LOG(WARNING) << "Rebuilding the GPU weight cache '" << path
                        << "': " << load_status.message();
    }
  }
  // Validate any pre-existing target before `StartBuild()` + `Finish()` can
  // rename over it (also after a failed load, which may have failed to open
  // it), refusing symlinks, special files, files owned or writable by other
  // users, and any target that can't be opened for another reason.
  const absl::Status dir_status = cache->OpenParentDir();
  const absl::StatusOr<int> fd =
      dir_status.ok() ? OpenValidatedCacheFd(cache->path_, cache->dir_fd_,
                                             cache->file_name_)
                      : absl::StatusOr<int>(dir_status);
  if (fd.ok()) {
    close(*fd);
  } else if (!absl::IsNotFound(fd.status())) {
    if (absl::IsPermissionDenied(fd.status())) {
      return fd.status();
    }
    return absl::PermissionDeniedError(fd.status().message());
  }
  cache->descriptors_.clear();
  cache->mapped_.clear();
  cache->num_entries_ = 0;
  cache->data_bytes_ = 0;
  if (absl::Status status = cache->StartBuild(identifier); !status.ok()) {
    return status;
  }
  return cache;
}

absl::Status PersistentWeightCache::Load(uint64_t identifier,
                                         const Options& options) {
  Index index;
  if (absl::Status status = OpenParentDir(); !status.ok()) return status;
  if (absl::Status status = OpenValidatedCache(path_, dir_fd_, file_name_,
                                               identifier, &cache_, &index);
      !status.ok()) {
    return status;
  }
  absl::Status status = absl::OkStatus();
  for (const IndexEntry& e : index.entries) {
    if (e.value.offset > index.data_end ||
        e.value.size > index.data_end - e.value.offset) {
      status = absl::DataLossError(
          absl::StrCat("Weight cache entry '", e.name, "' out of bounds"));
      break;
    }
    absl::Span<const uint8_t> data;
    ::ml_drift::TensorDescriptor desc;
    std::shared_ptr<Mapping> mapping;
    if (options.map_data) {
      ::ml_drift::UnownedDataTensorDescriptor unowned;
      size_t page_offset = 0;
      ::ml_drift::ReleaseDataCallback release;
      status =
          cache_->LookUp(e.value.id, /*is_quantization_param_tensor=*/false,
                         unowned, page_offset, release);
      if (!status.ok()) break;
      mapping = std::make_shared<Mapping>(std::move(release));
      data = unowned.GetData();
      unowned.CopyWithoutData(&desc);
    } else {
      status = cache_->LookUp(e.value.id,
                              /*is_quantization_param_tensor=*/false, desc);
      if (!status.ok()) break;
      data = desc.GetData();
    }
    if (data.size() != e.value.size) {
      status = absl::DataLossError(
          absl::StrCat("Weight cache entry '", e.name, "' has ", data.size(),
                       " bytes, expected ", e.value.size));
      break;
    }
    if (SampleCrc32c(data) != e.value.sample_crc ||
        (options.verify_all_bytes && Crc32c(data) != e.value.crc)) {
      status = absl::DataLossError(
          absl::StrCat("Corrupt weight cache entry '", e.name, "'"));
      break;
    }
    status = ValidateWeightDescriptor(e.name, desc, data.size());
    if (!status.ok()) break;
    data_bytes_ += data.size();
    if (options.map_data) {
      mapped_.insert_or_assign(e.name,
                               MappedWeight{.desc = std::move(desc),
                                            .data = data,
                                            .mapping = std::move(mapping)});
    } else {
      descriptors_.insert_or_assign(e.name, std::move(desc));
    }
  }
  // The mappings outlive the file descriptor.
  cache_.reset();
  if (!status.ok()) return status;
  num_entries_ = options.map_data ? mapped_.size() : descriptors_.size();
  loaded_ = true;
  return absl::OkStatus();
}

absl::Status PersistentWeightCache::StartBuild(uint64_t identifier) {
  int fd = -1;
#if defined(_WIN32)
  static std::atomic<uint64_t> counter{0};
  const int pid = _getpid();
  for (int attempt = 0; attempt < 16 && fd < 0; ++attempt) {
    tmp_path_ = absl::StrCat(path_, ".tmp.", pid, ".",
                             counter.fetch_add(1, std::memory_order_relaxed));
    fd = open(tmp_path_.c_str(), O_RDWR | O_CREAT | O_EXCL | kOpenFlags, 0644);
    if (fd < 0 && errno != EEXIST) break;
  }
#else
  if (absl::Status status = OpenParentDir(); !status.ok()) {
    if (absl::IsPermissionDenied(status)) return status;
    return absl::UnavailableError(
        absl::StrCat("Can't create a temporary weight cache file for ", path_,
                     ": ", status.message()));
  }
  // Created with `O_EXCL` relative to the validated parent directory, under
  // a random name that other users of a sticky directory can't pre-create.
  for (int attempt = 0; attempt < 16 && fd < 0; ++attempt) {
    tmp_name_ = absl::StrCat(file_name_, ".tmp.", RandomTempSuffix());
    fd = openat(dir_fd_, tmp_name_.c_str(),
                O_RDWR | O_CREAT | O_EXCL | kOpenFlags, 0600);
    if (fd < 0 && errno != EEXIST) break;
  }
  if (fd >= 0) {
    tmp_path_ = absl::StrCat(path_.substr(0, path_.size() - file_name_.size()),
                             tmp_name_);
  }
#endif
  if (fd < 0) {
    tmp_path_.clear();
    tmp_name_.clear();
    return absl::UnavailableError(
        absl::StrCat("Can't create a temporary weight cache file for ", path_,
                     ": ", std::strerror(errno)));
  }
  cache_ = std::make_unique<::ml_drift::SerializationWeightCache>();
  // Owns `fd` from here.
  if (absl::Status status = cache_->StartBuild(fd, identifier); !status.ok()) {
    cache_.reset();
    RemoveTmpFile();
    tmp_path_.clear();
    tmp_name_.clear();
    return status;
  }
  build_fd_ = fd;
  building_ = true;
  return absl::OkStatus();
}

absl::flat_hash_map<std::string, ::ml_drift::TensorDescriptor>
PersistentWeightCache::ReleaseDescriptors() {
  return std::move(descriptors_);
}

absl::flat_hash_map<std::string, PersistentWeightCache::MappedWeight>
PersistentWeightCache::ReleaseMappedWeights() {
  return std::move(mapped_);
}

absl::StatusOr<uint64_t> PersistentWeightCache::AlignNextEntry() {
  // `SerializationWeightCache` writes every entry to the file at the next
  // multiple of `kBuilderAlignment`; a padding entry moves that to the next
  // multiple of `kEntryAlignment`.
  int64_t pos = Seek(build_fd_, 0, SEEK_CUR);
  if (pos < 0) {
    return absl::InternalError("Can't get the weight cache file position");
  }
  const uint64_t next = AlignUp(static_cast<uint64_t>(pos), kBuilderAlignment);
  if (next % kEntryAlignment == 0) return next;
  const size_t padding = kEntryAlignment - next % kEntryAlignment;
  ::ml_drift::TensorDescriptor padding_desc(
      ::ml_drift::DataType::kUint8, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kLinear);
  padding_desc.SetBHWCShape(
      ::ml_drift::BHWC(1, 1, 1, static_cast<int>(padding)));
  if (absl::Status status = cache_->InsertWithWriter(
          kFirstPaddingId + num_padding_entries_,
          /*is_quantization_param_tensor=*/true, padding_desc, padding,
          [](absl::Span<uint8_t> staging) {
            std::fill(staging.begin(), staging.end(), 0);
            return absl::OkStatus();
          });
      !status.ok()) {
    return status;
  }
  ++num_padding_entries_;
  pos = Seek(build_fd_, 0, SEEK_CUR);
  if (pos < 0) {
    return absl::InternalError("Can't get the weight cache file position");
  }
  return AlignUp(static_cast<uint64_t>(pos), kBuilderAlignment);
}

absl::Status PersistentWeightCache::InsertRaw(
    const std::string& name, const ::ml_drift::TensorDescriptor& desc,
    absl::Span<const uint8_t> data, std::optional<uint32_t> expected_crc) {
  if (!building_) {
    return absl::FailedPreconditionError("The weight cache is not building");
  }
  if (index_.contains(name)) return absl::OkStatus();
  if (absl::StatusOr<uint64_t> next = AlignNextEntry(); !next.ok()) {
    return next.status();
  }
  const uint32_t id = static_cast<uint32_t>(index_.size());
  uint32_t crc = 0;
  std::thread crc_thread;
  // Joins `crc_thread` (which references `crc`) on every exit path.
  const absl::Cleanup join_crc_thread = [&crc_thread] {
    if (crc_thread.joinable()) crc_thread.join();
  };
  const bool async_crc =
      !expected_crc.has_value() && data.size() >= (1ULL << 20);
  if (expected_crc.has_value()) {
    crc = *expected_crc;
  } else if (async_crc) {
    crc_thread = std::thread([&crc, data]() { crc = Crc32c(data); });
  }
  absl::Status write_status = cache_->InsertWithWriter(
      id, /*is_quantization_param_tensor=*/false, desc, data.size(),
      [data](absl::Span<uint8_t> staging) {
        if (!data.empty()) {
          absl::c_copy(data, staging.begin());
        }
        return absl::OkStatus();
      });
  if (crc_thread.joinable()) crc_thread.join();
  if (!write_status.ok()) {
    return write_status;
  }
  if (!expected_crc.has_value() && !async_crc) {
    crc = Crc32c(data);
  }
  // The entry's data ends at the file position.
  const int64_t end = Seek(build_fd_, 0, SEEK_CUR);
  if (end < 0 || static_cast<uint64_t>(end) < data.size()) {
    return absl::InternalError("Can't get the weight cache file position");
  }
  index_[name] = IndexValue{.id = id,
                            .crc = crc,
                            .sample_crc = SampleCrc32c(data),
                            .offset = static_cast<uint64_t>(end) - data.size(),
                            .size = data.size()};
  ++num_entries_;
  data_bytes_ += data.size();
  return absl::OkStatus();
}

absl::Status PersistentWeightCache::Insert(
    const std::string& name, const ::ml_drift::TensorDescriptor& desc) {
  return InsertRaw(name, desc, desc.GetData());
}

absl::Status PersistentWeightCache::Append(
    absl::string_view path, uint64_t identifier,
    absl::Span<const std::pair<std::string, ::ml_drift::TensorDescriptor>>
        extra_entries,
    bool verify_all_bytes) {
  if (extra_entries.empty()) return absl::OkStatus();
  PersistentWeightCache next;
  next.path_ = std::string(path);
  if (absl::Status status = next.OpenParentDir(); !status.ok()) return status;
  const std::string& path_str = next.path_;
  std::unique_ptr<::ml_drift::SerializationWeightCache> old_cache;
  Index old_index;
  uint32_t next_delta_gen = 1;
  uint32_t next_entry_id = 0;
  if (absl::Status status = OpenValidatedCache(
          path_str, next.dir_fd_, next.file_name_, identifier, &old_cache,
          &old_index, &next_delta_gen, &next_entry_id);
      !status.ok()) {
    return status;
  }
  absl::flat_hash_set<absl::string_view> known_names;
  known_names.reserve(old_index.entries.size() + extra_entries.size());
  for (const IndexEntry& e : old_index.entries) {
    known_names.insert(e.name);
  }
  std::vector<const std::pair<std::string, ::ml_drift::TensorDescriptor>*>
      to_add;
  to_add.reserve(extra_entries.size());
  for (const auto& entry : extra_entries) {
    if (known_names.insert(entry.first).second) {
      to_add.push_back(&entry);
    }
  }
  if (to_add.empty()) return absl::OkStatus();

#if defined(__APPLE__)
  if (!verify_all_bytes && next_delta_gen <= kMaxDeltaIndexes) {
    std::string cloned_name;
    std::string cloned_tmp;
    int clone_rc = -1;
    for (int attempt = 0; attempt < 16; ++attempt) {
      cloned_name = MakeUniqueTempPath(next.file_name_);
      cloned_tmp = SiblingPath(path_str, next.file_name_, cloned_name);
      clone_rc = clonefileat(next.dir_fd_, next.file_name_.c_str(),
                             next.dir_fd_, cloned_name.c_str(), CLONE_NOFOLLOW);
      if (clone_rc == 0 || errno != EEXIST) break;
    }
    if (clone_rc == 0) {
      // Re-validate the private clone itself before computing delta IDs/gen so
      // a concurrent writer replacing `path_str` between `OpenValidatedCache`
      // and `clonefile` cannot cause duplicate entry IDs or skipped delta gens.
      std::unique_ptr<::ml_drift::SerializationWeightCache> cloned_cache;
      Index cloned_index;
      uint32_t cloned_delta_gen = 1;
      uint32_t cloned_entry_id = 0;
      absl::Status cloned_open = OpenValidatedCache(
          cloned_tmp, next.dir_fd_, cloned_name, identifier, &cloned_cache,
          &cloned_index, &cloned_delta_gen, &cloned_entry_id);
      if (!cloned_open.ok()) {
        RemoveInDir(cloned_tmp, next.dir_fd_, cloned_name);
        return cloned_open;
      }
      absl::flat_hash_set<absl::string_view> cloned_known;
      cloned_known.reserve(cloned_index.entries.size() + extra_entries.size());
      for (const IndexEntry& e : cloned_index.entries) {
        cloned_known.insert(e.name);
      }
      std::vector<const std::pair<std::string, ::ml_drift::TensorDescriptor>*>
          cloned_to_add;
      cloned_to_add.reserve(extra_entries.size());
      for (const auto& entry : extra_entries) {
        if (cloned_known.insert(entry.first).second) {
          cloned_to_add.push_back(&entry);
        }
      }
      cloned_cache.reset();
      if (cloned_to_add.empty()) {
        RemoveInDir(cloned_tmp, next.dir_fd_, cloned_name);
        return absl::OkStatus();
      }
      if (cloned_delta_gen <= kMaxDeltaIndexes) {
        // Release old FD before mutating the clone and renaming over `path_str`.
        old_cache.reset();
        absl::Status status = AppendIncrementalToFile(
            cloned_tmp, next.dir_fd_, cloned_name, identifier, cloned_to_add,
            cloned_entry_id, cloned_delta_gen);
        if (status.ok()) {
          status = ReplaceFileAtomically(next.dir_fd_, cloned_tmp, cloned_name,
                                         path_str, next.file_name_);
        }
        if (status.ok()) return absl::OkStatus();
        RemoveInDir(cloned_tmp, next.dir_fd_, cloned_name);
        if (!absl::IsResourceExhausted(status)) return status;
        // Fall back to a compacting full rewrite if the padding budget ran out.
        if (absl::Status reopen =
                OpenValidatedCache(path_str, next.dir_fd_, next.file_name_,
                                   identifier, &old_cache, &old_index);
            !reopen.ok()) {
          return reopen;
        }
      } else {
        RemoveInDir(cloned_tmp, next.dir_fd_, cloned_name);
      }
    }
  }
#endif
  if (absl::Status status = next.StartBuild(identifier); !status.ok()) {
    return status;
  }
  for (const IndexEntry& e : old_index.entries) {
    if (e.value.offset > old_index.data_end ||
        e.value.size > old_index.data_end - e.value.offset) {
      return absl::DataLossError(
          absl::StrCat("Weight cache entry '", e.name, "' out of bounds"));
    }
    ::ml_drift::UnownedDataTensorDescriptor unowned;
    size_t page_offset = 0;
    ::ml_drift::ReleaseDataCallback release;
    if (absl::Status status = old_cache->LookUp(
            e.value.id, /*is_quantization_param_tensor=*/false, unowned,
            page_offset, release);
        !status.ok()) {
      return status;
    }
    Mapping mapping(std::move(release));
    const absl::Span<const uint8_t> data = unowned.GetData();
    if (data.size() != e.value.size ||
        SampleCrc32c(data) != e.value.sample_crc ||
        (verify_all_bytes && Crc32c(data) != e.value.crc)) {
      return absl::DataLossError(
          absl::StrCat("Corrupt weight cache entry '", e.name, "'"));
    }
    ::ml_drift::TensorDescriptor meta_desc;
    unowned.CopyWithoutData(&meta_desc);
    if (absl::Status status =
            ValidateWeightDescriptor(e.name, meta_desc, data.size());
        !status.ok()) {
      return status;
    }
    if (absl::Status status =
            next.InsertRaw(e.name, meta_desc, data, e.value.crc);
        !status.ok()) {
      return status;
    }
  }
  // Release all mmap handles on `path` before `Finish()` renames `tmp_path_`.
  old_cache.reset();
  for (const auto* entry : to_add) {
    if (absl::Status status = next.Insert(entry->first, entry->second);
        !status.ok()) {
      return status;
    }
  }
  return next.Finish();
}

absl::Status PersistentWeightCache::AppendIncrementalForTesting(
    absl::string_view path, uint64_t identifier,
    absl::Span<const std::pair<std::string, ::ml_drift::TensorDescriptor>>
        extra_entries) {
  if (extra_entries.empty()) return absl::OkStatus();
  PersistentWeightCache target;
  target.path_ = std::string(path);
  if (absl::Status status = target.OpenParentDir(); !status.ok()) {
    return status;
  }
  const std::string& path_str = target.path_;
  std::unique_ptr<::ml_drift::SerializationWeightCache> old_cache;
  Index old_index;
  uint32_t next_delta_gen = 1;
  uint32_t next_entry_id = 0;
  if (absl::Status status = OpenValidatedCache(
          path_str, target.dir_fd_, target.file_name_, identifier, &old_cache,
          &old_index, &next_delta_gen, &next_entry_id);
      !status.ok()) {
    return status;
  }
  if (next_delta_gen > kMaxDeltaIndexes) {
    return absl::ResourceExhaustedError("Exceeded maximum delta index count");
  }
  absl::flat_hash_set<absl::string_view> known_names;
  known_names.reserve(old_index.entries.size() + extra_entries.size());
  for (const IndexEntry& e : old_index.entries) {
    known_names.insert(e.name);
  }
  std::vector<const std::pair<std::string, ::ml_drift::TensorDescriptor>*>
      to_add;
  to_add.reserve(extra_entries.size());
  for (const auto& entry : extra_entries) {
    if (known_names.insert(entry.first).second) {
      to_add.push_back(&entry);
    }
  }
  if (to_add.empty()) return absl::OkStatus();
  old_cache.reset();
  std::string tmp_path;
  std::string tmp_name;
  if (absl::Status status = CopyFileToNewTemp(
          path_str, target.dir_fd_, target.file_name_, &tmp_path, &tmp_name);
      !status.ok()) {
    return status;
  }
  absl::Status status =
      AppendIncrementalToFile(tmp_path, target.dir_fd_, tmp_name, identifier,
                              to_add, next_entry_id, next_delta_gen);
  if (status.ok()) {
    status = ReplaceFileAtomically(target.dir_fd_, tmp_path, tmp_name,
                                   path_str, target.file_name_);
  }
  if (!status.ok()) RemoveInDir(tmp_path, target.dir_fd_, tmp_name);
  return status;
}

absl::Status PersistentWeightCache::Finish() {
  if (!building_) {
    return absl::FailedPreconditionError("The weight cache is not building");
  }
  Index index;
  index.entries.reserve(index_.size());
  for (const auto& [name, value] : index_) {
    index.entries.push_back(IndexEntry{.name = name, .value = value});
    index.data_end = std::max(index.data_end, value.offset + value.size);
  }
  std::sort(index.entries.begin(), index.entries.end(),
            [](const IndexEntry& a, const IndexEntry& b) {
              return a.value.id < b.value.id;
            });
  std::vector<uint8_t> serialized = SerializeIndex(index);
  ::ml_drift::TensorDescriptor index_desc(
      ::ml_drift::DataType::kUint8, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kLinear);
  index_desc.SetBHWCShape(
      ::ml_drift::BHWC(1, 1, 1, static_cast<int>(serialized.size())));
  index_desc.SetData(std::move(serialized));
  absl::Status status = cache_->Insert(
      kIndexId, /*is_quantization_param_tensor=*/true, index_desc);
  if (status.ok()) status = cache_->StopBuild();
  cache_.reset();
  build_fd_ = -1;
  building_ = false;
  if (status.ok()) {
    status = ReplaceFileAtomically(dir_fd_, tmp_path_, tmp_name_, path_,
                                   file_name_);
  }
  if (!status.ok()) RemoveTmpFile();
  tmp_path_.clear();
  tmp_name_.clear();
  return status;
}

uint64_t WeightCacheIdentifier(absl::string_view model_token,
                               absl::string_view gpu_key,
                               absl::string_view options_key) {
  const std::string key =
      // Length-prefixed, so that different keys can't give the same string.
      absl::StrCat("lrt_weight_cache:", PersistentWeightCache::kFormatVersion,
                   "|", model_token.size(), ":", model_token, "|",
                   gpu_key.size(), ":", gpu_key, "|", options_key.size(), ":",
                   options_key);
  return util::Fingerprint64(key.data(), key.size());
}

}  // namespace litert::tensor
