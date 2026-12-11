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

#include "webgpu/webgpu.h"  // from @dawn
#include "tensor/runners/ml_drift/ml_drift_webgpu_model_runner.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <span>  // NOLINT(build/c++20)
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <ios>
#include <system_error>  // NOLINT(build/c++11)
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#endif

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/executor.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/compute_pipeline_cache.h"  // from @ml_drift
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_api_util.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/litert_tensor_buffer_types.h"
#include "tensor/buffer.h"
#include "tensor/runners/litert/litert_buffer.h"
#include "tensor/runners/ml_drift/cache_file_util.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor {
namespace {

constexpr char kPipelineCacheMagic[8] = {'L', 'R', 'T', 'W',
                                         'G', 'P', 'C', '1'};
// Rejects absurd entry sizes / counts in corrupt files, and bounds the
// entries the cache holds.
constexpr uint32_t kMaxPipelineCacheEntryBytes = 64u << 20;
constexpr uint32_t kMaxPipelineCacheEntries = 1000000;
constexpr uint64_t kPipelineCacheHeaderBytes =
    sizeof(kPipelineCacheMagic) + sizeof(uint32_t);
constexpr uint64_t kPipelineCacheEntryHeaderBytes =
    sizeof(uint64_t) + sizeof(uint64_t) + sizeof(uint32_t);

using ReadFn = absl::FunctionRef<bool(char* data, size_t size)>;
using WriteFn = absl::FunctionRef<bool(const char* data, size_t size)>;

uint64_t Fnv1a64(absl::Span<const uint8_t> bytes) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint8_t b : bytes) {
    h ^= b;
    h *= 0x100000001b3ull;
  }
  return h;
}

template <typename T>
bool ReadPod(ReadFn read, T* value) {
  return read(reinterpret_cast<char*>(value), sizeof(T));
}

template <typename T>
bool WritePod(WriteFn write, const T& value) {
  return write(reinterpret_cast<const char*>(&value), sizeof(T));
}

#if !defined(_WIN32)
bool ReadExactFromFd(int fd, char* data, size_t size) {
  while (size > 0) {
    const ssize_t n = read(fd, data, size);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    data += n;
    size -= static_cast<size_t>(n);
  }
  return true;
}

bool WriteAllToFd(int fd, const char* data, size_t size) {
  while (size > 0) {
    const ssize_t n = write(fd, data, size);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    data += n;
    size -= static_cast<size_t>(n);
  }
  return true;
}
#endif

size_t DawnCacheLoad(std::span<const std::byte> key,
                     std::span<std::byte> value,
                     WebGpuPipelineDiskCache* cache) {
  if (cache == nullptr) return 0;
  return cache->LoadEntry(
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>(key.data()),
                          key.size()),
      absl::MakeSpan(reinterpret_cast<uint8_t*>(value.data()), value.size()));
}

void DawnCacheStore(std::span<const std::byte> key,
                    std::span<const std::byte> value,
                    WebGpuPipelineDiskCache* cache) {
  if (cache == nullptr) return;
  cache->StoreEntry(
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>(key.data()),
                          key.size()),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>(value.data()),
                          value.size()));
}

// Removes the whole pages inside `[data, data + size)` from the process
// working set once they were copied into staging memory. Host weights (e.g.
// memory-mapped from the persistent weight cache) are otherwise all resident
// at the end of the upload: unlike the OpenCL driver, which DMAs from the
// pinned host pages, the WebGPU uploads copy them on the CPU.
// `VirtualUnlock` on pages that are not locked only trims them from the
// working set (clean file pages go to the standby list); the memory stays
// valid. No-op on other platforms (`MADV_DONTNEED` would zero private pages).
void TrimFromWorkingSet(const void* data, size_t size) {
#if defined(_WIN32)
  static const size_t kPageSize = [] {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return static_cast<size_t>(info.dwPageSize);
  }();
  const uintptr_t begin = reinterpret_cast<uintptr_t>(data);
  const uintptr_t start = (begin + kPageSize - 1) & ~(kPageSize - 1);
  const uintptr_t end = (begin + size) & ~(kPageSize - 1);
  if (end <= start) return;
  (void)VirtualUnlock(reinterpret_cast<void*>(start), end - start);
#else
  (void)data;
  (void)size;
#endif
}

// Runs the compute pipeline compilations of `ml_drift::webgpu` on a pool of
// threads (the Dawn device is created with implicit device synchronization).
// The destructor drains remaining queued tasks so all scheduled pipelines
// finish while `Environment` members are alive and before `SavePipelineCache()`
// writes the disk cache.
class WebGpuCompileExecutor : public ml_drift::Executor {
 public:
  explicit WebGpuCompileExecutor(int num_threads) {
    threads_.reserve(num_threads);
    for (int i = 0; i < num_threads; ++i) {
      threads_.emplace_back([this] { WorkerLoop(); });
    }
  }
  ~WebGpuCompileExecutor() override {
    {
      absl::MutexLock lock(mutex_);
      stop_ = true;
    }
    for (std::thread& thread : threads_) thread.join();
  }

  void Schedule(std::function<void()> fn) override {
    absl::MutexLock lock(mutex_);
    tasks_.push_back(std::move(fn));
  }

 private:
  void WorkerLoop() {
    while (true) {
      std::function<void()> fn;
      {
        absl::MutexLock lock(mutex_);
        mutex_.Await(absl::Condition(
            +[](WebGpuCompileExecutor* self) {
              self->mutex_.AssertHeld();
              return self->stop_ || !self->tasks_.empty();
            },
            this));
        if (stop_ && tasks_.empty()) return;
        fn = std::move(tasks_.front());
        tasks_.pop_front();
      }
      fn();
    }
  }

  absl::Mutex mutex_;
  std::deque<std::function<void()>> tasks_ ABSL_GUARDED_BY(mutex_);
  bool stop_ ABSL_GUARDED_BY(mutex_) = false;
  std::vector<std::thread> threads_;
};

// `MlDriftWebGpuEnvironment::Options::compile_threads`, overridable with
// `LRT_WEBGPU_COMPILE_THREADS`.
int ResolveCompileThreads(int requested) {
  if (const char* env = std::getenv("LRT_WEBGPU_COMPILE_THREADS");
      env != nullptr && env[0] != '\0') {
    int parsed = 0;
    if (absl::SimpleAtoi(env, &parsed)) requested = parsed;
  }
  if (requested >= 0) return std::min(requested, 64);
  const int cores = static_cast<int>(std::thread::hardware_concurrency());
  return std::clamp(cores / 2, 1, 8);
}

}  // namespace

WebGpuPipelineDiskCache::WebGpuPipelineDiskCache(std::string path,
                                                 uint64_t max_total_bytes)
    : path_(std::move(path)), max_total_bytes_(max_total_bytes) {}

WebGpuPipelineDiskCache::Key WebGpuPipelineDiskCache::HashKey(
    absl::Span<const uint8_t> key) {
  const absl::string_view sv(reinterpret_cast<const char*>(key.data()),
                             key.size());
  return Key{.a = Fnv1a64(key),
             .b = (static_cast<uint64_t>(
                       static_cast<uint32_t>(absl::ComputeCrc32c(sv)))
                   << 32) |
                  static_cast<uint32_t>(key.size())};
}

void WebGpuPipelineDiskCache::Load() {
#if defined(_WIN32)
  std::ifstream in(path_, std::ios::binary | std::ios::ate);
  if (!in) return;
  const std::streamoff file_size = in.tellg();
  if (file_size < 0) return;
  in.seekg(0, std::ios::beg);
  LoadFrom(
      [&in](char* data, size_t size) {
        return static_cast<bool>(
            in.read(data, static_cast<std::streamsize>(size)));
      },
      static_cast<uint64_t>(file_size));
#else
  absl::StatusOr<ValidatedParentDir> dir = OpenValidatedParentDir(path_);
  if (!dir.ok()) {
    if (!absl::IsNotFound(dir.status())) {
      ABSL_LOG(WARNING) << "Ignoring the WebGPU pipeline cache: "
                        << dir.status();
    }
    return;
  }
  const absl::Cleanup close_dir = [dir_fd = dir->fd] { close(dir_fd); };
  const absl::StatusOr<int> fd =
      OpenValidatedCacheFileForRead(dir->fd, dir->file_name, path_);
  if (!fd.ok()) {
    if (!absl::IsNotFound(fd.status())) {
      ABSL_LOG(WARNING) << "Ignoring the WebGPU pipeline cache: "
                        << fd.status();
    }
    return;
  }
  const absl::Cleanup close_file = [file_fd = *fd] { close(file_fd); };
  struct stat st;
  if (fstat(*fd, &st) != 0 || st.st_size < 0) return;
  LoadFrom(
      [file_fd = *fd](char* data, size_t size) {
        return ReadExactFromFd(file_fd, data, size);
      },
      static_cast<uint64_t>(st.st_size));
#endif
}

void WebGpuPipelineDiskCache::LoadFrom(ReadFn read, uint64_t file_size) {
  const auto ignore = [this](absl::string_view what) {
    ABSL_LOG(WARNING) << "Ignoring " << what << " WebGPU pipeline cache '"
                      << path_ << "'";
  };
  char magic[sizeof(kPipelineCacheMagic)];
  uint32_t count = 0;
  if (file_size < kPipelineCacheHeaderBytes || !read(magic, sizeof(magic)) ||
      std::memcmp(magic, kPipelineCacheMagic, sizeof(magic)) != 0 ||
      !ReadPod(read, &count)) {
    ignore("invalid");
    return;
  }
  // The unread bytes of the file: every size is checked against them before
  // allocating.
  uint64_t remaining = file_size - kPipelineCacheHeaderBytes;
  if (count > kMaxPipelineCacheEntries ||
      count > remaining / kPipelineCacheEntryHeaderBytes) {
    ignore("corrupt");
    return;
  }
  absl::flat_hash_map<Key, std::string> loaded;
  loaded.reserve(count);
  uint64_t total_bytes = 0;
  for (uint32_t i = 0; i < count; ++i) {
    Key key;
    uint32_t size = 0;
    if (remaining < kPipelineCacheEntryHeaderBytes || !ReadPod(read, &key.a) ||
        !ReadPod(read, &key.b) || !ReadPod(read, &size)) {
      ignore("truncated");
      return;
    }
    remaining -= kPipelineCacheEntryHeaderBytes;
    if (size > kMaxPipelineCacheEntryBytes || size > remaining ||
        total_bytes + size > max_total_bytes_) {
      ignore("corrupt or oversized");
      return;
    }
    std::string value(size, '\0');
    if (size > 0 && !read(value.data(), size)) {
      ignore("truncated");
      return;
    }
    remaining -= size;
    total_bytes += size;
    if (!loaded.try_emplace(key, std::move(value)).second) {
      ignore("corrupt");
      return;
    }
  }
  absl::MutexLock lock(mutex_);
  entries_ = std::move(loaded);
  total_bytes_ = total_bytes;
  dirty_ = false;
  ABSL_LOG(INFO) << "Loaded " << entries_.size()
                 << " WebGPU pipeline cache entries from '" << path_ << "'";
}

bool WebGpuPipelineDiskCache::WriteTo(WriteFn write) const {
  if (!write(kPipelineCacheMagic, sizeof(kPipelineCacheMagic)) ||
      !WritePod(write, static_cast<uint32_t>(entries_.size()))) {
    return false;
  }
  for (const auto& [key, value] : entries_) {
    if (!WritePod(write, key.a) || !WritePod(write, key.b) ||
        !WritePod(write, static_cast<uint32_t>(value.size())) ||
        !write(value.data(), value.size())) {
      return false;
    }
  }
  return true;
}

absl::Status WebGpuPipelineDiskCache::Save() {
  absl::MutexLock lock(mutex_);
  if (!dirty_) return absl::OkStatus();
#if defined(_WIN32)
  const std::string tmp_path = absl::StrCat(path_, ".tmp.", RandomTempSuffix());
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      return absl::UnavailableError(absl::StrCat(
          "Cannot write the WebGPU pipeline cache '", tmp_path, "'"));
    }
    const bool written = WriteTo([&out](const char* data, size_t size) {
      return static_cast<bool>(
          out.write(data, static_cast<std::streamsize>(size)));
    });
    out.flush();
    if (!written || !out) {
      out.close();
      std::error_code ec;
      std::filesystem::remove(tmp_path, ec);
      return absl::UnavailableError(absl::StrCat(
          "Failed writing the WebGPU pipeline cache '", tmp_path, "'"));
    }
  }
  if (!MoveFileExA(tmp_path.c_str(), path_.c_str(),
                   MOVEFILE_REPLACE_EXISTING)) {
    std::error_code remove_ec;
    std::filesystem::remove(tmp_path, remove_ec);
    return absl::UnavailableError(
        absl::StrCat("Cannot replace the WebGPU pipeline cache '", path_, "'"));
  }
#else
  LRT_TENSOR_ASSIGN_OR_RETURN(const ValidatedParentDir dir,
                              OpenValidatedParentDir(path_));
  const absl::Cleanup close_dir = [dir_fd = dir.fd] { close(dir_fd); };
  // Randomly named and created exclusively without following symlinks, so
  // other users of a sticky directory can't pre-create or redirect it.
  const std::string tmp_name =
      absl::StrCat(dir.file_name, ".tmp.", RandomTempSuffix());
  const int fd =
      openat(dir.fd, tmp_name.c_str(),
             O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) {
    return absl::UnavailableError(absl::StrCat(
        "Cannot create a temporary WebGPU pipeline cache next to '", path_,
        "': ", std::strerror(errno)));
  }
  const bool written = WriteTo([fd](const char* data, size_t size) {
    return WriteAllToFd(fd, data, size);
  });
  const bool closed = close(fd) == 0;
  if (!written || !closed ||
      renameat(dir.fd, tmp_name.c_str(), dir.fd, dir.file_name.c_str()) != 0) {
    const int err = errno;
    unlinkat(dir.fd, tmp_name.c_str(), 0);
    return absl::UnavailableError(absl::StrCat(
        written && closed ? "Cannot replace" : "Failed writing",
        " the WebGPU pipeline cache '", path_, "': ", std::strerror(err)));
  }
#endif
  dirty_ = false;
  ABSL_LOG(INFO) << "Wrote " << entries_.size()
                 << " WebGPU pipeline cache entries to '" << path_ << "'";
  return absl::OkStatus();
}

size_t WebGpuPipelineDiskCache::LoadEntry(absl::Span<const uint8_t> key,
                                          absl::Span<uint8_t> value) {
  const Key k = HashKey(key);
  absl::MutexLock lock(mutex_);
  auto it = entries_.find(k);
  if (it == entries_.end()) return 0;
  if (value.empty()) return it->second.size();
  if (value.size() < it->second.size()) return 0;
  std::memcpy(value.data(), it->second.data(), it->second.size());
  ++hits_;
  return it->second.size();
}

void WebGpuPipelineDiskCache::StoreEntry(absl::Span<const uint8_t> key,
                                         absl::Span<const uint8_t> value) {
  if (value.size() > kMaxPipelineCacheEntryBytes) return;
  const Key k = HashKey(key);
  absl::MutexLock lock(mutex_);
  auto it = entries_.find(k);
  const uint64_t old_size = it == entries_.end() ? 0 : it->second.size();
  if ((it == entries_.end() && entries_.size() >= kMaxPipelineCacheEntries) ||
      total_bytes_ - old_size + value.size() > max_total_bytes_) {
    return;
  }
  std::string bytes(reinterpret_cast<const char*>(value.data()), value.size());
  if (it == entries_.end()) {
    entries_.emplace(k, std::move(bytes));
  } else {
    it->second = std::move(bytes);
  }
  total_bytes_ = total_bytes_ - old_size + value.size();
  dirty_ = true;
  ++stores_;
}

size_t WebGpuPipelineDiskCache::num_entries() const {
  absl::MutexLock lock(mutex_);
  return entries_.size();
}

size_t WebGpuPipelineDiskCache::num_hits() const {
  absl::MutexLock lock(mutex_);
  return hits_;
}

size_t WebGpuPipelineDiskCache::num_stores() const {
  absl::MutexLock lock(mutex_);
  return stores_;
}

MlDriftWebGpuEnvironment::MlDriftWebGpuEnvironment() = default;

MlDriftWebGpuEnvironment::MlDriftWebGpuEnvironment(
    wgpu::BackendType preferred_backend_type)
    : ml_drift::webgpu::Environment(preferred_backend_type) {}

MlDriftWebGpuEnvironment::~MlDriftWebGpuEnvironment() {
  if (initialized_) {
    // Joins the compile threads (pipelines they did not start are compiled on
    // demand, see `WebGpuCompileExecutor`) before saving their cache entries.
    GetComputePipelineCache()->set_executor(nullptr);
    WaitForCompletion().IgnoreError();
    SavePipelineCache();
  }
}

absl::Status MlDriftWebGpuEnvironment::Init() {
  if (initialized_) return absl::OkStatus();
  ml_drift::webgpu::Environment::InitParams params{
      .limits = nullptr,
      .use_low_power = options_.use_low_power,
      .enable_host_mapped_pointer = true,
      .cache_descriptor = nullptr,
  };
  wgpu::DawnCacheDeviceDescriptor cache_desc;
  if (!options_.pipeline_cache_path.empty()) {
    pipeline_cache_ =
        std::make_unique<WebGpuPipelineDiskCache>(options_.pipeline_cache_path);
    pipeline_cache_->Load();
    cache_desc.SetDawnLoadCacheDataCallback(&DawnCacheLoad,
                                            pipeline_cache_.get());
    cache_desc.SetDawnStoreCacheDataCallback(&DawnCacheStore,
                                             pipeline_cache_.get());
    params.cache_descriptor = &cache_desc;
  }
  LRT_TENSOR_RETURN_IF_ERROR(Initialize(params));
  initialized_ = true;
  const int compile_threads = ResolveCompileThreads(options_.compile_threads);
  if (compile_threads > 0) {
    GetComputePipelineCache()->set_executor(
        std::make_unique<WebGpuCompileExecutor>(compile_threads));
  }
  const ml_drift::GpuInfo& info = GetInfo();
  ABSL_LOG(INFO) << "Initialized ML Drift WebGPU device: '"
                 << GetPlatformDescription()
                 << "' (fp16=" << info.webgpu_info.supports_fp16
                 << ", subgroups=" << info.webgpu_info.supports_subgroups
                 << ", subgroup_size=[" << info.webgpu_info.min_subgroup_size
                 << ", " << info.webgpu_info.max_subgroup_size
                 << "], subgroup_matrix="
                 << info.webgpu_info.supports_subgroup_matrix
                 << ", timestamp_query="
                 << info.webgpu_info.supports_timestamp_query
                 << ", max_storage_buffer_binding_size="
                 << info.webgpu_info.max_storage_buffer_binding_size
                 << ", pipeline_cache='" << options_.pipeline_cache_path
                 << "', compile_threads=" << compile_threads << ")";
  return absl::OkStatus();
}

absl::Status MlDriftWebGpuEnvironment::WaitForCompletion() const {
  if (!initialized_) return absl::OkStatus();
  return ml_drift::webgpu::WaitUntilCompleted(queue(), device(),
                                              absl::Seconds(120));
}

absl::Status MlDriftWebGpuEnvironment::NoteQueuedUploadBytes(size_t bytes) {
  pending_upload_bytes_ += bytes;
  if (pending_upload_bytes_ < max_pending_upload_bytes()) {
    return absl::OkStatus();
  }
  pending_upload_bytes_ = 0;
  return WaitForUploads();
}

absl::Status MlDriftWebGpuEnvironment::WaitForUploads() {
  if (!initialized_) return absl::OkStatus();
  LRT_TENSOR_RETURN_IF_ERROR(WaitForCompletion());
  // Lets Dawn release the destroyed staging buffers of the completed uploads.
  device().Tick();
  return absl::OkStatus();
}

void MlDriftWebGpuEnvironment::SavePipelineCache() {
  if (pipeline_cache_ == nullptr) return;
  if (absl::Status status = pipeline_cache_->Save(); !status.ok()) {
    ABSL_LOG(WARNING) << status;
  }
}

namespace {

bool IsSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

bool IsIdentChar(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

absl::string_view Trim(absl::string_view s) {
  while (!s.empty() && IsSpace(s.front())) s.remove_prefix(1);
  while (!s.empty() && IsSpace(s.back())) s.remove_suffix(1);
  return s;
}

// Marks bytes inside `// ...` comments, `/* ... */` comments, preprocessor
// directives (`#...`), and string/char literals so ternary scanning ignores
// tokens inside them.
std::vector<uint8_t> BuildNonCodeMask(absl::string_view code) {
  std::vector<uint8_t> mask(code.size(), 0);
  const size_t n = code.size();
  bool at_line_start = true;
  for (size_t i = 0; i < n;) {
    const char c = code[i];
    if (at_line_start) {
      if (c == ' ' || c == '\t' || c == '\r') {
        ++i;
        continue;
      }
      if (c == '#') {
        while (i < n) {
          mask[i] = 1;
          if (code[i] == '\\' && i + 1 < n && code[i + 1] == '\n') {
            mask[i + 1] = 1;
            i += 2;
            continue;
          }
          if (code[i] == '\\' && i + 2 < n && code[i + 1] == '\r' &&
              code[i + 2] == '\n') {
            mask[i + 1] = 1;
            mask[i + 2] = 1;
            i += 3;
            continue;
          }
          if (code[i] == '\n') {
            ++i;
            break;
          }
          ++i;
        }
        at_line_start = true;
        continue;
      }
    }
    if (c == '/' && i + 1 < n && code[i + 1] == '/') {
      while (i < n && code[i] != '\n') {
        mask[i++] = 1;
      }
      continue;
    }
    if (c == '/' && i + 1 < n && code[i + 1] == '*') {
      mask[i++] = 1;
      mask[i++] = 1;
      while (i < n) {
        mask[i] = 1;
        if (code[i] == '*' && i + 1 < n && code[i + 1] == '/') {
          mask[i + 1] = 1;
          i += 2;
          break;
        }
        ++i;
      }
      continue;
    }
    if (c == '"' || c == '\'') {
      const char quote = c;
      mask[i++] = 1;
      while (i < n) {
        mask[i] = 1;
        if (code[i] == '\\' && i + 1 < n) {
          mask[i + 1] = 1;
          i += 2;
          continue;
        }
        if (code[i] == quote) {
          ++i;
          break;
        }
        ++i;
      }
      at_line_start = false;
      continue;
    }
    at_line_start = (c == '\n');
    ++i;
  }
  return mask;
}

// Returns the identifier ending immediately before `idx` (skipping whitespace
// and comments), or empty if none.
absl::string_view PrecedingWord(absl::string_view code,
                                const std::vector<uint8_t>& mask, size_t idx,
                                size_t* word_start = nullptr) {
  while (idx > 0 && (mask[idx - 1] || IsSpace(code[idx - 1]))) --idx;
  const size_t end = idx;
  while (idx > 0 && !mask[idx - 1] && IsIdentChar(code[idx - 1])) --idx;
  if (idx == end) return {};
  if (idx > 0 && !mask[idx - 1] && code[idx - 1] == '.') return {};
  if (word_start != nullptr) *word_start = idx;
  return code.substr(idx, end - idx);
}

bool IsControlFlowKeyword(absl::string_view w) {
  return w == "if" || w == "while" || w == "for";
}

// Whether `code[begin, end)` indexes an array or buffer (`[`) or calls a
// tensor read accessor: `.Read(`, `.Read<T>(` or another `.Read*(` /
// `.Read*<T>(` method (e.g. `ReadNearest`).
bool ContainsMemoryRead(absl::string_view code,
                        const std::vector<uint8_t>& mask, size_t begin,
                        size_t end) {
  constexpr absl::string_view kRead = ".Read";
  for (size_t i = begin; i < end; ++i) {
    if (mask[i]) continue;
    if (code[i] == '[') return true;
    if (!absl::StartsWith(code.substr(i, end - i), kRead)) continue;
    size_t k = i;
    while (k < i + kRead.size() && !mask[k]) ++k;
    if (k < i + kRead.size()) continue;
    while (k < end && !mask[k] && IsIdentChar(code[k])) ++k;
    while (k < end && !mask[k] && IsSpace(code[k])) ++k;
    if (k < end && !mask[k] && (code[k] == '(' || code[k] == '<')) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::string RenameWgslReservedLocals(absl::string_view code) {
  // WGSL reserved words that kernels written for OpenCL / Metal may use as
  // local variable names.
  static constexpr absl::string_view kReserved[] = {
      "active", "common", "filter", "layout", "match",  "mod",    "move",
      "pass",   "partition", "self", "set",   "shared", "smooth", "target",
      "use",    "precise", "patch", "meta",   "get",    "ref",    "from",
      "of",     "where",   "with",  "yield",  "unless", "macro",  "module"};
  static constexpr absl::string_view kTypes[] = {
      "bool",  "int",   "int2",  "int3",   "int4",   "uint",  "uint2",
      "uint3", "uint4", "float", "float2", "float3", "float4", "half",
      "half2", "half3", "half4", "short",  "char",   "uchar", "ushort"};
  const auto is_word_char = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
  };
  // Identifiers and their offsets.
  std::vector<std::pair<size_t, absl::string_view>> words;
  for (size_t i = 0; i < code.size();) {
    if (is_word_char(code[i]) &&
        !std::isdigit(static_cast<unsigned char>(code[i]))) {
      size_t j = i;
      while (j < code.size() && is_word_char(code[j])) ++j;
      words.emplace_back(i, code.substr(i, j - i));
      i = j;
    } else {
      ++i;
    }
  }
  // Reserved words declared as `<type> <name>`.
  absl::flat_hash_set<absl::string_view> declared;
  for (size_t k = 1; k < words.size(); ++k) {
    if (absl::c_linear_search(kReserved, words[k].second) &&
        absl::c_linear_search(kTypes, words[k - 1].second)) {
      const size_t gap_begin = words[k - 1].first + words[k - 1].second.size();
      if (Trim(code.substr(gap_begin, words[k].first - gap_begin)).empty()) {
        declared.insert(words[k].second);
      }
    }
  }
  if (declared.empty()) return std::string(code);
  std::string out;
  out.reserve(code.size() + 16 * declared.size());
  size_t copied = 0;
  for (const auto& [offset, word] : words) {
    if (!declared.contains(word)) continue;
    // Not a member (`args.active`).
    if (offset > 0 && code[offset - 1] == '.') continue;
    absl::StrAppend(&out, code.substr(copied, offset - copied), "lrt_");
    copied = offset;
  }
  absl::StrAppend(&out, code.substr(copied));
  return out;
}

absl::StatusOr<std::string> RewriteTernariesAsWgslSelect(
    absl::string_view code) {
  std::string out(code);
  std::vector<uint8_t> mask = BuildNonCodeMask(out);
  size_t pos = out.rfind('?');
  while (pos != std::string::npos) {
    if (mask[pos]) {
      pos = pos == 0 ? std::string::npos : out.rfind('?', pos - 1);
      continue;
    }
    // The condition: back to the enclosing bracket, statement, argument,
    // assignment or enclosing conditional (`?` / `:`), everything binding
    // tighter than `?:`.
    size_t start = pos;
    int depth = 0;
    size_t outer_close_paren_after = 0;
    while (start > 0) {
      if (mask[start - 1]) {
        --start;
        continue;
      }
      const char c = out[start - 1];
      if (c == ')' || c == ']') {
        if (depth == 0 && c == ')') {
          outer_close_paren_after = start;
        }
        ++depth;
      } else if (c == '(' || c == '[') {
        if (depth == 0) break;
        --depth;
        if (depth == 0 && c == '(' && outer_close_paren_after > 0) {
          const absl::string_view kw = PrecedingWord(out, mask, start - 1);
          if (IsControlFlowKeyword(kw)) {
            start = outer_close_paren_after;
            break;
          }
          outer_close_paren_after = 0;
        }
      } else if (depth == 0) {
        if (c == ';' || c == '{' || c == '}' || c == ',' || c == '?') break;
        if (c == ':') {
          if (start >= 2 && !mask[start - 2] && out[start - 2] == ':') {
            --start;  // `::`
          } else {
            break;
          }
        } else if (c == '=') {
          const char prev = (start >= 2 && !mask[start - 2]) ? out[start - 2]
                                                             : '\0';
          const char next = !mask[start] ? out[start] : '\0';
          const bool comparison =
              next == '=' || prev == '=' || prev == '!' ||
              ((prev == '<' || prev == '>') &&
               !(start >= 3 && !mask[start - 3] && out[start - 3] == prev));
          if (!comparison) break;
          if (prev == '=' || prev == '!' || prev == '<' || prev == '>') {
            --start;  // The first character of the two-character operator.
          }
        } else if (IsIdentChar(c)) {
          size_t word_start = start - 1;
          while (word_start > 0 && !mask[word_start - 1] &&
                 IsIdentChar(out[word_start - 1])) {
            --word_start;
          }
          const bool member = word_start > 0 && !mask[word_start - 1] &&
                              out[word_start - 1] == '.';
          const absl::string_view word =
              absl::string_view(out).substr(word_start, start - word_start);
          if (!member && (word == "return" || word == "else")) {
            break;
          }
          start = word_start;
          continue;
        }
      }
      --start;
    }
    // The `:` of this conditional (inner conditionals to the right were
    // already rewritten).
    size_t colon = pos + 1;
    depth = 0;
    bool found = false;
    for (; colon < out.size(); ++colon) {
      if (mask[colon]) continue;
      const char c = out[colon];
      if (c == '(' || c == '[') {
        ++depth;
      } else if (c == ')' || c == ']') {
        if (--depth < 0) break;
      } else if (depth == 0 && c == ':') {
        if (colon + 1 < out.size() && !mask[colon + 1] &&
            out[colon + 1] == ':') {
          ++colon;  // `::`
          continue;
        }
        found = true;
        break;
      } else if (depth == 0 && c == ';') {
        break;
      }
    }
    if (!found) {
      // Not a conditional expression we understand: leave it to ML Drift.
      pos = pos == 0 ? std::string::npos : out.rfind('?', pos - 1);
      continue;
    }
    // The false branch: up to the end of the enclosing bracket, argument,
    // statement or enclosing conditional.
    size_t end = colon + 1;
    depth = 0;
    for (; end < out.size(); ++end) {
      if (mask[end]) continue;
      const char c = out[end];
      if (c == '(' || c == '[') {
        ++depth;
      } else if (c == ')' || c == ']') {
        if (depth == 0) break;
        --depth;
      } else if (depth == 0) {
        if (c == ';' || c == ',' || c == '{' || c == '}') break;
        if (c == ':') {
          if (end + 1 < out.size() && !mask[end + 1] && out[end + 1] == ':') {
            ++end;
            continue;
          }
          break;
        }
      }
    }
    const absl::string_view view(out);
    const std::string cond(Trim(view.substr(start, pos - start)));
    const std::string if_true(Trim(view.substr(pos + 1, colon - pos - 1)));
    const std::string if_false(Trim(view.substr(colon + 1, end - colon - 1)));

    // Lower statement-level assignments / declarations with guarded memory
    // reads (`.Read(` or `[`) to `if` / `else` rather than WGSL `select()`,
    // because `select()` evaluates both branches unconditionally and would
    // issue out-of-bounds buffer reads when Dawn runs with
    // `disable_robustness`.
    const bool has_mem_read = ContainsMemoryRead(out, mask, pos + 1, colon) ||
                              ContainsMemoryRead(out, mask, colon + 1, end);
    bool lowered_as_if = false;
    if (has_mem_read && end < out.size() && !mask[end] && out[end] == ';') {
      size_t eq_idx = start;
      while (eq_idx > 0 && (mask[eq_idx - 1] || IsSpace(out[eq_idx - 1]))) {
        --eq_idx;
      }
      if (eq_idx > 0 && !mask[eq_idx - 1] && out[eq_idx - 1] == '=') {
        const size_t eq_pos = eq_idx - 1;
        size_t op_start = eq_pos;
        if (op_start > 0 && !mask[op_start - 1]) {
          const char p = out[op_start - 1];
          if (p == '+' || p == '-' || p == '*' || p == '/' || p == '%' ||
              p == '&' || p == '|' || p == '^') {
            --op_start;
          } else if ((p == '<' || p == '>') && op_start >= 2 &&
                     !mask[op_start - 2] && out[op_start - 2] == p) {
            op_start -= 2;
          }
        }
        // Scan backward to the start of the statement.
        size_t stmt_start = op_start;
        int lhs_depth = 0;
        size_t lhs_close_paren = 0;
        bool preceded_by_control = false;
        while (stmt_start > 0) {
          if (mask[stmt_start - 1]) {
            --stmt_start;
            continue;
          }
          const char c = out[stmt_start - 1];
          if (c == ')' || c == ']') {
            if (lhs_depth == 0 && c == ')') lhs_close_paren = stmt_start;
            ++lhs_depth;
          } else if (c == '(' || c == '[') {
            if (lhs_depth == 0) break;
            --lhs_depth;
            if (lhs_depth == 0 && c == '(' && lhs_close_paren > 0) {
              if (IsControlFlowKeyword(
                      PrecedingWord(out, mask, stmt_start - 1))) {
                stmt_start = lhs_close_paren;
                preceded_by_control = true;
                break;
              }
              lhs_close_paren = 0;
            }
          } else if (lhs_depth == 0) {
            if (c == ';' || c == '{' || c == '}') break;
            if (IsIdentChar(c)) {
              size_t ws = stmt_start - 1;
              while (ws > 0 && !mask[ws - 1] && IsIdentChar(out[ws - 1])) --ws;
              const bool member =
                  ws > 0 && !mask[ws - 1] && out[ws - 1] == '.';
              const absl::string_view w =
                  absl::string_view(out).substr(ws, stmt_start - ws);
              if (!member && w == "else") {
                preceded_by_control = true;
                break;
              }
              stmt_start = ws;
              continue;
            }
          }
          --stmt_start;
        }
        while (stmt_start < op_start &&
               (mask[stmt_start] || IsSpace(out[stmt_start]))) {
          ++stmt_start;
        }
        const absl::string_view lhs =
            Trim(view.substr(stmt_start, op_start - stmt_start));
        const absl::string_view assign_op =
            view.substr(op_start, eq_pos + 1 - op_start);
        if (!lhs.empty()) {
          std::string if_stmt;
          bool is_decl = false;
          if (assign_op == "=" && IsIdentChar(lhs.back())) {
            size_t var_start = lhs.size();
            while (var_start > 0 && IsIdentChar(lhs[var_start - 1])) {
              --var_start;
            }
            const absl::string_view prefix = Trim(lhs.substr(0, var_start));
            const absl::string_view var_name = lhs.substr(var_start);
            if (!prefix.empty() && !var_name.empty() &&
                prefix.back() != '.' && prefix.back() != ']') {
              absl::string_view decl_type = prefix;
              if (absl::StartsWith(decl_type, "const") &&
                  decl_type.size() > 5 && IsSpace(decl_type[5])) {
                decl_type = Trim(decl_type.substr(5));
              }
              if_stmt = absl::StrCat(decl_type, " ", var_name, "; if (", cond,
                                     ") { ", var_name, " = ", if_true,
                                     "; } else { ", var_name, " = ", if_false,
                                     "; }");
              is_decl = true;
            }
          }
          if (!is_decl) {
            if_stmt = absl::StrCat("if (", cond, ") { ", lhs, " ", assign_op,
                                   " ", if_true, "; } else { ", lhs, " ",
                                   assign_op, " ", if_false, "; }");
          }
          if (preceded_by_control) {
            if_stmt = absl::StrCat("{ ", if_stmt, " }");
          }
          out.replace(stmt_start, end + 1 - stmt_start, if_stmt);
          mask = BuildNonCodeMask(out);
          pos = stmt_start == 0 ? std::string::npos
                                : out.rfind('?', stmt_start - 1);
          lowered_as_if = true;
        }
      }
    }
    if (lowered_as_if) continue;
    if (has_mem_read) {
      // `select()` would read memory the condition guards.
      return absl::UnimplementedError(absl::StrCat(
          "ML Drift WebGPU can't lower the conditional expression with a "
          "guarded memory read '",
          view.substr(start, end - start), "' to if / else"));
    }

    const std::string replacement = absl::StrCat(
        " select(", if_false, ", ", if_true, ", ", cond, ")");
    out.replace(start, end - start, replacement);
    mask = BuildNonCodeMask(out);
    pos = start == 0 ? std::string::npos : out.rfind('?', start - 1);
  }
  return out;
}

bool IsWebGpuLinearBufferTensor(const ml_drift::webgpu::SpatialTensor& tensor) {
  const ml_drift::TensorStorageType storage = tensor.GetStorageType();
  return (storage == ml_drift::TensorStorageType::kBuffer ||
          storage == ml_drift::TensorStorageType::kImageBuffer) &&
         tensor.GetBufferHandle() != nullptr;
}

absl::Status WriteWebGpuTensorBytes(MlDriftWebGpuEnvironment& env,
                                    ml_drift::webgpu::SpatialTensor& tensor,
                                    const void* data, size_t size) {
  if (size == 0) return absl::OkStatus();
  if (!IsWebGpuLinearBufferTensor(tensor)) {
    if (size < tensor.GetMemorySizeInBytes()) {
      return absl::InvalidArgumentError(
          absl::StrCat("WriteWebGpuTensorBytes: ", size, " bytes for a ",
                       tensor.GetMemorySizeInBytes(), "-byte texture tensor"));
    }
    return tensor.WriteData(env.queue(), data);
  }
  if (size > tensor.GetMemorySizeInBytes()) {
    return absl::InvalidArgumentError(
        absl::StrCat("WriteWebGpuTensorBytes: ", size, " bytes for a ",
                     tensor.GetMemorySizeInBytes(), "-byte tensor"));
  }
  if (tensor.offset() % 4 != 0) {
    return absl::InvalidArgumentError(
        "WriteWebGpuTensorBytes: the tensor offset is not 4-byte aligned");
  }
  const size_t aligned = size & ~size_t{3};
  if (aligned > 0) {
    env.queue().WriteBuffer(tensor.GetBufferHandle(), tensor.offset(), data,
                            aligned);
  }
  if (aligned < size) {
    // WebGPU writes multiples of 4 bytes: pad the tail with zeros.
    uint8_t tail[4] = {0, 0, 0, 0};
    std::memcpy(tail, static_cast<const uint8_t*>(data) + aligned,
                size - aligned);
    env.queue().WriteBuffer(tensor.GetBufferHandle(), tensor.offset() + aligned,
                            tail, sizeof(tail));
  }
  return absl::OkStatus();
}

absl::Status UploadWebGpuConstTensorBytes(
    MlDriftWebGpuEnvironment& env, ml_drift::webgpu::SpatialTensor& tensor,
    const void* data, size_t size) {
  constexpr size_t kMinStagingBytes = size_t{64} << 10;
  constexpr size_t kMaxChunkBytes = size_t{16} << 20;
  constexpr size_t kCopyGrainBytes = size_t{1} << 20;
  if (!IsWebGpuLinearBufferTensor(tensor) || size < kMinStagingBytes ||
      size > tensor.GetMemorySizeInBytes() || tensor.offset() % 4 != 0) {
    LRT_TENSOR_RETURN_IF_ERROR(WriteWebGpuTensorBytes(env, tensor, data, size));
    return env.NoteQueuedUploadBytes(size);
  }
  const wgpu::Device& device = env.device();
  const size_t aligned = size & ~size_t{3};
  const auto* src = static_cast<const uint8_t*>(data);
  for (size_t pos = 0; pos < aligned;) {
    const size_t chunk = std::min(kMaxChunkBytes, aligned - pos);
    wgpu::BufferDescriptor staging_desc = {
        .usage = wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::CopySrc,
        .size = chunk,
        .mappedAtCreation = true,
    };
    wgpu::Buffer staging = device.CreateBuffer(&staging_desc);
    void* mapped = staging ? staging.GetMappedRange(0, chunk) : nullptr;
    if (mapped == nullptr) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Failed to create a mapped WebGPU staging buffer of ", chunk,
          " bytes"));
    }
    // Several threads fault in and copy the (often memory-mapped) source
    // pages: a single thread copies about 1.5 GB/s into write-combined
    // staging memory.
    ParallelFor(
        chunk, kCopyGrainBytes,
        [&](size_t begin, size_t end) {
          std::memcpy(static_cast<uint8_t*>(mapped) + begin,
                      src + pos + begin, end - begin);
        },
        /*max_threads=*/8);
    staging.Unmap();
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(staging, 0, tensor.GetBufferHandle(),
                               tensor.offset() + pos, chunk);
    wgpu::CommandBuffer commands = encoder.Finish();
    env.queue().Submit(1, &commands);
    // Released by Dawn once the copy completed.
    staging.Destroy();
    LRT_TENSOR_RETURN_IF_ERROR(env.NoteQueuedUploadBytes(chunk));
    pos += chunk;
  }
  if (aligned < size) {
    uint8_t tail[4] = {0, 0, 0, 0};
    std::memcpy(tail, src + aligned, size - aligned);
    env.queue().WriteBuffer(tensor.GetBufferHandle(), tensor.offset() + aligned,
                            tail, sizeof(tail));
    LRT_TENSOR_RETURN_IF_ERROR(env.NoteQueuedUploadBytes(sizeof(tail)));
  }
  return absl::OkStatus();
}

ml_drift::TensorStorageType MlDriftWebGpuBackend::GetStorageTypeForBuilder(
    const Environment& env, bool env_initialized) {
  if (!env_initialized || !env.initialized() ||
      env.options().force_buffer_storage) {
    return ml_drift::TensorStorageType::kBuffer;
  }
  return ml_drift::webgpu::GetFastestStorageType(env.GetInfo());
}

absl::Status MlDriftWebGpuBackend::InitInferenceContext(
    InferenceContext* ctx, const ml_drift::CreateGpuModelInfo& create_info,
    ml_drift::GpuModel* model, Environment* env,
    const ml_drift::ExternalTensorsInfo& external_tensors) {
  if (!env->initialized()) {
    return absl::FailedPreconditionError(
        "MlDriftWebGpuBackend: environment is not initialized");
  }
  // ML Drift's WGSL translation mishandles (and may crash on) `#undef` and
  // macros expanding to other macros. It also only handles `x = c ? a : b;`
  // statements and keeps the names of local variables: rewrite every
  // conditional expression (into `select()` or `if` / `else`) and rename the
  // locals named like WGSL reserved words.
  const auto adapt = [](ml_drift::GpuNode& node) -> absl::Status {
    if (node.gpu_operation == nullptr) return absl::OkStatus();
    std::string& code = node.gpu_operation->code_;
    if (absl::StrContains(code, "#undef")) {
      return absl::UnimplementedError(absl::StrCat(
          "The kernel of '", node.name,
          "' uses preprocessor directives that ML Drift WebGPU does not "
          "support"));
    }
    if (absl::StrContains(code, '?')) {
      absl::StatusOr<std::string> rewritten =
          RewriteTernariesAsWgslSelect(code);
      if (!rewritten.ok()) {
        return absl::Status(rewritten.status().code(),
                            absl::StrCat("The kernel of '", node.name,
                                         "': ", rewritten.status().message()));
      }
      code = *std::move(rewritten);
    }
    code = RenameWgslReservedLocals(code);
    return absl::OkStatus();
  };
  for (ml_drift::GpuNode& node : model->nodes) {
    LRT_TENSOR_RETURN_IF_ERROR(adapt(node));
  }
  for (auto& [name, subgraph] : model->subgraphs) {
    for (ml_drift::GpuNode& node : subgraph.nodes) {
      LRT_TENSOR_RETURN_IF_ERROR(adapt(node));
    }
  }
  // `LRT_WEBGPU_DUMP_KERNELS=1` logs the kernels of every model node, to map
  // WGSL validation errors back to their operations.
  if (const char* dump = std::getenv("LRT_WEBGPU_DUMP_KERNELS");
      dump != nullptr && dump[0] == '1') {
    for (size_t i = 0; i < model->nodes.size(); ++i) {
      const ml_drift::GpuNode& node = model->nodes[i];
      ABSL_LOG(INFO) << "LRT_WEBGPU_KERNEL node=" << i << " name='"
                     << node.name << "' code:\n"
                     << (node.gpu_operation != nullptr
                             ? node.gpu_operation->code_
                             : std::string());
    }
  }
  // Pipeline creation reports invalid WGSL through the device error callback
  // only (the pipelines are then invalid and their dispatches do nothing).
  const int errors_before = env->GetDeviceUnhandledErrorsTotalCount();
  ml_drift::CreateGpuModelInfo info = create_info;
  // Caller-provided external tensors override any existing entry with the
  // same id (matches `MlDriftMetalBackend`).
  for (const auto& [id, tensor] : external_tensors.immutable_tensors) {
    info.external_mutable_tensors.erase(id);
    info.external_immutable_tensors[id] = tensor;
  }
  for (const auto& [id, desc] : external_tensors.mutable_tensors) {
    info.external_immutable_tensors.erase(id);
    info.external_mutable_tensors[id] = desc;
  }
  LRT_TENSOR_RETURN_IF_ERROR(ctx->InitFromGpuModel(*env, info, model));
  // Drain compute pipelines scheduled on `WebGpuCompileExecutor` before
  // checking unhandled device errors or returning to callers (which may save
  // the Dawn pipeline cache immediately after `BuildModel()`).
  LRT_TENSOR_RETURN_IF_ERROR(
      ctx->CreateCommandBuffers(*env, /*num_nodes_per_encoder=*/1 << 20)
          .status());
  const int new_errors =
      env->GetDeviceUnhandledErrorsTotalCount() - errors_before;
  if (new_errors > 0) {
    return absl::InternalError(absl::StrCat(
        "WebGPU reported ", new_errors,
        " error(s) while compiling the model (see the log; "
        "LRT_WEBGPU_DUMP_KERNELS=1 logs the kernels)"));
  }
  return absl::OkStatus();
}

absl::Status MlDriftWebGpuBackend::SetInputTensorFloat(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    const ml_drift::TensorFloat32& tensor) {
  Tensor* gpu_tensor = ctx->GetTensor(id);
  if (gpu_tensor == nullptr) {
    return absl::NotFoundError(absl::StrCat("No WebGPU tensor for id ", id));
  }
  ml_drift::TensorDescriptor desc = gpu_tensor->GetDescriptor();
  desc.UploadData(tensor);
  return UploadTensorDescriptorData(gpu_tensor, env, desc);
}

absl::Status MlDriftWebGpuBackend::SetInputTensorInt32(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    const ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32>&
        tensor) {
  Tensor* gpu_tensor = ctx->GetTensor(id);
  if (gpu_tensor == nullptr) {
    return absl::NotFoundError(absl::StrCat("No WebGPU tensor for id ", id));
  }
  ml_drift::TensorDescriptor desc = gpu_tensor->GetDescriptor();
  desc.UploadData(tensor);
  return UploadTensorDescriptorData(gpu_tensor, env, desc);
}

absl::Status MlDriftWebGpuBackend::GetOutputTensorFloat(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    ml_drift::TensorFloat32* tensor) {
  Tensor* gpu_tensor = ctx->GetTensor(id);
  if (gpu_tensor == nullptr) {
    return absl::NotFoundError(absl::StrCat("No WebGPU tensor for id ", id));
  }
  ml_drift::TensorDescriptor desc;
  LRT_TENSOR_RETURN_IF_ERROR(TensorToDescriptor(gpu_tensor, env, &desc));
  desc.DownloadData(tensor);
  return absl::OkStatus();
}

absl::Status MlDriftWebGpuBackend::GetOutputTensorInt32(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    ml_drift::TensorInt32* tensor) {
  Tensor* gpu_tensor = ctx->GetTensor(id);
  if (gpu_tensor == nullptr) {
    return absl::NotFoundError(absl::StrCat("No WebGPU tensor for id ", id));
  }
  ml_drift::TensorDescriptor desc;
  LRT_TENSOR_RETURN_IF_ERROR(TensorToDescriptor(gpu_tensor, env, &desc));
  desc.DownloadData(tensor);
  return absl::OkStatus();
}

absl::Status MlDriftWebGpuBackend::CreateConstTensor(
    Environment* env, const ml_drift::TensorDescriptor& desc, Tensor* tensor,
    ConstTensorUploadBatch* upload_batch) {
  const auto& data = desc.GetData();
  const uint64_t expected_size = desc.GetMemorySizeInBytes();
  if (!data.empty() && data.size() < expected_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Constant tensor data has ", data.size(),
                     " bytes, expected ", expected_size));
  }
  // Dawn reports out-of-memory allocations through the uncaptured error
  // callback while `CreateFromDescriptor` still succeeds.
  const auto create =
      [env, tensor](const ml_drift::TensorDescriptor& d) -> absl::Status {
    const int oom_before = env->GetDeviceUnhandledErrorsOutOfMemoryCount();
    LRT_TENSOR_RETURN_IF_ERROR(tensor->CreateFromDescriptor(env->device(), d));
    if (env->GetDeviceUnhandledErrorsOutOfMemoryCount() != oom_before) {
      return absl::ResourceExhaustedError(
          "WebGPU device ran out of memory creating a constant tensor");
    }
    return absl::OkStatus();
  };
  const ml_drift::TensorStorageType storage = desc.GetStorageType();
  if (data.empty() || (storage != ml_drift::TensorStorageType::kBuffer &&
                       storage != ml_drift::TensorStorageType::kImageBuffer)) {
    return create(desc);
  }
  ml_drift::TensorDescriptor desc_without_data;
  desc.CopyWithoutData(&desc_without_data);
  LRT_TENSOR_RETURN_IF_ERROR(create(desc_without_data));
  const size_t size = static_cast<size_t>(expected_size);
  if (upload_batch != nullptr) {
    return upload_batch->Write(tensor, data.data(), size);
  }
  return UploadWebGpuConstTensorBytes(*env, *tensor, data.data(), size);
}

absl::Status MlDriftWebGpuBackend::CreateConstTensorFromHostData(
    Environment* env, const ml_drift::TensorDescriptor& desc,
    absl::Span<const uint8_t> data, bool /*zero_copy*/, Tensor* tensor,
    std::shared_ptr<const void>* keep_alive,
    std::shared_ptr<const void> /*host_owner*/,
    ConstTensorUploadBatch* upload_batch) {
  keep_alive->reset();
  const uint64_t expected_size = desc.GetMemorySizeInBytes();
  if (data.size() < expected_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Constant tensor data has ", data.size(),
                     " bytes, expected ", expected_size));
  }
  ml_drift::TensorDescriptor desc_without_data;
  desc.CopyWithoutData(&desc_without_data);
  LRT_TENSOR_RETURN_IF_ERROR(
      tensor->CreateFromDescriptor(env->device(), desc_without_data));
  const size_t size = static_cast<size_t>(expected_size);
  if (upload_batch != nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(upload_batch->Write(tensor, data.data(), size));
    TrimFromWorkingSet(data.data(), size);
    return absl::OkStatus();
  }
  LRT_TENSOR_RETURN_IF_ERROR(
      UploadWebGpuConstTensorBytes(*env, *tensor, data.data(), size));
  TrimFromWorkingSet(data.data(), size);
  return absl::OkStatus();
}

absl::Status MlDriftWebGpuBackend::UploadTensorDescriptorData(
    Tensor* tensor, Environment* env, const ml_drift::TensorDescriptor& desc) {
  const size_t size = static_cast<size_t>(tensor->GetMemorySizeInBytes());
  if (desc.GetData().size() < size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UploadTensorDescriptorData: descriptor holds ", desc.GetData().size(),
        " bytes, tensor needs ", size));
  }
  return WriteWebGpuTensorBytes(*env, *tensor, desc.GetData().data(), size);
}

absl::Status MlDriftWebGpuBackend::TensorToDescriptor(
    Tensor* tensor, Environment* env, ml_drift::TensorDescriptor* desc) {
  if (!IsWebGpuLinearBufferTensor(*tensor) || tensor->offset() == 0) {
    return tensor->ToDescriptor(env->device(), desc);
  }
  // `SpatialTensor::ToDescriptor` reads from the start of the buffer.
  const uint64_t size = tensor->GetMemorySizeInBytes();
  const uint64_t aligned_size = (size + 3) & ~uint64_t{3};
  wgpu::BufferDescriptor readback_desc = {
      .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
      .size = aligned_size,
  };
  wgpu::Buffer readback = env->device().CreateBuffer(&readback_desc);
  wgpu::CommandEncoder encoder = env->device().CreateCommandEncoder();
  encoder.CopyBufferToBuffer(tensor->GetBufferHandle(), tensor->offset(),
                             readback, 0, aligned_size);
  wgpu::CommandBuffer cb = encoder.Finish();
  env->queue().Submit(1, &cb);
  std::vector<uint8_t> data(size);
  LRT_TENSOR_RETURN_IF_ERROR(ml_drift::webgpu::ReadDataFromBuffer(
      env->device(), env->queue(), readback, size, data.data()));
  *desc = tensor->GetDescriptor();
  desc->SetData(std::move(data));
  return absl::OkStatus();
}

absl::StatusOr<wgpu::Buffer> GetLitertWebGpuBuffer(Buffer& buffer,
                                                   uint64_t min_size) {
  auto litert_buffer = buffer.As<LitertBuffer>();
  if (!litert_buffer.ok()) {
    return absl::InvalidArgumentError("Not a LiteRT tensor buffer");
  }
  const litert::TensorBuffer& tensor_buffer = litert_buffer->tensor_buffer();
  // `GetWebGpuBuffer()` returns the handle of any custom (e.g. texture or
  // OpenCL) buffer: only cast the handles of WebGPU buffers.
  const auto buffer_type = tensor_buffer.BufferType();
  if (!buffer_type ||
      (*buffer_type != litert::TensorBufferType::kWebGpuBuffer &&
       *buffer_type != litert::TensorBufferType::kWebGpuBufferFp16 &&
       *buffer_type != litert::TensorBufferType::kWebGpuBufferPacked)) {
    return absl::InvalidArgumentError(
        "The LiteRT tensor buffer is not a WebGPU buffer");
  }
  auto hw_handle = tensor_buffer.GetWebGpuBuffer();
  if (!hw_handle || *hw_handle == nullptr) {
    return absl::InvalidArgumentError(
        "LitertBuffer does not contain a WebGPU buffer handle");
  }
  wgpu::Buffer wgpu_buffer(static_cast<WGPUBuffer>(*hw_handle));
  if (wgpu_buffer.GetSize() < min_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The ", wgpu_buffer.GetSize(), "-byte WebGPU buffer is smaller than ",
        min_size, " bytes"));
  }
  return wgpu_buffer;
}

namespace {

// WebGPU buffer copies need 4-byte aligned offsets and sizes.
absl::Status CheckWebGpuCopyAlignment(
    const ml_drift::webgpu::SpatialTensor& tensor) {
  if (tensor.offset() % 4 != 0 || tensor.GetMemorySizeInBytes() % 4 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "WebGPU buffer copies need a 4-byte aligned tensor offset (",
        tensor.offset(), ") and size (", tensor.GetMemorySizeInBytes(), ")"));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status MlDriftWebGpuBackend::CopyBufferToTensor(InferenceContext* ctx,
                                                      Environment* env,
                                                      ml_drift::ValueId id,
                                                      Buffer* generic_buffer) {
  auto* tensor = ctx->GetTensor(id);
  if (!tensor) {
    return absl::InternalError(
        absl::StrCat("Internal tensor not found for id: ", id));
  }
  if (tensor->GetStorageType() != ml_drift::TensorStorageType::kBuffer) {
    return absl::UnimplementedError(
        "WebGPU zero-copy buffer transfer currently requires BUFFER storage "
        "type");
  }
  wgpu::Buffer dst_buffer = tensor->GetBufferHandle();
  if (!dst_buffer) {
    return absl::InternalError("Destination WebGPU tensor buffer is null");
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckWebGpuCopyAlignment(*tensor));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      wgpu::Buffer src_buffer,
      GetLitertWebGpuBuffer(*generic_buffer, tensor->GetMemorySizeInBytes()));
  // Zero-copy path: the internal tensor already aliases the provided buffer.
  if (src_buffer.Get() == dst_buffer.Get() && tensor->offset() == 0) {
    return absl::OkStatus();
  }
  wgpu::CommandEncoder encoder = env->device().CreateCommandEncoder();
  encoder.CopyBufferToBuffer(src_buffer, 0, dst_buffer, tensor->offset(),
                             tensor->GetMemorySizeInBytes());
  wgpu::CommandBuffer cb = encoder.Finish();
  env->queue().Submit(1, &cb);
  return absl::OkStatus();
}

absl::Status MlDriftWebGpuBackend::CopyTensorToBuffer(InferenceContext* ctx,
                                                      Environment* env,
                                                      ml_drift::ValueId id,
                                                      Buffer* generic_buffer) {
  auto* tensor = ctx->GetTensor(id);
  if (!tensor) {
    return absl::InternalError("Internal tensor not found");
  }
  if (tensor->GetStorageType() != ml_drift::TensorStorageType::kBuffer) {
    return absl::UnimplementedError(
        "WebGPU zero-copy buffer transfer currently requires BUFFER storage "
        "type");
  }
  wgpu::Buffer src_buffer = tensor->GetBufferHandle();
  if (!src_buffer) {
    return absl::InternalError("Source WebGPU tensor buffer is null");
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckWebGpuCopyAlignment(*tensor));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      wgpu::Buffer dst_buffer,
      GetLitertWebGpuBuffer(*generic_buffer, tensor->GetMemorySizeInBytes()));
  if (src_buffer.Get() == dst_buffer.Get() && tensor->offset() == 0) {
    return absl::OkStatus();
  }
  wgpu::CommandEncoder encoder = env->device().CreateCommandEncoder();
  encoder.CopyBufferToBuffer(src_buffer, tensor->offset(), dst_buffer, 0,
                             tensor->GetMemorySizeInBytes());
  wgpu::CommandBuffer cb = encoder.Finish();
  env->queue().Submit(1, &cb);
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<Buffer>> MlDriftWebGpuBackend::CreateInputBuffer(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id) {
  return absl::UnimplementedError(
      "MlDriftWebGpuBackend::CreateInputBuffer is not implemented");
}

absl::StatusOr<std::shared_ptr<Buffer>>
MlDriftWebGpuBackend::CreateOutputBuffer(InferenceContext* ctx,
                                         Environment* env,
                                         ml_drift::ValueId id) {
  return absl::UnimplementedError(
      "MlDriftWebGpuBackend::CreateOutputBuffer is not implemented");
}

}  // namespace litert::tensor
