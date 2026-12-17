// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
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

#include "litert/vendors/intel_openvino/dispatch/weight_bank_runtime.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/runtime/remote_context.hpp"
#include "openvino/runtime/file_handle.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/intel_openvino/compiler/global_graph.h"
#include "tflite/converter/allocation.h"

// Temp-file staging is platform-split. POSIX uses mkstemp, which creates the
// file atomically (O_CREAT|O_EXCL, mode 0600); std::filesystem has no
// equivalent, so the portable spelling would be an exists()-then-open probe
// loop that races. Keeping <filesystem> out of the ELF build also keeps
// libstdc++'s vague-linkage std::filesystem::path symbols out of this .so,
// where a differently-built module on the loader path (OpenVINO's libs) could
// interpose them. MSVC / clang-cl emit COFF and have no such interposition, so
// Windows keeps std::filesystem.
#ifdef LITERT_WINDOWS_OS
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <random>
#include <system_error>  // NOLINT
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "openvino/core/version.hpp"  // ProviderSharesModelFileHandle
#else
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>  // mkstemp: POSIX, not declared by <cstdlib>.
#include <unistd.h>
#endif

namespace litert::openvino {
namespace {

// Size of one staging step. Every chunk boundary is then aligned to the page /
// mapping granularity of all targets (4 KiB, 16 KiB ARM64 Android, 64 KiB
// Windows, 2 MiB THP), the per-chunk RSS cost is negligible next to the pool,
// and a multi-GB pool still takes only a few hundred iterations. Also keeps
// each single write far below the 32-bit count limits of the Windows CRT.
constexpr size_t kChunkBytes = size_t{16} << 20;  // 16 MiB

// Bytes of the first mapped chunk compared against the in-memory pool before
// anything is written: a wrong file offset would shift every weight without
// any crash, so this cheap probe is what stands between a bad
// LiteRtMemBuffer::alloc_base_file_offset and silently wrong outputs.
constexpr size_t kProbeBytes = 4096;

// Routes tflite::MMAPAllocation's error reports into the LiteRT log.
class LogErrorReporter : public tflite::ErrorReporter {  // NOLINT
 public:
  int Report(const char* format, va_list args) override {
    char buf[512];
    const int n = std::vsnprintf(buf, sizeof(buf), format, args);
    LITERT_LOG(LITERT_WARNING, "NPU weight sharing: chunk mapping: %s", buf);
    return n;
  }
};

#ifdef LITERT_WINDOWS_OS
// Removes the pages of [data, data + size) from this process's working set.
// Used after a chunk of the pool has been read through the model's file
// mapping and written to the staged bank: the pages are clean views of the
// model file that nothing reads again (NPUW reads the staged bank), so
// dropping them keeps the multi-GB pool from staying resident. For pages that
// are not locked, VirtualUnlock removes them from the working set and reports
// ERROR_NOT_LOCKED, which is the expected result here. The pages move to the
// standby list and are re-read from the file if touched again.
void TrimFromWorkingSet(const uint8_t* data, size_t size) {
  // Only for a view of a file: on private (heap) memory VirtualUnlock would
  // push the pages toward the page file instead.
  MEMORY_BASIC_INFORMATION mbi;
  if (VirtualQuery(data, &mbi, sizeof(mbi)) == sizeof(mbi) &&
      mbi.Type == MEM_MAPPED) {
    VirtualUnlock(const_cast<uint8_t*>(data), size);
  }
}
#endif  // LITERT_WINDOWS_OS

// Copies the pool to the staged file in kChunkBytes steps through
// |write_chunk| (bool(const void*, size_t); false on a destination error).
//
// With a file-backed source each chunk is mapped from the model file on its
// own (tflite::MMAPAllocation handles mmap vs. MapViewOfFile and the offset
// alignment), written, and unmapped again -- the same map/use/unmap pattern
// NPUW's LazyTensor uses to read weights -- so the pool never becomes resident
// through the model's long-lived mapping and RSS grows by at most one chunk.
// If a chunk cannot be mapped the copy continues from the same position out of
// the in-memory pool (logged); bytes already written came from the file at
// consecutive offsets and stay valid. Without an fd the whole copy is from
// memory, and on Windows it always is (see below). Returns false only on a
// destination (write) failure.
template <typename WriteFn>
bool CopyPoolChunked(const PoolSource& src, WriteFn&& write_chunk,
                     const char** strategy) {
  const auto* data = static_cast<const uint8_t*>(src.data);
  const size_t size = src.size;
  size_t done = 0;

  bool from_file = src.fd >= 0;
  // Windows only: whether to drop each chunk from the working set after it is
  // staged (when the pool is a view of the model file).
  bool trim_working_set = false;
#ifdef LITERT_WINDOWS_OS
  // src.fd is never used on Windows: a C runtime file descriptor is only valid
  // in the modules that share the C runtime that issued it, and this dispatch
  // DLL links its own (_dup() on it would fail-fast the process with
  // 0xC0000409). Current runtimes pass -1 and the model file as an OS HANDLE
  // through LiteRtDispatchDeviceContextSetModelFile, which MakeHandleProvider
  // uses; staging only runs when that is not possible. Stage the pool from
  // the in-memory model buffer and, where that is a view of the model file,
  // drop each staged chunk from the working set so the pool does not stay
  // resident.
  LITERT_LOG(LITERT_WARNING,
             "NPU weight sharing: staging %zu-byte pool from the model buffer, "
             "trimming each chunk from the working set",
             size);
  from_file = false;
  trim_working_set = true;
#else
  if (!from_file) {
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: model is not file-backed (fd=%d); staging "
               "%zu-byte pool from memory, which faults it into RSS",
               src.fd, size);
  } else if (!tflite::MMAPAllocation::IsSupported()) {
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: file mapping unsupported on this build; "
               "staging %zu-byte pool from memory, which faults it into RSS",
               size);
    from_file = false;
  }
#endif  // LITERT_WINDOWS_OS

  if (from_file) {
    *strategy = "mmap chunks of model fd";
    LogErrorReporter reporter;
    while (done < size) {
      const size_t n = std::min(kChunkBytes, size - done);
      // MMAPAllocation dup's the fd and rejects a range past EOF, so the
      // model's own descriptor is never touched and a truncated file surfaces
      // as an invalid chunk rather than a fault.
      tflite::MMAPAllocation chunk(src.fd, src.file_offset + done, n,
                                   &reporter);
      if (!chunk.valid()) {
        LITERT_LOG(LITERT_WARNING,
                   "NPU weight sharing: failed to map chunk [%llu, +%zu) of "
                   "model fd %d after %zu/%zu bytes; continuing from memory",
                   static_cast<unsigned long long>(src.file_offset + done), n,
                   src.fd, done, size);
        from_file = false;
        break;
      }
      if (done == 0 &&
          std::memcmp(chunk.base(), data, std::min(kProbeBytes, n)) != 0) {
        LITERT_LOG(LITERT_WARNING,
                   "NPU weight sharing: model fd %d at offset %llu does not "
                   "match the in-memory pool (bad alloc_base_file_offset?); "
                   "staging from memory instead",
                   src.fd, static_cast<unsigned long long>(src.file_offset));
        from_file = false;
        break;
      }
      if (!write_chunk(chunk.base(), n)) return false;
      done += n;
    }  // chunk unmapped here
  }

  if (!from_file) {
    *strategy = done == 0 ? "memory" : "mmap chunks, then memory";
    if (trim_working_set) *strategy = "model mapping, trimming working set";
    while (done < size) {
      const size_t n = std::min(kChunkBytes, size - done);
      if (!write_chunk(data + done, n)) return false;
#ifdef LITERT_WINDOWS_OS
      if (trim_working_set) TrimFromWorkingSet(data + done, n);
#endif  // LITERT_WINDOWS_OS
      done += n;
    }
  }
  return true;
}

#ifdef LITERT_WINDOWS_OS
// Opens a second handle on the file |handle| refers to; null on failure.
//
// The Windows counterpart of OpenIndependently: ReOpenFile creates a new file
// object, hence an independent seek position, whereas DuplicateHandle shares
// the file object -- seeking a duplicate would move |handle|'s position too.
// Read-only, and sharing everything so it never conflicts with how the
// runtime or the application opened the model. Falls back to DuplicateHandle
// (logged once) where the file cannot be reopened, with the same benign
// trade-off as the POSIX dup() fallback: every seek we issue writes the same
// constant offset, and the runtime only maps the file.
HANDLE ReopenIndependently(HANDLE handle) {
  HANDLE reopened =
      ::ReOpenFile(handle, GENERIC_READ,
                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0);
  if (reopened != INVALID_HANDLE_VALUE) return reopened;
  const DWORD reopen_error = ::GetLastError();
  HANDLE duplicate = nullptr;
  if (!::DuplicateHandle(::GetCurrentProcess(), handle, ::GetCurrentProcess(),
                         &duplicate, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
    return nullptr;
  }
  // Once: NPUW calls the provider once per weight.
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: cannot reopen the model file handle "
               "(error %lu); using DuplicateHandle, which shares the seek "
               "position with the original handle",
               reopen_error);
  }
  return duplicate;
}

// Closes the bank's model file handle, if any, and clears it.
void CloseModelHandle(void*& handle) {
  if (handle == nullptr) return;
  ::CloseHandle(static_cast<HANDLE>(handle));
  handle = nullptr;
}

// Whether the |size| bytes of |file| at |offset| equal |expected|; false also
// when the range cannot be mapped (e.g. it lies past the end of the file).
// Mapped rather than read so that no seek position is involved: with the
// DuplicateHandle fallback of ReopenIndependently, |file| shares its position
// with the runtime's handle.
bool FileMatchesAt(HANDLE file, uint64_t offset, const void* expected,
                   size_t size) {
  HANDLE section =
      ::CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (section == nullptr) return false;
  // MapViewOfFile offsets must be multiples of the allocation granularity.
  SYSTEM_INFO info;
  ::GetSystemInfo(&info);
  const uint64_t aligned = offset - offset % info.dwAllocationGranularity;
  const size_t gap = static_cast<size_t>(offset - aligned);
  const void* view = ::MapViewOfFile(section, FILE_MAP_READ,
                                     static_cast<DWORD>(aligned >> 32),
                                     static_cast<DWORD>(aligned & 0xFFFFFFFFu),
                                     gap + size);
  const bool match =
      view != nullptr &&
      std::memcmp(static_cast<const uint8_t*>(view) + gap, expected, size) ==
          0;
  if (view != nullptr) ::UnmapViewOfFile(view);
  ::CloseHandle(section);
  return match;
}
#endif  // LITERT_WINDOWS_OS

#ifdef LITERT_WINDOWS_OS
// Parses "<major>.<minor>" from OpenVINO's build number (e.g.
// "2026.5.0-1-8b6419ae6bd"); false if it doesn't start that way.
bool ParseOpenVinoVersion(const char* build_number, int* major, int* minor) {
  return build_number != nullptr &&
         std::sscanf(build_number, "%d.%d", major, minor) == 2;
}
#endif  // LITERT_WINDOWS_OS

#ifndef LITERT_WINDOWS_OS
// mkstemp needs the directory spelled out in its template, so mirror what
// std::filesystem::temp_directory_path() probes. Android has no /tmp, so
// staging there requires TMPDIR to be set -- unchanged from the previous
// std::filesystem spelling, which failed the same way.
std::string PosixTempDir() {
  for (const char* var : {"TMPDIR", "TMP", "TEMP", "TEMPDIR"}) {
    if (const char* value = std::getenv(var);
        value != nullptr && value[0] != '\0') {
      return value;
    }
  }
  return "/tmp";
}

// A single write(2) is capped at 0x7ffff000 bytes on Linux and can be cut
// short by a signal, so the multi-GB pool needs this loop: a short write is
// not an error. Returns 0 on success, else the failing errno.
int WriteAll(int fd, const void* data, size_t size) {
  const char* p = static_cast<const char*>(data);
  while (size > 0) {
    const ssize_t written = ::write(fd, p, size);
    if (written < 0) {
      if (errno == EINTR) continue;
      return errno;
    }
    p += written;
    size -= static_cast<size_t>(written);
  }
  return 0;
}

// Opens a second descriptor on the file |fd| refers to.
//
// Preferred over dup(): dup() returns a descriptor that SHARES the open file
// description, hence the seek position, with |fd|. Since the fd handed to
// NPUW is seeked to the pool offset, a dup would move the position of the
// model descriptor the LiteRT runtime owns as well. Reopening through
// /proc/self/fd (Linux and Android) yields an independent description with
// its own position, leaving the caller's untouched. Where /proc is not
// mounted we fall back to dup() and accept the shared position -- benign in
// practice, every seek we issue writes the same constant offset -- but log
// it. Returns -1 on failure.
int OpenIndependently(int fd) {
  char link[64];
  std::snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
  const int reopened = ::open(link, O_RDONLY | O_CLOEXEC);
  if (reopened >= 0) return reopened;
  const int reopen_errno = errno;
  const int dup_fd = ::dup(fd);
  if (dup_fd >= 0) {
    // Once: NPUW calls the provider once per weight.
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      LITERT_LOG(LITERT_WARNING,
                 "NPU weight sharing: cannot reopen fd %d via '%s' (%s); using "
                 "dup(), which shares the seek position with the model's own "
                 "descriptor",
                 fd, link, std::strerror(reopen_errno));
    }
  }
  return dup_fd;
}

// Reads |size| bytes at |offset| into |buf| without using or moving the seek
// position of |fd| (pread, not read): the position is what carries the pool
// offset to NPUW and must not be disturbed. Returns false on short read.
bool ReadAtOffset(int fd, uint64_t offset, void* buf, size_t size) {
  auto* p = static_cast<char*>(buf);
  while (size > 0) {
    const ssize_t got = ::pread(fd, p, size, static_cast<off_t>(offset));
    if (got < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (got == 0) return false;  // EOF before the requested range ended
    p += got;
    offset += static_cast<uint64_t>(got);
    size -= static_cast<size_t>(got);
  }
  return true;
}
#endif  // !LITERT_WINDOWS_OS

}  // namespace

litert::Expected<std::vector<BoundWeight>> GpuSharedBank::Bind(
    ov::Core& core, const OpenVinoGlobalGraph& global_graph,
    const ov::CompiledModel& compiled_model,
    const std::map<std::string, uint32_t>& const_map) {
  ov::RemoteContext ctx = core.get_default_context("GPU");

  // Hold the lock across the whole body: the first partition allocates+fills
  // the pool, later partitions read base_/offset_. Serializes concurrent
  // partitions driving the same model (this bank is owned per device context /
  // per model).
  absl::MutexLock lock(gpu_bank_mutex_);
  if (!bank_ready_) {
    size_t total = 0;
    for (const auto& entry : global_graph.buffers) total += entry.bytes.size();
    // Allocate the pool as one usm-host buffer of bytes; per-weight views
    // reinterpret slices as the weight's element type below.
    gpu_usm_ =
        ctx.create_tensor(ov::element::u8, ov::Shape{total},
                          {{ov::intel_gpu::shared_mem_type.name(),
                            ov::intel_gpu::SharedMemType::USM_HOST_BUFFER}});
    base_ =
        gpu_usm_.get_params().at(ov::intel_gpu::mem_handle.name()).as<void*>();
    auto* base = static_cast<uint8_t*>(base_);
    size_t off = 0;
    // TODO(PR #8745 #7): recheck USM view alignment.
    for (const auto& entry : global_graph.buffers) {  // ascending buffer_id
      std::memcpy(base + off, entry.bytes.data(), entry.bytes.size());
      weight_offset_[entry.id] = off;
      off += entry.bytes.size();
    }
    bank_ready_ = true;
    LITERT_LOG(LITERT_INFO,
               "GlobalGraph: allocated shared usm-host bank (%zu bytes)",
               total);
  }

  auto* base = static_cast<uint8_t*>(base_);
  std::vector<BoundWeight> bound;
  const auto& inputs = compiled_model.inputs();
  for (size_t p = 0; p < inputs.size(); ++p) {
    // Match by the input's friendly_name (set at compile when the weight was
    // promoted to a Parameter), not by port index -- import_model may reorder
    // inputs, so positional keying is unsafe.
    const auto it = const_map.find(inputs[p].get_node()->get_friendly_name());
    if (it == const_map.end()) {
      continue;  // real activation input, not a shared weight
    }
    const auto off_it = weight_offset_.find(it->second);
    if (off_it == weight_offset_.end()) {
      return litert::Error(kLiteRtStatusErrorRuntimeFailure,
                           "GlobalGraph: const_map buffer_id not in pool");
    }
    // Wrap the slice of the shared usm-host buffer as a remote tensor view of
    // the weight's own element type (zero-copy: same USM pointer, no reorder).
    ov::RemoteTensor view =
        ctx.create_tensor(inputs[p].get_element_type(), inputs[p].get_shape(),
                          {{ov::intel_gpu::shared_mem_type.name(),
                            ov::intel_gpu::SharedMemType::USM_USER_BUFFER},
                           {ov::intel_gpu::mem_handle.name(),
                            static_cast<ov::intel_gpu::gpu_handle_param>(
                                base + off_it->second)}});
    bound.push_back(BoundWeight{p, std::move(view)});
  }
  return bound;
}

NpuSharedBank::~NpuSharedBank() {
  // The device context outlives every compiled model imported from this bank,
  // so NPUW's mmap of the file is already gone by the time this runs.
  std::string path;
  {
    absl::MutexLock lock(npu_bank_mutex_);
#ifndef LITERT_WINDOWS_OS
    // Closing the bank's descriptor does not invalidate NPUW's mappings:
    // mmap keeps its own reference to the file.
    if (model_fd_ >= 0) {
      ::close(model_fd_);
      model_fd_ = -1;
    }
#else
    // Likewise for the handle: NPUW's file mappings hold their own references.
    if (model_handle_ != nullptr) {
      ::CloseHandle(static_cast<HANDLE>(model_handle_));
      model_handle_ = nullptr;
    }
    if (const uint64_t provided = provided_handles_->load(); provided > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NPU weight sharing: handed %llu new model file handles to "
                 "NPUW",
                 static_cast<unsigned long long>(provided));
    }
#endif
    if (!owns_bank_file_) return;
    path = bank_path_;
  }
  if (path.empty()) return;
#ifdef LITERT_WINDOWS_OS
  std::error_code ec;
  std::filesystem::remove(std::filesystem::path(path), ec);
#else
  ::unlink(path.c_str());
#endif
}

bool ProviderSharesModelFileHandle() {
#ifdef LITERT_WINDOWS_OS
  // Up to 2026.5, OpenVINO's Windows ov::load_mmap_object(FileHandle) maps a
  // DuplicateHandle copy of the handle it is given and never closes the
  // original, unlike the POSIX version, which takes ownership as the
  // FileHandleProvider contract says. NPUW calls the provider once per weight,
  // so a fresh handle per call would be left open for every weight (hundreds
  // per model); the provider therefore shares the bank's handle.
  // https://github.com/openvinotoolkit/openvino/pull/40599 makes the Windows
  // version take ownership and close the handle too, included in 2027.0 or
  // newer: newer or unknown versions get a fresh handle per call.
  static const bool share = [] {
    int major = 0;
    int minor = 0;
    if (!ParseOpenVinoVersion(ov::get_openvino_version().buildNumber, &major,
                              &minor)) {
      return false;
    }
    return major < 2026 || (major == 2026 && minor <= 5);
  }();
  return share;
#else
  return false;
#endif  // LITERT_WINDOWS_OS
}

void NpuSharedBank::SetModelFile(void* handle, uint64_t file_offset) {
#ifdef LITERT_WINDOWS_OS
  if (handle == nullptr || handle == INVALID_HANDLE_VALUE) return;
  // |handle| is the runtime's and only borrowed for this call: keep our own.
  HANDLE own = ReopenIndependently(static_cast<HANDLE>(handle));
  if (own == nullptr) {
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: cannot reopen the model file handle "
               "(error %lu); the pool will be staged on disk",
               ::GetLastError());
    return;
  }
  absl::MutexLock lock(npu_bank_mutex_);
  if (handle_resolved_) {
    // The runtime sets the model file before any import; once the bank has
    // decided how to serve the pool (and probed the file), a late call must
    // not swap in an unprobed file.
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: model file set after the weights pool was "
               "resolved; ignored");
    ::CloseHandle(own);
    return;
  }
  if (model_handle_ != nullptr) {
    ::CloseHandle(static_cast<HANDLE>(model_handle_));
  }
  model_handle_ = own;
  model_file_offset_ = file_offset;
#else
  // The model file descriptor comes with the bytecode buffer (LiteRtMemBuffer).
  (void)handle;
  (void)file_offset;
#endif  // LITERT_WINDOWS_OS
}

ov::FileHandleProvider NpuSharedBank::MakeHandleProvider(const PoolSource& src) {
#ifdef LITERT_WINDOWS_OS
  // Mirrors the POSIX branch below with the model file HANDLE from
  // SetModelFile: the model's C runtime descriptor (src.fd) belongs to
  // another module's C runtime and is never used here.
  absl::MutexLock lock(npu_bank_mutex_);
  if (handle_resolved_) {
    // model_handle_ is only kept once the probe below has passed.
    return model_handle_ != nullptr ? MakeProviderLocked() : nullptr;
  }
  handle_resolved_ = true;

  // Every fallback below closes model_handle_, so that later calls (e.g. the
  // model's other partitions) don't get a provider over an unprobed file.
  // A deployment that pins a pre-staged bank wants that file, not the model.
  if (const char* override_path = std::getenv("LITERT_OV_WEIGHTS_PATH");
      override_path != nullptr && override_path[0] != '\0') {
    CloseModelHandle(model_handle_);
    return nullptr;
  }
  if (model_handle_ == nullptr || src.data == nullptr || src.size == 0) {
    LITERT_LOG(LITERT_INFO,
               "NPU weight sharing: no model file handle from the LiteRT "
               "runtime; falling back to staging the pool on disk");
    CloseModelHandle(model_handle_);
    return nullptr;
  }

  // A wrong file offset would shift every weight without any crash, so
  // compare the first bytes at the pool's file offset against the pool we
  // already have mapped in memory.
  const uint64_t pool_file_offset = model_file_offset_ + src.offset_in_model;
  if (!FileMatchesAt(static_cast<HANDLE>(model_handle_), pool_file_offset,
                     src.data, std::min(kProbeBytes, src.size))) {
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: model file at offset %llu does not match "
               "the in-memory pool (bad model file offset?); falling back to "
               "staging the pool on disk",
               static_cast<unsigned long long>(pool_file_offset));
    CloseModelHandle(model_handle_);
    return nullptr;
  }

  pool_file_offset_ = pool_file_offset;
  LITERT_LOG(LITERT_INFO,
             "NPU weight sharing: serving the %zu-byte weights pool straight "
             "from the model file (pool at offset %llu, %s handle); no staging",
             src.size, static_cast<unsigned long long>(pool_file_offset_),
             ProviderSharesModelFileHandle() ? "shared" : "per-weight");
  return MakeProviderLocked();
#else
  absl::MutexLock lock(npu_bank_mutex_);
  if (handle_resolved_) {
    if (model_fd_ < 0) return nullptr;
    return MakeProviderLocked();
  }
  handle_resolved_ = true;

  // A deployment that pins a pre-staged bank wants that file, not the model.
  if (const char* override_path = std::getenv("LITERT_OV_WEIGHTS_PATH");
      override_path != nullptr && override_path[0] != '\0') {
    return nullptr;
  }
  if (src.fd < 0 || src.data == nullptr || src.size == 0) {
    LITERT_LOG(LITERT_INFO,
               "NPU weight sharing: model is not file-backed (fd=%d); falling "
               "back to staging the pool on disk",
               src.fd);
    return nullptr;
  }

  const int fd = OpenIndependently(src.fd);
  if (fd < 0) {
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: cannot reopen model fd %d (%s); falling "
               "back to staging the pool on disk",
               src.fd, std::strerror(errno));
    return nullptr;
  }

  // Same cheap guard as staging: a wrong alloc_base_file_offset would shift
  // every weight without any crash, so compare the first bytes at the claimed
  // file offset against the pool we already have mapped in memory.
  char probe[kProbeBytes];
  const size_t probe_bytes = std::min(kProbeBytes, src.size);
  if (!ReadAtOffset(fd, src.file_offset, probe, probe_bytes) ||
      std::memcmp(probe, src.data, probe_bytes) != 0) {
    LITERT_LOG(LITERT_WARNING,
               "NPU weight sharing: model fd %d at offset %llu does not match "
               "the in-memory pool (bad alloc_base_file_offset?); falling back "
               "to staging the pool on disk",
               src.fd, static_cast<unsigned long long>(src.file_offset));
    ::close(fd);
    return nullptr;
  }

  model_fd_ = fd;
  pool_file_offset_ = src.file_offset;
  LITERT_LOG(LITERT_INFO,
             "NPU weight sharing: serving the %zu-byte weights pool straight "
             "from the model file (fd %d, pool at offset %llu); no staging",
             src.size, model_fd_,
             static_cast<unsigned long long>(pool_file_offset_));
  return MakeProviderLocked();
#endif  // LITERT_WINDOWS_OS
}

ov::FileHandleProvider NpuSharedBank::MakeProviderLocked() {
#ifdef LITERT_WINDOWS_OS
  // See ProviderSharesModelFileHandle: with the OpenVINO versions that never
  // close what the provider returns, hand out model_handle_ itself (OpenVINO
  // only maps a duplicate of it), so no handle is left open per weight.
  // Otherwise follow the provider contract -- the caller owns the result --
  // and hand out a fresh handle every time.
  const bool share = ProviderSharesModelFileHandle();
  // Captured by value for the same reasons as model_fd_ below.
  return [handle = static_cast<HANDLE>(model_handle_),
          offset = pool_file_offset_, provided = provided_handles_,
          share]() -> ov::FileHandle {
    HANDLE out = share ? handle : ReopenIndependently(handle);
    if (out == nullptr) return INVALID_HANDLE_VALUE;
    // The seek position IS the message, as on POSIX: NPUW reads it back and
    // maps [pool, EOF). With the shared handle every call writes the same
    // position, so concurrent calls can't disturb each other.
    LARGE_INTEGER position;
    position.QuadPart = static_cast<LONGLONG>(offset);
    if (!::SetFilePointerEx(out, position, nullptr, FILE_BEGIN)) {
      if (!share) ::CloseHandle(out);
      return INVALID_HANDLE_VALUE;
    }
    if (!share) provided->fetch_add(1, std::memory_order_relaxed);
    return out;
  };
#else
  // Captured by value: the bank owns model_fd_ and outlives every model
  // imported from this device context, and a plain int keeps the lambda free
  // of any lock of ours -- NPUW calls it lazily, once per weight, from its own
  // threads.
  return [fd = model_fd_, offset = pool_file_offset_]() -> ov::FileHandle {
    // NPUW takes ownership of what we return (ov::MappedMemory closes it), so
    // hand out a fresh descriptor every time and never model_fd_ itself.
    const int handle = OpenIndependently(fd);
    if (handle < 0) return -1;
    // The seek position IS the message: NPUW maps from here to EOF, making
    // the pool start the mapping base so the blob's pool-relative weight
    // offsets resolve unchanged.
    if (::lseek(handle, static_cast<off_t>(offset), SEEK_SET) < 0) {
      ::close(handle);
      return -1;
    }
    return handle;
  };
#endif  // LITERT_WINDOWS_OS
}

std::string NpuSharedBank::Path() const {
  absl::MutexLock lock(npu_bank_mutex_);
  return bank_path_;
}

std::string NpuSharedBank::EnsureOnDisk(const PoolSource& src) {
  absl::MutexLock lock(npu_bank_mutex_);
  if (!bank_path_.empty()) return bank_path_;  // write once, reuse

  const void* data = src.data;
  const size_t size = src.size;

  // Guard against a null/empty pool: writing 0 bytes yields an empty file that
  // NPUW would mmap to a zero-length region, so data()+bin_offset is undefined.
  if (data == nullptr || size == 0) {
    LITERT_LOG(LITERT_ERROR,
               "EnsureOnDisk: refusing to stage null/empty pool "
               "(data=%p size=%zu)",
               data, size);
    return {};
  }

  // Deployment override: point at a pre-staged bank and skip the write.
  if (const char* override_path = std::getenv("LITERT_OV_WEIGHTS_PATH");
      override_path != nullptr && override_path[0] != '\0') {
    bank_path_ = override_path;
    LITERT_LOG(LITERT_INFO,
               "NPU weight sharing: using LITERT_OV_WEIGHTS_PATH override '%s'",
               bank_path_.c_str());
    return bank_path_;
  }

  const char* strategy = "memory";

#ifdef LITERT_WINDOWS_OS
  std::error_code ec;
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path(ec);
  if (ec) {
    LITERT_LOG(LITERT_ERROR,
               "NPU weight sharing: no temp directory available: %s",
               ec.message().c_str());
    return {};
  }

  // No mkstemp on Windows; probe random names in the system temp dir.
  std::random_device rd;  // NOLINT
  std::filesystem::path file_path;
  bool found = false;
  for (int attempt = 0; attempt < 64; ++attempt) {
    const uint64_t r =
        (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    char name[40];
    std::snprintf(name, sizeof(name), "litert_ov_bank_%016llx.bin",
                  static_cast<unsigned long long>(r));
    file_path = tmp_dir / name;
    if (!std::filesystem::exists(file_path, ec)) {
      found = true;
      break;
    }
  }
  if (!found) {
    LITERT_LOG(LITERT_ERROR,
               "NPU weight sharing: could not find a free temp file name");
    return {};
  }

  std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    LITERT_LOG(LITERT_ERROR,
               "NPU weight sharing: failed to open temp file '%s'",
               file_path.string().c_str());
    return {};
  }
  const bool copied = CopyPoolChunked(
      src,
      [&out](const void* p, size_t n) {
        out.write(static_cast<const char*>(p),
                  static_cast<std::streamsize>(n));
        return static_cast<bool>(out);
      },
      &strategy);
  out.close();
  if (!copied || !out) {
    LITERT_LOG(LITERT_ERROR,
               "NPU weight sharing: failed to write temp file '%s' (via %s)",
               file_path.string().c_str(), strategy);
    std::filesystem::remove(file_path, ec);
    return {};
  }

  bank_path_ = file_path.string();
#else
  std::string name_template = PosixTempDir();
  if (name_template.empty() || name_template.back() != '/') {
    name_template.push_back('/');
  }
  name_template += "litert_ov_bank_XXXXXX";
  // mkstemp rewrites the XXXXXX in place and creates the file atomically, so
  // two processes can never end up staging into the same bank, and mode 0600
  // keeps the pool unreadable by other users of a shared temp dir.
  std::vector<char> path_buf(name_template.begin(), name_template.end());
  path_buf.push_back('\0');
  const int fd = ::mkstemp(path_buf.data());
  if (fd < 0) {
    LITERT_LOG(LITERT_ERROR, "NPU weight sharing: mkstemp('%s') failed: %s",
               name_template.c_str(), std::strerror(errno));
    return {};
  }
  const std::string file_path(path_buf.data());

  int write_err = 0;
  const bool copied = CopyPoolChunked(
      src,
      [fd, &write_err](const void* p, size_t n) {
        write_err = WriteAll(fd, p, n);
        return write_err == 0;
      },
      &strategy);
  // Close even when the write failed, and treat a close error as a write
  // error: ENOSPC / EIO can surface only here.
  const int close_err = (::close(fd) == 0) ? 0 : errno;
  if (!copied || close_err != 0) {
    LITERT_LOG(LITERT_ERROR,
               "NPU weight sharing: failed to write temp file '%s' (via %s): "
               "%s",
               file_path.c_str(), strategy,
               std::strerror(write_err != 0 ? write_err : close_err));
    ::unlink(file_path.c_str());
    return {};
  }

  bank_path_ = file_path;
#endif  // LITERT_WINDOWS_OS
  owns_bank_file_ = true;
  LITERT_LOG(LITERT_INFO,
             "NPU weight sharing: staged %zu-byte weights bank to '%s' via %s",
             size, bank_path_.c_str(), strategy);
  return bank_path_;
}

}  // namespace litert::openvino
