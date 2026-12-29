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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_UPLOAD_BUFFER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_UPLOAD_BUFFER_H_

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>

// The host buffers that data passes through on its way to the device: the
// chunks of the weight store's uploads, the staging and working buffers of
// the expert loader. And the small host buffers of the dispatch library that
// a stream copy fills or reads: a sampler's result, a selector's candidates,
// the bounds of a mask. They are page-locked, so that the device copies out
// of one while the host fills the next, but none of them has to be: a copy to
// or from pageable memory is slower, not wrong. So a driver that gives out no
// page-locked memory leaves a buffer in pageable memory instead of failing
// the load. That happens: a WDDM driver page-locks a part of the physical
// memory only, less when the host is short of it, and one that refused a
// page-locked allocation refused the ones after it.
//
// No CUDA types and no CUDA calls: the caller passes the calls that
// page-lock and release, so the policy has a test that needs no device.

namespace litert::nvidia {

// "0" makes every upload buffer pageable from the start, without asking the
// driver for page-locked memory; unset, empty or anything else leaves them
// page-locked.
inline constexpr char kPinnedUploadBuffersEnv[] =
    "LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS";

// Whether a value of LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS (null: unset) leaves
// the upload buffers page-locked.
inline bool ParsePinnedUploadBuffersEnv(const char* value) {
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// Reads the environment at each call: a caller reads it once for the buffers
// of one upload or one batch of arenas.
inline bool PinnedUploadBuffersEnabled() {
  return ParsePinnedUploadBuffersEnv(std::getenv(kPinnedUploadBuffersEnv));
}

// Set once the driver refused to page-lock an upload buffer: the buffers
// allocated after it are pageable, and the driver is not asked again. One per
// library that includes this header.
inline std::atomic<bool>& PinnedUploadBuffersRefused() {
  static std::atomic<bool> refused{false};
  return refused;
}

// Host memory for one upload buffer, and how it has to be freed.
struct UploadBuffer {
  void* data = nullptr;      // null: no buffer
  bool page_locked = false;  // obtained from `lock` rather than `pageable`
};

// Pageable host memory for an upload buffer, and its release. malloc and
// free rather than an aligned allocation, which not every C library has: the
// copies need no alignment.
inline void* AllocatePageableUploadMemory(size_t bytes) {
  return std::malloc(bytes == 0 ? 1 : bytes);
}
inline void FreePageableUploadMemory(void* data) { std::free(data); }

// Mirrors CUDA's cudaError_t values that indicate a page-lock refusal so the
// policy stays pure-host and builds without CUDA headers:
//   2   = cudaErrorMemoryAllocation (documented allocation failure of
//         cudaMallocHost and cudaHostAlloc)
//   208 = cudaErrorAlreadyMapped (returned by the WDDM driver on Windows for
//         cudaMallocHost after an earlier failed page-locked allocation leaves
//         a mapped range behind)
inline constexpr int kCudaErrorMemoryAllocation = 2;
inline constexpr int kCudaErrorAlreadyMapped = 208;

// Whether a cudaMallocHost status represents a page-lock refusal that may fall
// back to pageable host memory. Other statuses (such as cudaErrorInvalidValue
// or an earlier asynchronous device fault) must be propagated to the caller
// without falling back or setting PinnedUploadBuffersRefused().
inline bool IsCudaPageLockRefusal(int cuda_error) {
  return cuda_error == kCudaErrorMemoryAllocation ||
         cuda_error == kCudaErrorAlreadyMapped;
}

// Outcome of asking the driver for page-locked memory.
enum class PageLockOutcome {
  kLocked,   // page-locked memory was returned
  kRefused,  // the driver refused page-locked memory: fall back and remember
  kFailed,   // another error: propagate without falling back or remembering
};

struct PageLockAttempt {
  PageLockOutcome outcome = PageLockOutcome::kFailed;
  void* data = nullptr;
};

// cudaSuccess, mirrored like the two statuses above.
inline constexpr int kCudaSuccess = 0;

// What a status of cudaMallocHost makes of an attempt to page-lock, for every
// caller alike: the memory in `data` when the call succeeded; a refusal for 2
// and 208, once `clear_last_error()` has taken the error out of the way of
// the CUDA calls after it, a refusal not being an error of the upload; a
// failure for any other status, whose error stays for the caller to report.
template <typename ClearLastError>
PageLockAttempt ClassifyCudaPageLockResult(int cuda_error, void* data,
                                           ClearLastError&& clear_last_error) {
  if (cuda_error == kCudaSuccess) return {PageLockOutcome::kLocked, data};
  if (IsCudaPageLockRefusal(cuda_error)) {
    clear_last_error();
    return {PageLockOutcome::kRefused, nullptr};
  }
  return {PageLockOutcome::kFailed, nullptr};
}

// The call that asks the driver for page-locked memory, as the callers make
// it: the status of cudaMallocHost as an int, and the memory in `*data`.
using CudaPageLockCall = int (*)(void** data, size_t bytes);

// For tests: the call that is made in the driver's place, so that a test
// decides what the driver answers; null, the default, leaves the driver's.
// One per library that includes this header, like the refusal above.
inline std::atomic<CudaPageLockCall>& CudaPageLockCallForTest() {
  static std::atomic<CudaPageLockCall> call{nullptr};
  return call;
}

// Asks for `bytes` of page-locked memory with `page_lock(&data, bytes)`, the
// caller's cudaMallocHost, or with the call a test put in its place; leaves
// the status in `*cuda_error` and returns what ClassifyCudaPageLockResult
// makes of it. The `lock` of AllocateUploadBuffer for the buffers that CUDA
// page-locks.
template <typename PageLock, typename ClearLastError>
PageLockAttempt CudaPageLock(size_t bytes, PageLock&& page_lock,
                             ClearLastError&& clear_last_error,
                             int* cuda_error) {
  void* data = nullptr;
  const CudaPageLockCall for_test =
      CudaPageLockCallForTest().load(std::memory_order_relaxed);
  *cuda_error =
      for_test != nullptr ? for_test(&data, bytes) : page_lock(&data, bytes);
  return ClassifyCudaPageLockResult(*cuda_error, data, clear_last_error);
}

// Allocates `bytes` for an upload buffer. `lock(bytes)` returns a
// PageLockAttempt; it is called unless `use_locked` is false or `*lock_failed`
// is set. On `kLocked` (with non-null `data`), the page-locked buffer is
// returned. On `kRefused`, `*lock_failed` is set and `pageable(bytes)` is
// called. On `kFailed` (such as an invalid argument or an earlier asynchronous
// CUDA error), `*lock_failed` is left untouched, `pageable` is not called, and
// an empty buffer is returned so the caller propagates the error.
template <typename Lock, typename Pageable>
UploadBuffer AllocateUploadBuffer(size_t bytes, bool use_locked,
                                  std::atomic<bool>* lock_failed, Lock&& lock,
                                  Pageable&& pageable) {
  UploadBuffer buffer;
  if (use_locked && !lock_failed->load(std::memory_order_relaxed)) {
    const PageLockAttempt attempt = lock(bytes);
    if (attempt.outcome == PageLockOutcome::kLocked &&
        attempt.data != nullptr) {
      buffer.data = attempt.data;
      buffer.page_locked = true;
      return buffer;
    }
    if (attempt.outcome != PageLockOutcome::kRefused) {
      return buffer;
    }
    lock_failed->store(true, std::memory_order_relaxed);
  }
  buffer.data = pageable(bytes);
  return buffer;
}

// Frees `buffer` with the call that matches how it was obtained,
// `unlock(data)` for page-locked memory and `release(data)` for pageable
// memory, and leaves it empty. Nothing is called for an empty buffer.
template <typename Unlock, typename Release>
void FreeUploadBuffer(UploadBuffer* buffer, Unlock&& unlock,
                      Release&& release) {
  if (buffer->data == nullptr) return;
  if (buffer->page_locked) {
    static_cast<void>(unlock(buffer->data));
  } else {
    static_cast<void>(release(buffer->data));
  }
  *buffer = UploadBuffer{};
}

// What failed when allocating one or more host copy buffers (page-locked or
// pageable fallback).
enum class UploadBufferErrorKind {
  kNone,
  // Pageable host memory allocation (malloc) failed, either directly when
  // page-locking was skipped or after the driver refused page-locked memory.
  kPageableAllocation,
  // Asking the driver to page-lock failed with a non-refusal CUDA error.
  kCudaLock,
  // Releasing a previously page-locked buffer during uniform-group conversion
  // failed.
  kCudaFree,
};

struct UploadBufferError {
  UploadBufferErrorKind kind = UploadBufferErrorKind::kNone;
  size_t bytes = 0;    // size of the buffer whose allocation failed
  int cuda_error = 0;  // non-zero CUDA status if a CUDA call failed

  bool ok() const { return kind == UploadBufferErrorKind::kNone; }
};

// Classifies an empty buffer returned by AllocateUploadBuffer. `cuda_error` is
// the non-zero status returned by `lock` when the driver was asked and failed,
// or 0 when the driver was not asked.
inline UploadBufferError ClassifyUploadBufferFailure(size_t bytes,
                                                     int cuda_error) {
  if (cuda_error != 0 && !IsCudaPageLockRefusal(cuda_error)) {
    return {UploadBufferErrorKind::kCudaLock, bytes, cuda_error};
  }
  return {UploadBufferErrorKind::kPageableAllocation, bytes, cuda_error};
}

// Formats an UploadBufferError into a diagnostic naming `what` and, for
// pageable allocation failures, the byte count. `cuda_error_string` converts a
// non-zero `cuda_error` into text (e.g. cudaGetErrorString). A CUDA error is
// included for a pageable allocation failure only when the driver was asked and
// returned a refusal (`cuda_error` != 0). Unrelated CUDA lock/free failures
// stay distinct from pageable allocation failures.
template <typename CudaErrorString>
std::string FormatUploadBufferError(const UploadBufferError& error,
                                    const char* what,
                                    CudaErrorString&& cuda_error_string) {
  const char* label = what != nullptr ? what : "upload buffer";
  auto describe_cuda = [&](int code) -> const char* {
    const char* text = cuda_error_string(code);
    return text != nullptr ? text : "unknown CUDA error";
  };
  switch (error.kind) {
    case UploadBufferErrorKind::kNone:
      return {};
    case UploadBufferErrorKind::kPageableAllocation: {
      std::string message = "failed to allocate " +
                            std::to_string(error.bytes) +
                            " bytes of pageable host memory for " + label;
      if (error.cuda_error != 0) {
        message += std::string(" (after cudaMallocHost failed: ") +
                   describe_cuda(error.cuda_error) + ")";
      }
      return message;
    }
    case UploadBufferErrorKind::kCudaLock:
      return std::string("cudaMallocHost ") + label + ": " +
             describe_cuda(error.cuda_error);
    case UploadBufferErrorKind::kCudaFree:
      return std::string("cudaFreeHost ") + label + ": " +
             describe_cuda(error.cuda_error);
  }
  return std::string("host buffer allocation failed for ") + label;
}

// Allocates `count` host buffers of sizes `bytes[0..count-1]` of one kind:
// either all page-locked or all pageable. Calls `allocate(bytes[i], &out[i])`
// for each entry, which returns an UploadBufferError (`ok()` on success). When
// an earlier entry is page-locked and a later entry falls back to pageable
// memory, each earlier page-locked entry is released with `unlock(data)`
// (returning 0 on success or a non-zero CUDA error code on failure) and
// replaced with `pageable(bytes[i])` (failing with kPageableAllocation when
// null). On any error, every still-held entry is freed without retrying a
// failed `unlock`, `out[0..count-1]` are left empty, and the first error is
// returned.
template <typename Allocate, typename Pageable, typename Unlock,
          typename Release>
UploadBufferError AllocateUniformUploadBuffers(
    const size_t* bytes, size_t count, Allocate&& allocate, Pageable&& pageable,
    Unlock&& unlock, Release&& release, UploadBuffer* out,
    bool* all_page_locked) {
  for (size_t i = 0; i < count; ++i) {
    out[i] = UploadBuffer{};
  }
  UploadBufferError failure;
  bool uniform_page_locked = true;
  for (size_t i = 0; i < count && failure.ok(); ++i) {
    failure = allocate(bytes[i], &out[i]);
    if (failure.ok() && out[i].data == nullptr) {
      failure = {UploadBufferErrorKind::kPageableAllocation, bytes[i], 0};
    }
    uniform_page_locked = uniform_page_locked && out[i].page_locked;
  }
  for (size_t i = 0; i < count && failure.ok() && !uniform_page_locked; ++i) {
    if (!out[i].page_locked) continue;
    void* const locked = out[i].data;
    out[i] = UploadBuffer{};
    const int free_error = static_cast<int>(unlock(locked));
    if (free_error != 0) {
      failure = {UploadBufferErrorKind::kCudaFree, bytes[i], free_error};
      break;
    }
    void* const replacement = pageable(bytes[i]);
    if (replacement == nullptr) {
      failure = {UploadBufferErrorKind::kPageableAllocation, bytes[i], 0};
      break;
    }
    out[i] = UploadBuffer{replacement, /*page_locked=*/false};
  }
  if (!failure.ok()) {
    for (size_t i = 0; i < count; ++i) {
      FreeUploadBuffer(&out[i], unlock, release);
    }
    *all_page_locked = false;
    return failure;
  }
  *all_page_locked = uniform_page_locked;
  return failure;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_UPLOAD_BUFFER_H_
