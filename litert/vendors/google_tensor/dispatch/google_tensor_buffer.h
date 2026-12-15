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

// Google Tensor custom tensor buffer handlers and per-buffer coherency state.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_GOOGLE_TENSOR_DISPATCH_GOOGLE_TENSOR_BUFFER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_GOOGLE_TENSOR_DISPATCH_GOOGLE_TENSOR_BUFFER_H_

#include <memory>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"

namespace litert::google_tensor {

class GoogleTensorBufferCoherencyState;

// Extracts the DMA-BUF `fd` from a `LiteRtGoogleTensorBufferHandle*`, or
// returns `-1` if `handle` is null or invalid.
inline int GetGoogleTensorBufferFd(HwMemoryHandle absl_nullable handle) {
  if (handle == nullptr) {
    return -1;
  }
  const int fd = static_cast<const LiteRtGoogleTensorBufferHandle*>(handle)->fd;
  return fd >= 0 ? fd : -1;
}

// Returns true if managed `kLiteRtTensorBufferTypeGoogleTensorBuffer`
// allocation is supported on the current platform (via LiteRT `DmaBufBuffer`).
bool IsGoogleTensorBufferSupported();

// Returns the per-buffer coherency state owned by a live `HwMemoryHandle`
// created or imported by `kGoogleTensorCustomBufferHandlersDef`, or `nullptr`
// if `handle` is null or not a live handle from
// `kGoogleTensorCustomBufferHandlersDef`.
std::shared_ptr<GoogleTensorBufferCoherencyState> LookupGoogleTensorBufferState(
    HwMemoryHandle absl_nullable handle);

// Returns the owned DMA-BUF file descriptor held by `state`, or `-1` if null.
int GetGoogleTensorBufferStateFd(
    const std::shared_ptr<GoogleTensorBufferCoherencyState>& state);

// Returns whether the live `kGoogleTensorBuffer` identified by `handle` is
// currently in coherent mode, or `false` if `handle` is null or unrecognized.
bool IsGoogleTensorBufferCoherent(HwMemoryHandle absl_nullable handle);

// Thread-safe set of owned pollable sync-fence file descriptors (DMA
// sync_file, vendor-preferred IIF, or eventfd) representing completion of an
// asynchronous device invocation.
class GoogleTensorCompletionFence {
 public:
  // Takes ownership of each valid fd (`>= 0`) in `owned_fds`.
  explicit GoogleTensorCompletionFence(std::vector<int> owned_fds);
  ~GoogleTensorCompletionFence();

  GoogleTensorCompletionFence(const GoogleTensorCompletionFence&) = delete;
  GoogleTensorCompletionFence& operator=(const GoogleTensorCompletionFence&) =
      delete;

  // Non-blocking poll of all remaining unsignaled fence fds. Closes each fd
  // once signaled and returns true when all fds have signaled (or none were
  // provided).
  bool IsSignaled();

 private:
  absl::Mutex mu_;
  std::vector<int> fds_ ABSL_GUARDED_BY(mu_);
};

// Move-only RAII guard representing an active invocation on a
// `kLiteRtTensorBufferTypeGoogleTensorBuffer`.
//
// Concurrent executions on the same buffer must agree on coherency; attempting
// to acquire an opposite-coherency guard returns
// `kLiteRtStatusErrorInvalidArgument`. Attempting to acquire while the buffer
// is CPU-locked returns `kLiteRtStatusErrorRuntimeFailure`. Sequential
// transitions flush dirty CPU writes (coherent -> non-coherent) and invalidate
// stale CPU cache lines (non-coherent -> coherent).
class GoogleTensorExecutionGuard {
 public:
  // Transitions `state` to `is_coherent` (performing any required cache flush
  // or invalidation) and returns an active guard. Returns
  // `kLiteRtStatusErrorInvalidArgument` if `state` is null or an
  // opposite-coherency execution is already active, or
  // `kLiteRtStatusErrorRuntimeFailure` if the buffer is currently CPU-locked.
  static Expected<GoogleTensorExecutionGuard> Acquire(
      std::shared_ptr<GoogleTensorBufferCoherencyState> state,
      bool is_coherent);

  GoogleTensorExecutionGuard() = default;
  GoogleTensorExecutionGuard(const GoogleTensorExecutionGuard&) = delete;
  GoogleTensorExecutionGuard& operator=(const GoogleTensorExecutionGuard&) =
      delete;
  GoogleTensorExecutionGuard(GoogleTensorExecutionGuard&& other) noexcept;
  GoogleTensorExecutionGuard& operator=(
      GoogleTensorExecutionGuard&& other) noexcept;
  ~GoogleTensorExecutionGuard();

  void Reset();
  // Transfers release of this guard to `fence`: the execution remains active
  // on the buffer until `fence->IsSignaled()` becomes true (or immediately if
  // `fence` is null or already signaled), and this guard becomes inactive.
  void DeferReleaseUntilSignaled(
      std::shared_ptr<GoogleTensorCompletionFence> fence);
  bool IsActive() const { return state_ != nullptr; }

 private:
  GoogleTensorExecutionGuard(
      std::shared_ptr<GoogleTensorBufferCoherencyState> state,
      bool executed_as_coherent);

  bool executed_as_coherent_ = false;
  std::shared_ptr<GoogleTensorBufferCoherencyState> state_;
};

// Custom tensor buffer handler table published via
// `LiteRtDispatchQueryInterface(kLiteRtInterfaceCustomTensorBufferHandlers,
// ...)`.
extern const LiteRtCustomTensorBufferHandlersDef_V1
    kGoogleTensorCustomBufferHandlersDef;

}  // namespace litert::google_tensor

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_GOOGLE_TENSOR_DISPATCH_GOOGLE_TENSOR_BUFFER_H_
