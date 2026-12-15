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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SHARED_MEMORY_MANAGER_SHARED_MEMORY_MANAGER_WEBGPU_COMMON_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SHARED_MEMORY_MANAGER_SHARED_MEMORY_MANAGER_WEBGPU_COMMON_H_

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <utility>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "ml_drift/common/executor.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"

namespace ml_drift {
namespace webgpu {
class NotifiedTensor : public SpatialTensor {
 public:
#ifndef __EMSCRIPTEN__
  void set_upload_notification(
      std::shared_ptr<absl::Notification> upload_notification) {
    upload_notification_ = std::move(upload_notification);
  }

  std::shared_ptr<absl::Notification> upload_notification() const {
    return upload_notification_;
  }

  void set_upload_status(std::shared_ptr<absl::Status> upload_status) {
    upload_status_ = std::move(upload_status);
  }

  std::shared_ptr<absl::Status> upload_status() const { return upload_status_; }
#endif  // !__EMSCRIPTEN__

 private:
#ifndef __EMSCRIPTEN__
  std::shared_ptr<absl::Notification> upload_notification_;
  std::shared_ptr<absl::Status> upload_status_;
#endif  // !__EMSCRIPTEN__
};
}  // namespace webgpu

namespace webgpu_internal {

#ifndef __EMSCRIPTEN__
// Ref-counted owner for BufferHostMappedPointer backing memory or release
// callbacks. Dawn's Metal backend schedules disposeCallback asynchronously via
// CallbackTaskManager on allocation failure, whereas Vulkan/D3D12/Null do not
// invoke it on CreateBuffer failure. Holding one ref across CreateBuffer() and
// one ref for Dawn's disposeCallback guarantees cleanup runs exactly once.
class HostMappedDisposer {
 public:
  explicit HostMappedDisposer(std::function<void()> cleanup);

  static void OnDawnDispose(void* userdata);

  void OnCreateSucceeded();

  // Runs cleanup once (if Dawn has not already run it) and releases the
  // caller's ref. When `dawn_may_invoke_dispose` is true (e.g., Metal, where
  // another thread's device.Tick() can dequeue the failure CallbackTask before
  // our Tick() and invoke OnDawnDispose after OnCreateFailed() returns), Dawn's
  // ref is retained so a racing OnDawnDispose() cannot use-after-free.
  void OnCreateFailed(bool dawn_may_invoke_dispose);

 private:
  bool RunCleanupOnce();
  void ReleaseRef();

  std::function<void()> cleanup_;
  std::atomic<bool> disposed_{false};
  std::atomic<int> ref_count_{2};
};

// Bounds total in-flight host-mapped staging bytes across concurrent weight
// uploads so staging copies do not double peak RAM / Vulkan GTT memory usage.
// Note: on Dawn Vulkan/D3D12, destroying a staging buffer after
// WaitForQueueWorkDone queues FencedDeleter / dispose tasks at the next
// pending serial (S + 1), so physical GPU/host memory reclamation can trail
// lease release by ~1-2 subsequent submissions. The default 64 MiB budget
// leaves headroom for that lag.
class StagingUploadBudget {
 public:
  static constexpr size_t kDefaultMaxInFlightBytes = 64ULL * 1024 * 1024;

  // Move-only RAII token representing in-flight staging bytes reserved from a
  // StagingUploadBudget. Automatically returns its bytes on Release() or
  // destruction; must not outlive the StagingUploadBudget that created it.
  class Lease {
   public:
    Lease() = default;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;
    ~Lease();

    void Release();

   private:
    friend class StagingUploadBudget;
    Lease(StagingUploadBudget* budget, size_t bytes);

    StagingUploadBudget* budget_ = nullptr;
    size_t bytes_ = 0;
  };

  explicit StagingUploadBudget(size_t max_in_flight_bytes);

  // Blocks until `bytes` fits within the cap or no other staging buffer is in
  // flight (so a single tensor larger than the cap never deadlocks).
  // Callers must not invoke Acquire() on an upload executor thread that is
  // responsible for releasing other in-flight leases (e.g., on a single-thread
  // executor), or it can self-deadlock.
  Lease Acquire(size_t bytes);

  size_t in_flight_bytes() const;
  size_t max_in_flight_bytes() const;

 private:
  void Release(size_t bytes);

  mutable absl::Mutex mutex_;
  const size_t max_in_flight_bytes_;
  size_t in_flight_bytes_ ABSL_GUARDED_BY(mutex_) = 0;
};
#endif  // !__EMSCRIPTEN__

enum class UploadScheduling {
  kAllowInline,
  kRequireExecutor,
};

absl::Status CopyBufferToBuffer(
    const webgpu::ExecutionEnvironment* env, const TensorDescriptor& desc,
    size_t page_adjusted_offset,
    ::litert::ml_drift::ReleaseDataCallback release_data_callback,
    webgpu::SpatialTensor* tensor);

// Creates a WebGPU spatial tensor for shared/weight data.
// When `upload_executor` is non-null, callers must not mix
// `has_prepacked_tflite_tensors = true` and `false` tasks on the same
// `upload_executor` (the former acquires StagingUploadBudget on the executor
// thread while the latter acquires on the caller thread and releases on the
// executor thread).
absl::Status CreateSharedWebGpuTensor(
    const webgpu::ExecutionEnvironment& env, TensorDescriptor& tensor_desc,
    size_t page_adjusted_offset,
    ::litert::ml_drift::ReleaseDataCallback release_data_callback,
    bool has_prepacked_tflite_tensors, Executor* upload_executor,
    UploadScheduling upload_scheduling,
    std::unique_ptr<GpuSpatialTensor>& tensor);

}  // namespace webgpu_internal
}  // namespace ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SHARED_MEMORY_MANAGER_SHARED_MEMORY_MANAGER_WEBGPU_COMMON_H_
