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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_ML_DRIFT_METAL_MODEL_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_ML_DRIFT_METAL_MODEL_RUNNER_H_

// ML Drift Metal (Apple GPU) backend for `CompiledMlDriftModelRunner`.
//
// This header uses Metal types, so it must only be included from
// Objective-C++ translation units compiled with ARC (`objc_library`). Plain
// C++ code can use `CompiledMlDriftMetalModelRunner`
// (compiled_ml_drift_metal_model_runner.h) instead.
//
// Execution model: `MlDriftMetalEnvironment` owns a single in-order
// `MTLCommandQueue`. GPU work (inference, blit copies, uploads) is encoded
// into an open `MTLCommandBuffer` that is committed by `Flush()`; command
// buffers execute in commit order and Metal's automatic hazard tracking
// orders accesses to the same buffers. Helpers that commit their own command
// buffers to the queue (ML Drift's `MetalSpatialTensor::WriteData`, and
// chunked inference with `flush_period() > 0`) run through
// `CommitDirectlyToQueue()`. `WaitForCompletion()` commits pending
// work and blocks until the GPU is idle, after which the CPU may read the
// (unified-memory, `MTLResourceStorageModeShared`) tensor buffers.

#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/metal/environment.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "tensor/buffer.h"

namespace litert::tensor {

// Metal device, GPU info and one in-order command queue shared by every
// inference context compiled against it.
class MlDriftMetalEnvironment {
 public:
  MlDriftMetalEnvironment();
  ~MlDriftMetalEnvironment();

  MlDriftMetalEnvironment(const MlDriftMetalEnvironment&) = delete;
  MlDriftMetalEnvironment& operator=(const MlDriftMetalEnvironment&) = delete;

  // Creates the system default Metal device and the command queue. Fails with
  // kFailedPrecondition when the machine has no Metal device. Idempotent.
  absl::Status Init();
  bool initialized() const { return metal_env_ != nullptr; }

  // All accessors below require `initialized()`.
  id<MTLDevice> device() const;
  id<MTLCommandQueue> queue() const { return queue_; }
  const ml_drift::GpuInfo& GetInfo() const;
  ml_drift::metal::Environment* metal_env() const { return metal_env_.get(); }

  // `CompiledMlDriftModelRunner::Profile()` passes `profiling_queue()` to
  // `InferenceContext::Profile()`; Metal profiles against the device (it
  // creates its own command queue).
  id<MTLDevice> profiling_queue() const { return device(); }

  // Returns the open command buffer, creating it if needed. Work encoded
  // into it runs after everything committed before.
  id<MTLCommandBuffer> command_buffer();

  // Commits the open command buffer, if any, without waiting.
  void Flush();

  // Runs `commit_fn(queue)`, which commits its own command buffers directly
  // to `queue` (e.g. ML Drift's `MetalSpatialTensor::WriteData` with
  // `wait_for_completion=false`), after the work encoded so far, and makes
  // `has_in_flight_work()` and `WaitForCompletion()` account for them: `queue`
  // forwards to `queue()` and retains every command buffer created through it,
  // so their status is checked like that of the environment's own.
  // `commit_fn` must not keep `queue` beyond the call: it reports to this
  // environment. Returns the status of `commit_fn`.
  template <typename CommitFn>
  absl::Status CommitDirectlyToQueue(CommitFn&& commit_fn) {
    Flush();
    const size_t first_tracked = tracked_command_buffers_.size();
    absl::Status status = std::forward<CommitFn>(commit_fn)(tracking_queue_);
    NoteDirectCommits(first_tracked);
    return status;
  }

  // True if GPU work was encoded or committed and not yet waited on via
  // `WaitForCompletion()`: the open command buffer may hold encoded commands
  // (e.g. the model dispatches of `MlDriftMetalBackend::AddToQueue`), or a
  // committed command buffer may still be executing. When false, the CPU may
  // write directly into unified-memory (`MTLResourceStorageModeShared`) input
  // buffers before encoding commands.
  bool has_in_flight_work() const {
    return open_command_buffer_ != nil || last_committed_command_buffer_ != nil;
  }

  // Commits the open command buffer and blocks until all committed work has
  // completed. Returns an error if any committed command buffer failed since
  // the last call.
  absl::Status WaitForCompletion();

  // Returns (and clears) the first failure among the command buffers that have
  // completed so far, without waiting for the others (e.g. after waiting for
  // one deferred step's command buffer).
  absl::Status ConsumeCommandBufferErrors();

  // Number of ML Drift tasks encoded per `MTLComputeCommandEncoder` by
  // `MlDriftMetalBackend::AddToQueue` (env `LRT_METAL_TASKS_PER_ENCODER`).
  int tasks_per_encoder() const { return tasks_per_encoder_; }

  // When positive (default 64; env `LRT_METAL_FLUSH_PERIOD`),
  // `MlDriftMetalBackend::AddToQueue` commits a command buffer (with a single
  // encoder, so `tasks_per_encoder()` is unused) every `flush_period()` tasks
  // so the GPU starts executing while the rest of the model is encoded. 0
  // encodes the whole model into the open command buffer.
  int flush_period() const { return flush_period_; }

  // Optional decode-only overrides (env `LRT_METAL_DECODE_FLUSH_PERIOD` and
  // `LRT_METAL_DECODE_TASKS_PER_ENCODER`, default -1 = inherit global values)
  // so pipelined decode steps (whose CPU encoding already overlaps with the
  // prior GPU step) can run in a single command buffer without affecting
  // prefill chunk flushing.
  int decode_flush_period() const {
    return decode_flush_period_ >= 0 ? decode_flush_period_ : flush_period_;
  }
  int decode_tasks_per_encoder() const {
    return decode_tasks_per_encoder_ > 0 ? decode_tasks_per_encoder_
                                         : tasks_per_encoder_;
  }
  int active_flush_period() const {
    return override_flush_period_ >= 0 ? override_flush_period_ : flush_period_;
  }
  int active_tasks_per_encoder() const {
    return override_tasks_per_encoder_ > 0 ? override_tasks_per_encoder_
                                           : tasks_per_encoder_;
  }
  bool unretained_cb() const { return unretained_cb_; }
  bool use_residency_set() const { return use_residency_set_; }
  bool spin_wait() const { return spin_wait_; }
  bool direct_token_write() const { return direct_token_write_; }

  // RAII guard that temporarily overrides `active_flush_period()` and
  // `active_tasks_per_encoder()` on `env` (e.g., to use decode-tuned command
  // buffer batching during single-token decode) and restores the previous
  // values on destruction.
  class ScopedEncodeOverrides {
   public:
    ScopedEncodeOverrides(MlDriftMetalEnvironment* env, int flush_period,
                          int tasks_per_encoder)
        : env_(env),
          prev_flush_(env->override_flush_period_),
          prev_tasks_(env->override_tasks_per_encoder_) {
      env_->override_flush_period_ = flush_period;
      env_->override_tasks_per_encoder_ = tasks_per_encoder;
    }
    ~ScopedEncodeOverrides() {
      env_->override_flush_period_ = prev_flush_;
      env_->override_tasks_per_encoder_ = prev_tasks_;
    }

    ScopedEncodeOverrides(const ScopedEncodeOverrides&) = delete;
    ScopedEncodeOverrides& operator=(const ScopedEncodeOverrides&) = delete;
    ScopedEncodeOverrides(ScopedEncodeOverrides&&) = delete;
    ScopedEncodeOverrides& operator=(ScopedEncodeOverrides&&) = delete;

   private:
    MlDriftMetalEnvironment* env_;
    int prev_flush_;
    int prev_tasks_;
  };

  // RAII handle for a pass-scoped `MTLResidencySet` (macOS 15+ / iOS 18+)
  // attached to `env->queue()`. Destroying or calling `Reset()` on the handle
  // detaches the residency set from the queue and releases its strong
  // references so pass-owned constants, intermediates, and scratch buffers are
  // freed as soon as the pass is destroyed, while allocations shared with other
  // live passes remain resident via their own residency sets. Callers must wait
  // for in-flight GPU work to complete before destroying or resetting the
  // handle, and must ensure `env` outlives the handle.
  class ScopedResidencySet {
   public:
    ScopedResidencySet() = default;
    explicit ScopedResidencySet(MlDriftMetalEnvironment* env);
    ~ScopedResidencySet();

    ScopedResidencySet(const ScopedResidencySet&) = delete;
    ScopedResidencySet& operator=(const ScopedResidencySet&) = delete;
    ScopedResidencySet(ScopedResidencySet&& other) noexcept;
    ScopedResidencySet& operator=(ScopedResidencySet&& other) noexcept;

    void AddInferenceContextResources(
        const ml_drift::metal::InferenceContext& ctx);
    void AddBuffer(id<MTLBuffer> buffer);
    void Commit();
    void Reset();

   private:
    MlDriftMetalEnvironment* env_ = nullptr;
    id residency_set_ = nil;
    bool attached_ = false;
  };

  // Registers or unregisters an environment-lifetime `MTLBuffer` in the
  // environment's `MTLResidencySet` (macOS 15+ / iOS 18+) when
  // `use_residency_set()` is enabled. Call `CommitResidencySet()` after
  // updates to apply them to subsequent command buffers on `queue()`.
  void RegisterMetalBuffer(id<MTLBuffer> buffer);
  void UnregisterMetalBuffer(id<MTLBuffer> buffer);
  void CommitResidencySet();

  // Optional capture hook: while non-null, every `MTLCommandBuffer` created via
  // `command_buffer()` or `CommitDirectlyToQueue()` is appended to `out` in
  // chronological order for zero-overhead GPU timestamp inspection.
  class ScopedStepCapture {
   public:
    ScopedStepCapture(MlDriftMetalEnvironment* env,
                      std::vector<id<MTLCommandBuffer>>* out)
        : env_(env), prev_(env->active_step_cbs_) {
      env_->active_step_cbs_ = out;
    }
    ~ScopedStepCapture() { env_->active_step_cbs_ = prev_; }

    ScopedStepCapture(const ScopedStepCapture&) = delete;
    ScopedStepCapture& operator=(const ScopedStepCapture&) = delete;
    ScopedStepCapture(ScopedStepCapture&&) = delete;
    ScopedStepCapture& operator=(ScopedStepCapture&&) = delete;

   private:
    MlDriftMetalEnvironment* env_;
    std::vector<id<MTLCommandBuffer>>* prev_;
  };

 private:
  // Sets `last_committed_command_buffer_` to the last committed one of the
  // command buffers tracked from `first_tracked` on.
  void NoteDirectCommits(size_t first_tracked);
  // Drops completed command buffers from `tracked_command_buffers_`, recording
  // the first failure in `first_error_`.
  void CollectCompletedCommandBuffers();

  std::unique_ptr<ml_drift::metal::Environment> metal_env_;
  ml_drift::GpuInfo gpu_info_;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLCommandBuffer> open_command_buffer_ = nil;
  id<MTLCommandBuffer> last_committed_command_buffer_ = nil;
  // Committed (or created through `tracking_queue_`) command buffers whose
  // status has not been checked yet.
  std::vector<id<MTLCommandBuffer>> tracked_command_buffers_;
  // Forwards to `queue_` and appends to `tracked_command_buffers_` (so it is
  // declared, and destroyed, after it); see `CommitDirectlyToQueue()`.
  id<MTLCommandQueue> tracking_queue_ = nil;
  // Optional `id<MTLResidencySet>` (macOS 15+ / iOS 18+) attached to `queue_`.
  // Guarded because parallel Metal pass compilation registers and commits
  // resources concurrently from worker threads.
  absl::Mutex residency_set_mutex_;
  id residency_set_ ABSL_GUARDED_BY(residency_set_mutex_) = nil;
  bool residency_set_attached_ ABSL_GUARDED_BY(residency_set_mutex_) = false;
  std::vector<id<MTLCommandBuffer>>* active_step_cbs_ = nullptr;
  std::string first_error_;
  int tasks_per_encoder_ = 32;
  int flush_period_ = 64;
  int decode_flush_period_ = -1;
  int decode_tasks_per_encoder_ = -1;
  int override_flush_period_ = -1;
  int override_tasks_per_encoder_ = -1;
  bool unretained_cb_ = false;
  bool use_residency_set_ = true;
  bool spin_wait_ = false;
  bool direct_token_write_ = true;
};

// `ml_drift::metal::InferenceContext` with a status-returning `Profile()` so
// that the API-agnostic `CompiledMlDriftModelRunner::Profile()` compiles for
// Metal.
class MlDriftMetalInferenceContext : public ml_drift::metal::InferenceContext {
 public:
  using ml_drift::metal::InferenceContext::InferenceContext;

  absl::Status Profile(id<MTLDevice> device, ml_drift::ProfilingInfo* result);
};

// Returns the byte offset of `tensor`'s data inside `GetBufferHandle()`.
// Buffer-backed tensors allocated by the ML Drift Metal memory manager are
// sub-allocations of a shared `MTLBuffer`.
size_t MetalTensorBufferOffset(const ml_drift::metal::MetalSpatialTensor& tensor);

// True if the tensor data lives in a (CPU-visible, shared storage) MTLBuffer
// in ML Drift's linear BUFFER layout.
bool IsMetalLinearBufferTensor(const ml_drift::metal::MetalSpatialTensor& tensor);

struct MlDriftMetalBackend {
  using Environment = MlDriftMetalEnvironment;
  using InferenceContext = MlDriftMetalInferenceContext;
  using Tensor = ml_drift::metal::MetalSpatialTensor;

  static absl::Status InitEnvironment(Environment* env) { return env->Init(); }

  static ml_drift::GpuInfo GetGpuInfoForBuilder(const Environment& env,
                                                bool env_initialized) {
    if (env_initialized && env.initialized()) {
      return env.GetInfo();
    }
    return ml_drift::GpuInfo();
  }

  static ml_drift::TensorStorageType GetStorageTypeForBuilder(
      const Environment& env, bool env_initialized);

  static absl::Status InitInferenceContext(
      InferenceContext* ctx, const ml_drift::CreateGpuModelInfo& create_info,
      ml_drift::GpuModel* model, Environment* env,
      const ml_drift::ExternalTensorsInfo& external_tensors = {});

  static absl::Status SetInputTensorFloat(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
      const ml_drift::TensorFloat32& tensor);

  static absl::Status SetInputTensorInt32(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
      const ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32>&
          tensor);

  static absl::Status GetOutputTensorFloat(InferenceContext* ctx,
                                           Environment* env,
                                           ml_drift::ValueId id,
                                           ml_drift::TensorFloat32* tensor);

  static absl::Status GetOutputTensorInt32(InferenceContext* ctx,
                                           Environment* env,
                                           ml_drift::ValueId id,
                                           ml_drift::TensorInt32* tensor);

  static Tensor* GetTensor(InferenceContext* ctx, ml_drift::ValueId id) {
    return ctx->GetTensor(id);
  }

  static absl::Status CreateConstTensor(Environment* env,
                                        const ml_drift::TensorDescriptor& desc,
                                        Tensor* tensor);

  // Creates a constant tensor with the layout of `desc` (without data) holding
  // the packed bytes `data`. With `zero_copy`, first tries to create the
  // buffer tensor over `data` itself (`newBufferWithBytesNoCopy`) when `data`
  // satisfies Metal's 256-byte offset alignment and either spans exact VM
  // pages or `owns_enclosing_pages` guarantees the caller owns the enclosing
  // VM pages (e.g. a file `mmap`), returning the buffer owner in `*keep_alive`;
  // then `data` must outlive `tensor` and `*keep_alive`. Otherwise (texture
  // storage, misaligned address, or memory Metal can't wrap) copies `data`
  // into a new tensor and leaves `*keep_alive` empty.
  static absl::Status CreateConstTensorFromHostData(
      Environment* env, const ml_drift::TensorDescriptor& desc,
      absl::Span<const uint8_t> data, bool zero_copy, Tensor* tensor,
      std::shared_ptr<const void>* keep_alive,
      bool owns_enclosing_pages = false,
      std::shared_ptr<const void> host_owner = nullptr);

  static absl::Status UploadTensorDescriptorData(
      Tensor* tensor, Environment* env, const ml_drift::TensorDescriptor& desc);

  static absl::Status TensorToDescriptor(Tensor* tensor, Environment* env,
                                         ml_drift::TensorDescriptor* desc);

  // Encodes the whole model. With `flush_period() == 0` it goes into the
  // environment's open command buffer without committing it (`Flush()` or
  // `WaitForCompletion()` commits it); otherwise it is committed to the queue
  // in command buffers of `flush_period()` tasks (see `CommitDirectlyToQueue`).
  // Either way `WaitForCompletion()` reports GPU failures.
  static absl::Status AddToQueue(InferenceContext* ctx, Environment* env);

  static absl::Status WaitForCompletion(Environment* env) {
    return env->WaitForCompletion();
  }

  // Zero-copy interop with LiteRT / MlDriftBuffer buffers is OpenCL-only for
  // now. `CompiledMlDriftModelRunner::SetInput` falls back to a host upload
  // when `CopyBufferToTensor` fails.
  static absl::Status CopyBufferToTensor(InferenceContext* ctx,
                                         Environment* env, ml_drift::ValueId id,
                                         Buffer* generic_buffer);
  static absl::StatusOr<std::unique_ptr<Buffer>> CreateInputBuffer(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id);
  static absl::Status CopyTensorToBuffer(InferenceContext* ctx,
                                         Environment* env, ml_drift::ValueId id,
                                         Buffer* generic_buffer);
  static absl::StatusOr<std::shared_ptr<Buffer>> CreateOutputBuffer(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id);
};

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_ML_DRIFT_METAL_MODEL_RUNNER_H_
