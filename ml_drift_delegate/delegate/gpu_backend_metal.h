// Copyright 2025 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_GPU_BACKEND_METAL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_GPU_BACKEND_METAL_H_

#import <Metal/Metal.h>

#ifdef __cplusplus

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/metal/buffer.h"  // from @ml_drift
#include "ml_drift/metal/converter.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift/metal/memory_manager.h"  // from @ml_drift
#include "ml_drift/metal/metal_device.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"
#include "tflite/c/common.h"

// The command buffers of a graph that is encoded in advance.
@class LiteRtPreparedCommandBuffers;

namespace litert::ml_drift {

class GpuInferenceContextMetal;

// GpuBackend for Metal.
class GpuBackendMetal : public GpuBackend {
 public:
  explicit GpuBackendMetal(GpuDelegateWaitType wait_type);
  GpuBackendMetal(::ml_drift::metal::MetalDevice* device,
                  GpuDelegateWaitType wait_type);
  GpuBackendMetal(::ml_drift::metal::MetalDevice* device,
                  GpuDelegateWaitType wait_type,
                  id<MTLCommandQueue> command_queue,
                  bool enable_residency_set = false);
  ~GpuBackendMetal() override;

  // Returns a new command queue that has more places than Metal's default, for
  // the command buffers that are prepared in advance. They are prepared only on
  // queues that this function returns, because they hold their places while
  // they wait to be committed, and commandBuffer blocks when no place is free.
  // Metal doesn't tell how many places another queue has.
  static id<MTLCommandQueue> CreateCommandQueue(id<MTLDevice> device);

  // Implementation of GpuBackend.
  absl::string_view GetBackendName() override;
  absl::string_view GetSerializedDataPrefix() override;
  absl::StatusOr<::ml_drift::GpuInfo> GetInfo() override;
  absl::StatusOr<::ml_drift::TensorStorageType> GetFastestStorageType()
      override;
  absl::StatusOr<GpuMemoryHandle> GetGpuMemoryAllocated(
      const GpuTensorBufferPtr& tensor_buffer) override;
  absl::StatusOr<GpuEventHandle> GetGpuEventAssociated(
      const GpuTensorBufferPtr& tensor_buffer) override;
  absl::Status AssociateGpuEvent(GpuEventHandle event, LiteRtEnvironment env,
                                 GpuTensorBufferPtr& tensor_buffer) override;
  absl::Status WaitForCompletion() override;
  absl::StatusOr<GpuBufferRequirements> GetGpuBufferRequirements(
      ::ml_drift::TensorStorageType used_storage_type,
      ::ml_drift::DataType data_type) override;
  absl::StatusOr<GpuBufferRequirements>
  GetGpuBufferRequirementsForNonExternalTensors() override;
  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> CreateInferenceContext(
      const ::ml_drift::CreateGpuModelInfo& create_info,
      ::ml_drift::GpuModel& gpu_model, std::vector<uint8_t>* serialized_model,
      bool may_share_memory_manager) override;
  absl::StatusOr<std::unique_ptr<GpuInferenceContext>> RestoreInferenceContext(
      const ::ml_drift::CreateGpuModelInfo& create_info,
      absl::Span<const uint8_t> serialized_model) override;
  absl::StatusOr<std::unique_ptr<::ml_drift::SharedMemoryManager>>
  CreateSharedMemoryManager(
      const ::ml_drift::CreateGpuModelInfo& create_info,
      std::unique_ptr<::ml_drift::GraphAdapter> graph_adapter,
      TfLiteContext* context, MlDriftDelegateData& delegate_data,
      ::ml_drift::SerializationWeightCache* serialization_cache) override;
  absl::StatusOr<std::shared_ptr<::ml_drift::WeightsManager>>
  CreateWeightsManager() override;
  absl::StatusOr<std::vector<
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>>>
  GetBatchesForWeightsPreparation(::ml_drift::WeightsManager* weights_manager,
                                  size_t total_shared_tensor_size) override;
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatch(
      ::ml_drift::WeightsManager* weights_manager,
      std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>&
          op_infos) override;
  absl::StatusOr<absl::flat_hash_map<
      ::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
  PrepareWeightsInBatches(::ml_drift::WeightsManager* weights_manager,
                          size_t total_shared_tensor_size) override;
  absl::StatusOr<std::unique_ptr<GpuTensorWrapper>> CreateTensorWrapper(
      const ::ml_drift::TensorDescriptor& desc,
      GpuMemoryHandle gpu_memory) override;
  absl::Status ReadSpatialTensorToDescriptor(
      ::ml_drift::GpuSpatialTensor& tensor,
      ::ml_drift::TensorDescriptor& desc) override;
  absl::StatusOr<absl::Span<const uint8_t>> GetSpatialTensorHostSpan(
      ::ml_drift::GpuSpatialTensor& tensor) override;
  absl::Status ReadSpatialTensorData(::ml_drift::GpuSpatialTensor& tensor,
                                     absl::Span<uint8_t> dst) override;
  absl::Status UpdateSpatialTensor(
      ::ml_drift::GpuSpatialTensor* tensor,
      const ::ml_drift::TensorDescriptor& desc, size_t page_adjusted_offset,
      ReleaseDataCallback release_data_callback) override;
  absl::Status ReleaseSpatialTensorMemory(
      ::ml_drift::GpuSpatialTensor* tensor) override;
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBuffer(
      GpuMemoryHandle gpu_memory) override;
  absl::StatusOr<std::unique_ptr<GpuIOBuffer>> CreateIOBufferWithSize(
      ::ml_drift::DataType data_type, size_t size, bool input) override;
  absl::StatusOr<std::unique_ptr<Tensor2BufferConverter>>
  CreateTensor2BufferConverter(
      const ::ml_drift::TensorDescriptor& src_desc,
      const ::ml_drift::BufferDescriptor& dst_desc) override;
  absl::StatusOr<std::unique_ptr<Buffer2TensorConverter>>
  CreateBuffer2TensorConverter(
      const ::ml_drift::BufferDescriptor& src_desc,
      const ::ml_drift::TensorDescriptor& dst_desc) override;
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForIntermediateTensors()
      const override;
  absl::StatusOr<uint64_t> GetSizeOfMemoryAllocatedForConstantTensors()
      const override;

  // Enables or disables persistent Metal residency pinning (`requestResidency`
  // + periodic heartbeat). Ignored if the working-set budget has already been
  // exceeded. On macOS, disabling ends persistent residency while keeping a
  // within-budget set attached to the command queue (matching the default
  // `enable_residency_set=false` state); on other Apple platforms, disabling
  // also detaches the set from the command queue.
  void SetResidencyRuntimeEnabled(bool enabled);

  // Synchronously updates residency set membership when a bound tensor changes
  // from `(old_buffer, old_texture)` to `(new_buffer, new_texture)`, committing
  // and enforcing the working-set budget before pinning newly added resources.
  void UpdateResidencyForBinding(id<MTLBuffer> old_buffer,
                                 id<MTLBuffer> new_buffer,
                                 id<MTLTexture> old_texture,
                                 id<MTLTexture> new_texture);

  // Metal Delegate wait type options.
  GpuDelegateWaitType wait_type() const { return wait_type_; }

  // Underlying Metal device.
  ::ml_drift::metal::MetalDevice* metal_device() const { return device_; }
  ::ml_drift::metal::MemoryManager& memory_manager() { return memory_manager_; }
  // Underlying Metal command queue.
  id<MTLCommandQueue> command_queue() const { return command_queue_; }
  id<MTLResidencySet> residency_set() const { return residency_set_; }
  // Set up a new command queue to the underying Metal command queue.
  void set_command_queue(id<MTLCommandQueue> command_queue) {
    command_queue_ = command_queue;
    // A prepared command buffer can only run on the queue that created it.
    next_command_buffers_.assign(next_command_buffers_.size(), {});
  }

  // Sets the number of steps to prepare command buffers in advance, at most 4.
  // Must be called before the inference contexts are created, and not if they
  // use Metal argument buffers. Only used on macOS and with the active wait
  // type: with other wait types, the graph is encoded into command_buffer(),
  // together with the conversions. Command buffers are prepared only on a
  // command queue from CreateCommandQueue().
  void set_num_steps_of_command_buffer_preparations(int num_steps);

  // Underlying Metal command buffer.
  id<MTLCommandBuffer> command_buffer() const { return command_buffer_; }
  void set_command_buffer(id<MTLCommandBuffer> command_buffer) {
    command_buffer_ = command_buffer;
  }

  // Underlying Metal compute command encoder.
  id<MTLComputeCommandEncoder> compute_command_encoder() const {
    return compute_command_encoder_;
  }
  void set_compute_command_encoder(id<MTLComputeCommandEncoder> encoder) {
    compute_command_encoder_ = encoder;
  }

 protected:
  void PopulateResidencySet(const ::ml_drift::CreateGpuModelInfo& create_info,
                            ::ml_drift::metal::InferenceContext& metal_ctx);

 private:
  friend class GpuBackendMetalResidencyTestPeer;
  friend class GpuBackendMetalTestPeer;
  friend class GpuInferenceContextMetal;

  // What the nodes get from an external tensor that is bound to an inference
  // context: its shape (BHWDC), and a buffer from an offset on, a texture, or a
  // buffer and a texture view of it. A texture view has a fixed offset and row
  // pitch, so its handle covers both. The references are strong, so that no new
  // resource can have the address of one in here.
  struct Binding {
    std::array<int, 5> shape = {};
    id<MTLBuffer> buffer = nil;
    uint64_t buffer_offset = 0;
    id<MTLTexture> texture = nil;

    bool operator==(const Binding& other) const {
      return shape == other.shape && buffer == other.buffer &&
             buffer_offset == other.buffer_offset && texture == other.texture;
    }
  };
  using Bindings = absl::flat_hash_map<::ml_drift::ValueId, Binding>;

  // The graph of `context`, encoded in advance for a later Dispatch() with the
  // same `bindings`.
  struct NextCommandBuffer {
    const GpuInferenceContextMetal* context = nullptr;
    Bindings bindings;
    LiteRtPreparedCommandBuffers* command_buffers = nil;
  };

  // Lets backends prepare command buffers on `command_queue`, which must have as
  // many places as a queue from CreateCommandQueue().
  static void AllowPreparation(id<MTLCommandQueue> command_queue);

  absl::Mutex residency_mutex_;

  void InitResidencySet();
  void StartHeartbeat();
  // Stops the heartbeat thread. Unless `force` is true, keeps it running if
  // residency is still enabled and active when `residency_mutex_` is acquired.
  void StopHeartbeat(bool force);
  void ReleaseResidencyLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(residency_mutex_);
  API_AVAILABLE(macos(15.0), ios(18.0))
  void DisableResidencyForBudgetLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(residency_mutex_);
  API_AVAILABLE(macos(15.0), ios(18.0))
  void ActivateResidencyLocked(bool* start_heartbeat)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(residency_mutex_);
  API_AVAILABLE(macos(15.0), ios(18.0))
  bool UpdateResidencyAllocationLocked(id<MTLAllocation> old_alloc,
                                       id<MTLAllocation> new_alloc,
                                       uint64_t* added_bytes = nullptr,
                                       uint64_t* removed_bytes = nullptr)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(residency_mutex_);
  uint64_t GetRecommendedMaxWorkingSetSizeLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(residency_mutex_);
  uint64_t GetCurrentAllocatedSizeLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(residency_mutex_);
  // Checks `candidate_set_bytes` against the share of
  // `recommendedMaxWorkingSetSize` that a residency set may take and total
  // device `currentAllocatedSize` against `recommendedMaxWorkingSetSize`. If
  // exceeded, logs what was exceeded and what can bring residency back, calls
  // `DisableResidencyForBudgetLocked()` and returns false (caller must call
  // `StopHeartbeat()` after releasing `residency_mutex_`).
  API_AVAILABLE(macos(15.0), ios(18.0))
  bool CheckResidencyBudgetLocked(uint64_t candidate_set_bytes,
                                  bool log_when_within_budget)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(residency_mutex_);

  std::unique_ptr<::ml_drift::metal::MetalDevice> device_owned_;
  ::ml_drift::metal::MetalDevice* const device_;
  const GpuDelegateWaitType wait_type_;
  id<MTLCommandQueue> command_queue_;
  // Note that command buffer is created on demand whenever it's needed.
  // It's committed and reset only by WaitForCompletion() in this class.
  // Subclass may commit and reset it in different ways, e.g. on asynchronous
  // execution mode.
  id<MTLCommandBuffer> command_buffer_ = nullptr;
  id<MTLComputeCommandEncoder> compute_command_encoder_ = nullptr;
  // Ring of prepared graphs, one for each step to prepare in advance. The
  // inference contexts, like those of the signatures of a model, share it.
  std::vector<NextCommandBuffer> next_command_buffers_;
  // Index of the graph that was prepared last. Every dispatch prepares the next
  // one, so that unused command buffers, with the buffers that they retain, are
  // dropped after as many dispatches as the ring has entries.
  int next_command_buffers_index_ = 0;
  ::ml_drift::metal::MemoryManager memory_manager_;
  id<MTLResidencySet> residency_set_ = nil;
  absl::flat_hash_map<const void*, int> residency_allocation_ref_counts_
      ABSL_GUARDED_BY(residency_mutex_);
  std::thread heartbeat_thread_ ABSL_GUARDED_BY(residency_mutex_);
  std::unique_ptr<absl::Notification> stop_heartbeat_
      ABSL_GUARDED_BY(residency_mutex_);

  bool residency_active_ ABSL_GUARDED_BY(residency_mutex_) = false;
  bool residency_queue_attached_ ABSL_GUARDED_BY(residency_mutex_) = false;
  bool residency_runtime_enabled_ ABSL_GUARDED_BY(residency_mutex_) = false;
  bool residency_budget_exceeded_ ABSL_GUARDED_BY(residency_mutex_) = false;
  std::optional<uint64_t> residency_recommended_max_override_for_test_
      ABSL_GUARDED_BY(residency_mutex_);
  std::optional<uint64_t> residency_current_allocated_override_for_test_
      ABSL_GUARDED_BY(residency_mutex_);
};

class GpuInferenceContextMetal : public GpuInferenceContext {
 public:
  explicit GpuInferenceContextMetal(
      GpuBackendMetal* backend,
      ::ml_drift::metal::MemoryManager* memory_manager = nullptr);
  ~GpuInferenceContextMetal() override;

  // Implementation of GpuInferenceContext.
  absl::StatusOr<::ml_drift::GpuSpatialTensor*> GetSpatialTensor(
      ::ml_drift::ValueId id) override;
  absl::Status BindSpatialTensor(::ml_drift::ValueId id,
                                 ::ml_drift::GpuSpatialTensor* tensor) override;
  absl::Status UploadWeightsOnWeb(
      weight_loader::WeightLoader* weight_loader,
      const ::ml_drift::GpuModel& gpu_model,
      const absl::flat_hash_map<::ml_drift::ValueId, ::ml_drift::ValueId>&
          io_mapping,
      const absl::flat_hash_map<::ml_drift::ValueId, uint32_t>&
          weight_id_to_external_buffer_id,
      std::vector<::ml_drift::WeightsManager::UploadWeightsInfo>& upload_infos)
      override {
    return absl::UnimplementedError("Not implemented for this backend.");
  }
  absl::Status WriteDataToWeightTensor(::ml_drift::ValueId id,
                                       absl::Span<const uint8_t> data) override;
  absl::Status ReadWeightTensorToDescriptor(
      ::ml_drift::ValueId id, ::ml_drift::TensorDescriptor& desc) override;
  absl::Status Dispatch() override;
  absl::StatusOr<GpuEventHandle> GetPreDispatchEvent() override;
  absl::StatusOr<GpuEventHandle> GetPostDispatchEvent(
      bool is_async_execution_mode) override;
  absl::Status WaitForEventsCompleted(absl::Span<GpuEventHandle> events,
                                      bool force_sync) override;
  absl::Status PreConvert(bool input) override;
  absl::Status PostConvert(bool input) override;
  absl::Status Profile(::ml_drift::ProfilingInfo& profiling_info) override;
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForIntermediateTensors()
      const override;
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForConstantTensors()
      const override;
  absl::StatusOr<size_t> GetSizeOfMemoryAllocatedForExternalTensors()
      const override;
  absl::Status ReportMemoryBenchmarkIfEnabled(
      const ::ml_drift::CreateGpuModelInfo& create_info) override;
  absl::Status SetCommandBufferHint(int num_nodes_per_command_encoder) override;

  // Underlying Metal inference context. If command buffers are prepared, its
  // tensor bindings and optional nodes must not be changed directly between
  // dispatches: a prepared command buffer would run without the change.
  ::ml_drift::metal::InferenceContext& metal_ctx() { return *ctx_; }
  const ::ml_drift::metal::InferenceContext& metal_ctx() const { return *ctx_; }

  GpuBackendMetal* metal_backend() const { return backend_; }

 private:
  friend class GpuBackendMetalTestPeer;

  // Commits a command buffer that was prepared with the current bindings.
  // Returns false if there is none.
  bool CommitNextCommandBuffer();
  // Encodes the graph with the current bindings for a later Dispatch(), if the
  // command queue is from CreateCommandQueue() and has room.
  void PrepareNextCommandBuffer();
  // Drops the command buffers that were prepared for this context.
  void DropNextCommandBuffers();

  GpuBackendMetal* const backend_;
  std::unique_ptr<::ml_drift::metal::InferenceContext> ctx_;

  // The current bindings, as far as BindSpatialTensor() succeeded. Empty if the
  // number of steps to prepare is 0.
  GpuBackendMetal::Bindings bindings_;
  // Number of dispatches that committed a prepared command buffer.
  int64_t num_prepared_dispatches_for_test_ = 0;
};

class GpuTensorWrapperMetal : public GpuTensorWrapper {
 public:
  GpuTensorWrapperMetal() = default;
  ~GpuTensorWrapperMetal() override = default;

  // Implementation of GpuTensorWrapper.
  ::ml_drift::GpuSpatialTensor& Get() override { return tensor_; }

  // Underlying Metal spatial tensor.
  ::ml_drift::metal::MetalSpatialTensor& metal_tensor() { return tensor_; }
  const ::ml_drift::metal::MetalSpatialTensor& metal_tensor() const {
    return tensor_;
  }

 private:
  ::ml_drift::metal::MetalSpatialTensor tensor_;
};

class GpuIOBufferMetal : public GpuIOBuffer {
 public:
  explicit GpuIOBufferMetal(GpuBackendMetal* backend_,
                            ::ml_drift::metal::Buffer buffer);
  ~GpuIOBufferMetal() override = default;

  // Implementation of GpuIOBuffer.
  absl::Status Read(absl::Span<uint8_t> data) override;
  absl::Status Write(absl::Span<const uint8_t> data) override;
  size_t GetSize() const override { return buffer_.GetMemorySizeInBytes(); }

  // Underlying immutable Metal buffer.
  const ::ml_drift::metal::Buffer& metal_buffer() const { return buffer_; }
  // Underlying mutable Metal buffer.
  ::ml_drift::metal::Buffer& metal_buffer() { return buffer_; }

 private:
  GpuBackendMetal* const backend_;
  ::ml_drift::metal::Buffer buffer_;
};

class Tensor2BufferConverterMetal : public Tensor2BufferConverter {
 public:
  explicit Tensor2BufferConverterMetal(
      GpuBackendMetal* backend,
      std::unique_ptr<::ml_drift::metal::TensorToBHWCBufferConverter>
          converter);
  ~Tensor2BufferConverterMetal() override = default;

  // Implementation of Tensor2BufferConverter.
  absl::Status Convert(::ml_drift::GpuSpatialTensor& src_tensor,
                       GpuIOBuffer& dst_buffer) override;

 private:
  GpuBackendMetal* const backend_;
  const std::unique_ptr<::ml_drift::metal::TensorToBHWCBufferConverter>
      converter_;
};

class Buffer2TensorConverterMetal : public Buffer2TensorConverter {
 public:
  explicit Buffer2TensorConverterMetal(
      GpuBackendMetal* backend,
      std::unique_ptr<::ml_drift::metal::BHWCBufferToTensorConverter>
          converter);
  ~Buffer2TensorConverterMetal() override = default;

  // Implementation of Buffer2TensorConverter.
  absl::Status Convert(GpuIOBuffer& src_buffer,
                       ::ml_drift::GpuSpatialTensor& dst_tensor) override;

 private:
  GpuBackendMetal* const backend_;
  const std::unique_ptr<::ml_drift::metal::BHWCBufferToTensorConverter>
      converter_;
};

}  // namespace litert::ml_drift

#endif  // __cplusplus

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_GPU_BACKEND_METAL_H_
