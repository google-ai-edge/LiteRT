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

#include "ml_drift_delegate/delegate/gpu_backend_metal.h"

#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <objc/runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift/metal/buffer.h"  // from @ml_drift
#include "ml_drift/metal/converter.h"  // from @ml_drift
#include "ml_drift/metal/gpu_object.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift/metal/metal_device.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "ml_drift/metal/metal_weights_manager.h"  // from @ml_drift
#ifdef ML_DRIFT_MEM_STATS
#include "third_party/odml/infra/ml_drift_delegate/ml_drift_metal_benchmark_util.h"
#endif
#include "ml_drift_delegate/delegate/delegate_data.h"
#include "ml_drift_delegate/delegate/delegate_utils.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/graph_adapter.h"
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager_metal.h"

namespace {
// The number of graphs that can be prepared on a queue from GpuBackendMetal::CreateCommandQueue(),
// by all the backends that share it. Each takes up to two places on the queue until it is committed
// or dropped.
constexpr int kMaxNumPreparedGraphsOnCommandQueue = 16;
// The number of places on such a queue. An uncompleted command buffer takes one, and commandBuffer
// blocks when none is free. The places for prepared graphs come on top of Metal's default of 64, so
// that 64 are still left for committed command buffers, which free their places when they complete,
// and for the one that each backend holds until WaitForCompletion().
constexpr int kMaxCommandBufferCount = 64 + 2 * kMaxNumPreparedGraphsOnCommandQueue;
// Key of the semaphore on such a queue that counts how many more graphs can be prepared on it.
constexpr char kPreparedGraphsSemaphoreKey = 0;
}  // namespace

// Stands in for the command buffer in ML Drift's EncodeWithCommandBuffer(), so that a graph gets
// two command buffers: one for the first encoder, which the GPU can start while Metal still
// schedules the other one, for the rest. It only has the method that EncodeWithCommandBuffer()
// calls, computeCommandEncoder.
// It can go once ML Drift can encode into several command buffers without committing them.
@interface LiteRtPreparedCommandBuffers : NSObject
// Whether a command buffer or an encoder could not be created. The graph is not complete then.
@property(nonatomic, readonly) BOOL failed;
// Returns nil if the command queue is not from GpuBackendMetal::CreateCommandQueue() or has no room
// for another graph.
- (nullable instancetype)initWithCommandQueue:(id<MTLCommandQueue>)commandQueue;
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (void)commitAll;
@end

@implementation LiteRtPreparedCommandBuffers {
  id<MTLCommandQueue> _commandQueue;
  dispatch_semaphore_t _semaphore;
  id<MTLCommandBuffer> _first;
  id<MTLCommandBuffer> _rest;
}

- (nullable instancetype)initWithCommandQueue:(id<MTLCommandQueue>)commandQueue {
  self = [super init];
  if (self != nil) {
    dispatch_semaphore_t semaphore =
        objc_getAssociatedObject(commandQueue, &kPreparedGraphsSemaphoreKey);
    if (semaphore == nil || dispatch_semaphore_wait(semaphore, DISPATCH_TIME_NOW) != 0) {
      return nil;
    }
    _semaphore = semaphore;
    _commandQueue = commandQueue;
  }
  return self;
}

- (void)dealloc {
  if (_semaphore != nil) {
    // Free the places on the queue before another graph can take them.
    _first = nil;
    _rest = nil;
    dispatch_semaphore_signal(_semaphore);
  }
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder {
  if (_failed) {
    return nil;
  }
  id<MTLComputeCommandEncoder> encoder;
  if (_first == nil) {
    _first = [_commandQueue commandBuffer];
    encoder = [_first computeCommandEncoder];
  } else {
    if (_rest == nil) {
      _rest = [_commandQueue commandBuffer];
    }
    encoder = [_rest computeCommandEncoder];
  }
  _failed = encoder == nil;  // Also if there is no command buffer.
  return encoder;
}

- (void)commitAll {
  [_first commit];
  [_rest commit];
}

@end

namespace litert::ml_drift {
namespace {
constexpr absl::string_view kBackendName = "Metal";
constexpr absl::string_view kSerializedDataPrefix = "gpuv3_metal_data_";
constexpr int kFlushPeriodDuringDispatch = 256;
// The number of graphs that one backend can prepare. It is less than a command queue has room for,
// because the backends of an environment share one queue.
constexpr int kMaxNumPreparedGraphs = 4;

// Whether a committed residency set is attached to the command queue even when
// `enable_metal_residency_set` is off. This default attachment has only been
// validated on macOS, so on other Apple platforms a backend that does not
// enable residency keeps its set populated but unused, as before.
#if TARGET_OS_OSX
constexpr bool kAttachResidencySetByDefault = true;
#else
constexpr bool kAttachResidencySetByDefault = false;
#endif

// Whether command buffers can be prepared in advance: only on macOS, where this makes decoding
// faster. Other Apple platforms ignore the option, as before.
#if TARGET_OS_OSX
constexpr bool kCanPrepareCommandBuffers = true;
#else
constexpr bool kCanPrepareCommandBuffers = false;
#endif

// Share of `MTLDevice.recommendedMaxWorkingSetSize` that a residency set may take, in percent. The
// rest is headroom for GPU memory that is allocated after the last budget check. What is allocated
// outside the set by then (KV caches, activations, other delegates) is covered by the check of the
// device-wide allocated size.
//
// The share is larger on macOS, where the weights and state of an LLM that is made for Macs with
// 16 GB take up to 88% of the working set of such a Mac. It has only been measured on macOS, so
// other Apple platforms keep the share that they had.
#if TARGET_OS_OSX
constexpr uint64_t kResidencySetBudgetPercent = 90;
#else
constexpr uint64_t kResidencySetBudgetPercent = 85;
#endif

constexpr uint64_t kBytesPerMiB = 1024 * 1024;

// Returns where the data of `tensor` starts in its buffer. GetBufferPointer() needs CPU access to
// the buffer, so this reads the offset from the arguments of a node. Returns 0 for a texture,
// because its handle already tells views apart.
absl::StatusOr<uint64_t> GetBufferOffset(const ::ml_drift::metal::MetalSpatialTensor& tensor) {
  if (tensor.GetStorageType() != ::ml_drift::TensorStorageType::kBuffer) {
    return 0;
  }
  ::ml_drift::BufferDescriptor descriptor;
  ::ml_drift::metal::GPUResourcesWithValue resources;
  ABSL_RETURN_IF_ERROR(tensor.GetGPUResources(&descriptor, &resources));
  return resources.buffers.front().second.offset;
}

// Returns `bytes` in MiB, rounded up.
uint64_t ToMiBRoundedUp(uint64_t bytes) {
  return bytes / kBytesPerMiB + (bytes % kBytesPerMiB != 0 ? 1 : 0);
}

// Returns what to log when a residency set is given up because it is over its budget: which limit
// was exceeded, what that means for the speed of inference, and what can bring residency back.
//
// `set_bytes` is the size that the set would have, `set_budget_bytes` its limit,
// `device_allocated_bytes` what is allocated on the device, and `recommended_max_bytes` the
// recommended working set of the device, which is the limit of `device_allocated_bytes`.
//
// The message names no size that would be enough. The budget is checked while a model loads and
// binds its buffers, so the set and the allocation of the device are both still growing.
std::string ResidencyBudgetExceededMessage(uint64_t set_bytes, uint64_t set_budget_bytes,
                                           uint64_t device_allocated_bytes,
                                           uint64_t recommended_max_bytes) {
#if TARGET_OS_OSX
  constexpr absl::string_view kLargerWorkingSet =
      ", or a larger working set (sysctl iogpu.wired_limit_mb)";
#else
  constexpr absl::string_view kLargerWorkingSet = "";
#endif
  // What exceeds a limit is rounded up and the limit is rounded down, so that the two numbers
  // differ in the message whenever they differ in bytes.
  const std::string exceeded =
      set_bytes > set_budget_bytes
          ? absl::StrCat("Metal residency set disabled: its ", ToMiBRoundedUp(set_bytes),
                         " MiB are over the limit of ", set_budget_bytes / kBytesPerMiB, " MiB (",
                         kResidencySetBudgetPercent, "% of the recommended working set of ",
                         recommended_max_bytes / kBytesPerMiB, " MiB).")
          : absl::StrCat("Metal residency set of ", ToMiBRoundedUp(set_bytes),
                         " MiB disabled: the ", ToMiBRoundedUp(device_allocated_bytes),
                         " MiB allocated on the GPU are over the recommended working set of ",
                         recommended_max_bytes / kBytesPerMiB, " MiB.");
  return absl::StrCat(exceeded,
                      " The memory of the set is not kept resident: under memory pressure the "
                      "system pages it out, and inference can become many times slower. Residency "
                      "needs less GPU memory, for example a smaller context size of an LLM",
                      kLargerWorkingSet, ".");
}

API_AVAILABLE(macos(15.0), ios(18.0))
uint64_t SumResidencyAllocationsSize(id<MTLResidencySet> residency_set) {
  uint64_t total = 0;
  for (id<MTLAllocation> alloc in [residency_set allAllocations]) {
    const uint64_t alloc_size = static_cast<uint64_t>([alloc allocatedSize]);
    if (total > std::numeric_limits<uint64_t>::max() - alloc_size) {
      return std::numeric_limits<uint64_t>::max();
    }
    total += alloc_size;
  }
  return total;
}
}  // namespace

GpuBackendMetal::GpuBackendMetal(GpuDelegateWaitType wait_type)
    : device_owned_(std::make_unique<::ml_drift::metal::MetalDevice>()),
      device_(device_owned_.get()),
      wait_type_(wait_type) {
  command_queue_ = CreateCommandQueue(device_->device());
}

GpuBackendMetal::GpuBackendMetal(::ml_drift::metal::MetalDevice* device,
                                 GpuDelegateWaitType wait_type)
    : device_(device), wait_type_(wait_type) {
  command_queue_ = CreateCommandQueue(device_->device());
}

GpuBackendMetal::GpuBackendMetal(::ml_drift::metal::MetalDevice* device,
                                 GpuDelegateWaitType wait_type, id<MTLCommandQueue> command_queue,
                                 bool enable_residency_set)
    : device_(device), wait_type_(wait_type), command_queue_(command_queue) {
  if (@available(macOS 15.0, iOS 18.0, *)) {
    InitResidencySet();
    // Defer command-queue attachment, `requestResidency`, and starting the
    // heartbeat thread until `PopulateResidencySet` (or `UpdateResidencyForBinding`)
    // commits allocations and verifies the working-set budget, so over-budget
    // models are never pinned before rejection.
    absl::MutexLock lock(&residency_mutex_);
    residency_runtime_enabled_ = enable_residency_set;
    residency_active_ = false;
  }
}

GpuBackendMetal::~GpuBackendMetal() {
  StopHeartbeat(/*force=*/true);
  @autoreleasepool {
    absl::MutexLock lock(&residency_mutex_);
    ReleaseResidencyLocked();
    if (@available(macOS 15.0, iOS 18.0, *)) {
      if (residency_set_ != nil && command_queue_ != nil) {
        [command_queue_ removeResidencySet:residency_set_];
      }
    }
  }
}

void GpuBackendMetal::InitResidencySet() {
  if (@available(macOS 15.0, iOS 18.0, *)) {
    @autoreleasepool {
      MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
      desc.label = @"LiteRT Model Residency Set";
      NSError *error = nil;
      residency_set_ = [device_->device() newResidencySetWithDescriptor:desc error:&error];
      if (residency_set_ != nil) {
        ABSL_LOG(INFO) << "Metal Residency Set successfully initialized.";
      } else {
        ABSL_LOG(ERROR) << "Failed to create Metal Residency Set: "
                        << [error.localizedDescription UTF8String];
      }
    }
  }
}

id<MTLCommandQueue> GpuBackendMetal::CreateCommandQueue(id<MTLDevice> device) {
  id<MTLCommandQueue> command_queue =
      [device newCommandQueueWithMaxCommandBufferCount:kMaxCommandBufferCount];
  if (command_queue != nil) {
    AllowPreparation(command_queue);
  }
  return command_queue;
}

void GpuBackendMetal::AllowPreparation(id<MTLCommandQueue> command_queue) {
  objc_setAssociatedObject(command_queue, &kPreparedGraphsSemaphoreKey,
                           dispatch_semaphore_create(kMaxNumPreparedGraphsOnCommandQueue),
                           OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

absl::string_view GpuBackendMetal::GetBackendName() { return kBackendName; }

void GpuBackendMetal::SetResidencyRuntimeEnabled(bool enabled) {
  if (residency_set_ == nil) return;

  bool start_thread = false;
  bool stop_thread = false;

  {
    absl::MutexLock lock(&residency_mutex_);
    if (enabled && residency_budget_exceeded_) {
      ABSL_LOG(WARNING) << "Ignoring request to enable Metal residency set because model "
                           "allocations exceed safe working-set budget.";
      return;
    }
    if (residency_runtime_enabled_ == enabled) return;
    if (enabled) {
      if (@available(macOS 15.0, iOS 18.0, *)) {
        // Verify the current committed set and device-wide allocations before
        // enabling persistent residency.
        if (!CheckResidencyBudgetLocked([residency_set_ allocatedSize],
                                        /*log_when_within_budget=*/false)) {
          stop_thread = true;
        } else {
          residency_runtime_enabled_ = true;
          if ([residency_set_ allocationCount] > 0) {
            ActivateResidencyLocked(&start_thread);
          }
          ABSL_LOG(INFO) << "Metal residency set dynamically enabled.";
        }
      }
    } else {
      residency_runtime_enabled_ = false;
      if (residency_active_) {
        if (kAttachResidencySetByDefault) {
          // Only stop pinning: end residency and stop the heartbeat, but keep
          // the set attached to the command queue so that a backend disabled
          // at runtime behaves like one that never enabled residency.
          if (@available(macOS 15.0, iOS 18.0, *)) {
            [residency_set_ endResidency];
          }
          residency_active_ = false;
        } else {
          // A backend that never enabled residency is not attached to the
          // command queue here, so detach as well.
          ReleaseResidencyLocked();
        }
        stop_thread = true;
        ABSL_LOG(INFO) << "Metal residency set dynamically disabled.";
      }
    }
  }

  if (start_thread) {
    StartHeartbeat();
  }
  if (stop_thread) {
    StopHeartbeat(/*force=*/false);
  }
}

void GpuBackendMetal::UpdateResidencyForBinding(id<MTLBuffer> old_buffer,
                                                id<MTLBuffer> new_buffer,
                                                id<MTLTexture> old_texture,
                                                id<MTLTexture> new_texture) {
  if (residency_set_ == nil) return;

  bool start_thread = false;
  bool stop_thread = false;

  if (@available(macOS 15.0, iOS 18.0, *)) {
    @autoreleasepool {
      absl::MutexLock lock(&residency_mutex_);
      if (residency_budget_exceeded_) {
        return;
      }
      const bool in_use = residency_active_ || residency_queue_attached_;
      const uint64_t committed_bytes = [residency_set_ allocatedSize];
      uint64_t added_bytes = 0;
      uint64_t removed_bytes = 0;
      bool changed = false;
      if (UpdateResidencyAllocationLocked(old_buffer, new_buffer, &added_bytes, &removed_bytes)) {
        changed = true;
      }
      if (UpdateResidencyAllocationLocked(old_texture, new_texture, &added_bytes, &removed_bytes)) {
        changed = true;
      }
      if (!changed) {
        return;
      }

      if (in_use) {
        // Compute projected footprint before committing so over-budget binds
        // are never pinned into an active or queue-attached residency set.
        uint64_t projected_bytes = committed_bytes;
        if (added_bytes >= removed_bytes) {
          const uint64_t net_added = added_bytes - removed_bytes;
          projected_bytes =
              projected_bytes > std::numeric_limits<uint64_t>::max() - net_added
                  ? std::numeric_limits<uint64_t>::max()
                  : projected_bytes + net_added;
        } else {
          const uint64_t net_removed = removed_bytes - added_bytes;
          projected_bytes = projected_bytes > net_removed ? projected_bytes - net_removed : 0;
        }
        if (!CheckResidencyBudgetLocked(projected_bytes,
                                        /*log_when_within_budget=*/false)) {
          stop_thread = true;
        } else {
          [residency_set_ commit];
          if (!CheckResidencyBudgetLocked([residency_set_ allocatedSize],
                                          /*log_when_within_budget=*/false)) {
            stop_thread = true;
          } else {
            ActivateResidencyLocked(&start_thread);
          }
        }
      } else {
        // The set is neither resident nor attached to the command queue, so
        // commit does not pin any resources and lets Metal report the exact
        // footprint.
        [residency_set_ commit];
        if (kAttachResidencySetByDefault || residency_runtime_enabled_) {
          if (!CheckResidencyBudgetLocked([residency_set_ allocatedSize],
                                          /*log_when_within_budget=*/false)) {
            stop_thread = true;
          } else {
            ActivateResidencyLocked(&start_thread);
          }
        }
      }
    }
  }

  if (start_thread) {
    StartHeartbeat();
  }
  if (stop_thread) {
    StopHeartbeat(/*force=*/false);
  }
}

absl::string_view GpuBackendMetal::GetSerializedDataPrefix() { return kSerializedDataPrefix; }

absl::StatusOr<::ml_drift::GpuInfo> GpuBackendMetal::GetInfo() { return device_->GetInfo(); }

absl::StatusOr<::ml_drift::TensorStorageType> GpuBackendMetal::GetFastestStorageType() {
  return ::ml_drift::metal::GetFastestStorageType(device_->GetInfo());
}

absl::StatusOr<GpuMemoryHandle> GpuBackendMetal::GetGpuMemoryAllocated(
    const GpuTensorBufferPtr& tensor_buffer) {
  return absl::UnimplementedError("GetGpuMemoryAllocated is not implemented.");
}

absl::StatusOr<GpuEventHandle> GpuBackendMetal::GetGpuEventAssociated(
    const GpuTensorBufferPtr& tensor_buffer) {
  return absl::UnimplementedError("GetGpuEventAssociated is not implemented.");
}

absl::Status GpuBackendMetal::AssociateGpuEvent(GpuEventHandle event, LiteRtEnvironment env,
                                                GpuTensorBufferPtr& tensor_buffer) {
  return absl::UnimplementedError("AssociateGpuEvent is not implemented.");
}

void GpuBackendMetal::set_num_steps_of_command_buffer_preparations(int num_steps) {
  if (kCanPrepareCommandBuffers && wait_type_ == kGpuDelegateWaitTypeActive) {
    next_command_buffers_.resize(std::clamp(num_steps, 0, kMaxNumPreparedGraphs));
  }
}

absl::Status GpuBackendMetal::WaitForCompletion() {
  if (command_buffer_ == nullptr) {
    // No pending GPU operations. No need to wait.
    return absl::OkStatus();
  }

  auto buffer_completed = std::make_shared<std::atomic<bool>>(false);

  if (wait_type_ == kGpuDelegateWaitTypeActive) {
    [command_buffer_ addCompletedHandler:^(id<MTLCommandBuffer>) {
      buffer_completed->store(true, std::memory_order_release);
    }];
  }

  [command_buffer_ commit];

  if (wait_type_ == kGpuDelegateWaitTypeActive) {
    while (!buffer_completed->load(std::memory_order_acquire)) {
      // Busy wait. Use local variable. Volatile uses RAM access all the time.
      for (volatile int i = 0; i < 100; ++i) {
      }
    }
  } else if (wait_type_ == kGpuDelegateWaitTypePassive) {
    // Passive wait: this thread sleeps until GPU finishes.
    [command_buffer_ waitUntilCompleted];
  }

  // Reset the command buffer as it's committed above.
  command_buffer_ = nullptr;

  return absl::OkStatus();
}

absl::StatusOr<GpuBackend::GpuBufferRequirements> GpuBackendMetal::GetGpuBufferRequirements(
    ::ml_drift::TensorStorageType used_storage_type, ::ml_drift::DataType data_type) {
  return absl::UnimplementedError("GetGpuBufferRequirements is not implemented.");
}

absl::StatusOr<GpuBackend::GpuBufferRequirements>
GpuBackendMetal::GetGpuBufferRequirementsForNonExternalTensors() {
  return absl::UnimplementedError(
      "GetGpuBufferRequirementsForNonExternalTensors is not implemented.");
}

absl::StatusOr<std::unique_ptr<GpuInferenceContext>> GpuBackendMetal::CreateInferenceContext(
    const ::ml_drift::CreateGpuModelInfo& create_info, ::ml_drift::GpuModel& gpu_model,
    std::vector<uint8_t>* serialized_model, bool may_share_memory_manager) {
  auto ctx = std::make_unique<GpuInferenceContextMetal>(
      this, may_share_memory_manager ? &memory_manager_ : nullptr);
  ABSL_RETURN_IF_ERROR(ctx->metal_ctx().InitFromGpuModel(create_info, &gpu_model, device_->device(),
                                                         serialized_model));
  if (@available(macOS 15.0, iOS 18.0, *)) {
    PopulateResidencySet(create_info, ctx->metal_ctx());
  }
  return std::move(ctx);
}

absl::StatusOr<std::unique_ptr<GpuInferenceContext>> GpuBackendMetal::RestoreInferenceContext(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    const absl::Span<const uint8_t> serialized_model) {
  auto ctx = std::make_unique<GpuInferenceContextMetal>(this, &memory_manager_);
  ABSL_RETURN_IF_ERROR(
      ctx->metal_ctx().RestoreDeserialized(serialized_model, device_->device(), &create_info));
  if (@available(macOS 15.0, iOS 18.0, *)) {
    PopulateResidencySet(create_info, ctx->metal_ctx());
  }
  return std::move(ctx);
}

absl::StatusOr<std::unique_ptr<::ml_drift::SharedMemoryManager>>
GpuBackendMetal::CreateSharedMemoryManager(
    const ::ml_drift::CreateGpuModelInfo& create_info,
    std::unique_ptr<::ml_drift::GraphAdapter> graph_adapter, TfLiteContext* context,
    MlDriftDelegateData& delegate_data, ::ml_drift::SerializationWeightCache* serialization_cache) {
  return ::ml_drift::MakeSharedMemoryManagerMetal(
      device_, create_info, std::move(graph_adapter), context,
      GetBufferIdToSpatialTensorMap(delegate_data),
      GetQuantParamIdToSpatialTensorMap(delegate_data),
      delegate_data.options->has_prepacked_external_tflite_tensors, serialization_cache,
      delegate_data.options->madvise_original_shared_tensors);
}

absl::StatusOr<std::shared_ptr<::ml_drift::WeightsManager>>
GpuBackendMetal::CreateWeightsManager() {
  return std::make_shared<::ml_drift::metal::MetalWeightsManager>();
}

absl::StatusOr<std::vector<std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>>>
GpuBackendMetal::GetBatchesForWeightsPreparation(::ml_drift::WeightsManager* weights_manager,
                                                 size_t total_shared_tensor_size) {
  auto* metal_weights_manager =
      static_cast<::ml_drift::metal::MetalWeightsManager*>(weights_manager);
  return metal_weights_manager->GetBatchesForWeightsPreparation(
      *device_, ::ml_drift::WeightsManager::ScheduleStrategy::kBatchByMaxWeightSize,
      total_shared_tensor_size);
}

absl::StatusOr<
    absl::flat_hash_map<::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
GpuBackendMetal::PrepareWeightsInBatch(
    ::ml_drift::WeightsManager* weights_manager,
    std::vector<::ml_drift::WeightsManager::WeightsPrepOperationInfo>& op_infos) {
  auto* metal_weights_manager =
      static_cast<::ml_drift::metal::MetalWeightsManager*>(weights_manager);
  return metal_weights_manager->PrepareWeightsInBatch(*device_, op_infos);
}

absl::StatusOr<
    absl::flat_hash_map<::ml_drift::ValueId, std::unique_ptr<::ml_drift::GpuSpatialTensor>>>
GpuBackendMetal::PrepareWeightsInBatches(::ml_drift::WeightsManager* weights_manager,
                                         size_t total_shared_tensor_size) {
  auto* metal_weights_manager =
      static_cast<::ml_drift::metal::MetalWeightsManager*>(weights_manager);
  return metal_weights_manager->PrepareWeightsInBatches(
      *device_, ::ml_drift::WeightsManager::ScheduleStrategy::kBatchByMaxWeightSize,
      total_shared_tensor_size);
}

absl::StatusOr<std::unique_ptr<GpuTensorWrapper>> GpuBackendMetal::CreateTensorWrapper(
    const ::ml_drift::TensorDescriptor& desc, GpuMemoryHandle gpu_memory) {
  auto metal_tensor = std::make_unique<GpuTensorWrapperMetal>();
  const ::ml_drift::metal::MetalSpatialTensor* metal_spatial_tensor =
      reinterpret_cast<::ml_drift::metal::MetalSpatialTensor*>(gpu_memory);
  if (metal_spatial_tensor->GetBufferHandle() != nullptr) {
    ABSL_RETURN_IF_ERROR(::ml_drift::metal::CreateTensorSharedBuffer(
        metal_spatial_tensor->GetBufferHandle(), desc, &metal_tensor->metal_tensor()));
  } else if (metal_spatial_tensor->GetTextureHandle() != nullptr) {
    ABSL_RETURN_IF_ERROR(::ml_drift::metal::CreateTensorSharedTexture(
        metal_spatial_tensor->GetTextureHandle(), desc, &metal_tensor->metal_tensor()));
  } else {
    return absl::InvalidArgumentError("MetalSpatialTensor has no buffer and texture handle.");
  }

  return std::move(metal_tensor);
}

absl::Status GpuBackendMetal::ReadSpatialTensorToDescriptor(::ml_drift::GpuSpatialTensor& tensor,
                                                            ::ml_drift::TensorDescriptor& desc) {
  @autoreleasepool {
    auto* metal_tensor = static_cast<::ml_drift::metal::MetalSpatialTensor*>(&tensor);
    return metal_tensor->ToDescriptor(&desc, device_->device());
  }
}

absl::StatusOr<absl::Span<const uint8_t>> GpuBackendMetal::GetSpatialTensorHostSpan(
    ::ml_drift::GpuSpatialTensor& tensor) {
  // Drain ARC-autoreleased MTLBuffer handles (e.g. from GetBufferHandle())
  // locally so ReleaseSpatialTensorMemory() frees pre-remap GPU weight buffers
  // immediately instead of keeping them pinned in DelegateKernel Init()'s outer
  // autorelease pool.
  @autoreleasepool {
    auto* metal_tensor = static_cast<::ml_drift::metal::MetalSpatialTensor*>(&tensor);
    const ::ml_drift::TensorStorageType storage_type = metal_tensor->GetStorageType();
    id<MTLBuffer> buffer = metal_tensor->GetBufferHandle();
    if ((storage_type != ::ml_drift::TensorStorageType::kBuffer &&
         storage_type != ::ml_drift::TensorStorageType::kImageBuffer) ||
        buffer == nil || buffer.storageMode != MTLStorageModeShared) {
      return absl::UnimplementedError(
          "GetSpatialTensorHostSpan only supports shared Metal buffer tensors.");
    }
    const uint64_t size = metal_tensor->GetMemorySizeInBytes();
    if (size == 0) {
      return absl::Span<const uint8_t>();
    }
    const void* base = [buffer contents];
    if (base == nullptr) {
      return absl::InternalError(
          "Shared Metal buffer returned null from [buffer contents].");
    }
    const void* ptr = metal_tensor->GetBufferPointer();
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    const uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(ptr);
    const uint64_t buffer_len = static_cast<uint64_t>(buffer.length);
    if (ptr_addr < base_addr) {
      return absl::OutOfRangeError(
          "Metal tensor buffer pointer precedes buffer start.");
    }
    const uint64_t offset = static_cast<uint64_t>(ptr_addr - base_addr);
    if (offset > buffer_len || size > buffer_len - offset) {
      return absl::OutOfRangeError(
          absl::StrCat("Metal tensor span [offset=", offset, ", size=", size,
                       "] exceeds MTLBuffer length ", buffer_len, "."));
    }
    return absl::MakeConstSpan(static_cast<const uint8_t*>(ptr),
                               static_cast<size_t>(size));
  }
}

absl::Status GpuBackendMetal::ReadSpatialTensorData(::ml_drift::GpuSpatialTensor& tensor,
                                                    absl::Span<uint8_t> dst) {
  auto* metal_tensor = static_cast<::ml_drift::metal::MetalSpatialTensor*>(&tensor);
  if (metal_tensor->GetMemorySizeInBytes() != dst.size()) {
    return absl::InvalidArgumentError(
        "ReadSpatialTensorData: the destination size doesn't match the tensor size.");
  }
  ABSL_ASSIGN_OR_RETURN(absl::Span<const uint8_t> host_span,
                        GetSpatialTensorHostSpan(tensor));
  if (!dst.empty()) {
    std::memcpy(dst.data(), host_span.data(), dst.size());
  }
  return absl::OkStatus();
}

absl::Status GpuBackendMetal::UpdateSpatialTensor(::ml_drift::GpuSpatialTensor* tensor,
                                                  const ::ml_drift::TensorDescriptor& desc,
                                                  size_t page_adjusted_offset,
                                                  ReleaseDataCallback release_data_callback) {
  ABSL_RETURN_IF_ERROR(ReleaseSpatialTensorMemory(tensor));

  auto* metal_tensor = static_cast<::ml_drift::metal::MetalSpatialTensor*>(tensor);

  if (release_data_callback && desc.GetStorageType() == ::ml_drift::TensorStorageType::kBuffer &&
      !desc.GetData().empty()) {
    const uint8_t* data = desc.GetData().data();
    size_t size = desc.GetData().size();
    const uint8_t* raw_data = data - page_adjusted_offset;
    // newBufferWithBytesNoCopy requires the length to be a multiple of the VM
    // page size (16 KiB on Apple Silicon), so round up. This is safe because the
    // data is mmap'd, and mmap maps whole pages.
    size_t raw_size =
        ::ml_drift::AlignByN(size + page_adjusted_offset, static_cast<size_t>(getpagesize()));

    auto* release_cb_ptr = new ReleaseDataCallback(std::move(release_data_callback));
    id<MTLBuffer> buffer =
        [device_->device() newBufferWithBytesNoCopy:const_cast<uint8_t*>(raw_data)
                                             length:raw_size
                                            options:MTLResourceStorageModeShared
                                        deallocator:^(void* pointer, NSUInteger length) {
                                          (**release_cb_ptr)();
                                          delete release_cb_ptr;
                                        }];
    if (buffer == nil) {
      (**release_cb_ptr)();
      delete release_cb_ptr;
      return absl::InternalError("Failed to create Metal buffer with no copy.");
    }
    ::ml_drift::TensorDescriptor desc_no_data;
    desc.CopyWithoutData(&desc_no_data);
    return ::ml_drift::metal::CreateTensorSharedBuffer(buffer, desc_no_data, metal_tensor,
                                                       page_adjusted_offset);
  }

  auto status = metal_tensor->CreateFromDescriptor(desc, device_->device());
  if (release_data_callback) {
    (*release_data_callback)();
  }
  return status;
}

absl::Status GpuBackendMetal::ReleaseSpatialTensorMemory(::ml_drift::GpuSpatialTensor* tensor) {
  @autoreleasepool {
    auto* metal_tensor = static_cast<::ml_drift::metal::MetalSpatialTensor*>(tensor);
    metal_tensor->Release();
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<GpuIOBuffer>> GpuBackendMetal::CreateIOBuffer(
    GpuMemoryHandle gpu_memory) {
  return absl::UnimplementedError("CreateIOBuffer is not implemented.");
}

absl::StatusOr<std::unique_ptr<GpuIOBuffer>> GpuBackendMetal::CreateIOBufferWithSize(
    ::ml_drift::DataType data_type, size_t size, bool input) {
  ::ml_drift::metal::Buffer buffer;
  ABSL_RETURN_IF_ERROR(
      ::ml_drift::metal::CreateBuffer(size, /*data=*/nullptr, device_->device(), &buffer));
  return std::make_unique<GpuIOBufferMetal>(this, std::move(buffer));
}

absl::StatusOr<std::unique_ptr<Tensor2BufferConverter>>
GpuBackendMetal::CreateTensor2BufferConverter(const ::ml_drift::TensorDescriptor& src_desc,
                                              const ::ml_drift::BufferDescriptor& dst_desc) {
  auto converter = std::make_unique<::ml_drift::metal::TensorToBHWCBufferConverter>();
  ABSL_RETURN_IF_ERROR(converter->Init(device_, src_desc, dst_desc.element_type));
  return std::make_unique<Tensor2BufferConverterMetal>(this, std::move(converter));
}

absl::StatusOr<std::unique_ptr<Buffer2TensorConverter>>
GpuBackendMetal::CreateBuffer2TensorConverter(const ::ml_drift::BufferDescriptor& src_desc,
                                              const ::ml_drift::TensorDescriptor& dst_desc) {
  auto converter = std::make_unique<::ml_drift::metal::BHWCBufferToTensorConverter>();
  ABSL_RETURN_IF_ERROR(converter->Init(device_, src_desc.element_type, dst_desc));
  return std::make_unique<Buffer2TensorConverterMetal>(this, std::move(converter));
}

absl::StatusOr<uint64_t>
GpuBackendMetal::GetSizeOfMemoryAllocatedForIntermediateTensors() const {
  return memory_manager_.GetIntermediateTensorsSize();
}

absl::StatusOr<uint64_t>
GpuBackendMetal::GetSizeOfMemoryAllocatedForConstantTensors() const {
  return memory_manager_.GetConstantTensorsSize();
}

GpuInferenceContextMetal::GpuInferenceContextMetal(GpuBackendMetal* backend,
                                                   ::ml_drift::metal::MemoryManager* memory_manager)
    : backend_(backend),
      ctx_(memory_manager != nullptr
               ? std::make_unique<::ml_drift::metal::InferenceContext>(memory_manager)
               : std::make_unique<::ml_drift::metal::InferenceContext>()) {}

GpuInferenceContextMetal::~GpuInferenceContextMetal() {
  // A new context can get the address of this one, and would commit the graph of this one.
  DropNextCommandBuffers();
}

absl::StatusOr<::ml_drift::GpuSpatialTensor*> GpuInferenceContextMetal::GetSpatialTensor(
    ::ml_drift::ValueId id) {
  auto* tensor = ctx_->GetTensor(id);
  if (tensor == nullptr) {
    // Returning OK(nullptr) here makes callers dereference null instead of
    // failing, which turns a recoverable setup error into a SIGSEGV.
    return absl::NotFoundError(
        absl::StrCat("No GPU tensor allocated for tensor id ", id, "."));
  }
  return tensor;
}

absl::Status GpuInferenceContextMetal::BindSpatialTensor(::ml_drift::ValueId tensor_id,
                                                         ::ml_drift::GpuSpatialTensor* tensor) {
  @autoreleasepool {
    auto* old_tensor = ctx_->GetTensor(tensor_id);
    id<MTLBuffer> old_buffer = old_tensor != nullptr ? old_tensor->GetBufferHandle() : nil;
    id<MTLTexture> old_texture = old_tensor != nullptr ? old_tensor->GetTextureHandle() : nil;

    auto* metal_tensor = static_cast<::ml_drift::metal::MetalSpatialTensor*>(tensor);
    id<MTLBuffer> new_buffer = metal_tensor != nullptr ? metal_tensor->GetBufferHandle() : nil;
    id<MTLTexture> new_texture = metal_tensor != nullptr ? metal_tensor->GetTextureHandle() : nil;
    const bool prepares_command_buffers = !backend_->next_command_buffers_.empty();
    GpuBackendMetal::Binding new_binding;
    if (prepares_command_buffers && metal_tensor != nullptr) {
      ABSL_ASSIGN_OR_RETURN(const uint64_t new_buffer_offset, GetBufferOffset(*metal_tensor));
      new_binding = {{metal_tensor->Batch(), metal_tensor->Height(), metal_tensor->Width(),
                      metal_tensor->Depth(), metal_tensor->Channels()},
                     new_buffer,
                     new_buffer_offset,
                     new_texture};
      const auto it = bindings_.find(tensor_id);
      if (old_tensor == metal_tensor && it != bindings_.end() && it->second == new_binding) {
        // Already bound, like the KV caches of an LLM that updates them in place. SetTensor() would
        // set the arguments of all their nodes again.
        return absl::OkStatus();
      }
    }
    if (absl::Status status = ctx_->SetTensor(tensor_id, metal_tensor); !status.ok()) {
      // Some of its nodes may have the new tensor, and `bindings_` can't tell which.
      bindings_.erase(tensor_id);
      DropNextCommandBuffers();
      return status;
    }
    if (prepares_command_buffers) {
      bindings_[tensor_id] = new_binding;
    }
    backend_->UpdateResidencyForBinding(old_buffer, new_buffer, old_texture, new_texture);
  }
  return absl::OkStatus();
}

absl::Status GpuInferenceContextMetal::WriteDataToWeightTensor(::ml_drift::ValueId id,
                                                               absl::Span<const uint8_t> data) {
  auto* metal_tensor = ctx_->GetTensor(id);
  return metal_tensor->WriteData(backend_->command_queue(), data.data(),
                                 /*wait_for_completion=*/false);
}

absl::Status GpuInferenceContextMetal::ReadWeightTensorToDescriptor(
    ::ml_drift::ValueId id, ::ml_drift::TensorDescriptor& desc) {
  auto* metal_tensor = ctx_->GetTensor(id);
  return metal_tensor->ToDescriptor(&desc, backend_->metal_device()->device());
}

bool GpuInferenceContextMetal::CommitNextCommandBuffer() {
  for (auto& next : backend_->next_command_buffers_) {
    if (next.context == this && next.bindings == bindings_) {
      [next.command_buffers commitAll];
      next = {};  // It can be committed only once.
      ++num_prepared_dispatches_for_test_;
      return true;
    }
  }
  return false;
}

void GpuInferenceContextMetal::PrepareNextCommandBuffer() {
  auto& next_command_buffers = backend_->next_command_buffers_;
  if (next_command_buffers.empty()) {
    return;
  }

  auto& index = backend_->next_command_buffers_index_;
  index = (index + 1) % next_command_buffers.size();
  auto& next = next_command_buffers[index];
  next = {};  // Frees its places on the command queue.
  LiteRtPreparedCommandBuffers* command_buffers =
      [[LiteRtPreparedCommandBuffers alloc] initWithCommandQueue:backend_->command_queue()];
  if (command_buffers == nil) {
    return;
  }
  // EncodeWithCommandQueue() would commit them.
  ctx_->EncodeWithCommandBuffer(static_cast<id>(command_buffers), kFlushPeriodDuringDispatch);
  if (!command_buffers.failed) {
    next = {this, bindings_, command_buffers};
  }
}

void GpuInferenceContextMetal::DropNextCommandBuffers() {
  for (auto& next : backend_->next_command_buffers_) {
    if (next.context == this) {
      next = {};
    }
  }
}

absl::Status GpuInferenceContextMetal::Dispatch() {
  // If it will be waiting actively, enqueue commands into multiple command buffers.
  if (backend_->wait_type() == kGpuDelegateWaitTypeActive) {
    // Commit the previous command buffer if any.
    if (backend_->command_buffer() != nullptr) {
      [backend_->command_buffer() commit];
    }

    // This drains all temporary Metal objects created during the graph encoding immediately.
    @autoreleasepool {
      if (!CommitNextCommandBuffer()) {
        ctx_->EncodeWithCommandQueue(backend_->command_queue(), kFlushPeriodDuringDispatch);
      }
      // Encode a later dispatch while the GPU runs this one, on this thread so that no tensor is
      // bound in the meantime.
      PrepareNextCommandBuffer();
    }
    // Need a new command buffer for conversion and waiting for completion.
    backend_->set_command_buffer([backend_->command_queue() commandBuffer]);
    return absl::OkStatus();
  }

  if (backend_->command_buffer() == nullptr) {
    backend_->set_command_buffer([backend_->command_queue() commandBuffer]);
  } else if ([backend_->command_buffer() status] >= MTLCommandBufferStatusCommitted) {
    return absl::FailedPreconditionError("Command buffer is already committed.");
  }

  ctx_->EncodeWithCommandBuffer(backend_->command_buffer());
  return absl::OkStatus();
}

absl::StatusOr<GpuEventHandle> GpuInferenceContextMetal::GetPreDispatchEvent() {
  return absl::UnimplementedError("GetPreDispatchEvent is not implemented.");
}

absl::StatusOr<GpuEventHandle> GpuInferenceContextMetal::GetPostDispatchEvent(
    bool is_async_execution_mode) {
  return absl::UnimplementedError("GetPostDispatchEvent is not implemented.");
}

absl::Status GpuInferenceContextMetal::WaitForEventsCompleted(absl::Span<GpuEventHandle> events,
                                                              bool force_sync) {
  return absl::UnimplementedError("WaitForEventsCompleted is not implemented.");
}

absl::Status GpuInferenceContextMetal::PreConvert(bool input) {
  if (backend_->command_buffer() == nullptr) {
    backend_->set_command_buffer([backend_->command_queue() commandBuffer]);
  } else if ([backend_->command_buffer() status] >= MTLCommandBufferStatusCommitted) {
    return absl::FailedPreconditionError("Command buffer is already committed.");
  }
  backend_->set_compute_command_encoder([backend_->command_buffer() computeCommandEncoder]);
  return absl::OkStatus();
}

absl::Status GpuInferenceContextMetal::PostConvert(bool input) {
  [backend_->compute_command_encoder() endEncoding];
  backend_->set_compute_command_encoder(nullptr);

  // If output conversion is done, waits for conversion to finish.
  if (!input) {
    ABSL_RETURN_IF_ERROR(backend_->WaitForCompletion());
  }

  return absl::OkStatus();
}

absl::Status GpuInferenceContextMetal::Profile(::ml_drift::ProfilingInfo& profiling_info) {
  ctx_->Profile(backend_->metal_device()->device(), &profiling_info);
  return absl::OkStatus();
}

absl::StatusOr<size_t> GpuInferenceContextMetal::GetSizeOfMemoryAllocatedForIntermediateTensors()
    const {
  return absl::UnimplementedError(
      "GetSizeOfMemoryAllocatedForIntermediateTensors is not implemented.");
}

absl::StatusOr<size_t> GpuInferenceContextMetal::GetSizeOfMemoryAllocatedForConstantTensors()
    const {
  return absl::UnimplementedError("GetSizeOfMemoryAllocatedForConstantTensors is not implemented.");
}

absl::StatusOr<size_t> GpuInferenceContextMetal::GetSizeOfMemoryAllocatedForExternalTensors()
    const {
  return absl::UnimplementedError("GetSizeOfMemoryAllocatedForExternalTensors is not implemented.");
}

absl::Status GpuInferenceContextMetal::ReportMemoryBenchmarkIfEnabled(
    const ::ml_drift::CreateGpuModelInfo& create_info) {
#ifdef ML_DRIFT_MEM_STATS
  std::cout << ml_drift_delegate::GetMemoryBenchmarkReport(*ctx_, create_info) << std::endl;
#endif
  return absl::OkStatus();
}

absl::Status GpuInferenceContextMetal::SetCommandBufferHint(int num_nodes_per_command_encoder) {
  return absl::UnimplementedError("SetCommandBufferHint is not implemented.");
}

GpuIOBufferMetal::GpuIOBufferMetal(GpuBackendMetal* backend, ::ml_drift::metal::Buffer buffer)
    : backend_(backend), buffer_(std::move(buffer)) {}

absl::Status GpuIOBufferMetal::Read(absl::Span<uint8_t> data) {
  std::memcpy(data.data(), [buffer_.GetMemoryPtr() contents], data.size());
  return absl::OkStatus();
}

absl::Status GpuIOBufferMetal::Write(absl::Span<const uint8_t> data) {
  std::memcpy([buffer_.GetMemoryPtr() contents], data.data(), data.size());
  return absl::OkStatus();
}

Tensor2BufferConverterMetal::Tensor2BufferConverterMetal(
    GpuBackendMetal* backend,
    std::unique_ptr<::ml_drift::metal::TensorToBHWCBufferConverter> converter)
    : backend_(backend), converter_(std::move(converter)) {}

absl::Status Tensor2BufferConverterMetal::Convert(::ml_drift::GpuSpatialTensor& src_tensor,
                                                  GpuIOBuffer& dst_buffer) {
  if (backend_->compute_command_encoder() == nullptr) {
    return absl::FailedPreconditionError("Compute command encoder is not set.");
  }

  return converter_->Encode(
      backend_->compute_command_encoder(),
      static_cast<::ml_drift::metal::MetalSpatialTensor*>(&src_tensor),
      static_cast<GpuIOBufferMetal&>(dst_buffer).metal_buffer().GetMemoryPtr());
}

Buffer2TensorConverterMetal::Buffer2TensorConverterMetal(
    GpuBackendMetal* backend,
    std::unique_ptr<::ml_drift::metal::BHWCBufferToTensorConverter> converter)
    : backend_(backend), converter_(std::move(converter)) {}

absl::Status Buffer2TensorConverterMetal::Convert(GpuIOBuffer& src_buffer,
                                                  ::ml_drift::GpuSpatialTensor& dst_tensor) {
  if (backend_->compute_command_encoder() == nullptr) {
    return absl::FailedPreconditionError("Compute command encoder is not set.");
  }

  return converter_->Encode(
      backend_->compute_command_encoder(),
      static_cast<GpuIOBufferMetal&>(src_buffer).metal_buffer().GetMemoryPtr(),
      static_cast<::ml_drift::metal::MetalSpatialTensor*>(&dst_tensor));
}

bool GpuBackendMetal::UpdateResidencyAllocationLocked(id<MTLAllocation> old_alloc,
                                                      id<MTLAllocation> new_alloc,
                                                      uint64_t* added_bytes,
                                                      uint64_t* removed_bytes) {
  if (residency_set_ == nil || old_alloc == new_alloc) {
    return false;
  }
  bool changed = false;
  if (new_alloc != nil) {
    int& count = residency_allocation_ref_counts_[(__bridge const void*)new_alloc];
    if (count == 0) {
      if (![residency_set_ containsAllocation:new_alloc]) {
        if (added_bytes != nullptr) {
          const uint64_t alloc_size = static_cast<uint64_t>([new_alloc allocatedSize]);
          *added_bytes = *added_bytes > std::numeric_limits<uint64_t>::max() - alloc_size
                             ? std::numeric_limits<uint64_t>::max()
                             : *added_bytes + alloc_size;
        }
        [residency_set_ addAllocation:new_alloc];
        changed = true;
      }
    }
    ++count;
  }
  if (old_alloc != nil) {
    auto it = residency_allocation_ref_counts_.find((__bridge const void*)old_alloc);
    bool should_remove = false;
    if (it != residency_allocation_ref_counts_.end()) {
      if (--it->second <= 0) {
        residency_allocation_ref_counts_.erase(it);
        should_remove = true;
      }
    } else {
      should_remove = true;
    }
    if (should_remove && [residency_set_ containsAllocation:old_alloc]) {
      if (removed_bytes != nullptr) {
        const uint64_t alloc_size = static_cast<uint64_t>([old_alloc allocatedSize]);
        *removed_bytes = *removed_bytes > std::numeric_limits<uint64_t>::max() - alloc_size
                             ? std::numeric_limits<uint64_t>::max()
                             : *removed_bytes + alloc_size;
      }
      [residency_set_ removeAllocation:old_alloc];
      changed = true;
    }
  }
  return changed;
}

uint64_t GpuBackendMetal::GetRecommendedMaxWorkingSetSizeLocked() const {
  if (residency_recommended_max_override_for_test_.has_value()) {
    return *residency_recommended_max_override_for_test_;
  }
  if (@available(iOS 16.0, *)) {
    return [device_->device() recommendedMaxWorkingSetSize];
  }
  // Unknown: CheckResidencyBudgetLocked() then skips the budget check. Residency sets need iOS 18
  // anyway.
  return 0;
}

uint64_t GpuBackendMetal::GetCurrentAllocatedSizeLocked() const {
  if (residency_current_allocated_override_for_test_.has_value()) {
    return *residency_current_allocated_override_for_test_;
  }
  return [device_->device() currentAllocatedSize];
}

void GpuBackendMetal::DisableResidencyForBudgetLocked() {
  residency_budget_exceeded_ = true;
  residency_runtime_enabled_ = false;
  ReleaseResidencyLocked();
  if (residency_set_ != nil) {
    [residency_set_ removeAllAllocations];
    [residency_set_ commit];
  }
  residency_allocation_ref_counts_.clear();
}

void GpuBackendMetal::ActivateResidencyLocked(bool* start_heartbeat) {
  if (residency_set_ == nil || [residency_set_ allocationCount] == 0) return;
  if (kAttachResidencySetByDefault || residency_runtime_enabled_) {
    if (command_queue_ != nil && !residency_queue_attached_) {
      // Attach the committed residency set to the command queue so weights
      // stay resident across command buffers during active execution without
      // pinning memory via requestResidency() while idle unless enabled.
      [command_queue_ addResidencySet:residency_set_];
      residency_queue_attached_ = true;
    }
  }
  if (residency_runtime_enabled_) {
    [residency_set_ requestResidency];
    if (!residency_active_) {
      residency_active_ = true;
      if (start_heartbeat != nullptr) {
        *start_heartbeat = true;
      }
    }
  }
}

bool GpuBackendMetal::CheckResidencyBudgetLocked(uint64_t candidate_set_bytes,
                                                 bool log_when_within_budget) {
  if (residency_set_ == nil) return false;
  const uint64_t recommended_max = GetRecommendedMaxWorkingSetSizeLocked();
  const uint64_t device_allocated = GetCurrentAllocatedSizeLocked();
  // Keep headroom below Metal's recommendedMaxWorkingSetSize so residency pinning does not
  // oversubscribe UMA or trigger macOS 15+ IOGPU teardown stalls on 16-24 GB Macs. Also guard
  // total device-wide allocations so multi-delegate/multimodal pipelines and large intermediate
  // buffers do not oversubscribe the working set.
  const uint64_t safe_budget = (recommended_max / 100) * kResidencySetBudgetPercent;
  if (recommended_max > 0 &&
      (candidate_set_bytes > safe_budget || device_allocated > recommended_max)) {
    // An error and not a warning, although inference goes on: without residency it can be too
    // slow to use, and tools that only show errors still have to tell their users why.
    ABSL_LOG(ERROR) << ResidencyBudgetExceededMessage(candidate_set_bytes, safe_budget,
                                                      device_allocated, recommended_max);
    DisableResidencyForBudgetLocked();
    return false;
  }
  if (log_when_within_budget && candidate_set_bytes > 0) {
    ABSL_LOG(INFO) << "Metal Residency Set committed: " << candidate_set_bytes / kBytesPerMiB
                   << " MiB (budget " << safe_budget / kBytesPerMiB
                   << " MiB, recommendedMaxWorkingSetSize=" << recommended_max / kBytesPerMiB
                   << " MiB, currentAllocatedSize=" << device_allocated / kBytesPerMiB << " MiB).";
  }
  return true;
}

void GpuBackendMetal::PopulateResidencySet(const ::ml_drift::CreateGpuModelInfo& create_info,
                                           ::ml_drift::metal::InferenceContext& metal_ctx) {
  if (residency_set_ == nil) return;
  bool start_thread = false;
  bool stop_thread = false;
  if (@available(macOS 15.0, iOS 18.0, *)) {
    @autoreleasepool {
      absl::MutexLock lock(&residency_mutex_);
      if (residency_budget_exceeded_) {
        return;
      }
      const bool in_use = residency_active_ || residency_queue_attached_;
      const uint64_t before_committed = in_use ? [residency_set_ allocatedSize] : 0;
      const uint64_t before_sum = in_use ? SumResidencyAllocationsSize(residency_set_) : 0;

      metal_ctx.AddConstantsToResidencySet(residency_set_);
      for (const auto& [id, tensor] : create_info.external_immutable_tensors) {
        auto* metal_tensor = static_cast<::ml_drift::metal::MetalSpatialTensor*>(tensor);
        if (metal_tensor != nullptr) {
          UpdateResidencyAllocationLocked(nil, metal_tensor->GetBufferHandle());
          UpdateResidencyAllocationLocked(nil, metal_tensor->GetTextureHandle());
        }
      }

      if (in_use) {
        const uint64_t after_sum = SumResidencyAllocationsSize(residency_set_);
        const uint64_t added_bytes = after_sum > before_sum ? after_sum - before_sum : 0;
        const uint64_t projected_bytes =
            before_committed > std::numeric_limits<uint64_t>::max() - added_bytes
                ? std::numeric_limits<uint64_t>::max()
                : before_committed + added_bytes;
        if (!CheckResidencyBudgetLocked(projected_bytes,
                                        /*log_when_within_budget=*/false)) {
          stop_thread = true;
        } else {
          [residency_set_ commit];
          if (!CheckResidencyBudgetLocked([residency_set_ allocatedSize],
                                          /*log_when_within_budget=*/true)) {
            stop_thread = true;
          } else {
            ActivateResidencyLocked(&start_thread);
          }
        }
      } else {
        // The set is neither resident nor attached to the command queue, so
        // commit does not pin any resources and lets Metal report the exact
        // footprint before activation.
        [residency_set_ commit];
        if (kAttachResidencySetByDefault || residency_runtime_enabled_) {
          if (!CheckResidencyBudgetLocked([residency_set_ allocatedSize],
                                          /*log_when_within_budget=*/true)) {
            stop_thread = true;
          } else {
            ActivateResidencyLocked(&start_thread);
          }
        }
      }
    }
  }
  if (start_thread) {
    StartHeartbeat();
  }
  if (stop_thread) {
    StopHeartbeat(/*force=*/false);
  }
}

void GpuBackendMetal::StartHeartbeat() {
  absl::MutexLock lock(&residency_mutex_);
  if (!residency_runtime_enabled_ || !residency_active_ || residency_budget_exceeded_) return;
  if (heartbeat_thread_.joinable()) return;
  stop_heartbeat_ = std::make_unique<absl::Notification>();
  absl::Notification* stop_notif = stop_heartbeat_.get();
  heartbeat_thread_ = std::thread([this, stop_notif]() {
    while (true) {
      if (stop_notif->WaitForNotificationWithTimeout(absl::Milliseconds(100))) {
        break;
      }
      @autoreleasepool {
        if (@available(macOS 15.0, iOS 18.0, *)) {
          absl::MutexLock lock(&residency_mutex_);
          if (residency_active_ && residency_set_ != nil && residency_runtime_enabled_) {
            [residency_set_ requestResidency];
          }
        }
      }
    }
  });
}

void GpuBackendMetal::StopHeartbeat(bool force) {
  std::thread t_to_join;
  std::unique_ptr<absl::Notification> stop_notif;
  {
    absl::MutexLock lock(&residency_mutex_);
    // Residency may have been re-enabled since the caller released `residency_mutex_`, e.g. by a
    // concurrent `SetResidencyRuntimeEnabled(true)`. The heartbeat then has to keep running.
    if (!force && residency_runtime_enabled_ && residency_active_ && !residency_budget_exceeded_) {
      return;
    }
    if (stop_heartbeat_) {
      stop_heartbeat_->Notify();
    }
    if (heartbeat_thread_.joinable()) {
      t_to_join = std::move(heartbeat_thread_);
      stop_notif = std::move(stop_heartbeat_);
    } else {
      stop_heartbeat_.reset();
    }
  }
  if (t_to_join.joinable()) {
    t_to_join.join();
  }
}

void GpuBackendMetal::ReleaseResidencyLocked() {
  if (@available(macOS 15.0, iOS 18.0, *)) {
    if (residency_queue_attached_) {
      if (command_queue_ != nil && residency_set_ != nil) {
        [command_queue_ removeResidencySet:residency_set_];
      }
      residency_queue_attached_ = false;
    }
    if (residency_active_) {
      [residency_set_ endResidency];
      residency_active_ = false;
    }
  }
}

}  // namespace litert::ml_drift
