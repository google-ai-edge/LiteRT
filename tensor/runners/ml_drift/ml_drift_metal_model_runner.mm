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

#include "third_party/odml/litert/tensor/runners/ml_drift/ml_drift_metal_model_runner.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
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
#include "third_party/odml/litert/tensor/buffer.h"
#include "third_party/odml/litert/tensor/utils/macros.h"

// Forwards every message to an `MTLCommandQueue` and reports each command
// buffer it creates to `onCreate`, so the environment can check the status of
// command buffers that helpers create and commit themselves (ML Drift's
// `InferenceContext::EncodeWithCommandQueue` and
// `MetalSpatialTensor::WriteData`).
@interface LRTTrackingCommandQueue : NSProxy
- (instancetype)initWithQueue:(id<MTLCommandQueue>)queue
                   unretained:(BOOL)unretained
                     onCreate:(void (^)(id<MTLCommandBuffer>))onCreate;
@end

@implementation LRTTrackingCommandQueue {
  id<MTLCommandQueue> _queue;
  BOOL _unretained;
  void (^_onCreate)(id<MTLCommandBuffer>);
}

- (instancetype)initWithQueue:(id<MTLCommandQueue>)queue
                   unretained:(BOOL)unretained
                     onCreate:(void (^)(id<MTLCommandBuffer>))onCreate {
  _queue = queue;
  _unretained = unretained;
  _onCreate = [onCreate copy];
  return self;
}

- (id<MTLCommandBuffer>)commandBuffer {
  id<MTLCommandBuffer> commandBuffer =
      _unretained ? [_queue commandBufferWithUnretainedReferences] : [_queue commandBuffer];
  if (commandBuffer != nil && _onCreate != nil) _onCreate(commandBuffer);
  return commandBuffer;
}

- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
  id<MTLCommandBuffer> commandBuffer = [_queue commandBufferWithUnretainedReferences];
  if (commandBuffer != nil && _onCreate != nil) _onCreate(commandBuffer);
  return commandBuffer;
}

- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor*)descriptor
    API_AVAILABLE(macos(11.0), ios(14.0)) {
  id<MTLCommandBuffer> commandBuffer = [_queue commandBufferWithDescriptor:descriptor];
  if (commandBuffer != nil && _onCreate != nil) _onCreate(commandBuffer);
  return commandBuffer;
}

// Every other message goes straight to the queue.
- (id)forwardingTargetForSelector:(SEL)selector {
  return _queue;
}

- (NSMethodSignature*)methodSignatureForSelector:(SEL)selector {
  return [(id)_queue methodSignatureForSelector:selector];
}

- (void)forwardInvocation:(NSInvocation*)invocation {
  [invocation invokeWithTarget:_queue];
}

- (BOOL)respondsToSelector:(SEL)selector {
  return [_queue respondsToSelector:selector];
}

- (BOOL)conformsToProtocol:(Protocol*)protocol {
  return [_queue conformsToProtocol:protocol];
}

@end

namespace litert::tensor {
namespace {

const char* SafeUtf8String(NSString* str, const char* fallback = "") {
  if (str == nil) return fallback;
  const char* utf8 = [str UTF8String];
  return utf8 != nullptr ? utf8 : fallback;
}

}  // namespace

MlDriftMetalEnvironment::MlDriftMetalEnvironment() {
  if (const char* env = std::getenv("LRT_METAL_TASKS_PER_ENCODER")) {
    int value = 0;
    if (absl::SimpleAtoi(env, &value) && value > 0) {
      tasks_per_encoder_ = value;
    }
  }
  if (const char* env = std::getenv("LRT_METAL_FLUSH_PERIOD")) {
    int value = 0;
    if (absl::SimpleAtoi(env, &value) && value >= 0) {
      flush_period_ = value;
    }
  }
  if (const char* env = std::getenv("LRT_METAL_DECODE_FLUSH_PERIOD")) {
    int value = 0;
    if (absl::SimpleAtoi(env, &value) && value >= 0) {
      decode_flush_period_ = value;
    }
  }
  if (const char* env = std::getenv("LRT_METAL_DECODE_TASKS_PER_ENCODER")) {
    int value = 0;
    if (absl::SimpleAtoi(env, &value) && value > 0) {
      decode_tasks_per_encoder_ = value;
    }
  }
  if (const char* env = std::getenv("LRT_METAL_UNRETAINED_CB")) {
    unretained_cb_ = std::string_view(env) != "0" && std::string_view(env) != "false";
  }
  if (const char* env = std::getenv("LRT_METAL_RESIDENCY_SET")) {
    use_residency_set_ = std::string_view(env) != "0" && std::string_view(env) != "false";
  }
  if (const char* env = std::getenv("LRT_METAL_SPIN_WAIT")) {
    spin_wait_ = std::string_view(env) != "0" && std::string_view(env) != "false";
  }
  if (const char* env = std::getenv("LRT_METAL_DIRECT_TOKEN_WRITE")) {
    direct_token_write_ = std::string_view(env) != "0" && std::string_view(env) != "false";
  }
}

MlDriftMetalEnvironment::~MlDriftMetalEnvironment() {
  @autoreleasepool {
    if (initialized()) {
      // Do not destroy resources that are still referenced by in-flight GPU
      // work.
      WaitForCompletion().IgnoreError();
    }
    if (@available(macOS 15.0, iOS 18.0, *)) {
      absl::MutexLock lock(residency_set_mutex_);
      if (residency_set_ != nil) {
        if (queue_ != nil && residency_set_attached_) {
          [queue_ removeResidencySet:(id<MTLResidencySet>)residency_set_];
        }
        residency_set_ = nil;
        residency_set_attached_ = false;
      }
    }
    open_command_buffer_ = nil;
    last_committed_command_buffer_ = nil;
    queue_ = nil;
    metal_env_.reset();
  }
}

absl::Status MlDriftMetalEnvironment::Init() {
  if (initialized()) return absl::OkStatus();
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      return absl::FailedPreconditionError(
          "The ml_drift backend needs a Metal GPU and "
          "MTLCreateSystemDefaultDevice() returned nil.");
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
      return absl::InternalError("Failed to create an MTLCommandQueue.");
    }
    metal_env_ = std::make_unique<ml_drift::metal::Environment>(device);
    gpu_info_ = metal_env_->GetInfo();
    // Paravirtualized or future Apple Metal GPUs whose device string is not yet
    // listed in `AppleInfo` (e.g., "Apple Paravirtual device" on macOS VMs)
    // default to `AppleGpu::kUnknown` / `Family::kApple1` (A7), which selects
    // legacy `kTexture2D` storage and an 8192x8192 texture cap. Promote unknown
    // Apple Metal devices to `Family::kApple6` (Bionic, `kBuffer` default
    // storage, 16384x16384 2D textures) without assuming `simdgroup_matrix`
    // (`kApple7`+, which macOS paravirtual GPUs in `MTLGPUFamilyMac2` omit).
    if (gpu_info_.IsApple() && gpu_info_.apple_info.gpu_type == ml_drift::AppleGpu::kUnknown) {
      gpu_info_.apple_info.gpu_family = ml_drift::AppleInfo::Family::kApple6;
      gpu_info_.metal_info.image2d_max_width = 16384;
      gpu_info_.metal_info.image2d_max_height = 16384;
    }
    queue_ = queue;
    if (use_residency_set_) {
      if (@available(macOS 15.0, iOS 18.0, *)) {
        MTLResidencySetDescriptor* rs_desc = [[MTLResidencySetDescriptor alloc] init];
        rs_desc.initialCapacity = 16;
        NSError* rs_err = nil;
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:rs_desc error:&rs_err];
        if (rs != nil) {
          absl::MutexLock lock(residency_set_mutex_);
          residency_set_ = rs;
        } else {
          ABSL_LOG(WARNING) << "MTLResidencySet creation failed: "
                            << SafeUtf8String([rs_err localizedDescription], "unknown");
          use_residency_set_ = false;
        }
      } else {
        use_residency_set_ = false;
      }
    }
    // `this` outlives the proxy, which only it references.
    tracking_queue_ = (id<MTLCommandQueue>)[[LRTTrackingCommandQueue alloc]
        initWithQueue:queue
           unretained:unretained_cb_ ? YES : NO
             onCreate:^(id<MTLCommandBuffer> cb) {
               tracked_command_buffers_.push_back(cb);
               if (active_step_cbs_ != nullptr) {
                 active_step_cbs_->push_back(cb);
               }
             }];
    ABSL_LOG(INFO) << "Initialized ML Drift Metal device: '"
                   << SafeUtf8String([device name], "unknown")
                   << "' (gpu_type=" << static_cast<int>(gpu_info_.apple_info.gpu_type)
                   << ", gpu_family=" << static_cast<int>(gpu_info_.apple_info.gpu_family)
                   << ", compute_units=" << gpu_info_.GetComputeUnitsCount()
                   << ", tasks_per_encoder=" << tasks_per_encoder_
                   << ", flush_period=" << flush_period_
                   << ", decode_flush_period=" << decode_flush_period()
                   << ", decode_tasks_per_encoder=" << decode_tasks_per_encoder()
                   << ", unretained_cb=" << (unretained_cb_ ? 1 : 0)
                   << ", residency_set=" << (use_residency_set_ ? 1 : 0)
                   << ", spin_wait=" << (spin_wait_ ? 1 : 0)
                   << ", direct_token_write=" << (direct_token_write_ ? 1 : 0) << ")";
  }
  return absl::OkStatus();
}

MlDriftMetalEnvironment::ScopedResidencySet::ScopedResidencySet(MlDriftMetalEnvironment* env) {
  if (env == nullptr || !env->use_residency_set() || env->device() == nil || env->queue_ == nil) {
    return;
  }
  if (@available(macOS 15.0, iOS 18.0, *)) {
    @autoreleasepool {
      MTLResidencySetDescriptor* rs_desc = [[MTLResidencySetDescriptor alloc] init];
      rs_desc.initialCapacity = 1024;
      NSError* rs_err = nil;
      id<MTLResidencySet> rs = [env->device() newResidencySetWithDescriptor:rs_desc error:&rs_err];
      if (rs != nil) {
        env_ = env;
        residency_set_ = rs;
      } else {
        ABSL_LOG(WARNING) << "Pass MTLResidencySet creation failed: "
                          << SafeUtf8String([rs_err localizedDescription], "unknown");
      }
    }
  }
}

MlDriftMetalEnvironment::ScopedResidencySet::~ScopedResidencySet() { Reset(); }

MlDriftMetalEnvironment::ScopedResidencySet::ScopedResidencySet(ScopedResidencySet&& other) noexcept
    : env_(other.env_), residency_set_(other.residency_set_), attached_(other.attached_) {
  other.env_ = nullptr;
  other.residency_set_ = nil;
  other.attached_ = false;
}

MlDriftMetalEnvironment::ScopedResidencySet& MlDriftMetalEnvironment::ScopedResidencySet::operator=(
    ScopedResidencySet&& other) noexcept {
  if (this != &other) {
    Reset();
    env_ = other.env_;
    residency_set_ = other.residency_set_;
    attached_ = other.attached_;
    other.env_ = nullptr;
    other.residency_set_ = nil;
    other.attached_ = false;
  }
  return *this;
}

void MlDriftMetalEnvironment::ScopedResidencySet::AddInferenceContextResources(
    const ml_drift::metal::InferenceContext& ctx) {
  if (residency_set_ == nil) return;
  if (@available(macOS 15.0, iOS 18.0, *)) {
    @autoreleasepool {
      id<MTLResidencySet> rs = (id<MTLResidencySet>)residency_set_;
      ctx.AddConstantsToResidencySet(rs);
      ctx.AddIntermediatesToResidencySet(rs);
      ctx.AddExternalImmutableToResidencySet(rs);
      ctx.AddExternalMutableToResidencySet(rs);
    }
  }
}

void MlDriftMetalEnvironment::ScopedResidencySet::AddBuffer(id<MTLBuffer> buffer) {
  if (residency_set_ == nil || buffer == nil) return;
  if (@available(macOS 15.0, iOS 18.0, *)) {
    @autoreleasepool {
      id<MTLResidencySet> rs = (id<MTLResidencySet>)residency_set_;
      [rs addAllocation:buffer];
    }
  }
}

void MlDriftMetalEnvironment::ScopedResidencySet::Commit() {
  if (env_ == nullptr || residency_set_ == nil || env_->queue_ == nil) return;
  if (@available(macOS 15.0, iOS 18.0, *)) {
    @autoreleasepool {
      id<MTLResidencySet> rs = (id<MTLResidencySet>)residency_set_;
      [rs commit];
      if (!attached_) {
        absl::MutexLock lock(env_->residency_set_mutex_);
        [env_->queue_ addResidencySet:rs];
        attached_ = true;
      }
    }
  }
}

void MlDriftMetalEnvironment::ScopedResidencySet::Reset() {
  if (@available(macOS 15.0, iOS 18.0, *)) {
    if (residency_set_ != nil) {
      @autoreleasepool {
        if (attached_ && env_ != nullptr && env_->queue_ != nil) {
          absl::MutexLock lock(env_->residency_set_mutex_);
          [env_->queue_ removeResidencySet:(id<MTLResidencySet>)residency_set_];
        }
        residency_set_ = nil;
      }
    }
  }
  attached_ = false;
  env_ = nullptr;
}

void MlDriftMetalEnvironment::RegisterMetalBuffer(id<MTLBuffer> buffer) {
  if (!use_residency_set_ || buffer == nil) return;
  if (@available(macOS 15.0, iOS 18.0, *)) {
    absl::MutexLock lock(residency_set_mutex_);
    if (residency_set_ == nil) return;
    @autoreleasepool {
      id<MTLResidencySet> rs = (id<MTLResidencySet>)residency_set_;
      [rs addAllocation:buffer];
    }
  }
}

void MlDriftMetalEnvironment::UnregisterMetalBuffer(id<MTLBuffer> buffer) {
  if (!use_residency_set_ || buffer == nil) return;
  if (@available(macOS 15.0, iOS 18.0, *)) {
    absl::MutexLock lock(residency_set_mutex_);
    if (residency_set_ == nil) return;
    @autoreleasepool {
      id<MTLResidencySet> rs = (id<MTLResidencySet>)residency_set_;
      [rs removeAllocation:buffer];
    }
  }
}

void MlDriftMetalEnvironment::CommitResidencySet() {
  if (!use_residency_set_ || queue_ == nil) return;
  if (@available(macOS 15.0, iOS 18.0, *)) {
    absl::MutexLock lock(residency_set_mutex_);
    if (residency_set_ == nil) return;
    @autoreleasepool {
      id<MTLResidencySet> rs = (id<MTLResidencySet>)residency_set_;
      [rs commit];
      if (!residency_set_attached_) {
        [queue_ addResidencySet:rs];
        residency_set_attached_ = true;
      }
    }
  }
}

id<MTLDevice> MlDriftMetalEnvironment::device() const {
  return metal_env_ != nullptr ? metal_env_->device() : nil;
}

const ml_drift::GpuInfo& MlDriftMetalEnvironment::GetInfo() const { return gpu_info_; }

id<MTLCommandBuffer> MlDriftMetalEnvironment::command_buffer() {
  if (open_command_buffer_ == nil) {
    @autoreleasepool {
      open_command_buffer_ =
          unretained_cb_ ? [queue_ commandBufferWithUnretainedReferences] : [queue_ commandBuffer];
      if (open_command_buffer_ != nil && active_step_cbs_ != nullptr) {
        active_step_cbs_->push_back(open_command_buffer_);
      }
    }
  }
  return open_command_buffer_;
}

void MlDriftMetalEnvironment::Flush() {
  if (open_command_buffer_ == nil) return;
  @autoreleasepool {
    [open_command_buffer_ commit];
    tracked_command_buffers_.push_back(open_command_buffer_);
    last_committed_command_buffer_ = open_command_buffer_;
    open_command_buffer_ = nil;
    CollectCompletedCommandBuffers();
  }
}

void MlDriftMetalEnvironment::NoteDirectCommits(size_t first_tracked) {
  @autoreleasepool {
    // Command buffers that the helper created but never committed (e.g. after
    // an error) would never complete: stop tracking them.
    size_t kept = first_tracked;
    for (size_t i = first_tracked; i < tracked_command_buffers_.size(); ++i) {
      id<MTLCommandBuffer> cb = tracked_command_buffers_[i];
      if (cb.status >= MTLCommandBufferStatusCommitted) {
        last_committed_command_buffer_ = cb;
        tracked_command_buffers_[kept++] = cb;
      }
    }
    tracked_command_buffers_.resize(kept);
    CollectCompletedCommandBuffers();
  }
}

void MlDriftMetalEnvironment::CollectCompletedCommandBuffers() {
  size_t kept = 0;
  for (id<MTLCommandBuffer> cb : tracked_command_buffers_) {
    const MTLCommandBufferStatus status = cb.status;
    if (status == MTLCommandBufferStatusError && first_error_.empty()) {
      NSString* description = cb.error != nil ? [cb.error localizedDescription] : @"unknown error";
      first_error_ = SafeUtf8String(description, "unknown error");
    }
    if (status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError) {
      tracked_command_buffers_[kept++] = cb;
    }
  }
  tracked_command_buffers_.resize(kept);
}

absl::Status MlDriftMetalEnvironment::ConsumeCommandBufferErrors() {
  @autoreleasepool {
    CollectCompletedCommandBuffers();
  }
  if (first_error_.empty()) return absl::OkStatus();
  std::string error;
  error.swap(first_error_);
  return absl::InternalError(absl::StrCat("Metal command buffer failed: ", error));
}

absl::Status MlDriftMetalEnvironment::WaitForCompletion() {
  Flush();
  @autoreleasepool {
    for (id<MTLCommandBuffer> cb : tracked_command_buffers_) {
      // Command buffers that were created but never committed would never
      // complete; they are dropped below.
      if (cb.status >= MTLCommandBufferStatusCommitted) {
        [cb waitUntilCompleted];
      }
    }
    absl::Status status = ConsumeCommandBufferErrors();
    tracked_command_buffers_.clear();
    last_committed_command_buffer_ = nil;
    return status;
  }
}

absl::Status MlDriftMetalInferenceContext::Profile(
    id<MTLDevice> device, ml_drift::ProfilingInfo* result) {
  @autoreleasepool {
    ml_drift::metal::InferenceContext::Profile(device, result);
  }
  return absl::OkStatus();
}

bool IsMetalLinearBufferTensor(
    const ml_drift::metal::MetalSpatialTensor& tensor) {
  const ml_drift::TensorStorageType storage_type = tensor.GetStorageType();
  if (storage_type != ml_drift::TensorStorageType::kBuffer &&
      storage_type != ml_drift::TensorStorageType::kImageBuffer) {
    return false;
  }
  id<MTLBuffer> buffer = tensor.GetBufferHandle();
  return buffer != nil && [buffer contents] != nullptr;
}

size_t MetalTensorBufferOffset(
    const ml_drift::metal::MetalSpatialTensor& tensor) {
  id<MTLBuffer> buffer = tensor.GetBufferHandle();
  if (buffer == nil || [buffer contents] == nullptr) return 0;
  return static_cast<size_t>(static_cast<const uint8_t*>(
                                 tensor.GetBufferPointer()) -
                             static_cast<const uint8_t*>([buffer contents]));
}

ml_drift::TensorStorageType MlDriftMetalBackend::GetStorageTypeForBuilder(
    const Environment& env, bool env_initialized) {
  if (!env_initialized || !env.initialized()) {
    return ml_drift::TensorStorageType::kBuffer;
  }
  return ml_drift::metal::GetFastestStorageType(env.GetInfo());
}

absl::Status MlDriftMetalBackend::InitInferenceContext(
    InferenceContext* ctx, const ml_drift::CreateGpuModelInfo& create_info,
    ml_drift::GpuModel* model, Environment* env,
    const ml_drift::ExternalTensorsInfo& external_tensors) {
  if (!env->initialized()) {
    return absl::FailedPreconditionError(
        "MlDriftMetalBackend: environment is not initialized");
  }
  ml_drift::CreateGpuModelInfo info = create_info;
  for (const auto& [id, tensor] : external_tensors.immutable_tensors) {
    info.external_immutable_tensors[id] = tensor;
  }
  for (const auto& [id, desc] : external_tensors.mutable_tensors) {
    info.external_mutable_tensors[id] = desc;
  }
  @autoreleasepool {
    return ctx->InitFromGpuModel(info, model, env->metal_env());
  }
}

absl::Status MlDriftMetalBackend::SetInputTensorFloat(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    const ml_drift::TensorFloat32& tensor) {
  Tensor* gpu_tensor = ctx->GetTensor(id);
  if (gpu_tensor == nullptr) {
    return absl::NotFoundError(absl::StrCat("No Metal tensor for id ", id));
  }
  ml_drift::TensorDescriptor desc = gpu_tensor->GetDescriptor();
  desc.UploadData(tensor);
  return UploadTensorDescriptorData(gpu_tensor, env, desc);
}

absl::Status MlDriftMetalBackend::SetInputTensorInt32(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    const ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32>&
        tensor) {
  Tensor* gpu_tensor = ctx->GetTensor(id);
  if (gpu_tensor == nullptr) {
    return absl::NotFoundError(absl::StrCat("No Metal tensor for id ", id));
  }
  ml_drift::TensorDescriptor desc = gpu_tensor->GetDescriptor();
  desc.UploadData(tensor);
  return UploadTensorDescriptorData(gpu_tensor, env, desc);
}

absl::Status MlDriftMetalBackend::GetOutputTensorFloat(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    ml_drift::TensorFloat32* tensor) {
  // The Metal read path does not synchronize with `env`'s queue.
  LRT_TENSOR_RETURN_IF_ERROR(env->WaitForCompletion());
  if (ctx->GetTensor(id) == nullptr) {
    return absl::NotFoundError(absl::StrCat("No Metal tensor for id ", id));
  }
  @autoreleasepool {
    return ctx->GetOutputTensor(id, tensor);
  }
}

absl::Status MlDriftMetalBackend::GetOutputTensorInt32(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
    ml_drift::TensorInt32* tensor) {
  LRT_TENSOR_RETURN_IF_ERROR(env->WaitForCompletion());
  if (ctx->GetTensor(id) == nullptr) {
    return absl::NotFoundError(absl::StrCat("No Metal tensor for id ", id));
  }
  @autoreleasepool {
    return ctx->GetOutputTensor(id, tensor);
  }
}

absl::Status MlDriftMetalBackend::CreateConstTensor(
    Environment* env, const ml_drift::TensorDescriptor& desc, Tensor* tensor) {
  @autoreleasepool {
    return tensor->CreateFromDescriptor(desc, env->device());
  }
}

namespace {

// Keeps a Metal buffer alive in a type-erased `std::shared_ptr<const void>`.
struct MetalBufferOwner {
  id<MTLBuffer> buffer = nil;
};

}  // namespace

absl::Status MlDriftMetalBackend::CreateConstTensorFromHostData(
    Environment* env, const ml_drift::TensorDescriptor& desc, absl::Span<const uint8_t> data,
    bool zero_copy, Tensor* tensor, std::shared_ptr<const void>* keep_alive,
    bool owns_enclosing_pages, std::shared_ptr<const void> host_owner) {
  keep_alive->reset();
  const uint64_t size = desc.GetMemorySizeInBytes();
  if (data.size() < size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Constant tensor data has ", data.size(), " bytes, expected ", size));
  }
  if (zero_copy && size > 0 && desc.GetStorageType() == ml_drift::TensorStorageType::kBuffer) {
    // `newBufferWithBytesNoCopy` needs a page-aligned pointer and length, and
    // Metal compute encoders require buffer offsets to be 256-byte aligned on
    // macOS (<= 16 bytes on iOS). Only wrap enclosing VM pages when the span is
    // already page-aligned or the caller explicitly guarantees page ownership
    // (e.g. a file `mmap`).
    constexpr uintptr_t kMetalBufferOffsetAlignment = 256;
    const int raw_page_size = getpagesize();
    const uintptr_t page_size = raw_page_size > 0 ? static_cast<uintptr_t>(raw_page_size) : 0;
    const bool page_size_pow2 = page_size > 0 && (page_size & (page_size - 1)) == 0;
    const uintptr_t address = reinterpret_cast<uintptr_t>(data.data());
    const bool offset_aligned = (address % kMetalBufferOffsetAlignment) == 0;
    const bool exact_pages =
        page_size_pow2 && (address % page_size == 0) && (size % page_size == 0);
    if (page_size_pow2 && offset_aligned && (exact_pages || owns_enclosing_pages)) {
      const uintptr_t page_start = address & ~(page_size - 1);
      const uint64_t offset = address - page_start;
      if (size <= std::numeric_limits<uint64_t>::max() - offset - page_size) {
        const uint64_t length =
            (offset + size + page_size - 1) & ~static_cast<uint64_t>(page_size - 1);
        @autoreleasepool {
          // Retain the backing mapping (`host_owner`) until Metal deallocates
          // the `MTLBuffer`, preventing use-after-`munmap` if a command buffer
          // still references the zero-copy weight buffer during teardown.
          void (^deallocator)(void*, NSUInteger) = nil;
          if (host_owner != nullptr) {
            std::shared_ptr<const void> retained_owner = host_owner;
            deallocator = ^(void* /*pointer*/, NSUInteger /*length*/) {
              (void)retained_owner;
            };
          }
          id<MTLBuffer> buffer =
              [env->device() newBufferWithBytesNoCopy:reinterpret_cast<void*>(page_start)
                                               length:length
                                              options:MTLResourceStorageModeShared
                                          deallocator:deallocator];
          if (buffer != nil) {
            ml_drift::TensorDescriptor desc_without_data;
            desc.CopyWithoutData(&desc_without_data);
            LRT_TENSOR_RETURN_IF_ERROR(ml_drift::metal::CreateTensorSharedBuffer(
                buffer, desc_without_data, tensor, offset));
            auto owner = std::make_shared<MetalBufferOwner>();
            owner->buffer = buffer;
            *keep_alive = std::move(owner);
            return absl::OkStatus();
          }
        }
      }
    }
  }
  ml_drift::TensorDescriptor desc_with_data;
  desc.CopyWithoutData(&desc_with_data);
  desc_with_data.SetData(std::vector<uint8_t>(data.begin(), data.begin() + size));
  return CreateConstTensor(env, desc_with_data, tensor);
}

absl::Status MlDriftMetalBackend::UploadTensorDescriptorData(
    Tensor* tensor, Environment* env, const ml_drift::TensorDescriptor& desc) {
  if (desc.GetData().size() < tensor->GetMemorySizeInBytes()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UploadTensorDescriptorData: descriptor holds ", desc.GetData().size(),
        " bytes, tensor needs ", tensor->GetMemorySizeInBytes()));
  }
  // `UploadDescriptorData` commits its own (blit) command buffer to the
  // queue. When `unretained_cb_` is enabled, wait for the blit to finish so
  // `UploadDescriptorData`'s temporary staging buffer stays alive until the
  // unretained command buffer completes.
  const bool wait_for_completion = env->unretained_cb();
  return env->CommitDirectlyToQueue([&](id<MTLCommandQueue> queue)
                                        -> absl::Status {
    @autoreleasepool {
      return tensor->UploadDescriptorData(desc, queue, wait_for_completion);
    }
  });
}

absl::Status MlDriftMetalBackend::TensorToDescriptor(
    Tensor* tensor, Environment* env, ml_drift::TensorDescriptor* desc) {
  LRT_TENSOR_RETURN_IF_ERROR(env->WaitForCompletion());
  @autoreleasepool {
    return tensor->ToDescriptor(desc, env->device());
  }
}

absl::Status MlDriftMetalBackend::AddToQueue(InferenceContext* ctx,
                                             Environment* env) {
  if (!env->initialized()) {
    return absl::FailedPreconditionError(
        "MlDriftMetalBackend: environment is not initialized");
  }
  const int flush_period = env->active_flush_period();
  if (flush_period > 0) {
    return env->CommitDirectlyToQueue([&](id<MTLCommandQueue> queue) -> absl::Status {
      @autoreleasepool {
        ctx->EncodeWithCommandQueue(queue, flush_period);
      }
      return absl::OkStatus();
    });
  }
  @autoreleasepool {
    ctx->EncodeWithCommandBuffer(env->command_buffer(), env->active_tasks_per_encoder());
  }
  return absl::OkStatus();
}

absl::Status MlDriftMetalBackend::CopyBufferToTensor(InferenceContext* ctx,
                                                     Environment* env,
                                                     ml_drift::ValueId id,
                                                     Buffer* generic_buffer) {
  return absl::UnimplementedError(
      "MlDriftMetalBackend::CopyBufferToTensor is not implemented");
}

absl::StatusOr<std::unique_ptr<Buffer>> MlDriftMetalBackend::CreateInputBuffer(
    InferenceContext* ctx, Environment* env, ml_drift::ValueId id) {
  return absl::UnimplementedError(
      "MlDriftMetalBackend::CreateInputBuffer is not implemented");
}

absl::Status MlDriftMetalBackend::CopyTensorToBuffer(InferenceContext* ctx,
                                                     Environment* env,
                                                     ml_drift::ValueId id,
                                                     Buffer* generic_buffer) {
  return absl::UnimplementedError(
      "MlDriftMetalBackend::CopyTensorToBuffer is not implemented");
}

absl::StatusOr<std::shared_ptr<Buffer>>
MlDriftMetalBackend::CreateOutputBuffer(InferenceContext* ctx, Environment* env,
                                        ml_drift::ValueId id) {
  return absl::UnimplementedError(
      "MlDriftMetalBackend::CreateOutputBuffer is not implemented");
}

}  // namespace litert::tensor
