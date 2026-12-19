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

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <XCTest/XCTest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift/metal/metal_device.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/gpu_backend_metal.h"

namespace litert::ml_drift {

class GpuBackendMetalResidencyTestPeer {
 public:
  API_AVAILABLE(macos(15.0), ios(18.0))
  static void SetResidencySet(GpuBackendMetal* backend, id<MTLResidencySet> residency_set) {
    absl::MutexLock lock(&backend->residency_mutex_);
    backend->residency_set_ = residency_set;
  }

  static void SetBudgetOverrides(GpuBackendMetal* backend,
                                 std::optional<uint64_t> recommended_max,
                                 std::optional<uint64_t> current_allocated) {
    absl::MutexLock lock(&backend->residency_mutex_);
    backend->residency_recommended_max_override_for_test_ = recommended_max;
    backend->residency_current_allocated_override_for_test_ = current_allocated;
  }

  static void Populate(GpuBackendMetal* backend,
                       const ::ml_drift::CreateGpuModelInfo& create_info,
                       ::ml_drift::metal::InferenceContext& metal_ctx) {
    backend->PopulateResidencySet(create_info, metal_ctx);
  }

  static bool IsActive(GpuBackendMetal* backend) {
    absl::MutexLock lock(&backend->residency_mutex_);
    return backend->residency_active_;
  }

  static bool IsQueueAttached(GpuBackendMetal* backend) {
    absl::MutexLock lock(&backend->residency_mutex_);
    return backend->residency_queue_attached_;
  }

  static bool IsRuntimeEnabled(GpuBackendMetal* backend) {
    absl::MutexLock lock(&backend->residency_mutex_);
    return backend->residency_runtime_enabled_;
  }

  static bool IsBudgetExceeded(GpuBackendMetal* backend) {
    absl::MutexLock lock(&backend->residency_mutex_);
    return backend->residency_budget_exceeded_;
  }

  static bool IsHeartbeatRunning(GpuBackendMetal* backend) {
    absl::MutexLock lock(&backend->residency_mutex_);
    return backend->heartbeat_thread_.joinable();
  }

  static void StopHeartbeat(GpuBackendMetal* backend) {
    backend->StopHeartbeat(/*force=*/false);
  }

  static size_t RefCountSize(GpuBackendMetal* backend) {
    absl::MutexLock lock(&backend->residency_mutex_);
    return backend->residency_allocation_ref_counts_.size();
  }
};

}  // namespace litert::ml_drift

using ::litert::ml_drift::GpuBackendMetal;
using ::litert::ml_drift::GpuBackendMetalResidencyTestPeer;

API_AVAILABLE(macos(15.0), ios(18.0))
@interface FakeMTLResidencySet : NSObject <MTLResidencySet>
@property(nonatomic, readonly) int commitCount;
@property(nonatomic, readonly) int requestResidencyCount;
@property(nonatomic, readonly) int endResidencyCount;
@property(nonatomic, readonly) BOOL isResident;
@property(nonatomic, readonly) uint64_t maxCommittedSize;
@property(nonatomic, readonly) uint64_t maxResidentCommittedSize;
- (instancetype)initWithDevice:(id<MTLDevice>)device;
@end

@implementation FakeMTLResidencySet {
  id<MTLDevice> _device;
  NSString* _label;
  NSMutableSet<id<MTLAllocation>>* _allocations;
  uint64_t _allocatedSize;
  int _commitCount;
  int _requestResidencyCount;
  int _endResidencyCount;
  BOOL _isResident;
  uint64_t _maxCommittedSize;
  uint64_t _maxResidentCommittedSize;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
  self = [super init];
  if (self) {
    _device = device;
    _label = @"FakeMTLResidencySet";
    _allocations = [NSMutableSet set];
  }
  return self;
}

- (int)commitCount {
  @synchronized(self) {
    return _commitCount;
  }
}

- (int)requestResidencyCount {
  @synchronized(self) {
    return _requestResidencyCount;
  }
}

- (int)endResidencyCount {
  @synchronized(self) {
    return _endResidencyCount;
  }
}

- (BOOL)isResident {
  @synchronized(self) {
    return _isResident;
  }
}

- (uint64_t)maxCommittedSize {
  @synchronized(self) {
    return _maxCommittedSize;
  }
}

- (uint64_t)maxResidentCommittedSize {
  @synchronized(self) {
    return _maxResidentCommittedSize;
  }
}

- (id<MTLDevice>)device {
  return _device;
}

- (NSString*)label {
  return _label;
}

- (uint64_t)allocatedSize {
  @synchronized(self) {
    return _allocatedSize;
  }
}

- (void)requestResidency {
  @synchronized(self) {
    _isResident = YES;
    ++_requestResidencyCount;
    _maxResidentCommittedSize = std::max(_maxResidentCommittedSize, _allocatedSize);
  }
}

- (void)endResidency {
  @synchronized(self) {
    _isResident = NO;
    ++_endResidencyCount;
  }
}

- (void)addAllocation:(id<MTLAllocation>)allocation {
  @synchronized(self) {
    if (allocation != nil) {
      [_allocations addObject:allocation];
    }
  }
}

- (void)addAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                 count:(NSUInteger)count {
  @synchronized(self) {
    for (NSUInteger i = 0; i < count; ++i) {
      if (allocations[i] != nil) {
        [_allocations addObject:allocations[i]];
      }
    }
  }
}

- (void)removeAllocation:(id<MTLAllocation>)allocation {
  @synchronized(self) {
    if (allocation != nil) {
      [_allocations removeObject:allocation];
    }
  }
}

- (void)removeAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                    count:(NSUInteger)count {
  @synchronized(self) {
    for (NSUInteger i = 0; i < count; ++i) {
      if (allocations[i] != nil) {
        [_allocations removeObject:allocations[i]];
      }
    }
  }
}

- (void)removeAllAllocations {
  @synchronized(self) {
    [_allocations removeAllObjects];
  }
}

- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation {
  @synchronized(self) {
    return anAllocation != nil && [_allocations containsObject:anAllocation];
  }
}

- (NSArray<id<MTLAllocation>>*)allAllocations {
  @synchronized(self) {
    return [_allocations allObjects];
  }
}

- (NSUInteger)allocationCount {
  @synchronized(self) {
    return [_allocations count];
  }
}

- (void)commit {
  @synchronized(self) {
    uint64_t total = 0;
    for (id<MTLAllocation> alloc in _allocations) {
      total += static_cast<uint64_t>([alloc allocatedSize]);
    }
    _allocatedSize = total;
    ++_commitCount;
    _maxCommittedSize = std::max(_maxCommittedSize, _allocatedSize);
    if (_isResident) {
      _maxResidentCommittedSize = std::max(_maxResidentCommittedSize, _allocatedSize);
    }
  }
}

@end

// Proxy around a real MTLCommandQueue that intercepts residency set attachment
// calls so tests can verify queue attachment on paravirtual Metal devices where
// MTLResidencySet is unsupported.
@interface RecordingCommandQueueProxy : NSProxy
@property(nonatomic, readonly) int addResidencySetCount;
@property(nonatomic, readonly) int removeResidencySetCount;
@property(nonatomic, readonly) NSUInteger attachedCount;
- (instancetype)initWithTarget:(id<MTLCommandQueue>)target;
- (BOOL)isAttached:(id)residencySet;
@end

@implementation RecordingCommandQueueProxy {
  id<MTLCommandQueue> _target;
  NSMutableSet* _attached;
}

- (instancetype)initWithTarget:(id<MTLCommandQueue>)target {
  _target = target;
  _attached = [NSMutableSet set];
  return self;
}

- (void)addResidencySet:(id)residencySet {
  ++_addResidencySetCount;
  if (residencySet != nil) {
    [_attached addObject:residencySet];
  }
}

- (void)removeResidencySet:(id)residencySet {
  ++_removeResidencySetCount;
  if (residencySet != nil) {
    [_attached removeObject:residencySet];
  }
}

- (NSUInteger)attachedCount {
  return [_attached count];
}

- (BOOL)isAttached:(id)residencySet {
  return residencySet != nil && [_attached containsObject:residencySet];
}

- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
  return [(NSObject*)_target methodSignatureForSelector:sel];
}

- (void)forwardInvocation:(NSInvocation*)invocation {
  [invocation invokeWithTarget:_target];
}

@end

@interface GpuBackendMetalResidencyTest : XCTestCase
@end

@implementation GpuBackendMetalResidencyTest {
  id<MTLDevice> _device;
  id<MTLCommandQueue> _commandQueue;
  std::unique_ptr<::ml_drift::metal::MetalDevice> _metalDevice;
}

- (void)setUp {
  [super setUp];
  _device = MTLCreateSystemDefaultDevice();
  if (!_device) {
    XCTSkip(@"Metal is not supported on this device");
    return;
  }
  _commandQueue = [_device newCommandQueue];
  _metalDevice = std::make_unique<::ml_drift::metal::MetalDevice>(_device);
}

- (void)tearDown {
  _metalDevice.reset();
  _commandQueue = nil;
  _device = nil;
  [super tearDown];
}

- (std::unique_ptr<::ml_drift::metal::MetalSpatialTensor>)makeBufferTensorWithBytes:(size_t)bytes
                                                                          outBuffer:
                                                                              (id<MTLBuffer>*)out {
  id<MTLBuffer> buffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  XCTAssertNotNil(buffer);
  if (out != nullptr) {
    *out = buffer;
  }
  const int num_floats = static_cast<int>(bytes / sizeof(float));
  ::ml_drift::TensorDescriptor desc = ::ml_drift::CreateBhwcTensorDescriptor(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::BHWC(1, 1, 1, num_floats));
  auto tensor = std::make_unique<::ml_drift::metal::MetalSpatialTensor>();
  absl::Status status = ::ml_drift::metal::CreateTensorSharedBuffer(buffer, desc, tensor.get());
  XCTAssertTrue(status.ok());
  return tensor;
}

- (void)testDefaultPopulateWithinBudgetAttachesQueueWithoutPinning {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/false);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 16 * kOneMiB, 2 * kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);

    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertTrue([queueProxy isAttached:fakeSet]);
    XCTAssertEqual(queueProxy.addResidencySetCount, 1);
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertEqual(fakeSet.requestResidencyCount, 0);
    XCTAssertTrue([fakeSet containsAllocation:weight_buf]);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testEnableResidencyOptionDefersActivationUntilPopulate {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/true);

    // Constructor must defer attachment, requestResidency, and heartbeat until
    // PopulateResidencySet verifies budget.
    XCTAssertEqual(queueProxy.addResidencySetCount, 0);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsRuntimeEnabled(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));

    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 16 * kOneMiB, 2 * kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);

    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertTrue([queueProxy isAttached:fakeSet]);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertGreaterThanOrEqual(fakeSet.requestResidencyCount, 1);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testStaleStopKeepsHeartbeatOfActiveResidency {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/true);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 16 * kOneMiB, 2 * kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));

    // A stop requested by a `SetResidencyRuntimeEnabled(false)` that a later
    // `SetResidencyRuntimeEnabled(true)` overtook keeps the heartbeat running. The destructor still
    // stops it.
    GpuBackendMetalResidencyTestPeer::StopHeartbeat(&backend);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testOverBudgetPopulateNeverActivatesAndIgnoresLaterEnable {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/true);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    // 90% of 1 MiB < 1 MiB, so populating a 1 MiB buffer exceeds safe_budget.
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, kOneMiB, kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);

    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsRuntimeEnabled(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
    XCTAssertEqual(queueProxy.addResidencySetCount, 0);
    XCTAssertEqual(fakeSet.requestResidencyCount, 0);
    XCTAssertEqual(fakeSet.maxResidentCommittedSize, 0ULL);
    XCTAssertEqual([fakeSet allocationCount], 0u);
    XCTAssertEqual(GpuBackendMetalResidencyTestPeer::RefCountSize(&backend), 0u);

    // Subsequent runtime enable requests must remain ignored.
    backend.SetResidencyRuntimeEnabled(true);
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsRuntimeEnabled(&backend));
    XCTAssertEqual(fakeSet.requestResidencyCount, 0);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testDeviceCurrentAllocatedSizeExceedsRecommendedMaxDisablesResidency {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/false);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    // Per-set budget (90 MiB) is well above the 1 MiB buffer, but device-wide
    // currentAllocatedSize (101 MiB) exceeds recommendedMaxWorkingSetSize (100 MiB).
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 100 * kOneMiB, 101 * kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);

    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertEqual(queueProxy.addResidencySetCount, 0);
    XCTAssertEqual([fakeSet allocationCount], 0u);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

// A model whose weights take between 85% and 90% of the recommended working set, as the weights of
// a 10 GiB LLM do on a 16 GB Mac, keeps its residency set.
- (void)testSetUnderNinetyPercentOfRecommendedMaxIsAttached {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/false);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    // The set limit is 14.4 MiB, 90% of 16 MiB: the 14 MiB buffer (87.5%) is within it, and the
    // device-wide 15 MiB are within the 16 MiB.
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 16 * kOneMiB, 15 * kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:14 * kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);

    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertTrue([queueProxy isAttached:fakeSet]);
    XCTAssertTrue([fakeSet containsAllocation:weight_buf]);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testSetOverNinetyPercentOfRecommendedMaxDisablesResidency {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/false);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    // The set limit is 14.4 MiB, 90% of 16 MiB: the 15 MiB buffer is over it, although the
    // device-wide 15 MiB are within the 16 MiB.
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 16 * kOneMiB, 15 * kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:15 * kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);

    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertEqual(queueProxy.addResidencySetCount, 0);
    XCTAssertEqual([fakeSet allocationCount], 0u);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testOverBudgetBindOnActiveSetDisablesBeforeCommit {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/true);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    // 90% of 2 MiB is 1.8 MiB: initial 1 MiB populate fits, adding a second 1 MiB
    // bound buffer pushes projected size to 2 MiB > 1.8 MiB and must reject
    // before committing the over-budget set.
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 2 * kOneMiB, kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertEqual(fakeSet.allocatedSize, kOneMiB);

    id<MTLBuffer> kv_buf = [_device newBufferWithLength:kOneMiB
                                                options:MTLResourceStorageModeShared];
    XCTAssertNotNil(kv_buf);
    backend.UpdateResidencyForBinding(nil, kv_buf, nil, nil);

    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
    XCTAssertEqual(queueProxy.attachedCount, 0u);
    XCTAssertEqual(fakeSet.allocatedSize, 0ULL);
    XCTAssertEqual([fakeSet allocationCount], 0u);
    // The 2 MiB combined set must never have been committed.
    XCTAssertEqual(fakeSet.maxCommittedSize, kOneMiB);
    XCTAssertEqual(fakeSet.maxResidentCommittedSize, kOneMiB);
    XCTAssertEqual(GpuBackendMetalResidencyTestPeer::RefCountSize(&backend), 0u);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testSecondPopulateOverBudgetDisablesBeforeCommit {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/true);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    // 90% of 2 MiB is 1.8 MiB: first 1 MiB subgraph fits, second 1 MiB subgraph
    // pushes projected size to 2 MiB > 1.8 MiB and disables residency before commit.
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 2 * kOneMiB, kOneMiB);

    id<MTLBuffer> weight_buf1 = nil;
    auto weight_tensor1 = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf1];
    ::ml_drift::CreateGpuModelInfo create_info1;
    create_info1.external_immutable_tensors[0] = weight_tensor1.get();
    ::ml_drift::metal::InferenceContext metal_ctx1;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info1, metal_ctx1);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));

    id<MTLBuffer> weight_buf2 = nil;
    auto weight_tensor2 = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf2];
    ::ml_drift::CreateGpuModelInfo create_info2;
    create_info2.external_immutable_tensors[1] = weight_tensor2.get();
    ::ml_drift::metal::InferenceContext metal_ctx2;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info2, metal_ctx2);

    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsBudgetExceeded(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
    XCTAssertEqual(queueProxy.attachedCount, 0u);
    XCTAssertEqual([fakeSet allocationCount], 0u);
    XCTAssertEqual(fakeSet.maxCommittedSize, kOneMiB);
    XCTAssertEqual(fakeSet.maxResidentCommittedSize, kOneMiB);
    XCTAssertEqual(GpuBackendMetalResidencyTestPeer::RefCountSize(&backend), 0u);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

- (void)testRuntimeToggleOffAndOnKeepsQueueAttachedAndTracksBindings {
  if (@available(macOS 15.0, *)) {
    RecordingCommandQueueProxy* queueProxy =
        [[RecordingCommandQueueProxy alloc] initWithTarget:_commandQueue];
    GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive,
                            (id<MTLCommandQueue>)queueProxy, /*enable_residency_set=*/true);
    FakeMTLResidencySet* fakeSet = [[FakeMTLResidencySet alloc] initWithDevice:_device];
    GpuBackendMetalResidencyTestPeer::SetResidencySet(&backend, fakeSet);

    constexpr uint64_t kOneMiB = 1024ULL * 1024ULL;
    GpuBackendMetalResidencyTestPeer::SetBudgetOverrides(&backend, 32 * kOneMiB, 4 * kOneMiB);

    id<MTLBuffer> weight_buf = nil;
    auto weight_tensor = [self makeBufferTensorWithBytes:kOneMiB outBuffer:&weight_buf];
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.external_immutable_tensors[0] = weight_tensor.get();
    ::ml_drift::metal::InferenceContext metal_ctx;

    GpuBackendMetalResidencyTestPeer::Populate(&backend, create_info, metal_ctx);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));

    id<MTLBuffer> buf_a = [_device newBufferWithLength:kOneMiB
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_b = [_device newBufferWithLength:kOneMiB
                                               options:MTLResourceStorageModeShared];
    XCTAssertNotNil(buf_a);
    XCTAssertNotNil(buf_b);

    backend.UpdateResidencyForBinding(nil, buf_a, nil, nil);
    XCTAssertTrue([fakeSet containsAllocation:buf_a]);

    // Toggling off ends persistent residency on macOS while keeping queue attachment.
    backend.SetResidencyRuntimeEnabled(false);
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertFalse(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertTrue([queueProxy isAttached:fakeSet]);
    XCTAssertFalse(fakeSet.isResident);

    // Binding updates while runtime residency is disabled stay in sync.
    backend.UpdateResidencyForBinding(buf_a, buf_b, nil, nil);
    XCTAssertFalse([fakeSet containsAllocation:buf_a]);
    XCTAssertTrue([fakeSet containsAllocation:buf_b]);

    // Toggling back on resumes persistent residency with the updated set.
    backend.SetResidencyRuntimeEnabled(true);
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsActive(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsHeartbeatRunning(&backend));
    XCTAssertTrue(GpuBackendMetalResidencyTestPeer::IsQueueAttached(&backend));
    XCTAssertTrue(fakeSet.isResident);
    XCTAssertFalse([fakeSet containsAllocation:buf_a]);
    XCTAssertTrue([fakeSet containsAllocation:buf_b]);
  } else {
    XCTSkip(@"Requires macOS 15.0+");
  }
}

@end
