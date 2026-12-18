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

#import <Metal/Metal.h>
#import <XCTest/XCTest.h>

#include <malloc/malloc.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "ml_drift_delegate/delegate/buffer_handler_metal.h"
#include "ml_drift_delegate/delegate/custom_event_metal.h"
#include "ml_drift_delegate/delegate/kv_cache_metal.h"

@interface BufferHandlerMetalTest : XCTestCase
@end

@implementation BufferHandlerMetalTest {
  id<MTLDevice> _device;
  id<MTLCommandQueue> _commandQueue;
  LiteRtEnvironment _environment;
}

- (void)setUp {
  [super setUp];
  _device = MTLCreateSystemDefaultDevice();
  if (!_device) {
    XCTSkip(@"Metal is not supported on this device");
    return;
  }
  _commandQueue = [_device newCommandQueue];

  LiteRtEnvOption options[2] = {};
  options[0].tag = kLiteRtEnvOptionTagMetalDevice;
  options[0].value.type = kLiteRtAnyTypeVoidPtr;
  options[0].value.ptr_value = (__bridge void*)_device;
  options[1].tag = kLiteRtEnvOptionTagMetalCommandQueue;
  options[1].value.type = kLiteRtAnyTypeVoidPtr;
  options[1].value.ptr_value = (__bridge void*)_commandQueue;

  LiteRtStatus status = LiteRtCreateEnvironment(2, options, &_environment);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)tearDown {
  if (_environment) {
    LiteRtDestroyEnvironment(_environment);
  }
  [super tearDown];
}

- (void)testCreateMetalMemory {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 2;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.dimensions[1] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(memoryInfo != nullptr);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testCreateMetalMemoryRequiresCommandQueue {
  XCTAssertNotNil(_device, @"Metal device should be initialized in setUp");

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  // Passing nullptr for queue_id should return an invalid argument error.
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, nullptr, &tensorType,
                              kLiteRtTensorBufferTypeMetalBufferPacked, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusErrorInvalidArgument);
  XCTAssertTrue(memoryInfo == nullptr);
}

- (void)testImportMetalMemoryRequiresCommandQueue {
  XCTAssertNotNil(_device, @"Metal device should be initialized in setUp");

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  id<MTLBuffer> buffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  HwMemoryInfoPtr memoryInfo = nullptr;

  // Passing nullptr for queue_id should return an invalid argument error.
  LiteRtStatus status = LiteRtImportMetalMemory((__bridge void*)_device, nullptr, &tensorType,
                                                kLiteRtTensorBufferTypeMetalBuffer,
                                                (__bridge void*)buffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusErrorInvalidArgument);
  XCTAssertTrue(memoryInfo == nullptr);
}

- (void)testCustomEventMetalSignalingAndTimeout {
  XCTAssertNotNil(_device, @"Metal device should be initialized in setUp");
  XCTAssertNotNil(_commandQueue, @"Metal command queue should be initialized in setUp");

  auto event = std::make_unique<litert::ml_drift::CustomEventMetal>(_device);
  XCTAssertEqual(event->IsSignaled(event.get()), 1);

  id<MTLCommandBuffer> commandBuffer = [_commandQueue commandBuffer];
  event->EncodeSignal(commandBuffer);
  // Before commit, event must not be reported as signaled.
  XCTAssertEqual(event->IsSignaled(event.get()), 0);

  // Wait with 0ms timeout on unsignaled event should return without clearing requirement.
  event->Wait(event.get(), /*timeout_in_ms=*/0);
  XCTAssertEqual(event->IsSignaled(event.get()), 0);

  [commandBuffer commit];
  [commandBuffer waitUntilCompleted];

  // Now wait should observe the signaled value and reset requirement.
  event->Wait(event.get(), /*timeout_in_ms=*/1000);
  XCTAssertEqual(event->IsSignaled(event.get()), 1);

  // Verify indefinite wait (-1) after signaling.
  id<MTLCommandBuffer> commandBuffer2 = [_commandQueue commandBuffer];
  event->EncodeSignal(commandBuffer2);
  XCTAssertEqual(event->IsSignaled(event.get()), 0);
  [commandBuffer2 commit];
  [commandBuffer2 waitUntilCompleted];
  event->Wait(event.get(), /*timeout_in_ms=*/-1);
  XCTAssertEqual(event->IsSignaled(event.get()), 1);
}

- (void)testCustomEventMetalEncodeWaitOrdersCommandBuffers {
  XCTAssertNotNil(_device, @"Metal device should be initialized in setUp");
  XCTAssertNotNil(_commandQueue, @"Metal command queue should be initialized in setUp");

  constexpr NSUInteger kBufferSize = 64 * 1024 * 1024;
  constexpr NSUInteger kResultSize = 16;
  constexpr uint8_t kFillValue = 0xAB;
  id<MTLBuffer> buffer = [_device newBufferWithLength:kBufferSize
                                              options:MTLResourceStorageModePrivate];
  id<MTLBuffer> result = [_device newBufferWithLength:kResultSize
                                              options:MTLResourceStorageModeShared];
  std::memset([result contents], 0, kResultSize);
  auto event = std::make_unique<litert::ml_drift::CustomEventMetal>(_device);

  // The producer fills the buffer on one queue and signals the event.
  id<MTLCommandBuffer> producer = [_commandQueue commandBuffer];
  id<MTLBlitCommandEncoder> fill = [producer blitCommandEncoder];
  [fill fillBuffer:buffer range:NSMakeRange(0, kBufferSize) value:kFillValue];
  [fill endEncoding];
  event->EncodeSignal(producer);
  [producer commit];

  // The consumer on another queue waits for the event before reading the end of the buffer.
  id<MTLCommandQueue> other_queue = [_device newCommandQueue];
  id<MTLCommandBuffer> consumer = [other_queue commandBuffer];
  event->EncodeWait(consumer);
  id<MTLBlitCommandEncoder> copy = [consumer blitCommandEncoder];
  [copy copyFromBuffer:buffer
           sourceOffset:kBufferSize - kResultSize
               toBuffer:result
      destinationOffset:0
                   size:kResultSize];
  [copy endEncoding];
  [consumer commit];
  [consumer waitUntilCompleted];

  XCTAssertEqual(consumer.status, MTLCommandBufferStatusCompleted);
  const uint8_t* data = static_cast<const uint8_t*>([result contents]);
  for (NSUInteger i = 0; i < kResultSize; ++i) {
    XCTAssertEqual(data[i], kFillValue);
  }
  event->Wait(event.get(), /*timeout_in_ms=*/-1);
  XCTAssertEqual(event->IsSignaled(event.get()), 1);
}

- (void)testLockUnlockMetalMemory {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory != nullptr);

  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = (float)i;
  }

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Read back.
  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory != nullptr);
  floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqualWithAccuracy(floatMemory[i], (float)i, 0.0001);
  }

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testDoubleLockMetalMemoryShouldFail {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  void* hostMemory1 = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory1);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory1 != nullptr);

  // Try to lock again.
  void* hostMemory2 = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory2);
  XCTAssertNotEqual(status, kLiteRtStatusOk);

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testDoubleUnlockMetalMemoryShouldFail {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Try to unlock without locking first.
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertNotEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testImportMetalMemory {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;
  size_t bytes = 4 * sizeof(float);

  id<MTLBuffer> buffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status = LiteRtImportMetalMemory(
      (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
      kLiteRtTensorBufferTypeMetalBuffer, (__bridge void*)buffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(memoryInfo != nullptr);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testClearMetalMemoryBuffer {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Write some data.
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = (float)(i + 1);
  }
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Clear memory.
  status = LiteRtClearMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Read back and verify it is zero.
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(floatMemory[i], 0.0f);
  }
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

// Commits a command buffer on `_commandQueue` that waits for the returned event
// and then fills `buffer` with 0x3F bytes. GPU writes to a tracked buffer run in
// commit order, so a clear of `buffer` committed after it stays pending until
// the event is signaled.
- (id<MTLSharedEvent>)holdQueueBeforeFillingBuffer:(id<MTLBuffer>)buffer {
  id<MTLSharedEvent> gate = [_device newSharedEvent];
  id<MTLCommandBuffer> held = [_commandQueue commandBuffer];
  [held encodeWaitForEvent:gate value:1];
  id<MTLBlitCommandEncoder> fill = [held blitCommandEncoder];
  [fill fillBuffer:buffer range:NSMakeRange(0, buffer.length) value:0x3F];
  [fill endEncoding];
  [held commit];
  return gate;
}

// Signals `gate` from another thread after `milliseconds`, so that a call on
// this thread that waits for the held work returns.
- (void)signal:(id<MTLSharedEvent>)gate afterMilliseconds:(int64_t)milliseconds {
  dispatch_after(dispatch_time(DISPATCH_TIME_NOW, milliseconds * (int64_t)NSEC_PER_MSEC),
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                   gate.signaledValue = 1;
                 });
}

// Creates a float32 Metal buffer of `count` values (a multiple of 4) holding
// `value`. The shape {1, 1, 1, count} keeps the GPU layout equal to the host
// layout, so a GPU copy of the buffer can be compared value by value.
- (HwMemoryInfoPtr)createFloatBufferOfCount:(int)count value:(float)value {
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = 1;
  tensorType.layout.dimensions[3] = count;
  tensorType.layout.has_strides = false;

  const size_t bytes = count * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  std::fill_n(static_cast<float*>(hostMemory), count, value);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  return memoryInfo;
}

// LiteRtClearMetalMemory() returns before the GPU runs the clear of a tensor it
// created, and GPU work committed after it on the same queue sees the zeros.
- (void)testClearMetalMemoryDoesNotWaitAndOrdersLaterGpuWork {
  if (!_device) return;

  constexpr int kCount = 1024 * 1024;
  HwMemoryInfoPtr memoryInfo = [self createFloatBufferOfCount:kCount value:1.0f];
  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
  XCTAssertNotNil(buffer);

  id<MTLSharedEvent> gate = [self holdQueueBeforeFillingBuffer:buffer];
  // The timer releases the held work only if the clear waits for the GPU.
  [self signal:gate afterMilliseconds:500];
  LiteRtStatus status = LiteRtClearMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  // The held fill has not run yet, so the clear did not wait for the GPU.
  XCTAssertEqual(gate.signaledValue, (uint64_t)0);
  gate.signaledValue = 1;

  id<MTLBuffer> copy = [self gpuCopyOfBuffer:buffer bytes:kCount * sizeof(float)];
  const float* copied = (const float*)[copy contents];
  int nonzero = 0;
  for (int i = 0; i < kCount; ++i) {
    nonzero += copied[i] != 0.0f;
  }
  XCTAssertEqual(nonzero, 0);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

// LiteRtLockMetalMemory() waits for a clear that is still pending, so the host
// reads the zeros.
- (void)testLockMetalMemoryWaitsForPendingClear {
  if (!_device) return;

  constexpr int kCount = 1024 * 1024;
  HwMemoryInfoPtr memoryInfo = [self createFloatBufferOfCount:kCount value:1.0f];
  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
  XCTAssertNotNil(buffer);

  id<MTLSharedEvent> gate = [self holdQueueBeforeFillingBuffer:buffer];
  [self signal:gate afterMilliseconds:200];
  LiteRtStatus status = LiteRtClearMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  const float* floatMemory = (const float*)hostMemory;
  int nonzero = 0;
  for (int i = 0; i < kCount; ++i) {
    nonzero += floatMemory[i] != 0.0f;
  }
  XCTAssertEqual(nonzero, 0);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

// LiteRtUnlockMetalMemory() waits for a clear committed while the memory was
// write-locked, so the clear does not overwrite the host data written under
// that lock.
- (void)testUnlockMetalMemoryWaitsForPendingClear {
  if (!_device) return;

  constexpr int kCount = 1024 * 1024;
  HwMemoryInfoPtr memoryInfo = [self createFloatBufferOfCount:kCount value:1.0f];
  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
  XCTAssertNotNil(buffer);

  void* hostMemory = nullptr;
  LiteRtStatus status =
      LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  std::fill_n(static_cast<float*>(hostMemory), kCount, 2.0f);

  id<MTLSharedEvent> gate = [self holdQueueBeforeFillingBuffer:buffer];
  [self signal:gate afterMilliseconds:200];
  status = LiteRtClearMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  id<MTLBuffer> copy = [self gpuCopyOfBuffer:buffer bytes:kCount * sizeof(float)];
  const float* copied = (const float*)[copy contents];
  int wrong = 0;
  for (int i = 0; i < kCount; ++i) {
    wrong += copied[i] != 2.0f;
  }
  XCTAssertEqual(wrong, 0);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

// LiteRtClearMetalMemory() waits while a lock exposes the shared buffer's own
// memory to the host, so host writes made after the clear returns are kept.
- (void)testClearMetalMemoryWaitsWhileDirectlyLocked {
  if (!_device) return;

  constexpr int kCount = 1024 * 1024;
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = kCount / 4;
  tensorType.layout.dimensions[3] = 4;
  tensorType.layout.has_strides = false;

  const size_t bytes = kCount * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBufferPacked, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
  XCTAssertNotNil(buffer);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  // The lock hands out the buffer's own memory, not a host copy.
  XCTAssertEqual(hostMemory, [buffer contents]);

  id<MTLSharedEvent> gate = [self holdQueueBeforeFillingBuffer:buffer];
  [self signal:gate afterMilliseconds:200];
  status = LiteRtClearMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  std::fill_n(static_cast<float*>(hostMemory), kCount, 2.0f);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  id<MTLBuffer> copy = [self gpuCopyOfBuffer:buffer bytes:bytes];
  const float* copied = (const float*)[copy contents];
  int wrong = 0;
  for (int i = 0; i < kCount; ++i) {
    wrong += copied[i] != 2.0f;
  }
  XCTAssertEqual(wrong, 0);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

// The memory can be destroyed while its clear may still be running.
- (void)testDestroyMetalMemoryRightAfterClear {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 1024 * 1024;
  tensorType.layout.has_strides = false;

  size_t bytes = 1024 * 1024 * sizeof(float);
  for (int round = 0; round < 8; ++round) {
    HwMemoryInfoPtr memoryInfo = nullptr;
    LiteRtStatus status =
        LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                                kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
    XCTAssertEqual(status, kLiteRtStatusOk);
    status = LiteRtClearMetalMemory(memoryInfo);
    XCTAssertEqual(status, kLiteRtStatusOk);
    status = LiteRtDestroyMetalMemory(memoryInfo);
    XCTAssertEqual(status, kLiteRtStatusOk);
  }
  id<MTLCommandBuffer> commandBuffer = [_commandQueue commandBuffer];
  [commandBuffer commit];
  [commandBuffer waitUntilCompleted];
  XCTAssertEqual(commandBuffer.status, MTLCommandBufferStatusCompleted);
}

- (void)testClearMetalMemoryTexture {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalTexture, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Write some data.
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = (float)(i + 1);
  }
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Clear memory.
  status = LiteRtClearMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Read back and verify it is zero.
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(floatMemory[i], 0.0f);
  }
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testClearMetalMemoryTextureZeroesEveryTexel {
  if (!_device) return;

  // A 1-channel tensor is stored as RGBA32F texels, so the texture (32 KiB) is
  // 4x larger than the packed tensor (8 KiB). The clear must zero every texel,
  // including the padding channels, in every row.
  constexpr int kHeight = 2;
  constexpr int kWidth = 1024;
  constexpr int kTexelFloats = 4;
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = kHeight;
  tensorType.layout.dimensions[2] = kWidth;
  tensorType.layout.dimensions[3] = 1;
  tensorType.layout.has_strides = false;
  const size_t bytes = kHeight * kWidth * sizeof(float);

  MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
  desc.textureType = MTLTextureType2D;
  desc.pixelFormat = MTLPixelFormatRGBA32Float;
  desc.width = kWidth;
  desc.height = kHeight;
  desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  desc.storageMode = MTLStorageModeShared;
  id<MTLTexture> texture = [_device newTextureWithDescriptor:desc];
  XCTAssertNotNil(texture);

  const NSUInteger bytesPerRow = kWidth * kTexelFloats * sizeof(float);
  const MTLRegion region = MTLRegionMake2D(0, 0, kWidth, kHeight);
  std::vector<float> texels(kHeight * kWidth * kTexelFloats, 1.0f);
  [texture replaceRegion:region mipmapLevel:0 withBytes:texels.data() bytesPerRow:bytesPerRow];

  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status = LiteRtImportMetalMemory(
      (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
      kLiteRtTensorBufferTypeMetalTexture, (__bridge void*)texture, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtClearMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  std::fill(texels.begin(), texels.end(), -1.0f);
  [texture getBytes:texels.data() bytesPerRow:bytesPerRow fromRegion:region mipmapLevel:0];
  size_t nonZeroCount = 0;
  for (float value : texels) {
    if (value != 0.0f) ++nonZeroCount;
  }
  XCTAssertEqual(nonZeroCount, 0u);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testImportMetalMemoryWithPrivateStorageMode {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;
  size_t bytes = 4 * sizeof(float);

  // Create a private buffer.
  id<MTLBuffer> buffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status = LiteRtImportMetalMemory(
      (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
      kLiteRtTensorBufferTypeMetalBufferPacked, (__bridge void*)buffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(memoryInfo != nullptr);

  // Write data to the private buffer via Lock/Unlock (which triggers WriteDataToBuffer).
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory != nullptr);

  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = (float)(i + 10);
  }

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Read back.
  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory != nullptr);
  floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqualWithAccuracy(floatMemory[i], (float)(i + 10), 0.0001);
  }

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

#if TARGET_OS_OSX
- (void)testImportMetalMemoryWithManagedStorageMode {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;
  size_t bytes = 4 * sizeof(float);

  // Create a managed buffer.
  id<MTLBuffer> buffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModeManaged];
  HwMemoryInfoPtr memoryInfo = nullptr;

  LiteRtStatus status = LiteRtImportMetalMemory(
      (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
      kLiteRtTensorBufferTypeMetalBufferPacked, (__bridge void*)buffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(memoryInfo != nullptr);

  // Write data.
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory != nullptr);

  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = (float)(i + 20);
  }

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Read back.
  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory != nullptr);
  floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqualWithAccuracy(floatMemory[i], (float)(i + 20), 0.0001);
  }

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}
#endif

- (void)testCopyKvCacheMetalReduce {
  if (!_device) return;

  constexpr int kSrcBatchSize = 2;
  constexpr int kDstBatchSize = 1;
  constexpr int kElementsPerBatch = 4;

  LiteRtRankedTensorType srcTensorType;
  srcTensorType.element_type = kLiteRtElementTypeFloat32;
  srcTensorType.layout.rank = 2;
  srcTensorType.layout.dimensions[0] = kSrcBatchSize;
  srcTensorType.layout.dimensions[1] = kElementsPerBatch;
  srcTensorType.layout.has_strides = false;

  LiteRtRankedTensorType dstTensorType;
  dstTensorType.element_type = kLiteRtElementTypeFloat32;
  dstTensorType.layout.rank = 2;
  dstTensorType.layout.dimensions[0] = kDstBatchSize;
  dstTensorType.layout.dimensions[1] = kElementsPerBatch;
  dstTensorType.layout.has_strides = false;

  size_t srcBytes = kSrcBatchSize * kElementsPerBatch * sizeof(float);
  size_t dstBytes = kDstBatchSize * kElementsPerBatch * sizeof(float);

  HwMemoryInfoPtr srcMemoryInfo = nullptr;
  HwMemoryInfoPtr dstMemoryInfo = nullptr;

  LiteRtStatus status = LiteRtCreateMetalMemory(
      (__bridge void*)_device, (__bridge void*)_commandQueue, &srcTensorType,
      kLiteRtTensorBufferTypeMetalBuffer, srcBytes, srcBytes, &srcMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                   &dstTensorType, kLiteRtTensorBufferTypeMetalBuffer, dstBytes,
                                   dstBytes, &dstMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Write data to source.
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(srcMemoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 8; ++i) {
    floatMemory[i] = (float)(i + 1);  // 1, 2, 3, 4, 5, 6, 7, 8
  }
  status = LiteRtUnlockMetalMemory(srcMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Copy index 1 (second batch: 5, 6, 7, 8).
  status = LiteRtCopyKvCacheMetal(srcMemoryInfo->raw_handle, dstMemoryInfo->raw_handle,
                                  /*src_index_to_copy_on_prefill=*/1,
                                  /*decode_batch_size=*/2, srcBytes, dstBytes,
                                  (__bridge void*)_commandQueue);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Wait for the command queue to finish the copy.
  id<MTLCommandBuffer> command_buffer = [_commandQueue commandBuffer];
  [command_buffer commit];
  [command_buffer waitUntilCompleted];

  // Read back destination.
  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(dstMemoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  floatMemory = (float*)hostMemory;
  XCTAssertEqual(floatMemory[0], 5.0f);
  XCTAssertEqual(floatMemory[1], 6.0f);
  XCTAssertEqual(floatMemory[2], 7.0f);
  XCTAssertEqual(floatMemory[3], 8.0f);

  status = LiteRtUnlockMetalMemory(dstMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  LiteRtDestroyMetalMemory(srcMemoryInfo);
  LiteRtDestroyMetalMemory(dstMemoryInfo);
}

- (void)testCopyKvCacheMetalBroadcast {
  if (!_device) return;

  constexpr int kSrcBatchSize = 1;
  constexpr int kDstBatchSize = 2;
  constexpr int kElementsPerBatch = 4;

  LiteRtRankedTensorType srcTensorType;
  srcTensorType.element_type = kLiteRtElementTypeFloat32;
  srcTensorType.layout.rank = 2;
  srcTensorType.layout.dimensions[0] = kSrcBatchSize;
  srcTensorType.layout.dimensions[1] = kElementsPerBatch;
  srcTensorType.layout.has_strides = false;

  LiteRtRankedTensorType dstTensorType;
  dstTensorType.element_type = kLiteRtElementTypeFloat32;
  dstTensorType.layout.rank = 2;
  dstTensorType.layout.dimensions[0] = kDstBatchSize;
  dstTensorType.layout.dimensions[1] = kElementsPerBatch;
  dstTensorType.layout.has_strides = false;

  size_t srcBytes = kSrcBatchSize * kElementsPerBatch * sizeof(float);
  size_t dstBytes = kDstBatchSize * kElementsPerBatch * sizeof(float);

  HwMemoryInfoPtr srcMemoryInfo = nullptr;
  HwMemoryInfoPtr dstMemoryInfo = nullptr;

  LiteRtStatus status = LiteRtCreateMetalMemory(
      (__bridge void*)_device, (__bridge void*)_commandQueue, &srcTensorType,
      kLiteRtTensorBufferTypeMetalBuffer, srcBytes, srcBytes, &srcMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                   &dstTensorType, kLiteRtTensorBufferTypeMetalBuffer, dstBytes,
                                   dstBytes, &dstMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Write data to source.
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(srcMemoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = (float)(i + 10);  // 10, 11, 12, 13
  }
  status = LiteRtUnlockMetalMemory(srcMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Broadcast (src_index = -1).
  status = LiteRtCopyKvCacheMetal(srcMemoryInfo->raw_handle, dstMemoryInfo->raw_handle,
                                  /*src_index_to_copy_on_prefill=*/-1,
                                  /*decode_batch_size=*/2, srcBytes, dstBytes,
                                  (__bridge void*)_commandQueue);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Wait for the command queue to finish.
  id<MTLCommandBuffer> command_buffer = [_commandQueue commandBuffer];
  [command_buffer commit];
  [command_buffer waitUntilCompleted];

  // Read back destination.
  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(dstMemoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  floatMemory = (float*)hostMemory;
  XCTAssertEqual(floatMemory[0], 10.0f);
  XCTAssertEqual(floatMemory[1], 11.0f);
  XCTAssertEqual(floatMemory[2], 12.0f);
  XCTAssertEqual(floatMemory[3], 13.0f);
  XCTAssertEqual(floatMemory[4], 10.0f);
  XCTAssertEqual(floatMemory[5], 11.0f);
  XCTAssertEqual(floatMemory[6], 12.0f);
  XCTAssertEqual(floatMemory[7], 13.0f);

  status = LiteRtUnlockMetalMemory(dstMemoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  LiteRtDestroyMetalMemory(srcMemoryInfo);
  LiteRtDestroyMetalMemory(dstMemoryInfo);
}

- (void)testCreateDestroyMetalMemoryLeak {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);

  for (int i = 0; i < 500; ++i) {
    HwMemoryInfoPtr memoryInfo = nullptr;
    LiteRtStatus status =
        LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                                kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
    XCTAssertEqual(status, kLiteRtStatusOk);
    LiteRtDestroyMetalMemory(memoryInfo);
  }

#if TARGET_OS_OSX
  pid_t pid = getpid();
  std::string cmd = "leaks " + std::to_string(pid) + " > /dev/null";
  int exit_code = std::system(cmd.c_str());
  XCTAssertEqual(exit_code, 0, @"leaks tool detected memory leaks!");
#endif
}

// Copies `bytes` bytes of `src` into a new shared buffer on the GPU and waits,
// so the result reflects what GPU work observes.
- (id<MTLBuffer>)gpuCopyOfBuffer:(id<MTLBuffer>)src bytes:(size_t)bytes {
  id<MTLBuffer> staging = [_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> commandBuffer = [_commandQueue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
  [blit copyFromBuffer:src sourceOffset:0 toBuffer:staging destinationOffset:0 size:bytes];
  [blit endEncoding];
  [commandBuffer commit];
  [commandBuffer waitUntilCompleted];
  return staging;
}

- (void)testUnlockWritesSharedMetalBufferInPlace {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = 1;
  tensorType.layout.dimensions[3] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
  XCTAssertNotNil(buffer);
  XCTAssertEqual(buffer.storageMode, MTLStorageModeShared);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  const float values[4] = {1.0f, -2.5f, 3.0f, 4.25f};
  std::memcpy(hostMemory, values, bytes);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // The data is in the buffer as soon as Unlock returns...
  const float* contents = (const float*)[buffer contents];
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(contents[i], values[i]);
  }
  // ...and visible to GPU work submitted afterwards.
  id<MTLBuffer> gpuCopy = [self gpuCopyOfBuffer:buffer bytes:bytes];
  const float* copied = (const float*)[gpuCopy contents];
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(copied[i], values[i]);
  }

  // A second write overwrites the first one.
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  const float values2[4] = {5.0f, 6.0f, 7.0f, 8.0f};
  std::memcpy(hostMemory, values2, bytes);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(contents[i], values2[i]);
  }

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testUnlockConvertsToFp16MetalBufferInPlace {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = 1;
  tensorType.layout.dimensions[3] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBufferFp16, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
  XCTAssertNotNil(buffer);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  const float values[4] = {0.5f, -1.25f, 2.0f, 3.75f};
  std::memcpy(hostMemory, values, bytes);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // IEEE half bit patterns of `values`, as seen by the GPU.
  const uint16_t expected_halfs[4] = {0x3800, 0xBD00, 0x4000, 0x4380};
  id<MTLBuffer> gpuCopy = [self gpuCopyOfBuffer:buffer bytes:4 * sizeof(uint16_t)];
  const uint16_t* halfs = (const uint16_t*)[gpuCopy contents];
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(halfs[i], expected_halfs[i]);
  }

  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  const float* floatMemory = (const float*)hostMemory;
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(floatMemory[i], values[i]);
  }
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testUnlockPadsChannelsInPlace {
  if (!_device) return;

  // 3 channels are padded to a 4-channel slice on the GPU.
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = 2;
  tensorType.layout.dimensions[3] = 3;
  tensorType.layout.has_strides = false;

  size_t bytes = 6 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  float* floatMemory = (float*)hostMemory;
  for (int i = 0; i < 6; ++i) {
    floatMemory[i] = (float)(i + 7);
  }
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  floatMemory = (float*)hostMemory;
  for (int i = 0; i < 6; ++i) {
    XCTAssertEqual(floatMemory[i], (float)(i + 7));
  }
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testUnlockUploadsToPrivateMetalBuffer {
  if (!_device) return;

  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = 1;
  tensorType.layout.dimensions[3] = 4;
  tensorType.layout.has_strides = false;
  size_t bytes = 4 * sizeof(float);

  // A private buffer is not CPU-visible, so Unlock must upload through the GPU.
  id<MTLBuffer> buffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status = LiteRtImportMetalMemory(
      (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
      kLiteRtTensorBufferTypeMetalBuffer, (__bridge void*)buffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  const float values[4] = {10.0f, 11.0f, 12.0f, 13.0f};
  std::memcpy(hostMemory, values, bytes);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  id<MTLBuffer> gpuCopy = [self gpuCopyOfBuffer:buffer bytes:bytes];
  const float* copied = (const float*)[gpuCopy contents];
  for (int i = 0; i < 4; ++i) {
    XCTAssertEqual(copied[i], values[i]);
  }

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testPartialWriteLockPreservesUnwrittenContents {
  if (!_device) return;

  constexpr int kNumElements = 8;
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = kNumElements;
  tensorType.layout.has_strides = false;

  const size_t bytes = kNumElements * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // First write lock initializes the whole buffer (like InitializeAttentionMask()).
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  float* floatMemory = static_cast<float*>(hostMemory);
  for (int i = 0; i < kNumElements; ++i) {
    floatMemory[i] = -1.0f;
  }
  XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);

  // Second write lock updates only the first element (like FillAttentionMask()).
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  static_cast<float*>(hostMemory)[0] = 0.0f;
  XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);

  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  floatMemory = static_cast<float*>(hostMemory);
  XCTAssertEqual(floatMemory[0], 0.0f);
  for (int i = 1; i < kNumElements; ++i) {
    XCTAssertEqual(floatMemory[i], -1.0f);
  }
  XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);

  status = LiteRtDestroyMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
}

- (void)testLockUnlockFreesShadowHostMemory {
  if (!_device) return;

  constexpr int kNumElements = 4 * 1024 * 1024;  // 16 MB
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = kNumElements;
  tensorType.layout.has_strides = false;

  const size_t bytes = kNumElements * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(memoryInfo != nullptr);

  malloc_statistics_t statsBefore = {};
  malloc_zone_statistics(nullptr, &statsBefore);

  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(hostMemory != nullptr);
  std::memset(hostMemory, 0xAB, bytes);

  malloc_statistics_t statsLocked = {};
  malloc_zone_statistics(nullptr, &statsLocked);
  XCTAssertGreaterThanOrEqual(statsLocked.size_in_use, statsBefore.size_in_use + bytes / 2);

  // Unlocking must free the aligned host shadow buffer while memoryInfo remains alive.
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  malloc_statistics_t statsUnlocked = {};
  malloc_zone_statistics(nullptr, &statsUnlocked);
  XCTAssertLessThanOrEqual(statsUnlocked.size_in_use + bytes / 2, statsLocked.size_in_use);

  // Repeated lock/unlock cycles on a live buffer should not accumulate host allocations.
  for (int i = 0; i < 10; ++i) {
    void* ptr = nullptr;
    XCTAssertEqual(LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &ptr),
                   kLiteRtStatusOk);
    XCTAssertTrue(ptr != nullptr);
    XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);
  }

  malloc_statistics_t statsAfterLoop = {};
  malloc_zone_statistics(nullptr, &statsAfterLoop);
  XCTAssertLessThanOrEqual(statsAfterLoop.size_in_use, statsBefore.size_in_use + bytes / 2);

  XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);
}

- (void)testDestroyMetalMemoryReleasesBufferWithoutOuterAutoreleasePool {
  if (!_device) return;

  // Verify that Create/Lock/Unlock/Destroy drain any internal autoreleased
  // references to the underlying MTLBuffer before returning, so C++ callers
  // without an outer @autoreleasepool do not retain destroyed GPU buffers.
  __weak id<MTLBuffer> weakBuffer = nil;
  @autoreleasepool {
    LiteRtRankedTensorType tensorType;
    tensorType.element_type = kLiteRtElementTypeFloat32;
    tensorType.layout.rank = 1;
    tensorType.layout.dimensions[0] = 1024;
    tensorType.layout.has_strides = false;

    const size_t bytes = 1024 * sizeof(float);
    HwMemoryInfoPtr memoryInfo = nullptr;
    LiteRtStatus status =
        LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                                kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
    XCTAssertEqual(status, kLiteRtStatusOk);
    XCTAssertTrue(memoryInfo != nullptr);

    @autoreleasepool {
      weakBuffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
      XCTAssertNotNil(weakBuffer);
    }

    void* hostMemory = nullptr;
    XCTAssertEqual(LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory),
                   kLiteRtStatusOk);
    XCTAssertTrue(hostMemory != nullptr);
    XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);

    XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);

    // Must be deallocated BEFORE the outer @autoreleasepool drains.
    XCTAssertNil(weakBuffer);
  }
}

- (void)testImportMetalMemoryRetainsAndReleasesWithoutOuterAutoreleasePool {
  if (!_device) return;

  // Shared MTLBuffer import: verify the imported buffer stays alive after
  // LiteRtImportMetalMemory returns and the caller drops its strong reference,
  // and is released immediately on LiteRtDestroyMetalMemory without an outer
  // @autoreleasepool draining.
  {
    __weak id<MTLBuffer> weakBuffer = nil;
    @autoreleasepool {
      LiteRtRankedTensorType tensorType;
      tensorType.element_type = kLiteRtElementTypeFloat32;
      tensorType.layout.rank = 1;
      tensorType.layout.dimensions[0] = 1024;
      tensorType.layout.has_strides = false;

      const size_t bytes = 1024 * sizeof(float);
      id<MTLBuffer> buffer = [_device newBufferWithLength:bytes
                                                  options:MTLResourceStorageModeShared];
      weakBuffer = buffer;
      @autoreleasepool {
        XCTAssertNotNil(weakBuffer);
      }

      HwMemoryInfoPtr memoryInfo = nullptr;
      LiteRtStatus status = LiteRtImportMetalMemory(
          (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
          kLiteRtTensorBufferTypeMetalBuffer, (__bridge void*)buffer, bytes, bytes, &memoryInfo);
      XCTAssertEqual(status, kLiteRtStatusOk);
      XCTAssertTrue(memoryInfo != nullptr);

      // Drop caller's strong reference; memoryInfo must still keep the buffer alive.
      buffer = nil;
      @autoreleasepool {
        XCTAssertNotNil(weakBuffer);
      }

      XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);

      // Must be deallocated BEFORE the outer @autoreleasepool drains.
      XCTAssertNil(weakBuffer);
    }
  }

  // Shared MTLTexture import: verify the imported texture stays alive after
  // LiteRtImportMetalMemory returns and the caller drops its strong reference,
  // and is released immediately on LiteRtDestroyMetalMemory without an outer
  // @autoreleasepool draining.
  {
    __weak id<MTLTexture> weakTexture = nil;
    @autoreleasepool {
      LiteRtRankedTensorType tensorType;
      tensorType.element_type = kLiteRtElementTypeFloat32;
      tensorType.layout.rank = 4;
      tensorType.layout.dimensions[0] = 1;
      tensorType.layout.dimensions[1] = 4;
      tensorType.layout.dimensions[2] = 4;
      tensorType.layout.dimensions[3] = 4;
      tensorType.layout.has_strides = false;

      const size_t bytes = 4 * 4 * 4 * sizeof(float);
      MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
      desc.textureType = MTLTextureType2D;
      desc.pixelFormat = MTLPixelFormatRGBA32Float;
      desc.width = 4;
      desc.height = 4;
      desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      desc.storageMode = MTLStorageModeShared;

      id<MTLTexture> texture = [_device newTextureWithDescriptor:desc];
      weakTexture = texture;
      @autoreleasepool {
        XCTAssertNotNil(weakTexture);
      }

      HwMemoryInfoPtr memoryInfo = nullptr;
      LiteRtStatus status = LiteRtImportMetalMemory(
          (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
          kLiteRtTensorBufferTypeMetalTexture, (__bridge void*)texture, bytes, bytes, &memoryInfo);
      XCTAssertEqual(status, kLiteRtStatusOk);
      XCTAssertTrue(memoryInfo != nullptr);

      // Drop caller's strong reference; memoryInfo must still keep the texture alive.
      texture = nil;
      @autoreleasepool {
        XCTAssertNotNil(weakTexture);
      }

      XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);

      // Must be deallocated BEFORE the outer @autoreleasepool drains.
      XCTAssertNil(weakTexture);
    }
  }
}

- (void)testRepeatedCreateLockUnlockDestroyReleasesBuffersWithoutOuterAutoreleasePool {
  if (!_device) return;

  // Verify that repeated Create/Lock/Unlock/Destroy cycles release each
  // MTLBuffer immediately on Destroy rather than accumulating in the thread's
  // root autorelease pool.
  @autoreleasepool {
    LiteRtRankedTensorType tensorType;
    tensorType.element_type = kLiteRtElementTypeFloat32;
    tensorType.layout.rank = 1;
    tensorType.layout.dimensions[0] = 1024;
    tensorType.layout.has_strides = false;
    const size_t bytes = 1024 * sizeof(float);

    for (int i = 0; i < 5; ++i) {
      __weak id<MTLBuffer> weakBuffer = nil;
      HwMemoryInfoPtr memoryInfo = nullptr;
      LiteRtStatus status = LiteRtCreateMetalMemory(
          (__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
          kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &memoryInfo);
      XCTAssertEqual(status, kLiteRtStatusOk);
      XCTAssertTrue(memoryInfo != nullptr);

      @autoreleasepool {
        weakBuffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
        XCTAssertNotNil(weakBuffer);
      }

      void* hostMemory = nullptr;
      XCTAssertEqual(
          LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory),
          kLiteRtStatusOk);
      XCTAssertTrue(hostMemory != nullptr);
      static_cast<float*>(hostMemory)[0] = static_cast<float>(i);
      XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);

      hostMemory = nullptr;
      XCTAssertEqual(
          LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory),
          kLiteRtStatusOk);
      XCTAssertTrue(hostMemory != nullptr);
      XCTAssertEqual(static_cast<const float*>(hostMemory)[0], static_cast<float>(i));
      XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);

      XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);

      // Must be deallocated immediately on each iteration BEFORE the outer
      // @autoreleasepool drains.
      XCTAssertNil(weakBuffer);
    }
  }
}

- (void)testSharedPackedMetalBufferZeroCopyLockUnlock {
  if (!_device) return;

  constexpr int kNumElements = 1024 * 1024;  // 4 MB
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = kNumElements / 4;
  tensorType.layout.dimensions[3] = 4;
  tensorType.layout.has_strides = false;

  const size_t bytes = kNumElements * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;
  LiteRtStatus status =
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBufferPacked, bytes, bytes, &memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertTrue(memoryInfo != nullptr);

  id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)memoryInfo->raw_handle;
  XCTAssertNotNil(buffer);
  XCTAssertEqual(buffer.storageMode, MTLStorageModeShared);

  malloc_statistics_t statsBefore = {};
  malloc_zone_statistics(nullptr, &statsBefore);

  // Write-lock should expose `[buffer contents]` directly without allocating a shadow buffer.
  void* hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertEqual(hostMemory, [buffer contents]);

  float* floatMemory = static_cast<float*>(hostMemory);
  floatMemory[0] = 1.5f;
  floatMemory[kNumElements / 2] = -2.25f;
  floatMemory[kNumElements - 1] = 42.0f;

  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Read-lock should expose the same direct pointer and written values.
  hostMemory = nullptr;
  status = LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory);
  XCTAssertEqual(status, kLiteRtStatusOk);
  XCTAssertEqual(hostMemory, [buffer contents]);
  const float* readMemory = static_cast<const float*>(hostMemory);
  XCTAssertEqual(readMemory[0], 1.5f);
  XCTAssertEqual(readMemory[kNumElements / 2], -2.25f);
  XCTAssertEqual(readMemory[kNumElements - 1], 42.0f);
  status = LiteRtUnlockMetalMemory(memoryInfo);
  XCTAssertEqual(status, kLiteRtStatusOk);

  // Repeated lock/unlock cycles on the shared packed buffer should not grow malloc usage.
  for (int i = 0; i < 10; ++i) {
    void* ptr = nullptr;
    XCTAssertEqual(LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &ptr),
                   kLiteRtStatusOk);
    XCTAssertEqual(ptr, [buffer contents]);
    XCTAssertEqual(LiteRtUnlockMetalMemory(memoryInfo), kLiteRtStatusOk);
  }

  malloc_statistics_t statsAfterLoop = {};
  malloc_zone_statistics(nullptr, &statsAfterLoop);
  XCTAssertLessThanOrEqual(statsAfterLoop.size_in_use, statsBefore.size_in_use + bytes / 4);

  XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);
}

- (void)testUndersizedImportedSharedMetalBufferFailsSafely {
  if (!_device) return;

  // Tensor requires 16 bytes (4 floats), while the imported MTLBuffer is only 8 bytes.
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 4;
  tensorType.layout.dimensions[0] = 1;
  tensorType.layout.dimensions[1] = 1;
  tensorType.layout.dimensions[2] = 1;
  tensorType.layout.dimensions[3] = 4;
  tensorType.layout.has_strides = false;
  const size_t fullBytes = 4 * sizeof(float);

  id<MTLBuffer> tinyBuffer = [_device newBufferWithLength:8 options:MTLResourceStorageModeShared];
  XCTAssertNotNil(tinyBuffer);

  // Unpacked shared Metal buffer: read-lock must fail without leaving stale shadow state
  // that would allow a subsequent write-lock to bypass validation.
  {
    HwMemoryInfoPtr memoryInfo = nullptr;
    XCTAssertEqual(
        LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                                kLiteRtTensorBufferTypeMetalBuffer, (__bridge void*)tinyBuffer,
                                fullBytes, fullBytes, &memoryInfo),
        kLiteRtStatusOk);
    void* hostMemory = nullptr;
    XCTAssertNotEqual(
        LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeRead, &hostMemory),
        kLiteRtStatusOk);
    XCTAssertTrue(hostMemory == nullptr);
    XCTAssertNotEqual(
        LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory),
        kLiteRtStatusOk);
    XCTAssertTrue(hostMemory == nullptr);
    XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);
  }

  // Packed shared Metal buffer: lock must reject the undersized buffer instead of exposing an
  // out-of-bounds `[buffer contents]` pointer or retaining stale shadow memory across retries.
  {
    HwMemoryInfoPtr memoryInfo = nullptr;
    XCTAssertEqual(
        LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                                kLiteRtTensorBufferTypeMetalBufferPacked,
                                (__bridge void*)tinyBuffer, fullBytes, fullBytes, &memoryInfo),
        kLiteRtStatusOk);
    void* hostMemory = nullptr;
    XCTAssertNotEqual(
        LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory),
        kLiteRtStatusOk);
    XCTAssertTrue(hostMemory == nullptr);
    XCTAssertNotEqual(
        LiteRtLockMetalMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite, &hostMemory),
        kLiteRtStatusOk);
    XCTAssertTrue(hostMemory == nullptr);
    XCTAssertEqual(LiteRtDestroyMetalMemory(memoryInfo), kLiteRtStatusOk);
  }
}

- (void)testCopyMetalMemoryBufferPackedAndTexture {
  if (!_device) return;

  auto verifyCopy = ^(LiteRtTensorBufferType bufferType, const LiteRtRankedTensorType& tensorType,
                      const std::vector<float>& values) {
    const size_t bytes = values.size() * sizeof(float);
    HwMemoryInfoPtr src = nullptr;
    HwMemoryInfoPtr dst = nullptr;
    XCTAssertEqual(LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                           &tensorType, bufferType, bytes, bytes, &src),
                   kLiteRtStatusOk);
    XCTAssertEqual(LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                           &tensorType, bufferType, bytes, bytes, &dst),
                   kLiteRtStatusOk);

    void* mapped = nullptr;
    XCTAssertEqual(LiteRtLockMetalMemory(src, kLiteRtTensorBufferLockModeWrite, &mapped),
                   kLiteRtStatusOk);
    std::memcpy(mapped, values.data(), bytes);
    XCTAssertEqual(LiteRtUnlockMetalMemory(src), kLiteRtStatusOk);

    XCTAssertEqual(LiteRtCopyMetalMemory(dst, src), kLiteRtStatusOk);

    mapped = nullptr;
    XCTAssertEqual(LiteRtLockMetalMemory(dst, kLiteRtTensorBufferLockModeRead, &mapped),
                   kLiteRtStatusOk);
    XCTAssertEqual(std::memcmp(mapped, values.data(), bytes), 0);
    XCTAssertEqual(LiteRtUnlockMetalMemory(dst), kLiteRtStatusOk);

    XCTAssertEqual(LiteRtDestroyMetalMemory(src), kLiteRtStatusOk);
    XCTAssertEqual(LiteRtDestroyMetalMemory(dst), kLiteRtStatusOk);
  };

  LiteRtRankedTensorType tensorType1D = {};
  tensorType1D.element_type = kLiteRtElementTypeFloat32;
  tensorType1D.layout.rank = 1;
  tensorType1D.layout.dimensions[0] = 4;
  tensorType1D.layout.has_strides = false;
  const std::vector<float> vals4 = {1.25f, -2.5f, 3.75f, 42.0f};
  verifyCopy(kLiteRtTensorBufferTypeMetalBuffer, tensorType1D, vals4);
  verifyCopy(kLiteRtTensorBufferTypeMetalBufferFp16, tensorType1D, vals4);
  verifyCopy(kLiteRtTensorBufferTypeMetalBufferPacked, tensorType1D, vals4);

  LiteRtRankedTensorType tensorType4D = {};
  tensorType4D.element_type = kLiteRtElementTypeFloat32;
  tensorType4D.layout.rank = 4;
  tensorType4D.layout.dimensions[0] = 1;
  tensorType4D.layout.dimensions[1] = 2;
  tensorType4D.layout.dimensions[2] = 2;
  tensorType4D.layout.dimensions[3] = 4;
  tensorType4D.layout.has_strides = false;
  std::vector<float> vals16(16);
  for (int i = 0; i < 16; ++i) {
    vals16[i] = static_cast<float>(i + 1) * 0.5f;
  }
  verifyCopy(kLiteRtTensorBufferTypeMetalTexture, tensorType4D, vals16);
  verifyCopy(kLiteRtTensorBufferTypeMetalTextureFp16, tensorType4D, vals16);
}

- (void)testCopyMetalMemoryValidationAndDistinctSourceQueue {
  if (!_device) return;

  LiteRtRankedTensorType tensorType = {};
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;
  const size_t bytes = 4 * sizeof(float);

  // Strided tensors must be rejected as Unsupported.
  LiteRtRankedTensorType stridedType = tensorType;
  stridedType.layout.has_strides = true;
  stridedType.layout.strides[0] = 1;
  HwMemoryInfoPtr stridedSrc = nullptr;
  HwMemoryInfoPtr stridedDst = nullptr;
  XCTAssertEqual(
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &stridedType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &stridedSrc),
      kLiteRtStatusOk);
  XCTAssertEqual(
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &stridedType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &stridedDst),
      kLiteRtStatusOk);
  XCTAssertEqual(LiteRtCopyMetalMemory(stridedDst, stridedSrc), kLiteRtStatusErrorUnsupported);
  XCTAssertEqual(LiteRtDestroyMetalMemory(stridedSrc), kLiteRtStatusOk);
  XCTAssertEqual(LiteRtDestroyMetalMemory(stridedDst), kLiteRtStatusOk);

  // Buffer-type mismatch returns Unsupported.
  HwMemoryInfoPtr bufMem = nullptr;
  HwMemoryInfoPtr packedMem = nullptr;
  XCTAssertEqual(
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBuffer, bytes, bytes, &bufMem),
      kLiteRtStatusOk);
  XCTAssertEqual(
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBufferPacked, bytes, bytes, &packedMem),
      kLiteRtStatusOk);
  XCTAssertEqual(LiteRtCopyMetalMemory(packedMem, bufMem), kLiteRtStatusErrorUnsupported);
  XCTAssertEqual(LiteRtDestroyMetalMemory(bufMem), kLiteRtStatusOk);
  XCTAssertEqual(LiteRtDestroyMetalMemory(packedMem), kLiteRtStatusOk);

  // Element-type mismatch on equal-byte packed buffers returns InvalidArgument.
  LiteRtRankedTensorType int32Type = tensorType;
  int32Type.element_type = kLiteRtElementTypeInt32;
  HwMemoryInfoPtr f32Packed = nullptr;
  HwMemoryInfoPtr i32Packed = nullptr;
  XCTAssertEqual(
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &tensorType,
                              kLiteRtTensorBufferTypeMetalBufferPacked, bytes, bytes, &f32Packed),
      kLiteRtStatusOk);
  XCTAssertEqual(
      LiteRtCreateMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &int32Type,
                              kLiteRtTensorBufferTypeMetalBufferPacked, bytes, bytes, &i32Packed),
      kLiteRtStatusOk);
  XCTAssertEqual(LiteRtCopyMetalMemory(i32Packed, f32Packed), kLiteRtStatusErrorInvalidArgument);
  XCTAssertEqual(LiteRtDestroyMetalMemory(f32Packed), kLiteRtStatusOk);
  XCTAssertEqual(LiteRtDestroyMetalMemory(i32Packed), kLiteRtStatusOk);

  // Distinct source command queue is drained before blitting to destination.
  id<MTLCommandQueue> srcQueue = [_device newCommandQueue];
  XCTAssertNotNil(srcQueue);
  constexpr NSUInteger kLargeCount = 1024 * 1024;
  const size_t largeBytes = kLargeCount * sizeof(uint32_t);
  LiteRtRankedTensorType largeType = {};
  largeType.element_type = kLiteRtElementTypeInt32;
  largeType.layout.rank = 1;
  largeType.layout.dimensions[0] = static_cast<int32_t>(kLargeCount);
  largeType.layout.has_strides = false;

  id<MTLBuffer> rawSrc = [_device newBufferWithLength:largeBytes
                                              options:MTLResourceStorageModePrivate];
  id<MTLBuffer> rawDst = [_device newBufferWithLength:largeBytes
                                              options:MTLResourceStorageModeShared];
  XCTAssertNotNil(rawSrc);
  XCTAssertNotNil(rawDst);
  std::memset([rawDst contents], 0, largeBytes);

  HwMemoryInfoPtr crossQueueSrc = nullptr;
  HwMemoryInfoPtr crossQueueDst = nullptr;
  XCTAssertEqual(
      LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)srcQueue, &largeType,
                              kLiteRtTensorBufferTypeMetalBufferPacked, (__bridge void*)rawSrc,
                              largeBytes, largeBytes, &crossQueueSrc),
      kLiteRtStatusOk);
  XCTAssertEqual(
      LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue, &largeType,
                              kLiteRtTensorBufferTypeMetalBufferPacked, (__bridge void*)rawDst,
                              largeBytes, largeBytes, &crossQueueDst),
      kLiteRtStatusOk);

  id<MTLCommandBuffer> fillCmd = [srcQueue commandBuffer];
  id<MTLBlitCommandEncoder> fillEnc = [fillCmd blitCommandEncoder];
  [fillEnc fillBuffer:rawSrc range:NSMakeRange(0, largeBytes) value:0x5A];
  [fillEnc endEncoding];
  [fillCmd commit];

  XCTAssertEqual(LiteRtCopyMetalMemory(crossQueueDst, crossQueueSrc), kLiteRtStatusOk);
  const uint8_t* dstBytes = static_cast<const uint8_t*>([rawDst contents]);
  XCTAssertEqual(dstBytes[0], 0x5A);
  XCTAssertEqual(dstBytes[largeBytes / 2], 0x5A);
  XCTAssertEqual(dstBytes[largeBytes - 1], 0x5A);

  XCTAssertEqual(LiteRtDestroyMetalMemory(crossQueueSrc), kLiteRtStatusOk);
  XCTAssertEqual(LiteRtDestroyMetalMemory(crossQueueDst), kLiteRtStatusOk);

  // Imported textures violating blit preconditions (mipmapLevelCount != 1,
  // MTLTextureTypeCube) are rejected as Unsupported.
  LiteRtRankedTensorType texType = {};
  texType.element_type = kLiteRtElementTypeFloat32;
  texType.layout.rank = 4;
  texType.layout.dimensions[0] = 1;
  texType.layout.dimensions[1] = 2;
  texType.layout.dimensions[2] = 2;
  texType.layout.dimensions[3] = 4;
  texType.layout.has_strides = false;
  const size_t texBytes = 16 * sizeof(float);

  MTLTextureDescriptor* mipDesc = [[MTLTextureDescriptor alloc] init];
  mipDesc.textureType = MTLTextureType2D;
  mipDesc.pixelFormat = MTLPixelFormatRGBA32Float;
  mipDesc.width = 2;
  mipDesc.height = 2;
  mipDesc.mipmapLevelCount = 2;
  mipDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  mipDesc.storageMode = MTLStorageModePrivate;
  id<MTLTexture> mipSrcTex = [_device newTextureWithDescriptor:mipDesc];
  id<MTLTexture> mipDstTex = [_device newTextureWithDescriptor:mipDesc];
  XCTAssertNotNil(mipSrcTex);
  XCTAssertNotNil(mipDstTex);
  HwMemoryInfoPtr mipSrc = nullptr;
  HwMemoryInfoPtr mipDst = nullptr;
  XCTAssertEqual(LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                         &texType, kLiteRtTensorBufferTypeMetalTexture,
                                         (__bridge void*)mipSrcTex, texBytes, texBytes, &mipSrc),
                 kLiteRtStatusOk);
  XCTAssertEqual(LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                         &texType, kLiteRtTensorBufferTypeMetalTexture,
                                         (__bridge void*)mipDstTex, texBytes, texBytes, &mipDst),
                 kLiteRtStatusOk);
  XCTAssertEqual(LiteRtCopyMetalMemory(mipDst, mipSrc), kLiteRtStatusErrorUnsupported);
  XCTAssertEqual(LiteRtDestroyMetalMemory(mipSrc), kLiteRtStatusOk);
  XCTAssertEqual(LiteRtDestroyMetalMemory(mipDst), kLiteRtStatusOk);

  MTLTextureDescriptor* cubeDesc =
      [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                            size:2
                                                       mipmapped:NO];
  cubeDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  cubeDesc.storageMode = MTLStorageModePrivate;
  id<MTLTexture> cubeSrcTex = [_device newTextureWithDescriptor:cubeDesc];
  id<MTLTexture> cubeDstTex = [_device newTextureWithDescriptor:cubeDesc];
  XCTAssertNotNil(cubeSrcTex);
  XCTAssertNotNil(cubeDstTex);
  HwMemoryInfoPtr cubeSrc = nullptr;
  HwMemoryInfoPtr cubeDst = nullptr;
  XCTAssertEqual(LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                         &texType, kLiteRtTensorBufferTypeMetalTexture,
                                         (__bridge void*)cubeSrcTex, texBytes, texBytes, &cubeSrc),
                 kLiteRtStatusOk);
  XCTAssertEqual(LiteRtImportMetalMemory((__bridge void*)_device, (__bridge void*)_commandQueue,
                                         &texType, kLiteRtTensorBufferTypeMetalTexture,
                                         (__bridge void*)cubeDstTex, texBytes, texBytes, &cubeDst),
                 kLiteRtStatusOk);
  XCTAssertEqual(LiteRtCopyMetalMemory(cubeDst, cubeSrc), kLiteRtStatusErrorUnsupported);
  XCTAssertEqual(LiteRtDestroyMetalMemory(cubeSrc), kLiteRtStatusOk);
  XCTAssertEqual(LiteRtDestroyMetalMemory(cubeDst), kLiteRtStatusOk);
}
@end
