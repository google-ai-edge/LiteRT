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

#include "ml_drift_delegate/delegate/gpu_backend_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <XCTest/XCTest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_object_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/metal/gpu_object.h"  // from @ml_drift
#include "ml_drift/metal/metal_device.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/delegate/gpu_backend.h"

namespace litert::ml_drift {

class GpuBackendMetalTestPeer {
 public:
  static int64_t NumSteps(const GpuBackendMetal& backend) {
    return backend.next_command_buffers_.size();
  }

  static int64_t NumPreparedGraphs(const GpuBackendMetal& backend) {
    int64_t num_graphs = 0;
    for (const auto& next : backend.next_command_buffers_) {
      if (next.command_buffers != nil) {
        ++num_graphs;
      }
    }
    return num_graphs;
  }

  static int64_t NumPreparedDispatches(const GpuInferenceContext& context) {
    return static_cast<const GpuInferenceContextMetal&>(context).num_prepared_dispatches_for_test_;
  }

  static void AllowPreparation(id<MTLCommandQueue> command_queue) {
    GpuBackendMetal::AllowPreparation(command_queue);
  }
};

namespace {

constexpr int kNumFloats = 4;
constexpr int kNumNodes = 8;
// Three encoders, so that a prepared graph has two command buffers, the second with two encoders.
constexpr int kNumManyNodes = 600;

// A graph of nodes that add the same value each.
struct Graph {
  ::ml_drift::ValueId in_id;
  ::ml_drift::ValueId out_id;
  std::unique_ptr<GpuInferenceContext> context;

  int64_t num_prepared_dispatches() const {
    return GpuBackendMetalTestPeer::NumPreparedDispatches(*context);
  }
};

// Counts how often a node gets the tensor as an argument.
class CountingTensor : public ::ml_drift::metal::MetalSpatialTensor {
 public:
  absl::Status GetGPUResources(const ::ml_drift::GPUObjectDescriptor* obj_ptr,
                               ::ml_drift::metal::GPUResourcesWithValue* resources) const override {
    // The backend reads the offset with a BufferDescriptor.
    if (!obj_ptr->IsBufferDescriptor()) {
      ++num_calls_;
    }
    return MetalSpatialTensor::GetGPUResources(obj_ptr, resources);
  }
  int num_calls() const { return num_calls_; }

 private:
  mutable int num_calls_ = 0;
};

// An external tensor of `Graph` and its slice of a Metal buffer.
struct Tensor {
  id<MTLBuffer> buffer;
  size_t offset = 0;
  std::unique_ptr<CountingTensor> tensor;

  float* data() const {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(buffer.contents) + offset);
  }
  void Fill(float value) { std::fill(data(), data() + kNumFloats, value); }
  bool Holds(float value) const {
    return std::all_of(data(), data() + kNumFloats, [&](float x) { return x == value; });
  }
};

// How the external tensors of a graph are stored.
enum class Storage {
  kBuffers,       // Each tensor has a buffer of its own.
  kBufferSlices,  // Each tensor is another slice of the same buffer.
  kTextureViews,  // The same with a texture view of each slice.
  kTextures,      // The texture views alone, without the buffer.
};

}  // namespace
}  // namespace litert::ml_drift

using ::litert::ml_drift::CountingTensor;
using ::litert::ml_drift::GpuBackendMetal;
using ::litert::ml_drift::GpuBackendMetalTestPeer;
using ::litert::ml_drift::Graph;
using ::litert::ml_drift::kNumFloats;
using ::litert::ml_drift::kNumManyNodes;
using ::litert::ml_drift::kNumNodes;
using ::litert::ml_drift::Storage;
using ::litert::ml_drift::Tensor;
using ::ml_drift::TensorStorageType;

// Reports the status if it is not OK. The test ends there, see setUp.
#define ASSERT_OK(expression)                                       \
  do {                                                              \
    const absl::Status status_ = (expression);                      \
    XCTAssertTrue(status_.ok(), @"%s", status_.ToString().c_str()); \
  } while (false)

// Gets what a CreationProxy created and the number of the call, from 1. Returns what the caller
// gets.
typedef id (^CreationBlock)(int call, id created);

// Proxy around a real MTLCommandQueue or MTLCommandBuffer. What its `commandBuffer` or
// `computeCommandEncoder` creates goes through a block.
@interface CreationProxy : NSProxy
- (instancetype)initWithTarget:(id)target block:(CreationBlock)block;
@end

@implementation CreationProxy {
  id _target;
  CreationBlock _block;
  int _numCalls;
}

- (instancetype)initWithTarget:(id)target block:(CreationBlock)block {
  _target = target;
  _block = block;
  return self;
}

- (id)commandBuffer {
  return _block(++_numCalls, [_target commandBuffer]);
}

- (id)computeCommandEncoder {
  return _block(++_numCalls, [_target computeCommandEncoder]);
}

- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
  return [(NSObject*)_target methodSignatureForSelector:sel];
}

- (void)forwardInvocation:(NSInvocation*)invocation {
  [invocation invokeWithTarget:_target];
}

@end

@interface GpuBackendMetalTest : XCTestCase
@end

@implementation GpuBackendMetalTest {
  id<MTLDevice> _device;
  std::unique_ptr<::ml_drift::metal::MetalDevice> _metalDevice;
}

- (void)setUp {
  [super setUp];
  // What follows a failure would use what could not be created.
  self.continueAfterFailure = NO;
  _device = MTLCreateSystemDefaultDevice();
  if (!_device) {
    XCTSkip(@"Metal is not supported on this device");
    return;
  }
  _metalDevice = std::make_unique<::ml_drift::metal::MetalDevice>(_device);
}

- (void)tearDown {
  _metalDevice.reset();
  _device = nil;
  [super tearDown];
}

- (std::unique_ptr<GpuBackendMetal>)makeBackendWithNumSteps:(int)numSteps {
  // This constructor creates no residency set. With Metal API validation, creating one aborts on
  // devices that don't support it, such as paravirtual ones.
  auto backend = std::make_unique<GpuBackendMetal>(_metalDevice.get(), kGpuDelegateWaitTypeActive);
  backend->set_num_steps_of_command_buffer_preparations(numSteps);
  return backend;
}

- (Graph)makeGraphWithBackend:(GpuBackendMetal*)backend {
  return [self makeGraphWithBackend:backend numNodes:kNumNodes addend:1 externalTensors:YES];
}

- (Graph)makeGraphWithBackend:(GpuBackendMetal*)backend
                     numNodes:(int)numNodes
                       addend:(float)addend
              externalTensors:(BOOL)externalTensors {
  return [self makeGraphWithBackend:backend
                           numNodes:numNodes
                             addend:addend
                    externalTensors:externalTensors
                        storageType:TensorStorageType::kBuffer];
}

- (Graph)makeGraphWithBackend:(GpuBackendMetal*)backend
                     numNodes:(int)numNodes
                       addend:(float)addend
              externalTensors:(BOOL)externalTensors
                  storageType:(TensorStorageType)storageType {
  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.precision = ::ml_drift::CalculationsPrecision::kF32;
  create_info.storage_type = storageType;
  create_info.hints.Add(::ml_drift::ModelHints::kFastTuning);
  ::ml_drift::GpuModelBuilder builder(_metalDevice->GetInfo(), create_info.hints,
                                      create_info.precision, create_info.storage_type);
  auto in =
      builder.AddTensor(::ml_drift::BHWC(1, 1, 1, kNumFloats), ::ml_drift::DataType::kFloat32);
  auto out = in;
  for (int i = 0; i < numNodes; ++i) {
    // The addition is merged into the reshape, which is not merged into the node before it.
    out = builder.Reshape(out, i % 2 == 0 ? ::ml_drift::BHWC(1, 1, kNumFloats, 1)
                                          : ::ml_drift::BHWC(1, 1, 1, kNumFloats));
    out = builder.Add(out, addend);
  }
  ::ml_drift::GpuModel gpu_model;
  ASSERT_OK(
      builder.GetGpuModel(std::vector<uint32_t>{in.id}, std::vector<uint32_t>{out.id}, &gpu_model));
  if (externalTensors) {
    create_info.external_mutable_tensors[in.id] = gpu_model.tensors[in.id];
    create_info.external_mutable_tensors[out.id] = gpu_model.tensors[out.id];
  }
  auto context = backend->CreateInferenceContext(create_info, gpu_model,
                                                 /*serialized_model=*/nullptr,
                                                 /*may_share_memory_manager=*/true);
  ASSERT_OK(context.status());
  return Graph{in.id, out.id, *std::move(context)};
}

- (Tensor)makeTensor {
  return [self makeTensorWithBuffer:[_device newBufferWithLength:kNumFloats * sizeof(float)
                                                         options:MTLResourceStorageModeShared]];
}

- (Tensor)makeTensorWithBuffer:(id<MTLBuffer>)buffer {
  Tensor result;
  result.buffer = buffer;
  result.tensor = std::make_unique<CountingTensor>();
  [self createTensor:result storage:Storage::kBuffers];
  return result;
}

// Makes `tensor.tensor` a tensor in the slice of `tensor.buffer`.
- (void)createTensor:(Tensor&)tensor storage:(Storage)storage {
  XCTAssertNotNil(tensor.buffer);
  const bool is_texture = storage == Storage::kTextureViews || storage == Storage::kTextures;
  const auto descriptor = ::ml_drift::CreateBhwcTensorDescriptor(
      ::ml_drift::DataType::kFloat32,
      is_texture ? TensorStorageType::kTexture2D : TensorStorageType::kBuffer,
      ::ml_drift::BHWC(1, 1, 1, kNumFloats));
  if (!is_texture) {
    ASSERT_OK(::ml_drift::metal::CreateTensorSharedBuffer(tensor.buffer, descriptor,
                                                          tensor.tensor.get(), tensor.offset));
    return;
  }
  ASSERT_OK(::ml_drift::metal::CreateTensorSharedImage2DBuffer(
      tensor.buffer, descriptor, /*row_bytes_alignment=*/256, tensor.tensor.get(), tensor.offset));
  if (storage == Storage::kTextures) {
    ASSERT_OK(::ml_drift::metal::CreateTensorSharedTexture(tensor.tensor->GetTextureHandle(),
                                                           descriptor, tensor.tensor.get()));
  }
}

- (std::vector<Tensor>)makeTensors:(int)numTensors storage:(Storage)storage {
  constexpr size_t kSliceBytes = 256;
  id<MTLBuffer> buffer = [_device newBufferWithLength:numTensors * kSliceBytes
                                              options:MTLResourceStorageModeShared];
  std::vector<Tensor> tensors;
  for (int i = 0; i < numTensors; ++i) {
    if (storage == Storage::kBuffers) {
      tensors.push_back([self makeTensor]);
      continue;
    }
    tensors.push_back({buffer, i * kSliceBytes, std::make_unique<CountingTensor>()});
    [self createTensor:tensors.back() storage:storage];
  }
  return tensors;
}

- (void)dispatch:(Graph&)graph input:(Tensor&)input output:(Tensor&)output {
  ASSERT_OK(graph.context->BindSpatialTensor(graph.in_id, input.tensor.get()));
  ASSERT_OK(graph.context->BindSpatialTensor(graph.out_id, output.tensor.get()));
  ASSERT_OK(graph.context->Dispatch());
}

- (NSString*)runWithNumSteps:(int)numSteps sets:(const std::vector<std::pair<int, int>>&)sets {
  return [self runWithNumSteps:numSteps sets:sets storage:Storage::kBuffers];
}

// Runs the graph once per element of `sets`, the index of the input and output to bind, and checks
// every output. Returns one character per run, 1 if it used a prepared command buffer.
- (NSString*)runWithNumSteps:(int)numSteps
                        sets:(const std::vector<std::pair<int, int>>&)sets
                     storage:(Storage)storage {
  auto backend = [self makeBackendWithNumSteps:numSteps];
  const bool is_texture = storage == Storage::kTextureViews || storage == Storage::kTextures;
  Graph graph = [self
      makeGraphWithBackend:backend.get()
                  numNodes:kNumNodes
                    addend:1
           externalTensors:YES
               storageType:is_texture ? TensorStorageType::kTexture2D : TensorStorageType::kBuffer];
  std::vector<Tensor> tensors = [self makeTensors:6 storage:storage];
  Tensor* inputs = &tensors[0];
  Tensor* outputs = &tensors[3];
  NSMutableString* prepared = [NSMutableString string];
  for (int run = 0; run < sets.size(); ++run) {
    for (int i = 0; i < 3; ++i) {
      inputs[i].Fill(100 * run + 10 * i);
      outputs[i].Fill(-1);
    }
    const auto [in, out] = sets[run];
    const int64_t num_prepared = graph.num_prepared_dispatches();
    [self dispatch:graph input:inputs[in] output:outputs[out]];
    ASSERT_OK(backend->WaitForCompletion());
    [prepared appendString:graph.num_prepared_dispatches() > num_prepared ? @"1" : @"0"];
    for (int i = 0; i < 3; ++i) {
      XCTAssertTrue(outputs[i].Holds(i == out ? 100 * run + 10 * in + kNumNodes : -1),
                    @"storage %d steps %d run %d output %d", static_cast<int>(storage), numSteps,
                    run, i);
    }
  }
  return prepared;
}

- (void)testSameBindingsUsePreparedCommandBuffers {
  const std::vector<std::pair<int, int>> sets(5, {0, 0});
  XCTAssertEqualObjects([self runWithNumSteps:0 sets:sets], @"00000");
  XCTAssertEqualObjects([self runWithNumSteps:1 sets:sets], @"01111");
  XCTAssertEqualObjects([self runWithNumSteps:2 sets:sets], @"01111");
}

- (void)testAlternatingBindingsNeedTwoSteps {
  const std::vector<std::pair<int, int>> sets = {{0, 0}, {1, 1}, {0, 0}, {1, 1}, {0, 0}, {1, 1}};
  XCTAssertEqualObjects([self runWithNumSteps:0 sets:sets], @"000000");
  XCTAssertEqualObjects([self runWithNumSteps:1 sets:sets], @"000000");
  XCTAssertEqualObjects([self runWithNumSteps:2 sets:sets], @"001111");
}

- (void)testOtherBindingsAreEncodedAgain {
  // Three sets in turn: no prepared command buffer has the bindings of the next run.
  const std::vector<std::pair<int, int>> three_sets = {{0, 0}, {1, 1}, {2, 2}, {0, 0}, {1, 1}};
  XCTAssertEqualObjects([self runWithNumSteps:1 sets:three_sets], @"00000");
  XCTAssertEqualObjects([self runWithNumSteps:2 sets:three_sets], @"00000");

  // Another input, then another output, for one run each.
  const std::vector<std::pair<int, int>> one_run = {{0, 0}, {0, 0}, {1, 0}, {0, 0},
                                                    {0, 0}, {0, 1}, {0, 0}, {0, 0}};
  XCTAssertEqualObjects([self runWithNumSteps:1 sets:one_run], @"01001001");
  XCTAssertEqualObjects([self runWithNumSteps:2 sets:one_run], @"01011011");

  // The same if the tensors differ only in the offset or in the texture view of the same buffer.
  for (Storage storage : {Storage::kBufferSlices, Storage::kTextureViews, Storage::kTextures}) {
    XCTAssertEqualObjects([self runWithNumSteps:0 sets:one_run storage:storage], @"00000000");
    XCTAssertEqualObjects([self runWithNumSteps:1 sets:one_run storage:storage], @"01001001");
    XCTAssertEqualObjects([self runWithNumSteps:2 sets:one_run storage:storage], @"01011011");
  }
}

- (void)testSlicesOfAPrivateBufferAreNotMixedUp {
  // The CPU has no access to this buffer: with Metal API validation, reading its address aborts.
  id<MTLBuffer> buffer = [_device newBufferWithLength:512 options:MTLResourceStorageModePrivate];
  auto backend = [self makeBackendWithNumSteps:1];
  Graph graph = [self makeGraphWithBackend:backend.get()];
  Tensor inputs[2];
  for (int i = 0; i < 2; ++i) {
    inputs[i] = {buffer, i * size_t{256}, std::make_unique<CountingTensor>()};
    [self createTensor:inputs[i] storage:Storage::kBufferSlices];
    const std::vector<float> data(kNumFloats, i);
    ASSERT_OK(inputs[i].tensor->WriteData(backend->command_queue(), data.data(),
                                          /*wait_for_completion=*/true));
  }
  Tensor output = [self makeTensor];
  const std::vector<int> runs = {0, 0, 1, 1, 0};
  const std::vector<int> num_prepared_dispatches = {0, 1, 1, 2, 2};
  for (int run = 0; run < runs.size(); ++run) {
    output.Fill(-1);
    [self dispatch:graph input:inputs[runs[run]] output:output];
    ASSERT_OK(backend->WaitForCompletion());
    XCTAssertTrue(output.Holds(runs[run] + kNumNodes), @"run %d", run);
    XCTAssertEqual(graph.num_prepared_dispatches(), num_prepared_dispatches[run]);
  }
}

- (void)testTensorsOfAnotherShapeAreEncodedAgain {
  // The same tensor and buffer each time. The second shape has two columns, which start at
  // multiples of four floats, so its last two elements are elsewhere in the buffer.
  const ::ml_drift::BHWC shapes[] = {::ml_drift::BHWC(1, 1, 1, 4), ::ml_drift::BHWC(1, 1, 2, 2)};
  const std::vector<float> elements[] = {{0, 1, 2, 3}, {0, 1, 4, 5}};
  auto backend = [self makeBackendWithNumSteps:1];
  Graph graph = [self makeGraphWithBackend:backend.get()];
  id<MTLBuffer> buffer = [_device newBufferWithLength:8 * sizeof(float)
                                              options:MTLResourceStorageModeShared];
  Tensor input = [self makeTensorWithBuffer:buffer];
  std::iota(input.data(), input.data() + 8, 0);
  Tensor output = [self makeTensor];
  const std::vector<int> runs = {0, 0, 1, 1, 0};
  const std::vector<int> num_prepared_dispatches = {0, 1, 1, 2, 2};
  for (int run = 0; run < runs.size(); ++run) {
    ASSERT_OK(::ml_drift::metal::CreateTensorSharedBuffer(
        input.buffer,
        ::ml_drift::CreateBhwcTensorDescriptor(::ml_drift::DataType::kFloat32,
                                               TensorStorageType::kBuffer, shapes[runs[run]]),
        input.tensor.get()));
    output.Fill(-1);
    [self dispatch:graph input:input output:output];
    ASSERT_OK(backend->WaitForCompletion());
    for (int i = 0; i < kNumFloats; ++i) {
      XCTAssertEqual(output.data()[i], elements[runs[run]][i] + kNumNodes, @"run %d element %d",
                     run, i);
    }
    XCTAssertEqual(graph.num_prepared_dispatches(), num_prepared_dispatches[run]);
  }
}

- (void)testPreparedCommandBuffersRunOnceAndInOrder {
  // Each run reads the output of the run before it, in place if there is one tensor, and only the
  // last one is waited for.
  for (int numTensors : {1, 2}) {
    for (int numSteps : {0, 1, 2}) {
      auto backend = [self makeBackendWithNumSteps:numSteps];
      Graph graph = [self makeGraphWithBackend:backend.get()];
      Tensor tensors[] = {[self makeTensor], [self makeTensor]};
      tensors[0].Fill(0);
      constexpr int kNumRuns = 100;
      for (int run = 0; run < kNumRuns; ++run) {
        @autoreleasepool {
          [self dispatch:graph
                   input:tensors[run % numTensors]
                  output:tensors[(run + 1) % numTensors]];
        }
      }
      ASSERT_OK(backend->WaitForCompletion());
      XCTAssertTrue(tensors[0].Holds(kNumRuns * kNumNodes), @"tensors %d steps %d", numTensors,
                    numSteps);
      XCTAssertEqual(graph.num_prepared_dispatches(),
                     numSteps >= numTensors ? kNumRuns - numTensors : 0);
    }
  }
}

- (void)testLongGraphsUsePreparedCommandBuffers {
  // Each run reads the output of the run before it, in place.
  for (int numSteps : {0, 1}) {
    auto backend = [self makeBackendWithNumSteps:numSteps];
    Graph graph = [self makeGraphWithBackend:backend.get()
                                    numNodes:kNumManyNodes
                                      addend:1
                             externalTensors:YES];
    Tensor tensor = [self makeTensor];
    tensor.Fill(0);
    constexpr int kNumRuns = 10;
    for (int run = 0; run < kNumRuns; ++run) {
      [self dispatch:graph input:tensor output:tensor];
    }
    ASSERT_OK(backend->WaitForCompletion());
    XCTAssertTrue(tensor.Holds(kNumRuns * kNumManyNodes), @"steps %d", numSteps);
    XCTAssertEqual(graph.num_prepared_dispatches(), numSteps > 0 ? kNumRuns - 1 : 0);
  }
}

- (void)testPartlyEncodedGraphsAreNotUsed {
  // The first dispatch creates three command buffers for the graph, then the two prepared ones.
  // One of those is missing, or the last encoder in the second one.
  enum Missing { kFirstCommandBuffer, kSecondCommandBuffer, kLastEncoder };
  for (Missing missing : {kFirstCommandBuffer, kSecondCommandBuffer, kLastEncoder}) {
    CreationBlock pass_encoder = ^id(int call, id encoder) {
      if (call == 1) {
        return encoder;
      }
      [encoder endEncoding];
      return nil;
    };
    CreationBlock pass_command_buffer = ^id(int call, id command_buffer) {
      if (call != (missing == kFirstCommandBuffer ? 4 : 5)) {
        return command_buffer;
      }
      return missing == kLastEncoder
                 ? [[CreationProxy alloc] initWithTarget:command_buffer block:pass_encoder]
                 : nil;
    };
    id queue = [[CreationProxy alloc] initWithTarget:GpuBackendMetal::CreateCommandQueue(_device)
                                               block:pass_command_buffer];
    GpuBackendMetalTestPeer::AllowPreparation(queue);
    auto backend = [self makeBackendWithNumSteps:1];
    backend->set_command_queue(queue);
    Graph graph = [self makeGraphWithBackend:backend.get()
                                    numNodes:kNumManyNodes
                                      addend:1
                             externalTensors:YES];
    Tensor tensor = [self makeTensor];
    tensor.Fill(0);
    for (int run = 0; run < 3; ++run) {
      [self dispatch:graph input:tensor output:tensor];
      ASSERT_OK(backend->WaitForCompletion());
      XCTAssertTrue(tensor.Holds((run + 1) * kNumManyNodes), @"missing %d run %d", missing, run);
      XCTAssertEqual(graph.num_prepared_dispatches(), run == 2 ? 1 : 0);
    }
  }
}

- (void)testNothingIsPreparedOnOtherCommandQueues {
  // The two command buffers of a prepared graph would fill this queue, and block the next one
  // forever.
  auto backend = [self makeBackendWithNumSteps:2];
  backend->set_command_queue([_device newCommandQueueWithMaxCommandBufferCount:2]);
  Graph graph = [self makeGraphWithBackend:backend.get()
                                  numNodes:kNumManyNodes
                                    addend:1
                           externalTensors:YES];
  Tensor tensor = [self makeTensor];
  tensor.Fill(0);
  constexpr int kNumRuns = 5;
  for (int run = 0; run < kNumRuns; ++run) {
    [self dispatch:graph input:tensor output:tensor];
  }
  ASSERT_OK(backend->WaitForCompletion());
  XCTAssertTrue(tensor.Holds(kNumRuns * kNumManyNodes));
  XCTAssertEqual(graph.num_prepared_dispatches(), 0);
}

- (void)testBackendsShareTheRoomOnACommandQueue {
  id<MTLCommandQueue> queue = GpuBackendMetal::CreateCommandQueue(_device);
  Tensor input = [self makeTensor];
  input.Fill(1);
  std::vector<Tensor> outputs = [self makeTensors:4 storage:Storage::kBuffers];
  std::vector<std::unique_ptr<GpuBackendMetal>> backends;
  std::vector<Graph> graphs;
  // Every run has another output, so that no prepared graph is used.
  auto run_all = [&](int i) {
    for (Tensor& output : outputs) {
      output.Fill(-1);
      [self dispatch:graphs[i] input:input output:output];
    }
    ASSERT_OK(backends[i]->WaitForCompletion());
    for (const Tensor& output : outputs) {
      XCTAssertTrue(output.Holds(1 + kNumManyNodes));
    }
    return GpuBackendMetalTestPeer::NumPreparedGraphs(*backends[i]);
  };
  for (int i = 0; i < 6; ++i) {
    backends.push_back([self makeBackendWithNumSteps:4]);
    backends[i]->set_command_queue(queue);
    graphs.push_back([self makeGraphWithBackend:backends[i].get()
                                       numNodes:kNumManyNodes
                                         addend:1
                                externalTensors:YES]);
    // 16 graphs, with two command buffers each, for all of them.
    XCTAssertEqual(run_all(i), i < 4 ? 4 : 0);
  }

  // A backend still replaces its own graphs.
  Tensor other_output = [self makeTensor];
  [self dispatch:graphs[3] input:input output:other_output];
  ASSERT_OK(backends[3]->WaitForCompletion());
  XCTAssertTrue(other_output.Holds(1 + kNumManyNodes));
  other_output.Fill(-1);
  [self dispatch:graphs[3] input:input output:other_output];
  ASSERT_OK(backends[3]->WaitForCompletion());
  XCTAssertTrue(other_output.Holds(1 + kNumManyNodes));
  XCTAssertEqual(graphs[3].num_prepared_dispatches(), 1);

  graphs[0].context.reset();  // Drops its prepared graphs.
  XCTAssertEqual(run_all(5), 4);
}

- (void)testBackendsCanDispatchBeforeAnyOfThemWaits {
  // Each backend holds a command buffer until it waits, and Metal's default is 64 on a queue. The
  // prepared graphs must not take any of these places, or a later backend would block forever. Four
  // backends prepare as many graphs as the queue allows, with two command buffers each.
  constexpr int kNumBackends = 64;
  const auto num_nodes = [](int i) { return i < 4 ? kNumManyNodes : kNumNodes; };
  id<MTLCommandQueue> queue = GpuBackendMetal::CreateCommandQueue(_device);
  Tensor input = [self makeTensor];
  input.Fill(1);
  std::vector<std::unique_ptr<GpuBackendMetal>> backends;
  std::vector<Graph> graphs;
  std::vector<std::vector<Tensor>> outputs;
  int64_t num_prepared_graphs = 0;
  for (int i = 0; i < kNumBackends; ++i) {
    backends.push_back([self makeBackendWithNumSteps:4]);
    backends[i]->set_command_queue(queue);
    graphs.push_back([self makeGraphWithBackend:backends[i].get()
                                       numNodes:num_nodes(i)
                                         addend:1
                                externalTensors:YES]);
    // Every run has another output, so that no prepared graph is used.
    outputs.push_back([self makeTensors:4 storage:Storage::kBuffers]);
    for (Tensor& output : outputs[i]) {
      [self dispatch:graphs[i] input:input output:output];
    }
    num_prepared_graphs += GpuBackendMetalTestPeer::NumPreparedGraphs(*backends[i]);
  }
  XCTAssertEqual(num_prepared_graphs, 16);
  for (int i = 0; i < kNumBackends; ++i) {
    ASSERT_OK(backends[i]->WaitForCompletion());
    for (const Tensor& output : outputs[i]) {
      XCTAssertTrue(output.Holds(1 + num_nodes(i)), @"backend %d", i);
    }
  }
}

- (void)testSameTensorsAreNotBoundAgain {
  for (int numSteps : {0, 1}) {
    auto backend = [self makeBackendWithNumSteps:numSteps];
    Graph graph = [self makeGraphWithBackend:backend.get()];
    Tensor input = [self makeTensor];
    Tensor output = [self makeTensor];
    [self dispatch:graph input:input output:output];
    const int num_calls = input.tensor->num_calls();
    XCTAssertGreaterThan(num_calls, 0);
    [self dispatch:graph input:input output:output];
    XCTAssertEqual(input.tensor->num_calls(), numSteps == 0 ? 2 * num_calls : num_calls);

    // The same tensor with another buffer, as if a new tensor had the address of a destroyed one.
    input.buffer = [self makeTensor].buffer;
    input.Fill(1);
    ASSERT_OK(input.tensor->SetBufferHandle(input.buffer));
    [self dispatch:graph input:input output:output];
    ASSERT_OK(backend->WaitForCompletion());
    XCTAssertTrue(output.Holds(1 + kNumNodes));
  }
}

- (void)testFailedBindingsAreNotSkipped {
  for (int numSteps : {0, 1}) {
    auto backend = [self makeBackendWithNumSteps:numSteps];
    Graph graph = [self makeGraphWithBackend:backend.get()];
    Tensor input = [self makeTensor];
    Tensor output = [self makeTensor];
    input.Fill(1);
    [self dispatch:graph input:input output:output];

    // No tensor has this id, and the nodes read a buffer, not a texture.
    const ::ml_drift::ValueId unknown_id = graph.in_id + graph.out_id + 1;
    std::vector<Tensor> textures = [self makeTensors:1 storage:Storage::kTextures];
    for (int i = 0; i < 2; ++i) {
      XCTAssertTrue(absl::IsInvalidArgument(graph.context->BindSpatialTensor(unknown_id, nullptr)));
      XCTAssertFalse(graph.context->BindSpatialTensor(graph.in_id, textures[0].tensor.get()).ok());
      // The graph was prepared before these errors.
      ASSERT_OK(graph.context->Dispatch());
      XCTAssertEqual(graph.num_prepared_dispatches(), 0);
    }

    // The graph was prepared after the last error. The earlier runs are complete before the input
    // changes, so that only this one can write what is expected.
    ASSERT_OK(backend->WaitForCompletion());
    input.Fill(2);
    [self dispatch:graph input:input output:output];
    XCTAssertEqual(graph.num_prepared_dispatches(), 0);
    ASSERT_OK(backend->WaitForCompletion());
    XCTAssertTrue(output.Holds(2 + kNumNodes));
  }
}

- (void)testNewTensorsOfTheSameBuffersUsePreparedCommandBuffers {
  auto backend = [self makeBackendWithNumSteps:1];
  Graph graph = [self makeGraphWithBackend:backend.get()];
  Tensor inputs[] = {[self makeTensor], {}};
  inputs[1] = [self makeTensorWithBuffer:inputs[0].buffer];
  Tensor outputs[] = {[self makeTensor], {}};
  outputs[1] = [self makeTensorWithBuffer:outputs[0].buffer];
  for (int run = 0; run < 4; ++run) {
    inputs[0].Fill(run);
    [self dispatch:graph input:inputs[run % 2] output:outputs[run % 2]];
    ASSERT_OK(backend->WaitForCompletion());
    XCTAssertTrue(outputs[0].Holds(run + kNumNodes));
    XCTAssertEqual(graph.num_prepared_dispatches(), run);
    auto bound_input = graph.context->GetSpatialTensor(graph.in_id);
    ASSERT_OK(bound_input.status());
    XCTAssertTrue(*bound_input == inputs[run % 2].tensor.get());
  }
}

- (void)testGraphWithoutExternalTensorsUsesPreparedCommandBuffers {
  auto backend = [self makeBackendWithNumSteps:1];
  Graph graph = [self makeGraphWithBackend:backend.get()
                                  numNodes:kNumNodes
                                    addend:1
                           externalTensors:NO];
  for (int run = 0; run < 3; ++run) {
    const std::vector<float> input(kNumFloats, run);
    const absl::Span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(input.data()),
                                          kNumFloats * sizeof(float));
    ASSERT_OK(graph.context->WriteDataToWeightTensor(graph.in_id, bytes));
    ASSERT_OK(graph.context->Dispatch());
    ASSERT_OK(backend->WaitForCompletion());
    ::ml_drift::TensorDescriptor desc;
    ASSERT_OK(graph.context->ReadWeightTensorToDescriptor(graph.out_id, desc));
    std::vector<float> output(kNumFloats);
    desc.DownloadData(output.data());
    XCTAssertTrue(output == std::vector<float>(kNumFloats, run + kNumNodes));
    XCTAssertEqual(graph.num_prepared_dispatches(), run);
  }
}

- (void)testPassiveWaitDoesNotPrepareCommandBuffers {
  GpuBackendMetal backend(_metalDevice.get(), kGpuDelegateWaitTypePassive);
  backend.set_num_steps_of_command_buffer_preparations(2);
  Graph graph = [self makeGraphWithBackend:&backend];
  Tensor input = [self makeTensor];
  Tensor output = [self makeTensor];
  input.Fill(1);
  [self dispatch:graph input:input output:output];
  XCTAssertEqual(GpuBackendMetalTestPeer::NumSteps(backend), 0);
  ASSERT_OK(backend.WaitForCompletion());
  XCTAssertTrue(output.Holds(1 + kNumNodes));
}

- (void)testPendingCommandsRunBeforePreparedCommandBuffer {
  auto backend = [self makeBackendWithNumSteps:1];
  Graph graph = [self makeGraphWithBackend:backend.get()];
  Tensor source = [self makeTensor];
  Tensor input = [self makeTensor];
  Tensor output = [self makeTensor];
  source.Fill(1);
  input.Fill(0);
  [self dispatch:graph input:input output:output];
  // Like the conversion of an input, which is encoded into command_buffer() before Dispatch().
  id<MTLBlitCommandEncoder> encoder = [backend->command_buffer() blitCommandEncoder];
  [encoder copyFromBuffer:source.buffer
             sourceOffset:0
                 toBuffer:input.buffer
        destinationOffset:0
                     size:kNumFloats * sizeof(float)];
  [encoder endEncoding];
  [self dispatch:graph input:input output:output];
  ASSERT_OK(backend->WaitForCompletion());
  XCTAssertEqual(graph.num_prepared_dispatches(), 1);
  XCTAssertTrue(output.Holds(1 + kNumNodes));
}

- (void)testGraphsInTurnNeedTwoSteps {
  Tensor input = [self makeTensor];
  Tensor output = [self makeTensor];
  input.Fill(1);
  for (int numSteps : {1, 2}) {
    auto backend = [self makeBackendWithNumSteps:numSteps];
    // The graphs have the same tensor ids and buffers, and differ only in what they add.
    Graph graphs[] = {
        [self makeGraphWithBackend:backend.get() numNodes:kNumNodes addend:1 externalTensors:YES],
        [self makeGraphWithBackend:backend.get() numNodes:kNumNodes addend:2 externalTensors:YES]};
    XCTAssertEqual(graphs[0].in_id, graphs[1].in_id);
    XCTAssertEqual(graphs[0].out_id, graphs[1].out_id);
    for (int run = 0; run < 8; ++run) {
      [self dispatch:graphs[run % 2] input:input output:output];
      ASSERT_OK(backend->WaitForCompletion());
      XCTAssertTrue(output.Holds(1 + kNumNodes * (1 + run % 2)));
    }
    XCTAssertEqual(graphs[0].num_prepared_dispatches(), numSteps == 2 ? 3 : 0);
    XCTAssertEqual(graphs[1].num_prepared_dispatches(), numSteps == 2 ? 3 : 0);
  }
}

- (void)testDestroyedContextLeavesNoCommandBuffers {
  auto backend = [self makeBackendWithNumSteps:2];
  Tensor input = [self makeTensor];
  Tensor output = [self makeTensor];
  Graph kept = [self makeGraphWithBackend:backend.get()];
  [self dispatch:kept input:input output:output];
  ASSERT_OK(backend->WaitForCompletion());
  XCTAssertTrue(output.Holds(kNumNodes));
  output.Fill(-1);
  {
    Graph destroyed = [self makeGraphWithBackend:backend.get()];
    [self dispatch:destroyed input:input output:output];
    XCTAssertEqual(GpuBackendMetalTestPeer::NumPreparedGraphs(*backend), 2);
  }
  XCTAssertEqual(GpuBackendMetalTestPeer::NumPreparedGraphs(*backend), 1);
  ASSERT_OK(backend->WaitForCompletion());
  XCTAssertTrue(output.Holds(kNumNodes));
  input.Fill(1);
  [self dispatch:kept input:input output:output];
  XCTAssertEqual(kept.num_prepared_dispatches(), 1);
  ASSERT_OK(backend->WaitForCompletion());
  XCTAssertTrue(output.Holds(1 + kNumNodes));
}

- (void)testNewCommandQueueDropsPreparedCommandBuffers {
  auto backend = [self makeBackendWithNumSteps:1];
  Graph graph = [self makeGraphWithBackend:backend.get()];
  Tensor input = [self makeTensor];
  Tensor output = [self makeTensor];
  [self dispatch:graph input:input output:output];
  ASSERT_OK(backend->WaitForCompletion());
  XCTAssertTrue(output.Holds(kNumNodes));
  backend->set_command_queue(GpuBackendMetal::CreateCommandQueue(_device));
  for (int run = 0; run < 2; ++run) {
    input.Fill(1 + run);
    [self dispatch:graph input:input output:output];
    XCTAssertEqual(graph.num_prepared_dispatches(), run);
    ASSERT_OK(backend->WaitForCompletion());
    XCTAssertTrue(output.Holds(1 + run + kNumNodes));
  }
}

- (void)testAtMostFourPreparedGraphsAreKept {
  auto backend = [self makeBackendWithNumSteps:100];
  Graph graph = [self makeGraphWithBackend:backend.get()];
  Tensor input = [self makeTensor];
  input.Fill(1);
  std::vector<Tensor> outputs;
  for (int run = 0; run < 10; ++run) {
    outputs.push_back([self makeTensor]);
    [self dispatch:graph input:input output:outputs.back()];
  }
  XCTAssertEqual(GpuBackendMetalTestPeer::NumPreparedGraphs(*backend), 4);
  ASSERT_OK(backend->WaitForCompletion());
  for (const Tensor& output : outputs) {
    XCTAssertTrue(output.Holds(1 + kNumNodes));
  }
}

@end
