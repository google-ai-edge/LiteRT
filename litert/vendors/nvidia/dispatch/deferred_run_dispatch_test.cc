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

// The invocations that return before they complete
// (LiteRtDispatchNvidiaDeferBegin), on the dispatch library itself: needs a
// GPU and the TensorRT-RTX runtime.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/dispatch/deferred_run_c_api.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_copy_c_api.h"
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_reference.h"

namespace litert::nvidia {
namespace {

constexpr int kChannels = 48;
constexpr int kTaps = 4;
constexpr int kTokens = kTaps - 1;
// The floats of the graph's input, of its output, and of its state.
constexpr size_t kFloats = size_t{kTokens} * kChannels;
// The runs of RunWithSwappingStates().
constexpr int kSwappingRuns = 6;

// Sets an environment variable for the lifetime of the object.
class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      previous_ = previous;
    }
    setenv(name, value, 1);
  }
  ~ScopedEnvVar() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

// What the runtime knows of a tensor buffer.
struct TestBuffer {
  LiteRtTensorBufferType buffer_type = kNvidiaCudaTensorBufferType;
  LiteRtRankedTensorType tensor_type{};
  HwMemoryInfoPtr hw_info = nullptr;
  void* device_ptr = nullptr;
  size_t packed_size = 0;
  // The memory of a host-memory buffer.
  std::vector<uint8_t> host_bytes;
  LiteRtTensorBufferHandle registered_handle = 0;

  LiteRtTensorBuffer buffer() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

TestBuffer* AsTestBuffer(LiteRtTensorBuffer buffer) {
  return reinterpret_cast<TestBuffer*>(buffer);
}

// The runtime's side of the tensor buffers, over TestBuffer.
LiteRtRuntimeContext RuntimeContext() {
  LiteRtRuntimeContext context{};
  context.create_tensor_buffer_requirements =
      LiteRtCreateTensorBufferRequirements;
  context.get_environment_options = [](LiteRtEnvironment,
                                       LiteRtEnvironmentOptions*) {
    return kLiteRtStatusErrorNotFound;
  };
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer buffer,
                                      LiteRtTensorBufferType* type) {
    *type = AsTestBuffer(buffer)->buffer_type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buffer,
                                             LiteRtRankedTensorType* type) {
    *type = AsTestBuffer(buffer)->tensor_type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_size = [](LiteRtTensorBuffer buffer, size_t* size) {
    *size = AsTestBuffer(buffer)->packed_size;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_packed_size = [](LiteRtTensorBuffer buffer,
                                             size_t* size) {
    *size = AsTestBuffer(buffer)->packed_size;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_offset = [](LiteRtTensorBuffer, size_t* offset) {
    *offset = 0;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        TestBuffer* buf = AsTestBuffer(buffer);
        if (buf->buffer_type != kNvidiaCudaTensorBufferType) {
          return kLiteRtStatusErrorInvalidArgument;
        }
        *handle = buf->device_ptr;
        return kLiteRtStatusOk;
      };
  context.get_tensor_buffer_host_memory = [](LiteRtTensorBuffer buffer,
                                             void** host) {
    TestBuffer* buf = AsTestBuffer(buffer);
    if (buf->buffer_type != kLiteRtTensorBufferTypeHostMemory) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    *host = buf->host_bytes.data();
    return kLiteRtStatusOk;
  };
  // No buffer of the tests has an event.
  context.has_tensor_buffer_event = [](LiteRtTensorBuffer, bool* has) {
    *has = false;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_event = [](LiteRtTensorBuffer, LiteRtEvent*) {
    return kLiteRtStatusErrorNotFound;
  };
  context.wait_event = [](LiteRtEvent, int64_t) {
    return kLiteRtStatusErrorRuntimeFailure;
  };
  return context;
}

// y = x delayed through a state of kTaps - 1 rows, which the step rewrites.
struct DelayGraph {
  quant_test::Graph graph;
  std::vector<float> weight;

  DelayGraph() {
    weight.assign(static_cast<size_t>(kTaps) * kChannels, 0.0f);
    std::fill(weight.begin(), weight.begin() + kChannels, 1.0f);
    const auto f32 = kLiteRtElementTypeFloat32;
    auto& x = graph.Input("x", f32, {1, kTokens, kChannels});
    auto& state = graph.Input("kv_cache_c_0", f32, {1, kTaps - 1, kChannels});
    auto& w = graph.Tensor("weight", f32, {1, kTaps, kChannels});
    SetWeightsFromUnownedBuffer(
        w.Weights(),
        litert::BufferRef<uint8_t>(weight.data(), weight.size() * 4));
    auto& y = graph.Tensor("y", f32, {1, kTokens, kChannels});
    auto& state_out =
        graph.Tensor("kv_cache_c_0_out", f32, {1, kTaps - 1, kChannels});
    graph.Composite("odml.short_conv_step",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      attributes->Bool("is_gated", false);
                    },
                    {&x, &state, &w}, {&y, &state_out});
    graph.Output(y);
    graph.Output(state_out);
  }
};

// What the delay graph computes, step after step.
class Reference {
 public:
  Reference(const std::vector<float>& weight, std::vector<float> state)
      : weight_(weight), state_(std::move(state)) {}

  // Advances the state by a step on `x`, and returns the step's output.
  std::vector<float> Step(const std::vector<float>& x) {
    const LiteRtNvidiaShortConvParams conv = {kChannels, kTokens, kTaps,
                                              /*silu=*/0, /*channels_last=*/1};
    std::vector<float> y;
    std::vector<float> next_state;
    gated_delta_reference::ShortConv(conv, x, state_, weight_, std::nullopt, y,
                                     next_state);
    state_ = std::move(next_state);
    return y;
  }

  const std::vector<float>& state() const { return state_; }

 private:
  const std::vector<float>& weight_;
  std::vector<float> state_;
};

// kFloats small whole numbers around `base`.
std::vector<float> Floats(int base) {
  std::vector<float> values(kFloats);
  for (size_t i = 0; i < kFloats; ++i) {
    values[i] = static_cast<float>(base + static_cast<int>(i % 19) - 9);
  }
  return values;
}

std::vector<uint8_t> ToBytes(const std::vector<float>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<float> FromBytes(const std::vector<uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  return values;
}

// The counters are the process's: the tests compare them before and after.
LiteRtDispatchNvidiaDeferStats DeferStats() {
  LiteRtDispatchNvidiaDeferStats stats{};
  EXPECT_EQ(LiteRtDispatchNvidiaGetDeferStats(&stats), kLiteRtStatusOk);
  return stats;
}

// What the scopes did since `before`.
LiteRtDispatchNvidiaDeferStats Since(
    const LiteRtDispatchNvidiaDeferStats& before) {
  const LiteRtDispatchNvidiaDeferStats now = DeferStats();
  LiteRtDispatchNvidiaDeferStats since{};
  since.scopes = now.scopes - before.scopes;
  since.deferred_runs = now.deferred_runs - before.deferred_runs;
  since.joins = now.joins - before.joins;
  since.joins_that_found_runs =
      now.joins_that_found_runs - before.joins_that_found_runs;
  return since;
}

class DeferredRunDispatchTest : public ::testing::Test {
 protected:
  // An invocation context of the delay graph and the buffers attached to it.
  // The state is its input and its output.
  struct Step {
    LiteRtDispatchInvocationContext context = nullptr;
    TestBuffer* x = nullptr;
    TestBuffer* state = nullptr;
    TestBuffer* y = nullptr;
  };

  void SetUp() override {
    const LiteRtApiVersion version{LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                   LITERT_DISPATCH_ABI_VERSION_MINOR,
                                   LITERT_DISPATCH_ABI_VERSION_PATCH};
    LiteRtInterface raw_basic = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic, version,
                                           &raw_basic),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw_basic);
    ASSERT_NE(interface_, nullptr);

    LiteRtInterface raw_handlers = nullptr;
    ASSERT_EQ(
        LiteRtDispatchQueryInterface(kLiteRtInterfaceCustomTensorBufferHandlers,
                                     version, &raw_handlers),
        kLiteRtStatusOk);
    handlers_ = static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(
        raw_handlers);
    ASSERT_NE(handlers_, nullptr);

    ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
              kLiteRtStatusOk);
    initialized_ = true;
    ASSERT_EQ(interface_->device_context_create(&runtime_, nullptr, &device_),
              kLiteRtStatusOk);

    auto built = BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &delay_.graph.Get()));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    auto bytecode =
        PackTensorRtBytecode("delay", built->input_names, built->output_names,
                             built->engine.data(), built->engine.size());
    ASSERT_TRUE(bytecode.HasValue()) << bytecode.Error().Message();
    bytecode_ = std::move(*bytecode);
  }

  void TearDown() override {
    if (interface_ == nullptr || handlers_ == nullptr || !initialized_) {
      return;
    }
    // A case that failed inside a scope left it open: not for the next case.
    static_cast<void>(LiteRtDispatchNvidiaDeferEnd());
    for (LiteRtDispatchInvocationContext context : contexts_) {
      EXPECT_EQ(interface_->invocation_context_destroy(context),
                kLiteRtStatusOk);
    }
    for (TestBuffer& buf : buffers_) {
      if (buf.registered_handle != 0) {
        EXPECT_EQ(interface_->unregister_tensor_buffer(device_,
                                                       buf.registered_handle),
                  kLiteRtStatusOk);
      }
    }
    if (device_ != nullptr) {
      EXPECT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
    }
    for (TestBuffer& buf : buffers_) {
      if (buf.hw_info != nullptr) {
        EXPECT_EQ(handlers_->destroy_func(buf.hw_info), kLiteRtStatusOk);
      }
    }
    EXPECT_EQ(interface_->initialize(nullptr, nullptr, nullptr),
              kLiteRtStatusOk);
  }

  // A float32 buffer of `dims` in device memory.
  TestBuffer* AddCudaBuffer(std::initializer_list<int32_t> dims,
                            bool register_on_device) {
    TestBuffer* buf = AddBuffer(kNvidiaCudaTensorBufferType, dims);
    EXPECT_EQ(handlers_->create_func(
                  /*device_id=*/nullptr, /*queue_id=*/nullptr,
                  &buf->tensor_type, kNvidiaCudaTensorBufferType,
                  buf->packed_size, buf->packed_size, &buf->hw_info),
              kLiteRtStatusOk);
    if (buf->hw_info != nullptr) {
      buf->device_ptr = buf->hw_info->memory_handle;
    }
    if (register_on_device) {
      Register(buf);
    }
    return buf;
  }

  // A float32 buffer of `dims` in host memory, registered on the device.
  TestBuffer* AddHostBuffer(std::initializer_list<int32_t> dims) {
    TestBuffer* buf = AddBuffer(kLiteRtTensorBufferTypeHostMemory, dims);
    buf->host_bytes.assign(buf->packed_size, 0);
    Register(buf);
    return buf;
  }

  // Creates an invocation context of the delay graph with buffers of its own
  // attached; with `host_output`, its output is in host memory.
  void NewStep(Step* step, bool host_output = false) {
    step->x = AddCudaBuffer({1, kTokens, kChannels},
                            /*register_on_device=*/true);
    step->state = AddCudaBuffer({1, kTaps - 1, kChannels},
                                /*register_on_device=*/true);
    step->y = host_output ? AddHostBuffer({1, kTokens, kChannels})
                          : AddCudaBuffer({1, kTokens, kChannels},
                                          /*register_on_device=*/true);
    LiteRtMemBuffer bytecode_buffer{};
    bytecode_buffer.fd = -1;
    bytecode_buffer.base_addr = bytecode_.data();
    bytecode_buffer.size = bytecode_.size();
    ASSERT_EQ(interface_->invocation_context_create(
                  &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                  &bytecode_buffer, "delay", 2, 2, &step->context),
              kLiteRtStatusOk);
    contexts_.push_back(step->context);
    ASSERT_EQ(
        interface_->attach_input(step->context, 0, step->x->registered_handle),
        kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_input(step->context, 1,
                                       step->state->registered_handle),
              kLiteRtStatusOk);
    ASSERT_EQ(
        interface_->attach_output(step->context, 0, step->y->registered_handle),
        kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(step->context, 1,
                                        step->state->registered_handle),
              kLiteRtStatusOk);
  }

  // Destroys the context of `step` now, rather than at the end of the test.
  LiteRtStatus DestroyStep(Step* step) {
    contexts_.erase(
        std::remove(contexts_.begin(), contexts_.end(), step->context),
        contexts_.end());
    const LiteRtStatus status =
        interface_->invocation_context_destroy(step->context);
    step->context = nullptr;
    return status;
  }

  // Runs the delay graph kSwappingRuns times on a context of its own, from the
  // state Floats(10) and on the inputs Floats(20), Floats(40) and so on. The
  // state's input and its output are two buffers that swap roles from run to
  // run, so the context has two sets of bindings in turn. A scope is open from
  // run `first_run_in_scope` (1 is the first run) to the last; 0 opens none.
  // Appends the bytes of the output and of the state after each run.
  void RunWithSwappingStates(int first_run_in_scope,
                             std::vector<std::vector<uint8_t>>* outputs,
                             std::vector<std::vector<uint8_t>>* states) {
    Step step;
    ASSERT_NO_FATAL_FAILURE(NewStep(&step));
    TestBuffer* const state_buffers[2] = {
        step.state, AddCudaBuffer({1, kTaps - 1, kChannels},
                                  /*register_on_device=*/true)};
    WriteDeviceBytes(state_buffers[0], ToBytes(Floats(10)));
    // What no run may read: the first run writes this buffer.
    WriteDeviceBytes(state_buffers[1], ToBytes(Floats(500)));
    for (int run = 1; run <= kSwappingRuns; ++run) {
      SCOPED_TRACE(run);
      if (run == first_run_in_scope) {
        ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
      }
      TestBuffer* state_in = state_buffers[(run + 1) % 2];
      TestBuffer* state_out = state_buffers[run % 2];
      ASSERT_EQ(interface_->attach_input(step.context, 1,
                                         state_in->registered_handle),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_output(step.context, 1,
                                          state_out->registered_handle),
                kLiteRtStatusOk);
      WriteLockedBytes(step.x, ToBytes(Floats(20 * run)));
      ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
      // The read lock of the output waits for a run that returned early;
      // nothing is pending when the state is read past the dispatch library.
      outputs->push_back(ReadLockedBytes(step.y));
      states->push_back(ReadDeviceBytes(state_out));
    }
    if (first_run_in_scope != 0) {
      ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
    }
    ASSERT_EQ(DestroyStep(&step), kLiteRtStatusOk);
  }

  // Sets the state of `step` to that of `reference`, and takes the context
  // past its first two invocations, which complete before they return whether
  // a scope is open or not.
  void RunFirstTwo(const Step& step, Reference* reference) {
    WriteDeviceBytes(step.state, ToBytes(reference->state()));
    for (int i = 0; i < 2; ++i) {
      const std::vector<float> x = Floats(100 + 20 * i);
      WriteDeviceBytes(step.x, ToBytes(x));
      ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
      EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference->Step(x));
    }
  }

  // Writes and reads device memory past the dispatch library, which does not
  // wait for anything then: only for a buffer that no pending invocation
  // touches.
  void WriteDeviceBytes(TestBuffer* buf, const std::vector<uint8_t>& bytes) {
    ASSERT_EQ(bytes.size(), buf->packed_size);
    ASSERT_EQ(cudaMemcpy(buf->device_ptr, bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  std::vector<uint8_t> ReadDeviceBytes(TestBuffer* buf) {
    std::vector<uint8_t> out(buf->packed_size);
    EXPECT_EQ(cudaMemcpy(out.data(), buf->device_ptr, out.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  }

  // Writes and reads a buffer the way the runtime does: under a host lock.
  void WriteLockedBytes(TestBuffer* buf, const std::vector<uint8_t>& bytes) {
    ASSERT_EQ(bytes.size(), buf->packed_size);
    void* host = nullptr;
    ASSERT_EQ(handlers_->lock_func(buf->hw_info,
                                   kLiteRtTensorBufferLockModeWrite, &host),
              kLiteRtStatusOk);
    std::memcpy(host, bytes.data(), bytes.size());
    ASSERT_EQ(handlers_->unlock_func(buf->hw_info), kLiteRtStatusOk);
  }

  std::vector<uint8_t> ReadLockedBytes(TestBuffer* buf) {
    void* host = nullptr;
    EXPECT_EQ(handlers_->lock_func(buf->hw_info,
                                   kLiteRtTensorBufferLockModeRead, &host),
              kLiteRtStatusOk);
    std::vector<uint8_t> out(buf->packed_size);
    if (host != nullptr) {
      std::memcpy(out.data(), host, buf->packed_size);
    }
    EXPECT_EQ(handlers_->unlock_func(buf->hw_info), kLiteRtStatusOk);
    return out;
  }

  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  const LiteRtCustomTensorBufferHandlersDef_V1* handlers_ = nullptr;
  bool initialized_ = false;
  LiteRtDispatchDeviceContext device_ = nullptr;
  DelayGraph delay_;
  // The delay graph's engine, as the compiler plugin hands it to the dispatch
  // library. The contexts read it while they live.
  std::vector<uint8_t> bytecode_;
  std::vector<LiteRtDispatchInvocationContext> contexts_;
  std::deque<TestBuffer> buffers_;

 private:
  TestBuffer* AddBuffer(LiteRtTensorBufferType buffer_type,
                        std::initializer_list<int32_t> dims) {
    TestBuffer buf;
    buf.buffer_type = buffer_type;
    buf.tensor_type.element_type = kLiteRtElementTypeFloat32;
    buf.tensor_type.layout.rank = static_cast<uint32_t>(dims.size());
    std::copy(dims.begin(), dims.end(), buf.tensor_type.layout.dimensions);
    const auto packed = litert::internal::GetNumPackedBytes(buf.tensor_type);
    EXPECT_TRUE(packed.HasValue());
    buf.packed_size = packed.HasValue() ? *packed : 0;
    buffers_.push_back(std::move(buf));
    return &buffers_.back();
  }

  void Register(TestBuffer* buf) {
    EXPECT_EQ(interface_->register_tensor_buffer(device_, buf->buffer(),
                                                 &buf->registered_handle),
              kLiteRtStatusOk);
  }
};

TEST_F(DeferredRunDispatchTest,
       DefaultOffWithoutAScopeEveryInvocationCompletesBeforeItReturns) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  Reference reference(delay_.weight, Floats(10));
  WriteDeviceBytes(step.state, ToBytes(reference.state()));
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  for (int i = 0; i < 5; ++i) {
    SCOPED_TRACE(i);
    const std::vector<float> x = Floats(20 + 20 * i);
    WriteDeviceBytes(step.x, ToBytes(x));
    ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
    EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
    EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());
  }

  const LiteRtDispatchNvidiaDeferStats since = Since(before);
  EXPECT_EQ(since.scopes, 0u);
  EXPECT_EQ(since.deferred_runs, 0u);
  EXPECT_EQ(since.joins, 0u);
  EXPECT_EQ(since.joins_that_found_runs, 0u);
}

TEST_F(DeferredRunDispatchTest, ScopesDoNotNestAndAnEndNeedsABegin) {
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  EXPECT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusErrorRuntimeFailure);
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_EQ(LiteRtDispatchNvidiaGetDeferStats(nullptr),
            kLiteRtStatusErrorInvalidArgument);

  const LiteRtDispatchNvidiaDeferStats since = Since(before);
  EXPECT_EQ(since.scopes, 1u);
  EXPECT_EQ(since.deferred_runs, 0u);
}

TEST_F(DeferredRunDispatchTest,
       TheFirstTwoInvocationsOfAContextCompleteBeforeTheyReturn) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  Reference reference(delay_.weight, Floats(10));
  WriteDeviceBytes(step.state, ToBytes(reference.state()));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  for (int i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    const std::vector<float> x = Floats(20 + 20 * i);
    WriteDeviceBytes(step.x, ToBytes(x));
    ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
    EXPECT_EQ(Since(before).deferred_runs, 0u);
    EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
  }
  // The third one returns early.
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 1u);

  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());
}

TEST_F(DeferredRunDispatchTest,
       InvocationsInAScopeEqualTheBlockingOnesBitForBit) {
  constexpr int kSteps = 6;
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  const std::vector<float> state0 = Floats(10);

  // Without a scope. The input is written and the output read under host
  // locks, as the runtime does.
  Reference reference(delay_.weight, state0);
  WriteDeviceBytes(step.state, ToBytes(state0));
  std::vector<std::vector<uint8_t>> blocking_y;
  for (int i = 0; i < kSteps; ++i) {
    SCOPED_TRACE(i);
    const std::vector<float> x = Floats(20 + 20 * i);
    WriteLockedBytes(step.x, ToBytes(x));
    ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
    blocking_y.push_back(ReadLockedBytes(step.y));
    EXPECT_EQ(FromBytes(blocking_y.back()), reference.Step(x));
  }
  const std::vector<uint8_t> blocking_state = ReadDeviceBytes(step.state);
  EXPECT_EQ(FromBytes(blocking_state), reference.state());

  // The same steps from the same state in a scope: every invocation returns
  // early, and the read lock of its output waits for it.
  WriteDeviceBytes(step.state, ToBytes(state0));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();
  for (int i = 0; i < kSteps; ++i) {
    SCOPED_TRACE(i);
    WriteLockedBytes(step.x, ToBytes(Floats(20 + 20 * i)));
    ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
    EXPECT_EQ(ReadLockedBytes(step.y), blocking_y[i]);
  }
  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);

  const LiteRtDispatchNvidiaDeferStats since = Since(before);
  EXPECT_EQ(since.deferred_runs, uint64_t{kSteps});
  EXPECT_EQ(since.joins_that_found_runs, uint64_t{kSteps});
  EXPECT_EQ(ReadDeviceBytes(step.state), blocking_state);
}

TEST_F(DeferredRunDispatchTest, AReadLockOfAnOutputWaitsForTheInvocation) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  Reference reference(delay_.weight, Floats(10));
  ASSERT_NO_FATAL_FAILURE(RunFirstTwo(step, &reference));
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 1u);
  EXPECT_EQ(Since(before).joins_that_found_runs, 0u);

  EXPECT_EQ(FromBytes(ReadLockedBytes(step.y)), reference.Step(x));
  EXPECT_EQ(Since(before).joins_that_found_runs, 1u);

  // Nothing is left for the end of the scope.
  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 1u);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());
}

TEST_F(DeferredRunDispatchTest, AWriteLockOfAnInputWaitsForTheInvocation) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  Reference reference(delay_.weight, Floats(10));
  ASSERT_NO_FATAL_FAILURE(RunFirstTwo(step, &reference));
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 1u);
  // The next step's input: not before this step has read its own.
  WriteLockedBytes(step.x, ToBytes(Floats(80)));
  EXPECT_EQ(Since(before).joins_that_found_runs, 1u);

  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());
}

TEST_F(DeferredRunDispatchTest,
       ALockOfABufferTheInvocationDoesNotTouchDoesNotWait) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  TestBuffer* other = AddCudaBuffer({1, kTokens, kChannels},
                                    /*register_on_device=*/false);
  Reference reference(delay_.weight, Floats(10));
  ASSERT_NO_FATAL_FAILURE(RunFirstTwo(step, &reference));
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 1u);
  const std::vector<uint8_t> other_bytes = ToBytes(Floats(300));
  WriteLockedBytes(other, other_bytes);
  EXPECT_EQ(ReadLockedBytes(other), other_bytes);
  // Two locks and two unlocks asked, and none of them waited.
  EXPECT_EQ(Since(before).joins, 4u);
  EXPECT_EQ(Since(before).joins_that_found_runs, 0u);

  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 1u);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());
}

TEST_F(DeferredRunDispatchTest, TheNextInvocationWaitsForTheOneBefore) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  Reference reference(delay_.weight, Floats(10));
  ASSERT_NO_FATAL_FAILURE(RunFirstTwo(step, &reference));
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  // Twice on the same input: the second one starts from the state the first
  // one leaves.
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 0u);
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 2u);
  EXPECT_EQ(Since(before).joins_that_found_runs, 1u);

  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 2u);
  reference.Step(x);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());
}

TEST_F(DeferredRunDispatchTest, TheEndOfTheScopeWaitsForTheInvocation) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  Reference reference(delay_.weight, Floats(10));
  ASSERT_NO_FATAL_FAILURE(RunFirstTwo(step, &reference));
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);

  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);

  const LiteRtDispatchNvidiaDeferStats since = Since(before);
  EXPECT_EQ(since.scopes, 1u);
  EXPECT_EQ(since.deferred_runs, 1u);
  EXPECT_EQ(since.joins, 1u);
  EXPECT_EQ(since.joins_that_found_runs, 1u);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());

  // Outside the scope again: complete at the return.
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 1u);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
}

TEST_F(DeferredRunDispatchTest, DeviceCopiesWaitForTheInvocation) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  TestBuffer* y_copy = AddCudaBuffer({1, kTokens, kChannels},
                                     /*register_on_device=*/false);
  TestBuffer* state_copy = AddCudaBuffer({1, kTaps - 1, kChannels},
                                         /*register_on_device=*/false);
  Reference reference(delay_.weight, Floats(10));
  ASSERT_NO_FATAL_FAILURE(RunFirstTwo(step, &reference));
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  // A copy of the output that the caller does not wait for.
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 1u);
  const LiteRtDispatchNvidiaTensorBufferCopy copy_y{
      step.y->buffer(), 0, y_copy->buffer(), 0, step.y->packed_size};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy_y, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 1u);
  ASSERT_EQ(LiteRtDispatchNvidiaJoinTensorBufferCopies(), kLiteRtStatusOk);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(y_copy)), reference.Step(x));

  // A copy of the state that the caller waits for.
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 2u);
  const LiteRtDispatchNvidiaTensorBufferCopy copy_state{
      step.state->buffer(), 0, state_copy->buffer(), 0,
      step.state->packed_size};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(&copy_state, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 2u);
  reference.Step(x);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(state_copy)), reference.state());

  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 2u);
}

TEST_F(DeferredRunDispatchTest,
       AClearAndTheEndOfTheContextWaitForTheInvocation) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step));
  TestBuffer* other = AddCudaBuffer({1, kTokens, kChannels},
                                    /*register_on_device=*/false);
  Reference reference(delay_.weight, Floats(10));
  ASSERT_NO_FATAL_FAILURE(RunFirstTwo(step, &reference));
  const std::vector<float> x = Floats(60);
  WriteDeviceBytes(step.x, ToBytes(x));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  // A clear queues work on the device, whichever buffer it clears.
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 1u);
  ASSERT_EQ(handlers_->clear_func(other->hw_info), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 1u);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));

  // The context goes away under its pending invocation: not before the
  // invocation is done.
  ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).deferred_runs, 2u);
  ASSERT_EQ(DestroyStep(&step), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 2u);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.y)), reference.Step(x));
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());

  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 2u);
}

// LITERT_NVIDIA_DISPATCH_CUDA_GRAPH=own: a context captures its step in a
// graph of its own at the second run of each set of bindings, and replays the
// graph from the third. With two sets in turn, runs 1 and 2 run directly, runs
// 3 and 4 capture, runs 5 and 6 replay.
TEST_F(DeferredRunDispatchTest, ARunThatCapturesItsOwnStepGraphInAScope) {
  // Read when a context is created.
  const ScopedEnvVar own_graph("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "own");

  std::vector<std::vector<uint8_t>> blocking_outputs;
  std::vector<std::vector<uint8_t>> blocking_states;
  ASSERT_NO_FATAL_FAILURE(RunWithSwappingStates(
      /*first_run_in_scope=*/0, &blocking_outputs, &blocking_states));

  // The same runs on another context, in a scope from the first run that can
  // return early: the captures and the replays do.
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();
  std::vector<std::vector<uint8_t>> outputs;
  std::vector<std::vector<uint8_t>> states;
  ASSERT_NO_FATAL_FAILURE(
      RunWithSwappingStates(/*first_run_in_scope=*/3, &outputs, &states));
  const LiteRtDispatchNvidiaDeferStats since = Since(before);
  EXPECT_EQ(since.scopes, 1u);
  EXPECT_EQ(since.deferred_runs, 4u);
  EXPECT_EQ(since.joins_that_found_runs, 4u);

  ASSERT_EQ(blocking_outputs.size(), size_t{kSwappingRuns});
  ASSERT_EQ(blocking_states.size(), size_t{kSwappingRuns});
  ASSERT_EQ(outputs.size(), size_t{kSwappingRuns});
  ASSERT_EQ(states.size(), size_t{kSwappingRuns});
  Reference reference(delay_.weight, Floats(10));
  for (int run = 1; run <= kSwappingRuns; ++run) {
    SCOPED_TRACE(run);
    EXPECT_EQ(FromBytes(blocking_outputs[run - 1]),
              reference.Step(Floats(20 * run)));
    EXPECT_EQ(FromBytes(blocking_states[run - 1]), reference.state());
    // Bit for bit what the runs give without a scope.
    EXPECT_EQ(outputs[run - 1], blocking_outputs[run - 1]);
    EXPECT_EQ(states[run - 1], blocking_states[run - 1]);
  }
}

// The last test: the only one with a host-memory buffer.
TEST_F(DeferredRunDispatchTest,
       AnInvocationWithAHostMemoryOutputCompletesBeforeItReturns) {
  Step step;
  ASSERT_NO_FATAL_FAILURE(NewStep(&step, /*host_output=*/true));
  Reference reference(delay_.weight, Floats(10));
  WriteDeviceBytes(step.state, ToBytes(reference.state()));
  ASSERT_EQ(LiteRtDispatchNvidiaDeferBegin(), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaDeferStats before = DeferStats();

  for (int i = 0; i < 5; ++i) {
    SCOPED_TRACE(i);
    const std::vector<float> x = Floats(20 + 20 * i);
    WriteDeviceBytes(step.x, ToBytes(x));
    ASSERT_EQ(interface_->invoke(step.context), kLiteRtStatusOk);
    // The output is in the caller's memory when the invocation returns.
    EXPECT_EQ(FromBytes(step.y->host_bytes), reference.Step(x));
  }
  EXPECT_EQ(Since(before).deferred_runs, 0u);

  ASSERT_EQ(LiteRtDispatchNvidiaDeferEnd(), kLiteRtStatusOk);
  EXPECT_EQ(Since(before).joins_that_found_runs, 0u);
  EXPECT_EQ(FromBytes(ReadDeviceBytes(step.state)), reference.state());
}

}  // namespace
}  // namespace litert::nvidia
