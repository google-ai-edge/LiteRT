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

// A state that a plugin updates in place, through the dispatch: the delay
// stage of a mixer (odml.short_conv_step over an FP32 state), compiled by the
// graph builder and run through the public dispatch function table. The
// builder marks the state's output as written over the state's input. A
// runtime that binds both to one buffer, as LiteRT-LM does, gets the update
// in that buffer, with no buffer of the dispatch's own; one that binds the
// output elsewhere gets the new state there, through a buffer of the
// dispatch's when that memory is another input's.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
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
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_reference.h"

namespace litert::nvidia {
namespace {

// A step of 3 rows of 48 channels through 4 taps: the rows and the state
// (3 rows of history) have the same bytes, so one's buffer can stand in for
// the other's.
constexpr int kChannels = 48;
constexpr int kTaps = 4;
constexpr int kTokens = kTaps - 1;
constexpr auto kCudaBufferType = static_cast<LiteRtTensorBufferType>(
    kLiteRtTensorBufferTypeUserCustomBuffer + 1);

// Only buffer metadata is mocked: a device allocation of the size LiteRT
// packs the tensor's type into. TensorRT, the engine and the dispatch
// function table are real.
struct TestBuffer {
  void* device_ptr = nullptr;
  LiteRtRankedTensorType type{};
  size_t bytes = 0;
  LiteRtTensorBufferHandle handle = 0;

  LiteRtTensorBuffer buffer() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

LiteRtRuntimeContext RuntimeContext() {
  LiteRtRuntimeContext context{};
  context.create_tensor_buffer_requirements =
      LiteRtCreateTensorBufferRequirements;
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer,
                                      LiteRtTensorBufferType* type) {
    *type = kCudaBufferType;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buffer,
                                             LiteRtRankedTensorType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_size = [](LiteRtTensorBuffer buffer, size_t* size) {
    *size = reinterpret_cast<TestBuffer*>(buffer)->bytes;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_packed_size = context.get_tensor_buffer_size;
  context.get_tensor_buffer_offset = [](LiteRtTensorBuffer, size_t* offset) {
    *offset = 0;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        *handle = reinterpret_cast<TestBuffer*>(buffer)->device_ptr;
        return kLiteRtStatusOk;
      };
  return context;
}

// The process's stderr, where LiteRT logs, while this lives: handed over (and
// printed) by Take, or printed when this goes, as on a failed assertion.
class StderrCapture {
 public:
  StderrCapture() { testing::internal::CaptureStderr(); }
  ~StderrCapture() {
    if (!taken_) Take();
  }
  std::string Take() {
    taken_ = true;
    const std::string log = testing::internal::GetCapturedStderr();
    std::fputs(log.c_str(), stderr);
    return log;
  }

 private:
  bool taken_ = false;
};

// How often `log` holds `text`.
int Count(const std::string& log, const std::string& text) {
  int count = 0;
  for (size_t at = log.find(text); at != std::string::npos;
       at = log.find(text, at + text.size())) {
    ++count;
  }
  return count;
}

// The delay stage's graph. Inputs: x [1, tokens, channels] and the state
// [1, taps - 1, channels]. Outputs: the delayed rows and the state.
struct DelayGraph {
  quant_test::Graph graph;
  std::vector<float> weight;

  DelayGraph() {
    // The oldest tap alone, at one: a row leaves as it entered, taps - 1 rows
    // later.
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

class InPlaceStateDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                            LITERT_DISPATCH_ABI_VERSION_MINOR,
                                            LITERT_DISPATCH_ABI_VERSION_PATCH},
                                           &raw_interface),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw_interface);
    ASSERT_NE(interface_, nullptr);
    ASSERT_EQ(interface_->device_context_create(&runtime_, nullptr, &device_),
              kLiteRtStatusOk);
  }

  void TearDown() override {
    for (auto& buffer : buffers_) {
      if (buffer.handle != 0) {
        EXPECT_EQ(interface_->unregister_tensor_buffer(device_, buffer.handle),
                  kLiteRtStatusOk);
      }
    }
    if (device_) {
      EXPECT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
    }
    for (auto& buffer : buffers_) {
      cudaFree(buffer.device_ptr);
    }
  }

  // A registered FLOAT32 buffer of the bytes LiteRT packs the type into.
  TestBuffer* AddBuffer(std::initializer_list<int32_t> dims) {
    TestBuffer buffer;
    buffer.type.element_type = kLiteRtElementTypeFloat32;
    buffer.type.layout.rank = dims.size();
    std::copy(dims.begin(), dims.end(), buffer.type.layout.dimensions);
    const auto bytes = litert::internal::GetNumPackedBytes(buffer.type);
    EXPECT_TRUE(bytes.HasValue());
    buffer.bytes = bytes ? *bytes : 0;
    EXPECT_EQ(cudaMalloc(&buffer.device_ptr, buffer.bytes), cudaSuccess);
    buffers_.push_back(buffer);
    TestBuffer* added = &buffers_.back();
    EXPECT_EQ(interface_->register_tensor_buffer(device_, added->buffer(),
                                                 &added->handle),
              kLiteRtStatusOk);
    return added;
  }

  void Upload(TestBuffer* buffer, const std::vector<float>& host) {
    ASSERT_EQ(host.size() * sizeof(float), buffer->bytes);
    ASSERT_EQ(cudaMemcpy(buffer->device_ptr, host.data(), buffer->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  std::vector<float> Download(TestBuffer* buffer) {
    std::vector<float> host(buffer->bytes / sizeof(float));
    EXPECT_EQ(cudaMemcpy(host.data(), buffer->device_ptr, buffer->bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  LiteRtDispatchDeviceContext device_ = nullptr;
  // Stable addresses: the dispatch keeps the buffers' pointers.
  std::deque<TestBuffer> buffers_;
};

TEST_F(InPlaceStateDispatchTest, AMarkedStateStaysInItsInputsBuffer) {
  DelayGraph delay;
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &delay.graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), 2u);
  ASSERT_EQ(built->output_names.size(), 2u);
  // The state's output names the state's input, the rows nothing.
  EXPECT_EQ(InPlaceStateInput(built->output_names[0]), -1);
  ASSERT_EQ(InPlaceStateInput(built->output_names[1]), 1)
      << built->output_names[1];
  auto bytecode =
      PackTensorRtBytecode("delay", built->input_names, built->output_names,
                           built->engine.data(), built->engine.size());
  ASSERT_TRUE(bytecode.HasValue()) << bytecode.Error().Message();
  LiteRtMemBuffer bytecode_buffer{};
  bytecode_buffer.fd = -1;
  bytecode_buffer.base_addr = bytecode->data();
  bytecode_buffer.size = bytecode->size();

  TestBuffer* x = AddBuffer({1, kTokens, kChannels});
  TestBuffer* state = AddBuffer({1, kTaps - 1, kChannels});
  TestBuffer* y = AddBuffer({1, kTokens, kChannels});
  TestBuffer* other = AddBuffer({1, kTaps - 1, kChannels});
  ASSERT_EQ(x->bytes, state->bytes);

  const LiteRtNvidiaShortConvParams conv = {kChannels, kTokens, kTaps,
                                            /*silu=*/0, /*channels_last=*/1};
  // Whole numbers below 128: the engine's activations hold them exactly.
  uint32_t random = 99;
  const auto values = [&](size_t count) {
    std::vector<float> host(count);
    for (auto& value : host) {
      random = random * 1664525u + 1013904223u;
      value = static_cast<float>(static_cast<int>((random >> 8) % 201) - 100);
    }
    return host;
  };

  // Where the runtime binds the state's output: the state's own buffer, a
  // buffer of its own, or the buffer of the step's rows (another input).
  enum class Binding { kInPlace, kOwnBuffer, kOtherInput };
  for (const Binding binding :
       {Binding::kInPlace, Binding::kOwnBuffer, Binding::kOtherInput}) {
    SCOPED_TRACE(::testing::Message()
                 << "binding " << static_cast<int>(binding));
    StderrCapture capture;
    TestBuffer* state_out = binding == Binding::kInPlace     ? state
                            : binding == Binding::kOwnBuffer ? other
                                                             : x;
    LiteRtDispatchInvocationContext context = nullptr;
    ASSERT_EQ(interface_->invocation_context_create(
                  &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                  &bytecode_buffer, "delay", 2, 2, &context),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_input(context, 0, x->handle), kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_input(context, 1, state->handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(context, 0, y->handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(context, 1, state_out->handle),
              kLiteRtStatusOk);

    std::vector<float> history = values(state->bytes / sizeof(float));
    Upload(state, history);
    for (int step = 0; step < 4; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      const std::vector<float> rows = values(x->bytes / sizeof(float));
      Upload(x, rows);
      ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<float> want_rows, want_history;
      gated_delta_reference::ShortConv(conv, rows, history, delay.weight,
                                       std::nullopt, want_rows, want_history);
      EXPECT_EQ(Download(y), want_rows);
      EXPECT_EQ(Download(state_out), want_history);
      if (binding == Binding::kOwnBuffer) {
        // The state the step read is as it was.
        EXPECT_EQ(Download(state), history);
      }
      if (binding != Binding::kInPlace) {
        // In place the state stays in its buffer from step to step; a
        // runtime that binds the output elsewhere carries it over.
        Upload(state, want_history);
      }
      history = want_history;
    }
    EXPECT_EQ(interface_->invocation_context_destroy(context), kLiteRtStatusOk);

    // In its input's buffer the state is left there, said once. In a buffer
    // of its own it needs nothing. In another input's memory it is no update
    // in place: the engine writes it to a buffer of the dispatch's, as it
    // does for an output without the mark.
    const std::string log = capture.Take();
    EXPECT_EQ(Count(log, "is updated in place of input 1"),
              binding == Binding::kInPlace ? 1 : 0);
    EXPECT_EQ(Count(log, "shares an input's memory"),
              binding == Binding::kOtherInput ? 1 : 0);
  }
}

}  // namespace
}  // namespace litert::nvidia
