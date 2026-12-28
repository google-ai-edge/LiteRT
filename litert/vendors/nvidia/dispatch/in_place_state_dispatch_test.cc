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
// dispatch's when that memory is another input's. A state that has other
// readers (the windows that give it after each row of a step) carries no
// mark: bound to its input's buffer, it goes through a buffer of the
// dispatch's and is copied back.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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
#include "litert/vendors/nvidia/trtllm/qsa_reference.h"
#include "tflite/schema/schema_generated.h"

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

// The delay stage's graph for a step that also gives the state as it was
// after each row but the last: a window of the state and the rows,
// CONCATENATION(state, x), and a SLICE of it per state. Inputs: x and the
// state. Outputs: the delayed rows, the state, then the state after each row
// but the last.
struct RowStatesDelayGraph {
  quant_test::Graph graph;
  std::vector<float> weight;

  RowStatesDelayGraph() {
    weight.assign(static_cast<size_t>(kTaps) * kChannels, 0.0f);
    std::fill(weight.begin(), weight.begin() + kChannels, 1.0f);
    const auto f32 = kLiteRtElementTypeFloat32;
    const std::vector<int32_t> state_dims = {1, kTaps - 1, kChannels};
    auto& x = graph.Input("x", f32, {1, kTokens, kChannels});
    auto& state = graph.Input("kv_cache_c_0", f32, state_dims);
    auto& w = graph.Tensor("weight", f32, {1, kTaps, kChannels});
    SetWeightsFromUnownedBuffer(
        w.Weights(),
        litert::BufferRef<uint8_t>(weight.data(), weight.size() * 4));
    auto& y = graph.Tensor("y", f32, {1, kTokens, kChannels});
    auto& state_out = graph.Tensor("kv_cache_c_0_out", f32, state_dims);
    graph.Composite("odml.short_conv_step",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      attributes->Bool("is_gated", false);
                    },
                    {&x, &state, &w}, {&y, &state_out});
    auto& window =
        graph.Tensor("window", f32, {1, kTaps - 1 + kTokens, kChannels});
    auto& concatenate =
        graph.Op(kLiteRtOpCodeTflConcatenation, {&state, &x}, {&window});
    tflite::ConcatenationOptionsT concatenation;
    concatenation.axis = 1;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(concatenation));
    litert::internal::SetTflOptions(concatenate, std::move(options));
    graph.Output(y);
    graph.Output(state_out);
    for (int row = 0; row + 1 < kTokens; ++row) {
      const std::string suffix = std::to_string(row);
      auto& row_state = graph.Tensor(
          ("kv_cache_vstep" + suffix + "_c_0").c_str(), f32, state_dims);
      graph.Op(kLiteRtOpCodeTflSlice,
               {&window,
                &graph.Constant(("begin" + suffix).c_str(), {0, row + 1, 0}),
                &graph.Constant(("size" + suffix).c_str(), state_dims)},
               {&row_state});
      graph.Output(row_state);
    }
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

  // A registered buffer of `element_type` and `dims`, optionally carrying
  // transposed value-cache strides for logical [1, H, D, S] -> physical
  // [1, H, S, D].
  TestBuffer* AddTypedBuffer(LiteRtElementType element_type,
                             std::initializer_list<int32_t> dims,
                             bool transposed_strides = false) {
    TestBuffer buffer;
    buffer.type.element_type = element_type;
    buffer.type.layout.rank = dims.size();
    std::copy(dims.begin(), dims.end(), buffer.type.layout.dimensions);
    const auto bytes = litert::internal::GetNumPackedBytes(buffer.type);
    EXPECT_TRUE(bytes.HasValue());
    buffer.bytes = bytes ? *bytes : 0;
    if (transposed_strides) {
      EXPECT_TRUE(GetTransposedValueCacheStrides(buffer.type.layout,
                                                 buffer.type.layout.strides));
      buffer.type.layout.has_strides = true;
    }
    EXPECT_EQ(cudaMalloc(&buffer.device_ptr, buffer.bytes), cudaSuccess);
    buffers_.push_back(buffer);
    TestBuffer* added = &buffers_.back();
    EXPECT_EQ(interface_->register_tensor_buffer(device_, added->buffer(),
                                                 &added->handle),
              kLiteRtStatusOk);
    return added;
  }

  // A registered FLOAT32 buffer of the bytes LiteRT packs the type into.
  TestBuffer* AddBuffer(std::initializer_list<int32_t> dims) {
    return AddTypedBuffer(kLiteRtElementTypeFloat32, dims);
  }

  template <typename T>
  void UploadTyped(TestBuffer* buffer, const std::vector<T>& host) {
    ASSERT_EQ(host.size() * sizeof(T), buffer->bytes);
    ASSERT_EQ(cudaMemcpy(buffer->device_ptr, host.data(), buffer->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  template <typename T>
  std::vector<T> DownloadTyped(TestBuffer* buffer) {
    std::vector<T> host(buffer->bytes / sizeof(T));
    EXPECT_EQ(cudaMemcpy(host.data(), buffer->device_ptr, buffer->bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

  void Upload(TestBuffer* buffer, const std::vector<float>& host) {
    UploadTyped(buffer, host);
  }

  std::vector<float> Download(TestBuffer* buffer) {
    return DownloadTyped<float>(buffer);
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

// A state that the convolution shares with the windows of its rows: the
// builder folds the windows into the convolution's plugin, which is then the
// state's only reader in the engine and gives the states after each row from
// the launch that updates the state, so the state's output carries the mark.
// Its caller binds that output to its input's buffer: the plugin reads the
// state before it writes it and updates it there, with no buffer of the
// dispatch's and no copy, and the states after each row leave in buffers of
// their own. What the caller writes into the state between two steps (a state
// after one of the rows: the rows it kept) is what the next step reads.
TEST_F(InPlaceStateDispatchTest, AStateWithSeveralReadersIsCopiedBack) {
  RowStatesDelayGraph delay;
  const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                            &delay.graph.Get());
  for (const auto& op : subgraph.Ops()) {
    EXPECT_TRUE(IsTensorRtOpSupported(op)) << "op code " << op.Code();
  }
  auto built = BuildTensorRtEngine(subgraph);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), 2u);
  const size_t outputs = 2 + (kTokens - 1);
  ASSERT_EQ(built->output_names.size(), outputs);
  for (size_t i = 0; i < built->output_names.size(); ++i) {
    EXPECT_EQ(InPlaceStateInput(built->output_names[i]), i == 1 ? 1 : -1)
        << built->output_names[i];
  }
  auto bytecode = PackTensorRtBytecode(
      "row_states", built->input_names, built->output_names,
      built->engine.data(), built->engine.size());
  ASSERT_TRUE(bytecode.HasValue()) << bytecode.Error().Message();
  LiteRtMemBuffer bytecode_buffer{};
  bytecode_buffer.fd = -1;
  bytecode_buffer.base_addr = bytecode->data();
  bytecode_buffer.size = bytecode->size();

  TestBuffer* x = AddBuffer({1, kTokens, kChannels});
  TestBuffer* state = AddBuffer({1, kTaps - 1, kChannels});
  TestBuffer* y = AddBuffer({1, kTokens, kChannels});
  std::vector<TestBuffer*> row_states;
  for (int row = 0; row + 1 < kTokens; ++row) {
    row_states.push_back(AddBuffer({1, kTaps - 1, kChannels}));
  }

  const LiteRtNvidiaShortConvParams conv = {kChannels, kTokens, kTaps,
                                            /*silu=*/0, /*channels_last=*/1};
  // Whole numbers below 128: the engine's activations hold them exactly.
  uint32_t random = 77;
  const auto values = [&](size_t count) {
    std::vector<float> host(count);
    for (auto& value : host) {
      random = random * 1664525u + 1013904223u;
      value = static_cast<float>(static_cast<int>((random >> 8) % 201) - 100);
    }
    return host;
  };

  StderrCapture capture;
  LiteRtDispatchInvocationContext context = nullptr;
  ASSERT_EQ(interface_->invocation_context_create(
                &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                &bytecode_buffer, "row_states", 2, static_cast<int>(outputs),
                &context),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 0, x->handle), kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 1, state->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 0, y->handle), kLiteRtStatusOk);
  // The state's output in the state's own buffer, as LiteRT-LM binds it.
  ASSERT_EQ(interface_->attach_output(context, 1, state->handle),
            kLiteRtStatusOk);
  for (size_t row = 0; row < row_states.size(); ++row) {
    ASSERT_EQ(interface_->attach_output(context, static_cast<int>(2 + row),
                                        row_states[row]->handle),
              kLiteRtStatusOk);
  }

  const size_t state_size = state->bytes / sizeof(float);
  std::vector<float> history = values(state_size);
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
    EXPECT_EQ(Download(state), want_history);
    // The state after a row: the rows of the state and of the step that
    // follow it.
    std::vector<float> window = history;
    window.insert(window.end(), rows.begin(), rows.end());
    std::vector<std::vector<float>> after;
    for (size_t row = 0; row < row_states.size(); ++row) {
      const auto begin = window.begin() + (row + 1) * kChannels;
      after.emplace_back(begin, begin + state_size);
      EXPECT_EQ(Download(row_states[row]), after.back()) << "row " << row;
    }
    // The caller keeps the rows up to one, or all of them.
    if (step < static_cast<int>(after.size())) {
      history = after[step];
      Upload(state, history);
    } else {
      history = want_history;
    }
  }
  EXPECT_EQ(interface_->invocation_context_destroy(context), kLiteRtStatusOk);

  // Said once, for the one output that is bound to an input's memory.
  const std::string log = capture.Take();
  EXPECT_EQ(Count(log, "is updated in place of input"), 1);
  EXPECT_EQ(Count(log, "shares an input's memory"), 0);
}

// An INT8 sparse-attention value cache carries both the transposed-layout
// suffix and the in-place mark on its output: dispatch advertises transposed
// strides on both input and output, rejects dense buffers, and updates the
// shared strided buffer in place without staging a copy.
TEST_F(InPlaceStateDispatchTest,
       TransposedInt8ValueCacheStaysInPlaceWithStrides) {
  constexpr int kQueryHeads = 8;
  constexpr int kKvHeads = 2;
  constexpr int kDepth = 128;
  constexpr int kCacheLen = 64;
  constexpr int kTopk = 4;
  constexpr float kScale = 0.08838834764f;
  constexpr float kKeyScale = 0.0109f;
  constexpr float kValueScale = 0.0173f;

  quant_test::Graph graph;
  const auto f32 = kLiteRtElementTypeFloat32;
  const auto i32 = kLiteRtElementTypeInt32;
  const auto i8 = kLiteRtElementTypeInt8;
  auto& q = graph.Input("q", f32, {1, kQueryHeads, 1, kDepth});
  auto& k = graph.Input("k", f32, {1, kKvHeads, 1, kDepth});
  auto& v = graph.Input("v", f32, {1, kKvHeads, 1, kDepth});
  auto& params = graph.Input("param_tensor", i32, {1, 1, 1, 7});
  auto& k_cache = graph.Input("kv_cache_k_0", i8,
                              {1, kKvHeads, kCacheLen, kDepth}, kKeyScale);
  auto& v_cache = graph.Input("kv_cache_v_0", i8,
                              {1, kKvHeads, kDepth, kCacheLen}, kValueScale);
  auto& k_start = graph.Input("k_start", i32, {4});
  auto& v_start = graph.Input("v_start", i32, {4});
  auto& topk = graph.Input("topk", i32, {1, 1, kTopk});
  auto& mask =
      graph.Input("mask", kLiteRtElementTypeBool, {1, 1, 1, kCacheLen});

  auto& k_out = graph.Tensor("kv_cache_k_0_out", i8,
                             {1, kKvHeads, kCacheLen, kDepth}, kKeyScale);
  auto& v_out = graph.Tensor("kv_cache_v_0_out", i8,
                             {1, kKvHeads, kDepth, kCacheLen}, kValueScale);
  graph.Composite("odml.cache_update",
                  [](flexbuffers::Builder* attributes) {
                    attributes->Int("cache_size", kCacheLen);
                    attributes->Int("head_size", kDepth);
                    attributes->Int("kv_cache_batch_size", kKvHeads);
                  },
                  {&k, &v, &params, &k_cache, &v_cache, &k_start, &v_start},
                  {&k_out, &v_out});
  auto& attention = graph.Tensor("attention", f32, {1, 1, kQueryHeads, kDepth});
  graph.Composite("odml.sparse_sdpa_transposed",
                  [](flexbuffers::Builder* attributes) {
                    attributes->Int("block_topk", kTopk);
                    attributes->Int("compress_ratio", 4);
                    attributes->Int("k_ts_idx", 2);
                    attributes->Float("scale", kScale);
                    attributes->Int("v_ts_idx", 3);
                  },
                  {&q, &k_out, &v_out, &topk, &mask}, {&attention});
  graph.Output(k_out);
  graph.Output(v_out);
  graph.Output(attention);

  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), 10u);
  ASSERT_EQ(built->output_names.size(), 3u);
  EXPECT_TRUE(IsTransposedValueCacheTensor(built->input_names[5]))
      << built->input_names[5];
  EXPECT_TRUE(IsTransposedValueCacheTensor(built->output_names[1]))
      << built->output_names[1];
  EXPECT_EQ(InPlaceStateInput(built->output_names[0]), 4)
      << built->output_names[0];
  EXPECT_EQ(InPlaceStateInput(built->output_names[1]), 5)
      << built->output_names[1];

  auto bytecode =
      PackTensorRtBytecode("qsa_int8", built->input_names, built->output_names,
                           built->engine.data(), built->engine.size());
  ASSERT_TRUE(bytecode.HasValue()) << bytecode.Error().Message();
  LiteRtMemBuffer bytecode_buffer{};
  bytecode_buffer.fd = -1;
  bytecode_buffer.base_addr = bytecode->data();
  bytecode_buffer.size = bytecode->size();

  StderrCapture capture;
  LiteRtDispatchInvocationContext context = nullptr;
  ASSERT_EQ(interface_->invocation_context_create(
                &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                &bytecode_buffer, "qsa_int8", 10, 3, &context),
            kLiteRtStatusOk);

  LiteRtRankedTensorType v_type{};
  v_type.element_type = i8;
  v_type.layout.rank = 4;
  v_type.layout.dimensions[0] = 1;
  v_type.layout.dimensions[1] = kKvHeads;
  v_type.layout.dimensions[2] = kDepth;
  v_type.layout.dimensions[3] = kCacheLen;
  uint32_t expected_strides[4];
  ASSERT_TRUE(GetTransposedValueCacheStrides(v_type.layout, expected_strides));

  LiteRtTensorBufferRequirements in_req = nullptr;
  LiteRtTensorBufferRequirements out_req = nullptr;
  ASSERT_EQ(interface_->get_input_requirements(context, 5, &v_type, &in_req),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->get_output_requirements(context, 1, &v_type, &out_req),
            kLiteRtStatusOk);
  for (LiteRtTensorBufferRequirements req : {in_req, out_req}) {
    int num_strides = 0;
    const uint32_t* strides = nullptr;
    ASSERT_EQ(
        LiteRtGetTensorBufferRequirementsStrides(req, &num_strides, &strides),
        kLiteRtStatusOk);
    ASSERT_EQ(num_strides, 4);
    for (int d = 0; d < 4; ++d) {
      EXPECT_EQ(strides[d], expected_strides[d]) << "dim " << d;
    }
    LiteRtDestroyTensorBufferRequirements(req);
  }

  TestBuffer* q_buf = AddBuffer({1, kQueryHeads, 1, kDepth});
  TestBuffer* k_buf = AddBuffer({1, kKvHeads, 1, kDepth});
  TestBuffer* v_buf = AddBuffer({1, kKvHeads, 1, kDepth});
  TestBuffer* params_buf = AddTypedBuffer(i32, {1, 1, 1, 7});
  TestBuffer* k_cache_buf =
      AddTypedBuffer(i8, {1, kKvHeads, kCacheLen, kDepth});
  TestBuffer* v_dense_buf =
      AddTypedBuffer(i8, {1, kKvHeads, kDepth, kCacheLen});
  TestBuffer* v_rows_buf = AddTypedBuffer(i8, {1, kKvHeads, kDepth, kCacheLen},
                                          /*transposed_strides=*/true);
  TestBuffer* k_start_buf = AddTypedBuffer(i32, {4});
  TestBuffer* v_start_buf = AddTypedBuffer(i32, {4});
  TestBuffer* topk_buf = AddTypedBuffer(i32, {1, 1, kTopk});
  TestBuffer* mask_buf =
      AddTypedBuffer(kLiteRtElementTypeBool, {1, 1, 1, kCacheLen});
  TestBuffer* attn_buf = AddBuffer({1, 1, kQueryHeads, kDepth});

  // Dense (unstrided) buffers must be rejected for the transposed value cache.
  EXPECT_NE(interface_->attach_input(context, 5, v_dense_buf->handle),
            kLiteRtStatusOk);
  EXPECT_NE(interface_->attach_output(context, 1, v_dense_buf->handle),
            kLiteRtStatusOk);

  ASSERT_EQ(interface_->attach_input(context, 0, q_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 1, k_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 2, v_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 3, params_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 4, k_cache_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 5, v_rows_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 6, k_start_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 7, v_start_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 8, topk_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 9, mask_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 0, k_cache_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 1, v_rows_buf->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 2, attn_buf->handle),
            kLiteRtStatusOk);

  uint32_t rng = 77;
  const auto next_float = [&]() {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
  };
  std::vector<int8_t> k_state(static_cast<size_t>(kKvHeads) * kCacheLen *
                              kDepth);
  std::vector<int8_t> v_state(k_state.size());
  for (auto& b : k_state)
    b = static_cast<int8_t>(std::floor(next_float() * 127));
  for (auto& b : v_state)
    b = static_cast<int8_t>(std::floor(next_float() * 127));
  UploadTyped(k_cache_buf, k_state);
  UploadTyped(v_rows_buf, v_state);

  const std::vector<int32_t> topk_host = {0, 1, 2, 3};
  UploadTyped(topk_buf, topk_host);
  for (int start : {5, 6}) {
    SCOPED_TRACE(::testing::Message() << "start=" << start);
    std::vector<float> q_host(static_cast<size_t>(kQueryHeads) * kDepth);
    std::vector<float> k_host(static_cast<size_t>(kKvHeads) * kDepth);
    std::vector<float> v_host(static_cast<size_t>(kKvHeads) * kDepth);
    for (auto& x : q_host) x = next_float();
    for (auto& x : k_host) x = next_float();
    for (auto& x : v_host) x = next_float();
    std::vector<uint8_t> mask_host(kCacheLen, 0);
    for (int c = 0; c <= start; ++c) mask_host[c] = 1;

    Upload(q_buf, q_host);
    Upload(k_buf, k_host);
    Upload(v_buf, v_host);
    UploadTyped(params_buf,
                std::vector<int32_t>{start, start + 1, 0, 0, 0, 0, 0});
    UploadTyped(k_start_buf, std::vector<int32_t>{0, 0, start, 0});
    UploadTyped(v_start_buf, std::vector<int32_t>{0, 0, 0, start});
    UploadTyped(mask_buf, mask_host);
    ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<int8_t> k_got = DownloadTyped<int8_t>(k_cache_buf);
    const std::vector<int8_t> v_got = DownloadTyped<int8_t>(v_rows_buf);
    std::vector<int8_t> k_rest = k_got;
    std::vector<int8_t> v_rest = v_got;
    for (int h = 0; h < kKvHeads; ++h) {
      for (int d = 0; d < kDepth; ++d) {
        const size_t row =
            (static_cast<size_t>(h) * kCacheLen + start) * kDepth + d;
        const size_t src = static_cast<size_t>(h) * kDepth + d;
        const float k_bf16 = qsa_reference::Bf16BitsToFloat(
            qsa_reference::FloatToBf16Bits(k_host[src]));
        const float v_bf16 = qsa_reference::Bf16BitsToFloat(
            qsa_reference::FloatToBf16Bits(v_host[src]));
        EXPECT_NEAR(k_got[row],
                    std::min(127.0f, std::max(-128.0f, k_bf16 / kKeyScale)),
                    1.0f);
        EXPECT_NEAR(v_got[row],
                    std::min(127.0f, std::max(-128.0f, v_bf16 / kValueScale)),
                    1.0f);
        k_rest[row] = k_state[row];
        v_rest[row] = v_state[row];
      }
    }
    EXPECT_EQ(k_rest, k_state);
    EXPECT_EQ(v_rest, v_state);
    k_state = k_got;
    v_state = v_got;

    std::vector<float> q_bf16(q_host.size());
    for (size_t i = 0; i < q_host.size(); ++i) {
      q_bf16[i] = qsa_reference::Bf16BitsToFloat(
          qsa_reference::FloatToBf16Bits(q_host[i]));
    }
    std::vector<float> k_reals(k_state.size()), v_reals(v_state.size());
    for (size_t i = 0; i < k_state.size(); ++i) {
      k_reals[i] = static_cast<float>(k_state[i]) * kKeyScale;
      v_reals[i] = static_cast<float>(v_state[i]) * kValueScale;
    }
    qsa_reference::AttentionShape shape;
    shape.rows = 1;
    shape.q_heads = kQueryHeads;
    shape.kv_heads = kKvHeads;
    shape.head_dim = kDepth;
    shape.cache_len = kCacheLen;
    shape.block_topk = kTopk;
    shape.scale = kScale;
    shape.value_columns = false;
    const std::vector<float> want = qsa_reference::SparseAttention(
        shape, q_bf16, k_reals, v_reals, topk_host,
        [&](int, int token) { return mask_host[token] != 0; });
    const std::vector<float> got = Download(attn_buf);
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_NEAR(got[i], want[i], 1e-2f * (1.0f + std::fabs(want[i])))
          << "attention " << i;
    }
  }
  EXPECT_EQ(interface_->invocation_context_destroy(context), kLiteRtStatusOk);

  const std::string log = capture.Take();
  EXPECT_EQ(Count(log, "is updated in place of input 4"), 1);
  EXPECT_EQ(Count(log, "is updated in place of input 5"), 1);
  EXPECT_EQ(Count(log, "shares an input's memory"), 0);
}

}  // namespace
}  // namespace litert::nvidia
