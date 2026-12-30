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

// Exercises bytecode-flagged process-wide activation-arena sharing across two
// separate LiteRtDispatchDeviceContext instances: an unflagged control plan,
// flagged plans with LITERT_NVIDIA_DISPATCH_PROCESS_ARENA=0, and flagged plans
// with the default shared process arena (including dynamic arena growth and
// rebinding across interleaved invocations).
//
// It also checks on the dispatch's log which CUDA graph each context runs in
// when LITERT_NVIDIA_DISPATCH_CUDA_GRAPH is unset: its own step graph for the
// unflagged plan, TensorRT-RTX's capture for a flagged plan and when a slots
// variable is set, and that a set value wins over both guards.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/dispatch/step_graph_mode.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

constexpr int kInvocations = 4;
constexpr auto kCudaBufferType = static_cast<LiteRtTensorBufferType>(
    kLiteRtTensorBufferTypeUserCustomBuffer + 1);
constexpr char kProcessArenaLogPrefix[] =
    "NVIDIA dispatch: one activation arena of ";
// What a context logs about its CUDA graph when it is initialized.
constexpr char kCaptureGraphLog[] = "uses CUDA graph capture";
constexpr char kOwnGraphLog[] = "uses its own step graph";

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
  context.get_environment_options = [](LiteRtEnvironment,
                                       LiteRtEnvironmentOptions*) {
    return kLiteRtStatusErrorNotFound;
  };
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

class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name_)) {
      had_previous_ = true;
      previous_ = prev;
    }
    if (value != nullptr) {
      setenv(name_, value, 1);
    } else {
      unsetenv(name_);
    }
  }
  ~ScopedTestEnv() {
    if (had_previous_) {
      setenv(name_, previous_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  const char* name_;
  bool had_previous_ = false;
  std::string previous_;
};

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

int CountOccurrences(const std::string& haystack, const std::string& needle) {
  int count = 0;
  for (size_t pos = haystack.find(needle); pos != std::string::npos;
       pos = haystack.find(needle, pos + needle.size())) {
    ++count;
  }
  return count;
}

std::vector<float> MakeStepInput(size_t count, int step, int salt) {
  std::vector<float> data(count);
  for (size_t i = 0; i < count; ++i) {
    const int v =
        static_cast<int>((i * 29 + step * 13 + salt * 7 + (i / 17) * 5) % 23) -
        11;
    data[i] = static_cast<float>(v) * (0.0625f * static_cast<float>(step + 1));
  }
  return data;
}

struct TwoLayerFcCase {
  static constexpr int32_t kTokens = 32;
  static constexpr int32_t kIn = 128;
  static constexpr int32_t kHidden = 256;
  static constexpr int32_t kOut = 128;

  std::vector<float> w1;
  std::vector<float> b1;
  std::vector<float> w2;
  std::vector<float> b2;
  std::vector<uint8_t> bytecode_unflagged;
  std::vector<uint8_t> bytecode_shared;
  std::vector<std::vector<float>> inputs;
  std::vector<std::vector<float>> refs;

  void Build() {
    w1.resize(static_cast<size_t>(kHidden) * kIn);
    for (size_t i = 0; i < w1.size(); ++i) {
      w1[i] =
          static_cast<float>(static_cast<int>((i * 19 + 3) % 21) - 10) * 0.02f;
    }
    b1.resize(kHidden);
    for (int32_t r = 0; r < kHidden; ++r) {
      b1[r] = static_cast<float>((r % 15) - 7) * 0.05f;
    }
    w2.resize(static_cast<size_t>(kOut) * kHidden);
    for (size_t i = 0; i < w2.size(); ++i) {
      w2[i] =
          static_cast<float>(static_cast<int>((i * 17 + 5) % 19) - 9) * 0.02f;
    }
    b2.resize(kOut);
    for (int32_t r = 0; r < kOut; ++r) {
      b2[r] = static_cast<float>((r % 13) - 6) * 0.05f;
    }

    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kIn}));
    input.SetName("fc_input");
    graph.Inputs().push_back(&input);

    auto add_weights = [&](const char* name, const std::vector<float>& data,
                           std::initializer_list<int32_t> dims) -> auto& {
      auto& t = graph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
      t.SetName(name);
      SetWeightsFromUnownedBuffer(
          t.Weights(), litert::BufferRef<uint8_t>(
                           reinterpret_cast<const uint8_t*>(data.data()),
                           data.size() * sizeof(float)));
      return t;
    };

    auto& w1_t = add_weights("w1", w1, {kHidden, kIn});
    auto& b1_t = add_weights("b1", b1, {kHidden});
    auto& w2_t = add_weights("w2", w2, {kOut, kHidden});
    auto& b2_t = add_weights("b2", b2, {kOut});

    auto& hidden = graph.EmplaceTensor();
    hidden.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kHidden}));
    hidden.SetName("fc_hidden");

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kOut}));
    output.SetName("fc_output");
    graph.Outputs().push_back(&output);

    auto attach_fc = [&](LiteRtTensorT& x, LiteRtTensorT& w, LiteRtTensorT& b,
                         LiteRtTensorT& y, tflite::ActivationFunctionType act) {
      auto& fc = graph.EmplaceOp();
      fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::BuiltinOptionsUnion options;
      tflite::FullyConnectedOptionsT fc_opts;
      fc_opts.fused_activation_function = act;
      fc_opts.weights_format =
          tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
      fc_opts.keep_num_dims = true;
      options.Set(std::move(fc_opts));
      litert::internal::SetTflOptions(fc, std::move(options));
      litert::internal::AttachInput(&x, fc);
      litert::internal::AttachInput(&w, fc);
      litert::internal::AttachInput(&b, fc);
      litert::internal::AttachOutput(&y, fc);
    };
    attach_fc(input, w1_t, b1_t, hidden, tflite::ActivationFunctionType_RELU);
    attach_fc(hidden, w2_t, b2_t, output, tflite::ActivationFunctionType_NONE);

    ScopedTestEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
    ScopedTestEnv shared_env("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0");
    auto subgraph = litert::compiler::Subgraph(LrtGetCompilerContext(), &graph);
    auto engine = BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(engine.HasValue()) << engine.Error().Message();

    auto unflagged = PackTensorRtBytecode(
        "small_two_layer_fc", engine->input_names, engine->output_names,
        engine->engine.data(), engine->engine.size(),
        /*trtllm_head=*/nullptr, /*flags=*/0);
    ASSERT_TRUE(unflagged.HasValue()) << unflagged.Error().Message();
    bytecode_unflagged = std::move(*unflagged);

    auto shared = PackTensorRtBytecode(
        "small_two_layer_fc", engine->input_names, engine->output_names,
        engine->engine.data(), engine->engine.size(),
        /*trtllm_head=*/nullptr, kTensorRtBytecodeFlagShareProcessArena);
    ASSERT_TRUE(shared.HasValue()) << shared.Error().Message();
    bytecode_shared = std::move(*shared);

    for (int step = 0; step < kInvocations; ++step) {
      inputs.push_back(
          MakeStepInput(static_cast<size_t>(kTokens) * kIn, step, /*salt=*/1));
      const std::vector<float>& x = inputs.back();
      std::vector<double> h(static_cast<size_t>(kTokens) * kHidden, 0.0);
      for (int32_t m = 0; m < kTokens; ++m) {
        for (int32_t r = 0; r < kHidden; ++r) {
          double acc = b1[r];
          for (int32_t k = 0; k < kIn; ++k) {
            acc += static_cast<double>(x[static_cast<size_t>(m) * kIn + k]) *
                   static_cast<double>(w1[static_cast<size_t>(r) * kIn + k]);
          }
          h[static_cast<size_t>(m) * kHidden + r] = std::max(0.0, acc);
        }
      }
      std::vector<float> ref(static_cast<size_t>(kTokens) * kOut, 0.0f);
      for (int32_t m = 0; m < kTokens; ++m) {
        for (int32_t r = 0; r < kOut; ++r) {
          double acc = b2[r];
          for (int32_t k = 0; k < kHidden; ++k) {
            acc +=
                h[static_cast<size_t>(m) * kHidden + k] *
                static_cast<double>(w2[static_cast<size_t>(r) * kHidden + k]);
          }
          ref[static_cast<size_t>(m) * kOut + r] = static_cast<float>(acc);
        }
      }
      refs.push_back(std::move(ref));
    }
  }
};

struct TwoLayerConvCase {
  static constexpr int32_t kHeight = 64;
  static constexpr int32_t kWidth = 64;
  static constexpr int32_t kInC = 32;
  static constexpr int32_t kMidC = 64;
  static constexpr int32_t kOutC = 32;
  static constexpr int32_t kKernel = 3;

  std::vector<float> f1;
  std::vector<float> b1;
  std::vector<float> f2;
  std::vector<float> b2;
  std::vector<uint8_t> bytecode_shared;
  std::vector<std::vector<float>> inputs;
  std::vector<std::vector<float>> refs;

  static std::vector<float> Conv3x3SameRef(const std::vector<float>& x,
                                           const std::vector<float>& filter,
                                           const std::vector<float>& bias,
                                           int32_t in_c, int32_t out_c,
                                           bool relu) {
    std::vector<float> y(static_cast<size_t>(kHeight) * kWidth * out_c, 0.0f);
    for (int32_t oh = 0; oh < kHeight; ++oh) {
      for (int32_t ow = 0; ow < kWidth; ++ow) {
        for (int32_t oc = 0; oc < out_c; ++oc) {
          double acc = bias[oc];
          for (int32_t kh = 0; kh < kKernel; ++kh) {
            const int32_t ih = oh + kh - 1;
            if (ih < 0 || ih >= kHeight) continue;
            for (int32_t kw = 0; kw < kKernel; ++kw) {
              const int32_t iw = ow + kw - 1;
              if (iw < 0 || iw >= kWidth) continue;
              const size_t x_base =
                  (static_cast<size_t>(ih) * kWidth + iw) * in_c;
              const size_t f_base =
                  (((static_cast<size_t>(oc) * kKernel + kh) * kKernel) + kw) *
                  in_c;
              for (int32_t ic = 0; ic < in_c; ++ic) {
                acc += static_cast<double>(x[x_base + ic]) *
                       static_cast<double>(filter[f_base + ic]);
              }
            }
          }
          if (relu) {
            acc = std::max(0.0, acc);
          }
          y[(static_cast<size_t>(oh) * kWidth + ow) * out_c + oc] =
              static_cast<float>(acc);
        }
      }
    }
    return y;
  }

  void Build() {
    f1.resize(static_cast<size_t>(kMidC) * kKernel * kKernel * kInC);
    for (size_t i = 0; i < f1.size(); ++i) {
      f1[i] =
          static_cast<float>(static_cast<int>((i * 23 + 11) % 19) - 9) * 0.015f;
    }
    b1.resize(kMidC);
    for (int32_t o = 0; o < kMidC; ++o) {
      b1[o] = static_cast<float>((o % 13) - 6) * 0.04f;
    }
    f2.resize(static_cast<size_t>(kOutC) * kKernel * kKernel * kMidC);
    for (size_t i = 0; i < f2.size(); ++i) {
      f2[i] =
          static_cast<float>(static_cast<int>((i * 31 + 7) % 17) - 8) * 0.015f;
    }
    b2.resize(kOutC);
    for (int32_t o = 0; o < kOutC; ++o) {
      b2[o] = static_cast<float>((o % 11) - 5) * 0.04f;
    }

    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, kHeight, kWidth, kInC}));
    input.SetName("conv_input");
    graph.Inputs().push_back(&input);

    auto add_weights = [&](const char* name, const std::vector<float>& data,
                           std::initializer_list<int32_t> dims) -> auto& {
      auto& t = graph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
      t.SetName(name);
      SetWeightsFromUnownedBuffer(
          t.Weights(), litert::BufferRef<uint8_t>(
                           reinterpret_cast<const uint8_t*>(data.data()),
                           data.size() * sizeof(float)));
      return t;
    };

    auto& f1_t = add_weights("f1", f1, {kMidC, kKernel, kKernel, kInC});
    auto& b1_t = add_weights("b1", b1, {kMidC});
    auto& f2_t = add_weights("f2", f2, {kOutC, kKernel, kKernel, kMidC});
    auto& b2_t = add_weights("b2", b2, {kOutC});

    auto& mid = graph.EmplaceTensor();
    mid.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {1, kHeight, kWidth, kMidC}));
    mid.SetName("conv_mid");

    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {1, kHeight, kWidth, kOutC}));
    output.SetName("conv_output");
    graph.Outputs().push_back(&output);

    auto attach_conv = [&](LiteRtTensorT& x, LiteRtTensorT& f, LiteRtTensorT& b,
                           LiteRtTensorT& y,
                           tflite::ActivationFunctionType act) {
      auto& conv = graph.EmplaceOp();
      conv.SetOpCode(kLiteRtOpCodeTflConv2d);
      tflite::BuiltinOptionsUnion options;
      tflite::Conv2DOptionsT conv_opts;
      conv_opts.padding = tflite::Padding_SAME;
      conv_opts.stride_w = 1;
      conv_opts.stride_h = 1;
      conv_opts.dilation_w_factor = 1;
      conv_opts.dilation_h_factor = 1;
      conv_opts.fused_activation_function = act;
      options.Set(std::move(conv_opts));
      litert::internal::SetTflOptions(conv, std::move(options));
      litert::internal::AttachInput(&x, conv);
      litert::internal::AttachInput(&f, conv);
      litert::internal::AttachInput(&b, conv);
      litert::internal::AttachOutput(&y, conv);
    };
    attach_conv(input, f1_t, b1_t, mid, tflite::ActivationFunctionType_RELU);
    attach_conv(mid, f2_t, b2_t, output, tflite::ActivationFunctionType_NONE);

    ScopedTestEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
    ScopedTestEnv shared_env("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0");
    auto subgraph = litert::compiler::Subgraph(LrtGetCompilerContext(), &graph);
    auto engine = BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(engine.HasValue()) << engine.Error().Message();

    auto shared = PackTensorRtBytecode(
        "large_two_layer_conv", engine->input_names, engine->output_names,
        engine->engine.data(), engine->engine.size(),
        /*trtllm_head=*/nullptr, kTensorRtBytecodeFlagShareProcessArena);
    ASSERT_TRUE(shared.HasValue()) << shared.Error().Message();
    bytecode_shared = std::move(*shared);

    for (int step = 0; step < kInvocations; ++step) {
      inputs.push_back(MakeStepInput(
          static_cast<size_t>(kHeight) * kWidth * kInC, step, /*salt=*/2));
      const std::vector<float> mid_ref =
          Conv3x3SameRef(inputs.back(), f1, b1, kInC, kMidC, /*relu=*/true);
      refs.push_back(
          Conv3x3SameRef(mid_ref, f2, b2, kMidC, kOutC, /*relu=*/false));
    }
  }
};

struct BoundContext {
  const LiteRtDispatchInterface_V1* api = nullptr;
  LiteRtDispatchDeviceContext device = nullptr;
  LiteRtDispatchInvocationContext context = nullptr;
  TestBuffer input;
  TestBuffer output;

  void Init(const LiteRtDispatchInterface_V1* dispatch_api,
            LiteRtRuntimeContext* runtime, const std::vector<uint8_t>& bytecode,
            const char* function_name,
            std::initializer_list<int32_t> input_dims,
            std::initializer_list<int32_t> output_dims) {
    api = dispatch_api;
    ASSERT_EQ(api->device_context_create(runtime, nullptr, &device),
              kLiteRtStatusOk);

    auto alloc_buf = [&](TestBuffer* buf, std::initializer_list<int32_t> dims) {
      buf->type.element_type = kLiteRtElementTypeFloat32;
      buf->type.layout.rank = dims.size();
      std::copy(dims.begin(), dims.end(), buf->type.layout.dimensions);
      const auto bytes = litert::internal::GetNumPackedBytes(buf->type);
      ASSERT_TRUE(bytes.HasValue());
      buf->bytes = *bytes;
      ASSERT_EQ(cudaMalloc(&buf->device_ptr, buf->bytes), cudaSuccess);
      ASSERT_EQ(
          api->register_tensor_buffer(device, buf->buffer(), &buf->handle),
          kLiteRtStatusOk);
    };
    alloc_buf(&input, input_dims);
    alloc_buf(&output, output_dims);

    LiteRtMemBuffer mem{};
    mem.fd = -1;
    mem.base_addr = const_cast<uint8_t*>(bytecode.data());
    mem.size = bytecode.size();
    {
      // TensorRT-RTX / CUDA runtime whole-graph capture (kWHOLE_GRAPH_CAPTURE)
      // leaves internal 200-byte host allocations that whole-program
      // HeapLeakChecker flags as leaks; scope the disabler strictly to
      // execution-context creation and invocation.
      absl::LeakCheckDisabler leak_disabler;
      ASSERT_EQ(api->invocation_context_create(
                    runtime, device, kLiteRtDispatchExecutableTypeMlModel, &mem,
                    function_name, 1, 1, &context),
                kLiteRtStatusOk);
    }
    ASSERT_EQ(api->attach_input(context, 0, input.handle), kLiteRtStatusOk);
    ASSERT_EQ(api->attach_output(context, 0, output.handle), kLiteRtStatusOk);
  }

  std::vector<float> Run(const std::vector<float>& host_input) {
    EXPECT_EQ(host_input.size() * sizeof(float), input.bytes);
    EXPECT_EQ(cudaMemcpy(input.device_ptr, host_input.data(), input.bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    // Pageable H2D cudaMemcpy on legacy stream 0 may return before DMA
    // completes; synchronize stream 0 before dispatch invokes on a
    // cudaStreamNonBlocking stream.
    EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    {
      absl::LeakCheckDisabler leak_disabler;
      EXPECT_EQ(api->invoke(context), kLiteRtStatusOk);
    }
    std::vector<float> host_output(output.bytes / sizeof(float), 0.0f);
    EXPECT_EQ(cudaMemcpy(host_output.data(), output.device_ptr, output.bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host_output;
  }

  ~BoundContext() {
    if (api == nullptr) return;
    if (context != nullptr) {
      EXPECT_EQ(api->invocation_context_destroy(context), kLiteRtStatusOk);
    }
    if (input.handle != 0) {
      EXPECT_EQ(api->unregister_tensor_buffer(device, input.handle),
                kLiteRtStatusOk);
    }
    if (output.handle != 0) {
      EXPECT_EQ(api->unregister_tensor_buffer(device, output.handle),
                kLiteRtStatusOk);
    }
    if (device != nullptr) {
      EXPECT_EQ(api->device_context_destroy(device), kLiteRtStatusOk);
    }
    if (input.device_ptr != nullptr) {
      cudaFree(input.device_ptr);
    }
    if (output.device_ptr != nullptr) {
      cudaFree(output.device_ptr);
    }
  }
};

void CheckAgainstReference(const char* label, int step,
                           const std::vector<float>& actual,
                           const std::vector<float>& ref,
                           double* worst_abs_err) {
  ASSERT_EQ(actual.size(), ref.size());
  double max_abs = 0.0;
  double max_ref = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i]))
        << label << " step=" << step << " index=" << i;
    max_ref = std::max(max_ref, static_cast<double>(std::fabs(ref[i])));
    max_abs =
        std::max(max_abs, static_cast<double>(std::fabs(actual[i] - ref[i])));
  }
  *worst_abs_err = std::max(*worst_abs_err, max_abs);
  // TensorRT-RTX's AOT compiler backend uses TF32 (10-bit input mantissa,
  // FP32 accumulation) for FP32 Conv2D/MatrixMultiply on SM80+ even with
  // BuilderFlag::kTF32 cleared.
  constexpr double kTf32RelTol = 2e-3;
  EXPECT_LE(max_abs, kTf32RelTol * max_ref + 1e-5)
      << label << " step=" << step << " max_abs=" << max_abs
      << " max_ref=" << max_ref;
}

TEST(ProcessArenaDispatchTest,
     TwoDeviceContextsShareAndGrowProcessArenaWhenBytecodeFlagged) {
  // Do not inherit partition policy or diffusion lowering switches from the
  // caller environment: this test builds plain FP32 graphs and gates against
  // FP32/TF32 tolerances.
  ScopedTestEnv policy_env("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY", nullptr);
  ScopedTestEnv fp16_conv_env("LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV",
                              nullptr);
  ScopedTestEnv fp16_islands_env(
      "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS", nullptr);
  ScopedTestEnv nchw_twins_env("LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS",
                               nullptr);
  ScopedTestEnv group_norm_env("LITERT_NVIDIA_TENSORRT_DIFFUSION_GROUP_NORM",
                               nullptr);
  // Nor what chooses a context's CUDA graph: the phases below check the
  // default, and set these themselves where they check a set value.
  ScopedTestEnv cuda_graph_env("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", nullptr);
  ScopedTestEnv dispatch_slots_env("LITERT_NVIDIA_DISPATCH_SLOTS", nullptr);
  ScopedTestEnv executor_slots_env("LITERT_NVIDIA_EXECUTOR_SLOTS", nullptr);

  TwoLayerFcCase small_fc;
  small_fc.Build();
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  TwoLayerConvCase large_conv;
  large_conv.Build();
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  auto unflagged_parsed = ParseTensorRtBytecode(
      small_fc.bytecode_unflagged.data(), small_fc.bytecode_unflagged.size());
  ASSERT_TRUE(unflagged_parsed.HasValue());
  ASSERT_FALSE(unflagged_parsed->ShareProcessArena());

  auto fc_shared_parsed = ParseTensorRtBytecode(
      small_fc.bytecode_shared.data(), small_fc.bytecode_shared.size());
  ASSERT_TRUE(fc_shared_parsed.HasValue());
  ASSERT_TRUE(fc_shared_parsed->ShareProcessArena());

  auto conv_shared_parsed = ParseTensorRtBytecode(
      large_conv.bytecode_shared.data(), large_conv.bytecode_shared.size());
  ASSERT_TRUE(conv_shared_parsed.HasValue());
  ASSERT_TRUE(conv_shared_parsed->ShareProcessArena());

  LiteRtInterface raw_dispatch = nullptr;
  ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                         {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                          LITERT_DISPATCH_ABI_VERSION_MINOR,
                                          LITERT_DISPATCH_ABI_VERSION_PATCH},
                                         &raw_dispatch),
            kLiteRtStatusOk);
  const auto* api =
      static_cast<const LiteRtDispatchInterface_V1*>(raw_dispatch);
  ASSERT_NE(api, nullptr);

  LiteRtRuntimeContext runtime = RuntimeContext();
  ASSERT_EQ(api->initialize(&runtime, nullptr, nullptr), kLiteRtStatusOk);

  // Interleaving order: warm & capture small_fc (steps 0, 1), invoke large_conv
  // (step 0) to grow the shared process arena, then alternate small_fc (rebind)
  // and large_conv.
  struct StepCall {
    bool is_conv;
    int step;
  };
  const std::vector<StepCall> schedule = {
      {false, 0}, {false, 1}, {true, 0}, {false, 2},
      {true, 1},  {false, 3}, {true, 2}, {true, 3},
  };

  // Phase 0: unflagged plan under default env must not allocate the process
  // arena. Neither guard holds, so the context captures its own step graph
  // where that is the default.
  {
    ScopedTestEnv arena_env("LITERT_NVIDIA_DISPATCH_PROCESS_ARENA", nullptr);
    StderrCapture capture;
    double worst_abs = 0.0;
    {
      BoundContext unflagged;
      unflagged.Init(api, &runtime, small_fc.bytecode_unflagged,
                     "small_two_layer_fc",
                     {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kIn},
                     {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kOut});
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      for (int step = 0; step < 2; ++step) {
        const std::vector<float> out = unflagged.Run(small_fc.inputs[step]);
        CheckAgainstReference("unflagged_fc", step, out, small_fc.refs[step],
                              &worst_abs);
      }
    }
    const std::string log = capture.Take();
    EXPECT_EQ(CountOccurrences(log, kProcessArenaLogPrefix), 0);
    EXPECT_EQ(CountOccurrences(log, kOwnGraphLog),
              kOwnStepGraphByDefault ? 1 : 0);
    EXPECT_EQ(CountOccurrences(log, kCaptureGraphLog),
              kOwnStepGraphByDefault ? 0 : 1);
  }

  // Phase 1: flagged plans with the kill switch
  // LITERT_NVIDIA_DISPATCH_PROCESS_ARENA=0 must keep per-device-context arenas
  // and never allocate the process arena. The flag keeps TensorRT-RTX's
  // capture for both contexts even with the arena switched off.
  std::vector<std::vector<float>> isolated_outputs;
  isolated_outputs.reserve(schedule.size());
  double isolated_worst_abs = 0.0;
  {
    ScopedTestEnv arena_env("LITERT_NVIDIA_DISPATCH_PROCESS_ARENA", "0");
    StderrCapture capture;
    {
      BoundContext fc_ctx;
      BoundContext conv_ctx;
      fc_ctx.Init(api, &runtime, small_fc.bytecode_shared, "small_two_layer_fc",
                  {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kIn},
                  {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kOut});
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      conv_ctx.Init(api, &runtime, large_conv.bytecode_shared,
                    "large_two_layer_conv",
                    {1, TwoLayerConvCase::kHeight, TwoLayerConvCase::kWidth,
                     TwoLayerConvCase::kInC},
                    {1, TwoLayerConvCase::kHeight, TwoLayerConvCase::kWidth,
                     TwoLayerConvCase::kOutC});
      ASSERT_FALSE(::testing::Test::HasFatalFailure());

      for (const StepCall& call : schedule) {
        if (!call.is_conv) {
          std::vector<float> out = fc_ctx.Run(small_fc.inputs[call.step]);
          CheckAgainstReference("isolated_fc", call.step, out,
                                small_fc.refs[call.step], &isolated_worst_abs);
          isolated_outputs.push_back(std::move(out));
        } else {
          std::vector<float> out = conv_ctx.Run(large_conv.inputs[call.step]);
          CheckAgainstReference("isolated_conv", call.step, out,
                                large_conv.refs[call.step],
                                &isolated_worst_abs);
          isolated_outputs.push_back(std::move(out));
        }
      }
    }
    const std::string log = capture.Take();
    EXPECT_EQ(CountOccurrences(log, kProcessArenaLogPrefix), 0);
    EXPECT_EQ(CountOccurrences(log, kCaptureGraphLog), 2);
    EXPECT_EQ(CountOccurrences(log, kOwnGraphLog), 0);
  }

  // Phase 2: flagged plans under default env share the process arena across
  // two separate device contexts, growing it once when large_conv runs and
  // rebinding it when small_fc runs again. Both contexts keep TensorRT-RTX's
  // capture: a context with its own step graph would not bind that arena.
  double shared_worst_abs = 0.0;
  double max_diff_shared_vs_isolated = 0.0;
  int process_arena_allocs = 0;
  {
    ScopedTestEnv arena_env("LITERT_NVIDIA_DISPATCH_PROCESS_ARENA", nullptr);
    StderrCapture capture;
    {
      BoundContext fc_ctx;
      BoundContext conv_ctx;
      fc_ctx.Init(api, &runtime, small_fc.bytecode_shared, "small_two_layer_fc",
                  {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kIn},
                  {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kOut});
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      conv_ctx.Init(api, &runtime, large_conv.bytecode_shared,
                    "large_two_layer_conv",
                    {1, TwoLayerConvCase::kHeight, TwoLayerConvCase::kWidth,
                     TwoLayerConvCase::kInC},
                    {1, TwoLayerConvCase::kHeight, TwoLayerConvCase::kWidth,
                     TwoLayerConvCase::kOutC});
      ASSERT_FALSE(::testing::Test::HasFatalFailure());

      for (size_t idx = 0; idx < schedule.size(); ++idx) {
        const StepCall& call = schedule[idx];
        const std::vector<float> out =
            call.is_conv ? conv_ctx.Run(large_conv.inputs[call.step])
                         : fc_ctx.Run(small_fc.inputs[call.step]);
        CheckAgainstReference(call.is_conv ? "shared_conv" : "shared_fc",
                              call.step, out,
                              call.is_conv ? large_conv.refs[call.step]
                                           : small_fc.refs[call.step],
                              &shared_worst_abs);
        ASSERT_EQ(out.size(), isolated_outputs[idx].size());
        for (size_t i = 0; i < out.size(); ++i) {
          max_diff_shared_vs_isolated =
              std::max(max_diff_shared_vs_isolated,
                       static_cast<double>(
                           std::fabs(out[i] - isolated_outputs[idx][i])));
        }
      }
    }
    const std::string log = capture.Take();
    process_arena_allocs = CountOccurrences(log, kProcessArenaLogPrefix);
    EXPECT_GE(process_arena_allocs, 2)
        << "Expected initial process arena allocation plus grow on larger "
           "engine";
    EXPECT_EQ(CountOccurrences(log, kCaptureGraphLog), 2);
    EXPECT_EQ(CountOccurrences(log, kOwnGraphLog), 0);
  }

  // Phases 3 to 6 run one context of the small FC plan for two steps each, and
  // return what the dispatch logged for it.
  auto run_small_fc = [&](const std::vector<uint8_t>& bytecode,
                          const char* label, std::string* log) {
    StderrCapture capture;
    double worst_abs = 0.0;
    {
      BoundContext context;
      context.Init(api, &runtime, bytecode, "small_two_layer_fc",
                   {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kIn},
                   {1, TwoLayerFcCase::kTokens, TwoLayerFcCase::kOut});
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      for (int step = 0; step < 2; ++step) {
        const std::vector<float> out = context.Run(small_fc.inputs[step]);
        CheckAgainstReference(label, step, out, small_fc.refs[step],
                              &worst_abs);
      }
    }
    *log = capture.Take();
  };

  // Phase 3: a set value decides for the unflagged plan too: "1" gives it
  // TensorRT-RTX's capture.
  {
    ScopedTestEnv graph_env("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "1");
    std::string log;
    run_small_fc(small_fc.bytecode_unflagged, "explicit_capture_fc", &log);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountOccurrences(log, kCaptureGraphLog), 1);
    EXPECT_EQ(CountOccurrences(log, kOwnGraphLog), 0);
  }

  // Phase 4: LITERT_NVIDIA_EXECUTOR_SLOTS is set (one slot, which leaves
  // LITERT_NVIDIA_DISPATCH_SLOTS unset): the unflagged plan keeps
  // TensorRT-RTX's capture, so that a decode slot can be bound to it.
  {
    ScopedTestEnv slots_env("LITERT_NVIDIA_EXECUTOR_SLOTS", "1");
    std::string log;
    run_small_fc(small_fc.bytecode_unflagged, "executor_slots_fc", &log);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountOccurrences(log, kCaptureGraphLog), 1);
    EXPECT_EQ(CountOccurrences(log, kOwnGraphLog), 0);
  }

  // Phase 5: a set value wins over the flag: with "own" a flagged plan
  // captures its own step graph and does not bind the process arena.
  {
    ScopedTestEnv graph_env("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "own");
    std::string log;
    run_small_fc(small_fc.bytecode_shared, "explicit_own_shared_fc", &log);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountOccurrences(log, kOwnGraphLog), 1);
    EXPECT_EQ(CountOccurrences(log, kCaptureGraphLog), 0);
    EXPECT_EQ(CountOccurrences(log, kProcessArenaLogPrefix), 0);
  }

  // Phase 6: LITERT_NVIDIA_DISPATCH_SLOTS is set: the unflagged plan keeps
  // TensorRT-RTX's capture. This phase is the last one: the dispatch reads
  // the number of slots once, at its first use, so that it holds 0 here and
  // the batched steps stay off, while the choice of the graph reads the
  // variable again.
  {
    ScopedTestEnv slots_env("LITERT_NVIDIA_DISPATCH_SLOTS", "2");
    std::string log;
    run_small_fc(small_fc.bytecode_unflagged, "dispatch_slots_fc", &log);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountOccurrences(log, kCaptureGraphLog), 1);
    EXPECT_EQ(CountOccurrences(log, kOwnGraphLog), 0);
  }

  EXPECT_LE(max_diff_shared_vs_isolated, 1e-5);
  std::printf(
      "PROCESS_ARENA_CHECK allocs=%d isolated_worst_abs=%.6e "
      "shared_worst_abs=%.6e max_diff_shared_vs_isolated=%.6e\n",
      process_arena_allocs, isolated_worst_abs, shared_worst_abs,
      max_diff_shared_vs_isolated);
  std::fflush(stdout);

  EXPECT_EQ(api->initialize(nullptr, nullptr, nullptr), kLiteRtStatusOk);
}

}  // namespace
}  // namespace litert::nvidia
