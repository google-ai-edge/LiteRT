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

// Runs plain FP32-activation graphs through the compiler plugin and the public
// dispatch API with default dispatch settings (whole-graph CUDA-graph capture
// enabled). Each graph is invoked four times with distinct inputs so that
// TensorRT-RTX's second-step capture attempt and any fallback to uncaptured
// execution are exercised and checked against scalar references.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

constexpr int kInvocations = 4;
constexpr auto kCudaBufferType = static_cast<LiteRtTensorBufferType>(
    kLiteRtTensorBufferTypeUserCustomBuffer + 1);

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

struct CompiledArtifact {
  std::vector<uint8_t> bytecode;
  std::string function_name;
};

class CaptureFallbackDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // TensorRT-RTX's whole-graph capture is the subject here. Unset, a context
    // captures its own step graph instead.
    cuda_graph_env_.emplace("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "1");

    LiteRtInterface raw_compiler = nullptr;
    ASSERT_EQ(LiteRtCompilerPluginQueryInterface(
                  kLiteRtCompilerPluginInterfaceBasic,
                  {LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_PATCH},
                  &raw_compiler),
              kLiteRtStatusOk);
    compiler_api_ =
        static_cast<const LiteRtCompilerPluginInterface_V1*>(raw_compiler);
    ASSERT_NE(compiler_api_, nullptr);

    LiteRtInterface raw_dispatch = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                            LITERT_DISPATCH_ABI_VERSION_MINOR,
                                            LITERT_DISPATCH_ABI_VERSION_PATCH},
                                           &raw_dispatch),
              kLiteRtStatusOk);
    dispatch_api_ =
        static_cast<const LiteRtDispatchInterface_V1*>(raw_dispatch);
    ASSERT_NE(dispatch_api_, nullptr);
    ASSERT_EQ(dispatch_api_->initialize(&runtime_, nullptr, nullptr),
              kLiteRtStatusOk);
    dispatch_initialized_ = true;
    ASSERT_EQ(
        dispatch_api_->device_context_create(&runtime_, nullptr, &device_),
        kLiteRtStatusOk);
  }

  void TearDown() override {
    if (context_ != nullptr) {
      EXPECT_EQ(dispatch_api_->invocation_context_destroy(context_),
                kLiteRtStatusOk);
    }
    for (auto& buffer : buffers_) {
      if (buffer.handle != 0) {
        EXPECT_EQ(
            dispatch_api_->unregister_tensor_buffer(device_, buffer.handle),
            kLiteRtStatusOk);
      }
    }
    if (device_ != nullptr) {
      EXPECT_EQ(dispatch_api_->device_context_destroy(device_),
                kLiteRtStatusOk);
    }
    if (dispatch_initialized_) {
      EXPECT_EQ(dispatch_api_->initialize(nullptr, nullptr, nullptr),
                kLiteRtStatusOk);
    }
    for (auto& buffer : buffers_) {
      if (buffer.device_ptr != nullptr) {
        cudaFree(buffer.device_ptr);
      }
    }
    cuda_graph_env_.reset();
  }

  CompiledArtifact CompileWithFp32Activations(LiteRtModelT& model) {
    // Do not inherit partition policy or diffusion lowering switches from the
    // caller environment: these graphs are compiled as plain FP32 graphs and
    // gated against FP32/TF32 tolerances.
    ScopedTestEnv policy_env("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY",
                             nullptr);
    ScopedTestEnv fp16_conv_env("LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV",
                                nullptr);
    ScopedTestEnv fp16_islands_env(
        "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS", nullptr);
    ScopedTestEnv nchw_twins_env("LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS",
                                 nullptr);
    ScopedTestEnv fold_int8_env(
        "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS", nullptr);
    ScopedTestEnv hybrid_env("LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS",
                             nullptr);
    ScopedTestEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
    ScopedTestEnv aot_env("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR", nullptr);
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(compiler_api_->create_compiler_plugin(LrtGetCompilerContext(),
                                                    &plugin, nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) {
      return {};
    }
    LiteRtCompiledResult raw_result = nullptr;
    EXPECT_EQ(compiler_api_->compiler_plugin_compile(plugin, nullptr, &model,
                                                     &raw_result),
              kLiteRtStatusOk);
    CompiledArtifact artifact;
    if (raw_result != nullptr) {
      LiteRtParamIndex num_calls = 0;
      EXPECT_EQ(
          compiler_api_->get_num_compiled_result_calls(raw_result, &num_calls),
          kLiteRtStatusOk);
      EXPECT_EQ(num_calls, 1u);
      const void* call_info = nullptr;
      size_t call_info_size = 0;
      LiteRtParamIndex bytecode_index = 0;
      EXPECT_EQ(
          compiler_api_->get_compiled_result_call_info(
              raw_result, 0, &call_info, &call_info_size, &bytecode_index),
          kLiteRtStatusOk);
      if (call_info != nullptr && call_info_size > 0) {
        artifact.function_name.assign(static_cast<const char*>(call_info),
                                      call_info_size);
      }
      const void* data = nullptr;
      size_t size = 0;
      EXPECT_EQ(compiler_api_->get_compiled_result_byte_code(
                    raw_result, bytecode_index, &data, &size),
                kLiteRtStatusOk);
      if (data != nullptr && size > 0) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        artifact.bytecode.assign(bytes, bytes + size);
      }
      compiler_api_->destroy_compiled_result(raw_result);
    }
    compiler_api_->destroy_compiler_plugin(plugin);
    return artifact;
  }

  TestBuffer* AddFloatBuffer(std::initializer_list<int32_t> dims) {
    TestBuffer buffer;
    buffer.type.element_type = kLiteRtElementTypeFloat32;
    buffer.type.layout.rank = dims.size();
    std::copy(dims.begin(), dims.end(), buffer.type.layout.dimensions);
    const auto bytes = litert::internal::GetNumPackedBytes(buffer.type);
    EXPECT_TRUE(bytes.HasValue());
    buffer.bytes = bytes ? *bytes : 0;
    EXPECT_EQ(cudaMalloc(&buffer.device_ptr, buffer.bytes), cudaSuccess);
    buffers_.push_back(buffer);
    return &buffers_.back();
  }

  void RunAndCheckFourInvocations(
      const char* case_name, const CompiledArtifact& artifact,
      std::initializer_list<int32_t> input_dims,
      std::initializer_list<int32_t> output_dims,
      const std::vector<std::vector<float>>& inputs,
      const std::vector<std::vector<float>>& references) {
    ASSERT_FALSE(artifact.bytecode.empty());
    ASSERT_FALSE(artifact.function_name.empty());
    ASSERT_EQ(inputs.size(), static_cast<size_t>(kInvocations));
    ASSERT_EQ(references.size(), static_cast<size_t>(kInvocations));

    TestBuffer* input_buf = AddFloatBuffer(input_dims);
    TestBuffer* output_buf = AddFloatBuffer(output_dims);
    ASSERT_NE(input_buf->device_ptr, nullptr);
    ASSERT_NE(output_buf->device_ptr, nullptr);

    LiteRtMemBuffer bytecode_buffer{};
    bytecode_buffer.fd = -1;
    bytecode_buffer.base_addr = const_cast<uint8_t*>(artifact.bytecode.data());
    bytecode_buffer.size = artifact.bytecode.size();
    {
      // TensorRT-RTX / CUDA runtime whole-graph capture (kWHOLE_GRAPH_CAPTURE)
      // leaves internal 200-byte host allocations that whole-program
      // HeapLeakChecker flags as leaks; scope the disabler strictly to
      // execution-context creation and invocation.
      absl::LeakCheckDisabler leak_disabler;
      ASSERT_EQ(dispatch_api_->invocation_context_create(
                    &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                    &bytecode_buffer, artifact.function_name.c_str(), 1, 1,
                    &context_),
                kLiteRtStatusOk);
    }

    ASSERT_EQ(dispatch_api_->register_tensor_buffer(
                  device_, input_buf->buffer(), &input_buf->handle),
              kLiteRtStatusOk);
    ASSERT_EQ(dispatch_api_->register_tensor_buffer(
                  device_, output_buf->buffer(), &output_buf->handle),
              kLiteRtStatusOk);
    ASSERT_EQ(dispatch_api_->attach_input(context_, 0, input_buf->handle),
              kLiteRtStatusOk);
    ASSERT_EQ(dispatch_api_->attach_output(context_, 0, output_buf->handle),
              kLiteRtStatusOk);

    double worst_abs_err = 0.0;
    double worst_rel_err = 0.0;
    std::string log;
    {
      StderrCapture capture;
      for (int step = 0; step < kInvocations; ++step) {
        ASSERT_EQ(inputs[step].size() * sizeof(float), input_buf->bytes);
        ASSERT_EQ(cudaMemcpy(input_buf->device_ptr, inputs[step].data(),
                             input_buf->bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
        // Pageable H2D cudaMemcpy on legacy stream 0 may return before DMA
        // completes; synchronize stream 0 before dispatch invokes on a
        // cudaStreamNonBlocking stream.
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        {
          absl::LeakCheckDisabler leak_disabler;
          ASSERT_EQ(dispatch_api_->invoke(context_), kLiteRtStatusOk)
              << "case=" << case_name << " step=" << step;
        }
        std::vector<float> actual(references[step].size(), 0.0f);
        ASSERT_EQ(actual.size() * sizeof(float), output_buf->bytes);
        ASSERT_EQ(cudaMemcpy(actual.data(), output_buf->device_ptr,
                             output_buf->bytes, cudaMemcpyDeviceToHost),
                  cudaSuccess);

        double step_max_abs = 0.0;
        double step_max_ref = 0.0;
        for (size_t i = 0; i < actual.size(); ++i) {
          ASSERT_TRUE(std::isfinite(actual[i]))
              << "case=" << case_name << " step=" << step << " index=" << i;
          step_max_ref =
              std::max(step_max_ref,
                       static_cast<double>(std::fabs(references[step][i])));
          step_max_abs = std::max(
              step_max_abs,
              static_cast<double>(std::fabs(actual[i] - references[step][i])));
        }
        const double step_rel =
            step_max_ref > 0.0 ? step_max_abs / step_max_ref : step_max_abs;
        worst_abs_err = std::max(worst_abs_err, step_max_abs);
        worst_rel_err = std::max(worst_rel_err, step_rel);
        // TensorRT-RTX's AOT compiler backend uses TF32 (10-bit input mantissa,
        // FP32 accumulation) for FP32 Conv2D/MatrixMultiply on SM80+ even with
        // BuilderFlag::kTF32 cleared.
        constexpr double kTf32RelTol = 2e-3;
        EXPECT_LE(step_max_abs, kTf32RelTol * step_max_ref + 1e-5)
            << "case=" << case_name << " step=" << step
            << " max_abs=" << step_max_abs << " max_ref=" << step_max_ref;
      }
      log = capture.Take();
    }

    const int warning_count =
        CountOccurrences(log, "CUDA graph capture failed");
    EXPECT_LE(warning_count, 1) << "Fallback warning must fire at most once";
    std::printf(
        "CAPTURE_FALLBACK_CHECK case=%s invocations=%d warning_appeared=%s "
        "warning_count=%d max_abs_err=%.6e max_rel_err=%.6e\n",
        case_name, kInvocations, warning_count > 0 ? "true" : "false",
        warning_count, worst_abs_err, worst_rel_err);
    std::fflush(stdout);
  }

  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtCompilerPluginInterface_V1* compiler_api_ = nullptr;
  const LiteRtDispatchInterface_V1* dispatch_api_ = nullptr;
  bool dispatch_initialized_ = false;
  LiteRtDispatchDeviceContext device_ = nullptr;
  LiteRtDispatchInvocationContext context_ = nullptr;
  std::deque<TestBuffer> buffers_;
  std::optional<ScopedTestEnv> cuda_graph_env_;
};

std::vector<float> MakeStepInput(size_t count, int step) {
  std::vector<float> data(count);
  for (size_t i = 0; i < count; ++i) {
    const int v =
        static_cast<int>((i * 29 + step * 13 + (i / 17) * 5) % 23) - 11;
    data[i] = static_cast<float>(v) * (0.0625f * static_cast<float>(step + 1));
  }
  return data;
}

TEST_F(CaptureFallbackDispatchTest, FullyConnectedFp32WeightsAndActivations) {
  constexpr int32_t kTokens = 32;
  constexpr int32_t kColumns = 256;
  constexpr int32_t kRows = 256;

  std::vector<float> weights(static_cast<size_t>(kRows) * kColumns);
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] =
        static_cast<float>(static_cast<int>((i * 19 + 3) % 21) - 10) * 0.03125f;
  }
  std::vector<float> bias(kRows);
  for (int32_t r = 0; r < kRows; ++r) {
    bias[r] = static_cast<float>((r % 15) - 7) * 0.0625f;
  }

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kColumns}));
  input.SetName("input");
  graph.Inputs().push_back(&input);

  auto& w = graph.EmplaceTensor();
  w.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {kRows, kColumns}));
  w.SetName("weights");
  SetWeightsFromUnownedBuffer(
      w.Weights(), litert::BufferRef<uint8_t>(
                       reinterpret_cast<const uint8_t*>(weights.data()),
                       weights.size() * sizeof(float)));

  auto& b = graph.EmplaceTensor();
  b.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {kRows}));
  b.SetName("bias");
  SetWeightsFromUnownedBuffer(
      b.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(bias.data()),
                                 bias.size() * sizeof(float)));

  auto& output = graph.EmplaceTensor();
  output.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kRows}));
  output.SetName("output");
  graph.Outputs().push_back(&output);

  auto& fc = graph.EmplaceOp();
  fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
  tflite::BuiltinOptionsUnion options;
  tflite::FullyConnectedOptionsT fc_opts;
  fc_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
  fc_opts.weights_format = tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
  fc_opts.keep_num_dims = true;
  options.Set(std::move(fc_opts));
  litert::internal::SetTflOptions(fc, std::move(options));
  litert::internal::AttachInput(&input, fc);
  litert::internal::AttachInput(&w, fc);
  litert::internal::AttachInput(&b, fc);
  litert::internal::AttachOutput(&output, fc);

  const CompiledArtifact artifact = CompileWithFp32Activations(model);
  ASSERT_FALSE(artifact.bytecode.empty());

  std::vector<std::vector<float>> inputs;
  std::vector<std::vector<float>> refs;
  for (int step = 0; step < kInvocations; ++step) {
    inputs.push_back(
        MakeStepInput(static_cast<size_t>(kTokens) * kColumns, step));
    std::vector<float> ref(static_cast<size_t>(kTokens) * kRows, 0.0f);
    for (int32_t m = 0; m < kTokens; ++m) {
      for (int32_t r = 0; r < kRows; ++r) {
        double acc = bias[r];
        for (int32_t k = 0; k < kColumns; ++k) {
          acc += static_cast<double>(
                     inputs.back()[static_cast<size_t>(m) * kColumns + k]) *
                 static_cast<double>(
                     weights[static_cast<size_t>(r) * kColumns + k]);
        }
        ref[static_cast<size_t>(m) * kRows + r] = static_cast<float>(acc);
      }
    }
    refs.push_back(std::move(ref));
  }

  RunAndCheckFourInvocations("fc_fp32", artifact, {1, kTokens, kColumns},
                             {1, kTokens, kRows}, inputs, refs);
}

TEST_F(CaptureFallbackDispatchTest, Conv2d3x3Fp32) {
  constexpr int32_t kHeight = 16;
  constexpr int32_t kWidth = 16;
  constexpr int32_t kInChannels = 32;
  constexpr int32_t kOutChannels = 32;
  constexpr int32_t kKernel = 3;

  // TFLite CONV_2D filter layout is OHWI.
  std::vector<float> filter(static_cast<size_t>(kOutChannels) * kKernel *
                            kKernel * kInChannels);
  for (size_t i = 0; i < filter.size(); ++i) {
    filter[i] =
        static_cast<float>(static_cast<int>((i * 23 + 11) % 19) - 9) * 0.03125f;
  }
  std::vector<float> bias(kOutChannels);
  for (int32_t o = 0; o < kOutChannels; ++o) {
    bias[o] = static_cast<float>((o % 13) - 6) * 0.0625f;
  }

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {1, kHeight, kWidth, kInChannels}));
  input.SetName("input");
  graph.Inputs().push_back(&input);

  auto& f = graph.EmplaceTensor();
  f.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32,
                           {kOutChannels, kKernel, kKernel, kInChannels}));
  f.SetName("filter");
  SetWeightsFromUnownedBuffer(
      f.Weights(), litert::BufferRef<uint8_t>(
                       reinterpret_cast<const uint8_t*>(filter.data()),
                       filter.size() * sizeof(float)));

  auto& b = graph.EmplaceTensor();
  b.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {kOutChannels}));
  b.SetName("bias");
  SetWeightsFromUnownedBuffer(
      b.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(bias.data()),
                                 bias.size() * sizeof(float)));

  auto& output = graph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                      {1, kHeight, kWidth, kOutChannels}));
  output.SetName("output");
  graph.Outputs().push_back(&output);

  auto& conv = graph.EmplaceOp();
  conv.SetOpCode(kLiteRtOpCodeTflConv2d);
  tflite::BuiltinOptionsUnion options;
  tflite::Conv2DOptionsT conv_opts;
  conv_opts.padding = tflite::Padding_SAME;
  conv_opts.stride_w = 1;
  conv_opts.stride_h = 1;
  conv_opts.dilation_w_factor = 1;
  conv_opts.dilation_h_factor = 1;
  conv_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
  options.Set(std::move(conv_opts));
  litert::internal::SetTflOptions(conv, std::move(options));
  litert::internal::AttachInput(&input, conv);
  litert::internal::AttachInput(&f, conv);
  litert::internal::AttachInput(&b, conv);
  litert::internal::AttachOutput(&output, conv);

  const CompiledArtifact artifact = CompileWithFp32Activations(model);
  ASSERT_FALSE(artifact.bytecode.empty());

  std::vector<std::vector<float>> inputs;
  std::vector<std::vector<float>> refs;
  for (int step = 0; step < kInvocations; ++step) {
    inputs.push_back(MakeStepInput(
        static_cast<size_t>(kHeight) * kWidth * kInChannels, step));
    const std::vector<float>& x = inputs.back();
    std::vector<float> ref(static_cast<size_t>(kHeight) * kWidth * kOutChannels,
                           0.0f);
    for (int32_t oh = 0; oh < kHeight; ++oh) {
      for (int32_t ow = 0; ow < kWidth; ++ow) {
        for (int32_t oc = 0; oc < kOutChannels; ++oc) {
          double acc = bias[oc];
          for (int32_t kh = 0; kh < kKernel; ++kh) {
            const int32_t ih = oh + kh - 1;
            if (ih < 0 || ih >= kHeight) continue;
            for (int32_t kw = 0; kw < kKernel; ++kw) {
              const int32_t iw = ow + kw - 1;
              if (iw < 0 || iw >= kWidth) continue;
              const size_t x_base =
                  (static_cast<size_t>(ih) * kWidth + iw) * kInChannels;
              const size_t f_base =
                  (((static_cast<size_t>(oc) * kKernel + kh) * kKernel) + kw) *
                  kInChannels;
              for (int32_t ic = 0; ic < kInChannels; ++ic) {
                acc += static_cast<double>(x[x_base + ic]) *
                       static_cast<double>(filter[f_base + ic]);
              }
            }
          }
          ref[(static_cast<size_t>(oh) * kWidth + ow) * kOutChannels + oc] =
              static_cast<float>(acc);
        }
      }
    }
    refs.push_back(std::move(ref));
  }

  RunAndCheckFourInvocations("conv2d_3x3_fp32", artifact,
                             {1, kHeight, kWidth, kInChannels},
                             {1, kHeight, kWidth, kOutChannels}, inputs, refs);
}

TEST_F(CaptureFallbackDispatchTest,
       FullyConnectedInt8PerChannelWeightsFp32Activations) {
  constexpr int32_t kTokens = 32;
  constexpr int32_t kColumns = 256;
  constexpr int32_t kRows = 256;

  std::vector<int8_t> weights_q(static_cast<size_t>(kRows) * kColumns);
  for (size_t i = 0; i < weights_q.size(); ++i) {
    weights_q[i] =
        static_cast<int8_t>(static_cast<int>((i * 37 + 5) % 251) - 125);
  }
  std::vector<float> scales(kRows);
  std::vector<int64_t> zero_points(kRows, 0);
  std::vector<float> bias(kRows);
  for (int32_t r = 0; r < kRows; ++r) {
    scales[r] = 0.0005f * static_cast<float>(1 + (r % 7));
    bias[r] = static_cast<float>((r % 17) - 8) * 0.0625f;
  }

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kColumns}));
  input.SetName("input");
  graph.Inputs().push_back(&input);

  auto& w = graph.EmplaceTensor();
  w.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {kRows, kColumns}));
  w.SetName("weights_int8");
  SetWeightsFromUnownedBuffer(
      w.Weights(), litert::BufferRef<uint8_t>(
                       reinterpret_cast<const uint8_t*>(weights_q.data()),
                       weights_q.size()));
  w.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                         /*quantized_dimension=*/0, w));

  auto& b = graph.EmplaceTensor();
  b.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {kRows}));
  b.SetName("bias");
  SetWeightsFromUnownedBuffer(
      b.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(bias.data()),
                                 bias.size() * sizeof(float)));

  auto& output = graph.EmplaceTensor();
  output.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kRows}));
  output.SetName("output");
  graph.Outputs().push_back(&output);

  auto& fc = graph.EmplaceOp();
  fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
  tflite::BuiltinOptionsUnion options;
  tflite::FullyConnectedOptionsT fc_opts;
  fc_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
  fc_opts.weights_format = tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
  fc_opts.keep_num_dims = true;
  options.Set(std::move(fc_opts));
  litert::internal::SetTflOptions(fc, std::move(options));
  litert::internal::AttachInput(&input, fc);
  litert::internal::AttachInput(&w, fc);
  litert::internal::AttachInput(&b, fc);
  litert::internal::AttachOutput(&output, fc);

  const CompiledArtifact artifact = CompileWithFp32Activations(model);
  ASSERT_FALSE(artifact.bytecode.empty());

  std::vector<std::vector<float>> inputs;
  std::vector<std::vector<float>> refs;
  for (int step = 0; step < kInvocations; ++step) {
    inputs.push_back(
        MakeStepInput(static_cast<size_t>(kTokens) * kColumns, step));
    std::vector<float> ref(static_cast<size_t>(kTokens) * kRows, 0.0f);
    for (int32_t m = 0; m < kTokens; ++m) {
      for (int32_t r = 0; r < kRows; ++r) {
        double acc = bias[r];
        const double scale = scales[r];
        for (int32_t k = 0; k < kColumns; ++k) {
          const double w_val =
              scale * static_cast<double>(
                          weights_q[static_cast<size_t>(r) * kColumns + k]);
          acc += static_cast<double>(
                     inputs.back()[static_cast<size_t>(m) * kColumns + k]) *
                 w_val;
        }
        ref[static_cast<size_t>(m) * kRows + r] = static_cast<float>(acc);
      }
    }
    refs.push_back(std::move(ref));
  }

  RunAndCheckFourInvocations("fc_int8_per_channel_fp32", artifact,
                             {1, kTokens, kColumns}, {1, kTokens, kRows},
                             inputs, refs);
}

// Verifies aliased CUDA tensor buffer views (a parent buffer plus an offset-0
// subview and an offset-N subview) return fresh host reads across >=2
// invocations with output prefetching enabled.
TEST_F(CaptureFallbackDispatchTest,
       AliasedSubviewHostCacheReadsFreshAcrossInvocations) {
  LiteRtInterface raw_handlers = nullptr;
  ASSERT_EQ(LiteRtDispatchQueryInterface(
                kLiteRtInterfaceCustomTensorBufferHandlers,
                {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                 LITERT_DISPATCH_ABI_VERSION_MINOR,
                 LITERT_DISPATCH_ABI_VERSION_PATCH},
                &raw_handlers),
            kLiteRtStatusOk);
  const auto* handlers =
      static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
  ASSERT_NE(handlers, nullptr);

  auto build_identity_fc = [&](int32_t dim) {
    std::vector<float> weights(static_cast<size_t>(dim) * dim, 0.0f);
    for (int32_t i = 0; i < dim; ++i) {
      weights[static_cast<size_t>(i) * dim + i] = 1.0f;
    }
    std::vector<float> bias(dim, 0.0f);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, dim}));
    input.SetName("input");
    graph.Inputs().push_back(&input);
    auto& w = graph.EmplaceTensor();
    w.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {dim, dim}));
    w.SetName("weights");
    SetWeightsFromUnownedBuffer(
        w.Weights(), litert::BufferRef<uint8_t>(
                         reinterpret_cast<const uint8_t*>(weights.data()),
                         weights.size() * sizeof(float)));
    auto& b = graph.EmplaceTensor();
    b.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {dim}));
    b.SetName("bias");
    SetWeightsFromUnownedBuffer(
        b.Weights(), litert::BufferRef<uint8_t>(
                         reinterpret_cast<const uint8_t*>(bias.data()),
                         bias.size() * sizeof(float)));
    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, dim}));
    output.SetName("output");
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::BuiltinOptionsUnion options;
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    fc_opts.weights_format = tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
    fc_opts.keep_num_dims = true;
    options.Set(std::move(fc_opts));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&w, fc);
    litert::internal::AttachInput(&b, fc);
    litert::internal::AttachOutput(&output, fc);
    return CompileWithFp32Activations(model);
  };

  constexpr int32_t kHalf = 64;
  constexpr int32_t kFull = 128;
  constexpr size_t kHalfBytes = static_cast<size_t>(kHalf) * sizeof(float);
  constexpr size_t kFullBytes = static_cast<size_t>(kFull) * sizeof(float);
  const CompiledArtifact half_art = build_identity_fc(kHalf);
  const CompiledArtifact full_art = build_identity_fc(kFull);
  ASSERT_FALSE(half_art.bytecode.empty());
  ASSERT_FALSE(full_art.bytecode.empty());

  struct ManagedCudaBuffer {
    const LiteRtCustomTensorBufferHandlersDef_V1* handlers = nullptr;
    const LiteRtDispatchInterface_V1* dispatch_api = nullptr;
    LiteRtDispatchDeviceContext device = nullptr;
    HwMemoryInfoPtr hw_info = nullptr;
    TestBuffer tb{};

    ~ManagedCudaBuffer() {
      if (tb.handle != 0) {
        EXPECT_EQ(dispatch_api->unregister_tensor_buffer(device, tb.handle),
                  kLiteRtStatusOk);
      }
      if (hw_info != nullptr) {
        EXPECT_EQ(handlers->destroy_func(hw_info), kLiteRtStatusOk);
      }
    }

    void Register(int32_t dim, size_t bytes) {
      tb.type.element_type = kLiteRtElementTypeFloat32;
      tb.type.layout.rank = 3;
      tb.type.layout.dimensions[0] = 1;
      tb.type.layout.dimensions[1] = 1;
      tb.type.layout.dimensions[2] = dim;
      tb.bytes = bytes;
      tb.device_ptr = hw_info->memory_handle;
      ASSERT_EQ(dispatch_api->register_tensor_buffer(device, tb.buffer(),
                                                     &tb.handle),
                kLiteRtStatusOk);
    }

    void WriteHost(const std::vector<float>& vals) {
      void* ptr = nullptr;
      ASSERT_EQ(handlers->lock_func(hw_info, kLiteRtTensorBufferLockModeWrite,
                                    &ptr),
                kLiteRtStatusOk);
      std::memcpy(ptr, vals.data(), vals.size() * sizeof(float));
      ASSERT_EQ(handlers->unlock_func(hw_info), kLiteRtStatusOk);
    }

    std::vector<float> ReadHost(size_t count) {
      void* ptr = nullptr;
      EXPECT_EQ(
          handlers->lock_func(hw_info, kLiteRtTensorBufferLockModeRead, &ptr),
          kLiteRtStatusOk);
      std::vector<float> out(count, 0.0f);
      if (ptr != nullptr) {
        std::memcpy(out.data(), ptr, count * sizeof(float));
      }
      EXPECT_EQ(handlers->unlock_func(hw_info), kLiteRtStatusOk);
      return out;
    }
  };

  ManagedCudaBuffer in_half{handlers, dispatch_api_, device_};
  ManagedCudaBuffer in_full{handlers, dispatch_api_, device_};
  ManagedCudaBuffer parent{handlers, dispatch_api_, device_};
  ManagedCudaBuffer view0{handlers, dispatch_api_, device_};
  ManagedCudaBuffer view1{handlers, dispatch_api_, device_};

  const LiteRtRankedTensorType half_type =
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kHalf})
          .second.ranked_tensor_type;
  const LiteRtRankedTensorType full_type =
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kFull})
          .second.ranked_tensor_type;
  ASSERT_EQ(handlers->create_func(0, 0, &half_type, kCudaBufferType, kHalfBytes,
                                  kHalfBytes, &in_half.hw_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(0, 0, &full_type, kCudaBufferType, kFullBytes,
                                  kFullBytes, &in_full.hw_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(0, 0, &full_type, kCudaBufferType, kFullBytes,
                                  kFullBytes, &parent.hw_info),
            kLiteRtStatusOk);
  void* base_ptr = parent.hw_info->memory_handle;
  ASSERT_EQ(handlers->import_func(0, 0, &half_type, kCudaBufferType, base_ptr,
                                  kHalfBytes, kHalfBytes, &view0.hw_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->import_func(0, 0, &half_type, kCudaBufferType,
                                  static_cast<char*>(base_ptr) + kHalfBytes,
                                  kHalfBytes, kHalfBytes, &view1.hw_info),
            kLiteRtStatusOk);
  in_half.Register(kHalf, kHalfBytes);
  in_full.Register(kFull, kFullBytes);
  parent.Register(kFull, kFullBytes);
  view0.Register(kHalf, kHalfBytes);
  view1.Register(kHalf, kHalfBytes);

  auto make_ctx = [&](const CompiledArtifact& art) {
    LiteRtMemBuffer buf{};
    buf.fd = -1;
    buf.base_addr = const_cast<uint8_t*>(art.bytecode.data());
    buf.size = art.bytecode.size();
    LiteRtDispatchInvocationContext ctx = nullptr;
    {
      absl::LeakCheckDisabler leak_disabler;
      EXPECT_EQ(dispatch_api_->invocation_context_create(
                    &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                    &buf, art.function_name.c_str(), 1, 1, &ctx),
                kLiteRtStatusOk);
    }
    return ctx;
  };
  LiteRtDispatchInvocationContext ctx_view0 = make_ctx(half_art);
  LiteRtDispatchInvocationContext ctx_view1 = make_ctx(half_art);
  LiteRtDispatchInvocationContext ctx_parent = make_ctx(full_art);
  ASSERT_NE(ctx_view0, nullptr);
  ASSERT_NE(ctx_view1, nullptr);
  ASSERT_NE(ctx_parent, nullptr);
  struct CtxCleanup {
    const LiteRtDispatchInterface_V1* api;
    std::vector<LiteRtDispatchInvocationContext> ctxs;
    ~CtxCleanup() {
      for (auto* c : ctxs) {
        if (c != nullptr) {
          EXPECT_EQ(api->invocation_context_destroy(c), kLiteRtStatusOk);
        }
      }
    }
  } cleanup{dispatch_api_, {ctx_view0, ctx_view1, ctx_parent}};

  ASSERT_EQ(dispatch_api_->attach_input(ctx_view0, 0, in_half.tb.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(dispatch_api_->attach_output(ctx_view0, 0, view0.tb.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(dispatch_api_->attach_input(ctx_view1, 0, in_half.tb.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(dispatch_api_->attach_output(ctx_view1, 0, view1.tb.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(dispatch_api_->attach_input(ctx_parent, 0, in_full.tb.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(dispatch_api_->attach_output(ctx_parent, 0, parent.tb.handle),
            kLiteRtStatusOk);

  auto check_vec = [](const char* label, const std::vector<float>& got,
                      const std::vector<float>& want) {
    ASSERT_EQ(got.size(), want.size()) << label;
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_NEAR(got[i], want[i], 1e-3f) << label << " i=" << i;
    }
  };
  auto make_vec = [](int32_t n, float base) {
    std::vector<float> v(n);
    for (int32_t i = 0; i < n; ++i) v[i] = base + 0.25f * static_cast<float>(i);
    return v;
  };

  // Steps 0 & 1: write view0 and view1 via dispatch; verify step 1 does not
  // return stale step-0 host caches on view0, view1, or parent.
  for (int step = 0; step < 2; ++step) {
    const std::vector<float> a = make_vec(kHalf, 10.0f * (step + 1));
    const std::vector<float> b = make_vec(kHalf, 100.0f * (step + 1));
    std::vector<float> ab = a;
    ab.insert(ab.end(), b.begin(), b.end());

    in_half.WriteHost(a);
    {
      absl::LeakCheckDisabler leak_disabler;
      ASSERT_EQ(dispatch_api_->invoke(ctx_view0), kLiteRtStatusOk);
    }
    in_half.WriteHost(b);
    {
      absl::LeakCheckDisabler leak_disabler;
      ASSERT_EQ(dispatch_api_->invoke(ctx_view1), kLiteRtStatusOk);
    }

    check_vec("view0", view0.ReadHost(kHalf), a);
    check_vec("view1", view1.ReadHost(kHalf), b);
    check_vec("parent", parent.ReadHost(kFull), ab);
  }

  // Step 2: write full parent via dispatch; Discard must invalidate both
  // offset-0 view0 AND offset-N view1.
  const std::vector<float> full_v = make_vec(kFull, -50.0f);
  const std::vector<float> first_half(full_v.begin(), full_v.begin() + kHalf);
  const std::vector<float> second_half(full_v.begin() + kHalf, full_v.end());
  in_full.WriteHost(full_v);
  {
    absl::LeakCheckDisabler leak_disabler;
    ASSERT_EQ(dispatch_api_->invoke(ctx_parent), kLiteRtStatusOk);
  }

  check_vec("parent_step2", parent.ReadHost(kFull), full_v);
  check_vec("view0_step2", view0.ReadHost(kHalf), first_half);
  check_vec("view1_step2", view1.ReadHost(kHalf), second_half);
}

}  // namespace
}  // namespace litert::nvidia
