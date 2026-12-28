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

#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/int8_cache_sdpa.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/weight_holder_calibration.h"
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace {

// Sets or clears an environment variable for a scope and restores the prior
// value on exit.
class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* current = std::getenv(name); current != nullptr) {
      previous_ = current;
    }
    if (value == nullptr) {
      unsetenv(name_.c_str());
    } else {
      setenv(name_.c_str(), value, 1);
    }
  }
  ~ScopedTestEnv() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

class DefaultTestEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    envs_.push_back(std::make_unique<ScopedTestEnv>(
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "bf16"));
    envs_.push_back(std::make_unique<ScopedTestEnv>(
        "LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0"));
    envs_.push_back(std::make_unique<ScopedTestEnv>(
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0"));
#ifdef LITERT_NVIDIA_TEST_REAL_ROWS_OFF
    envs_.push_back(std::make_unique<ScopedTestEnv>(
        "LITERT_NVIDIA_GEMM_INT8_REAL_ROWS", "0"));
#endif
  }

  void TearDown() override {
    while (!envs_.empty()) envs_.pop_back();
  }

 private:
  std::vector<std::unique_ptr<ScopedTestEnv>> envs_;
};

[[maybe_unused]] const ::testing::Environment* const kDefaultTestEnvironment =
    ::testing::AddGlobalTestEnvironment(new DefaultTestEnvironment());

// Packs signed INT4 values two per byte, low nibble first (TFLite layout).
std::vector<uint8_t> PackInt4(const std::vector<int8_t>& values) {
  std::vector<uint8_t> packed((values.size() + 1) / 2);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint8_t nibble = static_cast<uint8_t>(values[i]) & 0x0F;
    packed[i / 2] |= i % 2 == 0 ? nibble : nibble << 4;
  }
  return packed;
}

}  // namespace

uint16_t Fp16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 112;
  uint32_t mantissa = bits & 0x7FFFFF;
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000;
    const uint32_t shift = static_cast<uint32_t>(14 - exponent);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (rest > halfway || (rest == halfway && (half & 1))) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  if (exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00);
  }
  uint32_t half =
      sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) {
    ++half;
  }
  return static_cast<uint16_t>(half);
}

uint16_t FloatToBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

float Fp16ToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000) << 16;
  const uint32_t exponent = (half >> 10) & 0x1F;
  const uint32_t mantissa = half & 0x3FF;
  uint32_t bits = 0;
  if (exponent == 0) {
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return (half & 0x8000) ? -magnitude : magnitude;
  }
  if (exponent == 31) {
    bits = sign | 0x7F800000 | (mantissa << 13);
  } else {
    bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

TEST(TensorRtGraphBuilderTest, SharedWeightsFollowTheWeightStoreByDefault) {
  // The target sets LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS=0; the default is
  // checked unset and the setting restored at the end.
  unsetenv("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS");
  unsetenv("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR");
  unsetenv("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH");
  unsetenv("LITERT_NVIDIA_TENSORRT_WEIGHT_STORE");
  unsetenv("G4MODEL");
  EXPECT_FALSE(litert::nvidia::TensorRtSharedWeightsEnabled());
  setenv("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR", "/aot", 1);
  EXPECT_FALSE(litert::nvidia::TensorRtSharedWeightsEnabled());
  setenv("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH", "/model.litertlm", 1);
  EXPECT_TRUE(litert::nvidia::TensorRtSharedWeightsEnabled());
  setenv("LITERT_NVIDIA_TENSORRT_WEIGHT_STORE", "0", 1);
  EXPECT_FALSE(litert::nvidia::TensorRtSharedWeightsEnabled());
  unsetenv("LITERT_NVIDIA_TENSORRT_WEIGHT_STORE");
  setenv("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0", 1);
  EXPECT_FALSE(litert::nvidia::TensorRtSharedWeightsEnabled());
  unsetenv("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR");
  unsetenv("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH");
  // Without a store, shared weights mean weight-stripped plans: only asked.
  setenv("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "1", 1);
  EXPECT_TRUE(litert::nvidia::TensorRtSharedWeightsEnabled());
  setenv("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0", 1);
}

TEST(TensorRtGraphBuilderTest, Int4FullyConnectedBlockScales) {
  // K=128 selects the block-scaled encoding (block 64); K=80 has no block
  // candidate and keeps the per-channel dequantize. Both must reproduce the
  // FP32 reference of the same per-channel INT4 weights.
  for (int32_t k : {128, 80}) {
    SCOPED_TRACE(k);
    constexpr int32_t kM = 16;
    constexpr int32_t kN = 32;
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kM, k}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    std::vector<int8_t> values(static_cast<size_t>(kN) * k);
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<int8_t>((i * 7 + i / k * 3) % 16) - 8;
    }
    const std::vector<uint8_t> packed = PackInt4(values);
    auto& weights = graph.EmplaceTensor();
    weights.SetType(MakeRankedTensorType(kLiteRtElementTypeInt4, {kN, k}));
    weights.SetName("weights");
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(packed.data(), packed.size()));
    std::vector<float> scales(kN);
    for (int32_t n = 0; n < kN; ++n) {
      scales[n] = 0.01f * (n + 1);
    }
    const std::vector<int64_t> zero_points(kN, 0);
    weights.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                                 /*quantized_dim=*/0, weights));

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kM, kN}));
    output.SetName("output");
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    litert::internal::AttachOutput(&output, fc);

    const auto* compiler_context = LrtGetCompilerContext();
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(compiler_context, &fc)));
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(compiler_context, &graph));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    // Block scales fuse the dequantize into one Myelin GEMM kernel instead of
    // materializing the weights before a separate matmul layer.
    EXPECT_EQ(layers.find("[Matrix Multiply]") == std::string::npos, k == 128)
        << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    // BF16-exact activations keep the reference error to output rounding.
    std::vector<float> activations(static_cast<size_t>(kM) * k);
    for (int32_t m = 0; m < kM; ++m) {
      for (int32_t i = 0; i < k; ++i) {
        activations[m * k + i] = 0.125f * (m + 1) * ((i % 5) - 2);
      }
    }
    std::vector<float> actual(static_cast<size_t>(kM) * kN);
    void* device_input = nullptr;
    void* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output, actual.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(device_input, activations.data(),
                   activations.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_input));
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_output));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(actual.data(), device_output,
                         actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int32_t m = 0; m < kM; ++m) {
      for (int32_t n = 0; n < kN; ++n) {
        float expected = 0.0f;
        for (int32_t i = 0; i < k; ++i) {
          expected += activations[m * k + i] * values[n * k + i];
        }
        expected *= scales[n];
        EXPECT_NEAR(actual[m * kN + n], expected,
                    0.02f * std::fabs(expected) + 1e-3f)
            << "m=" << m << " n=" << n;
      }
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, CudaSubbyteGemvGroupSharesOneLaunch) {
  // Two M=1 INT4 fully connected ops reading the same activation, as Gemma's
  // q/k/v projections do. With group fusion they must build one plugin layer
  // and still match the FP32 reference; without it, one plugin per op.
  constexpr int32_t kK = 64;
  const std::array<int32_t, 2> rows = {8, 16};
  for (bool fuse : {true, false}) {
    SCOPED_TRACE(fuse);
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
    setenv("LITERT_NVIDIA_TENSORRT_FUSE_GEMV_GROUPS", fuse ? "1" : "0", 1);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kK}));
    input.SetName("input");
    graph.Inputs().push_back(&input);
    std::vector<std::vector<int8_t>> values(rows.size());
    std::vector<std::vector<uint8_t>> packed(rows.size());
    std::vector<std::vector<float>> scales(rows.size());
    std::vector<LiteRtTensorT*> outputs;
    for (size_t f = 0; f < rows.size(); ++f) {
      values[f].resize(static_cast<size_t>(rows[f]) * kK);
      for (size_t i = 0; i < values[f].size(); ++i) {
        values[f][i] = static_cast<int8_t>((i * 5 + f * 3) % 16) - 8;
      }
      packed[f] = PackInt4(values[f]);
      auto& weights = graph.EmplaceTensor();
      weights.SetType(
          MakeRankedTensorType(kLiteRtElementTypeInt4, {rows[f], kK}));
      weights.SetName("weights" + std::to_string(f));
      SetWeightsFromUnownedBuffer(
          weights.Weights(),
          litert::BufferRef<uint8_t>(packed[f].data(), packed[f].size()));
      scales[f].resize(rows[f]);
      for (int32_t n = 0; n < rows[f]; ++n) {
        scales[f][n] = 0.005f * (n + 1 + f);
      }
      const std::vector<int64_t> zero_points(rows[f], 0);
      weights.SetQarams(MakePerChannelQuantization(
          scales[f], zero_points, /*quantized_dim=*/0, weights));
      auto& output = graph.EmplaceTensor();
      output.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, rows[f]}));
      output.SetName("output" + std::to_string(f));
      graph.Outputs().push_back(&output);
      outputs.push_back(&output);
      auto& fc = graph.EmplaceOp();
      fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(fc, std::move(options));
      litert::internal::AttachInput(&input, fc);
      litert::internal::AttachInput(&weights, fc);
      litert::internal::AttachOutput(&output, fc);
    }

    const auto* compiler_context = LrtGetCompilerContext();
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(compiler_context, &graph));
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
    unsetenv("LITERT_NVIDIA_TENSORRT_FUSE_GEMV_GROUPS");
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->output_names.size(), rows.size());

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    // The launches are named after their output, "cuda_subbyte_gemv_<tensor>"
    // or "cuda_subbyte_gemv_group_<tensors>".
    size_t plugin_layers = 0;
    for (size_t at = layers.find("cuda_subbyte_gemv_"); at != std::string::npos;
         at = layers.find("cuda_subbyte_gemv_", at + 1)) {
      if (layers.compare(at, 23, "cuda_subbyte_gemv_slice") != 0) {
        ++plugin_layers;
      }
    }
    EXPECT_EQ(plugin_layers, fuse ? 1 : rows.size()) << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    std::vector<float> activations(kK);
    for (int32_t i = 0; i < kK; ++i) {
      activations[i] = 0.25f * ((i % 7) - 3);
    }
    void* device_input = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(device_input, activations.data(),
                   activations.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_input));
    std::vector<void*> device_outputs(rows.size(), nullptr);
    for (size_t f = 0; f < rows.size(); ++f) {
      ASSERT_EQ(cudaMalloc(&device_outputs[f], rows[f] * sizeof(float)),
                cudaSuccess);
      ASSERT_TRUE(context->setTensorAddress(built->output_names[f].c_str(),
                                            device_outputs[f]));
    }
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t f = 0; f < rows.size(); ++f) {
      std::vector<float> actual(rows[f]);
      ASSERT_EQ(
          cudaMemcpy(actual.data(), device_outputs[f],
                     actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
          cudaSuccess);
      for (int32_t n = 0; n < rows[f]; ++n) {
        float expected = 0.0f;
        for (int32_t i = 0; i < kK; ++i) {
          expected += activations[i] * values[f][n * kK + i];
        }
        expected *= scales[f][n];
        EXPECT_NEAR(actual[n], expected, 0.02f * std::fabs(expected) + 1e-3f)
            << "fc=" << f << " n=" << n;
      }
      EXPECT_EQ(cudaFree(device_outputs[f]), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, Int8PerChannelProjectionRunsOnTheGemv) {
  // Gemma 4 E2B/E4B's per-layer embedding gate and projection: M=1 fully
  // connected ops with INT8 per-channel weights. They take the CUDA GEMV
  // plugin like the sub-byte projections (TensorRT would dequantize the
  // weights every step) and match the FP32 reference.
  constexpr int32_t kK = 256;
  constexpr int32_t kN = 24;
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kK}));
  input.SetName("input");
  graph.Inputs().push_back(&input);
  std::vector<int8_t> values(static_cast<size_t>(kN) * kK);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int8_t>((i * 37 + i / 7) % 256) - 128;
  }
  auto& weights = graph.EmplaceTensor();
  weights.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {kN, kK}));
  weights.SetName("weights");
  SetWeightsFromUnownedBuffer(
      weights.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<uint8_t*>(values.data()),
                                 values.size()));
  std::vector<float> scales(kN);
  for (int32_t n = 0; n < kN; ++n) {
    scales[n] = 0.001f * (n + 1);
  }
  const std::vector<int64_t> zero_points(kN, 0);
  weights.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                               /*quantized_dim=*/0, weights));
  auto& output = graph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kN}));
  output.SetName("output");
  graph.Outputs().push_back(&output);
  auto& fc = graph.EmplaceOp();
  fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
  tflite::FullyConnectedOptionsT fc_options;
  fc_options.keep_num_dims = true;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(fc_options));
  litert::internal::SetTflOptions(fc, std::move(options));
  litert::internal::AttachInput(&input, fc);
  litert::internal::AttachInput(&weights, fc);
  litert::internal::AttachOutput(&output, fc);

  const auto* compiler_context = LrtGetCompilerContext();
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(compiler_context, &graph));
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->output_names.size(), 1u);

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  const std::string layers = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  EXPECT_NE(layers.find("cuda_subbyte_gemv_"), std::string::npos) << layers;

  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  std::vector<float> activations(kK);
  for (int32_t i = 0; i < kK; ++i) {
    activations[i] = 0.125f * ((i % 11) - 5);
  }
  void* device_input = nullptr;
  ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(device_input, activations.data(),
                 activations.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[0].c_str(), device_input));
  void* device_output = nullptr;
  ASSERT_EQ(cudaMalloc(&device_output, kN * sizeof(float)), cudaSuccess);
  ASSERT_TRUE(
      context->setTensorAddress(built->output_names[0].c_str(), device_output));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<float> actual(kN);
  ASSERT_EQ(cudaMemcpy(actual.data(), device_output,
                       actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int32_t n = 0; n < kN; ++n) {
    float expected = 0.0f;
    for (int32_t i = 0; i < kK; ++i) {
      expected += activations[i] * values[n * kK + i];
    }
    expected *= scales[n];
    EXPECT_NEAR(actual[n], expected, 0.02f * std::fabs(expected) + 1e-3f)
        << "n=" << n;
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_output), cudaSuccess);
  EXPECT_EQ(cudaFree(device_input), cudaSuccess);
}

TEST(TensorRtGraphBuilderTest, FewRowsRunOnTheBatchedGemv) {
  // A verify step: four activation rows through an INT4 group (two
  // projections of one activation) and an INT2 projection run on the batched
  // GEMV of the CUDA subbyte plugin, as decode does with one row, and match
  // the FP32 reference. Neither product is one the tensor-core GEMM takes.
  constexpr int32_t kM = 4;
  constexpr int32_t kK = 64;
  const std::array<int32_t, 3> rows = {8, 16, 24};
  const std::array<LiteRtElementType, 3> types = {
      kLiteRtElementTypeInt4, kLiteRtElementTypeInt4, kLiteRtElementTypeInt2};
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kM, kK}));
  input.SetName("input");
  graph.Inputs().push_back(&input);
  std::vector<std::vector<int8_t>> values(rows.size());
  std::vector<std::vector<uint8_t>> packed(rows.size());
  std::vector<std::vector<float>> scales(rows.size());
  for (size_t f = 0; f < rows.size(); ++f) {
    values[f].resize(static_cast<size_t>(rows[f]) * kK);
    const int span = types[f] == kLiteRtElementTypeInt2 ? 4 : 16;
    for (size_t i = 0; i < values[f].size(); ++i) {
      values[f][i] = static_cast<int8_t>((i * 5 + f * 3) % span) - span / 2;
    }
    if (types[f] == kLiteRtElementTypeInt2) {
      packed[f].assign(values[f].size() / 4, 0);
      for (size_t i = 0; i < values[f].size(); ++i) {
        packed[f][i / 4] |= (static_cast<uint8_t>(values[f][i]) & 3)
                            << (2 * (i % 4));
      }
    } else {
      packed[f] = PackInt4(values[f]);
    }
    auto& weights = graph.EmplaceTensor();
    weights.SetType(MakeRankedTensorType(types[f], {rows[f], kK}));
    weights.SetName("weights" + std::to_string(f));
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(packed[f].data(), packed[f].size()));
    scales[f].resize(rows[f]);
    for (int32_t n = 0; n < rows[f]; ++n) {
      scales[f][n] = 0.005f * (n + 1 + f);
    }
    const std::vector<int64_t> zero_points(rows[f], 0);
    weights.SetQarams(MakePerChannelQuantization(scales[f], zero_points,
                                                 /*quantized_dim=*/0, weights));
    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kM, rows[f]}));
    output.SetName("output" + std::to_string(f));
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    litert::internal::AttachOutput(&output, fc);
  }

  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->output_names.size(), rows.size());

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  const std::string layers = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  // One group launch for the two INT4 projections, one for the INT2 one, and
  // no TensorRT matmul.
  EXPECT_NE(layers.find("cuda_subbyte_gemv_group_"), std::string::npos)
      << layers;
  size_t plugin_layers = 0;
  for (size_t at = layers.find("cuda_subbyte_gemv_"); at != std::string::npos;
       at = layers.find("cuda_subbyte_gemv_", at + 1)) {
    if (layers.compare(at, 23, "cuda_subbyte_gemv_slice") != 0) {
      ++plugin_layers;
    }
  }
  EXPECT_EQ(plugin_layers, 2u) << layers;
  EXPECT_EQ(layers.find("Matrix Multiply"), std::string::npos) << layers;

  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  std::vector<float> activations(static_cast<size_t>(kM) * kK);
  for (size_t i = 0; i < activations.size(); ++i) {
    activations[i] = 0.25f * static_cast<float>(static_cast<int>(i % 7) - 3) +
                     0.125f * static_cast<float>(i / kK);
  }
  void* device_input = nullptr;
  ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(device_input, activations.data(),
                 activations.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[0].c_str(), device_input));
  std::vector<void*> device_outputs(rows.size(), nullptr);
  for (size_t f = 0; f < rows.size(); ++f) {
    ASSERT_EQ(cudaMalloc(&device_outputs[f],
                         static_cast<size_t>(kM) * rows[f] * sizeof(float)),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(built->output_names[f].c_str(),
                                          device_outputs[f]));
  }
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  for (size_t f = 0; f < rows.size(); ++f) {
    std::vector<float> actual(static_cast<size_t>(kM) * rows[f]);
    ASSERT_EQ(cudaMemcpy(actual.data(), device_outputs[f],
                         actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int32_t m = 0; m < kM; ++m) {
      for (int32_t n = 0; n < rows[f]; ++n) {
        float expected = 0.0f;
        for (int32_t i = 0; i < kK; ++i) {
          expected += Bf16ToFloat(FloatToBf16(
                          activations[static_cast<size_t>(m) * kK + i])) *
                      values[f][n * kK + i];
        }
        expected *= scales[f][n];
        EXPECT_NEAR(actual[static_cast<size_t>(m) * rows[f] + n], expected,
                    0.02f * std::fabs(expected) + 1e-3f)
            << "fc=" << f << " m=" << m << " n=" << n;
      }
    }
    EXPECT_EQ(cudaFree(device_outputs[f]), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_input), cudaSuccess);
}

TEST(TensorRtGraphBuilderTest, WeightStoreKeepsPluginWeightsOutOfThePlan) {
  if (!litert::nvidia::TensorRtWeightHoldersSupported()) {
    GTEST_SKIP() << "Needs the weight placeholders of TensorRT-RTX 1.7.";
  }
  // The two projections of CudaSubbyteGemvGroupSharesOneLaunch, with their
  // weights as views of a memory-mapped file, as the weights of a model file
  // are. With a weight store the plan holds a placeholder instead of them.
  constexpr int32_t kK = 64;
  constexpr uint64_t kGranule = 2 << 20;
  // The weights sit apart in the file: 8 rows at 4096 and 16 rows at 12288.
  const std::array<int32_t, 2> rows = {8, 16};
  const std::array<uint64_t, 2> file_offsets = {4096, 12288};
  std::vector<std::vector<int8_t>> values(rows.size());
  std::vector<uint8_t> file_bytes(1 << 16, 0x5a);
  for (size_t f = 0; f < rows.size(); ++f) {
    values[f].resize(static_cast<size_t>(rows[f]) * kK);
    for (size_t i = 0; i < values[f].size(); ++i) {
      values[f][i] = static_cast<int8_t>((i * 5 + f * 3) % 16) - 8;
    }
    const std::vector<uint8_t> packed = PackInt4(values[f]);
    std::memcpy(file_bytes.data() + file_offsets[f], packed.data(),
                packed.size());
  }
  std::string path = ::testing::TempDir() + "/weight_store_model.XXXXXX";
  const int fd = mkstemp(path.data());
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, file_bytes.data(), file_bytes.size()),
            static_cast<ssize_t>(file_bytes.size()));
  auto* mapping = static_cast<const uint8_t*>(mmap(
      nullptr, file_bytes.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0));
  close(fd);
  ASSERT_NE(mapping, MAP_FAILED);

  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kK}));
  input.SetName("input");
  graph.Inputs().push_back(&input);
  std::vector<std::vector<float>> scales(rows.size());
  for (size_t f = 0; f < rows.size(); ++f) {
    auto& weights = graph.EmplaceTensor();
    weights.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt4, {rows[f], kK}));
    weights.SetName("weights" + std::to_string(f));
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(mapping + file_offsets[f],
                                   static_cast<size_t>(rows[f]) * kK / 2));
    scales[f].resize(rows[f]);
    for (int32_t n = 0; n < rows[f]; ++n) {
      scales[f][n] = 0.005f * (n + 1 + f);
    }
    const std::vector<int64_t> zero_points(rows[f], 0);
    weights.SetQarams(MakePerChannelQuantization(scales[f], zero_points,
                                                 /*quantized_dim=*/0, weights));
    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, rows[f]}));
    output.SetName("output" + std::to_string(f));
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    litert::internal::AttachOutput(&output, fc);
  }

  auto store = litert::nvidia::TensorRtWeightStoreBuilder::Create(
      path, kGranule, /*segment_bytes=*/kGranule);
  ASSERT_TRUE(store.HasValue()) << store.Error().Message();
  const auto* compiler_context = LrtGetCompilerContext();
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(compiler_context, &graph), {}, store->get());
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  // One launch reads both projections: one segment of one granule, made of
  // the two pieces of the file, behind one holder of two granules.
  ASSERT_EQ((*store)->segments().size(), 1);
  const auto& segment = (*store)->segments()[0];
  EXPECT_TRUE(segment.closed);
  EXPECT_EQ(segment.size, kGranule);
  ASSERT_EQ(segment.pieces.size(), 2);
  EXPECT_EQ(segment.pieces[0].source_offset, file_offsets[0]);
  EXPECT_EQ(segment.pieces[0].segment_offset, 0);
  EXPECT_EQ(segment.pieces[1].source_offset, file_offsets[1]);
  EXPECT_EQ(segment.pieces[1].segment_offset, rows[0] * kK / 2);
  ASSERT_EQ(built->weight_holders.size(), 1);
  EXPECT_EQ(built->weight_holders[0].segment, 0);
  EXPECT_EQ(built->weight_holders[0].bytes, 2 * kGranule);
  EXPECT_TRUE(built->refit_weights.empty());
  // The plan holds neither the weights nor the 4 MiB placeholder.
  EXPECT_LT(built->engine.size(), 1 << 20);

  auto calibration = litert::nvidia::CalibrateTensorRtWeightHolders(
      built->engine.data(), built->engine.size(), built->weight_holders,
      kGranule);
  ASSERT_TRUE(calibration.HasValue()) << calibration.Error().Message();
  ASSERT_EQ(calibration->holder_offsets.size(), 1);
  EXPECT_EQ(calibration->holder_offsets[0] % 128, 0);
  EXPECT_EQ(calibration->weight_data_size % kGranule, 0);
  const uint64_t holder_offset = calibration->holder_offsets[0];
  const uint64_t segment_offset =
      (holder_offset + kGranule - 1) / kGranule * kGranule;
  EXPECT_LE(segment_offset + kGranule, calibration->weight_data_size);
  // The private runs are whole pages outside the segment, in order.
  uint64_t run_end = 0;
  for (const auto& run : calibration->private_runs) {
    EXPECT_EQ(run.offset % 4096, 0);
    EXPECT_EQ(run.data.size() % 4096, 0);
    EXPECT_GE(run.offset, run_end);
    run_end = run.offset + run.data.size();
    EXPECT_TRUE(run_end <= segment_offset ||
                run.offset >= segment_offset + kGranule);
  }
  EXPECT_LE(run_end, calibration->weight_data_size);

  // Load the plan as the runtime does, except that the holder is refitted
  // from host memory instead of mapped: the segment goes where the plugin
  // looks for it, at the first granule boundary inside the holder.
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::vector<uint8_t> holder(built->weight_holders[0].bytes, 0xee);
  for (const auto& piece : segment.pieces) {
    std::memcpy(
        holder.data() + (segment_offset - holder_offset) + piece.segment_offset,
        file_bytes.data() + piece.source_offset, piece.size);
  }
  {
    std::unique_ptr<nvinfer1::IRefitter> refitter(
        nvinfer1::createInferRefitter(*engine, logger));
    ASSERT_NE(refitter, nullptr);
    // The holder is the only stripped weight of the plan.
    ASSERT_EQ(refitter->getAllWeights(0, nullptr), 1);
    ASSERT_TRUE(refitter->setNamedWeights(
        built->weight_holders[0].name.c_str(),
        nvinfer1::Weights{nvinfer1::DataType::kINT64, holder.data(),
                          static_cast<int64_t>(holder.size() / 8)}));
    ASSERT_TRUE(refitter->refitCudaEngine());
  }
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  std::vector<float> activations(kK);
  for (int32_t i = 0; i < kK; ++i) {
    activations[i] = 0.25f * ((i % 7) - 3);
  }
  void* device_input = nullptr;
  ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(device_input, activations.data(),
                 activations.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[0].c_str(), device_input));
  std::vector<void*> device_outputs(rows.size(), nullptr);
  for (size_t f = 0; f < rows.size(); ++f) {
    ASSERT_EQ(cudaMalloc(&device_outputs[f], rows[f] * sizeof(float)),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(built->output_names[f].c_str(),
                                          device_outputs[f]));
  }
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  for (size_t f = 0; f < rows.size(); ++f) {
    std::vector<float> actual(rows[f]);
    ASSERT_EQ(cudaMemcpy(actual.data(), device_outputs[f],
                         actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int32_t n = 0; n < rows[f]; ++n) {
      float expected = 0.0f;
      for (int32_t i = 0; i < kK; ++i) {
        expected += activations[i] * values[f][n * kK + i];
      }
      expected *= scales[f][n];
      EXPECT_NEAR(actual[n], expected, 0.02f * std::fabs(expected) + 1e-3f)
          << "fc=" << f << " n=" << n;
    }
    EXPECT_EQ(cudaFree(device_outputs[f]), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  munmap(const_cast<uint8_t*>(mapping), file_bytes.size());
  unlink(path.c_str());
}

TEST(TensorRtGraphBuilderTest, WeightsOutsideTheModelFileStayInThePlan) {
  // With a weight store but weights that are not views of the model file (a
  // model assembled in memory), the launch keeps its weights in the plan.
  constexpr int32_t kK = 64;
  constexpr int32_t kRows = 8;
  std::string path = ::testing::TempDir() + "/weight_store_unused.XXXXXX";
  const int fd = mkstemp(path.data());
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "model", 5), 5);
  auto* mapping = mmap(nullptr, 5, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  ASSERT_NE(mapping, MAP_FAILED);
  auto store = litert::nvidia::TensorRtWeightStoreBuilder::Create(
      path, /*granule=*/2 << 20, /*segment_bytes=*/2 << 20);
  ASSERT_TRUE(store.HasValue()) << store.Error().Message();

  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kK}));
  input.SetName("input");
  graph.Inputs().push_back(&input);
  std::vector<int8_t> values(static_cast<size_t>(kRows) * kK);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int8_t>((i * 5) % 16) - 8;
  }
  const std::vector<uint8_t> packed = PackInt4(values);
  auto& weights = graph.EmplaceTensor();
  weights.SetType(MakeRankedTensorType(kLiteRtElementTypeInt4, {kRows, kK}));
  weights.SetName("weights");
  SetWeightsFromUnownedBuffer(
      weights.Weights(),
      litert::BufferRef<uint8_t>(packed.data(), packed.size()));
  const std::vector<float> scales(kRows, 0.01f);
  const std::vector<int64_t> zero_points(kRows, 0);
  weights.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                               /*quantized_dim=*/0, weights));
  auto& output = graph.EmplaceTensor();
  output.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kRows}));
  output.SetName("output");
  graph.Outputs().push_back(&output);
  auto& fc = graph.EmplaceOp();
  fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
  tflite::FullyConnectedOptionsT fc_options;
  fc_options.keep_num_dims = true;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(fc_options));
  litert::internal::SetTflOptions(fc, std::move(options));
  litert::internal::AttachInput(&input, fc);
  litert::internal::AttachInput(&weights, fc);
  litert::internal::AttachOutput(&output, fc);

  const auto* compiler_context = LrtGetCompilerContext();
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(compiler_context, &graph), {}, store->get());
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  EXPECT_TRUE(built->weight_holders.empty());
  EXPECT_TRUE((*store)->segments().empty());
  // The plan is self-contained: it runs without a refit.
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  munmap(mapping, 5);
  unlink(path.c_str());
}

// Column tiles of 8 row tiles (1024 activation rows) that fill the device:
// the CUDA GEMM takes products of three blocks per two multiprocessors.
int32_t ColumnTilesThatFillTheDevice() {
  int device = 0;
  int multiprocessors = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                             device) != cudaSuccess) {
    return 0;
  }
  return (multiprocessors * 3 + 15) / 16;
}

TEST(TensorRtGraphBuilderTest, CudaGemmForManyActivationRows) {
  // Prefill: INT4 fully connected ops over 1024 activation rows run on the
  // CUDA GEMM, and the gate and up projections of a feed-forward block (fully
  // connected, GELU, multiply) in one launch that applies the gate. A product
  // too small to fill the device keeps the TensorRT lowering. Results match
  // an FP32 reference.
  constexpr int32_t kM = 1024;
  constexpr int32_t kK = 256;
  constexpr int32_t kSmall = 130;
  const int32_t tiles = ColumnTilesThatFillTheDevice();
  ASSERT_GT(tiles, 0);
  const int32_t projection_channels = tiles * 128 - 126;
  const int32_t hidden_channels = tiles * 64;
  // Unset (the default) runs every product that is large enough on the GEMM,
  // "gated" only the feed-forward pair.
  for (const char* mode : {"", "gated", "0"}) {
    SCOPED_TRACE(testing::Message() << "mode=" << mode);
    const bool gemm = std::strcmp(mode, "0") != 0;
    const bool all = mode[0] == '\0';
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto tensor =
        [&](const char* name, LiteRtElementType type,
            const std::vector<int32_t>& dims) -> LiteRtTensorT& {
      auto& value = graph.EmplaceTensor();
      value.SetName(name);
      value.SetType(MakeRankedTensorType(type, dims));
      return value;
    };
    auto& input = tensor("input", kLiteRtElementTypeFloat32, {kM, kK});
    graph.Inputs().push_back(&input);
    auto& other_input =
        tensor("other_input", kLiteRtElementTypeFloat32, {kM, kK});
    graph.Inputs().push_back(&other_input);
    // Weights of the projection, the gate, the up projection and the small
    // projection.
    const std::array<int32_t, 4> rows = {projection_channels, hidden_channels,
                                         hidden_channels, kSmall};
    const std::array<const char*, 4> names = {"projection", "gate", "up",
                                              "small"};
    std::array<std::vector<int8_t>, 4> values;
    std::array<std::vector<uint8_t>, 4> packed;
    std::array<std::vector<float>, 4> scales;
    std::array<LiteRtTensorT*, 4> weights{};
    for (size_t f = 0; f < rows.size(); ++f) {
      values[f].resize(static_cast<size_t>(rows[f]) * kK);
      for (size_t i = 0; i < values[f].size(); ++i) {
        values[f][i] = static_cast<int8_t>((i * 5 + i / 7 + f * 3) % 16) - 8;
      }
      packed[f] = PackInt4(values[f]);
      auto& weight = tensor(names[f], kLiteRtElementTypeInt4, {rows[f], kK});
      SetWeightsFromUnownedBuffer(
          weight.Weights(),
          litert::BufferRef<uint8_t>(packed[f].data(), packed[f].size()));
      scales[f].resize(rows[f]);
      for (int32_t n = 0; n < rows[f]; ++n) {
        scales[f][n] = 0.002f * (1 + (n + f) % 5);
      }
      const std::vector<int64_t> zero_points(rows[f], 0);
      weight.SetQarams(MakePerChannelQuantization(scales[f], zero_points,
                                                  /*quantized_dim=*/0, weight));
      weights[f] = &weight;
    }
    const auto fully_connected = [&](LiteRtTensorT& activation,
                                     LiteRtTensorT& weight, const char* name,
                                     int32_t channels) -> LiteRtTensorT& {
      auto& output = tensor(name, kLiteRtElementTypeFloat32, {kM, channels});
      auto& fc = graph.EmplaceOp();
      fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(fc, std::move(options));
      litert::internal::AttachInput(&activation, fc);
      litert::internal::AttachInput(&weight, fc);
      litert::internal::AttachOutput(&output, fc);
      return output;
    };
    auto& projected =
        fully_connected(input, *weights[0], "projected", projection_channels);
    graph.Outputs().push_back(&projected);
    // Gemma's feed-forward block: the gate projection is reshaped before the
    // GELU and multiplies the up projection as it is.
    auto& gate =
        fully_connected(input, *weights[1], "gate_projection", hidden_channels);
    auto& gate_3d =
        tensor("gate_3d", kLiteRtElementTypeFloat32, {1, kM, hidden_channels});
    auto& reshape = graph.EmplaceOp();
    reshape.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&gate, reshape);
    litert::internal::AttachOutput(&gate_3d, reshape);
    auto& gated =
        tensor("gated", kLiteRtElementTypeFloat32, {1, kM, hidden_channels});
    auto& gelu = graph.EmplaceOp();
    gelu.SetOpCode(kLiteRtOpCodeTflGelu);
    tflite::GeluOptionsT gelu_options;
    gelu_options.approximate = true;
    tflite::BuiltinOptionsUnion gelu_union;
    gelu_union.Set(std::move(gelu_options));
    litert::internal::SetTflOptions(gelu, std::move(gelu_union));
    litert::internal::AttachInput(&gate_3d, gelu);
    litert::internal::AttachOutput(&gated, gelu);
    auto& up =
        fully_connected(input, *weights[2], "up_projection", hidden_channels);
    auto& hidden =
        tensor("hidden", kLiteRtElementTypeFloat32, {1, kM, hidden_channels});
    graph.Outputs().push_back(&hidden);
    auto& multiply = graph.EmplaceOp();
    multiply.SetOpCode(kLiteRtOpCodeTflMul);
    tflite::BuiltinOptionsUnion multiply_options;
    multiply_options.Set(tflite::MulOptionsT{});
    litert::internal::SetTflOptions(multiply, std::move(multiply_options));
    litert::internal::AttachInput(&gated, multiply);
    litert::internal::AttachInput(&up, multiply);
    litert::internal::AttachOutput(&hidden, multiply);
    auto& small =
        fully_connected(other_input, *weights[3], "small_projected", kSmall);
    graph.Outputs().push_back(&small);

    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
    if (mode[0] != '\0') {
      setenv("LITERT_NVIDIA_TENSORRT_CUDA_GEMM", mode, 1);
    }
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
    unsetenv("LITERT_NVIDIA_TENSORRT_CUDA_GEMM");
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), 2u);
    ASSERT_EQ(built->output_names.size(), 3u);
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    EXPECT_EQ(layers.find("cuda_subbyte_gated_gemm") != std::string::npos, gemm)
        << layers;
    EXPECT_EQ(layers.find("cuda_subbyte_gemv_") != std::string::npos, all)
        << layers;
    // The small projection always is a TensorRT matmul.
    EXPECT_TRUE(layers.find("Matrix Multiply") != std::string::npos ||
                layers.find("Fc") != std::string::npos)
        << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    std::vector<float> activations(static_cast<size_t>(kM) * kK);
    uint32_t state = 99u;
    for (auto& value : activations) {
      state = state * 1664525u + 1013904223u;
      value =
          static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f * 4.0f - 2.0f;
    }
    // Both inputs hold the same activations.
    void* device_input = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(device_input, activations.data(),
                   activations.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    for (const auto& name : built->input_names) {
      ASSERT_TRUE(context->setTensorAddress(name.c_str(), device_input));
    }
    const std::array<int32_t, 3> channels = {projection_channels,
                                             hidden_channels, kSmall};
    std::array<void*, 3> device_outputs{};
    for (size_t i = 0; i < channels.size(); ++i) {
      ASSERT_EQ(cudaMalloc(&device_outputs[i], static_cast<size_t>(kM) *
                                                   channels[i] * sizeof(float)),
                cudaSuccess);
      ASSERT_TRUE(context->setTensorAddress(built->output_names[i].c_str(),
                                            device_outputs[i]));
    }
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const auto dot = [&](int f, int m, int n) {
      double sum = 0.0;
      for (int32_t k = 0; k < kK; ++k) {
        // The engine computes on BF16 activations.
        sum += static_cast<double>(Bf16ToFloat(
                   FloatToBf16(activations[static_cast<size_t>(m) * kK + k]))) *
               values[f][static_cast<size_t>(n) * kK + k];
      }
      return sum * scales[f][n];
    };
    for (size_t i = 0; i < channels.size(); ++i) {
      std::vector<float> actual(static_cast<size_t>(kM) * channels[i]);
      ASSERT_EQ(
          cudaMemcpy(actual.data(), device_outputs[i],
                     actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
          cudaSuccess);
      for (int m : {0, 1, 127, 128, 601, kM - 1}) {
        double error = 0.0;
        double norm = 0.0;
        for (int32_t n = 0; n < channels[i]; ++n) {
          // The hidden output's product is the gate's and the up
          // projection's alone: the small projection has fewer channels.
          double expected;
          if (i == 1) {
            const double x = dot(1, m, n);
            expected = 0.5 * x *
                       (1.0 + std::tanh(0.7978845608028654 *
                                        (x + 0.044715 * x * x * x))) *
                       dot(2, m, n);
          } else {
            expected = dot(i == 0 ? 0 : 3, m, n);
          }
          const double value = actual[static_cast<size_t>(m) * channels[i] + n];
          error += (value - expected) * (value - expected);
          norm += expected * expected;
        }
        // BF16 results: about 2e-3 of the norm of a row for one rounding, two
        // more for the matmul lowering of the gate (its factors are BF16).
        // The CUDA GEMM runs on the int8 tensor cores by default, with the
        // activations quantized per row: within 1e-2 of the norm on
        // subbyte_gemm_int8_test's data (4e-3 to 9e-3 measured), and up to
        // 1.9e-2 on three rows of 6,144 here, where the gated product
        // compounds the errors of two int8 products (the GELU's knee).
        EXPECT_LE(std::sqrt(error), (gemm ? 2.0e-2 : 6.0e-3) * std::sqrt(norm))
            << "output=" << i << " row=" << m;
      }
      EXPECT_EQ(cudaFree(device_outputs[i]), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, CudaGemmReadsThePrefillPositions) {
  // LiteRT-LM pads a prefill chunk past its tokens with rows at position 0,
  // whose activations hold whatever their attention averaged from the cache.
  // With the signature's positions input the GEMM's int8 path chooses its
  // outlier dims over the chunk's rows (the plugin's default), so the chunk's
  // results do not depend on the padding. Without the input, or with
  // LITERT_NVIDIA_GEMM_INT8_REAL_ROWS=0, loud padding changes them: the
  // target tensorrt_graph_builder_real_rows_off_test builds this file with
  // LITERT_NVIDIA_TEST_REAL_ROWS_OFF and runs this test with the switch at 0
  // (the plugin reads it once per process).
#ifdef LITERT_NVIDIA_TEST_REAL_ROWS_OFF
  ASSERT_STREQ(std::getenv("LITERT_NVIDIA_GEMM_INT8_REAL_ROWS"), "0")
      << "the target sets the switch";
  constexpr bool kRealRows = false;
#else
  constexpr bool kRealRows = true;
#endif
  constexpr int32_t kM = 1024;
  constexpr int32_t kK = 256;
  constexpr int32_t kChunk = 900;
  constexpr int32_t kStart = 5000;
  const int32_t tiles = ColumnTilesThatFillTheDevice();
  ASSERT_GT(tiles, 0);
  const int32_t channels = tiles * 128;
  for (const bool positions : {true, false}) {
    SCOPED_TRACE(testing::Message() << "positions=" << positions);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto tensor =
        [&](const char* name, LiteRtElementType type,
            const std::vector<int32_t>& dims) -> LiteRtTensorT& {
      auto& value = graph.EmplaceTensor();
      value.SetName(name);
      value.SetType(MakeRankedTensorType(type, dims));
      return value;
    };
    auto& input =
        tensor("prefill_1024_embeddings", kLiteRtElementTypeFloat32, {kM, kK});
    graph.Inputs().push_back(&input);
    if (positions) {
      graph.Inputs().push_back(
          &tensor("prefill_1024_input_pos", kLiteRtElementTypeInt32, {kM}));
    }
    std::vector<int8_t> values(static_cast<size_t>(channels) * kK);
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<int8_t>((i * 5 + i / 7) % 16) - 8;
    }
    const std::vector<uint8_t> packed = PackInt4(values);
    auto& weight = tensor("projection", kLiteRtElementTypeInt4, {channels, kK});
    SetWeightsFromUnownedBuffer(
        weight.Weights(),
        litert::BufferRef<uint8_t>(packed.data(), packed.size()));
    std::vector<float> scales(channels);
    for (int32_t n = 0; n < channels; ++n) scales[n] = 0.002f * (1 + n % 5);
    const std::vector<int64_t> zero_points(channels, 0);
    weight.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                                /*quantized_dim=*/0, weight));
    auto& output = tensor("prefill_1024_projected", kLiteRtElementTypeFloat32,
                          {kM, channels});
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weight, fc);
    litert::internal::AttachOutput(&output, fc);

    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), positions ? 2u : 1u);
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    // The chunk's rows, with massive activations in a few dims, and loud
    // padding (32 dims, as many as the outlier set holds) or zero padding.
    std::vector<int32_t> rows_positions(kM, 0);
    for (int32_t r = 0; r < kChunk; ++r) rows_positions[r] = kStart + r;
    const auto run = [&](bool loud) {
      std::vector<float> activations(static_cast<size_t>(kM) * kK);
      uint32_t state = 99u;
      for (size_t i = 0; i < activations.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        float value =
            static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f * 4.0f - 2.0f;
        const int32_t row = static_cast<int32_t>(i / kK);
        const int32_t k = static_cast<int32_t>(i % kK);
        if (row < kChunk) {
          if (k % 61 == 7) value *= 40.0f;
        } else {
          value = loud && k % 8 == 5 ? 900.0f * value : 0.0f;
        }
        activations[i] = value;
      }
      std::vector<float> result(static_cast<size_t>(kM) * channels);
      void* device_input = nullptr;
      void* device_positions = nullptr;
      void* device_output = nullptr;
      EXPECT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
                cudaSuccess);
      EXPECT_EQ(cudaMalloc(&device_positions, kM * sizeof(int32_t)),
                cudaSuccess);
      EXPECT_EQ(cudaMalloc(&device_output, result.size() * sizeof(float)),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(device_input, activations.data(),
                           activations.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(device_positions, rows_positions.data(),
                           kM * sizeof(int32_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_TRUE(context->setTensorAddress(built->input_names[0].c_str(),
                                            device_input));
      if (positions) {
        EXPECT_TRUE(context->setTensorAddress(built->input_names[1].c_str(),
                                              device_positions));
      }
      EXPECT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                            device_output));
      cudaStream_t stream = nullptr;
      EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      EXPECT_TRUE(context->enqueueV3(stream));
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      EXPECT_EQ(
          cudaMemcpy(result.data(), device_output,
                     result.size() * sizeof(float), cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
      EXPECT_EQ(cudaFree(device_input), cudaSuccess);
      EXPECT_EQ(cudaFree(device_positions), cudaSuccess);
      EXPECT_EQ(cudaFree(device_output), cudaSuccess);
      return result;
    };
    const std::vector<float> loud = run(true);
    const std::vector<float> quiet = run(false);
    size_t differences = 0;
    for (size_t i = 0; i < static_cast<size_t>(kChunk) * channels; ++i) {
      differences += std::memcmp(&loud[i], &quiet[i], sizeof(float)) != 0;
    }
    if (positions && kRealRows) {
      EXPECT_EQ(differences, 0u);
    } else {
      EXPECT_GT(differences, 0u);
    }
  }
}

TEST(TensorRtGraphBuilderTest, NormBehindCastsFusesOnlyWhenAsked) {
  // The Gemma 4 12B wraps each RMS norm in casts (float16 to float32 and
  // back) before an INT4 projection. By default the fusion stops at the
  // cast and the engine keeps TensorRT's norm; with
  // LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS=1 the GEMV plugin reads the
  // norm's input and applies the norm itself, and TensorRT drops its own.
  // Either way the projection is the normed input's.
  constexpr int32_t kK = 256;
  constexpr int32_t kN = 64;
  std::vector<float> gains(kK);
  for (int32_t k = 0; k < kK; ++k) gains[k] = 1.0f + 0.0625f * (k % 5);
  std::vector<int8_t> values(static_cast<size_t>(kN) * kK);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int8_t>((i * 7 + i / 13) % 16) - 8;
  }
  const std::vector<uint8_t> packed = PackInt4(values);
  std::vector<float> scales(kN);
  for (int32_t n = 0; n < kN; ++n) scales[n] = 0.01f * (1 + n % 3);
  const std::vector<int64_t> zero_points(kN, 0);
  // BF16-exact activations, one of them loud.
  std::vector<float> activations(kK);
  for (int32_t k = 0; k < kK; ++k) {
    activations[k] = 0.25f * ((k % 9) - 4) + (k == 17 ? 24.0f : 0.0f);
  }
  double sum_squares = 0.0;
  for (const float a : activations) {
    sum_squares += static_cast<double>(a) * a;
  }
  const double inverse_rms = 1.0 / std::sqrt(sum_squares / kK + 1e-6);
  std::vector<double> expected(kN, 0.0);
  for (int32_t n = 0; n < kN; ++n) {
    for (int32_t k = 0; k < kK; ++k) {
      expected[n] += activations[k] * inverse_rms * gains[k] *
                     values[static_cast<size_t>(n) * kK + k] * scales[n];
    }
  }
  for (const bool through : {false, true}) {
    SCOPED_TRACE(testing::Message() << "through=" << through);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto tensor =
        [&](const char* name, LiteRtElementType type,
            const std::vector<int32_t>& dims) -> LiteRtTensorT& {
      auto& value = graph.EmplaceTensor();
      value.SetName(name);
      value.SetType(MakeRankedTensorType(type, dims));
      return value;
    };
    const auto cast = [&](LiteRtTensorT& from, LiteRtTensorT& to) {
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflCast);
      litert::internal::AttachInput(&from, op);
      litert::internal::AttachOutput(&to, op);
    };
    auto& input = tensor("input", kLiteRtElementTypeFloat16, {1, kK});
    graph.Inputs().push_back(&input);
    auto& wide = tensor("wide", kLiteRtElementTypeFloat32, {1, kK});
    cast(input, wide);
    auto& gain = tensor("gain", kLiteRtElementTypeFloat32, {kK});
    SetWeightsFromUnownedBuffer(
        gain.Weights(), litert::BufferRef<uint8_t>(
                            reinterpret_cast<const uint8_t*>(gains.data()),
                            gains.size() * sizeof(float)));
    auto& normed = tensor("normed", kLiteRtElementTypeFloat32, {1, kK});
    auto& norm = graph.EmplaceOp();
    norm.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.rms_norm";
    flexbuffers::Builder attributes;
    const auto map = attributes.StartMap();
    attributes.Float("epsilon", 1e-6f);
    attributes.EndMap(map);
    attributes.Finish();
    composite.composite_attributes = attributes.GetBuffer();
    tflite::BuiltinOptions2Union norm_options;
    norm_options.Set(std::move(composite));
    litert::internal::SetTflOptions2(norm, std::move(norm_options));
    litert::internal::AttachInput(&wide, norm);
    litert::internal::AttachInput(&gain, norm);
    litert::internal::AttachOutput(&normed, norm);
    auto& narrow = tensor("narrow", kLiteRtElementTypeFloat16, {1, kK});
    cast(normed, narrow);
    auto& weights = tensor("weights", kLiteRtElementTypeInt4, {kN, kK});
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(packed.data(), packed.size()));
    weights.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                                 /*quantized_dim=*/0, weights));
    auto& output = tensor("output", kLiteRtElementTypeFloat16, {1, kN});
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion fc_union;
    fc_union.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(fc_union));
    litert::internal::AttachInput(&narrow, fc);
    litert::internal::AttachInput(&weights, fc);
    litert::internal::AttachOutput(&output, fc);

    if (through) {
      setenv("LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS", "1", 1);
    } else {
      unsetenv("LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS");
    }
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
    unsetenv("LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS");
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    EXPECT_NE(layers.find("cuda_subbyte_gemv_"), std::string::npos) << layers;
    // TensorRT's norm becomes a node named after its ops (a Myelin
    // "CastMulMeanAddSqrtDivMulMul"); the fused GEMV takes the mean itself.
    EXPECT_EQ(layers.find("Mean") == std::string::npos, through) << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    std::vector<uint16_t> half_input(kK);
    for (int32_t k = 0; k < kK; ++k) {
      half_input[k] = Fp16Bits(activations[k]);
    }
    std::vector<uint16_t> half_output(kN);
    void* device_input = nullptr;
    void* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, kK * sizeof(uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output, kN * sizeof(uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_input, half_input.data(), kK * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_input));
    EXPECT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_output));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    EXPECT_TRUE(context->enqueueV3(stream));
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(half_output.data(), device_output,
                         kN * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
    EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    double error = 0.0;
    double norm2 = 0.0;
    for (int32_t n = 0; n < kN; ++n) {
      const double delta = Fp16ToFloat(half_output[n]) - expected[n];
      error += delta * delta;
      norm2 += expected[n] * expected[n];
    }
    EXPECT_LE(std::sqrt(error), 2.0e-2 * std::sqrt(norm2));
  }
}

TEST(TensorRtGraphBuilderTest, Fp16SoftCapAfterCudaSubbyteGemv) {
  // Gemma 4 12B's vocabulary soft cap: an FP16-typed div/tanh/mul chain
  // consuming the BF16-only CUDA GEMV plugin output next to Float16 scalar
  // constants. The lowering must reconcile the operand types itself.
  constexpr int32_t kK = 64;
  constexpr int32_t kN = 16;
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, kK}));
  input.SetName("input");
  graph.Inputs().push_back(&input);
  std::vector<int8_t> values(static_cast<size_t>(kN) * kK);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int8_t>((i * 11) % 16) - 8;
  }
  const std::vector<uint8_t> packed = PackInt4(values);
  auto& weights = graph.EmplaceTensor();
  weights.SetType(MakeRankedTensorType(kLiteRtElementTypeInt4, {kN, kK}));
  weights.SetName("weights");
  SetWeightsFromUnownedBuffer(
      weights.Weights(),
      litert::BufferRef<uint8_t>(packed.data(), packed.size()));
  const std::vector<float> scales(kN, 0.5f);
  const std::vector<int64_t> zero_points(kN, 0);
  weights.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                               /*quantized_dim=*/0, weights));
  auto& fc_output = graph.EmplaceTensor();
  fc_output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, kN}));
  auto& fc = graph.EmplaceOp();
  fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
  tflite::FullyConnectedOptionsT fc_options;
  fc_options.keep_num_dims = true;
  tflite::BuiltinOptionsUnion fc_union;
  fc_union.Set(std::move(fc_options));
  litert::internal::SetTflOptions(fc, std::move(fc_union));
  litert::internal::AttachInput(&input, fc);
  litert::internal::AttachInput(&weights, fc);
  litert::internal::AttachOutput(&fc_output, fc);

  const uint16_t kHalf30 = 0x4F80;  // 30.0 in FP16.
  auto& cap = graph.EmplaceTensor();
  cap.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {}));
  cap.SetName("cap");
  SetWeightsFromUnownedBuffer(
      cap.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&kHalf30),
                                 sizeof(kHalf30)));
  auto& scaled = graph.EmplaceTensor();
  scaled.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, kN}));
  auto& div = graph.EmplaceOp();
  div.SetOpCode(kLiteRtOpCodeTflDiv);
  tflite::BuiltinOptionsUnion div_union;
  div_union.Set(tflite::DivOptionsT{});
  litert::internal::SetTflOptions(div, std::move(div_union));
  litert::internal::AttachInput(&fc_output, div);
  litert::internal::AttachInput(&cap, div);
  litert::internal::AttachOutput(&scaled, div);
  auto& squashed = graph.EmplaceTensor();
  squashed.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, kN}));
  auto& tanh = graph.EmplaceOp();
  tanh.SetOpCode(kLiteRtOpCodeTflTanh);
  litert::internal::AttachInput(&scaled, tanh);
  litert::internal::AttachOutput(&squashed, tanh);
  auto& output = graph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, kN}));
  output.SetName("output");
  graph.Outputs().push_back(&output);
  auto& mul = graph.EmplaceOp();
  mul.SetOpCode(kLiteRtOpCodeTflMul);
  tflite::BuiltinOptionsUnion mul_union;
  mul_union.Set(tflite::MulOptionsT{});
  litert::internal::SetTflOptions(mul, std::move(mul_union));
  litert::internal::AttachInput(&squashed, mul);
  litert::internal::AttachInput(&cap, mul);
  litert::internal::AttachOutput(&output, mul);

  const auto* compiler_context = LrtGetCompilerContext();
  for (auto* op : {&fc, &div, &tanh, &mul}) {
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(compiler_context, op)));
  }
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(compiler_context, &graph));
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  // Half-precision-exact activations: 0.5 * ((i % 5) - 2).
  std::array<uint16_t, kK> activations{};
  std::array<float, kK> activation_values{};
  for (int32_t i = 0; i < kK; ++i) {
    const float value = 0.5f * ((i % 5) - 2);
    activation_values[i] = value;
    activations[i] = static_cast<uint16_t>(
        value == 0.0f
            ? 0
            : (value < 0 ? 0x8000 : 0) |
                  (value == 1.0f || value == -1.0f ? 0x3C00 : 0x3800));
  }
  void* device_input = nullptr;
  void* device_output = nullptr;
  ASSERT_EQ(cudaMalloc(&device_input, sizeof(activations)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_output, kN * sizeof(uint16_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_input, activations.data(), sizeof(activations),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[0].c_str(), device_input));
  ASSERT_TRUE(
      context->setTensorAddress(built->output_names[0].c_str(), device_output));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::array<uint16_t, kN> actual{};
  ASSERT_EQ(cudaMemcpy(actual.data(), device_output, sizeof(actual),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int32_t n = 0; n < kN; ++n) {
    float logit = 0.0f;
    for (int32_t i = 0; i < kK; ++i) {
      logit += activation_values[i] * values[n * kK + i];
    }
    logit *= scales[n];
    const float expected = 30.0f * std::tanh(logit / 30.0f);
    // Decode FP16 bits.
    const uint16_t bits = actual[n];
    const int exponent = (bits >> 10) & 0x1F;
    const float mantissa = 1.0f + (bits & 0x3FF) / 1024.0f;
    const float magnitude =
        exponent == 0 ? (bits & 0x3FF) / 1024.0f * std::ldexp(1.0f, -14)
                      : mantissa * std::ldexp(1.0f, exponent - 15);
    const float value = (bits & 0x8000) ? -magnitude : magnitude;
    EXPECT_NEAR(value, expected, 0.02f * std::fabs(expected) + 0.05f)
        << "n=" << n;
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_output), cudaSuccess);
  EXPECT_EQ(cudaFree(device_input), cudaSuccess);
}

TEST(TensorRtGraphBuilderTest, InPlaceKvCacheUpdate) {
  // A subgraph-input cache updated by DynamicUpdateSlice into a subgraph
  // output lowers to TensorRT's in-place KVCacheUpdate: the output aliases
  // the input and the update lands at the runtime position. Covers the
  // [B, H, S, D] key layout (axis 2) and the transposed [B, H, D, S] value
  // layout (axis 3), which the engine either views as [B, H*D, S, 1]
  // (native layout) or holds as [B, H, S, D] (the default); with the feature
  // disabled the output is not aliased. Every path must clamp runtime starts
  // like TFLite, including multi-token updates at either end of the cache.
  struct Case {
    bool native;
    int axis;
    bool transposed;
    std::vector<int32_t> cache_dims;
    std::vector<int32_t> update_dims;
    std::vector<int32_t> engine_dims;
  };
  const std::vector<Case> cases = {
      {true, 2, false, {1, 2, 16, 8}, {1, 2, 1, 8}, {1, 2, 16, 8}},
      {true, 3, false, {1, 2, 8, 16}, {1, 2, 8, 1}, {1, 16, 16, 1}},
      {true, 3, true, {1, 2, 8, 16}, {1, 2, 8, 1}, {1, 2, 16, 8}},
      {false, 2, false, {1, 2, 16, 8}, {1, 2, 1, 8}, {1, 2, 16, 8}},
      {false, 3, false, {1, 2, 8, 16}, {1, 2, 8, 1}, {1, 2, 8, 16}},
      {true, 2, false, {1, 2, 16, 8}, {1, 2, 4, 8}, {1, 2, 16, 8}},
      {true, 3, false, {1, 2, 8, 16}, {1, 2, 8, 4}, {1, 16, 16, 1}},
      {true, 3, true, {1, 2, 8, 16}, {1, 2, 8, 4}, {1, 2, 16, 8}},
      {false, 2, false, {1, 2, 16, 8}, {1, 2, 4, 8}, {1, 2, 16, 8}},
      {false, 3, false, {1, 2, 8, 16}, {1, 2, 8, 4}, {1, 2, 8, 16}},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "native=" << test_case.native << " axis=" << test_case.axis
                 << " transposed=" << test_case.transposed);
    setenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE",
           test_case.native ? "1" : "0", 1);
    setenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT",
           test_case.transposed ? "" : "native", 1);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& cache = graph.EmplaceTensor();
    cache.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, test_case.cache_dims));
    cache.SetName("cache");
    graph.Inputs().push_back(&cache);
    auto& update = graph.EmplaceTensor();
    update.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, test_case.update_dims));
    update.SetName("update");
    graph.Inputs().push_back(&update);
    auto& start = graph.EmplaceTensor();
    start.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
    start.SetName("start");
    graph.Inputs().push_back(&start);
    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, test_case.cache_dims));
    output.SetName("cache_out");
    graph.Outputs().push_back(&output);
    auto& dus = graph.EmplaceOp();
    dus.SetOpCode(kLiteRtOpCodeTflDynamicUpdateSlice);
    litert::internal::AttachInput(&cache, dus);
    litert::internal::AttachInput(&update, dus);
    litert::internal::AttachInput(&start, dus);
    litert::internal::AttachOutput(&output, dus);

    const auto* compiler_context = LrtGetCompilerContext();
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(compiler_context, &dus)));
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(compiler_context, &graph));
    unsetenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE");
    unsetenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT");
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    const char* aliased =
        engine->getAliasedInputTensor(built->output_names[0].c_str());
    if (test_case.native) {
      ASSERT_NE(aliased, nullptr);
      EXPECT_EQ(std::string(aliased), built->input_names[0]);
    } else {
      EXPECT_EQ(aliased, nullptr);
    }
    const auto engine_dims =
        engine->getTensorShape(built->input_names[0].c_str());
    ASSERT_EQ(engine_dims.nbDims, 4);
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(engine_dims.d[i], test_case.engine_dims[i]) << "dim " << i;
    }
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    const int seq_len = test_case.cache_dims[test_case.axis];
    const int depth = test_case.cache_dims[test_case.axis == 2 ? 3 : 2];
    const int update_length = test_case.update_dims[test_case.axis];
    const size_t cache_elements = 2 * seq_len * depth;
    const size_t update_elements = 2 * update_length * depth;
    std::vector<uint16_t> cache_host(cache_elements, 0);
    std::vector<uint16_t> update_host(update_elements);
    const auto update_value = [](int head, int row, int d) {
      return Fp16Bits(static_cast<float>(head * 100 + row * 10 + d + 1));
    };
    for (int h = 0; h < 2; ++h) {
      for (int row = 0; row < update_length; ++row) {
        for (int d = 0; d < depth; ++d) {
          const size_t index = test_case.axis == 2
                                   ? (h * update_length + row) * depth + d
                                   : (h * depth + d) * update_length + row;
          update_host[index] = update_value(h, row, d);
        }
      }
    }
    // Full-extent axes clamp to zero regardless of their supplied indices.
    std::array<int32_t, 4> start_host = {99, -99, 77, -77};
    void* device_cache = nullptr;
    void* device_update = nullptr;
    void* device_start = nullptr;
    void* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(&device_cache, cache_elements * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_update, update_elements * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_start, sizeof(start_host)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_update, update_host.data(), update_elements * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    if (test_case.native) {
      device_output = device_cache;  // in place, as LiteRT-LM binds it
    } else {
      ASSERT_EQ(cudaMalloc(&device_output, cache_elements * 2), cudaSuccess);
    }
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_cache));
    ASSERT_TRUE(context->setTensorAddress(built->input_names[1].c_str(),
                                          device_update));
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[2].c_str(), device_start));
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_output));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    std::vector<uint16_t> actual(cache_elements);
    // Elements are addressed by the engine layout: [B, H, S, D] for keys and
    // for values held transposed, [B, H, D, S] for values in the model layout.
    const bool seq_major = test_case.axis == 2 || test_case.transposed;
    const int max_start = seq_len - update_length;
    for (int32_t position :
         {std::numeric_limits<int32_t>::min(), -1, 0, 5, max_start,
          max_start + 1, std::numeric_limits<int32_t>::max()}) {
      SCOPED_TRACE(::testing::Message() << "position=" << position
                                        << " update_length=" << update_length);
      start_host[test_case.axis] = position;
      ASSERT_EQ(cudaMemcpy(device_cache, cache_host.data(), cache_elements * 2,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(device_start, start_host.data(), sizeof(start_host),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_TRUE(context->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(actual.data(), device_output, cache_elements * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      const int clamped_start = std::clamp(position, 0, max_start);
      for (int h = 0; h < 2; ++h) {
        for (int seq = 0; seq < seq_len; ++seq) {
          for (int d = 0; d < depth; ++d) {
            const uint16_t expected =
                seq >= clamped_start && seq < clamped_start + update_length
                    ? update_value(h, seq - clamped_start, d)
                    : 0;
            const size_t index = seq_major ? (h * seq_len + seq) * depth + d
                                           : (h * depth + d) * seq_len + seq;
            ASSERT_EQ(actual[index], expected)
                << "h=" << h << " seq=" << seq << " d=" << d;
          }
        }
      }
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    if (!test_case.native) {
      EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    }
    EXPECT_EQ(cudaFree(device_start), cudaSuccess);
    EXPECT_EQ(cudaFree(device_update), cudaSuccess);
    EXPECT_EQ(cudaFree(device_cache), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, Fp16CacheUpdateSupportRequiresPrefillReaders) {
  enum class Reader { kNone, kOldBmm, kOldRuntimeBmm, kUpdatedBmm, kOldView };
  struct Case {
    int rows;
    Reader reader;
    bool value;
    bool supported;
  };
  const Case cases[] = {
      {1, Reader::kNone, false, false},
      {4, Reader::kNone, false, true},
      {4, Reader::kOldBmm, false, true},
      {4, Reader::kOldBmm, true, true},
      {4, Reader::kOldRuntimeBmm, false, true},
      {4, Reader::kOldRuntimeBmm, true, true},
      {4, Reader::kUpdatedBmm, false, false},
      {4, Reader::kUpdatedBmm, true, false},
      {4, Reader::kOldView, false, false},
      {4, Reader::kOldView, true, false},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(testing::Message() << "rows=" << test_case.rows << " reader="
                                    << static_cast<int>(test_case.reader)
                                    << " value=" << test_case.value);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto tensor =
        [&](LiteRtElementType type,
            const std::vector<int32_t>& dims) -> LiteRtTensorT& {
      auto& value = graph.EmplaceTensor();
      value.SetType(MakeRankedTensorType(type, dims));
      return value;
    };
    const std::vector<int32_t> k_dims{1, 2, 8, 4};
    const std::vector<int32_t> v_dims{1, 2, 4, 8};
    auto& update_k =
        tensor(kLiteRtElementTypeFloat16, {1, 2, test_case.rows, 4});
    auto& update_v =
        tensor(kLiteRtElementTypeFloat16, {1, 2, test_case.rows, 4});
    auto& params = tensor(kLiteRtElementTypeInt32, {1, 1, 1, 7});
    auto& cache_k = tensor(kLiteRtElementTypeFloat16, k_dims);
    auto& cache_v = tensor(kLiteRtElementTypeFloat16, v_dims);
    auto& start_k = tensor(kLiteRtElementTypeInt32, {4});
    auto& start_v = tensor(kLiteRtElementTypeInt32, {4});
    graph.Inputs() = {&update_k, &update_v, &params, &cache_k,
                      &cache_v,  &start_k,  &start_v};
    auto& output_k = tensor(kLiteRtElementTypeFloat16, k_dims);
    auto& output_v = tensor(kLiteRtElementTypeFloat16, v_dims);
    graph.Outputs() = {&output_k, &output_v};
    auto& update = graph.EmplaceOp();
    update.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.cache_update";
    flexbuffers::Builder attributes;
    const auto map = attributes.StartMap();
    attributes.Bool("is_ring_buffer", true);
    attributes.Int("cache_size", 8);
    attributes.Int("head_size", 4);
    attributes.EndMap(map);
    attributes.Finish();
    composite.composite_attributes = attributes.GetBuffer();
    tflite::BuiltinOptions2Union options;
    options.Set(std::move(composite));
    litert::internal::SetTflOptions2(update, std::move(options));
    for (auto* input : graph.Inputs()) {
      litert::internal::AttachInput(input, update);
    }
    litert::internal::AttachOutput(&output_k, update);
    litert::internal::AttachOutput(&output_v, update);

    if (test_case.reader != Reader::kNone) {
      auto& old_cache = test_case.value ? cache_v : cache_k;
      auto& updated_cache = test_case.value ? output_v : output_k;
      auto& rhs =
          test_case.reader == Reader::kUpdatedBmm ? updated_cache : old_cache;
      auto& reader = graph.EmplaceOp();
      if (test_case.reader == Reader::kOldView) {
        // A reshape aliases old storage; it is not a completed cache read.
        const auto& dims = test_case.value ? v_dims : k_dims;
        auto& view = tensor(kLiteRtElementTypeFloat16, dims);
        reader.SetOpCode(kLiteRtOpCodeTflReshape);
        tflite::ReshapeOptionsT reshape;
        reshape.new_shape = dims;
        tflite::BuiltinOptionsUnion options;
        options.Set(std::move(reshape));
        litert::internal::SetTflOptions(reader, std::move(options));
        litert::internal::AttachInput(&rhs, reader);
        litert::internal::AttachOutput(&view, reader);
        graph.Outputs().push_back(&view);
      } else {
        auto& lhs = tensor(kLiteRtElementTypeFloat16,
                           {1, 2, 1, test_case.value ? 8 : 4});
        auto& result = tensor(kLiteRtElementTypeFloat16,
                              {1, 2, 1, test_case.value ? 4 : 8});
        graph.Inputs().push_back(&lhs);
        if (test_case.reader == Reader::kOldRuntimeBmm) {
          reader.SetOpCode(kLiteRtOpCodeShloComposite);
          tflite::StableHLOCompositeOptionsT composite;
          composite.name = "odml.runtime_bmm";
          tflite::BuiltinOptions2Union options;
          options.Set(std::move(composite));
          litert::internal::SetTflOptions2(reader, std::move(options));
        } else {
          reader.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
          tflite::BatchMatMulOptionsT matmul;
          matmul.adj_y = true;
          tflite::BuiltinOptionsUnion options;
          options.Set(std::move(matmul));
          litert::internal::SetTflOptions(reader, std::move(options));
        }
        litert::internal::AttachInput(&lhs, reader);
        litert::internal::AttachInput(&rhs, reader);
        if (test_case.reader == Reader::kOldRuntimeBmm) {
          litert::internal::AttachInput(&params, reader);
        }
        litert::internal::AttachOutput(&result, reader);
        graph.Outputs().push_back(&result);
      }
    }
    setenv("LITERT_NVIDIA_TENSORRT_NATIVE_COMPOSITES",
           "cache_update,runtime_bmm", 1);
    setenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE", "1", 1);
    const bool supported = litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), &update));
    unsetenv("LITERT_NVIDIA_TENSORRT_NATIVE_COMPOSITES");
    unsetenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE");
    EXPECT_EQ(supported, test_case.supported);
  }
}

TEST(TensorRtGraphBuilderTest,
     Fp16CompositeCacheUpdatePreservesAttentionReaders) {
  constexpr int kHeads = 2;
  constexpr int kSeq = 8;
  constexpr int kDepth = 4;
  constexpr int kRows = 4;
  constexpr size_t kCacheElements = kHeads * kSeq * kDepth;
  constexpr size_t kUpdateElements = kHeads * kRows * kDepth;
  const std::vector<int32_t> k_dims{1, kHeads, kSeq, kDepth};
  const std::vector<int32_t> v_dims{1, kHeads, kDepth, kSeq};
  const std::vector<int32_t> update_dims{1, kHeads, kRows, kDepth};
  for (bool ring : {false, true}) {
    for (bool transposed : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "ring=" << ring << " transposed=" << transposed);
      setenv("LITERT_NVIDIA_TENSORRT_NATIVE_COMPOSITES", "cache_update", 1);
      setenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE", "1", 1);
      setenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT",
             transposed ? "" : "native", 1);
      LiteRtModelT model;
      auto& graph = model.EmplaceSubgraph();
      const auto tensor =
          [&](const char* name, LiteRtElementType type,
              const std::vector<int32_t>& dims) -> LiteRtTensorT& {
        auto& value = graph.EmplaceTensor();
        value.SetName(name);
        value.SetType(MakeRankedTensorType(type, dims));
        return value;
      };
      auto& update_k =
          tensor("update_k", kLiteRtElementTypeFloat16, update_dims);
      auto& update_v =
          tensor("update_v", kLiteRtElementTypeFloat16, update_dims);
      auto& params = tensor("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
      auto& cache_k = tensor("cache_k", kLiteRtElementTypeFloat16, k_dims);
      auto& cache_v = tensor("cache_v", kLiteRtElementTypeFloat16, v_dims);
      auto& start_k = tensor("start_k", kLiteRtElementTypeInt32, {4});
      auto& start_v = tensor("start_v", kLiteRtElementTypeInt32, {4});
      auto& query =
          tensor("query", kLiteRtElementTypeFloat16, {1, kHeads, 1, kDepth});
      auto& probabilities = tensor("probabilities", kLiteRtElementTypeFloat16,
                                   {1, kHeads, 1, kSeq});
      graph.Inputs() = {&update_k, &update_v, &params, &cache_k,      &cache_v,
                        &start_k,  &start_v,  &query,  &probabilities};
      auto& output_k = tensor("output_k", kLiteRtElementTypeFloat16, k_dims);
      auto& output_v = tensor("output_v", kLiteRtElementTypeFloat16, v_dims);
      graph.Outputs() = {&output_k, &output_v};
      const auto reader = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                              const char* name, int width) {
        auto& output =
            tensor(name, kLiteRtElementTypeFloat16, {1, kHeads, 1, width});
        auto& op = graph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
        tflite::BatchMatMulOptionsT matmul;
        matmul.adj_y = true;
        tflite::BuiltinOptionsUnion options;
        options.Set(std::move(matmul));
        litert::internal::SetTflOptions(op, std::move(options));
        litert::internal::AttachInput(&lhs, op);
        litert::internal::AttachInput(&rhs, op);
        litert::internal::AttachOutput(&output, op);
        graph.Outputs().push_back(&output);
      };
      // Prefill reads old history and exports the updated caches. The native
      // write must wait for these readers and for patch preparation.
      reader(query, cache_k, "old_scores", kSeq);
      reader(probabilities, cache_v, "old_values", kDepth);
      auto& update = graph.EmplaceOp();
      update.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.cache_update";
      flexbuffers::Builder attributes;
      const auto map = attributes.StartMap();
      attributes.Bool("is_ring_buffer", ring);
      attributes.Int("cache_size", kSeq);
      attributes.Int("head_size", kDepth);
      attributes.EndMap(map);
      attributes.Finish();
      composite.composite_attributes = attributes.GetBuffer();
      tflite::BuiltinOptions2Union options;
      options.Set(std::move(composite));
      litert::internal::SetTflOptions2(update, std::move(options));
      for (auto* input : {&update_k, &update_v, &params, &cache_k, &cache_v,
                          &start_k, &start_v}) {
        litert::internal::AttachInput(input, update);
      }
      litert::internal::AttachOutput(&output_k, update);
      litert::internal::AttachOutput(&output_v, update);

      const auto* compiler_context = LrtGetCompilerContext();
      const bool supported = litert::nvidia::IsTensorRtOpSupported(
          litert::compiler::Op(compiler_context, &update));
      auto built = litert::nvidia::BuildTensorRtEngine(
          litert::compiler::Subgraph(compiler_context, &graph));
      unsetenv("LITERT_NVIDIA_TENSORRT_NATIVE_COMPOSITES");
      unsetenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE");
      unsetenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT");
      ASSERT_TRUE(supported);
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      ASSERT_EQ(built->input_names.size(), 9);
      ASSERT_EQ(built->output_names.size(), 4);
      EXPECT_EQ(
          litert::nvidia::IsTransposedValueCacheTensor(built->input_names[4]),
          transposed);
      EXPECT_EQ(
          litert::nvidia::IsTransposedValueCacheTensor(built->output_names[1]),
          transposed);
      EXPECT_FALSE(
          litert::nvidia::IsTransposedValueCacheTensor(built->input_names[3]));

      litert::nvidia::TensorRtLogger logger;
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      ASSERT_NE(runtime, nullptr);
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(built->engine.data(),
                                         built->engine.size()));
      ASSERT_NE(engine, nullptr);
      EXPECT_EQ(engine->getTensorLocation(built->input_names[2].c_str()),
                nvinfer1::TensorLocation::kDEVICE);
      EXPECT_FALSE(engine->isShapeInferenceIO(built->input_names[2].c_str()));
      const auto v_shape =
          engine->getTensorShape(built->input_names[4].c_str());
      ASSERT_EQ(v_shape.nbDims, 4);
      const std::vector<int32_t> native_v_dims{1, kHeads * kDepth, kSeq, 1};
      const auto& expected_shape = transposed ? k_dims : native_v_dims;
      for (int i = 0; i < 4; ++i) EXPECT_EQ(v_shape.d[i], expected_shape[i]);
      std::unique_ptr<nvinfer1::IExecutionContext> context(
          engine->createExecutionContext());
      ASSERT_NE(context, nullptr);
      const std::array<size_t, 9> input_sizes{
          kUpdateElements * 2, kUpdateElements * 2, 7 * sizeof(int32_t),
          kCacheElements * 2,  kCacheElements * 2,  4 * sizeof(int32_t),
          4 * sizeof(int32_t), kHeads * kDepth * 2, kHeads * kSeq * 2};
      const std::array<size_t, 4> output_sizes{
          kCacheElements * 2, kCacheElements * 2, kHeads * kSeq * 2,
          kHeads * kDepth * 2};
      std::array<void*, 9> inputs{};
      std::array<void*, 4> outputs{};
      std::array<bool, 4> output_owns_memory{};
      for (size_t i = 0; i < inputs.size(); ++i) {
        ASSERT_EQ(cudaMalloc(&inputs[i], input_sizes[i]), cudaSuccess);
        ASSERT_TRUE(context->setTensorAddress(built->input_names[i].c_str(),
                                              inputs[i]));
      }
      for (size_t i = 0; i < outputs.size(); ++i) {
        const char* alias =
            engine->getAliasedInputTensor(built->output_names[i].c_str());
        if (i < 2) ASSERT_NE(alias, nullptr);
        if (alias != nullptr) {
          const auto it = std::find(built->input_names.begin(),
                                    built->input_names.end(), alias);
          ASSERT_NE(it, built->input_names.end());
          outputs[i] = inputs[it - built->input_names.begin()];
        } else {
          ASSERT_EQ(cudaMalloc(&outputs[i], output_sizes[i]), cudaSuccess);
          output_owns_memory[i] = true;
        }
        ASSERT_TRUE(context->setTensorAddress(built->output_names[i].c_str(),
                                              outputs[i]));
      }
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      std::vector<uint16_t> query_host(kHeads * kDepth, Fp16Bits(1.0f));
      std::vector<uint16_t> probability_host(kHeads * kSeq, Fp16Bits(1.0f));
      ASSERT_EQ(cudaMemcpy(inputs[7], query_host.data(), input_sizes[7],
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(inputs[8], probability_host.data(), input_sizes[8],
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      // The FP16 composite must use params, not its decomposition's start
      // inputs.
      const std::array<int32_t, 4> ignored_starts{111, -222, 333, -444};
      for (int i : {5, 6}) {
        ASSERT_EQ(cudaMemcpy(inputs[i], ignored_starts.data(), input_sizes[i],
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
      const auto v_index = [&](int h, int s, int d) {
        return transposed ? (h * kSeq + s) * kDepth + d
                          : (h * kDepth + d) * kSeq + s;
      };
      // Zero length, an interior full update, and a partially valid update.
      // The ring cases cross the end of the cache. Unused rows contain
      // sentinels.
      for (const auto [write_index, valid_length] :
           {std::pair<int, int>{2, 0},
            {2, kRows},
            {ring ? kSeq - 1 : kSeq - 3, 2},
            {ring ? kSeq - 1 : kSeq - kRows, kRows},
            {kSeq - 1, 1}}) {
        SCOPED_TRACE(testing::Message()
                     << "write=" << write_index << " valid=" << valid_length);
        std::vector<uint16_t> old_k(kCacheElements), old_v(kCacheElements);
        for (int h = 0; h < kHeads; ++h) {
          for (int s = 0; s < kSeq; ++s) {
            for (int d = 0; d < kDepth; ++d) {
              old_k[(h * kSeq + s) * kDepth + d] =
                  Fp16Bits(h * 16.0f + s * 2 + d);
              old_v[v_index(h, s, d)] = Fp16Bits(100.0f + h * 16 + s * 2 + d);
            }
          }
        }
        auto expected_k = old_k;
        auto expected_v = old_v;
        std::vector<uint16_t> update_k_host(kUpdateElements);
        std::vector<uint16_t> update_v_host(kUpdateElements);
        for (int h = 0; h < kHeads; ++h) {
          for (int row = 0; row < kRows; ++row) {
            for (int d = 0; d < kDepth; ++d) {
              const int index = (h * kRows + row) * kDepth + d;
              update_k_host[index] =
                  Fp16Bits(row < valid_length ? 200.0f + h * 10 + row * 2 + d
                                              : 800.0f + row);
              update_v_host[index] =
                  Fp16Bits(row < valid_length ? 220.0f + h * 10 + row * 2 + d
                                              : 900.0f + row);
              if (row < valid_length) {
                const int s =
                    ring ? (write_index + row) % kSeq : write_index + row;
                expected_k[(h * kSeq + s) * kDepth + d] = update_k_host[index];
                expected_v[v_index(h, s, d)] = update_v_host[index];
              }
            }
          }
        }
        const std::array<int32_t, 7> params_host{
            write_index, 0, 0, valid_length, 0, 0, 0};
        const std::array<const void*, 5> host_inputs{
            update_k_host.data(), update_v_host.data(), params_host.data(),
            old_k.data(), old_v.data()};
        for (int i = 0; i < 5; ++i) {
          ASSERT_EQ(cudaMemcpy(inputs[i], host_inputs[i], input_sizes[i],
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
        }
        ASSERT_TRUE(context->enqueueV3(stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::array<std::vector<uint16_t>, 4> actual;
        for (size_t i = 0; i < actual.size(); ++i) {
          actual[i].resize(output_sizes[i] / 2);
          ASSERT_EQ(cudaMemcpy(actual[i].data(), outputs[i], output_sizes[i],
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
        }
        EXPECT_EQ(actual[0], expected_k);
        EXPECT_EQ(actual[1], expected_v);
        for (int h = 0; h < kHeads; ++h) {
          for (int s = 0; s < kSeq; ++s) {
            float sum = 0;
            for (int d = 0; d < kDepth; ++d) {
              sum += Fp16ToFloat(old_k[(h * kSeq + s) * kDepth + d]);
            }
            EXPECT_EQ(actual[2][h * kSeq + s], Fp16Bits(sum));
          }
          for (int d = 0; d < kDepth; ++d) {
            float sum = 0;
            for (int s = 0; s < kSeq; ++s) {
              sum += Fp16ToFloat(old_v[v_index(h, s, d)]);
            }
            EXPECT_EQ(actual[3][h * kDepth + d], Fp16Bits(sum));
          }
        }
      }
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
      for (size_t i = 0; i < outputs.size(); ++i) {
        if (output_owns_memory[i]) EXPECT_EQ(cudaFree(outputs[i]), cudaSuccess);
      }
      for (void* input : inputs) EXPECT_EQ(cudaFree(input), cudaSuccess);
    }
  }
}

TEST(TensorRtGraphBuilderTest, PrefillAttentionJoinSurvivesCacheUpdate) {
  constexpr int kHeads = 2;
  constexpr int kSeq = 8;
  constexpr int kRows = 4;
  constexpr int kDepth = 4;
  constexpr int kColumns = kSeq + kRows;
  constexpr size_t kCacheElements = kHeads * kSeq * kDepth;
  constexpr size_t kUpdateElements = kHeads * kRows * kDepth;
  constexpr size_t kScoreElements = kHeads * kRows * kSeq;
  const std::vector<int32_t> k_dims{1, kHeads, kSeq, kDepth};
  const std::vector<int32_t> v_dims{1, kHeads, kDepth, kSeq};
  const std::vector<int32_t> update_dims{1, kHeads, kRows, kDepth};
  const std::vector<int32_t> score_dims{1, kHeads, kRows, kColumns};
  enum class JoinUse {
    kClosed,
    kEscapingScores,
    kEarlyConsumer,
    kEscapingIntermediate,
    kMultipleConsumers,
    kGraphOutput,
  };
  for (bool transposed : {false, true}) {
    for (JoinUse use : {JoinUse::kClosed, JoinUse::kEscapingScores,
                        JoinUse::kEarlyConsumer, JoinUse::kEscapingIntermediate,
                        JoinUse::kMultipleConsumers, JoinUse::kGraphOutput}) {
      SCOPED_TRACE(testing::Message() << "transposed=" << transposed
                                      << " join_use=" << static_cast<int>(use));
      const bool escape_scores = use == JoinUse::kEscapingScores;
      const bool forward_join = use == JoinUse::kClosed ||
                                use == JoinUse::kMultipleConsumers ||
                                use == JoinUse::kGraphOutput;
      LiteRtModelT model;
      auto& graph = model.EmplaceSubgraph();
      const auto tensor =
          [&](const char* name, LiteRtElementType type,
              const std::vector<int32_t>& dims) -> LiteRtTensorT& {
        auto& value = graph.EmplaceTensor();
        value.SetName(name);
        value.SetType(MakeRankedTensorType(type, dims));
        return value;
      };
      const auto constant = [&](const char* name, LiteRtElementType type,
                                const std::vector<int32_t>& dims,
                                const void* data,
                                size_t bytes) -> LiteRtTensorT& {
        auto& value = tensor(name, type, dims);
        SetWeightsFromUnownedBuffer(
            value.Weights(), litert::BufferRef<uint8_t>(
                                 static_cast<const uint8_t*>(data), bytes));
        return value;
      };
      auto& update_k =
          tensor("update_k", kLiteRtElementTypeFloat16, update_dims);
      auto& update_v =
          tensor("update_v", kLiteRtElementTypeFloat16, update_dims);
      auto& params = tensor("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
      auto& cache_k = tensor("cache_k", kLiteRtElementTypeFloat16, k_dims);
      auto& cache_v = tensor("cache_v", kLiteRtElementTypeFloat16, v_dims);
      auto& start_k = tensor("start_k", kLiteRtElementTypeInt32, {4});
      auto& start_v = tensor("start_v", kLiteRtElementTypeInt32, {4});
      auto& query = tensor("query", kLiteRtElementTypeFloat16, update_dims);
      auto& mask = tensor("mask", kLiteRtElementTypeBool, score_dims);
      graph.Inputs() = {&update_k, &update_v, &params, &cache_k, &cache_v,
                        &start_k,  &start_v,  &query,  &mask};
      auto& output_k = tensor("output_k", kLiteRtElementTypeFloat16, k_dims);
      auto& output_v = tensor("output_v", kLiteRtElementTypeFloat16, v_dims);
      graph.Outputs() = {&output_k, &output_v};
      const auto matmul = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                              const char* name, int width,
                              bool transpose_rhs) -> LiteRtTensorT& {
        auto& result =
            tensor(name, kLiteRtElementTypeFloat16, {1, kHeads, kRows, width});
        auto& op = graph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
        tflite::BatchMatMulOptionsT matmul;
        matmul.adj_y = transpose_rhs;
        tflite::BuiltinOptionsUnion options;
        options.Set(std::move(matmul));
        litert::internal::SetTflOptions(op, std::move(options));
        litert::internal::AttachInput(&lhs, op);
        litert::internal::AttachInput(&rhs, op);
        litert::internal::AttachOutput(&result, op);
        return result;
      };
      auto& old_scores = matmul(query, cache_k, "old_scores", kSeq, true);
      auto& fresh_scores = matmul(query, update_k, "fresh_scores", kRows, true);
      if (escape_scores) graph.Outputs().push_back(&old_scores);
      auto& scores = tensor("scores", kLiteRtElementTypeFloat16, score_dims);
      auto& concat = graph.EmplaceOp();
      concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
      tflite::ConcatenationOptionsT concatenation;
      concatenation.axis = 3;
      tflite::BuiltinOptionsUnion concat_options;
      concat_options.Set(std::move(concatenation));
      litert::internal::SetTflOptions(concat, std::move(concat_options));
      litert::internal::AttachInput(&old_scores, concat);
      litert::internal::AttachInput(&fresh_scores, concat);
      litert::internal::AttachOutput(&scores, concat);

      const uint16_t negative_infinity =
          Fp16Bits(-std::numeric_limits<float>::infinity());
      auto& fill = constant("fill", kLiteRtElementTypeFloat16, {},
                            &negative_infinity, sizeof(negative_infinity));
      auto& masked = tensor("masked", kLiteRtElementTypeFloat16, score_dims);
      auto& select = graph.EmplaceOp();
      select.SetOpCode(kLiteRtOpCodeTflSelectV2);
      litert::internal::AttachInput(&mask, select);
      litert::internal::AttachInput(&scores, select);
      litert::internal::AttachInput(&fill, select);
      litert::internal::AttachOutput(&masked, select);
      auto& probabilities =
          tensor("probabilities", kLiteRtElementTypeFloat16, score_dims);
      auto& softmax = graph.EmplaceOp();
      softmax.SetOpCode(kLiteRtOpCodeTflSoftmax);
      tflite::SoftmaxOptionsT softmax_options;
      softmax_options.beta = 1.0f;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(softmax_options));
      litert::internal::SetTflOptions(softmax, std::move(options));
      litert::internal::AttachInput(&masked, softmax);
      litert::internal::AttachOutput(&probabilities, softmax);
      const std::array<std::array<int32_t, 4>, 2> begins{
          std::array<int32_t, 4>{0, 0, 0, 0}, {0, 0, 0, kSeq}};
      const std::array<std::array<int32_t, 4>, 2> sizes{
          std::array<int32_t, 4>{1, kHeads, kRows, kSeq},
          {1, kHeads, kRows, kRows}};
      std::array<LiteRtTensorT*, 2> sliced{};
      for (int i = 0; i < 2; ++i) {
        auto& begin = constant(i == 0 ? "old_begin" : "fresh_begin",
                               kLiteRtElementTypeInt32, {4}, begins[i].data(),
                               sizeof(begins[i]));
        auto& size = constant(i == 0 ? "old_size" : "fresh_size",
                              kLiteRtElementTypeInt32, {4}, sizes[i].data(),
                              sizeof(sizes[i]));
        auto& result =
            tensor(i == 0 ? "old_probs" : "fresh_probs",
                   kLiteRtElementTypeFloat16, {1, kHeads, kRows, sizes[i][3]});
        auto& slice = graph.EmplaceOp();
        slice.SetOpCode(kLiteRtOpCodeTflSlice);
        litert::internal::AttachInput(&probabilities, slice);
        litert::internal::AttachInput(&begin, slice);
        litert::internal::AttachInput(&size, slice);
        litert::internal::AttachOutput(&result, slice);
        sliced[i] = &result;
      }
      auto& old_values =
          matmul(*sliced[0], cache_v, "old_values", kDepth, true);
      auto& fresh_values =
          matmul(*sliced[1], update_v, "fresh_values", kDepth, false);
      const auto add = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                           const char* name) -> LiteRtTensorT& {
        auto& result = tensor(name, kLiteRtElementTypeFloat16, update_dims);
        auto& op = graph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflAdd);
        tflite::BuiltinOptionsUnion options;
        options.Set(tflite::AddOptionsT{});
        litert::internal::SetTflOptions(op, std::move(options));
        litert::internal::AttachInput(&lhs, op);
        litert::internal::AttachInput(&rhs, op);
        litert::internal::AttachOutput(&result, op);
        return result;
      };
      const uint16_t one = Fp16Bits(1.0f);
      auto& bias =
          constant("bias", kLiteRtElementTypeFloat16, {}, &one, sizeof(one));
      auto& join = add(old_values, fresh_values, "attention_join");
      if (use == JoinUse::kEarlyConsumer) {
        // Remapping the join cannot redirect an already lowered consumer.
        auto& early = add(join, bias, "early_attention");
        graph.Outputs().push_back(&early);
      } else if (use == JoinUse::kGraphOutput) {
        // MarkOutputs must export the forwarded join, as well as forwarding
        // it to consumers lowered after the cache update.
        graph.Outputs().push_back(&join);
      }
      auto& update = graph.EmplaceOp();
      update.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.cache_update";
      flexbuffers::Builder attributes;
      const auto map = attributes.StartMap();
      attributes.Bool("is_ring_buffer", true);
      attributes.Int("cache_size", kSeq);
      attributes.Int("head_size", kDepth);
      attributes.EndMap(map);
      attributes.Finish();
      composite.composite_attributes = attributes.GetBuffer();
      tflite::BuiltinOptions2Union composite_options;
      composite_options.Set(std::move(composite));
      litert::internal::SetTflOptions2(update, std::move(composite_options));
      for (auto* input : {&update_k, &update_v, &params, &cache_k, &cache_v,
                          &start_k, &start_v}) {
        litert::internal::AttachInput(input, update);
      }
      litert::internal::AttachOutput(&output_k, update);
      litert::internal::AttachOutput(&output_v, update);
      if (use == JoinUse::kEscapingIntermediate) {
        // Both attention branches reach the join, but an intermediate also
        // escapes it through a later consumer. This needs full read barriers.
        auto& extra = tensor("squared_probabilities", kLiteRtElementTypeFloat16,
                             score_dims);
        auto& multiply = graph.EmplaceOp();
        multiply.SetOpCode(kLiteRtOpCodeTflMul);
        tflite::BuiltinOptionsUnion multiply_options;
        multiply_options.Set(tflite::MulOptionsT{});
        litert::internal::SetTflOptions(multiply, std::move(multiply_options));
        litert::internal::AttachInput(&probabilities, multiply);
        litert::internal::AttachInput(&probabilities, multiply);
        litert::internal::AttachOutput(&extra, multiply);
        graph.Outputs().push_back(&extra);
      } else if (use == JoinUse::kMultipleConsumers) {
        auto& extra = add(join, join, "double_attention");
        graph.Outputs().push_back(&extra);
      }
      // The join's consumer follows the cache update, as it does between
      // transformer blocks. It must consume the plugin's forwarded join, not
      // cause TensorRT to recompute attention against already modified caches.
      auto& attention = add(join, bias, "attention");
      graph.Outputs().push_back(&attention);

      setenv("LITERT_NVIDIA_TENSORRT_NATIVE_COMPOSITES", "cache_update", 1);
      setenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE", "1", 1);
      setenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT",
             transposed ? "" : "native", 1);
      auto built = litert::nvidia::BuildTensorRtEngine(
          litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
      unsetenv("LITERT_NVIDIA_TENSORRT_NATIVE_COMPOSITES");
      unsetenv("LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE");
      unsetenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT");
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      ASSERT_EQ(built->input_names.size(), 9);
      ASSERT_EQ(built->output_names.size(), use == JoinUse::kClosed ? 3 : 4);
      EXPECT_EQ(
          litert::nvidia::IsTransposedValueCacheTensor(built->input_names[4]),
          transposed);
      litert::nvidia::TensorRtLogger logger;
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      ASSERT_NE(runtime, nullptr);
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(built->engine.data(),
                                         built->engine.size()));
      ASSERT_NE(engine, nullptr);
      std::unique_ptr<nvinfer1::IEngineInspector> inspector(
          engine->createEngineInspector());
      ASSERT_NE(inspector, nullptr);
      const std::string layers = inspector->getEngineInformation(
          nvinfer1::LayerInformationFormat::kONELINE);
      // Default inspector verbosity preserves layer names, not plugin types.
      EXPECT_EQ(
          layers.find("cache_update_forward_attention") != std::string::npos,
          forward_join)
          << layers;
      EXPECT_EQ(layers.find("cache_update_read_barriers") != std::string::npos,
                !forward_join)
          << layers;
      std::unique_ptr<nvinfer1::IExecutionContext> context(
          engine->createExecutionContext());
      ASSERT_NE(context, nullptr);
      const std::array<size_t, 9> input_sizes{
          kUpdateElements * 2,
          kUpdateElements * 2,
          7 * sizeof(int32_t),
          kCacheElements * 2,
          kCacheElements * 2,
          4 * sizeof(int32_t),
          4 * sizeof(int32_t),
          kUpdateElements * 2,
          kHeads * kRows * kColumns * sizeof(uint8_t)};
      std::array<void*, 9> inputs{};
      for (size_t i = 0; i < inputs.size(); ++i) {
        ASSERT_EQ(cudaMalloc(&inputs[i], input_sizes[i]), cudaSuccess);
        ASSERT_TRUE(context->setTensorAddress(built->input_names[i].c_str(),
                                              inputs[i]));
      }
      std::vector<size_t> output_elements{kCacheElements, kCacheElements};
      if (use != JoinUse::kClosed) {
        size_t extra_elements = kUpdateElements;
        if (escape_scores) {
          extra_elements = kScoreElements;
        } else if (use == JoinUse::kEscapingIntermediate) {
          extra_elements = kHeads * kRows * kColumns;
        }
        output_elements.push_back(extra_elements);
      }
      output_elements.push_back(kUpdateElements);
      std::vector<void*> outputs(output_elements.size());
      for (size_t i = 0; i < outputs.size(); ++i) {
        const char* alias =
            engine->getAliasedInputTensor(built->output_names[i].c_str());
        if (i < 2) {
          ASSERT_NE(alias, nullptr);
          EXPECT_EQ(std::string(alias), built->input_names[i + 3]);
          outputs[i] = inputs[i + 3];
        } else {
          ASSERT_EQ(alias, nullptr);
          ASSERT_EQ(cudaMalloc(&outputs[i], output_elements[i] * 2),
                    cudaSuccess);
        }
        ASSERT_TRUE(context->setTensorAddress(built->output_names[i].c_str(),
                                              outputs[i]));
      }
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      const std::array<int32_t, 4> ignored_starts{111, -222, 333, -444};
      for (int i : {5, 6}) {
        ASSERT_EQ(cudaMemcpy(inputs[i], ignored_starts.data(), input_sizes[i],
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
      const auto v_index = [&](int h, int s, int d) {
        return transposed ? (h * kSeq + s) * kDepth + d
                          : (h * kDepth + d) * kSeq + s;
      };
      std::vector<uint16_t> old_k(kCacheElements), old_v(kCacheElements);
      std::vector<uint16_t> queries(kUpdateElements, Fp16Bits(0.0f));
      for (int h = 0; h < kHeads; ++h) {
        for (int s = 0; s < kSeq; ++s) {
          for (int d = 0; d < kDepth; ++d) {
            old_k[(h * kSeq + s) * kDepth + d] =
                Fp16Bits((h + 1) * 0.125f + s * 0.0625f + d * 0.03125f);
            old_v[v_index(h, s, d)] =
                Fp16Bits(1.0f + h * 0.25f + s * 0.125f + d * 0.03125f);
          }
        }
        for (int r = 0; r < kRows; ++r) {
          queries[(h * kRows + r) * kDepth + r] = Fp16Bits(0.25f);
        }
      }
      for (const auto& [i, data] :
           {std::pair<int, const void*>{3, old_k.data()},
            {4, old_v.data()},
            {7, queries.data()}}) {
        ASSERT_EQ(
            cudaMemcpy(inputs[i], data, input_sizes[i], cudaMemcpyHostToDevice),
            cudaSuccess);
      }
      // Reuse the serialized engine and its aliased caches across first-chunk
      // padding, a wrap, a partial wrap, zero length, and invalid update
      // params.
      for (const auto [write, valid] : {std::pair<int, int>{0, kRows - 1},
                                        {kRows - 1, kRows},
                                        {kSeq - 1, 2},
                                        {0, 0},
                                        {-1, 2},
                                        {kSeq - 1, kRows + 1}}) {
        SCOPED_TRACE(testing::Message()
                     << "write=" << write << " valid=" << valid);
        const int attention_rows = valid >= 0 && valid <= kRows ? valid : 0;
        std::vector<uint16_t> fresh_k(kUpdateElements, Fp16Bits(64.0f));
        std::vector<uint16_t> fresh_v(kUpdateElements, Fp16Bits(64.0f));
        auto expected_k = old_k;
        auto expected_v = old_v;
        for (int h = 0; h < kHeads; ++h) {
          for (int r = 0; r < attention_rows; ++r) {
            for (int d = 0; d < kDepth; ++d) {
              const int index = (h * kRows + r) * kDepth + d;
              fresh_k[index] =
                  Fp16Bits(1.0f + h * 0.125f + r * 0.0625f + d * 0.03125f);
              fresh_v[index] =
                  Fp16Bits(4.0f + h * 0.25f + r * 0.125f + d * 0.03125f);
              if (write >= 0) {
                const int s = (write + r) % kSeq;
                expected_k[(h * kSeq + s) * kDepth + d] = fresh_k[index];
                expected_v[v_index(h, s, d)] = fresh_v[index];
              }
            }
          }
        }
        std::vector<uint8_t> mask_host(kHeads * kRows * kColumns);
        for (size_t i = 0; i < mask_host.size(); ++i) {
          mask_host[i] = i % kColumns < kSeq + attention_rows;
        }
        const std::array<int32_t, 7> params_host{write, 0, 0, valid, 0, 0, 0};
        for (const auto& [i, data] :
             {std::pair<int, const void*>{0, fresh_k.data()},
              {1, fresh_v.data()},
              {2, params_host.data()},
              {8, mask_host.data()}}) {
          ASSERT_EQ(cudaMemcpy(inputs[i], data, input_sizes[i],
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
        }
        ASSERT_TRUE(context->enqueueV3(stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<std::vector<uint16_t>> actual(outputs.size());
        for (size_t i = 0; i < actual.size(); ++i) {
          actual[i].resize(output_elements[i]);
          ASSERT_EQ(cudaMemcpy(actual[i].data(), outputs[i],
                               output_elements[i] * 2, cudaMemcpyDeviceToHost),
                    cudaSuccess);
        }
        EXPECT_EQ(actual[0], expected_k);
        EXPECT_EQ(actual[1], expected_v);
        for (int h = 0; h < kHeads; ++h) {
          for (int r = 0; r < kRows; ++r) {
            std::array<float, kColumns> probabilities{};
            float denominator = 0.0f;
            for (int s = 0; s < kSeq + attention_rows; ++s) {
              const float score =
                  0.25f *
                  Fp16ToFloat(
                      s < kSeq ? old_k[(h * kSeq + s) * kDepth + r]
                               : fresh_k[(h * kRows + s - kSeq) * kDepth + r]);
              probabilities[s] = std::exp(score);
              denominator += probabilities[s];
              if (escape_scores && s < kSeq) {
                EXPECT_EQ(actual[2][(h * kRows + r) * kSeq + s],
                          Fp16Bits(score));
              }
            }
            if (use == JoinUse::kEscapingIntermediate) {
              for (int s = 0; s < kColumns; ++s) {
                const float probability = probabilities[s] / denominator;
                EXPECT_NEAR(
                    Fp16ToFloat(actual[2][(h * kRows + r) * kColumns + s]),
                    probability * probability, 0.0002f)
                    << "h=" << h << " row=" << r << " column=" << s;
              }
            }
            for (int d = 0; d < kDepth; ++d) {
              float reference = 1.0f;  // Post-update attention consumer's bias.
              for (int s = 0; s < kSeq + attention_rows; ++s) {
                const float value = Fp16ToFloat(
                    s < kSeq ? old_v[v_index(h, s, d)]
                             : fresh_v[(h * kRows + s - kSeq) * kDepth + d]);
                reference += probabilities[s] / denominator * value;
              }
              EXPECT_NEAR(
                  Fp16ToFloat(actual.back()[(h * kRows + r) * kDepth + d]),
                  reference, 0.02f)
                  << "h=" << h << " row=" << r << " d=" << d;
              if (use == JoinUse::kEarlyConsumer ||
                  use == JoinUse::kMultipleConsumers ||
                  use == JoinUse::kGraphOutput) {
                float extra_reference = reference - 1.0f;
                if (use == JoinUse::kEarlyConsumer) {
                  extra_reference = reference;
                } else if (use == JoinUse::kMultipleConsumers) {
                  extra_reference *= 2.0f;
                }
                EXPECT_NEAR(
                    Fp16ToFloat(actual[2][(h * kRows + r) * kDepth + d]),
                    extra_reference, 0.04f)
                    << "h=" << h << " row=" << r << " d=" << d;
              }
            }
          }
        }
        old_k = std::move(expected_k);
        old_v = std::move(expected_v);
      }
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
      for (size_t i = 2; i < outputs.size(); ++i) {
        EXPECT_EQ(cudaFree(outputs[i]), cudaSuccess);
      }
      for (void* input : inputs) EXPECT_EQ(cudaFree(input), cudaSuccess);
    }
  }
}

// Prefill attention over a ring cache (runtime_bmm against the cache before
// its update, batch matmuls against the chunk's keys and values, a mask row
// per query row, and the join the cache update forwards) lowers to one CUDA
// plugin launch. Its result matches a host reference and the TensorRT
// lowering, and the cache update still sees the old cache first. With
// `cache_layout_values` the product reads the chunk's values transposed to
// the value cache's layout and the update reads them transposed back (see
// MatchPrefillChunkValues); otherwise both read the same rows.
void RunPrefillAttentionPluginBlock(bool cache_layout_values) {
  constexpr int kHeads = 2;
  constexpr int kTokens = 128;
  constexpr int kRows = 2 * kTokens;  // two query heads per cache head
  constexpr int kDepth = 256;
  constexpr int kSeq = 160;
  constexpr int kColumns = kSeq + kTokens;
  constexpr size_t kCacheElements = kHeads * kSeq * kDepth;
  constexpr size_t kUpdateElements = kHeads * kTokens * kDepth;
  constexpr size_t kQueryElements = kHeads * kRows * kDepth;
  const std::vector<int32_t> cache_dims{1, kHeads, kSeq, kDepth};
  const std::vector<int32_t> value_cache_dims{1, kHeads, kDepth, kSeq};
  const std::vector<int32_t> update_dims{1, kHeads, kTokens, kDepth};
  const std::vector<int32_t> query_dims{1, kHeads, kRows, kDepth};
  const std::vector<int32_t> score_dims{1, kHeads, kRows, kColumns};
  const std::array<int32_t, 4> swap_last_axes{0, 1, 3, 2};
  for (const bool plugin : {true, false}) {
    SCOPED_TRACE(testing::Message() << "plugin=" << plugin
                                    << " cache_layout_values="
                                    << cache_layout_values);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto tensor =
        [&](const char* name, LiteRtElementType type,
            const std::vector<int32_t>& dims) -> LiteRtTensorT& {
      auto& value = graph.EmplaceTensor();
      value.SetName(name);
      value.SetType(MakeRankedTensorType(type, dims));
      return value;
    };
    const auto constant = [&](const char* name, LiteRtElementType type,
                              const std::vector<int32_t>& dims,
                              const void* data,
                              size_t bytes) -> LiteRtTensorT& {
      auto& value = tensor(name, type, dims);
      SetWeightsFromUnownedBuffer(
          value.Weights(),
          litert::BufferRef<uint8_t>(static_cast<const uint8_t*>(data), bytes));
      return value;
    };
    auto& update_k = tensor("update_k", kLiteRtElementTypeFloat16, update_dims);
    auto& update_v = tensor("update_v", kLiteRtElementTypeFloat16, update_dims);
    auto& params = tensor("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
    auto& cache_k = tensor("cache_k", kLiteRtElementTypeFloat16, cache_dims);
    auto& cache_v =
        tensor("cache_v", kLiteRtElementTypeFloat16, value_cache_dims);
    auto& start_k = tensor("start_k", kLiteRtElementTypeInt32, {4});
    auto& start_v = tensor("start_v", kLiteRtElementTypeInt32, {4});
    auto& query = tensor("query", kLiteRtElementTypeFloat16, query_dims);
    auto& mask =
        tensor("mask", kLiteRtElementTypeBool, {1, 1, kRows, kColumns});
    graph.Inputs() = {&update_k, &update_v, &params, &cache_k, &cache_v,
                      &start_k,  &start_v,  &query,  &mask};
    auto& output_k = tensor("output_k", kLiteRtElementTypeFloat16, cache_dims);
    auto& output_v =
        tensor("output_v", kLiteRtElementTypeFloat16, value_cache_dims);
    graph.Outputs() = {&output_k, &output_v};
    const auto runtime_bmm = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                                 const char* name,
                                 int width) -> LiteRtTensorT& {
      auto& result =
          tensor(name, kLiteRtElementTypeFloat16, {1, kHeads, kRows, width});
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.runtime_bmm";
      tflite::BuiltinOptions2Union options;
      options.Set(std::move(composite));
      litert::internal::SetTflOptions2(op, std::move(options));
      litert::internal::AttachInput(&lhs, op);
      litert::internal::AttachInput(&rhs, op);
      litert::internal::AttachInput(&params, op);
      litert::internal::AttachOutput(&result, op);
      return result;
    };
    const auto matmul = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                            const char* name, int width,
                            bool transpose_rhs) -> LiteRtTensorT& {
      auto& result =
          tensor(name, kLiteRtElementTypeFloat16, {1, kHeads, kRows, width});
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
      tflite::BatchMatMulOptionsT matmul;
      matmul.adj_y = transpose_rhs;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(matmul));
      litert::internal::SetTflOptions(op, std::move(options));
      litert::internal::AttachInput(&lhs, op);
      litert::internal::AttachInput(&rhs, op);
      litert::internal::AttachOutput(&result, op);
      return result;
    };
    auto& old_scores = runtime_bmm(query, cache_k, "old_scores", kSeq);
    auto& fresh_scores = matmul(query, update_k, "fresh_scores", kTokens, true);
    auto& scores = tensor("scores", kLiteRtElementTypeFloat16, score_dims);
    auto& concat = graph.EmplaceOp();
    concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
    tflite::ConcatenationOptionsT concatenation;
    concatenation.axis = 3;
    tflite::BuiltinOptionsUnion concat_options;
    concat_options.Set(std::move(concatenation));
    litert::internal::SetTflOptions(concat, std::move(concat_options));
    litert::internal::AttachInput(&old_scores, concat);
    litert::internal::AttachInput(&fresh_scores, concat);
    litert::internal::AttachOutput(&scores, concat);
    const float fill_value = -45824.0f;
    const uint16_t fill_bits = Fp16Bits(fill_value);
    auto& fill = constant("fill", kLiteRtElementTypeFloat16, {}, &fill_bits,
                          sizeof(fill_bits));
    auto& masked = tensor("masked", kLiteRtElementTypeFloat16, score_dims);
    auto& select = graph.EmplaceOp();
    select.SetOpCode(kLiteRtOpCodeTflSelectV2);
    litert::internal::AttachInput(&mask, select);
    litert::internal::AttachInput(&scores, select);
    litert::internal::AttachInput(&fill, select);
    litert::internal::AttachOutput(&masked, select);
    auto& probabilities =
        tensor("probabilities", kLiteRtElementTypeFloat16, score_dims);
    auto& softmax = graph.EmplaceOp();
    softmax.SetOpCode(kLiteRtOpCodeTflSoftmax);
    tflite::SoftmaxOptionsT softmax_options;
    softmax_options.beta = 1.0f;
    tflite::BuiltinOptionsUnion softmax_union;
    softmax_union.Set(std::move(softmax_options));
    litert::internal::SetTflOptions(softmax, std::move(softmax_union));
    litert::internal::AttachInput(&masked, softmax);
    litert::internal::AttachOutput(&probabilities, softmax);
    const std::array<std::array<int32_t, 4>, 2> begins{
        std::array<int32_t, 4>{0, 0, 0, 0}, {0, 0, 0, kSeq}};
    const std::array<std::array<int32_t, 4>, 2> sizes{
        std::array<int32_t, 4>{1, kHeads, kRows, kSeq},
        {1, kHeads, kRows, kTokens}};
    std::array<LiteRtTensorT*, 2> sliced{};
    for (int i = 0; i < 2; ++i) {
      auto& begin = constant(i == 0 ? "old_begin" : "fresh_begin",
                             kLiteRtElementTypeInt32, {4}, begins[i].data(),
                             sizeof(begins[i]));
      auto& size =
          constant(i == 0 ? "old_size" : "fresh_size", kLiteRtElementTypeInt32,
                   {4}, sizes[i].data(), sizeof(sizes[i]));
      auto& result =
          tensor(i == 0 ? "old_probs" : "fresh_probs",
                 kLiteRtElementTypeFloat16, {1, kHeads, kRows, sizes[i][3]});
      auto& slice = graph.EmplaceOp();
      slice.SetOpCode(kLiteRtOpCodeTflSlice);
      litert::internal::AttachInput(&probabilities, slice);
      litert::internal::AttachInput(&begin, slice);
      litert::internal::AttachInput(&size, slice);
      litert::internal::AttachOutput(&result, slice);
      sliced[i] = &result;
    }
    auto& old_values = runtime_bmm(*sliced[0], cache_v, "old_values", kDepth);
    LiteRtTensorT* swap = nullptr;
    if (cache_layout_values) {
      swap = &constant("swap_last_axes", kLiteRtElementTypeInt32, {4},
                       swap_last_axes.data(), sizeof(swap_last_axes));
    }
    const auto transpose = [&](LiteRtTensorT& input, const char* name,
                               const std::vector<int32_t>& dims)
        -> LiteRtTensorT& {
      auto& result = tensor(name, kLiteRtElementTypeFloat16, dims);
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflTranspose);
      litert::internal::AttachInput(&input, op);
      litert::internal::AttachInput(swap, op);
      litert::internal::AttachOutput(&result, op);
      return result;
    };
    LiteRtTensorT& product_v =
        cache_layout_values
            ? transpose(update_v, "update_v_cache_layout",
                        {1, kHeads, kDepth, kTokens})
            : update_v;
    auto& fresh_values = matmul(*sliced[1], product_v, "fresh_values", kDepth,
                                cache_layout_values);
    const auto add = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                         const char* name) -> LiteRtTensorT& {
      auto& result = tensor(name, kLiteRtElementTypeFloat16, query_dims);
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::BuiltinOptionsUnion options;
      options.Set(tflite::AddOptionsT{});
      litert::internal::SetTflOptions(op, std::move(options));
      litert::internal::AttachInput(&lhs, op);
      litert::internal::AttachInput(&rhs, op);
      litert::internal::AttachOutput(&result, op);
      return result;
    };
    auto& join = add(old_values, fresh_values, "attention_join");
    LiteRtTensorT& written_v =
        cache_layout_values
            ? transpose(product_v, "update_v_rows", update_dims)
            : update_v;
    auto& update = graph.EmplaceOp();
    update.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.cache_update";
    flexbuffers::Builder attributes;
    const auto map = attributes.StartMap();
    attributes.Bool("is_ring_buffer", true);
    attributes.Int("cache_size", kSeq);
    attributes.Int("head_size", kDepth);
    attributes.EndMap(map);
    attributes.Finish();
    composite.composite_attributes = attributes.GetBuffer();
    tflite::BuiltinOptions2Union composite_options;
    composite_options.Set(std::move(composite));
    litert::internal::SetTflOptions2(update, std::move(composite_options));
    for (auto* input : {&update_k, &written_v, &params, &cache_k, &cache_v,
                        &start_k, &start_v}) {
      litert::internal::AttachInput(input, update);
    }
    litert::internal::AttachOutput(&output_k, update);
    litert::internal::AttachOutput(&output_v, update);
    // The join's consumer follows the cache update, as it does between
    // transformer blocks.
    const uint16_t one = Fp16Bits(1.0f);
    auto& bias =
        constant("bias", kLiteRtElementTypeFloat16, {}, &one, sizeof(one));
    auto& attention = add(join, bias, "attention");
    graph.Outputs().push_back(&attention);

    setenv("LITERT_NVIDIA_TENSORRT_LOCAL_ATTENTION_PLUGIN", plugin ? "1" : "0",
           1);
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
    unsetenv("LITERT_NVIDIA_TENSORRT_LOCAL_ATTENTION_PLUGIN");
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), 9u);
    ASSERT_EQ(built->output_names.size(), 3u);
    EXPECT_TRUE(
        litert::nvidia::IsTransposedValueCacheTensor(built->input_names[4]));
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    EXPECT_EQ(layers.find("cuda_prefill_attention") != std::string::npos,
              plugin)
        << layers;
    EXPECT_EQ(layers.find("Matrix Multiply") == std::string::npos, plugin)
        << layers;
    EXPECT_NE(layers.find("cache_update_forward_attention"), std::string::npos)
        << layers;
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    const std::array<size_t, 9> input_sizes{
        kUpdateElements * 2,
        kUpdateElements * 2,
        7 * sizeof(int32_t),
        kCacheElements * 2,
        kCacheElements * 2,
        4 * sizeof(int32_t),
        4 * sizeof(int32_t),
        kQueryElements * 2,
        static_cast<size_t>(kRows) * kColumns};
    std::array<void*, 9> inputs{};
    for (size_t i = 0; i < inputs.size(); ++i) {
      ASSERT_EQ(cudaMalloc(&inputs[i], input_sizes[i]), cudaSuccess);
      ASSERT_EQ(cudaMemset(inputs[i], 0, input_sizes[i]), cudaSuccess);
      ASSERT_TRUE(
          context->setTensorAddress(built->input_names[i].c_str(), inputs[i]));
    }
    void* attention_device = nullptr;
    ASSERT_EQ(cudaMalloc(&attention_device, kQueryElements * 2), cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          inputs[3]));  // in place
    ASSERT_TRUE(context->setTensorAddress(built->output_names[1].c_str(),
                                          inputs[4]));  // in place
    ASSERT_TRUE(context->setTensorAddress(built->output_names[2].c_str(),
                                          attention_device));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    uint32_t state = 424242u;
    const auto next = [&]() -> float {
      state = state * 1664525u + 1013904223u;
      return static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f * 2.0f - 1.0f;
    };
    // Caches as the engine holds them: [heads, seq, depth] rows.
    std::vector<uint16_t> old_k(kCacheElements), old_v(kCacheElements);
    for (size_t i = 0; i < kCacheElements; ++i) {
      old_k[i] = Fp16Bits(next() * 0.5f);
      old_v[i] = Fp16Bits(next());
    }
    for (const auto& [i, data] :
         {std::pair<int, const void*>{3, old_k.data()}, {4, old_v.data()}}) {
      ASSERT_EQ(
          cudaMemcpy(inputs[i], data, input_sizes[i], cudaMemcpyHostToDevice),
          cudaSuccess);
    }
    // A chunk that fills part of the ring, one that wraps, and a padded one
    // whose last rows see nothing.
    for (const auto [write, valid] : {std::pair<int, int>{0, kTokens},
                                      {kSeq - 5, kTokens},
                                      {17, kTokens - 28}}) {
      SCOPED_TRACE(testing::Message()
                   << "write=" << write << " valid=" << valid);
      std::vector<uint16_t> fresh_k(kUpdateElements), fresh_v(kUpdateElements);
      std::vector<uint16_t> queries(kQueryElements);
      for (size_t i = 0; i < kUpdateElements; ++i) {
        fresh_k[i] = Fp16Bits(next() * 0.5f);
        fresh_v[i] = Fp16Bits(next());
      }
      for (size_t i = 0; i < kQueryElements; ++i) {
        queries[i] = Fp16Bits(next() * 0.25f);
      }
      // Row r belongs to token r % kTokens, which sees every third slot of
      // the ring aside and the chunk up to itself.
      std::vector<uint8_t> mask_host(static_cast<size_t>(kRows) * kColumns, 0);
      for (int r = 0; r < kRows; ++r) {
        const int token = r % kTokens;
        if (token >= valid) continue;
        for (int s = 0; s < kColumns; ++s) {
          mask_host[static_cast<size_t>(r) * kColumns + s] =
              s < kSeq ? (s + token) % 3 != 0 : s - kSeq <= token;
        }
      }
      const std::array<int32_t, 7> params_host{write, 0, 0, valid, 0, 0, 0};
      for (const auto& [i, data] :
           {std::pair<int, const void*>{0, fresh_k.data()},
            {1, fresh_v.data()},
            {2, params_host.data()},
            {7, queries.data()},
            {8, mask_host.data()}}) {
        ASSERT_EQ(
            cudaMemcpy(inputs[i], data, input_sizes[i], cudaMemcpyHostToDevice),
            cudaSuccess);
      }
      ASSERT_TRUE(context->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<uint16_t> actual_k(kCacheElements), actual_v(kCacheElements);
      std::vector<uint16_t> actual(kQueryElements);
      ASSERT_EQ(cudaMemcpy(actual_k.data(), inputs[3], kCacheElements * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(actual_v.data(), inputs[4], kCacheElements * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(actual.data(), attention_device, kQueryElements * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      // Attention over the cache before the update.
      float max_error = 0.0f;
      std::vector<double> row_scores(kColumns);
      for (int h = 0; h < kHeads; ++h) {
        for (int r = 0; r < kRows; ++r) {
          const uint8_t* mask_row =
              mask_host.data() + static_cast<size_t>(r) * kColumns;
          double max_score = -INFINITY;
          for (int s = 0; s < kColumns; ++s) {
            double score = fill_value;
            if (mask_row[s]) {
              const uint16_t* key =
                  s < kSeq ? &old_k[(h * kSeq + s) * kDepth]
                           : &fresh_k[(h * kTokens + s - kSeq) * kDepth];
              score = 0.0;
              for (int d = 0; d < kDepth; ++d) {
                score += static_cast<double>(Fp16ToFloat(
                             queries[(h * kRows + r) * kDepth + d])) *
                         Fp16ToFloat(key[d]);
              }
            }
            row_scores[s] = score;
            max_score = std::max(max_score, score);
          }
          double sum = 0.0;
          std::vector<double> reference(kDepth, 0.0);
          for (int s = 0; s < kColumns; ++s) {
            const double p = std::exp(row_scores[s] - max_score);
            sum += p;
            const uint16_t* value =
                s < kSeq ? &old_v[(h * kSeq + s) * kDepth]
                         : &fresh_v[(h * kTokens + s - kSeq) * kDepth];
            for (int d = 0; d < kDepth; ++d) {
              reference[d] += p * Fp16ToFloat(value[d]);
            }
          }
          for (int d = 0; d < kDepth; ++d) {
            max_error = std::max(
                max_error,
                std::abs(Fp16ToFloat(actual[(h * kRows + r) * kDepth + d]) -
                         static_cast<float>(1.0 + reference[d] / sum)));
          }
        }
      }
      EXPECT_LT(max_error, 0.03f);
      // The valid rows of the chunk enter the ring at the write position.
      for (int h = 0; h < kHeads; ++h) {
        for (int r = 0; r < valid; ++r) {
          const int s = (write + r) % kSeq;
          for (int d = 0; d < kDepth; ++d) {
            old_k[(h * kSeq + s) * kDepth + d] =
                fresh_k[(h * kTokens + r) * kDepth + d];
            old_v[(h * kSeq + s) * kDepth + d] =
                fresh_v[(h * kTokens + r) * kDepth + d];
          }
        }
      }
      EXPECT_EQ(actual_k, old_k);
      EXPECT_EQ(actual_v, old_v);
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(attention_device), cudaSuccess);
    for (void* input : inputs) EXPECT_EQ(cudaFree(input), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, PrefillAttentionPluginBlock) {
  RunPrefillAttentionPluginBlock(/*cache_layout_values=*/false);
}

TEST(TensorRtGraphBuilderTest, PrefillAttentionPluginBlockCacheLayoutValues) {
  RunPrefillAttentionPluginBlock(/*cache_layout_values=*/true);
}

TEST(TensorRtGraphBuilderTest, TransposedCacheMatmul) {
  // Gemma 4 multiplies the query against the updated key cache ([B, H, S, D])
  // and the probabilities against the updated value cache (stored transposed,
  // [B, H, D, S]) through runtime_bmm or a transposed batch matmul. The
  // builder holds value caches as [B, H, S, D] in the engine so that product
  // needs no transpose; results must match the model layout for logically
  // equal caches, keys keep their layout, and a value reader that is not a
  // transposed matmul keeps the model layout.
  constexpr int kHeads = 2;
  constexpr int kDepth = 8;
  constexpr int kSeq = 16;
  constexpr int kPosition = 5;
  struct Case {
    bool key;
    bool composite;
    bool transposed_reader;
    bool transposed_layout;
    std::vector<int32_t> engine_dims;
    bool read_only = false;
    bool declare_read_only = false;
    int rows = 1;
  };
  const std::vector<Case> cases = {
      {false, true, true, true, {1, kHeads, kSeq, kDepth}},
      {false, true, true, false, {1, kHeads * kDepth, kSeq, 1}},
      {false, false, true, true, {1, kHeads, kSeq, kDepth}},
      {false, false, true, false, {1, kHeads * kDepth, kSeq, 1}},
      {false, false, false, true, {1, kHeads * kDepth, kSeq, 1}},
      {true, true, true, true, {1, kHeads, kSeq, kDepth}},
      {true, false, true, true, {1, kHeads, kSeq, kDepth}},
      // MTP reads another engine's populated V cache without updating it.
      {false, true, true, true, {1, kHeads, kSeq, kDepth}, true, true},
      {false, false, true, true, {1, kHeads, kSeq, kDepth}, true, true},
      // No explicit contract must preserve native input layout, even when
      // transposition is enabled for in-place cache producers by default.
      {false, true, true, true, {1, kHeads, kDepth, kSeq}, true, false},
      {false, false, true, false, {1, kHeads, kDepth, kSeq}, true, false},
      // The verifier writes and evaluates four tokens in one invocation.
      {true, true, true, true, {1, kHeads, kSeq, kDepth}, false, false, 4},
      {false, true, true, true, {1, kHeads, kSeq, kDepth}, false, false, 4},
      {false,
       true,
       true,
       false,
       {1, kHeads * kDepth, kSeq, 1},
       false,
       false,
       4},
      {false, false, true, true, {1, kHeads, kSeq, kDepth}, false, false, 4},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "key=" << test_case.key
                 << " composite=" << test_case.composite
                 << " transposed_reader=" << test_case.transposed_reader
                 << " transposed_layout=" << test_case.transposed_layout
                 << " read_only=" << test_case.read_only
                 << " declare_read_only=" << test_case.declare_read_only
                 << " rows=" << test_case.rows);
    setenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT",
           test_case.transposed_layout ? "" : "native", 1);
    // Model layouts: keys [B,H,S,D] with [B,H,M,D] updates, values
    // [B,H,D,S] with [B,H,D,M] updates.
    const std::vector<int32_t> cache_dims =
        test_case.key ? std::vector<int32_t>{1, kHeads, kSeq, kDepth}
                      : std::vector<int32_t>{1, kHeads, kDepth, kSeq};
    const std::vector<int32_t> update_dims =
        test_case.key ? std::vector<int32_t>{1, kHeads, test_case.rows, kDepth}
                      : std::vector<int32_t>{1, kHeads, kDepth, test_case.rows};
    // The transposed product contracts the cache's last model axis: q @ K^T
    // takes a [B, H, M, D] query and yields [B, H, M, S]; probs @ V^T takes
    // [B, H, M, S] probabilities and yields [B, H, M, D]. A plain product
    // contracts the other axis instead.
    const int contracted =
        test_case.transposed_reader ? cache_dims[3] : cache_dims[2];
    const int produced =
        test_case.transposed_reader ? cache_dims[2] : cache_dims[3];
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& cache = graph.EmplaceTensor();
    cache.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, cache_dims));
    cache.SetName("cache");
    graph.Inputs().push_back(&cache);
    auto& update = graph.EmplaceTensor();
    update.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, update_dims));
    update.SetName("update");
    if (!test_case.read_only) {
      graph.Inputs().push_back(&update);
    }
    auto& start = graph.EmplaceTensor();
    start.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
    start.SetName("start");
    if (!test_case.read_only) {
      graph.Inputs().push_back(&start);
    }
    auto& lhs = graph.EmplaceTensor();
    lhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                     {1, kHeads, test_case.rows, contracted}));
    lhs.SetName("lhs");
    graph.Inputs().push_back(&lhs);
    auto& positions = graph.EmplaceTensor();
    positions.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt32, {test_case.rows}));
    positions.SetName("positions");
    if (test_case.composite) {
      graph.Inputs().push_back(&positions);
    }
    auto& cache_out = graph.EmplaceTensor();
    cache_out.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, cache_dims));
    cache_out.SetName("cache_out");
    if (!test_case.read_only) {
      graph.Outputs().push_back(&cache_out);
    }
    auto& result = graph.EmplaceTensor();
    result.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                        {1, kHeads, test_case.rows, produced}));
    result.SetName("result");
    graph.Outputs().push_back(&result);

    if (!test_case.read_only) {
      auto& dus = graph.EmplaceOp();
      dus.SetOpCode(kLiteRtOpCodeTflDynamicUpdateSlice);
      litert::internal::AttachInput(&cache, dus);
      litert::internal::AttachInput(&update, dus);
      litert::internal::AttachInput(&start, dus);
      litert::internal::AttachOutput(&cache_out, dus);
    }
    auto& matmul = graph.EmplaceOp();
    if (test_case.composite) {
      matmul.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.runtime_bmm";
      tflite::BuiltinOptions2Union options;
      options.Set(std::move(composite));
      litert::internal::SetTflOptions2(matmul, std::move(options));
    } else {
      matmul.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
      tflite::BatchMatMulOptionsT batch_matmul;
      batch_matmul.adj_y = test_case.transposed_reader;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(batch_matmul));
      litert::internal::SetTflOptions(matmul, std::move(options));
    }
    litert::internal::AttachInput(&lhs, matmul);
    litert::internal::AttachInput(test_case.read_only ? &cache : &cache_out,
                                  matmul);
    if (test_case.composite) {
      litert::internal::AttachInput(&positions, matmul);
    }
    litert::internal::AttachOutput(&result, matmul);

    const std::vector<std::string> read_only_inputs =
        test_case.declare_read_only ? std::vector<std::string>{"cache"}
                                    : std::vector<std::string>{};
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph),
        read_only_inputs);
    unsetenv("LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT");
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    const auto engine_dims =
        engine->getTensorShape(built->input_names[0].c_str());
    ASSERT_EQ(engine_dims.nbDims, 4);
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(engine_dims.d[i], test_case.engine_dims[i]) << "dim " << i;
    }
    if (!test_case.transposed_reader) {
      continue;  // Layout coverage only; the product is a plain matmul.
    }
    // The engine buffer is [B, H, S, D] (sequence-major) for keys and for
    // values held transposed, [B, H, D, S] for values in the model layout.
    const bool seq_major =
        test_case.key ||
        (test_case.transposed_layout &&
         (!test_case.read_only || test_case.declare_read_only));
    EXPECT_EQ(
        litert::nvidia::IsTransposedValueCacheTensor(built->input_names[0]),
        seq_major && !test_case.key);
    if (!test_case.read_only) {
      EXPECT_EQ(
          litert::nvidia::IsTransposedValueCacheTensor(built->output_names[0]),
          seq_major && !test_case.key);
    }
    const auto cache_index = [&](int h, int seq, int d) -> size_t {
      return seq_major ? (h * kSeq + seq) * kDepth + d
                       : (h * kDepth + d) * kSeq + seq;
    };
    // Logical values are small multiples of 0.25 so FP16 holds them exactly.
    const auto logical_value = [&](int h, int seq, int d) -> float {
      return static_cast<float>((h * 3 + seq * 5 + d * 7) % 11 - 5) * 0.25f;
    };
    const auto update_value = [&](int h, int row, int d) -> float {
      return static_cast<float>(d - 3 + h + row * 2) * 0.5f;
    };
    const auto lhs_value = [&](int h, int row, int i) -> float {
      return static_cast<float>((h + row * 2 + i) % 5) * 0.125f;
    };
    const size_t cache_elements = kHeads * kDepth * kSeq;
    std::vector<uint16_t> cache_host(cache_elements);
    for (int h = 0; h < kHeads; ++h) {
      for (int seq = 0; seq < kSeq; ++seq) {
        for (int d = 0; d < kDepth; ++d) {
          cache_host[cache_index(h, seq, d)] =
              Fp16Bits(logical_value(h, seq, d));
        }
      }
    }
    std::vector<uint16_t> update_host(kHeads * test_case.rows * kDepth);
    for (int h = 0; h < kHeads; ++h) {
      for (int row = 0; row < test_case.rows; ++row) {
        for (int d = 0; d < kDepth; ++d) {
          const size_t index = test_case.key
                                   ? (h * test_case.rows + row) * kDepth + d
                                   : (h * kDepth + d) * test_case.rows + row;
          update_host[index] = Fp16Bits(update_value(h, row, d));
        }
      }
    }
    std::vector<uint16_t> lhs_host(kHeads * test_case.rows * contracted);
    for (int h = 0; h < kHeads; ++h) {
      for (int row = 0; row < test_case.rows; ++row) {
        for (int i = 0; i < contracted; ++i) {
          lhs_host[(h * test_case.rows + row) * contracted + i] =
              Fp16Bits(lhs_value(h, row, i));
        }
      }
    }
    std::array<int32_t, 4> start_host = {0, 0, 0, 0};
    start_host[test_case.key ? 2 : 3] = kPosition;
    std::vector<int32_t> positions_host(test_case.rows);
    for (int row = 0; row < test_case.rows; ++row) {
      positions_host[row] = kPosition + row;
    }
    const size_t positions_bytes = positions_host.size() * sizeof(int32_t);
    void* device_cache = nullptr;
    void* device_update = nullptr;
    void* device_start = nullptr;
    void* device_lhs = nullptr;
    void* device_positions = nullptr;
    void* device_result = nullptr;
    ASSERT_EQ(cudaMalloc(&device_cache, cache_elements * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_update, update_host.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_start, sizeof(start_host)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_lhs, lhs_host.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_positions, positions_bytes), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&device_result, kHeads * test_case.rows * produced * 2),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_cache, cache_host.data(), cache_elements * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_update, update_host.data(),
                         update_host.size() * 2, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_start, start_host.data(), sizeof(start_host),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_lhs, lhs_host.data(), lhs_host.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_positions, positions_host.data(),
                         positions_bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_cache));
    if (!test_case.read_only) {
      ASSERT_TRUE(context->setTensorAddress(built->input_names[1].c_str(),
                                            device_update));
      ASSERT_TRUE(context->setTensorAddress(built->input_names[2].c_str(),
                                            device_start));
    }
    ASSERT_TRUE(context->setTensorAddress(
        built->input_names[test_case.read_only ? 1 : 3].c_str(), device_lhs));
    if (test_case.composite) {
      ASSERT_EQ(built->input_names.size(), test_case.read_only ? 3u : 5u);
      ASSERT_TRUE(context->setTensorAddress(
          built->input_names[test_case.read_only ? 2 : 4].c_str(),
          device_positions));
    }
    if (!test_case.read_only) {
      ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                            device_cache));  // in place
    }
    ASSERT_TRUE(context->setTensorAddress(
        built->output_names[test_case.read_only ? 0 : 1].c_str(),
        device_result));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<uint16_t> cache_actual(cache_elements);
    std::vector<uint16_t> result_actual(kHeads * test_case.rows * produced);
    ASSERT_EQ(cudaMemcpy(cache_actual.data(), device_cache, cache_elements * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(result_actual.data(), device_result,
                         result_actual.size() * 2, cudaMemcpyDeviceToHost),
              cudaSuccess);
    // The updated cache holds the update at the position; the product
    // contracts depth for keys (result per sequence position) and sequence
    // for values (result per depth).
    const auto updated = [&](int h, int seq, int d) -> float {
      return !test_case.read_only && seq >= kPosition &&
                     seq < kPosition + test_case.rows
                 ? update_value(h, seq - kPosition, d)
                 : logical_value(h, seq, d);
    };
    for (int h = 0; h < kHeads; ++h) {
      for (int seq = 0; seq < kSeq; ++seq) {
        for (int d = 0; d < kDepth; ++d) {
          ASSERT_EQ(cache_actual[cache_index(h, seq, d)],
                    Fp16Bits(updated(h, seq, d)))
              << "h=" << h << " seq=" << seq << " d=" << d;
        }
      }
      for (int row = 0; row < test_case.rows; ++row) {
        for (int i = 0; i < produced; ++i) {
          float expected = 0.0f;
          for (int j = 0; j < contracted; ++j) {
            expected += lhs_value(h, row, j) *
                        (test_case.key ? updated(h, i, j) : updated(h, j, i));
          }
          EXPECT_NEAR(
              Fp16ToFloat(
                  result_actual[(h * test_case.rows + row) * produced + i]),
              expected, 0.02f)
              << "h=" << h << " row=" << row << " i=" << i;
        }
      }
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_result), cudaSuccess);
    EXPECT_EQ(cudaFree(device_positions), cudaSuccess);
    EXPECT_EQ(cudaFree(device_lhs), cudaSuccess);
    EXPECT_EQ(cudaFree(device_start), cudaSuccess);
    EXPECT_EQ(cudaFree(device_update), cudaSuccess);
    EXPECT_EQ(cudaFree(device_cache), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, RejectsInvalidReadOnlyValueCacheContract) {
  struct Case {
    std::vector<int32_t> dims;
    std::vector<std::string> names = {"cache"};
    bool adj_y = true;
    bool extra_reader = false;
    LiteRtElementType element_type = kLiteRtElementTypeFloat16;
    const char* conflicting_environment = nullptr;
    const char* conflicting_value = nullptr;
  };
  const std::vector<Case> cases = {
      {{1, 2, 8, 16}, {"missing"}},
      {{1, 2, 8, 16}, {"cache", "cache"}},
      {{1, 2, 8, 16}, {""}},
      {{2, 8, 16}},
      {{2, 2, 8, 16}},
      {{1, 2, 8, -1}},
      {{1, 2, 8, 0}},
      {{1, 65536, 65536, 16}},
      {{1, 2, 8, 16}, {"cache"}, false},
      {{1, 2, 8, 16}, {"cache"}, true, true},
      {{1, 2, 8, 16}, {"cache"}, true, false, kLiteRtElementTypeInt8},
      {{1, 2, 8, 16},
       {"cache"},
       true,
       false,
       kLiteRtElementTypeFloat16,
       "LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT",
       "native"},
      {{1, 2, 8, 16},
       {"cache"},
       true,
       false,
       kLiteRtElementTypeFloat16,
       "LITERT_NVIDIA_TENSORRT_NATIVE_KV_CACHE_UPDATE",
       "0"},
      {{1, 2, 8, 16},
       {"cache"},
       true,
       false,
       kLiteRtElementTypeFloat16,
       "LITERT_NVIDIA_TENSORRT_RUNTIME_BMM_CONTEXT_LIMIT",
       "16"},
  };
  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& test_case = cases[i];
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& cache = graph.EmplaceTensor();
    cache.SetName("cache");
    cache.SetType(MakeRankedTensorType(test_case.element_type, test_case.dims));
    graph.Inputs().push_back(&cache);
    auto& lhs = graph.EmplaceTensor();
    lhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 2, 1, 16}));
    graph.Inputs().push_back(&lhs);
    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 2, 1, 8}));
    graph.Outputs().push_back(&output);
    auto& matmul = graph.EmplaceOp();
    matmul.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
    tflite::BatchMatMulOptionsT matmul_options;
    matmul_options.adj_y = test_case.adj_y;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(matmul_options));
    litert::internal::SetTflOptions(matmul, std::move(options));
    litert::internal::AttachInput(&lhs, matmul);
    litert::internal::AttachInput(&cache, matmul);
    litert::internal::AttachOutput(&output, matmul);
    if (test_case.extra_reader) {
      auto& other_reader = graph.EmplaceOp();
      other_reader.SetOpCode(kLiteRtOpCodeTflTranspose);
      litert::internal::AttachInput(&cache, other_reader);
    }
    const char* previous = test_case.conflicting_environment == nullptr
                               ? nullptr
                               : std::getenv(test_case.conflicting_environment);
    const bool was_set = previous != nullptr;
    const std::string old_value = was_set ? previous : "";
    if (test_case.conflicting_environment != nullptr) {
      setenv(test_case.conflicting_environment, test_case.conflicting_value, 1);
    }
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph),
        test_case.names);
    if (test_case.conflicting_environment != nullptr) {
      if (was_set) {
        setenv(test_case.conflicting_environment, old_value.c_str(), 1);
      } else {
        unsetenv(test_case.conflicting_environment);
      }
    }
    ASSERT_FALSE(built.HasValue());
    EXPECT_EQ(built.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  }
}

TEST(TensorRtGraphBuilderTest, AttentionPluginBlock) {
  // The attention block (in-place K/V updates, runtime_bmm scores, select_v2
  // mask, softmax, runtime_bmm values) lowers to one CUDA plugin launch: by
  // default for a single-head cache of depth 512 (tensor-core kernels, decode
  // and prefill rows, mask tiled over the query heads), and for the other
  // decode shapes when the experimental plugin is enabled. Its result matches
  // an FP32 host reference and the TensorRT lowering.
  struct Case {
    int heads;
    int rows;
    int seq;
    int depth;
    int mask_rows;
    uint16_t fill_bits;
    int update_rows;  // cache rows written by this invocation
    int mask_copies;  // > 0: the mask is tiled this many times over the rows
    bool global;      // handled by the tensor-core kernels
    // The caches updated by one odml.cache_update composite (Gemma 4 12B and
    // 26B) instead of two dynamic update slices.
    bool composite_update = false;
  };
  const std::vector<Case> cases = {
      {2, 2, 300, 128, 2, 0xFC00, 1, 0, false},      // -inf fill, two chunks
      {1, 16, 600, 512, 1, 0xF0E2, 1, 0, true},      // -10000 fill, shared row
      {1, 16, 600, 512, 1, 0xF0E2, 1, 16, true},     // decode, tiled mask
      {1, 64, 700, 512, 4, 0xFC00, 4, 16, true},     // prefill of 4 tokens
      {1, 256, 900, 512, 16, 0xF0E2, 16, 16, true},  // prefill of 16 tokens
      {1, 16, 600, 512, 16, 0xF0E2, 1, 0, true, true},  // 12B decode
      {1, 64, 700, 512, 64, 0xF0E2, 4, 0, true, true},  // 12B prefill rows
  };
  for (const auto& test_case : cases) {
    const int heads = test_case.heads;
    const int rows = test_case.rows;
    const int seq = test_case.seq;
    const int depth = test_case.depth;
    const int update_rows = test_case.update_rows;
    const int position = seq / 2 + 3;
    SCOPED_TRACE(::testing::Message()
                 << "heads=" << heads << " rows=" << rows << " seq=" << seq
                 << " depth=" << depth << " copies=" << test_case.mask_copies
                 << " composite=" << test_case.composite_update);
    // Deterministic inputs in FP16.
    uint32_t state = 12345u + seq + rows;
    const auto next = [&]() -> float {
      state = state * 1664525u + 1013904223u;
      return static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f * 2.0f - 1.0f;
    };
    const size_t cache_elements = static_cast<size_t>(heads) * seq * depth;
    std::vector<uint16_t> k_host(cache_elements), v_host(cache_elements);
    std::vector<float> k_ref(cache_elements), v_ref(cache_elements);
    for (size_t i = 0; i < cache_elements; ++i) {
      k_host[i] = Fp16Bits(next() * 0.5f);
      v_host[i] = Fp16Bits(next());
      k_ref[i] = Fp16ToFloat(k_host[i]);
      v_ref[i] = Fp16ToFloat(v_host[i]);
    }
    // Updates as the engine sees them in memory: [heads, update_rows, depth]
    // rows for keys and for the values it holds as [B, H, S, D].
    const size_t update_elements =
        static_cast<size_t>(heads) * update_rows * depth;
    std::vector<uint16_t> k_update(update_elements), v_update(update_elements);
    for (size_t i = 0; i < update_elements; ++i) {
      k_update[i] = Fp16Bits(next() * 0.5f);
      v_update[i] = Fp16Bits(next());
    }
    std::vector<uint16_t> q_host(static_cast<size_t>(heads) * rows * depth);
    std::vector<float> q_ref(q_host.size());
    for (size_t i = 0; i < q_host.size(); ++i) {
      q_host[i] = Fp16Bits(next() * 0.25f);
      q_ref[i] = Fp16ToFloat(q_host[i]);
    }
    std::vector<uint8_t> mask_host(static_cast<size_t>(test_case.mask_rows) *
                                   seq);
    for (int r = 0; r < test_case.mask_rows; ++r) {
      for (int j = 0; j < seq; ++j) {
        mask_host[static_cast<size_t>(r) * seq + j] =
            (j <= position + r && j % 7 != 3) ? 1 : 0;
      }
    }
    const float fill = Fp16ToFloat(test_case.fill_bits);
    // Host reference: caches after the update, masked softmax, weighted sum.
    for (int h = 0; h < heads; ++h) {
      for (int u = 0; u < update_rows; ++u) {
        for (int d = 0; d < depth; ++d) {
          const size_t idx =
              (static_cast<size_t>(h) * seq + position + u) * depth + d;
          const size_t from =
              (static_cast<size_t>(h) * update_rows + u) * depth + d;
          k_ref[idx] = Fp16ToFloat(k_update[from]);
          v_ref[idx] = Fp16ToFloat(v_update[from]);
        }
      }
    }
    std::vector<float> expected(static_cast<size_t>(heads) * rows * depth,
                                0.0f);
    std::vector<float> scores(seq);
    for (int h = 0; h < heads; ++h) {
      for (int r = 0; r < rows; ++r) {
        float max_score = -INFINITY;
        for (int j = 0; j < seq; ++j) {
          float score = 0.0f;
          for (int d = 0; d < depth; ++d) {
            score += q_ref[(static_cast<size_t>(h) * rows + r) * depth + d] *
                     k_ref[(static_cast<size_t>(h) * seq + j) * depth + d];
          }
          const int mask_row = r % test_case.mask_rows;
          scores[j] =
              mask_host[static_cast<size_t>(mask_row) * seq + j] ? score : fill;
          max_score = std::max(max_score, scores[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < seq; ++j) {
          scores[j] = std::exp(scores[j] - max_score);
          sum += scores[j];
        }
        for (int j = 0; j < seq; ++j) {
          const float p = scores[j] / sum;
          for (int d = 0; d < depth; ++d) {
            expected[(static_cast<size_t>(h) * rows + r) * depth + d] +=
                p * v_ref[(static_cast<size_t>(h) * seq + j) * depth + d];
          }
        }
      }
    }

    for (const bool plugin : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "plugin=" << plugin);
      setenv("LITERT_NVIDIA_TENSORRT_DECODE_ATTENTION_PLUGIN",
             plugin ? "1" : "0", 1);
      setenv("LITERT_NVIDIA_TENSORRT_GLOBAL_ATTENTION_PLUGIN",
             plugin ? "1" : "0", 1);
      LiteRtModelT model;
      auto& graph = model.EmplaceSubgraph();
      auto& k_cache = graph.EmplaceTensor();
      k_cache.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                           {1, heads, seq, depth}));
      k_cache.SetName("k_cache");
      graph.Inputs().push_back(&k_cache);
      auto& v_cache = graph.EmplaceTensor();
      v_cache.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                           {1, heads, depth, seq}));
      v_cache.SetName("v_cache");
      graph.Inputs().push_back(&v_cache);
      auto& k_upd = graph.EmplaceTensor();
      k_upd.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, heads, update_rows, depth}));
      k_upd.SetName("k_update");
      graph.Inputs().push_back(&k_upd);
      auto& v_upd = graph.EmplaceTensor();
      // The composite takes the value update as rows like the key update.
      v_upd.SetType(MakeRankedTensorType(
          kLiteRtElementTypeFloat16,
          test_case.composite_update
              ? std::vector<int32_t>{1, heads, update_rows, depth}
              : std::vector<int32_t>{1, heads, depth, update_rows}));
      v_upd.SetName("v_update");
      graph.Inputs().push_back(&v_upd);
      auto& k_start = graph.EmplaceTensor();
      k_start.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
      k_start.SetName("k_start");
      graph.Inputs().push_back(&k_start);
      auto& v_start = graph.EmplaceTensor();
      v_start.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
      v_start.SetName("v_start");
      graph.Inputs().push_back(&v_start);
      auto& q = graph.EmplaceTensor();
      q.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                     {1, heads, rows, depth}));
      q.SetName("q");
      graph.Inputs().push_back(&q);
      auto& mask = graph.EmplaceTensor();
      mask.SetType(MakeRankedTensorType(kLiteRtElementTypeBool,
                                        {1, 1, test_case.mask_rows, seq}));
      mask.SetName("mask");
      graph.Inputs().push_back(&mask);
      auto& positions = graph.EmplaceTensor();
      positions.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
      positions.SetName("positions");
      graph.Inputs().push_back(&positions);
      LiteRtTensorT* params = nullptr;
      if (test_case.composite_update) {
        params = &graph.EmplaceTensor();
        params->SetType(
            MakeRankedTensorType(kLiteRtElementTypeInt32, {1, 1, 1, 7}));
        params->SetName("params");
        graph.Inputs().push_back(params);
      }
      auto& fill_const = graph.EmplaceTensor();
      fill_const.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {}));
      fill_const.SetName("fill");
      const uint16_t fill_bits = test_case.fill_bits;
      SetWeightsFromUnownedBuffer(
          fill_const.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(&fill_bits), sizeof(fill_bits)));
      auto& k_out = graph.EmplaceTensor();
      k_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, heads, seq, depth}));
      k_out.SetName("k_out");
      graph.Outputs().push_back(&k_out);
      auto& v_out = graph.EmplaceTensor();
      v_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, heads, depth, seq}));
      v_out.SetName("v_out");
      graph.Outputs().push_back(&v_out);
      auto& scores_t = graph.EmplaceTensor();
      scores_t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                            {1, heads, rows, seq}));
      auto& masked = graph.EmplaceTensor();
      masked.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                          {1, heads, rows, seq}));
      auto& probs = graph.EmplaceTensor();
      probs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, heads, rows, seq}));
      auto& context_out = graph.EmplaceTensor();
      context_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                               {1, heads, rows, depth}));
      context_out.SetName("context");
      graph.Outputs().push_back(&context_out);

      // The model tiles the mask over the query heads.
      LiteRtTensorT* select_mask = &mask;
      if (test_case.mask_copies > 0) {
        auto& stacked = graph.EmplaceTensor();
        stacked.SetType(MakeRankedTensorType(
            kLiteRtElementTypeBool,
            {1, test_case.mask_copies, test_case.mask_rows, seq}));
        auto& tiled = graph.EmplaceTensor();
        tiled.SetType(
            MakeRankedTensorType(kLiteRtElementTypeBool, {1, 1, rows, seq}));
        auto& concat = graph.EmplaceOp();
        concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
        tflite::ConcatenationOptionsT concatenation;
        concatenation.axis = 1;
        tflite::BuiltinOptionsUnion concat_options;
        concat_options.Set(std::move(concatenation));
        litert::internal::SetTflOptions(concat, std::move(concat_options));
        for (int i = 0; i < test_case.mask_copies; ++i) {
          litert::internal::AttachInput(&mask, concat);
        }
        litert::internal::AttachOutput(&stacked, concat);
        auto& reshape = graph.EmplaceOp();
        reshape.SetOpCode(kLiteRtOpCodeTflReshape);
        litert::internal::AttachInput(&stacked, reshape);
        litert::internal::AttachOutput(&tiled, reshape);
        select_mask = &tiled;
      }

      if (test_case.composite_update) {
        auto& update = graph.EmplaceOp();
        update.SetOpCode(kLiteRtOpCodeShloComposite);
        tflite::StableHLOCompositeOptionsT composite;
        composite.name = "odml.cache_update";
        flexbuffers::Builder attributes;
        const auto map = attributes.StartMap();
        attributes.Bool("is_ring_buffer", false);
        attributes.Int("cache_size", seq);
        attributes.Int("head_size", depth);
        attributes.EndMap(map);
        attributes.Finish();
        composite.composite_attributes = attributes.GetBuffer();
        tflite::BuiltinOptions2Union options;
        options.Set(std::move(composite));
        litert::internal::SetTflOptions2(update, std::move(options));
        for (LiteRtTensorT* input :
             {&k_upd, &v_upd, params, &k_cache, &v_cache, &k_start, &v_start}) {
          litert::internal::AttachInput(input, update);
        }
        litert::internal::AttachOutput(&k_out, update);
        litert::internal::AttachOutput(&v_out, update);
      } else {
        auto& k_dus = graph.EmplaceOp();
        k_dus.SetOpCode(kLiteRtOpCodeTflDynamicUpdateSlice);
        litert::internal::AttachInput(&k_cache, k_dus);
        litert::internal::AttachInput(&k_upd, k_dus);
        litert::internal::AttachInput(&k_start, k_dus);
        litert::internal::AttachOutput(&k_out, k_dus);
        auto& v_dus = graph.EmplaceOp();
        v_dus.SetOpCode(kLiteRtOpCodeTflDynamicUpdateSlice);
        litert::internal::AttachInput(&v_cache, v_dus);
        litert::internal::AttachInput(&v_upd, v_dus);
        litert::internal::AttachInput(&v_start, v_dus);
        litert::internal::AttachOutput(&v_out, v_dus);
      }
      const auto add_runtime_bmm = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                                       LiteRtTensorT& out) {
        auto& op = graph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeShloComposite);
        tflite::StableHLOCompositeOptionsT composite;
        composite.name = "odml.runtime_bmm";
        tflite::BuiltinOptions2Union options;
        options.Set(std::move(composite));
        litert::internal::SetTflOptions2(op, std::move(options));
        litert::internal::AttachInput(&lhs, op);
        litert::internal::AttachInput(&rhs, op);
        litert::internal::AttachInput(&positions, op);
        litert::internal::AttachOutput(&out, op);
      };
      add_runtime_bmm(q, k_out, scores_t);
      auto& select = graph.EmplaceOp();
      select.SetOpCode(kLiteRtOpCodeTflSelectV2);
      litert::internal::AttachInput(select_mask, select);
      litert::internal::AttachInput(&scores_t, select);
      litert::internal::AttachInput(&fill_const, select);
      litert::internal::AttachOutput(&masked, select);
      auto& softmax = graph.EmplaceOp();
      softmax.SetOpCode(kLiteRtOpCodeTflSoftmax);
      {
        tflite::SoftmaxOptionsT softmax_options;
        softmax_options.beta = 1.0f;
        tflite::BuiltinOptionsUnion options;
        options.Set(std::move(softmax_options));
        litert::internal::SetTflOptions(softmax, std::move(options));
      }
      litert::internal::AttachInput(&masked, softmax);
      litert::internal::AttachOutput(&probs, softmax);
      add_runtime_bmm(probs, v_out, context_out);

      auto built = litert::nvidia::BuildTensorRtEngine(
          litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
      unsetenv("LITERT_NVIDIA_TENSORRT_DECODE_ATTENTION_PLUGIN");
      unsetenv("LITERT_NVIDIA_TENSORRT_GLOBAL_ATTENTION_PLUGIN");
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      litert::nvidia::TensorRtLogger logger;
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      ASSERT_NE(runtime, nullptr);
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(built->engine.data(),
                                         built->engine.size()));
      ASSERT_NE(engine, nullptr);
      std::unique_ptr<nvinfer1::IEngineInspector> inspector(
          engine->createEngineInspector());
      ASSERT_NE(inspector, nullptr);
      const std::string layers = inspector->getEngineInformation(
          nvinfer1::LayerInformationFormat::kONELINE);
      EXPECT_EQ(layers.find("cuda_decode_attention") != std::string::npos,
                plugin);
      EXPECT_EQ(layers.find("Matrix Multiply") == std::string::npos, plugin)
          << layers;
      const size_t num_inputs = test_case.composite_update ? 10u : 9u;
      ASSERT_EQ(built->input_names.size(), num_inputs);
      ASSERT_EQ(built->output_names.size(), 3u);
      std::unique_ptr<nvinfer1::IExecutionContext> context(
          engine->createExecutionContext());
      ASSERT_NE(context, nullptr);

      // The value cache buffer holds [B, H, S, D] (the engine layout); the
      // model's [B, H, D, n] update is [B, H, n, D] rows in memory.
      void* d_k = nullptr;
      void* d_v = nullptr;
      void* d_ku = nullptr;
      void* d_vu = nullptr;
      void* d_ks = nullptr;
      void* d_vs = nullptr;
      void* d_q = nullptr;
      void* d_mask = nullptr;
      void* d_pos = nullptr;
      void* d_params = nullptr;
      void* d_out = nullptr;
      const std::array<int32_t, 4> k_start_host = {0, 0, position, 0};
      const std::array<int32_t, 4> v_start_host = {0, 0, 0, position};
      const int32_t position_host = position;
      const std::array<int32_t, 7> params_host = {
          position, position + update_rows, position + update_rows, 0, 0, 0, 0};
      // The engine reads the model's [B, H, D, n] value update.
      std::vector<uint16_t> v_update_model(update_elements);
      for (int h = 0; h < heads; ++h) {
        for (int u = 0; u < update_rows; ++u) {
          for (int d = 0; d < depth; ++d) {
            v_update_model[(static_cast<size_t>(h) * depth + d) * update_rows +
                           u] =
                v_update[(static_cast<size_t>(h) * update_rows + u) * depth +
                         d];
          }
        }
      }
      ASSERT_EQ(cudaMalloc(&d_k, cache_elements * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_v, cache_elements * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_ku, k_update.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_vu, v_update.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_ks, sizeof(k_start_host)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_vs, sizeof(v_start_host)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_q, q_host.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_mask, mask_host.size()), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_pos, sizeof(position_host)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out, expected.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_k, k_host.data(), cache_elements * 2,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_v, v_host.data(), cache_elements * 2,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_ku, k_update.data(), k_update.size() * 2,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      // The composite reads the value update as rows, the slice the model's
      // [B, H, D, n] layout.
      ASSERT_EQ(cudaMemcpy(d_vu,
                           test_case.composite_update ? v_update.data()
                                                      : v_update_model.data(),
                           v_update.size() * 2, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_ks, k_start_host.data(), sizeof(k_start_host),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_vs, v_start_host.data(), sizeof(v_start_host),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_q, q_host.data(), q_host.size() * 2,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_mask, mask_host.data(), mask_host.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_pos, &position_host, sizeof(position_host),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      std::vector<void*> input_ptrs = {d_k,  d_v, d_ku,   d_vu, d_ks,
                                       d_vs, d_q, d_mask, d_pos};
      if (test_case.composite_update) {
        ASSERT_EQ(cudaMalloc(&d_params, sizeof(params_host)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_params, params_host.data(), sizeof(params_host),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        input_ptrs.push_back(d_params);
      }
      for (size_t i = 0; i < input_ptrs.size(); ++i) {
        ASSERT_TRUE(context->setTensorAddress(built->input_names[i].c_str(),
                                              input_ptrs[i]))
            << built->input_names[i];
      }
      ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                            d_k));  // in place
      ASSERT_TRUE(context->setTensorAddress(built->output_names[1].c_str(),
                                            d_v));  // in place
      ASSERT_TRUE(
          context->setTensorAddress(built->output_names[2].c_str(), d_out));
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_TRUE(context->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<uint16_t> actual(expected.size());
      ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      float max_error = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        max_error =
            std::max(max_error, std::abs(Fp16ToFloat(actual[i]) - expected[i]));
      }
      EXPECT_LT(max_error, 0.03f);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
      for (void* ptr : {d_out, d_pos, d_params, d_mask, d_q, d_vs, d_ks, d_vu,
                        d_ku, d_v, d_k}) {
        EXPECT_EQ(cudaFree(ptr), cudaSuccess);
      }
    }
  }
}

TEST(TensorRtGraphBuilderTest, Int8CachePrefillAttentionBlock) {
  // The prefill of Gemma 4 E2B and E4B through a global layer: INT8 caches
  // updated by odml.cache_update, runtime_bmm scores of every query head over
  // the updated keys, a select whose mask the model tiles over the query
  // heads as floats, softmax, runtime_bmm values over the value cache stored
  // [1, H, D, S]. The block lowers to one CUDA plugin launch on the tiled
  // tensor-core kernel, which takes the quantized caches and the mask from
  // before the tiling. Its result matches a host reference over the updated
  // caches and the TensorRT lowering, also in the padded rows, which see no
  // key.
  struct Case {
    int heads;  // KV heads
    int group;  // query heads per KV head
  };
  constexpr int kTokens = 64;
  constexpr int kPadded = 5;
  constexpr int kSeq = 320;
  constexpr int kDepth = 512;
  constexpr int kPosition = 128;
  constexpr float kKeyScale = 0.002f;
  constexpr float kValueScale = 0.02f;
  constexpr float kFill = -1.0e30f;
  for (const Case& test_case : {Case{1, 8}, Case{2, 4}}) {
    const int heads = test_case.heads;
    const int rows = test_case.group * kTokens;
    SCOPED_TRACE(::testing::Message()
                 << "heads=" << heads << " group=" << test_case.group);
    uint32_t state = 2463534242u + heads;
    const auto next = [&]() -> uint32_t {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return state;
    };
    const auto next_level = [&]() -> int8_t {
      return static_cast<int8_t>(static_cast<int>(next() % 255) - 127);
    };
    const size_t cache_elements = static_cast<size_t>(heads) * kSeq * kDepth;
    std::vector<int8_t> k_host(cache_elements), v_host(cache_elements);
    for (auto& value : k_host) value = next_level();
    for (auto& value : v_host) value = next_level();
    // Updates on the quantization grid, so the caches hold them exactly.
    const size_t update_elements =
        static_cast<size_t>(heads) * kTokens * kDepth;
    std::vector<int8_t> k_levels(update_elements), v_levels(update_elements);
    std::vector<float> k_update(update_elements), v_update(update_elements);
    for (size_t i = 0; i < update_elements; ++i) {
      k_levels[i] = next_level();
      v_levels[i] = next_level();
      k_update[i] = k_levels[i] * kKeyScale;
      v_update[i] = v_levels[i] * kValueScale;
    }
    // Queries the BF16 activations hold exactly.
    std::vector<float> q_host(static_cast<size_t>(heads) * rows * kDepth);
    for (auto& value : q_host) {
      value = Bf16ToFloat(FloatToBf16(
          (static_cast<float>(next() >> 8) / 8388608.0f - 1.0f) * 0.5f));
    }
    // Token t sees the keys up to its own; the last tokens are padding.
    std::vector<uint8_t> mask_host(static_cast<size_t>(kTokens) * kSeq, 0);
    for (int t = 0; t < kTokens - kPadded; ++t) {
      for (int j = 0; j <= kPosition + t; ++j) {
        mask_host[static_cast<size_t>(t) * kSeq + j] = 1;
      }
    }
    const std::array<int32_t, 4> k_start_host = {0, 0, kPosition, 0};
    const std::array<int32_t, 4> v_start_host = {0, 0, 0, kPosition};
    const std::array<int32_t, 7> params_host = {
        kPosition, kPosition + kTokens, kPosition + kTokens, 0, 0, 0, 0};
    const float zero = 0.0f;

    std::vector<float> outputs[2];
    for (const bool plugin : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "plugin=" << plugin);
      LiteRtModelT model;
      auto& graph = model.EmplaceSubgraph();
      const auto tensor =
          [&](const char* name, LiteRtElementType type,
              const std::vector<int32_t>& dims) -> LiteRtTensorT& {
        auto& value = graph.EmplaceTensor();
        value.SetName(name);
        value.SetType(MakeRankedTensorType(type, dims));
        return value;
      };
      const auto input =
          [&](const char* name, LiteRtElementType type,
              const std::vector<int32_t>& dims) -> LiteRtTensorT& {
        auto& value = tensor(name, type, dims);
        graph.Inputs().push_back(&value);
        return value;
      };
      const auto op =
          [&](LiteRtOpCode code, std::initializer_list<LiteRtTensorT*> inputs,
              std::initializer_list<LiteRtTensorT*> results) -> LiteRtOpT& {
        auto& value = graph.EmplaceOp();
        value.SetOpCode(code);
        for (auto* in : inputs) litert::internal::AttachInput(in, value);
        for (auto* out : results) litert::internal::AttachOutput(out, value);
        return value;
      };
      const auto composite =
          [&](const char* name, std::initializer_list<LiteRtTensorT*> inputs,
              std::initializer_list<LiteRtTensorT*> results) -> LiteRtOpT& {
        auto& value = op(kLiteRtOpCodeShloComposite, inputs, results);
        tflite::StableHLOCompositeOptionsT options;
        options.name = name;
        tflite::BuiltinOptions2Union options_union;
        options_union.Set(std::move(options));
        litert::internal::SetTflOptions2(value, std::move(options_union));
        return value;
      };
      const auto cache =
          [&](const char* name, bool graph_input, float scale,
              const std::vector<int32_t>& dims) -> LiteRtTensorT& {
        auto& value = graph_input ? input(name, kLiteRtElementTypeInt8, dims)
                                  : tensor(name, kLiteRtElementTypeInt8, dims);
        value.SetQarams(MakePerTensorQuantization(scale, 0));
        return value;
      };
      const std::vector<int32_t> k_dims = {1, heads, kSeq, kDepth};
      const std::vector<int32_t> v_dims = {1, heads, kDepth, kSeq};
      auto& k_cache = cache("k_cache", true, kKeyScale, k_dims);
      auto& v_cache = cache("v_cache", true, kValueScale, v_dims);
      auto& k_upd = input("k_update", kLiteRtElementTypeFloat32,
                          {1, heads, kTokens, kDepth});
      auto& v_upd = input("v_update", kLiteRtElementTypeFloat32,
                          {1, heads, kTokens, kDepth});
      auto& params = input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
      auto& k_start = input("k_start", kLiteRtElementTypeInt32, {4});
      auto& v_start = input("v_start", kLiteRtElementTypeInt32, {4});
      auto& q = input("q", kLiteRtElementTypeFloat32, {1, heads, rows, kDepth});
      auto& mask = input("mask", kLiteRtElementTypeBool, {1, 1, kTokens, kSeq});
      auto& fill_const = tensor("fill", kLiteRtElementTypeFloat32, {});
      SetWeightsFromUnownedBuffer(
          fill_const.Weights(),
          litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&kFill),
                                     sizeof(kFill)));
      auto& zero_const = tensor("zero", kLiteRtElementTypeFloat32, {});
      SetWeightsFromUnownedBuffer(
          zero_const.Weights(),
          litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&zero),
                                     sizeof(zero)));
      auto& k_out = cache("k_out", false, kKeyScale, k_dims);
      auto& v_out = cache("v_out", false, kValueScale, v_dims);
      graph.Outputs().push_back(&k_out);
      graph.Outputs().push_back(&v_out);
      composite(
          "odml.cache_update",
          {&k_upd, &v_upd, &params, &k_cache, &v_cache, &k_start, &v_start},
          {&k_out, &v_out});
      // The mask over the query heads, the way the E-models tile it.
      auto& mask_float = tensor("mask_float", kLiteRtElementTypeFloat32,
                                {1, 1, kTokens, kSeq});
      op(kLiteRtOpCodeTflCast, {&mask}, {&mask_float});
      auto& stacked = tensor("stacked", kLiteRtElementTypeFloat32,
                             {1, test_case.group, kTokens, kSeq});
      auto& concat = graph.EmplaceOp();
      concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
      {
        tflite::ConcatenationOptionsT concatenation;
        concatenation.axis = 1;
        tflite::BuiltinOptionsUnion options;
        options.Set(std::move(concatenation));
        litert::internal::SetTflOptions(concat, std::move(options));
      }
      for (int i = 0; i < test_case.group; ++i) {
        litert::internal::AttachInput(&mask_float, concat);
      }
      litert::internal::AttachOutput(&stacked, concat);
      auto& stacked_bool = tensor("stacked_bool", kLiteRtElementTypeBool,
                                  {1, test_case.group, kTokens, kSeq});
      op(kLiteRtOpCodeTflNotEqual, {&stacked, &zero_const}, {&stacked_bool});
      auto& tiled = tensor("tiled", kLiteRtElementTypeBool, {1, 1, rows, kSeq});
      op(kLiteRtOpCodeTflReshape, {&stacked_bool}, {&tiled});
      auto& scores =
          tensor("scores", kLiteRtElementTypeFloat32, {1, heads, rows, kSeq});
      composite("odml.runtime_bmm", {&q, &k_out, &params}, {&scores});
      auto& masked =
          tensor("masked", kLiteRtElementTypeFloat32, {1, heads, rows, kSeq});
      op(kLiteRtOpCodeTflSelectV2, {&tiled, &scores, &fill_const}, {&masked});
      auto& probs =
          tensor("probs", kLiteRtElementTypeFloat32, {1, heads, rows, kSeq});
      auto& softmax = op(kLiteRtOpCodeTflSoftmax, {&masked}, {&probs});
      {
        tflite::SoftmaxOptionsT softmax_options;
        softmax_options.beta = 1.0f;
        tflite::BuiltinOptionsUnion options;
        options.Set(std::move(softmax_options));
        litert::internal::SetTflOptions(softmax, std::move(options));
      }
      auto& context_out = tensor("context", kLiteRtElementTypeFloat32,
                                 {1, heads, rows, kDepth});
      graph.Outputs().push_back(&context_out);
      composite("odml.runtime_bmm", {&probs, &v_out, &params}, {&context_out});

      setenv("LITERT_NVIDIA_TENSORRT_GLOBAL_ATTENTION_PLUGIN",
             plugin ? "1" : "0", 1);
      auto built = litert::nvidia::BuildTensorRtEngine(
          litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
      unsetenv("LITERT_NVIDIA_TENSORRT_GLOBAL_ATTENTION_PLUGIN");
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      litert::nvidia::TensorRtLogger logger;
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      ASSERT_NE(runtime, nullptr);
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(built->engine.data(),
                                         built->engine.size()));
      ASSERT_NE(engine, nullptr);
      std::unique_ptr<nvinfer1::IEngineInspector> inspector(
          engine->createEngineInspector());
      ASSERT_NE(inspector, nullptr);
      const std::string layers = inspector->getEngineInformation(
          nvinfer1::LayerInformationFormat::kONELINE);
      EXPECT_EQ(layers.find("cuda_decode_attention") != std::string::npos,
                plugin)
          << layers;
      if (plugin) {
        // Nothing of the mask's tiling is left.
        EXPECT_EQ(layers.find("Concatenation"), std::string::npos) << layers;
      }
      ASSERT_EQ(built->input_names.size(), 9u);
      ASSERT_EQ(built->output_names.size(), 3u);
      std::unique_ptr<nvinfer1::IExecutionContext> context(
          engine->createExecutionContext());
      ASSERT_NE(context, nullptr);

      const size_t out_elements = static_cast<size_t>(heads) * rows * kDepth;
      const std::array<std::pair<const void*, size_t>, 9> host_inputs = {{
          {k_host.data(), k_host.size()},
          {v_host.data(), v_host.size()},
          {k_update.data(), k_update.size() * sizeof(float)},
          {v_update.data(), v_update.size() * sizeof(float)},
          {params_host.data(), sizeof(params_host)},
          {k_start_host.data(), sizeof(k_start_host)},
          {v_start_host.data(), sizeof(v_start_host)},
          {q_host.data(), q_host.size() * sizeof(float)},
          {mask_host.data(), mask_host.size()},
      }};
      std::array<void*, 9> device_inputs{};
      for (size_t i = 0; i < host_inputs.size(); ++i) {
        ASSERT_EQ(cudaMalloc(&device_inputs[i], host_inputs[i].second),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device_inputs[i], host_inputs[i].first,
                             host_inputs[i].second, cudaMemcpyHostToDevice),
                  cudaSuccess);
        // The INT8 lowering does not read the composites' params.
        if (engine->getTensorIOMode(built->input_names[i].c_str()) ==
            nvinfer1::TensorIOMode::kNONE) {
          continue;
        }
        ASSERT_TRUE(context->setTensorAddress(built->input_names[i].c_str(),
                                              device_inputs[i]))
            << built->input_names[i];
      }
      void* d_out = nullptr;
      ASSERT_EQ(cudaMalloc(&d_out, out_elements * sizeof(float)), cudaSuccess);
      // The caches are written in place.
      ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                            device_inputs[0]));
      ASSERT_TRUE(context->setTensorAddress(built->output_names[1].c_str(),
                                            device_inputs[1]));
      ASSERT_TRUE(
          context->setTensorAddress(built->output_names[2].c_str(), d_out));
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_TRUE(context->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<float>& actual = outputs[plugin ? 0 : 1];
      actual.resize(out_elements);
      std::vector<int8_t> k_after(cache_elements), v_after(cache_elements);
      ASSERT_EQ(cudaMemcpy(actual.data(), d_out, out_elements * sizeof(float),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(k_after.data(), device_inputs[0], cache_elements,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(v_after.data(), device_inputs[1], cache_elements,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
      EXPECT_EQ(cudaFree(d_out), cudaSuccess);
      for (void* pointer : device_inputs) {
        EXPECT_EQ(cudaFree(pointer), cudaSuccess);
      }

      // The caches hold the chunk at its position, the rest as it was.
      size_t wrong_levels = 0;
      for (int h = 0; h < heads; ++h) {
        for (int j = 0; j < kSeq; ++j) {
          const bool fresh = j >= kPosition && j < kPosition + kTokens;
          for (int d = 0; d < kDepth; ++d) {
            const size_t row = (static_cast<size_t>(h) * kSeq + j) * kDepth + d;
            const size_t column =
                (static_cast<size_t>(h) * kDepth + d) * kSeq + j;
            const size_t update =
                (static_cast<size_t>(h) * kTokens + j - kPosition) * kDepth + d;
            wrong_levels +=
                k_after[row] != (fresh ? k_levels[update] : k_host[row]);
            wrong_levels +=
                v_after[column] != (fresh ? v_levels[update] : v_host[column]);
          }
        }
      }
      EXPECT_EQ(wrong_levels, 0u);
      // Host reference over the updated caches: masked softmax, weighted sum.
      float max_error = 0.0f;
      std::vector<double> scores_host(kSeq);
      for (int h = 0; h < heads; ++h) {
        for (int r = 0; r < rows; r += 7) {
          const uint8_t* mask_row =
              mask_host.data() + static_cast<size_t>(r % kTokens) * kSeq;
          const float* q_row =
              q_host.data() + (static_cast<size_t>(h) * rows + r) * kDepth;
          double max_score = -INFINITY;
          for (int j = 0; j < kSeq; ++j) {
            double score = kFill;
            if (mask_row[j]) {
              const int8_t* key =
                  k_after.data() + (static_cast<size_t>(h) * kSeq + j) * kDepth;
              score = 0.0;
              for (int d = 0; d < kDepth; ++d) {
                score += static_cast<double>(q_row[d]) * key[d] * kKeyScale;
              }
            }
            scores_host[j] = score;
            max_score = std::max(max_score, score);
          }
          double sum = 0.0;
          for (int j = 0; j < kSeq; ++j) {
            scores_host[j] = std::exp(scores_host[j] - max_score);
            sum += scores_host[j];
          }
          for (int d = 0; d < kDepth; ++d) {
            const int8_t* value =
                v_after.data() + (static_cast<size_t>(h) * kDepth + d) * kSeq;
            double expected = 0.0;
            for (int j = 0; j < kSeq; ++j) {
              expected += scores_host[j] / sum * value[j] * kValueScale;
            }
            max_error = std::max(
                max_error,
                std::abs(
                    actual[(static_cast<size_t>(h) * rows + r) * kDepth + d] -
                    static_cast<float>(expected)));
          }
        }
      }
      EXPECT_LT(max_error, 0.03f);
    }
    ASSERT_EQ(outputs[0].size(), outputs[1].size());
    float max_difference = 0.0f;
    for (size_t i = 0; i < outputs[0].size(); ++i) {
      max_difference =
          std::max(max_difference, std::abs(outputs[0][i] - outputs[1][i]));
    }
    EXPECT_LT(max_difference, 0.05f);
  }
}

TEST(TensorRtGraphBuilderTest, Int8CacheSdpaDecodeAndPrefill) {
  // Dense odml.sdpa_transposed with an unquantized float query over INT8
  // per-tensor KV caches updated by odml.cache_update: lowers to
  // int8_cache_write (in-place on both caches) and cuda_decode_attention
  // (INT8 decode kernel at tokens=1, INT8 tiled tensor-core kernel at
  // tokens=64).
  constexpr int kHeads = 4;
  constexpr int kGroup = 8;
  constexpr int kQueryHeads = kHeads * kGroup;
  constexpr int kDepth = 512;
  constexpr int kSeq = 320;
  constexpr int kPosition = 128;
  constexpr int kPadded = 5;
  constexpr float kKeyScale = 0.002f;
  constexpr float kValueScale = 0.02f;
  constexpr double kFill = -10000.0;

  struct Case {
    int tokens;
    bool all_false_mask;
  };
  for (const Case test_case :
       std::array<Case, 3>{{{1, false}, {1, true}, {64, false}}}) {
    const int tokens = test_case.tokens;
    const bool all_false_mask = test_case.all_false_mask;
    SCOPED_TRACE(::testing::Message()
                 << "tokens=" << tokens << " all_false_mask=" << all_false_mask);
    uint32_t state = 2463534242u + static_cast<uint32_t>(tokens) +
                     (all_false_mask ? 1000u : 0u);
    const auto next = [&]() -> uint32_t {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return state;
    };
    const auto next_level = [&]() -> int8_t {
      return static_cast<int8_t>(static_cast<int>(next() % 255) - 127);
    };
    // Bias values strongly positive in the all-false-mask case so the expected
    // uniform mean (~+1.6) clearly separates from a broken zero output.
    const auto next_v_level = [&]() -> int8_t {
      return all_false_mask
                 ? static_cast<int8_t>(40 + static_cast<int>(next() % 80))
                 : next_level();
    };

    const size_t cache_elements = static_cast<size_t>(kHeads) * kSeq * kDepth;
    std::vector<int8_t> k_host(cache_elements), v_host(cache_elements);
    for (auto& value : k_host) value = next_level();
    for (auto& value : v_host) value = next_v_level();

    // Updates on the quantization grid, so the caches hold them exactly.
    const size_t update_elements =
        static_cast<size_t>(kHeads) * tokens * kDepth;
    std::vector<int8_t> k_levels(update_elements), v_levels(update_elements);
    std::vector<float> k_update(update_elements), v_update(update_elements);
    for (size_t i = 0; i < update_elements; ++i) {
      k_levels[i] = next_level();
      v_levels[i] = next_v_level();
      k_update[i] = k_levels[i] * kKeyScale;
      v_update[i] = v_levels[i] * kValueScale;
    }

    // Queries the BF16 activations hold exactly: [1, kQueryHeads, tokens, D].
    const size_t out_elements =
        static_cast<size_t>(kQueryHeads) * tokens * kDepth;
    std::vector<float> q_host(out_elements);
    for (auto& value : q_host) {
      value = Bf16ToFloat(FloatToBf16(
          (static_cast<float>(next() >> 8) / 8388608.0f - 1.0f) * 0.5f));
    }

    std::vector<uint8_t> mask_host(static_cast<size_t>(tokens) * kSeq, 0);
    if (!all_false_mask) {
      const int active_tokens = tokens == 1 ? 1 : (tokens - kPadded);
      for (int t = 0; t < active_tokens; ++t) {
        for (int j = 0; j <= kPosition + t; ++j) {
          mask_host[static_cast<size_t>(t) * kSeq + j] = 1;
        }
      }
    }

    const std::array<int32_t, 4> k_start_host = {0, 0, kPosition, 0};
    const std::array<int32_t, 4> v_start_host = {0, 0, 0, kPosition};
    const std::array<int32_t, 7> params_host = {
        kPosition, kPosition + tokens, kPosition + tokens, 0, 0, 0, 0};

    litert::nvidia::quant_test::Graph graph;
    auto& k_cache =
        graph.Input("k_cache", kLiteRtElementTypeInt8,
                    {1, kHeads, kSeq, kDepth}, kKeyScale, 0);
    auto& v_cache =
        graph.Input("v_cache", kLiteRtElementTypeInt8,
                    {1, kHeads, kDepth, kSeq}, kValueScale, 0);
    auto& k_upd = graph.Input("k_update", kLiteRtElementTypeFloat32,
                              {1, kHeads, tokens, kDepth});
    auto& v_upd = graph.Input("v_update", kLiteRtElementTypeFloat32,
                              {1, kHeads, tokens, kDepth});
    auto& params =
        graph.Input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
    auto& k_start = graph.Input("k_start", kLiteRtElementTypeInt32, {4});
    auto& v_start = graph.Input("v_start", kLiteRtElementTypeInt32, {4});
    auto& q = graph.Input("q", kLiteRtElementTypeFloat32,
                          {1, kQueryHeads, tokens, kDepth});
    auto& mask = graph.Input("mask", kLiteRtElementTypeBool,
                             {1, 1, tokens, kSeq});

    auto& k_out = graph.Tensor("k_out", kLiteRtElementTypeInt8,
                               {1, kHeads, kSeq, kDepth}, kKeyScale, 0);
    auto& v_out = graph.Tensor("v_out", kLiteRtElementTypeInt8,
                               {1, kHeads, kDepth, kSeq}, kValueScale, 0);
    auto& context_out = graph.Tensor("context", kLiteRtElementTypeFloat32,
                                     {1, kQueryHeads, tokens, kDepth});
    graph.Output(k_out);
    graph.Output(v_out);
    graph.Output(context_out);

    graph.Composite(
        "odml.cache_update", [](flexbuffers::Builder*) {},
        {&k_upd, &v_upd, &params, &k_cache, &v_cache, &k_start, &v_start},
        {&k_out, &v_out});
    auto& sdpa_op = graph.Composite(
        "odml.sdpa_transposed",
        [](flexbuffers::Builder* attributes) {
          attributes->Int("k_ts_idx", 2);
          attributes->Int("v_ts_idx", 3);
          attributes->Float("scale_k", kKeyScale);
          attributes->Float("scale_v", kValueScale);
          attributes->Bool("from_cache_update", true);
          attributes->Bool("is_causal", true);
        },
        {&q, &k_out, &v_out, &mask, &params}, {&context_out});

    const litert::compiler::Op sdpa_view(LrtGetCompilerContext(), &sdpa_op);
    EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(sdpa_view));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(sdpa_view);
    EXPECT_STREQ(tracked.kind, litert::nvidia::kInt8CacheSdpaTrackedKind);
    EXPECT_EQ(tracked.reject_reason, nullptr);

    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    ASSERT_EQ(built->input_names.size(), 9u);
    ASSERT_EQ(built->output_names.size(), 3u);
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[0]), 0);
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[1]), 1);
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[2]), -1);

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    EXPECT_NE(layers.find("cuda_decode_attention"), std::string::npos)
        << layers;
    EXPECT_NE(layers.find("int8_cache_write"), std::string::npos) << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    const std::array<std::pair<const void*, size_t>, 9> host_inputs = {{
        {k_host.data(), k_host.size()},
        {v_host.data(), v_host.size()},
        {k_update.data(), k_update.size() * sizeof(float)},
        {v_update.data(), v_update.size() * sizeof(float)},
        {params_host.data(), sizeof(params_host)},
        {k_start_host.data(), sizeof(k_start_host)},
        {v_start_host.data(), sizeof(v_start_host)},
        {q_host.data(), q_host.size() * sizeof(float)},
        {mask_host.data(), mask_host.size()},
    }};
    std::array<void*, 9> device_inputs{};
    for (size_t i = 0; i < host_inputs.size(); ++i) {
      ASSERT_EQ(cudaMalloc(&device_inputs[i], host_inputs[i].second),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(device_inputs[i], host_inputs[i].first,
                           host_inputs[i].second, cudaMemcpyHostToDevice),
                cudaSuccess);
      if (engine->getTensorIOMode(built->input_names[i].c_str()) ==
          nvinfer1::TensorIOMode::kNONE) {
        continue;
      }
      ASSERT_TRUE(context->setTensorAddress(built->input_names[i].c_str(),
                                            device_inputs[i]))
          << built->input_names[i];
    }
    void* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_out, out_elements * sizeof(float)), cudaSuccess);
    // Both caches are written in place.
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_inputs[0]));
    ASSERT_TRUE(context->setTensorAddress(built->output_names[1].c_str(),
                                          device_inputs[1]));
    ASSERT_TRUE(
        context->setTensorAddress(built->output_names[2].c_str(), d_out));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> actual(out_elements);
    std::vector<int8_t> k_after(cache_elements), v_after(cache_elements);
    ASSERT_EQ(cudaMemcpy(actual.data(), d_out, out_elements * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(k_after.data(), device_inputs[0], cache_elements,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(v_after.data(), device_inputs[1], cache_elements,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(d_out), cudaSuccess);
    for (void* pointer : device_inputs) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }

    // Exact cache write-back at [kPosition, kPosition + tokens).
    size_t wrong_levels = 0;
    for (int h = 0; h < kHeads; ++h) {
      for (int j = 0; j < kSeq; ++j) {
        const bool fresh = j >= kPosition && j < kPosition + tokens;
        for (int d = 0; d < kDepth; ++d) {
          const size_t row = (static_cast<size_t>(h) * kSeq + j) * kDepth + d;
          const size_t column =
              (static_cast<size_t>(h) * kDepth + d) * kSeq + j;
          const size_t update =
              (static_cast<size_t>(h) * tokens + j - kPosition) * kDepth + d;
          wrong_levels +=
              k_after[row] != (fresh ? k_levels[update] : k_host[row]);
          wrong_levels +=
              v_after[column] != (fresh ? v_levels[update] : v_host[column]);
        }
      }
    }
    EXPECT_EQ(wrong_levels, 0u);

    // Count non-finite outputs before any std::max error reduction (std::max
    // silently drops NaN).
    size_t nonfinite = 0;
    for (const float value : actual) {
      if (!std::isfinite(value)) {
        ++nonfinite;
      }
    }
    EXPECT_EQ(nonfinite, 0u);

    // FP64 host reference over the updated caches: masked softmax, weighted
    // sum (for an all-false mask, all scores equal kFill, giving the uniform
    // mean over all kSeq slots).
    float max_error = 0.0f;
    std::vector<double> scores_host(kSeq);
    const int rows = kGroup * tokens;
    for (int h = 0; h < kHeads; ++h) {
      for (int r = 0; r < rows; ++r) {
        const int t = r % tokens;
        if (tokens > 1 && r % 7 != 0 && t != tokens - 1) {
          continue;
        }
        const int g = r / tokens;
        const int qh = h * kGroup + g;
        const uint8_t* mask_row =
            mask_host.data() + static_cast<size_t>(t) * kSeq;
        const size_t q_offset =
            (static_cast<size_t>(qh) * tokens + t) * kDepth;
        const float* q_row = q_host.data() + q_offset;
        double max_score = -INFINITY;
        for (int j = 0; j < kSeq; ++j) {
          double score = kFill;
          if (mask_row[j]) {
            const int8_t* key =
                k_after.data() + (static_cast<size_t>(h) * kSeq + j) * kDepth;
            score = 0.0;
            for (int d = 0; d < kDepth; ++d) {
              score += static_cast<double>(q_row[d]) * key[d] * kKeyScale;
            }
          }
          scores_host[j] = score;
          max_score = std::max(max_score, score);
        }
        double sum = 0.0;
        for (int j = 0; j < kSeq; ++j) {
          scores_host[j] = std::exp(scores_host[j] - max_score);
          sum += scores_host[j];
        }
        for (int d = 0; d < kDepth; ++d) {
          const int8_t* value =
              v_after.data() + (static_cast<size_t>(h) * kDepth + d) * kSeq;
          double expected = 0.0;
          for (int j = 0; j < kSeq; ++j) {
            expected += scores_host[j] / sum * value[j] * kValueScale;
          }
          max_error = std::max(
              max_error,
              std::abs(actual[q_offset + d] - static_cast<float>(expected)));
        }
      }
    }
    EXPECT_LT(max_error, 0.03f);
  }
}

TEST(TensorRtGraphBuilderTest, Int8CacheSdpaVerifySharedTokens) {
  // The verify step of a model with INT8 caches: odml.cache_update writes five
  // tokens' float keys and values into per-tensor INT8 caches, and
  // odml.sdpa_transposed attends over them with five tokens of eight query
  // heads per KV head, 40 rows a KV head. The rows are one launch of the CUDA
  // attention plugin for all the KV heads (`row_tokens`), which reads each
  // quantized cache once, where the decode step's eight rows run the INT8
  // decode kernel. A token whose mask row is all false (the padding of a
  // short verify pass) gets the average of all the values from the kernel
  // itself: no blind-row layers are built for it. Caches whose zero points
  // are not zero are inputs of the graph, which the composite reads as they
  // are: the cache update's lowering takes symmetric caches alone. With
  // LITERT_NVIDIA_TENSORRT_FUSE_ATTENTION_TOKENS=0 the composite is left to
  // its decomposition, and with LITERT_NVIDIA_TENSORRT_GENERAL_ATTENTION=1
  // the general plugin keeps it.
  constexpr int kHeads = 4;
  constexpr int kGroup = 8;
  constexpr int kQueryHeads = kHeads * kGroup;
  constexpr int kDepth = 512;
  constexpr int kTokens = 5;
  constexpr float kKeyScale = 0.002f;
  constexpr float kValueScale = 0.02f;
  constexpr double kFill = -10000.0;

  // The graph of `tokens` tokens over caches of `seq` keys: the caches an
  // odml.cache_update writes (`cache_update`), or caches that are inputs of
  // the graph.
  struct Block {
    litert::nvidia::quant_test::Graph graph;
    LiteRtOpT* sdpa = nullptr;
  };
  const auto make_block = [&](int seq, int tokens, int mask_rows, int k_zero,
                              int v_zero, bool cache_update, Block* block) {
    auto& graph = block->graph;
    if (!cache_update) {
      auto& k_cache = graph.Input("k_cache", kLiteRtElementTypeInt8,
                                  {1, kHeads, seq, kDepth}, kKeyScale, k_zero);
      auto& v_cache =
          graph.Input("v_cache", kLiteRtElementTypeInt8,
                      {1, kHeads, kDepth, seq}, kValueScale, v_zero);
      auto& params =
          graph.Input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
      auto& q = graph.Input("q", kLiteRtElementTypeFloat32,
                            {1, kQueryHeads, tokens, kDepth});
      auto& mask =
          graph.Input("mask", kLiteRtElementTypeBool, {1, 1, mask_rows, seq});
      auto& context_out = graph.Tensor("context", kLiteRtElementTypeFloat32,
                                       {1, kQueryHeads, tokens, kDepth});
      graph.Output(context_out);
      block->sdpa = &graph.Composite("odml.sdpa_transposed",
                                     [](flexbuffers::Builder* attributes) {
                                       attributes->Int("k_ts_idx", 2);
                                       attributes->Int("v_ts_idx", 3);
                                       attributes->Bool("is_causal", true);
                                     },
                                     {&q, &k_cache, &v_cache, &mask, &params},
                                     {&context_out});
      return;
    }
    auto& k_cache = graph.Input("k_cache", kLiteRtElementTypeInt8,
                                {1, kHeads, seq, kDepth}, kKeyScale, k_zero);
    auto& v_cache = graph.Input("v_cache", kLiteRtElementTypeInt8,
                                {1, kHeads, kDepth, seq}, kValueScale, v_zero);
    auto& k_upd = graph.Input("k_update", kLiteRtElementTypeFloat32,
                              {1, kHeads, tokens, kDepth});
    auto& v_upd = graph.Input("v_update", kLiteRtElementTypeFloat32,
                              {1, kHeads, tokens, kDepth});
    auto& params = graph.Input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
    auto& k_start = graph.Input("k_start", kLiteRtElementTypeInt32, {4});
    auto& v_start = graph.Input("v_start", kLiteRtElementTypeInt32, {4});
    auto& q = graph.Input("q", kLiteRtElementTypeFloat32,
                          {1, kQueryHeads, tokens, kDepth});
    auto& mask =
        graph.Input("mask", kLiteRtElementTypeBool, {1, 1, mask_rows, seq});
    auto& k_out = graph.Tensor("k_out", kLiteRtElementTypeInt8,
                               {1, kHeads, seq, kDepth}, kKeyScale, k_zero);
    auto& v_out = graph.Tensor("v_out", kLiteRtElementTypeInt8,
                               {1, kHeads, kDepth, seq}, kValueScale, v_zero);
    auto& context_out = graph.Tensor("context", kLiteRtElementTypeFloat32,
                                     {1, kQueryHeads, tokens, kDepth});
    graph.Output(k_out);
    graph.Output(v_out);
    graph.Output(context_out);
    graph.Composite(
        "odml.cache_update", [](flexbuffers::Builder*) {},
        {&k_upd, &v_upd, &params, &k_cache, &v_cache, &k_start, &v_start},
        {&k_out, &v_out});
    block->sdpa =
        &graph.Composite("odml.sdpa_transposed",
                         [&](flexbuffers::Builder* attributes) {
                           attributes->Int("k_ts_idx", 2);
                           attributes->Int("v_ts_idx", 3);
                           attributes->Float("scale_k", kKeyScale);
                           attributes->Float("scale_v", kValueScale);
                           attributes->Bool("from_cache_update", true);
                           attributes->Bool("is_causal", true);
                         },
                         {&q, &k_out, &v_out, &mask, &params}, {&context_out});
  };
  const auto view = [](Block& block) {
    return litert::compiler::Op(LrtGetCompilerContext(), block.sdpa);
  };
  const auto build = [](Block& block) {
    return litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &block.graph.Get()));
  };
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  // The engine's layers, as JSON.
  const auto layers_of = [](nvinfer1::ICudaEngine& engine) {
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine.createEngineInspector());
    return inspector == nullptr ? std::string()
                                : std::string(inspector->getEngineInformation(
                                      nvinfer1::LayerInformationFormat::kJSON));
  };
  // How often the layers name a launch of the CUDA attention plugin.
  const auto launch_names = [](const std::string& layers) {
    int names = 0;
    for (size_t at = layers.find("\"cuda_decode_attention");
         at != std::string::npos;
         at = layers.find("\"cuda_decode_attention", at + 1)) {
      ++names;
    }
    return names;
  };

  // The names of one launch: the decode step's, a token of the eight query
  // heads, which is one launch of the INT8 decode kernel.
  int names_per_launch = 0;
  {
    Block block;
    make_block(/*seq=*/320, /*tokens=*/1, /*mask_rows=*/1, 0, 0,
               /*cache_update=*/true, &block);
    EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(view(block)));
    auto built = build(block);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    const std::string layers = layers_of(*engine);
    names_per_launch = launch_names(layers);
    ASSERT_GT(names_per_launch, 0) << layers;
    // The decode kernel's rows that see no key are guarded in the graph
    // (blind_row_ layers). Whether the engine's layer information names them
    // is recorded: where it does, their absence from the verify step's
    // engines below is what the lowering did, not what the information
    // leaves out.
    RecordProperty("decode_engine_names_blind_row_layers",
                   layers.find("blind_row_") != std::string::npos ? 1 : 0);
  }

  enum class Mask {
    kCausal,      // token t sees the keys up to its own
    kPaddedTail,  // the same, but tokens 3 and 4 see no key
    kAllBlind,    // no token sees a key
    kBroadcast,   // one mask row for all the tokens: the keys up to the last
  };
  struct Case {
    int seq;
    // The slot of the step's first token, whose keys the cache update writes
    // (they are the caches' own without one): not at a key tile's boundary,
    // and the tokens cross one of the longer cache's.
    int position;
    Mask mask;
    int k_zero;
    int v_zero;
    // The caches are an odml.cache_update's; else inputs of the graph.
    bool cache_update;
  };
  const Case cases[] = {
      {320, 131, Mask::kCausal, 0, 0, true},
      {4096, 2045, Mask::kCausal, 0, 0, true},
      {320, 131, Mask::kPaddedTail, 0, 0, true},
      {4096, 2045, Mask::kPaddedTail, 0, 0, true},
      {320, 131, Mask::kAllBlind, 0, 0, true},
      {4096, 2045, Mask::kBroadcast, 0, 0, true},
      {320, 131, Mask::kCausal, 0, 0, false},
      {320, 131, Mask::kCausal, -17, 29, false},
      {4096, 2045, Mask::kPaddedTail, -17, 29, false},
  };
  int case_index = 0;
  for (const Case& test_case : cases) {
    const int seq = test_case.seq;
    const int position = test_case.position;
    const int k_zero = test_case.k_zero;
    const int v_zero = test_case.v_zero;
    const bool cache_update = test_case.cache_update;
    const int mask_rows = test_case.mask == Mask::kBroadcast ? 1 : kTokens;
    const bool blind_rows = test_case.mask == Mask::kPaddedTail ||
                            test_case.mask == Mask::kAllBlind;
    SCOPED_TRACE(::testing::Message()
                 << "seq=" << seq << " position=" << position << " mask="
                 << static_cast<int>(test_case.mask) << " k_zero=" << k_zero
                 << " v_zero=" << v_zero << " cache_update=" << cache_update);
    uint32_t state = 2463534242u + 7919u * static_cast<uint32_t>(++case_index);
    const auto next = [&]() -> uint32_t {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return state;
    };
    const auto next_level = [&]() -> int8_t {
      return static_cast<int8_t>(static_cast<int>(next() % 255) - 127);
    };
    // Values strongly positive where a row sees no key, so that its average
    // of all values (about 1.6 less the zero point's term) is far from a
    // broken zero output.
    const auto next_v_level = [&]() -> int8_t {
      return blind_rows
                 ? static_cast<int8_t>(40 + static_cast<int>(next() % 80))
                 : next_level();
    };

    const size_t cache_elements = static_cast<size_t>(kHeads) * seq * kDepth;
    std::vector<int8_t> k_host(cache_elements), v_host(cache_elements);
    for (auto& value : k_host) value = next_level();
    for (auto& value : v_host) value = next_v_level();

    // Updates on the quantization grid, so the caches hold them exactly.
    const size_t update_elements =
        static_cast<size_t>(kHeads) * kTokens * kDepth;
    std::vector<int8_t> k_levels(update_elements), v_levels(update_elements);
    std::vector<float> k_update(update_elements), v_update(update_elements);
    for (size_t i = 0; i < update_elements; ++i) {
      k_levels[i] = next_level();
      v_levels[i] = next_v_level();
      k_update[i] = (k_levels[i] - k_zero) * kKeyScale;
      v_update[i] = (v_levels[i] - v_zero) * kValueScale;
    }

    // Queries the BF16 activations hold exactly: [1, kQueryHeads, tokens, D].
    const size_t out_elements =
        static_cast<size_t>(kQueryHeads) * kTokens * kDepth;
    std::vector<float> q_host(out_elements);
    for (auto& value : q_host) {
      value = Bf16ToFloat(FloatToBf16(
          (static_cast<float>(next() >> 8) / 8388608.0f - 1.0f) * 0.5f));
    }

    std::vector<uint8_t> mask_host(static_cast<size_t>(mask_rows) * seq, 0);
    for (int t = 0; t < mask_rows; ++t) {
      if (test_case.mask == Mask::kAllBlind ||
          (test_case.mask == Mask::kPaddedTail && t >= 3)) {
        continue;
      }
      const int last = test_case.mask == Mask::kBroadcast
                           ? position + kTokens - 1
                           : position + t;
      for (int j = 0; j <= last; ++j) {
        mask_host[static_cast<size_t>(t) * seq + j] = 1;
      }
    }

    const std::array<int32_t, 4> k_start_host = {0, 0, position, 0};
    const std::array<int32_t, 4> v_start_host = {0, 0, 0, position};
    const std::array<int32_t, 7> params_host = {
        position, position + kTokens, position + kTokens, 0, 0, 0, 0};

    Block block;
    make_block(seq, kTokens, mask_rows, k_zero, v_zero, cache_update, &block);
    const litert::compiler::Op sdpa_view = view(block);
    EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(sdpa_view));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(sdpa_view);
    EXPECT_STREQ(tracked.kind, litert::nvidia::kInt8CacheSdpaTrackedKind);
    EXPECT_EQ(tracked.reject_reason, nullptr);

    auto built = build(block);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    // The graph's inputs in their order; the caches are the first two.
    std::vector<std::pair<const void*, size_t>> host_inputs = {
        {k_host.data(), k_host.size()},
        {v_host.data(), v_host.size()},
    };
    if (cache_update) {
      host_inputs.push_back({k_update.data(), k_update.size() * sizeof(float)});
      host_inputs.push_back({v_update.data(), v_update.size() * sizeof(float)});
      host_inputs.push_back({params_host.data(), sizeof(params_host)});
      host_inputs.push_back({k_start_host.data(), sizeof(k_start_host)});
      host_inputs.push_back({v_start_host.data(), sizeof(v_start_host)});
    } else {
      host_inputs.push_back({params_host.data(), sizeof(params_host)});
    }
    host_inputs.push_back({q_host.data(), q_host.size() * sizeof(float)});
    host_inputs.push_back({mask_host.data(), mask_host.size()});
    ASSERT_EQ(built->input_names.size(), host_inputs.size());
    ASSERT_EQ(built->output_names.size(), cache_update ? 3u : 1u);
    if (cache_update) {
      EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[0]), 0);
      EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[1]), 1);
      EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[2]), -1);
    }
    const std::string& context_name = built->output_names.back();

    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    const std::string layers = layers_of(*engine);
    // One launch for the 40 rows of every KV head, the cache update's
    // writes, and no guard of the rows that see no key.
    EXPECT_EQ(launch_names(layers), names_per_launch) << layers;
    EXPECT_EQ(layers.find("int8_cache_write") != std::string::npos,
              cache_update)
        << layers;
    EXPECT_EQ(layers.find("blind_row_"), std::string::npos) << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    std::vector<void*> device_inputs(host_inputs.size(), nullptr);
    for (size_t i = 0; i < host_inputs.size(); ++i) {
      ASSERT_EQ(cudaMalloc(&device_inputs[i], host_inputs[i].second),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(device_inputs[i], host_inputs[i].first,
                           host_inputs[i].second, cudaMemcpyHostToDevice),
                cudaSuccess);
      // The INT8 lowering does not read the composites' params.
      if (engine->getTensorIOMode(built->input_names[i].c_str()) ==
          nvinfer1::TensorIOMode::kNONE) {
        continue;
      }
      ASSERT_TRUE(context->setTensorAddress(built->input_names[i].c_str(),
                                            device_inputs[i]))
          << built->input_names[i];
    }
    void* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_out, out_elements * sizeof(float)), cudaSuccess);
    if (cache_update) {
      // Both caches are written in place.
      ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                            device_inputs[0]));
      ASSERT_TRUE(context->setTensorAddress(built->output_names[1].c_str(),
                                            device_inputs[1]));
    }
    ASSERT_TRUE(context->setTensorAddress(context_name.c_str(), d_out));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> actual(out_elements);
    std::vector<int8_t> k_after(cache_elements), v_after(cache_elements);
    ASSERT_EQ(cudaMemcpy(actual.data(), d_out, out_elements * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(k_after.data(), device_inputs[0], cache_elements,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(v_after.data(), device_inputs[1], cache_elements,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(d_out), cudaSuccess);
    for (void* pointer : device_inputs) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }

    // Exact cache write-back at [position, position + kTokens); the caches
    // a graph only reads are as they were.
    size_t wrong_levels = 0;
    for (int h = 0; h < kHeads; ++h) {
      for (int j = 0; j < seq; ++j) {
        const bool fresh =
            cache_update && j >= position && j < position + kTokens;
        for (int d = 0; d < kDepth; ++d) {
          const size_t row = (static_cast<size_t>(h) * seq + j) * kDepth + d;
          const size_t column = (static_cast<size_t>(h) * kDepth + d) * seq + j;
          const size_t update =
              (static_cast<size_t>(h) * kTokens + j - position) * kDepth + d;
          wrong_levels +=
              k_after[row] != (fresh ? k_levels[update] : k_host[row]);
          wrong_levels +=
              v_after[column] != (fresh ? v_levels[update] : v_host[column]);
        }
      }
    }
    EXPECT_EQ(wrong_levels, 0u);

    // Count non-finite outputs before any std::max error reduction (std::max
    // silently drops NaN).
    size_t nonfinite = 0;
    for (const float value : actual) {
      if (!std::isfinite(value)) {
        ++nonfinite;
      }
    }
    EXPECT_EQ(nonfinite, 0u);

    // FP64 host reference over the caches as the engine left them (updated
    // or only read), for every row: masked
    // softmax, weighted sum. For an all-false mask row every score is kFill,
    // which gives the uniform mean over all `seq` slots.
    float max_error = 0.0f;
    float max_blind_error = 0.0f;
    std::vector<double> scores_host(seq);
    const int rows = kGroup * kTokens;
    for (int h = 0; h < kHeads; ++h) {
      for (int r = 0; r < rows; ++r) {
        const int t = r % kTokens;
        const int g = r / kTokens;
        const int qh = h * kGroup + g;
        const uint8_t* mask_row =
            mask_host.data() + static_cast<size_t>(t % mask_rows) * seq;
        const size_t q_offset =
            (static_cast<size_t>(qh) * kTokens + t) * kDepth;
        const float* q_row = q_host.data() + q_offset;
        double max_score = -INFINITY;
        bool sees_a_key = false;
        for (int j = 0; j < seq; ++j) {
          double score = kFill;
          if (mask_row[j]) {
            sees_a_key = true;
            const int8_t* key =
                k_after.data() + (static_cast<size_t>(h) * seq + j) * kDepth;
            score = 0.0;
            for (int d = 0; d < kDepth; ++d) {
              score += static_cast<double>(q_row[d]) * (key[d] - k_zero);
            }
            score *= kKeyScale;
          }
          scores_host[j] = score;
          max_score = std::max(max_score, score);
        }
        double sum = 0.0;
        for (int j = 0; j < seq; ++j) {
          scores_host[j] = std::exp(scores_host[j] - max_score);
          sum += scores_host[j];
        }
        for (int d = 0; d < kDepth; ++d) {
          const int8_t* value =
              v_after.data() + (static_cast<size_t>(h) * kDepth + d) * seq;
          double expected = 0.0;
          for (int j = 0; j < seq; ++j) {
            expected += scores_host[j] / sum * (value[j] - v_zero);
          }
          expected *= kValueScale;
          const float error =
              std::abs(actual[q_offset + d] - static_cast<float>(expected));
          max_error = std::max(max_error, error);
          if (!sees_a_key) {
            max_blind_error = std::max(max_blind_error, error);
            // The average is far from zero.
            EXPECT_GT(std::abs(expected), 0.5) << "h=" << h << " r=" << r;
          }
        }
      }
    }
    EXPECT_LT(max_error, 0.03f);
    EXPECT_LT(max_blind_error, 0.03f);
  }

  // LITERT_NVIDIA_TENSORRT_FUSE_ATTENTION_TOKENS=0 leaves the verify step's
  // composite to its decomposition (the same binary measures the kernel
  // against it); the decode step's is still taken.
  {
    const ScopedTestEnv fuse_tokens_env(
        "LITERT_NVIDIA_TENSORRT_FUSE_ATTENTION_TOKENS", "0");
    Block block;
    make_block(/*seq=*/320, kTokens, /*mask_rows=*/kTokens, 0, 0,
               /*cache_update=*/true, &block);
    const litert::compiler::Op sdpa_view = view(block);
    EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(sdpa_view));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(sdpa_view);
    EXPECT_STREQ(tracked.kind, litert::nvidia::kInt8CacheSdpaTrackedKind);
    EXPECT_STREQ(tracked.reject_reason, litert::nvidia::kInt8CacheSdpaMode);
    Block decode;
    make_block(/*seq=*/320, /*tokens=*/1, /*mask_rows=*/1, 0, 0,
               /*cache_update=*/true, &decode);
    EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(view(decode)));
    EXPECT_EQ(
        litert::nvidia::DescribeTrackedTensorRtOp(view(decode)).reject_reason,
        nullptr);
  }

  // LITERT_NVIDIA_TENSORRT_GENERAL_ATTENTION=1: the general plugin keeps the
  // composite, in the partition and in the lowering alike.
  {
    const ScopedTestEnv general_env("LITERT_NVIDIA_TENSORRT_GENERAL_ATTENTION",
                                    "1");
    Block block;
    make_block(/*seq=*/320, kTokens, /*mask_rows=*/kTokens, 0, 0,
               /*cache_update=*/true, &block);
    const litert::compiler::Op sdpa_view = view(block);
    EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(sdpa_view));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(sdpa_view);
    EXPECT_STREQ(tracked.kind, litert::nvidia::kInt8CacheSdpaTrackedKind);
    EXPECT_EQ(tracked.reject_reason, nullptr);
    auto built = build(block);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    const std::string layers = layers_of(*engine);
    EXPECT_NE(layers.find("cuda_general_attention"), std::string::npos)
        << layers;
    EXPECT_EQ(layers.find("cuda_decode_attention"), std::string::npos)
        << layers;
  }
}

TEST(TensorRtGraphBuilderTest, BitwiseXorOfAnyInt32) {
  // Qwen 4's n-gram hash XORs token products: BITWISE_XOR of int32 tensors,
  // which TensorRT computes bit by bit, over values of every sign and size.
  constexpr int kCount = 64;
  std::vector<int32_t> a(kCount), b(kCount);
  uint32_t state = 12345u;
  for (int i = 0; i < kCount; ++i) {
    state = state * 1664525u + 1013904223u;
    a[i] = static_cast<int32_t>(state);
    state = state * 1664525u + 1013904223u;
    b[i] = static_cast<int32_t>(state >> (i % 32));
  }
  a[0] = INT32_MIN;
  b[0] = -1;
  a[1] = INT32_MAX;
  b[1] = INT32_MIN;
  a[2] = 0;
  b[2] = -7;
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  const auto tensor = [&](const char* name) -> LiteRtTensorT& {
    auto& t = graph.EmplaceTensor();
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1, kCount}));
    t.SetName(name);
    return t;
  };
  auto& lhs = tensor("lhs");
  auto& rhs = tensor("rhs");
  auto& out = tensor("xor");
  graph.Inputs().push_back(&lhs);
  graph.Inputs().push_back(&rhs);
  graph.Outputs().push_back(&out);
  auto& op = graph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflBitwiseXor);
  litert::internal::AttachInput(&lhs, op);
  litert::internal::AttachInput(&rhs, op);
  litert::internal::AttachOutput(&out, op);
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  std::array<void*, 3> device{};
  for (auto*& pointer : device) {
    ASSERT_EQ(cudaMalloc(&pointer, kCount * sizeof(int32_t)), cudaSuccess);
  }
  ASSERT_EQ(cudaMemcpy(device[0], a.data(), kCount * 4, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device[1], b.data(), kCount * 4, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[0].c_str(), device[0]));
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[1].c_str(), device[1]));
  ASSERT_TRUE(
      context->setTensorAddress(built->output_names[0].c_str(), device[2]));
  ASSERT_TRUE(context->enqueueV3(nullptr));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<int32_t> got(kCount);
  ASSERT_EQ(
      cudaMemcpy(got.data(), device[2], kCount * 4, cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (int i = 0; i < kCount; ++i) {
    EXPECT_EQ(got[i], a[i] ^ b[i]) << i << ": " << a[i] << " ^ " << b[i];
  }
  for (void* pointer : device) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
}

TEST(TensorRtGraphBuilderTest, SdpaTransposedRowsOfAFewTokens) {
  // odml.sdpa_transposed with several query heads per KV head over the caches
  // an odml.cache_update writes in place (Gemma 4 26B's global layers: 16
  // query heads on 2 KV heads of depth 512). Up to 16 rows per KV head are one
  // launch of the CUDA attention plugin; fewer than 16 (one token) are a
  // launch of tokens on the tensor-core kernel unless
  // LITERT_NVIDIA_TENSORRT_GLOBAL_DECODE_TOKENS=0 keeps the decode kernel's.
  // More rows of a few tokens (the verify
  // step's five) are one launch too, which reads each cache once for all of
  // them. With LITERT_NVIDIA_TENSORRT_FUSE_ATTENTION_TOKENS=0 they run in
  // chunks of 16 rows as before: the full chunks as one launch, a last partial
  // chunk as a launch of its own. The result matches an FP32 host reference
  // either way. The same without a mask: ML Drift's form with the params
  // tensor alone and is_causal, whose mask the lowering builds from the
  // params (MaskFromSdpaParams). In a ring
  // buffer (is_ring_buffer, the sliding-window layers) the rows start two
  // slots before the end of the ring, so three tokens and more wrap around to
  // its first slots: the write must wrap too, which the native linear cache
  // update cannot do.
  constexpr int kKvHeads = 2;
  constexpr int kGroup = 8;
  constexpr int kDepth = 512;
  constexpr int kSeq = 600;
  struct Case {
    int tokens;
    int launches;
    int chunked_launches;  // with the tokens in chunks of 16 rows
  };
  // How often the engine's layer list names one launch (the first case's).
  int names_per_launch = 0;
  // The params tensor's causal mask takes linear positions, not a ring's.
  // Each form with both switches on (the default) and off (the plan before
  // them); the masked form also with one of them off.
  struct Form {
    bool from_params;
    bool ring;
    bool fuse_tokens;
    bool decode_tokens;
  };
  const Form forms[] = {
      {false, false, true, true},  {true, false, true, true},
      {false, true, true, true},   {false, false, false, false},
      {true, false, false, false}, {false, true, false, false},
      {false, false, true, false}, {false, false, false, true}};
  for (const auto& [from_params, ring, fuse_tokens, decode_tokens] : forms)
    for (const Case test_case : {Case{1, 1, 1}, Case{2, 1, 1}, Case{3, 1, 2},
                                 Case{4, 1, 1}, Case{5, 1, 2}}) {
      const ScopedTestEnv fuse_tokens_env(
          "LITERT_NVIDIA_TENSORRT_FUSE_ATTENTION_TOKENS",
          fuse_tokens ? nullptr : "0");
      const ScopedTestEnv decode_tokens_env(
          "LITERT_NVIDIA_TENSORRT_GLOBAL_DECODE_TOKENS",
          decode_tokens ? nullptr : "0");
      const int tokens = test_case.tokens;
      // The tokens' keys cross a 64-key tile of the tensor-core kernel; in a
      // ring they cross its end.
      const int position = ring ? kSeq - 2 : kSeq / 2 + 81;
      // The slot of token t.
      const auto slot = [&](int t) { return (position + t) % kSeq; };
      SCOPED_TRACE(::testing::Message()
                   << "tokens=" << tokens << " from_params=" << from_params
                   << " ring=" << ring << " fuse_tokens=" << fuse_tokens
                   << " decode_tokens=" << decode_tokens);
      uint32_t state = 4711u + tokens;
      const auto next = [&]() -> float {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f * 2.0f -
               1.0f;
      };
      const size_t cache_elements =
          static_cast<size_t>(kKvHeads) * kSeq * kDepth;
      std::vector<uint16_t> k_host(cache_elements), v_host(cache_elements);
      std::vector<float> k_ref(cache_elements), v_ref(cache_elements);
      for (size_t i = 0; i < cache_elements; ++i) {
        k_host[i] = Fp16Bits(next() * 0.5f);
        v_host[i] = Fp16Bits(next());
        k_ref[i] = Fp16ToFloat(k_host[i]);
        v_ref[i] = Fp16ToFloat(v_host[i]);
      }
      // The step's keys and values, [heads, tokens, depth] rows, written at
      // `position`.
      const size_t update_elements =
          static_cast<size_t>(kKvHeads) * tokens * kDepth;
      std::vector<uint16_t> k_update(update_elements),
          v_update(update_elements);
      for (size_t i = 0; i < update_elements; ++i) {
        k_update[i] = Fp16Bits(next() * 0.5f);
        v_update[i] = Fp16Bits(next());
      }
      for (int h = 0; h < kKvHeads; ++h) {
        for (int t = 0; t < tokens; ++t) {
          for (int d = 0; d < kDepth; ++d) {
            const size_t to =
                (static_cast<size_t>(h) * kSeq + slot(t)) * kDepth + d;
            const size_t from =
                (static_cast<size_t>(h) * tokens + t) * kDepth + d;
            k_ref[to] = Fp16ToFloat(k_update[from]);
            v_ref[to] = Fp16ToFloat(v_update[from]);
          }
        }
      }
      // q [1, query heads, tokens, depth]; token t sees the keys up to its own.
      const int query_heads = kKvHeads * kGroup;
      std::vector<uint16_t> q_host(static_cast<size_t>(query_heads) * tokens *
                                   kDepth);
      std::vector<float> q_ref(q_host.size());
      for (size_t i = 0; i < q_host.size(); ++i) {
        q_host[i] = Fp16Bits(next() * 0.25f);
        q_ref[i] = Fp16ToFloat(q_host[i]);
      }
      std::vector<uint8_t> mask_host(static_cast<size_t>(tokens) * kSeq);
      for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < kSeq; ++j) {
          // Token t sees the slots of the positions up to its own: in a
          // ring, every slot but those of the step's later tokens (the other
          // slots hold the positions a ring size earlier).
          bool visible = j <= position + t;
          if (ring) {
            visible = true;
            for (int later = t + 1; later < tokens; ++later) {
              if (j == slot(later)) visible = false;
            }
          }
          mask_host[static_cast<size_t>(t) * kSeq + j] =
              (visible && (from_params || j % 7 != 3)) ? 1 : 0;
        }
      }
      const float fill = -10000.0f;  // the composite's
      std::vector<float> expected(q_host.size(), 0.0f);
      std::vector<float> scores(kSeq);
      for (int head = 0; head < query_heads; ++head) {
        const int kv_head = head / kGroup;
        for (int t = 0; t < tokens; ++t) {
          const size_t row = (static_cast<size_t>(head) * tokens + t) * kDepth;
          float max_score = -INFINITY;
          for (int j = 0; j < kSeq; ++j) {
            const size_t key =
                (static_cast<size_t>(kv_head) * kSeq + j) * kDepth;
            float score = 0.0f;
            for (int d = 0; d < kDepth; ++d) {
              score += q_ref[row + d] * k_ref[key + d];
            }
            scores[j] =
                mask_host[static_cast<size_t>(t) * kSeq + j] ? score : fill;
            max_score = std::max(max_score, scores[j]);
          }
          float sum = 0.0f;
          for (int j = 0; j < kSeq; ++j) {
            scores[j] = std::exp(scores[j] - max_score);
            sum += scores[j];
          }
          for (int j = 0; j < kSeq; ++j) {
            const size_t key =
                (static_cast<size_t>(kv_head) * kSeq + j) * kDepth;
            const float p = scores[j] / sum;
            for (int d = 0; d < kDepth; ++d) {
              expected[row + d] += p * v_ref[key + d];
            }
          }
        }
      }

      LiteRtModelT model;
      auto& graph = model.EmplaceSubgraph();
      const auto input = [&](const char* name, LiteRtElementType type,
                             std::vector<int32_t> dims) -> LiteRtTensorT& {
        auto& tensor = graph.EmplaceTensor();
        tensor.SetType(MakeRankedTensorType(type, std::move(dims)));
        tensor.SetName(name);
        graph.Inputs().push_back(&tensor);
        return tensor;
      };
      const auto output = [&](const char* name,
                              std::vector<int32_t> dims) -> LiteRtTensorT& {
        auto& tensor = graph.EmplaceTensor();
        tensor.SetType(
            MakeRankedTensorType(kLiteRtElementTypeFloat16, std::move(dims)));
        tensor.SetName(name);
        graph.Outputs().push_back(&tensor);
        return tensor;
      };
      auto& k_cache = input("k_cache", kLiteRtElementTypeFloat16,
                            {1, kKvHeads, kSeq, kDepth});
      auto& v_cache = input("v_cache", kLiteRtElementTypeFloat16,
                            {1, kKvHeads, kDepth, kSeq});
      auto& k_upd = input("k_update", kLiteRtElementTypeFloat16,
                          {1, kKvHeads, tokens, kDepth});
      auto& v_upd = input("v_update", kLiteRtElementTypeFloat16,
                          {1, kKvHeads, tokens, kDepth});
      auto& k_start = input("k_start", kLiteRtElementTypeInt32, {4});
      auto& v_start = input("v_start", kLiteRtElementTypeInt32, {4});
      auto& q = input("q", kLiteRtElementTypeFloat16,
                      {1, query_heads, tokens, kDepth});
      LiteRtTensorT* mask = from_params ? nullptr
                                        : &input("mask", kLiteRtElementTypeBool,
                                                 {1, 1, tokens, kSeq});
      auto& params = input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
      auto& k_out = output("k_out", {1, kKvHeads, kSeq, kDepth});
      auto& v_out = output("v_out", {1, kKvHeads, kDepth, kSeq});
      auto& context_out = output("context", {1, query_heads, tokens, kDepth});
      const auto composite =
          [&](const char* name,
              flexbuffers::Builder* attributes) -> LiteRtOpT& {
        auto& op = graph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeShloComposite);
        tflite::StableHLOCompositeOptionsT composite_options;
        composite_options.name = name;
        if (attributes != nullptr) {
          composite_options.composite_attributes = attributes->GetBuffer();
        }
        tflite::BuiltinOptions2Union options;
        options.Set(std::move(composite_options));
        litert::internal::SetTflOptions2(op, std::move(options));
        return op;
      };
      flexbuffers::Builder attributes;
      const auto map = attributes.StartMap();
      attributes.Bool("is_ring_buffer", ring);
      attributes.Int("cache_size", kSeq);
      attributes.Int("head_size", kDepth);
      attributes.EndMap(map);
      attributes.Finish();
      auto& update = composite("odml.cache_update", &attributes);
      for (LiteRtTensorT* tensor :
           {&k_upd, &v_upd, &params, &k_cache, &v_cache, &k_start, &v_start}) {
        litert::internal::AttachInput(tensor, update);
      }
      litert::internal::AttachOutput(&k_out, update);
      litert::internal::AttachOutput(&v_out, update);
      flexbuffers::Builder causal;
      const auto causal_map = causal.StartMap();
      causal.Bool("is_causal", true);
      causal.EndMap(causal_map);
      causal.Finish();
      auto& sdpa =
          composite("odml.sdpa_transposed", from_params ? &causal : nullptr);
      std::vector<LiteRtTensorT*> sdpa_inputs = {&q, &k_out, &v_out};
      if (mask != nullptr) sdpa_inputs.push_back(mask);
      sdpa_inputs.push_back(&params);
      for (LiteRtTensorT* tensor : sdpa_inputs) {
        litert::internal::AttachInput(tensor, sdpa);
      }
      litert::internal::AttachOutput(&context_out, sdpa);

      auto built = litert::nvidia::BuildTensorRtEngine(
          litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      litert::nvidia::TensorRtLogger logger;
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      ASSERT_NE(runtime, nullptr);
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(built->engine.data(),
                                         built->engine.size()));
      ASSERT_NE(engine, nullptr);
      std::unique_ptr<nvinfer1::IEngineInspector> inspector(
          engine->createEngineInspector());
      ASSERT_NE(inspector, nullptr);
      // The plugin's launches, by their layers' names.
      const std::string layers = inspector->getEngineInformation(
          nvinfer1::LayerInformationFormat::kJSON);
      int names = 0;
      for (size_t at = layers.find("\"cuda_decode_attention");
           at != std::string::npos;
           at = layers.find("\"cuda_decode_attention", at + 1)) {
        ++names;
      }
      if (names_per_launch == 0) {
        names_per_launch = names;
      }
      ASSERT_GT(names_per_launch, 0) << layers;
      EXPECT_EQ(names, (fuse_tokens ? test_case.launches
                                    : test_case.chunked_launches) *
                           names_per_launch)
          << layers;
      ASSERT_EQ(built->input_names.size(), from_params ? 8u : 9u);
      ASSERT_EQ(built->output_names.size(), 3u);
      std::unique_ptr<nvinfer1::IExecutionContext> context(
          engine->createExecutionContext());
      ASSERT_NE(context, nullptr);

      const std::array<int32_t, 4> k_start_host = {0, 0, position, 0};
      const std::array<int32_t, 4> v_start_host = {0, 0, 0, position};
      // A ring step's params as the graph reduces them: the write slot, the
      // active length clamped to the ring, and the tokens to write.
      const std::array<int32_t, 7> params_host =
          ring
              ? std::array<int32_t, 7>{position, kSeq, kSeq, tokens, 0, 0, 0}
              : std::array<int32_t, 7>{
                    position, position + tokens, position + tokens, 0, 0, 0, 0};
      // The value cache buffer holds [B, H, S, D] (the engine's layout), and
      // the composite reads the value update as rows.
      std::vector<std::pair<const void*, size_t>> inputs = {
          {k_host.data(), cache_elements * 2},
          {v_host.data(), cache_elements * 2},
          {k_update.data(), update_elements * 2},
          {v_update.data(), update_elements * 2},
          {k_start_host.data(), sizeof(k_start_host)},
          {v_start_host.data(), sizeof(v_start_host)},
          {q_host.data(), q_host.size() * 2},
          {mask_host.data(), mask_host.size()},
          {params_host.data(), sizeof(params_host)},
      };
      if (from_params) inputs.erase(inputs.end() - 2);
      std::vector<void*> device(inputs.size(), nullptr);
      for (size_t i = 0; i < inputs.size(); ++i) {
        ASSERT_EQ(cudaMalloc(&device[i], inputs[i].second), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device[i], inputs[i].first, inputs[i].second,
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_TRUE(
            context->setTensorAddress(built->input_names[i].c_str(), device[i]))
            << built->input_names[i];
      }
      void* d_out = nullptr;
      ASSERT_EQ(cudaMalloc(&d_out, expected.size() * 2), cudaSuccess);
      // The caches are updated in place.
      ASSERT_TRUE(
          context->setTensorAddress(built->output_names[0].c_str(), device[0]));
      ASSERT_TRUE(
          context->setTensorAddress(built->output_names[1].c_str(), device[1]));
      ASSERT_TRUE(
          context->setTensorAddress(built->output_names[2].c_str(), d_out));
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_TRUE(context->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<uint16_t> actual(expected.size());
      ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      float max_error = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        max_error =
            std::max(max_error, std::abs(Fp16ToFloat(actual[i]) - expected[i]));
      }
      EXPECT_LT(max_error, 0.03f);
      // The caches hold the step's rows at their slots, the other slots as
      // they were (a wrapped write that lands elsewhere barely moves the
      // attention result over 600 slots, so the caches are checked as well).
      for (int cache = 0; cache < 2; ++cache) {
        std::vector<uint16_t> cache_actual(cache_elements);
        ASSERT_EQ(cudaMemcpy(cache_actual.data(), device[cache],
                             cache_elements * 2, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        const std::vector<float>& reference = cache == 0 ? k_ref : v_ref;
        size_t mismatches = 0;
        for (size_t i = 0; i < cache_elements; ++i) {
          if (Fp16ToFloat(cache_actual[i]) != reference[i]) ++mismatches;
        }
        EXPECT_EQ(mismatches, 0u) << (cache == 0 ? "key" : "value")
                                  << " cache elements";
      }
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
      EXPECT_EQ(cudaFree(d_out), cudaSuccess);
      for (void* pointer : device) {
        EXPECT_EQ(cudaFree(pointer), cudaSuccess);
      }
    }
}

TEST(TensorRtGraphBuilderTest, RuntimeBmmResultConcatenation) {
  // Gemma 4 prefill concatenates the runtime_bmm scores against the cache
  // with the scores against the current chunk (a plain FP16 batch matmul
  // result); the BF16 runtime_bmm result must be reconciled with it.
  constexpr int kHeads = 2;
  constexpr int kRows = 4;
  constexpr int kDepth = 8;
  constexpr int kSeq = 16;
  constexpr int kChunk = 4;
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& q = graph.EmplaceTensor();
  q.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                 {1, kHeads, kRows, kDepth}));
  q.SetName("q");
  graph.Inputs().push_back(&q);
  auto& cache = graph.EmplaceTensor();
  cache.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                     {1, kHeads, kSeq, kDepth}));
  cache.SetName("cache");
  graph.Inputs().push_back(&cache);
  auto& positions = graph.EmplaceTensor();
  positions.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  positions.SetName("positions");
  graph.Inputs().push_back(&positions);
  auto& chunk_scores = graph.EmplaceTensor();
  chunk_scores.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                            {1, kHeads, kRows, kChunk}));
  chunk_scores.SetName("chunk_scores");
  graph.Inputs().push_back(&chunk_scores);
  auto& cache_scores = graph.EmplaceTensor();
  cache_scores.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                            {1, kHeads, kRows, kSeq}));
  auto& output = graph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                      {1, kHeads, kRows, kSeq + kChunk}));
  output.SetName("scores");
  graph.Outputs().push_back(&output);
  auto& bmm = graph.EmplaceOp();
  bmm.SetOpCode(kLiteRtOpCodeShloComposite);
  {
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.runtime_bmm";
    tflite::BuiltinOptions2Union options;
    options.Set(std::move(composite));
    litert::internal::SetTflOptions2(bmm, std::move(options));
  }
  litert::internal::AttachInput(&q, bmm);
  litert::internal::AttachInput(&cache, bmm);
  litert::internal::AttachInput(&positions, bmm);
  litert::internal::AttachOutput(&cache_scores, bmm);
  auto& concat = graph.EmplaceOp();
  concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
  {
    tflite::ConcatenationOptionsT concatenation;
    concatenation.axis = 3;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(concatenation));
    litert::internal::SetTflOptions(concat, std::move(options));
  }
  litert::internal::AttachInput(&cache_scores, concat);
  litert::internal::AttachInput(&chunk_scores, concat);
  litert::internal::AttachOutput(&output, concat);

  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  std::vector<uint16_t> q_host(kHeads * kRows * kDepth);
  std::vector<uint16_t> cache_host(kHeads * kSeq * kDepth);
  std::vector<uint16_t> chunk_host(kHeads * kRows * kChunk);
  for (size_t i = 0; i < q_host.size(); ++i) {
    q_host[i] = Fp16Bits(static_cast<float>((i % 5)) * 0.25f);
  }
  for (size_t i = 0; i < cache_host.size(); ++i) {
    cache_host[i] =
        Fp16Bits(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f);
  }
  for (size_t i = 0; i < chunk_host.size(); ++i) {
    chunk_host[i] = Fp16Bits(static_cast<float>(i) * 0.125f);
  }
  const int32_t position = 0;
  void* d_q = nullptr;
  void* d_cache = nullptr;
  void* d_positions = nullptr;
  void* d_chunk = nullptr;
  void* d_out = nullptr;
  const size_t out_elements = kHeads * kRows * (kSeq + kChunk);
  ASSERT_EQ(cudaMalloc(&d_q, q_host.size() * 2), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_cache, cache_host.size() * 2), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_positions, sizeof(position)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_chunk, chunk_host.size() * 2), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, out_elements * 2), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_q, q_host.data(), q_host.size() * 2, cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_cache, cache_host.data(), cache_host.size() * 2,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_positions, &position, sizeof(position),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_chunk, chunk_host.data(), chunk_host.size() * 2,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(built->input_names.size(), 4u);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_q));
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[1].c_str(), d_cache));
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[2].c_str(), d_positions));
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[3].c_str(), d_chunk));
  ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> actual(out_elements);
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out, out_elements * 2,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int h = 0; h < kHeads; ++h) {
    for (int r = 0; r < kRows; ++r) {
      for (int j = 0; j < kSeq + kChunk; ++j) {
        float expected = 0.0f;
        if (j < kSeq) {
          for (int d = 0; d < kDepth; ++d) {
            expected += Fp16ToFloat(q_host[(h * kRows + r) * kDepth + d]) *
                        Fp16ToFloat(cache_host[(h * kSeq + j) * kDepth + d]);
          }
        } else {
          expected =
              Fp16ToFloat(chunk_host[(h * kRows + r) * kChunk + j - kSeq]);
        }
        const float value =
            Fp16ToFloat(actual[(h * kRows + r) * (kSeq + kChunk) + j]);
        EXPECT_NEAR(value, expected, 0.05f + 0.01f * std::abs(expected))
            << "h=" << h << " r=" << r << " j=" << j;
      }
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  for (void* ptr : {d_out, d_chunk, d_positions, d_cache, d_q}) {
    EXPECT_EQ(cudaFree(ptr), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, MixedPrecisionBatchMatmul) {
  // In the BF16 activation mode an FP32 input becomes BF16 while FP16 inputs
  // stay FP16; a batch matmul over both must reconcile the operand types
  // (Gemma 4 prefill multiplies BF16 probabilities against FP16 chunk values).
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& lhs = graph.EmplaceTensor();
  lhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 4, 16}));
  lhs.SetName("lhs");
  graph.Inputs().push_back(&lhs);
  auto& rhs = graph.EmplaceTensor();
  rhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 2, 16, 8}));
  rhs.SetName("rhs");
  graph.Inputs().push_back(&rhs);
  auto& output = graph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 2, 4, 8}));
  output.SetName("output");
  graph.Outputs().push_back(&output);
  auto& op = graph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
  {
    tflite::BatchMatMulOptionsT matmul;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(matmul));
    litert::internal::SetTflOptions(op, std::move(options));
  }
  litert::internal::AttachInput(&lhs, op);
  litert::internal::AttachInput(&rhs, op);
  litert::internal::AttachOutput(&output, op);
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  std::vector<float> lhs_host(2 * 4 * 16);
  std::vector<uint16_t> rhs_host(2 * 16 * 8);
  for (size_t i = 0; i < lhs_host.size(); ++i) {
    lhs_host[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f;
  }
  for (size_t i = 0; i < rhs_host.size(); ++i) {
    rhs_host[i] =
        Fp16Bits(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f);
  }
  void* d_lhs = nullptr;
  void* d_rhs = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_lhs, lhs_host.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_rhs, rhs_host.size() * 2), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, 2 * 4 * 8 * 2), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_lhs, lhs_host.data(), lhs_host.size() * 4,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rhs, rhs_host.data(), rhs_host.size() * 2,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_lhs));
  ASSERT_TRUE(context->setTensorAddress(built->input_names[1].c_str(), d_rhs));
  ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> actual(2 * 4 * 8);
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * 2,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int b = 0; b < 2; ++b) {
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 8; ++c) {
        float expected = 0.0f;
        for (int k = 0; k < 16; ++k) {
          expected += lhs_host[(b * 4 + r) * 16 + k] *
                      Fp16ToFloat(rhs_host[(b * 16 + k) * 8 + c]);
        }
        EXPECT_NEAR(Fp16ToFloat(actual[(b * 4 + r) * 8 + c]), expected,
                    0.05f + 0.01f * std::abs(expected))
            << "b=" << b << " r=" << r << " c=" << c;
      }
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  EXPECT_EQ(cudaFree(d_rhs), cudaSuccess);
  EXPECT_EQ(cudaFree(d_lhs), cudaSuccess);
}

TEST(TensorRtGraphBuilderTest, BatchMatmulBroadcastsALowerRankOperand) {
  // The Gemma 4 vision pooler: [1, P, T] pooling weights, transposed, times
  // [P, C] patch features give [1, T, C]; the rank-2 operand broadcasts over
  // the other's leading dimension.
  constexpr int kPatches = 6;
  constexpr int kTokens = 4;
  constexpr int kChannels = 5;
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& lhs = graph.EmplaceTensor();
  lhs.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kPatches, kTokens}));
  lhs.SetName("lhs");
  graph.Inputs().push_back(&lhs);
  auto& rhs = graph.EmplaceTensor();
  rhs.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {kPatches, kChannels}));
  rhs.SetName("rhs");
  graph.Inputs().push_back(&rhs);
  auto& output = graph.EmplaceTensor();
  output.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTokens, kChannels}));
  output.SetName("output");
  graph.Outputs().push_back(&output);
  auto& op = graph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
  {
    tflite::BatchMatMulOptionsT matmul;
    matmul.adj_x = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(matmul));
    litert::internal::SetTflOptions(op, std::move(options));
  }
  litert::internal::AttachInput(&lhs, op);
  litert::internal::AttachInput(&rhs, op);
  litert::internal::AttachOutput(&output, op);
  ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(LrtGetCompilerContext(), &op)));
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  for (const auto& name :
       {built->input_names[0], built->input_names[1], built->output_names[0]}) {
    ASSERT_EQ(engine->getTensorDataType(name.c_str()),
              nvinfer1::DataType::kFLOAT)
        << name;
  }
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  // Multiples of 1/4 whose sums of products are exact in BF16 activations.
  std::vector<float> lhs_host(kPatches * kTokens);
  std::vector<float> rhs_host(kPatches * kChannels);
  for (size_t i = 0; i < lhs_host.size(); ++i) {
    lhs_host[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f;
  }
  for (size_t i = 0; i < rhs_host.size(); ++i) {
    rhs_host[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f;
  }
  std::vector<float> actual(kTokens * kChannels);
  void* d_lhs = nullptr;
  void* d_rhs = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_lhs, lhs_host.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_rhs, rhs_host.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, actual.size() * 4), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_lhs, lhs_host.data(), lhs_host.size() * 4,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rhs, rhs_host.data(), rhs_host.size() * 4,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_lhs));
  ASSERT_TRUE(context->setTensorAddress(built->input_names[1].c_str(), d_rhs));
  ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * 4,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int t = 0; t < kTokens; ++t) {
    for (int c = 0; c < kChannels; ++c) {
      float expected = 0.0f;
      for (int p = 0; p < kPatches; ++p) {
        expected += lhs_host[p * kTokens + t] * rhs_host[p * kChannels + c];
      }
      EXPECT_FLOAT_EQ(actual[t * kChannels + c], expected)
          << "t=" << t << " c=" << c;
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  EXPECT_EQ(cudaFree(d_rhs), cudaSuccess);
  EXPECT_EQ(cudaFree(d_lhs), cudaSuccess);
}

namespace {

using litert::nvidia::quant_test::Graph;

// Run a single-input, single-output engine. Refit only the weights that the
// optimizer kept, as dispatch does. BOOL tensors use one byte per element.
template <typename Input, typename Output>
void CheckPoolerEngine(const litert::nvidia::TensorRtBuildResult& built,
                       const std::vector<Input>& input,
                       nvinfer1::DataType output_type,
                       const std::vector<int32_t>& output_shape,
                       const std::vector<Output>& expected) {
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(built.engine.data(), built.engine.size()));
  ASSERT_NE(engine, nullptr);
  if (!built.refit_weights.empty()) {
    std::unique_ptr<nvinfer1::IRefitter> refitter(
        nvinfer1::createInferRefitter(*engine, logger));
    ASSERT_NE(refitter, nullptr);
    const int count = refitter->getAllWeights(0, nullptr);
    ASSERT_GE(count, 0);
    std::vector<const char*> names(count);
    ASSERT_EQ(refitter->getAllWeights(count, names.data()), count);
    for (const auto& weight : built.refit_weights) {
      if (std::find(names.begin(), names.end(), weight.name) == names.end()) {
        continue;
      }
      ASSERT_TRUE(refitter->setNamedWeights(
          weight.name.c_str(),
          nvinfer1::Weights{static_cast<nvinfer1::DataType>(weight.data_type),
                            weight.data.data(),
                            static_cast<int64_t>(weight.count)}))
          << weight.name;
    }
    ASSERT_TRUE(refitter->refitCudaEngine());
  }
  ASSERT_EQ(built.input_names.size(), 1);
  ASSERT_EQ(built.output_names.size(), 1);
  const char* output = built.output_names[0].c_str();
  ASSERT_EQ(engine->getTensorDataType(output), output_type);
  const auto dims = engine->getTensorShape(output);
  ASSERT_EQ(dims.nbDims, output_shape.size());
  ASSERT_TRUE(std::equal(output_shape.begin(), output_shape.end(), dims.d));
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  void* in = nullptr;
  void* out = nullptr;
  const size_t in_bytes = input.size() * sizeof(Input);
  const size_t out_bytes = expected.size() * sizeof(Output);
  ASSERT_EQ(cudaMalloc(&in, in_bytes), cudaSuccess);
  std::unique_ptr<void, decltype(&cudaFree)> free_in(in, cudaFree);
  ASSERT_EQ(cudaMalloc(&out, out_bytes), cudaSuccess);
  std::unique_ptr<void, decltype(&cudaFree)> free_out(out, cudaFree);
  ASSERT_EQ(cudaMemcpy(in, input.data(), in_bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built.input_names[0].c_str(), in));
  ASSERT_TRUE(context->setTensorAddress(output, out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  EXPECT_TRUE(context->enqueueV3(stream));
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  std::vector<Output> actual(expected.size());
  ASSERT_EQ(cudaMemcpy(actual.data(), out, out_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(actual, expected);
}

// Unlike a table lookup, the pooler scales the one-hot by the reciprocal of
// the pooling area. Its depth varies with the number of patches.
LiteRtTensorT& PoolerWeights(Graph& graph, int32_t depth) {
  const auto f32 = kLiteRtElementTypeFloat32;
  const int32_t patches = 4 * depth;
  auto& ids = graph.Input("ids", kLiteRtElementTypeInt32, {1, patches});
  auto& classes = graph.Constant("depth", {depth});
  classes.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {}));
  const auto scalar = [&](const char* name,
                          const float* data) -> LiteRtTensorT& {
    auto& tensor = graph.Tensor(name, f32, {});
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(data, sizeof(float)));
    return tensor;
  };
  static constexpr float kOn = 1.0f;
  static constexpr float kScale = 0.25f;
  auto& one_hot = graph.Tensor("one_hot", f32, {1, patches, depth});
  auto& encode = graph.Op(kLiteRtOpCodeTflOneHot,
                          {&ids, &classes, &scalar("on", &kOn),
                           &graph.Zeros("off", f32, {}, sizeof(float))},
                          {&one_hot});
  tflite::OneHotOptionsT one_hot_options;
  one_hot_options.axis = -1;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(one_hot_options));
  litert::internal::SetTflOptions(encode, std::move(options));
  auto& weights = graph.Tensor("weights", f32, {1, patches, depth});
  auto& mul = graph.Op(kLiteRtOpCodeTflMul,
                       {&one_hot, &scalar("scale", &kScale)}, {&weights});
  tflite::BuiltinOptionsUnion mul_options;
  mul_options.Set(tflite::MulOptionsT{});
  litert::internal::SetTflOptions(mul, std::move(mul_options));
  return weights;
}

TEST(TensorRtGraphBuilderTest, PoolerOneHotDepthStaysInTheStrippedPlan) {
  ScopedTestEnv shared("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "1");
  Graph graph;
  graph.Output(PoolerWeights(graph, 2));
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  EXPECT_TRUE(built->is_stripped_plan);
  ASSERT_FALSE(built->refit_weights.empty());
  for (const auto& weight : built->refit_weights) {
    EXPECT_EQ(weight.name.find("one_hot_depth"), std::string::npos)
        << weight.name;
  }
  CheckPoolerEngine<int32_t, float>(*built, {0, 1, 1, 0, 0, 1, 0, 1},
                                    nvinfer1::DataType::kFLOAT, {1, 8, 2},
                                    {0.25f, 0, 0, 0.25f, 0, 0.25f, 0.25f, 0,
                                     0.25f, 0, 0, 0.25f, 0.25f, 0, 0, 0.25f});

  // The dispatch residency key includes every refit constant. Changing only
  // the patch budget must leave that list unchanged.
  Graph larger;
  larger.Output(PoolerWeights(larger, 4));
  auto other = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &larger.Get()));
  ASSERT_TRUE(other.HasValue()) << other.Error().Message();
  ASSERT_EQ(other->refit_weights.size(), built->refit_weights.size());
  for (size_t i = 0; i < built->refit_weights.size(); ++i) {
    const auto& a = built->refit_weights[i];
    const auto& b = other->refit_weights[i];
    SCOPED_TRACE(a.name);
    EXPECT_EQ(b.name, a.name);
    EXPECT_EQ(b.data_type, a.data_type);
    EXPECT_EQ(b.count, a.count);
    EXPECT_EQ(b.data, a.data);
  }
}

TEST(TensorRtGraphBuilderTest, CumsumAxisStaysInTheStrippedPlan) {
  ScopedTestEnv shared("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "1");
  Graph graph;
  auto& input = graph.Input("input", kLiteRtElementTypeFloat32, {2, 3});
  auto& output = graph.Tensor("output", kLiteRtElementTypeFloat32, {2, 3});
  auto& op = graph.Op(kLiteRtOpCodeTflCumsum,
                      {&input, &graph.Constant("axis", {-1})}, {&output});
  tflite::BuiltinOptionsUnion options;
  options.Set(tflite::CumsumOptionsT{});
  litert::internal::SetTflOptions(op, std::move(options));
  graph.Output(output);

  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  EXPECT_TRUE(built->is_stripped_plan);
  EXPECT_TRUE(built->refit_weights.empty());
  CheckPoolerEngine<float, float>(*built, {1, 2, 3, 4, 5, 6},
                                  nvinfer1::DataType::kFLOAT, {2, 3},
                                  {1, 3, 6, 4, 9, 15});
}

LiteRtOpT& PoolerReduceAny(Graph& graph, LiteRtTensorT& input,
                           std::vector<int32_t> axes, bool keep_dims,
                           LiteRtTensorT& output) {
  auto& op =
      graph.Op(kLiteRtOpCodeTflReduceAny,
               {&input, &graph.Constant("axes", std::move(axes))}, {&output});
  tflite::ReducerOptionsT reducer;
  reducer.keep_dims = keep_dims;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(reducer));
  litert::internal::SetTflOptions(op, std::move(options));
  return op;
}

TEST(TensorRtGraphBuilderTest, PoolerSignPreservesInt32) {
  Graph graph;
  auto& input = graph.Input("positions", kLiteRtElementTypeInt32, {1, 6});
  auto& output = graph.Tensor("signs", kLiteRtElementTypeInt32, {1, 6});
  graph.Op(kLiteRtOpCodeTflSign, {&input}, {&output});
  graph.Output(output);

  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  CheckPoolerEngine<int32_t, int32_t>(
      *built,
      {std::numeric_limits<int32_t>::min(), -1, 0, 1, 7,
       std::numeric_limits<int32_t>::max()},
      nvinfer1::DataType::kINT32, {1, 6}, {-1, -1, 0, 1, 1, 1});
}

TEST(TensorRtGraphBuilderTest, LogicalNotInvertsBoolValues) {
  Graph graph;
  auto& input = graph.Input("input", kLiteRtElementTypeBool, {2, 3});
  auto& output = graph.Tensor("output", kLiteRtElementTypeBool, {2, 3});
  graph.Op(kLiteRtOpCodeTflLogicalNot, {&input}, {&output});
  graph.Output(output);

  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  CheckPoolerEngine<uint8_t, uint8_t>(*built, {0, 1, 1, 1, 0, 0},
                                      nvinfer1::DataType::kBOOL, {2, 3},
                                      {1, 0, 0, 0, 1, 1});
}

TEST(TensorRtGraphBuilderTest, ReduceAnyPreservesRequestedAxesAndShape) {
  const std::vector<uint8_t> flags = {0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0};
  struct Case {
    std::vector<int32_t> axes;
    std::vector<int32_t> reduced;
    std::vector<int32_t> kept;
    std::vector<uint8_t> expected;
  };
  const Case cases[] = {
      {{-1}, {2, 3}, {2, 3, 1}, {0, 1, 0, 1, 1, 0}},
      {{1}, {2, 2}, {2, 1, 2}, {0, 1, 1, 1}},
      {{0, 2}, {3}, {1, 3, 1}, {1, 1, 0}},
      {{-2, 1}, {2, 2}, {2, 1, 2}, {0, 1, 1, 1}},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(testing::PrintToString(test.axes));
    for (bool keep_dims : {false, true}) {
      SCOPED_TRACE(keep_dims);
      Graph graph;
      const auto& shape = keep_dims ? test.kept : test.reduced;
      auto& input = graph.Input("input", kLiteRtElementTypeBool, {2, 3, 2});
      auto& output = graph.Tensor("output", kLiteRtElementTypeBool, shape);
      PoolerReduceAny(graph, input, test.axes, keep_dims, output);
      graph.Output(output);

      auto built = litert::nvidia::BuildTensorRtEngine(
          litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      CheckPoolerEngine(*built, flags, nvinfer1::DataType::kBOOL, shape,
                        test.expected);
    }
  }
}

TEST(TensorRtGraphBuilderTest, LogicalNotAndReduceAnyDeclineUnsupportedInputs) {
  Graph graph;
  const auto b = kLiteRtElementTypeBool;
  auto& input = graph.Input("input", b, {2, 3});
  auto& scalar = graph.Input("scalar", b, {});
  auto& constant = graph.Zeros("constant", b, {2, 3}, 6);
  auto& ints = graph.Input("ints", kLiteRtElementTypeInt32, {2, 3});
  const auto supported = [](LiteRtOpT& op) {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), &op));
  };
  const auto invert = [&](LiteRtTensorT& operand) {
    return supported(graph.Op(kLiteRtOpCodeTflLogicalNot, {&operand},
                              {&graph.Tensor("not", b, {2, 3})}));
  };
  const auto any = [&](LiteRtTensorT& operand, std::vector<int32_t> axes,
                       std::vector<int32_t> shape) {
    return supported(PoolerReduceAny(graph, operand, std::move(axes),
                                     /*keep_dims=*/false,
                                     graph.Tensor("any", b, std::move(shape))));
  };
  EXPECT_TRUE(invert(input));
  EXPECT_TRUE(any(input, {1}, {2}));
  EXPECT_FALSE(invert(scalar));
  EXPECT_FALSE(invert(constant));
  EXPECT_FALSE(invert(ints));
  EXPECT_FALSE(any(scalar, {0}, {}));
  EXPECT_FALSE(any(constant, {1}, {2}));
  EXPECT_FALSE(any(ints, {1}, {2}));
  EXPECT_FALSE(any(input, {}, {2, 3}));
  EXPECT_FALSE(any(input, {2}, {2}));
  EXPECT_FALSE(any(input, {-3}, {2}));
  EXPECT_FALSE(any(input, {0, 1}, {}));
  // A result of a higher rank than the operand, up to the highest rank that a
  // LiteRT layout holds.
  EXPECT_FALSE(any(input, {1}, {1, 1, 2}));
  EXPECT_FALSE(any(input, {1}, {1, 1, 1, 1, 1, 1, 1, 2}));

  ScopedTestEnv diffusion("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY",
                          "diffusion");
  EXPECT_FALSE(invert(input));
  EXPECT_FALSE(any(input, {1}, {2}));
}

TEST(TensorRtGraphBuilderTest, StrippedPoolerReturnsTheOccupiedTokenMask) {
  ScopedTestEnv shared("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "1");
  Graph graph;
  auto& weights = PoolerWeights(graph, 4);
  auto& zero =
      graph.Zeros("zero", kLiteRtElementTypeFloat32, {}, sizeof(float));
  const auto b = kLiteRtElementTypeBool;
  auto& empty = graph.Tensor("empty", b, {1, 16, 4});
  graph.Op(kLiteRtOpCodeTflEqual, {&weights, &zero}, {&empty});
  auto& occupied = graph.Tensor("occupied", b, {1, 16, 4});
  graph.Op(kLiteRtOpCodeTflLogicalNot, {&empty}, {&occupied});
  auto& any = graph.Tensor("any", b, {1, 4});
  PoolerReduceAny(graph, occupied, {1}, /*keep_dims=*/false, any);
  auto& padding = graph.Tensor("padding", b, {1, 4});
  graph.Op(kLiteRtOpCodeTflLogicalNot, {&any}, {&padding});
  auto& mask = graph.Tensor("mask", b, {1, 4});
  graph.Op(kLiteRtOpCodeTflLogicalNot, {&padding}, {&mask});
  graph.Output(mask);

  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  EXPECT_TRUE(built->is_stripped_plan);
  // Padded coordinates were clamped to zero. No patch maps to 1 or 3.
  CheckPoolerEngine<int32_t, uint8_t>(
      *built, {0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0},
      nvinfer1::DataType::kBOOL, {1, 4}, {1, 0, 1, 0});
}

}  // namespace

TEST(TensorRtGraphBuilderTest, OneHotTableLookupGathersRows) {
  // The Gemma 4 vision export's patch position embeddings: a one-hot of each
  // patch's coordinate times an INT8 table with per-channel scales. The
  // product is the dequantized row of each index, computed exactly in FP32
  // and then held in the activation type (BF16 in this test's environment,
  // as in the benchmark's) like any other value; an index outside the table
  // (a padding patch) gives zeros.
  constexpr int32_t kIndices = 6;
  constexpr int32_t kDepth = 64;
  constexpr int32_t kColumns = 24;
  const std::array<int32_t, kIndices> indices_host = {0,  5,      kDepth - 1,
                                                      -1, kDepth, 17};
  const int32_t depth = kDepth;
  const float on = 1.0f;
  const float off = 0.0f;
  std::vector<int8_t> table_values(static_cast<size_t>(kDepth) * kColumns);
  for (size_t i = 0; i < table_values.size(); ++i) {
    table_values[i] = static_cast<int8_t>((i * 37 + i / 7) % 255) - 127;
  }
  std::vector<float> scales(kColumns);
  for (int32_t c = 0; c < kColumns; ++c) {
    scales[c] = 0.0006767f * (1.0f + c / 7.0f);
  }
  const std::vector<int64_t> zero_points(kColumns, 0);
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  const auto tensor = [&](const char* name, LiteRtElementType type,
                          const std::vector<int32_t>& dims) -> LiteRtTensorT& {
    auto& value = graph.EmplaceTensor();
    value.SetName(name);
    value.SetType(MakeRankedTensorType(type, dims));
    return value;
  };
  const auto constant = [](LiteRtTensorT& value, const void* data,
                           size_t bytes) {
    SetWeightsFromUnownedBuffer(
        value.Weights(), litert::BufferRef<uint8_t>(
                             reinterpret_cast<const uint8_t*>(data), bytes));
  };
  auto& indices = tensor("indices", kLiteRtElementTypeInt32, {1, kIndices});
  graph.Inputs().push_back(&indices);
  auto& depth_tensor = tensor("depth", kLiteRtElementTypeInt32, {});
  constant(depth_tensor, &depth, sizeof(depth));
  auto& on_tensor = tensor("on", kLiteRtElementTypeFloat32, {});
  constant(on_tensor, &on, sizeof(on));
  auto& off_tensor = tensor("off", kLiteRtElementTypeFloat32, {});
  constant(off_tensor, &off, sizeof(off));
  auto& selection =
      tensor("selection", kLiteRtElementTypeFloat32, {1, kIndices, kDepth});
  auto& table = tensor("table", kLiteRtElementTypeInt8, {1, kDepth, kColumns});
  constant(table, table_values.data(), table_values.size());
  table.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                             /*quantized_dim=*/2, table));
  auto& rows =
      tensor("rows", kLiteRtElementTypeFloat32, {1, kIndices, kColumns});
  graph.Outputs().push_back(&rows);
  auto& one_hot = graph.EmplaceOp();
  one_hot.SetOpCode(kLiteRtOpCodeTflOneHot);
  {
    tflite::OneHotOptionsT one_hot_options;
    one_hot_options.axis = -1;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(one_hot_options));
    litert::internal::SetTflOptions(one_hot, std::move(options));
  }
  for (auto* input : {&indices, &depth_tensor, &on_tensor, &off_tensor}) {
    litert::internal::AttachInput(input, one_hot);
  }
  litert::internal::AttachOutput(&selection, one_hot);
  auto& product = graph.EmplaceOp();
  product.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
  {
    tflite::BuiltinOptionsUnion options;
    options.Set(tflite::BatchMatMulOptionsT{});
    litert::internal::SetTflOptions(product, std::move(options));
  }
  litert::internal::AttachInput(&selection, product);
  litert::internal::AttachInput(&table, product);
  litert::internal::AttachOutput(&rows, product);

  const auto* compiler_context = LrtGetCompilerContext();
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(compiler_context, &one_hot)));
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(compiler_context, &product)));
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(compiler_context, &graph));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  void* device_indices = nullptr;
  void* device_rows = nullptr;
  std::vector<float> actual(static_cast<size_t>(kIndices) * kColumns, -7.0f);
  ASSERT_EQ(cudaMalloc(&device_indices, sizeof(indices_host)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_rows, actual.size() * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_indices, indices_host.data(),
                       sizeof(indices_host), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(
      context->setTensorAddress(built->input_names[0].c_str(), device_indices));
  ASSERT_TRUE(
      context->setTensorAddress(built->output_names[0].c_str(), device_rows));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(actual.data(), device_rows,
                       actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int32_t i = 0; i < kIndices; ++i) {
    const int32_t row = indices_host[i];
    for (int32_t c = 0; c < kColumns; ++c) {
      const float exact =
          row < 0 || row >= kDepth
              ? 0.0f
              : static_cast<float>(table_values[row * kColumns + c]) *
                    scales[c];
      const float expected = Bf16ToFloat(FloatToBf16(exact));
      EXPECT_EQ(actual[i * kColumns + c], expected)
          << "index=" << row << " c=" << c;
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_rows), cudaSuccess);
  EXPECT_EQ(cudaFree(device_indices), cudaSuccess);

  // Another one-hot (here: an "on" value of 2) is not a lookup's selector.
  const float two = 2.0f;
  constant(on_tensor, &two, sizeof(two));
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(compiler_context, &one_hot)));
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(compiler_context, &product)));
}

TEST(TensorRtGraphBuilderTest, LongContextSoftmaxSupport) {
  // Gemma 4 12B prefill_1024 at 32K depth. Only construct tensor metadata;
  // partition eligibility must not depend on allocating this large tensor.
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& input = graph.EmplaceTensor();
  auto& output = graph.EmplaceTensor();
  for (auto* tensor : {&input, &output}) {
    tensor->SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 16384, 34818}));
  }
  auto& op = graph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflSoftmax);
  litert::internal::AttachInput(&input, op);
  litert::internal::AttachOutput(&output, op);
  for (float beta : {1.0f, 0.5f}) {
    tflite::SoftmaxOptionsT softmax;
    softmax.beta = beta;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(softmax));
    litert::internal::SetTflOptions(op, std::move(options));
    EXPECT_EQ(litert::nvidia::IsTensorRtOpSupported(
                  litert::compiler::Op(LrtGetCompilerContext(), &op)),
              beta == 1.0f);
  }
}

TEST(TensorRtGraphBuilderTest, LongContextBatchMatmulSupport) {
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& query = graph.EmplaceTensor();
  query.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 16384, 512}));
  auto& key = graph.EmplaceTensor();
  key.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 34818, 512}));
  auto& scores = graph.EmplaceTensor();
  scores.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 16384, 34818}));
  auto& op = graph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
  tflite::BatchMatMulOptionsT matmul;
  matmul.adj_y = true;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(matmul));
  litert::internal::SetTflOptions(op, std::move(options));
  litert::internal::AttachInput(&query, op);
  litert::internal::AttachInput(&key, op);
  litert::internal::AttachOutput(&scores, op);
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(LrtGetCompilerContext(), &op)));
  scores.SetType(
      MakeRankedTensorType(kLiteRtElementTypeInt32, {1, 1, 16384, 34818}));
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(LrtGetCompilerContext(), &op)));
}

TEST(TensorRtGraphBuilderTest, LongContextRuntimeBatchMatmulSupport) {
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& query = graph.EmplaceTensor();
  query.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 16384, 512}));
  auto& key = graph.EmplaceTensor();
  key.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 34818, 512}));
  auto& positions = graph.EmplaceTensor();
  positions.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1024}));
  auto& scores = graph.EmplaceTensor();
  scores.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 16384, 34818}));
  auto& op = graph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeShloComposite);
  tflite::StableHLOCompositeOptionsT composite;
  composite.name = "odml.runtime_bmm";
  tflite::BuiltinOptions2Union options;
  options.Set(std::move(composite));
  litert::internal::SetTflOptions2(op, std::move(options));
  litert::internal::AttachInput(&query, op);
  litert::internal::AttachInput(&key, op);
  litert::internal::AttachInput(&positions, op);
  litert::internal::AttachOutput(&scores, op);
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(LrtGetCompilerContext(), &op)));
  scores.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 1, 16384, 34817}));
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(
      litert::compiler::Op(LrtGetCompilerContext(), &op)));
}

TEST(TensorRtGraphBuilderTest, ConstantInt64ToHalfCast) {
  // Gemma 4 12B's FP16 cache decomposition casts an INT64 scalar. Also
  // exercise a vector, negative values, and the largest finite FP16 integer.
  for (bool scalar : {true, false}) {
    SCOPED_TRACE(scalar);
    const std::array<int64_t, 4> values = {0, 1, -1, 65504};
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& constant = graph.EmplaceTensor();
    const std::vector<int32_t> shape =
        scalar ? std::vector<int32_t>{} : std::vector<int32_t>{4};
    constant.SetType(MakeRankedTensorType(kLiteRtElementTypeInt64, shape));
    constant.SetName("constant");
    SetWeightsFromUnownedBuffer(
        constant.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(values.data()),
            (scalar ? 1 : values.size()) * sizeof(int64_t)));
    auto& cast_output = graph.EmplaceTensor();
    cast_output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, shape));
    auto& cast = graph.EmplaceOp();
    cast.SetOpCode(kLiteRtOpCodeTflCast);
    litert::internal::AttachInput(&constant, cast);
    litert::internal::AttachOutput(&cast_output, cast);

    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {4}));
    input.SetName("input");
    graph.Inputs().push_back(&input);
    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {4}));
    output.SetName("output");
    graph.Outputs().push_back(&output);
    auto& add = graph.EmplaceOp();
    add.SetOpCode(kLiteRtOpCodeTflAdd);
    tflite::BuiltinOptionsUnion add_options;
    add_options.Set(tflite::AddOptionsT{});
    litert::internal::SetTflOptions(add, std::move(add_options));
    litert::internal::AttachInput(&input, add);
    litert::internal::AttachInput(&cast_output, add);
    litert::internal::AttachOutput(&output, add);

    const auto* compiler_context = LrtGetCompilerContext();
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(compiler_context, &cast)));
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(compiler_context, &graph));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_FALSE(built->engine.empty());
    ASSERT_FALSE(built->is_stripped_plan);

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    const std::array<uint16_t, 4> zeros{};
    std::array<uint16_t, 4> actual{};
    void* device_input = nullptr;
    void* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, sizeof(zeros)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output, sizeof(actual)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_input, zeros.data(), sizeof(zeros),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_input));
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_output));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(actual.data(), device_output, sizeof(actual),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    const std::array<uint16_t, 4> expected =
        scalar ? zeros : std::array<uint16_t, 4>{0, 0x3c00, 0xbc00, 0x7bff};
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  }
}

TEST(TensorRtGraphBuilderTest, Fp16ActivationsKeepPositionsExact) {
  // Gemma 4 graphs cast integer positions to float for the rotary angles
  // (position * inverse frequency -> sin/cos) and, in E2B, round-trip them
  // through float into cache update offsets. BF16 keeps 8 significant bits:
  // narrowed, 777 becomes 776 and the angles move by whole radians.
  constexpr int32_t kPositions = 4;
  constexpr int32_t kFrequencies = 2;
  const std::array<int32_t, kPositions> positions = {3, 300, 777, 1021};
  const std::array<float, kFrequencies> inverse_frequencies = {1.0f, 0.01f};
  const float zero = 0.0f;
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  const auto tensor = [&](const char* name, LiteRtElementType type,
                          const std::vector<int32_t>& dims) -> LiteRtTensorT& {
    auto& value = graph.EmplaceTensor();
    value.SetName(name);
    value.SetType(MakeRankedTensorType(type, dims));
    return value;
  };
  const auto op = [&](LiteRtOpCode code,
                      std::initializer_list<LiteRtTensorT*> inputs,
                      LiteRtTensorT& output) -> LiteRtOpT& {
    auto& value = graph.EmplaceOp();
    value.SetOpCode(code);
    for (auto* input : inputs) {
      litert::internal::AttachInput(input, value);
    }
    litert::internal::AttachOutput(&output, value);
    return value;
  };
  auto& input_pos = tensor("input_pos", kLiteRtElementTypeInt32, {kPositions});
  graph.Inputs().push_back(&input_pos);
  auto& pos_float =
      tensor("pos_float", kLiteRtElementTypeFloat32, {kPositions});
  op(kLiteRtOpCodeTflCast, {&input_pos}, pos_float);
  auto& pos_column =
      tensor("pos_column", kLiteRtElementTypeFloat32, {kPositions, 1});
  op(kLiteRtOpCodeTflReshape, {&pos_float}, pos_column);
  auto& frequencies =
      tensor("frequencies", kLiteRtElementTypeFloat32, {1, kFrequencies});
  SetWeightsFromUnownedBuffer(
      frequencies.Weights(),
      litert::BufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(inverse_frequencies.data()),
          sizeof(inverse_frequencies)));
  auto& angles =
      tensor("angles", kLiteRtElementTypeFloat32, {kPositions, kFrequencies});
  auto& mul = op(kLiteRtOpCodeTflMul, {&pos_column, &frequencies}, angles);
  tflite::BuiltinOptionsUnion mul_options;
  mul_options.Set(tflite::MulOptionsT{});
  litert::internal::SetTflOptions(mul, std::move(mul_options));
  auto& cos =
      tensor("cos", kLiteRtElementTypeFloat32, {kPositions, kFrequencies});
  op(kLiteRtOpCodeTflCos, {&angles}, cos);
  graph.Outputs().push_back(&cos);
  // A cache offset: [0, position] cast back to integers.
  auto& zero_tensor = tensor("zero", kLiteRtElementTypeFloat32, {1});
  SetWeightsFromUnownedBuffer(
      zero_tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&zero),
                                 sizeof(zero)));
  auto& offsets_float =
      tensor("offsets_float", kLiteRtElementTypeFloat32, {1 + kPositions});
  auto& concat = op(kLiteRtOpCodeTflConcatenation, {&zero_tensor, &pos_float},
                    offsets_float);
  tflite::ConcatenationOptionsT concatenation;
  concatenation.axis = 0;
  tflite::BuiltinOptionsUnion concat_options;
  concat_options.Set(std::move(concatenation));
  litert::internal::SetTflOptions(concat, std::move(concat_options));
  auto& offsets = tensor("offsets", kLiteRtElementTypeInt32, {1 + kPositions});
  op(kLiteRtOpCodeTflCast, {&offsets_float}, offsets);
  graph.Outputs().push_back(&offsets);

  const auto* compiler_context = LrtGetCompilerContext();
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(compiler_context, &graph));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  void* device_positions = nullptr;
  void* device_cos = nullptr;
  void* device_offsets = nullptr;
  ASSERT_EQ(cudaMalloc(&device_positions, sizeof(positions)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_cos, kPositions * kFrequencies * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(&device_offsets, (1 + kPositions) * sizeof(int32_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_positions, positions.data(), sizeof(positions),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(),
                                        device_positions));
  ASSERT_TRUE(
      context->setTensorAddress(built->output_names[0].c_str(), device_cos));
  ASSERT_TRUE(context->setTensorAddress(built->output_names[1].c_str(),
                                        device_offsets));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::array<float, kPositions * kFrequencies> actual_cos{};
  std::array<int32_t, 1 + kPositions> actual_offsets{};
  ASSERT_EQ(cudaMemcpy(actual_cos.data(), device_cos, sizeof(actual_cos),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(actual_offsets.data(), device_offsets,
                       sizeof(actual_offsets), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(actual_offsets[0], 0);
  for (int32_t p = 0; p < kPositions; ++p) {
    EXPECT_EQ(actual_offsets[1 + p], positions[p]) << "p=" << p;
    for (int32_t f = 0; f < kFrequencies; ++f) {
      // The cosine itself is narrowed to BF16: about 3 significant digits.
      const double expected =
          std::cos(static_cast<double>(positions[p]) * inverse_frequencies[f]);
      EXPECT_NEAR(actual_cos[p * kFrequencies + f], expected, 0.01)
          << "position=" << positions[p] << " f=" << f;
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device_offsets), cudaSuccess);
  EXPECT_EQ(cudaFree(device_cos), cudaSuccess);
  EXPECT_EQ(cudaFree(device_positions), cudaSuccess);
}

TEST(TensorRtGraphBuilderTest, SwigluCompositeAppliesItsActivation) {
  // odml.swiglu(x) = act(x[.., :N]) * x[.., N:] over a fused gate/up
  // projection [2 * N, K]. The composite keeps its name whatever the
  // activation: SiLU without an `activation` attribute or with "silu" (Qwen
  // 3.5), the tanh GELU with "gelu_tanh" (Gemma 4 26B exported with a fused
  // feed-forward, which ran with SiLU while the attribute was not read). One
  // decode row and a prefill chunk, with the gate in the projection's CUDA
  // launch and with the composite lowered on its own, match an FP32 reference
  // of that activation and not of the other one.
  constexpr int32_t kK = 256;
  constexpr int32_t kBlock = 32;
  const int32_t tiles = ColumnTilesThatFillTheDevice();
  ASSERT_GT(tiles, 0);
  const int32_t hidden = tiles * 64;
  const int32_t channels = 2 * hidden;
  // Blockwise INT4 weights with FP16 scales, as the 26B carries them.
  std::vector<int8_t> values(static_cast<size_t>(channels) * kK);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int8_t>((i * 5 + i / 7) % 16) - 8;
  }
  const std::vector<uint8_t> packed = PackInt4(values);
  std::vector<uint16_t> scales(static_cast<size_t>(channels) * (kK / kBlock));
  for (size_t i = 0; i < scales.size(); ++i) {
    scales[i] = Fp16Bits(0.002f * (1 + i % 5));
  }
  const auto add_swiglu = [&](LiteRtSubgraphT& graph, const char* activation,
                              int32_t rows) -> LiteRtOpT& {
    const auto tensor =
        [&](const char* name, LiteRtElementType type,
            const std::vector<int32_t>& dims) -> LiteRtTensorT& {
      auto& value = graph.EmplaceTensor();
      value.SetName(name);
      value.SetType(MakeRankedTensorType(type, dims));
      return value;
    };
    auto& input = tensor("input", kLiteRtElementTypeFloat32, {1, rows, kK});
    graph.Inputs().push_back(&input);
    auto& weight_scales = tensor("weights_scales", kLiteRtElementTypeFloat16,
                                 {channels, kK / kBlock});
    SetWeightsFromUnownedBuffer(
        weight_scales.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(scales.data()),
            scales.size() * sizeof(uint16_t)));
    auto& weights = tensor("weights", kLiteRtElementTypeInt4, {channels, kK});
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(packed.data(), packed.size()));
    weights.SetQarams(
        MakeBlockWiseQuantization(&weight_scales, nullptr, kBlock));
    auto& gate_up =
        tensor("gate_up", kLiteRtElementTypeFloat32, {1, rows, channels});
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion fc_union;
    fc_union.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(fc_union));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    litert::internal::AttachOutput(&gate_up, fc);
    auto& output =
        tensor("output", kLiteRtElementTypeFloat32, {1, rows, hidden});
    graph.Outputs().push_back(&output);
    auto& swiglu = graph.EmplaceOp();
    swiglu.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.swiglu";
    flexbuffers::Builder attributes;
    const auto map = attributes.StartMap();
    attributes.Int("gate_size", hidden);
    if (activation != nullptr) {
      attributes.String("activation", activation);
    }
    attributes.EndMap(map);
    attributes.Finish();
    composite.composite_attributes = attributes.GetBuffer();
    tflite::BuiltinOptions2Union composite_union;
    composite_union.Set(std::move(composite));
    litert::internal::SetTflOptions2(swiglu, std::move(composite_union));
    litert::internal::AttachInput(&gate_up, swiglu);
    litert::internal::AttachOutput(&output, swiglu);
    return swiglu;
  };
  const auto* compiler_context = LrtGetCompilerContext();
  {
    // An activation without a lowering is left to the decomposition.
    LiteRtModelT model;
    auto& swiglu = add_swiglu(model.EmplaceSubgraph(), "relu", 1);
    EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(compiler_context, &swiglu)));
  }
  struct Case {
    const char* activation;  // nullptr: no attribute
    bool gelu;
    int32_t rows;
    bool fuse;
  };
  const Case cases[] = {
      {nullptr, false, 1, true},       {nullptr, false, 1, false},
      {nullptr, false, 1024, true},    {nullptr, false, 1024, false},
      {"gelu_tanh", true, 1, true},    {"gelu_tanh", true, 1, false},
      {"gelu_tanh", true, 1024, true}, {"gelu_tanh", true, 1024, false},
      {"silu", false, 1, true},        {"gelu_pytorch_tanh", true, 1, true},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(testing::Message()
                 << "activation="
                 << (test_case.activation ? test_case.activation : "(none)")
                 << " rows=" << test_case.rows << " fuse=" << test_case.fuse);
    const int32_t rows = test_case.rows;
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& swiglu = add_swiglu(graph, test_case.activation, rows);
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(compiler_context, &swiglu)));
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
    setenv("LITERT_NVIDIA_TENSORRT_FUSE_SWIGLU", test_case.fuse ? "1" : "0", 1);
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(compiler_context, &graph));
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
    unsetenv("LITERT_NVIDIA_TENSORRT_FUSE_SWIGLU");
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), 1u);
    ASSERT_EQ(built->output_names.size(), 1u);
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    EXPECT_EQ(layers.find("cuda_subbyte_swiglu_gemm") != std::string::npos,
              test_case.fuse)
        << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    std::vector<float> activations(static_cast<size_t>(rows) * kK);
    uint32_t state = 4321u;
    for (auto& value : activations) {
      state = state * 1664525u + 1013904223u;
      value =
          static_cast<float>((state >> 8) & 0xFFFF) / 65535.0f * 4.0f - 2.0f;
    }
    std::vector<float> actual(static_cast<size_t>(rows) * hidden);
    void* device_input = nullptr;
    void* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output, actual.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(device_input, activations.data(),
                   activations.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_input));
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_output));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(actual.data(), device_output,
                         actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    const auto dot = [&](int m, int channel) {
      double sum = 0.0;
      for (int32_t k = 0; k < kK; ++k) {
        // The engine computes on BF16 activations.
        sum += static_cast<double>(Bf16ToFloat(
                   FloatToBf16(activations[static_cast<size_t>(m) * kK + k]))) *
               values[static_cast<size_t>(channel) * kK + k] *
               Fp16ToFloat(scales[static_cast<size_t>(channel) * (kK / kBlock) +
                                  k / kBlock]);
      }
      return sum;
    };
    const auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
    const auto gelu = [](double x) {
      return 0.5 * x *
             (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    };
    for (int m : {0, 1, 127, 128, 601, 1023}) {
      if (m >= rows) continue;
      double error = 0.0;
      double other_error = 0.0;
      double norm = 0.0;
      for (int32_t n = 0; n < hidden; ++n) {
        const double gate = dot(m, n);
        const double up = dot(m, hidden + n);
        const double expected = (test_case.gelu ? gelu(gate) : silu(gate)) * up;
        const double other = (test_case.gelu ? silu(gate) : gelu(gate)) * up;
        const double value = actual[static_cast<size_t>(m) * hidden + n];
        error += (value - expected) * (value - expected);
        other_error += (value - other) * (value - other);
        norm += expected * expected;
      }
      // One decode row: BF16 rounding of the product and of the gate. A
      // prefill chunk runs the GEMM on the int8 tensor cores (see
      // CudaGemmForManyActivationRows for its bound).
      EXPECT_LE(std::sqrt(error),
                (rows > 1 ? 2.0e-2 : 6.0e-3) * std::sqrt(norm))
          << "row=" << m;
      EXPECT_GE(std::sqrt(other_error), 5.0e-2 * std::sqrt(norm))
          << "row=" << m;
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  }
}

// A FULLY_CONNECTED of one activation row [1, 1, columns] over blockwise INT4
// weights [rows, columns] without zero points, added to `graph`. The weights
// report `block_size` and their FP16 scales have the shape `scales_dims`;
// `packed` and `scales` hold the bytes of the two constants.
LiteRtOpT& AddBlockwiseInt4FullyConnected(
    LiteRtSubgraphT& graph, int32_t rows, int32_t columns, int32_t block_size,
    const std::vector<int32_t>& scales_dims, const std::vector<uint8_t>& packed,
    const std::vector<uint16_t>& scales) {
  const auto tensor = [&](const char* name, LiteRtElementType type,
                          const std::vector<int32_t>& dims) -> LiteRtTensorT& {
    auto& value = graph.EmplaceTensor();
    value.SetName(name);
    value.SetType(MakeRankedTensorType(type, dims));
    return value;
  };
  auto& input = tensor("input", kLiteRtElementTypeFloat32, {1, 1, columns});
  graph.Inputs().push_back(&input);
  auto& weight_scales =
      tensor("weights_scales", kLiteRtElementTypeFloat16, scales_dims);
  SetWeightsFromUnownedBuffer(
      weight_scales.Weights(),
      litert::BufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(scales.data()),
          scales.size() * sizeof(uint16_t)));
  auto& weights = tensor("weights", kLiteRtElementTypeInt4, {rows, columns});
  SetWeightsFromUnownedBuffer(
      weights.Weights(),
      litert::BufferRef<uint8_t>(packed.data(), packed.size()));
  weights.SetQarams(
      MakeBlockWiseQuantization(&weight_scales, nullptr, block_size));
  auto& output = tensor("output", kLiteRtElementTypeFloat32, {1, 1, rows});
  graph.Outputs().push_back(&output);
  auto& fc = graph.EmplaceOp();
  fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
  tflite::FullyConnectedOptionsT fc_options;
  fc_options.keep_num_dims = true;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(fc_options));
  litert::internal::SetTflOptions(fc, std::move(options));
  litert::internal::AttachInput(&input, fc);
  litert::internal::AttachInput(&weights, fc);
  litert::internal::AttachOutput(&output, fc);
  return fc;
}

TEST(TensorRtGraphBuilderTest, Int4BlockFromBlockSizeOrScalesShape) {
  // Blockwise INT4 weights [rows, columns] in blocks of 32 input dims state
  // them as block_size 32, or as an N-D block_shape of [1, 32] with block_size
  // left 0. A host that predates block_shape support reports the second form
  // as block_size 0; one that reads block_shape reports 32 for it, and 0 for
  // blocks over more than the last dimension. With 0 the block is the one the
  // scales imply, and only scales of exactly [rows, columns / 32] imply it.
  // The tensors here carry the block_size the plugin is to see, so the test
  // holds on either host, and it only asks for the support decision (no engine
  // is built), which takes no GPU.
  constexpr int32_t kRows = 4;
  constexpr int32_t kColumns = 64;
  const std::vector<uint8_t> packed(static_cast<size_t>(kRows) * kColumns / 2,
                                    0x21);
  // The shapes of the scales of [1, 32] blocks, of the same scales without
  // their rows, and of [2, 16] blocks, which are as many.
  const std::vector<int32_t> row_blocks = {kRows, kColumns / 32};
  const std::vector<int32_t> flat = {kRows * (kColumns / 32)};
  const std::vector<int32_t> two_axis_blocks = {kRows / 2, kColumns / 16};
  struct Case {
    const char* name;
    int32_t block_size;
    std::vector<int32_t> scales_dims;
    bool zero_points;
    bool supported;
  };
  const Case cases[] = {
      // The host states the block: rows * columns / 32 scales, as before.
      {"stated", 32, row_blocks, false, true},
      {"stated, flat scales", 32, flat, false, true},
      // The shape of the scales implies it.
      {"inferred", 0, row_blocks, false, true},
      {"inferred, blocks over two axes", 0, two_axis_blocks, false, false},
      {"inferred, flat scales", 0, flat, false, false},
      {"inferred, zero points", 0, row_blocks, true, false},
      // Blocks of another size have no kernel.
      {"blocks of 16", 16, {kRows, kColumns / 16}, false, false},
  };
  const auto* compiler_context = LrtGetCompilerContext();
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    size_t count = 1;
    for (const int32_t dim : test_case.scales_dims) {
      count *= dim;
    }
    const std::vector<uint16_t> scales(count, Fp16Bits(0.01f));
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& fc = AddBlockwiseInt4FullyConnected(
        graph, kRows, kColumns, test_case.block_size, test_case.scales_dims,
        packed, scales);
    if (test_case.zero_points) {
      auto& zero_points = graph.EmplaceTensor();
      zero_points.SetName("weights_zero_points");
      zero_points.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                               test_case.scales_dims));
      SetWeightsFromUnownedBuffer(
          zero_points.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(scales.data()),
              scales.size() * sizeof(uint16_t)));
      auto& weights = fc.Input(1);
      weights.SetQarams(
          MakeBlockWiseQuantization(weights.Qparams().second.block_wise.scales,
                                    &zero_points, test_case.block_size));
    }
    EXPECT_EQ(litert::nvidia::IsTensorRtOpSupported(
                  litert::compiler::Op(compiler_context, &fc)),
              test_case.supported);
  }
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
}

TEST(TensorRtGraphBuilderTest, Int4BlockFromScalesShapeLowersLikeBlockSize32) {
  // The same weights and scales [rows, columns / 32] with block_size 32 and
  // with block_size 0 (Int4BlockFromBlockSizeOrScalesShape): both run on the
  // CUDA GEMV plugin, match the FP32 reference of blocks of 32 input dims, and
  // compute the same values bit for bit.
  constexpr int32_t kRows = 4;
  constexpr int32_t kColumns = 64;
  constexpr int32_t kBlock = 32;
  uint32_t state = 2026u;
  const auto next = [&state] {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  std::vector<int8_t> values(static_cast<size_t>(kRows) * kColumns);
  for (auto& value : values) {
    value = static_cast<int8_t>(next() % 16) - 8;
  }
  const std::vector<uint8_t> packed = PackInt4(values);
  // Every block has its own scale: reading another block's would show.
  std::vector<uint16_t> scales(static_cast<size_t>(kRows) *
                               (kColumns / kBlock));
  for (size_t i = 0; i < scales.size(); ++i) {
    scales[i] = Fp16Bits(0.01f * (1 + i));
  }
  // BF16-exact activations keep the reference error to output rounding.
  std::vector<float> activations(kColumns);
  for (auto& activation : activations) {
    activation = 0.125f * (static_cast<int32_t>(next() % 33) - 16);
  }
  const auto* compiler_context = LrtGetCompilerContext();
  const std::array<int32_t, 2> block_sizes = {kBlock, 0};
  std::array<std::vector<float>, 2> results;
  for (size_t c = 0; c < block_sizes.size(); ++c) {
    SCOPED_TRACE(testing::Message() << "block_size=" << block_sizes[c]);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& fc = AddBlockwiseInt4FullyConnected(
        graph, kRows, kColumns, block_sizes[c], {kRows, kColumns / kBlock},
        packed, scales);
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
    const bool supported = litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(compiler_context, &fc));
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(compiler_context, &graph));
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
    ASSERT_TRUE(supported);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), 1u);
    ASSERT_EQ(built->output_names.size(), 1u);
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    EXPECT_NE(layers.find("cuda_subbyte_gemv_"), std::string::npos) << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    std::vector<float>& actual = results[c];
    actual.resize(kRows);
    void* device_input = nullptr;
    void* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, activations.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output, actual.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(device_input, activations.data(),
                   activations.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_input));
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_output));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(actual.data(), device_output,
                         actual.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int32_t n = 0; n < kRows; ++n) {
      float expected = 0.0f;
      for (int32_t i = 0; i < kColumns; ++i) {
        expected += activations[i] * values[n * kColumns + i] *
                    Fp16ToFloat(scales[n * (kColumns / kBlock) + i / kBlock]);
      }
      EXPECT_NEAR(actual[n], expected, 0.02f * std::fabs(expected) + 1e-3f)
          << "n=" << n;
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  }
  // One lowering, whoever supplied the block.
  ASSERT_EQ(results[1].size(), results[0].size());
  for (size_t n = 0; n < results[0].size(); ++n) {
    EXPECT_EQ(results[1][n], results[0][n]) << "n=" << n;
  }
}

// The MoE layer block below with the moe op's `activation`: the residual
// stream after it into `stream` (the same in both layouts).
void RunMoeLayerBlock(const char* activation, std::vector<float>* stream) {
  // A layer's feed-forward block around the moe op as Gemma 4 26B's two
  // exports lay it out. The first: gate and up projections, GELU and a
  // multiply, and a router that selects the top probabilities and divides
  // them by their sum. The vision export: one projection over the stacked
  // gate and up rows with odml.swiglu (gelu_tanh), and a router that takes the
  // softmax of the selected logits. Both must become the one block plugin
  // over the same pieces of the model file, the halves of the stacked rows
  // being the gate and the up piece, and compute the same residual stream.
  constexpr int32_t kExperts = 4;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kD = 64;       // model_dim
  constexpr int32_t kHidden = 32;  // the experts' hidden_dim
  constexpr int32_t kDense = 32;   // the dense feed-forward's
  constexpr int32_t kBlock = 32;
  constexpr uint64_t kGranule = 2 << 20;
  // The model file: every piece at its own page.
  enum Piece {
    kRouterW,
    kRouterS,
    kGateUpW,
    kGateUpS,
    kDownW,
    kDownS,
    kExpertGateW,
    kExpertGateS,
    kExpertUpW,
    kExpertUpS,
    kExpertDownW,
    kExpertDownS,
    kPieceCount
  };
  const std::array<size_t, kPieceCount> sizes = {
      kExperts * kD / 2,
      kExperts * (kD / kBlock) * sizeof(uint16_t),
      2 * kDense * kD / 2,
      2 * kDense * (kD / kBlock) * sizeof(uint16_t),
      kD * kDense / 2,
      kD * (kDense / kBlock) * sizeof(uint16_t),
      kHidden * kExperts * kD / 2,
      kHidden * kExperts * (kD / kBlock) * sizeof(float),
      kHidden * kExperts * kD / 2,
      kHidden * kExperts * (kD / kBlock) * sizeof(float),
      kD * kExperts * kHidden / 2,
      kD * kExperts * (kHidden / kBlock) * sizeof(float),
  };
  std::array<size_t, kPieceCount> offsets{};
  std::vector<uint8_t> file_bytes(4096 * (kPieceCount + 1), 0x5a);
  uint32_t state = 2026u;
  const auto next = [&state] {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  for (int piece = 0; piece < kPieceCount; ++piece) {
    offsets[piece] = 4096 * (piece + 1);
    ASSERT_LE(sizes[piece], 4096u);
    uint8_t* out = file_bytes.data() + offsets[piece];
    if (piece % 2 == 0) {
      // INT4 rows: any byte is two of them.
      for (size_t i = 0; i < sizes[piece]; ++i) {
        out[i] = static_cast<uint8_t>(next());
      }
    } else if (piece < kExpertGateW) {
      for (size_t i = 0; i < sizes[piece] / sizeof(uint16_t); ++i) {
        const uint16_t scale = Fp16Bits(0.01f + 0.005f * (next() % 5));
        std::memcpy(out + i * sizeof(scale), &scale, sizeof(scale));
      }
    } else {
      for (size_t i = 0; i < sizes[piece] / sizeof(float); ++i) {
        const float scale = 0.01f + 0.005f * (next() % 5);
        std::memcpy(out + i * sizeof(scale), &scale, sizeof(scale));
      }
    }
  }
  std::string path = ::testing::TempDir() + "/moe_block_model.XXXXXX";
  const int fd = mkstemp(path.data());
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, file_bytes.data(), file_bytes.size()),
            static_cast<ssize_t>(file_bytes.size()));
  auto* mapping = static_cast<const uint8_t*>(mmap(
      nullptr, file_bytes.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0));
  close(fd);
  ASSERT_NE(mapping, MAP_FAILED);

  // The norms' scales and the experts' output scales.
  std::array<std::vector<float>, 6> norm_scales;
  for (size_t n = 0; n < norm_scales.size(); ++n) {
    norm_scales[n].resize(kD);
    for (int32_t i = 0; i < kD; ++i) {
      norm_scales[n][i] = 0.5f + 0.125f * ((i + 3 * n) % 7);
    }
  }
  const std::array<float, kExperts> expert_scales = {1.0f, 0.75f, 1.25f, 0.5f};
  const int32_t top_k = kTopK;
  const int32_t sum_axis = 2;
  std::vector<float> activations(kD);
  for (int32_t i = 0; i < kD; ++i) {
    activations[i] = 0.25f * ((i * 7) % 11 - 5);
  }

  const auto* compiler_context = LrtGetCompilerContext();
  litert::nvidia::SetMoeArenaLoadingEnabled(true);
  std::array<std::vector<float>, 2> results;
  for (const bool stacked : {false, true}) {
    SCOPED_TRACE(testing::Message() << "stacked=" << stacked);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto tensor =
        [&](const std::string& name, LiteRtElementType type,
            const std::vector<int32_t>& dims) -> LiteRtTensorT& {
      auto& value = graph.EmplaceTensor();
      value.SetName(name);
      value.SetType(MakeRankedTensorType(type, dims));
      return value;
    };
    // A constant that is a view of the model file.
    const auto view = [&](const std::string& name, LiteRtElementType type,
                          const std::vector<int32_t>& dims, size_t offset,
                          size_t size) -> LiteRtTensorT& {
      auto& value = tensor(name, type, dims);
      SetWeightsFromUnownedBuffer(
          value.Weights(), litert::BufferRef<uint8_t>(mapping + offset, size));
      return value;
    };
    const auto constant = [&](const std::string& name, LiteRtElementType type,
                              const std::vector<int32_t>& dims,
                              const void* data, size_t size) -> LiteRtTensorT& {
      auto& value = tensor(name, type, dims);
      SetWeightsFromUnownedBuffer(
          value.Weights(),
          litert::BufferRef<uint8_t>(static_cast<const uint8_t*>(data), size));
      return value;
    };
    // `rows` blockwise INT4 rows of a piece and of its scales, from `first`.
    const auto blockwise = [&](const std::string& name, Piece weights,
                               int32_t first, int32_t rows,
                               int32_t columns) -> LiteRtTensorT& {
      const size_t row_bytes = columns / 2;
      const size_t scale_row_bytes = columns / kBlock * sizeof(uint16_t);
      auto& scales = view(name + "_scales", kLiteRtElementTypeFloat16,
                          {rows, columns / kBlock},
                          offsets[weights + 1] + first * scale_row_bytes,
                          rows * scale_row_bytes);
      auto& value =
          view(name, kLiteRtElementTypeInt4, {rows, columns},
               offsets[weights] + first * row_bytes, rows * row_bytes);
      value.SetQarams(MakeBlockWiseQuantization(&scales, nullptr, kBlock));
      return value;
    };
    const auto op =
        [&](LiteRtOpCode code, std::initializer_list<LiteRtTensorT*> inputs,
            std::initializer_list<LiteRtTensorT*> outputs) -> LiteRtOpT& {
      auto& value = graph.EmplaceOp();
      value.SetOpCode(code);
      for (auto* input : inputs) {
        litert::internal::AttachInput(input, value);
      }
      for (auto* output : outputs) {
        litert::internal::AttachOutput(output, value);
      }
      return value;
    };
    const auto real = [&](const std::string& name,
                          int32_t channels) -> LiteRtTensorT& {
      return tensor(name, kLiteRtElementTypeFloat32, {1, 1, channels});
    };
    const auto norm = [&](LiteRtTensorT& input, int index,
                          const std::string& name) -> LiteRtTensorT& {
      auto& scale = constant(name + "_scale", kLiteRtElementTypeFloat32, {kD},
                             norm_scales[index].data(), kD * sizeof(float));
      auto& output = real(name, kD);
      auto& composite_op =
          op(kLiteRtOpCodeShloComposite, {&input, &scale}, {&output});
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.rms_norm";
      flexbuffers::Builder attributes;
      const auto map = attributes.StartMap();
      attributes.Float("epsilon", 1e-6f);
      attributes.EndMap(map);
      attributes.Finish();
      composite.composite_attributes = attributes.GetBuffer();
      tflite::BuiltinOptions2Union options;
      options.Set(std::move(composite));
      litert::internal::SetTflOptions2(composite_op, std::move(options));
      return output;
    };
    const auto fully_connected =
        [&](LiteRtTensorT& input, LiteRtTensorT& weights,
            const std::string& name, int32_t channels) -> LiteRtTensorT& {
      auto& output = real(name, channels);
      auto& fc =
          op(kLiteRtOpCodeTflFullyConnected, {&input, &weights}, {&output});
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(fc, std::move(options));
      return output;
    };
    const auto softmax = [&](LiteRtTensorT& input, const std::string& name,
                             int32_t channels) -> LiteRtTensorT& {
      auto& output = real(name, channels);
      auto& value = op(kLiteRtOpCodeTflSoftmax, {&input}, {&output});
      tflite::SoftmaxOptionsT softmax_options;
      softmax_options.beta = 1.0f;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(softmax_options));
      litert::internal::SetTflOptions(value, std::move(options));
      return output;
    };
    const auto add = [&](LiteRtTensorT& left, LiteRtTensorT& right,
                         const std::string& name) -> LiteRtTensorT& {
      auto& output = real(name, kD);
      auto& value = op(kLiteRtOpCodeTflAdd, {&left, &right}, {&output});
      tflite::BuiltinOptionsUnion options;
      options.Set(tflite::AddOptionsT{});
      litert::internal::SetTflOptions(value, std::move(options));
      return output;
    };

    auto& residual = real("residual", kD);
    graph.Inputs().push_back(&residual);
    // The dense feed-forward.
    auto& dense_in = norm(residual, 0, "dense_in");
    LiteRtTensorT* gated = nullptr;
    if (stacked) {
      auto& gate_up = fully_connected(
          dense_in, blockwise("gate_up_w", kGateUpW, 0, 2 * kDense, kD),
          "gate_up", 2 * kDense);
      gated = &real("gated", kDense);
      auto& swiglu = op(kLiteRtOpCodeShloComposite, {&gate_up}, {gated});
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.swiglu";
      flexbuffers::Builder attributes;
      const auto map = attributes.StartMap();
      attributes.String("activation", "gelu_tanh");
      attributes.Int("gate_size", kDense);
      attributes.EndMap(map);
      attributes.Finish();
      composite.composite_attributes = attributes.GetBuffer();
      tflite::BuiltinOptions2Union options;
      options.Set(std::move(composite));
      litert::internal::SetTflOptions2(swiglu, std::move(options));
    } else {
      auto& gate = fully_connected(dense_in,
                                   blockwise("gate_w", kGateUpW, 0, kDense, kD),
                                   "gate", kDense);
      auto& gate_act = real("gate_act", kDense);
      auto& gelu = op(kLiteRtOpCodeTflGelu, {&gate}, {&gate_act});
      tflite::GeluOptionsT gelu_options;
      gelu_options.approximate = true;
      tflite::BuiltinOptionsUnion gelu_union;
      gelu_union.Set(std::move(gelu_options));
      litert::internal::SetTflOptions(gelu, std::move(gelu_union));
      auto& up = fully_connected(
          dense_in, blockwise("up_w", kGateUpW, kDense, kDense, kD), "up",
          kDense);
      gated = &real("gated", kDense);
      auto& multiply = op(kLiteRtOpCodeTflMul, {&gate_act, &up}, {gated});
      tflite::BuiltinOptionsUnion multiply_options;
      multiply_options.Set(tflite::MulOptionsT{});
      litert::internal::SetTflOptions(multiply, std::move(multiply_options));
    }
    auto& dense = fully_connected(
        *gated, blockwise("down_w", kDownW, 0, kD, kDense), "dense", kD);
    auto& dense_post = norm(dense, 1, "dense_post");
    // The router.
    auto& router_in = norm(residual, 2, "router_in");
    auto& logits = fully_connected(
        router_in, blockwise("router_w", kRouterW, 0, kExperts, kD), "logits",
        kExperts);
    auto& k = constant("k", kLiteRtElementTypeInt32, {}, &top_k, sizeof(top_k));
    auto& top_values = real("top_values", kTopK);
    auto& top_indices =
        tensor("top_indices", kLiteRtElementTypeInt32, {1, 1, kTopK});
    LiteRtTensorT* top_weights = nullptr;
    if (stacked) {
      auto& topk = op(kLiteRtOpCodeTflTopkV2, {&logits, &k},
                      {&top_values, &top_indices});
      tflite::BuiltinOptionsUnion topk_options;
      topk_options.Set(tflite::TopKV2OptionsT{});
      litert::internal::SetTflOptions(topk, std::move(topk_options));
      top_weights = &softmax(top_values, "top_weights", kTopK);
    } else {
      auto& probabilities = softmax(logits, "probabilities", kExperts);
      auto& topk = op(kLiteRtOpCodeTflTopkV2, {&probabilities, &k},
                      {&top_values, &top_indices});
      tflite::BuiltinOptionsUnion topk_options;
      topk_options.Set(tflite::TopKV2OptionsT{});
      litert::internal::SetTflOptions(topk, std::move(topk_options));
      auto& axis = constant("axis", kLiteRtElementTypeInt32, {1}, &sum_axis,
                            sizeof(sum_axis));
      auto& total = real("total", 1);
      auto& sum = op(kLiteRtOpCodeTflSum, {&top_values, &axis}, {&total});
      tflite::ReducerOptionsT sum_options;
      sum_options.keep_dims = true;
      tflite::BuiltinOptionsUnion sum_union;
      sum_union.Set(std::move(sum_options));
      litert::internal::SetTflOptions(sum, std::move(sum_union));
      top_weights = &real("top_weights", kTopK);
      auto& divide =
          op(kLiteRtOpCodeTflDiv, {&top_values, &total}, {top_weights});
      tflite::BuiltinOptionsUnion divide_options;
      divide_options.Set(tflite::DivOptionsT{});
      litert::internal::SetTflOptions(divide, std::move(divide_options));
    }
    // The experts.
    auto& expert_in = norm(residual, 3, "expert_in");
    const auto expert_piece =
        [&](const std::string& name, Piece piece, int32_t rows,
            int32_t columns) -> std::pair<LiteRtTensorT*, LiteRtTensorT*> {
      auto& weights =
          view(name, kLiteRtElementTypeInt4, {rows, kExperts, 1, columns},
               offsets[piece], sizes[piece]);
      auto& scales = view(name + "_scales", kLiteRtElementTypeFloat32,
                          {rows, kExperts, 1, columns / kBlock},
                          offsets[piece + 1], sizes[piece + 1]);
      return {&weights, &scales};
    };
    const auto expert_gate =
        expert_piece("expert_gate", kExpertGateW, kHidden, kD);
    const auto expert_up = expert_piece("expert_up", kExpertUpW, kHidden, kD);
    const auto expert_down =
        expert_piece("expert_down", kExpertDownW, kD, kHidden);
    auto& per_expert_scale = constant(
        "per_expert_scale", kLiteRtElementTypeFloat32, {1, 1, 1, kExperts},
        expert_scales.data(), sizeof(expert_scales));
    auto& experts = real("experts", kD);
    auto& moe = op(kLiteRtOpCodeTflCustom,
                   {&expert_in, top_weights, &top_indices, expert_gate.first,
                    expert_gate.second, expert_up.first, expert_up.second,
                    expert_down.first, expert_down.second, &per_expert_scale},
                   {&experts});
    moe.SetCustomCode("moe");
    flexbuffers::Builder moe_options;
    const auto moe_map = moe_options.StartMap();
    moe_options.String("activation", activation);
    moe_options.Int("hidden_dim", kHidden);
    moe_options.Int("model_dim", kD);
    moe_options.Int("num_active_experts", kTopK);
    moe_options.Int("num_experts", kExperts);
    moe_options.String("weight_type", "int4");
    moe_options.EndMap(moe_map);
    moe_options.Finish();
    moe.SetCustomOptions(moe_options.GetBuffer().data(),
                         moe_options.GetBuffer().size());
    auto& experts_post = norm(experts, 4, "experts_post");
    auto& sum = add(dense_post, experts_post, "sum");
    auto& sum_post = norm(sum, 5, "sum_post");
    auto& next_residual = add(residual, sum_post, "next_residual");
    graph.Outputs().push_back(&next_residual);

    auto store = litert::nvidia::TensorRtWeightStoreBuilder::Create(
        path, kGranule, /*segment_bytes=*/kGranule);
    ASSERT_TRUE(store.HasValue()) << store.Error().Message();
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(compiler_context, &graph), {}, store->get());
    setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    // The block plugin replaced the projections: none of them is left for
    // the CUDA GEMV (the router's, lowered before the plugin took the routing
    // over, has no reader and TensorRT drops it).
    ASSERT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;
    ASSERT_EQ(layers.find("cuda_subbyte_"), std::string::npos) << layers;

    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    void* device_input = nullptr;
    void* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(&device_input, kD * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output, kD * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_input, activations.data(), kD * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[0].c_str(), device_input));
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(),
                                          device_output));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto& result = results[stacked ? 1 : 0];
    result.resize(kD);
    ASSERT_EQ(cudaMemcpy(result.data(), device_output, kD * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    EXPECT_EQ(cudaFree(device_input), cudaSuccess);
  }
  litert::nvidia::SetMoeArenaLoadingEnabled(false);
  // The block adds to the residual stream, the same in both layouts.
  double added = 0.0;
  for (int32_t i = 0; i < kD; ++i) {
    ASSERT_TRUE(std::isfinite(results[0][i])) << i;
    added += std::fabs(results[0][i] - activations[i]);
    EXPECT_EQ(results[1][i], results[0][i]) << i;
  }
  EXPECT_GT(added, 1.0);
  munmap(const_cast<uint8_t*>(mapping), file_bytes.size());
  unlink(path.c_str());
  *stream = results[0];
}

TEST(TensorRtGraphBuilderTest, MoeLayerBlockOfTheFusedExport) {
  if (!litert::nvidia::TensorRtWeightHoldersSupported()) {
    GTEST_SKIP() << "Needs the weight placeholders of TensorRT-RTX 1.7.";
  }
  std::vector<float> stream;
  RunMoeLayerBlock("gelu_tanh", &stream);
}

// The same block with Qwen's SiLU experts (the moe op's "silu"): the block
// plugin takes it, both layouts agree, and the experts' activation reaches the
// kernels (the stream differs from the GELU experts').
TEST(TensorRtGraphBuilderTest, MoeLayerBlockWithSiluExperts) {
  if (!litert::nvidia::TensorRtWeightHoldersSupported()) {
    GTEST_SKIP() << "Needs the weight placeholders of TensorRT-RTX 1.7.";
  }
  std::vector<float> gelu, silu;
  ASSERT_NO_FATAL_FAILURE(RunMoeLayerBlock("gelu_tanh", &gelu));
  ASSERT_NO_FATAL_FAILURE(RunMoeLayerBlock("silu", &silu));
  ASSERT_EQ(silu.size(), gelu.size());
  ASSERT_FALSE(silu.empty());
  double differing = 0.0;
  for (size_t i = 0; i < silu.size(); ++i) {
    differing += std::fabs(silu[i] - gelu[i]);
  }
  EXPECT_GT(differing, 1e-3);
}

namespace {

struct LogitsMoeTestOptions {
  int32_t rows = 1;
  bool renormalize = true;
  bool direct_logits_input = false;
  bool extra_topk_consumer = false;
  float softmax_beta = 1.0f;
  bool disable_logits_switch = false;
  bool disable_router_switch = false;
};

struct LogitsMoeRunResult {
  std::string layers;
  std::vector<float> moe_out;
  std::vector<float> sibling_out;
};

void RunLogitsRoutedMoeGraph(const LogitsMoeTestOptions& opts,
                             const std::vector<float>& input_x,
                             const std::vector<float>& direct_logits,
                             const std::vector<float>& expert_scales,
                             LogitsMoeRunResult* out) {
  constexpr int32_t kD = 128;
  constexpr int32_t kHidden = 64;
  constexpr int32_t kExperts = 256;
  constexpr int32_t kTopK = 8;
  constexpr int32_t kBlock = 32;
  constexpr int32_t kSiblingRows = 128;
  constexpr size_t kGranule = 4096;

  enum Piece {
    kExpertGateW = 0,
    kExpertGateS,
    kExpertUpW,
    kExpertUpS,
    kExpertDownW,
    kExpertDownS,
    kPieces,
  };
  const std::array<size_t, kPieces> sizes = {
      static_cast<size_t>(kHidden) * kExperts * (kD / 2),
      static_cast<size_t>(kHidden) * kExperts * (kD / kBlock) * sizeof(float),
      static_cast<size_t>(kHidden) * kExperts * (kD / 2),
      static_cast<size_t>(kHidden) * kExperts * (kD / kBlock) * sizeof(float),
      static_cast<size_t>(kD) * kExperts * (kHidden / 2),
      static_cast<size_t>(kD) * kExperts * (kHidden / kBlock) * sizeof(float),
  };
  std::array<size_t, kPieces> offsets{};
  size_t total_bytes = 0;
  for (size_t i = 0; i < kPieces; ++i) {
    offsets[i] = total_bytes;
    total_bytes += (sizes[i] + kGranule - 1) / kGranule * kGranule;
  }
  std::vector<uint8_t> file_bytes(total_bytes, 0);
  uint32_t rng = 0x51a7c3d1u;
  auto next = [&]() {
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
  };
  for (size_t p = 0; p < kPieces; ++p) {
    uint8_t* dst = file_bytes.data() + offsets[p];
    if (p % 2 == 0) {
      for (size_t i = 0; i < sizes[p]; ++i) {
        dst[i] = static_cast<uint8_t>(next());
      }
    } else {
      for (size_t i = 0; i < sizes[p] / sizeof(float); ++i) {
        const float scale = 0.01f + 0.004f * (next() % 5);
        std::memcpy(dst + i * sizeof(float), &scale, sizeof(float));
      }
    }
  }
  std::string path = ::testing::TempDir() + "/moe_logits_model.XXXXXX";
  const int fd = mkstemp(path.data());
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, file_bytes.data(), file_bytes.size()),
            static_cast<ssize_t>(file_bytes.size()));
  auto* mapping = static_cast<const uint8_t*>(mmap(
      nullptr, file_bytes.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0));
  close(fd);
  ASSERT_NE(mapping, MAP_FAILED);

  // Deterministic INT8 per-channel weights for sibling + router FCs.
  std::vector<int8_t> sibling_w(static_cast<size_t>(kSiblingRows) * kD);
  std::vector<float> sibling_s(kSiblingRows);
  std::vector<int8_t> router_w(static_cast<size_t>(kExperts) * kD);
  std::vector<float> router_s(kExperts);
  for (int32_t r = 0; r < kSiblingRows; ++r) {
    sibling_s[r] = 0.01f + 0.0005f * (r % 19);
    for (int32_t c = 0; c < kD; ++c) {
      sibling_w[static_cast<size_t>(r) * kD + c] =
          static_cast<int8_t>(((r * 13 + c * 7 + 5) % 121) - 60);
    }
  }
  for (int32_t e = 0; e < kExperts; ++e) {
    router_s[e] = 0.015f + 0.0004f * (e % 23);
    for (int32_t c = 0; c < kD; ++c) {
      router_w[static_cast<size_t>(e) * kD + c] =
          static_cast<int8_t>(((e * 29 + c * 11 + 3) % 125) - 62);
    }
  }

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  const auto tensor = [&](const std::string& name, LiteRtElementType type,
                          const std::vector<int32_t>& dims) -> LiteRtTensorT& {
    auto& value = graph.EmplaceTensor();
    value.SetName(name);
    value.SetType(MakeRankedTensorType(type, dims));
    return value;
  };
  const auto view = [&](const std::string& name, LiteRtElementType type,
                        const std::vector<int32_t>& dims, size_t offset,
                        size_t size) -> LiteRtTensorT& {
    auto& value = tensor(name, type, dims);
    SetWeightsFromUnownedBuffer(
        value.Weights(), litert::BufferRef<uint8_t>(mapping + offset, size));
    return value;
  };
  const auto constant = [&](const std::string& name, LiteRtElementType type,
                            const std::vector<int32_t>& dims, const void* data,
                            size_t size) -> LiteRtTensorT& {
    auto& value = tensor(name, type, dims);
    SetWeightsFromUnownedBuffer(
        value.Weights(),
        litert::BufferRef<uint8_t>(static_cast<const uint8_t*>(data), size));
    return value;
  };
  const auto op =
      [&](LiteRtOpCode code, std::initializer_list<LiteRtTensorT*> inputs,
          std::initializer_list<LiteRtTensorT*> outputs) -> LiteRtOpT& {
    auto& value = graph.EmplaceOp();
    value.SetOpCode(code);
    for (auto* input : inputs) litert::internal::AttachInput(input, value);
    for (auto* output : outputs) litert::internal::AttachOutput(output, value);
    return value;
  };
  const auto int8_fc = [&](LiteRtTensorT& in_t, const std::string& name,
                           int32_t rows_out, const std::vector<int8_t>& w_data,
                           const std::vector<float>& s_data) -> LiteRtTensorT& {
    auto& w = constant(name + "_w", kLiteRtElementTypeInt8, {rows_out, kD},
                       w_data.data(), w_data.size());
    const std::vector<int64_t> zps(rows_out, 0);
    w.SetQarams(
        MakePerChannelQuantization(s_data, zps, /*quantized_dim=*/0, w));
    auto& y = tensor(name + "_y", kLiteRtElementTypeFloat32,
                     {1, opts.rows, rows_out});
    auto& fc = op(kLiteRtOpCodeTflFullyConnected, {&in_t, &w}, {&y});
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(u));
    return y;
  };

  auto& x = tensor("x", kLiteRtElementTypeFloat32, {1, opts.rows, kD});
  graph.Inputs().push_back(&x);
  LiteRtTensorT* sibling_out = nullptr;
  LiteRtTensorT* logits_t = nullptr;
  if (opts.direct_logits_input) {
    logits_t = &tensor("logits_in", kLiteRtElementTypeFloat32,
                       {1, opts.rows, kExperts});
    graph.Inputs().push_back(logits_t);
  } else {
    sibling_out = &int8_fc(x, "sibling", kSiblingRows, sibling_w, sibling_s);
    logits_t = &int8_fc(x, "router", kExperts, router_w, router_s);
  }

  auto& probs =
      tensor("probs", kLiteRtElementTypeFloat32, {1, opts.rows, kExperts});
  auto& sm = op(kLiteRtOpCodeTflSoftmax, {logits_t}, {&probs});
  tflite::SoftmaxOptionsT sm_options;
  sm_options.beta = opts.softmax_beta;
  tflite::BuiltinOptionsUnion sm_u;
  sm_u.Set(std::move(sm_options));
  litert::internal::SetTflOptions(sm, std::move(sm_u));

  const int32_t k_val = kTopK;
  const int32_t sum_axis = 2;
  auto& k_t = constant("k", kLiteRtElementTypeInt32, {}, &k_val, sizeof(k_val));
  auto& top_values =
      tensor("top_values", kLiteRtElementTypeFloat32, {1, opts.rows, kTopK});
  auto& top_indices =
      tensor("top_indices", kLiteRtElementTypeInt32, {1, opts.rows, kTopK});
  auto& topk =
      op(kLiteRtOpCodeTflTopkV2, {&probs, &k_t}, {&top_values, &top_indices});
  tflite::BuiltinOptionsUnion topk_u;
  topk_u.Set(tflite::TopKV2OptionsT{});
  litert::internal::SetTflOptions(topk, std::move(topk_u));

  LiteRtTensorT* top_weights = &top_values;
  if (opts.renormalize) {
    auto& axis_t = constant("axis", kLiteRtElementTypeInt32, {1}, &sum_axis,
                            sizeof(sum_axis));
    auto& total = tensor("total", kLiteRtElementTypeFloat32, {1, opts.rows, 1});
    auto& sum = op(kLiteRtOpCodeTflSum, {&top_values, &axis_t}, {&total});
    tflite::ReducerOptionsT sum_options;
    sum_options.keep_dims = true;
    tflite::BuiltinOptionsUnion sum_u;
    sum_u.Set(std::move(sum_options));
    litert::internal::SetTflOptions(sum, std::move(sum_u));
    top_weights = &tensor("top_weights", kLiteRtElementTypeFloat32,
                          {1, opts.rows, kTopK});
    auto& div = op(kLiteRtOpCodeTflDiv, {&top_values, &total}, {top_weights});
    tflite::BuiltinOptionsUnion div_u;
    div_u.Set(tflite::DivOptionsT{});
    litert::internal::SetTflOptions(div, std::move(div_u));
  }

  auto expert_piece =
      [&](const std::string& name, Piece piece, int32_t rows_w,
          int32_t cols_w) -> std::pair<LiteRtTensorT*, LiteRtTensorT*> {
    auto& w = view(name, kLiteRtElementTypeInt4, {rows_w, kExperts, 1, cols_w},
                   offsets[piece], sizes[piece]);
    auto& s = view(name + "_s", kLiteRtElementTypeFloat32,
                   {rows_w, kExperts, 1, cols_w / kBlock}, offsets[piece + 1],
                   sizes[piece + 1]);
    return {&w, &s};
  };
  const auto eg = expert_piece("eg", kExpertGateW, kHidden, kD);
  const auto eu = expert_piece("eu", kExpertUpW, kHidden, kD);
  const auto ed = expert_piece("ed", kExpertDownW, kD, kHidden);
  auto& es =
      constant("es", kLiteRtElementTypeFloat32, {1, 1, 1, kExperts},
               expert_scales.data(), expert_scales.size() * sizeof(float));
  auto& moe_out =
      tensor("moe_out", kLiteRtElementTypeFloat32, {1, opts.rows, kD});
  auto& moe = op(kLiteRtOpCodeTflCustom,
                 {&x, top_weights, &top_indices, eg.first, eg.second, eu.first,
                  eu.second, ed.first, ed.second, &es},
                 {&moe_out});
  moe.SetCustomCode("moe");
  flexbuffers::Builder moe_opts;
  const auto map = moe_opts.StartMap();
  moe_opts.String("activation", "silu");
  moe_opts.Int("hidden_dim", kHidden);
  moe_opts.Int("model_dim", kD);
  moe_opts.Int("num_active_experts", kTopK);
  moe_opts.Int("num_experts", kExperts);
  moe_opts.String("weight_type", "int4");
  moe_opts.EndMap(map);
  moe_opts.Finish();
  moe.SetCustomOptions(moe_opts.GetBuffer().data(),
                       moe_opts.GetBuffer().size());

  graph.Outputs().push_back(&moe_out);
  if (sibling_out != nullptr) graph.Outputs().push_back(sibling_out);
  if (opts.extra_topk_consumer) graph.Outputs().push_back(&top_values);

  auto store = litert::nvidia::TensorRtWeightStoreBuilder::Create(
      path, kGranule, /*segment_bytes=*/kGranule);
  ASSERT_TRUE(store.HasValue()) << store.Error().Message();

  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "cuda_gemv", 1);
  if (opts.disable_logits_switch) {
    setenv("LITERT_NVIDIA_TENSORRT_FUSE_MOE_LOGITS_ROUTING", "0", 1);
  } else {
    unsetenv("LITERT_NVIDIA_TENSORRT_FUSE_MOE_LOGITS_ROUTING");
  }
  if (opts.disable_router_switch) {
    setenv("LITERT_NVIDIA_TENSORRT_FUSE_MOE_ROUTER", "0", 1);
  } else {
    unsetenv("LITERT_NVIDIA_TENSORRT_FUSE_MOE_ROUTER");
  }
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph), {},
      store->get());
  unsetenv("LITERT_NVIDIA_TENSORRT_FUSE_MOE_LOGITS_ROUTING");
  unsetenv("LITERT_NVIDIA_TENSORRT_FUSE_MOE_ROUTER");
  setenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0", 1);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  litert::nvidia::SetMoeArenaLoadingEnabled(true);
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  out->layers =
      inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);

  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  void* d_x = nullptr;
  void* d_logits = nullptr;
  void* d_moe = nullptr;
  void* d_sib = nullptr;
  void* d_extra = nullptr;
  const size_t x_bytes = input_x.size() * sizeof(float);
  ASSERT_EQ(cudaMalloc(&d_x, x_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x, input_x.data(), x_bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_x));
  if (opts.direct_logits_input) {
    const size_t l_bytes = direct_logits.size() * sizeof(float);
    ASSERT_EQ(cudaMalloc(&d_logits, l_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_logits, direct_logits.data(), l_bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[1].c_str(), d_logits));
  }
  ASSERT_EQ(cudaMalloc(&d_moe, x_bytes), cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_moe));
  size_t out_idx = 1;
  const size_t sib_bytes =
      static_cast<size_t>(opts.rows) * kSiblingRows * sizeof(float);
  if (sibling_out != nullptr) {
    ASSERT_EQ(cudaMalloc(&d_sib, sib_bytes), cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(
        built->output_names[out_idx++].c_str(), d_sib));
  }
  if (opts.extra_topk_consumer) {
    ASSERT_EQ(cudaMalloc(&d_extra, static_cast<size_t>(opts.rows) * kTopK *
                                       sizeof(float)),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(
        built->output_names[out_idx++].c_str(), d_extra));
  }
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  out->moe_out.resize(input_x.size());
  ASSERT_EQ(
      cudaMemcpy(out->moe_out.data(), d_moe, x_bytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  if (sibling_out != nullptr) {
    out->sibling_out.resize(static_cast<size_t>(opts.rows) * kSiblingRows);
    ASSERT_EQ(cudaMemcpy(out->sibling_out.data(), d_sib, sib_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  if (d_extra != nullptr) EXPECT_EQ(cudaFree(d_extra), cudaSuccess);
  if (d_sib != nullptr) EXPECT_EQ(cudaFree(d_sib), cudaSuccess);
  EXPECT_EQ(cudaFree(d_moe), cudaSuccess);
  if (d_logits != nullptr) EXPECT_EQ(cudaFree(d_logits), cudaSuccess);
  EXPECT_EQ(cudaFree(d_x), cudaSuccess);
  litert::nvidia::SetMoeArenaLoadingEnabled(false);
  munmap(const_cast<uint8_t*>(mapping), file_bytes.size());
  unlink(path.c_str());
}

}  // namespace

TEST(TensorRtGraphBuilderTest,
     MoeLogitsRoutedFusesGemvGroupAndMatchesSeparate) {
  if (!litert::nvidia::TensorRtWeightHoldersSupported()) {
    GTEST_SKIP() << "Needs the weight placeholders of TensorRT-RTX 1.7.";
  }
  constexpr int32_t kD = 128;
  constexpr int32_t kExperts = 256;
  std::vector<float> expert_scales(kExperts);
  for (int32_t e = 0; e < kExperts; ++e) {
    expert_scales[e] = 0.6f + 0.003f * e;
  }

  for (const int32_t rows : {1, 4, 128}) {
    for (const bool renormalize : {true, false}) {
      if (rows != 1 && !renormalize) continue;
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " renormalize=" << renormalize);
      std::vector<float> input_x(static_cast<size_t>(rows) * kD);
      for (size_t i = 0; i < input_x.size(); ++i) {
        const int centered =
            static_cast<int>((i * 19 + static_cast<size_t>(rows) * 5) % 23) -
            11;
        input_x[i] = 0.125f * static_cast<float>(centered);
      }
      LogitsMoeTestOptions on_opts;
      on_opts.rows = rows;
      on_opts.renormalize = renormalize;
      LogitsMoeTestOptions off_opts = on_opts;
      off_opts.disable_logits_switch = true;

      LogitsMoeRunResult on_res, off_res;
      ASSERT_NO_FATAL_FAILURE(RunLogitsRoutedMoeGraph(on_opts, input_x, {},
                                                      expert_scales, &on_res));
      ASSERT_NO_FATAL_FAILURE(RunLogitsRoutedMoeGraph(off_opts, input_x, {},
                                                      expert_scales, &off_res));

      EXPECT_NE(on_res.layers.find("cuda_moe_"), std::string::npos)
          << on_res.layers;
      if (rows <= 8) {
        EXPECT_NE(on_res.layers.find("cuda_subbyte_gemv_group_"),
                  std::string::npos)
            << on_res.layers;
        EXPECT_EQ(on_res.layers.find("Topk"), std::string::npos)
            << on_res.layers;
        EXPECT_EQ(on_res.layers.find("MaxrSubExpSumDiv"), std::string::npos)
            << on_res.layers;
        EXPECT_EQ(on_res.layers.find("CastCastSumCastDivCast"),
                  std::string::npos)
            << on_res.layers;
      }
      // Sibling FC slice is unchanged and stays finite with non-trivial energy.
      EXPECT_EQ(on_res.sibling_out, off_res.sibling_out);
      double sibling_energy = 0.0;
      for (size_t i = 0; i < on_res.sibling_out.size(); ++i) {
        ASSERT_TRUE(std::isfinite(on_res.sibling_out[i])) << i;
        sibling_energy += std::fabs(on_res.sibling_out[i]);
      }
      EXPECT_GT(sibling_energy, 1e-2);
      EXPECT_LT(sibling_energy, 1e6 * rows);
      ASSERT_EQ(on_res.moe_out.size(), off_res.moe_out.size());
      double energy = 0.0;
      for (size_t i = 0; i < on_res.moe_out.size(); ++i) {
        ASSERT_TRUE(std::isfinite(on_res.moe_out[i])) << i;
        energy += std::fabs(on_res.moe_out[i]);
        EXPECT_NEAR(on_res.moe_out[i], off_res.moe_out[i],
                    2e-2f * (1.0f + std::fabs(off_res.moe_out[i])))
            << "index " << i;
      }
      EXPECT_GT(energy, 1e-2);
      EXPECT_LT(energy, 1e6 * rows);
    }
  }

  // Negative tests: router switch off, extra topk consumer, non-1.0 beta.
  std::vector<float> input_x(kD, 0.25f);
  for (int neg = 0; neg < 3; ++neg) {
    LogitsMoeTestOptions opts;
    opts.rows = 1;
    if (neg == 0) opts.disable_router_switch = true;
    if (neg == 1) opts.extra_topk_consumer = true;
    if (neg == 2) opts.softmax_beta = 2.0f;
    LogitsMoeRunResult res;
    ASSERT_NO_FATAL_FAILURE(
        RunLogitsRoutedMoeGraph(opts, input_x, {}, expert_scales, &res));
    EXPECT_NE(res.layers.find("cuda_moe_"), std::string::npos);
    EXPECT_NE(res.layers.find("Topk"), std::string::npos)
        << "neg=" << neg << " layers=" << res.layers;
  }
}

// Verifies TensorRT's ITopKLayer tie-breaking order on equal BF16 softmax
// probabilities matches RouteRow (lower index first), and checks that our
// logits-routed MoE plugin agrees with standalone TensorRT routing on ties.
TEST(TensorRtGraphBuilderTest, MoeLogitsRoutedMatchesTensorRtTopKTieOrder) {
  if (!litert::nvidia::TensorRtWeightHoldersSupported()) {
    GTEST_SKIP() << "Needs the weight placeholders of TensorRT-RTX 1.7.";
  }
  constexpr int32_t kD = 128;
  constexpr int32_t kExperts = 256;
  constexpr int32_t kTopK = 8;

  // Craft BF16 logits with exact ties (experts 30..33 at 2.0f) and a near-tie
  // pair (expert 10 = 0x3d88, expert 20 = 0x3d89) that rounds to the same BF16
  // softmax probability (0x3a03) behind 7 dominant experts (0..6).
  auto from_bf16 = [](uint16_t h) -> float {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
  };
  std::vector<float> tied_logits(kExperts, -10.0f);
  for (int e = 0; e < 7; ++e) tied_logits[e] = 6.0f - 0.1f * e;
  tied_logits[10] = from_bf16(0x3d88u);
  tied_logits[20] = from_bf16(0x3d89u);

  // 1. Directly run TensorRT's addSoftMax -> addCast(kFLOAT) -> addTopK on
  //    exact-tie and BF16-rounded-tie inputs to verify TopK tie order on GPU.
  {
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(
            1U << static_cast<uint32_t>(
                nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)));
    ASSERT_NE(network, nullptr);
    auto* in_t = network->addInput("logits", nvinfer1::DataType::kFLOAT,
                                   nvinfer1::Dims3{1, 1, kExperts});
    auto* to_bf16 = network->addCast(*in_t, nvinfer1::DataType::kBF16);
    auto* sm = network->addSoftMax(*to_bf16->getOutput(0));
    sm->setAxes(1U << 2);
    auto* to_f32 =
        network->addCast(*sm->getOutput(0), nvinfer1::DataType::kFLOAT);
    auto* topk = network->addTopK(
        *to_f32->getOutput(0), nvinfer1::TopKOperation::kMAX, kTopK, 1U << 2);
    topk->getOutput(0)->setName("vals");
    topk->getOutput(1)->setName("idx");
    network->markOutput(*topk->getOutput(0));
    network->markOutput(*topk->getOutput(1));
    std::unique_ptr<nvinfer1::IBuilderConfig> cfg(
        builder->createBuilderConfig());
    std::unique_ptr<nvinfer1::IHostMemory> plan(
        builder->buildSerializedNetwork(*network, *cfg));
    ASSERT_NE(plan, nullptr);
    std::unique_ptr<nvinfer1::IRuntime> rt(
        nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> eng(
        rt->deserializeCudaEngine(plan->data(), plan->size()));
    ASSERT_NE(eng, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        eng->createExecutionContext());
    ASSERT_NE(ctx, nullptr);

    void *d_in = nullptr, *d_vals = nullptr, *d_idx = nullptr;
    ASSERT_EQ(cudaMalloc(&d_in, kExperts * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_vals, kTopK * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_idx, kTopK * sizeof(int32_t)), cudaSuccess);
    ASSERT_TRUE(ctx->setTensorAddress("logits", d_in));
    ASSERT_TRUE(ctx->setTensorAddress("vals", d_vals));
    ASSERT_TRUE(ctx->setTensorAddress("idx", d_idx));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    // Check BF16-rounded near-tie: expert 10 must beat expert 20.
    ASSERT_EQ(cudaMemcpy(d_in, tied_logits.data(), kExperts * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(ctx->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<int32_t> got_idx(kTopK);
    ASSERT_EQ(cudaMemcpy(got_idx.data(), d_idx, kTopK * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(got_idx[7], 10);

    // Check exact equal-logit ties (experts 30, 31, 32, 33, 34, 35, 36, 37,
    // 38, 39 all equal -> must select 30..37 in ascending index order).
    std::vector<float> exact_ties(kExperts, -10.0f);
    for (int e = 30; e < 40; ++e) exact_ties[e] = 2.0f;
    ASSERT_EQ(cudaMemcpy(d_in, exact_ties.data(), kExperts * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(ctx->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_idx.data(), d_idx, kTopK * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int j = 0; j < kTopK; ++j) {
      EXPECT_EQ(got_idx[j], 30 + j) << "tie slot " << j;
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(d_idx), cudaSuccess);
    EXPECT_EQ(cudaFree(d_vals), cudaSuccess);
    EXPECT_EQ(cudaFree(d_in), cudaSuccess);
  }

  // 2. Compare logits-routed MoE plugin vs standalone TensorRT routing on
  //    exact equal-logit ties (experts 30..39 all 2.0f -> 30..37 in ascending
  //    index order), with strongly distinct scales on selected vs unselected.
  std::vector<float> input_x(kD);
  for (int i = 0; i < kD; ++i) input_x[i] = 0.2f * ((i % 7) - 3);
  std::vector<float> exact_ties(kExperts, -10.0f);
  for (int e = 30; e < 40; ++e) exact_ties[e] = 2.0f;
  std::vector<float> tie_scales(kExperts, 1.0f);
  for (int e = 30; e < 38; ++e) tie_scales[e] = 4.0f;
  for (int e = 38; e < 40; ++e) tie_scales[e] = -4.0f;

  LogitsMoeTestOptions on_opts;
  on_opts.rows = 1;
  on_opts.direct_logits_input = true;
  LogitsMoeTestOptions off_opts = on_opts;
  off_opts.disable_logits_switch = true;

  LogitsMoeRunResult on_res, off_res;
  ASSERT_NO_FATAL_FAILURE(RunLogitsRoutedMoeGraph(on_opts, input_x, exact_ties,
                                                  tie_scales, &on_res));
  ASSERT_NO_FATAL_FAILURE(RunLogitsRoutedMoeGraph(off_opts, input_x, exact_ties,
                                                  tie_scales, &off_res));
  EXPECT_EQ(on_res.layers.find("Topk"), std::string::npos) << on_res.layers;
  ASSERT_EQ(on_res.moe_out.size(), off_res.moe_out.size());
  double energy = 0.0;
  for (size_t i = 0; i < on_res.moe_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(on_res.moe_out[i])) << i;
    energy += std::fabs(on_res.moe_out[i]);
    EXPECT_NEAR(on_res.moe_out[i], off_res.moe_out[i],
                2e-2f * (1.0f + std::fabs(off_res.moe_out[i])))
        << "index " << i;
  }
  EXPECT_GT(energy, 1e-2);
  EXPECT_LT(energy, 1e6);

  // 3. On the BF16-softmax-colliding near-tie (expert 10 = 0x3d88 < expert 20
  //    = 0x3d89), FP32 routing selects the higher logit (expert 20) instead of
  //    colliding in BF16 to expert 10: flipping expert 10's scale leaves the
  //    output bit-identical, while flipping expert 20's scale changes it.
  std::vector<float> scales_a(kExperts, 1.0f);
  scales_a[10] = 6.0f;
  scales_a[20] = -6.0f;
  std::vector<float> scales_flip_10 = scales_a;
  scales_flip_10[10] = -6.0f;
  std::vector<float> scales_flip_20 = scales_a;
  scales_flip_20[20] = 6.0f;

  LogitsMoeRunResult res_a, res_flip_10, res_flip_20;
  ASSERT_NO_FATAL_FAILURE(
      RunLogitsRoutedMoeGraph(on_opts, input_x, tied_logits, scales_a, &res_a));
  ASSERT_NO_FATAL_FAILURE(RunLogitsRoutedMoeGraph(
      on_opts, input_x, tied_logits, scales_flip_10, &res_flip_10));
  ASSERT_NO_FATAL_FAILURE(RunLogitsRoutedMoeGraph(
      on_opts, input_x, tied_logits, scales_flip_20, &res_flip_20));
  EXPECT_EQ(res_a.moe_out, res_flip_10.moe_out);
  EXPECT_NE(res_a.moe_out, res_flip_20.moe_out);
}

TEST(TensorRtGraphBuilderTest,
     LocalKvFastWriteFusesFp16KvAndInPlaceRingUpdate) {
  struct ScopedEnv {
    explicit ScopedEnv(const char* name, const char* value) : name_(name) {
      if (const char* prev = std::getenv(name_)) {
        had_prev_ = true;
        prev_ = prev;
      }
      if (value == nullptr) {
        unsetenv(name_);
      } else {
        setenv(name_, value, 1);
      }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ~ScopedEnv() {
      if (had_prev_) {
        setenv(name_, prev_.c_str(), 1);
      } else {
        unsetenv(name_);
      }
    }
    const char* name_;
    bool had_prev_ = false;
    std::string prev_;
  };

  struct RunOutput {
    std::string k_out_name;
    std::string v_out_name;
    std::string aliased_k;
    std::string aliased_v;
    std::string layers;
    std::vector<std::vector<uint16_t>> k_steps;
    std::vector<std::vector<uint16_t>> v_steps;
    std::vector<std::vector<uint16_t>> ctx_steps;
    std::vector<std::vector<float>> tap_steps;
  };

  constexpr int kHeads = 16;
  constexpr int kKvHeads = 8;
  constexpr int kDepth = 256;
  constexpr int kSeq = 1024;
  constexpr int kWidth = (kHeads + 2 * kKvHeads) * kDepth;

  const auto run_case = [&](int tokens, bool dual_consumer,
                            bool fast_write) -> RunOutput {
    RunOutput out;
    ScopedEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "1");
    ScopedEnv fast_write_env("LITERT_NVIDIA_TENSORRT_LOCAL_KV_FAST_WRITE",
                             fast_write ? nullptr : "0");
    // This test is about the cache update as a layer of its own, native or
    // the in-place plugin. With the fused KV write, on by default, the update
    // has no layer (FusedKvWriteMatchesSeparateCacheUpdate).
    ScopedEnv fuse_kv_write_env("LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE", "0");

    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto make_tensor = [&](const char* name, LiteRtElementType type,
                                 std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& tensor = graph.EmplaceTensor();
      tensor.SetType(MakeRankedTensorType(type, std::move(dims)));
      tensor.SetName(name);
      return tensor;
    };
    const auto add_input = [&](const char* name, LiteRtElementType type,
                               std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& tensor = make_tensor(name, type, std::move(dims));
      graph.Inputs().push_back(&tensor);
      return tensor;
    };
    const auto add_output = [&](const char* name, LiteRtElementType type,
                                std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& tensor = make_tensor(name, type, std::move(dims));
      graph.Outputs().push_back(&tensor);
      return tensor;
    };
    const auto add_composite =
        [&](const char* name, flexbuffers::Builder* attributes) -> LiteRtOpT& {
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT comp;
      comp.name = name;
      if (attributes != nullptr) {
        comp.composite_attributes = attributes->GetBuffer();
      }
      tflite::BuiltinOptions2Union options;
      options.Set(std::move(comp));
      litert::internal::SetTflOptions2(op, std::move(options));
      return op;
    };

    auto& x = add_input("x", kLiteRtElementTypeBFloat16, {1, tokens, kWidth});
    auto& position = add_input("position", kLiteRtElementTypeInt32, {tokens});
    std::vector<float> q_scale_vals(kDepth), k_scale_vals(kDepth);
    for (int d = 0; d < kDepth; ++d) {
      q_scale_vals[d] = 0.9f + 0.01f * static_cast<float>(d % 13);
      k_scale_vals[d] = (dual_consumer && (d == 0 || d == kDepth / 2))
                            ? 0.0f
                            : 1.1f + 0.02f * static_cast<float>(d % 11);
    }
    auto& q_scale = make_tensor("q_scale", kLiteRtElementTypeFloat32, {kDepth});
    SetWeightsFromUnownedBuffer(
        q_scale.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(q_scale_vals.data()),
            q_scale_vals.size() * sizeof(float)));
    auto& k_scale = make_tensor("k_scale", kLiteRtElementTypeFloat32, {kDepth});
    SetWeightsFromUnownedBuffer(
        k_scale.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(k_scale_vals.data()),
            k_scale_vals.size() * sizeof(float)));

    const int k_cache_input_idx = static_cast<int>(graph.Inputs().size());
    auto& k_cache = add_input("k_cache", kLiteRtElementTypeFloat16,
                              {1, kKvHeads, kSeq, kDepth});
    const int v_cache_input_idx = static_cast<int>(graph.Inputs().size());
    auto& v_cache = add_input("v_cache", kLiteRtElementTypeFloat16,
                              {1, kKvHeads, kDepth, kSeq});
    auto& k_start = add_input("k_start", kLiteRtElementTypeInt32, {4});
    auto& v_start = add_input("v_start", kLiteRtElementTypeInt32, {4});
    auto& mask =
        add_input("mask", kLiteRtElementTypeBool, {1, 1, tokens, kSeq});
    auto& params = add_input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});

    auto& q = make_tensor("q", kLiteRtElementTypeBFloat16,
                          {1, kHeads, tokens, kDepth});
    auto& k = make_tensor("k", kLiteRtElementTypeBFloat16,
                          {1, kKvHeads, tokens, kDepth});
    auto& v = make_tensor("v", kLiteRtElementTypeBFloat16,
                          {1, kKvHeads, tokens, kDepth});
    flexbuffers::Builder rope_attr;
    const auto rope_map = rope_attr.StartMap();
    rope_attr.Int("num_heads", kHeads);
    rope_attr.Int("num_kv_heads", kKvHeads);
    rope_attr.Int("head_dim", kDepth);
    rope_attr.Bool("has_v_norm", !dual_consumer);
    rope_attr.Float("epsilon", 1e-6f);
    rope_attr.Float("min_timescale", 1.0f);
    rope_attr.Float("max_timescale", 10000.0f);
    rope_attr.Float("proportion", 1.0f);
    rope_attr.EndMap(rope_map);
    rope_attr.Finish();
    auto& rope = add_composite("odml.qkv_norm_rope", &rope_attr);
    for (LiteRtTensorT* t : {&x, &position, &q_scale, &k_scale}) {
      litert::internal::AttachInput(t, rope);
    }
    for (LiteRtTensorT* t : {&q, &k, &v}) {
      litert::internal::AttachOutput(t, rope);
    }

    auto& k_out = add_output("k_out", kLiteRtElementTypeFloat16,
                             {1, kKvHeads, kSeq, kDepth});
    auto& v_out = add_output("v_out", kLiteRtElementTypeFloat16,
                             {1, kKvHeads, kDepth, kSeq});
    auto& context_out = add_output("context", kLiteRtElementTypeFloat16,
                                   {1, kHeads, tokens, kDepth});

    flexbuffers::Builder cache_attr;
    const auto cache_map = cache_attr.StartMap();
    cache_attr.Bool("is_ring_buffer", true);
    cache_attr.Int("cache_size", kSeq);
    cache_attr.Int("head_size", kDepth);
    cache_attr.EndMap(cache_map);
    cache_attr.Finish();
    auto& update = add_composite("odml.cache_update", &cache_attr);
    for (LiteRtTensorT* t :
         {&k, &v, &params, &k_cache, &v_cache, &k_start, &v_start}) {
      litert::internal::AttachInput(t, update);
    }
    litert::internal::AttachOutput(&k_out, update);
    litert::internal::AttachOutput(&v_out, update);

    auto& sdpa = add_composite("odml.sdpa_transposed", nullptr);
    for (LiteRtTensorT* t : {&q, &k_out, &v_out, &mask, &params}) {
      litert::internal::AttachInput(t, sdpa);
    }
    litert::internal::AttachOutput(&context_out, sdpa);

    LiteRtTensorT* tap_out = nullptr;
    if (dual_consumer) {
      tap_out = &add_output("kv_tap", kLiteRtElementTypeFloat32,
                            {1, kKvHeads, tokens, kDepth});
      auto& add = graph.EmplaceOp();
      add.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::BuiltinOptionsUnion add_opts;
      add_opts.Set(tflite::AddOptionsT{});
      litert::internal::SetTflOptions(add, std::move(add_opts));
      litert::internal::AttachInput(&k, add);
      litert::internal::AttachInput(&v, add);
      litert::internal::AttachOutput(tap_out, add);
    }

    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
    EXPECT_TRUE(built.HasValue()) << built.Error().Message();
    if (!built.HasValue()) return out;

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> rt(
        nvinfer1::createInferRuntime(logger));
    EXPECT_NE(rt, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        rt->deserializeCudaEngine(built->engine.data(), built->engine.size()));
    EXPECT_NE(engine, nullptr);
    if (!engine) return out;

    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    EXPECT_NE(inspector, nullptr);
    out.layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kJSON);
    out.k_out_name = built->output_names[0];
    out.v_out_name = built->output_names[1];
    if (const char* a = engine->getAliasedInputTensor(out.k_out_name.c_str())) {
      out.aliased_k = a;
    }
    if (const char* a = engine->getAliasedInputTensor(out.v_out_name.c_str())) {
      out.aliased_v = a;
    }
    if (tokens > 1 && fast_write) {
      EXPECT_EQ(litert::nvidia::InPlaceStateInput(out.k_out_name),
                k_cache_input_idx);
      EXPECT_EQ(litert::nvidia::InPlaceStateInput(out.v_out_name),
                v_cache_input_idx);
      EXPECT_TRUE(litert::nvidia::IsTransposedValueCacheTensor(out.v_out_name));
    }

    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        engine->createExecutionContext());
    EXPECT_NE(ctx, nullptr);

    const size_t x_count = static_cast<size_t>(tokens) * kWidth;
    const size_t cache_count = static_cast<size_t>(kKvHeads) * kSeq * kDepth;
    const size_t ctx_count = static_cast<size_t>(kHeads) * tokens * kDepth;
    const size_t tap_count = static_cast<size_t>(kKvHeads) * tokens * kDepth;

    std::vector<uint16_t> x_host(x_count);
    for (size_t i = 0; i < x_count; ++i) {
      x_host[i] =
          FloatToBf16(static_cast<float>((i * 29 + 7) % 199) / 47.0f - 2.1f);
    }
    if (dual_consumer) {
      // Encode BF16 0x3280 (~1.49e-8f) into V row 0 col 0: representable in
      // BF16, rounds to 0.0f in FP16. Combined with k_scale[0] = 0.0f,
      // kv_tap[0] stays nonzero iff QkvNormRope emitted BF16 instead of FP16.
      const size_t v_base = static_cast<size_t>(kHeads + kKvHeads) * kDepth;
      x_host[v_base] = 0x3280u;
    }
    std::vector<uint16_t> k_cache_init(cache_count), v_cache_init(cache_count);
    for (size_t i = 0; i < cache_count; ++i) {
      k_cache_init[i] = Fp16Bits(static_cast<float>((i % 97) - 48) * 0.02f);
      v_cache_init[i] =
          Fp16Bits(static_cast<float>(((i * 5) % 89) - 44) * 0.02f);
    }

    void *d_x = nullptr, *d_pos = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    void *d_ks = nullptr, *d_vs = nullptr, *d_mask = nullptr, *d_p = nullptr;
    void *d_ctx = nullptr, *d_tap = nullptr;
    EXPECT_EQ(cudaMalloc(&d_x, x_count * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_pos, tokens * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_kc, cache_count * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_vc, cache_count * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ks, 4 * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_vs, 4 * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_mask, static_cast<size_t>(tokens) * kSeq),
              cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_p, 7 * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ctx, ctx_count * 2), cudaSuccess);
    if (dual_consumer) {
      EXPECT_EQ(cudaMalloc(&d_tap, tap_count * sizeof(float)), cudaSuccess);
    }

    EXPECT_EQ(
        cudaMemcpy(d_x, x_host.data(), x_count * 2, cudaMemcpyHostToDevice),
        cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_kc, k_cache_init.data(), cache_count * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_vc, v_cache_init.data(), cache_count * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    EXPECT_TRUE(ctx->setTensorAddress(built->input_names[0].c_str(), d_x));
    EXPECT_TRUE(ctx->setTensorAddress(built->input_names[1].c_str(), d_pos));
    EXPECT_TRUE(ctx->setTensorAddress(
        built->input_names[k_cache_input_idx].c_str(), d_kc));
    EXPECT_TRUE(ctx->setTensorAddress(
        built->input_names[v_cache_input_idx].c_str(), d_vc));
    EXPECT_TRUE(ctx->setTensorAddress(built->input_names[4].c_str(), d_ks));
    EXPECT_TRUE(ctx->setTensorAddress(built->input_names[5].c_str(), d_vs));
    EXPECT_TRUE(ctx->setTensorAddress(built->input_names[6].c_str(), d_mask));
    EXPECT_TRUE(ctx->setTensorAddress(built->input_names[7].c_str(), d_p));
    EXPECT_TRUE(ctx->setTensorAddress(out.k_out_name.c_str(), d_kc));
    EXPECT_TRUE(ctx->setTensorAddress(out.v_out_name.c_str(), d_vc));
    EXPECT_TRUE(ctx->setTensorAddress(built->output_names[2].c_str(), d_ctx));
    if (dual_consumer) {
      EXPECT_TRUE(ctx->setTensorAddress(built->output_names[3].c_str(), d_tap));
    }

    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    const std::vector<std::pair<int32_t, int32_t>> steps =
        tokens == 1
            ? std::vector<std::pair<int32_t, int32_t>>{{12, 1}, {400, 1}}
            : std::vector<std::pair<int32_t, int32_t>>{{12, 5}, {2045, 2}};
    for (const auto& [pos0, valid] : steps) {
      std::vector<int32_t> pos_host(tokens);
      for (int t = 0; t < tokens; ++t) pos_host[t] = pos0 + t;
      const int slot0 = pos0 % kSeq;
      const std::array<int32_t, 4> ks_host = {0, 0, slot0, 0};
      const std::array<int32_t, 4> vs_host = {0, 0, 0, slot0};
      const std::array<int32_t, 7> p_host = {pos0, kSeq, kSeq, valid, 0, 0, 0};
      std::vector<uint8_t> mask_host(static_cast<size_t>(tokens) * kSeq, 1);
      for (int t = 0; t < tokens; ++t) {
        for (int later = t + 1; later < tokens; ++later) {
          mask_host[static_cast<size_t>(t) * kSeq + ((pos0 + later) % kSeq)] =
              0;
        }
      }
      EXPECT_EQ(cudaMemcpy(d_pos, pos_host.data(), tokens * sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(d_ks, ks_host.data(), 16, cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(d_vs, vs_host.data(), 16, cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(d_p, p_host.data(), 28, cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(d_mask, mask_host.data(), mask_host.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      EXPECT_TRUE(ctx->enqueueV3(stream));
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      std::vector<uint16_t> k_got(cache_count), v_got(cache_count),
          ctx_got(ctx_count);
      EXPECT_EQ(cudaMemcpy(k_got.data(), d_kc, cache_count * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(v_got.data(), d_vc, cache_count * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ctx_got.data(), d_ctx, ctx_count * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      out.k_steps.push_back(std::move(k_got));
      out.v_steps.push_back(std::move(v_got));
      out.ctx_steps.push_back(std::move(ctx_got));
      if (dual_consumer) {
        std::vector<float> tap_got(tap_count);
        EXPECT_EQ(cudaMemcpy(tap_got.data(), d_tap, tap_count * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        out.tap_steps.push_back(std::move(tap_got));
      }
    }

    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    if (d_tap != nullptr) EXPECT_EQ(cudaFree(d_tap), cudaSuccess);
    for (void* p : {d_ctx, d_p, d_mask, d_vs, d_ks, d_vc, d_kc, d_pos, d_x}) {
      EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
    return out;
  };

  // 1. Multi-token ring verify: fast write emits FP16 KV and in-place plugin.
  const RunOutput verify_on = run_case(/*tokens=*/5, /*dual=*/false, true);
  const RunOutput verify_off = run_case(/*tokens=*/5, /*dual=*/false, false);
  EXPECT_NE(verify_on.layers.find("cache_update_in_place"), std::string::npos);
  EXPECT_EQ(verify_off.layers.find("cache_update_in_place"), std::string::npos);
  EXPECT_TRUE(verify_on.aliased_k.empty());
  EXPECT_TRUE(verify_on.aliased_v.empty());
  EXPECT_FALSE(verify_off.aliased_k.empty());
  EXPECT_FALSE(verify_off.aliased_v.empty());
  ASSERT_EQ(verify_on.ctx_steps.size(), 2u);
  for (size_t s = 0; s < verify_on.ctx_steps.size(); ++s) {
    EXPECT_EQ(verify_on.k_steps[s], verify_off.k_steps[s]);
    EXPECT_EQ(verify_on.v_steps[s], verify_off.v_steps[s]);
    EXPECT_EQ(verify_on.ctx_steps[s], verify_off.ctx_steps[s]);
  }

  // 2. Single-token ring decode: preserves native kLINEAR alias + parity.
  const RunOutput decode_on = run_case(/*tokens=*/1, /*dual=*/false, true);
  const RunOutput decode_off = run_case(/*tokens=*/1, /*dual=*/false, false);
  EXPECT_EQ(decode_on.layers.find("cache_update_in_place"), std::string::npos);
  EXPECT_FALSE(decode_on.aliased_k.empty());
  EXPECT_FALSE(decode_on.aliased_v.empty());
  ASSERT_EQ(decode_on.ctx_steps.size(), 2u);
  for (size_t s = 0; s < decode_on.ctx_steps.size(); ++s) {
    EXPECT_EQ(decode_on.k_steps[s], decode_off.k_steps[s]);
    EXPECT_EQ(decode_on.v_steps[s], decode_off.v_steps[s]);
    EXPECT_EQ(decode_on.ctx_steps[s], decode_off.ctx_steps[s]);
  }

  // 3. Dual consumer on K/V forces QkvNormRope back to BF16 KV.
  const RunOutput dual_on = run_case(/*tokens=*/5, /*dual=*/true, true);
  const RunOutput dual_off = run_case(/*tokens=*/5, /*dual=*/true, false);
  EXPECT_NE(dual_on.layers.find("cache_update_in_place"), std::string::npos);
  ASSERT_EQ(dual_on.tap_steps.size(), 2u);
  EXPECT_GT(dual_on.tap_steps[0][0], 1e-8f);
  for (size_t s = 0; s < dual_on.ctx_steps.size(); ++s) {
    EXPECT_EQ(dual_on.k_steps[s], dual_off.k_steps[s]);
    EXPECT_EQ(dual_on.v_steps[s], dual_off.v_steps[s]);
    EXPECT_EQ(dual_on.ctx_steps[s], dual_off.ctx_steps[s]);
    EXPECT_EQ(dual_on.tap_steps[s], dual_off.tap_steps[s]);
  }
}

// A decode or verify step's attention layer in the form Gemma 4 has it:
// odml.qkv_norm_rope over the fused projection, odml.cache_update of its keys
// and values into FP16 caches that are inputs and outputs of the graph, and
// odml.sdpa_transposed over the updated caches.
struct QkvCacheUpdateStep {
  // The first token's position, for the rotary embedding.
  int32_t position = 0;
  // The update's parameters and its start indices of the keys and values.
  std::array<int32_t, 7> params = {0, 0, 0, 0, 0, 0, 0};
  int32_t start_k = 0;
  int32_t start_v = 0;
  // The cache row of the step's first key, for the mask: token t sees the
  // rows before row + t in a linear cache, and every row of a ring but those
  // of the step's later tokens.
  int32_t row = 0;
};

struct QkvCacheUpdateGraph {
  int tokens = 1;
  // The update's is_ring_buffer attribute.
  bool ring = true;
  // An ADD of the keys and the values beside the update: a second reader.
  bool second_kv_reader = false;
  std::vector<QkvCacheUpdateStep> steps;
};

struct QkvCacheUpdateRun {
  bool ran = false;
  std::string layers;
  std::string k_out_name;
  std::string v_out_name;
  // The inputs that TensorRT aliases the cache outputs to (a native cache
  // update), or empty.
  std::string aliased_k;
  std::string aliased_v;
  int k_cache_input = -1;
  int v_cache_input = -1;
  // After each step: both caches (bound in place), the attention's result,
  // and the second reader's.
  std::vector<std::vector<uint16_t>> k_steps;
  std::vector<std::vector<uint16_t>> v_steps;
  std::vector<std::vector<uint16_t>> context_steps;
  std::vector<std::vector<float>> tap_steps;
};

constexpr int kQkvCacheUpdateSeq = 1024;

// Builds the graph under the environment of the caller and runs its steps
// one after the other on one pair of caches.
QkvCacheUpdateRun RunQkvCacheUpdateGraph(const QkvCacheUpdateGraph& test) {
  constexpr int kHeads = 16;
  constexpr int kKvHeads = 8;
  constexpr int kDepth = 256;
  constexpr int kSeq = kQkvCacheUpdateSeq;
  constexpr int kWidth = (kHeads + 2 * kKvHeads) * kDepth;
  const int tokens = test.tokens;
  QkvCacheUpdateRun out;
  // The activation mode of LocalKvFastWriteFusesFp16KvAndInPlaceRingUpdate,
  // whose graph this is.
  ScopedTestEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "1");

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  const auto make_tensor = [&](const char* name, LiteRtElementType type,
                               std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& tensor = graph.EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(type, std::move(dims)));
    tensor.SetName(name);
    return tensor;
  };
  const auto add_input = [&](const char* name, LiteRtElementType type,
                             std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& tensor = make_tensor(name, type, std::move(dims));
    graph.Inputs().push_back(&tensor);
    return tensor;
  };
  const auto add_output = [&](const char* name, LiteRtElementType type,
                              std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& tensor = make_tensor(name, type, std::move(dims));
    graph.Outputs().push_back(&tensor);
    return tensor;
  };
  const auto add_composite =
      [&](const char* name, flexbuffers::Builder* attributes) -> LiteRtOpT& {
    auto& op = graph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = name;
    if (attributes != nullptr) {
      composite.composite_attributes = attributes->GetBuffer();
    }
    tflite::BuiltinOptions2Union options;
    options.Set(std::move(composite));
    litert::internal::SetTflOptions2(op, std::move(options));
    return op;
  };

  // Inputs 0 to 7, in this order.
  auto& x = add_input("x", kLiteRtElementTypeBFloat16, {1, tokens, kWidth});
  auto& position = add_input("position", kLiteRtElementTypeInt32, {tokens});
  std::vector<float> q_scale_values(kDepth), k_scale_values(kDepth);
  for (int d = 0; d < kDepth; ++d) {
    q_scale_values[d] = 0.9f + 0.01f * static_cast<float>(d % 13);
    k_scale_values[d] = 1.1f + 0.02f * static_cast<float>(d % 11);
  }
  auto& q_scale = make_tensor("q_scale", kLiteRtElementTypeFloat32, {kDepth});
  SetWeightsFromUnownedBuffer(
      q_scale.Weights(),
      litert::BufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(q_scale_values.data()),
          q_scale_values.size() * sizeof(float)));
  auto& k_scale = make_tensor("k_scale", kLiteRtElementTypeFloat32, {kDepth});
  SetWeightsFromUnownedBuffer(
      k_scale.Weights(),
      litert::BufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(k_scale_values.data()),
          k_scale_values.size() * sizeof(float)));
  out.k_cache_input = static_cast<int>(graph.Inputs().size());
  auto& k_cache = add_input("k_cache", kLiteRtElementTypeFloat16,
                            {1, kKvHeads, kSeq, kDepth});
  out.v_cache_input = static_cast<int>(graph.Inputs().size());
  auto& v_cache = add_input("v_cache", kLiteRtElementTypeFloat16,
                            {1, kKvHeads, kDepth, kSeq});
  auto& k_start = add_input("k_start", kLiteRtElementTypeInt32, {4});
  auto& v_start = add_input("v_start", kLiteRtElementTypeInt32, {4});
  auto& mask = add_input("mask", kLiteRtElementTypeBool, {1, 1, tokens, kSeq});
  auto& params = add_input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});

  auto& q =
      make_tensor("q", kLiteRtElementTypeBFloat16, {1, kHeads, tokens, kDepth});
  auto& k = make_tensor("k", kLiteRtElementTypeBFloat16,
                        {1, kKvHeads, tokens, kDepth});
  auto& v = make_tensor("v", kLiteRtElementTypeBFloat16,
                        {1, kKvHeads, tokens, kDepth});
  flexbuffers::Builder rope_attributes;
  const auto rope_map = rope_attributes.StartMap();
  rope_attributes.Int("num_heads", kHeads);
  rope_attributes.Int("num_kv_heads", kKvHeads);
  rope_attributes.Int("head_dim", kDepth);
  rope_attributes.Bool("has_v_norm", true);
  rope_attributes.Float("epsilon", 1e-6f);
  rope_attributes.Float("min_timescale", 1.0f);
  rope_attributes.Float("max_timescale", 10000.0f);
  rope_attributes.Float("proportion", 1.0f);
  rope_attributes.EndMap(rope_map);
  rope_attributes.Finish();
  auto& rope = add_composite("odml.qkv_norm_rope", &rope_attributes);
  for (LiteRtTensorT* tensor : {&x, &position, &q_scale, &k_scale}) {
    litert::internal::AttachInput(tensor, rope);
  }
  for (LiteRtTensorT* tensor : {&q, &k, &v}) {
    litert::internal::AttachOutput(tensor, rope);
  }

  // Outputs 0 to 2, then the second reader's.
  auto& k_out = add_output("k_out", kLiteRtElementTypeFloat16,
                           {1, kKvHeads, kSeq, kDepth});
  auto& v_out = add_output("v_out", kLiteRtElementTypeFloat16,
                           {1, kKvHeads, kDepth, kSeq});
  auto& context_out = add_output("context", kLiteRtElementTypeFloat16,
                                 {1, kHeads, tokens, kDepth});
  flexbuffers::Builder cache_attributes;
  const auto cache_map = cache_attributes.StartMap();
  cache_attributes.Bool("is_ring_buffer", test.ring);
  cache_attributes.Int("cache_size", kSeq);
  cache_attributes.Int("head_size", kDepth);
  cache_attributes.EndMap(cache_map);
  cache_attributes.Finish();
  auto& update = add_composite("odml.cache_update", &cache_attributes);
  for (LiteRtTensorT* tensor :
       {&k, &v, &params, &k_cache, &v_cache, &k_start, &v_start}) {
    litert::internal::AttachInput(tensor, update);
  }
  litert::internal::AttachOutput(&k_out, update);
  litert::internal::AttachOutput(&v_out, update);

  auto& sdpa = add_composite("odml.sdpa_transposed", nullptr);
  for (LiteRtTensorT* tensor : {&q, &k_out, &v_out, &mask, &params}) {
    litert::internal::AttachInput(tensor, sdpa);
  }
  litert::internal::AttachOutput(&context_out, sdpa);

  if (test.second_kv_reader) {
    auto& tap = add_output("kv_tap", kLiteRtElementTypeFloat32,
                           {1, kKvHeads, tokens, kDepth});
    auto& add = graph.EmplaceOp();
    add.SetOpCode(kLiteRtOpCodeTflAdd);
    tflite::BuiltinOptionsUnion add_options;
    add_options.Set(tflite::AddOptionsT{});
    litert::internal::SetTflOptions(add, std::move(add_options));
    litert::internal::AttachInput(&k, add);
    litert::internal::AttachInput(&v, add);
    litert::internal::AttachOutput(&tap, add);
  }

  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
  EXPECT_TRUE(built.HasValue()) << built.Error().Message();
  if (!built.HasValue()) return out;
  const size_t num_inputs = 8;
  const size_t num_outputs = test.second_kv_reader ? 4 : 3;
  EXPECT_EQ(built->input_names.size(), num_inputs);
  EXPECT_EQ(built->output_names.size(), num_outputs);
  if (built->input_names.size() != num_inputs ||
      built->output_names.size() != num_outputs) {
    return out;
  }

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  EXPECT_NE(runtime, nullptr);
  if (!runtime) return out;
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  EXPECT_NE(engine, nullptr);
  if (!engine) return out;
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  EXPECT_NE(inspector, nullptr);
  if (!inspector) return out;
  out.layers =
      inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
  out.k_out_name = built->output_names[0];
  out.v_out_name = built->output_names[1];
  if (const char* aliased =
          engine->getAliasedInputTensor(out.k_out_name.c_str())) {
    out.aliased_k = aliased;
  }
  if (const char* aliased =
          engine->getAliasedInputTensor(out.v_out_name.c_str())) {
    out.aliased_v = aliased;
  }
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  EXPECT_NE(context, nullptr);
  if (!context) return out;

  const size_t x_count = static_cast<size_t>(tokens) * kWidth;
  const size_t cache_count = static_cast<size_t>(kKvHeads) * kSeq * kDepth;
  const size_t context_count = static_cast<size_t>(kHeads) * tokens * kDepth;
  const size_t tap_count = static_cast<size_t>(kKvHeads) * tokens * kDepth;
  const size_t mask_count = static_cast<size_t>(tokens) * kSeq;
  std::vector<uint16_t> k_cache_host(cache_count), v_cache_host(cache_count);
  for (size_t i = 0; i < cache_count; ++i) {
    k_cache_host[i] = Fp16Bits(static_cast<float>((i % 97) - 48) * 0.02f);
    v_cache_host[i] = Fp16Bits(static_cast<float>(((i * 5) % 89) - 44) * 0.02f);
  }
  // In the order of the inputs, then the context and the second reader's
  // output; the cache outputs are bound to the cache inputs' buffers.
  const size_t device_bytes[] = {
      x_count * 2,         tokens * sizeof(int32_t),
      cache_count * 2,     cache_count * 2,
      4 * sizeof(int32_t), 4 * sizeof(int32_t),
      mask_count,          7 * sizeof(int32_t),
      context_count * 2,   tap_count * sizeof(float)};
  std::vector<void*> device(std::size(device_bytes), nullptr);
  bool allocated = true;
  for (size_t i = 0; i < device.size(); ++i) {
    allocated &= cudaMalloc(&device[i], device_bytes[i]) == cudaSuccess;
  }
  EXPECT_TRUE(allocated);
  bool bound = allocated;
  for (size_t i = 0; bound && i < num_inputs; ++i) {
    bound &=
        context->setTensorAddress(built->input_names[i].c_str(), device[i]);
  }
  bound = bound &&
          context->setTensorAddress(out.k_out_name.c_str(),
                                    device[out.k_cache_input]) &&
          context->setTensorAddress(out.v_out_name.c_str(),
                                    device[out.v_cache_input]) &&
          context->setTensorAddress(built->output_names[2].c_str(), device[8]);
  if (test.second_kv_reader) {
    bound = bound && context->setTensorAddress(built->output_names[3].c_str(),
                                               device[9]);
  }
  EXPECT_TRUE(bound);
  cudaStream_t stream = nullptr;
  EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  bool ok =
      bound && stream != nullptr &&
      cudaMemcpy(device[out.k_cache_input], k_cache_host.data(),
                 cache_count * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
      cudaMemcpy(device[out.v_cache_input], v_cache_host.data(),
                 cache_count * 2, cudaMemcpyHostToDevice) == cudaSuccess;
  EXPECT_TRUE(ok);
  uint32_t step_index = 0;
  for (const QkvCacheUpdateStep& step : test.steps) {
    if (!ok) break;
    // New activations at every step.
    std::vector<uint16_t> x_host(x_count);
    for (size_t i = 0; i < x_count; ++i) {
      x_host[i] = FloatToBf16(
          static_cast<float>((i * 29 + 7 + 31 * step_index) % 199) / 47.0f -
          2.1f);
    }
    ++step_index;
    std::vector<int32_t> position_host(tokens);
    for (int t = 0; t < tokens; ++t) position_host[t] = step.position + t;
    const std::array<int32_t, 4> k_start_host = {0, 0, step.start_k, 0};
    const std::array<int32_t, 4> v_start_host = {0, 0, 0, step.start_v};
    std::vector<uint8_t> mask_host(mask_count, 1);
    for (int t = 0; t < tokens; ++t) {
      if (test.ring) {
        for (int later = t + 1; later < tokens; ++later) {
          mask_host[static_cast<size_t>(t) * kSeq +
                    ((step.row + later) % kSeq)] = 0;
        }
      } else {
        for (int j = step.row + t + 1; j < kSeq; ++j) {
          mask_host[static_cast<size_t>(t) * kSeq + j] = 0;
        }
      }
    }
    ok = cudaMemcpy(device[0], x_host.data(), x_count * 2,
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(device[1], position_host.data(), tokens * sizeof(int32_t),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(device[4], k_start_host.data(), sizeof(k_start_host),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(device[5], v_start_host.data(), sizeof(v_start_host),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(device[6], mask_host.data(), mask_count,
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(device[7], step.params.data(), sizeof(step.params),
                    cudaMemcpyHostToDevice) == cudaSuccess &&
         context->enqueueV3(stream) &&
         cudaStreamSynchronize(stream) == cudaSuccess;
    EXPECT_TRUE(ok);
    if (!ok) break;
    std::vector<uint16_t> k_got(cache_count), v_got(cache_count),
        context_got(context_count);
    std::vector<float> tap_got(test.second_kv_reader ? tap_count : 0);
    ok = cudaMemcpy(k_got.data(), device[out.k_cache_input], cache_count * 2,
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(v_got.data(), device[out.v_cache_input], cache_count * 2,
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(context_got.data(), device[8], context_count * 2,
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
         (!test.second_kv_reader ||
          cudaMemcpy(tap_got.data(), device[9], tap_count * sizeof(float),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    EXPECT_TRUE(ok);
    out.k_steps.push_back(std::move(k_got));
    out.v_steps.push_back(std::move(v_got));
    out.context_steps.push_back(std::move(context_got));
    out.tap_steps.push_back(std::move(tap_got));
  }
  if (stream != nullptr) EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  for (void* pointer : device) {
    if (pointer != nullptr) EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }
  out.ran = ok && out.k_steps.size() == test.steps.size();
  return out;
}

// A step of a ring: `position` is the first token's, `valid` the tokens the
// update writes. The graph of the model reduces the start indices to the
// ring's slot and passes the position in the parameters.
QkvCacheUpdateStep RingStep(int32_t position, int32_t valid) {
  QkvCacheUpdateStep step;
  step.position = position;
  step.row = position % kQkvCacheUpdateSeq;
  step.start_k = step.start_v = step.row;
  step.params = {position, kQkvCacheUpdateSeq, kQkvCacheUpdateSeq, valid, 0, 0,
                 0};
  return step;
}

// A step of a linear cache of `tokens` tokens whose start indices are
// `start_k` and `start_v`, as given (the write clamps them); `row` is where
// the keys land.
QkvCacheUpdateStep LinearStep(int tokens, int32_t start_k, int32_t start_v,
                              int32_t row) {
  QkvCacheUpdateStep step;
  step.position = row;
  step.row = row;
  step.start_k = start_k;
  step.start_v = start_v;
  step.params = {row, row + tokens, row + tokens, 0, 0, 0, 0};
  return step;
}

// Whether the two runs left the same bytes after every step.
void ExpectSameSteps(const QkvCacheUpdateRun& a, const QkvCacheUpdateRun& b) {
  ASSERT_TRUE(a.ran);
  ASSERT_TRUE(b.ran);
  ASSERT_EQ(a.k_steps.size(), b.k_steps.size());
  for (size_t s = 0; s < a.k_steps.size(); ++s) {
    SCOPED_TRACE(::testing::Message() << "step " << s);
    EXPECT_TRUE(a.k_steps[s] == b.k_steps[s]) << "key cache";
    EXPECT_TRUE(a.v_steps[s] == b.v_steps[s]) << "value cache";
    EXPECT_TRUE(a.context_steps[s] == b.context_steps[s]) << "attention";
    EXPECT_TRUE(a.tap_steps[s] == b.tap_steps[s]) << "second reader";
  }
}

// Whether the step's cache update is a layer of the engine: the in-place
// plugin, or a native update, whose output TensorRT aliases to its input.
bool HasCacheUpdateLayer(const QkvCacheUpdateRun& run) {
  return run.layers.find("cache_update_in_place") != std::string::npos ||
         !run.aliased_k.empty() || !run.aliased_v.empty();
}

// The graphs of the fused KV write's tests: a decode step into a ring and
// into a linear cache, a verify step into a ring (without a wrap, across it,
// with fewer valid tokens than tokens, and an update that writes nothing) and
// into a linear cache.
std::vector<std::pair<const char*, QkvCacheUpdateGraph>> FusedKvWriteGraphs() {
  constexpr int kSeq = kQkvCacheUpdateSeq;
  std::vector<std::pair<const char*, QkvCacheUpdateGraph>> graphs;
  {
    QkvCacheUpdateGraph graph;
    graph.tokens = 1;
    graph.ring = true;
    graph.steps = {RingStep(12, 1), RingStep(400, 1), RingStep(kSeq - 1, 1),
                   RingStep(kSeq + 6, 1)};
    graphs.emplace_back("decode, ring", graph);
  }
  {
    QkvCacheUpdateGraph graph;
    graph.tokens = 1;
    graph.ring = false;
    graph.steps = {
        LinearStep(1, 12, 12, 12),
        // The values a few rows before the keys.
        LinearStep(1, 400, 397, 400),
        // Past the end and before the start: clamped into the cache.
        LinearStep(1, kSeq + 5, kSeq + 9, kSeq - 1),
        LinearStep(1, -4, -1, 0),
    };
    graphs.emplace_back("decode, linear", graph);
  }
  {
    QkvCacheUpdateGraph graph;
    graph.tokens = 5;
    graph.ring = true;
    graph.steps = {
        RingStep(12, 5),
        // Rows 1021, 1022, 1023, 0, 1.
        RingStep(2 * kSeq - 3, 5),
        RingStep(300, 2),
        // No valid token: the update writes nothing.
        RingStep(700, 0),
        RingStep(kSeq - 1, 3),
    };
    graphs.emplace_back("verify, ring", graph);
  }
  {
    QkvCacheUpdateGraph graph;
    graph.tokens = 5;
    graph.ring = false;
    graph.steps = {
        LinearStep(5, 12, 12, 12),
        LinearStep(5, 700, 650, 700),
        // The last start that fits is kSeq - 5: two rows past it is clamped.
        LinearStep(5, kSeq - 3, kSeq - 3, kSeq - 5),
    };
    graphs.emplace_back("verify, linear", graph);
  }
  return graphs;
}

TEST(TensorRtGraphBuilderTest, FusedKvWriteMatchesSeparateCacheUpdate) {
  // The plugin of odml.qkv_norm_rope writes the keys and values into the
  // caches itself (LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE, on by default): the
  // caches and what the attention reads from them are, at every step and
  // byte for byte, what the engine with the update as a layer of its own
  // (=0) leaves.
  for (const auto& [name, graph] : FusedKvWriteGraphs()) {
    SCOPED_TRACE(name);
    QkvCacheUpdateRun fused;
    QkvCacheUpdateRun separate;
    {
      ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE", nullptr);
      fused = RunQkvCacheUpdateGraph(graph);
    }
    {
      ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE", "0");
      separate = RunQkvCacheUpdateGraph(graph);
    }
    ExpectSameSteps(fused, separate);
    // The two engines do differ: only one has a layer for the update.
    EXPECT_FALSE(HasCacheUpdateLayer(fused)) << fused.layers;
    EXPECT_TRUE(HasCacheUpdateLayer(separate)) << separate.layers;
    // And the steps did write: the caches changed.
    if (fused.ran && fused.k_steps.size() >= 2) {
      EXPECT_FALSE(fused.k_steps.front() == fused.k_steps.back());
      EXPECT_FALSE(fused.v_steps.front() == fused.v_steps.back());
    }
  }
}

TEST(TensorRtGraphBuilderTest, FusedKvWriteLeavesTheUpdateWithoutALayer) {
  ScopedTestEnv fuse_env("LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE", nullptr);
  ScopedTestEnv slots_env("LITERT_NVIDIA_DISPATCH_SLOTS", nullptr);
  const auto graphs = FusedKvWriteGraphs();
  // Fused: the engine has neither the in-place cache update plugin nor a
  // native update (no output aliased by TensorRT), and both cache outputs
  // are states the QkvNormRope plugin updates in place of the cache inputs,
  // the value cache held as rows.
  for (const auto& [name, graph] : graphs) {
    SCOPED_TRACE(name);
    const QkvCacheUpdateRun run = RunQkvCacheUpdateGraph(graph);
    ASSERT_TRUE(run.ran);
    EXPECT_NE(run.layers.find("cuda_qkv_norm_rope"), std::string::npos)
        << run.layers;
    EXPECT_EQ(run.layers.find("cache_update_in_place"), std::string::npos)
        << run.layers;
    EXPECT_TRUE(run.aliased_k.empty()) << run.aliased_k;
    EXPECT_TRUE(run.aliased_v.empty()) << run.aliased_v;
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(run.k_out_name),
              run.k_cache_input)
        << run.k_out_name;
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(run.v_out_name),
              run.v_cache_input)
        << run.v_out_name;
    EXPECT_TRUE(litert::nvidia::IsTransposedValueCacheTensor(run.v_out_name))
        << run.v_out_name;
  }

  // Declined: the engine is the one built with the fusion off, the update a
  // layer of its own, and leaves the same bytes.
  const auto expect_declined = [](const QkvCacheUpdateGraph& graph) {
    const QkvCacheUpdateRun on = RunQkvCacheUpdateGraph(graph);
    QkvCacheUpdateRun off;
    {
      ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE", "0");
      off = RunQkvCacheUpdateGraph(graph);
    }
    ExpectSameSteps(on, off);
    EXPECT_TRUE(HasCacheUpdateLayer(on)) << on.layers;
    EXPECT_TRUE(HasCacheUpdateLayer(off)) << off.layers;
    EXPECT_EQ(on.layers.find("cache_update_in_place") != std::string::npos,
              off.layers.find("cache_update_in_place") != std::string::npos);
    EXPECT_EQ(on.aliased_k, off.aliased_k);
    EXPECT_EQ(on.aliased_v, off.aliased_v);
    EXPECT_EQ(on.k_out_name, off.k_out_name);
    EXPECT_EQ(on.v_out_name, off.v_out_name);
  };
  {
    // Batched slot engines are requested: their twins are of the plugin
    // without the caches and of the native update.
    ScopedTestEnv env("LITERT_NVIDIA_DISPATCH_SLOTS", "2");
    for (const auto& [name, graph] : graphs) {
      SCOPED_TRACE(::testing::Message() << "slots, " << name);
      expect_declined(graph);
    }
  }
  {
    // The keys and values have a second reader, so they must exist as
    // tensors.
    SCOPED_TRACE("second reader of the keys and values");
    QkvCacheUpdateGraph graph;
    graph.tokens = 5;
    graph.ring = true;
    graph.second_kv_reader = true;
    graph.steps = {RingStep(12, 5), RingStep(2 * kQkvCacheUpdateSeq - 3, 2)};
    expect_declined(graph);
  }
}

TEST(TensorRtGraphBuilderTest,
     TransposedInt8ValueCachesRequireExclusiveSparseAttentionReaders) {
  constexpr int kQueryHeads = 8;
  constexpr int kKvHeads = 2;
  constexpr int kDepth = 128;
  constexpr int kCacheLen = 64;
  constexpr int kTopk = 4;
  constexpr float kKeyScale = 0.01f;
  constexpr float kValueScale = 0.02f;

  struct Case {
    const char* name;
    bool include_sparse_reader = true;
    bool extra_output_reader = false;
    bool extra_input_reader = false;
    const char* env_name = nullptr;
    const char* env_value = nullptr;
    bool expect_transposed = false;
    bool expect_in_place = true;
  };
  const std::vector<Case> cases = {
      {"default_rows", true, false, false, nullptr, nullptr, true, true},
      {"switch_off", true, false, false,
       "LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS", "0", false, true},
      {"native_layout", true, false, false,
       "LITERT_NVIDIA_TENSORRT_VALUE_CACHE_LAYOUT", "native", false, true},
      {"cache_write_off", true, false, false,
       "LITERT_NVIDIA_TENSORRT_INT8_CACHE_WRITE", "0", false, false},
      {"extra_output_reader", true, true, false, nullptr, nullptr, false, true},
      {"extra_input_reader", true, false, true, nullptr, nullptr, false, false},
      {"no_sparse_reader", false, false, false, nullptr, nullptr, false, true},
  };

  for (const Case& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto add_tensor = [&](const char* name, LiteRtElementType type,
                                std::vector<int32_t> dims,
                                float scale = 0.0f) -> LiteRtTensorT& {
      auto& t = graph.EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(type, std::move(dims)));
      if (scale != 0.0f) {
        t.SetQarams(MakePerTensorQuantization(scale, 0));
      }
      return t;
    };
    const auto add_input = [&](const char* name, LiteRtElementType type,
                               std::vector<int32_t> dims,
                               float scale = 0.0f) -> LiteRtTensorT& {
      auto& t = add_tensor(name, type, std::move(dims), scale);
      graph.Inputs().push_back(&t);
      return t;
    };
    const auto add_composite =
        [&](const char* name,
            const std::function<void(flexbuffers::Builder*)>& attrs,
            std::vector<LiteRtTensorT*> inputs,
            std::vector<LiteRtTensorT*> outputs) {
          auto& op = graph.EmplaceOp();
          op.SetOpCode(kLiteRtOpCodeShloComposite);
          flexbuffers::Builder fb;
          const auto map = fb.StartMap();
          attrs(&fb);
          fb.EndMap(map);
          fb.Finish();
          tflite::StableHLOCompositeOptionsT comp;
          comp.name = name;
          comp.composite_attributes = fb.GetBuffer();
          tflite::BuiltinOptions2Union options;
          options.Set(std::move(comp));
          litert::internal::SetTflOptions2(op, std::move(options));
          for (auto* in : inputs) litert::internal::AttachInput(in, op);
          for (auto* out : outputs) litert::internal::AttachOutput(out, op);
        };

    const auto f32 = kLiteRtElementTypeFloat32;
    const auto i32 = kLiteRtElementTypeInt32;
    const auto i8 = kLiteRtElementTypeInt8;
    // Inputs: 0:q 1:k 2:v 3:params 4:k_cache 5:v_cache 6:k_start 7:v_start
    //         [8:topk 9:mask when sparse reader present]
    auto& q = add_input("q", f32, {1, kQueryHeads, 1, kDepth});
    auto& k = add_input("k", f32, {1, kKvHeads, 1, kDepth});
    auto& v = add_input("v", f32, {1, kKvHeads, 1, kDepth});
    auto& params = add_input("param_tensor", i32, {1, 1, 1, 7});
    auto& k_cache = add_input("kv_cache_k_0", i8,
                              {1, kKvHeads, kCacheLen, kDepth}, kKeyScale);
    auto& v_cache = add_input("kv_cache_v_0", i8,
                              {1, kKvHeads, kDepth, kCacheLen}, kValueScale);
    auto& k_start = add_input("k_start", i32, {4});
    auto& v_start = add_input("v_start", i32, {4});

    auto& k_out = add_tensor("kv_cache_k_0_out", i8,
                             {1, kKvHeads, kCacheLen, kDepth}, kKeyScale);
    auto& v_out = add_tensor("kv_cache_v_0_out", i8,
                             {1, kKvHeads, kDepth, kCacheLen}, kValueScale);
    add_composite("odml.cache_update",
                  [&](flexbuffers::Builder* attributes) {
                    attributes->Int("cache_size", kCacheLen);
                    attributes->Int("head_size", kDepth);
                    attributes->Int("kv_cache_batch_size", kKvHeads);
                  },
                  {&k, &v, &params, &k_cache, &v_cache, &k_start, &v_start},
                  {&k_out, &v_out});
    graph.Outputs().push_back(&k_out);
    graph.Outputs().push_back(&v_out);

    if (test_case.include_sparse_reader) {
      auto& topk = add_input("topk", i32, {1, 1, kTopk});
      auto& mask =
          add_input("mask", kLiteRtElementTypeBool, {1, 1, 1, kCacheLen});
      auto& attention =
          add_tensor("attention", f32, {1, 1, kQueryHeads, kDepth});
      add_composite("odml.sparse_sdpa_transposed",
                    [&](flexbuffers::Builder* attributes) {
                      attributes->Int("block_topk", kTopk);
                      attributes->Int("compress_ratio", 4);
                      attributes->Int("k_ts_idx", 2);
                      attributes->Float("scale", 0.08838834764f);
                      attributes->Int("v_ts_idx", 3);
                    },
                    {&q, &k_out, &v_out, &topk, &mask}, {&attention});
      graph.Outputs().push_back(&attention);
    } else {
      // Keep q live when there is no sparse reader.
      auto& q_abs = add_tensor("q_abs", f32, {1, kQueryHeads, 1, kDepth});
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflAbs);
      litert::internal::AttachInput(&q, op);
      litert::internal::AttachOutput(&q_abs, op);
      graph.Outputs().push_back(&q_abs);
    }
    if (test_case.extra_output_reader) {
      auto& extra =
          add_tensor("v_out_abs", f32, {1, kKvHeads, kDepth, kCacheLen});
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflAbs);
      litert::internal::AttachInput(&v_out, op);
      litert::internal::AttachOutput(&extra, op);
      graph.Outputs().push_back(&extra);
    }
    if (test_case.extra_input_reader) {
      auto& extra =
          add_tensor("v_in_abs", f32, {1, kKvHeads, kDepth, kCacheLen});
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflAbs);
      litert::internal::AttachInput(&v_cache, op);
      litert::internal::AttachOutput(&extra, op);
      graph.Outputs().push_back(&extra);
    }

    const char* previous = test_case.env_name == nullptr
                               ? nullptr
                               : std::getenv(test_case.env_name);
    const bool had_previous = previous != nullptr;
    const std::string saved = had_previous ? previous : "";
    if (test_case.env_name != nullptr) {
      setenv(test_case.env_name, test_case.env_value, 1);
    }
    auto built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
    if (test_case.env_name != nullptr) {
      if (had_previous) {
        setenv(test_case.env_name, saved.c_str(), 1);
      } else {
        unsetenv(test_case.env_name);
      }
    }
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(
        litert::nvidia::IsTransposedValueCacheTensor(built->input_names[5]),
        test_case.expect_transposed)
        << built->input_names[5];
    EXPECT_EQ(
        litert::nvidia::IsTransposedValueCacheTensor(built->output_names[1]),
        test_case.expect_transposed)
        << built->output_names[1];
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(built->output_names[1]),
              test_case.expect_in_place ? 5 : -1)
        << built->output_names[1];

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    const nvinfer1::Dims v_in_dims =
        engine->getTensorShape(built->input_names[5].c_str());
    ASSERT_EQ(v_in_dims.nbDims, 4);
    EXPECT_EQ(v_in_dims.d[2], test_case.expect_transposed ? kCacheLen : kDepth);
    EXPECT_EQ(v_in_dims.d[3], test_case.expect_transposed ? kDepth : kCacheLen);
    const nvinfer1::Dims v_out_dims =
        engine->getTensorShape(built->output_names[1].c_str());
    ASSERT_EQ(v_out_dims.nbDims, 4);
    EXPECT_EQ(v_out_dims.d[2],
              test_case.expect_transposed ? kCacheLen : kDepth);
    EXPECT_EQ(v_out_dims.d[3],
              test_case.expect_transposed ? kDepth : kCacheLen);
  }
}

namespace {

std::string EngineLayers(const litert::nvidia::TensorRtBuildResult& built) {
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  if (!runtime) return "";
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(built.engine.data(), built.engine.size()));
  if (!engine) return "";
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  if (!inspector) return "";
  return inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
}

std::vector<std::vector<float>> RunEngineFloatOutputs(
    const litert::nvidia::TensorRtBuildResult& built,
    const std::vector<float>& input_values,
    const std::vector<size_t>& output_counts) {
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  EXPECT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(built.engine.data(), built.engine.size()));
  EXPECT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  EXPECT_NE(context, nullptr);
  void* d_in = nullptr;
  EXPECT_EQ(cudaMalloc(&d_in, input_values.size() * sizeof(float)),
            cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(d_in, input_values.data(), input_values.size() * sizeof(float),
                 cudaMemcpyHostToDevice),
      cudaSuccess);
  EXPECT_TRUE(context->setTensorAddress(built.input_names[0].c_str(), d_in));
  std::vector<void*> d_outs(output_counts.size(), nullptr);
  for (size_t i = 0; i < output_counts.size(); ++i) {
    EXPECT_EQ(cudaMalloc(&d_outs[i], output_counts[i] * sizeof(float)),
              cudaSuccess);
    EXPECT_TRUE(
        context->setTensorAddress(built.output_names[i].c_str(), d_outs[i]));
  }
  cudaStream_t stream = nullptr;
  EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  EXPECT_TRUE(context->enqueueV3(stream));
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<std::vector<float>> results(output_counts.size());
  for (size_t i = 0; i < output_counts.size(); ++i) {
    results[i].resize(output_counts[i]);
    EXPECT_EQ(
        cudaMemcpy(results[i].data(), d_outs[i],
                   output_counts[i] * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(cudaFree(d_outs[i]), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(d_in), cudaSuccess);
  return results;
}

}  // namespace

TEST(TensorRtGraphBuilderTest,
     Int8PerChannelManyRowsUsesCudaGemmAndSharesWeights) {
  ScopedTestEnv gemv_env("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                         "cuda_gemv");
  constexpr int32_t kRows = 1024;
  constexpr int32_t kIn = 256;
  // Wide enough to fill any device without a weight store.
  constexpr int32_t kOutA = 3072;
  constexpr int32_t kOutB = 1024;
  constexpr int32_t kOutSingle = 4096;

  auto fill_int8 = [](size_t count, uint32_t seed) {
    std::vector<int8_t> values(count);
    uint32_t state = seed;
    for (auto& v : values) {
      state = state * 1664525u + 1013904223u;
      v = static_cast<int8_t>(state >> 24);
    }
    return values;
  };
  auto fill_scales = [](int32_t count, float base) {
    std::vector<float> scales(count);
    for (int32_t i = 0; i < count; ++i) {
      scales[i] = base * (1.0f + 0.125f * static_cast<float>(i % 7));
    }
    return scales;
  };

  const auto w_a = fill_int8(static_cast<size_t>(kOutA) * kIn, 101u);
  const auto w_b = fill_int8(static_cast<size_t>(kOutB) * kIn, 202u);
  const auto w_single = fill_int8(static_cast<size_t>(kOutSingle) * kIn, 303u);
  const auto s_a = fill_scales(kOutA, 0.0009765625f);
  const auto s_b = fill_scales(kOutB, 0.00146484375f);
  const auto s_single = fill_scales(kOutSingle, 0.000732421875f);

  std::vector<float> x_vals(static_cast<size_t>(kRows) * kIn);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = 0.0625f * static_cast<float>(static_cast<int>(i % 23) - 11);
  }

  auto build_model = [&](int32_t rows, int32_t out_a, int32_t out_b,
                         int32_t out_single, const uint8_t* ptr_a,
                         const uint8_t* ptr_b, const uint8_t* ptr_single,
                         const std::vector<float>& sa,
                         const std::vector<float>& sb,
                         const std::vector<float>& ss) {
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    const auto add_tensor = [&](const char* name, LiteRtElementType type,
                                std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = graph.EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(type, std::move(dims)));
      return t;
    };
    const auto add_int8 =
        [&](const char* name, int32_t out_ch, const uint8_t* ptr,
            const std::vector<float>& scales) -> LiteRtTensorT& {
      auto& t = add_tensor(name, kLiteRtElementTypeInt8, {out_ch, kIn});
      SetWeightsFromUnownedBuffer(
          t.Weights(),
          litert::BufferRef<uint8_t>(ptr, static_cast<size_t>(out_ch) * kIn));
      t.SetQarams(MakePerChannelQuantization(
          scales, std::vector<int64_t>(scales.size(), 0), /*quantized_dim=*/0,
          t));
      return t;
    };
    const auto add_fc = [&](LiteRtTensorT& in, LiteRtTensorT& w,
                            const char* name,
                            int32_t out_ch) -> LiteRtTensorT& {
      auto& out =
          add_tensor(name, kLiteRtElementTypeFloat32, {1, rows, out_ch});
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(op, std::move(options));
      litert::internal::AttachInput(&in, op);
      litert::internal::AttachInput(&w, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    auto& x = add_tensor("x", kLiteRtElementTypeFloat32, {1, rows, kIn});
    graph.Inputs().push_back(&x);
    auto& wa = add_int8("w_a", out_a, ptr_a, sa);
    auto& wb = add_int8("w_b", out_b, ptr_b, sb);
    auto& ws = add_int8("w_single", out_single, ptr_single, ss);
    // Single FC reads abs(x) so it does not merge into the (w_a, w_b) group.
    auto& x_abs =
        add_tensor("x_abs", kLiteRtElementTypeFloat32, {1, rows, kIn});
    auto& abs_op = graph.EmplaceOp();
    abs_op.SetOpCode(kLiteRtOpCodeTflAbs);
    litert::internal::AttachInput(&x, abs_op);
    litert::internal::AttachOutput(&x_abs, abs_op);

    auto& ya = add_fc(x, wa, "y_a", out_a);
    auto& yb = add_fc(x, wb, "y_b", out_b);
    auto& ys = add_fc(x_abs, ws, "y_single", out_single);
    graph.Outputs().push_back(&ya);
    graph.Outputs().push_back(&yb);
    graph.Outputs().push_back(&ys);
    return model;
  };

  LiteRtModelT model = build_model(
      kRows, kOutA, kOutB, kOutSingle,
      reinterpret_cast<const uint8_t*>(w_a.data()),
      reinterpret_cast<const uint8_t*>(w_b.data()),
      reinterpret_cast<const uint8_t*>(w_single.data()), s_a, s_b, s_single);

  const std::vector<size_t> out_counts = {
      static_cast<size_t>(kRows) * kOutA, static_cast<size_t>(kRows) * kOutB,
      static_cast<size_t>(kRows) * kOutSingle};
  std::vector<std::vector<float>> on_out;
  {
    ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_INT8_CUDA_GEMM", nullptr);
    auto built = litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &model.Subgraph(0)));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    const std::string layers = EngineLayers(*built);
    EXPECT_NE(layers.find("cuda_subbyte_gemv_group_"), std::string::npos)
        << layers;
    EXPECT_NE(layers.find("cuda_subbyte_gemv_"), std::string::npos) << layers;
    on_out = RunEngineFloatOutputs(*built, x_vals, out_counts);
  }
  std::vector<std::vector<float>> off_out;
  {
    ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_INT8_CUDA_GEMM", "0");
    auto built = litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &model.Subgraph(0)));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    const std::string layers = EngineLayers(*built);
    EXPECT_EQ(layers.find("cuda_subbyte_gemv_"), std::string::npos) << layers;
    off_out = RunEngineFloatOutputs(*built, x_vals, out_counts);
  }

  // Check sampled rows against both FP64 reference and the =0 TensorRT build.
  auto check_against_ref =
      [&](const std::vector<float>& actual, const std::vector<float>& baseline,
          const std::vector<int8_t>& w, const std::vector<float>& scales,
          int32_t out_ch, bool abs_x) {
        for (int32_t r : {0, 63, 64, 127, 512, kRows - 1}) {
          double err_ref_sq = 0.0;
          double err_off_sq = 0.0;
          double ref_sq = 0.0;
          for (int32_t ch = 0; ch < out_ch; ++ch) {
            double sum = 0.0;
            for (int32_t k = 0; k < kIn; ++k) {
              double xv = x_vals[static_cast<size_t>(r) * kIn + k];
              if (abs_x) xv = std::fabs(xv);
              sum += xv * w[static_cast<size_t>(ch) * kIn + k];
            }
            const double expected = sum * scales[ch];
            const size_t idx = static_cast<size_t>(r) * out_ch + ch;
            ASSERT_TRUE(std::isfinite(actual[idx])) << r << "," << ch;
            err_ref_sq += (actual[idx] - expected) * (actual[idx] - expected);
            err_off_sq +=
                (actual[idx] - baseline[idx]) * (actual[idx] - baseline[idx]);
            ref_sq += expected * expected;
          }
          EXPECT_LE(std::sqrt(err_ref_sq), 3.0e-3 * std::sqrt(ref_sq))
              << "row=" << r;
          EXPECT_LE(std::sqrt(err_off_sq), 1.0e-2 * std::sqrt(ref_sq))
              << "row=" << r;
        }
      };
  ASSERT_EQ(on_out.size(), 3u);
  ASSERT_EQ(off_out.size(), 3u);
  check_against_ref(on_out[0], off_out[0], w_a, s_a, kOutA, /*abs_x=*/false);
  check_against_ref(on_out[1], off_out[1], w_b, s_b, kOutB, /*abs_x=*/false);
  check_against_ref(on_out[2], off_out[2], w_single, s_single, kOutSingle,
                    /*abs_x=*/true);

#ifndef _WIN32
  // Shared weight store across M=1 (decode) and M=1024 (prefill) reuses every
  // INT8 entry (both single and 2-op group, including small-N shapes) with
  // zero duplicate segments or pieces.
  if (litert::nvidia::TensorRtWeightHoldersSupported()) {
    constexpr int32_t kSmallA = 512;
    constexpr int32_t kSmallB = 256;
    constexpr int32_t kSmallSingle = 260;
    const auto sw_a = fill_int8(static_cast<size_t>(kSmallA) * kIn, 404u);
    const auto sw_b = fill_int8(static_cast<size_t>(kSmallB) * kIn, 505u);
    const auto sw_single =
        fill_int8(static_cast<size_t>(kSmallSingle) * kIn, 606u);
    const auto ss_a = fill_scales(kSmallA, 0.001f);
    const auto ss_b = fill_scales(kSmallB, 0.0015f);
    const auto ss_single = fill_scales(kSmallSingle, 0.0008f);

    constexpr uint64_t kGranule = 2u << 20;
    constexpr uint64_t kOffA = 4096;
    // Leave 4096-byte gaps so WeightStoreBuilder keeps adjacent weight buffers
    // as distinct pieces instead of coalescing contiguous ranges.
    const uint64_t off_b = (kOffA + sw_a.size() + 4095) / 4096 * 4096 + 4096;
    const uint64_t off_s = (off_b + sw_b.size() + 4095) / 4096 * 4096 + 4096;
    std::vector<uint8_t> file_bytes(off_s + sw_single.size() + 256, 0);
    std::memcpy(file_bytes.data() + kOffA, sw_a.data(), sw_a.size());
    std::memcpy(file_bytes.data() + off_b, sw_b.data(), sw_b.size());
    std::memcpy(file_bytes.data() + off_s, sw_single.data(), sw_single.size());

    const std::string path =
        testing::TempDir() + "/int8_cuda_gemm_shared_weights.bin";
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(write(fd, file_bytes.data(), file_bytes.size()),
              static_cast<ssize_t>(file_bytes.size()));
    auto* mapping = static_cast<const uint8_t*>(mmap(nullptr, file_bytes.size(),
                                                     PROT_READ | PROT_WRITE,
                                                     MAP_PRIVATE, fd, 0));
    close(fd);
    ASSERT_NE(mapping, MAP_FAILED);

    auto store = litert::nvidia::TensorRtWeightStoreBuilder::Create(
        path, kGranule, /*segment_bytes=*/kGranule);
    ASSERT_TRUE(store.HasValue()) << store.Error().Message();
    ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_INT8_CUDA_GEMM", nullptr);

    LiteRtModelT decode_model =
        build_model(/*rows=*/1, kSmallA, kSmallB, kSmallSingle, mapping + kOffA,
                    mapping + off_b, mapping + off_s, ss_a, ss_b, ss_single);
    auto decode_built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(),
                                   &decode_model.Subgraph(0)),
        {}, store->get());
    ASSERT_TRUE(decode_built.HasValue()) << decode_built.Error().Message();
    (*store)->EndPartition();
    const size_t segments_after_decode = (*store)->segments().size();
    ASSERT_EQ(segments_after_decode, 1u);
    const size_t pieces_after_decode = (*store)->segments()[0].pieces.size();
    const uint64_t bytes_after_decode = (*store)->segments()[0].size;
    EXPECT_EQ(pieces_after_decode, 3u);

    LiteRtModelT prefill_model =
        build_model(kRows, kSmallA, kSmallB, kSmallSingle, mapping + kOffA,
                    mapping + off_b, mapping + off_s, ss_a, ss_b, ss_single);
    auto prefill_built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(),
                                   &prefill_model.Subgraph(0)),
        {}, store->get());
    ASSERT_TRUE(prefill_built.HasValue()) << prefill_built.Error().Message();
    (*store)->EndPartition();

    EXPECT_EQ((*store)->segments().size(), segments_after_decode);
    EXPECT_EQ((*store)->segments()[0].pieces.size(), pieces_after_decode);
    EXPECT_EQ((*store)->segments()[0].size, bytes_after_decode);
    EXPECT_EQ(prefill_built->weight_holders.size(), 1u);
    const std::string prefill_layers = EngineLayers(*prefill_built);
    EXPECT_NE(prefill_layers.find("cuda_subbyte_gemv_group_"),
              std::string::npos)
        << prefill_layers;
    EXPECT_NE(prefill_layers.find("cuda_subbyte_gemv_"), std::string::npos)
        << prefill_layers;

    munmap(const_cast<uint8_t*>(mapping), file_bytes.size());
    unlink(path.c_str());
  }
#endif
}

// Standalone odml.rms_norm computes variance, epsilon, rsqrt, and the weight
// multiply in FP32 before narrowing once: rows spanning 1e-3..1e3 (including
// |x| >= 256 where FP16 x^2 overflows and small eps where FP16 flushes to
// zero) match an FP64 reference within 1 ULP of the mode float type.
TEST(TensorRtGraphBuilderTest, RmsNormComputesVarianceAndWeightInFp32) {
  constexpr int32_t kRows = 6;
  constexpr int32_t kDim = 256;
  const float row_scales[kRows] = {1e-3f, 1e-1f, 1.0f, 10.0f, 512.0f, 1e3f};
  std::vector<float> raw_x(static_cast<size_t>(kRows) * kDim);
  for (int32_t r = 0; r < kRows; ++r) {
    for (int32_t d = 0; d < kDim; ++d) {
      const float base =
          static_cast<float>(std::sin(0.17 * static_cast<double>(r * 31 + d)) +
                             0.35 * std::cos(0.07 * static_cast<double>(d)));
      raw_x[static_cast<size_t>(r) * kDim + d] = row_scales[r] * base;
    }
  }
  // Full-mantissa FP32 weights that lose precision if rounded to BF16 first.
  std::vector<float> weights(kDim);
  for (int32_t d = 0; d < kDim; ++d) {
    weights[d] = 0.75f + 0.00391f * static_cast<float>(d % 97) - 0.123456f;
  }

  for (const bool fp16_mode : {false, true}) {
    for (const bool with_weight : {true, false}) {
      const float eps = with_weight ? 1e-6f : 1e-6f / 128.0f;
      SCOPED_TRACE(::testing::Message()
                   << "fp16_mode=" << fp16_mode
                   << " with_weight=" << with_weight << " eps=" << eps);
      ScopedTestEnv mode_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS",
                             fp16_mode ? "1" : "bf16");
      ScopedTestEnv shared_env("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0");

      LiteRtModelT model;
      auto& graph = model.EmplaceSubgraph();
      auto make_tensor = [&](const char* name,
                             std::vector<int32_t> dims) -> LiteRtTensorT& {
        auto& t = graph.EmplaceTensor();
        t.SetName(name);
        t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
        return t;
      };
      auto& input = make_tensor("x", {1, kRows, kDim});
      graph.Inputs().push_back(&input);
      auto& output = make_tensor("y", {1, kRows, kDim});
      graph.Outputs().push_back(&output);

      auto& norm = graph.EmplaceOp();
      norm.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.rms_norm";
      flexbuffers::Builder attributes;
      const auto map = attributes.StartMap();
      attributes.Float("epsilon", eps);
      attributes.EndMap(map);
      attributes.Finish();
      composite.composite_attributes = attributes.GetBuffer();
      tflite::BuiltinOptions2Union norm_options;
      norm_options.Set(std::move(composite));
      litert::internal::SetTflOptions2(norm, std::move(norm_options));
      litert::internal::AttachInput(&input, norm);
      if (with_weight) {
        auto& gain = make_tensor("gain", {kDim});
        SetWeightsFromUnownedBuffer(
            gain.Weights(),
            litert::BufferRef<uint8_t>(
                reinterpret_cast<const uint8_t*>(weights.data()),
                weights.size() * sizeof(float)));
        litert::internal::AttachInput(&gain, norm);
      }
      litert::internal::AttachOutput(&output, norm);

      auto built = litert::nvidia::BuildTensorRtEngine(
          litert::compiler::Subgraph(LrtGetCompilerContext(), &graph));
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();

      litert::nvidia::TensorRtLogger logger;
      std::unique_ptr<nvinfer1::IRuntime> runtime(
          nvinfer1::createInferRuntime(logger));
      ASSERT_NE(runtime, nullptr);
      std::unique_ptr<nvinfer1::ICudaEngine> engine(
          runtime->deserializeCudaEngine(built->engine.data(),
                                         built->engine.size()));
      ASSERT_NE(engine, nullptr);
      std::unique_ptr<nvinfer1::IExecutionContext> context(
          engine->createExecutionContext());
      ASSERT_NE(context, nullptr);

      // Quantize host input to the graph's entry activation type so the
      // reference compares norm arithmetic alone against FP64.
      std::vector<float> x_in(raw_x.size());
      for (size_t i = 0; i < raw_x.size(); ++i) {
        x_in[i] = fp16_mode ? Fp16ToFloat(Fp16Bits(raw_x[i]))
                            : Bf16ToFloat(FloatToBf16(raw_x[i]));
      }
      void *d_in = nullptr, *d_out = nullptr;
      const size_t bytes = x_in.size() * sizeof(float);
      ASSERT_EQ(cudaMalloc(&d_in, bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out, bytes), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_in, x_in.data(), bytes, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_TRUE(
          context->setTensorAddress(built->input_names[0].c_str(), d_in));
      ASSERT_TRUE(
          context->setTensorAddress(built->output_names[0].c_str(), d_out));
      ASSERT_TRUE(context->enqueueV3(nullptr));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<float> got(x_in.size());
      ASSERT_EQ(cudaMemcpy(got.data(), d_out, bytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(cudaFree(d_out), cudaSuccess);
      EXPECT_EQ(cudaFree(d_in), cudaSuccess);

      // Mode 1-ULP check (via ordered IEEE bits when |expected| > 1e-4).
      for (int32_t r = 0; r < kRows; ++r) {
        double mean_sq = 0.0;
        for (int32_t d = 0; d < kDim; ++d) {
          const double v =
              static_cast<double>(x_in[static_cast<size_t>(r) * kDim + d]);
          mean_sq += v * v;
        }
        mean_sq /= static_cast<double>(kDim);
        const double inv_rms =
            1.0 / std::sqrt(mean_sq + static_cast<double>(eps));
        for (int32_t d = 0; d < kDim; ++d) {
          const size_t idx = static_cast<size_t>(r) * kDim + d;
          double expected = static_cast<double>(x_in[idx]) * inv_rms;
          if (with_weight) {
            expected *= static_cast<double>(weights[d]);
          }
          ASSERT_TRUE(std::isfinite(got[idx])) << "row=" << r << " dim=" << d;
          if (std::fabs(expected) <= 1e-4) {
            EXPECT_NEAR(static_cast<double>(got[idx]), expected, 1e-5)
                << "row=" << r << " dim=" << d;
          } else {
            const float exp_f = static_cast<float>(expected);
            const uint16_t got_bits =
                fp16_mode ? Fp16Bits(got[idx]) : FloatToBf16(got[idx]);
            const uint16_t exp_bits =
                fp16_mode ? Fp16Bits(exp_f) : FloatToBf16(exp_f);
            ASSERT_EQ(got_bits & 0x8000u, exp_bits & 0x8000u)
                << "row=" << r << " dim=" << d << " got=" << got[idx]
                << " expected=" << expected;
            const int32_t ulp_diff =
                std::abs(static_cast<int32_t>(got_bits & 0x7fffu) -
                         static_cast<int32_t>(exp_bits & 0x7fffu));
            EXPECT_LE(ulp_diff, 1)
                << "row=" << r << " dim=" << d << " got=" << got[idx]
                << " expected=" << expected;
          }
        }
      }
    }
  }
}

// A convolution with an FP32 filter computes in FP32 and reads its FLOAT32
// network input as the network takes it, in every activation mode. The other
// readers of that input get what the mode holds of it: its rounding to 16
// bits.
TEST(TensorRtGraphBuilderTest, Fp32ConvolutionReadsItsNetworkInputUnrounded) {
  constexpr int32_t kSide = 4;
  constexpr int kPixels = kSide * kSide;
  // 1 + k / 4096 with k in [1, 15]: BF16 holds 1 for every one of them.
  std::vector<float> x_values(kPixels);
  for (int i = 0; i < kPixels; ++i) {
    x_values[i] = 1.0f + static_cast<float>(i % 15 + 1) / 4096.0f;
  }
  // The convolution: 4096 * (the first pixel of a 2 x 2 patch) - 4096 = k.
  const float filter_values[] = {4096.0f, 0.0f, 0.0f, 0.0f};
  const float bias_value = -4096.0f;
  const std::vector<float> minus_one(kPixels, -1.0f);

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  const auto add_tensor = [&](const char* name,
                              std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& tensor = subgraph.EmplaceTensor();
    tensor.SetName(name);
    tensor.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, std::move(dims)));
    return tensor;
  };
  const auto add_constant = [&](const char* name, std::vector<int32_t> dims,
                                const float* values,
                                size_t count) -> LiteRtTensorT& {
    auto& tensor = add_tensor(name, std::move(dims));
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(values),
                                   count * sizeof(float)));
    return tensor;
  };
  auto& x = add_tensor("x", {1, kSide, kSide, 1});
  subgraph.Inputs().push_back(&x);
  auto& filter = add_constant("filter", {1, 2, 2, 1}, filter_values, 4);
  auto& bias = add_constant("bias", {1}, &bias_value, 1);
  auto& y = add_tensor("y", {1, kSide / 2, kSide / 2, 1});
  auto& conv = subgraph.EmplaceOp();
  conv.SetOpCode(kLiteRtOpCodeTflConv2d);
  litert::internal::AttachInput(&x, conv);
  litert::internal::AttachInput(&filter, conv);
  litert::internal::AttachInput(&bias, conv);
  litert::internal::AttachOutput(&y, conv);
  tflite::Conv2DOptionsT conv_options;
  conv_options.padding = tflite::Padding_VALID;
  conv_options.stride_h = 2;
  conv_options.stride_w = 2;
  conv_options.dilation_h_factor = 1;
  conv_options.dilation_w_factor = 1;
  conv_options.fused_activation_function = tflite::ActivationFunctionType_NONE;
  tflite::BuiltinOptionsUnion conv_holder;
  conv_holder.Set(std::move(conv_options));
  litert::internal::SetTflOptions(conv, std::move(conv_holder));
  // Another reader of the same input: x - 1.
  auto& offset = add_constant("offset", {1, kSide, kSide, 1}, minus_one.data(),
                              minus_one.size());
  auto& z = add_tensor("z", {1, kSide, kSide, 1});
  auto& add = subgraph.EmplaceOp();
  add.SetOpCode(kLiteRtOpCodeTflAdd);
  litert::internal::AttachInput(&x, add);
  litert::internal::AttachInput(&offset, add);
  litert::internal::AttachOutput(&z, add);
  tflite::BuiltinOptionsUnion add_holder;
  add_holder.Set(tflite::AddOptionsT{});
  litert::internal::SetTflOptions(add, std::move(add_holder));
  subgraph.Outputs().push_back(&y);
  subgraph.Outputs().push_back(&z);

  litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
  for (const auto& op : graph.Ops()) {
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(op));
  }
  // What each activation mode holds of a FLOAT32 value.
  struct Mode {
    const char* env;
    float (*narrow)(float);
  };
  const Mode modes[] = {
      {"bf16", [](float value) { return Bf16ToFloat(FloatToBf16(value)); }},
      {"1", [](float value) { return Fp16ToFloat(Fp16Bits(value)); }},
      {"0", [](float value) { return value; }},
  };
  for (const Mode& mode : modes) {
    SCOPED_TRACE(mode.env);
    ScopedTestEnv mode_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", mode.env);
    auto built = litert::nvidia::BuildTensorRtEngine(graph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->output_names.size(), 2);
    const auto outputs = RunEngineFloatOutputs(
        *built, x_values, {4, static_cast<size_t>(kPixels)});
    // The first pixels of the four patches are x[0], x[2], x[8] and x[10]:
    // nothing of them is lost, whatever the mode holds of x.
    EXPECT_EQ(outputs[0], (std::vector<float>{1.0f, 3.0f, 9.0f, 11.0f}));
    // The addition reads the mode's rounding of x: 1 under BF16.
    for (int i = 0; i < kPixels; ++i) {
      EXPECT_EQ(outputs[1][i], mode.narrow(x_values[i]) - 1.0f)
          << "pixel " << i;
    }
  }
  // The rounding the convolution must not read is a different value.
  EXPECT_EQ(Bf16ToFloat(FloatToBf16(x_values[0])), 1.0f);
}

TEST(TensorRtGraphBuilderTest, Int32SumReducesAlongConstantAxis) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  constexpr int32_t kLen = 16;
  auto& input = subgraph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {kLen}));
  input.SetName("mask_i32");
  auto& axis = subgraph.EmplaceTensor();
  axis.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  axis.SetName("axis");
  const int32_t axis_val = 0;
  SetWeightsFromUnownedBuffer(
      axis.Weights(), litert::BufferRef<uint8_t>(&axis_val, sizeof(axis_val)));
  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
  output.SetName("valid_count");

  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflSum);
  litert::internal::AttachInput(&input, op);
  litert::internal::AttachInput(&axis, op);
  litert::internal::AttachOutput(&output, op);
  tflite::ReducerOptionsT opts;
  opts.keep_dims = true;
  tflite::BuiltinOptionsUnion u;
  u.Set(std::move(opts));
  litert::internal::SetTflOptions(op, std::move(u));

  subgraph.Inputs().push_back(&input);
  subgraph.Outputs().push_back(&output);

  litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
  ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]));
  auto built = litert::nvidia::BuildTensorRtEngine(graph);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  EXPECT_EQ(engine->getTensorDataType(built->output_names[0].c_str()),
            nvinfer1::DataType::kINT32);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  std::vector<int32_t> host_in(kLen, 0);
  for (int i = 0; i < 11; ++i) host_in[i] = 1;
  int32_t host_out = -1;
  void* d_in = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_in, host_in.size() * sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_in, host_in.data(), host_in.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_in));
  ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(&host_out, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(host_out, 11);
  cudaStreamDestroy(stream);
  cudaFree(d_in);
  cudaFree(d_out);
}

TEST(TensorRtGraphBuilderTest, Int8PerChannelEmbeddingLookupGathersRows) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  constexpr int32_t kVocab = 12;
  constexpr int32_t kDim = 16;
  constexpr int32_t kCount = 4;

  auto& ids = subgraph.EmplaceTensor();
  ids.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {kCount}));
  ids.SetName("ids");

  std::vector<int8_t> table_vals(static_cast<size_t>(kVocab) * kDim);
  std::vector<float> scales(kVocab);
  std::vector<int64_t> zps(kVocab, 0);
  for (int r = 0; r < kVocab; ++r) {
    scales[r] = (r == 3) ? 0.0f : (0.125f * (r + 1));
    for (int c = 0; c < kDim; ++c) {
      table_vals[static_cast<size_t>(r) * kDim + c] =
          static_cast<int8_t>(((r * 19 + c * 7) % 255) - 127);
    }
  }
  auto& table = subgraph.EmplaceTensor();
  table.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {kVocab, kDim}));
  table.SetName("table");
  SetWeightsFromUnownedBuffer(
      table.Weights(),
      litert::BufferRef<uint8_t>(table_vals.data(), table_vals.size()));
  table.SetQarams(
      MakePerChannelQuantization(scales, zps, /*quantized_dim=*/0, table));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {kCount, kDim}));
  output.SetName("embeddings");

  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflEmbeddingLookup);
  litert::internal::AttachInput(&ids, op);
  litert::internal::AttachInput(&table, op);
  litert::internal::AttachOutput(&output, op);

  subgraph.Inputs().push_back(&ids);
  subgraph.Outputs().push_back(&output);

  litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
  ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]));
  ScopedTestEnv fp32_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
  auto built = litert::nvidia::BuildTensorRtEngine(graph);
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  const std::vector<int32_t> host_ids = {0, 3, 11, 5};
  std::vector<float> host_out(static_cast<size_t>(kCount) * kDim, -1.0f);
  void* d_ids = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_ids, host_ids.size() * sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, host_out.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_ids, host_ids.data(), host_ids.size() * sizeof(int32_t),
                 cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_ids));
  ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(host_out.data(), d_out, host_out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < kCount; ++i) {
    const int r = host_ids[i];
    for (int c = 0; c < kDim; ++c) {
      const float expected =
          static_cast<float>(table_vals[static_cast<size_t>(r) * kDim + c]) *
          scales[r];
      EXPECT_NEAR(host_out[static_cast<size_t>(i) * kDim + c], expected, 1e-5f);
    }
  }
  cudaStreamDestroy(stream);
  cudaFree(d_ids);
  cudaFree(d_out);
}

TEST(TensorRtGraphBuilderTest, L2ClipCompositeClipsAllThreeAritiesInFp32) {
  auto run_case = [](int32_t t, int32_t h, int32_t d, float threshold,
                     bool with_scale, bool with_tau,
                     const std::vector<float>& x_vals,
                     const std::vector<float>& scale_vals,
                     const std::vector<float>& tau_vals, const char* fp16_mode,
                     float tol) {
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& x = subgraph.EmplaceTensor();
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, t, h, d}));
    x.SetName("x");
    auto& y = subgraph.EmplaceTensor();
    y.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, t, h, d}));
    y.SetName("y");

    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.l2_clip";
    flexbuffers::Builder attrs;
    const auto map = attrs.StartMap();
    attrs.Float("threshold", threshold);
    attrs.EndMap(map);
    attrs.Finish();
    composite.composite_attributes = attrs.GetBuffer();
    tflite::BuiltinOptions2Union opts;
    opts.Set(std::move(composite));
    litert::internal::SetTflOptions2(op, std::move(opts));

    litert::internal::AttachInput(&x, op);
    subgraph.Inputs().push_back(&x);
    if (with_scale) {
      auto& scale = subgraph.EmplaceTensor();
      scale.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, h, d}));
      scale.SetName("scale");
      SetWeightsFromUnownedBuffer(
          scale.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(scale_vals.data()),
              scale_vals.size() * sizeof(float)));
      litert::internal::AttachInput(&scale, op);
    }
    if (with_tau) {
      auto& tau = subgraph.EmplaceTensor();
      tau.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, t, 1, 1}));
      tau.SetName("tau");
      litert::internal::AttachInput(&tau, op);
      subgraph.Inputs().push_back(&tau);
    }
    litert::internal::AttachOutput(&y, op);
    subgraph.Outputs().push_back(&y);

    litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]));
    ScopedTestEnv mode_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS",
                           fp16_mode);
    auto built = litert::nvidia::BuildTensorRtEngine(graph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    void* d_x = nullptr;
    void* d_tau = nullptr;
    void* d_y = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, x_vals.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_x, x_vals.data(), x_vals.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), d_x));
    if (with_tau) {
      ASSERT_EQ(cudaMalloc(&d_tau, tau_vals.size() * sizeof(float)),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_tau, tau_vals.data(), tau_vals.size() * sizeof(float),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_TRUE(
          context->setTensorAddress(built->input_names[1].c_str(), d_tau));
    }
    ASSERT_EQ(cudaMalloc(&d_y, x_vals.size() * sizeof(float)), cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_y));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> got(x_vals.size(), -999.0f);
    ASSERT_EQ(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    for (int32_t ti = 0; ti < t; ++ti) {
      const double tau_v = with_tau ? tau_vals[ti] : 1.0;
      for (int32_t hi = 0; hi < h; ++hi) {
        double sq = 0.0;
        for (int32_t di = 0; di < d; ++di) {
          const size_t idx = (static_cast<size_t>(ti) * h + hi) * d + di;
          const double s =
              with_scale ? scale_vals[static_cast<size_t>(hi) * d + di] : 1.0;
          const double v = static_cast<double>(x_vals[idx]) * s;
          sq += v * v;
        }
        const double norm = std::sqrt(sq);
        const double factor =
            (norm > threshold ? static_cast<double>(threshold) / norm : 1.0) *
            tau_v;
        for (int32_t di = 0; di < d; ++di) {
          const size_t idx = (static_cast<size_t>(ti) * h + hi) * d + di;
          const double s =
              with_scale ? scale_vals[static_cast<size_t>(hi) * d + di] : 1.0;
          const double expected = static_cast<double>(x_vals[idx]) * s * factor;
          EXPECT_NEAR(got[idx], expected, tol)
              << "t=" << ti << " h=" << hi << " d=" << di;
        }
      }
    }

    cudaStreamDestroy(stream);
    cudaFree(d_x);
    if (d_tau != nullptr) cudaFree(d_tau);
    cudaFree(d_y);
  };

  // 1-input: zero row, below-threshold row, and large-magnitude row (> FP16
  // sum-of-squares limit) under default BF16 mode.
  {
    constexpr int32_t kT = 3, kH = 2, kD = 16;
    std::vector<float> x(kT * kH * kD, 0.0f);
    for (int d = 0; d < kD; ++d) {
      x[(0 * kH + 1) * kD + d] = 0.5f;    // norm = 2.0 <= 8.0
      x[(1 * kH + 0) * kD + d] = 4.0f;    // norm = 16.0 -> clip by 0.5
      x[(2 * kH + 1) * kD + d] = 200.0f;  // sq = 640000 > FP16 max
    }
    run_case(kT, kH, kD, 8.0f, /*with_scale=*/false, /*with_tau=*/false, x, {},
             {}, "bf16", 0.05f);
    run_case(kT, kH, kD, 8.0f, /*with_scale=*/false, /*with_tau=*/false, x, {},
             {}, "0", 1e-4f);
  }
  // 2-input with constant scale [1, 1, H, D].
  {
    constexpr int32_t kT = 2, kH = 4, kD = 16;
    std::vector<float> x(kT * kH * kD);
    std::vector<float> scale(kH * kD);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.75f;
    }
    for (size_t i = 0; i < scale.size(); ++i) {
      scale[i] = 0.5f + 0.1f * static_cast<float>(i % 7);
    }
    run_case(kT, kH, kD, 8.0f, /*with_scale=*/true, /*with_tau=*/false, x,
             scale, {}, "0", 1e-4f);
  }
  // 3-input with constant scale [1, 1, H, D] and runtime tau [1, T, 1, 1].
  {
    constexpr int32_t kT = 3, kH = 4, kD = 16;
    std::vector<float> x(kT * kH * kD);
    std::vector<float> scale(kH * kD);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 1.5f;
    }
    for (size_t i = 0; i < scale.size(); ++i) {
      scale[i] = 0.75f + 0.05f * static_cast<float>(i % 5);
    }
    const std::vector<float> tau = {1.0f, 1.25f, 0.75f};
    run_case(kT, kH, kD, 22.6274166f, /*with_scale=*/true, /*with_tau=*/true, x,
             scale, tau, "0", 1e-4f);
  }
}

TEST(TensorRtGraphBuilderTest,
     L2ClipCompositeRejectsUnknownAttrsAndAmbiguousShapes) {
  auto is_supported = [](std::vector<int32_t> x_shape,
                         std::optional<std::vector<int32_t>> extra_shape,
                         auto fill_attrs) {
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& x = subgraph.EmplaceTensor();
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, x_shape));
    auto& y = subgraph.EmplaceTensor();
    y.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, x_shape));
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.l2_clip";
    flexbuffers::Builder attrs;
    const auto map = attrs.StartMap();
    fill_attrs(&attrs);
    attrs.EndMap(map);
    attrs.Finish();
    composite.composite_attributes = attrs.GetBuffer();
    tflite::BuiltinOptions2Union opts;
    opts.Set(std::move(composite));
    litert::internal::SetTflOptions2(op, std::move(opts));
    litert::internal::AttachInput(&x, op);
    subgraph.Inputs().push_back(&x);
    if (extra_shape.has_value()) {
      auto& extra = subgraph.EmplaceTensor();
      extra.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, *extra_shape));
      litert::internal::AttachInput(&extra, op);
      subgraph.Inputs().push_back(&extra);
    }
    litert::internal::AttachOutput(&y, op);
    subgraph.Outputs().push_back(&y);
    litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
    return litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]);
  };

  EXPECT_TRUE(is_supported(
      {1, 2, 8, 128}, std::nullopt,
      [](flexbuffers::Builder* b) { b->Float("threshold", 8.0f); }));
  EXPECT_FALSE(
      is_supported({1, 2, 8, 128}, std::nullopt, [](flexbuffers::Builder* b) {
        b->Float("threshold", 8.0f);
        b->Int("unknown_attr", 1);
      }));
  EXPECT_FALSE(is_supported(
      {1, 2, 8, 128}, std::nullopt,
      [](flexbuffers::Builder* b) { b->Float("threshold", 0.0f); }));
  EXPECT_FALSE(
      is_supported({1, 2, 8, 128}, std::nullopt, [](flexbuffers::Builder*) {}));
  // [1, 1, 1, 1] extra matches both scale and tau when x is [1, 1, 1, 1].
  EXPECT_FALSE(is_supported(
      {1, 1, 1, 1}, std::vector<int32_t>{1, 1, 1, 1},
      [](flexbuffers::Builder* b) { b->Float("threshold", 8.0f); }));
  // Unrecognized extra shape.
  EXPECT_FALSE(is_supported(
      {1, 2, 8, 128}, std::vector<int32_t>{1, 2, 3, 4},
      [](flexbuffers::Builder* b) { b->Float("threshold", 8.0f); }));
}

TEST(TensorRtGraphBuilderTest,
     ShortConvStepCompositeSupportsResidualScaleAndDynamicWeights) {
  auto run_case = [](int32_t tokens, int32_t channels, int32_t taps,
                     float residual_scale, int32_t num_heads,
                     std::optional<int32_t> valid_len) {
    const int32_t history = taps - 1;
    std::vector<float> x_vals(static_cast<size_t>(tokens) * channels);
    std::vector<float> state_vals(static_cast<size_t>(history) * channels);
    std::vector<float> weight_vals(static_cast<size_t>(taps) * channels);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.25f;
    }
    for (size_t i = 0; i < state_vals.size(); ++i) {
      state_vals[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f;
    }
    for (size_t i = 0; i < weight_vals.size(); ++i) {
      weight_vals[i] =
          static_cast<float>(static_cast<int>(i % 11) - 5) * 0.125f;
    }
    std::vector<float> dyn_vals;
    if (num_heads > 0) {
      dyn_vals.resize(static_cast<size_t>(tokens) * num_heads * taps);
      for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < num_heads; ++h) {
          for (int lag = 0; lag < taps; ++lag) {
            dyn_vals[(t * num_heads + h) * taps + lag] =
                (lag == 0 ? 1.25f : -0.2f * static_cast<float>(lag)) +
                0.05f * static_cast<float>((t + h) % 4);
          }
        }
      }
    }

    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& x = subgraph.EmplaceTensor();
    x.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, channels}));
    x.SetName("x");
    auto& state = subgraph.EmplaceTensor();
    state.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, history, channels}));
    state.SetName("state");
    auto& weight = subgraph.EmplaceTensor();
    weight.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, taps, channels}));
    weight.SetName("weight");
    SetWeightsFromUnownedBuffer(
        weight.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(weight_vals.data()),
            weight_vals.size() * sizeof(float)));
    auto& y = subgraph.EmplaceTensor();
    y.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, channels}));
    y.SetName("y");
    auto& new_state = subgraph.EmplaceTensor();
    new_state.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                           {1, history, channels}));
    new_state.SetName("new_state");

    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.short_conv_step";
    flexbuffers::Builder attrs;
    const auto map = attrs.StartMap();
    attrs.Int("conv_L_cache", taps);
    attrs.Bool("is_gated", false);
    attrs.Bool("use_silu", false);
    if (residual_scale > 0.0f) {
      attrs.Float("residual_scale", residual_scale);
    }
    if (num_heads > 0) {
      attrs.Int("num_heads", num_heads);
    }
    attrs.EndMap(map);
    attrs.Finish();
    composite.composite_attributes = attrs.GetBuffer();
    tflite::BuiltinOptions2Union opts;
    opts.Set(std::move(composite));
    litert::internal::SetTflOptions2(op, std::move(opts));

    litert::internal::AttachInput(&x, op);
    litert::internal::AttachInput(&state, op);
    litert::internal::AttachInput(&weight, op);
    subgraph.Inputs().push_back(&x);
    subgraph.Inputs().push_back(&state);
    if (num_heads > 0) {
      auto& dyn = subgraph.EmplaceTensor();
      dyn.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, tokens, num_heads * taps}));
      dyn.SetName("dyn_weight");
      litert::internal::AttachInput(&dyn, op);
      subgraph.Inputs().push_back(&dyn);
    }
    if (valid_len.has_value()) {
      auto& vlen = subgraph.EmplaceTensor();
      vlen.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
      vlen.SetName("valid_len");
      litert::internal::AttachInput(&vlen, op);
      subgraph.Inputs().push_back(&vlen);
    }
    litert::internal::AttachOutput(&y, op);
    litert::internal::AttachOutput(&new_state, op);
    subgraph.Outputs().push_back(&y);
    subgraph.Outputs().push_back(&new_state);

    litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]));
    ScopedTestEnv fp32_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
    auto built = litert::nvidia::BuildTensorRtEngine(graph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->output_names.size(), 2u);
    EXPECT_NE(built->output_names[1].find("__litert_in_place_of_1"),
              std::string::npos)
        << built->output_names[1];

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    void* d_x = nullptr;
    void* d_state = nullptr;
    void* d_dyn = nullptr;
    void* d_valid = nullptr;
    void* d_y = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, x_vals.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_state, state_vals.size() * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_y, x_vals.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_x, x_vals.data(), x_vals.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_state, state_vals.data(),
                   state_vals.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    size_t in_idx = 0;
    ASSERT_TRUE(
        context->setTensorAddress(built->input_names[in_idx++].c_str(), d_x));
    ASSERT_TRUE(context->setTensorAddress(built->input_names[in_idx++].c_str(),
                                          d_state));
    if (num_heads > 0) {
      ASSERT_EQ(cudaMalloc(&d_dyn, dyn_vals.size() * sizeof(float)),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_dyn, dyn_vals.data(), dyn_vals.size() * sizeof(float),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_TRUE(context->setTensorAddress(
          built->input_names[in_idx++].c_str(), d_dyn));
    }
    if (valid_len.has_value()) {
      const int32_t v = *valid_len;
      ASSERT_EQ(cudaMalloc(&d_valid, sizeof(int32_t)), cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_valid, &v, sizeof(int32_t), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_TRUE(context->setTensorAddress(
          built->input_names[in_idx++].c_str(), d_valid));
    }
    ASSERT_TRUE(context->setTensorAddress(built->output_names[0].c_str(), d_y));
    // Bind state output in place to d_state.
    ASSERT_TRUE(
        context->setTensorAddress(built->output_names[1].c_str(), d_state));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> got_y(x_vals.size());
    std::vector<float> got_state(state_vals.size());
    ASSERT_EQ(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(got_state.data(), d_state, got_state.size() * sizeof(float),
                   cudaMemcpyDeviceToHost),
        cudaSuccess);

    std::vector<float> window = state_vals;
    window.insert(window.end(), x_vals.begin(), x_vals.end());
    const int head_channels = num_heads > 0 ? channels / num_heads : channels;
    for (int t = 0; t < tokens; ++t) {
      for (int c = 0; c < channels; ++c) {
        double acc = 0.0;
        const int h = num_heads > 0 ? c / head_channels : 0;
        for (int j = 0; j < taps; ++j) {
          double w = weight_vals[static_cast<size_t>(j) * channels + c];
          if (num_heads > 0) {
            w += dyn_vals[(t * num_heads + h) * taps + (taps - 1 - j)];
          }
          acc += w * window[static_cast<size_t>(t + j) * channels + c];
        }
        if (residual_scale > 0.0f) {
          acc = (acc + x_vals[static_cast<size_t>(t) * channels + c]) *
                static_cast<double>(residual_scale);
        }
        EXPECT_NEAR(got_y[static_cast<size_t>(t) * channels + c], acc, 1e-4)
            << "t=" << t << " c=" << c;
      }
    }
    const int valid =
        valid_len.has_value() ? std::clamp(*valid_len, 0, tokens) : tokens;
    for (int j = 0; j < history; ++j) {
      for (int c = 0; c < channels; ++c) {
        EXPECT_FLOAT_EQ(got_state[static_cast<size_t>(j) * channels + c],
                        window[static_cast<size_t>(valid + j) * channels + c]);
      }
    }

    cudaStreamDestroy(stream);
    cudaFree(d_x);
    cudaFree(d_state);
    if (d_dyn != nullptr) cudaFree(d_dyn);
    if (d_valid != nullptr) cudaFree(d_valid);
    cudaFree(d_y);
  };

  run_case(/*tokens=*/1, /*channels=*/64, /*taps=*/4, 0.4472136f, 0,
           std::nullopt);
  run_case(/*tokens=*/5, /*channels=*/64, /*taps=*/4, 0.4472136f, 0, 3);
  run_case(/*tokens=*/1, /*channels=*/64, /*taps=*/4, 0.3333333f, 4,
           std::nullopt);
  run_case(/*tokens=*/5, /*channels=*/64, /*taps=*/4, 0.3333333f, 4, 3);
}

TEST(TensorRtGraphBuilderTest,
     ShortConvStepCompositeRejectsUnknownAttrsAndBadArity) {
  auto is_supported = [](bool with_dyn, std::vector<int32_t> dyn_shape,
                         bool with_valid, auto fill_attrs) {
    constexpr int32_t kTokens = 2, kChannels = 64, kTaps = 4;
    std::vector<float> weight_vals(static_cast<size_t>(kTaps) * kChannels,
                                   0.0f);
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& x = subgraph.EmplaceTensor();
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                   {1, kTokens, kChannels}));
    auto& state = subgraph.EmplaceTensor();
    state.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, kTaps - 1, kChannels}));
    auto& weight = subgraph.EmplaceTensor();
    weight.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kTaps, kChannels}));
    SetWeightsFromUnownedBuffer(
        weight.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(weight_vals.data()),
            weight_vals.size() * sizeof(float)));
    auto& y = subgraph.EmplaceTensor();
    y.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                   {1, kTokens, kChannels}));
    auto& new_state = subgraph.EmplaceTensor();
    new_state.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                           {1, kTaps - 1, kChannels}));

    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = "odml.short_conv_step";
    flexbuffers::Builder attrs;
    const auto map = attrs.StartMap();
    attrs.Int("conv_L_cache", kTaps);
    attrs.Bool("is_gated", false);
    attrs.Bool("use_silu", false);
    fill_attrs(&attrs);
    attrs.EndMap(map);
    attrs.Finish();
    composite.composite_attributes = attrs.GetBuffer();
    tflite::BuiltinOptions2Union opts;
    opts.Set(std::move(composite));
    litert::internal::SetTflOptions2(op, std::move(opts));

    litert::internal::AttachInput(&x, op);
    litert::internal::AttachInput(&state, op);
    litert::internal::AttachInput(&weight, op);
    subgraph.Inputs().push_back(&x);
    subgraph.Inputs().push_back(&state);
    if (with_dyn) {
      auto& dyn = subgraph.EmplaceTensor();
      dyn.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dyn_shape));
      litert::internal::AttachInput(&dyn, op);
      subgraph.Inputs().push_back(&dyn);
    }
    if (with_valid) {
      auto& vlen = subgraph.EmplaceTensor();
      vlen.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
      litert::internal::AttachInput(&vlen, op);
      subgraph.Inputs().push_back(&vlen);
    }
    litert::internal::AttachOutput(&y, op);
    litert::internal::AttachOutput(&new_state, op);
    subgraph.Outputs().push_back(&y);
    subgraph.Outputs().push_back(&new_state);

    litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
    return litert::nvidia::IsTensorRtOpSupported(graph.Ops()[0]);
  };

  // Unknown attribute rejected.
  EXPECT_FALSE(is_supported(false, {}, false, [](flexbuffers::Builder* b) {
    b->Int("unknown_attr", 1);
  }));
  // Non-positive residual_scale rejected.
  EXPECT_FALSE(is_supported(false, {}, false, [](flexbuffers::Builder* b) {
    b->Float("residual_scale", 0.0f);
  }));
  // num_heads not dividing channels rejected.
  EXPECT_FALSE(
      is_supported(true, {1, 2, 12}, false,
                   [](flexbuffers::Builder* b) { b->Int("num_heads", 3); }));
  // Dynamic num_heads without dyn_weight input (3 inputs) rejected.
  EXPECT_FALSE(is_supported(false, {}, false, [](flexbuffers::Builder* b) {
    b->Int("num_heads", 4);
  }));
  // Static form with 5 inputs rejected.
  EXPECT_FALSE(
      is_supported(true, {1, 2, 16}, true, [](flexbuffers::Builder*) {}));
  // Wrong dyn_weight width rejected.
  EXPECT_FALSE(
      is_supported(true, {1, 2, 8}, false,
                   [](flexbuffers::Builder* b) { b->Int("num_heads", 4); }));
}

// An LM head whose exporter kept the bias outside the projection: INT8
// per-channel FULLY_CONNECTED -> ADD(constant) -> soft cap -> RESHAPE. The
// whole tail stays in FP32, and the head keeps its declared output rank.
TEST(TensorRtGraphBuilderTest, Fp32LogitsTailTakesConstantAddAndReshapesHead) {
  constexpr int32_t kDim = 64;
  constexpr int32_t kVocab = 128;
  std::vector<int8_t> weights(static_cast<size_t>(kVocab) * kDim);
  std::vector<float> scales(kVocab);
  std::vector<int64_t> zps(kVocab, 0);
  std::vector<float> bias(kVocab);
  for (int r = 0; r < kVocab; ++r) {
    scales[r] = 0.03125f + 1.111e-4f * static_cast<float>(r + 1);
    bias[r] = 0.1357f * static_cast<float>((r % 17) - 8);
    for (int c = 0; c < kDim; ++c) {
      weights[static_cast<size_t>(r) * kDim + c] =
          static_cast<int8_t>(((r * 29 + c * 11) % 255) - 127);
    }
  }
  const float inv_cap = 1.0f / 30.0f;
  const float cap = 30.0f;
  const std::vector<int32_t> out_shape_val = {1, 1, kVocab};

  auto run_tail = [&](bool with_softcap_tail, const char* fp32_tail_env,
                      const std::vector<float>& host_in) {
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& x = subgraph.EmplaceTensor();
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kDim}));
    x.SetName("hidden");
    auto& w = subgraph.EmplaceTensor();
    w.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {kVocab, kDim}));
    w.SetName("lm_head_w");
    SetWeightsFromUnownedBuffer(
        w.Weights(),
        litert::BufferRef<uint8_t>(weights.data(), weights.size()));
    w.SetQarams(
        MakePerChannelQuantization(scales, zps, /*quantized_dim=*/0, w));
    // Declared rank-2 output [1, kVocab] for rank-3 input [1, 1, kDim].
    auto& fc_out = subgraph.EmplaceTensor();
    fc_out.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kVocab}));
    fc_out.SetName("fc_out");
    auto& fc = subgraph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion fc_u;
    fc_u.Set(std::move(fc_opts));
    litert::internal::SetTflOptions(fc, std::move(fc_u));
    litert::internal::AttachInput(&x, fc);
    litert::internal::AttachInput(&w, fc);
    litert::internal::AttachOutput(&fc_out, fc);
    subgraph.Inputs().push_back(&x);

    LiteRtTensorT* final_out = &fc_out;
    if (with_softcap_tail) {
      auto& b = subgraph.EmplaceTensor();
      b.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {kVocab}));
      SetWeightsFromUnownedBuffer(
          b.Weights(), litert::BufferRef<uint8_t>(
                           reinterpret_cast<const uint8_t*>(bias.data()),
                           bias.size() * sizeof(float)));
      auto& added = subgraph.EmplaceTensor();
      added.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kVocab}));
      auto& add_op = subgraph.EmplaceOp();
      add_op.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::AddOptionsT add_opts;
      add_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
      tflite::BuiltinOptionsUnion add_u;
      add_u.Set(std::move(add_opts));
      litert::internal::SetTflOptions(add_op, std::move(add_u));
      litert::internal::AttachInput(&fc_out, add_op);
      litert::internal::AttachInput(&b, add_op);
      litert::internal::AttachOutput(&added, add_op);

      auto& c_inv = subgraph.EmplaceTensor();
      c_inv.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
      SetWeightsFromUnownedBuffer(
          c_inv.Weights(),
          litert::BufferRef<uint8_t>(&inv_cap, sizeof(inv_cap)));
      auto& scaled = subgraph.EmplaceTensor();
      scaled.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kVocab}));
      auto& mul1 = subgraph.EmplaceOp();
      mul1.SetOpCode(kLiteRtOpCodeTflMul);
      tflite::MulOptionsT mul1_opts;
      mul1_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
      tflite::BuiltinOptionsUnion mul1_u;
      mul1_u.Set(std::move(mul1_opts));
      litert::internal::SetTflOptions(mul1, std::move(mul1_u));
      litert::internal::AttachInput(&added, mul1);
      litert::internal::AttachInput(&c_inv, mul1);
      litert::internal::AttachOutput(&scaled, mul1);

      auto& th = subgraph.EmplaceTensor();
      th.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kVocab}));
      auto& tanh_op = subgraph.EmplaceOp();
      tanh_op.SetOpCode(kLiteRtOpCodeTflTanh);
      litert::internal::AttachInput(&scaled, tanh_op);
      litert::internal::AttachOutput(&th, tanh_op);

      auto& c_cap = subgraph.EmplaceTensor();
      c_cap.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
      SetWeightsFromUnownedBuffer(
          c_cap.Weights(), litert::BufferRef<uint8_t>(&cap, sizeof(cap)));
      auto& capped = subgraph.EmplaceTensor();
      capped.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kVocab}));
      auto& mul2 = subgraph.EmplaceOp();
      mul2.SetOpCode(kLiteRtOpCodeTflMul);
      tflite::MulOptionsT mul2_opts;
      mul2_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
      tflite::BuiltinOptionsUnion mul2_u;
      mul2_u.Set(std::move(mul2_opts));
      litert::internal::SetTflOptions(mul2, std::move(mul2_u));
      litert::internal::AttachInput(&th, mul2);
      litert::internal::AttachInput(&c_cap, mul2);
      litert::internal::AttachOutput(&capped, mul2);

      auto& shape_t = subgraph.EmplaceTensor();
      shape_t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));
      SetWeightsFromUnownedBuffer(
          shape_t.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(out_shape_val.data()),
              out_shape_val.size() * sizeof(int32_t)));
      auto& reshaped = subgraph.EmplaceTensor();
      reshaped.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kVocab}));
      auto& reshape_op = subgraph.EmplaceOp();
      reshape_op.SetOpCode(kLiteRtOpCodeTflReshape);
      litert::internal::AttachInput(&capped, reshape_op);
      litert::internal::AttachInput(&shape_t, reshape_op);
      litert::internal::AttachOutput(&reshaped, reshape_op);
      final_out = &reshaped;
    }
    final_out->SetName("logits");
    subgraph.Outputs().push_back(final_out);

    ScopedTestEnv gemv_env("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                           "cuda_gemv");
    ScopedTestEnv tail_env("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", fp32_tail_env);
    litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
    auto built = litert::nvidia::BuildTensorRtEngine(graph);
    EXPECT_TRUE(built.HasValue()) << built.Error().Message();
    if (!built.HasValue()) return std::vector<float>{};

    // The engine output has the declared rank: 2 for the bare head, 3 for the
    // reshaped tail.
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    EXPECT_NE(engine, nullptr);
    if (engine != nullptr) {
      const auto dims = engine->getTensorShape(built->output_names[0].c_str());
      EXPECT_EQ(dims.nbDims, with_softcap_tail ? 3 : 2);
    }
    return RunEngineFloatOutputs(*built, host_in, {kVocab})[0];
  };

  std::vector<float> host_in(kDim);
  for (int i = 0; i < kDim; ++i) {
    // Exact BF16 inputs so only head/tail precision differs from FP32 ref.
    host_in[i] = static_cast<float>((i % 9) - 4) * 0.5f;
  }
  const auto got_fp32_tail = run_tail(/*with_softcap_tail=*/true, "1", host_in);
  ASSERT_EQ(got_fp32_tail.size(), static_cast<size_t>(kVocab));
  // Bare head (no trailing RESHAPE) must still emit declared rank 2.
  const auto got_bare_head =
      run_tail(/*with_softcap_tail=*/false, "1", host_in);
  ASSERT_EQ(got_bare_head.size(), static_cast<size_t>(kVocab));

  for (int r = 0; r < kVocab; ++r) {
    double sum = 0.0;
    for (int c = 0; c < kDim; ++c) {
      sum += static_cast<double>(host_in[c]) *
             weights[static_cast<size_t>(r) * kDim + c];
    }
    const double head_val = sum * scales[r];
    EXPECT_NEAR(got_bare_head[r], head_val, 1e-3) << "bare r=" << r;
    const double expected_tail = std::tanh((head_val + bias[r]) / 30.0) * 30.0;
    EXPECT_NEAR(got_fp32_tail[r], expected_tail, 1e-3) << "tail r=" << r;
  }
}

TEST(TensorRtGraphBuilderTest, Fp32RouterChainPreservesTopKOrderAndWeights) {
  constexpr int32_t kDim = 16;
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  std::vector<float> w_vals(static_cast<size_t>(kExperts) * kDim, 0.0f);
  std::vector<float> bias_vals(kExperts, 0.0f);
  for (int e = 0; e < kExperts; ++e) {
    // Distinct closely-spaced logits that would collide if truncated to BF16.
    w_vals[static_cast<size_t>(e) * kDim + 0] =
        0.5f + 0.004f * static_cast<float>(e);
    w_vals[static_cast<size_t>(e) * kDim + 1] =
        -0.01f * static_cast<float>(e % 5);
    bias_vals[e] = 0.0123f * static_cast<float>((e % 7) - 3);
  }
  const int32_t k_val = kTopK;
  const std::vector<int32_t> flat_shape = {kTopK};
  const int32_t sum_axis = 2;
  const float eps_floor = 1e-4f;
  const float route_scale = 8.0f;

  auto run_router = [&](const char* fp32_router_env,
                        const std::vector<float>& host_in,
                        std::vector<float>* out_weights,
                        std::vector<int32_t>* out_indices) {
    LiteRtModelT model;
    auto& sg = model.EmplaceSubgraph();
    auto& x = sg.EmplaceTensor();
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kDim}));
    auto& w = sg.EmplaceTensor();
    w.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {kExperts, kDim}));
    SetWeightsFromUnownedBuffer(
        w.Weights(), litert::BufferRef<uint8_t>(
                         reinterpret_cast<const uint8_t*>(w_vals.data()),
                         w_vals.size() * sizeof(float)));
    auto& logits = sg.EmplaceTensor();
    logits.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kExperts}));
    auto& fc = sg.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion fc_u;
    fc_u.Set(std::move(fc_opts));
    litert::internal::SetTflOptions(fc, std::move(fc_u));
    litert::internal::AttachInput(&x, fc);
    litert::internal::AttachInput(&w, fc);
    litert::internal::AttachOutput(&logits, fc);

    auto& probs = sg.EmplaceTensor();
    probs.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kExperts}));
    auto& sig = sg.EmplaceOp();
    sig.SetOpCode(kLiteRtOpCodeTflLogistic);
    litert::internal::AttachInput(&logits, sig);
    litert::internal::AttachOutput(&probs, sig);

    auto& bias3d = sg.EmplaceTensor();
    bias3d.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kExperts}));
    SetWeightsFromUnownedBuffer(
        bias3d.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(bias_vals.data()),
            bias_vals.size() * sizeof(float)));
    auto& biased = sg.EmplaceTensor();
    biased.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kExperts}));
    auto& add = sg.EmplaceOp();
    add.SetOpCode(kLiteRtOpCodeTflAdd);
    tflite::AddOptionsT add_opts;
    add_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion add_u;
    add_u.Set(std::move(add_opts));
    litert::internal::SetTflOptions(add, std::move(add_u));
    litert::internal::AttachInput(&probs, add);
    litert::internal::AttachInput(&bias3d, add);
    litert::internal::AttachOutput(&biased, add);

    auto& k_t = sg.EmplaceTensor();
    k_t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {}));
    SetWeightsFromUnownedBuffer(
        k_t.Weights(), litert::BufferRef<uint8_t>(&k_val, sizeof(k_val)));
    auto& top_vals = sg.EmplaceTensor();
    top_vals.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kTopK}));
    auto& top_idx = sg.EmplaceTensor();
    top_idx.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt32, {1, 1, kTopK}));
    auto& topk = sg.EmplaceOp();
    topk.SetOpCode(kLiteRtOpCodeTflTopkV2);
    litert::internal::AttachInput(&biased, topk);
    litert::internal::AttachInput(&k_t, topk);
    litert::internal::AttachOutput(&top_vals, topk);
    litert::internal::AttachOutput(&top_idx, topk);

    auto& shape_t = sg.EmplaceTensor();
    shape_t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
    SetWeightsFromUnownedBuffer(
        shape_t.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(flat_shape.data()),
            flat_shape.size() * sizeof(int32_t)));
    auto& flat_idx = sg.EmplaceTensor();
    flat_idx.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {kTopK}));
    auto& rsh = sg.EmplaceOp();
    rsh.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&top_idx, rsh);
    litert::internal::AttachInput(&shape_t, rsh);
    litert::internal::AttachOutput(&flat_idx, rsh);

    auto& bias1d = sg.EmplaceTensor();
    bias1d.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {kExperts}));
    SetWeightsFromUnownedBuffer(
        bias1d.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(bias_vals.data()),
            bias_vals.size() * sizeof(float)));
    auto& gathered = sg.EmplaceTensor();
    gathered.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {kTopK}));
    auto& gather = sg.EmplaceOp();
    gather.SetOpCode(kLiteRtOpCodeTflGather);
    tflite::GatherOptionsT g_opts;
    g_opts.axis = 0;
    g_opts.batch_dims = 0;
    tflite::BuiltinOptionsUnion g_u;
    g_u.Set(std::move(g_opts));
    litert::internal::SetTflOptions(gather, std::move(g_u));
    litert::internal::AttachInput(&bias1d, gather);
    litert::internal::AttachInput(&flat_idx, gather);
    litert::internal::AttachOutput(&gathered, gather);

    auto& unbiased = sg.EmplaceTensor();
    unbiased.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kTopK}));
    auto& sub = sg.EmplaceOp();
    sub.SetOpCode(kLiteRtOpCodeTflSub);
    tflite::SubOptionsT sub_opts;
    sub_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion sub_u;
    sub_u.Set(std::move(sub_opts));
    litert::internal::SetTflOptions(sub, std::move(sub_u));
    litert::internal::AttachInput(&top_vals, sub);
    litert::internal::AttachInput(&gathered, sub);
    litert::internal::AttachOutput(&unbiased, sub);

    auto& axis_t = sg.EmplaceTensor();
    axis_t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));
    SetWeightsFromUnownedBuffer(
        axis_t.Weights(),
        litert::BufferRef<uint8_t>(&sum_axis, sizeof(sum_axis)));
    auto& sum_t = sg.EmplaceTensor();
    sum_t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 1}));
    auto& sum_op = sg.EmplaceOp();
    sum_op.SetOpCode(kLiteRtOpCodeTflSum);
    tflite::ReducerOptionsT red_opts;
    red_opts.keep_dims = true;
    tflite::BuiltinOptionsUnion red_u;
    red_u.Set(std::move(red_opts));
    litert::internal::SetTflOptions(sum_op, std::move(red_u));
    litert::internal::AttachInput(&unbiased, sum_op);
    litert::internal::AttachInput(&axis_t, sum_op);
    litert::internal::AttachOutput(&sum_t, sum_op);

    auto& floor_t = sg.EmplaceTensor();
    floor_t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 1}));
    SetWeightsFromUnownedBuffer(
        floor_t.Weights(),
        litert::BufferRef<uint8_t>(&eps_floor, sizeof(eps_floor)));
    auto& denom = sg.EmplaceTensor();
    denom.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 1}));
    auto& max_op = sg.EmplaceOp();
    max_op.SetOpCode(kLiteRtOpCodeTflMaximum);
    litert::internal::AttachInput(&sum_t, max_op);
    litert::internal::AttachInput(&floor_t, max_op);
    litert::internal::AttachOutput(&denom, max_op);

    auto& norm = sg.EmplaceTensor();
    norm.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kTopK}));
    auto& div_op = sg.EmplaceOp();
    div_op.SetOpCode(kLiteRtOpCodeTflDiv);
    tflite::DivOptionsT div_opts;
    div_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion div_u;
    div_u.Set(std::move(div_opts));
    litert::internal::SetTflOptions(div_op, std::move(div_u));
    litert::internal::AttachInput(&unbiased, div_op);
    litert::internal::AttachInput(&denom, div_op);
    litert::internal::AttachOutput(&norm, div_op);

    auto& scale_t = sg.EmplaceTensor();
    scale_t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
    SetWeightsFromUnownedBuffer(
        scale_t.Weights(),
        litert::BufferRef<uint8_t>(&route_scale, sizeof(route_scale)));
    auto& out_w = sg.EmplaceTensor();
    out_w.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, kTopK}));
    auto& mul_op = sg.EmplaceOp();
    mul_op.SetOpCode(kLiteRtOpCodeTflMul);
    tflite::MulOptionsT mul_opts;
    mul_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion mul_u;
    mul_u.Set(std::move(mul_opts));
    litert::internal::SetTflOptions(mul_op, std::move(mul_u));
    litert::internal::AttachInput(&norm, mul_op);
    litert::internal::AttachInput(&scale_t, mul_op);
    litert::internal::AttachOutput(&out_w, mul_op);

    sg.Inputs().push_back(&x);
    sg.Outputs().push_back(&out_w);
    sg.Outputs().push_back(&top_idx);

    ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_FP32_ROUTER", fp32_router_env);
    litert::compiler::Subgraph graph(LrtGetCompilerContext(), &sg);
    auto built = litert::nvidia::BuildTensorRtEngine(graph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        engine->createExecutionContext());
    ASSERT_NE(ctx, nullptr);

    void* d_in = nullptr;
    void* d_w = nullptr;
    void* d_i = nullptr;
    ASSERT_EQ(cudaMalloc(&d_in, host_in.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_w, kTopK * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_i, kTopK * sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in, host_in.data(), host_in.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(ctx->setTensorAddress(built->input_names[0].c_str(), d_in));
    ASSERT_TRUE(ctx->setTensorAddress(built->output_names[0].c_str(), d_w));
    ASSERT_TRUE(ctx->setTensorAddress(built->output_names[1].c_str(), d_i));
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(ctx->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    out_weights->resize(kTopK);
    out_indices->resize(kTopK);
    ASSERT_EQ(cudaMemcpy(out_weights->data(), d_w, kTopK * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_indices->data(), d_i, kTopK * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_w);
    cudaFree(d_i);
  };

  std::vector<float> host_in(kDim, 0.0f);
  host_in[0] = 1.0f;
  host_in[1] = 0.5f;
  std::vector<float> got_w, off_w;
  std::vector<int32_t> got_i, off_i;
  ASSERT_NO_FATAL_FAILURE(run_router("1", host_in, &got_w, &got_i));
  ASSERT_NO_FATAL_FAILURE(run_router("0", host_in, &off_w, &off_i));

  std::vector<std::pair<double, int32_t>> scored;
  std::vector<double> probs(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    double dot = 0.0;
    for (int d = 0; d < kDim; ++d) {
      dot += host_in[d] * w_vals[static_cast<size_t>(e) * kDim + d];
    }
    probs[e] = 1.0 / (1.0 + std::exp(-dot));
    scored.push_back({probs[e] + bias_vals[e], e});
  }
  std::stable_sort(
      scored.begin(), scored.end(),
      [](const auto& a, const auto& b) { return a.first > b.first; });
  double denom = 0.0;
  for (int i = 0; i < kTopK; ++i) denom += probs[scored[i].second];
  denom = std::max(denom, static_cast<double>(eps_floor));
  for (int i = 0; i < kTopK; ++i) {
    EXPECT_EQ(got_i[i], scored[i].second) << "i=" << i;
    EXPECT_NEAR(got_w[i], probs[scored[i].second] / denom * route_scale, 1e-4)
        << "i=" << i;
  }
}

TEST(TensorRtGraphBuilderTest,
     LoopedSharedWeightsSkipGemvGroupToAvoidWeightStoreDuplication) {
  ScopedTestEnv gemv_env("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                         "cuda_gemv");
  ScopedTestEnv fuse_env("LITERT_NVIDIA_TENSORRT_FUSE_GEMV_GROUPS", "1");
  constexpr int32_t kIn = 256;
  constexpr int32_t kOut = 64;
  constexpr size_t kWeightBytes = static_cast<size_t>(kOut) * kIn;

  auto fill_int8 = [](size_t count, uint32_t seed) {
    std::vector<int8_t> values(count);
    uint32_t state = seed;
    for (auto& v : values) {
      state = state * 1664525u + 1013904223u;
      v = static_cast<int8_t>(state >> 24);
    }
    return values;
  };
  auto fill_scales = [](int32_t count, float base) {
    std::vector<float> scales(count);
    for (int32_t i = 0; i < count; ++i) {
      scales[i] = base * (1.0f + 0.125f * static_cast<float>(i % 7));
    }
    return scales;
  };

  const auto w_sa = fill_int8(kWeightBytes, 111u);
  const auto w_sb = fill_int8(kWeightBytes, 222u);
  const auto w_ua = fill_int8(kWeightBytes, 333u);
  const auto w_ub = fill_int8(kWeightBytes, 444u);
  const auto s_sa = fill_scales(kOut, 0.0009765625f);
  const auto s_sb = fill_scales(kOut, 0.00146484375f);
  const auto s_ua = fill_scales(kOut, 0.000732421875f);
  const auto s_ub = fill_scales(kOut, 0.001220703125f);

  auto build_looped_model = [&](const uint8_t* ptr_sa, const uint8_t* ptr_sb,
                                const uint8_t* ptr_ua, const uint8_t* ptr_ub) {
    LiteRtModelT model;
    auto& sg = model.EmplaceSubgraph();
    const auto add_tensor = [&](const char* name, LiteRtElementType type,
                                std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = sg.EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(type, std::move(dims)));
      return t;
    };
    const auto add_int8 =
        [&](const char* name, const uint8_t* ptr,
            const std::vector<float>& scales) -> LiteRtTensorT& {
      auto& t = add_tensor(name, kLiteRtElementTypeInt8, {kOut, kIn});
      SetWeightsFromUnownedBuffer(
          t.Weights(), litert::BufferRef<uint8_t>(ptr, kWeightBytes));
      t.SetQarams(MakePerChannelQuantization(
          scales, std::vector<int64_t>(scales.size(), 0), /*quantized_dim=*/0,
          t));
      return t;
    };
    const auto add_fc = [&](LiteRtTensorT& in, LiteRtTensorT& w,
                            const char* name) -> LiteRtTensorT& {
      auto& out = add_tensor(name, kLiteRtElementTypeFloat32, {1, 1, kOut});
      auto& op = sg.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      fc_options.fused_activation_function =
          tflite::ActivationFunctionType_NONE;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(op, std::move(options));
      litert::internal::AttachInput(&in, op);
      litert::internal::AttachInput(&w, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    const auto add_sum = [&](LiteRtTensorT& a, LiteRtTensorT& b,
                             const char* name) -> LiteRtTensorT& {
      auto& out = add_tensor(name, kLiteRtElementTypeFloat32, {1, 1, kOut});
      auto& op = sg.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::AddOptionsT add_opts;
      add_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
      tflite::BuiltinOptionsUnion u;
      u.Set(std::move(add_opts));
      litert::internal::SetTflOptions(op, std::move(u));
      litert::internal::AttachInput(&a, op);
      litert::internal::AttachInput(&b, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };

    auto& x0 = add_tensor("x0", kLiteRtElementTypeFloat32, {1, 1, kIn});
    auto& x1 = add_tensor("x1", kLiteRtElementTypeFloat32, {1, 1, kIn});
    auto& x2 = add_tensor("x2", kLiteRtElementTypeFloat32, {1, 1, kIn});
    auto& x3 = add_tensor("x3", kLiteRtElementTypeFloat32, {1, 1, kIn});
    sg.Inputs().push_back(&x0);
    sg.Inputs().push_back(&x1);
    sg.Inputs().push_back(&x2);
    sg.Inputs().push_back(&x3);

    auto& t_sa = add_int8("w_sa", ptr_sa, s_sa);
    auto& t_sb = add_int8("w_sb", ptr_sb, s_sb);
    auto& t_ua = add_int8("w_ua", ptr_ua, s_ua);
    auto& t_ub = add_int8("w_ub", ptr_ub, s_ub);

    // Pass 0: w_sa and w_sb share x0; Pass 1: same weights on x1 and x2.
    auto& p0_a = add_fc(x0, t_sa, "p0_a");
    auto& p0_b = add_fc(x0, t_sb, "p0_b");
    auto& p1_a = add_fc(x1, t_sa, "p1_a");
    auto& p1_b = add_fc(x2, t_sb, "p1_b");
    // Single-use pair on x3 must still fuse into one GEMV group.
    auto& u_a = add_fc(x3, t_ua, "u_a");
    auto& u_b = add_fc(x3, t_ub, "u_b");

    auto& out_a = add_sum(p0_a, p1_a, "out_a");
    auto& out_b = add_sum(p0_b, p1_b, "out_b");
    auto& out_u = add_sum(u_a, u_b, "out_u");
    sg.Outputs().push_back(&out_a);
    sg.Outputs().push_back(&out_b);
    sg.Outputs().push_back(&out_u);
    return model;
  };

  LiteRtModelT model =
      build_looped_model(reinterpret_cast<const uint8_t*>(w_sa.data()),
                         reinterpret_cast<const uint8_t*>(w_sb.data()),
                         reinterpret_cast<const uint8_t*>(w_ua.data()),
                         reinterpret_cast<const uint8_t*>(w_ub.data()));
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &model.Subgraph(0)));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  // Exactly 1 grouped launch for the single-use (w_ua, w_ub) pair on x3, and
  // 4 ungrouped launches for the 4 uses of shared weights (w_sa, w_sb).
  const std::string layers = EngineLayers(*built);
  const std::string kGemvPrefix = "cuda_subbyte_gemv_";
  const std::string kGroupPrefix = "cuda_subbyte_gemv_group_";
  const std::string kSlicePrefix = "cuda_subbyte_gemv_slice";
  size_t group_layers = 0;
  size_t single_layers = 0;
  for (size_t at = layers.find(kGemvPrefix); at != std::string::npos;
       at = layers.find(kGemvPrefix, at + 1)) {
    if (layers.compare(at, kGroupPrefix.size(), kGroupPrefix) == 0) {
      ++group_layers;
    } else if (layers.compare(at, kSlicePrefix.size(), kSlicePrefix) != 0) {
      ++single_layers;
    }
  }
  EXPECT_EQ(group_layers, 1u) << layers;
  EXPECT_EQ(single_layers, 4u) << layers;

  // Execute and verify outputs against FP64 reference.
  std::vector<float> x0_v(kIn), x1_v(kIn), x2_v(kIn), x3_v(kIn);
  for (int i = 0; i < kIn; ++i) {
    x0_v[i] = 0.0625f * static_cast<float>((i % 13) - 6);
    x1_v[i] = 0.0625f * static_cast<float>(((i * 3) % 13) - 6);
    x2_v[i] = 0.0625f * static_cast<float>(((i * 5) % 13) - 6);
    x3_v[i] = 0.0625f * static_cast<float>(((i * 7) % 13) - 6);
  }
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      engine->createExecutionContext());
  ASSERT_NE(ctx, nullptr);
  auto upload = [](const std::vector<float>& v) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, v.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(p, v.data(), v.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    return p;
  };
  void* d_in[4] = {upload(x0_v), upload(x1_v), upload(x2_v), upload(x3_v)};
  void* d_out[3] = {nullptr, nullptr, nullptr};
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(ctx->setTensorAddress(built->input_names[i].c_str(), d_in[i]));
  }
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(cudaMalloc(&d_out[i], kOut * sizeof(float)), cudaSuccess);
    ASSERT_TRUE(
        ctx->setTensorAddress(built->output_names[i].c_str(), d_out[i]));
  }
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(ctx->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<float> got[3];
  for (int i = 0; i < 3; ++i) {
    got[i].resize(kOut);
    ASSERT_EQ(cudaMemcpy(got[i].data(), d_out[i], kOut * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  cudaStreamDestroy(stream);
  for (void* p : d_in) cudaFree(p);
  for (void* p : d_out) cudaFree(p);

  auto dot_fc = [&](const std::vector<float>& x, const std::vector<int8_t>& w,
                    const std::vector<float>& s, int32_t r) {
    double acc = 0.0;
    for (int32_t c = 0; c < kIn; ++c) {
      acc += x[c] * w[static_cast<size_t>(r) * kIn + c];
    }
    return acc * s[r];
  };
  for (int32_t r = 0; r < kOut; ++r) {
    const double exp_a =
        dot_fc(x0_v, w_sa, s_sa, r) + dot_fc(x1_v, w_sa, s_sa, r);
    const double exp_b =
        dot_fc(x0_v, w_sb, s_sb, r) + dot_fc(x2_v, w_sb, s_sb, r);
    const double exp_u =
        dot_fc(x3_v, w_ua, s_ua, r) + dot_fc(x3_v, w_ub, s_ub, r);
    EXPECT_NEAR(got[0][r], exp_a, 0.03 * std::fabs(exp_a) + 1e-2)
        << "a r=" << r;
    EXPECT_NEAR(got[1][r], exp_b, 0.03 * std::fabs(exp_b) + 1e-2)
        << "b r=" << r;
    EXPECT_NEAR(got[2][r], exp_u, 0.03 * std::fabs(exp_u) + 1e-2)
        << "u r=" << r;
  }

#ifndef _WIN32
  if (litert::nvidia::TensorRtWeightHoldersSupported()) {
    constexpr uint64_t kGranule = 2u << 20;
    constexpr uint64_t kOff0 = 4096;
    const uint64_t off1 = kOff0 + kWeightBytes + 4096;
    const uint64_t off2 = off1 + kWeightBytes + 4096;
    const uint64_t off3 = off2 + kWeightBytes + 4096;
    std::vector<uint8_t> file_bytes(off3 + kWeightBytes + 256, 0);
    std::memcpy(file_bytes.data() + kOff0, w_sa.data(), kWeightBytes);
    std::memcpy(file_bytes.data() + off1, w_sb.data(), kWeightBytes);
    std::memcpy(file_bytes.data() + off2, w_ua.data(), kWeightBytes);
    std::memcpy(file_bytes.data() + off3, w_ub.data(), kWeightBytes);

    const std::string path =
        testing::TempDir() + "/looped_shared_weights_store.bin";
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(write(fd, file_bytes.data(), file_bytes.size()),
              static_cast<ssize_t>(file_bytes.size()));
    auto* mapping = static_cast<const uint8_t*>(mmap(nullptr, file_bytes.size(),
                                                     PROT_READ | PROT_WRITE,
                                                     MAP_PRIVATE, fd, 0));
    close(fd);
    ASSERT_NE(mapping, MAP_FAILED);

    auto store = litert::nvidia::TensorRtWeightStoreBuilder::Create(
        path, kGranule, /*segment_bytes=*/kGranule);
    ASSERT_TRUE(store.HasValue()) << store.Error().Message();
    LiteRtModelT store_model = build_looped_model(
        mapping + kOff0, mapping + off1, mapping + off2, mapping + off3);
    auto store_built = litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(),
                                   &store_model.Subgraph(0)),
        {}, store->get());
    ASSERT_TRUE(store_built.HasValue()) << store_built.Error().Message();
    (*store)->EndPartition();

    ASSERT_EQ((*store)->segments().size(), 1u);
    const auto& segment = (*store)->segments()[0];
    // Exactly 4 pieces (one per unique weight) instead of 6 (grouped + single).
    EXPECT_EQ(segment.pieces.size(), 4u);
    // The size of a closed segment is a multiple of the granule. The bytes of
    // the pieces are what the weights take, each unique weight once.
    uint64_t piece_bytes = 0;
    for (const auto& piece : segment.pieces) {
      piece_bytes += piece.size;
    }
    EXPECT_EQ(piece_bytes, 4u * kWeightBytes);
    EXPECT_EQ(segment.size, kGranule);

    munmap(const_cast<uint8_t*>(mapping), file_bytes.size());
    unlink(path.c_str());
  }
#endif
}

TEST(TensorRtGraphBuilderTest,
     SinkRelPosDecodeAttentionFusesSlidingAndGlobalBlocks) {
  constexpr int kHeads = 2;
  constexpr int kRows = 3;
  constexpr int kDepth = 128;
  constexpr int kSeq = 256;
  constexpr int kWindow = 64;
  constexpr float kFill = -10000.0f;
  constexpr float kThresh = -1.0f;

  // Constant storage kept alive across graph construction & engine build.
  std::vector<int32_t> arange(kSeq);
  for (int j = 0; j < kSeq; ++j) arange[j] = j;
  const int32_t kZeroI32 = 0;
  const int32_t kWinI32 = kWindow;
  const int32_t kWinMinus1I32 = kWindow - 1;
  const float kFillF32 = kFill;
  const float kThreshF32 = kThresh;
  const float kZeroF32 = 0.0f;
  const std::array<int32_t, 2> kShape1x1 = {1, 1};
  const std::array<int32_t, 4> kShape1x1x1xS = {1, 1, 1, kSeq};
  const std::array<int32_t, 1> kShapeS = {kSeq};
  const std::array<int32_t, 4> kShapeBias4D = {1, kHeads, kRows, kSeq};
  const std::array<int32_t, 4> kSliceBegin = {0, 0, 0, 0};
  const std::array<int32_t, 4> kSliceSize = {1, kHeads, kRows, kSeq};

  auto build_model = [&]() {
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto make_const = [&](LiteRtElementType dtype, std::vector<int32_t> dims,
                          const void* data, size_t bytes) -> LiteRtTensorT& {
      auto& t = graph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(dtype, dims));
      SetWeightsFromUnownedBuffer(
          t.Weights(),
          litert::BufferRef<uint8_t>(static_cast<const uint8_t*>(data), bytes));
      return t;
    };
    auto make_input = [&](const char* name, LiteRtElementType dtype,
                          std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = graph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(dtype, dims));
      t.SetName(name);
      graph.Inputs().push_back(&t);
      return t;
    };

    // Shared inputs.
    auto& input_pos = make_input("input_pos", kLiteRtElementTypeInt32, {1});
    auto& decode_mask =
        make_input("decode_mask", kLiteRtElementTypeFloat32, {1, 1, 1, kSeq});
    auto& params = make_input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
    auto& k_start = make_input("k_start", kLiteRtElementTypeInt32, {4});
    auto& v_start = make_input("v_start", kLiteRtElementTypeInt32, {4});

    // Shared constants.
    auto& c_arange = make_const(kLiteRtElementTypeInt32, {1, kSeq},
                                arange.data(), arange.size() * sizeof(int32_t));
    auto& c_zero_i =
        make_const(kLiteRtElementTypeInt32, {}, &kZeroI32, sizeof(int32_t));
    auto& c_win_i =
        make_const(kLiteRtElementTypeInt32, {}, &kWinI32, sizeof(int32_t));
    auto& c_winm1_i = make_const(kLiteRtElementTypeInt32, {}, &kWinMinus1I32,
                                 sizeof(int32_t));
    auto& c_fill_f =
        make_const(kLiteRtElementTypeFloat32, {}, &kFillF32, sizeof(float));
    auto& c_thresh_f =
        make_const(kLiteRtElementTypeFloat32, {}, &kThreshF32, sizeof(float));
    auto& c_zero_f =
        make_const(kLiteRtElementTypeFloat32, {}, &kZeroF32, sizeof(float));
    auto& c_s1x1 = make_const(kLiteRtElementTypeInt32, {2}, kShape1x1.data(),
                              sizeof(kShape1x1));
    auto& c_s111s = make_const(kLiteRtElementTypeInt32, {4},
                               kShape1x1x1xS.data(), sizeof(kShape1x1x1xS));
    auto& c_ss = make_const(kLiteRtElementTypeInt32, {1}, kShapeS.data(),
                            sizeof(kShapeS));
    auto& c_sb4d = make_const(kLiteRtElementTypeInt32, {4}, kShapeBias4D.data(),
                              sizeof(kShapeBias4D));
    auto& c_begin = make_const(kLiteRtElementTypeInt32, {4}, kSliceBegin.data(),
                               sizeof(kSliceBegin));
    auto& c_size = make_const(kLiteRtElementTypeInt32, {4}, kSliceSize.data(),
                              sizeof(kSliceSize));

    auto add_reshape = [&](LiteRtTensorT& in, LiteRtTensorT& shape,
                           LiteRtElementType dtype,
                           std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflReshape);
      litert::internal::AttachInput(&in, op);
      litert::internal::AttachInput(&shape, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    auto add_binop = [&](LiteRtOpCode code, LiteRtTensorT& a, LiteRtTensorT& b,
                         LiteRtElementType dtype,
                         std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(code);
      if (code == kLiteRtOpCodeTflSub) {
        tflite::BuiltinOptionsUnion opts;
        opts.Set(tflite::SubOptionsT{});
        litert::internal::SetTflOptions(op, std::move(opts));
      } else if (code == kLiteRtOpCodeTflAdd) {
        tflite::BuiltinOptionsUnion opts;
        opts.Set(tflite::AddOptionsT{});
        litert::internal::SetTflOptions(op, std::move(opts));
      }
      litert::internal::AttachInput(&a, op);
      litert::internal::AttachInput(&b, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    auto add_select = [&](LiteRtTensorT& cond, LiteRtTensorT& t_val,
                          LiteRtTensorT& f_val, LiteRtElementType dtype,
                          std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflSelectV2);
      litert::internal::AttachInput(&cond, op);
      litert::internal::AttachInput(&t_val, op);
      litert::internal::AttachInput(&f_val, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };

    // Shared preamble: dist = pos_2d - arange(0..S-1).
    auto& pos_2d =
        add_reshape(input_pos, c_s1x1, kLiteRtElementTypeInt32, {1, 1});
    auto& dist = add_binop(kLiteRtOpCodeTflSub, pos_2d, c_arange,
                           kLiteRtElementTypeInt32, {1, kSeq});
    // Sliding mask: SELECT_V2(RESHAPE((dist < 0) || (dist >= W)), -10000, mask)
    auto& lt0 = add_binop(kLiteRtOpCodeTflLess, dist, c_zero_i,
                          kLiteRtElementTypeBool, {1, kSeq});
    auto& gew = add_binop(kLiteRtOpCodeTflGreaterEqual, dist, c_win_i,
                          kLiteRtElementTypeBool, {1, kSeq});
    auto& oow_2d = add_binop(kLiteRtOpCodeTflLogicalOr, lt0, gew,
                             kLiteRtElementTypeBool, {1, kSeq});
    auto& oow =
        add_reshape(oow_2d, c_s111s, kLiteRtElementTypeBool, {1, 1, 1, kSeq});
    auto& sliding_mask = add_select(oow, c_fill_f, decode_mask,
                                    kLiteRtElementTypeFloat32, {1, 1, 1, kSeq});
    // Rel-pos indices: RESHAPE(MINIMUM(MAXIMUM(dist, 0), W - 1)) -> [S]
    auto& cl_lo = add_binop(kLiteRtOpCodeTflMaximum, dist, c_zero_i,
                            kLiteRtElementTypeInt32, {1, kSeq});
    auto& cl_hi = add_binop(kLiteRtOpCodeTflMinimum, cl_lo, c_winm1_i,
                            kLiteRtElementTypeInt32, {1, kSeq});
    auto& rel_idx = add_reshape(cl_hi, c_ss, kLiteRtElementTypeInt32, {kSeq});
    // Rel-pos valid: RESHAPE((dist >= 0) && (dist < W)) -> [1, 1, 1, S]
    auto& ge0 = add_binop(kLiteRtOpCodeTflGreaterEqual, dist, c_zero_i,
                          kLiteRtElementTypeBool, {1, kSeq});
    auto& ltw = add_binop(kLiteRtOpCodeTflLess, dist, c_win_i,
                          kLiteRtElementTypeBool, {1, kSeq});
    auto& rv_2d = add_binop(kLiteRtOpCodeTflLogicalAnd, ge0, ltw,
                            kLiteRtElementTypeBool, {1, kSeq});
    auto& rel_valid =
        add_reshape(rv_2d, c_s111s, kLiteRtElementTypeBool, {1, 1, 1, kSeq});

    auto& sliding_bool_mask =
        add_binop(kLiteRtOpCodeTflGreater, sliding_mask, c_thresh_f,
                  kLiteRtElementTypeBool, {1, 1, 1, kSeq});
    auto& global_bool_mask =
        add_binop(kLiteRtOpCodeTflGreater, decode_mask, c_thresh_f,
                  kLiteRtElementTypeBool, {1, 1, 1, kSeq});

    auto add_runtime_bmm = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                               LiteRtElementType dtype,
                               std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.runtime_bmm";
      tflite::BuiltinOptions2Union opts;
      opts.Set(std::move(composite));
      litert::internal::SetTflOptions2(op, std::move(opts));
      litert::internal::AttachInput(&lhs, op);
      litert::internal::AttachInput(&rhs, op);
      litert::internal::AttachInput(&params, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };

    auto add_block = [&](const char* prefix, LiteRtTensorT& bool_mask) {
      const std::string p(prefix);
      auto& k_cache =
          make_input((p + "_k_cache").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, kSeq, kDepth});
      auto& v_cache =
          make_input((p + "_v_cache").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, kDepth, kSeq});
      auto& k_upd =
          make_input((p + "_k_upd").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, 1, kDepth});
      auto& v_upd =
          make_input((p + "_v_upd").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, 1, kDepth});
      auto& q = make_input((p + "_q").c_str(), kLiteRtElementTypeFloat32,
                           {1, kHeads, kRows, kDepth});
      auto& rel_table =
          make_input((p + "_rel").c_str(), kLiteRtElementTypeFloat32,
                     {1, 1, kHeads * kRows, kWindow});
      auto& sink = make_input((p + "_sink").c_str(), kLiteRtElementTypeFloat32,
                              {1, kHeads, kRows, 1});

      auto& k_out = graph.EmplaceTensor();
      k_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, kHeads, kSeq, kDepth}));
      k_out.SetName(p + "_k_out");
      graph.Outputs().push_back(&k_out);
      auto& v_out = graph.EmplaceTensor();
      v_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, kHeads, kDepth, kSeq}));
      v_out.SetName(p + "_v_out");
      graph.Outputs().push_back(&v_out);

      // odml.cache_update
      {
        auto& upd = graph.EmplaceOp();
        upd.SetOpCode(kLiteRtOpCodeShloComposite);
        tflite::StableHLOCompositeOptionsT composite;
        composite.name = "odml.cache_update";
        flexbuffers::Builder attrs;
        const auto m = attrs.StartMap();
        attrs.Bool("is_ring_buffer", false);
        attrs.Int("cache_size", kSeq);
        attrs.Int("head_size", kDepth);
        attrs.EndMap(m);
        attrs.Finish();
        composite.composite_attributes = attrs.GetBuffer();
        tflite::BuiltinOptions2Union opts;
        opts.Set(std::move(composite));
        litert::internal::SetTflOptions2(upd, std::move(opts));
        for (LiteRtTensorT* in : {&k_upd, &v_upd, &params, &k_cache, &v_cache,
                                  &k_start, &v_start}) {
          litert::internal::AttachInput(in, upd);
        }
        litert::internal::AttachOutput(&k_out, upd);
        litert::internal::AttachOutput(&v_out, upd);
      }

      // GATHER(rel_table, rel_idx, axis=3) -> SELECT_V2(rel_valid, g, 0) ->
      // RESHAPE
      auto& gathered = graph.EmplaceTensor();
      gathered.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                            {1, 1, kHeads * kRows, kSeq}));
      {
        auto& g = graph.EmplaceOp();
        g.SetOpCode(kLiteRtOpCodeTflGather);
        tflite::GatherOptionsT g_opts;
        g_opts.axis = 3;
        g_opts.batch_dims = 0;
        tflite::BuiltinOptionsUnion opts;
        opts.Set(std::move(g_opts));
        litert::internal::SetTflOptions(g, std::move(opts));
        litert::internal::AttachInput(&rel_table, g);
        litert::internal::AttachInput(&rel_idx, g);
        litert::internal::AttachOutput(&gathered, g);
      }
      auto& rel_sel =
          add_select(rel_valid, gathered, c_zero_f, kLiteRtElementTypeFloat32,
                     {1, 1, kHeads * kRows, kSeq});
      auto& rel_4d = add_reshape(rel_sel, c_sb4d, kLiteRtElementTypeFloat32,
                                 {1, kHeads, kRows, kSeq});

      auto& scores = add_runtime_bmm(q, k_out, kLiteRtElementTypeFloat32,
                                     {1, kHeads, kRows, kSeq});
      auto& biased =
          add_binop(kLiteRtOpCodeTflAdd, scores, rel_4d,
                    kLiteRtElementTypeFloat32, {1, kHeads, kRows, kSeq});
      auto& masked =
          add_select(bool_mask, biased, c_fill_f, kLiteRtElementTypeFloat32,
                     {1, kHeads, kRows, kSeq});

      auto& with_sink = graph.EmplaceTensor();
      with_sink.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                             {1, kHeads, kRows, kSeq + 1}));
      {
        auto& cat = graph.EmplaceOp();
        cat.SetOpCode(kLiteRtOpCodeTflConcatenation);
        tflite::ConcatenationOptionsT c_opts;
        c_opts.axis = 3;
        tflite::BuiltinOptionsUnion opts;
        opts.Set(std::move(c_opts));
        litert::internal::SetTflOptions(cat, std::move(opts));
        litert::internal::AttachInput(&masked, cat);
        litert::internal::AttachInput(&sink, cat);
        litert::internal::AttachOutput(&with_sink, cat);
      }

      auto& probs_sink = graph.EmplaceTensor();
      probs_sink.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                              {1, kHeads, kRows, kSeq + 1}));
      {
        auto& sm = graph.EmplaceOp();
        sm.SetOpCode(kLiteRtOpCodeTflSoftmax);
        tflite::SoftmaxOptionsT sm_opts;
        sm_opts.beta = 1.0f;
        tflite::BuiltinOptionsUnion opts;
        opts.Set(std::move(sm_opts));
        litert::internal::SetTflOptions(sm, std::move(opts));
        litert::internal::AttachInput(&with_sink, sm);
        litert::internal::AttachOutput(&probs_sink, sm);
      }

      auto& probs = graph.EmplaceTensor();
      probs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                         {1, kHeads, kRows, kSeq}));
      {
        auto& sl = graph.EmplaceOp();
        sl.SetOpCode(kLiteRtOpCodeTflSlice);
        litert::internal::AttachInput(&probs_sink, sl);
        litert::internal::AttachInput(&c_begin, sl);
        litert::internal::AttachInput(&c_size, sl);
        litert::internal::AttachOutput(&probs, sl);
      }

      auto& ctx_out = add_runtime_bmm(probs, v_out, kLiteRtElementTypeFloat32,
                                      {1, kHeads, kRows, kDepth});
      ctx_out.SetName(p + "_out");
      graph.Outputs().push_back(&ctx_out);
    };

    add_block("sliding", sliding_bool_mask);
    add_block("global", global_bool_mask);
    return model;
  };

  uint32_t state = 202604u;
  const auto next = [&]() -> float {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>((state >> 8) & 0xffffu) / 65535.0f * 2.0f - 1.0f;
  };
  const size_t kv_elems = static_cast<size_t>(kHeads) * kSeq * kDepth;
  const size_t upd_elems = static_cast<size_t>(kHeads) * kDepth;
  const size_t q_elems = static_cast<size_t>(kHeads) * kRows * kDepth;
  const size_t rel_elems = static_cast<size_t>(kHeads) * kRows * kWindow;
  const size_t sink_elems = static_cast<size_t>(kHeads) * kRows;

  std::vector<uint16_t> k_init[2], v_init[2], k_upd_h[2], v_upd_h[2];
  std::vector<float> q_h[2], rel_h[2], sink_h[2];
  for (int b = 0; b < 2; ++b) {
    k_init[b].resize(kv_elems);
    v_init[b].resize(kv_elems);
    k_upd_h[b].resize(upd_elems);
    v_upd_h[b].resize(upd_elems);
    q_h[b].resize(q_elems);
    rel_h[b].resize(rel_elems);
    sink_h[b].resize(sink_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
      k_init[b][i] = Fp16Bits(next() * 0.4f);
      v_init[b][i] = Fp16Bits(next() * 0.8f);
    }
    for (size_t i = 0; i < upd_elems; ++i) {
      k_upd_h[b][i] = Fp16Bits(next() * 0.4f);
      v_upd_h[b][i] = Fp16Bits(next() * 0.8f);
    }
    for (size_t i = 0; i < q_elems; ++i) q_h[b][i] = next() * 0.4f;
    for (size_t i = 0; i < rel_elems; ++i) rel_h[b][i] = next() * 1.2f;
    for (size_t i = 0; i < sink_elems; ++i) sink_h[b][i] = next() * 1.5f + 0.3f;
  }

  for (const bool fuse : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "fuse=" << fuse);
    ScopedTestEnv fuse_env(
        "LITERT_NVIDIA_TENSORRT_FUSE_SINK_REL_POS_DECODE_ATTENTION",
        fuse ? "1" : "0");
    ScopedTestEnv dec_env("LITERT_NVIDIA_TENSORRT_DECODE_ATTENTION_PLUGIN",
                          "1");
    ScopedTestEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "1");

    LiteRtModelT model = build_model();
    auto built = litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &model.Subgraph(0)));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    int attn_count = 0;
    for (size_t at = layers.find("cuda_decode_attention");
         at != std::string::npos;
         at = layers.find("cuda_decode_attention", at + 1)) {
      ++attn_count;
    }
    EXPECT_EQ(attn_count, fuse ? 2 : 0) << layers;
    if (fuse) {
      EXPECT_EQ(layers.find("Gather"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Matrix Multiply"), std::string::npos) << layers;
    }

    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        engine->createExecutionContext());
    ASSERT_NE(ctx, nullptr);

    void *d_pos = nullptr, *d_mask = nullptr, *d_params = nullptr,
         *d_ks = nullptr, *d_vs = nullptr;
    void *d_k[2] = {}, *d_v[2] = {}, *d_ku[2] = {}, *d_vu[2] = {}, *d_q[2] = {},
         *d_rel[2] = {}, *d_sink[2] = {}, *d_out[2] = {};
    ASSERT_EQ(cudaMalloc(&d_pos, sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_mask, kSeq * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_params, 7 * sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ks, 4 * sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_vs, 4 * sizeof(int32_t)), cudaSuccess);
    for (int b = 0; b < 2; ++b) {
      ASSERT_EQ(cudaMalloc(&d_k[b], kv_elems * sizeof(uint16_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_v[b], kv_elems * sizeof(uint16_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_ku[b], upd_elems * sizeof(uint16_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_vu[b], upd_elems * sizeof(uint16_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_q[b], q_elems * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_rel[b], rel_elems * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_sink[b], sink_elems * sizeof(float)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out[b], q_elems * sizeof(float)), cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_ku[b], k_upd_h[b].data(), upd_elems * sizeof(uint16_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_vu[b], v_upd_h[b].data(), upd_elems * sizeof(uint16_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_q[b], q_h[b].data(), q_elems * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_rel[b], rel_h[b].data(), rel_elems * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_sink[b], sink_h[b].data(),
                           sink_elems * sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    const std::vector<void*> in_ptrs = {
        d_pos,   d_mask,  d_params, d_ks,     d_vs,      d_k[0], d_v[0],
        d_ku[0], d_vu[0], d_q[0],   d_rel[0], d_sink[0], d_k[1], d_v[1],
        d_ku[1], d_vu[1], d_q[1],   d_rel[1], d_sink[1]};
    ASSERT_EQ(built->input_names.size(), in_ptrs.size());
    for (size_t i = 0; i < in_ptrs.size(); ++i) {
      ASSERT_TRUE(
          ctx->setTensorAddress(built->input_names[i].c_str(), in_ptrs[i]));
    }
    const std::vector<void*> out_ptrs = {d_k[0], d_v[0], d_out[0],
                                         d_k[1], d_v[1], d_out[1]};
    ASSERT_EQ(built->output_names.size(), out_ptrs.size());
    for (size_t i = 0; i < out_ptrs.size(); ++i) {
      ASSERT_TRUE(
          ctx->setTensorAddress(built->output_names[i].c_str(), out_ptrs[i]));
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    for (const int32_t pos : {0, 1, 63, 64, 200}) {
      SCOPED_TRACE(::testing::Message() << "pos=" << pos);
      std::vector<float> mask_f(kSeq, kFill);
      for (int j = 0; j <= pos; ++j) mask_f[j] = 0.0f;
      const std::array<int32_t, 7> params_h = {pos, pos + 1, pos + 1, 0,
                                               0,   0,       0};
      const std::array<int32_t, 4> ks_h = {0, 0, pos, 0};
      const std::array<int32_t, 4> vs_h = {0, 0, 0, pos};
      ASSERT_EQ(
          cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_mask, mask_f.data(), kSeq * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_params, params_h.data(), sizeof(params_h),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_ks, ks_h.data(), sizeof(ks_h), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_vs, vs_h.data(), sizeof(vs_h), cudaMemcpyHostToDevice),
          cudaSuccess);
      for (int b = 0; b < 2; ++b) {
        ASSERT_EQ(
            cudaMemcpy(d_k[b], k_init[b].data(), kv_elems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_v[b], v_init[b].data(), kv_elems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
      }

      ASSERT_TRUE(ctx->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      for (int b = 0; b < 2; ++b) {
        const bool is_sliding = (b == 0);
        std::vector<float> got(q_elems);
        ASSERT_EQ(cudaMemcpy(got.data(), d_out[b], q_elems * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        std::vector<double> k_ref(kv_elems), v_ref(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
          k_ref[i] = Fp16ToFloat(k_init[b][i]);
          v_ref[i] = Fp16ToFloat(v_init[b][i]);
        }
        for (int h = 0; h < kHeads; ++h) {
          for (int d = 0; d < kDepth; ++d) {
            const size_t dst =
                (static_cast<size_t>(h) * kSeq + pos) * kDepth + d;
            const size_t src = static_cast<size_t>(h) * kDepth + d;
            k_ref[dst] = Fp16ToFloat(k_upd_h[b][src]);
            v_ref[dst] = Fp16ToFloat(v_upd_h[b][src]);
          }
        }
        const int k_start = is_sliding ? std::max(0, pos - kWindow + 1) : 0;
        for (int h = 0; h < kHeads; ++h) {
          for (int r = 0; r < kRows; ++r) {
            std::vector<double> scores;
            std::vector<int> keys;
            double max_s = sink_h[b][static_cast<size_t>(h) * kRows + r];
            for (int j = k_start; j <= pos; ++j) {
              double dot = 0.0;
              for (int d = 0; d < kDepth; ++d) {
                dot +=
                    q_h[b][(static_cast<size_t>(h) * kRows + r) * kDepth + d] *
                    k_ref[(static_cast<size_t>(h) * kSeq + j) * kDepth + d];
              }
              const int dist = pos - j;
              if (dist >= 0 && dist < kWindow) {
                dot += rel_h[b][(static_cast<size_t>(h) * kRows + r) * kWindow +
                                dist];
              }
              scores.push_back(dot);
              keys.push_back(j);
              max_s = std::max(max_s, dot);
            }
            double denom =
                std::exp(sink_h[b][static_cast<size_t>(h) * kRows + r] - max_s);
            for (double& s : scores) {
              s = std::exp(s - max_s);
              denom += s;
            }
            for (int d = 0; d < kDepth; ++d) {
              double acc = 0.0;
              for (size_t idx = 0; idx < keys.size(); ++idx) {
                acc +=
                    (scores[idx] / denom) *
                    v_ref[(static_cast<size_t>(h) * kSeq + keys[idx]) * kDepth +
                          d];
              }
              const float actual =
                  got[(static_cast<size_t>(h) * kRows + r) * kDepth + d];
              EXPECT_NEAR(actual, acc, 2e-2 * std::fabs(acc) + 2e-2)
                  << "block=" << b << " h=" << h << " r=" << r << " d=" << d;
            }
          }
        }
      }
    }
    cudaStreamDestroy(stream);
    cudaFree(d_pos);
    cudaFree(d_mask);
    cudaFree(d_params);
    cudaFree(d_ks);
    cudaFree(d_vs);
    for (int b = 0; b < 2; ++b) {
      cudaFree(d_k[b]);
      cudaFree(d_v[b]);
      cudaFree(d_ku[b]);
      cudaFree(d_vu[b]);
      cudaFree(d_q[b]);
      cudaFree(d_rel[b]);
      cudaFree(d_sink[b]);
      cudaFree(d_out[b]);
    }
  }
}

TEST(TensorRtGraphBuilderTest,
     SinkRelPosPrefillAttentionFusesSlidingAndGlobalBlocks) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "no CUDA device";
  }

  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 3;
  constexpr int32_t kNumQHeads = kHeads * kGroup;
  constexpr int32_t kTokens = 16;
  constexpr int32_t kRows = kGroup * kTokens;  // 48 > 16
  constexpr int32_t kDepth = 128;
  constexpr int32_t kSeq = 256;
  constexpr int32_t kWindow = 64;
  constexpr float kFill = -1.0e4f;

  std::vector<int32_t> arange(kSeq);
  std::iota(arange.begin(), arange.end(), 0);
  std::vector<int32_t> tok_offsets(kTokens);
  for (int32_t t = 0; t < kTokens; ++t) tok_offsets[t] = t * kWindow;
  static constexpr int32_t kZeroI32 = 0;
  static constexpr int32_t kWinI32 = kWindow;
  static constexpr int32_t kWinMinus1I32 = kWindow - 1;
  static constexpr float kFillF32 = kFill;
  static constexpr float kThreshF32 = -1.0f;
  static constexpr float kZeroF32 = 0.0f;
  static constexpr std::array<int32_t, 2> kShapeTx1 = {kTokens, 1};
  static constexpr std::array<int32_t, 4> kShape1x1xTxS = {1, 1, kTokens, kSeq};
  static constexpr std::array<int32_t, 1> kShapeTS = {kTokens * kSeq};
  static constexpr std::array<int32_t, 2> kShapeTWxHq = {kTokens * kWindow,
                                                         kNumQHeads};
  static constexpr std::array<int32_t, 4> kShape1xTxSxHq = {1, kTokens, kSeq,
                                                            kNumQHeads};
  static constexpr std::array<int32_t, 4> kShapeScores4D = {1, kNumQHeads,
                                                            kTokens, kSeq};
  static constexpr std::array<int32_t, 4> kShapeProbs4D = {1, kHeads, kRows,
                                                           kSeq};
  static constexpr std::array<int32_t, 4> kPerm0132 = {0, 1, 3, 2};
  static constexpr std::array<int32_t, 4> kPerm0312 = {0, 3, 1, 2};
  static constexpr std::array<int32_t, 4> kSliceBegin = {0, 0, 0, 0};
  static constexpr std::array<int32_t, 4> kSliceSize = {1, kNumQHeads, kTokens,
                                                        kSeq};

  auto build_model = [&]() {
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto make_const = [&](LiteRtElementType dtype, std::vector<int32_t> dims,
                          const void* data, size_t bytes) -> LiteRtTensorT& {
      auto& t = graph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(dtype, dims));
      SetWeightsFromUnownedBuffer(
          t.Weights(),
          litert::BufferRef<uint8_t>(static_cast<const uint8_t*>(data), bytes));
      return t;
    };
    auto make_input = [&](const char* name, LiteRtElementType dtype,
                          std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = graph.EmplaceTensor();
      t.SetType(MakeRankedTensorType(dtype, dims));
      t.SetName(name);
      graph.Inputs().push_back(&t);
      return t;
    };

    // Shared inputs.
    auto& input_pos =
        make_input("input_pos", kLiteRtElementTypeInt32, {kTokens});
    auto& prefill_mask = make_input("prefill_mask", kLiteRtElementTypeFloat32,
                                    {1, 1, kTokens, kSeq});
    auto& params = make_input("params", kLiteRtElementTypeInt32, {1, 1, 1, 7});
    auto& k_start = make_input("k_start", kLiteRtElementTypeInt32, {4});
    auto& v_start = make_input("v_start", kLiteRtElementTypeInt32, {4});

    // Shared constants.
    auto& c_arange = make_const(kLiteRtElementTypeInt32, {1, kSeq},
                                arange.data(), arange.size() * sizeof(int32_t));
    auto& c_tok_off =
        make_const(kLiteRtElementTypeInt32, {kTokens, 1}, tok_offsets.data(),
                   tok_offsets.size() * sizeof(int32_t));
    auto& c_zero_i =
        make_const(kLiteRtElementTypeInt32, {}, &kZeroI32, sizeof(int32_t));
    auto& c_win_i =
        make_const(kLiteRtElementTypeInt32, {}, &kWinI32, sizeof(int32_t));
    auto& c_winm1_i = make_const(kLiteRtElementTypeInt32, {}, &kWinMinus1I32,
                                 sizeof(int32_t));
    auto& c_fill_f =
        make_const(kLiteRtElementTypeFloat32, {}, &kFillF32, sizeof(float));
    auto& c_thresh_f =
        make_const(kLiteRtElementTypeFloat32, {}, &kThreshF32, sizeof(float));
    auto& c_zero_f =
        make_const(kLiteRtElementTypeFloat32, {}, &kZeroF32, sizeof(float));
    auto& c_stx1 = make_const(kLiteRtElementTypeInt32, {2}, kShapeTx1.data(),
                              sizeof(kShapeTx1));
    auto& c_s11ts = make_const(kLiteRtElementTypeInt32, {4},
                               kShape1x1xTxS.data(), sizeof(kShape1x1xTxS));
    auto& c_sts = make_const(kLiteRtElementTypeInt32, {1}, kShapeTS.data(),
                             sizeof(kShapeTS));
    auto& c_stwhq = make_const(kLiteRtElementTypeInt32, {2}, kShapeTWxHq.data(),
                               sizeof(kShapeTWxHq));
    auto& c_s1tshq = make_const(kLiteRtElementTypeInt32, {4},
                                kShape1xTxSxHq.data(), sizeof(kShape1xTxSxHq));
    auto& c_ssc4d = make_const(kLiteRtElementTypeInt32, {4},
                               kShapeScores4D.data(), sizeof(kShapeScores4D));
    auto& c_spr4d = make_const(kLiteRtElementTypeInt32, {4},
                               kShapeProbs4D.data(), sizeof(kShapeProbs4D));
    auto& c_p0132 = make_const(kLiteRtElementTypeInt32, {4}, kPerm0132.data(),
                               sizeof(kPerm0132));
    auto& c_p0312 = make_const(kLiteRtElementTypeInt32, {4}, kPerm0312.data(),
                               sizeof(kPerm0312));
    auto& c_begin = make_const(kLiteRtElementTypeInt32, {4}, kSliceBegin.data(),
                               sizeof(kSliceBegin));
    auto& c_size = make_const(kLiteRtElementTypeInt32, {4}, kSliceSize.data(),
                              sizeof(kSliceSize));

    auto add_reshape = [&](LiteRtTensorT& in, LiteRtTensorT& shape,
                           LiteRtElementType dtype,
                           std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflReshape);
      litert::internal::AttachInput(&in, op);
      litert::internal::AttachInput(&shape, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    auto add_transpose = [&](LiteRtTensorT& in, LiteRtTensorT& perm,
                             LiteRtElementType dtype,
                             std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflTranspose);
      litert::internal::AttachInput(&in, op);
      litert::internal::AttachInput(&perm, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    auto add_binop = [&](LiteRtOpCode code, LiteRtTensorT& a, LiteRtTensorT& b,
                         LiteRtElementType dtype,
                         std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(code);
      if (code == kLiteRtOpCodeTflSub) {
        tflite::BuiltinOptionsUnion opts;
        opts.Set(tflite::SubOptionsT{});
        litert::internal::SetTflOptions(op, std::move(opts));
      } else if (code == kLiteRtOpCodeTflAdd) {
        tflite::BuiltinOptionsUnion opts;
        opts.Set(tflite::AddOptionsT{});
        litert::internal::SetTflOptions(op, std::move(opts));
      }
      litert::internal::AttachInput(&a, op);
      litert::internal::AttachInput(&b, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    auto add_select = [&](LiteRtTensorT& cond, LiteRtTensorT& t_val,
                          LiteRtTensorT& f_val, LiteRtElementType dtype,
                          std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflSelectV2);
      litert::internal::AttachInput(&cond, op);
      litert::internal::AttachInput(&t_val, op);
      litert::internal::AttachInput(&f_val, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };
    auto add_runtime_bmm = [&](LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                               LiteRtElementType dtype,
                               std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& out = graph.EmplaceTensor();
      out.SetType(MakeRankedTensorType(dtype, dims));
      auto& op = graph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT composite;
      composite.name = "odml.runtime_bmm";
      tflite::BuiltinOptions2Union opts;
      opts.Set(std::move(composite));
      litert::internal::SetTflOptions2(op, std::move(opts));
      litert::internal::AttachInput(&lhs, op);
      litert::internal::AttachInput(&rhs, op);
      litert::internal::AttachInput(&params, op);
      litert::internal::AttachOutput(&out, op);
      return out;
    };

    // Shared preamble matching prefill_512 / prefill_128 ops 25..39.
    auto& pos_2d =
        add_reshape(input_pos, c_stx1, kLiteRtElementTypeInt32, {kTokens, 1});
    auto& dist = add_binop(kLiteRtOpCodeTflSub, pos_2d, c_arange,
                           kLiteRtElementTypeInt32, {kTokens, kSeq});
    auto& lt0 = add_binop(kLiteRtOpCodeTflLess, dist, c_zero_i,
                          kLiteRtElementTypeBool, {kTokens, kSeq});
    auto& gew = add_binop(kLiteRtOpCodeTflGreaterEqual, dist, c_win_i,
                          kLiteRtElementTypeBool, {kTokens, kSeq});
    auto& oow_2d = add_binop(kLiteRtOpCodeTflLogicalOr, lt0, gew,
                             kLiteRtElementTypeBool, {kTokens, kSeq});
    auto& oow = add_reshape(oow_2d, c_s11ts, kLiteRtElementTypeBool,
                            {1, 1, kTokens, kSeq});
    auto& sliding_mask =
        add_select(oow, c_fill_f, prefill_mask, kLiteRtElementTypeFloat32,
                   {1, 1, kTokens, kSeq});
    auto& cl_lo = add_binop(kLiteRtOpCodeTflMaximum, dist, c_zero_i,
                            kLiteRtElementTypeInt32, {kTokens, kSeq});
    auto& cl_hi = add_binop(kLiteRtOpCodeTflMinimum, cl_lo, c_winm1_i,
                            kLiteRtElementTypeInt32, {kTokens, kSeq});
    auto& idx_2d = add_binop(kLiteRtOpCodeTflAdd, cl_hi, c_tok_off,
                             kLiteRtElementTypeInt32, {kTokens, kSeq});
    auto& rel_idx =
        add_reshape(idx_2d, c_sts, kLiteRtElementTypeInt32, {kTokens * kSeq});
    auto& ge0 = add_binop(kLiteRtOpCodeTflGreaterEqual, dist, c_zero_i,
                          kLiteRtElementTypeBool, {kTokens, kSeq});
    auto& ltw = add_binop(kLiteRtOpCodeTflLess, dist, c_win_i,
                          kLiteRtElementTypeBool, {kTokens, kSeq});
    auto& rv_2d = add_binop(kLiteRtOpCodeTflLogicalAnd, ge0, ltw,
                            kLiteRtElementTypeBool, {kTokens, kSeq});
    auto& rel_valid = add_reshape(rv_2d, c_s11ts, kLiteRtElementTypeBool,
                                  {1, 1, kTokens, kSeq});

    auto add_block = [&](const char* prefix, LiteRtTensorT& float_mask) {
      const std::string p(prefix);
      auto& k_cache =
          make_input((p + "_k_cache").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, kSeq, kDepth});
      auto& v_cache =
          make_input((p + "_v_cache").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, kDepth, kSeq});
      auto& k_upd =
          make_input((p + "_k_upd").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, kTokens, kDepth});
      auto& v_upd =
          make_input((p + "_v_upd").c_str(), kLiteRtElementTypeFloat16,
                     {1, kHeads, kTokens, kDepth});
      auto& q = make_input((p + "_q").c_str(), kLiteRtElementTypeFloat32,
                           {1, kHeads, kRows, kDepth});
      auto& rel_table =
          make_input((p + "_rel").c_str(), kLiteRtElementTypeFloat32,
                     {1, kTokens, kNumQHeads, kWindow});
      auto& sink = make_input((p + "_sink").c_str(), kLiteRtElementTypeFloat32,
                              {1, kNumQHeads, kTokens, 1});

      auto& k_out = graph.EmplaceTensor();
      k_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, kHeads, kSeq, kDepth}));
      k_out.SetName(p + "_k_out");
      graph.Outputs().push_back(&k_out);
      auto& v_out = graph.EmplaceTensor();
      v_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                         {1, kHeads, kDepth, kSeq}));
      v_out.SetName(p + "_v_out");
      graph.Outputs().push_back(&v_out);

      // odml.cache_update
      {
        auto& upd = graph.EmplaceOp();
        upd.SetOpCode(kLiteRtOpCodeShloComposite);
        tflite::StableHLOCompositeOptionsT composite;
        composite.name = "odml.cache_update";
        flexbuffers::Builder attrs;
        const auto m = attrs.StartMap();
        attrs.Bool("is_ring_buffer", false);
        attrs.Int("cache_size", kSeq);
        attrs.Int("head_size", kDepth);
        attrs.EndMap(m);
        attrs.Finish();
        composite.composite_attributes = attrs.GetBuffer();
        tflite::BuiltinOptions2Union opts;
        opts.Set(std::move(composite));
        litert::internal::SetTflOptions2(upd, std::move(opts));
        for (LiteRtTensorT* in : {&k_upd, &v_upd, &params, &k_cache, &v_cache,
                                  &k_start, &v_start}) {
          litert::internal::AttachInput(in, upd);
        }
        litert::internal::AttachOutput(&k_out, upd);
        litert::internal::AttachOutput(&v_out, upd);
      }

      // Per-block rel-bias chain matching prefill_512 ops 69..74.
      auto& tr1 = add_transpose(rel_table, c_p0132, kLiteRtElementTypeFloat32,
                                {1, kTokens, kWindow, kNumQHeads});
      auto& rsh1 = add_reshape(tr1, c_stwhq, kLiteRtElementTypeFloat32,
                               {kTokens * kWindow, kNumQHeads});
      auto& gathered = graph.EmplaceTensor();
      gathered.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                            {kTokens * kSeq, kNumQHeads}));
      {
        auto& g = graph.EmplaceOp();
        g.SetOpCode(kLiteRtOpCodeTflGather);
        tflite::GatherOptionsT g_opts;
        g_opts.axis = 0;
        g_opts.batch_dims = 0;
        tflite::BuiltinOptionsUnion opts;
        opts.Set(std::move(g_opts));
        litert::internal::SetTflOptions(g, std::move(opts));
        litert::internal::AttachInput(&rsh1, g);
        litert::internal::AttachInput(&rel_idx, g);
        litert::internal::AttachOutput(&gathered, g);
      }
      auto& rsh2 = add_reshape(gathered, c_s1tshq, kLiteRtElementTypeFloat32,
                               {1, kTokens, kSeq, kNumQHeads});
      auto& tr2 = add_transpose(rsh2, c_p0312, kLiteRtElementTypeFloat32,
                                {1, kNumQHeads, kTokens, kSeq});
      auto& rel_4d =
          add_select(rel_valid, tr2, c_zero_f, kLiteRtElementTypeFloat32,
                     {1, kNumQHeads, kTokens, kSeq});

      // Attention chain matching prefill_512 ops 80..89 (GREATER sits between
      // ADD and SELECT_V2 to test deferred topological emission).
      auto& scores = add_runtime_bmm(q, k_out, kLiteRtElementTypeFloat32,
                                     {1, kHeads, kRows, kSeq});
      auto& scores_4d = add_reshape(scores, c_ssc4d, kLiteRtElementTypeFloat32,
                                    {1, kNumQHeads, kTokens, kSeq});
      auto& biased =
          add_binop(kLiteRtOpCodeTflAdd, scores_4d, rel_4d,
                    kLiteRtElementTypeFloat32, {1, kNumQHeads, kTokens, kSeq});
      auto& bool_mask =
          add_binop(kLiteRtOpCodeTflGreater, float_mask, c_thresh_f,
                    kLiteRtElementTypeBool, {1, 1, kTokens, kSeq});
      auto& masked =
          add_select(bool_mask, biased, c_fill_f, kLiteRtElementTypeFloat32,
                     {1, kNumQHeads, kTokens, kSeq});

      auto& with_sink = graph.EmplaceTensor();
      with_sink.SetType(MakeRankedTensorType(
          kLiteRtElementTypeFloat32, {1, kNumQHeads, kTokens, kSeq + 1}));
      {
        auto& cat = graph.EmplaceOp();
        cat.SetOpCode(kLiteRtOpCodeTflConcatenation);
        tflite::ConcatenationOptionsT c_opts;
        c_opts.axis = 3;
        tflite::BuiltinOptionsUnion opts;
        opts.Set(std::move(c_opts));
        litert::internal::SetTflOptions(cat, std::move(opts));
        litert::internal::AttachInput(&masked, cat);
        litert::internal::AttachInput(&sink, cat);
        litert::internal::AttachOutput(&with_sink, cat);
      }

      auto& probs_sink = graph.EmplaceTensor();
      probs_sink.SetType(MakeRankedTensorType(
          kLiteRtElementTypeFloat32, {1, kNumQHeads, kTokens, kSeq + 1}));
      {
        auto& sm = graph.EmplaceOp();
        sm.SetOpCode(kLiteRtOpCodeTflSoftmax);
        tflite::SoftmaxOptionsT sm_opts;
        sm_opts.beta = 1.0f;
        tflite::BuiltinOptionsUnion opts;
        opts.Set(std::move(sm_opts));
        litert::internal::SetTflOptions(sm, std::move(opts));
        litert::internal::AttachInput(&with_sink, sm);
        litert::internal::AttachOutput(&probs_sink, sm);
      }

      auto& probs_4d = graph.EmplaceTensor();
      probs_4d.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                            {1, kNumQHeads, kTokens, kSeq}));
      {
        auto& sl = graph.EmplaceOp();
        sl.SetOpCode(kLiteRtOpCodeTflSlice);
        litert::internal::AttachInput(&probs_sink, sl);
        litert::internal::AttachInput(&c_begin, sl);
        litert::internal::AttachInput(&c_size, sl);
        litert::internal::AttachOutput(&probs_4d, sl);
      }

      auto& probs = add_reshape(probs_4d, c_spr4d, kLiteRtElementTypeFloat32,
                                {1, kHeads, kRows, kSeq});
      auto& ctx_out = add_runtime_bmm(probs, v_out, kLiteRtElementTypeFloat32,
                                      {1, kHeads, kRows, kDepth});
      ctx_out.SetName(p + "_out");
      graph.Outputs().push_back(&ctx_out);
    };

    add_block("sliding", sliding_mask);
    add_block("global", prefill_mask);
    return model;
  };

  uint32_t state = 202608u;
  const auto next = [&]() -> float {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>((state >> 8) & 0xffffu) / 65535.0f * 2.0f - 1.0f;
  };
  const size_t kv_elems = static_cast<size_t>(kHeads) * kSeq * kDepth;
  const size_t upd_elems = static_cast<size_t>(kHeads) * kTokens * kDepth;
  const size_t q_elems = static_cast<size_t>(kHeads) * kRows * kDepth;
  const size_t rel_elems = static_cast<size_t>(kTokens) * kNumQHeads * kWindow;
  const size_t sink_elems = static_cast<size_t>(kNumQHeads) * kTokens;

  std::vector<uint16_t> k_init[2], v_init[2], k_upd_h[2], v_upd_h[2];
  std::vector<float> q_h[2], rel_h[2], sink_h[2];
  for (int b = 0; b < 2; ++b) {
    k_init[b].resize(kv_elems);
    v_init[b].resize(kv_elems);
    k_upd_h[b].resize(upd_elems);
    v_upd_h[b].resize(upd_elems);
    q_h[b].resize(q_elems);
    rel_h[b].resize(rel_elems);
    sink_h[b].resize(sink_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
      k_init[b][i] = Fp16Bits(next() * 0.35f);
      v_init[b][i] = Fp16Bits(next() * 0.75f);
    }
    for (size_t i = 0; i < upd_elems; ++i) {
      k_upd_h[b][i] = Fp16Bits(next() * 0.35f);
      v_upd_h[b][i] = Fp16Bits(next() * 0.75f);
    }
    for (size_t i = 0; i < q_elems; ++i) q_h[b][i] = next() * 0.35f;
    for (size_t i = 0; i < rel_elems; ++i) rel_h[b][i] = next() * 1.1f;
    for (size_t i = 0; i < sink_elems; ++i) sink_h[b][i] = next() * 1.5f + 0.3f;
  }

  for (const bool fuse : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "fuse=" << fuse);
    ScopedTestEnv fuse_env(
        "LITERT_NVIDIA_TENSORRT_FUSE_SINK_REL_POS_PREFILL_ATTENTION",
        fuse ? "1" : "0");
    ScopedTestEnv dec_env("LITERT_NVIDIA_TENSORRT_DECODE_ATTENTION_PLUGIN",
                          "1");
    ScopedTestEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "1");

    LiteRtModelT model = build_model();
    auto built = litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &model.Subgraph(0)));
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    int attn_count = 0;
    for (size_t at = layers.find("cuda_prefill_attention");
         at != std::string::npos;
         at = layers.find("cuda_prefill_attention", at + 1)) {
      ++attn_count;
    }
    EXPECT_EQ(attn_count, fuse ? 2 : 0) << layers;
    if (fuse) {
      EXPECT_EQ(layers.find("Gather"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Matrix Multiply"), std::string::npos) << layers;
    }

    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        engine->createExecutionContext());
    ASSERT_NE(ctx, nullptr);

    void *d_pos = nullptr, *d_mask = nullptr, *d_params = nullptr,
         *d_ks = nullptr, *d_vs = nullptr;
    void *d_k[2] = {}, *d_v[2] = {}, *d_ku[2] = {}, *d_vu[2] = {}, *d_q[2] = {},
         *d_rel[2] = {}, *d_sink[2] = {}, *d_out[2] = {};
    ASSERT_EQ(cudaMalloc(&d_pos, kTokens * sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_mask, kTokens * kSeq * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_params, 7 * sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ks, 4 * sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_vs, 4 * sizeof(int32_t)), cudaSuccess);
    for (int b = 0; b < 2; ++b) {
      ASSERT_EQ(cudaMalloc(&d_k[b], kv_elems * sizeof(uint16_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_v[b], kv_elems * sizeof(uint16_t)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_ku[b], upd_elems * sizeof(uint16_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_vu[b], upd_elems * sizeof(uint16_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_q[b], q_elems * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_rel[b], rel_elems * sizeof(float)), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_sink[b], sink_elems * sizeof(float)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_out[b], q_elems * sizeof(float)), cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_ku[b], k_upd_h[b].data(), upd_elems * sizeof(uint16_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_vu[b], v_upd_h[b].data(), upd_elems * sizeof(uint16_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_q[b], q_h[b].data(), q_elems * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_rel[b], rel_h[b].data(), rel_elems * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_sink[b], sink_h[b].data(),
                           sink_elems * sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    const std::vector<void*> in_ptrs = {
        d_pos,   d_mask,  d_params, d_ks,     d_vs,      d_k[0], d_v[0],
        d_ku[0], d_vu[0], d_q[0],   d_rel[0], d_sink[0], d_k[1], d_v[1],
        d_ku[1], d_vu[1], d_q[1],   d_rel[1], d_sink[1]};
    ASSERT_EQ(built->input_names.size(), in_ptrs.size());
    for (size_t i = 0; i < in_ptrs.size(); ++i) {
      ASSERT_TRUE(
          ctx->setTensorAddress(built->input_names[i].c_str(), in_ptrs[i]));
    }
    const std::vector<void*> out_ptrs = {d_k[0], d_v[0], d_out[0],
                                         d_k[1], d_v[1], d_out[1]};
    ASSERT_EQ(built->output_names.size(), out_ptrs.size());
    for (size_t i = 0; i < out_ptrs.size(); ++i) {
      ASSERT_TRUE(
          ctx->setTensorAddress(built->output_names[i].c_str(), out_ptrs[i]));
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    struct ChunkCase {
      int32_t pos_base;
      int32_t valid_tokens;
    };
    for (const ChunkCase& tc :
         std::array<ChunkCase, 2>{{{0, kTokens}, {100, 12}}}) {
      SCOPED_TRACE(::testing::Message() << "pos_base=" << tc.pos_base
                                        << " valid_tokens=" << tc.valid_tokens);
      std::vector<int32_t> pos_h(kTokens, 0);
      std::vector<float> mask_f(static_cast<size_t>(kTokens) * kSeq, kFill);
      for (int t = 0; t < tc.valid_tokens; ++t) {
        const int p = tc.pos_base + t;
        pos_h[t] = p;
        for (int j = 0; j <= p; ++j) {
          mask_f[static_cast<size_t>(t) * kSeq + j] = 0.0f;
        }
      }
      const std::array<int32_t, 7> params_h = {tc.pos_base,
                                               tc.pos_base + kTokens,
                                               tc.pos_base + kTokens,
                                               0,
                                               0,
                                               0,
                                               0};
      const std::array<int32_t, 4> ks_h = {0, 0, tc.pos_base, 0};
      const std::array<int32_t, 4> vs_h = {0, 0, 0, tc.pos_base};
      ASSERT_EQ(cudaMemcpy(d_pos, pos_h.data(), kTokens * sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_mask, mask_f.data(),
                           static_cast<size_t>(kTokens) * kSeq * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_params, params_h.data(), sizeof(params_h),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_ks, ks_h.data(), sizeof(ks_h), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_vs, vs_h.data(), sizeof(vs_h), cudaMemcpyHostToDevice),
          cudaSuccess);
      for (int b = 0; b < 2; ++b) {
        ASSERT_EQ(
            cudaMemcpy(d_k[b], k_init[b].data(), kv_elems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_v[b], v_init[b].data(), kv_elems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
      }

      ASSERT_TRUE(ctx->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      for (int b = 0; b < 2; ++b) {
        const bool is_sliding = (b == 0);
        std::vector<float> got(q_elems);
        ASSERT_EQ(cudaMemcpy(got.data(), d_out[b], q_elems * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        std::vector<double> k_ref(kv_elems), v_ref(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
          k_ref[i] = Fp16ToFloat(k_init[b][i]);
          v_ref[i] = Fp16ToFloat(v_init[b][i]);
        }
        for (int h = 0; h < kHeads; ++h) {
          for (int t = 0; t < kTokens; ++t) {
            for (int d = 0; d < kDepth; ++d) {
              const size_t dst =
                  (static_cast<size_t>(h) * kSeq + tc.pos_base + t) * kDepth +
                  d;
              const size_t src =
                  (static_cast<size_t>(h) * kTokens + t) * kDepth + d;
              k_ref[dst] = Fp16ToFloat(k_upd_h[b][src]);
              v_ref[dst] = Fp16ToFloat(v_upd_h[b][src]);
            }
          }
        }
        for (int h = 0; h < kHeads; ++h) {
          for (int g = 0; g < kGroup; ++g) {
            const int qh = h * kGroup + g;
            for (int t = 0; t < kTokens; ++t) {
              const int row = g * kTokens + t;
              const double sv =
                  sink_h[b][static_cast<size_t>(qh) * kTokens + t];
              if (t >= tc.valid_tokens) {
                for (int d = 0; d < kDepth; ++d) {
                  const float actual =
                      got[(static_cast<size_t>(h) * kRows + row) * kDepth + d];
                  EXPECT_FALSE(std::isnan(actual));
                  EXPECT_NEAR(actual, 0.0f, 1e-4f)
                      << "padded block=" << b << " h=" << h << " g=" << g
                      << " t=" << t << " d=" << d;
                }
                continue;
              }
              const int p = pos_h[t];
              const int k_start = is_sliding ? std::max(0, p - kWindow + 1) : 0;
              std::vector<double> scores;
              std::vector<int> keys;
              double max_s = sv;
              for (int j = k_start; j <= p; ++j) {
                double dot = 0.0;
                for (int d = 0; d < kDepth; ++d) {
                  dot +=
                      q_h[b]
                         [(static_cast<size_t>(h) * kRows + row) * kDepth + d] *
                      k_ref[(static_cast<size_t>(h) * kSeq + j) * kDepth + d];
                }
                const int dist = p - j;
                if (dist >= 0 && dist < kWindow) {
                  dot += rel_h[b][(static_cast<size_t>(t) * kNumQHeads + qh) *
                                      kWindow +
                                  dist];
                }
                scores.push_back(dot);
                keys.push_back(j);
                max_s = std::max(max_s, dot);
              }
              double denom = std::exp(sv - max_s);
              for (double& s : scores) {
                s = std::exp(s - max_s);
                denom += s;
              }
              for (int d = 0; d < kDepth; ++d) {
                double acc = 0.0;
                for (size_t idx = 0; idx < keys.size(); ++idx) {
                  acc += (scores[idx] / denom) *
                         v_ref[(static_cast<size_t>(h) * kSeq + keys[idx]) *
                                   kDepth +
                               d];
                }
                const float actual =
                    got[(static_cast<size_t>(h) * kRows + row) * kDepth + d];
                EXPECT_NEAR(actual, acc, 2e-2 * std::fabs(acc) + 2e-2)
                    << "block=" << b << " h=" << h << " g=" << g << " t=" << t
                    << " d=" << d;
              }
            }
          }
        }
      }
    }
    cudaStreamDestroy(stream);
    cudaFree(d_pos);
    cudaFree(d_mask);
    cudaFree(d_params);
    cudaFree(d_ks);
    cudaFree(d_vs);
    for (int b = 0; b < 2; ++b) {
      cudaFree(d_k[b]);
      cudaFree(d_v[b]);
      cudaFree(d_ku[b]);
      cudaFree(d_vu[b]);
      cudaFree(d_q[b]);
      cudaFree(d_rel[b]);
      cudaFree(d_sink[b]);
      cudaFree(d_out[b]);
    }
  }
}

TEST(TensorRtGraphBuilderTest,
     LazySliceFanoutBmmEliminatesLargeMaterializedTensor) {
  auto run_two_input_engine =
      [](const litert::nvidia::TensorRtBuildResult& built,
         const std::vector<float>& in0, const std::vector<float>& in1,
         size_t out_count, int64_t* device_memory_bytes) -> std::vector<float> {
    litert::nvidia::TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    EXPECT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built.engine.data(),
                                       built.engine.size()));
    EXPECT_NE(engine, nullptr);
    if (device_memory_bytes != nullptr && engine != nullptr) {
      *device_memory_bytes = engine->getDeviceMemorySizeV2();
    }
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    EXPECT_NE(context, nullptr);
    void* d_in0 = nullptr;
    void* d_in1 = nullptr;
    void* d_out = nullptr;
    EXPECT_EQ(cudaMalloc(&d_in0, in0.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_in1, in1.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_out, out_count * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_in0, in0.data(), in0.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d_in1, in1.data(), in1.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_TRUE(context->setTensorAddress(built.input_names[0].c_str(), d_in0));
    EXPECT_TRUE(context->setTensorAddress(built.input_names[1].c_str(), d_in1));
    EXPECT_TRUE(
        context->setTensorAddress(built.output_names[0].c_str(), d_out));
    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    EXPECT_TRUE(context->enqueueV3(stream));
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<float> result(out_count);
    EXPECT_EQ(cudaMemcpy(result.data(), d_out, out_count * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(cudaFree(d_out), cudaSuccess);
    EXPECT_EQ(cudaFree(d_in1), cudaSuccess);
    EXPECT_EQ(cudaFree(d_in0), cudaSuccess);
    return result;
  };

  // Builds a graph mirroring MessageAttentionResidual:
  //   BATCH_MATMUL(weights [T, N, K], basis [T, K, D]) -> [T, N, D]
  //   -> optional RESHAPE([1, T, N, D]) or TRANSPOSE([1, 0, 2] -> [N, T, D])
  //   -> N upfront single-slice SLICE + RESHAPE([1, T, D]) ops
  //   -> sequential non-commutative chain acc = acc * 0.97 + slice[i].
  struct CaseStorage {
    std::vector<std::array<int32_t, 4>> shape4;
    std::vector<std::array<int32_t, 3>> shape3;
    std::vector<float> scalars;
    LiteRtModelT model;
  };
  auto build_case = [](int32_t t, int32_t n, int32_t k, int32_t d,
                       bool use_transpose) -> std::unique_ptr<CaseStorage> {
    auto storage = std::make_unique<CaseStorage>();
    storage->shape4.reserve(static_cast<size_t>(n) * 2 + 4);
    storage->shape3.reserve(static_cast<size_t>(n) * 2 + 4);
    storage->scalars.reserve(4);
    auto& graph = storage->model.EmplaceSubgraph();
    auto make_tensor = [&](const char* name, LiteRtElementType type,
                           std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& tensor = graph.EmplaceTensor();
      tensor.SetType(MakeRankedTensorType(type, std::move(dims)));
      tensor.SetName(name);
      return tensor;
    };
    auto add_i32_const = [&](const char* name, const int32_t* data,
                             int32_t count) -> LiteRtTensorT& {
      auto& tensor = make_tensor(name, kLiteRtElementTypeInt32, {count});
      SetWeightsFromUnownedBuffer(
          tensor.Weights(), litert::BufferRef<uint8_t>(
                                reinterpret_cast<const uint8_t*>(data),
                                static_cast<size_t>(count) * sizeof(int32_t)));
      return tensor;
    };

    auto& weights =
        make_tensor("weights", kLiteRtElementTypeFloat32, {t, n, k});
    auto& basis = make_tensor("basis", kLiteRtElementTypeFloat32, {t, k, d});
    graph.Inputs() = {&weights, &basis};

    auto& bmm_out =
        make_tensor("bmm_out", kLiteRtElementTypeFloat32, {t, n, d});
    {
      auto& bmm = graph.EmplaceOp();
      bmm.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
      tflite::BatchMatMulOptionsT opts;
      opts.adj_x = false;
      opts.adj_y = false;
      tflite::BuiltinOptionsUnion u;
      u.Set(std::move(opts));
      litert::internal::SetTflOptions(bmm, std::move(u));
      litert::internal::AttachInput(&weights, bmm);
      litert::internal::AttachInput(&basis, bmm);
      litert::internal::AttachOutput(&bmm_out, bmm);
    }

    LiteRtTensorT* fanout = nullptr;
    if (use_transpose) {
      storage->shape3.push_back({1, 0, 2});
      auto& perm = add_i32_const("perm", storage->shape3.back().data(), 3);
      auto& transposed =
          make_tensor("transposed", kLiteRtElementTypeFloat32, {n, t, d});
      auto& tr = graph.EmplaceOp();
      tr.SetOpCode(kLiteRtOpCodeTflTranspose);
      litert::internal::AttachInput(&bmm_out, tr);
      litert::internal::AttachInput(&perm, tr);
      litert::internal::AttachOutput(&transposed, tr);
      fanout = &transposed;
    } else {
      storage->shape4.push_back({1, t, n, d});
      auto& shape = add_i32_const("rshape", storage->shape4.back().data(), 4);
      auto& reshaped =
          make_tensor("reshaped", kLiteRtElementTypeFloat32, {1, t, n, d});
      auto& rs = graph.EmplaceOp();
      rs.SetOpCode(kLiteRtOpCodeTflReshape);
      litert::internal::AttachInput(&bmm_out, rs);
      litert::internal::AttachInput(&shape, rs);
      litert::internal::AttachOutput(&reshaped, rs);
      fanout = &reshaped;
    }

    storage->shape3.push_back({1, t, d});
    auto& slice_out_shape =
        add_i32_const("slice_out_shape", storage->shape3.back().data(), 3);
    std::vector<LiteRtTensorT*> slices;
    slices.reserve(n);
    for (int32_t i = 0; i < n; ++i) {
      if (use_transpose) {
        storage->shape3.push_back({i, 0, 0});
        auto& begin = add_i32_const("begin", storage->shape3.back().data(), 3);
        storage->shape3.push_back({1, t, d});
        auto& size = add_i32_const("size", storage->shape3.back().data(), 3);
        auto& sliced =
            make_tensor("sliced", kLiteRtElementTypeFloat32, {1, t, d});
        auto& sl = graph.EmplaceOp();
        sl.SetOpCode(kLiteRtOpCodeTflSlice);
        litert::internal::AttachInput(fanout, sl);
        litert::internal::AttachInput(&begin, sl);
        litert::internal::AttachInput(&size, sl);
        litert::internal::AttachOutput(&sliced, sl);
        slices.push_back(&sliced);
      } else {
        storage->shape4.push_back({0, 0, i, 0});
        auto& begin = add_i32_const("begin", storage->shape4.back().data(), 4);
        storage->shape4.push_back({1, t, 1, d});
        auto& size = add_i32_const("size", storage->shape4.back().data(), 4);
        auto& sliced =
            make_tensor("sliced", kLiteRtElementTypeFloat32, {1, t, 1, d});
        auto& sl = graph.EmplaceOp();
        sl.SetOpCode(kLiteRtOpCodeTflSlice);
        litert::internal::AttachInput(fanout, sl);
        litert::internal::AttachInput(&begin, sl);
        litert::internal::AttachInput(&size, sl);
        litert::internal::AttachOutput(&sliced, sl);

        auto& squeezed =
            make_tensor("squeezed", kLiteRtElementTypeFloat32, {1, t, d});
        auto& rs = graph.EmplaceOp();
        rs.SetOpCode(kLiteRtOpCodeTflReshape);
        litert::internal::AttachInput(&sliced, rs);
        litert::internal::AttachInput(&slice_out_shape, rs);
        litert::internal::AttachOutput(&squeezed, rs);
        slices.push_back(&squeezed);
      }
    }

    storage->scalars.push_back(0.97f);
    auto& decay = make_tensor("decay", kLiteRtElementTypeFloat32, {1, 1, 1});
    SetWeightsFromUnownedBuffer(
        decay.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(&storage->scalars.back()),
            sizeof(float)));

    LiteRtTensorT* acc = slices[0];
    for (int32_t i = 1; i < n; ++i) {
      auto& scaled =
          make_tensor("scaled", kLiteRtElementTypeFloat32, {1, t, d});
      {
        auto& mul = graph.EmplaceOp();
        mul.SetOpCode(kLiteRtOpCodeTflMul);
        tflite::MulOptionsT opts;
        tflite::BuiltinOptionsUnion u;
        u.Set(std::move(opts));
        litert::internal::SetTflOptions(mul, std::move(u));
        litert::internal::AttachInput(acc, mul);
        litert::internal::AttachInput(&decay, mul);
        litert::internal::AttachOutput(&scaled, mul);
      }
      auto& next = make_tensor("acc", kLiteRtElementTypeFloat32, {1, t, d});
      {
        auto& add = graph.EmplaceOp();
        add.SetOpCode(kLiteRtOpCodeTflAdd);
        tflite::AddOptionsT opts;
        tflite::BuiltinOptionsUnion u;
        u.Set(std::move(opts));
        litert::internal::SetTflOptions(add, std::move(u));
        litert::internal::AttachInput(&scaled, add);
        litert::internal::AttachInput(slices[i], add);
        litert::internal::AttachOutput(&next, add);
      }
      acc = &next;
    }
    graph.Outputs() = {acc};
    return storage;
  };

  auto fill_inputs = [](int32_t t, int32_t n, int32_t k, int32_t d,
                        std::vector<float>* w_out, std::vector<float>* b_out) {
    w_out->resize(static_cast<size_t>(t) * n * k);
    b_out->resize(static_cast<size_t>(t) * k * d);
    uint32_t state = 0x12345678u;
    auto next_f = [&]() {
      state = state * 1664525u + 1013904223u;
      return (static_cast<float>(state >> 16) / 32768.0f) - 1.0f;
    };
    for (float& v : *w_out) v = next_f();
    for (float& v : *b_out) v = next_f();
  };

  auto compute_ref = [](int32_t t, int32_t n, int32_t k, int32_t d,
                        const std::vector<float>& w,
                        const std::vector<float>& b) -> std::vector<double> {
    std::vector<double> acc(static_cast<size_t>(t) * d, 0.0);
    for (int32_t i = 0; i < n; ++i) {
      for (int32_t row = 0; row < t; ++row) {
        const size_t w_base = (static_cast<size_t>(row) * n + i) * k;
        const size_t b_base = static_cast<size_t>(row) * k * d;
        const size_t out_base = static_cast<size_t>(row) * d;
        for (int32_t col = 0; col < d; ++col) {
          double dot = 0.0;
          for (int32_t kk = 0; kk < k; ++kk) {
            dot += static_cast<double>(w[w_base + kk]) *
                   static_cast<double>(
                       b[b_base + static_cast<size_t>(kk) * d + col]);
          }
          acc[out_base + col] =
              (i == 0 ? 0.0 : acc[out_base + col] * 0.97) + dot;
        }
      }
    }
    return acc;
  };

  // 1 & 2. Large (>= 32 MiB in BF16: 256 * 36 * 2048 * 2 = 36 MiB) fan-out
  // BMMs with RESHAPE and with TRANSPOSE: lazy slicing eliminates the 36 MiB
  // materialized buffer and matches both =0 and FP64 reference.
  for (bool use_transpose : {false, true}) {
    constexpr int32_t kT = 256;
    constexpr int32_t kN = 36;
    constexpr int32_t kK = 2;
    constexpr int32_t kD = 2048;
    std::vector<float> w_vals;
    std::vector<float> b_vals;
    fill_inputs(kT, kN, kK, kD, &w_vals, &b_vals);
    const std::vector<double> ref = compute_ref(kT, kN, kK, kD, w_vals, b_vals);

    auto storage = build_case(kT, kN, kK, kD, use_transpose);
    int64_t on_mem = 0;
    std::vector<float> on_out;
    {
      ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_LAZY_SLICE_FANOUT_BMM",
                        nullptr);
      auto built =
          litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
              LrtGetCompilerContext(), &storage->model.Subgraph(0)));
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      on_out = run_two_input_engine(*built, w_vals, b_vals,
                                    static_cast<size_t>(kT) * kD, &on_mem);
    }
    int64_t off_mem = 0;
    std::vector<float> off_out;
    {
      ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_LAZY_SLICE_FANOUT_BMM", "0");
      auto built =
          litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
              LrtGetCompilerContext(), &storage->model.Subgraph(0)));
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      off_out = run_two_input_engine(*built, w_vals, b_vals,
                                     static_cast<size_t>(kT) * kD, &off_mem);
    }

    EXPECT_GE(off_mem, int64_t{36} << 20) << "use_transpose=" << use_transpose;
    EXPECT_LE(on_mem + (int64_t{24} << 20), off_mem)
        << "use_transpose=" << use_transpose << " on_mem=" << on_mem
        << " off_mem=" << off_mem;

    double err_ref_sq = 0.0;
    double err_off_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t idx = 0; idx < ref.size(); ++idx) {
      ASSERT_TRUE(std::isfinite(on_out[idx])) << idx;
      const double dr = static_cast<double>(on_out[idx]) - ref[idx];
      const double df =
          static_cast<double>(on_out[idx]) - static_cast<double>(off_out[idx]);
      err_ref_sq += dr * dr;
      err_off_sq += df * df;
      ref_sq += ref[idx] * ref[idx];
    }
    EXPECT_LE(std::sqrt(err_ref_sq), 3.0e-2 * std::sqrt(ref_sq))
        << "use_transpose=" << use_transpose;
    // The lazy slices sum their K products in FP32 and round the sum once to
    // the activation type. The materialized product is TensorRT's matrix
    // multiply in the activation type, which on an RTX 4090 rounds each
    // product to BF16 and then the sum. The chain of the graph carries that
    // difference to 0.64% of the reference norm, so the bound is 1%.
    EXPECT_LE(std::sqrt(err_off_sq), 1.0e-2 * std::sqrt(ref_sq))
        << "use_transpose=" << use_transpose;
  }

  // 3. Small (< 32 MiB: 64 * 4 * 256 * 2 = 128 KiB) fan-out BMM is NOT
  // rewritten and produces identical results between default and =0.
  {
    constexpr int32_t kT = 64;
    constexpr int32_t kN = 4;
    constexpr int32_t kK = 2;
    constexpr int32_t kD = 256;
    std::vector<float> w_vals;
    std::vector<float> b_vals;
    fill_inputs(kT, kN, kK, kD, &w_vals, &b_vals);

    auto storage = build_case(kT, kN, kK, kD, /*use_transpose=*/false);
    int64_t on_mem = 0;
    int64_t off_mem = 0;
    std::vector<float> on_out;
    std::vector<float> off_out;
    {
      ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_LAZY_SLICE_FANOUT_BMM",
                        nullptr);
      auto built =
          litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
              LrtGetCompilerContext(), &storage->model.Subgraph(0)));
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      on_out = run_two_input_engine(*built, w_vals, b_vals,
                                    static_cast<size_t>(kT) * kD, &on_mem);
    }
    {
      ScopedTestEnv env("LITERT_NVIDIA_TENSORRT_LAZY_SLICE_FANOUT_BMM", "0");
      auto built =
          litert::nvidia::BuildTensorRtEngine(litert::compiler::Subgraph(
              LrtGetCompilerContext(), &storage->model.Subgraph(0)));
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      off_out = run_two_input_engine(*built, w_vals, b_vals,
                                     static_cast<size_t>(kT) * kD, &off_mem);
    }
    EXPECT_EQ(on_mem, off_mem);
    ASSERT_EQ(on_out.size(), off_out.size());
    for (size_t idx = 0; idx < on_out.size(); ++idx) {
      EXPECT_FLOAT_EQ(on_out[idx], off_out[idx]) << idx;
    }
  }
}
