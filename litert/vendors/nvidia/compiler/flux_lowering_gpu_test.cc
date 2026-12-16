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

// Runs TensorRT-RTX plans built for single-op graphs of the shapes of a FLUX.2
// export under the diffusion partition policy on a GPU and compares each output
// with its scalar C++ reference (acceptance criterion C3c):
//   max|actual - ref| <= 1e-5 * max|ref|  for FP32 elementwise/resize/dequant,
//   max|actual - ref| <= 2e-3 * max|ref|  for FP32 Conv2D/MatMul (TRT-RTX's AOT
//                                         backend uses TF32 on SM80+ even with
//                                         BuilderFlag::kTF32 cleared),
//   max|actual - ref| <= 3e-2 * max|ref|  for 16-bit compute.
//
// Run on a GPU host with the TensorRT-RTX library on the path:
//   LD_LIBRARY_PATH=<sdk>/lib flux_lowering_gpu_test

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model_load.h"
#include "litert/vendors/nvidia/compiler/flux_lowering_test_graphs.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"

ABSL_FLAG(std::string, known_answer_dir, "",
          "Directory containing known-answer .tflite, .input.npy, and "
          ".output.npy files; tests are skipped when empty.");

namespace {

using ::litert::nvidia::EmbeddingTableKind;
using ::litert::nvidia::EmbeddingTableKindName;
using ::litert::nvidia::TensorRtBuildResult;
using ::litert::nvidia::TensorRtLogger;
using ::litert::nvidia::flux_test::BatchMatmulGraph;
using ::litert::nvidia::flux_test::BatchMatmulReference;
using ::litert::nvidia::flux_test::BlockwiseCase;
using ::litert::nvidia::flux_test::BlockwiseFullyConnectedGraph;
using ::litert::nvidia::flux_test::ClampedLogGraph;
using ::litert::nvidia::flux_test::ConvolutionGraph;
using ::litert::nvidia::flux_test::DecoderAttentionGraph;
using ::litert::nvidia::flux_test::DecoderAttentionOptions;
using ::litert::nvidia::flux_test::DirectFp8FcCase;
using ::litert::nvidia::flux_test::DirectFp8FullyConnectedGraph;
using ::litert::nvidia::flux_test::EmbeddingLookupGraph;
using ::litert::nvidia::flux_test::EmbeddingLookupVariant;
using ::litert::nvidia::flux_test::ExpandScaledRows;
using ::litert::nvidia::flux_test::Float16DequantizeFullyConnectedGraph;
using ::litert::nvidia::flux_test::Float16DequantizeNonFcGraph;
using ::litert::nvidia::flux_test::Float16FcCase;
using ::litert::nvidia::flux_test::Fp8QdqFullyConnectedGraph;
using ::litert::nvidia::flux_test::Int8PerChannelFullyConnectedGraph;
using ::litert::nvidia::flux_test::kActivationModes;
using ::litert::nvidia::flux_test::kActivations;
using ::litert::nvidia::flux_test::kBlockwiseCases;
using ::litert::nvidia::flux_test::kDirectFp8FcCases;
using ::litert::nvidia::flux_test::kFloat16FcCases;
using ::litert::nvidia::flux_test::kFoldInt8Weights;
using ::litert::nvidia::flux_test::kFp16Attention;
using ::litert::nvidia::flux_test::kFp16Conv;
using ::litert::nvidia::flux_test::kFp16Islands;
using ::litert::nvidia::flux_test::kFp16RuntimeFc;
using ::litert::nvidia::flux_test::kFp8DynamicInputs;
using ::litert::nvidia::flux_test::kFp8Qdq;
using ::litert::nvidia::flux_test::kFp8QdqShared;
using ::litert::nvidia::flux_test::kGemmShift;
using ::litert::nvidia::flux_test::kGemmType;
using ::litert::nvidia::flux_test::kGroupNorm;
using ::litert::nvidia::flux_test::kHalfScores;
using ::litert::nvidia::flux_test::kHybridInputs;
using ::litert::nvidia::flux_test::kInt8Products;
using ::litert::nvidia::flux_test::kNarrowProducts;
using ::litert::nvidia::flux_test::kNchwTwins;
using ::litert::nvidia::flux_test::kPolicy;
using ::litert::nvidia::flux_test::kResizeCases;
using ::litert::nvidia::flux_test::kSquaredDifferenceCases;
using ::litert::nvidia::flux_test::MaskedAttentionGraph;
using ::litert::nvidia::flux_test::MaskedAttentionOptions;
using ::litert::nvidia::flux_test::NearestResizeGraph;
using ::litert::nvidia::flux_test::Printable;
using ::litert::nvidia::flux_test::ResizeCase;
using ::litert::nvidia::flux_test::ResnetBlockGraph;
using ::litert::nvidia::flux_test::ResnetBlockOptions;
using ::litert::nvidia::flux_test::ScopedTestEnv;
using ::litert::nvidia::flux_test::SharedDirectFp8ProductsGraph;
using ::litert::nvidia::flux_test::SharedFp8QdqProductsGraph;
using ::litert::nvidia::flux_test::SquaredDifferenceCase;
using ::litert::nvidia::flux_test::SquaredDifferenceGraph;

constexpr float kFp32RelTol = 1e-5f;
// TensorRT-RTX's AOT compiler backend uses TF32 (10-bit input mantissa, FP32
// accumulation) for FP32 Conv2D and MatrixMultiply on SM80+ even when
// BuilderFlag::kTF32 is cleared.
constexpr float kTf32RelTol = 2e-3f;
constexpr float kFp16RelTol = 3e-2f;

bool IsFp32ActivationModeUnderDiffusion(const char* activations) {
  return activations == nullptr || std::strcmp(activations, "0") == 0;
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_) {
    other.ptr_ = nullptr;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      ptr_ = other.ptr_;
      other.ptr_ = nullptr;
    }
    return *this;
  }

  cudaError_t Allocate(size_t bytes) {
    Reset();
    return cudaMalloc(&ptr_, bytes);
  }

  void* data() const { return ptr_; }

 private:
  void Reset() {
    if (ptr_ != nullptr) {
      EXPECT_EQ(cudaFree(ptr_), cudaSuccess);
      ptr_ = nullptr;
    }
  }

  void* ptr_ = nullptr;
};

class CudaStream {
 public:
  CudaStream() = default;
  ~CudaStream() {
    if (stream_ != nullptr) {
      EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
    }
  }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  cudaError_t Create() { return cudaStreamCreate(&stream_); }
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

size_t TensorVolume(const nvinfer1::Dims& dims) {
  if (dims.nbDims <= 0) return 0;
  size_t volume = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) return 0;
    volume *= static_cast<size_t>(dims.d[i]);
  }
  return volume;
}

// One input of an engine: its values on the host, and the type the engine is
// to declare for it.
struct HostInput {
  const void* data = nullptr;
  size_t elements = 0;
  size_t bytes = 0;
  nvinfer1::DataType type = nvinfer1::DataType::kFLOAT;
};

// Runs the engine of `built` over `inputs`, in the order of its input names,
// and reads its one FLOAT32 output of `output_elements` elements.
void RunEngine(const TensorRtBuildResult& built,
               const std::vector<HostInput>& inputs, size_t output_elements,
               std::vector<float>* output,
               const char* engine_info_label = nullptr) {
  ASSERT_EQ(built.input_names.size(), inputs.size());
  ASSERT_EQ(built.output_names.size(), 1u);

  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(built.engine.data(), built.engine.size()));
  ASSERT_NE(engine, nullptr);
  if (engine_info_label != nullptr) {
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    const char* info = inspector ? inspector->getEngineInformation(
                                       nvinfer1::LayerInformationFormat::kJSON)
                                 : nullptr;
    std::printf("FLUX_ENGINE_INFO case=\"%s\"\n%s\nFLUX_ENGINE_INFO_END\n",
                engine_info_label, info != nullptr ? info : "(null)");
    std::fflush(stdout);
  }
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  std::vector<DeviceBuffer> device_inputs(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const char* name = built.input_names[i].c_str();
    ASSERT_EQ(engine->getTensorDataType(name), inputs[i].type)
        << "input " << name;
    ASSERT_EQ(TensorVolume(engine->getTensorShape(name)), inputs[i].elements)
        << "input " << name;
    const size_t bytes = inputs[i].bytes;
    ASSERT_EQ(device_inputs[i].Allocate(bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_inputs[i].data(), inputs[i].data, bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress(name, device_inputs[i].data()));
  }

  const char* output_name = built.output_names[0].c_str();
  ASSERT_EQ(engine->getTensorDataType(output_name), nvinfer1::DataType::kFLOAT)
      << "output " << output_name;
  ASSERT_EQ(TensorVolume(engine->getTensorShape(output_name)), output_elements)
      << "output " << output_name;
  DeviceBuffer device_output;
  const size_t output_bytes = output_elements * sizeof(float);
  ASSERT_EQ(device_output.Allocate(output_bytes), cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(output_name, device_output.data()));

  CudaStream stream;
  ASSERT_EQ(stream.Create(), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream.get()));
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

  output->assign(output_elements, 0.0f);
  ASSERT_EQ(cudaMemcpy(output->data(), device_output.data(), output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
}

// RunEngine over FLOAT32 inputs.
void RunFloatEngine(const TensorRtBuildResult& built,
                    const std::vector<std::vector<float>>& inputs,
                    size_t output_elements, std::vector<float>* output,
                    const char* engine_info_label = nullptr) {
  std::vector<HostInput> host_inputs;
  for (const std::vector<float>& input : inputs) {
    host_inputs.push_back({input.data(), input.size(),
                           input.size() * sizeof(float),
                           nvinfer1::DataType::kFLOAT});
  }
  RunEngine(built, host_inputs, output_elements, output, engine_info_label);
}

// RunEngine over one INT32 input.
void RunInt32Engine(const TensorRtBuildResult& built,
                    const std::vector<int32_t>& input, size_t output_elements,
                    std::vector<float>* output) {
  RunEngine(built,
            {{input.data(), input.size(), input.size() * sizeof(int32_t),
              nvinfer1::DataType::kINT32}},
            output_elements, output);
}

void CheckAgainstReference(const std::string& label,
                           const std::vector<float>& actual,
                           const std::vector<float>& reference,
                           float rel_tolerance) {
  ASSERT_EQ(actual.size(), reference.size()) << label;
  size_t non_finite = 0;
  float max_abs_ref = 0.0f;
  float max_abs_err = 0.0f;
  size_t worst_idx = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    max_abs_ref = std::max(max_abs_ref, std::fabs(reference[i]));
    if (!std::isfinite(actual[i])) {
      ++non_finite;
      continue;
    }
    const float err = std::fabs(actual[i] - reference[i]);
    if (err > max_abs_err) {
      max_abs_err = err;
      worst_idx = i;
    }
  }
  const float rel_err = max_abs_ref > 0.0f ? max_abs_err / max_abs_ref : 0.0f;
  std::printf(
      "FLUX_GPU_CHECK case=\"%s\" max_abs_ref=%.6g max_abs_err=%.6g "
      "rel_err=%.6g limit=%.6g non_finite=%zu\n",
      label.c_str(), max_abs_ref, max_abs_err, rel_err, rel_tolerance,
      non_finite);
  std::fflush(stdout);

  EXPECT_EQ(non_finite, 0u) << label;
  EXPECT_GT(max_abs_ref, 0.0f) << label;
  EXPECT_LE(max_abs_err, rel_tolerance * max_abs_ref)
      << label << " worst_idx=" << worst_idx << " actual=" << actual[worst_idx]
      << " ref=" << reference[worst_idx];
}

// Alternating signs across adjacent spatial pixels so any wrong coordinate
// mapping misses by at least 2.0 (> 50% of the range), failing even under the
// 16-bit tolerance.
std::vector<float> MakeResizeInput(int32_t in_h, int32_t in_w,
                                   int32_t channels) {
  std::vector<float> input(static_cast<size_t>(in_h) * in_w * channels);
  const bool small = static_cast<size_t>(in_h) * in_w * channels <= 256;
  for (int32_t h = 0; h < in_h; ++h) {
    for (int32_t w = 0; w < in_w; ++w) {
      const float sign = ((h + w) % 2 == 0) ? 1.0f : -1.0f;
      const size_t base = (static_cast<size_t>(h) * in_w + w) * channels;
      for (int32_t c = 0; c < channels; ++c) {
        if (small) {
          input[base + c] =
              sign * (1.0f + 0.125f * static_cast<float>(h * in_w * channels +
                                                         w * channels + c));
        } else {
          input[base + c] =
              sign * (1.0f + 0.0625f * static_cast<float>(
                                           (h * 67 + w * 13 + c * 5) % 49));
        }
      }
    }
  }
  return input;
}

TEST(FluxLoweringGpuTest, SquaredDifferenceMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const SquaredDifferenceCase& c : kSquaredDifferenceCases) {
    SquaredDifferenceGraph graph(c.tokens, c.channels);
    std::vector<float> a(static_cast<size_t>(c.tokens) * c.channels);
    for (int32_t t = 0; t < c.tokens; ++t) {
      for (int32_t ch = 0; ch < c.channels; ++ch) {
        a[static_cast<size_t>(t) * c.channels + ch] =
            0.05f * static_cast<float>(((t * 131 + ch * 17) % 257) - 128);
      }
    }
    std::vector<float> b(c.tokens);
    for (int32_t t = 0; t < c.tokens; ++t) {
      b[t] = 0.05f * static_cast<float>(((t * 29 + 7) % 65) - 32);
    }
    const std::vector<float> reference = graph.Reference(a, b);

    for (const char* activations : kActivationModes) {
      const std::string label =
          std::string("sqdiff ") + c.name + " act=" + Printable(activations);
      SCOPED_TRACE(label);
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {a, b}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      const float tol = IsFp32ActivationModeUnderDiffusion(activations)
                            ? kFp32RelTol
                            : kFp16RelTol;
      CheckAgainstReference(label, actual, reference, tol);
    }
  }
}

TEST(FluxLoweringGpuTest, ResizeNearestNeighborMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  struct OptionPair {
    const char* name;
    bool align_corners;
    bool half_pixel_centers;
  };
  constexpr OptionPair kOptions[] = {
      {"neither", false, false},
      {"half_pixel", false, true},
      {"align_corners", true, false},
  };

  // All three option mappings on 32x32x512 -> 64x64x512 and odd 5x3x4 -> 7x5x4.
  struct Shape {
    const char* name;
    int32_t in_h;
    int32_t in_w;
    int32_t channels;
    int32_t out_h;
    int32_t out_w;
  };
  constexpr Shape kOptionShapes[] = {
      {"32->64", 32, 32, 512, 64, 64},
      {"odd_5x3->7x5", 5, 3, 4, 7, 5},
  };
  for (const Shape& s : kOptionShapes) {
    const std::vector<float> input =
        MakeResizeInput(s.in_h, s.in_w, s.channels);
    for (const OptionPair& opt : kOptions) {
      const std::string label =
          std::string("resize ") + s.name + " " + opt.name + " act=<unset>";
      SCOPED_TRACE(label);
      ScopedTestEnv activation_mode(kActivations, nullptr);
      NearestResizeGraph graph(s.in_h, s.in_w, s.channels, s.out_h, s.out_w,
                               opt.align_corners, opt.half_pixel_centers);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      const std::vector<float> reference = graph.Reference(input);
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp32RelTol);
    }
  }

  // Remaining real image decoder shapes (64->128 and 128->256, half_pixel).
  for (size_t i = 1; i < sizeof(kResizeCases) / sizeof(kResizeCases[0]); ++i) {
    const ResizeCase& c = kResizeCases[i];
    const std::string label = std::string("resize ") + c.name + " act=<unset>";
    SCOPED_TRACE(label);
    ScopedTestEnv activation_mode(kActivations, nullptr);
    const std::vector<float> input =
        MakeResizeInput(c.in_h, c.in_w, c.channels);
    NearestResizeGraph graph(c.in_h, c.in_w, c.channels, c.out_h, c.out_w,
                             c.align_corners, c.half_pixel_centers);
    ASSERT_TRUE(graph.Supported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    const std::vector<float> reference = graph.Reference(input);
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference(label, actual, reference, kFp32RelTol);
  }

  // 16-bit activation modes on the 32->64 image decoder resize.
  {
    const ResizeCase& c = kResizeCases[0];
    const std::vector<float> input =
        MakeResizeInput(c.in_h, c.in_w, c.channels);
    NearestResizeGraph graph(c.in_h, c.in_w, c.channels, c.out_h, c.out_w,
                             c.align_corners, c.half_pixel_centers);
    const std::vector<float> reference = graph.Reference(input);
    for (const char* activations : {"0", "1", "bf16"}) {
      const std::string label =
          std::string("resize ") + c.name + " act=" + Printable(activations);
      SCOPED_TRACE(label);
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      const float tol = IsFp32ActivationModeUnderDiffusion(activations)
                            ? kFp32RelTol
                            : kFp16RelTol;
      CheckAgainstReference(label, actual, reference, tol);
    }
  }
}

TEST(FluxLoweringGpuTest, BlockwiseInt4FullyConnectedMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  constexpr int32_t kBaseRows = 8;
  for (const BlockwiseCase& c : kBlockwiseCases) {
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * c.columns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      for (int32_t k = 0; k < c.columns; ++k) {
        base_input[static_cast<size_t>(m) * c.columns + k] =
            0.0625f *
            static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, c.tokens, c.columns);
    const std::vector<float> reference =
        graph.ReferenceFromBaseRows(base_input, kBaseRows);

    for (const char* gemm_type : {"fp16", "bf16", "fp32"}) {
      for (const char* activations :
           {static_cast<const char*>(nullptr), "bf16"}) {
        if (std::strcmp(gemm_type, "fp32") == 0 && activations != nullptr) {
          continue;
        }
        const std::string label = std::string("int4_fc ") + c.name +
                                  " block=" + std::to_string(c.block) +
                                  " gemm=" + gemm_type +
                                  " act=" + Printable(activations);
        SCOPED_TRACE(label);
        ScopedTestEnv activation_mode(kActivations, activations);
        ScopedTestEnv product_type(kGemmType, gemm_type);
        ASSERT_TRUE(graph.Supported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        std::vector<float> actual;
        RunFloatEngine(*built, {input}, reference.size(), &actual);
        ASSERT_FALSE(HasFatalFailure());
        const float tol = std::strcmp(gemm_type, "fp32") == 0 ? kTf32RelTol
                                                              : kFp16RelTol;
        CheckAgainstReference(label, actual, reference, tol);
      }
    }
  }
}

TEST(FluxLoweringGpuTest, BlockwiseInt4FullyConnectedWithBiasMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  constexpr int32_t kTokens = 256;
  constexpr int32_t kRows = 1024;
  constexpr int32_t kColumns = 2560;
  constexpr int32_t kBlock = 128;
  constexpr int32_t kBaseRows = 8;
  BlockwiseFullyConnectedGraph graph(kTokens, kRows, kColumns, kBlock,
                                     /*with_bias=*/true);
  std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
  for (int32_t m = 0; m < kBaseRows; ++m) {
    for (int32_t k = 0; k < kColumns; ++k) {
      base_input[static_cast<size_t>(m) * kColumns + k] =
          0.0625f *
          static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
    }
  }
  const std::vector<float> input =
      ExpandScaledRows(base_input, kBaseRows, kTokens, kColumns);
  const std::vector<float> reference =
      graph.ReferenceFromBaseRows(base_input, kBaseRows);

  ScopedTestEnv activation_mode(kActivations, nullptr);
  for (const char* gemm_type : {"fp16", "bf16"}) {
    const std::string label =
        std::string("int4_fc_bias 256x1024x2560 b128 gemm=") + gemm_type;
    SCOPED_TRACE(label);
    ScopedTestEnv product_type(kGemmType, gemm_type);
    ASSERT_TRUE(graph.Supported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference(label, actual, reference, kFp16RelTol);
  }
}

// AC C11 (N6b): an FP16 product whose exact outputs reach ~3e5 overflows FP16
// without the power-of-two pre/post shift (k=0 produces non-finite values),
// whereas the default shift (k=4) keeps every value finite and within the
// 16-bit C3c bound. On a normal-range FC, k=0 and default agree within that
// bound.
TEST(FluxLoweringGpuTest, BlockwiseInt4ShiftPreventsFp16Overflow) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, nullptr);
  ScopedTestEnv product_type(kGemmType, "fp16");

  // (1a) Realistic sparse outliers + high-magnitude FC (~3.4e5 outputs):
  // rows 0..3 have |x| ~ 3600 so the product overflows FP16 output without
  // shift; rows 4..7 have 16 sparse outlier channels per 3072-wide row
  // reaching |x| = 90000 (like the FLUX.2 DiT text stream) over O(10)
  // background so input cast overflows at shift=0 while default shift=4 stays
  // finite and within C3c's 16-bit bound.
  {
    const BlockwiseCase& c = kBlockwiseCases[2];  // 256, 3072, 3072, block 32
    constexpr int32_t kBaseRows = 8;
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * c.columns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      float* row = base_input.data() + static_cast<size_t>(m) * c.columns;
      if (m < 4) {
        for (int32_t k = 0; k < c.columns; ++k) {
          row[k] =
              3600.0f + 32.0f * static_cast<float>(((m * 29 + k * 5) % 17) - 8);
        }
      } else {
        for (int32_t k = 0; k < c.columns; ++k) {
          row[k] = 4.0f * static_cast<float>(((m * 29 + k * 5) % 17) - 8);
        }
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t k = j * 191 + (m - 4);
          row[k] = ((j + m) % 2 == 0) ? 60000.0f : -60000.0f;
        }
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, c.tokens, c.columns);
    const std::vector<float> reference =
        graph.ReferenceFromBaseRows(base_input, kBaseRows);
    float max_abs_ref = 0.0f;
    for (float v : reference) {
      max_abs_ref = std::max(max_abs_ref, std::fabs(v));
    }
    ASSERT_GT(max_abs_ref, 2.0e5f);

    // k = 0: documents the FP16 overflow hazard.
    {
      SCOPED_TRACE("overflow_3e5 shift=0");
      ScopedTestEnv shift_env(kGemmShift, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      size_t non_finite = 0;
      for (float v : actual) {
        if (!std::isfinite(v)) ++non_finite;
      }
      std::printf(
          "FLUX_GPU_CHECK case=\"int4_fc_overflow_3e5 shift=0\" "
          "max_abs_ref=%.6g non_finite=%zu\n",
          max_abs_ref, non_finite);
      std::fflush(stdout);
      EXPECT_GT(non_finite, 0u)
          << "Expected FP16 overflow (non-finite outputs) at shift=0";
    }

    // Default shift (k = 4): finite and within C3c 16-bit tolerance.
    {
      SCOPED_TRACE("overflow_3e5 shift=<default>");
      ScopedTestEnv shift_env(kGemmShift, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int4_fc_overflow_3e5 shift=<default>", actual,
                            reference, kFp16RelTol);
    }
  }

  // (1b) Dense all-90k rows document the FP16-accumulation partial-sum ceiling:
  // when every channel in a 3072-wide row has |x| ~ 90000, unscaled block
  // partial sums exceed 65504 at k=4, whereas an explicit shift of k=6 keeps
  // every intermediate and output finite and within C3c's 16-bit bound.
  {
    const BlockwiseCase& c = kBlockwiseCases[2];  // 256, 3072, 3072, block 32
    constexpr int32_t kBaseRows = 8;
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * c.columns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      for (int32_t k = 0; k < c.columns; ++k) {
        base_input[static_cast<size_t>(m) * c.columns + k] =
            ((k + m) % 2 == 0) ? 60000.0f : -52800.0f;
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, c.tokens, c.columns);
    const std::vector<float> reference =
        graph.ReferenceFromBaseRows(base_input, kBaseRows);
    SCOPED_TRACE("overflow_dense_90k shift=6");
    ScopedTestEnv shift_env(kGemmShift, "6");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("int4_fc_overflow_dense_90k shift=6", actual,
                          reference, kFp16RelTol);
  }

  // (2) Normal-range FC: k = 0 and default (k = 4) agree with each other and
  // with the reference within C3c's 16-bit bound.
  {
    const BlockwiseCase& c = kBlockwiseCases[0];  // 256, 1024, 2560, block 128
    constexpr int32_t kBaseRows = 8;
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * c.columns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      for (int32_t k = 0; k < c.columns; ++k) {
        base_input[static_cast<size_t>(m) * c.columns + k] =
            0.0625f *
            static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, c.tokens, c.columns);
    const std::vector<float> reference =
        graph.ReferenceFromBaseRows(base_input, kBaseRows);

    std::vector<float> out_k0;
    {
      ScopedTestEnv shift_env(kGemmShift, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      RunFloatEngine(*built, {input}, reference.size(), &out_k0);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int4_fc_normal shift=0 vs ref", out_k0, reference,
                            kFp16RelTol);
    }
    std::vector<float> out_default;
    {
      ScopedTestEnv shift_env(kGemmShift, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      RunFloatEngine(*built, {input}, reference.size(), &out_default);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int4_fc_normal shift=<default> vs ref",
                            out_default, reference, kFp16RelTol);
    }
    CheckAgainstReference("int4_fc_normal shift=<default> vs shift=0",
                          out_default, out_k0, kFp16RelTol);
  }
}

// Verifies both N7a (conv runs accurately across every activation mode) and N7b
// (unset activations under diffusion compute in FP32/TF32, matching the
// reference within kTf32RelTol).
TEST(FluxLoweringGpuTest, ConvolutionMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv conv_env(kFp16Conv, "0");
  constexpr int32_t kSize = 32;
  constexpr int32_t kInChannels = 32;
  constexpr int32_t kOutChannels = 512;
  ConvolutionGraph graph(kSize, kInChannels, kOutChannels);
  std::vector<float> input(static_cast<size_t>(kSize) * kSize * kInChannels);
  for (int32_t h = 0; h < kSize; ++h) {
    for (int32_t w = 0; w < kSize; ++w) {
      for (int32_t c = 0; c < kInChannels; ++c) {
        input[(static_cast<size_t>(h) * kSize + w) * kInChannels + c] =
            0.0625f * static_cast<float>(((h * 37 + w * 19 + c * 7) % 33) - 16);
      }
    }
  }
  const std::vector<float> reference = graph.ConvReference(input);

  for (const char* activations : kActivationModes) {
    const std::string label =
        std::string("conv2d 32x32x32->512 act=") + Printable(activations);
    SCOPED_TRACE(label);
    ScopedTestEnv activation_mode(kActivations, activations);
    ASSERT_TRUE(graph.ConvolutionSupported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    const float tol = IsFp32ActivationModeUnderDiffusion(activations)
                          ? kTf32RelTol
                          : kFp16RelTol;
    CheckAgainstReference(label, actual, reference, tol);
  }
}

// AC C7 (N9): FLOAT16 constant through DEQUANTIZE folded into FULLY_CONNECTED
// at [9728, 2560] and [2560, 9728] x 256 rows, in fp16 and bf16.
TEST(FluxLoweringGpuTest, Float16DequantizeFullyConnectedMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  constexpr int32_t kBaseRows = 8;
  for (const Float16FcCase& c : kFloat16FcCases) {
    Float16DequantizeFullyConnectedGraph graph(c.tokens, c.rows, c.columns);
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * c.columns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      for (int32_t k = 0; k < c.columns; ++k) {
        base_input[static_cast<size_t>(m) * c.columns + k] =
            0.0625f *
            static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, c.tokens, c.columns);
    const std::vector<float> reference =
        graph.ReferenceFromBaseRows(base_input, kBaseRows);

    ScopedTestEnv act_env(kActivations, nullptr);
    for (const char* gemm_type : {"fp16", "bf16"}) {
      const std::string label = std::string(c.name) + " gemm=" + gemm_type;
      SCOPED_TRACE(label);
      ScopedTestEnv gemm_env(kGemmType, gemm_type);
      ASSERT_TRUE(graph.DequantizeSupported());
      ASSERT_TRUE(graph.FullyConnectedSupported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp16RelTol);
    }
  }

  // Biased case.
  {
    constexpr int32_t kTokens = 64;
    constexpr int32_t kRows = 512;
    constexpr int32_t kColumns = 256;
    Float16DequantizeFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                               /*with_bias=*/true);
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      for (int32_t k = 0; k < kColumns; ++k) {
        base_input[static_cast<size_t>(m) * kColumns + k] =
            0.0625f * static_cast<float>(((m * 29 + k * 5) % 17) - 8);
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, kTokens, kColumns);
    const std::vector<float> reference =
        graph.ReferenceFromBaseRows(base_input, kBaseRows);
    ScopedTestEnv act_env(kActivations, nullptr);
    ScopedTestEnv gemm_env(kGemmType, "fp16");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp16_fc_bias 64x512x256 fp16", actual, reference,
                          kFp16RelTol);
  }
}

// AC C7 (N9): non-FC consumer (ADD) and standalone DEQUANTIZE output receive
// the exact widened FLOAT32 values.
TEST(FluxLoweringGpuTest, Float16DequantizeNonFcMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  constexpr int32_t kRows = 64;
  constexpr int32_t kCols = 128;

  // Non-FC ADD consumer.
  {
    Float16DequantizeNonFcGraph graph(kRows, kCols, /*with_add=*/true);
    std::vector<float> input(static_cast<size_t>(kRows) * kCols);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = 0.05f * static_cast<float>(static_cast<int>(i % 41) - 20);
    }
    const std::vector<float> reference = graph.Reference(&input);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp16_dq_add 64x128", actual, reference, kFp32RelTol);
  }

  // Standalone DEQUANTIZE subgraph output.
  {
    Float16DequantizeNonFcGraph graph(kRows, kCols, /*with_add=*/false);
    const std::vector<float> reference = graph.Reference();
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp16_dq_standalone 64x128", actual, reference,
                          kFp32RelTol);
  }
}

// AC C8 (N10): direct FLOAT8_E4M3FN constant FC weights (per-tensor and
// per-channel along dim 0) at [3072, 3072] and [9216, 3072] x 512 rows, in
// fp16 and bf16.
TEST(FluxLoweringGpuTest, DirectFp8FullyConnectedMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  // Tests the weight-dequantize GEMM_TYPE=fp16/bf16 path (=0 rollback) against
  // the unquantized-activation reference; default dynamic FP8 inputs are
  // verified by Fp8DynamicInputsMatchReference below.
  ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
  constexpr int32_t kBaseRows = 8;
  for (const DirectFp8FcCase& c : kDirectFp8FcCases) {
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * c.columns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      for (int32_t k = 0; k < c.columns; ++k) {
        base_input[static_cast<size_t>(m) * c.columns + k] =
            0.0625f *
            static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, c.tokens, c.columns);
    for (bool per_channel : {false, true}) {
      DirectFp8FullyConnectedGraph graph(c.tokens, c.rows, c.columns,
                                         per_channel);
      const std::vector<float> reference =
          graph.ReferenceFromBaseRows(base_input, kBaseRows);
      for (const char* gemm_type : {"fp16", "bf16"}) {
        const std::string label =
            std::string(c.name) +
            (per_channel ? " per_channel" : " per_tensor") +
            " gemm=" + gemm_type;
        SCOPED_TRACE(label);
        ScopedTestEnv gemm_env(kGemmType, gemm_type);
        ASSERT_TRUE(graph.Supported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        std::vector<float> actual;
        RunFloatEngine(*built, {input}, reference.size(), &actual);
        ASSERT_FALSE(HasFatalFailure());
        CheckAgainstReference(label, actual, reference, kFp16RelTol);
      }
    }
  }

  // Biased per-channel FP8 FC.
  {
    constexpr int32_t kTokens = 64;
    constexpr int32_t kRows = 512;
    constexpr int32_t kColumns = 256;
    DirectFp8FullyConnectedGraph graph(kTokens, kRows, kColumns,
                                       /*per_channel=*/true,
                                       /*with_bias=*/true);
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      for (int32_t k = 0; k < kColumns; ++k) {
        base_input[static_cast<size_t>(m) * kColumns + k] =
            0.0625f * static_cast<float>(((m * 29 + k * 5) % 17) - 8);
      }
    }
    const std::vector<float> input =
        ExpandScaledRows(base_input, kBaseRows, kTokens, kColumns);
    const std::vector<float> reference =
        graph.ReferenceFromBaseRows(base_input, kBaseRows);
    ScopedTestEnv gemm_env(kGemmType, "fp16");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp8_fc_bias 64x512x256 per_channel fp16", actual,
                          reference, kFp16RelTol);
  }
}

// H2 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION, default on, =0 rolls
// back): runtime FLOAT32 BATCH_MATMULs at [1,24,512,128] x [1,24,128,512]
// (QK^T), [1,24,512,512] x [1,24,512,128] (PV), and adjoint [1,4,64,32] x
// [1,4,64,32]^T match the scalar reference within C3c's 16-bit bound.
TEST(FluxLoweringGpuTest, Fp16AttentionBatchMatmulMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  // Helper factoring 24 heads from 4 distinct base heads by exact binary
  // scales so the GPU runs all 24 heads while the CPU reference takes ~0.1 s.
  constexpr int32_t kBaseHeads = 4;
  constexpr float kHeadScales[6] = {1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -1.5f};

  // (1) QK^T: [1, 24, 512, 128] x [1, 24, 128, 512].
  {
    constexpr int32_t kHeads = 24;
    constexpr int32_t kM = 512;
    constexpr int32_t kK = 128;
    constexpr int32_t kN = 512;
    BatchMatmulGraph graph(kHeads, kM, kK, kN);
    std::vector<float> base_q(static_cast<size_t>(kBaseHeads) * kM * kK);
    std::vector<float> base_k(static_cast<size_t>(kBaseHeads) * kK * kN);
    for (size_t i = 0; i < base_q.size(); ++i) {
      base_q[i] = 0.0625f * static_cast<float>(static_cast<int>(i % 17) - 8);
    }
    for (size_t i = 0; i < base_k.size(); ++i) {
      base_k[i] =
          0.0625f * static_cast<float>(static_cast<int>((i * 5 + 3) % 17) - 8);
    }
    const std::vector<float> base_out =
        BatchMatmulReference(base_q, base_k, kBaseHeads, kM, kK, kN);
    std::vector<float> q(static_cast<size_t>(kHeads) * kM * kK);
    std::vector<float> k_t(static_cast<size_t>(kHeads) * kK * kN);
    std::vector<float> reference(static_cast<size_t>(kHeads) * kM * kN);
    for (int32_t h = 0; h < kHeads; ++h) {
      const float sl = kHeadScales[(h / kBaseHeads) % 6];
      const float sr = kHeadScales[(h / kBaseHeads + 1) % 6];
      const int32_t bh = h % kBaseHeads;
      for (size_t i = 0; i < static_cast<size_t>(kM) * kK; ++i) {
        q[static_cast<size_t>(h) * kM * kK + i] =
            sl * base_q[static_cast<size_t>(bh) * kM * kK + i];
      }
      for (size_t i = 0; i < static_cast<size_t>(kK) * kN; ++i) {
        k_t[static_cast<size_t>(h) * kK * kN + i] =
            sr * base_k[static_cast<size_t>(bh) * kK * kN + i];
      }
      for (size_t i = 0; i < static_cast<size_t>(kM) * kN; ++i) {
        reference[static_cast<size_t>(h) * kM * kN + i] =
            (sl * sr) * base_out[static_cast<size_t>(bh) * kM * kN + i];
      }
    }

    for (const char* shift : {static_cast<const char*>(nullptr), "0"}) {
      const std::string label =
          std::string("fp16_attn QKt 24x512x128x512 shift=") + Printable(shift);
      SCOPED_TRACE(label);
      ScopedTestEnv attn_env(kFp16Attention, nullptr);
      ScopedTestEnv shift_env(kGemmShift, shift);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {q, k_t}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp16RelTol);
    }
    // Control: switch off runs in FP32/TF32.
    {
      ScopedTestEnv attn_env(kFp16Attention, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {q, k_t}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("fp16_attn=0 QKt 24x512x128x512", actual, reference,
                            kTf32RelTol);
    }
  }

  // (2) PV: [1, 24, 512, 512] x [1, 24, 512, 128] (softmax-like [0, 1] weights
  // in P; larger values in V so the second-operand 2^-k shift is exercised).
  {
    constexpr int32_t kHeads = 24;
    constexpr int32_t kM = 512;
    constexpr int32_t kK = 512;
    constexpr int32_t kN = 128;
    BatchMatmulGraph graph(kHeads, kM, kK, kN);
    std::vector<float> base_p(static_cast<size_t>(kBaseHeads) * kM * kK);
    std::vector<float> base_v(static_cast<size_t>(kBaseHeads) * kK * kN);
    for (int32_t h = 0; h < kBaseHeads; ++h) {
      for (int32_t i = 0; i < kM; ++i) {
        float row_sum = 0.0f;
        const size_t base = (static_cast<size_t>(h) * kM + i) * kK;
        for (int32_t j = 0; j < kK; ++j) {
          const float w =
              static_cast<float>(1 + ((h * 13 + i * 7 + j * 5) % 11));
          base_p[base + j] = w;
          row_sum += w;
        }
        for (int32_t j = 0; j < kK; ++j) {
          base_p[base + j] /= row_sum;
        }
      }
    }
    for (size_t i = 0; i < base_v.size(); ++i) {
      base_v[i] =
          4.0f * static_cast<float>(static_cast<int>((i * 7 + 1) % 33) - 16);
    }
    const std::vector<float> base_out =
        BatchMatmulReference(base_p, base_v, kBaseHeads, kM, kK, kN);
    std::vector<float> p(static_cast<size_t>(kHeads) * kM * kK);
    std::vector<float> v(static_cast<size_t>(kHeads) * kK * kN);
    std::vector<float> reference(static_cast<size_t>(kHeads) * kM * kN);
    for (int32_t h = 0; h < kHeads; ++h) {
      const float sv = kHeadScales[(h / kBaseHeads) % 6];
      const int32_t bh = h % kBaseHeads;
      for (size_t i = 0; i < static_cast<size_t>(kM) * kK; ++i) {
        p[static_cast<size_t>(h) * kM * kK + i] =
            base_p[static_cast<size_t>(bh) * kM * kK + i];
      }
      for (size_t i = 0; i < static_cast<size_t>(kK) * kN; ++i) {
        v[static_cast<size_t>(h) * kK * kN + i] =
            sv * base_v[static_cast<size_t>(bh) * kK * kN + i];
      }
      for (size_t i = 0; i < static_cast<size_t>(kM) * kN; ++i) {
        reference[static_cast<size_t>(h) * kM * kN + i] =
            sv * base_out[static_cast<size_t>(bh) * kM * kN + i];
      }
    }

    ScopedTestEnv attn_env(kFp16Attention, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {p, v}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp16_attn PV 24x512x512x128", actual, reference,
                          kFp16RelTol);
  }

  // (3) Adjoint flag check: adj_y=true on [1, 4, 64, 32] x [1, 4, 64, 32]^T.
  {
    BatchMatmulGraph graph(/*heads=*/4, /*m=*/64, /*k=*/32, /*n=*/64,
                           /*adj_x=*/false, /*adj_y=*/true);
    std::vector<float> a(4 * 64 * 32);
    std::vector<float> b(4 * 64 * 32);
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = 0.125f * static_cast<float>(static_cast<int>(i % 17) - 8);
      b[i] =
          0.125f * static_cast<float>(static_cast<int>((i * 5 + 1) % 17) - 8);
    }
    const std::vector<float> reference = graph.Reference(a, b);
    ScopedTestEnv attn_env(kFp16Attention, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {a, b}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp16_attn adj_y 4x64x32x64", actual, reference,
                          kFp16RelTol);
  }
}

// N12 (AC C12): LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS=1 emulates
// XNNPack per-row dynamic int8 input quantization for blockwise INT4 and
// per-channel INT8 FCs, including an outlier row of 1e4 among 0.02 values.
TEST(FluxLoweringGpuTest, HybridInputsMatchScalarReferenceIncludingOutlierRow) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  constexpr int32_t kTokens = 16;
  constexpr int32_t kRows = 128;
  constexpr int32_t kColumns = 256;

  // Construct inputs with normal rows, an all-zero row, an all-positive row,
  // an all-negative row, and an outlier row (one 1e4 among 0.02 values).
  std::vector<float> input(static_cast<size_t>(kTokens) * kColumns, 0.0f);
  for (int32_t m = 0; m < kTokens; ++m) {
    float* row = input.data() + static_cast<size_t>(m) * kColumns;
    if (m == 0) {
      // All-zero row.
    } else if (m == 1) {
      // Outlier row: 1e4 at index 13, 0.02 elsewhere.
      std::fill(row, row + kColumns, 0.02f);
      row[13] = 1.0e4f;
    } else if (m == 2) {
      // All-positive row.
      for (int32_t k = 0; k < kColumns; ++k) {
        row[k] = 0.05f * static_cast<float>(1 + (k % 19));
      }
    } else if (m == 3) {
      // All-negative row.
      for (int32_t k = 0; k < kColumns; ++k) {
        row[k] = -0.05f * static_cast<float>(1 + (k % 19));
      }
    } else {
      for (int32_t k = 0; k < kColumns; ++k) {
        row[k] = 0.0625f *
                 static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
      }
    }
  }

  // (1) Blockwise INT4 FC (block 32 and block 128) with HYBRID_INPUTS=1.
  for (int32_t block : {32, 128}) {
    const std::string label =
        "hybrid_int4_fc 16x128x256 b" + std::to_string(block);
    SCOPED_TRACE(label);
    BlockwiseFullyConnectedGraph graph(kTokens, kRows, kColumns, block,
                                       /*with_bias=*/true);
    const std::vector<float> hybrid_ref = graph.HybridReference(input);
    ScopedTestEnv hybrid_env(kHybridInputs, "1");
    ASSERT_TRUE(graph.Supported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, hybrid_ref.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference(label, actual, hybrid_ref, kFp16RelTol);
  }

  // (2) INT8 per-channel FC with HYBRID_INPUTS=0 (float) and HYBRID_INPUTS=1.
  {
    Int8PerChannelFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                            /*with_bias=*/true);
    const std::vector<float> float_ref = graph.Reference(input);
    const std::vector<float> hybrid_ref = graph.HybridReference(input);
    {
      SCOPED_TRACE("int8_fc_float 16x128x256");
      ScopedTestEnv hybrid_env(kHybridInputs, "0");
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, float_ref.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int8_fc_float 16x128x256", actual, float_ref,
                            kTf32RelTol);
    }
    {
      SCOPED_TRACE("hybrid_int8_fc 16x128x256");
      ScopedTestEnv hybrid_env(kHybridInputs, "1");
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, hybrid_ref.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("hybrid_int8_fc 16x128x256", actual, hybrid_ref,
                            kFp16RelTol);
    }
  }
}

// H3 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS, default on, =0 rolls
// back): folded FLOAT32 constant INT8 per-channel FC matches exact scalar
// reference (default on, =0 rollback, and composition with HYBRID_INPUTS=1).
TEST(FluxLoweringGpuTest, FoldInt8WeightsMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  constexpr int32_t kTokens = 16;
  constexpr int32_t kRows = 256;
  constexpr int32_t kColumns = 256;
  Int8PerChannelFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                          /*with_bias=*/true);
  std::vector<float> input(static_cast<size_t>(kTokens) * kColumns);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = 0.0625f * static_cast<float>(static_cast<int>((i * 29 + 5) % 19) -
                                            9);
  }
  const std::vector<float> float_ref = graph.Reference(input);
  const std::vector<float> hybrid_ref = graph.HybridReference(input);

  for (const char* fold_val : {static_cast<const char*>(nullptr), "0"}) {
    const std::string label =
        std::string("fold_int8_fc float fold=") + Printable(fold_val);
    SCOPED_TRACE(label);
    ScopedTestEnv fold_env(kFoldInt8Weights, fold_val);
    ScopedTestEnv hybrid_env(kHybridInputs, "0");
    ASSERT_TRUE(graph.Supported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, float_ref.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference(label, actual, float_ref, kTf32RelTol);
  }
  {
    SCOPED_TRACE("fold_int8_fc hybrid");
    ScopedTestEnv fold_env(kFoldInt8Weights, nullptr);
    ScopedTestEnv hybrid_env(kHybridInputs, "1");
    ASSERT_TRUE(graph.Supported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, hybrid_ref.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fold_int8_fc hybrid 16x256x256", actual, hybrid_ref,
                          kFp16RelTol);
  }
}

// N14 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ, default on, =0 rolls back):
// fused QUANTIZE(FP8) -> DEQUANTIZE -> FC(FP8 const) at [3072, 3072] x 1536
// rows (per-tensor and per-channel) plus small clamping/tie edge cases,
// dumping detailed engine-info JSON to verify FP8 kernel fusion on device.
TEST(FluxLoweringGpuTest, Fp8QdqStaticFullyConnectedMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
  ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;
  constexpr int32_t kBaseRows = 8;
  std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
  for (int32_t m = 0; m < kBaseRows; ++m) {
    for (int32_t k = 0; k < kColumns; ++k) {
      base_input[static_cast<size_t>(m) * kColumns + k] =
          0.125f *
          static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
    }
  }
  const std::vector<float> full_input =
      Fp8QdqFullyConnectedGraph::RepeatBaseRows(base_input, kBaseRows, kTokens,
                                                kColumns);
  for (bool per_channel : {false, true}) {
    const std::string label =
        std::string("fp8_qdq_3072x3072x1536 ") +
        (per_channel ? "per_channel" : "per_tensor");
    SCOPED_TRACE(label);
    Fp8QdqFullyConnectedGraph graph(kTokens, kRows, kColumns, per_channel);
    ASSERT_TRUE(graph.AllOpsSupported());
    const std::vector<float> reference =
        graph.ReferenceRepeatedBaseRows(base_input, kBaseRows);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {full_input}, reference.size(), &actual,
                   label.c_str());
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference(label, actual, reference, kFp16RelTol);
  }

  // Biased small shape exercising saturation clamp (> 448 * scale) and
  // round-to-nearest-even ties.
  {
    constexpr int32_t kSmallTokens = 8;
    constexpr int32_t kSmallRows = 32;
    constexpr int32_t kSmallCols = 64;
    Fp8QdqFullyConnectedGraph graph(kSmallTokens, kSmallRows, kSmallCols,
                                    /*per_channel=*/true, /*act_scale=*/0.25f,
                                    /*with_bias=*/true);
    std::vector<float> input(static_cast<size_t>(kSmallTokens) * kSmallCols,
                             0.0f);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = 0.0625f * static_cast<float>(static_cast<int>(i % 23) - 11);
    }
    input[0] = 0.265625f;   // 1.0625 -> ties to even 1.0
    input[1] = 0.2734375f;  // 1.09375 -> 1.125
    input[2] = 300.0f;      // clamps to 448 * 0.25 = 112.0
    input[3] = -300.0f;     // clamps to -112.0
    input[4] = 90000.0f;    // > FP16 max (65504): saturates to +112, never NaN
    input[5] = -90000.0f;   // < -FP16 max: saturates to -112, never NaN
    const std::vector<float> reference = graph.Reference(input);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp8_qdq_small_bias_clamp", actual, reference,
                          kFp16RelTol);
  }

  // High-magnitude (~90k, above FP16 max 65504) text-stream activation scale
  // (act_scale = 250, so 90000 / 250 = 360 <= 448 stays finite in E4M3FN):
  // verifies IQuantize takes kFLOAT directly without a pre-quantize FP16 cast.
  {
    constexpr int32_t kSmallTokens = 8;
    constexpr int32_t kSmallRows = 32;
    constexpr int32_t kSmallCols = 64;
    Fp8QdqFullyConnectedGraph graph(kSmallTokens, kSmallRows, kSmallCols,
                                    /*per_channel=*/true, /*act_scale=*/250.0f,
                                    /*with_bias=*/true);
    std::vector<float> input(static_cast<size_t>(kSmallTokens) * kSmallCols,
                             0.0f);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = 25.0f * static_cast<float>(static_cast<int>(i % 23) - 11);
    }
    input[0] = 90000.0f;
    input[1] = -90000.0f;
    input[kSmallCols] = 120000.0f;
    input[kSmallCols + 1] = -120000.0f;
    const std::vector<float> reference = graph.Reference(input);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp8_qdq_90k_high_scale", actual, reference,
                          kFp16RelTol);
  }
}

// LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED (candidate): three
// [3072, 3072] FP8 products on one QUANTIZE -> DEQUANTIZE pair over
// [1, 1536, 3072] match the scalar FP8 reference of each product without the
// switch (the pair as layers, the products on the FP16 path), with one
// quantize for the pair (1) and with one per product (2). The engine
// information of each is printed: it tells which of them TensorRT-RTX runs as
// FP8 kernels.
TEST(FluxLoweringGpuTest, SharedFp8QdqProductsMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
  ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;
  constexpr int32_t kBaseRows = 8;
  std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
  for (int32_t m = 0; m < kBaseRows; ++m) {
    for (int32_t k = 0; k < kColumns; ++k) {
      base_input[static_cast<size_t>(m) * kColumns + k] =
          0.125f *
          static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
    }
  }
  const std::vector<float> full_input =
      Fp8QdqFullyConnectedGraph::RepeatBaseRows(base_input, kBaseRows, kTokens,
                                                kColumns);
  SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns);
  ASSERT_TRUE(graph.AllOpsSupported());
  const std::vector<float> reference =
      graph.ReferenceRepeatedBaseRows(base_input, kBaseRows);

  // Values the quantize saturates (above 448 * 0.25 = 112, and above the
  // largest FP16 value) and ties it rounds to even, over a small graph.
  constexpr int32_t kSmallTokens = 8;
  constexpr int32_t kSmallRows = 32;
  constexpr int32_t kSmallColumns = 64;
  SharedFp8QdqProductsGraph small(kSmallTokens, kSmallRows, kSmallColumns);
  std::vector<float> small_input(
      static_cast<size_t>(kSmallTokens) * kSmallColumns, 0.0f);
  for (size_t i = 0; i < small_input.size(); ++i) {
    small_input[i] =
        0.0625f * static_cast<float>(static_cast<int>(i % 23) - 11);
  }
  small_input[0] = 0.265625f;   // 1.0625 -> ties to even 1.0
  small_input[1] = 0.2734375f;  // 1.09375 -> 1.125
  small_input[2] = 300.0f;      // clamps to 112.0
  small_input[3] = -300.0f;     // clamps to -112.0
  small_input[4] = 90000.0f;    // above FP16 max: saturates, never NaN
  small_input[5] = -90000.0f;
  const std::vector<float> small_reference =
      small.ReferenceRepeatedBaseRows(small_input, kSmallTokens);

  for (const char* shared : {static_cast<const char*>(nullptr), "1", "2"}) {
    const std::string label =
        std::string("shared_fp8_qdq 3x3072x3072x1536 shared=") +
        (shared == nullptr ? "unset" : shared);
    SCOPED_TRACE(label);
    ScopedTestEnv shared_env(kFp8QdqShared, shared);
    {
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {full_input}, reference.size(), &actual,
                     label.c_str());
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp16RelTol);
    }
    if (shared == nullptr) {
      // Without the switch the products are on the FP16 path, which the
      // values above its range are not for.
      continue;
    }
    auto built = small.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {small_input}, small_reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference(label + " small_clamp", actual, small_reference,
                          kFp16RelTol);
  }
}

// LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS (candidate, 1 and 2):
// per-row dynamic E4M3FN activation quantization on direct FP8 constant FCs
// (single [3072, 3072] x 1536, four shared-input [3072, 3072] x 1536, and
// edge-case rows: zero row, tiny row hitting 1e-12 floor, rows differing by
// 1e6 checked individually per row, and +/-90k..120k outlier rows).
TEST(FluxLoweringGpuTest, Fp8DynamicInputsMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;
  constexpr int32_t kBaseRows = 8;
  std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
  for (int32_t m = 0; m < kBaseRows; ++m) {
    // Vary row scale by orders of magnitude across rows.
    const float row_mag = (m % 2 == 0) ? 0.125f : 125.0f;
    for (int32_t k = 0; k < kColumns; ++k) {
      base_input[static_cast<size_t>(m) * kColumns + k] =
          row_mag *
          static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
    }
  }
  const std::vector<float> full_input =
      Fp8QdqFullyConnectedGraph::RepeatBaseRows(base_input, kBaseRows, kTokens,
                                                kColumns);

  // Single [3072, 3072] per-channel FC.
  {
    DirectFp8FullyConnectedGraph graph(kTokens, kRows, kColumns,
                                       /*per_channel=*/true);
    ASSERT_TRUE(graph.Supported());
    const std::vector<float> reference =
        graph.DynamicReferenceRepeatedBaseRows(base_input, kBaseRows);
    for (const char* mode : {static_cast<const char*>(nullptr), "1", "2"}) {
      const std::string label =
          std::string("fp8_dyn_1x3072x3072x1536 mode=") + Printable(mode);
      SCOPED_TRACE(label);
      ScopedTestEnv dyn_env(kFp8DynamicInputs, mode);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {full_input}, reference.size(), &actual,
                     label.c_str());
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp16RelTol);
    }
  }

  // Four [3072, 3072] per-channel FCs sharing one [1, 1536, 3072] input.
  {
    SharedDirectFp8ProductsGraph graph(kTokens, kRows, kColumns, /*products=*/4,
                                       /*per_channel=*/true);
    ASSERT_TRUE(graph.AllOpsSupported());
    const std::vector<float> reference =
        graph.DynamicReferenceRepeatedBaseRows(base_input, kBaseRows);
    for (const char* mode : {static_cast<const char*>(nullptr), "1", "2"}) {
      const std::string label =
          std::string("fp8_dyn_4x3072x3072x1536 mode=") + Printable(mode);
      SCOPED_TRACE(label);
      ScopedTestEnv dyn_env(kFp8DynamicInputs, mode);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {full_input}, reference.size(), &actual,
                     label.c_str());
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp16RelTol);
    }
  }

  // Edge-case rows checked individually per row: zero row, tiny row hitting
  // the 1e-12 floor, rows differing in magnitude by 1e6 (1e-3 vs 1e3), and
  // rows with a single large outlier (> FP16 max 65504).
  constexpr int32_t kEdgeRows = 8;
  constexpr int32_t kSmallOut = 32;
  constexpr int32_t kSmallCols = 64;
  std::vector<float> edge_input(static_cast<size_t>(kEdgeRows) * kSmallCols,
                                0.0f);
  auto set_row = [&](int32_t r, float scale) {
    for (int32_t k = 0; k < kSmallCols; ++k) {
      edge_input[static_cast<size_t>(r) * kSmallCols + k] =
          scale * static_cast<float>(((r * 13 + k * 7) % 19) - 9);
    }
  };
  // Row 0: all zeros.
  set_row(1, 1e-14f);  // hits 1e-12 min scale clamp
  set_row(2, 1e-3f);   // small magnitude (1e6x smaller than row 3)
  set_row(3, 1e3f);    // large magnitude (1e6x larger than row 2)
  set_row(4, 1.0f);
  edge_input[4 * kSmallCols + 3] = 90000.0f;  // single large positive outlier
  set_row(5, 1.0f);
  edge_input[5 * kSmallCols + 7] = -120000.0f;  // single large negative outlier
  set_row(6, 0.25f);
  set_row(7, 4.0f);

  for (const bool with_bias : {false, true}) {
    DirectFp8FullyConnectedGraph graph(kEdgeRows, kSmallOut, kSmallCols,
                                       /*per_channel=*/true, with_bias);
    const std::vector<float> reference = graph.DynamicReference(edge_input);
    for (const char* mode : {"1", "2"}) {
      const std::string prefix = std::string("fp8_dyn_edge bias=") +
                                 (with_bias ? "1" : "0") + " mode=" + mode;
      SCOPED_TRACE(prefix);
      ScopedTestEnv dyn_env(kFp8DynamicInputs, mode);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {edge_input}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      for (int32_t r = 0; r < kEdgeRows; ++r) {
        const size_t offset = static_cast<size_t>(r) * kSmallOut;
        const std::vector<float> actual_row(
            actual.begin() + offset, actual.begin() + offset + kSmallOut);
        const std::vector<float> ref_row(
            reference.begin() + offset, reference.begin() + offset + kSmallOut);
        if (r == 0 && !with_bias) {
          for (int32_t o = 0; o < kSmallOut; ++o) {
            EXPECT_TRUE(std::isfinite(actual_row[o]));
            EXPECT_NEAR(actual_row[o], 0.0f, 1e-6f) << prefix << " row 0";
          }
        } else {
          CheckAgainstReference(prefix + " row=" + std::to_string(r),
                                actual_row, ref_row, kFp16RelTol);
        }
      }
    }
  }
}

// W5-int8 (LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS=1|2): per-token
// dynamic INT8 x per-row INT8 products match the scalar integer reference
// across FP16-dequant, direct FP8, and shared static Q/DQ graphs (dumping
// engine info), plus zero-row, 1e6 dynamic-range, and +/-90k..120k outlier
// rows at 256x256 (with and without bias).
TEST(FluxLoweringGpuTest, Int8ProductsMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;
  constexpr int32_t kBaseRows = 8;
  std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
  for (int32_t m = 0; m < kBaseRows; ++m) {
    const float row_mag = (m % 2 == 0) ? 0.125f : 125.0f;
    for (int32_t k = 0; k < kColumns; ++k) {
      base_input[static_cast<size_t>(m) * kColumns + k] =
          row_mag *
          static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
    }
  }
  const std::vector<float> full_input =
      Fp8QdqFullyConnectedGraph::RepeatBaseRows(base_input, kBaseRows, kTokens,
                                                kColumns);

  // FP16-dequantize weights, direct FP8 per-channel weights, and 3-shared
  // static Q/DQ products (bypassed pair).
  {
    ScopedTestEnv int8_env(kInt8Products, "1");
    {
      Float16DequantizeFullyConnectedGraph graph(kTokens, kRows, kColumns);
      const std::vector<float> ref =
          graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {full_input}, ref.size(), &actual,
                     "int8_prod_fp16_3072x3072x1536");
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int8_prod_fp16_3072x3072x1536", actual, ref,
                            kFp16RelTol);
    }
    {
      DirectFp8FullyConnectedGraph graph(kTokens, kRows, kColumns,
                                         /*per_channel=*/true);
      const std::vector<float> ref =
          graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {full_input}, ref.size(), &actual,
                     "int8_prod_fp8_3072x3072x1536");
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int8_prod_fp8_3072x3072x1536", actual, ref,
                            kFp16RelTol);
    }
  }
  {
    ScopedTestEnv int8_env(kInt8Products, "2");
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns);
    const std::vector<float> ref =
        graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {full_input}, ref.size(), &actual,
                   "int8_prod_shared_qdq_3x3072x3072x1536");
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("int8_prod_shared_qdq_3x3072x3072x1536", actual, ref,
                          kFp16RelTol);
  }

  // Edge-case rows at 256 x 256 (exactly 2^16 weight elements), checked row by
  // row: zero row, tiny 1e-14 row, 1e-3 vs 1e3 (1e6 ratio), and +/-90k..120k
  // outliers, with and without bias.
  constexpr int32_t kEdgeRows = 8;
  constexpr int32_t kEdgeDim = 256;
  std::vector<float> edge_input(static_cast<size_t>(kEdgeRows) * kEdgeDim,
                                0.0f);
  auto set_row = [&](int32_t r, float scale) {
    for (int32_t k = 0; k < kEdgeDim; ++k) {
      edge_input[static_cast<size_t>(r) * kEdgeDim + k] =
          scale * static_cast<float>(((r * 13 + k * 7) % 19) - 9);
    }
  };
  set_row(1, 1e-14f);
  set_row(2, 1e-3f);
  set_row(3, 1e3f);
  set_row(4, 1.0f);
  edge_input[4 * kEdgeDim + 3] = 90000.0f;
  set_row(5, 1.0f);
  edge_input[5 * kEdgeDim + 7] = -120000.0f;
  set_row(6, 0.25f);
  set_row(7, 4.0f);

  ScopedTestEnv int8_env(kInt8Products, "1");
  for (const bool with_bias : {false, true}) {
    DirectFp8FullyConnectedGraph graph(kEdgeRows, kEdgeDim, kEdgeDim,
                                       /*per_channel=*/true, with_bias);
    const std::vector<float> ref = graph.Int8RequantizedReference(edge_input);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {edge_input}, ref.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    for (int32_t r = 0; r < kEdgeRows; ++r) {
      const size_t offset = static_cast<size_t>(r) * kEdgeDim;
      const std::vector<float> actual_row(actual.begin() + offset,
                                          actual.begin() + offset + kEdgeDim);
      const std::vector<float> ref_row(ref.begin() + offset,
                                       ref.begin() + offset + kEdgeDim);
      if ((r == 0 || r == 1) && !with_bias) {
        // Row 0 is all zeros and row 1 (magnitude <= 9e-14) is below the 1e-12
        // scale floor, so INT8 activation quantization produces exact zeros
        // with zero reference; assert exact zeros directly instead of calling
        // CheckAgainstReference's non-zero reference guard.
        size_t non_finite = 0;
        float max_abs_ref = 0.0f;
        float max_abs_err = 0.0f;
        for (int32_t o = 0; o < kEdgeDim; ++o) {
          max_abs_ref = std::max(max_abs_ref, std::fabs(ref_row[o]));
          if (!std::isfinite(actual_row[o])) {
            ++non_finite;
            continue;
          }
          max_abs_err =
              std::max(max_abs_err, std::fabs(actual_row[o] - ref_row[o]));
        }
        std::printf(
            "FLUX_GPU_CHECK case=\"int8_prod_edge bias=0 row=%d\" "
            "max_abs_ref=%.6g max_abs_err=%.6g non_finite=%zu\n",
            r, max_abs_ref, max_abs_err, non_finite);
        std::fflush(stdout);
        EXPECT_EQ(non_finite, 0u) << "row=" << r;
        EXPECT_EQ(max_abs_ref, 0.0f) << "row=" << r;
        EXPECT_EQ(max_abs_err, 0.0f) << "row=" << r;
      } else {
        CheckAgainstReference(std::string("int8_prod_edge bias=") +
                                  (with_bias ? "1" : "0") +
                                  " row=" + std::to_string(r),
                              actual_row, ref_row, kFp16RelTol);
      }
    }
  }
}

// Probe INT8_PRODUCTS=4 (both dequantizes kHALF with 2^-4 folded into the
// activation dequantize scale and Cast(kFLOAT)(y) * (a * 2^4)): verifies
// finite outputs and agreement with the scalar INT8 reference on standard
// shapes and a K=9216 large-sum correlated input whose unshifted dot product
// exceeds the FP16 maximum (65504).
TEST(FluxLoweringGpuTest, Int8ProductsHalfDequantProbeMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv int8_env(kInt8Products, "4");
  ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");

  // (1) Standard 3072 x 3072 x 1536 FP16-dequantize and direct FP8 shapes.
  {
    constexpr int32_t kTokens = 1536;
    constexpr int32_t kRows = 3072;
    constexpr int32_t kColumns = 3072;
    constexpr int32_t kBaseRows = 8;
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      const float row_mag = (m % 2 == 0) ? 0.125f : 125.0f;
      for (int32_t k = 0; k < kColumns; ++k) {
        base_input[static_cast<size_t>(m) * kColumns + k] =
            row_mag *
            static_cast<float>(((m * 29 + k * 5 + (k / 17) * 3) % 17) - 8);
      }
    }
    const std::vector<float> full_input =
        Fp8QdqFullyConnectedGraph::RepeatBaseRows(base_input, kBaseRows,
                                                  kTokens, kColumns);
    {
      Float16DequantizeFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                                 /*with_bias=*/true);
      const std::vector<float> ref =
          graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {full_input}, ref.size(), &actual,
                     "int8_half_fp16_3072x3072x1536");
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int8_half_fp16_3072x3072x1536", actual, ref,
                            kFp16RelTol);
    }
    {
      DirectFp8FullyConnectedGraph graph(kTokens, kRows, kColumns,
                                         /*per_channel=*/true,
                                         /*with_bias=*/true);
      const std::vector<float> ref =
          graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {full_input}, ref.size(), &actual,
                     "int8_half_fp8_3072x3072x1536");
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference("int8_half_fp8_3072x3072x1536", actual, ref,
                            kFp16RelTol);
    }
  }

  // (2) Large-sum K=9216 stress: inputs correlated with the signs of row 0
  // weights so sum_k x_q[k] * w[0, k] exceeds 1e5 (> 65504 unshifted), while
  // the 2^-4 shift keeps the kHALF product finite (~7.3e3) and unshifts back
  // to FP32 cleanly even with large row scales.
  {
    constexpr int32_t kTokens = 64;
    constexpr int32_t kRows = 3072;
    constexpr int32_t kColumns = 9216;
    constexpr int32_t kBaseRows = 4;
    std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kColumns);
    for (int32_t m = 0; m < kBaseRows; ++m) {
      const float row_mag = (m == 0)   ? 1.0f
                            : (m == 1) ? 100.0f
                            : (m == 2) ? 0.01f
                                       : 1000.0f;
      for (int32_t k = 0; k < kColumns; ++k) {
        const float sign = ((k % 41) >= 20) ? 1.0f : -1.0f;
        base_input[static_cast<size_t>(m) * kColumns + k] =
            row_mag * sign * (m == 3 ? -1.0f : 1.0f);
      }
    }
    const std::vector<float> full_input =
        Fp8QdqFullyConnectedGraph::RepeatBaseRows(base_input, kBaseRows,
                                                  kTokens, kColumns);
    Float16DequantizeFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                               /*with_bias=*/true);
    const std::vector<float> ref =
        graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {full_input}, ref.size(), &actual,
                   "int8_half_large_sum_3072x9216x64");
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("int8_half_large_sum_3072x9216x64", actual, ref,
                          kFp16RelTol);
  }
}

TEST(FluxLoweringGpuTest, NarrowProductsMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  constexpr int32_t kTokens = 64;
  constexpr int32_t kBaseRows = 8;
  constexpr int32_t kRows = 256;
  constexpr int32_t kCols = 512;
  std::vector<float> base_input(static_cast<size_t>(kBaseRows) * kCols);
  for (size_t i = 0; i < base_input.size(); ++i) {
    base_input[i] =
        0.125f * static_cast<float>(static_cast<int>((i * 11 + 3) % 19) - 9);
  }
  std::vector<float> input(static_cast<size_t>(kTokens) * kCols);
  for (int32_t m = 0; m < kTokens; ++m) {
    const int32_t src = m % kBaseRows;
    std::copy_n(base_input.data() + static_cast<size_t>(src) * kCols, kCols,
                input.data() + static_cast<size_t>(m) * kCols);
  }

  // (1) Narrow FLOAT16-dequantize FC (256 x 512) under int8 and fp8.
  {
    Float16DequantizeFullyConnectedGraph graph(kTokens, kRows, kCols,
                                               /*with_bias=*/true);
    const std::vector<float> ref_int8 =
        graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
    const std::vector<float> ref_fp8 =
        graph.Fp8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << mode << ": " << built.Error().Message();
      std::vector<float> actual;
      const std::string label = std::string("narrow_prod fp16 ") + mode;
      RunFloatEngine(*built, {input}, ref_int8.size(), &actual, label.c_str());
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual,
                            std::string(mode) == "int8" ? ref_int8 : ref_fp8,
                            kFp16RelTol);
    }
  }

  // (2) Narrow direct FP8 FC (256 x 512, per-channel) under int8 and fp8.
  {
    DirectFp8FullyConnectedGraph graph(kTokens, kRows, kCols,
                                       /*per_channel=*/true,
                                       /*with_bias=*/true);
    const std::vector<float> ref_int8 =
        graph.Int8RequantizedReferenceRepeatedBaseRows(base_input, kBaseRows);
    const std::vector<float> ref_fp8 =
        graph.DynamicReferenceRepeatedBaseRows(base_input, kBaseRows);
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << mode << ": " << built.Error().Message();
      std::vector<float> actual;
      const std::string label = std::string("narrow_prod direct_fp8 ") + mode;
      RunFloatEngine(*built, {input}, ref_int8.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual,
                            std::string(mode) == "int8" ? ref_int8 : ref_fp8,
                            kFp16RelTol);
    }
  }

  // (3) Private static FP8 Q/DQ narrow FC (256 x 512): static pair bypassed.
  {
    Fp8QdqFullyConnectedGraph graph(kTokens, kRows, kCols,
                                    /*per_channel=*/false, /*act_scale=*/0.25f,
                                    /*with_bias=*/true);
    const std::vector<float> ref_int8 = graph.Int8RequantizedReference(input);
    const std::vector<float> ref_fp8 = graph.DynamicFp8BypassReference(input);
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << mode << ": " << built.Error().Message();
      std::vector<float> actual;
      const std::string label = std::string("narrow_prod static_qdq ") + mode;
      RunFloatEngine(*built, {input}, ref_int8.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual,
                            std::string(mode) == "int8" ? ref_int8 : ref_fp8,
                            kFp16RelTol);
    }
  }
}

// H4 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV, default on, =0 rolls back):
// default FP16 convolution matches scalar reference within 16-bit tolerance
// while FP16_CONV=0 rolls back to FP32/TF32 precision (kTf32RelTol).
TEST(FluxLoweringGpuTest, Fp16ConvMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  constexpr int32_t kSize = 32;
  constexpr int32_t kInChannels = 32;
  constexpr int32_t kOutChannels = 512;
  ConvolutionGraph graph(kSize, kInChannels, kOutChannels);
  std::vector<float> input(static_cast<size_t>(kSize) * kSize * kInChannels);
  for (int32_t h = 0; h < kSize; ++h) {
    for (int32_t w = 0; w < kSize; ++w) {
      for (int32_t c = 0; c < kInChannels; ++c) {
        input[(static_cast<size_t>(h) * kSize + w) * kInChannels + c] =
            0.0625f * static_cast<float>(((h * 37 + w * 19 + c * 7) % 33) - 16);
      }
    }
  }
  const std::vector<float> reference = graph.ConvReference(input);

  {
    SCOPED_TRACE("fp16_conv=0 32x32x32->512");
    ScopedTestEnv conv_env(kFp16Conv, "0");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp16_conv=0 32x32x32->512", actual, reference,
                          kTf32RelTol);
  }
  {
    SCOPED_TRACE("fp16_conv=<unset> 32x32x32->512");
    ScopedTestEnv conv_env(kFp16Conv, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("fp16_conv=<unset> 32x32x32->512", actual, reference,
                          kFp16RelTol);
  }
}

// M1: EMBEDDING_LOOKUP as TensorRT layers matches the scalar reference for a
// FLOAT32 table, an INT8 table with one scale and an INT8 table with a scale
// per row (negative ones, and one that is 0): ids at both ends of the table
// and repeated, and ids outside it, whose rows are zeros. With FP32
// activations float(q) * scale is one FP32 multiply, as in the reference: the
// gate is 1e-6 and the check reports whether the result is the same bit for
// bit.
TEST(FluxLoweringGpuTest, EmbeddingLookupMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  constexpr float kOneMultiplyRelTol = 1e-6f;
  struct Case {
    const char* name;
    int32_t rows;
    int32_t columns;
  };
  const Case cases[] = {
      {"64x16", 64, 16},
      {"5x7", 5, 7},
      // The shape of a text encoder's token embedding, with fewer rows.
      {"4096x2560", 4096, 2560},
  };
  constexpr int32_t kIds = 16;
  constexpr int32_t kZeroScaleRow = 2;
  for (const Case& c : cases) {
    // Both ends, repeats, the row whose scale is 0, a negative scale (row 3).
    const std::vector<int32_t> in_range = {
        0, c.rows - 1, 3, 3,          0, c.rows - 1, kZeroScaleRow,
        1, c.rows / 2, 4, c.rows - 2, 1, c.rows / 2, 0,
        3, c.rows - 1};
    // Ids outside the table between ids inside it.
    const std::vector<int32_t> out_of_range = {
        -1,
        c.rows,
        std::numeric_limits<int32_t>::max(),
        std::numeric_limits<int32_t>::min(),
        0,
        c.rows - 1,
        -c.rows,
        c.rows + 1,
        3,
        -2,
        c.rows * 2,
        1,
        kZeroScaleRow,
        -1,
        c.rows,
        c.rows - 1};
    ASSERT_EQ(in_range.size(), static_cast<size_t>(kIds));
    ASSERT_EQ(out_of_range.size(), static_cast<size_t>(kIds));
    for (const EmbeddingTableKind kind :
         {EmbeddingTableKind::kFloat32, EmbeddingTableKind::kInt8PerTensor,
          EmbeddingTableKind::kInt8PerRow}) {
      EmbeddingLookupVariant variant;
      if (kind == EmbeddingTableKind::kInt8PerRow) {
        variant.zero_scale_row = kZeroScaleRow;
      }
      EmbeddingLookupGraph graph(kIds, c.rows, c.columns, kind, variant);
      for (const char* activations : kActivationModes) {
        ScopedTestEnv activation_mode(kActivations, activations);
        ASSERT_TRUE(graph.Supported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        const bool fp32 = IsFp32ActivationModeUnderDiffusion(activations);
        for (const bool outside : {false, true}) {
          const std::vector<int32_t>& ids = outside ? out_of_range : in_range;
          const std::string label =
              std::string("embedding_lookup ") + c.name + " " +
              EmbeddingTableKindName(kind) +
              (outside ? " ids=out_of_range" : " ids=in_range") +
              " act=" + Printable(activations);
          SCOPED_TRACE(label);
          const std::vector<float> reference = graph.Reference(ids);
          std::vector<float> actual;
          RunInt32Engine(*built, ids, reference.size(), &actual);
          ASSERT_FALSE(HasFatalFailure());
          CheckAgainstReference(label, actual, reference,
                                fp32 ? kOneMultiplyRelTol : kFp16RelTol);
          size_t different_bits = 0;
          size_t non_zero_outside = 0;
          for (size_t i = 0; i < reference.size(); ++i) {
            if (std::memcmp(&actual[i], &reference[i], sizeof(float)) != 0) {
              ++different_bits;
            }
            const int32_t id = ids[i / static_cast<size_t>(c.columns)];
            if ((id < 0 || id >= c.rows) && actual[i] != 0.0f) {
              ++non_zero_outside;
            }
          }
          std::printf(
              "FLUX_GPU_CHECK case=\"%s\" report_only=1 "
              "bit_identical=%d different_bits=%zu of %zu\n",
              label.c_str(), different_bits == 0 ? 1 : 0, different_bits,
              reference.size());
          std::fflush(stdout);
          // A row of zeros for an id outside the table, in every mode.
          EXPECT_EQ(non_zero_outside, 0u);
        }
      }
    }
  }
}

// `count` values of mean 0 and variance 1, the same on every run: sums of
// twelve uniform values, so none is beyond 6 in magnitude.
std::vector<float> PseudoNormal(size_t count, uint32_t seed) {
  std::vector<float> out(count);
  uint32_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    float sum = 0.0f;
    for (int k = 0; k < 12; ++k) {
      state = state * 1664525u + 1013904223u;
      sum += static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    }
    out[i] = sum - 6.0f;
  }
  return out;
}

// The PSNR of `actual` against `reference` in dB, over the range of the
// reference; 999 for an exact match.
double PsnrDb(const std::vector<float>& actual,
              const std::vector<float>& reference) {
  double low = reference[0];
  double high = reference[0];
  double squares = 0.0;
  for (size_t i = 0; i < reference.size(); ++i) {
    low = std::min(low, static_cast<double>(reference[i]));
    high = std::max(high, static_cast<double>(reference[i]));
    const double error =
        static_cast<double>(actual[i]) - static_cast<double>(reference[i]);
    squares += error * error;
  }
  if (squares == 0.0) {
    return 999.0;
  }
  const double mse = squares / static_cast<double>(reference.size());
  return 10.0 * std::log10((high - low) * (high - low) / mse);
}

// W1a (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=1): the residual block of
// an image decoder, group norm op by op, against its double-precision
// reference with the variable unset and set. The values between the
// convolutions are FP16 when it is set; the statistics of the norm are FP32
// in both, which the inputs here are chosen to show: group means of 100 and
// 1000 standard deviations, values whose squares overflow FP16, and a group
// of one value (variance 0). Gates, both ways: 3e-2 of the largest reference
// magnitude, a PSNR of 50 dB over the range of the reference, no value that
// is not finite. The engine's output is FLOAT32 in every case (RunEngine).
//
// W1b (LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS=1): the same blocks, and
// one that moves the halves of the image with SLICE and CONCATENATION, with
// twins alone and with both variables, under the same gates. Twins alone
// change the layout the values between convolutions are held in and nothing
// of the arithmetic: that result is also compared with the result of the
// engine built with neither variable, to 2e-3 of the largest reference
// magnitude, and the check reports whether the two are the same bit for bit.
TEST(FluxLoweringGpuTest, Fp16IslandsResnetBlockMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  constexpr int32_t kSize = 32;
  constexpr int32_t kChannels = 128;
  constexpr int32_t kGroups = 32;
  // The norm reads the input of the graph and nothing is added to the result
  // of the convolution: the output is of the size of the normalized values,
  // whatever the size of the input.
  ResnetBlockOptions norm_first;
  norm_first.stem_convolution = false;
  norm_first.residual = false;
  ResnetBlockOptions keeps_dims;
  keeps_dims.variance_keeps_dims = true;
  ResnetBlockOptions upsample_nchw;
  upsample_nchw.upsample = true;
  upsample_nchw.nchw_output = true;
  ResnetBlockOptions no_stem;
  no_stem.stem_convolution = false;
  ResnetBlockOptions swap_halves;
  swap_halves.swap_halves = true;
  swap_halves.upsample = true;
  struct Case {
    const char* name;
    int32_t in_channels;
    ResnetBlockOptions options;
    // The input: mean + spread * N(0, 1); with `constant_group`, the channels
    // of the first group hold one value.
    float mean;
    float spread;
    bool constant_group;
  };
  const Case cases[] = {
      {"block", 32, {}, 0.0f, 1.0f, false},
      {"block variance keeps dims", 32, keeps_dims, 0.0f, 1.0f, false},
      {"block upsample to nchw", 32, upsample_nchw, 0.0f, 1.0f, false},
      {"block without stem", kChannels, no_stem, 0.0f, 1.0f, false},
      {"block swap halves upsample", 32, swap_halves, 0.0f, 1.0f, false},
      {"norm first", kChannels, norm_first, 0.0f, 1.0f, false},
      {"norm first mean 100 sigma", kChannels, norm_first, 100.0f, 1.0f, false},
      {"norm first mean 1000 sigma", kChannels, norm_first, 1000.0f, 1.0f,
       false},
      // Values up to 1000 from the mean: their squares are beyond FP16.
      {"norm first spread 1000", kChannels, norm_first, 0.0f, 1000.0f / 6.0f,
       false},
      {"norm first constant group", kChannels, norm_first, 0.5f, 1.0f, true},
  };
  for (const Case& c : cases) {
    ResnetBlockGraph graph(kSize, c.in_channels, kChannels, kGroups, c.options);
    std::vector<float> input = PseudoNormal(graph.InputElements(), 12345u);
    for (float& value : input) {
      value = c.mean + c.spread * value;
    }
    if (c.constant_group) {
      const int32_t per_group = c.in_channels / kGroups;
      for (size_t p = 0; p < static_cast<size_t>(kSize) * kSize; ++p) {
        for (int32_t ch = 0; ch < per_group; ++ch) {
          input[p * c.in_channels + ch] = 3.0f;
        }
      }
    }
    const std::vector<float> reference = graph.Reference(input);
    ASSERT_EQ(reference.size(), graph.OutputElements());
    struct Switches {
      const char* islands;
      const char* twins;
    };
    // Neither enabled first (islands=0 rollback, twins=0 rollback): the result
    // twins alone are compared with. Unset islands and twins are default ON.
    const Switches switches[] = {
        {"0", "0"}, {nullptr, "0"}, {"0", nullptr}, {nullptr, nullptr}};
    std::vector<float> neither;
    for (const Switches& sw : switches) {
      std::string label = std::string("fp16_islands ") + c.name +
                          " islands=" + Printable(sw.islands);
      if (sw.twins != nullptr) {
        label += std::string(" twins=") + sw.twins;
      }
      SCOPED_TRACE(label);
      ScopedTestEnv islands_env(kFp16Islands, sw.islands);
      ScopedTestEnv twins_env(kNchwTwins, sw.twins);
      ASSERT_TRUE(graph.AllOpsSupported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp16RelTol);
      const bool islands_off =
          sw.islands != nullptr && std::string(sw.islands) == "0";
      const bool twins_off =
          sw.twins != nullptr && std::string(sw.twins) == "0";
      if (islands_off && twins_off) {
        neither = actual;
      } else if (islands_off) {
        // Twins alone: the arithmetic of the engine built with neither.
        CheckAgainstReference(label + " against neither", actual, neither,
                              kTf32RelTol);
        size_t different_bits = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
          if (std::memcmp(&actual[i], &neither[i], sizeof(float)) != 0) {
            ++different_bits;
          }
        }
        std::printf(
            "FLUX_GPU_CHECK case=\"%s against neither\" "
            "report_only=1 bit_identical=%d different_bits=%zu of "
            "%zu\n",
            label.c_str(), different_bits == 0 ? 1 : 0, different_bits,
            actual.size());
        std::fflush(stdout);
      }
      const double psnr = PsnrDb(actual, reference);
      std::printf(
          "FLUX_GPU_CHECK case=\"%s\" psnr_db=%.2f limit_db=50 "
          "plan_bytes=%zu\n",
          label.c_str(), psnr, built->engine.size());
      std::fflush(stdout);
      EXPECT_GE(psnr, 50.0);
    }
  }
}

TEST(FluxLoweringGpuTest, GroupNormResnetBlockMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  constexpr int32_t kSize = 32;
  constexpr int32_t kChannels = 128;
  constexpr int32_t kGroups = 32;

  ResnetBlockOptions norm_first;
  norm_first.stem_convolution = false;
  norm_first.residual = false;
  struct Case {
    const char* name;
    int32_t in_channels;
    int32_t groups;
    ResnetBlockOptions options;
    float mean;
    float spread;
    bool constant_group;
    const char* twins;
  };
  const Case cases[] = {
      {"block twins0", 32, kGroups, {}, 0.0f, 1.0f, false, "0"},
      {"block twins", 32, kGroups, {}, 0.0f, 1.0f, false, nullptr},
      {"block single group", 32, 1, {}, 0.0f, 1.0f, false, nullptr},
      {"norm first", kChannels, kGroups, norm_first, 0.0f, 1.0f, false,
       nullptr},
      {"norm first mean 10 sigma", kChannels, kGroups, norm_first, 10.0f, 1.0f,
       false, nullptr},
      {"norm first mean 100 sigma", kChannels, kGroups, norm_first, 100.0f,
       1.0f, false, nullptr},
      {"norm first mean 1000 sigma", kChannels, kGroups, norm_first, 1000.0f,
       1.0f, false, nullptr},
      {"norm first spread 1000", kChannels, kGroups, norm_first, 0.0f,
       1000.0f / 6.0f, false, nullptr},
      {"norm first constant group", kChannels, kGroups, norm_first, 0.5f, 1.0f,
       true, nullptr},
  };

  for (const Case& c : cases) {
    ResnetBlockGraph graph(kSize, c.in_channels, kChannels, c.groups,
                           c.options);
    std::vector<float> input = PseudoNormal(graph.InputElements(), 12345u);
    for (float& value : input) {
      value = c.mean + c.spread * value;
    }
    if (c.constant_group) {
      const int32_t per_group = c.in_channels / c.groups;
      for (size_t p = 0; p < static_cast<size_t>(kSize) * kSize; ++p) {
        for (int32_t ch = 0; ch < per_group; ++ch) {
          input[p * c.in_channels + ch] = 3.0f;
        }
      }
    }
    // Baseline: the FP32 lowering (FP16_ISLANDS=0, NCHW_TWINS=0).
    std::vector<float> fp32_baseline;
    {
      ScopedTestEnv islands_off(kFp16Islands, "0");
      ScopedTestEnv twins_off(kNchwTwins, "0");
      ScopedTestEnv gn_off(kGroupNorm, nullptr);
      ASSERT_TRUE(graph.AllOpsSupported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      RunFloatEngine(*built, {input}, graph.OutputElements(), &fp32_baseline);
      ASSERT_FALSE(HasFatalFailure());
    }

    struct Mode {
      const char* name;
      bool gate;
    };
    const Mode modes[] = {
        {nullptr, true},
        {"native", true},
        {"native32", true},
        {"core", true},
    };
    for (const Mode& m : modes) {
      const std::string label =
          std::string("group_norm ") + c.name + " mode=" + Printable(m.name);
      SCOPED_TRACE(label);
      ScopedTestEnv islands_on(kFp16Islands, nullptr);
      ScopedTestEnv twins_env(kNchwTwins, c.twins);
      ScopedTestEnv gn_env(kGroupNorm, m.name);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {input}, fp32_baseline.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      if (m.gate) {
        CheckAgainstReference(label, actual, fp32_baseline, kFp16RelTol);
        const double psnr = PsnrDb(actual, fp32_baseline);
        std::printf(
            "FLUX_GPU_CHECK case=\"%s\" psnr_db=%.2f limit_db=50 "
            "plan_bytes=%zu\n",
            label.c_str(), psnr, built->engine.size());
        std::fflush(stdout);
        EXPECT_GE(psnr, 50.0);
      } else {
        size_t non_finite = 0;
        float max_abs_ref = 0.0f;
        float max_abs_err = 0.0f;
        for (size_t i = 0; i < fp32_baseline.size(); ++i) {
          max_abs_ref = std::max(max_abs_ref, std::fabs(fp32_baseline[i]));
          if (!std::isfinite(actual[i])) {
            ++non_finite;
            continue;
          }
          max_abs_err =
              std::max(max_abs_err, std::fabs(actual[i] - fp32_baseline[i]));
        }
        const float rel_err =
            max_abs_ref > 0.0f ? max_abs_err / max_abs_ref : 0.0f;
        const double psnr =
            non_finite == 0 ? PsnrDb(actual, fp32_baseline) : 0.0;
        std::printf(
            "FLUX_GPU_CHECK case=\"%s\" report_only=1 max_abs_ref=%.6g "
            "max_abs_err=%.6g rel_err=%.6g psnr_db=%.2f non_finite=%zu "
            "plan_bytes=%zu\n",
            label.c_str(), max_abs_ref, max_abs_err, rel_err, psnr, non_finite,
            built->engine.size());
        std::fflush(stdout);
      }
    }
  }
}

// Loads a C-order float32 (.npy v1.0 or v2.0, '<f4') array into `out`.
bool LoadFloat32Npy(const std::filesystem::path& path,
                    std::vector<float>* out, std::string* error) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    *error = "cannot open " + path.string();
    return false;
  }
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
  if (bytes.size() < 10 || std::memcmp(bytes.data(), "\x93NUMPY", 6) != 0) {
    *error = "invalid NPY magic in " + path.string();
    return false;
  }
  const uint8_t major = bytes[6];
  size_t header_offset = 0;
  size_t header_len = 0;
  if (major == 1) {
    header_offset = 10;
    header_len = static_cast<size_t>(bytes[8]) |
                 (static_cast<size_t>(bytes[9]) << 8);
  } else if (major == 2) {
    if (bytes.size() < 12) {
      *error = "truncated NPY v2 header in " + path.string();
      return false;
    }
    header_offset = 12;
    header_len = static_cast<size_t>(bytes[8]) |
                 (static_cast<size_t>(bytes[9]) << 8) |
                 (static_cast<size_t>(bytes[10]) << 16) |
                 (static_cast<size_t>(bytes[11]) << 24);
  } else {
    *error = "unsupported NPY version in " + path.string();
    return false;
  }
  const size_t data_offset = header_offset + header_len;
  if (data_offset > bytes.size()) {
    *error = "truncated NPY header payload in " + path.string();
    return false;
  }
  const std::string header(
      reinterpret_cast<const char*>(bytes.data() + header_offset), header_len);
  if (header.find("'<f4'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos) {
    *error = "expected C-order <f4 NPY in " + path.string() + ": " + header;
    return false;
  }
  const size_t payload_bytes = bytes.size() - data_offset;
  if (payload_bytes == 0 || payload_bytes % sizeof(float) != 0) {
    *error = "unexpected NPY float32 byte size in " + path.string();
    return false;
  }
  out->resize(payload_bytes / sizeof(float));
  std::memcpy(out->data(), bytes.data() + data_offset, payload_bytes);
  return true;
}

void RunKnownAnswerCase(const std::string& name, bool gate,
                        const std::string& label_suffix = "",
                        bool dump_engine_info = false) {
  const std::string dir = absl::GetFlag(FLAGS_known_answer_dir);
  if (dir.empty()) {
    GTEST_SKIP() << "--known_answer_dir is not set";
  }
  const std::filesystem::path base(dir);
  const std::filesystem::path tflite_path = base / (name + ".tflite");
  const std::filesystem::path input_path = base / (name + ".input.npy");
  const std::filesystem::path output_path = base / (name + ".output.npy");

  std::vector<float> input;
  std::vector<float> reference;
  std::string npy_error;
  ASSERT_TRUE(LoadFloat32Npy(input_path, &input, &npy_error)) << npy_error;
  ASSERT_TRUE(LoadFloat32Npy(output_path, &reference, &npy_error)) << npy_error;

  auto model = litert::internal::LoadModelFromFile(tflite_path.string());
  ASSERT_TRUE(model.HasValue()) << tflite_path.string();
  ASSERT_GE((*model)->NumSubgraphs(), 1u);

  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  const std::string label = "known_answer/" + name + label_suffix;
  const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                            &(*model)->Subgraph(0));
  for (const auto& op : subgraph.Ops()) {
    const bool supported = litert::nvidia::IsTensorRtOpSupported(op);
    if (gate) {
      ASSERT_TRUE(supported) << label << " unsupported op";
    } else if (!supported) {
      std::printf("FLUX_GPU_CHECK case=\"%s\" report_only=1 "
                  "status=unsupported_op\n",
                  label.c_str());
      std::fflush(stdout);
      return;
    }
  }
  auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
  if (!built.HasValue()) {
    if (gate) {
      FAIL() << label << ": " << built.Error().Message();
    }
    std::printf("FLUX_GPU_CHECK case=\"%s\" report_only=1 "
                "status=build_failed msg=\"%s\"\n",
                label.c_str(), built.Error().Message().c_str());
    std::fflush(stdout);
    return;
  }

  std::vector<float> actual;
  RunFloatEngine(*built, {input}, reference.size(), &actual,
                 dump_engine_info ? label.c_str() : nullptr);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  constexpr float kKnownAnswerRelTol = 1e-3f;
  if (gate) {
    CheckAgainstReference(label, actual, reference, kKnownAnswerRelTol);
    return;
  }
  ASSERT_EQ(actual.size(), reference.size()) << label;
  size_t non_finite = 0;
  float max_abs_ref = 0.0f;
  float max_abs_err = 0.0f;
  for (size_t i = 0; i < reference.size(); ++i) {
    max_abs_ref = std::max(max_abs_ref, std::fabs(reference[i]));
    if (!std::isfinite(actual[i])) {
      ++non_finite;
      continue;
    }
    max_abs_err = std::max(max_abs_err, std::fabs(actual[i] - reference[i]));
  }
  const float rel_err = max_abs_ref > 0.0f ? max_abs_err / max_abs_ref : 0.0f;
  std::printf(
      "FLUX_GPU_CHECK case=\"%s\" report_only=1 max_abs_ref=%.6g "
      "max_abs_err=%.6g rel_err=%.6g limit=%.6g non_finite=%zu\n",
      label.c_str(), max_abs_ref, max_abs_err, rel_err, kKnownAnswerRelTol,
      non_finite);
  std::fflush(stdout);
}

// MAXIMUM(x [1, 1, N, C], 1e-5) -> LOG matches std::log(std::max(x, 1e-5f))
// within absolute tolerance 1e-4 under diffusion FP32 activations (and with the
// Wave-1 switches enabled), covering values below, at, and well above 1e-5.
TEST(FluxLoweringGpuTest, ClampedLogMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  ClampedLogGraph graph(/*width=*/16, /*channels=*/8, /*floor=*/1e-5f);
  ASSERT_TRUE(graph.AllOpsSupported());
  const std::vector<float> probes = {0.0f, 1e-7f, 1e-5f, 0.5f,
                                     1.0f, 1e4f,  -1.0f, 1e-3f};
  std::vector<float> input(graph.Elements());
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = probes[i % probes.size()];
  }
  const std::vector<float> reference = graph.Reference(input);

  for (const bool wave1_on : {false, true}) {
    const std::string label =
        wave1_on ? "clamped_log wave1=on" : "clamped_log wave1=off";
    SCOPED_TRACE(label);
    ScopedTestEnv islands_env(kFp16Islands, wave1_on ? nullptr : "0");
    ScopedTestEnv twins_env(kNchwTwins, wave1_on ? nullptr : "0");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {input}, reference.size(), &actual);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(actual.size(), reference.size());
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
      ASSERT_TRUE(std::isfinite(actual[i])) << label << " idx=" << i;
      const float err = std::fabs(actual[i] - reference[i]);
      max_abs_err = std::max(max_abs_err, err);
      EXPECT_LE(err, 1e-4f)
          << label << " idx=" << i << " x=" << input[i]
          << " actual=" << actual[i] << " ref=" << reference[i];
    }
    std::printf("FLUX_GPU_CHECK case=\"%s\" max_abs_err=%.6g\n", label.c_str(),
                max_abs_err);
    std::fflush(stdout);
  }
}

TEST(FluxLoweringGpuTest, Fp16RuntimeFcMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv attn_env(kFp16Attention, nullptr);
  ScopedTestEnv shift_env(kGemmShift, nullptr);

  constexpr int32_t kTokens = 64;
  constexpr int32_t kDepth = 64;

  // Normal-scale inputs and large-operand inputs reaching 3e3 on both q and k
  // (with dot products exceeding FP16 max 65504 so default GEMM_SHIFT=4 is
  // exercised).
  std::vector<float> q_norm(static_cast<size_t>(kTokens) * kDepth);
  std::vector<float> k_norm(static_cast<size_t>(kTokens) * kDepth);
  std::vector<float> v_norm(static_cast<size_t>(kTokens) * kDepth);
  for (size_t i = 0; i < q_norm.size(); ++i) {
    q_norm[i] = 0.125f * static_cast<float>(static_cast<int>(i % 17) - 8);
    k_norm[i] =
        0.125f * static_cast<float>(static_cast<int>((i * 5 + 3) % 17) - 8);
    v_norm[i] =
        0.25f * static_cast<float>(static_cast<int>((i * 7 + 1) % 17) - 8);
  }

  std::vector<float> q_big(static_cast<size_t>(kTokens) * kDepth);
  std::vector<float> k_big(static_cast<size_t>(kTokens) * kDepth);
  std::vector<float> v_big(static_cast<size_t>(kTokens) * kDepth);
  for (int32_t i = 0; i < kTokens; ++i) {
    for (int32_t d = 0; d < kDepth; ++d) {
      const size_t idx = static_cast<size_t>(i) * kDepth + d;
      if (d % 2 == 0) {
        q_big[idx] = (d == (2 * i) % kDepth)
                         ? (i % 2 == 0 ? 3000.0f : -3000.0f)
                         : 16.0f * static_cast<float>(((i + d) % 7) - 3);
        k_big[idx] = (i == 0 || d == (2 * i) % kDepth)
                         ? 24.0f
                         : 0.25f * static_cast<float>(((i * 5 + d) % 9) - 4);
      } else {
        k_big[idx] = (d == (2 * i + 1) % kDepth)
                         ? (i % 2 == 0 ? 3000.0f : -3000.0f)
                         : 16.0f * static_cast<float>(((i + d) % 7) - 3);
        q_big[idx] = (i == 0 || d == (2 * i + 1) % kDepth)
                         ? 24.0f
                         : 0.25f * static_cast<float>(((i * 3 + d) % 9) - 4);
      }
      v_big[idx] = (d == i % kDepth)
                       ? (i % 2 == 0 ? 3000.0f : -3000.0f)
                       : 4.0f * static_cast<float>(((i * 7 + d) % 17) - 8);
    }
  }

  // (1) Score product directly (scores_only=true), normal and 3e3 operands.
  for (const bool big : {false, true}) {
    DecoderAttentionOptions opts;
    opts.scores_only = true;
    DecoderAttentionGraph graph(kTokens, kDepth, opts);
    const auto& q = big ? q_big : q_norm;
    const auto& k = big ? k_big : k_norm;
    const std::vector<float> reference = graph.Reference(q, k);
    for (const char* sw : {"0", static_cast<const char*>(nullptr)}) {
      const std::string label = std::string("fp16_runtime_fc scores ") +
                                (big ? "3e3" : "normal") +
                                " sw=" + Printable(sw);
      SCOPED_TRACE(label);
      ScopedTestEnv env(kFp16RuntimeFc, sw);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {q, k}, reference.size(), &actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference,
                            sw != nullptr ? kTf32RelTol : kFp16RelTol);
    }
  }

  // (2) Full decoder attention sequence (FC -> MUL -> SOFTMAX -> BATCH_MATMUL),
  // normal and 3e3 operands, dumping engine info to show kernel fusion.
  for (const bool big : {false, true}) {
    DecoderAttentionOptions opts;
    opts.scale = big ? 2e-5f : 0.0f;
    DecoderAttentionGraph graph(kTokens, kDepth, opts);
    const auto& q = big ? q_big : q_norm;
    const auto& k = big ? k_big : k_norm;
    const auto& v = big ? v_big : v_norm;
    const std::vector<float> reference = graph.Reference(q, k, v);
    for (const char* sw : {"0", static_cast<const char*>(nullptr)}) {
      const std::string label = std::string("fp16_runtime_fc attn ") +
                                (big ? "3e3" : "normal") +
                                " sw=" + Printable(sw);
      SCOPED_TRACE(label);
      // The 3e3 stress case produces unscaled scores (~72k > 65504) before
      // scaling, explicitly exercising GEMM_SHIFT=4 outside HALF_SCORES's
      // |score| <= 65504 contract; disable HALF_SCORES for the 3e3 case.
      ScopedTestEnv hs_env(kHalfScores, big ? "0" : nullptr);
      ScopedTestEnv env(kFp16RuntimeFc, sw);
      ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      RunFloatEngine(*built, {q, k, v}, reference.size(), &actual,
                     big ? nullptr : label.c_str());
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label, actual, reference, kFp16RelTol);
    }
  }
}

TEST(FluxLoweringGpuTest, HalfScoresMatchesReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv attn_env(kFp16Attention, nullptr);
  ScopedTestEnv shift_env(kGemmShift, nullptr);

  constexpr int32_t kHeads = 8;
  constexpr int32_t kTokens = 64;
  constexpr int32_t kDepth = 64;
  std::vector<float> q(static_cast<size_t>(kHeads) * kTokens * kDepth);
  std::vector<float> k_t(static_cast<size_t>(kHeads) * kDepth * kTokens);
  std::vector<float> v(static_cast<size_t>(kHeads) * kTokens * kDepth);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = 0.0625f * static_cast<float>(static_cast<int>(i % 17) - 8);
    k_t[i] =
        0.0625f * static_cast<float>(static_cast<int>((i * 5 + 3) % 17) - 8);
    v[i] = 0.25f * static_cast<float>(static_cast<int>((i * 7 + 1) % 17) - 8);
  }
  std::vector<float> mask(kTokens, 0.0f);
  for (int32_t j = 0; j < kTokens; ++j) {
    mask[j] = (j % 3 == 0) ? -1e9f : 0.0f;
  }

  for (const auto mode : {MaskedAttentionOptions::MaskMode::kRuntime,
                          MaskedAttentionOptions::MaskMode::kConstant,
                          MaskedAttentionOptions::MaskMode::kNone}) {
    const char* name =
        mode == MaskedAttentionOptions::MaskMode::kRuntime
            ? "runtime_mask"
            : (mode == MaskedAttentionOptions::MaskMode::kConstant
                   ? "const_mask"
                   : "no_mask");
    MaskedAttentionOptions opts;
    opts.mask_mode = mode;
    opts.constant_mask = mask;
    MaskedAttentionGraph graph(kHeads, kTokens, kDepth, opts);
    std::vector<std::vector<float>> inputs = {q, k_t, v};
    if (mode == MaskedAttentionOptions::MaskMode::kRuntime) {
      inputs.push_back(mask);
    }
    const std::vector<float> reference = graph.Reference(q, k_t, v, mask);

    // FP32 attention lowering baseline (FP16_ATTENTION=0, HALF_SCORES=0).
    std::vector<float> fp32_actual;
    {
      ScopedTestEnv attn_off(kFp16Attention, "0");
      ScopedTestEnv hs_off(kHalfScores, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      RunFloatEngine(*built, inputs, reference.size(), &fp32_actual);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(std::string("half_scores fp32_base ") + name,
                            fp32_actual, reference, kTf32RelTol);
    }

    // Default-ON half-scores lowering against both FP32 lowering and scalar
    // reference.
    {
      ScopedTestEnv hs_default(kHalfScores, nullptr);
      ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::vector<float> actual;
      const std::string label = std::string("half_scores ") + name;
      RunFloatEngine(*built, inputs, reference.size(), &actual, label.c_str());
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(label + " vs fp32", actual, fp32_actual,
                            kFp16RelTol);
      CheckAgainstReference(label + " vs ref", actual, reference, kFp16RelTol);
    }
  }

  // Decoder attention with default W1c (unset) + default HALF_SCORES (unset).
  {
    DecoderAttentionGraph dec(/*tokens=*/64, /*depth=*/64);
    std::vector<float> dq(64 * 64);
    std::vector<float> dk(64 * 64);
    std::vector<float> dv(64 * 64);
    for (size_t i = 0; i < dq.size(); ++i) {
      dq[i] = 0.125f * static_cast<float>(static_cast<int>(i % 17) - 8);
      dk[i] =
          0.125f * static_cast<float>(static_cast<int>((i * 5 + 3) % 17) - 8);
      dv[i] =
          0.25f * static_cast<float>(static_cast<int>((i * 7 + 1) % 17) - 8);
    }
    const std::vector<float> ref = dec.Reference(dq, dk, dv);
    ScopedTestEnv w1c_default(kFp16RuntimeFc, nullptr);
    ScopedTestEnv hs_default(kHalfScores, nullptr);
    ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");
    auto built = dec.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    std::vector<float> actual;
    RunFloatEngine(*built, {dq, dk, dv}, ref.size(), &actual,
                   "half_scores decoder_attn_w1c");
    ASSERT_FALSE(HasFatalFailure());
    CheckAgainstReference("half_scores decoder_attn_w1c", actual, ref,
                          kFp16RelTol);
  }
}

TEST(FluxLoweringGpuTest, KnownAnswerFp16ConstantFc) {
  RunKnownAnswerCase("ka_fc_fp16", /*gate=*/true);
}

TEST(FluxLoweringGpuTest, KnownAnswerFp8WeightPerTensorFc) {
  // Known-answer outputs were captured without dynamic FP8 activation
  // quantization: gate the =0 rollback at 1e-3 and report the default (=1)
  // dynamic FP8 path with engine info.
  {
    ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
    RunKnownAnswerCase("ka_fc_fp8_w_pertensor", /*gate=*/true, " fp8_dyn=0");
  }
  if (IsSkipped()) return;
  {
    ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
    ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");
    RunKnownAnswerCase("ka_fc_fp8_w_pertensor", /*gate=*/false,
                       " fp8_dyn=default", /*dump_engine_info=*/true);
  }
}

TEST(FluxLoweringGpuTest, KnownAnswerFp8WeightPerChannelFc) {
  {
    ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
    RunKnownAnswerCase("ka_fc_fp8_w_perchannel", /*gate=*/true, " fp8_dyn=0");
  }
  if (IsSkipped()) return;
  {
    ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
    ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");
    RunKnownAnswerCase("ka_fc_fp8_w_perchannel", /*gate=*/false,
                       " fp8_dyn=default", /*dump_engine_info=*/true);
  }
}

TEST(FluxLoweringGpuTest, KnownAnswerFp8QdqStaticFc) {
  // Unfused rollback (FP8_QDQ=0) and default fused (unset) are both gated at
  // 1e-3; the default fused run also dumps detailed engine info to confirm
  // FP8 kernel fusion.
  {
    ScopedTestEnv qdq_env(kFp8Qdq, "0");
    RunKnownAnswerCase("ka_fc_fp8_qdq_static", /*gate=*/true, " fp8_qdq=0");
  }
  if (IsSkipped()) return;
  {
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");
    RunKnownAnswerCase("ka_fc_fp8_qdq_static", /*gate=*/true,
                       " fp8_qdq=default", /*dump_engine_info=*/true);
  }
}

// F4: LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT4_WEIGHTS=1 folds blockwise
// INT4 weights on the host to FLOAT16 constants and agrees with both the
// unfolded blockwise INT4 lowering and the scalar reference within FP16
// rounding.
TEST(FluxLoweringGpuTest, FoldInt4WeightsMatchesUnfoldedAndReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv info_env("LITERT_NVIDIA_TENSORRT_DUMP_ENGINE_INFO", "1");

  struct Case {
    const char* name;
    int32_t tokens;
    int32_t rows;
    int32_t columns;
    int32_t block;
    bool with_bias;
  };
  const Case cases[] = {
      {"fold_int4_b32_bias", 64, 512, 1024, 32, true},
      {"fold_int4_b128_nobias", 64, 512, 1024, 128, false},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block,
                                       c.with_bias);
    ASSERT_TRUE(graph.Supported());
    std::vector<float> input(static_cast<size_t>(c.tokens) * c.columns);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] =
          0.25f * static_cast<float>(static_cast<int>((i * 7 + 3) % 17) - 8);
    }
    const std::vector<float> ref = graph.Reference(input);

    std::vector<float> unfolded_out;
    {
      ScopedTestEnv fold_env(litert::nvidia::flux_test::kFoldInt4Weights,
                             nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      RunFloatEngine(*built, {input}, ref.size(), &unfolded_out);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(std::string(c.name) + " unfolded", unfolded_out,
                            ref, kFp16RelTol);
    }
    std::vector<float> folded_out;
    {
      ScopedTestEnv fold_env(litert::nvidia::flux_test::kFoldInt4Weights, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      RunFloatEngine(*built, {input}, ref.size(), &folded_out, c.name);
      ASSERT_FALSE(HasFatalFailure());
      CheckAgainstReference(std::string(c.name) + " folded vs ref", folded_out,
                            ref, kFp16RelTol);
      CheckAgainstReference(std::string(c.name) + " folded vs unfolded",
                            folded_out, unfolded_out, kFp16RelTol);
    }
  }
}

}  // namespace
