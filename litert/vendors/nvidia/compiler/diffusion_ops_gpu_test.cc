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

// Runs TensorRT-RTX plans built for graphs of one tensor op or convolution of
// the diffusion partition policy (diffusion_tensor_ops.h,
// diffusion_conv_weights.h) on a GPU and compares each output with its scalar
// C++ reference, with the tolerances of flux_lowering_gpu_test:
//   max|actual - ref| <= 1e-5 * max|ref|  for the tensor ops in FP32,
//   max|actual - ref| <= 2e-3 * max|ref|  for convolutions in FP32
//                                         (TensorRT-RTX computes them in TF32),
//   max|actual - ref| <= 3e-2 * max|ref|  for 16-bit compute.
//
// Run on a GPU host with the TensorRT-RTX library on the path:
//   LD_LIBRARY_PATH=<sdk>/lib diffusion_ops_gpu_test

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/diffusion_ops_test_graphs.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"

namespace {

using ::litert::nvidia::TensorRtBuildResult;
using ::litert::nvidia::TensorRtLogger;
using ::litert::nvidia::diffusion_ops_test::DiffusionOpKind;
using ::litert::nvidia::diffusion_ops_test::DiffusionOpKindName;
using ::litert::nvidia::diffusion_ops_test::InputValues;
using ::litert::nvidia::diffusion_ops_test::IsConvolution;
using ::litert::nvidia::diffusion_ops_test::kActivationModes;
using ::litert::nvidia::diffusion_ops_test::kActivations;
using ::litert::nvidia::diffusion_ops_test::kDiffusionOpKinds;
using ::litert::nvidia::diffusion_ops_test::kFp16Conv;
using ::litert::nvidia::diffusion_ops_test::kPolicy;
using ::litert::nvidia::diffusion_ops_test::Printable;
using ::litert::nvidia::diffusion_ops_test::ScopedTestEnv;
using ::litert::nvidia::diffusion_ops_test::SingleOpGraph;

constexpr float kFp32RelTol = 1e-5f;
// TensorRT-RTX's AOT compiler backend uses TF32 (10-bit input mantissa, FP32
// accumulation) for FP32 convolutions on SM80+ even when BuilderFlag::kTF32
// is cleared.
constexpr float kTf32RelTol = 2e-3f;
constexpr float kFp16RelTol = 3e-2f;

// Whether `activations`, a value of LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS,
// leaves activations in FP32 under the diffusion policy.
bool IsFp32ActivationMode(const char* activations) {
  return activations == nullptr || std::strcmp(activations, "0") == 0;
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      EXPECT_EQ(cudaFree(ptr_), cudaSuccess);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  cudaError_t Allocate(size_t bytes) { return cudaMalloc(&ptr_, bytes); }
  void* data() const { return ptr_; }

 private:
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

// Runs the engine of `built`, which has one FLOAT32 input and one FLOAT32
// output, over `input`, and reads its output of `output_elements` elements.
void RunEngine(const TensorRtBuildResult& built,
               const std::vector<float>& input, size_t output_elements,
               std::vector<float>* output) {
  ASSERT_EQ(built.input_names.size(), 1u);
  ASSERT_EQ(built.output_names.size(), 1u);

  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(built.engine.data(), built.engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  const char* input_name = built.input_names[0].c_str();
  ASSERT_EQ(engine->getTensorDataType(input_name), nvinfer1::DataType::kFLOAT);
  ASSERT_EQ(TensorVolume(engine->getTensorShape(input_name)), input.size());
  DeviceBuffer device_input;
  const size_t input_bytes = input.size() * sizeof(float);
  ASSERT_EQ(device_input.Allocate(input_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_input.data(), input.data(), input_bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(input_name, device_input.data()));

  const char* output_name = built.output_names[0].c_str();
  ASSERT_EQ(engine->getTensorDataType(output_name), nvinfer1::DataType::kFLOAT);
  ASSERT_EQ(TensorVolume(engine->getTensorShape(output_name)), output_elements);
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
      "DIFFUSION_OPS_GPU_CHECK case=\"%s\" max_abs_ref=%.6g max_abs_err=%.6g "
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

// Builds `graph`, runs it over the input values of the tests and compares its
// output with its reference within `rel_tolerance`.
void BuildRunAndCheck(const std::string& label, SingleOpGraph& graph,
                      float rel_tolerance) {
  SCOPED_TRACE(label);
  const std::vector<float> input = InputValues(graph.InputElements());
  const std::vector<float> reference = graph.Reference(input);
  ASSERT_TRUE(graph.Supported());
  auto built = graph.Build();
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  std::vector<float> actual;
  RunEngine(*built, input, reference.size(), &actual);
  ASSERT_FALSE(testing::Test::HasFatalFailure());
  CheckAgainstReference(label, actual, reference, rel_tolerance);
}

// The tensor ops move, select or round values, or take a mean of four: in
// FP32 they match their loops to FP32 rounding, in every other mode to the
// precision of the 16-bit activations.
TEST(DiffusionOpsGpuTest, TensorOpsMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    if (IsConvolution(kind)) continue;
    SingleOpGraph graph(kind);
    for (const char* activations : kActivationModes) {
      ScopedTestEnv activation_mode(kActivations, activations);
      BuildRunAndCheck(
          std::string(DiffusionOpKindName(kind)) +
              " act=" + Printable(activations),
          graph, IsFp32ActivationMode(activations) ? kFp32RelTol : kFp16RelTol);
      ASSERT_FALSE(HasFatalFailure());
    }
  }
}

// The convolutions with FLOAT32 kernels (an INT8 filter dequantized on the
// host, a FLOAT16 filter widened) and with FLOAT16 kernels, the default.
TEST(DiffusionOpsGpuTest, ConvolutionsMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activations(kActivations, nullptr);
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    if (!IsConvolution(kind)) continue;
    SingleOpGraph graph(kind);
    {
      ScopedTestEnv conv_env(kFp16Conv, "0");
      BuildRunAndCheck(std::string(DiffusionOpKindName(kind)) + " fp16_conv=0",
                       graph, kTf32RelTol);
      ASSERT_FALSE(HasFatalFailure());
    }
    {
      ScopedTestEnv conv_env(kFp16Conv, nullptr);
      BuildRunAndCheck(
          std::string(DiffusionOpKindName(kind)) + " fp16_conv=<unset>", graph,
          kFp16RelTol);
      ASSERT_FALSE(HasFatalFailure());
    }
  }
}

// The convolutions in the 16-bit activation modes.
TEST(DiffusionOpsGpuTest, ConvolutionsMatchReferenceWith16BitActivations) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv conv_env(kFp16Conv, nullptr);
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    if (!IsConvolution(kind)) continue;
    SingleOpGraph graph(kind);
    for (const char* activations : {"1", "bf16"}) {
      ScopedTestEnv activation_mode(kActivations, activations);
      BuildRunAndCheck(
          std::string(DiffusionOpKindName(kind)) + " act=" + activations, graph,
          kFp16RelTol);
      ASSERT_FALSE(HasFatalFailure());
    }
  }
}

// Each op behind a convolution that computes in FLOAT16 and holds its result
// as an FP16 island value and an NCHW twin: the op reads the values of that
// result, in the layout of the model. Not FLOOR and CEIL, which turn the
// rounding of a FLOAT16 sum near a whole number into a difference of 1
// (diffusion_ops_build_test builds them here).
TEST(DiffusionOpsGpuTest, OpsBehindAnFp16ConvolutionMatchReference) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activations(kActivations, nullptr);
  ScopedTestEnv conv_env(kFp16Conv, nullptr);
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    if (kind == DiffusionOpKind::kFloor || kind == DiffusionOpKind::kCeil) {
      continue;
    }
    SingleOpGraph graph(kind, /*behind_convolution=*/true);
    BuildRunAndCheck(std::string(DiffusionOpKindName(kind)) + " behind conv",
                     graph, kFp16RelTol);
    ASSERT_FALSE(HasFatalFailure());
  }
}

}  // namespace
