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

// Whole-graph CUDA graph capture tests for odml.rotated_linear lowering:
// exercises TensorRT-RTX's CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE on isolated
// constructs (CUDA GEMV/GEMM control, TensorRT INT4/centered-INT2 fallback,
// 3D Kronecker rotation matmuls, and FP32 dynamic_int8 quantizers), matching
// how dispatch creates its execution context.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/decomposition_source.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_graph_cases.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_op.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_prologue_plugin.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_reference.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_test_model.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

namespace reference = rotated_linear_reference;

using rotated_linear_cases::Base;
using rotated_linear_cases::Case;
using rotated_linear_cases::LargestDifference;
using rotated_linear_cases::LargestMagnitude;
using rotated_linear_cases::MakeCase;
using rotated_linear_cases::PackCodes;
using rotated_linear_cases::Random;
using rotated_linear_cases::ReferenceOf;
using rotated_linear_cases::RotationValues;
using rotated_linear_cases::RoundToBf16;
using rotated_linear_cases::Transposed;
using rotated_linear_test::Build;
using rotated_linear_test::BuildRank4PlainRotationChain;
using rotated_linear_test::Factor;
using rotated_linear_test::Int4PerRow;
using rotated_linear_test::Model;
using rotated_linear_test::Record;
using rotated_linear_test::Spec;

int EnvInt(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return fallback;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed <= 0 ||
      parsed > std::numeric_limits<int>::max()) {
    return fallback;
  }
  return static_cast<int>(parsed);
}

reference::Form ProcessForm() {
  switch (RotatedLinearEnvSwitches().dynamic_int8) {
    case RotatedLinearDynamicInt8::kSpec:
      return reference::Form::kSpec;
    case RotatedLinearDynamicInt8::kReference:
      return reference::Form::kReference;
    case RotatedLinearDynamicInt8::kFloat:
      return reference::Form::kFloat;
  }
  return reference::Form::kSpec;
}

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  bool Allocate(size_t bytes) { return cudaMalloc(&ptr, bytes) == cudaSuccess; }
};

struct ScopedStream {
  cudaStream_t stream = nullptr;
  ~ScopedStream() {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
    // Clear any sticky error from a failed capture so later tests start clean.
    (void)cudaGetLastError();
  }
  bool Create() {
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
           cudaSuccess;
  }
};

std::vector<uint8_t> ToEngineBytes(const std::vector<float>& values,
                                   nvinfer1::DataType type) {
  std::vector<uint8_t> bytes;
  if (type == nvinfer1::DataType::kFLOAT) {
    bytes.resize(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
  } else if (type == nvinfer1::DataType::kBF16) {
    bytes.resize(values.size() * 2);
    for (size_t i = 0; i < values.size(); ++i) {
      const float rounded = RoundToBf16(values[i]);
      uint32_t bits = 0;
      std::memcpy(&bits, &rounded, sizeof(bits));
      const uint16_t high = static_cast<uint16_t>(bits >> 16);
      std::memcpy(bytes.data() + 2 * i, &high, sizeof(high));
    }
  }
  return bytes;
}

std::vector<float> FromEngineBytes(const std::vector<uint8_t>& bytes,
                                   nvinfer1::DataType type) {
  std::vector<float> values;
  if (type == nvinfer1::DataType::kFLOAT) {
    values.resize(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  } else if (type == nvinfer1::DataType::kBF16) {
    values.resize(bytes.size() / 2);
    for (size_t i = 0; i < values.size(); ++i) {
      uint16_t high = 0;
      std::memcpy(&high, bytes.data() + 2 * i, sizeof(high));
      const uint32_t bits = static_cast<uint32_t>(high) << 16;
      std::memcpy(&values[i], &bits, sizeof(float));
    }
  }
  return values;
}

// Builds, runs once uncaptured, then runs three times (plain, capture, replay)
// under CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE and asserts every call succeeds
// and the third result equals the uncaptured result byte-for-byte. Returns the
// uncaptured float output via `uncaptured_out` on success.
void RunWholeGraphCaptureOnModel(const Model& model,
                                 const std::vector<float>& x,
                                 std::vector<float>* uncaptured_out,
                                 std::string* layers_out = nullptr) {
  const auto* context = LrtGetCompilerContext();
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(context, &model.model->Subgraph(0)));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), 1u);
  ASSERT_EQ(built->output_names.size(), 1u);

  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  if (layers_out != nullptr) {
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    *layers_out = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
  }

  const auto count_of = [&](const std::string& name) {
    const auto dims = engine->getTensorShape(name.c_str());
    size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) count *= dims.d[i];
    return count;
  };

  const std::string& input_name = built->input_names[0];
  const std::string& output_name = built->output_names[0];
  const nvinfer1::DataType input_type =
      engine->getTensorDataType(input_name.c_str());
  const nvinfer1::DataType output_type =
      engine->getTensorDataType(output_name.c_str());
  const std::vector<uint8_t> input_bytes = ToEngineBytes(x, input_type);
  ASSERT_FALSE(input_bytes.empty());
  ASSERT_EQ(count_of(input_name), x.size());
  ASSERT_TRUE(output_type == nvinfer1::DataType::kFLOAT ||
              output_type == nvinfer1::DataType::kBF16);
  const size_t output_byte_count =
      count_of(output_name) *
      (output_type == nvinfer1::DataType::kFLOAT ? 4u : 2u);

  ScopedDeviceBuffer d_in;
  ScopedDeviceBuffer d_out;
  ASSERT_TRUE(d_in.Allocate(input_bytes.size()));
  ASSERT_TRUE(d_out.Allocate(output_byte_count));
  ASSERT_EQ(cudaMemcpy(d_in.ptr, input_bytes.data(), input_bytes.size(),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());

  // 1. Uncaptured reference execution.
  std::vector<uint8_t> uncaptured_bytes(output_byte_count, 0);
  {
    std::unique_ptr<nvinfer1::IExecutionContext> plain(
        engine->createExecutionContext());
    ASSERT_NE(plain, nullptr);
    ASSERT_TRUE(plain->setTensorAddress(input_name.c_str(), d_in.ptr));
    ASSERT_TRUE(plain->setTensorAddress(output_name.c_str(), d_out.ptr));
    ASSERT_EQ(cudaMemsetAsync(d_out.ptr, 0, output_byte_count, stream.stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_TRUE(plain->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(uncaptured_bytes.data(), d_out.ptr, output_byte_count,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  *uncaptured_out = FromEngineBytes(uncaptured_bytes, output_type);
  ASSERT_FALSE(uncaptured_out->empty());
  for (size_t i = 0; i < uncaptured_out->size(); ++i) {
    ASSERT_TRUE(std::isfinite((*uncaptured_out)[i])) << "at " << i;
  }

  // 2. Whole-graph CUDA graph capture execution (as dispatch configures it):
  // call 0 = plain, call 1 = capture, call 2 = replay.
  std::vector<uint8_t> captured_bytes(output_byte_count, 0);
  {
    // TensorRT-RTX / CUDA runtime whole-graph capture (kWHOLE_GRAPH_CAPTURE)
    // leaves internal 200-byte host allocations that whole-program
    // HeapLeakChecker flags as leaks; scope the disabler strictly to the
    // capture context so graph building and plain execution remain checked.
    absl::LeakCheckDisabler leak_disabler;
    std::unique_ptr<nvinfer1::IRuntimeConfig> runtime_config(
        engine->createRuntimeConfig());
    ASSERT_NE(runtime_config, nullptr);
    ASSERT_TRUE(runtime_config->setCudaGraphStrategy(
        nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
    std::unique_ptr<nvinfer1::IExecutionContext> captured(
        engine->createExecutionContext(runtime_config.get()));
    ASSERT_NE(captured, nullptr);
    ASSERT_TRUE(captured->setTensorAddress(input_name.c_str(), d_in.ptr));
    ASSERT_TRUE(captured->setTensorAddress(output_name.c_str(), d_out.ptr));

    for (int call = 0; call < 3; ++call) {
      ASSERT_EQ(cudaMemsetAsync(d_out.ptr, 0, output_byte_count, stream.stream),
                cudaSuccess)
          << "before call " << call;
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess)
          << "before call " << call;
      ASSERT_TRUE(captured->enqueueV3(stream.stream))
          << "enqueueV3 failed on call " << call;
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess)
          << "cudaStreamSynchronize failed on call " << call;
    }

    ASSERT_EQ(cudaMemcpy(captured_bytes.data(), d_out.ptr, output_byte_count,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  EXPECT_EQ(captured_bytes, uncaptured_bytes);
}

// Compiles `c`, runs once uncaptured and verifies against the host reference,
// then runs three times (plain, capture, replay) on a context configured with
// CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE and asserts every call succeeds and
// the replayed result matches the uncaptured result byte-for-byte.
void VerifyWholeGraphCapture(const Case& c, bool check_reference = true,
                             std::string* layers_out = nullptr) {
  SCOPED_TRACE(c.name);
  const Model model = Build(c.spec);
  ASSERT_TRUE(model.ok());
  {
    const ScopedDecompositionSource source(model.Get());
    const TensorRtTrackedOp tracked =
        DescribeTrackedTensorRtOp(model.Composite());
    ASSERT_STREQ(tracked.kind, kRotatedLinearCompositeName);
    ASSERT_STREQ(tracked.reject_reason, nullptr);
    ASSERT_TRUE(IsTensorRtOpSupported(model.Composite()));
  }

  std::vector<float> uncaptured;
  RunWholeGraphCaptureOnModel(model, c.x, &uncaptured, layers_out);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  if (!check_reference) {
    return;
  }

  const std::vector<float> expected = c.Expected(ProcessForm());
  ASSERT_EQ(uncaptured.size(), expected.size());
  const float tolerance = c.tolerance() * LargestMagnitude(expected);
  for (size_t i = 0; i < uncaptured.size(); ++i) {
    ASSERT_NEAR(uncaptured[i], expected[i], tolerance) << "at " << i;
  }
  const reference::Linear linear = ReferenceOf(c.spec);
  if (linear.d > 1) {
    reference::Linear other = linear;
    other.rot_d = Transposed(linear.rot_d, linear.d);
    EXPECT_GT(
        LargestDifference(uncaptured, reference::Evaluate(other, c.x, c.rows(),
                                                          ProcessForm())),
        4.0f * tolerance);
  }
  if (!linear.rot_m.empty() && linear.m > 1) {
    reference::Linear other = linear;
    other.rot_m = Transposed(linear.rot_m, linear.m);
    EXPECT_GT(
        LargestDifference(uncaptured, reference::Evaluate(other, c.x, c.rows(),
                                                          ProcessForm())),
        4.0f * tolerance);
  }
}

bool CaptureExpectRotatedLinearGroup() {
  const char* groups =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS");
  const bool groups_on = groups == nullptr || std::strcmp(groups, "0") != 0;
  const char* slots = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS");
  const bool slots_on = slots != nullptr && std::atoi(slots) >= 2;
  const char* pre =
      std::getenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS");
  const bool cuda_gemv = pre == nullptr || std::strcmp(pre, "0") != 0;
  return RotatedLinearPrologueEnabled() && groups_on && !slots_on &&
         cuda_gemv && ProcessForm() == reference::Form::kSpec;
}

bool CaptureExpectRotatedLinearGemmGroup() {
  const char* gemm_groups =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS");
  const bool gemm_groups_on =
      gemm_groups == nullptr || std::strcmp(gemm_groups, "0") != 0;
  const char* slots = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS");
  const bool slots_on = slots != nullptr && std::atoi(slots) >= 2;
  const char* pre =
      std::getenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS");
  const bool cuda_gemv = pre == nullptr || std::strcmp(pre, "0") != 0;
  return RotatedLinearPrologueEnabled() && gemm_groups_on && !slots_on &&
         cuda_gemv && ProcessForm() == reference::Form::kSpec &&
         LiteRtNvidiaRotatedLinearGemmAvailable();
}

TEST(RotatedLinearGraphCaptureTest, ControlInt4UnrotatedOneRow) {
  std::string layers;
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureControlOneRow(),
                          /*check_reference=*/true, &layers);
  const bool expect_group = CaptureExpectRotatedLinearGroup();
  const bool expect_prologue = RotatedLinearPrologueEnabled() &&
                               !expect_group &&
                               ProcessForm() != reference::Form::kFloat;
  EXPECT_EQ(layers.find("LiteRtNvidiaRotatedLinearGroup") != std::string::npos,
            expect_group)
      << layers;
  EXPECT_EQ(
      layers.find("LiteRtNvidiaRotatedLinearPrologue") != std::string::npos,
      expect_prologue)
      << layers;
}

TEST(RotatedLinearGraphCaptureTest, ControlInt4Unrotated128Rows) {
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureControl128Rows());
}

TEST(RotatedLinearGraphCaptureTest, UnrotatedTensorRtInt4Product128Rows) {
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureTensorRtInt4128Rows());
}

TEST(RotatedLinearGraphCaptureTest, CenteredInt2Unrotated128Rows) {
  std::string layers;
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureCenteredInt2128Rows(),
                          /*check_reference=*/true, &layers);
  EXPECT_NE(layers.find("cuda_subbyte_gemv_int2_as_int4_"), std::string::npos)
      << layers;
}

TEST(RotatedLinearGraphCaptureTest, CenteredInt2GemmRowsK64) {
  std::string layers;
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureCenteredInt2GemmK64(),
                          /*check_reference=*/true, &layers);
  EXPECT_NE(layers.find("cuda_subbyte_gemv_int2_as_int4_"), std::string::npos)
      << layers;
  EXPECT_EQ(
      layers.find("LiteRtNvidiaRotatedLinearPrologue") != std::string::npos,
      RotatedLinearPrologueEnabled())
      << layers;
}

TEST(RotatedLinearGraphCaptureTest, CenteredInt2GemmRowsK128) {
  std::string layers;
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureCenteredInt2GemmK128(),
                          /*check_reference=*/true, &layers);
  if (CaptureExpectRotatedLinearGemmGroup()) {
    EXPECT_NE(layers.find("LiteRtNvidiaRotatedLinearGemmGroup"),
              std::string::npos)
        << layers;
    EXPECT_EQ(layers.find("cuda_subbyte_gemv_int2_as_int4_"), std::string::npos)
        << layers;
    EXPECT_EQ(layers.find("LiteRtNvidiaRotatedLinearPrologue"),
              std::string::npos)
        << layers;
  } else {
    EXPECT_NE(layers.find("cuda_subbyte_gemv_int2_as_int4_"), std::string::npos)
        << layers;
    EXPECT_EQ(
        layers.find("LiteRtNvidiaRotatedLinearPrologue") != std::string::npos,
        RotatedLinearPrologueEnabled())
        << layers;
  }
}

TEST(RotatedLinearGraphCaptureTest, RotatedOneRow) {
  std::string layers;
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureRotatedOneRow(),
                          /*check_reference=*/true, &layers);
  const bool expect_group = CaptureExpectRotatedLinearGroup();
  EXPECT_EQ(layers.find("LiteRtNvidiaRotatedLinearGroup") != std::string::npos,
            expect_group)
      << layers;
  EXPECT_EQ(
      layers.find("LiteRtNvidiaRotatedLinearPrologue") != std::string::npos,
      RotatedLinearPrologueEnabled() && !expect_group)
      << layers;
  if (RotatedLinearPrologueEnabled()) {
    EXPECT_EQ(layers.find("rotated_linear_rot_d"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("rotated_linear_rot_m"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("MatrixMultiply"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("[Matrix Multiply]"), std::string::npos) << layers;
  }
}

TEST(RotatedLinearGraphCaptureTest, Rotated128Rows) {
  std::string layers;
  VerifyWholeGraphCapture(rotated_linear_cases::CaptureRotated128Rows(),
                          /*check_reference=*/true, &layers);
  EXPECT_EQ(
      layers.find("LiteRtNvidiaRotatedLinearPrologue") != std::string::npos,
      RotatedLinearPrologueEnabled())
      << layers;
  if (RotatedLinearPrologueEnabled()) {
    EXPECT_EQ(layers.find("rotated_linear_rot_d"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("rotated_linear_rot_m"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("MatrixMultiply"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("[Matrix Multiply]"), std::string::npos) << layers;
  }
}

// Env-parameterized rotated_linear capture probe (defaults to small synthetic
// dimensions; override LITERT_TEST_ROT_{D,M,O,ROWS} to test any shape under
// kWHOLE_GRAPH_CAPTURE).
TEST(RotatedLinearGraphCaptureTest, RotatedEnvParameterized) {
  const int d = EnvInt("LITERT_TEST_ROT_D", 16);
  const int m = EnvInt("LITERT_TEST_ROT_M", 8);
  const int out_features = EnvInt("LITERT_TEST_ROT_O", 32);
  const int rows = EnvInt("LITERT_TEST_ROT_ROWS", 1);
  Spec spec = Base(/*rotation=*/2, rows);
  spec.x_shape = {1, rows, d * m};
  spec.out_features = out_features;
  spec.d = d;
  spec.rot_m = true;
  spec.rot = {tflite::TensorType_INT8, Record::kPerRow, 0.0625f};
  spec.weight = Int4PerRow();
  const Case c = MakeCase("env parameterized d=" + std::to_string(d) +
                              " m=" + std::to_string(m) +
                              " o=" + std::to_string(out_features) +
                              " rows=" + std::to_string(rows),
                          spec, 507);
  const int64_t macs =
      static_cast<int64_t>(rows) * out_features * static_cast<int64_t>(d) * m;
  VerifyWholeGraphCapture(c, /*check_reference=*/macs <= 4000000);
}

// Top-level rank-4 two-stage plain FULLY_CONNECTED rotation chain
// (RESHAPE -> FC(INT8 per-axis, keep_num_dims=true, asymmetric=false) ->
// TRANSPOSE -> FC(INT8 per-axis) -> TRANSPOSE -> RESHAPE) under
// kWHOLE_GRAPH_CAPTURE. Defaults to synthetic (d=24, m=12, rows=1) so both
// FCs take the TensorRT INT8 DQ + matmul fallback; override via
// LITERT_TEST_ROT_{D,M,ROWS}.
TEST(RotatedLinearGraphCaptureTest, Rank4TwoStagePlainFcChain) {
  const int d = EnvInt("LITERT_TEST_ROT_D", 24);
  const int m = EnvInt("LITERT_TEST_ROT_M", 12);
  const int rows = EnvInt("LITERT_TEST_ROT_ROWS", 1);
  SCOPED_TRACE("rank4 plain fc chain d=" + std::to_string(d) +
               " m=" + std::to_string(m) + " rows=" + std::to_string(rows));

  Random random(508);
  const auto make_int8_factor = [&](int n) {
    Factor factor = {tflite::TensorType_INT8, Record::kPerRow, 0.03125f};
    std::vector<int> codes(static_cast<size_t>(n) * n);
    for (int& code : codes) code = random.Int(-4, 4);
    if (n == 1) codes[0] = 3;
    factor.bytes = PackCodes(codes, 8);
    return factor;
  };
  const Factor rot_d = make_int8_factor(d);
  const Factor rot_m = make_int8_factor(m);
  const Model model = BuildRank4PlainRotationChain(rows, d, m, rot_d, rot_m);
  ASSERT_TRUE(model.ok());

  const auto* context = LrtGetCompilerContext();
  const litert::compiler::Subgraph subgraph(context, &model.model->Subgraph(0));
  ASSERT_EQ(subgraph.Ops().size(), 6u);
  for (const auto& op : subgraph.Ops()) {
    ASSERT_TRUE(IsTensorRtOpSupported(op));
  }

  std::vector<float> x(static_cast<size_t>(rows) * d * m);
  for (float& value : x) {
    value = static_cast<float>(random.Int(-100, 100)) / 16.0f;
  }

  std::vector<float> uncaptured;
  RunWholeGraphCaptureOnModel(model, x, &uncaptured);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  const int64_t macs = static_cast<int64_t>(rows) * d * m * (d + m);
  if (macs > 4000000) {
    return;
  }

  reference::Linear linear;
  linear.in_features = d * m;
  linear.d = d;
  linear.m = m;
  linear.rot_d = RotationValues(rot_d, d);
  linear.rot_m = RotationValues(rot_m, m);
  const std::vector<float> expected =
      reference::Rotate(linear, x, rows, reference::Form::kSpec);
  ASSERT_EQ(uncaptured.size(), expected.size());
  const float tolerance = 0.02f * LargestMagnitude(expected);
  ASSERT_GT(tolerance, 0.0f);
  for (size_t i = 0; i < uncaptured.size(); ++i) {
    ASSERT_NEAR(uncaptured[i], expected[i], tolerance) << "at " << i;
  }
  if (d > 1) {
    reference::Linear other = linear;
    other.rot_d = Transposed(linear.rot_d, d);
    EXPECT_GT(LargestDifference(
                  uncaptured,
                  reference::Rotate(other, x, rows, reference::Form::kSpec)),
              4.0f * tolerance);
  }
  if (m > 1) {
    reference::Linear other = linear;
    other.rot_m = Transposed(linear.rot_m, m);
    EXPECT_GT(LargestDifference(
                  uncaptured,
                  reference::Rotate(other, x, rows, reference::Form::kSpec)),
              4.0f * tolerance);
  }
}

}  // namespace
}  // namespace litert::nvidia
