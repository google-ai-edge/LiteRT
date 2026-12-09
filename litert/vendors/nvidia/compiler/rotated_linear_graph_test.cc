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

// The lowering of the odml.rotated_linear composite
// (rotated_linear_lowering.inc): the models of rotated_linear_graph_cases.h,
// each with one composite at small sizes, are compiled, run, and held to the
// host reference (rotated_linear_reference.h).
//
// The switches of the lowering are read once per process, so the targets of
// this file differ in their environment and the tests read the switches for
// what to expect: the form of dynamic_int8
// (LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8), the product in
// TensorRT's layers (LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS=0), and
// the composite declined (LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR=0).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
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
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

namespace reference = rotated_linear_reference;

using rotated_linear_cases::AsBf16;
using rotated_linear_cases::Case;
using rotated_linear_cases::ExactCase;
using rotated_linear_cases::LargestDifference;
using rotated_linear_cases::LargestMagnitude;
using rotated_linear_cases::ReferenceOf;
using rotated_linear_cases::RoundToBf16;
using rotated_linear_cases::Transposed;
using rotated_linear_test::Build;
using rotated_linear_test::Factor;
using rotated_linear_test::Int2PerRow;
using rotated_linear_test::Int4PerRow;
using rotated_linear_test::Int8PerRow;
using rotated_linear_test::Model;
using rotated_linear_test::Record;

// The form of dynamic_int8 this process lowers in.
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

bool Declined() { return !RotatedLinearEnvSwitches().enabled; }

size_t CountSubstring(const std::string& haystack, const std::string& needle) {
  if (needle.empty()) return 0;
  size_t count = 0;
  size_t pos = 0;
  while ((pos = haystack.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

bool ProcessUsesCudaInt2Gemm() {
  const char* predeq =
      std::getenv("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS");
  if (predeq != nullptr && std::strcmp(predeq, "0") == 0) return false;
  const char* gemm = std::getenv("LITERT_NVIDIA_TENSORRT_CUDA_GEMM");
  if (gemm != nullptr &&
      (std::strcmp(gemm, "0") == 0 || std::strcmp(gemm, "gated") == 0)) {
    return false;
  }
  return true;
}

// The IEEE 754 FLOAT16 bits nearest to `value` (ties to even).
uint16_t FloatToHalf(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  const uint32_t mantissa = bits & 0x7fffffu;
  if (exponent >= 31) {
    if (((bits >> 23) & 0xffu) == 0xffu && mantissa != 0) {
      return static_cast<uint16_t>(sign | 0x7e00u);
    }
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    const uint32_t full = mantissa | 0x800000u;
    const int shift = 14 - exponent;
    uint32_t sub = full >> shift;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rest = full & ((1u << shift) - 1u);
    if (rest > half || (rest == half && (sub & 1u) != 0)) ++sub;
    return static_cast<uint16_t>(sign | sub);
  }
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1fffu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u) != 0)) ++half;
  return static_cast<uint16_t>(sign | half);
}

// The bytes of `values` in the engine's float type `type`, empty for a type
// that is not FLOAT32, BF16, or FLOAT16.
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
  } else if (type == nvinfer1::DataType::kHALF) {
    bytes.resize(values.size() * 2);
    for (size_t i = 0; i < values.size(); ++i) {
      const uint16_t half = FloatToHalf(values[i]);
      std::memcpy(bytes.data() + 2 * i, &half, sizeof(half));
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
  } else if (type == nvinfer1::DataType::kHALF) {
    values.resize(bytes.size() / 2);
    for (size_t i = 0; i < values.size(); ++i) {
      uint16_t half = 0;
      std::memcpy(&half, bytes.data() + 2 * i, sizeof(half));
      values[i] = reference::HalfToFloat(half);
    }
  }
  return values;
}

// Compiles the main graph of `model` and runs it on `x` (the values of x in
// its order). The results of the graph in its order, as floats: empty after
// a failure, which fails the test. When `layers_out` is non-null, writes the
// engine inspector's one-line layer list to it.
std::vector<std::vector<float>> RunEngine(const Model& model,
                                          const std::vector<float>& x,
                                          std::string* layers_out = nullptr) {
  const auto* context = LrtGetCompilerContext();
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(context, &model.model->Subgraph(0)));
  if (!built.HasValue()) {
    ADD_FAILURE() << "the graph does not build: " << built.Error().Message();
    return {};
  }
  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  if (runtime == nullptr) {
    ADD_FAILURE() << "no TensorRT runtime";
    return {};
  }
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  if (engine == nullptr) {
    ADD_FAILURE() << "the engine does not load";
    return {};
  }
  if (layers_out != nullptr) {
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    if (inspector == nullptr) {
      ADD_FAILURE() << "no TensorRT engine inspector";
      return {};
    }
    *layers_out = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
  }
  std::unique_ptr<nvinfer1::IExecutionContext> execution(
      engine->createExecutionContext());
  if (execution == nullptr || built->input_names.size() != 1 ||
      built->output_names.empty()) {
    ADD_FAILURE() << "the engine does not have one input and results";
    return {};
  }
  const auto count_of = [&](const std::string& name) {
    const auto dims = engine->getTensorShape(name.c_str());
    size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) count *= dims.d[i];
    return count;
  };
  const std::string& input = built->input_names[0];
  const std::vector<uint8_t> input_bytes =
      ToEngineBytes(x, engine->getTensorDataType(input.c_str()));
  if (input_bytes.empty() || count_of(input) != x.size()) {
    ADD_FAILURE() << "the engine's input is not FLOAT32, BF16, or FLOAT16 of "
                     "the size of x";
    return {};
  }
  // The device buffers: the input, then each result.
  std::vector<void*> buffers;
  std::vector<std::vector<uint8_t>> output_bytes;
  std::vector<nvinfer1::DataType> output_types;
  bool ok = true;
  const auto allocate = [&](const std::string& name, size_t bytes) {
    void* buffer = nullptr;
    ok = ok && cudaMalloc(&buffer, bytes) == cudaSuccess &&
         execution->setTensorAddress(name.c_str(), buffer);
    buffers.push_back(buffer);
  };
  allocate(input, input_bytes.size());
  for (const std::string& output : built->output_names) {
    const nvinfer1::DataType type = engine->getTensorDataType(output.c_str());
    if (type != nvinfer1::DataType::kFLOAT &&
        type != nvinfer1::DataType::kBF16 &&
        type != nvinfer1::DataType::kHALF) {
      ADD_FAILURE() << "a result of the engine is not FLOAT32, BF16, or "
                       "FLOAT16";
      ok = false;
      break;
    }
    output_types.push_back(type);
    output_bytes.emplace_back(count_of(output) *
                              (type == nvinfer1::DataType::kFLOAT ? 4 : 2));
    allocate(output, output_bytes.back().size());
  }
  cudaStream_t stream = nullptr;
  ok = ok &&
       cudaMemcpy(buffers[0], input_bytes.data(), input_bytes.size(),
                  cudaMemcpyHostToDevice) == cudaSuccess &&
       cudaStreamCreate(&stream) == cudaSuccess &&
       execution->enqueueV3(stream) &&
       cudaStreamSynchronize(stream) == cudaSuccess;
  for (size_t i = 0; ok && i < output_bytes.size(); ++i) {
    ok = cudaMemcpy(output_bytes[i].data(), buffers[i + 1],
                    output_bytes[i].size(),
                    cudaMemcpyDeviceToHost) == cudaSuccess;
  }
  if (stream != nullptr) {
    cudaStreamDestroy(stream);
  }
  for (void* buffer : buffers) {
    cudaFree(buffer);
  }
  if (!ok) {
    ADD_FAILURE() << "the engine does not run";
    return {};
  }
  std::vector<std::vector<float>> results;
  for (size_t i = 0; i < output_bytes.size(); ++i) {
    results.push_back(FromEngineBytes(output_bytes[i], output_types[i]));
  }
  return results;
}

// Builds the model of `c`, checks that the plugin takes its composites as
// the partition function would see them, runs it, and holds each result to
// the reference in the form of the process, within the case's tolerance.
// With a rotation, also checks that a result is not that of a transposed
// factor (rotated_linear_graph_cases_test holds that the data tells them
// apart by five tolerances).
void RunAndCompare(const Case& c, std::string* layers_out = nullptr) {
  SCOPED_TRACE(c.name);
  const Model model = Build(c.spec);
  ASSERT_TRUE(model.ok());
  {
    const ScopedDecompositionSource source(model.Get());
    const auto composites = model.Composites();
    ASSERT_EQ(composites.size(), c.composites());
    for (const auto& composite : composites) {
      const TensorRtTrackedOp tracked = DescribeTrackedTensorRtOp(composite);
      ASSERT_STREQ(tracked.kind, kRotatedLinearCompositeName);
      ASSERT_STREQ(tracked.reject_reason, nullptr);
      ASSERT_TRUE(IsTensorRtOpSupported(composite));
    }
  }
  const std::vector<std::vector<float>> results =
      RunEngine(model, c.x, layers_out);
  ASSERT_EQ(results.size(), c.composites());
  for (size_t copy = 0; copy < results.size(); ++copy) {
    SCOPED_TRACE("composite " + std::to_string(copy));
    const std::vector<float>& y = results[copy];
    const std::vector<float> expected = c.Expected(ProcessForm(), copy);
    ASSERT_EQ(y.size(), expected.size());
    const float tolerance = c.tolerance() * LargestMagnitude(expected);
    if (c.spec.out_scale > 0.0f) {
      reference::Linear unquantized = ReferenceOf(c.spec, copy);
      unquantized.out_scale = 0.0f;
      const std::vector<float> v =
          reference::Evaluate(unquantized, c.x, c.rows(), ProcessForm());
      ASSERT_EQ(v.size(), y.size());
      const float step = c.spec.out_scale;
      for (size_t i = 0; i < y.size(); ++i) {
        const float grid = y[i] / step;
        ASSERT_NEAR(grid, std::round(grid), 1e-3f) << "off grid at " << i;
        ASSERT_GE(std::round(grid), -128.0f) << "at " << i;
        ASSERT_LE(std::round(grid), 127.0f) << "at " << i;
        const float clamped =
            std::min(std::max(v[i], -128.0f * step), 127.0f * step);
        ASSERT_NEAR(y[i], clamped, 0.5f * step + tolerance) << "at " << i;
      }
    } else {
      for (size_t i = 0; i < y.size(); ++i) {
        ASSERT_NEAR(y[i], expected[i], tolerance) << "at " << i;
      }
    }
    const reference::Linear linear = ReferenceOf(c.spec, copy);
    if (linear.d > 1) {
      reference::Linear other = linear;
      other.rot_d = Transposed(linear.rot_d, linear.d);
      EXPECT_GT(LargestDifference(y, reference::Evaluate(other, c.x, c.rows(),
                                                         ProcessForm())),
                4.0f * tolerance)
          << "the result is that of the transposed rot_d";
    }
    if (!linear.rot_m.empty() && linear.m > 1) {
      reference::Linear other = linear;
      other.rot_m = Transposed(linear.rot_m, linear.m);
      EXPECT_GT(LargestDifference(y, reference::Evaluate(other, c.x, c.rows(),
                                                         ProcessForm())),
                4.0f * tolerance)
          << "the result is that of the transposed rot_m";
    }
  }
}

TEST(RotatedLinearGraphTest, TheSwitchDeclinesTheComposite) {
  const Case c = rotated_linear_cases::MatrixCases().back();
  const Model model = Build(c.spec);
  ASSERT_TRUE(model.ok());
  const ScopedDecompositionSource source(model.Get());
  const TensorRtTrackedOp tracked =
      DescribeTrackedTensorRtOp(model.Composite());
  ASSERT_STREQ(tracked.kind, kRotatedLinearCompositeName);
  if (Declined()) {
    EXPECT_FALSE(IsTensorRtOpSupported(model.Composite()));
    EXPECT_STREQ(tracked.reject_reason, "switch_off");
  } else {
    EXPECT_TRUE(IsTensorRtOpSupported(model.Composite()));
    EXPECT_STREQ(tracked.reject_reason, nullptr);
  }
  // The ops of the decomposition are not of the tracked kind.
  for (const auto& op : model.BodyGraph().Ops()) {
    EXPECT_EQ(DescribeTrackedTensorRtOp(op).kind, nullptr);
  }
}

TEST(RotatedLinearGraphTest, WithoutItsDecompositionAnInt2WeightIsDeclined) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  const Model model = Build(ExactCase(Int2PerRow()).spec);
  ASSERT_TRUE(model.ok());
  // No model of a partition call.
  EXPECT_FALSE(IsTensorRtOpSupported(model.Composite()));
  EXPECT_STREQ(DescribeTrackedTensorRtOp(model.Composite()).reject_reason,
               "decomposition_unavailable");
  const ScopedDecompositionSource source(model.Get());
  EXPECT_TRUE(IsTensorRtOpSupported(model.Composite()));
}

// Rotations, activation quantizations, weight types and rows.
TEST(RotatedLinearGraphTest, MatchesTheReference) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  for (const Case& c : rotated_linear_cases::MatrixCases()) {
    RunAndCompare(c);
  }
}

TEST(RotatedLinearGraphTest, ACenteredInt2WeightAddsItsTerm) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  for (const Case& c : rotated_linear_cases::CenteredCases()) {
    RunAndCompare(c);
  }
}

TEST(RotatedLinearGraphTest, TakesTheOtherOperandsAndAttributes) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  for (const Case& c : rotated_linear_cases::OperandCases()) {
    RunAndCompare(c);
  }
}

TEST(RotatedLinearGraphTest, TakesOtherShapes) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  for (const Case& c : rotated_linear_cases::ShapeCases()) {
    RunAndCompare(c);
  }
}

// Several composites of one x: the lowering rotates and quantizes it once,
// and each composite has the result it has alone.
TEST(RotatedLinearGraphTest, CompositesOfOneXShareItsActivations) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  for (const Case& c : rotated_linear_cases::SharedCases()) {
    RunAndCompare(c);
  }
}

// The exact model of rotated_linear_graph_cases.h: its results are values
// BF16 holds, three different ones for the three forms of dynamic_int8, so
// the engine's are equal to those of the form of this process.
TEST(RotatedLinearGraphTest, TheFormOfDynamicInt8IsExact) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  for (const Factor& weight :
       {Int4PerRow(), Int8PerRow(),
        Factor{tflite::TensorType_INT4, Record::kPerTensor}}) {
    const Case exact = ExactCase(weight);
    SCOPED_TRACE(exact.name);
    const Model model = Build(exact.spec);
    ASSERT_TRUE(model.ok());
    const std::vector<std::vector<float>> results = RunEngine(model, exact.x);
    ASSERT_EQ(results.size(), 1u);
    const std::vector<float>& y = results[0];
    // The reference on x as the engine reads it.
    const std::vector<float> expected = reference::Evaluate(
        ReferenceOf(exact.spec), AsBf16(exact.x), 2, ProcessForm());
    ASSERT_EQ(y.size(), expected.size());
    for (size_t i = 0; i < y.size(); ++i) {
      EXPECT_EQ(y[i], expected[i]) << "at " << i;
    }
  }
}

// The same model with INT2 codes: each result adds 0.5 * scale times the sum
// of its row of the rotated x, which has more bits than BF16 holds.
TEST(RotatedLinearGraphTest, ACenteredWeightIsExactToABf16Unit) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  const Case exact = ExactCase(Int2PerRow());
  const Model model = Build(exact.spec);
  ASSERT_TRUE(model.ok());
  const std::vector<std::vector<float>> results = RunEngine(model, exact.x);
  ASSERT_EQ(results.size(), 1u);
  const std::vector<float>& y = results[0];
  const std::vector<float> expected = reference::Evaluate(
      ReferenceOf(exact.spec), AsBf16(exact.x), 2, ProcessForm());
  ASSERT_EQ(y.size(), expected.size());
  for (size_t i = 0; i < y.size(); ++i) {
    // rotated_linear_graph_cases_test holds that the term is more than 8 of
    // these units.
    const float unit = std::fabs(RoundToBf16(expected[i])) / 128.0f;
    EXPECT_NEAR(y[i], expected[i], unit) << "at " << i;
  }
}

// Centered INT2 weights over GEMM rows (rows % 128 == 0, K % 64 == 0,
// N % 2 == 0) widen to INT4 nibbles and run through the CUDA INT4 GEMM
// (FP16 tensor-core path at K=64, INT8 tensor-core path at K=128) while
// non-GEMM shapes (rows=16 or K=32) continue to fall back cleanly.
TEST(RotatedLinearGraphTest, CenteredInt2GemmRowsUseCudaInt4Gemm) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  const bool expect_cuda_gemm = ProcessUsesCudaInt2Gemm();

  for (const Case& c : {rotated_linear_cases::CaptureCenteredInt2128Rows(),
                        rotated_linear_cases::CaptureCenteredInt2GemmK64(),
                        rotated_linear_cases::CaptureCenteredInt2GemmK128()}) {
    SCOPED_TRACE(c.name);
    const Model model = Build(c.spec);
    ASSERT_TRUE(model.ok());
    std::string layers;
    const std::vector<std::vector<float>> results =
        RunEngine(model, c.x, &layers);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(
        layers.find("cuda_subbyte_gemv_int2_as_int4_") != std::string::npos,
        expect_cuda_gemm)
        << layers;
    const std::vector<float>& y = results[0];
    const std::vector<float> expected = c.Expected(ProcessForm());
    ASSERT_EQ(y.size(), expected.size());
    const float tolerance = c.tolerance() * LargestMagnitude(expected);
    for (size_t i = 0; i < y.size(); ++i) {
      ASSERT_NEAR(y[i], expected[i], tolerance) << "at " << i;
    }
    const reference::Linear linear = ReferenceOf(c.spec);
    if (linear.d > 1) {
      reference::Linear other = linear;
      other.rot_d = Transposed(linear.rot_d, linear.d);
      EXPECT_GT(LargestDifference(y, reference::Evaluate(other, c.x, c.rows(),
                                                         ProcessForm())),
                4.0f * tolerance);
    }
    if (!linear.rot_m.empty() && linear.m > 1) {
      reference::Linear other = linear;
      other.rot_m = Transposed(linear.rot_m, linear.m);
      EXPECT_GT(LargestDifference(y, reference::Evaluate(other, c.x, c.rows(),
                                                         ProcessForm())),
                4.0f * tolerance);
    }
  }

  // Exactness check across all 4 INT2 codes {-2, -1, 0, +1} in all 4 2-bit
  // positions of a byte on the widened INT2->INT4 GEMM path.
  {
    const Case exact = rotated_linear_cases::ExactCenteredInt2GemmCase();
    SCOPED_TRACE(exact.name);
    const Model model = Build(exact.spec);
    ASSERT_TRUE(model.ok());
    std::string layers;
    const std::vector<std::vector<float>> results =
        RunEngine(model, exact.x, &layers);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(
        layers.find("cuda_subbyte_gemv_int2_as_int4_") != std::string::npos,
        expect_cuda_gemm)
        << layers;
    const std::vector<float>& y = results[0];
    const std::vector<float> expected = exact.Expected(ProcessForm());
    ASSERT_EQ(y.size(), expected.size());
    for (size_t i = 0; i < y.size(); ++i) {
      EXPECT_EQ(y[i], expected[i]) << "at " << i;
    }
  }

  // Non-GEMM shapes (rows % 128 != 0 and K % 64 != 0) must fall back cleanly.
  for (const Case& c : {rotated_linear_cases::CenteredInt2NonGemmRows(),
                        rotated_linear_cases::CenteredInt2NonGemmK()}) {
    SCOPED_TRACE(c.name);
    const Model model = Build(c.spec);
    ASSERT_TRUE(model.ok());
    std::string layers;
    const std::vector<std::vector<float>> results =
        RunEngine(model, c.x, &layers);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(layers.find("cuda_subbyte_gemv_int2_as_int4_"), std::string::npos)
        << layers;
    const std::vector<float>& y = results[0];
    const std::vector<float> expected = c.Expected(ProcessForm());
    ASSERT_EQ(y.size(), expected.size());
    const float tolerance = c.tolerance() * LargestMagnitude(expected);
    for (size_t i = 0; i < y.size(); ++i) {
      ASSERT_NEAR(y[i], expected[i], tolerance) << "at " << i;
    }
  }
}

// Verifies the fused LiteRtNvidiaRotatedLinearPrologue wiring via
// IEngineInspector: shared across sibling composites, used for rotated and
// unrotated dynamic_int8 (and rotated act_quant="none"), skipped for unrotated
// float/none, static_int8, unsupported shapes (d > 256), and when
// LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_PROLOGUE=0.
TEST(RotatedLinearGraphTest, ProloguePluginReplacesRotationAndQuantizerLayers) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  const bool prologue_on = RotatedLinearPrologueEnabled();
  const bool expect_cuda_product = ProcessUsesCudaInt2Gemm();

  // 1. Three sibling 2-stage rotated dynamic_int8 composites sharing one x:
  // exactly one shared prologue layer and zero FP32 rotation matmul layers.
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[0], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              prologue_on ? 1u : 0u)
        << layers;
    if (prologue_on) {
      EXPECT_EQ(layers.find("rotated_linear_rot_d"), std::string::npos)
          << layers;
      EXPECT_EQ(layers.find("rotated_linear_rot_m"), std::string::npos)
          << layers;
      if (expect_cuda_product) {
        EXPECT_EQ(layers.find("MatrixMultiply"), std::string::npos) << layers;
        EXPECT_EQ(layers.find("[Matrix Multiply]"), std::string::npos)
            << layers;
      }
    }
  }

  // 2. Two sibling centered INT2 2-stage rotated composites sharing one x:
  // one prologue layer feeds both activation and row_sum.
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[1], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              prologue_on ? 1u : 0u)
        << layers;
  }

  // 3. Unrotated dynamic_int8: uses prologue (d=0, quant=kMain) in spec and
  // reference forms; skipped in float form and when prologue is disabled.
  {
    const Case c = rotated_linear_cases::CaptureControlOneRow();
    std::string layers;
    RunAndCompare(c, &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const bool expect_prologue =
        prologue_on && ProcessForm() != reference::Form::kFloat;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              expect_prologue ? 1u : 0u)
        << layers;
  }

  // 4. Unrotated act_quant="none" never emits a prologue.
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[2], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
        << layers;
  }

  // 5. Rotated act_quant="none" (1-stage) uses prologue (quant=kNone) when on.
  {
    std::string layers;
    RunAndCompare(rotated_linear_cases::RotatedNoneOneRow(), &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              prologue_on ? 1u : 0u)
        << layers;
  }

  // 6. static_int8 always stays on the TensorRT-layer path.
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[3], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
        << layers;
  }

  // 7. Shape outside prologue Supports limits (d = 272 > 256) falls back
  // cleanly to the TensorRT-layer path even when prologue is enabled.
  {
    std::string layers;
    RunAndCompare(rotated_linear_cases::PrologueFallbackD272(), &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
        << layers;
  }
}

}  // namespace
}  // namespace litert::nvidia
