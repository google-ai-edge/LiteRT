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
      EXPECT_EQ(layers.find("rotated_linear_prologue_scale"), std::string::npos)
          << layers;
      EXPECT_EQ(layers.find("rotated_linear_prologue_sum"), std::string::npos)
          << layers;
      if (expect_cuda_product) {
        EXPECT_EQ(layers.find("MatrixMultiply"), std::string::npos) << layers;
        EXPECT_EQ(layers.find("[Matrix Multiply]"), std::string::npos)
            << layers;
      }
    }
  }

  // 2. Two sibling centered INT2 2-stage rotated composites sharing one x:
  // one prologue layer feeds both activation and row_sum (and no dead scale).
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[1], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              prologue_on ? 1u : 0u)
        << layers;
    if (prologue_on) {
      EXPECT_EQ(layers.find("rotated_linear_prologue_scale"), std::string::npos)
          << layers;
      EXPECT_NE(layers.find("rotated_linear_prologue_sum"), std::string::npos)
          << layers;
    }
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

// Stress-tests TensorRT-RTX activation-pool safety and
// FindRotatedLinearRowSumKeys sibling pre-scanning on a 128-row, 14-composite
// residual network containing:
//  - 10 alternating rotated (d=8, m=8) and unrotated (d=0) INT4 residual blocks
//    (each prologue declares 1 output: activation only, zero dead outputs),
//  - Shared-x INT4-then-centered-INT2 sibling pair #1 reusing the same rot_d /
//    rot_m tensors (INT4 lowers first, pre-scan ensures row_sum is emitted),
//  - Shared-x INT4-then-centered-INT2 sibling pair #2 using distinct constant
//    tensors with identical rotation values (tests value-based pre-scan match).
TEST(RotatedLinearGraphTest,
     ChainedMultiLayerWithResidualAndInt4ThenInt2Siblings) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";

  constexpr int kRows = 128;
  constexpr int kDim = 64;
  constexpr int kD = 8;
  constexpr int kM = kDim / kD;
  const artifact::Shape shape = {1, kRows, kDim};

  uint32_t rng_state = 20260408u;
  auto next_int = [&](int lo, int hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng_state >> 16) % span);
  };
  auto make_int4_bytes = [&](int rows, int cols) {
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<uint8_t> bytes(n / 2, 0);
    for (size_t i = 0; i < n; ++i) {
      const int code = next_int(-7, 7);
      bytes[i / 2] |= static_cast<uint8_t>((code & 0xf) << ((i & 1) * 4));
    }
    return bytes;
  };
  auto make_int2_bytes = [&](int rows, int cols) {
    const size_t n = static_cast<size_t>(rows) * cols;
    std::vector<uint8_t> bytes(n / 4, 0);
    for (size_t i = 0; i < n; ++i) {
      const int code = next_int(-2, 1);
      bytes[i / 4] |= static_cast<uint8_t>((code & 0x3) << ((i & 3) * 2));
    }
    return bytes;
  };
  auto make_int8_rot_bytes = [&](int n) {
    std::vector<uint8_t> bytes(static_cast<size_t>(n) * n);
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < n; ++c) {
        // Non-symmetric, positively biased so centered-INT2 row_sum is large.
        const int base = (r == c) ? 40 : (r < c ? 16 : -6);
        const int v = std::max(-120, std::min(120, base + next_int(-12, 12)));
        bytes[static_cast<size_t>(r) * n + c] =
            static_cast<uint8_t>(static_cast<int8_t>(v));
      }
    }
    return bytes;
  };

  auto factor_values = [](const Factor& f, int rows, int cols, int bits) {
    const std::vector<float> codes = reference::UnpackCodes(
        f.bytes.data(), static_cast<size_t>(rows) * cols, bits);
    std::vector<float> scales(rows);
    for (int r = 0; r < rows; ++r) {
      scales[r] = rotated_linear_test::RowScale(f, r);
    }
    return std::make_pair(codes, scales);
  };

  auto eval_composite = [&](const std::vector<float>& in, const Factor& w,
                            int w_bits, bool centered, const Factor* rd,
                            const Factor* rm) {
    reference::Linear lin;
    lin.in_features = kDim;
    lin.out_features = kDim;
    lin.act_quant = reference::ActQuant::kDynamicInt8;
    lin.centered = centered;
    auto [w_codes, w_scales] = factor_values(w, kDim, kDim, w_bits);
    lin.weight = std::move(w_codes);
    lin.scales = std::move(w_scales);
    if (rd != nullptr) {
      lin.d = kD;
      auto [rd_codes, rd_scales] = factor_values(*rd, kD, kD, 8);
      lin.rot_d = reference::Dequantize(rd_codes, kD, kD, rd_scales, {});
    }
    if (rm != nullptr) {
      auto [rm_codes, rm_scales] = factor_values(*rm, kM, kM, 8);
      lin.rot_m = reference::Dequantize(rm_codes, kM, kM, rm_scales, {});
    }
    return reference::Evaluate(lin, in, kRows, ProcessForm());
  };

  // Input x with non-zero DC mean so centered-INT2 row_sum is substantial.
  std::vector<float> x(static_cast<size_t>(kRows) * kDim);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = RoundToBf16(0.5f + static_cast<float>(next_int(-64, 64)) / 128.0f);
  }

  artifact::Builder b;
  const int32_t main_graph = b.NewSubgraph("main");
  const int32_t dummy_body = b.NewSubgraph("dummy_body");
  b.Select(dummy_body);
  const int32_t dummy_x =
      b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, shape));
  b.Output(dummy_x);

  b.Select(main_graph);
  int32_t cur = b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, shape));
  std::vector<float> ref_cur = x;

  auto add_rotated_linear_op = [&](const std::string& tag, int32_t x_tensor,
                                   const Factor& w, int32_t rd_tensor,
                                   int32_t rm_tensor) {
    const int32_t w_tensor =
        rotated_linear_test::internal::AddFactor(b, tag + "_w", w, kDim, kDim);
    std::vector<int32_t> operands = {x_tensor, w_tensor};
    int rot_d_idx = -1;
    int rot_m_idx = -1;
    if (rd_tensor >= 0) {
      rot_d_idx = static_cast<int>(operands.size());
      operands.push_back(rd_tensor);
    }
    if (rm_tensor >= 0) {
      rot_m_idx = static_cast<int>(operands.size());
      operands.push_back(rm_tensor);
    }
    const int32_t out = b.Tensor(tag + "_y", tflite::TensorType_FLOAT32, shape);
    b.Composite("odml.rotated_linear", dummy_body,
                [&](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  if (rot_d_idx >= 0) f->Int("rot_d_idx", rot_d_idx);
                  if (rot_m_idx >= 0) f->Int("rot_m_idx", rot_m_idx);
                },
                operands, {out});
    return out;
  };

  auto add_ref_residual = [](const std::vector<float>& a,
                             const std::vector<float>& c) {
    std::vector<float> sum(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
      sum[i] = RoundToBf16(a[i] + RoundToBf16(c[i]));
    }
    return sum;
  };

  // Blocks 0..9: alternating 2-stage rotated and unrotated INT4 layers + ADD.
  for (int layer = 0; layer < 10; ++layer) {
    const std::string tag = "l" + std::to_string(layer);
    Factor w = Int4PerRow();
    w.scale = 1.0f / 256.0f;
    w.bytes = make_int4_bytes(kDim, kDim);

    const bool rotated = (layer % 2 == 0);
    Factor rd = Int8PerRow();
    Factor rm = Int8PerRow();
    int32_t rd_tensor = -1;
    int32_t rm_tensor = -1;
    if (rotated) {
      rd.scale = 1.0f / 128.0f;
      rd.bytes = make_int8_rot_bytes(kD);
      rm.scale = 1.0f / 128.0f;
      rm.bytes = make_int8_rot_bytes(kM);
      rd_tensor =
          rotated_linear_test::internal::AddFactor(b, tag + "_rd", rd, kD, kD);
      rm_tensor =
          rotated_linear_test::internal::AddFactor(b, tag + "_rm", rm, kM, kM);
    }
    const int32_t y = add_rotated_linear_op(tag, cur, w, rd_tensor, rm_tensor);
    cur = b.AddF(cur, y, shape);
    const std::vector<float> ref_y =
        eval_composite(ref_cur, w, 4, /*centered=*/false,
                       rotated ? &rd : nullptr, rotated ? &rm : nullptr);
    ref_cur = add_ref_residual(ref_cur, ref_y);
  }

  // Block 10: shared-x INT4-then-centered-INT2 sibling pair #1 (same tensors).
  {
    Factor rd = Int8PerRow();
    rd.scale = 1.0f / 128.0f;
    rd.bytes = make_int8_rot_bytes(kD);
    Factor rm = Int8PerRow();
    rm.scale = 1.0f / 128.0f;
    rm.bytes = make_int8_rot_bytes(kM);
    const int32_t rd_t =
        rotated_linear_test::internal::AddFactor(b, "s1_rd", rd, kD, kD);
    const int32_t rm_t =
        rotated_linear_test::internal::AddFactor(b, "s1_rm", rm, kM, kM);

    Factor w_int4 = Int4PerRow();
    w_int4.scale = 1.0f / 256.0f;
    w_int4.bytes = make_int4_bytes(kDim, kDim);
    Factor w_int2 = Int2PerRow();
    w_int2.scale = 1.0f / 64.0f;
    w_int2.bytes = make_int2_bytes(kDim, kDim);

    const int32_t y_int4 =
        add_rotated_linear_op("s1_int4", cur, w_int4, rd_t, rm_t);
    const int32_t y_int2 =
        add_rotated_linear_op("s1_int2", cur, w_int2, rd_t, rm_t);
    cur = b.AddF(b.AddF(cur, y_int4, shape), y_int2, shape);

    const std::vector<float> ref_y4 =
        eval_composite(ref_cur, w_int4, 4, /*centered=*/false, &rd, &rm);
    const std::vector<float> ref_y2 =
        eval_composite(ref_cur, w_int2, 2, /*centered=*/true, &rd, &rm);
    ref_cur = add_ref_residual(add_ref_residual(ref_cur, ref_y4), ref_y2);
  }

  // Block 11: shared-x INT4-then-centered-INT2 sibling pair #2 (distinct
  // constant tensors with identical rotation values).
  {
    Factor rd = Int8PerRow();
    rd.scale = 1.0f / 128.0f;
    rd.bytes = make_int8_rot_bytes(kD);
    Factor rm = Int8PerRow();
    rm.scale = 1.0f / 128.0f;
    rm.bytes = make_int8_rot_bytes(kM);
    const int32_t rd_a =
        rotated_linear_test::internal::AddFactor(b, "s2_rd_a", rd, kD, kD);
    const int32_t rm_a =
        rotated_linear_test::internal::AddFactor(b, "s2_rm_a", rm, kM, kM);
    const int32_t rd_b =
        rotated_linear_test::internal::AddFactor(b, "s2_rd_b", rd, kD, kD);
    const int32_t rm_b =
        rotated_linear_test::internal::AddFactor(b, "s2_rm_b", rm, kM, kM);

    Factor w_int4 = Int4PerRow();
    w_int4.scale = 1.0f / 256.0f;
    w_int4.bytes = make_int4_bytes(kDim, kDim);
    Factor w_int2 = Int2PerRow();
    w_int2.scale = 1.0f / 64.0f;
    w_int2.bytes = make_int2_bytes(kDim, kDim);

    const int32_t y_int4 =
        add_rotated_linear_op("s2_int4", cur, w_int4, rd_a, rm_a);
    const int32_t y_int2 =
        add_rotated_linear_op("s2_int2", cur, w_int2, rd_b, rm_b);
    cur = b.AddF(b.AddF(cur, y_int4, shape), y_int2, shape);

    const std::vector<float> ref_y4 =
        eval_composite(ref_cur, w_int4, 4, /*centered=*/false, &rd, &rm);
    const std::vector<float> ref_y2 =
        eval_composite(ref_cur, w_int2, 2, /*centered=*/true, &rd, &rm);
    ref_cur = add_ref_residual(add_ref_residual(ref_cur, ref_y4), ref_y2);
  }
  b.Output(cur);

  Model model;
  model.bytes = b.Pack();
  auto loaded = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
  ASSERT_TRUE(loaded.HasValue());
  model.model = std::move(*loaded);

  std::string layers;
  const std::vector<std::vector<float>> results = RunEngine(model, x, &layers);
  ASSERT_EQ(results.size(), 1u);

  const bool prologue_on = RotatedLinearPrologueEnabled();
  const size_t expected_prologues =
      !prologue_on ? 0u : (ProcessForm() == reference::Form::kFloat ? 7u : 12u);
  EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
            expected_prologues)
      << layers;
  if (prologue_on) {
    EXPECT_EQ(layers.find("rotated_linear_prologue_scale"), std::string::npos)
        << layers;
    EXPECT_NE(layers.find("rotated_linear_prologue_sum"), std::string::npos)
        << layers;
  }

  const std::vector<float>& got = results[0];
  ASSERT_EQ(got.size(), ref_cur.size());
  const float scale_mag = LargestMagnitude(ref_cur);
  ASSERT_GT(scale_mag, 0.5f);
  const float max_diff = LargestDifference(got, ref_cur);
  EXPECT_LE(max_diff, 0.05f * scale_mag)
      << "max_diff=" << max_diff << " scale_mag=" << scale_mag;
}

}  // namespace
}  // namespace litert::nvidia
