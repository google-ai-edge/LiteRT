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

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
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
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"
#include "litert/vendors/nvidia/windows_compat.h"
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

bool RotatedLinearGemmGroupsEnvEnabled() {
  const char* value =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS");
  return value == nullptr || std::strcmp(value, "0") != 0;
}

bool ExpectRotatedLinearGemmGroup(bool prologue_on, bool expect_cuda_product) {
  const char* slots = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS");
  const bool slots_on = slots != nullptr && std::atoi(slots) >= 2;
  return prologue_on && expect_cuda_product &&
         RotatedLinearGemmGroupsEnvEnabled() && !slots_on &&
         ProcessForm() == reference::Form::kSpec &&
         LiteRtNvidiaRotatedLinearGemmAvailable();
}

// Centered INT2 weights over GEMM rows (rows % 128 == 0, K % 64 == 0,
// N % 2 == 0) take LiteRtNvidiaRotatedLinearGemmGroup when K % 128 == 0 and
// prefill GEMM groups are active, widen to INT4 nibbles on the CUDA INT4 GEMM
// otherwise, and fall back cleanly on non-GEMM shapes (rows=16 or K=32).
TEST(RotatedLinearGraphTest, CenteredInt2GemmRowsUseCudaInt4Gemm) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  const bool expect_cuda_gemm = ProcessUsesCudaInt2Gemm();
  const bool expect_gemm_group_k128 = ExpectRotatedLinearGemmGroup(
      RotatedLinearPrologueEnabled(), expect_cuda_gemm);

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
    const bool expect_gemm_group =
        expect_gemm_group_k128 && c.spec.x_shape.back() % 128 == 0;
    if (expect_gemm_group) {
      EXPECT_NE(layers.find("LiteRtNvidiaRotatedLinearGemmGroup"),
                std::string::npos)
          << layers;
      EXPECT_EQ(layers.find("cuda_subbyte_gemv_int2_as_int4_"),
                std::string::npos)
          << layers;
    } else {
      EXPECT_EQ(
          layers.find("cuda_subbyte_gemv_int2_as_int4_") != std::string::npos,
          expect_cuda_gemm)
          << layers;
    }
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

bool RotatedLinearGroupsEnvEnabled() {
  const char* value =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS");
  return value == nullptr || std::strcmp(value, "0") != 0;
}

bool ExpectRotatedLinearGroup(bool prologue_on, bool expect_cuda_product) {
  const char* slots = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS");
  const bool slots_on = slots != nullptr && std::atoi(slots) >= 2;
  return prologue_on && expect_cuda_product &&
         RotatedLinearGroupsEnvEnabled() && !slots_on &&
         ProcessForm() == reference::Form::kSpec;
}

// Verifies the fused LiteRtNvidiaRotatedLinearGroup / Prologue wiring via
// IEngineInspector: small-batch dynamic_int8 composites lower into one
// LiteRtNvidiaRotatedLinearGroup plugin per source x (when enabled and CUDA
// GEMV is active), while non-grouped forms keep
// LiteRtNvidiaRotatedLinearPrologue (e.g. rotated act_quant="none", prefill
// rows, GROUPS=0, or TRT product mode), and unrotated float/none, static_int8,
// unsupported shapes (d > 256), and
// LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_PROLOGUE=0 stay on TRT layers.
TEST(RotatedLinearGraphTest, ProloguePluginReplacesRotationAndQuantizerLayers) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  const bool prologue_on = RotatedLinearPrologueEnabled();
  const bool expect_cuda_product = ProcessUsesCudaInt2Gemm();
  const bool expect_group =
      ExpectRotatedLinearGroup(prologue_on, expect_cuda_product);

  // 1. Three sibling 2-stage rotated dynamic_int8 composites sharing one x
  // (rows = 8): one group plugin when grouped, else one shared prologue + 3
  // GEMV plugins, with zero FP32 rotation matmul / quantizer layers.
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[0], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"),
              expect_group ? 1u : 0u)
        << layers;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              (prologue_on && !expect_group) ? 1u : 0u)
        << layers;
    if (prologue_on) {
      EXPECT_EQ(layers.find("Reduce"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Minr"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Maxr"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Roun"), std::string::npos) << layers;
      if (expect_cuda_product) {
        EXPECT_EQ(CountSubstring(layers, "cuda_subbyte_gemv"),
                  expect_group ? 0u : 3u)
            << layers;
        EXPECT_EQ(layers.find("MatrixMultiply"), std::string::npos) << layers;
        EXPECT_EQ(layers.find("[Matrix Multiply]"), std::string::npos)
            << layers;
      }
    }
  }

  // 2. Two sibling centered INT2 2-stage rotated composites sharing one x
  // (rows = 1): one group plugin when grouped (in-kernel epilogue), else one
  // shared prologue + 2 GEMV plugins, with zero Reduce/Sum/quantizer layers.
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[1], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"),
              expect_group ? 1u : 0u)
        << layers;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              (prologue_on && !expect_group) ? 1u : 0u)
        << layers;
    if (prologue_on) {
      EXPECT_EQ(layers.find("Reduce"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Minr"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Maxr"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Roun"), std::string::npos) << layers;
      if (expect_cuda_product) {
        // Myelin lowers TRT matmuls to MulSum when PREDEQUANTIZE_FC_WEIGHTS=0.
        EXPECT_EQ(layers.find("Sum"), std::string::npos) << layers;
        EXPECT_EQ(CountSubstring(layers, "cuda_subbyte_gemv"),
                  expect_group ? 0u : 2u)
            << layers;
        EXPECT_EQ(layers.find("MatrixMultiply"), std::string::npos) << layers;
        EXPECT_EQ(layers.find("[Matrix Multiply]"), std::string::npos)
            << layers;
      }
    }
  }

  // 3. Unrotated dynamic_int8 (rows = 1): uses group plugin when grouped
  // (eliminating the standalone pure-quantizer prologue launch), else prologue
  // in spec/reference forms, skipped in float form and when prologue is off.
  {
    const Case c = rotated_linear_cases::CaptureControlOneRow();
    std::string layers;
    RunAndCompare(c, &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const bool expect_prologue = prologue_on && !expect_group &&
                                 ProcessForm() != reference::Form::kFloat;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"),
              expect_group ? 1u : 0u)
        << layers;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              expect_prologue ? 1u : 0u)
        << layers;
  }

  // 4. Unrotated act_quant="none" never emits a group or prologue.
  {
    const std::vector<Case> shared = rotated_linear_cases::SharedCases();
    std::string layers;
    RunAndCompare(shared[2], &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"), 0u)
        << layers;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
        << layers;
  }

  // 5. Rotated act_quant="none" (1-stage) uses prologue (quant=kNone) when on,
  // never a group (groups are dynamic_int8 only).
  {
    std::string layers;
    RunAndCompare(rotated_linear_cases::RotatedNoneOneRow(), &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"), 0u)
        << layers;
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
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"), 0u)
        << layers;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
        << layers;
  }

  // 7. Shape outside rotation/prologue Supports limits (d = 272 > 256) falls
  // back cleanly to the TensorRT-layer path.
  {
    std::string layers;
    RunAndCompare(rotated_linear_cases::PrologueFallbackD272(), &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"), 0u)
        << layers;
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
  const bool expect_cuda_product = ProcessUsesCudaInt2Gemm();
  const size_t expected_prologues =
      !prologue_on ? 0u : (ProcessForm() == reference::Form::kFloat ? 7u : 12u);
  EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
            expected_prologues)
      << layers;
  if (prologue_on) {
    const char* centered_env =
        std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_CENTERED_GEMM");
    const bool centered_gemm_on =
        centered_env == nullptr || std::strcmp(centered_env, "0") != 0;
    EXPECT_EQ(layers.find("Minr"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("Maxr"), std::string::npos) << layers;
    EXPECT_EQ(layers.find("Roun"), std::string::npos) << layers;
    if (expect_cuda_product) {
      // The 2 centered INT2 products widen to the CUDA INT4 GEMM; whether the
      // 12 small INT4 products take the CUDA GEMM or TensorRT's matmul depends
      // on the device-fill heuristic and is covered by the numeric check below.
      // Widened centered INT2 prefill GEMMs emit a Reduce(kSUM) over carried
      // activations for the residual (row_sum - sum(carried)) when enabled;
      // with =0 no Reduce/Sum layers remain.
      EXPECT_EQ(CountSubstring(layers, "cuda_subbyte_gemv_int2_as_int4_"), 2u)
          << layers;
      EXPECT_EQ(layers.find("rotated_linear_rot_"), std::string::npos)
          << layers;
      EXPECT_EQ(layers.find("MulSum"), std::string::npos) << layers;
      if (!centered_gemm_on) {
        EXPECT_EQ(layers.find("Reduce"), std::string::npos) << layers;
        EXPECT_EQ(layers.find("Sum"), std::string::npos) << layers;
      }
    } else {
      EXPECT_EQ(layers.find("Reduce"), std::string::npos) << layers;
    }
  }

  const std::vector<float>& got = results[0];
  ASSERT_EQ(got.size(), ref_cur.size());
  const float scale_mag = LargestMagnitude(ref_cur);
  ASSERT_GT(scale_mag, 0.5f);
  const float max_diff = LargestDifference(got, ref_cur);
  EXPECT_LE(max_diff, 0.05f * scale_mag)
      << "max_diff=" << max_diff << " scale_mag=" << scale_mag;
}

struct MappedDummyFile {
  std::string path;
  void* mapping = nullptr;
  size_t size = 0;

  bool Create(const std::string& prefix) {
    constexpr size_t kSize = 4096;
    const std::vector<uint8_t> zeros(kSize, 0);
    path = ::testing::TempDir() + "/" + prefix + ".XXXXXX";
    const int fd = mkstemp(path.data());
    if (fd < 0) return false;
#ifdef _WIN32
    const ssize_t wrote =
        _write(fd, zeros.data(), static_cast<unsigned>(zeros.size()));
#else
    const ssize_t wrote = write(fd, zeros.data(), zeros.size());
#endif
    if (wrote != static_cast<ssize_t>(zeros.size())) {
#ifdef _WIN32
      _close(fd);
#else
      close(fd);
#endif
      return false;
    }
    void* mapped =
        mmap(nullptr, zeros.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
#ifdef _WIN32
    _close(fd);
#else
    close(fd);
#endif
    if (mapped == MAP_FAILED) return false;
    mapping = mapped;
    size = zeros.size();
    return true;
  }

  ~MappedDummyFile() {
    if (mapping != nullptr) munmap(mapping, size);
    if (!path.empty()) {
#ifdef _WIN32
      NvidiaUnlink(path.c_str());
#else
      unlink(path.c_str());
#endif
    }
  }
};

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  bool Allocate(size_t bytes) { return cudaMalloc(&ptr, bytes) == cudaSuccess; }
};

struct ScopedStream {
  cudaStream_t stream = nullptr;
  ~ScopedStream() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    (void)cudaGetLastError();
  }
  bool Create() {
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
           cudaSuccess;
  }
};

// Explicitly non-symmetric dense orthogonal matrix [n, n] (even n >= 4).
std::vector<float> MakeNonSymmetricOrthogonal(int n, uint32_t seed) {
  std::vector<double> q(static_cast<size_t>(n) * n, 0.0);
  q[1] = -1.0;
  q[static_cast<size_t>(n)] = 1.0;
  for (int k = 1; k < n / 2; ++k) {
    const double theta = 0.5 + 0.37 * k;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const size_t i = static_cast<size_t>(2 * k);
    q[i * n + i] = c;
    q[i * n + i + 1] = -s;
    q[(i + 1) * n + i] = s;
    q[(i + 1) * n + i + 1] = c;
  }
  uint32_t state = seed;
  auto next_unit = [&]() -> double {
    state = state * 1664525u + 1013904223u;
    return (static_cast<double>(state >> 8) / static_cast<double>(1u << 24)) *
               2.0 -
           1.0;
  };
  for (int step = 0; step < 4; ++step) {
    std::vector<double> v(n - 2);
    double norm2 = 0.0;
    for (int i = 0; i < n - 2; ++i) {
      v[i] = next_unit();
      norm2 += v[i] * v[i];
    }
    if (norm2 < 1e-12) continue;
    for (int col = 0; col < n; ++col) {
      double dot = 0.0;
      for (int r = 0; r < n - 2; ++r) {
        dot += v[r] * q[static_cast<size_t>(r + 2) * n + col];
      }
      const double scale = 2.0 * dot / norm2;
      for (int r = 0; r < n - 2; ++r) {
        q[static_cast<size_t>(r + 2) * n + col] -= scale * v[r];
      }
    }
    for (int row = 0; row < n; ++row) {
      double dot = 0.0;
      for (int c = 0; c < n - 2; ++c) {
        dot += q[static_cast<size_t>(row) * n + (c + 2)] * v[c];
      }
      const double scale = 2.0 * dot / norm2;
      for (int c = 0; c < n - 2; ++c) {
        q[static_cast<size_t>(row) * n + (c + 2)] -= scale * v[c];
      }
    }
  }
  const double c = std::cos(0.35);
  const double s = std::sin(0.35);
  const int pairs[2][2] = {{0, 2}, {1, 3}};
  for (const auto& pair : pairs) {
    const int a = pair[0];
    const int b = pair[1];
    if (b >= n) continue;
    for (int col = 0; col < n; ++col) {
      const double qa = q[static_cast<size_t>(a) * n + col];
      const double qb = q[static_cast<size_t>(b) * n + col];
      q[static_cast<size_t>(a) * n + col] = c * qa - s * qb;
      q[static_cast<size_t>(b) * n + col] = s * qa + c * qb;
    }
    for (int row = 0; row < n; ++row) {
      const double qa = q[static_cast<size_t>(row) * n + a];
      const double qb = q[static_cast<size_t>(row) * n + b];
      q[static_cast<size_t>(row) * n + a] = c * qa - s * qb;
      q[static_cast<size_t>(row) * n + b] = s * qa + c * qb;
    }
  }
  std::vector<float> out(q.size());
  for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
  return out;
}

Factor QuantizePerRowInt8Factor(const std::vector<float>& values, int rows,
                                int cols, std::vector<float>* dequantized) {
  Factor f = Int8PerRow();
  f.bytes.resize(static_cast<size_t>(rows) * cols);
  f.scales.resize(rows);
  dequantized->resize(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    float max_abs = 0.0f;
    for (int c = 0; c < cols; ++c) {
      max_abs = std::max(max_abs,
                         std::abs(values[static_cast<size_t>(r) * cols + c]));
    }
    const float scale = std::max(max_abs, 1e-6f) / 127.0f;
    f.scales[r] = scale;
    for (int c = 0; c < cols; ++c) {
      const float v = values[static_cast<size_t>(r) * cols + c];
      const int q = std::max(
          -127, std::min(127, static_cast<int>(std::round(v / scale))));
      f.bytes[static_cast<size_t>(r) * cols + c] =
          static_cast<uint8_t>(static_cast<int8_t>(q));
      (*dequantized)[static_cast<size_t>(r) * cols + c] =
          static_cast<float>(q) * scale;
    }
  }
  return f;
}

// Builds `model` with a mapped weight-store builder (so small prefill CUDA
// GEMMs stay enabled while weights remain embedded in the plan), runs once
// uncaptured, and when `verify_capture` is true also runs 3x under
// CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE and asserts exact byte-for-byte
// parity.
void RunEngineWithStoreAndCapture(const Model& model,
                                  const std::vector<float>& x,
                                  bool verify_capture,
                                  std::vector<float>* uncaptured_out,
                                  std::string* layers_out) {
  const auto* context = LrtGetCompilerContext();
  const litert::compiler::Subgraph subgraph(context, &model.model->Subgraph(0));

  MappedDummyFile dummy_store_file;
  ASSERT_TRUE(dummy_store_file.Create("rotated_linear_concat_store"));
  auto weight_store = TensorRtWeightStoreBuilder::Create(
      dummy_store_file.path, /*granule=*/4096, /*segment_bytes=*/1u << 20);
  ASSERT_TRUE(weight_store.HasValue()) << weight_store.Error().Message();

  auto built = BuildTensorRtEngine(
      subgraph, /*read_only_value_cache_inputs=*/{}, weight_store->get());
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  EXPECT_TRUE(built->weight_holders.empty());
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
  if (!verify_capture) {
    // TRT-layer products under PREDEQUANTIZE_FC_WEIGHTS=0 are not capture-safe
    // on sm_89.
    return;
  }

  std::vector<uint8_t> captured_bytes(output_byte_count, 0);
  {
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

// Regression test for prefill (outer_rows > 1) last-axis TFL_CONCATENATION of
// two non-centered odml.rotated_linear composites (INT4 + INT8, direct BF16
// SubbyteGemvPlugin outputs when prologue or float form is active) feeding
// both (a) a direct graph output and (b) odml.swiglu, with exact host
// reference checks across all 128 rows, transpose controls, and 3x
// kWHOLE_GRAPH_CAPTURE parity.
TEST(RotatedLinearGraphTest, TwoWayNonCenteredConcatPrefillAndSwiglu) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";

  constexpr int kRows = 128;
  constexpr int kInDim = 128;
  constexpr int kD = 16;
  constexpr int kM = kInDim / kD;
  constexpr int kOutEach = 64;

  uint32_t rng_state = 20260409u;
  auto next_int = [&](int lo, int hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng_state >> 16) % span);
  };

  std::vector<float> rd_deq;
  std::vector<float> rm_deq;
  const Factor rd = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kD, 7101u), kD, kD, &rd_deq);
  const Factor rm = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kM, 7102u), kM, kM, &rm_deq);

  // Distinct per-row signs and scales so any row scrambling blows past tol.
  std::vector<float> x(static_cast<size_t>(kRows) * kInDim);
  for (int r = 0; r < kRows; ++r) {
    const float row_scale = 0.5f + 0.5f * (static_cast<float>(r % 5) / 4.0f);
    const float bias = (r & 1) != 0 ? 0.35f : -0.35f;
    for (int k = 0; k < kInDim; ++k) {
      x[static_cast<size_t>(r) * kInDim + k] = RoundToBf16(
          row_scale * (bias + static_cast<float>(next_int(-64, 64)) / 64.0f));
    }
  }

  Factor w0 = Int4PerRow();
  w0.scale = 1.0f / 128.0f;
  w0.bytes.assign(static_cast<size_t>(kOutEach) * kInDim / 2, 0);
  for (size_t i = 0; i < static_cast<size_t>(kOutEach) * kInDim; ++i) {
    const int code = next_int(-7, 7);
    w0.bytes[i / 2] |= static_cast<uint8_t>((code & 0xf) << ((i & 1) * 4));
  }

  Factor w1 = Int8PerRow();
  w1.scale = 1.0f / 2048.0f;
  w1.bytes.resize(static_cast<size_t>(kOutEach) * kInDim);
  for (size_t i = 0; i < w1.bytes.size(); ++i) {
    w1.bytes[i] =
        static_cast<uint8_t>(static_cast<int8_t>(next_int(-127, 127)));
  }

  auto make_linear = [&](const Factor& w, int bits,
                         const std::vector<float>& rd_vals,
                         const std::vector<float>& rm_vals) {
    reference::Linear lin;
    lin.in_features = kInDim;
    lin.out_features = kOutEach;
    lin.d = kD;
    lin.act_quant = reference::ActQuant::kDynamicInt8;
    lin.centered = false;
    lin.weight = reference::UnpackCodes(
        w.bytes.data(), static_cast<size_t>(kOutEach) * kInDim, bits);
    lin.scales.resize(kOutEach);
    for (int r = 0; r < kOutEach; ++r) {
      lin.scales[r] = rotated_linear_test::RowScale(w, r);
    }
    lin.rot_d = rd_vals;
    lin.rot_m = rm_vals;
    return lin;
  };

  auto eval_ref = [&](bool with_swiglu, const std::vector<float>& rd_vals,
                      const std::vector<float>& rm_vals) {
    const std::vector<float> y0 = reference::Evaluate(
        make_linear(w0, 4, rd_vals, rm_vals), x, kRows, ProcessForm());
    const std::vector<float> y1 = reference::Evaluate(
        make_linear(w1, 8, rd_vals, rm_vals), x, kRows, ProcessForm());
    if (!with_swiglu) {
      std::vector<float> cat(static_cast<size_t>(kRows) * 2 * kOutEach);
      for (int r = 0; r < kRows; ++r) {
        std::copy_n(y0.data() + static_cast<size_t>(r) * kOutEach, kOutEach,
                    cat.data() + static_cast<size_t>(r) * 2 * kOutEach);
        std::copy_n(
            y1.data() + static_cast<size_t>(r) * kOutEach, kOutEach,
            cat.data() + static_cast<size_t>(r) * 2 * kOutEach + kOutEach);
      }
      return cat;
    }
    std::vector<float> sw(static_cast<size_t>(kRows) * kOutEach);
    for (size_t i = 0; i < sw.size(); ++i) {
      const float g = y0[i];
      const float silu_g = g / (1.0f + std::exp(-g));
      sw[i] = silu_g * y1[i];
    }
    return sw;
  };

  const bool prologue_on = RotatedLinearPrologueEnabled();
  const bool expect_cuda_product = ProcessUsesCudaInt2Gemm();
  const bool expect_gemm_group =
      ExpectRotatedLinearGemmGroup(prologue_on, expect_cuda_product);
  const bool expect_concat_plugin =
      expect_cuda_product && !expect_gemm_group &&
      (prologue_on || ProcessForm() == reference::Form::kFloat);

  for (const bool with_swiglu : {false, true}) {
    SCOPED_TRACE(with_swiglu ? "concat_to_swiglu" : "concat_direct_output");
    artifact::Builder b;
    const int32_t main_graph = b.NewSubgraph("main");
    const int32_t dummy_body = b.NewSubgraph("dummy_body");
    b.Select(dummy_body);
    const int32_t dummy_x =
        b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, {1, kRows, kInDim}));
    b.Output(dummy_x);

    b.Select(main_graph);
    const int32_t x_t =
        b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, kRows, kInDim}));
    const int32_t rd_t =
        rotated_linear_test::internal::AddFactor(b, "rd", rd, kD, kD);
    const int32_t rm_t =
        rotated_linear_test::internal::AddFactor(b, "rm", rm, kM, kM);
    const int32_t w0_t = rotated_linear_test::internal::AddFactor(
        b, "w_int4", w0, kOutEach, kInDim);
    const int32_t w1_t = rotated_linear_test::internal::AddFactor(
        b, "w_int8", w1, kOutEach, kInDim);

    const int32_t y0_t =
        b.Tensor("y0", tflite::TensorType_FLOAT32, {1, kRows, kOutEach});
    const int32_t y1_t =
        b.Tensor("y1", tflite::TensorType_FLOAT32, {1, kRows, kOutEach});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w0_t, rd_t, rm_t}, {y0_t});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w1_t, rd_t, rm_t}, {y1_t});

    const int32_t concat_t =
        b.Concat({y0_t, y1_t}, /*axis=*/2, {1, kRows, 2 * kOutEach});
    int32_t out_t = concat_t;
    if (with_swiglu) {
      out_t = b.Tensor("swiglu_y", tflite::TensorType_FLOAT32,
                       {1, kRows, kOutEach});
      b.Composite("odml.swiglu", dummy_body,
                  [&](flexbuffers::Builder* f) {
                    f->Int("gate_size", kOutEach);
                    f->String("activation", "silu");
                  },
                  {concat_t}, {out_t});
    }
    b.Output(out_t);

    Model model;
    model.bytes = b.Pack();
    auto loaded = litert::internal::LoadModelFromBuffer(
        litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
    ASSERT_TRUE(loaded.HasValue());
    model.model = std::move(*loaded);

    std::vector<float> got;
    std::string layers;
    RunEngineWithStoreAndCapture(model, x, expect_cuda_product, &got, &layers);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGemmGroup"),
              expect_gemm_group ? 1u : 0u)
        << layers;
    EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"),
              (prologue_on && !expect_gemm_group) ? 1u : 0u)
        << layers;
    if (expect_cuda_product) {
      EXPECT_EQ(CountSubstring(layers, "cuda_subbyte_gemv"),
                expect_gemm_group ? 0u : 2u)
          << layers;
      if (prologue_on) {
        EXPECT_EQ(layers.find("MatrixMultiply"), std::string::npos) << layers;
        EXPECT_EQ(layers.find("[Matrix Multiply]"), std::string::npos)
            << layers;
        EXPECT_EQ(layers.find("Reduce"), std::string::npos) << layers;
      }
    }
    if (expect_gemm_group) {
      EXPECT_EQ(layers.find("LiteRtNvidiaConcatLastAxis"), std::string::npos)
          << layers;
      EXPECT_EQ(layers.find("Concatenation"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Conc"), std::string::npos) << layers;
    } else if (expect_concat_plugin) {
      EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaConcatLastAxis"), 1u)
          << layers;
    }

    const std::vector<float> expected = eval_ref(with_swiglu, rd_deq, rm_deq);
    ASSERT_EQ(got.size(), expected.size());
    const float scale_mag = LargestMagnitude(expected);
    ASSERT_GT(scale_mag, 0.5f);
    const float tolerance = 0.05f * scale_mag;
    for (size_t i = 0; i < got.size(); ++i) {
      ASSERT_NEAR(got[i], expected[i], tolerance)
          << "row=" << (i / (with_swiglu ? kOutEach : 2 * kOutEach))
          << " col=" << (i % (with_swiglu ? kOutEach : 2 * kOutEach));
    }
    EXPECT_GT(LargestDifference(
                  got, eval_ref(with_swiglu, Transposed(rd_deq, kD), rm_deq)),
              4.0f * tolerance);
    EXPECT_GT(LargestDifference(
                  got, eval_ref(with_swiglu, rd_deq, Transposed(rm_deq, kM))),
              4.0f * tolerance);
  }
}

struct ScopedEnvVar {
  std::string name;
  bool had_value = false;
  std::string old_value;

  ScopedEnvVar(const char* var_name, const char* new_value) : name(var_name) {
    if (const char* existing = std::getenv(var_name); existing != nullptr) {
      had_value = true;
      old_value = existing;
    }
#ifdef _WIN32
    _putenv_s(var_name, new_value);
#else
    setenv(var_name, new_value, /*overwrite=*/1);
#endif
  }
  ~ScopedEnvVar() {
    if (had_value) {
#ifdef _WIN32
      _putenv_s(name.c_str(), old_value.c_str());
#else
      setenv(name.c_str(), old_value.c_str(), /*overwrite=*/1);
#endif
    } else {
#ifdef _WIN32
      _putenv_s(name.c_str(), "");
#else
      unsetenv(name.c_str());
#endif
    }
  }
};

// Centered widening (2q + 1, scale s / 2) in prefill INT2 GEMMs eliminates the
// DC cancellation between BF16-scaled q*a and FP32-scaled 0.5*sum(x_rot):
// across zero-mean and DC-biased inputs, both RMS and max error against the
// double-precision reference stay at or below the legacy widening path.
TEST(RotatedLinearGraphTest, CenteredInt2PrefillReducesDcCancellationError) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  if (!ProcessUsesCudaInt2Gemm()) {
    GTEST_SKIP() << "CUDA widened INT2 GEMM is disabled";
  }
  // Exercise the widened INT2->INT4 fallback path explicitly.
  ScopedEnvVar gemm_groups_off(
      "LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS", "0");

  constexpr int kRows = 128;
  constexpr int kInDim = 128;
  constexpr int kD = 16;
  constexpr int kM = kInDim / kD;
  constexpr int kOut = 32;

  uint32_t rng_state = 20260601u;
  auto next_int = [&](int lo, int hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng_state >> 16) % span);
  };

  std::vector<float> rd_deq;
  std::vector<float> rm_deq;
  const Factor rd = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kD, 8101u), kD, kD, &rd_deq);
  const Factor rm = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kM, 8102u), kM, kM, &rm_deq);

  Factor w = Int2PerRow();
  w.scales.resize(kOut);
  for (int o = 0; o < kOut; ++o) {
    // Non-BF16-exact FP32 scales so split-scale cancellation is exercised.
    w.scales[o] = 0.0113f + 0.0017f * static_cast<float>(o % 7);
  }
  w.bytes.assign(static_cast<size_t>(kOut) * kInDim / 4, 0);
  for (size_t i = 0; i < static_cast<size_t>(kOut) * kInDim; ++i) {
    const int code = next_int(-2, 1);
    w.bytes[i / 4] |= static_cast<uint8_t>((code & 0x3) << ((i & 3) * 2));
  }

  artifact::Builder b;
  const int32_t main_graph = b.NewSubgraph("main");
  const int32_t dummy_body = b.NewSubgraph("dummy_body");
  b.Select(dummy_body);
  const int32_t dummy_x =
      b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, {1, kRows, kInDim}));
  b.Output(dummy_x);

  b.Select(main_graph);
  const int32_t x_t =
      b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, kRows, kInDim}));
  const int32_t rd_t =
      rotated_linear_test::internal::AddFactor(b, "rd", rd, kD, kD);
  const int32_t rm_t =
      rotated_linear_test::internal::AddFactor(b, "rm", rm, kM, kM);
  const int32_t w_t =
      rotated_linear_test::internal::AddFactor(b, "w", w, kOut, kInDim);
  const int32_t y_t =
      b.Tensor("y", tflite::TensorType_FLOAT32, {1, kRows, kOut});
  b.Composite("odml.rotated_linear", dummy_body,
              [](flexbuffers::Builder* f) {
                f->String("act_quant", "dynamic_int8");
                f->Int("rot_d_idx", 2);
                f->Int("rot_m_idx", 3);
              },
              {x_t, w_t, rd_t, rm_t}, {y_t});
  b.Output(y_t);

  Model model;
  model.bytes = b.Pack();
  auto loaded = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
  ASSERT_TRUE(loaded.HasValue());
  model.model = std::move(*loaded);

  reference::Linear lin;
  lin.in_features = kInDim;
  lin.out_features = kOut;
  lin.d = kD;
  lin.m = kM;
  lin.act_quant = reference::ActQuant::kDynamicInt8;
  lin.centered = true;
  lin.weight = reference::UnpackCodes(w.bytes.data(),
                                      static_cast<size_t>(kOut) * kInDim, 2);
  lin.scales = w.scales;
  lin.rot_d = rd_deq;
  lin.rot_m = rm_deq;

  auto measure_errors = [](const std::vector<float>& got,
                           const std::vector<float>& ref) {
    double sum_sq = 0.0;
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const double diff =
          std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
      sum_sq += diff * diff;
      if (diff > max_err) max_err = diff;
    }
    return std::make_pair(std::sqrt(sum_sq / static_cast<double>(ref.size())),
                          max_err);
  };

  double corpus_legacy_sq = 0.0;
  double corpus_centered_sq = 0.0;
  double corpus_legacy_max = 0.0;
  double corpus_centered_max = 0.0;
  size_t corpus_count = 0;

  for (const float dc_ratio : {0.0f, 0.35f, 1.0f}) {
    SCOPED_TRACE("dc_ratio=" + std::to_string(dc_ratio));
    // Construct x_target in the rotated basis with mean/std ~= dc_ratio, then
    // apply the inverse (transpose) Kronecker rotation so x_rot carries the
    // intended DC component.
    std::vector<float> x_target(static_cast<size_t>(kRows) * kInDim);
    for (size_t i = 0; i < x_target.size(); ++i) {
      const float centered_sample =
          static_cast<float>(next_int(-100, 100)) / 58.0f;
      x_target[i] = dc_ratio + centered_sample;
    }
    std::vector<float> x(static_cast<size_t>(kRows) * kInDim, 0.0f);
    std::vector<float> tmp(static_cast<size_t>(kInDim), 0.0f);
    for (int r = 0; r < kRows; ++r) {
      const float* row_t = x_target.data() + static_cast<size_t>(r) * kInDim;
      for (int k = 0; k < kM; ++k) {
        for (int j = 0; j < kD; ++j) {
          float acc = 0.0f;
          for (int p = 0; p < kM; ++p) {
            acc += rm_deq[static_cast<size_t>(p) * kM + k] *
                   row_t[static_cast<size_t>(p) * kD + j];
          }
          tmp[static_cast<size_t>(k) * kD + j] = acc;
        }
      }
      float* row_x = x.data() + static_cast<size_t>(r) * kInDim;
      for (int k = 0; k < kM; ++k) {
        for (int i = 0; i < kD; ++i) {
          float acc = 0.0f;
          for (int o = 0; o < kD; ++o) {
            acc += rd_deq[static_cast<size_t>(o) * kD + i] *
                   tmp[static_cast<size_t>(k) * kD + o];
          }
          row_x[static_cast<size_t>(k) * kD + i] = RoundToBf16(acc);
        }
      }
    }
    const std::vector<float> ref =
        reference::Evaluate(lin, x, kRows, ProcessForm());

    std::vector<float> legacy;
    std::string legacy_layers;
    {
      ScopedEnvVar guard("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_CENTERED_GEMM",
                         "0");
      const auto res = RunEngine(model, x, &legacy_layers);
      ASSERT_EQ(res.size(), 1u);
      legacy = res[0];
    }
    std::vector<float> centered;
    std::string centered_layers;
    {
      ScopedEnvVar guard("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_CENTERED_GEMM",
                         "1");
      const auto res = RunEngine(model, x, &centered_layers);
      ASSERT_EQ(res.size(), 1u);
      centered = res[0];
    }
    EXPECT_NE(centered_layers.find("cuda_subbyte_gemv_int2_as_int4_"),
              std::string::npos)
        << centered_layers;
    ASSERT_EQ(legacy.size(), ref.size());
    ASSERT_EQ(centered.size(), ref.size());

    const auto [rms_legacy, max_legacy] = measure_errors(legacy, ref);
    const auto [rms_centered, max_centered] = measure_errors(centered, ref);
    corpus_legacy_sq +=
        rms_legacy * rms_legacy * static_cast<double>(ref.size());
    corpus_centered_sq +=
        rms_centered * rms_centered * static_cast<double>(ref.size());
    corpus_legacy_max = std::max(corpus_legacy_max, max_legacy);
    corpus_centered_max = std::max(corpus_centered_max, max_centered);
    corpus_count += ref.size();

    const float scale_mag = LargestMagnitude(ref);
    ASSERT_GT(scale_mag, 0.1f);
    EXPECT_LE(max_centered, 0.05f * scale_mag);
    if (dc_ratio > 0.0f) {
      EXPECT_LE(rms_centered, rms_legacy)
          << "rms_centered=" << rms_centered << " rms_legacy=" << rms_legacy;
      EXPECT_LE(max_centered, max_legacy)
          << "max_centered=" << max_centered << " max_legacy=" << max_legacy;
    }
  }
  const double corpus_rms_legacy =
      std::sqrt(corpus_legacy_sq / static_cast<double>(corpus_count));
  const double corpus_rms_centered =
      std::sqrt(corpus_centered_sq / static_cast<double>(corpus_count));
  EXPECT_LE(corpus_rms_centered, corpus_rms_legacy)
      << "corpus_rms_centered=" << corpus_rms_centered
      << " corpus_rms_legacy=" << corpus_rms_legacy;
  EXPECT_LE(corpus_centered_max, corpus_legacy_max)
      << "corpus_centered_max=" << corpus_centered_max
      << " corpus_legacy_max=" << corpus_legacy_max;
}

// Verifies LiteRtNvidiaRotatedLinearGroup lowering across decode (rows=1) and
// verify rows (2, 4, 8):
//  - Mixed rotated (2-stage non-symmetric) + unrotated keys on one source x
//  - Mixed {INT2 centered, INT4, INT8} bit widths
//  - Last-axis 3-way TFL_CONCATENATION elided directly into the group's output
//    (zero Concatenation / LiteRtNvidiaConcatLastAxis layers between the group
//    and its consumer)
//  - Whole-graph CUDA capture replay byte-for-byte parity
//  - Transpose controls and A/B parity with GROUPS=0.
TEST(RotatedLinearGraphTest, GroupedDecodeAndVerifyRowsWithElidedConcat) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  if (!RotatedLinearPrologueEnabled() || !ProcessUsesCudaInt2Gemm() ||
      ProcessForm() != reference::Form::kSpec) {
    GTEST_SKIP() << "grouped lowering requires prologue + CUDA GEMV + spec";
  }

  constexpr int kInDim = 128;
  constexpr int kD = 16;
  constexpr int kM = kInDim / kD;
  constexpr int kOut0 = 24;  // INT2 centered, rotated
  constexpr int kOut1 = 32;  // INT4, rotated
  constexpr int kOut2 = 24;  // INT8, unrotated
  constexpr int kCatOut = kOut0 + kOut1 + kOut2;

  uint32_t rng_state = 20260412u;
  auto next_int = [&](int lo, int hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng_state >> 16) % span);
  };

  std::vector<float> rd_deq;
  std::vector<float> rm_deq;
  const Factor rd = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kD, 9101u), kD, kD, &rd_deq);
  const Factor rm = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kM, 9102u), kM, kM, &rm_deq);

  Factor w0 = Int2PerRow();
  w0.scale = 1.0f / 64.0f;
  w0.bytes.assign(static_cast<size_t>(kOut0) * kInDim / 4, 0);
  for (size_t i = 0; i < static_cast<size_t>(kOut0) * kInDim; ++i) {
    const int code = next_int(-2, 1);
    w0.bytes[i / 4] |= static_cast<uint8_t>((code & 0x3) << ((i & 3) * 2));
  }
  Factor w1 = Int4PerRow();
  w1.scale = 1.0f / 128.0f;
  w1.bytes.assign(static_cast<size_t>(kOut1) * kInDim / 2, 0);
  for (size_t i = 0; i < static_cast<size_t>(kOut1) * kInDim; ++i) {
    const int code = next_int(-7, 7);
    w1.bytes[i / 2] |= static_cast<uint8_t>((code & 0xf) << ((i & 1) * 4));
  }
  Factor w2 = Int8PerRow();
  w2.scale = 1.0f / 1024.0f;
  w2.bytes.resize(static_cast<size_t>(kOut2) * kInDim);
  for (size_t i = 0; i < w2.bytes.size(); ++i) {
    w2.bytes[i] =
        static_cast<uint8_t>(static_cast<int8_t>(next_int(-127, 127)));
  }

  auto make_linear = [&](const Factor& w, int bits, bool centered, int out_ch,
                         bool rotated, const std::vector<float>& rd_vals,
                         const std::vector<float>& rm_vals) {
    reference::Linear lin;
    lin.in_features = kInDim;
    lin.out_features = out_ch;
    lin.d = rotated ? kD : 0;
    lin.act_quant = reference::ActQuant::kDynamicInt8;
    lin.centered = centered;
    lin.weight = reference::UnpackCodes(
        w.bytes.data(), static_cast<size_t>(out_ch) * kInDim, bits);
    lin.scales.resize(out_ch);
    for (int r = 0; r < out_ch; ++r) {
      lin.scales[r] = rotated_linear_test::RowScale(w, r);
    }
    if (rotated) {
      lin.rot_d = rd_vals;
      lin.rot_m = rm_vals;
    }
    return lin;
  };

  for (const int rows : {1, 2, 4, 8}) {
    SCOPED_TRACE("rows=" + std::to_string(rows));
    std::vector<float> x(static_cast<size_t>(rows) * kInDim);
    for (int r = 0; r < rows; ++r) {
      const float dc = 0.4f * static_cast<float>((r % 3) - 1) + 0.35f;
      for (int c = 0; c < kInDim; ++c) {
        x[static_cast<size_t>(r) * kInDim + c] =
            RoundToBf16(dc + static_cast<float>(next_int(-64, 64)) / 64.0f);
      }
    }

    artifact::Builder b;
    const int32_t main_graph = b.NewSubgraph("main");
    const int32_t dummy_body = b.NewSubgraph("dummy_body");
    b.Select(dummy_body);
    const int32_t dummy_x =
        b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, {1, rows, kInDim}));
    b.Output(dummy_x);

    b.Select(main_graph);
    const int32_t x_t =
        b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, rows, kInDim}));
    const int32_t rd_t =
        rotated_linear_test::internal::AddFactor(b, "rd", rd, kD, kD);
    const int32_t rm_t =
        rotated_linear_test::internal::AddFactor(b, "rm", rm, kM, kM);
    const int32_t w0_t =
        rotated_linear_test::internal::AddFactor(b, "w0", w0, kOut0, kInDim);
    const int32_t w1_t =
        rotated_linear_test::internal::AddFactor(b, "w1", w1, kOut1, kInDim);
    const int32_t w2_t =
        rotated_linear_test::internal::AddFactor(b, "w2", w2, kOut2, kInDim);

    const int32_t y0_t =
        b.Tensor("y0", tflite::TensorType_FLOAT32, {1, rows, kOut0});
    const int32_t y1_t =
        b.Tensor("y1", tflite::TensorType_FLOAT32, {1, rows, kOut1});
    const int32_t y2_t =
        b.Tensor("y2", tflite::TensorType_FLOAT32, {1, rows, kOut2});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w0_t, rd_t, rm_t}, {y0_t});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w1_t, rd_t, rm_t}, {y1_t});
    b.Composite(
        "odml.rotated_linear", dummy_body,
        [](flexbuffers::Builder* f) { f->String("act_quant", "dynamic_int8"); },
        {x_t, w2_t}, {y2_t});
    const int32_t cat_t =
        b.Concat({y0_t, y1_t, y2_t}, /*axis=*/2, {1, rows, kCatOut});
    b.Output(cat_t);

    Model model;
    model.bytes = b.Pack();
    auto loaded = litert::internal::LoadModelFromBuffer(
        litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
    ASSERT_TRUE(loaded.HasValue());
    model.model = std::move(*loaded);

    std::vector<float> grouped_out;
    std::string grouped_layers;
    {
      ScopedEnvVar on("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "1");
      RunEngineWithStoreAndCapture(model, x, /*verify_capture=*/true,
                                   &grouped_out, &grouped_layers);
    }
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(grouped_layers, "LiteRtNvidiaRotatedLinearGroup"),
              1u)
        << grouped_layers;
    EXPECT_EQ(
        CountSubstring(grouped_layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
        << grouped_layers;
    EXPECT_EQ(CountSubstring(grouped_layers, "cuda_subbyte_gemv"), 0u)
        << grouped_layers;
    EXPECT_EQ(grouped_layers.find("LiteRtNvidiaConcatLastAxis"),
              std::string::npos)
        << grouped_layers;
    EXPECT_EQ(grouped_layers.find("Concatenation"), std::string::npos)
        << grouped_layers;
    EXPECT_EQ(grouped_layers.find("Conc"), std::string::npos) << grouped_layers;

    std::vector<float> ungrouped_out;
    std::string ungrouped_layers;
    {
      ScopedEnvVar off("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "0");
      RunEngineWithStoreAndCapture(model, x, /*verify_capture=*/false,
                                   &ungrouped_out, &ungrouped_layers);
    }
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(
        CountSubstring(ungrouped_layers, "LiteRtNvidiaRotatedLinearGroup"), 0u)
        << ungrouped_layers;
    EXPECT_EQ(
        CountSubstring(ungrouped_layers, "LiteRtNvidiaRotatedLinearPrologue"),
        2u)
        << ungrouped_layers;

    auto eval_cat = [&](const std::vector<float>& rd_vals,
                        const std::vector<float>& rm_vals) {
      const std::vector<float> r0 =
          reference::Evaluate(make_linear(w0, 2, /*centered=*/true, kOut0,
                                          /*rotated=*/true, rd_vals, rm_vals),
                              x, rows, reference::Form::kSpec);
      const std::vector<float> r1 =
          reference::Evaluate(make_linear(w1, 4, /*centered=*/false, kOut1,
                                          /*rotated=*/true, rd_vals, rm_vals),
                              x, rows, reference::Form::kSpec);
      const std::vector<float> r2 =
          reference::Evaluate(make_linear(w2, 8, /*centered=*/false, kOut2,
                                          /*rotated=*/false, {}, {}),
                              x, rows, reference::Form::kSpec);
      std::vector<float> cat(static_cast<size_t>(rows) * kCatOut);
      for (int r = 0; r < rows; ++r) {
        float* dst = cat.data() + static_cast<size_t>(r) * kCatOut;
        std::copy_n(r0.data() + static_cast<size_t>(r) * kOut0, kOut0, dst);
        std::copy_n(r1.data() + static_cast<size_t>(r) * kOut1, kOut1,
                    dst + kOut0);
        std::copy_n(r2.data() + static_cast<size_t>(r) * kOut2, kOut2,
                    dst + kOut0 + kOut1);
      }
      return cat;
    };

    const std::vector<float> ref = eval_cat(rd_deq, rm_deq);
    ASSERT_EQ(grouped_out.size(), ref.size());
    const float scale_mag = LargestMagnitude(ref);
    ASSERT_GT(scale_mag, 0.25f);
    const float tol = 0.02f * scale_mag;
    for (size_t i = 0; i < ref.size(); ++i) {
      ASSERT_NEAR(grouped_out[i], ref[i], tol) << "idx=" << i;
    }
    EXPECT_GT(LargestDifference(grouped_out,
                                eval_cat(Transposed(rd_deq, kD), rm_deq)),
              4.0f * tol);
    EXPECT_GT(LargestDifference(grouped_out,
                                eval_cat(rd_deq, Transposed(rm_deq, kM))),
              4.0f * tol);
  }
}

// Verifies that when decode (grouped) and prefill (ungrouped) engines share a
// TensorRtWeightStoreBuilder backed by the mapped model file, weights enter the
// store per member with the exact same total segment bytes as HEAD (GROUPS=0).
TEST(RotatedLinearGraphTest, GroupedDecodeAndPrefillShareWeightStoreAsHead) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  if (!RotatedLinearPrologueEnabled() || !ProcessUsesCudaInt2Gemm() ||
      ProcessForm() != reference::Form::kSpec) {
    GTEST_SKIP() << "grouped lowering requires prologue + CUDA GEMV + spec";
  }

  constexpr int kInDim = 128;
  constexpr int kD = 16;
  constexpr int kM = kInDim / kD;
  constexpr int kOut0 = 64;
  constexpr int kOut1 = 64;

  uint32_t rng_state = 20260413u;
  auto next_int = [&](int lo, int hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng_state >> 16) % span);
  };
  std::vector<float> rd_deq;
  std::vector<float> rm_deq;
  const Factor rd = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kD, 9201u), kD, kD, &rd_deq);
  const Factor rm = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kM, 9202u), kM, kM, &rm_deq);

  Factor w0 = Int4PerRow();
  w0.scale = 1.0f / 128.0f;
  w0.bytes.assign(static_cast<size_t>(kOut0) * kInDim / 2, 0);
  for (size_t i = 0; i < static_cast<size_t>(kOut0) * kInDim; ++i) {
    w0.bytes[i / 2] |=
        static_cast<uint8_t>((next_int(-7, 7) & 0xf) << ((i & 1) * 4));
  }
  Factor w1 = Int8PerRow();
  w1.scale = 1.0f / 1024.0f;
  w1.bytes.resize(static_cast<size_t>(kOut1) * kInDim);
  for (auto& byte : w1.bytes) {
    byte = static_cast<uint8_t>(static_cast<int8_t>(next_int(-127, 127)));
  }

  artifact::Builder b;
  const int32_t decode_sg = b.NewSubgraph("decode");
  const int32_t prefill_sg = b.NewSubgraph("prefill");
  const int32_t dummy_body = b.NewSubgraph("dummy_body");
  b.Select(dummy_body);
  b.Output(b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, {1, 1, kInDim})));

  uint32_t w0_buf = 0;
  uint32_t w1_buf = 0;
  auto populate_sg = [&](int32_t sg, int rows, bool reuse_buffers) {
    b.Select(sg);
    const int32_t x_t =
        b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, rows, kInDim}));
    const int32_t rd_t =
        rotated_linear_test::internal::AddFactor(b, "rd", rd, kD, kD);
    const int32_t rm_t =
        rotated_linear_test::internal::AddFactor(b, "rm", rm, kM, kM);
    const int32_t w0_t =
        rotated_linear_test::internal::AddFactor(b, "w0", w0, kOut0, kInDim);
    const int32_t w1_t =
        rotated_linear_test::internal::AddFactor(b, "w1", w1, kOut1, kInDim);
    if (!reuse_buffers) {
      w0_buf = b.graph().tensors[w0_t]->buffer;
      w1_buf = b.graph().tensors[w1_t]->buffer;
    } else {
      b.graph().tensors[w0_t]->buffer = w0_buf;
      b.graph().tensors[w1_t]->buffer = w1_buf;
    }
    const int32_t y0_t =
        b.Tensor("y0", tflite::TensorType_FLOAT32, {1, rows, kOut0});
    const int32_t y1_t =
        b.Tensor("y1", tflite::TensorType_FLOAT32, {1, rows, kOut1});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w0_t, rd_t, rm_t}, {y0_t});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w1_t, rd_t, rm_t}, {y1_t});
    b.Output(b.Concat({y0_t, y1_t}, /*axis=*/2, {1, rows, kOut0 + kOut1}));
  };
  populate_sg(decode_sg, /*rows=*/1, /*reuse_buffers=*/false);
  populate_sg(prefill_sg, /*rows=*/128, /*reuse_buffers=*/true);

  const std::string flatbuffer = b.Pack();
  std::string model_path =
      ::testing::TempDir() + "/rotated_linear_group_store.XXXXXX";
  const int fd = mkstemp(model_path.data());
  ASSERT_GE(fd, 0);
#ifdef _WIN32
  const ssize_t wrote =
      _write(fd, flatbuffer.data(), static_cast<unsigned>(flatbuffer.size()));
#else
  const ssize_t wrote = write(fd, flatbuffer.data(), flatbuffer.size());
#endif
  ASSERT_EQ(wrote, static_cast<ssize_t>(flatbuffer.size()));
  void* mapped = mmap(nullptr, flatbuffer.size(), PROT_READ | PROT_WRITE,
                      MAP_PRIVATE, fd, 0);
#ifdef _WIN32
  _close(fd);
#else
  close(fd);
#endif
  ASSERT_NE(mapped, MAP_FAILED);
  struct UnmapGuard {
    void* ptr;
    size_t sz;
    std::string path;
    ~UnmapGuard() {
      if (ptr != nullptr) munmap(ptr, sz);
      if (!path.empty()) {
#ifdef _WIN32
        NvidiaUnlink(path.c_str());
#else
        unlink(path.c_str());
#endif
      }
    }
  } guard{mapped, flatbuffer.size(), model_path};

  auto loaded =
      litert::internal::LoadModelFromBuffer(litert::BufferRef<uint8_t>(
          static_cast<const uint8_t*>(mapped), flatbuffer.size()));
  ASSERT_TRUE(loaded.HasValue());
  const auto* ctx = LrtGetCompilerContext();
  const litert::compiler::Subgraph decode_sub(ctx, &(*loaded)->Subgraph(0));
  const litert::compiler::Subgraph prefill_sub(ctx, &(*loaded)->Subgraph(1));

  auto build_pair = [&](const char* groups_flag, uint64_t* decode_bytes_out,
                        uint64_t* total_bytes_out, size_t* decode_holders_out) {
    ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS",
                     groups_flag);
    auto store = TensorRtWeightStoreBuilder::Create(
        model_path, /*granule=*/4096, /*segment_bytes=*/1u << 20);
    ASSERT_TRUE(store.HasValue()) << store.Error().Message();

    auto dec_built = BuildTensorRtEngine(
        decode_sub, /*read_only_value_cache_inputs=*/{}, store->get());
    ASSERT_TRUE(dec_built.HasValue()) << dec_built.Error().Message();
    *decode_holders_out = dec_built->weight_holders.size();
    uint64_t dec_bytes = 0;
    for (const auto& seg : (*store)->segments()) dec_bytes += seg.size;
    *decode_bytes_out = dec_bytes;

    auto pre_built = BuildTensorRtEngine(
        prefill_sub, /*read_only_value_cache_inputs=*/{}, store->get());
    ASSERT_TRUE(pre_built.HasValue()) << pre_built.Error().Message();
    uint64_t tot_bytes = 0;
    for (const auto& seg : (*store)->segments()) tot_bytes += seg.size;
    *total_bytes_out = tot_bytes;
  };

  uint64_t grouped_dec_bytes = 0;
  uint64_t grouped_tot_bytes = 0;
  size_t grouped_dec_holders = 0;
  build_pair("1", &grouped_dec_bytes, &grouped_tot_bytes, &grouped_dec_holders);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  uint64_t head_dec_bytes = 0;
  uint64_t head_tot_bytes = 0;
  size_t head_dec_holders = 0;
  build_pair("0", &head_dec_bytes, &head_tot_bytes, &head_dec_holders);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());

  EXPECT_GT(grouped_dec_holders, 0u);
  EXPECT_EQ(grouped_dec_holders, head_dec_holders);
  EXPECT_EQ(grouped_dec_bytes, head_dec_bytes);
  // Prefill reuses the exact same per-member store locations as grouped decode.
  EXPECT_EQ(grouped_tot_bytes, grouped_dec_bytes);
  EXPECT_EQ(grouped_tot_bytes, head_tot_bytes);
}

// Verifies D8a per-(x, key) bucketing: when one source x feeds rotated
// projections and a separate unrotated projection (not joined by a concat),
// they lower as two independent LiteRtNvidiaRotatedLinearGroup plugins so the
// unrotated branch does not wait behind Launch A.
TEST(RotatedLinearGraphTest, UnrotatedSiblingLowersAsSeparateParallelGroup) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  if (!RotatedLinearPrologueEnabled() || !ProcessUsesCudaInt2Gemm() ||
      ProcessForm() != reference::Form::kSpec) {
    GTEST_SKIP() << "grouped lowering requires prologue + CUDA GEMV + spec";
  }

  constexpr int kRows = 1;
  constexpr int kInDim = 128;
  constexpr int kD = 16;
  constexpr int kM = kInDim / kD;
  constexpr int kOut = 32;

  uint32_t rng_state = 20260499u;
  auto next_int = [&](int lo, int hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng_state >> 16) % span);
  };
  std::vector<float> rd_deq;
  std::vector<float> rm_deq;
  const Factor rd = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kD, 9301u), kD, kD, &rd_deq);
  const Factor rm = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kM, 9302u), kM, kM, &rm_deq);

  Factor w_rot = Int4PerRow();
  w_rot.scale = 1.0f / 128.0f;
  w_rot.bytes.assign(static_cast<size_t>(kOut) * kInDim / 2, 0);
  for (size_t i = 0; i < static_cast<size_t>(kOut) * kInDim; ++i) {
    w_rot.bytes[i / 2] |=
        static_cast<uint8_t>((next_int(-7, 7) & 0xf) << ((i & 1) * 4));
  }
  Factor w_unrot = Int8PerRow();
  w_unrot.scale = 1.0f / 512.0f;
  w_unrot.bytes.resize(static_cast<size_t>(kOut) * kInDim);
  for (auto& byte : w_unrot.bytes) {
    byte = static_cast<uint8_t>(static_cast<int8_t>(next_int(-100, 100)));
  }

  std::vector<float> x(static_cast<size_t>(kRows) * kInDim);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = RoundToBf16(0.4f + static_cast<float>(next_int(-64, 64)) / 96.0f);
  }

  artifact::Builder b;
  const int32_t main_graph = b.NewSubgraph("main");
  const int32_t dummy_body = b.NewSubgraph("dummy_body");
  b.Select(dummy_body);
  b.Output(
      b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, {1, kRows, kInDim})));

  b.Select(main_graph);
  const int32_t x_t =
      b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, kRows, kInDim}));
  const int32_t rd_t =
      rotated_linear_test::internal::AddFactor(b, "rd", rd, kD, kD);
  const int32_t rm_t =
      rotated_linear_test::internal::AddFactor(b, "rm", rm, kM, kM);
  const int32_t wr_t =
      rotated_linear_test::internal::AddFactor(b, "w_rot", w_rot, kOut, kInDim);
  const int32_t wu_t = rotated_linear_test::internal::AddFactor(
      b, "w_unrot", w_unrot, kOut, kInDim);
  const int32_t yr_t =
      b.Tensor("y_rot", tflite::TensorType_FLOAT32, {1, kRows, kOut});
  const int32_t yu_t =
      b.Tensor("y_unrot", tflite::TensorType_FLOAT32, {1, kRows, kOut});
  b.Composite("odml.rotated_linear", dummy_body,
              [](flexbuffers::Builder* f) {
                f->String("act_quant", "dynamic_int8");
                f->Int("rot_d_idx", 2);
                f->Int("rot_m_idx", 3);
              },
              {x_t, wr_t, rd_t, rm_t}, {yr_t});
  b.Composite(
      "odml.rotated_linear", dummy_body,
      [](flexbuffers::Builder* f) { f->String("act_quant", "dynamic_int8"); },
      {x_t, wu_t}, {yu_t});
  // Add the two independent outputs so the engine has one output without
  // concatenating the two keys into a single group.
  const int32_t sum_t = b.AddF(yr_t, yu_t, {1, kRows, kOut});
  b.Output(sum_t);

  Model model;
  model.bytes = b.Pack();
  auto loaded = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
  ASSERT_TRUE(loaded.HasValue());
  model.model = std::move(*loaded);

  std::vector<float> got;
  std::string layers;
  {
    ScopedEnvVar on("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "1");
    RunEngineWithStoreAndCapture(model, x, /*verify_capture=*/true, &got,
                                 &layers);
  }
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearGroup"), 2u)
      << layers;
  EXPECT_EQ(CountSubstring(layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
      << layers;
  EXPECT_EQ(CountSubstring(layers, "cuda_subbyte_gemv"), 0u) << layers;

  auto make_lin = [&](const Factor& f, int bits, bool rotated) {
    reference::Linear lin;
    lin.in_features = kInDim;
    lin.out_features = kOut;
    lin.act_quant = reference::ActQuant::kDynamicInt8;
    lin.centered = false;
    lin.weight = reference::UnpackCodes(
        f.bytes.data(), static_cast<size_t>(kOut) * kInDim, bits);
    lin.scales.resize(kOut);
    for (int r = 0; r < kOut; ++r) {
      lin.scales[r] = rotated_linear_test::RowScale(f, r);
    }
    if (rotated) {
      lin.d = kD;
      lin.rot_d = rd_deq;
      lin.rot_m = rm_deq;
    }
    return lin;
  };
  const std::vector<float> r_rot = reference::Evaluate(
      make_lin(w_rot, 4, true), x, kRows, reference::Form::kSpec);
  const std::vector<float> r_unrot = reference::Evaluate(
      make_lin(w_unrot, 8, false), x, kRows, reference::Form::kSpec);
  std::vector<float> expected(r_rot.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = RoundToBf16(RoundToBf16(r_rot[i]) + RoundToBf16(r_unrot[i]));
  }
  ASSERT_EQ(got.size(), expected.size());
  const float scale_mag = LargestMagnitude(expected);
  ASSERT_GT(scale_mag, 0.25f);
  const float tol = 0.02f * scale_mag;
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }
}

// Verifies D7 FP32 logits on a rotated-linear LM-head with soft-cap tail
// (div -> tanh -> mul -> decode_logits): with
// LITERT_NVIDIA_TENSORRT_FP32_LOGITS enabled (default), the group plugin emits
// FP32 and the soft-cap tail runs in FP32, matching the FP32 reference without
// BF16 logit grid quantization (0.125 in [16, 32)) and replaying identically
// under CUDA graph capture. With =0 the logits fall back to BF16 rounding.
TEST(RotatedLinearGraphTest, Fp32LogitsHeadRotatedLinearWithSoftCap) {
  if (Declined()) GTEST_SKIP() << "the composite is switched off";
  if (!RotatedLinearPrologueEnabled() || !ProcessUsesCudaInt2Gemm() ||
      ProcessForm() != reference::Form::kSpec) {
    GTEST_SKIP() << "grouped lowering requires prologue + CUDA GEMV + spec";
  }

  constexpr int kInDim = 128;
  constexpr int kD = 16;
  constexpr int kM = kInDim / kD;
  constexpr int kVocab = 64;
  constexpr float kSoftCap = 30.0f;

  for (const int rows : {1, 4}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows);
    uint32_t rng_state = 20260701u + static_cast<uint32_t>(rows) * 19u;
    auto next_int = [&](int lo, int hi) {
      rng_state = rng_state * 1664525u + 1013904223u;
      const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
      return lo + static_cast<int>((rng_state >> 16) % span);
    };

    std::vector<float> rd_deq;
    std::vector<float> rm_deq;
    const Factor rd = QuantizePerRowInt8Factor(
        MakeNonSymmetricOrthogonal(kD, 9701u), kD, kD, &rd_deq);
    const Factor rm = QuantizePerRowInt8Factor(
        MakeNonSymmetricOrthogonal(kM, 9702u), kM, kM, &rm_deq);

    // Centered INT2 weights scaled to produce pre-cap logits in ~[-28, 28].
    Factor w_head = Int2PerRow();
    w_head.scale = 0.51371f;
    w_head.bytes.assign(static_cast<size_t>(kVocab) * kInDim / 4, 0);
    for (size_t i = 0; i < static_cast<size_t>(kVocab) * kInDim; ++i) {
      w_head.bytes[i / 4] |=
          static_cast<uint8_t>((next_int(-2, 1) & 0x3) << ((i & 3) * 2));
    }

    std::vector<float> x(static_cast<size_t>(rows) * kInDim);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = RoundToBf16(1.25f + static_cast<float>(next_int(-80, 80)) / 32.0f);
    }

    artifact::Builder b;
    const int32_t main_graph = b.NewSubgraph("main");
    const int32_t dummy_body = b.NewSubgraph("dummy_body");
    b.Select(dummy_body);
    b.Output(
        b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, {1, rows, kInDim})));

    b.Select(main_graph);
    const int32_t x_t =
        b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, rows, kInDim}));
    const int32_t rd_t =
        rotated_linear_test::internal::AddFactor(b, "rd", rd, kD, kD);
    const int32_t rm_t =
        rotated_linear_test::internal::AddFactor(b, "rm", rm, kM, kM);
    const int32_t wh_t = rotated_linear_test::internal::AddFactor(
        b, "w_head", w_head, kVocab, kInDim);
    const int32_t raw_logits =
        b.Tensor("raw_logits", tflite::TensorType_FLOAT32, {1, rows, kVocab});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, wh_t, rd_t, rm_t}, {raw_logits});
    const int32_t cap_t = b.ScalarF32("soft_cap", kSoftCap);
    const int32_t scaled_t =
        b.Binary(tflite::BuiltinOperator_DIV, raw_logits, cap_t,
                 tflite::TensorType_FLOAT32, {1, rows, kVocab});
    const int32_t tanhed_t =
        b.Unary(tflite::BuiltinOperator_TANH, scaled_t,
                tflite::TensorType_FLOAT32, {1, rows, kVocab});
    const int32_t logits_t = b.MulF(tanhed_t, cap_t, {1, rows, kVocab});
    b.graph().tensors[logits_t]->name = "decode_logits";
    b.Output(logits_t);

    Model model;
    model.bytes = b.Pack();
    auto loaded = litert::internal::LoadModelFromBuffer(
        litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
    ASSERT_TRUE(loaded.HasValue());
    model.model = std::move(*loaded);

    std::vector<float> fp32_out;
    std::string fp32_layers;
    {
      ScopedEnvVar grp("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "1");
      ScopedEnvVar on("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", "1");
      RunEngineWithStoreAndCapture(model, x, /*verify_capture=*/true, &fp32_out,
                                   &fp32_layers);
    }
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(fp32_layers, "LiteRtNvidiaRotatedLinearGroup"), 1u)
        << fp32_layers;

    std::vector<float> bf16_out;
    std::string bf16_layers;
    {
      ScopedEnvVar grp("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "1");
      ScopedEnvVar off("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", "0");
      RunEngineWithStoreAndCapture(model, x, /*verify_capture=*/false,
                                   &bf16_out, &bf16_layers);
    }
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(CountSubstring(bf16_layers, "LiteRtNvidiaRotatedLinearGroup"), 1u)
        << bf16_layers;

    reference::Linear lin;
    lin.in_features = kInDim;
    lin.out_features = kVocab;
    lin.act_quant = reference::ActQuant::kDynamicInt8;
    lin.centered = true;
    lin.weight = reference::UnpackCodes(
        w_head.bytes.data(), static_cast<size_t>(kVocab) * kInDim, 2);
    lin.scales.resize(kVocab);
    for (int r = 0; r < kVocab; ++r) {
      lin.scales[r] = rotated_linear_test::RowScale(w_head, r);
    }
    lin.d = kD;
    lin.rot_d = rd_deq;
    lin.rot_m = rm_deq;
    const std::vector<float> ref_raw =
        reference::Evaluate(lin, x, rows, reference::Form::kSpec);
    ASSERT_EQ(fp32_out.size(), ref_raw.size());
    ASSERT_EQ(bf16_out.size(), ref_raw.size());

    float fp32_max_err = 0.0f;
    float bf16_max_err = 0.0f;
    bool saw_non_bf16_output = false;
    for (size_t i = 0; i < ref_raw.size(); ++i) {
      const float expected = kSoftCap * std::tanh(ref_raw[i] / kSoftCap);
      fp32_max_err = std::max(fp32_max_err, std::fabs(fp32_out[i] - expected));
      bf16_max_err = std::max(bf16_max_err, std::fabs(bf16_out[i] - expected));
      if (fp32_out[i] != RoundToBf16(fp32_out[i])) {
        saw_non_bf16_output = true;
      }
    }
    EXPECT_TRUE(saw_non_bf16_output);
    EXPECT_LT(fp32_max_err, 5e-3f) << "bf16_max_err=" << bf16_max_err;
    EXPECT_LT(fp32_max_err * 4.0f, bf16_max_err)
        << "fp32_max_err=" << fp32_max_err << " bf16_max_err=" << bf16_max_err;
  }
}

// Verifies D7 FP32 logits on plain FULLY_CONNECTED heads:
//   1. Named output ("decode_logits_output") with soft-cap + reshape tail uses
//      FP32 scales and FP32 output (strictly tighter than =0 BF16 rounding).
//   2. Unnamed structural fallback (input "decode_embeddings" [1, 1, K] and
//      one-row output [1, 1, V] behind a [V, K] head) engages FP32 logits.
//   3. Grouped sibling head, unsupported tail op (ADD), and multi-consumer tail
//      all keep BF16 cleanly (no regrouping, no broken graph).
TEST(RotatedLinearGraphTest, Fp32LogitsHeadPlainFcAndFallbacks) {
  if (!ProcessUsesCudaInt2Gemm()) {
    GTEST_SKIP() << "requires CUDA subbyte GEMV predequantization";
  }

  constexpr int kInDim = 64;
  constexpr int kVocab = 32;
  constexpr float kSoftCap = 30.0f;

  auto make_int4_fc_weights = [&](artifact::Builder& b, const std::string& name,
                                  int out_ch, std::vector<int8_t>* codes_out,
                                  std::vector<float>* scales_out,
                                  uint32_t seed) -> int32_t {
    uint32_t s = seed;
    auto next = [&]() {
      s = s * 1664525u + 1013904223u;
      return s;
    };
    codes_out->resize(static_cast<size_t>(out_ch) * kInDim);
    std::vector<uint8_t> packed(static_cast<size_t>(out_ch) * kInDim / 2, 0);
    for (size_t i = 0; i < codes_out->size(); ++i) {
      const int8_t v = static_cast<int8_t>((next() >> 24) % 15) - 7;
      (*codes_out)[i] = v;
      packed[i / 2] |= static_cast<uint8_t>((v & 0xf) << ((i & 1) * 4));
    }
    scales_out->resize(out_ch);
    for (int o = 0; o < out_ch; ++o) {
      // Non-BF16-exact scales producing logits in ~[-28, 28].
      (*scales_out)[o] = 0.27371f + 0.00719f * static_cast<float>(o % 9);
    }
    const int32_t t =
        b.Constant(name, tflite::TensorType_INT4, {out_ch, kInDim}, packed);
    auto q = std::make_unique<tflite::QuantizationParametersT>();
    q->scale = *scales_out;
    q->zero_point.assign(out_ch, 0);
    q->quantized_dimension = 0;
    b.graph().tensors[t]->quantization = std::move(q);
    return t;
  };
  auto add_fc = [](artifact::Builder& b, int32_t in_t, int32_t w_t,
                   const std::string& out_name,
                   const artifact::Shape& out_shape) -> int32_t {
    const int32_t out_t = b.F32(out_name, out_shape);
    auto& op =
        b.Op(tflite::BuiltinOperator_FULLY_CONNECTED, {in_t, w_t}, {out_t});
    tflite::FullyConnectedOptionsT opts;
    opts.keep_num_dims = true;
    op.builtin_options.Set(opts);
    return out_t;
  };

  std::vector<float> x_row(kInDim);
  for (int k = 0; k < kInDim; ++k) {
    x_row[k] = RoundToBf16(1.75f + 0.125f * static_cast<float>((k % 15) - 7));
  }

  // Case 1: Named plain FC head with soft-cap + reshape tail (rows = 2).
  {
    constexpr int kRows = 2;
    std::vector<float> x2(static_cast<size_t>(kRows) * kInDim);
    for (int r = 0; r < kRows; ++r) {
      for (int k = 0; k < kInDim; ++k) {
        x2[static_cast<size_t>(r) * kInDim + k] =
            RoundToBf16(x_row[k] * (r == 0 ? 1.0f : -0.875f));
      }
    }
    artifact::Builder b;
    b.Select(b.NewSubgraph("main"));
    const int32_t x_t = b.Input(b.F32("x", {1, kRows, kInDim}));
    std::vector<int8_t> codes;
    std::vector<float> scales;
    const int32_t w_t =
        make_int4_fc_weights(b, "head_w", kVocab, &codes, &scales, 7101u);
    const int32_t fc_out = add_fc(b, x_t, w_t, "fc_out", {1, kRows, kVocab});
    const int32_t cap_t = b.ScalarF32("cap", kSoftCap);
    const int32_t div_t =
        b.Binary(tflite::BuiltinOperator_DIV, fc_out, cap_t,
                 tflite::TensorType_FLOAT32, {1, kRows, kVocab});
    const int32_t tanh_t =
        b.Unary(tflite::BuiltinOperator_TANH, div_t, tflite::TensorType_FLOAT32,
                {1, kRows, kVocab});
    const int32_t mul_t = b.MulF(tanh_t, cap_t, {1, kRows, kVocab});
    const int32_t out_t = b.Reshape(mul_t, {kRows, kVocab});
    b.graph().tensors[out_t]->name = "decode_logits_output";
    b.Output(out_t);

    Model model;
    model.bytes = b.Pack();
    auto loaded = litert::internal::LoadModelFromBuffer(
        litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
    ASSERT_TRUE(loaded.HasValue());
    model.model = std::move(*loaded);

    std::vector<float> fp32_out;
    std::vector<float> bf16_out;
    std::string fp32_layers;
    std::string bf16_layers;
    {
      ScopedEnvVar on("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", "1");
      RunEngineWithStoreAndCapture(model, x2, /*verify_capture=*/true,
                                   &fp32_out, &fp32_layers);
    }
    {
      ScopedEnvVar off("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", "0");
      RunEngineWithStoreAndCapture(model, x2, /*verify_capture=*/false,
                                   &bf16_out, &bf16_layers);
    }
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_NE(fp32_layers.find("cuda_subbyte_gemv_"), std::string::npos)
        << fp32_layers;

    float fp32_max_err = 0.0f;
    float bf16_max_err = 0.0f;
    bool saw_non_bf16 = false;
    for (int r = 0; r < kRows; ++r) {
      for (int o = 0; o < kVocab; ++o) {
        double acc = 0.0;
        for (int k = 0; k < kInDim; ++k) {
          acc +=
              static_cast<double>(x2[static_cast<size_t>(r) * kInDim + k]) *
              static_cast<double>(codes[static_cast<size_t>(o) * kInDim + k]);
        }
        const float raw = static_cast<float>(acc * scales[o]);
        const float exp = kSoftCap * std::tanh(raw / kSoftCap);
        const size_t idx = static_cast<size_t>(r) * kVocab + o;
        fp32_max_err = std::max(fp32_max_err, std::fabs(fp32_out[idx] - exp));
        bf16_max_err = std::max(bf16_max_err, std::fabs(bf16_out[idx] - exp));
        if (fp32_out[idx] != RoundToBf16(fp32_out[idx])) {
          saw_non_bf16 = true;
        }
      }
    }
    EXPECT_TRUE(saw_non_bf16);
    EXPECT_LT(fp32_max_err, 5e-4f) << "bf16_max_err=" << bf16_max_err;
    EXPECT_LT(fp32_max_err * 10.0f, bf16_max_err)
        << "fp32_max_err=" << fp32_max_err << " bf16_max_err=" << bf16_max_err;
  }

  // Case 2: Unnamed structural fallback ("decode_embeddings" -> unnamed
  // output).
  {
    artifact::Builder b;
    b.Select(b.NewSubgraph("main"));
    const int32_t x_t = b.Input(b.F32("decode_embeddings", {1, 1, kInDim}));
    std::vector<int8_t> codes;
    std::vector<float> scales;
    const int32_t w_t =
        make_int4_fc_weights(b, "head_w", kVocab, &codes, &scales, 7201u);
    const int32_t out_t =
        add_fc(b, x_t, w_t, "StatefulPartitionedCall:0", {1, 1, kVocab});
    b.Output(out_t);

    Model model;
    model.bytes = b.Pack();
    auto loaded = litert::internal::LoadModelFromBuffer(
        litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
    ASSERT_TRUE(loaded.HasValue());
    model.model = std::move(*loaded);

    std::vector<float> fp32_out;
    std::string layers;
    {
      ScopedEnvVar on("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", "1");
      RunEngineWithStoreAndCapture(model, x_row, /*verify_capture=*/false,
                                   &fp32_out, &layers);
    }
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    float max_err = 0.0f;
    bool saw_non_bf16 = false;
    for (int o = 0; o < kVocab; ++o) {
      double acc = 0.0;
      for (int k = 0; k < kInDim; ++k) {
        acc += static_cast<double>(x_row[k]) *
               static_cast<double>(codes[static_cast<size_t>(o) * kInDim + k]);
      }
      const float exp = static_cast<float>(acc * scales[o]);
      max_err = std::max(max_err, std::fabs(fp32_out[o] - exp));
      if (fp32_out[o] != RoundToBf16(fp32_out[o])) {
        saw_non_bf16 = true;
      }
    }
    EXPECT_TRUE(saw_non_bf16);
    EXPECT_LT(max_err, 5e-4f);
  }

  // Case 3: Grouped sibling FC head keeps BF16 and does not break GEMV
  // grouping.
  {
    artifact::Builder b;
    b.Select(b.NewSubgraph("main"));
    const int32_t x_t = b.Input(b.F32("x", {1, 1, kInDim}));
    std::vector<int8_t> c0, c1;
    std::vector<float> s0, s1;
    const int32_t w0 = make_int4_fc_weights(b, "w0", kVocab, &c0, &s0, 7301u);
    const int32_t w1 = make_int4_fc_weights(b, "w1", kVocab, &c1, &s1, 7302u);
    const int32_t y0 = add_fc(b, x_t, w0, "logits", {1, 1, kVocab});
    const int32_t y1 = add_fc(b, x_t, w1, "aux", {1, 1, kVocab});
    b.Output(y0);
    b.Output(y1);

    Model model;
    model.bytes = b.Pack();
    auto loaded = litert::internal::LoadModelFromBuffer(
        litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
    ASSERT_TRUE(loaded.HasValue());
    model.model = std::move(*loaded);

    std::string layers;
    {
      ScopedEnvVar on("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", "1");
      const auto outs = RunEngine(model, x_row, &layers);
      ASSERT_EQ(outs.size(), 2u);
      // Grouped head must stay BF16.
      for (float v : outs[0]) {
        EXPECT_EQ(v, RoundToBf16(v));
      }
    }
    EXPECT_NE(layers.find("cuda_subbyte_gemv_group_"), std::string::npos)
        << layers;
  }

  // Case 4: Unsupported tail op (ADD of two activations; an ADD of a float32
  // constant is part of the FP32 tail) keeps BF16.
  {
    artifact::Builder b;
    b.Select(b.NewSubgraph("main"));
    const int32_t x_t = b.Input(b.F32("x", {1, 1, kInDim}));
    std::vector<int8_t> codes;
    std::vector<float> scales;
    const int32_t w_t =
        make_int4_fc_weights(b, "head_w", kVocab, &codes, &scales, 7401u);
    const int32_t fc_out = add_fc(b, x_t, w_t, "fc_out", {1, 1, kVocab});
    const int32_t out_t = b.AddF(fc_out, fc_out, {1, 1, kVocab});
    b.graph().tensors[out_t]->name = "logits";
    b.Output(out_t);

    Model model;
    model.bytes = b.Pack();
    auto loaded = litert::internal::LoadModelFromBuffer(
        litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
    ASSERT_TRUE(loaded.HasValue());
    model.model = std::move(*loaded);

    std::string layers;
    {
      ScopedEnvVar on("LITERT_NVIDIA_TENSORRT_FP32_LOGITS", "1");
      const auto outs = RunEngine(model, x_row, &layers);
      ASSERT_EQ(outs.size(), 1u);
      for (float v : outs[0]) {
        EXPECT_EQ(v, RoundToBf16(v));
      }
    }
  }
}

}  // namespace
}  // namespace litert::nvidia
