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

// The ops of a position preamble (qsa_position_preamble.h) through the graph
// builder, run on the engine against the host's arithmetic: the SIGN of INT32
// tensors, which the builder lowers as two elementwise layers; a SELECT
// between INT32 tensors by that sign, picking the rows a lookup reads of a
// constant table; and the digits of a floor division, as a graph writes it
// with truncating division and a correction, looking up a table each.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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
#include "litert/vendors/nvidia/compiler/qsa_position_preamble.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/qsa_reference.h"
#include "tflite/schema/schema_generated.h"

namespace {

namespace qsa_ref = litert::nvidia::qsa_reference;
using litert::nvidia::quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kBool = kLiteRtElementTypeBool;

// The steps of a preamble, and the rows and width of its tables.
constexpr int kSteps = 64;
constexpr int kRows = 64;
constexpr int kWidth = 8;

// The INT32 constants [1, 1] of the graphs.
constexpr int32_t kOne[] = {1};
constexpr int32_t kRadix[] = {kRows};

// Sets the options that the builder reads of an arithmetic op: no fused
// activation.
template <typename Options>
LiteRtOpT& WithOptions(LiteRtOpT& op) {
  tflite::BuiltinOptionsUnion options;
  options.Set(Options{});
  litert::internal::SetTflOptions(op, std::move(options));
  return op;
}

// A constant INT32 tensor [1, 1] over `value`.
LiteRtTensorT& Int32Constant(Graph& graph, const char* name,
                             const int32_t* value) {
  auto& tensor = graph.Tensor(name, kI32, {1, 1});
  SetWeightsFromUnownedBuffer(
      tensor.Weights(), litert::BufferRef<uint8_t>(value, sizeof(int32_t)));
  return tensor;
}

// A constant FP32 table [kRows, kWidth] over `values`.
LiteRtTensorT& Table(Graph& graph, const char* name,
                     const std::vector<float>& values) {
  auto& tensor = graph.Tensor(name, kF32, {kRows, kWidth});
  SetWeightsFromUnownedBuffer(
      tensor.Weights(),
      litert::BufferRef<uint8_t>(values.data(), values.size() * sizeof(float)));
  return tensor;
}

// The rows that the INT32 tensor `positions` [1, kSteps] names of `table`:
// RESHAPE to a vector, GATHER along the table's rows.
LiteRtTensorT& Lookup(Graph& graph, LiteRtTensorT& table,
                      LiteRtTensorT& positions, const std::string& name) {
  auto& indices = graph.Tensor((name + "_indices").c_str(), kI32, {kSteps});
  graph.Op(kLiteRtOpCodeTflReshape, {&positions}, {&indices});
  auto& rows = graph.Tensor((name + "_rows").c_str(), kF32, {kSteps, kWidth});
  auto& gather = graph.Op(kLiteRtOpCodeTflGather, {&table, &indices}, {&rows});
  tflite::GatherOptionsT gather_options;
  gather_options.axis = 0;
  gather_options.batch_dims = 0;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(gather_options));
  litert::internal::SetTflOptions(gather, std::move(options));
  return rows;
}

// The engine of a graph, with a device buffer per input and output.
class Engine {
 public:
  void Build(Graph& graph, const std::vector<size_t>& input_bytes,
             const std::vector<size_t>& output_bytes) {
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph.Get());
    for (const auto& op : subgraph.Ops()) {
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "op code " << op.Code();
    }
    auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), input_bytes.size());
    ASSERT_EQ(built->output_names.size(), output_bytes.size());
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    ASSERT_NE(runtime_, nullptr);
    engine_.reset(runtime_->deserializeCudaEngine(built->engine.data(),
                                                  built->engine.size()));
    ASSERT_NE(engine_, nullptr);
    context_.reset(engine_->createExecutionContext());
    ASSERT_NE(context_, nullptr);
    input_bytes_ = input_bytes;
    output_bytes_ = output_bytes;
    for (size_t i = 0; i < input_bytes.size(); ++i) {
      void* pointer = nullptr;
      ASSERT_EQ(cudaMalloc(&pointer, input_bytes[i]), cudaSuccess);
      inputs_.push_back(pointer);
      ASSERT_TRUE(
          context_->setTensorAddress(built->input_names[i].c_str(), pointer));
    }
    for (size_t i = 0; i < output_bytes.size(); ++i) {
      void* pointer = nullptr;
      ASSERT_EQ(cudaMalloc(&pointer, output_bytes[i]), cudaSuccess);
      outputs_.push_back(pointer);
      ASSERT_TRUE(
          context_->setTensorAddress(built->output_names[i].c_str(), pointer));
    }
  }

  ~Engine() {
    for (void* pointer : inputs_) cudaFree(pointer);
    for (void* pointer : outputs_) cudaFree(pointer);
  }

  template <typename T>
  void SetInput(int index, const std::vector<T>& host) {
    ASSERT_EQ(host.size() * sizeof(T), input_bytes_[index]);
    ASSERT_EQ(cudaMemcpy(inputs_[index], host.data(), input_bytes_[index],
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  void Run() {
    ASSERT_TRUE(context_->enqueueV3(nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  template <typename T>
  std::vector<T> Output(int index) {
    std::vector<T> host(output_bytes_[index] / sizeof(T));
    EXPECT_EQ(cudaMemcpy(host.data(), outputs_[index], output_bytes_[index],
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

 private:
  litert::nvidia::TensorRtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<void*> inputs_, outputs_;
  std::vector<size_t> input_bytes_, output_bytes_;
};

// Values of every sign and size.
std::vector<int32_t> Int32Values() {
  std::vector<int32_t> values(kSteps);
  uint32_t state = 4321u;
  for (int i = 0; i < kSteps; ++i) {
    state = state * 1664525u + 1013904223u;
    values[i] = static_cast<int32_t>(state) >> (i % 31);
  }
  values[0] = std::numeric_limits<int32_t>::min();
  values[1] = std::numeric_limits<int32_t>::max();
  values[2] = 0;
  values[3] = -1;
  values[4] = 1;
  values[5] = -2;
  values[6] = 2;
  values[7] = 0;
  return values;
}

int32_t Sign(int32_t value) { return (value > 0) - (value < 0); }

// Whole numbers of at most four bits: every activation type holds them and
// their products exactly.
std::vector<float> TableValues(int step, int offset) {
  std::vector<float> values(static_cast<size_t>(kRows) * kWidth);
  for (int r = 0; r < kRows; ++r) {
    for (int w = 0; w < kWidth; ++w) {
      values[r * kWidth + w] =
          static_cast<float>((r * step + w + offset) % 13 + 1);
    }
  }
  return values;
}

TEST(QsaPositionPreambleGraphTest, Int32SignOfEverySignAndSize) {
  Graph graph;
  auto& x = graph.Input("x", kI32, {1, kSteps});
  auto& sign = graph.Tensor("sign", kI32, {1, kSteps});
  graph.Op(kLiteRtOpCodeTflSign, {&x}, {&sign});
  graph.Output(sign);
  Engine engine;
  ASSERT_NO_FATAL_FAILURE(engine.Build(graph, {kSteps * sizeof(int32_t)},
                                       {kSteps * sizeof(int32_t)}));
  const std::vector<int32_t> values = Int32Values();
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(0, values));
  ASSERT_NO_FATAL_FAILURE(engine.Run());
  const auto got = engine.Output<int32_t>(0);
  for (int i = 0; i < kSteps; ++i) {
    EXPECT_EQ(got[i], Sign(values[i])) << i << ": sign of " << values[i];
    EXPECT_EQ(got[i], litert::nvidia::Int32SignByClamp(values[i])) << i;
  }
}

// SIGN, a comparison with it, and the SELECT between INT32 tensors by that
// comparison: a step whose position is positive reads the table's row of
// that position, any other step the row of another index.
TEST(QsaPositionPreambleGraphTest, TheSignPicksTheRowsALookupReads) {
  const std::vector<float> table_values = TableValues(3, 0);
  Graph graph;
  auto& positions = graph.Input("positions", kI32, {1, kSteps});
  auto& others = graph.Input("others", kI32, {1, kSteps});
  auto& signs = graph.Tensor("signs", kI32, {1, kSteps});
  graph.Op(kLiteRtOpCodeTflSign, {&positions}, {&signs});
  auto& not_positive = graph.Tensor("not_positive", kBool, {1, kSteps});
  graph.Op(kLiteRtOpCodeTflNotEqual,
           {&signs, &Int32Constant(graph, "one", kOne)}, {&not_positive});
  auto& picked = graph.Tensor("picked", kI32, {1, kSteps});
  graph.Op(kLiteRtOpCodeTflSelect, {&not_positive, &others, &positions},
           {&picked});
  auto& rows =
      Lookup(graph, Table(graph, "table", table_values), picked, "picked");
  auto& squares = graph.Tensor("squares", kF32, {kSteps, kWidth});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&rows, &rows}, {&squares}));
  graph.Output(squares);
  Engine engine;
  ASSERT_NO_FATAL_FAILURE(
      engine.Build(graph, {kSteps * sizeof(int32_t), kSteps * sizeof(int32_t)},
                   {static_cast<size_t>(kSteps) * kWidth * sizeof(float)}));

  // Positive positions below the table's rows, zeros, and negative ones of
  // every size; the other index of each step.
  std::vector<int32_t> position_values = Int32Values();
  std::vector<int32_t> other_values(kSteps);
  for (int i = 0; i < kSteps; ++i) {
    if (position_values[i] > 0) position_values[i] %= kRows;
    if (i % 5 == 0) position_values[i] = (i * 7 + 1) % kRows;
    other_values[i] = (i * 11 + 5) % kRows;
  }
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(0, position_values));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(1, other_values));
  ASSERT_NO_FATAL_FAILURE(engine.Run());
  const auto got = engine.Output<float>(0);
  int from_positions = 0;
  for (int i = 0; i < kSteps; ++i) {
    const bool positive = position_values[i] > 0;
    from_positions += positive ? 1 : 0;
    const int row = positive ? position_values[i] : other_values[i];
    for (int w = 0; w < kWidth; ++w) {
      const float value = table_values[row * kWidth + w];
      ASSERT_EQ(got[i * kWidth + w], value * value)
          << "step " << i << " (position " << position_values[i] << "), column "
          << w;
    }
  }
  // Both branches of the SELECT were taken.
  EXPECT_GT(from_positions, kSteps / 4);
  EXPECT_LT(from_positions, kSteps);
}

// The digits of positions in a radix, as a graph writes a floor division:
// DIV (truncating), a correction by one where the division is inexact and
// the dividend's SIGN is not the divisor's (SELECT), and the remainder. Each
// digit looks up a table, and the product of the rows leaves the graph.
TEST(QsaPositionPreambleGraphTest, TheDigitsOfAPositionLookUpTheirTables) {
  const std::vector<float> low_values = TableValues(1, 0);
  const std::vector<float> high_values = TableValues(5, 3);
  Graph graph;
  auto& positions = graph.Input("positions", kI32, {1, kSteps});
  auto& one = Int32Constant(graph, "one", kOne);
  auto& radix = Int32Constant(graph, "radix", kRadix);
  const auto int32 = [&](const char* name) -> LiteRtTensorT& {
    return graph.Tensor(name, kI32, {1, kSteps});
  };
  const auto boolean = [&](const char* name) -> LiteRtTensorT& {
    return graph.Tensor(name, kBool, {1, kSteps});
  };
  auto& quotient = int32("quotient");
  WithOptions<tflite::DivOptionsT>(
      graph.Op(kLiteRtOpCodeTflDiv, {&positions, &radix}, {&quotient}));
  auto& back = int32("back");
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&quotient, &radix}, {&back}));
  auto& inexact = boolean("inexact");
  graph.Op(kLiteRtOpCodeTflNotEqual, {&back, &positions}, {&inexact});
  auto& signs = int32("signs");
  graph.Op(kLiteRtOpCodeTflSign, {&positions}, {&signs});
  auto& opposite = boolean("opposite");
  graph.Op(kLiteRtOpCodeTflNotEqual, {&signs, &one}, {&opposite});
  auto& rounds_up = boolean("rounds_up");
  graph.Op(kLiteRtOpCodeTflLogicalAnd, {&inexact, &opposite}, {&rounds_up});
  auto& lowered = int32("lowered");
  WithOptions<tflite::SubOptionsT>(
      graph.Op(kLiteRtOpCodeTflSub, {&quotient, &one}, {&lowered}));
  auto& high = int32("high");
  graph.Op(kLiteRtOpCodeTflSelect, {&rounds_up, &lowered, &quotient}, {&high});
  auto& whole = int32("whole");
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&high, &radix}, {&whole}));
  auto& low = int32("low");
  WithOptions<tflite::SubOptionsT>(
      graph.Op(kLiteRtOpCodeTflSub, {&positions, &whole}, {&low}));
  auto& low_rows =
      Lookup(graph, Table(graph, "low_table", low_values), low, "low");
  auto& high_rows =
      Lookup(graph, Table(graph, "high_table", high_values), high, "high");
  auto& factors = graph.Tensor("factors", kF32, {kSteps, kWidth});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&low_rows, &high_rows}, {&factors}));
  graph.Output(factors);
  Engine engine;
  ASSERT_NO_FATAL_FAILURE(
      engine.Build(graph, {kSteps * sizeof(int32_t)},
                   {static_cast<size_t>(kSteps) * kWidth * sizeof(float)}));

  // Positions of two digits: zero, the radix and its neighbors, multiples,
  // the largest, and others.
  std::vector<int32_t> position_values(kSteps);
  for (int i = 0; i < kSteps; ++i) {
    position_values[i] = (i * 997 + 31) % (kRows * kRows);
  }
  position_values[0] = 0;
  position_values[1] = 1;
  position_values[2] = kRows - 1;
  position_values[3] = kRows;
  position_values[4] = kRows + 1;
  position_values[5] = 17 * kRows;
  position_values[6] = kRows * kRows - 1;
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(0, position_values));
  ASSERT_NO_FATAL_FAILURE(engine.Run());
  const auto got = engine.Output<float>(0);
  for (int i = 0; i < kSteps; ++i) {
    const int high_digit = position_values[i] / kRows;
    const int low_digit = position_values[i] % kRows;
    for (int w = 0; w < kWidth; ++w) {
      ASSERT_EQ(got[i * kWidth + w], low_values[low_digit * kWidth + w] *
                                         high_values[high_digit * kWidth + w])
          << "position " << position_values[i] << ", column " << w;
    }
  }
}

float RoundToBf16(float value) {
  return qsa_ref::Bf16BitsToFloat(qsa_ref::FloatToBf16Bits(value));
}

// A constant FP32 tensor of `dims` over `values`.
LiteRtTensorT& FloatConstant(Graph& graph, const char* name,
                             std::vector<int32_t> dims,
                             const std::vector<float>& values) {
  auto& tensor = graph.Tensor(name, kF32, std::move(dims));
  SetWeightsFromUnownedBuffer(
      tensor.Weights(),
      litert::BufferRef<uint8_t>(values.data(), values.size() * sizeof(float)));
  return tensor;
}

// The rows that `positions` [1, steps] names of `table` [rows, width].
LiteRtTensorT& LookupRows(Graph& graph, LiteRtTensorT& table,
                          LiteRtTensorT& positions, int steps, int width,
                          const std::string& name) {
  auto& indices = graph.Tensor((name + "_indices").c_str(), kI32, {steps});
  graph.Op(kLiteRtOpCodeTflReshape, {&positions}, {&indices});
  auto& rows = graph.Tensor((name + "_rows").c_str(), kF32, {steps, width});
  auto& gather = graph.Op(kLiteRtOpCodeTflGather, {&table, &indices}, {&rows});
  tflite::GatherOptionsT gather_options;
  gather_options.axis = 0;
  gather_options.batch_dims = 0;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(gather_options));
  litert::internal::SetTflOptions(gather, std::move(options));
  return rows;
}

// Non-negative floor division of `positions` [1, steps] by `radix`, returning
// {high, low} each [1, steps].
std::pair<LiteRtTensorT*, LiteRtTensorT*> SplitDigits(
    Graph& graph, LiteRtTensorT& positions, int steps, LiteRtTensorT& one,
    LiteRtTensorT& radix, const std::string& prefix) {
  const auto int32 = [&](const std::string& name) -> LiteRtTensorT& {
    return graph.Tensor((prefix + "_" + name).c_str(), kI32, {1, steps});
  };
  const auto boolean = [&](const std::string& name) -> LiteRtTensorT& {
    return graph.Tensor((prefix + "_" + name).c_str(), kBool, {1, steps});
  };
  auto& quotient = int32("quotient");
  WithOptions<tflite::DivOptionsT>(
      graph.Op(kLiteRtOpCodeTflDiv, {&positions, &radix}, {&quotient}));
  auto& back = int32("back");
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&quotient, &radix}, {&back}));
  auto& inexact = boolean("inexact");
  graph.Op(kLiteRtOpCodeTflNotEqual, {&back, &positions}, {&inexact});
  auto& signs = int32("signs");
  graph.Op(kLiteRtOpCodeTflSign, {&positions}, {&signs});
  auto& opposite = boolean("opposite");
  graph.Op(kLiteRtOpCodeTflNotEqual, {&signs, &one}, {&opposite});
  auto& rounds_up = boolean("rounds_up");
  graph.Op(kLiteRtOpCodeTflLogicalAnd, {&inexact, &opposite}, {&rounds_up});
  auto& lowered = int32("lowered");
  WithOptions<tflite::SubOptionsT>(
      graph.Op(kLiteRtOpCodeTflSub, {&quotient, &one}, {&lowered}));
  auto& high = int32("high");
  graph.Op(kLiteRtOpCodeTflSelect, {&rounds_up, &lowered, &quotient}, {&high});
  auto& whole = int32("whole");
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&high, &radix}, {&whole}));
  auto& low = int32("low");
  WithOptions<tflite::SubOptionsT>(
      graph.Op(kLiteRtOpCodeTflSub, {&positions, &whole}, {&low}));
  return {&high, &low};
}

// Builds full-mantissa radix rotary tables [radix, width] for angles
// (digit * scale) * 10000^(-2*(w % (width/2))/width).
void FillRotaryRadixTables(int radix, int width, double scale,
                           std::vector<float>* cos_table,
                           std::vector<float>* sin_table) {
  cos_table->resize(static_cast<size_t>(radix) * width);
  sin_table->resize(static_cast<size_t>(radix) * width);
  const int half = width / 2;
  for (int d = 0; d < radix; ++d) {
    for (int w = 0; w < width; ++w) {
      const double freq =
          std::pow(10000.0, -(2.0 * (w % half)) / static_cast<double>(width));
      const double angle = static_cast<double>(d) * scale * freq;
      (*cos_table)[static_cast<size_t>(d) * width + w] =
          static_cast<float>(std::cos(angle));
      (*sin_table)[static_cast<size_t>(d) * width + w] =
          static_cast<float>(std::sin(angle));
    }
  }
}

// Arithmetic on an INT32 position cast to float stays in FP32 and narrows once
// when consumed by a BF16 activation op: e.g. 257 + 0.25 -> BF16(257.25)=258
// (not BF16(257)+0.25=256), 1027 + 1.25 -> BF16(1028.25)=1032 (not 1024), while
// exact powers of two and small integers stay bit-identical.
TEST(QsaPositionPreambleGraphTest,
     ExactFp32PositionArithmeticNarrowsOnceForBf16Consumers) {
  constexpr int kCount = 8;
  const std::vector<float> offsets = {0.0f,  0.0f,  0.0f,  0.25f,
                                      1.25f, 1.25f, 0.25f, 0.0f};
  Graph graph;
  auto& pos = graph.Input("pos", kI32, {1, kCount});
  auto& x = graph.Input("x", kF32, {1, kCount});
  auto& pos_f = graph.Tensor("pos_f", kF32, {1, kCount});
  graph.Op(kLiteRtOpCodeTflCast, {&pos}, {&pos_f});
  auto& offset = FloatConstant(graph, "offset", {1, kCount}, offsets);
  auto& shifted = graph.Tensor("shifted", kF32, {1, kCount});
  WithOptions<tflite::AddOptionsT>(
      graph.Op(kLiteRtOpCodeTflAdd, {&pos_f, &offset}, {&shifted}));
  // Consumed by a BF16 op (runtime activation `x` has no exact FP32 view).
  auto& scaled = graph.Tensor("scaled", kF32, {1, kCount});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&x, &shifted}, {&scaled}));
  graph.Output(scaled);

  Engine engine;
  ASSERT_NO_FATAL_FAILURE(
      engine.Build(graph, {kCount * sizeof(int32_t), kCount * sizeof(float)},
                   {kCount * sizeof(float)}));
  const std::vector<int32_t> pos_vals = {0, 1, 256, 257, 513, 1027, 257, 2048};
  const std::vector<float> x_vals = {1.0f, 1.0f, 1.0f, 1.0f,
                                     1.0f, 1.0f, 1.5f, 1.0f};
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(0, pos_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(1, x_vals));
  ASSERT_NO_FATAL_FAILURE(engine.Run());
  const auto got = engine.Output<float>(0);
  for (int i = 0; i < kCount; ++i) {
    const float exact_shifted = static_cast<float>(pos_vals[i]) + offsets[i];
    const float expected =
        RoundToBf16(RoundToBf16(x_vals[i]) * RoundToBf16(exact_shifted));
    EXPECT_EQ(got[i], expected) << "index " << i << " pos=" << pos_vals[i];
  }
}

// Full-mantissa radix rotary tables (radix 1024, positions up to 262,143):
// trig angle addition cos(a)cos(b)-sin(a)sin(b) and sin(a)cos(b)+cos(a)sin(b)
// keeps full FP32 precision at graph outputs and narrows once (no radix cliff)
// when multiplied by a runtime BF16 activation.
TEST(QsaPositionPreambleGraphTest,
     RadixTrigAdditionPreservesFp32AndSingleRoundedBf16AcrossBoundaries) {
  constexpr int kBigRadix = 1024;
  constexpr int32_t kBigRadixVal[] = {kBigRadix};
  std::vector<float> low_cos_vals, low_sin_vals, high_cos_vals, high_sin_vals;
  FillRotaryRadixTables(kBigRadix, kWidth, 1.0, &low_cos_vals, &low_sin_vals);
  FillRotaryRadixTables(kBigRadix, kWidth, static_cast<double>(kBigRadix),
                        &high_cos_vals, &high_sin_vals);

  Graph graph;
  auto& positions = graph.Input("positions", kI32, {1, kSteps});
  auto& act = graph.Input("act", kF32, {kSteps, kWidth});
  auto& one = Int32Constant(graph, "one", kOne);
  auto& radix = Int32Constant(graph, "radix", kBigRadixVal);
  auto [high, low] = SplitDigits(graph, positions, kSteps, one, radix, "d");

  auto& lc = LookupRows(
      graph, FloatConstant(graph, "lc_t", {kBigRadix, kWidth}, low_cos_vals),
      *low, kSteps, kWidth, "lc");
  auto& ls = LookupRows(
      graph, FloatConstant(graph, "ls_t", {kBigRadix, kWidth}, low_sin_vals),
      *low, kSteps, kWidth, "ls");
  auto& hc = LookupRows(
      graph, FloatConstant(graph, "hc_t", {kBigRadix, kWidth}, high_cos_vals),
      *high, kSteps, kWidth, "hc");
  auto& hs = LookupRows(
      graph, FloatConstant(graph, "hs_t", {kBigRadix, kWidth}, high_sin_vals),
      *high, kSteps, kWidth, "hs");

  auto& lchc = graph.Tensor("lchc", kF32, {kSteps, kWidth});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&lc, &hc}, {&lchc}));
  auto& lshs = graph.Tensor("lshs", kF32, {kSteps, kWidth});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&ls, &hs}, {&lshs}));
  auto& cos_out = graph.Tensor("cos_out", kF32, {kSteps, kWidth});
  WithOptions<tflite::SubOptionsT>(
      graph.Op(kLiteRtOpCodeTflSub, {&lchc, &lshs}, {&cos_out}));

  auto& lshc = graph.Tensor("lshc", kF32, {kSteps, kWidth});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&ls, &hc}, {&lshc}));
  auto& lchs = graph.Tensor("lchs", kF32, {kSteps, kWidth});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&lc, &hs}, {&lchs}));
  auto& sin_out = graph.Tensor("sin_out", kF32, {kSteps, kWidth});
  WithOptions<tflite::AddOptionsT>(
      graph.Op(kLiteRtOpCodeTflAdd, {&lshc, &lchs}, {&sin_out}));

  // Activation-side consumer (RoPE pattern): MUL(act, cos_out) in BF16.
  auto& rotated = graph.Tensor("rotated", kF32, {kSteps, kWidth});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&act, &cos_out}, {&rotated}));

  graph.Output(cos_out);
  graph.Output(sin_out);
  graph.Output(rotated);

  const size_t factor_bytes = static_cast<size_t>(kSteps) * kWidth * 4;
  Engine engine;
  ASSERT_NO_FATAL_FAILURE(
      engine.Build(graph, {kSteps * sizeof(int32_t), factor_bytes},
                   {factor_bytes, factor_bytes, factor_bytes}));

  const int32_t boundary_positions[] = {0,    1,     255,   256,    257,
                                        1023, 1024,  1025,  1127,   1174,
                                        2053, 65535, 65536, 131072, 262143};
  std::vector<int32_t> pos_vals(kSteps);
  for (int i = 0; i < kSteps; ++i) {
    pos_vals[i] = (i * 4099 + 17) % 262144;
  }
  for (size_t i = 0; i < std::size(boundary_positions); ++i) {
    pos_vals[i] = boundary_positions[i];
  }
  std::vector<float> act_vals(static_cast<size_t>(kSteps) * kWidth);
  for (size_t i = 0; i < act_vals.size(); ++i) {
    act_vals[i] = RoundToBf16(
        static_cast<float>(std::sin(0.31 * static_cast<double>(i) + 0.5)) *
        1.75f);
  }
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(0, pos_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(1, act_vals));
  ASSERT_NO_FATAL_FAILURE(engine.Run());

  const auto got_cos = engine.Output<float>(0);
  const auto got_sin = engine.Output<float>(1);
  const auto got_rot = engine.Output<float>(2);
  for (int i = 0; i < kSteps; ++i) {
    const int hi = pos_vals[i] / kBigRadix;
    const int lo = pos_vals[i] % kBigRadix;
    for (int w = 0; w < kWidth; ++w) {
      const size_t idx = static_cast<size_t>(i) * kWidth + w;
      const float lc_v = low_cos_vals[static_cast<size_t>(lo) * kWidth + w];
      const float ls_v = low_sin_vals[static_cast<size_t>(lo) * kWidth + w];
      const float hc_v = high_cos_vals[static_cast<size_t>(hi) * kWidth + w];
      const float hs_v = high_sin_vals[static_cast<size_t>(hi) * kWidth + w];
      const float ref_cos = lc_v * hc_v - ls_v * hs_v;
      const float ref_sin = ls_v * hc_v + lc_v * hs_v;
      // Full FP32 precision at graph outputs (BF16 path errs up to ~1.2e-2).
      ASSERT_NEAR(got_cos[idx], ref_cos, 1e-6f)
          << "pos=" << pos_vals[i] << " w=" << w;
      ASSERT_NEAR(got_sin[idx], ref_sin, 1e-6f)
          << "pos=" << pos_vals[i] << " w=" << w;
      ASSERT_NEAR(got_cos[idx] * got_cos[idx] + got_sin[idx] * got_sin[idx],
                  1.0f, 1e-5f)
          << "pos=" << pos_vals[i] << " w=" << w;
      // Activation-side BF16 consumer gets round-once(FP32 cos) bit-for-bit
      // (using got_cos, already verified within 1e-6 of ref_cos, so FMA vs
      // non-FMA FP32 rounding cannot flake a BF16 half-way tie).
      const float expected_rot =
          RoundToBf16(RoundToBf16(act_vals[idx]) * RoundToBf16(got_cos[idx]));
      ASSERT_EQ(got_rot[idx], expected_rot)
          << "pos=" << pos_vals[i] << " w=" << w;
    }
  }
}

// Radix-computed block_cos / block_sin feed odml.qsa_indexer_update in FP32
// (GetQsaFp32Operand reads exact_fp32_map_): block keys rotated past the radix
// boundary match qsa_reference::IndexerUpdate fed exact FP32 rotary factors.
TEST(QsaPositionPreambleGraphTest, RadixBlockFactorsFeedQsaIndexerInFp32) {
  constexpr int kIdxRows = 4;
  constexpr int kIdxHeads = 4;
  constexpr int kIdxDim = 64;
  constexpr int kRotary = 32;
  constexpr int kBlocks = 128;  // Spans two digits of radix 64 (kRows).
  constexpr int kMaskLen = kBlocks * 4;
  constexpr int kTopk = 8;
  constexpr int kStartBlock = 96;  // high_digit = 1, low_digit = 32.
  constexpr int kStartPos = kStartBlock * 4;
  constexpr float kScale = 0.25f;

  std::vector<float> low_cos_vals, low_sin_vals, high_cos_vals, high_sin_vals;
  FillRotaryRadixTables(kRows, kRotary, 4.0, &low_cos_vals, &low_sin_vals);
  FillRotaryRadixTables(kRows, kRotary, 4.0 * kRows, &high_cos_vals,
                        &high_sin_vals);
  std::vector<float> norm_vals(kIdxDim);
  for (int d = 0; d < kIdxDim; ++d) {
    norm_vals[d] = 0.75f + 0.01f * static_cast<float>(d % 17);
  }

  Graph graph;
  auto& block_pos = graph.Input("block_pos", kI32, {1, kBlocks});
  auto& q_idx = graph.Input("q_idx", kF32, {1, kIdxRows, kIdxHeads, kIdxDim});
  auto& k_idx = graph.Input("k_idx", kF32, {1, kIdxRows, kIdxDim});
  auto& ring = graph.Input("kv_cache_qsa_ring_0", kF32, {1, 4, kIdxDim});
  auto& pool = graph.Input("kv_cache_qsa_pool_0", kF32, {1, kBlocks, kIdxDim});
  auto& start_pos = graph.Input("start_pos", kI32, {1});
  auto& mask = graph.Input("mask", kBool, {1, 1, kIdxRows, kMaskLen});

  auto& one = Int32Constant(graph, "one", kOne);
  auto& radix = Int32Constant(graph, "radix", kRadix);
  auto [high, low] = SplitDigits(graph, block_pos, kBlocks, one, radix, "blk");

  auto& lc = LookupRows(
      graph, FloatConstant(graph, "lc_t", {kRows, kRotary}, low_cos_vals), *low,
      kBlocks, kRotary, "lc");
  auto& ls = LookupRows(
      graph, FloatConstant(graph, "ls_t", {kRows, kRotary}, low_sin_vals), *low,
      kBlocks, kRotary, "ls");
  auto& hc = LookupRows(
      graph, FloatConstant(graph, "hc_t", {kRows, kRotary}, high_cos_vals),
      *high, kBlocks, kRotary, "hc");
  auto& hs = LookupRows(
      graph, FloatConstant(graph, "hs_t", {kRows, kRotary}, high_sin_vals),
      *high, kBlocks, kRotary, "hs");

  auto& lchc = graph.Tensor("lchc", kF32, {kBlocks, kRotary});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&lc, &hc}, {&lchc}));
  auto& lshs = graph.Tensor("lshs", kF32, {kBlocks, kRotary});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&ls, &hs}, {&lshs}));
  auto& cos_2d = graph.Tensor("cos_2d", kF32, {kBlocks, kRotary});
  WithOptions<tflite::SubOptionsT>(
      graph.Op(kLiteRtOpCodeTflSub, {&lchc, &lshs}, {&cos_2d}));
  auto& block_cos = graph.Tensor("block_cos", kF32, {1, kBlocks, kRotary});
  graph.Op(kLiteRtOpCodeTflReshape, {&cos_2d}, {&block_cos});

  auto& lshc = graph.Tensor("lshc", kF32, {kBlocks, kRotary});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&ls, &hc}, {&lshc}));
  auto& lchs = graph.Tensor("lchs", kF32, {kBlocks, kRotary});
  WithOptions<tflite::MulOptionsT>(
      graph.Op(kLiteRtOpCodeTflMul, {&lc, &hs}, {&lchs}));
  auto& sin_2d = graph.Tensor("sin_2d", kF32, {kBlocks, kRotary});
  WithOptions<tflite::AddOptionsT>(
      graph.Op(kLiteRtOpCodeTflAdd, {&lshc, &lchs}, {&sin_2d}));
  auto& block_sin = graph.Tensor("block_sin", kF32, {1, kBlocks, kRotary});
  graph.Op(kLiteRtOpCodeTflReshape, {&sin_2d}, {&block_sin});

  auto& norm_t = FloatConstant(graph, "k_norm_weight", {kIdxDim}, norm_vals);
  auto& topk = graph.Tensor("topk", kI32, {1, kIdxRows, kTopk});
  auto& ring_out =
      graph.Tensor("kv_cache_qsa_ring_0_out", kF32, {1, 4, kIdxDim});
  auto& pool_out =
      graph.Tensor("kv_cache_qsa_pool_0_out", kF32, {1, kBlocks, kIdxDim});
  graph.Composite("odml.qsa_indexer_update",
                  [](flexbuffers::Builder* attributes) {
                    attributes->Int("block_topk", kTopk);
                    attributes->Int("compress_ratio", 4);
                    attributes->Float("rms_norm_eps", 1e-6f);
                    attributes->Float("scale", kScale);
                  },
                  {&q_idx, &k_idx, &ring, &pool, &norm_t, &block_cos,
                   &block_sin, &start_pos, &mask},
                  {&topk, &ring_out, &pool_out});
  graph.Output(topk);
  graph.Output(ring_out);
  graph.Output(pool_out);

  Engine engine;
  ASSERT_NO_FATAL_FAILURE(engine.Build(
      graph,
      {kBlocks * sizeof(int32_t),
       static_cast<size_t>(kIdxRows) * kIdxHeads * kIdxDim * sizeof(float),
       static_cast<size_t>(kIdxRows) * kIdxDim * sizeof(float),
       static_cast<size_t>(4) * kIdxDim * sizeof(float),
       static_cast<size_t>(kBlocks) * kIdxDim * sizeof(float), sizeof(int32_t),
       static_cast<size_t>(kIdxRows) * kMaskLen},
      {static_cast<size_t>(kIdxRows) * kTopk * sizeof(int32_t),
       static_cast<size_t>(4) * kIdxDim * sizeof(float),
       static_cast<size_t>(kBlocks) * kIdxDim * sizeof(float)}));

  std::vector<int32_t> block_pos_vals(kBlocks);
  std::vector<float> ref_cos(static_cast<size_t>(kBlocks) * kRotary);
  std::vector<float> ref_sin(static_cast<size_t>(kBlocks) * kRotary);
  for (int b = 0; b < kBlocks; ++b) {
    block_pos_vals[b] = b;
    const int hi = b / kRows;
    const int lo = b % kRows;
    for (int w = 0; w < kRotary; ++w) {
      const float lc_v = low_cos_vals[static_cast<size_t>(lo) * kRotary + w];
      const float ls_v = low_sin_vals[static_cast<size_t>(lo) * kRotary + w];
      const float hc_v = high_cos_vals[static_cast<size_t>(hi) * kRotary + w];
      const float hs_v = high_sin_vals[static_cast<size_t>(hi) * kRotary + w];
      ref_cos[static_cast<size_t>(b) * kRotary + w] = lc_v * hc_v - ls_v * hs_v;
      ref_sin[static_cast<size_t>(b) * kRotary + w] = ls_v * hc_v + lc_v * hs_v;
    }
  }
  // BF16-representable inputs so only rotary-factor precision differs.
  std::vector<float> q_vals(static_cast<size_t>(kIdxRows) * kIdxHeads *
                            kIdxDim);
  for (size_t i = 0; i < q_vals.size(); ++i) {
    q_vals[i] = RoundToBf16(
        static_cast<float>(std::sin(0.19 * static_cast<double>(i) + 0.2)));
  }
  std::vector<float> k_vals(static_cast<size_t>(kIdxRows) * kIdxDim);
  for (size_t i = 0; i < k_vals.size(); ++i) {
    k_vals[i] = RoundToBf16(
        static_cast<float>(std::cos(0.23 * static_cast<double>(i) + 0.4)));
  }
  std::vector<float> ring_vals(static_cast<size_t>(4) * kIdxDim, 0.0f);
  std::vector<float> pool_vals(static_cast<size_t>(kBlocks) * kIdxDim, 0.0f);
  for (int b = 0; b < kStartBlock; ++b) {
    for (int d = 0; d < kIdxDim; ++d) {
      pool_vals[static_cast<size_t>(b) * kIdxDim + d] = static_cast<float>(
          std::sin(0.13 * static_cast<double>(b * kIdxDim + d) + 0.7));
    }
  }
  std::vector<int32_t> start_vals = {kStartPos};
  std::vector<uint8_t> mask_vals(static_cast<size_t>(kIdxRows) * kMaskLen, 0);
  for (int r = 0; r < kIdxRows; ++r) {
    for (int c = 0; c <= kStartPos + r; ++c) {
      mask_vals[static_cast<size_t>(r) * kMaskLen + c] = 1;
    }
  }

  ASSERT_NO_FATAL_FAILURE(engine.SetInput(0, block_pos_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(1, q_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(2, k_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(3, ring_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(4, pool_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(5, start_vals));
  ASSERT_NO_FATAL_FAILURE(engine.SetInput(6, mask_vals));
  ASSERT_NO_FATAL_FAILURE(engine.Run());

  const auto got_topk = engine.Output<int32_t>(0);
  const auto got_pool = engine.Output<float>(2);

  qsa_ref::IndexerShape shape;
  shape.rows = kIdxRows;
  shape.index_heads = kIdxHeads;
  shape.index_dim = kIdxDim;
  shape.rotary_dim = kRotary;
  shape.max_blocks = kBlocks;
  shape.block_topk = kTopk;
  shape.mask_len = kMaskLen;
  shape.eps = 1e-6f;
  shape.scale = kScale;
  qsa_ref::Mask ref_mask;
  ref_mask.bools = mask_vals.data();
  ref_mask.len = kMaskLen;
  std::vector<float> ref_ring = ring_vals;
  std::vector<float> ref_pool = pool_vals;
  const auto expected =
      qsa_ref::IndexerUpdate(shape, q_vals, k_vals, ref_ring, ref_pool,
                             norm_vals, ref_cos, ref_sin, kStartPos, ref_mask);

  // The newly written block (kStartBlock = 96, past radix 64) was rotated by
  // radix-computed block_cos/block_sin; BF16 factors err by ~1e-2 here.
  for (int d = 0; d < kIdxDim; ++d) {
    const size_t idx = static_cast<size_t>(kStartBlock) * kIdxDim + d;
    ASSERT_NEAR(got_pool[idx], ref_pool[idx], 1e-4f) << "dim=" << d;
  }
  EXPECT_EQ(got_topk, expected.topk);
}

}  // namespace
