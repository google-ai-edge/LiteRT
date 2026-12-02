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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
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
#include "tflite/schema/schema_generated.h"

namespace {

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

}  // namespace
