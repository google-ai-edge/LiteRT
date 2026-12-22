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

#include "litert/vendors/nvidia/compiler/float_head_chunks.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kF16 = kLiteRtElementTypeFloat16;
constexpr auto kI8 = kLiteRtElementTypeInt8;
constexpr auto kI32 = kLiteRtElementTypeInt32;

// A head's sizes: the width of the activations and the vocabulary.
constexpr int kDim = 8;
constexpr int kVocab = 24;

// ---------------------------------------------------------------------------
// The row ranges.
// ---------------------------------------------------------------------------

// The ranges as {first row, rows} pairs.
std::vector<std::pair<uint64_t, uint64_t>> Ranges(
    const std::vector<FloatHeadChunk>& chunks) {
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (const FloatHeadChunk& chunk : chunks) {
    ranges.emplace_back(chunk.first_row, chunk.rows);
  }
  return ranges;
}

using RangeList = std::vector<std::pair<uint64_t, uint64_t>>;

TEST(PlanFloatHeadChunksTest, WholeWeightsUnderTheCap) {
  const auto chunks = PlanFloatHeadChunks(10, 4, 4, 1000);
  ASSERT_TRUE(chunks.has_value());
  EXPECT_EQ(Ranges(*chunks), (RangeList{{0, 10}}));
}

TEST(PlanFloatHeadChunksTest, WholeWeightsOfExactlyTheCap) {
  const auto chunks = PlanFloatHeadChunks(10, 4, 4, 160);
  ASSERT_TRUE(chunks.has_value());
  EXPECT_EQ(Ranges(*chunks), (RangeList{{0, 10}}));
}

TEST(PlanFloatHeadChunksTest, EqualRangesThatFitExactly) {
  const auto chunks = PlanFloatHeadChunks(8, 4, 4, 64);
  ASSERT_TRUE(chunks.has_value());
  EXPECT_EQ(Ranges(*chunks), (RangeList{{0, 4}, {4, 4}}));
}

TEST(PlanFloatHeadChunksTest, LastRangeHoldsTheRemainder) {
  const auto chunks = PlanFloatHeadChunks(10, 4, 4, 64);
  ASSERT_TRUE(chunks.has_value());
  EXPECT_EQ(Ranges(*chunks), (RangeList{{0, 4}, {4, 4}, {8, 2}}));
}

TEST(PlanFloatHeadChunksTest, CapThatIsNoMultipleOfARow) {
  // 12 bytes a row, two rows under 30 bytes.
  const auto chunks = PlanFloatHeadChunks(7, 3, 4, 30);
  ASSERT_TRUE(chunks.has_value());
  EXPECT_EQ(Ranges(*chunks), (RangeList{{0, 2}, {2, 2}, {4, 2}, {6, 1}}));
}

TEST(PlanFloatHeadChunksTest, OneRowARange) {
  const auto chunks = PlanFloatHeadChunks(3, 4, 4, 16);
  ASSERT_TRUE(chunks.has_value());
  EXPECT_EQ(Ranges(*chunks), (RangeList{{0, 1}, {1, 1}, {2, 1}}));
}

TEST(PlanFloatHeadChunksTest, OneRowOverTheCapHasNoPlan) {
  EXPECT_FALSE(PlanFloatHeadChunks(10, 4, 4, 15).has_value());
  EXPECT_FALSE(PlanFloatHeadChunks(10, 4, 4, 0).has_value());
}

TEST(PlanFloatHeadChunksTest, EmptySizesHaveNoPlan) {
  EXPECT_FALSE(PlanFloatHeadChunks(0, 4, 4, 64).has_value());
  EXPECT_FALSE(PlanFloatHeadChunks(10, 0, 4, 64).has_value());
  EXPECT_FALSE(PlanFloatHeadChunks(10, 4, 0, 64).has_value());
}

TEST(PlanFloatHeadChunksTest, MoreRangesThanAHeadTakesHaveNoPlan) {
  EXPECT_TRUE(PlanFloatHeadChunks(kMaxFloatHeadChunks, 1, 4, 4).has_value());
  EXPECT_FALSE(
      PlanFloatHeadChunks(kMaxFloatHeadChunks + 1, 1, 4, 4).has_value());
}

TEST(PlanFloatHeadChunksTest, WeightsAboveFourGibibytesIn64Bits) {
  // 8 GiB of weights under a cap of 256 MiB: nothing is allocated but the
  // ranges.
  constexpr uint64_t kRows = uint64_t{1} << 20;
  constexpr uint64_t kColumns = 2048;
  constexpr uint64_t kCap = uint64_t{256} << 20;
  const auto chunks = PlanFloatHeadChunks(kRows, kColumns, 4, kCap);
  ASSERT_TRUE(chunks.has_value());
  ASSERT_EQ(chunks->size(), 32u);
  uint64_t next = 0;
  for (const FloatHeadChunk& chunk : *chunks) {
    EXPECT_EQ(chunk.first_row, next);
    EXPECT_GT(chunk.rows, 0u);
    EXPECT_LE(chunk.rows * kColumns * 4, kCap);
    next += chunk.rows;
  }
  EXPECT_EQ(next, kRows);
}

TEST(PlanFloatHeadChunksTest, RowBytesThatOverflowHaveNoPlan) {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  EXPECT_FALSE(PlanFloatHeadChunks(2, kMax / 2, 4, kMax).has_value());
  // The largest row that fits 64 bits is a range of its own.
  const auto chunks = PlanFloatHeadChunks(2, kMax / 4, 4, kMax);
  ASSERT_TRUE(chunks.has_value());
  EXPECT_EQ(Ranges(*chunks), (RangeList{{0, 1}, {1, 1}}));
}

// ---------------------------------------------------------------------------
// The terminal head.
// ---------------------------------------------------------------------------

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

// The token the matcher gives `op`, "" when it takes it.
std::string Token(LiteRtOpT& op) {
  const TerminalFloatHeadMatch match = MatchTerminalFloatHead(View(op));
  if (match.head.has_value()) {
    EXPECT_EQ(match.reject_reason, nullptr);
    return "";
  }
  return match.reject_reason == nullptr ? "(no token)" : match.reject_reason;
}

LiteRtTensorT& Activations(Graph& graph) {
  return graph.Input("hidden", kF32, {1, 1, kDim});
}

// Constant FLOAT32 weights [vocab, dim].
LiteRtTensorT& Weights(Graph& graph) {
  return graph.Zeros("weights", kF32, {kVocab, kDim},
                     static_cast<size_t>(kVocab) * kDim * sizeof(float));
}

// A constant FLOAT32 scalar.
LiteRtTensorT& Scalar(Graph& graph, const char* name) {
  return graph.Zeros(name, kF32, {}, sizeof(float));
}

LiteRtTensorT& Logits(Graph& graph, const char* name) {
  return graph.Tensor(name, kF32, {1, 1, kVocab});
}

LiteRtOpT& Head(Graph& graph, LiteRtTensorT& x, LiteRtTensorT& weights,
                LiteRtTensorT& out, LiteRtTensorT* bias = nullptr) {
  std::vector<LiteRtTensorT*> inputs = {&x, &weights};
  if (bias != nullptr) {
    inputs.push_back(bias);
  }
  return graph.Op(kLiteRtOpCodeTflFullyConnected, std::move(inputs), {&out});
}

// ADD, SUB, MUL or DIV of `a` and `b` with a fused activation.
template <typename Options>
LiteRtTensorT& Binary(Graph& graph, LiteRtOpCode code, LiteRtTensorT& a,
                      LiteRtTensorT& b, const char* name,
                      tflite::ActivationFunctionType activation =
                          tflite::ActivationFunctionType_NONE) {
  auto& out = Logits(graph, name);
  auto& op = graph.Op(code, {&a, &b}, {&out});
  Options options;
  options.fused_activation_function = activation;
  tflite::BuiltinOptionsUnion holder;
  holder.Set(std::move(options));
  litert::internal::SetTflOptions(op, std::move(holder));
  return out;
}

LiteRtTensorT& Unary(Graph& graph, LiteRtOpCode code, LiteRtTensorT& x,
                     const char* name, LiteRtElementType type = kF32) {
  auto& out = graph.Tensor(name, type, {1, 1, kVocab});
  graph.Op(code, {&x}, {&out});
  return out;
}

TEST(TerminalFloatHeadTest, TakesAHeadWhoseResultLeavesTheGraph) {
  Graph graph;
  auto& logits = Logits(graph, "logits");
  auto& head = Head(graph, Activations(graph), Weights(graph), logits);
  graph.Output(logits);
  const TerminalFloatHeadMatch match = MatchTerminalFloatHead(View(head));
  ASSERT_TRUE(match.head.has_value());
  EXPECT_EQ(match.reject_reason, nullptr);
  EXPECT_EQ(match.head->rows, static_cast<uint64_t>(kVocab));
  EXPECT_EQ(match.head->columns, static_cast<uint64_t>(kDim));
  EXPECT_EQ(match.head->tail_ops, 0);
}

TEST(TerminalFloatHeadTest, TakesTheSoftCapTail) {
  // logits = tanh(head / cap) * cap, as a product by the reciprocal.
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  auto& scaled = Binary<tflite::MulOptionsT>(
      graph, kLiteRtOpCodeTflMul, raw, Scalar(graph, "inverse_cap"), "scaled");
  auto& squashed = Unary(graph, kLiteRtOpCodeTflTanh, scaled, "squashed");
  auto& logits = Binary<tflite::MulOptionsT>(
      graph, kLiteRtOpCodeTflMul, squashed, Scalar(graph, "cap"), "logits");
  graph.Output(logits);
  const TerminalFloatHeadMatch match = MatchTerminalFloatHead(View(head));
  ASSERT_TRUE(match.head.has_value());
  EXPECT_EQ(match.head->tail_ops, 3);
}

TEST(TerminalFloatHeadTest, TakesEveryOpOfTheTailGrammar) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& bias = graph.Zeros("bias", kF32, {kVocab}, kVocab * sizeof(float));
  auto& head = Head(graph, Activations(graph), Weights(graph), raw, &bias);
  auto& shifted = Binary<tflite::AddOptionsT>(
      graph, kLiteRtOpCodeTflAdd,
      graph.Zeros("offset", kF32, {kVocab}, kVocab * sizeof(float)), raw,
      "shifted");
  auto& divided = Binary<tflite::DivOptionsT>(
      graph, kLiteRtOpCodeTflDiv, shifted, Scalar(graph, "cap"), "divided");
  auto& centered = Binary<tflite::SubOptionsT>(
      graph, kLiteRtOpCodeTflSub, divided,
      graph.Zeros("center", kF32, {kVocab}, kVocab * sizeof(float)),
      "centered");
  auto& half = Unary(graph, kLiteRtOpCodeTflCast, centered, "half", kF16);
  auto& flat = graph.Reshape(half, "flat", kF16, {1, kVocab}, 0.0f);
  graph.Output(flat);
  const TerminalFloatHeadMatch match = MatchTerminalFloatHead(View(head));
  ASSERT_TRUE(match.head.has_value());
  EXPECT_EQ(match.head->tail_ops, 5);
}

TEST(TerminalFloatHeadTest, NotTerminalWithTwoReaders) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  graph.Output(Unary(graph, kLiteRtOpCodeTflTanh, raw, "squashed"));
  graph.Output(graph.Reshape(raw, "flat", kF32, {1, kVocab}, 0.0f));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWhenTheResultIsAlsoRead) {
  // An output of the graph that an op of the graph reads too.
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  graph.Output(raw);
  graph.Output(Unary(graph, kLiteRtOpCodeTflTanh, raw, "squashed"));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWhenATailValueAlsoLeavesTheGraph) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  auto& squashed = Unary(graph, kLiteRtOpCodeTflTanh, raw, "squashed");
  graph.Output(squashed);
  graph.Output(graph.Reshape(squashed, "flat", kF32, {1, kVocab}, 0.0f));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalBeforeAnOpOutsideTheGrammar) {
  for (const LiteRtOpCode code :
       {kLiteRtOpCodeTflLogistic, kLiteRtOpCodeTflSoftmax,
        kLiteRtOpCodeTflRelu}) {
    Graph graph;
    auto& raw = Logits(graph, "raw");
    auto& head = Head(graph, Activations(graph), Weights(graph), raw);
    graph.Output(Unary(graph, code, raw, "activated"));
    EXPECT_EQ(Token(head), kFloatHeadNotTerminal) << "op code " << code;
  }
}

TEST(TerminalFloatHeadTest, NotTerminalBeforeAnotherProjection) {
  Graph graph;
  auto& hidden = graph.Tensor("inner", kF32, {1, 1, kVocab});
  auto& head = Head(graph, Activations(graph), Weights(graph), hidden);
  auto& next_weights = graph.Zeros("next_weights", kF32, {kDim, kVocab},
                                   kDim * kVocab * sizeof(float));
  auto& out = graph.Tensor("out", kF32, {1, 1, kDim});
  Head(graph, hidden, next_weights, out);
  graph.Output(out);
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWhenScaledByATensor) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  auto& gate = graph.Input("gate", kF32, {1, 1, kVocab});
  graph.Output(Binary<tflite::MulOptionsT>(graph, kLiteRtOpCodeTflMul, raw,
                                           gate, "gated"));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWhenScaledByAVector) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  auto& scales = graph.Zeros("scales", kF32, {kVocab}, kVocab * sizeof(float));
  graph.Output(Binary<tflite::MulOptionsT>(graph, kLiteRtOpCodeTflMul, raw,
                                           scales, "scaled"));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWithAFusedActivationInTheTail) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  graph.Output(Binary<tflite::MulOptionsT>(
      graph, kLiteRtOpCodeTflMul, raw, Scalar(graph, "cap"), "clipped",
      tflite::ActivationFunctionType_RELU6));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWhenShiftedByATensor) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  auto& shift = graph.Input("shift", kF32, {1, 1, kVocab});
  graph.Output(Binary<tflite::AddOptionsT>(graph, kLiteRtOpCodeTflAdd, raw,
                                           shift, "shifted"));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWhenCastToIntegers) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  graph.Output(Unary(graph, kLiteRtOpCodeTflCast, raw, "ids", kI32));
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalWhenTheResultStaysInTheGraph) {
  // Nothing reads the result and it is no output of the graph.
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, NotTerminalBehindALongerTailThanTheBuildersWalk) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  LiteRtTensorT* value = &raw;
  for (int i = 0; i < 12; ++i) {
    value = &Unary(graph, kLiteRtOpCodeTflTanh, *value,
                   ("squashed" + std::to_string(i)).c_str());
  }
  graph.Output(*value);
  EXPECT_EQ(Token(head), kFloatHeadNotTerminal);
}

TEST(TerminalFloatHeadTest, TakesTheLongestTailOfTheBuildersWalk) {
  Graph graph;
  auto& raw = Logits(graph, "raw");
  auto& head = Head(graph, Activations(graph), Weights(graph), raw);
  LiteRtTensorT* value = &raw;
  for (int i = 0; i < 11; ++i) {
    value = &Unary(graph, kLiteRtOpCodeTflTanh, *value,
                   ("squashed" + std::to_string(i)).c_str());
  }
  graph.Output(*value);
  EXPECT_EQ(Token(head), "");
}

TEST(TerminalFloatHeadTest, WeightsFormComputedWeights) {
  Graph graph;
  auto& logits = Logits(graph, "logits");
  auto& weights = graph.Input("weights", kF32, {kVocab, kDim});
  auto& head = Head(graph, Activations(graph), weights, logits);
  graph.Output(logits);
  EXPECT_EQ(Token(head), kFloatHeadWeightsForm);
}

TEST(TerminalFloatHeadTest, WeightsFormOtherTypes) {
  {
    Graph graph;
    auto& logits = Logits(graph, "logits");
    auto& weights = graph.Zeros("weights", kF16, {kVocab, kDim},
                                kVocab * kDim * sizeof(uint16_t));
    auto& head = Head(graph, Activations(graph), weights, logits);
    graph.Output(logits);
    EXPECT_EQ(Token(head), kFloatHeadWeightsForm);
  }
  {
    // Quantized weights are other lowerings'.
    Graph graph;
    auto& logits = Logits(graph, "logits");
    auto& weights = graph.Tensor("weights", kI8, {kVocab, kDim}, 0.02f);
    auto& head = Head(graph, Activations(graph), weights, logits);
    graph.Output(logits);
    EXPECT_EQ(Token(head), kFloatHeadWeightsForm);
  }
}

TEST(TerminalFloatHeadTest, WeightsFormOtherShapes) {
  {
    Graph graph;
    auto& logits = Logits(graph, "logits");
    auto& weights = graph.Zeros("weights", kF32, {1, kVocab, kDim},
                                kVocab * kDim * sizeof(float));
    auto& head = Head(graph, Activations(graph), weights, logits);
    graph.Output(logits);
    EXPECT_EQ(Token(head), kFloatHeadWeightsForm);
  }
  {
    // A constant that holds fewer elements than its shape.
    Graph graph;
    auto& logits = Logits(graph, "logits");
    auto& weights =
        graph.Zeros("weights", kF32, {kVocab, kDim}, kVocab * sizeof(float));
    auto& head = Head(graph, Activations(graph), weights, logits);
    graph.Output(logits);
    EXPECT_EQ(Token(head), kFloatHeadWeightsForm);
  }
}

TEST(TerminalFloatHeadTest, WeightsFormComputedBias) {
  Graph graph;
  auto& logits = Logits(graph, "logits");
  auto& bias = graph.Input("bias", kF32, {kVocab});
  auto& head = Head(graph, Activations(graph), Weights(graph), logits, &bias);
  graph.Output(logits);
  EXPECT_EQ(Token(head), kFloatHeadWeightsForm);
}

TEST(TerminalFloatHeadTest, WeightsFormOfAnotherOp) {
  Graph graph;
  auto& x = Activations(graph);
  auto& out = graph.Tensor("out", kF32, {1, 1, kDim});
  auto& op = graph.Op(kLiteRtOpCodeTflTanh, {&x}, {&out});
  graph.Output(out);
  EXPECT_EQ(Token(op), kFloatHeadWeightsForm);
}

}  // namespace
}  // namespace litert::nvidia
