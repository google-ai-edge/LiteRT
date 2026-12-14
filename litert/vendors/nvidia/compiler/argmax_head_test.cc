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

#include "litert/vendors/nvidia/compiler/argmax_head.h"

#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kF16 = kLiteRtElementTypeFloat16;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kI64 = kLiteRtElementTypeInt64;
constexpr auto kI4 = kLiteRtElementTypeInt4;
constexpr auto kI8 = kLiteRtElementTypeInt8;

constexpr int kDim = 32;
constexpr int kVocab = 128;

litert::compiler::Subgraph View(Graph& graph) {
  return litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get());
}

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

LiteRtTensorT& Int64Constant(Graph& graph, const char* name, int64_t value,
                             std::vector<int32_t> dims,
                             std::vector<std::vector<uint8_t>>& storage) {
  storage.emplace_back(sizeof(int64_t));
  std::memcpy(storage.back().data(), &value, sizeof(int64_t));
  auto& tensor = graph.Tensor(name, kI64, std::move(dims));
  SetWeightsFromUnownedBuffer(
      tensor.Weights(),
      litert::BufferRef<uint8_t>(storage.back().data(), sizeof(int64_t)));
  return tensor;
}

LiteRtTensorT& Int32ScalarConstant(Graph& graph, const char* name,
                                   int32_t value,
                                   std::vector<std::vector<uint8_t>>& storage) {
  storage.emplace_back(sizeof(int32_t));
  std::memcpy(storage.back().data(), &value, sizeof(int32_t));
  auto& tensor = graph.Tensor(name, kI32, {});
  SetWeightsFromUnownedBuffer(
      tensor.Weights(),
      litert::BufferRef<uint8_t>(storage.back().data(), sizeof(int32_t)));
  return tensor;
}

// A vocabulary head: FULLY_CONNECTED(x [1, rows, dim], W [vocab, dim]) ->
// logits [1, rows, vocab] -> ARG_MAX(axis) -> draft_ids [1, rows].
struct HeadGraph {
  Graph graph;
  std::vector<std::vector<uint8_t>> storage;
  LiteRtTensorT* x = nullptr;
  LiteRtTensorT* logits = nullptr;
  LiteRtTensorT* draft_ids = nullptr;
  LiteRtOpT* fc = nullptr;
  LiteRtOpT* argmax = nullptr;

  HeadGraph(int rows = 1, int32_t axis = -1,
            LiteRtElementType weight_type = kI4,
            LiteRtElementType out_type = kI32, bool export_logits = false,
            bool export_ids = true, bool with_cast_reshape = false,
            bool int64_axis = false, bool scalar_axis = false) {
    x = &graph.Input("x", kF32, {1, rows, kDim});
    const size_t weight_bytes =
        weight_type == kI4
            ? static_cast<size_t>(kVocab) * kDim / 2
            : (weight_type == kI8 ? static_cast<size_t>(kVocab) * kDim
                                  : static_cast<size_t>(kVocab) * kDim * 4);
    auto& w =
        graph.Zeros("lm_head_w", weight_type, {kVocab, kDim}, weight_bytes);
    auto& fc_out = graph.Tensor("fc_logits", kF32, {1, rows, kVocab});
    fc = &graph.Op(kLiteRtOpCodeTflFullyConnected, {x, &w}, {&fc_out});
    logits = &fc_out;
    if (with_cast_reshape) {
      auto& cast_out = graph.Tensor("logits_f16", kF16, {1, rows, kVocab});
      graph.Op(kLiteRtOpCodeTflCast, {logits}, {&cast_out});
      auto& reshaped = graph.Tensor("logits_2d", kF16, {rows, kVocab});
      graph.Op(kLiteRtOpCodeTflReshape,
               {&cast_out, &graph.Constant("shape", {rows, kVocab})},
               {&reshaped});
      logits = &reshaped;
    }
    if (export_logits) {
      graph.Output(*logits);
    }
    LiteRtTensorT* axis_t = nullptr;
    if (int64_axis) {
      axis_t = &Int64Constant(
          graph, "axis", axis,
          scalar_axis ? std::vector<int32_t>{} : std::vector<int32_t>{1},
          storage);
    } else if (scalar_axis) {
      axis_t = &Int32ScalarConstant(graph, "axis", axis, storage);
    } else {
      axis_t = &graph.Constant("axis", {axis});
    }
    const std::vector<int32_t> id_dims = with_cast_reshape
                                             ? std::vector<int32_t>{rows}
                                             : std::vector<int32_t>{1, rows};
    draft_ids = &graph.Tensor("draft_ids", out_type, id_dims);
    argmax = &graph.Op(kLiteRtOpCodeTflArgMax, {logits, axis_t}, {draft_ids});
    if (export_ids) {
      graph.Output(*draft_ids);
    }
  }
};

TEST(ArgMaxHeadTest, MatchesDrafterHeadAcrossRowsWeightsAndAxisForms) {
  for (int rows : {1, 2, 4, 8}) {
    for (int32_t axis : {-1, 2}) {
      for (LiteRtElementType wt : {kI4, kI8, kF32}) {
        HeadGraph head(rows, axis, wt, kI32);
        const auto match = MatchArgMaxHead(View(*head.argmax));
        ASSERT_TRUE(match.has_value()) << rows << " " << axis;
        EXPECT_EQ(match->head_fc, head.fc);
        EXPECT_EQ(match->logits, head.logits);
        EXPECT_EQ(match->rows, rows);
        EXPECT_EQ(match->vocab, kVocab);
        EXPECT_THAT(ArgMaxHeadOps(View(head.graph)),
                    UnorderedElementsAre(head.argmax));
      }
    }
  }
  // Scalar axis, INT64 axis, INT64 output, and intermediate CAST+RESHAPE.
  {
    HeadGraph head(/*rows=*/4, /*axis=*/1, kI4, kI64, /*export_logits=*/false,
                   /*export_ids=*/true, /*with_cast_reshape=*/true,
                   /*int64_axis=*/true, /*scalar_axis=*/true);
    const auto match = MatchArgMaxHead(View(*head.argmax));
    ASSERT_TRUE(match.has_value());
    EXPECT_EQ(match->head_fc, head.fc);
    EXPECT_EQ(match->rows, 4);
    EXPECT_EQ(match->vocab, kVocab);
  }
  // Rank-1 logits -> scalar output.
  {
    Graph graph;
    std::vector<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kF32, {kDim});
    auto& w = graph.Zeros("w", kI4, {kVocab, kDim}, kVocab * kDim / 2);
    auto& logits = graph.Tensor("logits", kF32, {kVocab});
    auto& fc = graph.Op(kLiteRtOpCodeTflFullyConnected, {&x, &w}, {&logits});
    auto& id = graph.Tensor("id", kI32, {});
    auto& argmax = graph.Op(
        kLiteRtOpCodeTflArgMax,
        {&logits, &Int32ScalarConstant(graph, "axis", 0, storage)}, {&id});
    graph.Output(id);
    const auto match = MatchArgMaxHead(View(argmax));
    ASSERT_TRUE(match.has_value());
    EXPECT_EQ(match->head_fc, &fc);
    EXPECT_EQ(match->rows, 1);
    EXPECT_EQ(match->vocab, kVocab);
  }
}

TEST(ArgMaxHeadTest, MatchesWhenLogitsAreAlsoExportedAsGraphOutput) {
  // The mtp_drafter_logits variant: FULLY_CONNECTED read by ARG_MAX AND
  // exported as `logits`.
  for (int rows : {1, 4}) {
    HeadGraph head(rows, /*axis=*/-1, kI8, kI32, /*export_logits=*/true);
    const auto match = MatchArgMaxHead(View(*head.argmax));
    ASSERT_TRUE(match.has_value()) << rows;
    EXPECT_EQ(match->head_fc, head.fc);
    EXPECT_EQ(match->logits, head.logits);
    EXPECT_THAT(ArgMaxHeadOps(View(head.graph)),
                UnorderedElementsAre(head.argmax));
  }
}

TEST(ArgMaxHeadTest, MatchesIntegerReshapeAndCastToGraphOutputs) {
  HeadGraph head(/*rows=*/4, /*axis=*/-1, kI4, kI32, /*export_logits=*/false,
                 /*export_ids=*/false);
  auto& as_i64 = head.graph.Tensor("ids_i64", kI64, {1, 4});
  head.graph.Op(kLiteRtOpCodeTflCast, {head.draft_ids}, {&as_i64});
  auto& flat = head.graph.Tensor("ids_flat", kI64, {4});
  head.graph.Op(kLiteRtOpCodeTflReshape,
                {&as_i64, &head.graph.Constant("s", {4})}, {&flat});
  head.graph.Output(flat);
  EXPECT_TRUE(MatchArgMaxHead(View(*head.argmax)).has_value());
  EXPECT_THAT(ArgMaxHeadOps(View(head.graph)),
              UnorderedElementsAre(head.argmax));
}

TEST(ArgMaxHeadTest, RejectsOtherAxesAndRuntimeAxis) {
  for (int32_t bad_axis : {0, 1, -2, 3}) {
    HeadGraph head(/*rows=*/4, bad_axis);
    EXPECT_FALSE(MatchArgMaxHead(View(*head.argmax)).has_value()) << bad_axis;
    EXPECT_THAT(ArgMaxHeadOps(View(head.graph)), IsEmpty()) << bad_axis;
  }
  // Runtime (non-constant) axis.
  {
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 4, kDim});
    auto& w = graph.Zeros("w", kI4, {kVocab, kDim}, kVocab * kDim / 2);
    auto& logits = graph.Tensor("logits", kF32, {1, 4, kVocab});
    graph.Op(kLiteRtOpCodeTflFullyConnected, {&x, &w}, {&logits});
    auto& dyn_axis = graph.Input("axis", kI32, {1});
    auto& out = graph.Tensor("out", kI32, {1, 4});
    auto& argmax =
        graph.Op(kLiteRtOpCodeTflArgMax, {&logits, &dyn_axis}, {&out});
    graph.Output(out);
    EXPECT_FALSE(MatchArgMaxHead(View(argmax)).has_value());
  }
}

TEST(ArgMaxHeadTest, RejectsRowsExceedingEight) {
  HeadGraph head(/*rows=*/9);
  EXPECT_FALSE(MatchArgMaxHead(View(*head.argmax)).has_value());
  EXPECT_THAT(ArgMaxHeadOps(View(head.graph)), IsEmpty());
}

TEST(ArgMaxHeadTest, RejectsNonHeadProducerOrReshapeAcrossVocab) {
  // Non-head producer (ADD).
  {
    Graph graph;
    auto& a = graph.Input("a", kF32, {1, 1, kVocab});
    auto& b = graph.Input("b", kF32, {1, 1, kVocab});
    auto& sum = graph.Tensor("sum", kF32, {1, 1, kVocab});
    graph.Op(kLiteRtOpCodeTflAdd, {&a, &b}, {&sum});
    auto& out = graph.Tensor("out", kI32, {1, 1});
    auto& argmax = graph.Op(kLiteRtOpCodeTflArgMax,
                            {&sum, &graph.Constant("axis", {-1})}, {&out});
    graph.Output(out);
    EXPECT_FALSE(MatchArgMaxHead(View(argmax)).has_value());
  }
  // Graph input directly (no defining op).
  {
    Graph graph;
    auto& in = graph.Input("in", kF32, {1, 1, kVocab});
    auto& out = graph.Tensor("out", kI32, {1, 1});
    auto& argmax = graph.Op(kLiteRtOpCodeTflArgMax,
                            {&in, &graph.Constant("axis", {-1})}, {&out});
    graph.Output(out);
    EXPECT_FALSE(MatchArgMaxHead(View(argmax)).has_value());
  }
  // FULLY_CONNECTED with non-constant weights.
  {
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 1, kDim});
    auto& w = graph.Input("w", kF32, {kVocab, kDim});
    auto& logits = graph.Tensor("logits", kF32, {1, 1, kVocab});
    graph.Op(kLiteRtOpCodeTflFullyConnected, {&x, &w}, {&logits});
    auto& out = graph.Tensor("out", kI32, {1, 1});
    auto& argmax = graph.Op(kLiteRtOpCodeTflArgMax,
                            {&logits, &graph.Constant("axis", {-1})}, {&out});
    graph.Output(out);
    EXPECT_FALSE(MatchArgMaxHead(View(argmax)).has_value());
  }
  // RESHAPE that splits the vocab axis before ARG_MAX.
  {
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 1, kDim});
    auto& w = graph.Zeros("w", kI4, {kVocab, kDim}, kVocab * kDim / 2);
    auto& logits = graph.Tensor("logits", kF32, {1, 1, kVocab});
    graph.Op(kLiteRtOpCodeTflFullyConnected, {&x, &w}, {&logits});
    auto& reshaped = graph.Tensor("reshaped", kF32, {1, 2, kVocab / 2});
    graph.Op(kLiteRtOpCodeTflReshape,
             {&logits, &graph.Constant("shape", {1, 2, kVocab / 2})},
             {&reshaped});
    auto& out = graph.Tensor("out", kI32, {1, 2});
    auto& argmax = graph.Op(kLiteRtOpCodeTflArgMax,
                            {&reshaped, &graph.Constant("axis", {-1})}, {&out});
    graph.Output(out);
    EXPECT_FALSE(MatchArgMaxHead(View(argmax)).has_value());
  }
  // Logits read by another internal op besides ARG_MAX.
  {
    HeadGraph head(/*rows=*/1);
    auto& relu_out = head.graph.Tensor("relu", kF32, {1, 1, kVocab});
    head.graph.Op(kLiteRtOpCodeTflRelu, {head.logits}, {&relu_out});
    head.graph.Output(relu_out);
    EXPECT_FALSE(MatchArgMaxHead(View(*head.argmax)).has_value());
  }
}

TEST(ArgMaxHeadTest, RejectsResultReadByFloatOrOtherOpOrDeadEnd) {
  // Result cast to float.
  {
    HeadGraph head(/*rows=*/1, /*axis=*/-1, kI4, kI32, /*export_logits=*/false,
                   /*export_ids=*/false);
    auto& as_f32 = head.graph.Tensor("as_f32", kF32, {1, 1});
    head.graph.Op(kLiteRtOpCodeTflCast, {head.draft_ids}, {&as_f32});
    head.graph.Output(as_f32);
    EXPECT_FALSE(MatchArgMaxHead(View(*head.argmax)).has_value());
  }
  // Result read by an integer ADD.
  {
    HeadGraph head(/*rows=*/1, /*axis=*/-1, kI4, kI32, /*export_logits=*/false,
                   /*export_ids=*/true);
    auto& shifted = head.graph.Tensor("shifted", kI32, {1, 1});
    head.graph.Op(kLiteRtOpCodeTflAdd,
                  {head.draft_ids, &head.graph.Constant("one", {1})},
                  {&shifted});
    head.graph.Output(shifted);
    EXPECT_FALSE(MatchArgMaxHead(View(*head.argmax)).has_value());
  }
  // Result used as shape operand (arg 1) of a RESHAPE on a float tensor.
  {
    HeadGraph head(/*rows=*/1, /*axis=*/-1, kI4, kI32, /*export_logits=*/false,
                   /*export_ids=*/true);
    auto& f = head.graph.Input("f", kF32, {1});
    auto& r = head.graph.Tensor("r", kF32, {1});
    head.graph.Op(kLiteRtOpCodeTflReshape, {&f, head.draft_ids}, {&r});
    head.graph.Output(r);
    EXPECT_FALSE(MatchArgMaxHead(View(*head.argmax)).has_value());
  }
  // Result is a dead end (not a graph output, no consumers).
  {
    HeadGraph head(/*rows=*/1, /*axis=*/-1, kI4, kI32, /*export_logits=*/false,
                   /*export_ids=*/false);
    EXPECT_FALSE(MatchArgMaxHead(View(*head.argmax)).has_value());
    EXPECT_THAT(ArgMaxHeadOps(View(head.graph)), IsEmpty());
  }
}

}  // namespace
}  // namespace litert::nvidia
