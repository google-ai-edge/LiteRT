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

#include "litert/vendors/nvidia/compiler/hat_weights.h"

#include <cstddef>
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
constexpr auto kI32 = kLiteRtElementTypeInt32;

// The source coordinates and the entries of the table along one axis.
constexpr int kSources = 16;
constexpr int kEntries = 8;

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

size_t ElementBytes(LiteRtElementType type) { return type == kF16 ? 2 : 4; }

LiteRtTensorT& Result(LiteRtOpT& op) { return *op.Outputs().front(); }

// The source coordinates [sources, 1], computed at run time.
LiteRtTensorT& Sources(Graph& graph, LiteRtElementType type = kF32) {
  return graph.Input("sources", type, {kSources, 1});
}

// The coordinates [1, entries] of the table's entries, a constant: the
// predicate reads no values.
LiteRtTensorT& Grid(Graph& graph, LiteRtElementType type = kF32) {
  return graph.Zeros("grid", type, {1, kEntries},
                     kEntries * ElementBytes(type));
}

// The constant a hat weight takes the distance from.
LiteRtTensorT& One(Graph& graph, LiteRtElementType type = kF32) {
  return graph.Zeros("one", type, {1}, ElementBytes(type));
}

// A tensor [sources, entries] computed at run time.
LiteRtTensorT& Runtime(Graph& graph, const char* name) {
  return graph.Input(name, kF32, {kSources, kEntries});
}

// An op of `code` from `inputs` to a tensor [sources, entries] of its own.
LiteRtOpT& AddOp(Graph& graph, LiteRtOpCode code,
                 std::vector<LiteRtTensorT*> inputs,
                 LiteRtElementType type = kF32) {
  auto& result = graph.Tensor("result", type, {kSources, kEntries});
  return graph.Op(code, std::move(inputs), {&result});
}

// lhs - rhs, held at zero from below with `relu`.
LiteRtOpT& Sub(Graph& graph, LiteRtTensorT& lhs, LiteRtTensorT& rhs,
               bool relu = false, LiteRtElementType type = kF32) {
  auto& op = AddOp(graph, kLiteRtOpCodeTflSub, {&lhs, &rhs}, type);
  tflite::SubOptionsT sub;
  sub.fused_activation_function = relu ? tflite::ActivationFunctionType_RELU
                                       : tflite::ActivationFunctionType_NONE;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(sub));
  litert::internal::SetTflOptions(op, std::move(options));
  return op;
}

LiteRtOpT& Abs(Graph& graph, LiteRtTensorT& operand,
               LiteRtElementType type = kF32) {
  return AddOp(graph, kLiteRtOpCodeTflAbs, {&operand}, type);
}

// The hat weight over `abs`, which leaves the graph: one - abs, held at zero
// from below.
LiteRtOpT& Hat(Graph& graph, LiteRtOpT& abs, bool relu = true,
               LiteRtElementType type = kF32) {
  auto& hat = Sub(graph, One(graph, type), Result(abs), relu, type);
  graph.Output(Result(hat));
  return hat;
}

TEST(HatWeightsTest, TheAbsOfAHatWeightIsOne) {
  {
    Graph graph;
    auto& difference = Sub(graph, Sources(graph), Grid(graph));
    auto& abs = Abs(graph, Result(difference));
    auto& hat = Hat(graph, abs);
    EXPECT_TRUE(IsHatWeightAbs(View(abs)));
    // The ops around it are none.
    EXPECT_FALSE(IsHatWeightAbs(View(difference)));
    EXPECT_FALSE(IsHatWeightAbs(View(hat)));
  }
  {
    // The distance taken from the constant.
    Graph graph;
    auto& abs = Abs(graph, Result(Sub(graph, Grid(graph), Sources(graph))));
    Hat(graph, abs);
    EXPECT_TRUE(IsHatWeightAbs(View(abs)));
  }
  {
    // A hat weight that another op holds at zero.
    Graph graph;
    auto& abs = Abs(graph, Result(Sub(graph, Sources(graph), Grid(graph))));
    Hat(graph, abs, /*relu=*/false);
    EXPECT_TRUE(IsHatWeightAbs(View(abs)));
  }
}

// What a hat weight takes the ABS of: the difference of a tensor computed at
// run time and a constant.
TEST(HatWeightsTest, AnAbsOfAnotherOperandIsNone) {
  const auto is_hat_weight_abs = [](Graph& graph, LiteRtTensorT& operand) {
    auto& abs = Abs(graph, operand);
    Hat(graph, abs);
    return IsHatWeightAbs(View(abs));
  };
  {
    // An input of the graph.
    Graph graph;
    EXPECT_FALSE(is_hat_weight_abs(graph, Runtime(graph, "distance")));
  }
  {
    // A sum.
    Graph graph;
    auto& sum =
        AddOp(graph, kLiteRtOpCodeTflAdd, {&Sources(graph), &Grid(graph)});
    EXPECT_FALSE(is_hat_weight_abs(graph, Result(sum)));
  }
  {
    // The difference of two tensors computed at run time.
    Graph graph;
    auto& difference = Sub(graph, Sources(graph), Runtime(graph, "other"));
    EXPECT_FALSE(is_hat_weight_abs(graph, Result(difference)));
  }
  {
    // The difference of two constants.
    Graph graph;
    auto& difference = Sub(graph, Grid(graph), Grid(graph));
    EXPECT_FALSE(is_hat_weight_abs(graph, Result(difference)));
  }
  {
    // A product.
    Graph graph;
    auto& product =
        AddOp(graph, kLiteRtOpCodeTflMul, {&Sources(graph), &Grid(graph)});
    EXPECT_FALSE(is_hat_weight_abs(graph, Result(product)));
  }
}

// What reads the ABS of a hat weight: one SUB, which takes it from a constant.
TEST(HatWeightsTest, AnAbsWithOtherReadersIsNone) {
  // The ABS of a difference as a hat weight has it, without a reader.
  const auto add_abs = [](Graph& graph) -> LiteRtOpT& {
    return Abs(graph, Result(Sub(graph, Sources(graph), Grid(graph))));
  };
  {
    // A MAXIMUM with a constant: the floor of another model's gate.
    Graph graph;
    auto& abs = add_abs(graph);
    AddOp(graph, kLiteRtOpCodeTflMaximum, {&Result(abs), &One(graph)});
    EXPECT_FALSE(IsHatWeightAbs(View(abs)));
  }
  {
    // A SUB that takes a constant from it.
    Graph graph;
    auto& abs = add_abs(graph);
    Sub(graph, Result(abs), One(graph));
    EXPECT_FALSE(IsHatWeightAbs(View(abs)));
  }
  {
    // A SUB that takes it from a tensor computed at run time.
    Graph graph;
    auto& abs = add_abs(graph);
    Sub(graph, Runtime(graph, "other"), Result(abs));
    EXPECT_FALSE(IsHatWeightAbs(View(abs)));
  }
  {
    // A sum with a constant.
    Graph graph;
    auto& abs = add_abs(graph);
    AddOp(graph, kLiteRtOpCodeTflAdd, {&One(graph), &Result(abs)});
    EXPECT_FALSE(IsHatWeightAbs(View(abs)));
  }
  {
    // The SUB of a hat weight and another reader.
    Graph graph;
    auto& abs = add_abs(graph);
    Hat(graph, abs);
    AddOp(graph, kLiteRtOpCodeTflExp, {&Result(abs)});
    EXPECT_FALSE(IsHatWeightAbs(View(abs)));
  }
  {
    // No reader: the ABS leaves the graph.
    Graph graph;
    auto& abs = add_abs(graph);
    graph.Output(Result(abs));
    EXPECT_FALSE(IsHatWeightAbs(View(abs)));
  }
}

// The hat weights of a table are FLOAT32: the same ops between tensors of
// another type are none.
TEST(HatWeightsTest, AnAbsOfOtherTypesIsNone) {
  for (const LiteRtElementType type : {kI32, kF16}) {
    Graph graph;
    auto& difference = Sub(graph, Sources(graph, type), Grid(graph, type),
                           /*relu=*/false, type);
    auto& abs = Abs(graph, Result(difference), type);
    Hat(graph, abs, /*relu=*/true, type);
    EXPECT_FALSE(IsHatWeightAbs(View(abs))) << type;
  }
}

}  // namespace
}  // namespace litert::nvidia
