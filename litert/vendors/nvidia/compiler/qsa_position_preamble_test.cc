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

#include "litert/vendors/nvidia/compiler/qsa_position_preamble.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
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
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kBool = kLiteRtElementTypeBool;

// The steps of a preamble and the table's rows and width.
constexpr int kSteps = 16;
constexpr int kRows = 64;
constexpr int kWidth = 8;
constexpr size_t kTableBytes = size_t{kRows} * kWidth * sizeof(float);

litert::compiler::Subgraph View(Graph& graph) {
  return litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get());
}

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

// A GATHER of `table` by `indices` into a tensor of its own, FP32 [steps,
// width] unless told otherwise.
LiteRtOpT& Gather(Graph& graph, LiteRtTensorT& table, LiteRtTensorT& indices,
                  int axis = 0, int batch_dims = 0,
                  LiteRtElementType type = kF32,
                  std::vector<int32_t> dims = {kSteps, kWidth}) {
  auto& rows = graph.Tensor("rows", type, std::move(dims));
  auto& op = graph.Op(kLiteRtOpCodeTflGather, {&table, &indices}, {&rows});
  tflite::GatherOptionsT gather;
  gather.axis = axis;
  gather.batch_dims = batch_dims;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(gather));
  litert::internal::SetTflOptions(op, std::move(options));
  return op;
}

// A composite of the name `name` from x to a tensor of its own.
void AddComposite(Graph& graph, const char* name, LiteRtTensorT& x) {
  auto& y = graph.Tensor("composite_out", kF32, {1, kSteps});
  graph.Composite(name, [](flexbuffers::Builder*) {}, {&x}, {&y});
  graph.Output(y);
}

// The ops of a position preamble: positions [1, steps] whose SIGN picks, with
// a comparison and a SELECT, the index of each step's row of a table, the
// lookup of those rows, and a product of them that leaves the graph.
struct Preamble {
  Graph graph;
  LiteRtTensorT* x = nullptr;
  LiteRtOpT* sign = nullptr;
  LiteRtOpT* compare = nullptr;
  LiteRtOpT* select = nullptr;
  LiteRtOpT* reshape = nullptr;
  LiteRtOpT* lookup = nullptr;
  LiteRtOpT* product = nullptr;

  Preamble() {
    x = &graph.Input("x", kF32, {1, kSteps});
    auto& positions = graph.Input("positions", kI32, {1, kSteps});
    auto& lower = graph.Input("lower", kI32, {1, kSteps});
    auto& signs = graph.Tensor("signs", kI32, {1, kSteps});
    sign = &graph.Op(kLiteRtOpCodeTflSign, {&positions}, {&signs});
    auto& negative = graph.Tensor("negative", kBool, {1, kSteps});
    compare = &graph.Op(kLiteRtOpCodeTflNotEqual,
                        {&signs, &graph.Constant("one", {1})}, {&negative});
    auto& picked = graph.Tensor("picked", kI32, {1, kSteps});
    select = &graph.Op(kLiteRtOpCodeTflSelect, {&negative, &lower, &positions},
                       {&picked});
    auto& indices = graph.Tensor("indices", kI32, {kSteps});
    reshape = &graph.Op(kLiteRtOpCodeTflReshape, {&picked}, {&indices});
    auto& table = graph.Zeros("table", kF32, {kRows, kWidth}, kTableBytes);
    lookup = &Gather(graph, table, indices);
    LiteRtTensorT* rows = lookup->Outputs().front();
    auto& factors = graph.Tensor("factors", kF32, {kSteps, kWidth});
    product = &graph.Op(kLiteRtOpCodeTflMul, {rows, rows}, {&factors});
    graph.Output(factors);
  }
};

TEST(QsaPositionPreambleTest, AGraphWithAQsaCompositeGivesItsPreamble) {
  for (const char* name :
       {"odml.qsa_indexer_update", "odml.sparse_sdpa_transposed"}) {
    Preamble preamble;
    AddComposite(preamble.graph, name, *preamble.x);
    EXPECT_TRUE(HasQsaComposite(View(preamble.graph))) << name;
    // The lookup, the SELECT and the SIGN: not the ops that the policy takes
    // of every graph.
    const std::unordered_set<LiteRtOp> want = {preamble.lookup, preamble.select,
                                               preamble.sign};
    EXPECT_EQ(QsaPositionPreambleOps(View(preamble.graph)), want) << name;
  }
}

// The same ops in a graph without a QSA composite stay where the policy
// leaves them for every other model.
TEST(QsaPositionPreambleTest, AGraphWithoutAQsaCompositeGivesNothing) {
  Preamble bare;
  EXPECT_FALSE(HasQsaComposite(View(bare.graph)));
  EXPECT_TRUE(QsaPositionPreambleOps(View(bare.graph)).empty());
  for (const char* name :
       {"odml.rms_norm", "odml.cache_update", "odml.sdpa_transposed",
        "odml.qsa_indexer", "odml.sparse_sdpa_transposed_v2"}) {
    Preamble preamble;
    AddComposite(preamble.graph, name, *preamble.x);
    EXPECT_FALSE(HasQsaComposite(View(preamble.graph))) << name;
    EXPECT_TRUE(QsaPositionPreambleOps(View(preamble.graph)).empty()) << name;
  }
}

TEST(QsaPositionPreambleTest, OpsOfThePreambleByKind) {
  Preamble preamble;
  const std::unordered_set<LiteRtTensor> no_outputs;
  EXPECT_TRUE(IsPositionTableLookup(View(*preamble.lookup), no_outputs));
  EXPECT_TRUE(IsInt32Select(View(*preamble.select)));
  EXPECT_TRUE(IsInt32Sign(View(*preamble.sign)));
  for (LiteRtOpT* other :
       {preamble.compare, preamble.reshape, preamble.product}) {
    EXPECT_FALSE(IsPositionTableLookup(View(*other), no_outputs));
    EXPECT_FALSE(IsInt32Select(View(*other)));
    EXPECT_FALSE(IsInt32Sign(View(*other)));
  }
}

// What a lookup of the preamble is: rows (axis 0) of a constant FP32 table
// [rows, width], no larger than a table of factors, by a vector of INT32
// indices computed at run time, into a tensor that stays in the graph.
TEST(QsaPositionPreambleTest, LookupsOfOtherTablesAreNoneOfIt) {
  const std::unordered_set<LiteRtTensor> no_outputs;
  Graph graph;
  auto& table = graph.Zeros("table", kF32, {kRows, kWidth}, kTableBytes);
  auto& indices = graph.Input("indices", kI32, {kSteps});
  const auto is_lookup = [&](LiteRtOpT& op) {
    return IsPositionTableLookup(View(op), no_outputs);
  };
  auto& lookup = Gather(graph, table, indices);
  EXPECT_TRUE(is_lookup(lookup));
  // The same with the table's rows counted from its last axis.
  EXPECT_TRUE(is_lookup(Gather(graph, table, indices, /*axis=*/-2)));
  // A lookup whose rows leave the graph: the runtime may bind them to a
  // buffer that another tensor of the graph shares.
  EXPECT_FALSE(IsPositionTableLookup(View(lookup), {lookup.Outputs().front()}));

  // A table computed at run time.
  auto& computed = graph.Input("computed", kF32, {kRows, kWidth});
  EXPECT_FALSE(is_lookup(Gather(graph, computed, indices)));
  // Tables of integers, of quantized values, and of three axes.
  auto& integers = graph.Zeros("integers", kI32, {kRows, kWidth}, kTableBytes);
  EXPECT_FALSE(is_lookup(Gather(graph, integers, indices, 0, 0, kI32)));
  auto& quantized =
      graph.Zeros("quantized", kF32, {kRows, kWidth}, kTableBytes);
  quantized.SetQarams(MakePerTensorQuantization(0.5f, 0));
  EXPECT_FALSE(is_lookup(Gather(graph, quantized, indices)));
  auto& cube = graph.Zeros("cube", kF32, {kRows, kWidth / 2, 2}, kTableBytes);
  EXPECT_FALSE(is_lookup(
      Gather(graph, cube, indices, 0, 0, kF32, {kSteps, kWidth / 2, 2})));
  // A table of the largest size is one, a row more is an embedding's.
  constexpr int kMostRows = kMaxPositionTableBytes / (kWidth * sizeof(float));
  for (const int extra : {0, 1}) {
    const int rows = kMostRows + extra;
    auto& large =
        graph.Zeros("large", kF32, {rows, kWidth},
                    static_cast<size_t>(rows) * kWidth * sizeof(float));
    EXPECT_EQ(is_lookup(Gather(graph, large, indices)), extra == 0);
  }

  // Constant indices, indices of two axes, and indices of another type.
  auto& constant = graph.Constant("constant", std::vector<int32_t>(kSteps, 3));
  EXPECT_FALSE(is_lookup(Gather(graph, table, constant)));
  auto& grid = graph.Input("grid", kI32, {2, kSteps / 2});
  EXPECT_FALSE(is_lookup(
      Gather(graph, table, grid, 0, 0, kF32, {2, kSteps / 2, kWidth})));
  auto& wide = graph.Input("wide", kLiteRtElementTypeInt64, {kSteps});
  EXPECT_FALSE(is_lookup(Gather(graph, table, wide)));

  // Columns of the table, a batched lookup, and a GATHER without options.
  EXPECT_FALSE(is_lookup(
      Gather(graph, table, indices, /*axis=*/1, 0, kF32, {kRows, kSteps})));
  EXPECT_FALSE(
      is_lookup(Gather(graph, table, indices, /*axis=*/0, /*batch_dims=*/1)));
  auto& bare = graph.Tensor("bare", kF32, {kSteps, kWidth});
  EXPECT_FALSE(
      is_lookup(graph.Op(kLiteRtOpCodeTflGather, {&table, &indices}, {&bare})));
}

TEST(QsaPositionPreambleTest, SelectAndSignOfOtherTypesAreNoneOfIt) {
  Graph graph;
  auto& condition = graph.Input("condition", kBool, {1, kSteps});
  auto& a = graph.Input("a", kF32, {1, kSteps});
  auto& b = graph.Input("b", kF32, {1, kSteps});
  auto& i = graph.Input("i", kI32, {1, kSteps});
  auto& j = graph.Input("j", kI32, {1, kSteps});
  // An op of `code` over `inputs` into a tensor of its own.
  const auto op = [&](LiteRtOpCode code, std::vector<LiteRtTensorT*> inputs,
                      LiteRtElementType type) {
    auto& out = graph.Tensor("out", type, {1, kSteps});
    return View(graph.Op(code, std::move(inputs), {&out}));
  };
  // A SELECT between floats (other models pick a branch of an activation so),
  // and SELECT_V2, which the policy takes of every graph.
  EXPECT_FALSE(
      IsInt32Select(op(kLiteRtOpCodeTflSelect, {&condition, &a, &b}, kF32)));
  EXPECT_FALSE(
      IsInt32Select(op(kLiteRtOpCodeTflSelectV2, {&condition, &i, &j}, kI32)));
  EXPECT_TRUE(
      IsInt32Select(op(kLiteRtOpCodeTflSelect, {&condition, &i, &j}, kI32)));
  // The SIGN of a float, and another unary op of integers.
  EXPECT_FALSE(IsInt32Sign(op(kLiteRtOpCodeTflSign, {&a}, kF32)));
  EXPECT_FALSE(IsInt32Sign(op(kLiteRtOpCodeTflAbs, {&i}, kI32)));
  EXPECT_TRUE(IsInt32Sign(op(kLiteRtOpCodeTflSign, {&i}, kI32)));
}

// The engine computes the SIGN of an INT32 as the value held to [-1, 1].
TEST(QsaPositionPreambleTest, Int32SignByClampIsTheSign) {
  for (const int32_t value :
       {std::numeric_limits<int32_t>::min(), -1048576, -2, -1, 0, 1, 2, 4096,
        1048576, std::numeric_limits<int32_t>::max()}) {
    EXPECT_EQ(Int32SignByClamp(value), (value > 0) - (value < 0)) << value;
  }
  static_assert(Int32SignByClamp(-7) == -1);
  static_assert(Int32SignByClamp(0) == 0);
  static_assert(Int32SignByClamp(7) == 1);
}

}  // namespace
}  // namespace litert::nvidia
