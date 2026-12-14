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
#include <tuple>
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

// A drafter-shaped step graph without QSA composites: an INT32 positions input
// and a float embeddings input, a radix division chain on positions with
// SIGN/SELECT/GATHER, plus an optional unrelated INT32 `cache_slot` input with
// its own SIGN/SELECT/GATHER that must stay out.
struct StepPreamble {
  Graph graph;
  LiteRtTensorT* positions = nullptr;
  LiteRtTensorT* embeddings = nullptr;
  LiteRtTensorT* cache_slot = nullptr;
  LiteRtOpT* pos_sign = nullptr;
  LiteRtOpT* pos_select = nullptr;
  LiteRtOpT* pos_lookup = nullptr;
  LiteRtOpT* slot_sign = nullptr;
  LiteRtOpT* slot_select = nullptr;
  LiteRtOpT* slot_lookup = nullptr;

  StepPreamble(const char* pos_name = "mtp_step_input_pos",
               const char* emb_name = "mtp_step_embeddings",
               LiteRtElementType pos_type = kI32,
               LiteRtElementType emb_type = kF32, bool with_slot_ops = true) {
    if (emb_name != nullptr) {
      embeddings = &graph.Input(emb_name, emb_type, {1, kSteps, kWidth});
    }
    if (pos_name != nullptr) {
      positions = &graph.Input(pos_name, pos_type, {kSteps});
    }
    LiteRtTensorT* pos_src = positions != nullptr
                                 ? positions
                                 : &graph.Input("other", kI32, {kSteps});
    auto& pos_2d = graph.Tensor("pos_2d", kI32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflReshape,
             {pos_src, &graph.Constant("shape_2d", {1, kSteps})}, {&pos_2d});
    auto& clamped = graph.Tensor("clamped", kI32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflMaximum, {&pos_2d, &graph.Constant("zero", {0})},
             {&clamped});
    auto& div = graph.Tensor("div", kI32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflDiv, {&clamped, &graph.Constant("radix", {64})},
             {&div});
    auto& rem = graph.Tensor("rem", kI32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflFloorMod,
             {&clamped, &graph.Constant("radix_m", {64})}, {&rem});
    auto& signs = graph.Tensor("signs", kI32, {1, kSteps});
    pos_sign = &graph.Op(kLiteRtOpCodeTflSign, {&rem}, {&signs});
    auto& ne_zero = graph.Tensor("ne_zero", kBool, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflNotEqual, {&rem, &graph.Constant("z1", {0})},
             {&ne_zero});
    auto& ne_one = graph.Tensor("ne_one", kBool, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflNotEqual, {&signs, &graph.Constant("one", {1})},
             {&ne_one});
    auto& adjust = graph.Tensor("adjust", kBool, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflLogicalAnd, {&ne_zero, &ne_one}, {&adjust});
    auto& adjusted = graph.Tensor("adjusted", kI32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflSub, {&div, &graph.Constant("sub_one", {1})},
             {&adjusted});
    auto& picked = graph.Tensor("picked", kI32, {1, kSteps});
    pos_select = &graph.Op(kLiteRtOpCodeTflSelect, {&adjust, &adjusted, &div},
                           {&picked});
    auto& indices = graph.Tensor("indices", kI32, {kSteps});
    graph.Op(kLiteRtOpCodeTflReshape,
             {&picked, &graph.Constant("shape_1d", {kSteps})}, {&indices});
    auto& table = graph.Zeros("table", kF32, {kRows, kWidth}, kTableBytes);
    pos_lookup = &Gather(graph, table, indices);
    auto& factors = graph.Tensor("factors", kF32, {kSteps, kWidth});
    graph.Op(kLiteRtOpCodeTflMul,
             {pos_lookup->Outputs().front(), pos_lookup->Outputs().front()},
             {&factors});
    graph.Output(factors);

    if (with_slot_ops) {
      cache_slot = &graph.Input("mtp_step_cache_slot", kI32, {kSteps});
      auto& slot_signs = graph.Tensor("slot_signs", kI32, {kSteps});
      slot_sign = &graph.Op(kLiteRtOpCodeTflSign, {cache_slot}, {&slot_signs});
      auto& slot_cond = graph.Tensor("slot_cond", kBool, {kSteps});
      graph.Op(kLiteRtOpCodeTflNotEqual,
               {&slot_signs, &graph.Constant("slot_one", {1})}, {&slot_cond});
      auto& slot_picked = graph.Tensor("slot_picked", kI32, {kSteps});
      slot_select =
          &graph.Op(kLiteRtOpCodeTflSelect,
                    {&slot_cond, cache_slot, &slot_signs}, {&slot_picked});
      auto& slot_table =
          graph.Zeros("slot_table", kF32, {kRows, kWidth}, kTableBytes);
      slot_lookup = &Gather(graph, slot_table, slot_picked);
      auto& slot_out = graph.Tensor("slot_out", kF32, {kSteps, kWidth});
      graph.Op(kLiteRtOpCodeTflMul,
               {slot_lookup->Outputs().front(), slot_lookup->Outputs().front()},
               {&slot_out});
      graph.Output(slot_out);
    }
  }
};

TEST(QsaPositionPreambleTest,
     AStepGraphWithoutAQsaCompositeTakesOnlyItsPositionCone) {
  for (const auto& [pos_name, emb_name, emb_type] :
       std::vector<std::tuple<const char*, const char*, LiteRtElementType>>{
           {"mtp_step_input_pos", "mtp_step_embeddings", kF32},
           {"mtp_prime_input_pos:0", "mtp_prime_embeddings:0", kF32},
           {"positions", "embeddings", kLiteRtElementTypeFloat16},
           {"decode_positions", "decode_embeddings",
            kLiteRtElementTypeBFloat16}}) {
    StepPreamble step(pos_name, emb_name, kI32, emb_type);
    EXPECT_FALSE(HasQsaComposite(View(step.graph)));
    EXPECT_TRUE(QsaPositionPreambleOps(View(step.graph)).empty());
    // Takes the position-cone SIGN, SELECT, GATHER; excludes everything
    // reached from cache_slot.
    const std::unordered_set<LiteRtOp> want = {step.pos_sign, step.pos_select,
                                               step.pos_lookup};
    EXPECT_EQ(PositionPreambleOps(View(step.graph)), want)
        << pos_name << " " << emb_name;
  }
}

TEST(QsaPositionPreambleTest,
     PositionPreambleOpsMatchesBaseByteForByteWithQsaComposite) {
  for (const char* name :
       {"odml.qsa_indexer_update", "odml.sparse_sdpa_transposed"}) {
    // Preamble has no `embeddings` input and its SELECT reads an unrelated
    // input `lower`; with a QSA composite it still returns the exact base set.
    Preamble preamble;
    AddComposite(preamble.graph, name, *preamble.x);
    EXPECT_EQ(PositionPreambleOps(View(preamble.graph)),
              QsaPositionPreambleOps(View(preamble.graph)))
        << name;
  }
}

TEST(QsaPositionPreambleTest, StepGraphPreambleGateRejectsOtherGraphs) {
  // Missing embeddings (vision encoder / embedder), only per_layer_embeddings
  // (per-layer embedder), missing positions, float positions, or mismatched
  // signature key suffixes.
  for (const auto& [pos_name, emb_name, pos_type] :
       std::vector<std::tuple<const char*, const char*, LiteRtElementType>>{
           {"mtp_step_input_pos", nullptr, kI32},
           {"mtp_step_input_pos", "decode_per_layer_embeddings", kI32},
           {"mtp_step_input_pos", "mtp_embeddings_extra", kI32},
           {nullptr, "mtp_step_embeddings", kI32},
           {"mtp_step_input_pos_2", "mtp_step_embeddings", kI32},
           {"mtp_step_input_pos", "mtp_step_embeddings", kF32},
       }) {
    StepPreamble step(pos_name, emb_name, pos_type, kF32,
                      /*with_slot_ops=*/false);
    EXPECT_TRUE(PositionPreambleOps(View(step.graph)).empty())
        << (pos_name ? pos_name : "null") << " "
        << (emb_name ? emb_name : "null");
  }
}

TEST(QsaPositionPreambleTest, StepGraphPreambleRejectsOpsOutsidePositionCone) {
  StepPreamble step("mtp_step_input_pos", "mtp_step_embeddings", kI32, kF32,
                    /*with_slot_ops=*/false);
  const std::unordered_set<LiteRtOp> base_want = {
      step.pos_sign, step.pos_select, step.pos_lookup};

  // A SELECT mixing a cone tensor with another runtime input (like `lower`)
  // and a GATHER reading its output must stay out.
  auto& other = step.graph.Input("other_i32", kI32, {kSteps});
  auto& cond = step.graph.Tensor("mix_cond", kBool, {kSteps});
  step.graph.Op(kLiteRtOpCodeTflNotEqual,
                {step.positions, &step.graph.Constant("z2", {0})}, {&cond});
  auto& mixed = step.graph.Tensor("mixed", kI32, {kSteps});
  step.graph.Op(kLiteRtOpCodeTflSelect, {&cond, &other, step.positions},
                {&mixed});
  auto& small_table =
      step.graph.Zeros("small_table", kF32, {kRows, kWidth}, kTableBytes);
  auto& mixed_gather = Gather(step.graph, small_table, mixed);
  auto& mixed_use = step.graph.Tensor("mixed_use", kF32, {kSteps, kWidth});
  step.graph.Op(
      kLiteRtOpCodeTflMul,
      {mixed_gather.Outputs().front(), mixed_gather.Outputs().front()},
      {&mixed_use});
  step.graph.Output(mixed_use);

  // A SIGN and SELECT reading only constants must stay out.
  auto& c_in = step.graph.Constant("c_in", std::vector<int32_t>(kSteps, 1));
  auto& c_sign = step.graph.Tensor("c_sign", kI32, {kSteps});
  step.graph.Op(kLiteRtOpCodeTflSign, {&c_in}, {&c_sign});
  auto& c_cond = step.graph.Zeros("c_cond", kBool, {kSteps}, kSteps);
  auto& c_sel = step.graph.Tensor("c_sel", kI32, {kSteps});
  step.graph.Op(kLiteRtOpCodeTflSelect, {&c_cond, &c_in, &c_in}, {&c_sel});
  step.graph.Output(c_sign);
  step.graph.Output(c_sel);

  // A GATHER over a table larger than kMaxPositionTableBytes (16 MiB) must
  // stay out even with cone indices.
  constexpr int kOverRows =
      kMaxPositionTableBytes / (kWidth * sizeof(float)) + 1;
  auto& huge =
      step.graph.Zeros("huge", kF32, {kOverRows, kWidth},
                       static_cast<size_t>(kOverRows) * kWidth * sizeof(float));
  auto& huge_gather = Gather(step.graph, huge, *step.positions);
  auto& huge_use = step.graph.Tensor("huge_use", kF32, {kSteps, kWidth});
  step.graph.Op(kLiteRtOpCodeTflMul,
                {huge_gather.Outputs().front(), huge_gather.Outputs().front()},
                {&huge_use});
  step.graph.Output(huge_use);

  // A GATHER whose output is a graph output must stay out even with cone
  // indices.
  auto& out_gather = Gather(step.graph, small_table, *step.positions);
  step.graph.Output(*out_gather.Outputs().front());

  // A SELECT reading a cone condition and constants IS in the cone.
  auto& const_branch_sel =
      step.graph.Tensor("const_branch_sel", kI32, {kSteps});
  auto& c_zero = step.graph.Constant("c_zero", std::vector<int32_t>(kSteps, 0));
  auto& sel_const =
      step.graph.Op(kLiteRtOpCodeTflSelect, {&cond, &c_zero, step.positions},
                    {&const_branch_sel});
  step.graph.Output(const_branch_sel);

  auto want = base_want;
  want.insert(&sel_const);
  EXPECT_EQ(PositionPreambleOps(View(step.graph)), want);
}

}  // namespace
}  // namespace litert::nvidia
