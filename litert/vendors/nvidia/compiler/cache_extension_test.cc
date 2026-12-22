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

#include "litert/vendors/nvidia/compiler/cache_extension.h"

#include <cstddef>
#include <cstdint>
#include <string>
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
constexpr auto kF16 = kLiteRtElementTypeFloat16;
constexpr auto kI8 = kLiteRtElementTypeInt8;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kBool = kLiteRtElementTypeBool;

// Small sizes, all different so that no axis stands for another: KV heads,
// query heads, the cache's rows, the depth and the graph's own rows.
constexpr int kHeads = 2;
constexpr int kQueryHeads = 4;
constexpr int kSeq = 24;
constexpr int kDepth = 8;
constexpr int kNew = 3;

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

litert::compiler::Subgraph View(Graph& graph) {
  return litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get());
}

// The token the matcher gives `op`, "" when it takes it.
std::string Token(LiteRtOpT& op) {
  const CacheExtensionMatch match = MatchCacheExtension(View(op));
  if (match.extension.has_value()) {
    EXPECT_EQ(match.reject_reason, nullptr);
    return "";
  }
  return match.reject_reason == nullptr ? "(no token)" : match.reject_reason;
}

std::vector<int32_t> KeyDims(int rows) { return {1, kHeads, rows, kDepth}; }
std::vector<int32_t> ValueDims(int rows) { return {1, kHeads, kDepth, rows}; }

// Rows the graph computes: a RESHAPE of an input named `name`.
LiteRtTensorT& Computed(Graph& graph, const std::string& name,
                        LiteRtElementType type, std::vector<int32_t> dims) {
  auto& source = graph.Input((name + "_source").c_str(), type, dims);
  return graph.Reshape(source, name.c_str(), type, std::move(dims), 0.0f);
}

// CONCATENATION of `inputs` along `axis` into `result`.
LiteRtOpT& Concat(Graph& graph, std::vector<LiteRtTensorT*> inputs,
                  LiteRtTensorT& result, int axis,
                  tflite::ActivationFunctionType activation =
                      tflite::ActivationFunctionType_NONE) {
  auto& op =
      graph.Op(kLiteRtOpCodeTflConcatenation, std::move(inputs), {&result});
  tflite::ConcatenationOptionsT options;
  options.axis = axis;
  options.fused_activation_function = activation;
  tflite::BuiltinOptionsUnion holder;
  holder.Set(std::move(options));
  litert::internal::SetTflOptions(op, std::move(holder));
  return op;
}

// A composite named `name` over a query of the graph, `keys` and `values`,
// with a mask over `rows` keys and the params; its result leaves the graph.
LiteRtOpT& Attention(Graph& graph, LiteRtTensorT& keys, LiteRtTensorT& values,
                     int rows, const std::string& suffix = "",
                     const char* name = kSdpaTransposedCompositeName) {
  const auto named = [&](const char* base) { return base + suffix; };
  auto& query =
      graph.Input(named("query").c_str(), kF16, {1, kQueryHeads, kNew, kDepth});
  auto& mask = graph.Input(named("mask").c_str(), kBool, {1, 1, kNew, rows});
  auto& params = graph.Input(named("params").c_str(), kI32, {1, 1, 1, 7});
  auto& out = graph.Tensor(named("attention").c_str(), kF16,
                           {1, kQueryHeads, kNew, kDepth});
  auto& op = graph.Composite(name, [](flexbuffers::Builder*) {},
                             {&query, &keys, &values, &mask, &params}, {&out});
  graph.Output(out);
  return op;
}

// The two extensions of a pair of caches and the attention over them.
struct Extended {
  LiteRtTensorT* key_cache = nullptr;
  LiteRtTensorT* value_cache = nullptr;
  LiteRtOpT* keys = nullptr;
  LiteRtOpT* values = nullptr;
  LiteRtOpT* attention = nullptr;
};

Extended AddExtendedAttention(Graph& graph, LiteRtElementType type = kF16,
                              const std::string& suffix = "",
                              LiteRtTensorT* key_cache = nullptr,
                              LiteRtTensorT* value_cache = nullptr) {
  const auto named = [&](const char* base) { return base + suffix; };
  Extended result;
  result.key_cache =
      key_cache != nullptr
          ? key_cache
          : &graph.Input(named("key_cache").c_str(), type, KeyDims(kSeq));
  result.value_cache =
      value_cache != nullptr
          ? value_cache
          : &graph.Input(named("value_cache").c_str(), type, ValueDims(kSeq));
  auto& key_rows = Computed(graph, named("key_rows"), type, KeyDims(kNew));
  auto& value_rows =
      Computed(graph, named("value_rows"), type, ValueDims(kNew));
  auto& keys = graph.Tensor(named("keys").c_str(), type, KeyDims(kSeq + kNew));
  auto& values =
      graph.Tensor(named("values").c_str(), type, ValueDims(kSeq + kNew));
  result.keys = &Concat(graph, {result.key_cache, &key_rows}, keys, 2);
  result.values = &Concat(graph, {result.value_cache, &value_rows}, values, 3);
  result.attention = &Attention(graph, keys, values, kSeq + kNew, suffix);
  return result;
}

// A key extension alone, built from the given pieces, read as the keys of an
// attention whose values are a cache of the graph.
LiteRtOpT& AddKeyExtension(Graph& graph, LiteRtTensorT& base,
                           LiteRtTensorT& rows, LiteRtTensorT& result,
                           int axis = 2) {
  auto& op = Concat(graph, {&base, &rows}, result, axis);
  Attention(graph, result, graph.Input("value_cache", kF16, ValueDims(kSeq)),
            kSeq + kNew);
  return op;
}

TEST(CacheExtensionTest, TakesTheKeysAndTheValues) {
  Graph graph;
  const Extended extended = AddExtendedAttention(graph);
  const CacheExtensionMatch keys = MatchCacheExtension(View(*extended.keys));
  ASSERT_TRUE(keys.extension.has_value());
  EXPECT_EQ(keys.reject_reason, nullptr);
  EXPECT_FALSE(keys.extension->values);
  EXPECT_EQ(keys.extension->heads, kHeads);
  EXPECT_EQ(keys.extension->depth, kDepth);
  EXPECT_EQ(keys.extension->cache_rows, kSeq);
  EXPECT_EQ(keys.extension->new_rows, kNew);

  const CacheExtensionMatch values =
      MatchCacheExtension(View(*extended.values));
  ASSERT_TRUE(values.extension.has_value());
  EXPECT_EQ(values.reject_reason, nullptr);
  EXPECT_TRUE(values.extension->values);
  EXPECT_EQ(values.extension->heads, kHeads);
  EXPECT_EQ(values.extension->depth, kDepth);
  EXPECT_EQ(values.extension->cache_rows, kSeq);
  EXPECT_EQ(values.extension->new_rows, kNew);
}

TEST(CacheExtensionTest, TakesFloat32Caches) {
  Graph graph;
  const Extended extended = AddExtendedAttention(graph, kF32);
  EXPECT_EQ(Token(*extended.keys), "");
  EXPECT_EQ(Token(*extended.values), "");
}

TEST(CacheExtensionTest, TakesAnAxisCountedFromTheEnd) {
  Graph graph;
  auto& key_cache = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& value_cache = graph.Input("value_cache", kF16, ValueDims(kSeq));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& values = graph.Tensor("values", kF16, ValueDims(kSeq + kNew));
  auto& key_op = Concat(
      graph, {&key_cache, &Computed(graph, "key_rows", kF16, KeyDims(kNew))},
      keys, -2);
  auto& value_op = Concat(
      graph,
      {&value_cache, &Computed(graph, "value_rows", kF16, ValueDims(kNew))},
      values, -1);
  Attention(graph, keys, values, kSeq + kNew);
  const CacheExtensionMatch key_match = MatchCacheExtension(View(key_op));
  ASSERT_TRUE(key_match.extension.has_value());
  EXPECT_FALSE(key_match.extension->values);
  const CacheExtensionMatch value_match = MatchCacheExtension(View(value_op));
  ASSERT_TRUE(value_match.extension.has_value());
  EXPECT_TRUE(value_match.extension->values);
}

TEST(CacheExtensionTest, TakesRowsThatEnterTheGraph) {
  // The rows computed by an op left outside of the graph a compilation sees.
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = graph.Input("key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  EXPECT_EQ(Token(AddKeyExtension(graph, base, rows, keys)), "");
}

TEST(CacheExtensionTest, OneCacheWithSeveralExtensions) {
  // Three attentions extend the same pair of caches, each with its own rows,
  // and a fourth reads the caches as they are.
  Graph graph;
  const Extended first = AddExtendedAttention(graph, kF16, "_a");
  const Extended second = AddExtendedAttention(
      graph, kF16, "_b", first.key_cache, first.value_cache);
  const Extended third = AddExtendedAttention(
      graph, kF16, "_c", first.key_cache, first.value_cache);
  Attention(graph, *first.key_cache, *first.value_cache, kSeq, "_plain");
  for (const Extended& extended : {first, second, third}) {
    EXPECT_EQ(Token(*extended.keys), "");
    EXPECT_EQ(Token(*extended.values), "");
  }
  EXPECT_TRUE(HasCacheExtensionAttention(View(graph)));
}

TEST(CacheExtensionTest, BaseComputedInTheGraph) {
  Graph graph;
  auto& base = Computed(graph, "key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  EXPECT_EQ(Token(AddKeyExtension(graph, base, rows, keys)),
            kCacheExtensionBaseNotGraphInput);
}

TEST(CacheExtensionTest, BaseThatIsAConstant) {
  Graph graph;
  auto& base = graph.Zeros("key_cache", kF16, KeyDims(kSeq),
                           static_cast<size_t>(kHeads) * kSeq * kDepth * 2);
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  EXPECT_EQ(Token(AddKeyExtension(graph, base, rows, keys)),
            kCacheExtensionBaseNotGraphInput);
}

TEST(CacheExtensionTest, RowsBeforeTheCache) {
  // The graph's rows first: the first input is no input of the graph.
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  EXPECT_EQ(Token(AddKeyExtension(graph, rows, base, keys)),
            kCacheExtensionBaseNotGraphInput);
}

TEST(CacheExtensionTest, NotAConcatenationOfTwo) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& more = Computed(graph, "more_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + 2 * kNew));
  auto& op = Concat(graph, {&base, &rows, &more}, keys, 2);
  Attention(graph, keys, graph.Input("value_cache", kF16, ValueDims(kSeq)),
            kSeq + 2 * kNew);
  EXPECT_EQ(Token(op), kCacheExtensionAxisOrShape);
}

TEST(CacheExtensionTest, FusedActivation) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& op = Concat(graph, {&base, &rows}, keys, 2,
                    tflite::ActivationFunctionType_RELU);
  Attention(graph, keys, graph.Input("value_cache", kF16, ValueDims(kSeq)),
            kSeq + kNew);
  EXPECT_EQ(Token(op), kCacheExtensionAxisOrShape);
}

TEST(CacheExtensionTest, AxisOfTheHeads) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kSeq));
  auto& keys = graph.Tensor("keys", kF16, {1, 2 * kHeads, kSeq, kDepth});
  EXPECT_EQ(Token(AddKeyExtension(graph, base, rows, keys, /*axis=*/1)),
            kCacheExtensionAxisOrShape);
}

TEST(CacheExtensionTest, RowsThatAreAConstant) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = graph.Zeros("key_rows", kF16, KeyDims(kNew),
                           static_cast<size_t>(kHeads) * kNew * kDepth * 2);
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  EXPECT_EQ(Token(AddKeyExtension(graph, base, rows, keys)),
            kCacheExtensionAxisOrShape);
}

TEST(CacheExtensionTest, RowsOfAnotherType) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF32, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  EXPECT_EQ(Token(AddKeyExtension(graph, base, rows, keys)),
            kCacheExtensionAxisOrShape);
}

TEST(CacheExtensionTest, QuantizedCache) {
  Graph graph;
  auto& base = graph.Input("key_cache", kI8, KeyDims(kSeq), /*scale=*/0.5f);
  auto& source =
      graph.Input("key_rows_source", kI8, KeyDims(kNew), /*scale=*/0.5f);
  auto& rows = graph.Reshape(source, "key_rows", kI8, KeyDims(kNew), 0.5f);
  auto& keys = graph.Tensor("keys", kI8, KeyDims(kSeq + kNew), 0.5f);
  EXPECT_EQ(Token(AddKeyExtension(graph, base, rows, keys)),
            kCacheExtensionAxisOrShape);
}

TEST(CacheExtensionTest, ShapesThatDoNotAddUp) {
  struct Case {
    const char* what;
    std::vector<int32_t> base;
    std::vector<int32_t> rows;
    std::vector<int32_t> result;
  };
  const std::vector<Case> cases = {
      {"result length", KeyDims(kSeq), KeyDims(kNew), KeyDims(kSeq + kNew + 1)},
      {"heads of the rows",
       KeyDims(kSeq),
       {1, kHeads + 1, kNew, kDepth},
       KeyDims(kSeq + kNew)},
      {"depth of the rows",
       KeyDims(kSeq),
       {1, kHeads, kNew, kDepth + 1},
       KeyDims(kSeq + kNew)},
      {"depth of the result",
       KeyDims(kSeq),
       KeyDims(kNew),
       {1, kHeads, kSeq + kNew, kDepth + 1}},
      {"leading dimension",
       {2, kHeads, kSeq, kDepth},
       {2, kHeads, kNew, kDepth},
       {2, kHeads, kSeq + kNew, kDepth}},
      {"rank",
       {kHeads, kSeq, kDepth},
       {kHeads, kNew, kDepth},
       {kHeads, kSeq + kNew, kDepth}},
      {"dynamic rows",
       KeyDims(kSeq),
       {1, kHeads, -1, kDepth},
       KeyDims(kSeq + kNew)},
  };
  for (const Case& c : cases) {
    Graph graph;
    auto& base = graph.Input("key_cache", kF16, c.base);
    auto& rows = Computed(graph, "key_rows", kF16, c.rows);
    auto& keys = graph.Tensor("keys", kF16, c.result);
    auto& op = Concat(graph, {&base, &rows}, keys,
                      static_cast<int>(c.base.size()) - 2);
    Attention(graph, keys, graph.Input("value_cache", kF16, ValueDims(kSeq)),
              kSeq + kNew);
    EXPECT_EQ(Token(op), kCacheExtensionAxisOrShape) << c.what;
  }
}

TEST(CacheExtensionTest, ResultThatLeavesTheGraph) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& op = AddKeyExtension(graph, base, rows, keys);
  graph.Output(keys);
  EXPECT_EQ(Token(op), kCacheExtensionReader);
}

TEST(CacheExtensionTest, ResultWithoutAReader) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& op = Concat(graph, {&base, &rows}, keys, 2);
  EXPECT_EQ(Token(op), kCacheExtensionReader);
  EXPECT_FALSE(IsCacheConcatenation(View(op)));
}

TEST(CacheExtensionTest, ResultWithTwoReaders) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& op = AddKeyExtension(graph, base, rows, keys);
  Attention(graph, keys, graph.Input("value_cache_b", kF16, ValueDims(kSeq)),
            kSeq + kNew, "_b");
  EXPECT_EQ(Token(op), kCacheExtensionReader);
  EXPECT_TRUE(IsCacheConcatenation(View(op)));
}

TEST(CacheExtensionTest, ResultReadByAnotherOp) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& op = Concat(graph, {&base, &rows}, keys, 2);
  graph.Output(graph.Reshape(keys, "flat", kF16,
                             {1, kHeads * (kSeq + kNew), kDepth}, 0.0f));
  EXPECT_EQ(Token(op), kCacheExtensionReader);
  EXPECT_FALSE(IsCacheConcatenation(View(op)));
}

TEST(CacheExtensionTest, ResultReadByAnotherComposite) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& op = Concat(graph, {&base, &rows}, keys, 2);
  Attention(graph, keys, graph.Input("value_cache", kF16, ValueDims(kSeq)),
            kSeq + kNew, "", "odml.sparse_sdpa_transposed");
  EXPECT_EQ(Token(op), kCacheExtensionReader);
  EXPECT_FALSE(IsCacheConcatenation(View(op)));
}

TEST(CacheExtensionTest, KeysReadAsValuesAndValuesAsKeys) {
  // A concatenation along the rows of a key cache read as the values, and one
  // along the columns of a value cache read as the keys.
  Graph graph;
  auto& key_cache = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& value_cache = graph.Input("value_cache", kF16, ValueDims(kSeq));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& values = graph.Tensor("values", kF16, ValueDims(kSeq + kNew));
  auto& key_op = Concat(
      graph, {&key_cache, &Computed(graph, "key_rows", kF16, KeyDims(kNew))},
      keys, 2);
  auto& value_op = Concat(
      graph,
      {&value_cache, &Computed(graph, "value_rows", kF16, ValueDims(kNew))},
      values, 3);
  Attention(graph, /*keys=*/values, /*values=*/keys, kSeq + kNew);
  EXPECT_EQ(Token(key_op), kCacheExtensionReader);
  EXPECT_EQ(Token(value_op), kCacheExtensionReader);
  EXPECT_TRUE(IsCacheConcatenation(View(key_op)));
  EXPECT_TRUE(IsCacheConcatenation(View(value_op)));
  EXPECT_FALSE(HasCacheExtensionAttention(View(graph)));
}

TEST(CacheExtensionTest, ResultReadAsTheQuery) {
  Graph graph;
  auto& base = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& rows = Computed(graph, "key_rows", kF16, KeyDims(kNew));
  auto& keys = graph.Tensor("keys", kF16, KeyDims(kSeq + kNew));
  auto& op = Concat(graph, {&base, &rows}, keys, 2);
  auto& mask = graph.Input("mask", kBool, {1, 1, 1, kSeq});
  auto& params = graph.Input("params", kI32, {1, 1, 1, 7});
  auto& out = graph.Tensor("attention", kF16, KeyDims(kSeq + kNew));
  graph.Composite(
      kSdpaTransposedCompositeName, [](flexbuffers::Builder*) {},
      {&keys, &graph.Input("key_cache_b", kF16, KeyDims(kSeq)),
       &graph.Input("value_cache", kF16, ValueDims(kSeq)), &mask, &params},
      {&out});
  graph.Output(out);
  EXPECT_EQ(Token(op), kCacheExtensionReader);
  EXPECT_FALSE(IsCacheConcatenation(View(op)));
}

TEST(CacheExtensionTest, AGraphWithoutAnExtension) {
  // Attention over the caches as they are, next to a concatenation of other
  // tensors.
  Graph graph;
  auto& key_cache = graph.Input("key_cache", kF16, KeyDims(kSeq));
  auto& value_cache = graph.Input("value_cache", kF16, ValueDims(kSeq));
  Attention(graph, key_cache, value_cache, kSeq);
  auto& joined = graph.Tensor("joined", kF16, KeyDims(2 * kNew));
  auto& op = Concat(graph,
                    {&Computed(graph, "a", kF16, KeyDims(kNew)),
                     &Computed(graph, "b", kF16, KeyDims(kNew))},
                    joined, 2);
  graph.Output(joined);
  EXPECT_FALSE(IsCacheConcatenation(View(op)));
  EXPECT_FALSE(HasCacheExtensionAttention(View(graph)));
}

TEST(CacheExtensionTest, AGraphWithOneExtensionAmongOtherOps) {
  Graph graph;
  auto& joined = graph.Tensor("joined", kF16, KeyDims(2 * kNew));
  Concat(graph,
         {&Computed(graph, "a", kF16, KeyDims(kNew)),
          &Computed(graph, "b", kF16, KeyDims(kNew))},
         joined, 2);
  graph.Output(joined);
  EXPECT_FALSE(HasCacheExtensionAttention(View(graph)));
  AddExtendedAttention(graph);
  EXPECT_TRUE(HasCacheExtensionAttention(View(graph)));
}

TEST(CacheExtensionTest, NotAConcatenation) {
  Graph graph;
  auto& source = graph.Input("source", kF16, KeyDims(kSeq));
  auto& out = graph.Reshape(source, "out", kF16, KeyDims(kSeq), 0.0f);
  graph.Output(out);
  auto& op = *graph.Get().Ops().front();
  EXPECT_EQ(Token(op), kCacheExtensionAxisOrShape);
  EXPECT_FALSE(IsCacheConcatenation(View(op)));
}

}  // namespace
}  // namespace litert::nvidia
