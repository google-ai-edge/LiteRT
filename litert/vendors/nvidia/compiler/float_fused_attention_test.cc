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

#include "litert/vendors/nvidia/compiler/float_fused_attention.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kF16 = kLiteRtElementTypeFloat16;
constexpr auto kBf16 = kLiteRtElementTypeBFloat16;
constexpr auto kI8 = kLiteRtElementTypeInt8;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kBool = kLiteRtElementTypeBool;

// A block's sizes: KV heads, their depth, the ring's slots (another number
// than the depth, so that rows and columns of a cache differ) and the tokens
// of a chunk.
constexpr int kHeads = 2;
constexpr int kDepth = 256;
constexpr int kRing = 512;
constexpr int kTokens = 128;

using Attributes = std::function<void(flexbuffers::Builder*)>;

void NoAttributes(flexbuffers::Builder* attributes) {
  static_cast<void>(attributes);
}

// The tensors of one odml.fused_sdpa_cache_update of the form, which a test
// replaces before it adds the composite.
struct Block {
  explicit Block(Graph& graph, LiteRtElementType cache_type = kF32)
      : graph(graph) {
    q = &graph.Input("q", kF32, {1, kHeads, kTokens, kDepth});
    k_cache =
        &graph.Input("kv_cache_k_0", cache_type, {1, kHeads, kRing, kDepth});
    v_cache =
        &graph.Input("kv_cache_v_0", cache_type, {1, kHeads, kDepth, kRing});
    k = &graph.Input("k", kF32, {1, kHeads, kTokens, kDepth});
    v = &graph.Input("v", kF32, {1, kHeads, kDepth, kTokens});
    mask = &graph.Input("mask", kBool, {1, 1, kTokens, kRing + kTokens});
    params = &graph.Input("param_tensor", kI32, {1, 1, 1, 7});
    attention = &graph.Tensor("attention", kF32, {1, kHeads, kTokens, kDepth});
    k_out = &graph.Tensor("kv_cache_k_0_out", cache_type,
                          {1, kHeads, kRing, kDepth});
    v_out = &graph.Tensor("kv_cache_v_0_out", cache_type,
                          {1, kHeads, kDepth, kRing});
  }

  // Adds the composite and makes its results outputs of the graph.
  LiteRtOpT& Add(const Attributes& attributes = NoAttributes) {
    return AddWith({q, k_cache, v_cache, k, v, mask, params},
                   {attention, k_out, v_out}, attributes);
  }

  LiteRtOpT& AddWith(std::vector<LiteRtTensorT*> inputs,
                     std::vector<LiteRtTensorT*> outputs,
                     const Attributes& attributes = NoAttributes) {
    auto& op = graph.Composite(kFusedSdpaCompositeName, attributes,
                               std::move(inputs), outputs);
    for (LiteRtTensorT* output : outputs) {
      if (output != unexposed) {
        graph.Output(*output);
      }
    }
    return op;
  }

  Graph& graph;
  LiteRtTensorT* q;
  LiteRtTensorT* k_cache;
  LiteRtTensorT* v_cache;
  LiteRtTensorT* k;
  LiteRtTensorT* v;
  LiteRtTensorT* mask;
  LiteRtTensorT* params;
  LiteRtTensorT* attention;
  LiteRtTensorT* k_out;
  LiteRtTensorT* v_out;
  // A result that does not become an output of the graph.
  LiteRtTensorT* unexposed = nullptr;
};

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

FloatFusedSdpaMatch Match(LiteRtOpT& op, bool float32_stored_fp16 = true) {
  return MatchFloatFusedSdpa(View(op), float32_stored_fp16);
}

// The token the matcher gives `op`, "" when it takes it.
std::string Token(LiteRtOpT& op, bool float32_stored_fp16 = true) {
  const FloatFusedSdpaMatch match = Match(op, float32_stored_fp16);
  if (match.form.has_value()) {
    EXPECT_EQ(match.reject_reason, nullptr);
    return "";
  }
  return match.reject_reason == nullptr ? "(no token)" : match.reject_reason;
}

TEST(FloatFusedAttentionTest, TakesTheQueryRowsOfTheKvHeads) {
  Graph graph;
  Block block(graph);
  const FloatFusedSdpaMatch match = Match(block.Add());
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.reject_reason, nullptr);
  EXPECT_EQ(match.form->heads, kHeads);
  EXPECT_EQ(match.form->seq, kRing);
  EXPECT_EQ(match.form->depth, kDepth);
  EXPECT_EQ(match.form->tokens, kTokens);
  EXPECT_EQ(match.form->rows, kTokens);
  EXPECT_EQ(match.form->group, 1);
}

TEST(FloatFusedAttentionTest, TakesSeveralQueryHeadsAsRows) {
  Graph graph;
  Block block(graph);
  block.q = &graph.Input("q_rows", kF32, {1, kHeads, 3 * kTokens, kDepth});
  block.attention =
      &graph.Tensor("attention_rows", kF32, {1, kHeads, 3 * kTokens, kDepth});
  const FloatFusedSdpaMatch match = Match(block.Add());
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.form->rows, 3 * kTokens);
  EXPECT_EQ(match.form->group, 1);
}

TEST(FloatFusedAttentionTest, TakesSeveralQueryHeadsAsHeads) {
  Graph graph;
  Block block(graph);
  block.q = &graph.Input("q_heads", kF32, {1, 4 * kHeads, kTokens, kDepth});
  block.attention =
      &graph.Tensor("attention_heads", kF32, {1, 4 * kHeads, kTokens, kDepth});
  const FloatFusedSdpaMatch match = Match(block.Add());
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.form->rows, 4 * kTokens);
  EXPECT_EQ(match.form->group, 4);
}

TEST(FloatFusedAttentionTest, TakesAChunkAsLongAsTheRing) {
  Graph graph;
  Block block(graph);
  block.q = &graph.Input("q_ring", kF16, {1, kHeads, kRing, kDepth});
  block.k = &graph.Input("k_ring", kF16, {1, kHeads, kRing, kDepth});
  block.v = &graph.Input("v_ring", kF16, {1, kHeads, kDepth, kRing});
  block.mask = &graph.Input("mask_ring", kBool, {1, 1, kRing, 2 * kRing});
  block.attention =
      &graph.Tensor("attention_ring", kF16, {1, kHeads, kRing, kDepth});
  const FloatFusedSdpaMatch match = Match(block.Add());
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.form->tokens, kRing);
}

TEST(FloatFusedAttentionTest, TakesFloat16CachesWhateverTheStorage) {
  Graph graph;
  Block block(graph, kF16);
  EXPECT_EQ(Token(block.Add(), /*float32_stored_fp16=*/false), "");
}

TEST(FloatFusedAttentionTest, TakesTheAttributesOfTheForm) {
  Graph graph;
  Block block(graph);
  EXPECT_EQ(Token(block.Add([](flexbuffers::Builder* attributes) {
              attributes->Int("cache_size", kRing);
              attributes->Int("k_ts_idx", 2);
              attributes->Float("scale", 1.0f);
              attributes->Float("softcap", 0.0f);
              attributes->Bool("update_cache", true);
              attributes->Int("v_ts_idx", 3);
            })),
            "");
}

TEST(FloatFusedAttentionTest, TakesTheRingsModulusAndTheCacheUpdateAlone) {
  Graph graph;
  Block block(graph);
  EXPECT_EQ(Token(block.Add([](flexbuffers::Builder* attributes) {
              attributes->Int("cache_size", kRing);
              attributes->Bool("update_cache", true);
            })),
            "");
}

TEST(FloatFusedAttentionTest, IgnoresAttributesItDoesNotRead) {
  Graph graph;
  Block block(graph);
  EXPECT_EQ(Token(block.Add([](flexbuffers::Builder* attributes) {
              attributes->Int("head_size", kDepth);
              attributes->Bool("is_ring_buffer", true);
            })),
            "");
}

TEST(FloatFusedAttentionTest, OperandsOtherCounts) {
  {
    Graph graph;
    Block block(graph);
    EXPECT_EQ(Token(block.AddWith({block.q, block.k_cache, block.v_cache,
                                   block.k, block.v, block.mask},
                                  {block.attention, block.k_out, block.v_out})),
              kFloatFusedSdpaOperands);
  }
  {
    Graph graph;
    Block block(graph);
    EXPECT_EQ(Token(block.AddWith({block.q, block.k_cache, block.v_cache,
                                   block.k, block.v, block.mask, block.params},
                                  {block.attention})),
              kFloatFusedSdpaOperands);
  }
}

TEST(FloatFusedAttentionTest, OperandsWithoutTheCacheUpdate) {
  Graph graph;
  Block block(graph);
  EXPECT_EQ(Token(block.Add([](flexbuffers::Builder* attributes) {
              attributes->Bool("update_cache", false);
            })),
            kFloatFusedSdpaOperands);
}

TEST(FloatFusedAttentionTest, OperandsOfAnotherComposite) {
  Graph graph;
  Block block(graph);
  auto& op = graph.Composite("odml.sdpa_transposed", NoAttributes,
                             {block.q, block.k_cache, block.v_cache, block.k,
                              block.v, block.mask, block.params},
                             {block.attention, block.k_out, block.v_out});
  EXPECT_EQ(Token(op), kFloatFusedSdpaOperands);
  EXPECT_FALSE(IsFloatCacheFusedSdpa(View(op)));
}

TEST(FloatFusedAttentionTest, AttributesOfOtherForms) {
  const std::vector<Attributes> others = {
      [](flexbuffers::Builder* attributes) { attributes->Int("k_ts_idx", 3); },
      [](flexbuffers::Builder* attributes) { attributes->Int("v_ts_idx", 2); },
      [](flexbuffers::Builder* attributes) {
        attributes->Float("scale", 0.5f);
      },
      [](flexbuffers::Builder* attributes) {
        attributes->Float("softcap", 30.0f);
      },
      [](flexbuffers::Builder* attributes) {
        attributes->Float("logit_cap", 30.0f);
      },
      // A ring of another modulus than the caches' slots.
      [](flexbuffers::Builder* attributes) {
        attributes->Int("cache_size", kRing / 2);
      },
      [](flexbuffers::Builder* attributes) {
        attributes->Int("cache_size", 2 * kRing);
      },
      [](flexbuffers::Builder* attributes) {
        attributes->String("cache_size", "ring");
      },
  };
  for (const Attributes& attributes : others) {
    Graph graph;
    Block block(graph);
    EXPECT_EQ(Token(block.Add(attributes)), kFloatFusedSdpaAttributes);
  }
}

TEST(FloatFusedAttentionTest, CacheFormFloat32KeptAsFloat32) {
  Graph graph;
  Block block(graph);
  EXPECT_EQ(Token(block.Add(), /*float32_stored_fp16=*/false),
            kFloatFusedSdpaCacheForm);
}

TEST(FloatFusedAttentionTest, CacheFormOtherTypes) {
  {
    Graph graph;
    Block block(graph, kBf16);
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaCacheForm);
  }
  {
    // Quantized caches are the other parsers'.
    Graph graph;
    Block block(graph);
    block.k_cache = &graph.Input("k_cache_int8", kI8,
                                 {1, kHeads, kRing, kDepth}, /*scale=*/0.05f);
    block.v_cache = &graph.Input("v_cache_int8", kI8,
                                 {1, kHeads, kDepth, kRing}, /*scale=*/0.05f);
    LiteRtOpT& op = block.Add();
    EXPECT_EQ(Token(op), kFloatFusedSdpaCacheForm);
    EXPECT_FALSE(IsFloatCacheFusedSdpa(View(op)));
  }
  {
    // The two caches of different types.
    Graph graph;
    Block block(graph);
    block.v_cache =
        &graph.Input("v_cache_f16", kF16, {1, kHeads, kDepth, kRing});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaCacheForm);
  }
}

TEST(FloatFusedAttentionTest, CacheFormOtherLayouts) {
  {
    // The values as rows.
    Graph graph;
    Block block(graph);
    block.v_cache =
        &graph.Input("v_cache_rows", kF32, {1, kHeads, kRing, kDepth});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaCacheForm);
  }
  {
    // An updated cache of another shape.
    Graph graph;
    Block block(graph);
    block.k_out =
        &graph.Tensor("k_out_short", kF32, {1, kHeads, kRing / 2, kDepth});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaCacheForm);
  }
  {
    // An updated cache of another type.
    Graph graph;
    Block block(graph);
    block.v_out = &graph.Tensor("v_out_f16", kF16, {1, kHeads, kDepth, kRing});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaCacheForm);
  }
}

TEST(FloatFusedAttentionTest, CacheReadersComputedCache) {
  Graph graph;
  Block block(graph);
  auto& stored = graph.Input("stored", kF32, {1, kHeads, kRing, kDepth});
  block.k_cache = &graph.Reshape(stored, "k_cache_computed", kF32,
                                 {1, kHeads, kRing, kDepth}, 0.0f);
  EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaCacheReaders);
}

TEST(FloatFusedAttentionTest, CacheReadersAnotherReader) {
  Graph graph;
  Block block(graph);
  LiteRtOpT& op = block.Add();
  graph.Output(graph.Reshape(*block.v_cache, "v_cache_read", kF32,
                             {1, kHeads, kDepth, kRing}, 0.0f));
  EXPECT_EQ(Token(op), kFloatFusedSdpaCacheReaders);
}

TEST(FloatFusedAttentionTest, CacheReadersUpdatedCacheRead) {
  Graph graph;
  Block block(graph);
  LiteRtOpT& op = block.Add();
  graph.Output(graph.Reshape(*block.k_out, "k_out_read", kF32,
                             {1, kHeads, kRing, kDepth}, 0.0f));
  EXPECT_EQ(Token(op), kFloatFusedSdpaCacheReaders);
}

TEST(FloatFusedAttentionTest, CacheReadersUpdatedCacheStaysInTheGraph) {
  Graph graph;
  Block block(graph);
  block.unexposed = block.v_out;
  EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaCacheReaders);
}

TEST(FloatFusedAttentionTest, UpdateShapeOtherChunks) {
  {
    // More tokens than the ring has slots.
    Graph graph;
    Block block(graph);
    block.k = &graph.Input("k_long", kF32, {1, kHeads, 2 * kRing, kDepth});
    block.v = &graph.Input("v_long", kF32, {1, kHeads, kDepth, 2 * kRing});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaUpdateShape);
  }
  {
    // The values as rows.
    Graph graph;
    Block block(graph);
    block.v = &graph.Input("v_rows", kF32, {1, kHeads, kTokens, kDepth});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaUpdateShape);
  }
  {
    // Keys of other heads.
    Graph graph;
    Block block(graph);
    block.k = &graph.Input("k_heads", kF32, {1, 2 * kHeads, kTokens, kDepth});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaUpdateShape);
  }
  {
    // Quantized keys.
    Graph graph;
    Block block(graph);
    block.k = &graph.Input("k_int8", kI8, {1, kHeads, kTokens, kDepth},
                           /*scale=*/0.05f);
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaUpdateShape);
  }
}

TEST(FloatFusedAttentionTest, QueryShapeOtherQueries) {
  {
    // Rows that are no multiple of the chunk's tokens.
    Graph graph;
    Block block(graph);
    block.q = &graph.Input("q_odd", kF32, {1, kHeads, kTokens + 1, kDepth});
    block.attention =
        &graph.Tensor("attention_odd", kF32, {1, kHeads, kTokens + 1, kDepth});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaQueryShape);
  }
  {
    // Heads that are no multiple of the KV heads.
    Graph graph;
    Block block(graph);
    block.q = &graph.Input("q_heads", kF32, {1, kHeads + 1, kTokens, kDepth});
    block.attention = &graph.Tensor("attention_heads", kF32,
                                    {1, kHeads + 1, kTokens, kDepth});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaQueryShape);
  }
  {
    // Another depth.
    Graph graph;
    Block block(graph);
    block.q = &graph.Input("q_depth", kF32, {1, kHeads, kTokens, kDepth / 2});
    block.attention = &graph.Tensor("attention_depth", kF32,
                                    {1, kHeads, kTokens, kDepth / 2});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaQueryShape);
  }
  {
    // An attention of another shape than the query.
    Graph graph;
    Block block(graph);
    block.attention =
        &graph.Tensor("attention_flat", kF32, {1, 1, kHeads * kTokens, kDepth});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaQueryShape);
  }
  {
    // A quantized query is the quantized parser's.
    Graph graph;
    Block block(graph);
    block.q = &graph.Input("q_int8", kI8, {1, kHeads, kTokens, kDepth},
                           /*scale=*/0.01f);
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaQueryShape);
  }
}

TEST(FloatFusedAttentionTest, MaskOtherMasks) {
  {
    // An additive mask.
    Graph graph;
    Block block(graph);
    block.mask =
        &graph.Input("mask_float", kF32, {1, 1, kTokens, kRing + kTokens});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaMask);
  }
  {
    // One row for all tokens.
    Graph graph;
    Block block(graph);
    block.mask = &graph.Input("mask_row", kBool, {1, 1, 1, kRing + kTokens});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaMask);
  }
  {
    // Over the cached keys only.
    Graph graph;
    Block block(graph);
    block.mask = &graph.Input("mask_cache", kBool, {1, 1, kTokens, kRing});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaMask);
  }
}

TEST(FloatFusedAttentionTest, ParamsOtherParams) {
  {
    Graph graph;
    Block block(graph);
    block.params = &graph.Input("params_float", kF32, {1, 1, 1, 7});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaParams);
  }
  {
    // No position after the last token.
    Graph graph;
    Block block(graph);
    block.params = &graph.Input("params_one", kI32, {1});
    EXPECT_EQ(Token(block.Add()), kFloatFusedSdpaParams);
  }
}

TEST(FloatFusedAttentionTest, TakesTwoParams) {
  Graph graph;
  Block block(graph);
  block.params = &graph.Input("params_two", kI32, {2});
  EXPECT_EQ(Token(block.Add()), "");
}

TEST(FloatFusedAttentionTest, FloatCachesAreTheFormsWhetherTakenOrNot) {
  {
    Graph graph;
    Block block(graph);
    EXPECT_TRUE(IsFloatCacheFusedSdpa(View(block.Add())));
  }
  {
    // Not taken: an additive mask.
    Graph graph;
    Block block(graph, kF16);
    block.mask =
        &graph.Input("mask_float", kF32, {1, 1, kTokens, kRing + kTokens});
    LiteRtOpT& op = block.Add();
    EXPECT_NE(Token(op), "");
    EXPECT_TRUE(IsFloatCacheFusedSdpa(View(op)));
  }
}

TEST(FusedRingWriteTest, WholeChunkWithoutWrap) {
  const FusedRingWrite write = FusedRingWriteOf(3, 3 + kTokens, kTokens);
  EXPECT_EQ(write.write, 3);
  EXPECT_EQ(write.valid, kTokens);
}

TEST(FusedRingWriteTest, WholeChunkAcrossTheRingsEnd) {
  // The kernel reduces the position modulo the ring and wraps the rows.
  const FusedRingWrite write =
      FusedRingWriteOf(kRing - 1, kRing - 1 + kTokens, kTokens);
  EXPECT_EQ(write.write, kRing - 1);
  EXPECT_EQ(write.valid, kTokens);
}

TEST(FusedRingWriteTest, PositionPastTheRing) {
  const FusedRingWrite write =
      FusedRingWriteOf(5 * kRing + 7, 5 * kRing + 7 + kTokens, kTokens);
  EXPECT_EQ(write.write, 5 * kRing + 7);
  EXPECT_EQ(write.valid, kTokens);
}

TEST(FusedRingWriteTest, PartialChunk) {
  const FusedRingWrite write = FusedRingWriteOf(40, 45, kTokens);
  EXPECT_EQ(write.write, 40);
  EXPECT_EQ(write.valid, 5);
}

TEST(FusedRingWriteTest, EmptyChunk) {
  EXPECT_EQ(FusedRingWriteOf(40, 40, kTokens).valid, 0);
  EXPECT_EQ(FusedRingWriteOf(40, 12, kTokens).valid, 0);
}

TEST(FusedRingWriteTest, NegativePositionWritesNothing) {
  const FusedRingWrite write = FusedRingWriteOf(-1, kTokens - 1, kTokens);
  EXPECT_EQ(write.write, -1);
  EXPECT_EQ(write.valid, 0);
}

TEST(FusedRingWriteTest, MoreThanTheChunk) {
  EXPECT_EQ(FusedRingWriteOf(0, 4 * kTokens, kTokens).valid, kTokens);
}

TEST(FusedRingWriteTest, ExtremePositionsDoNotOverflow) {
  constexpr int32_t kMin = std::numeric_limits<int32_t>::min();
  constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
  EXPECT_EQ(FusedRingWriteOf(kMin, kMax, kTokens).valid, 0);
  EXPECT_EQ(FusedRingWriteOf(0, kMax, kTokens).valid, kTokens);
  EXPECT_EQ(FusedRingWriteOf(kMax, kMin, kTokens).valid, 0);
}

}  // namespace
}  // namespace litert::nvidia
