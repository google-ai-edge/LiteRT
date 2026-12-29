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

#include "litert/vendors/nvidia/compiler/int8_cache_sdpa.h"

#include <cstdint>
#include <functional>
#include <initializer_list>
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
#include "litert/vendors/nvidia/compiler/cache_extension.h"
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

constexpr int kQueryHeads = 32;
constexpr int kHeads = 4;
constexpr int kDepth = 512;
constexpr int kSeq = 65536;
constexpr float kKeyScale = 0.03125f;
constexpr float kValueScale = 0.0625f;

using Attributes = std::function<void(flexbuffers::Builder*)>;

void DefaultAttributes(flexbuffers::Builder* attributes) {
  attributes->Int("k_ts_idx", 2);
  attributes->Int("v_ts_idx", 3);
  attributes->Float("scale_k", kKeyScale);
  attributes->Float("scale_v", kValueScale);
  attributes->Bool("from_cache_update", true);
  attributes->Bool("is_causal", true);
}

void NoAttributes(flexbuffers::Builder* attributes) {
  static_cast<void>(attributes);
}

// Helper for building an odml.sdpa_transposed op over INT8 KV caches (either
// directly from subgraph inputs or from a float-update odml.cache_update).
struct SdpaBlock {
  SdpaBlock(Graph& graph, int tokens = 1, bool via_cache_update = true,
            int mask_rows = -1, int64_t k_zp = 0, int64_t v_zp = 0)
      : graph(graph) {
    if (mask_rows < 0) {
      mask_rows = tokens;
    }
    q = &graph.Input("q", kF32, {1, kQueryHeads, tokens, kDepth});
    k_cache_in = &graph.Input("kv_cache_k_0", kI8, {1, kHeads, kSeq, kDepth},
                              kKeyScale, k_zp);
    v_cache_in = &graph.Input("kv_cache_v_0", kI8, {1, kHeads, kDepth, kSeq},
                              kValueScale, v_zp);
    mask = &graph.Input("mask", kBool, {1, 1, mask_rows, kSeq});
    params = &graph.Input("param_tensor", kI32, {1, 1, 1, 7});
    attention = &graph.Tensor("attention", kF32,
                              {1, kQueryHeads, tokens, kDepth});
    if (via_cache_update) {
      auto& k_upd = graph.Input("k_upd", kF32, {1, kHeads, tokens, kDepth});
      auto& v_upd = graph.Input("v_upd", kF32, {1, kHeads, tokens, kDepth});
      auto& k_start = graph.Input("k_start", kI32, {4});
      auto& v_start = graph.Input("v_start", kI32, {4});
      k_cache = &graph.Tensor("kv_cache_k_0_out", kI8,
                              {1, kHeads, kSeq, kDepth}, kKeyScale, k_zp);
      v_cache = &graph.Tensor("kv_cache_v_0_out", kI8,
                              {1, kHeads, kDepth, kSeq}, kValueScale, v_zp);
      graph.Composite("odml.cache_update", NoAttributes,
                      {&k_upd, &v_upd, params, k_cache_in, v_cache_in, &k_start,
                       &v_start},
                      {k_cache, v_cache});
      graph.Output(*k_cache);
      graph.Output(*v_cache);
    } else {
      k_cache = k_cache_in;
      v_cache = v_cache_in;
    }
  }

  LiteRtOpT& Add(const Attributes& attributes = DefaultAttributes) {
    return AddWith({q, k_cache, v_cache, mask, params}, {attention},
                   attributes);
  }

  LiteRtOpT& AddWith(std::vector<LiteRtTensorT*> inputs,
                     std::vector<LiteRtTensorT*> outputs,
                     const Attributes& attributes = DefaultAttributes) {
    auto& op = graph.Composite(kSdpaTransposedCompositeName, attributes,
                               std::move(inputs), outputs);
    for (LiteRtTensorT* output : outputs) {
      graph.Output(*output);
    }
    return op;
  }

  Graph& graph;
  LiteRtTensorT* q;
  LiteRtTensorT* k_cache_in;
  LiteRtTensorT* v_cache_in;
  LiteRtTensorT* k_cache;
  LiteRtTensorT* v_cache;
  LiteRtTensorT* mask;
  LiteRtTensorT* params;
  LiteRtTensorT* attention;
};

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

std::string Token(LiteRtOpT& op) {
  const Int8CacheSdpaMatch match = MatchInt8CacheSdpa(View(op));
  if (match.form.has_value()) {
    EXPECT_EQ(match.reject_reason, nullptr);
    return "";
  }
  return match.reject_reason == nullptr ? "(no token)" : match.reject_reason;
}

TEST(Int8CacheSdpaTest, AcceptsDecodeFromCacheUpdate) {
  Graph graph;
  SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/true);
  LiteRtOpT& op = block.Add();
  EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
  const Int8CacheSdpaMatch match = MatchInt8CacheSdpa(View(op));
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.reject_reason, nullptr);
  EXPECT_EQ(match.form->heads, kHeads);
  EXPECT_EQ(match.form->seq, kSeq);
  EXPECT_EQ(match.form->depth, kDepth);
  EXPECT_EQ(match.form->group, kQueryHeads / kHeads);
  EXPECT_EQ(match.form->tokens, 1);
  EXPECT_EQ(match.form->mask_rows, 1);
  EXPECT_FLOAT_EQ(match.form->k_scale, kKeyScale);
  EXPECT_FLOAT_EQ(match.form->v_scale, kValueScale);
  EXPECT_EQ(match.form->k_zero_point, 0);
  EXPECT_EQ(match.form->v_zero_point, 0);
}

TEST(Int8CacheSdpaTest, AcceptsPrefillFromCacheUpdate) {
  Graph graph;
  SdpaBlock block(graph, /*tokens=*/1024, /*via_cache_update=*/true);
  LiteRtOpT& op = block.Add();
  EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
  const Int8CacheSdpaMatch match = MatchInt8CacheSdpa(View(op));
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.reject_reason, nullptr);
  EXPECT_EQ(match.form->heads, kHeads);
  EXPECT_EQ(match.form->seq, kSeq);
  EXPECT_EQ(match.form->depth, kDepth);
  EXPECT_EQ(match.form->group, kQueryHeads / kHeads);
  EXPECT_EQ(match.form->tokens, 1024);
  EXPECT_EQ(match.form->mask_rows, 1024);
  EXPECT_FLOAT_EQ(match.form->k_scale, kKeyScale);
  EXPECT_FLOAT_EQ(match.form->v_scale, kValueScale);
}

TEST(Int8CacheSdpaTest, AcceptsCachesAsGraphInputs) {
  Graph graph;
  SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
  LiteRtOpT& op = block.Add(NoAttributes);
  EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
  const Int8CacheSdpaMatch match = MatchInt8CacheSdpa(View(op));
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.form->heads, kHeads);
  EXPECT_EQ(match.form->seq, kSeq);
  EXPECT_EQ(match.form->depth, kDepth);
  EXPECT_EQ(match.form->group, 8);
  EXPECT_EQ(match.form->tokens, 1);
  EXPECT_EQ(match.form->mask_rows, 1);
}

TEST(Int8CacheSdpaTest, AcceptsNonZeroZeroPoints) {
  Graph graph;
  SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/true,
                  /*mask_rows=*/1, /*k_zp=*/-17, /*v_zp=*/29);
  LiteRtOpT& op = block.Add();
  EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
  const Int8CacheSdpaMatch match = MatchInt8CacheSdpa(View(op));
  ASSERT_TRUE(match.form.has_value());
  EXPECT_EQ(match.form->k_zero_point, -17);
  EXPECT_EQ(match.form->v_zero_point, 29);
}

TEST(Int8CacheSdpaTest, AcceptsBroadcastMaskAndFloat16BFloat16Queries) {
  for (const LiteRtElementType q_type : {kF16, kBf16}) {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/2, /*via_cache_update=*/false,
                    /*mask_rows=*/1);
    block.q = &graph.Input("q_alt", q_type, {1, kQueryHeads, 2, kDepth});
    block.attention =
        &graph.Tensor("attention_alt", q_type, {1, kQueryHeads, 2, kDepth});
    LiteRtOpT& op = block.Add([](flexbuffers::Builder* attributes) {
      attributes->Int("k_ts_idx", 2);
      attributes->Int("v_ts_idx", 3);
      attributes->Float("scale", 1.0f);
      attributes->Float("softcap", 0.0f);
    });
    EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
    const Int8CacheSdpaMatch match = MatchInt8CacheSdpa(View(op));
    ASSERT_TRUE(match.form.has_value());
    EXPECT_EQ(match.form->tokens, 2);
    EXPECT_EQ(match.form->mask_rows, 1);
  }
}

TEST(Int8CacheSdpaTest, RejectsInt8QueryAndFp16CachesInPredicate) {
  {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.q = &graph.Input("q_i8", kI8, {1, kQueryHeads, 1, kDepth},
                           /*scale=*/0.01f);
    LiteRtOpT& op = block.Add();
    EXPECT_FALSE(IsInt8CacheFloatQuerySdpa(View(op)));
    EXPECT_EQ(Token(op), kInt8CacheSdpaQueryShape);
  }
  {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.k_cache = &graph.Input("k_f16", kF16, {1, kHeads, kSeq, kDepth});
    block.v_cache = &graph.Input("v_f16", kF16, {1, kHeads, kDepth, kSeq});
    LiteRtOpT& op = block.Add();
    EXPECT_FALSE(IsInt8CacheFloatQuerySdpa(View(op)));
    EXPECT_EQ(Token(op), kInt8CacheSdpaCacheForm);
  }
}

TEST(Int8CacheSdpaTest, RejectsOperands) {
  {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    LiteRtOpT& op = block.AddWith(
        {block.q, block.k_cache, block.v_cache, block.mask}, {block.attention});
    EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
    EXPECT_EQ(Token(op), kInt8CacheSdpaOperands);
  }
  {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    auto& extra = graph.Tensor("extra", kF32, {1, kQueryHeads, 1, kDepth});
    LiteRtOpT& op = block.AddWith(
        {block.q, block.k_cache, block.v_cache, block.mask, block.params},
        {block.attention, &extra});
    EXPECT_EQ(Token(op), kInt8CacheSdpaOperands);
  }
  {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    auto& op = graph.Composite(
        "odml.sparse_sdpa_transposed", DefaultAttributes,
        {block.q, block.k_cache, block.v_cache, block.mask, block.params},
        {block.attention});
    EXPECT_FALSE(IsInt8CacheFloatQuerySdpa(View(op)));
    EXPECT_EQ(Token(op), kInt8CacheSdpaOperands);
  }
}

TEST(Int8CacheSdpaTest, RejectsAttributes) {
  const std::vector<Attributes> bad_attrs = {
      [](flexbuffers::Builder* a) { a->Float("scale", 0.5f); },
      [](flexbuffers::Builder* a) { a->Float("softcap", 30.0f); },
      [](flexbuffers::Builder* a) { a->Float("logit_cap", 30.0f); },
      [](flexbuffers::Builder* a) { a->Int("k_ts_idx", 3); },
      [](flexbuffers::Builder* a) { a->Int("v_ts_idx", 2); },
      [](flexbuffers::Builder* a) { a->String("scale", "1.0"); },
  };
  for (const Attributes& attrs : bad_attrs) {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    LiteRtOpT& op = block.Add(attrs);
    EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
    EXPECT_EQ(Token(op), kInt8CacheSdpaAttributes);
  }
}

TEST(Int8CacheSdpaTest, RejectsCacheForm) {
  {
    // Per-channel quantization on key cache.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    auto& k_pc = graph.Input("k_pc", kI8, {1, kHeads, kSeq, kDepth});
    std::vector<float> scales(kHeads, kKeyScale);
    std::vector<int64_t> zps(kHeads, 0);
    k_pc.SetQarams(
        MakePerChannelQuantization(scales, zps, /*quantized_dim=*/1, k_pc));
    block.k_cache = &k_pc;
    LiteRtOpT& op = block.Add();
    EXPECT_FALSE(IsInt8CacheFloatQuerySdpa(View(op)));
    EXPECT_EQ(Token(op), kInt8CacheSdpaCacheForm);
  }
  {
    // Zero per-tensor scale.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    auto& k_zero = graph.Input("k_zero", kI8, {1, kHeads, kSeq, kDepth});
    k_zero.SetQarams(MakePerTensorQuantization(0.0f, 0));
    block.k_cache = &k_zero;
    LiteRtOpT& op = block.Add();
    EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
    EXPECT_EQ(Token(op), kInt8CacheSdpaCacheForm);
  }
  {
    // Non-finite scale and out-of-range zero point.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    auto& v_nan = graph.Input("v_nan", kI8, {1, kHeads, kDepth, kSeq});
    v_nan.SetQarams(
        MakePerTensorQuantization(std::numeric_limits<float>::quiet_NaN(), 0));
    block.v_cache = &v_nan;
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaCacheForm);
  }
  {
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    auto& v_zp = graph.Input("v_zp", kI8, {1, kHeads, kDepth, kSeq});
    v_zp.SetQarams(MakePerTensorQuantization(kValueScale, 128));
    block.v_cache = &v_zp;
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaCacheForm);
  }
  {
    // V not the transpose of K (row-major instead of column-major).
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.v_cache = &graph.Input("v_rows", kI8, {1, kHeads, kSeq, kDepth},
                                 kValueScale, 0);
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaCacheForm);
  }
}

TEST(Int8CacheSdpaTest, RejectsCacheSource) {
  {
    // A cache coming from a RESHAPE.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.k_cache = &graph.Reshape(*block.k_cache_in, "k_reshaped", kI8,
                                   {1, kHeads, kSeq, kDepth}, kKeyScale);
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaCacheSource);
  }
  {
    // K and V from two different odml.cache_update ops.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/true);
    auto& k_upd2 = graph.Input("k_upd2", kF32, {1, kHeads, 1, kDepth});
    auto& v_upd2 = graph.Input("v_upd2", kF32, {1, kHeads, 1, kDepth});
    auto& k_in2 = graph.Input("kv_cache_k_1", kI8, {1, kHeads, kSeq, kDepth},
                              kKeyScale);
    auto& v_in2 = graph.Input("kv_cache_v_1", kI8, {1, kHeads, kDepth, kSeq},
                              kValueScale);
    auto& k_start2 = graph.Input("k_start2", kI32, {4});
    auto& v_start2 = graph.Input("v_start2", kI32, {4});
    auto& k_out2 = graph.Tensor("kv_cache_k_1_out", kI8,
                                {1, kHeads, kSeq, kDepth}, kKeyScale);
    auto& v_out2 = graph.Tensor("kv_cache_v_1_out", kI8,
                                {1, kHeads, kDepth, kSeq}, kValueScale);
    graph.Composite("odml.cache_update", NoAttributes,
                    {&k_upd2, &v_upd2, block.params, &k_in2, &v_in2, &k_start2,
                     &v_start2},
                    {&k_out2, &v_out2});
    block.v_cache = &v_out2;
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaCacheSource);
  }
  {
    // Mixed: K is a subgraph input, V is from odml.cache_update.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/true);
    block.k_cache = block.k_cache_in;
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaCacheSource);
  }
  {
    // odml.cache_update input cache quantization does not match its output.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    auto& k_upd = graph.Input("k_upd", kF32, {1, kHeads, 1, kDepth});
    auto& v_upd = graph.Input("v_upd", kF32, {1, kHeads, 1, kDepth});
    auto& k_in = graph.Input("k_in_other_scale", kI8, {1, kHeads, kSeq, kDepth},
                             kKeyScale * 2.0f);
    auto& k_start = graph.Input("k_start", kI32, {4});
    auto& v_start = graph.Input("v_start", kI32, {4});
    auto& k_out = graph.Tensor("k_out_other_scale", kI8,
                               {1, kHeads, kSeq, kDepth}, kKeyScale);
    auto& v_out = graph.Tensor("v_out_other_scale", kI8,
                               {1, kHeads, kDepth, kSeq}, kValueScale);
    graph.Composite("odml.cache_update", NoAttributes,
                    {&k_upd, &v_upd, block.params, &k_in, block.v_cache_in,
                     &k_start, &v_start},
                    {&k_out, &v_out});
    block.k_cache = &k_out;
    block.v_cache = &v_out;
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaCacheSource);
  }
}

TEST(Int8CacheSdpaTest, RejectsQueryShape) {
  {
    // Hq not a multiple of H.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.q = &graph.Input("q_bad_heads", kF32, {1, kHeads + 1, 1, kDepth});
    block.attention =
        &graph.Tensor("attn_bad_heads", kF32, {1, kHeads + 1, 1, kDepth});
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaQueryShape);
  }
  {
    // Depth mismatch.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.q = &graph.Input("q_bad_depth", kF32, {1, kQueryHeads, 1, 256});
    block.attention =
        &graph.Tensor("attn_bad_depth", kF32, {1, kQueryHeads, 1, 256});
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaQueryShape);
  }
  {
    // Quantized output.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.attention = &graph.Tensor("attn_i8", kI8,
                                    {1, kQueryHeads, 1, kDepth}, 0.01f);
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaQueryShape);
  }
  {
    // Output shape mismatch.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.attention =
        &graph.Tensor("attn_bad_shape", kF32, {1, kHeads, 8, kDepth});
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaQueryShape);
  }
  {
    // Constant query with runtime caches.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.q = &graph.Zeros("q_const", kF32, {1, kQueryHeads, 1, kDepth},
                           static_cast<size_t>(kQueryHeads) * kDepth * 4);
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaQueryShape);
  }
}

TEST(Int8CacheSdpaTest, RejectsMask) {
  {
    // Float mask.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.mask = &graph.Input("mask_f32", kF32, {1, 1, 1, kSeq});
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaMask);
  }
  {
    // Wrong mask width.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.mask = &graph.Input("mask_wide", kBool, {1, 1, 1, kSeq + 1});
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaMask);
  }
  {
    // Wrong mask rows (neither 1 nor n).
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/4, /*via_cache_update=*/false,
                    /*mask_rows=*/2);
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaMask);
  }
  {
    // Constant causal mask with runtime caches.
    Graph graph;
    SdpaBlock block(graph, /*tokens=*/1, /*via_cache_update=*/false);
    block.mask = &graph.Zeros("mask_const", kBool, {1, 1, 1, kSeq}, kSeq);
    EXPECT_EQ(Token(block.Add()), kInt8CacheSdpaMask);
  }
}

TEST(Int8CacheSdpaTest, NeedsBlindRowGuardPredicate) {
  Int8CacheSdpa form;
  form.heads = 4;
  form.seq = 65536;
  form.depth = 512;
  form.group = 8;

  form.tokens = 1;
  EXPECT_TRUE(Int8CacheSdpaNeedsBlindRowGuard(form));
  form.tokens = 2;
  EXPECT_TRUE(Int8CacheSdpaNeedsBlindRowGuard(form));
  form.tokens = 1024;
  EXPECT_FALSE(Int8CacheSdpaNeedsBlindRowGuard(form));
  form.tokens = 0;
  EXPECT_FALSE(Int8CacheSdpaNeedsBlindRowGuard(form));
  // The shared-token kernel returns a blind row's uniform softmax itself.
  for (const int32_t tokens : {3, 5, 16}) {
    form.tokens = tokens;
    EXPECT_FALSE(Int8CacheSdpaNeedsBlindRowGuard(form)) << tokens;
  }
}

TEST(Int8CacheSdpaTest, UsesSharedTokensPredicate) {
  struct Case {
    int32_t group;
    int32_t tokens;
    bool shared;
  };
  for (const Case test_case : std::initializer_list<Case>{
           {8, 1, false},        // 8 rows: decode
           {8, 2, false},        // 16 rows: decode
           {8, 3, true},         // 24 rows
           {8, 5, true},         // the verify step
           {8, 16, true},        // the most tokens
           {8, 17, false},       // prefill
           {8, 1024, false},     // prefill
           {1, 16, false},       // 16 rows: decode
           {1, 17, false},       // prefill
           {2, 8, false},        // 16 rows: decode
           {2, 9, true},         // 18 rows
           {16, 1, false},       // 16 rows: decode
           {16, 2, true},        // 32 rows
           {32, 1, true},        // 32 rows of one token: no kernel's
           {0, 5, false},        // no query head
           {8, 0, false},        // no token
           {-8, 5, false},       // not a group
           {8, -5, false},       // not a count
           {1 << 30, 16, true},  // no overflow
       }) {
    Int8CacheSdpa form;
    form.heads = 4;
    form.seq = 65536;
    form.depth = 512;
    form.group = test_case.group;
    form.tokens = test_case.tokens;
    form.mask_rows = test_case.tokens;
    EXPECT_EQ(Int8CacheSdpaUsesSharedTokens(form), test_case.shared)
        << "group=" << test_case.group << " tokens=" << test_case.tokens;
    // A form is the decode kernel's (the guard) or the shared-token kernel's
    // or neither, never both.
    EXPECT_FALSE(Int8CacheSdpaUsesSharedTokens(form) &&
                 Int8CacheSdpaNeedsBlindRowGuard(form))
        << "group=" << test_case.group << " tokens=" << test_case.tokens;
  }
}

TEST(Int8CacheSdpaTest, AcceptsVerifyTokens) {
  // The verify step: 5 tokens of 8 query heads per KV head, a mask row per
  // token or one for all, over caches a cache update writes or graph inputs.
  for (const bool via_cache_update : {true, false}) {
    for (const int mask_rows : {5, 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "via_cache_update=" << via_cache_update
                   << " mask_rows=" << mask_rows);
      Graph graph;
      SdpaBlock block(graph, /*tokens=*/5, via_cache_update, mask_rows);
      LiteRtOpT& op = via_cache_update ? block.Add() : block.Add(NoAttributes);
      EXPECT_TRUE(IsInt8CacheFloatQuerySdpa(View(op)));
      const Int8CacheSdpaMatch match = MatchInt8CacheSdpa(View(op));
      ASSERT_TRUE(match.form.has_value());
      EXPECT_EQ(match.reject_reason, nullptr);
      EXPECT_EQ(match.form->heads, kHeads);
      EXPECT_EQ(match.form->seq, kSeq);
      EXPECT_EQ(match.form->depth, kDepth);
      EXPECT_EQ(match.form->group, 8);
      EXPECT_EQ(match.form->tokens, 5);
      EXPECT_EQ(match.form->mask_rows, mask_rows);
      EXPECT_FLOAT_EQ(match.form->k_scale, kKeyScale);
      EXPECT_FLOAT_EQ(match.form->v_scale, kValueScale);
      EXPECT_TRUE(Int8CacheSdpaUsesSharedTokens(*match.form));
      EXPECT_FALSE(Int8CacheSdpaNeedsBlindRowGuard(*match.form));
      EXPECT_EQ(Int8CacheSdpaKernelReject(*match.form,
                                          /*tiled_available=*/false,
                                          /*shared_available=*/true),
                nullptr);
      EXPECT_STREQ(Int8CacheSdpaKernelReject(*match.form,
                                             /*tiled_available=*/true,
                                             /*shared_available=*/false),
                   kInt8CacheSdpaSharedUnavailable);
    }
  }
}

TEST(Int8CacheSdpaKernelRejectTest, DecodeShapes) {
  Int8CacheSdpa form;
  form.heads = 4;
  form.seq = 65536;
  form.group = 8;
  form.tokens = 1;
  form.mask_rows = 1;

  for (const int32_t depth : {128, 256, 512}) {
    form.depth = depth;
    EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                        /*shared_available=*/false),
              nullptr);
  }
  // Decode does not require seq % 16 == 0.
  form.depth = 512;
  form.seq = 65537;
  EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                      /*shared_available=*/false),
            nullptr);

  // Unsupported decode depth.
  form.depth = 384;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaDecodeShape);

  // CUDA grid-Y limit on decode heads: 65,535 passes, 65,536 fails.
  form.depth = 512;
  form.seq = 65536;
  form.heads = 65535;
  EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                      /*shared_available=*/false),
            nullptr);
  form.heads = 65536;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                         /*shared_available=*/false),
               kInt8CacheSdpaDecodeShape);
}

TEST(Int8CacheSdpaKernelRejectTest, TiledShapesAndAvailability) {
  Int8CacheSdpa form;
  form.heads = 4;
  form.seq = 65536;
  form.depth = 512;
  form.group = 8;
  form.tokens = 1024;
  form.mask_rows = 1024;

  EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                      /*shared_available=*/false),
            nullptr);

  // Maximum supported cache length passes; next multiple of 16 fails.
  form.seq = 262144;
  EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                      /*shared_available=*/false),
            nullptr);
  form.seq = 262160;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaCacheLength);

  // Non-multiple-of-16 cache length fails with cache_length before tiled_shape
  // or tiled_unavailable.
  form.seq = 65537;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaCacheLength);
  form.depth = 256;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                         /*shared_available=*/false),
               kInt8CacheSdpaCacheLength);

  // Depth != 512 with rows > 16 fails with tiled_shape.
  form.seq = 65536;
  form.depth = 256;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaTiledShape);

  // mask_rows == 1 with rows > 16 fails with tiled_shape.
  form.depth = 512;
  form.mask_rows = 1;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaTiledShape);

  // More than 16 tokens whose rows are not a multiple of 64 fail with
  // tiled_shape (up to 16 tokens are the shared-token kernel's:
  // SharedTokenShapes).
  form.tokens = 17;
  form.mask_rows = 17;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaTiledShape);

  // Valid tiled shape with tiled_available=false fails with tiled_unavailable.
  form.tokens = 1024;
  form.mask_rows = 1024;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                         /*shared_available=*/false),
               kInt8CacheSdpaTiledUnavailable);

  // CUDA grid-Y limit on tiled heads * (rows / 64): 65,535 passes, 65,536
  // fails.
  Int8CacheSdpa grid_form;
  grid_form.seq = 65536;
  grid_form.depth = 512;
  grid_form.group = 1;
  grid_form.tokens = 64;
  grid_form.mask_rows = 64;
  grid_form.heads = 65535;
  EXPECT_EQ(Int8CacheSdpaKernelReject(grid_form, /*tiled_available=*/true,
                                      /*shared_available=*/false),
            nullptr);
  grid_form.heads = 65536;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(grid_form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaTiledShape);

  // CUDA grid-Y limit on tiled mask_rows (LaunchRowBitmap): 65,472 (largest
  // multiple of 64 <= 65,535) passes, 65,536 fails.
  grid_form.heads = 1;
  grid_form.tokens = 65472;
  grid_form.mask_rows = 65472;
  EXPECT_EQ(Int8CacheSdpaKernelReject(grid_form, /*tiled_available=*/true,
                                      /*shared_available=*/false),
            nullptr);
  grid_form.tokens = 65536;
  grid_form.mask_rows = 65536;
  EXPECT_STREQ(Int8CacheSdpaKernelReject(grid_form, /*tiled_available=*/true,
                                         /*shared_available=*/false),
               kInt8CacheSdpaTiledShape);
}

TEST(Int8CacheSdpaKernelRejectTest, SharedTokenShapes) {
  const auto verify_form = [] {
    Int8CacheSdpa form;
    form.heads = 4;
    form.seq = 65536;
    form.depth = 512;
    form.group = 8;
    form.tokens = 5;
    form.mask_rows = 5;
    return form;
  };
  // What the shared-token kernel says of `form` on a device that runs it and
  // not the tiled kernel.
  const auto shared = [](const Int8CacheSdpa& form) {
    return Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                     /*shared_available=*/true);
  };

  // The verify step, with a mask row per token and with one for all.
  Int8CacheSdpa form = verify_form();
  EXPECT_EQ(shared(form), nullptr);
  form.mask_rows = 1;
  EXPECT_EQ(shared(form), nullptr);

  // A device that does not run the kernel; the tiled kernel's availability
  // says nothing of these rows.
  for (const int32_t mask_rows : {5, 1}) {
    form = verify_form();
    form.mask_rows = mask_rows;
    EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                           /*shared_available=*/false),
                 kInt8CacheSdpaSharedUnavailable);
    EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                           /*shared_available=*/false),
                 kInt8CacheSdpaSharedUnavailable);
    EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                        /*shared_available=*/true),
              nullptr);
  }

  // 2, 4, 8 or 16 query heads per KV head, from the fewest tokens past the
  // decode kernel's 16 rows to 16 tokens.
  struct GroupTokens {
    int32_t group;
    int32_t tokens;
  };
  for (const GroupTokens shape : std::initializer_list<GroupTokens>{
           {2, 9},
           {2, 16},
           {4, 5},
           {4, 16},
           {8, 3},
           {8, 16},
           {16, 2},
           {16, 16},
       }) {
    for (const bool per_token_mask : {true, false}) {
      form = verify_form();
      form.group = shape.group;
      form.tokens = shape.tokens;
      form.mask_rows = per_token_mask ? shape.tokens : 1;
      EXPECT_EQ(shared(form), nullptr)
          << "group=" << shape.group << " tokens=" << shape.tokens
          << " mask_rows=" << form.mask_rows;
    }
  }

  // Other groups do not fill the kernel's 16-row tiles.
  for (const int32_t group : {3, 5, 6, 32}) {
    form = verify_form();
    form.group = group;
    form.tokens = 16;
    form.mask_rows = 16;
    EXPECT_STREQ(shared(form), kInt8CacheSdpaSharedShape) << group;
  }
  // A huge group: its rows do not overflow.
  form = verify_form();
  form.group = 1 << 30;
  form.tokens = 16;
  form.mask_rows = 16;
  EXPECT_STREQ(shared(form), kInt8CacheSdpaSharedShape);

  // Depth 512 alone.
  for (const int32_t depth : {128, 256}) {
    form = verify_form();
    form.depth = depth;
    EXPECT_STREQ(shared(form), kInt8CacheSdpaSharedShape) << depth;
  }

  // A mask row per token or one for all: not one per query row, nor another
  // count.
  for (const int32_t mask_rows : {2, 40, 0}) {
    form = verify_form();
    form.mask_rows = mask_rows;
    EXPECT_STREQ(shared(form), kInt8CacheSdpaSharedShape) << mask_rows;
  }

  // The cache length is a multiple of 16 of at most 262,144 keys, which is
  // said before the shape and the availability are.
  for (const int32_t seq : {65537, 262160, 0}) {
    form = verify_form();
    form.seq = seq;
    EXPECT_STREQ(shared(form), kInt8CacheSdpaCacheLength) << seq;
    EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                           /*shared_available=*/false),
                 kInt8CacheSdpaCacheLength)
        << seq;
    form.depth = 256;
    EXPECT_STREQ(shared(form), kInt8CacheSdpaCacheLength) << seq;
  }
  for (const int32_t seq : {16, 4096, 4112, 262144}) {
    form = verify_form();
    form.seq = seq;
    EXPECT_EQ(shared(form), nullptr) << seq;
  }

  // CUDA grid-Z limit on the KV heads: 65,535 passes, 65,536 fails.
  form = verify_form();
  form.heads = 65535;
  EXPECT_EQ(shared(form), nullptr);
  form.heads = 65536;
  EXPECT_STREQ(shared(form), kInt8CacheSdpaSharedShape);
  form.heads = 0;
  EXPECT_STREQ(shared(form), kInt8CacheSdpaSharedShape);

  // The boundaries of the form. 16 rows are the decode kernel's, whatever the
  // devices run.
  form = verify_form();
  form.tokens = 2;
  form.mask_rows = 2;
  for (const bool tiled_available : {false, true}) {
    for (const bool shared_available : {false, true}) {
      EXPECT_EQ(
          Int8CacheSdpaKernelReject(form, tiled_available, shared_available),
          nullptr);
    }
  }
  // Decode does not require a cache length that is a multiple of 16.
  form.seq = 65537;
  EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                      /*shared_available=*/false),
            nullptr);
  // 3 to 16 tokens of 8 query heads are the shared-token kernel's.
  for (const int32_t tokens : {3, 16}) {
    form = verify_form();
    form.tokens = tokens;
    form.mask_rows = tokens;
    EXPECT_EQ(shared(form), nullptr) << tokens;
    EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                           /*shared_available=*/false),
                 kInt8CacheSdpaSharedUnavailable)
        << tokens;
  }
  // 17 tokens and more are the tiled kernel's, which takes rows in multiples
  // of 64, whatever the shared-token kernel's availability.
  for (const int32_t group : {8, 1}) {
    form = verify_form();
    form.group = group;
    form.tokens = 17;
    form.mask_rows = 17;
    for (const bool shared_available : {false, true}) {
      EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                             shared_available),
                   kInt8CacheSdpaTiledShape)
          << group;
    }
  }
  form = verify_form();
  form.tokens = 64;
  form.mask_rows = 64;
  EXPECT_EQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/true,
                                      /*shared_available=*/false),
            nullptr);
  EXPECT_STREQ(Int8CacheSdpaKernelReject(form, /*tiled_available=*/false,
                                         /*shared_available=*/true),
               kInt8CacheSdpaTiledUnavailable);
}

}  // namespace
}  // namespace litert::nvidia
