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

#include "litert/vendors/nvidia/compiler/shared_kv_heads_match.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

enum class LayoutKind {
  kReshape,
  kTwoReshapes,
  kTranspose0213,
  kTranspose0123,
};

struct SiteSpec {
  int32_t tokens = 1;
  int32_t heads = 4;
  int32_t kv_heads = 2;
  int32_t depth = 8;
  LayoutKind layout_q = LayoutKind::kReshape;
  LayoutKind layout_k = LayoutKind::kReshape;
  LayoutKind layout_v = LayoutKind::kReshape;
  float eps_q = 1e-6f;
  float eps_k = 1e-6f;
  float eps_v = 1e-6f;
  float min_ts_q = 1.0f;
  float min_ts_k = 1.0f;
  float max_ts_q = 10000.0f;
  float max_ts_k = 10000.0f;
  float prop_q = 1.0f;
  float prop_k = 1.0f;
  bool use_neg1_leading_sizes = false;
  bool distinct_positions = false;
  bool non_ones_v_scale = false;
  bool omit_key_rope = false;
  bool add_third_v_slice = false;
  int32_t k_slice_begin_override = -1;
  int32_t leading_slice_begin = 0;
  int32_t qkv_leading_extra = 0;
};

struct GraphBuilder {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  int id = 0;

  GraphBuilder() : sg(&model.EmplaceSubgraph()) {}

  std::string NextName(const std::string& prefix) {
    return prefix + "_" + std::to_string(id++);
  }

  LiteRtTensorT& MakeTensor(const std::string& name, LiteRtElementType type,
                            std::vector<int32_t> dims) {
    auto& t = sg->EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, std::move(dims)));
    return t;
  }

  LiteRtTensorT& MakeInput(const std::string& name, LiteRtElementType type,
                           std::vector<int32_t> dims) {
    auto& t = MakeTensor(name, type, std::move(dims));
    sg->Inputs().push_back(&t);
    return t;
  }

  void MarkOutput(LiteRtTensorT& t) { sg->Outputs().push_back(&t); }

  LiteRtTensorT& MakeFloatConst(const std::string& name,
                                std::vector<int32_t> dims,
                                const std::vector<float>& vals) {
    auto& t = MakeTensor(name, kLiteRtElementTypeFloat32, std::move(dims));
    std::vector<uint8_t> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    SetWeightsFromOwnedBuffer(
        t.Weights(),
        litert::OwningBufferRef<uint8_t>(
            static_cast<const uint8_t*>(bytes.data()), bytes.size()));
    return t;
  }

  LiteRtTensorT& MakeInt32Const(const std::string& name,
                                const std::vector<int32_t>& vals) {
    auto& t = MakeTensor(name, kLiteRtElementTypeInt32,
                         {static_cast<int32_t>(vals.size())});
    std::vector<uint8_t> bytes(vals.size() * sizeof(int32_t));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    SetWeightsFromOwnedBuffer(
        t.Weights(),
        litert::OwningBufferRef<uint8_t>(
            static_cast<const uint8_t*>(bytes.data()), bytes.size()));
    return t;
  }

  LiteRtTensorT& AddSlice(LiteRtTensorT& in, const std::vector<int32_t>& begin,
                          const std::vector<int32_t>& size,
                          std::vector<int32_t> out_dims,
                          LiteRtOpT** op_out = nullptr) {
    auto& b = MakeInt32Const(NextName("begin"), begin);
    auto& s = MakeInt32Const(NextName("size"), size);
    auto& out = MakeTensor(NextName("slice"),
                           in.Type().second.ranked_tensor_type.element_type,
                           std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSlice);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachInput(&s, op);
    litert::internal::AttachOutput(&out, op);
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddReshape(LiteRtTensorT& in, std::vector<int32_t> dims,
                            LiteRtOpT** op_out = nullptr) {
    auto& shape = MakeInt32Const(NextName("shape"), dims);
    auto& out = MakeTensor(NextName("resh"),
                           in.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&shape, op);
    litert::internal::AttachOutput(&out, op);
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddTranspose(LiteRtTensorT& in,
                              const std::vector<int32_t>& perm,
                              std::vector<int32_t> dims,
                              LiteRtOpT** op_out = nullptr) {
    auto& p = MakeInt32Const(NextName("perm"), perm);
    auto& out = MakeTensor(NextName("trans"),
                           in.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflTranspose);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&p, op);
    litert::internal::AttachOutput(&out, op);
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddRmsNorm(LiteRtTensorT& x, std::vector<int32_t> dims,
                            float eps, const std::vector<float>& w_vals,
                            LiteRtTensorT** weight_out = nullptr,
                            LiteRtOpT** op_out = nullptr) {
    auto& w = MakeFloatConst(NextName("rn_w"),
                             {static_cast<int32_t>(w_vals.size())}, w_vals);
    if (weight_out != nullptr) *weight_out = &w;
    auto& out = MakeTensor(NextName("rmsnorm"),
                           x.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    litert::internal::AttachInput(&x, op);
    litert::internal::AttachInput(&w, op);
    litert::internal::AttachOutput(&out, op);
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fbb.Float("epsilon", eps); });
    fbb.Finish();
    tflite::StableHLOCompositeOptionsT opts;
    opts.name = "odml.rms_norm";
    opts.decomposition_subgraph_index = -1;
    opts.composite_attributes = fbb.GetBuffer();
    tflite::BuiltinOptions2Union u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions2(op, std::move(u));
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddRope(LiteRtTensorT& x, LiteRtTensorT& positions,
                         std::vector<int32_t> dims, float min_ts, float max_ts,
                         float proportion, LiteRtOpT** op_out = nullptr) {
    auto& out = MakeTensor(NextName("rope"),
                           x.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    litert::internal::AttachInput(&x, op);
    litert::internal::AttachInput(&positions, op);
    litert::internal::AttachOutput(&out, op);
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Float("min_timescale", min_ts);
      fbb.Float("max_timescale", max_ts);
      fbb.Float("proportion", proportion);
    });
    fbb.Finish();
    tflite::StableHLOCompositeOptionsT opts;
    opts.name = "odml.rope";
    opts.decomposition_subgraph_index = -1;
    opts.composite_attributes = fbb.GetBuffer();
    tflite::BuiltinOptions2Union u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions2(op, std::move(u));
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtOpT& AddConsumer(LiteRtTensorT& in, std::vector<int32_t> dims) {
    auto& out = MakeTensor(NextName("cons"), kLiteRtElementTypeFloat32,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflRelu);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachOutput(&out, op);
    return op;
  }

  LiteRtTensorT& AddLayout(LiteRtTensorT& in, LayoutKind kind, int32_t tokens,
                           int32_t heads, int32_t depth,
                           LiteRtTensorT** mid_out = nullptr) {
    switch (kind) {
      case LayoutKind::kReshape:
        return AddReshape(in, {1, heads, tokens, depth});
      case LayoutKind::kTwoReshapes: {
        auto& mid = AddReshape(in, {1, heads, depth});
        if (mid_out != nullptr) *mid_out = &mid;
        return AddReshape(mid, {1, heads, tokens, depth});
      }
      case LayoutKind::kTranspose0213:
        return AddTranspose(in, {0, 2, 1, 3}, {1, heads, tokens, depth});
      case LayoutKind::kTranspose0123:
        return AddTranspose(in, {0, 1, 2, 3}, {1, heads, tokens, depth});
    }
    return in;
  }

  litert::compiler::Op OpView(LiteRtOpT* op) const {
    return litert::compiler::Op(LrtGetCompilerContext(), op);
  }
};

struct BuiltSite {
  GraphBuilder g;
  LiteRtTensorT* qkv = nullptr;
  LiteRtTensorT* positions = nullptr;
  LiteRtTensorT* q_scale = nullptr;
  LiteRtTensorT* k_scale = nullptr;
  LiteRtTensorT* slice_q_out = nullptr;
  LiteRtTensorT* slice_k_out = nullptr;
  LiteRtTensorT* q4 = nullptr;
  LiteRtTensorT* k4 = nullptr;
  LiteRtTensorT* norm_q_out = nullptr;
  LiteRtTensorT* norm_k_out = nullptr;
  LiteRtTensorT* norm_v_out = nullptr;
  LiteRtTensorT* layout_q_mid = nullptr;
  LiteRtTensorT* layout_q_out = nullptr;
  LiteRtTensorT* q = nullptr;
  LiteRtTensorT* k = nullptr;
  LiteRtTensorT* v = nullptr;
  LiteRtOpT* rope_q = nullptr;
  LiteRtOpT* rope_k = nullptr;

  BuiltSite() = default;
  explicit BuiltSite(const SiteSpec& spec) { Init(spec); }
  BuiltSite(const BuiltSite&) = delete;
  BuiltSite& operator=(const BuiltSite&) = delete;
  BuiltSite(BuiltSite&&) = delete;
  BuiltSite& operator=(BuiltSite&&) = delete;

  void Init(const SiteSpec& spec) {
    const int32_t q_width = spec.heads * spec.depth;
    const int32_t k_width = spec.kv_heads * spec.depth;
    const int32_t qkv_width =
        spec.add_third_v_slice ? q_width + 2 * k_width : q_width + k_width;
    const int32_t qkv_tokens = spec.tokens + spec.qkv_leading_extra;
    qkv = &g.MakeInput("qkv", kLiteRtElementTypeFloat32,
                       {1, qkv_tokens, qkv_width});
    positions = &g.MakeInput("positions", kLiteRtElementTypeInt32,
                             {1, spec.tokens});
    LiteRtTensorT* pos_k = positions;
    if (spec.distinct_positions) {
      pos_k = &g.MakeInput("positions_k", kLiteRtElementTypeInt32,
                           {1, spec.tokens});
    }

    const int32_t lead0 = spec.use_neg1_leading_sizes ? -1 : 1;
    const int32_t lead1 = spec.use_neg1_leading_sizes ? -1 : spec.tokens;
    slice_q_out = &g.AddSlice(*qkv, {0, spec.leading_slice_begin, 0},
                              {lead0, lead1, q_width},
                              {1, spec.tokens, q_width});
    const int32_t k_begin =
        spec.k_slice_begin_override >= 0 ? spec.k_slice_begin_override : q_width;
    slice_k_out = &g.AddSlice(*qkv, {0, spec.leading_slice_begin, k_begin},
                              {lead0, lead1, k_width},
                              {1, spec.tokens, k_width});

    q4 = &g.AddReshape(*slice_q_out, {1, spec.tokens, spec.heads, spec.depth});
    k4 = &g.AddReshape(*slice_k_out,
                       {1, spec.tokens, spec.kv_heads, spec.depth});

    std::vector<float> q_w(spec.depth, 1.25f);
    std::vector<float> k_w(spec.depth, 0.75f);
    std::vector<float> v_w(spec.depth, 1.0f);
    if (spec.non_ones_v_scale) v_w[0] = 1.5f;

    norm_q_out = &g.AddRmsNorm(*q4, {1, spec.tokens, spec.heads, spec.depth},
                               spec.eps_q, q_w, &q_scale);
    layout_q_out = &g.AddLayout(*norm_q_out, spec.layout_q, spec.tokens,
                                spec.heads, spec.depth, &layout_q_mid);
    q = &g.AddRope(*layout_q_out, *positions,
                   {1, spec.heads, spec.tokens, spec.depth}, spec.min_ts_q,
                   spec.max_ts_q, spec.prop_q, &rope_q);

    norm_k_out = &g.AddRmsNorm(
        *k4, {1, spec.tokens, spec.kv_heads, spec.depth}, spec.eps_k, k_w,
        &k_scale);
    auto& layout_k_out = g.AddLayout(*norm_k_out, spec.layout_k, spec.tokens,
                                     spec.kv_heads, spec.depth);
    if (!spec.omit_key_rope) {
      k = &g.AddRope(layout_k_out, *pos_k,
                     {1, spec.kv_heads, spec.tokens, spec.depth},
                     spec.min_ts_k, spec.max_ts_k, spec.prop_k, &rope_k);
    } else {
      k = &layout_k_out;
    }

    if (spec.add_third_v_slice) {
      auto& slice_v = g.AddSlice(*qkv, {0, 0, q_width + k_width},
                                 {1, spec.tokens, k_width},
                                 {1, spec.tokens, k_width});
      auto& v4 =
          g.AddReshape(slice_v, {1, spec.tokens, spec.kv_heads, spec.depth});
      norm_v_out = &g.AddRmsNorm(
          v4, {1, spec.tokens, spec.kv_heads, spec.depth}, spec.eps_v, v_w);
      v = &g.AddLayout(*norm_v_out, spec.layout_v, spec.tokens, spec.kv_heads,
                       spec.depth);
    } else {
      norm_v_out = &g.AddRmsNorm(
          *k4, {1, spec.tokens, spec.kv_heads, spec.depth}, spec.eps_v, v_w);
      v = &g.AddLayout(*norm_v_out, spec.layout_v, spec.tokens, spec.kv_heads,
                       spec.depth);
    }
  }
};

void ExpectEqualSites(const SharedKvHeads& a, const SharedKvHeads& b) {
  EXPECT_EQ(a.qkv.Get(), b.qkv.Get());
  EXPECT_EQ(a.positions.Get(), b.positions.Get());
  EXPECT_EQ(a.q_scale.Get(), b.q_scale.Get());
  EXPECT_EQ(a.k_scale.Get(), b.k_scale.Get());
  EXPECT_EQ(a.q.Get(), b.q.Get());
  EXPECT_EQ(a.k.Get(), b.k.Get());
  EXPECT_EQ(a.v.Get(), b.v.Get());
  EXPECT_EQ(a.tokens, b.tokens);
  EXPECT_EQ(a.heads, b.heads);
  EXPECT_EQ(a.kv_heads, b.kv_heads);
  EXPECT_EQ(a.depth, b.depth);
  EXPECT_EQ(a.rotary, b.rotary);
  EXPECT_EQ(a.epsilon, b.epsilon);
  EXPECT_EQ(a.min_timescale, b.min_timescale);
  EXPECT_EQ(a.max_timescale, b.max_timescale);
  EXPECT_EQ(a.rope_q, b.rope_q);
  EXPECT_EQ(a.rope_k, b.rope_k);
  const std::unordered_set<LiteRtOp> set_a(a.members.begin(), a.members.end());
  const std::unordered_set<LiteRtOp> set_b(b.members.begin(), b.members.end());
  EXPECT_EQ(set_a, set_b);
  EXPECT_EQ(a.members.size(), set_a.size());
}

// Case 1: Decode spelling (n = 1, RESHAPE layouts), symmetric from rope_q and
// rope_k, with rotary == D for proportion 1. Also tests -1 leading sizes and
// chained reshapes.
TEST(SharedKvHeadsMatchTest, DecodeReshapeMatchesSymmetrically) {
  for (bool neg1 : {false, true}) {
    SiteSpec spec;
    spec.tokens = 1;
    spec.use_neg1_leading_sizes = neg1;
    BuiltSite s(spec);
    const char* decline = nullptr;
    const auto from_q = MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline);
    ASSERT_TRUE(from_q.has_value()) << (decline ? decline : "");
    const auto from_k = MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline);
    ASSERT_TRUE(from_k.has_value()) << (decline ? decline : "");
    ExpectEqualSites(*from_q, *from_k);
    EXPECT_EQ(from_q->qkv.Get(), s.qkv);
    EXPECT_EQ(from_q->positions.Get(), s.positions);
    EXPECT_EQ(from_q->q_scale.Get(), s.q_scale);
    EXPECT_EQ(from_q->k_scale.Get(), s.k_scale);
    EXPECT_EQ(from_q->q.Get(), s.q);
    EXPECT_EQ(from_q->k.Get(), s.k);
    EXPECT_EQ(from_q->v.Get(), s.v);
    EXPECT_EQ(from_q->tokens, 1);
    EXPECT_EQ(from_q->heads, 4);
    EXPECT_EQ(from_q->kv_heads, 2);
    EXPECT_EQ(from_q->depth, 8);
    EXPECT_EQ(from_q->rotary, 8);
    EXPECT_FLOAT_EQ(from_q->epsilon, 1e-6f);
    EXPECT_EQ(from_q->rope_q, s.rope_q);
    EXPECT_EQ(from_q->rope_k, s.rope_k);
    // 2 slices + 2 reshapes + 3 norms + 3 single-op layouts + 2 ropes = 12 ops.
    EXPECT_EQ(from_q->members.size(), 12u);
  }

  // Multi-op layout chain (2 reshapes) for n = 1.
  SiteSpec chained;
  chained.tokens = 1;
  chained.layout_q = LayoutKind::kTwoReshapes;
  chained.layout_k = LayoutKind::kTwoReshapes;
  chained.layout_v = LayoutKind::kTwoReshapes;
  BuiltSite s(chained);
  const auto from_q = MatchSharedKvHeads(s.g.OpView(s.rope_q));
  const auto from_k = MatchSharedKvHeads(s.g.OpView(s.rope_k));
  ASSERT_TRUE(from_q.has_value());
  ASSERT_TRUE(from_k.has_value());
  ExpectEqualSites(*from_q, *from_k);
  EXPECT_EQ(from_q->members.size(), 15u);
}

// Case 2: n = 1 with TRANSPOSE {0, 2, 1, 3} layouts matches.
TEST(SharedKvHeadsMatchTest, DecodeTranspose0213Matches) {
  SiteSpec spec;
  spec.tokens = 1;
  spec.layout_q = LayoutKind::kTranspose0213;
  spec.layout_k = LayoutKind::kTranspose0213;
  spec.layout_v = LayoutKind::kTranspose0213;
  BuiltSite s(spec);
  const auto from_q = MatchSharedKvHeads(s.g.OpView(s.rope_q));
  const auto from_k = MatchSharedKvHeads(s.g.OpView(s.rope_k));
  ASSERT_TRUE(from_q.has_value());
  ASSERT_TRUE(from_k.has_value());
  ExpectEqualSites(*from_q, *from_k);
  EXPECT_EQ(from_q->members.size(), 12u);
}

// Case 3: Verify spelling (n = 4, one TRANSPOSE {0, 2, 1, 3} per head) matches.
TEST(SharedKvHeadsMatchTest, VerifyTranspose0213Matches) {
  SiteSpec spec;
  spec.tokens = 4;
  spec.layout_q = LayoutKind::kTranspose0213;
  spec.layout_k = LayoutKind::kTranspose0213;
  spec.layout_v = LayoutKind::kTranspose0213;
  BuiltSite s(spec);
  const auto from_q = MatchSharedKvHeads(s.g.OpView(s.rope_q));
  const auto from_k = MatchSharedKvHeads(s.g.OpView(s.rope_k));
  ASSERT_TRUE(from_q.has_value());
  ASSERT_TRUE(from_k.has_value());
  ExpectEqualSites(*from_q, *from_k);
  EXPECT_EQ(from_q->tokens, 4);
  EXPECT_EQ(from_q->members.size(), 12u);
}

// Case 4: n = 4 with a RESHAPE as layout declines; n = 4 with TRANSPOSE
// {0, 1, 2, 3} declines.
TEST(SharedKvHeadsMatchTest, VerifyBadLayoutDeclines) {
  {
    SiteSpec spec;
    spec.tokens = 4;
    spec.layout_q = LayoutKind::kReshape;
    spec.layout_k = LayoutKind::kTranspose0213;
    spec.layout_v = LayoutKind::kTranspose0213;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
  {
    SiteSpec spec;
    spec.tokens = 4;
    spec.layout_q = LayoutKind::kTranspose0213;
    spec.layout_k = LayoutKind::kTranspose0213;
    spec.layout_v = LayoutKind::kTranspose0123;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
}

// Case 5: n = 9 declines (prefill is out).
TEST(SharedKvHeadsMatchTest, PrefillTokenCountDeclines) {
  SiteSpec spec;
  spec.tokens = kSharedKvHeadsMaxTokens + 1;
  spec.layout_q = LayoutKind::kTranspose0213;
  spec.layout_k = LayoutKind::kTranspose0213;
  spec.layout_v = LayoutKind::kTranspose0213;
  BuiltSite s(spec);
  const char* decline = nullptr;
  EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
  ASSERT_NE(decline, nullptr);
  EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
}

// Case 6: Proportion 0.25 with D = 8 -> rotary = 2; odd D * proportion rounded
// down to even.
TEST(SharedKvHeadsMatchTest, ProportionalRotaryComputation) {
  {
    SiteSpec spec;
    spec.depth = 8;
    spec.prop_q = 0.25f;
    spec.prop_k = 0.25f;
    BuiltSite s(spec);
    const auto matched = MatchSharedKvHeads(s.g.OpView(s.rope_q));
    ASSERT_TRUE(matched.has_value());
    EXPECT_EQ(matched->rotary, 2);
  }
  {
    // 6 * 0.5 = 3 (odd) -> rounded down to even 2.
    SiteSpec spec;
    spec.depth = 6;
    spec.prop_q = 0.5f;
    spec.prop_k = 0.5f;
    BuiltSite s(spec);
    const auto matched = MatchSharedKvHeads(s.g.OpView(s.rope_q));
    ASSERT_TRUE(matched.has_value());
    EXPECT_EQ(matched->rotary, 2);
  }
}

// Case 7: Value norm with non-ones scale declines; value norm reading another
// tensor than k4 declines; a third reader of k4 declines.
TEST(SharedKvHeadsMatchTest, ValueNormAndK4ConstraintsDecline) {
  {
    SiteSpec spec;
    spec.non_ones_v_scale = true;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
  {
    // Value norm reads another tensor instead of k4 -> k4 only has 1 reader.
    SiteSpec spec;
    BuiltSite s;
    const int32_t q_width = spec.heads * spec.depth;
    const int32_t k_width = spec.kv_heads * spec.depth;
    s.qkv = &s.g.MakeInput("qkv", kLiteRtElementTypeFloat32,
                           {1, 1, q_width + k_width});
    auto& other = s.g.MakeInput("other", kLiteRtElementTypeFloat32,
                                {1, 1, spec.kv_heads, spec.depth});
    s.positions = &s.g.MakeInput("pos", kLiteRtElementTypeInt32, {1, 1});
    auto& sq = s.g.AddSlice(*s.qkv, {0, 0, 0}, {1, 1, q_width}, {1, 1, q_width});
    auto& sk =
        s.g.AddSlice(*s.qkv, {0, 0, q_width}, {1, 1, k_width}, {1, 1, k_width});
    auto& q4 = s.g.AddReshape(sq, {1, 1, spec.heads, spec.depth});
    auto& k4 = s.g.AddReshape(sk, {1, 1, spec.kv_heads, spec.depth});
    auto& nq = s.g.AddRmsNorm(q4, {1, 1, spec.heads, spec.depth}, 1e-6f,
                              std::vector<float>(spec.depth, 1.0f));
    auto& lq = s.g.AddReshape(nq, {1, spec.heads, 1, spec.depth});
    s.g.AddRope(lq, *s.positions, {1, spec.heads, 1, spec.depth}, 1.0f,
                10000.0f, 1.0f, &s.rope_q);
    auto& nk = s.g.AddRmsNorm(k4, {1, 1, spec.kv_heads, spec.depth}, 1e-6f,
                              std::vector<float>(spec.depth, 1.0f));
    auto& lk = s.g.AddReshape(nk, {1, spec.kv_heads, 1, spec.depth});
    s.g.AddRope(lk, *s.positions, {1, spec.kv_heads, 1, spec.depth}, 1.0f,
                10000.0f, 1.0f, &s.rope_k);
    auto& nv = s.g.AddRmsNorm(other, {1, 1, spec.kv_heads, spec.depth}, 1e-6f,
                              std::vector<float>(spec.depth, 1.0f));
    s.g.AddReshape(nv, {1, spec.kv_heads, 1, spec.depth});
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
  {
    // A third reader of k4 declines.
    SiteSpec spec;
    BuiltSite s(spec);
    s.g.AddConsumer(*s.k4, {1, 1, spec.kv_heads, spec.depth});
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
}

// Case 8: Non-shared spelling (projection of (H + 2G) * D with three SLICEs)
// declines.
TEST(SharedKvHeadsMatchTest, NonSharedThreeSlicesDeclines) {
  SiteSpec spec;
  spec.add_third_v_slice = true;
  BuiltSite s(spec);
  const char* decline = nullptr;
  EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
  ASSERT_NE(decline, nullptr);
  EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
}

// Case 9: Key SLICE at another begin; SLICE on another axis; SLICE with a
// non-zero begin on a leading axis all decline.
TEST(SharedKvHeadsMatchTest, BadSliceBoundsDecline) {
  {
    // Key SLICE at another begin (not H * D).
    SiteSpec spec;
    spec.k_slice_begin_override = spec.heads * spec.depth - spec.depth;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
  {
    // SLICE on a leading axis (qkv has 2 rows, slice takes 1 row starting at 0).
    SiteSpec spec;
    spec.tokens = 1;
    spec.qkv_leading_extra = 1;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
  {
    // SLICE with a non-zero begin on a leading axis.
    SiteSpec spec;
    spec.tokens = 1;
    spec.qkv_leading_extra = 1;
    spec.leading_slice_begin = 1;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value());
  }
}

// Case 10: Different positions tensors, different max_timescale, or different
// proportion between Q and K ropes decline.
TEST(SharedKvHeadsMatchTest, MismatchedRopeParamsDecline) {
  {
    SiteSpec spec;
    spec.distinct_positions = true;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
  }
  {
    SiteSpec spec;
    spec.max_ts_k = 1000000.0f;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
  }
  {
    SiteSpec spec;
    spec.prop_k = 0.5f;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
  }
}

// Case 11: Different epsilons among the three norms decline.
TEST(SharedKvHeadsMatchTest, MismatchedEpsilonsDecline) {
  {
    SiteSpec spec;
    spec.eps_k = 1e-5f;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
  }
  {
    SiteSpec spec;
    spec.eps_v = 1e-5f;
    BuiltSite s(spec);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
    ASSERT_NE(decline, nullptr);
  }
}

// Case 12: An intermediate with an external reader or marked as a subgraph
// output declines.
TEST(SharedKvHeadsMatchTest, EscapingIntermediateDeclines) {
  // External reader on slice output, q4, norm output, and inner layout tensor.
  for (int which = 0; which < 4; ++which) {
    SiteSpec spec;
    spec.layout_q = LayoutKind::kTwoReshapes;
    BuiltSite s(spec);
    LiteRtTensorT* target = nullptr;
    if (which == 0) target = s.slice_q_out;
    if (which == 1) target = s.q4;
    if (which == 2) target = s.norm_q_out;
    if (which == 3) target = s.layout_q_mid;
    ASSERT_NE(target, nullptr);
    s.g.AddConsumer(*target, {1});
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value())
        << "external reader case " << which;
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value())
        << "external reader from k case " << which;
  }

  // Intermediate marked as a subgraph output.
  for (int which = 0; which < 5; ++which) {
    SiteSpec spec;
    spec.layout_q = LayoutKind::kTwoReshapes;
    BuiltSite s(spec);
    LiteRtTensorT* target = nullptr;
    if (which == 0) target = s.slice_k_out;
    if (which == 1) target = s.q4;
    if (which == 2) target = s.k4;
    if (which == 3) target = s.norm_v_out;
    if (which == 4) target = s.layout_q_mid;
    ASSERT_NE(target, nullptr);
    s.g.MarkOutput(*target);
    const char* decline = nullptr;
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value())
        << "subgraph output case " << which;
    ASSERT_NE(decline, nullptr);
    EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_k), &decline).has_value())
        << "subgraph output from k case " << which;
  }
}

// Case 13: Only the query rope present (key side normalized but not rotated)
// declines.
TEST(SharedKvHeadsMatchTest, MissingKeyRopeDeclines) {
  SiteSpec spec;
  spec.omit_key_rope = true;
  BuiltSite s(spec);
  const char* decline = nullptr;
  EXPECT_FALSE(MatchSharedKvHeads(s.g.OpView(s.rope_q), &decline).has_value());
  ASSERT_NE(decline, nullptr);
}

// Case 14: q, k, v with several readers (and as subgraph outputs) still match.
TEST(SharedKvHeadsMatchTest, OutputsWithMultipleReadersMatch) {
  SiteSpec spec;
  BuiltSite s(spec);
  s.g.AddConsumer(*s.q, {1, spec.heads, 1, spec.depth});
  s.g.AddConsumer(*s.q, {1, spec.heads, 1, spec.depth});
  s.g.AddConsumer(*s.k, {1, spec.kv_heads, 1, spec.depth});
  s.g.AddConsumer(*s.k, {1, spec.kv_heads, 1, spec.depth});
  s.g.AddConsumer(*s.v, {1, spec.kv_heads, 1, spec.depth});
  s.g.AddConsumer(*s.v, {1, spec.kv_heads, 1, spec.depth});
  s.g.MarkOutput(*s.q);
  s.g.MarkOutput(*s.k);
  s.g.MarkOutput(*s.v);
  const auto from_q = MatchSharedKvHeads(s.g.OpView(s.rope_q));
  const auto from_k = MatchSharedKvHeads(s.g.OpView(s.rope_k));
  ASSERT_TRUE(from_q.has_value());
  ASSERT_TRUE(from_k.has_value());
  ExpectEqualSites(*from_q, *from_k);
}

struct ChainOp {
  bool transpose = false;
  std::vector<int32_t> dims;
  std::vector<int32_t> perm = {0, 2, 1, 3};
};

LiteRtTensorT& ApplyChain(GraphBuilder& g, LiteRtTensorT& in,
                          const std::vector<ChainOp>& chain) {
  LiteRtTensorT* cur = &in;
  for (const ChainOp& c : chain) {
    cur = c.transpose ? &g.AddTranspose(*cur, c.perm, c.dims)
                      : &g.AddReshape(*cur, c.dims);
  }
  return *cur;
}

struct CustomSpec {
  int32_t n = 1, H = 4, G = 2, D = 8;
  LiteRtElementType type = kLiteRtElementTypeFloat32;
  std::vector<int32_t> qkv_dims;
  int32_t extra_cols = 0;
  bool k_first = false;
  float k_w = 0.75f, v_w = 1.0f, q_w = 1.25f;
  float prop = 1.0f;
  bool key_slice_size_minus1 = false;
  std::vector<ChainOp> chain_q, chain_k, chain_v;
};

struct CustomSite {
  GraphBuilder g;
  LiteRtTensorT* qkv = nullptr;
  LiteRtTensorT* q = nullptr;
  LiteRtTensorT* k = nullptr;
  LiteRtTensorT* v = nullptr;
  LiteRtTensorT* norm_k_out = nullptr;
  LiteRtTensorT* norm_v_out = nullptr;
  LiteRtOpT* rope_q = nullptr;
  LiteRtOpT* rope_k = nullptr;

  explicit CustomSite(const CustomSpec& s) {
    const int32_t qw = s.H * s.D, kw = s.G * s.D;
    std::vector<int32_t> qkv_dims = s.qkv_dims;
    if (qkv_dims.empty()) qkv_dims = {1, s.n, qw + kw + s.extra_cols};
    qkv = &g.MakeInput("qkv", s.type, qkv_dims);
    auto& positions =
        g.MakeInput("positions", kLiteRtElementTypeInt32, {1, s.n});
    const size_t rank = qkv_dims.size();
    std::vector<int32_t> begin(rank, 0), size_q = qkv_dims, size_k = qkv_dims;
    std::vector<int32_t> out_q = qkv_dims, out_k = qkv_dims;
    std::vector<int32_t> begin_q = begin, begin_k = begin;
    begin_q[rank - 1] = s.k_first ? kw : 0;
    begin_k[rank - 1] = s.k_first ? 0 : qw;
    size_q[rank - 1] = qw;
    size_k[rank - 1] = s.key_slice_size_minus1 ? -1 : kw;
    out_q[rank - 1] = qw;
    out_k[rank - 1] = kw;
    auto& sq = g.AddSlice(*qkv, begin_q, size_q, out_q);
    auto& sk = g.AddSlice(*qkv, begin_k, size_k, out_k);
    auto& q4 = g.AddReshape(sq, {1, s.n, s.H, s.D});
    auto& k4 = g.AddReshape(sk, {1, s.n, s.G, s.D});
    const auto layout = [&](LiteRtTensorT& in, const std::vector<ChainOp>& c,
                            int32_t heads) -> LiteRtTensorT& {
      if (!c.empty()) return ApplyChain(g, in, c);
      if (s.n == 1) return g.AddReshape(in, {1, heads, 1, s.D});
      return g.AddTranspose(in, {0, 2, 1, 3}, {1, heads, s.n, s.D});
    };
    auto& nq = g.AddRmsNorm(q4, {1, s.n, s.H, s.D}, 1e-6f,
                            std::vector<float>(s.D, s.q_w));
    q = &g.AddRope(layout(nq, s.chain_q, s.H), positions, {1, s.H, s.n, s.D},
                   1.0f, 10000.0f, s.prop, &rope_q);
    norm_k_out = &g.AddRmsNorm(k4, {1, s.n, s.G, s.D}, 1e-6f,
                               std::vector<float>(s.D, s.k_w));
    k = &g.AddRope(layout(*norm_k_out, s.chain_k, s.G), positions,
                   {1, s.G, s.n, s.D}, 1.0f, 10000.0f, s.prop, &rope_k);
    norm_v_out = &g.AddRmsNorm(k4, {1, s.n, s.G, s.D}, 1e-6f,
                               std::vector<float>(s.D, s.v_w));
    v = &layout(*norm_v_out, s.chain_v, s.G);
  }
  CustomSite(const CustomSite&) = delete;
  CustomSite& operator=(const CustomSite&) = delete;

  std::pair<bool, bool> Match(std::optional<SharedKvHeads>* site = nullptr,
                              const char** decline_out = nullptr) {
    const char* dq = nullptr;
    const char* dk = nullptr;
    auto from_q = MatchSharedKvHeads(g.OpView(rope_q), &dq);
    auto from_k = MatchSharedKvHeads(g.OpView(rope_k), &dk);
    if (from_q.has_value() && from_k.has_value()) {
      ExpectEqualSites(*from_q, *from_k);
    }
    if (decline_out != nullptr) *decline_out = dq != nullptr ? dq : dk;
    if (site != nullptr) *site = from_q;
    return {from_q.has_value(), from_k.has_value()};
  }
};

// F1 regression: n == 1 layout chains containing a TRANSPOSE{0,2,1,3} where
// both swapped axes exceed 1 permute elements and must decline on Q, K, and V.
TEST(SharedKvHeadsMatchTest, N1ReorderingTransposeInQueryLayoutMustDecline) {
  CustomSpec s;
  s.chain_q = {{false, {1, 2, 2, 8}},
               {true, {1, 2, 2, 8}},
               {false, {1, 4, 1, 8}}};
  CustomSite site(s);
  const char* decline = nullptr;
  const auto m = site.Match(nullptr, &decline);
  EXPECT_FALSE(m.first);
  EXPECT_FALSE(m.second);
  ASSERT_NE(decline, nullptr);
}

TEST(SharedKvHeadsMatchTest, N1ReorderingTransposeInKeyLayoutMustDecline) {
  CustomSpec s;
  s.chain_k = {{false, {1, 2, 2, 4}},
               {true, {1, 2, 2, 4}},
               {false, {1, 2, 1, 8}}};
  CustomSite site(s);
  const char* decline = nullptr;
  const auto m = site.Match(nullptr, &decline);
  EXPECT_FALSE(m.first);
  EXPECT_FALSE(m.second);
  ASSERT_NE(decline, nullptr);
}

TEST(SharedKvHeadsMatchTest, N1ReorderingTransposeInValueLayoutMustDecline) {
  CustomSpec s;
  s.chain_v = {{false, {1, 2, 2, 4}},
               {true, {1, 2, 2, 4}},
               {false, {1, 2, 1, 8}}};
  CustomSite site(s);
  const char* decline = nullptr;
  const auto m = site.Match(nullptr, &decline);
  EXPECT_FALSE(m.first);
  EXPECT_FALSE(m.second);
  ASSERT_NE(decline, nullptr);
}

// F1 positive counterpart: n == 1 mixed RESHAPE + order-preserving
// TRANSPOSE{0,2,1,3} (one swapped axis is 1) still matches.
TEST(SharedKvHeadsMatchTest, N1OrderPreservingMixedLayoutMatches) {
  CustomSpec s;
  s.chain_q = {{true, {1, 4, 1, 8}}, {false, {1, 4, 8}}, {false, {1, 4, 1, 8}}};
  CustomSite site(s);
  const auto m = site.Match();
  EXPECT_TRUE(m.first && m.second);
}

// F4 regression: partial RoPE proportions agree with odml.rope's reference
// int(proportion * (D / 2)) pairs, and ambiguous proportions decline.
TEST(SharedKvHeadsMatchTest, PartialRotaryAgreesWithReferenceOrDeclines) {
  struct Case {
    int32_t D;
    float p;
    bool expect_match;
  };
  for (const Case c : {Case{512, 0.25f, true}, Case{8, 0.25f, true},
                       Case{8, 0.5f, true}, Case{6, 0.5f, true},
                       Case{16, 0.3f, true}, Case{8, 0.9f, true},
                       Case{8, 0.05f, true}, Case{8, 0.45f, false}}) {
    CustomSpec s;
    s.D = c.D;
    s.prop = c.p;
    s.H = 2;
    s.G = 1;
    CustomSite site(s);
    std::optional<SharedKvHeads> got;
    const char* decline = nullptr;
    const auto m = site.Match(&got, &decline);
    if (c.expect_match) {
      ASSERT_TRUE(m.first && m.second) << "D=" << c.D << " p=" << c.p;
      const int reference_pairs = static_cast<int>(c.p * (c.D / 2));
      EXPECT_EQ(got->rotary / 2, reference_pairs)
          << "D=" << c.D << " p=" << c.p;
    } else {
      EXPECT_FALSE(m.first) << "D=" << c.D << " p=" << c.p;
      EXPECT_FALSE(m.second) << "D=" << c.D << " p=" << c.p;
      ASSERT_NE(decline, nullptr);
    }
  }
}

// Additional strictness checks (odd/equal head counts, FP16/BF16, all-ones
// key scale, [K|Q] & wider projections, 4 vs 5 layout ops, key slice size -1).
TEST(SharedKvHeadsMatchTest, StrictnessEdgeCases) {
  for (LiteRtElementType type :
       {kLiteRtElementTypeFloat16, kLiteRtElementTypeBFloat16}) {
    CustomSpec s;
    s.type = type;
    CustomSite site(s);
    const auto m = site.Match();
    EXPECT_TRUE(m.first && m.second);
  }
  {
    CustomSpec s;
    s.n = 1;
    s.H = 5;
    s.G = 3;
    s.D = 6;
    s.k_w = 1.0f;
    CustomSite site(s);
    std::optional<SharedKvHeads> got;
    const auto m = site.Match(&got);
    ASSERT_TRUE(m.first && m.second);
    EXPECT_EQ(got->k.Get(), site.k);
    EXPECT_EQ(got->v.Get(), site.v);
  }
  {
    CustomSpec s;
    s.k_first = true;
    s.H = 2;
    s.G = 2;
    CustomSite site(s);
    const auto m = site.Match();
    EXPECT_FALSE(m.first);
    EXPECT_FALSE(m.second);
  }
  {
    CustomSpec s;
    s.key_slice_size_minus1 = true;
    CustomSite site(s);
    const auto m = site.Match();
    EXPECT_FALSE(m.first);
    EXPECT_FALSE(m.second);
  }
  {
    CustomSpec four;
    four.chain_q = {{false, {1, 4, 8}},
                    {false, {4, 8}},
                    {false, {1, 4, 8}},
                    {false, {1, 4, 1, 8}}};
    CustomSite ok(four);
    const auto m_ok = ok.Match();
    EXPECT_TRUE(m_ok.first && m_ok.second);

    CustomSpec five = four;
    five.chain_q.insert(five.chain_q.begin(), ChainOp{false, {32}});
    CustomSite too_long(five);
    const auto m_bad = too_long.Match();
    EXPECT_FALSE(m_bad.first);
    EXPECT_FALSE(m_bad.second);
  }
}

// F2 regression: SplitSharedKvHeadRopes drops both ropes when any member is
// omitted from selection or placed in another island, and keeps them intact
// when all members share one island.
TEST(SharedKvHeadsMatchTest, SplitSharedKvHeadRopesDropsIncompleteOrSplitSites) {
  SiteSpec spec;
  BuiltSite s(spec);
  const auto matched = MatchSharedKvHeads(s.g.OpView(s.rope_q));
  ASSERT_TRUE(matched.has_value());
  const litert::compiler::Subgraph graph(LrtGetCompilerContext(), s.g.sg);

  std::unordered_map<LiteRtOp, size_t> all_in_zero;
  for (LiteRtOp op : s.g.sg->Ops()) {
    all_in_zero[op] = 0;
  }
  EXPECT_TRUE(SplitSharedKvHeadRopes(graph, all_in_zero).empty());

  // Dropping one non-rope member (e.g. a SLICE) drops both ropes.
  {
    auto missing_slice = all_in_zero;
    missing_slice.erase(matched->members.front());
    const auto dropped = SplitSharedKvHeadRopes(graph, missing_slice);
    const std::unordered_set<LiteRtOp> drop_set(dropped.begin(), dropped.end());
    EXPECT_EQ(drop_set, (std::unordered_set<LiteRtOp>{s.rope_q, s.rope_k}));
  }

  // Splitting one member into another island drops both ropes.
  {
    auto split_island = all_in_zero;
    split_island[matched->members.back()] = 1;
    const auto dropped = SplitSharedKvHeadRopes(graph, split_island);
    const std::unordered_set<LiteRtOp> drop_set(dropped.begin(), dropped.end());
    EXPECT_EQ(drop_set, (std::unordered_set<LiteRtOp>{s.rope_q, s.rope_k}));
  }

  // Dropping rope_q (e.g. MAX_SELECTED_OPS) drops the remaining rope_k.
  {
    auto missing_q = all_in_zero;
    missing_q.erase(s.rope_q);
    const auto dropped = SplitSharedKvHeadRopes(graph, missing_q);
    EXPECT_EQ(dropped, (std::vector<LiteRtOp>{s.rope_k}));
  }
}

// F3 regression: SplitSharedKvHeadRopes drops both ropes when a v-only reader
// in the same island precedes the plugin anchor (the earlier of rope_q/rope_k).
TEST(SharedKvHeadsMatchTest, SplitSharedKvHeadRopesDropsEarlyValueReader) {
  GraphBuilder g;
  constexpr int32_t kH = 4, kG = 2, kD = 8;
  auto& qkv =
      g.MakeInput("qkv", kLiteRtElementTypeFloat32, {1, 1, (kH + kG) * kD});
  auto& pos = g.MakeInput("pos", kLiteRtElementTypeInt32, {1, 1});
  auto& sq = g.AddSlice(qkv, {0, 0, 0}, {1, 1, kH * kD}, {1, 1, kH * kD});
  auto& sk = g.AddSlice(qkv, {0, 0, kH * kD}, {1, 1, kG * kD}, {1, 1, kG * kD});
  auto& q4 = g.AddReshape(sq, {1, 1, kH, kD});
  auto& k4 = g.AddReshape(sk, {1, 1, kG, kD});

  // Build V and an early consumer of V BEFORE rope_q and rope_k.
  auto& nv =
      g.AddRmsNorm(k4, {1, 1, kG, kD}, 1e-6f, std::vector<float>(kD, 1.0f));
  auto& v = g.AddReshape(nv, {1, kG, 1, kD});
  auto& early_v_reader = g.AddConsumer(v, {1, kG, 1, kD});

  auto& nq =
      g.AddRmsNorm(q4, {1, 1, kH, kD}, 1e-6f, std::vector<float>(kD, 1.25f));
  auto& lq = g.AddReshape(nq, {1, kH, 1, kD});
  LiteRtOpT* rope_q = nullptr;
  g.AddRope(lq, pos, {1, kH, 1, kD}, 1.0f, 10000.0f, 1.0f, &rope_q);

  auto& nk =
      g.AddRmsNorm(k4, {1, 1, kG, kD}, 1e-6f, std::vector<float>(kD, 0.75f));
  auto& lk = g.AddReshape(nk, {1, kG, 1, kD});
  LiteRtOpT* rope_k = nullptr;
  g.AddRope(lk, pos, {1, kG, 1, kD}, 1.0f, 10000.0f, 1.0f, &rope_k);

  const litert::compiler::Subgraph graph(LrtGetCompilerContext(), g.sg);
  std::unordered_map<LiteRtOp, size_t> island_of;
  for (LiteRtOp op : g.sg->Ops()) {
    island_of[op] = 0;
  }

  // With the early v reader in the same island, both ropes are dropped.
  const auto dropped = SplitSharedKvHeadRopes(graph, island_of);
  const std::unordered_set<LiteRtOp> drop_set(dropped.begin(), dropped.end());
  EXPECT_EQ(drop_set, (std::unordered_set<LiteRtOp>{rope_q, rope_k}));

  // If that early reader is outside the island (v is a partition output), the
  // site stays intact.
  island_of.erase(&early_v_reader);
  EXPECT_TRUE(SplitSharedKvHeadRopes(graph, island_of).empty());
}

}  // namespace
}  // namespace litert::nvidia
