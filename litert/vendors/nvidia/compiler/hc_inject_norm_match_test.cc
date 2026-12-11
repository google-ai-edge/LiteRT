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

#include "litert/vendors/nvidia/compiler/hc_inject_norm_match.h"

#include <cstdint>
#include <cstring>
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

uint16_t FloatToHalfBits(float v) {
  // Exact conversion for simple test values like 0.5, 1.0, 1.5, 2.0.
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  const uint32_t mant = (bits >> 13) & 0x3ffu;
  if (v == 0.0f) return static_cast<uint16_t>(sign);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               mant);
}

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

  LiteRtTensorT& MakeHalfConst(const std::string& name,
                               std::vector<int32_t> dims,
                               const std::vector<float>& vals) {
    auto& t = MakeTensor(name, kLiteRtElementTypeFloat16, std::move(dims));
    std::vector<uint16_t> h(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) h[i] = FloatToHalfBits(vals[i]);
    std::vector<uint8_t> bytes(h.size() * sizeof(uint16_t));
    std::memcpy(bytes.data(), h.data(), bytes.size());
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

  LiteRtTensorT& AddReshape(LiteRtTensorT& in, std::vector<int32_t> dims) {
    auto& shape = MakeInt32Const(NextName("shape"), dims);
    auto& out = MakeTensor(NextName("resh"),
                           in.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&shape, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  }

  LiteRtTensorT& AddLogistic(LiteRtTensorT& in, std::vector<int32_t> dims) {
    auto& out = MakeTensor(NextName("sig"),
                           in.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflLogistic);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  }

  LiteRtTensorT& AddCast(LiteRtTensorT& in, LiteRtElementType dst_type,
                         std::vector<int32_t> dims) {
    auto& out = MakeTensor(NextName("cast"), dst_type, std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflCast);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  }

  LiteRtTensorT& AddMul(
      LiteRtTensorT& a, LiteRtTensorT& b, std::vector<int32_t> dims,
      tflite::ActivationFunctionType act = tflite::ActivationFunctionType_NONE,
      LiteRtOpT** op_out = nullptr) {
    auto& out = MakeTensor(NextName("mul"),
                           a.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflMul);
    litert::internal::AttachInput(&a, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachOutput(&out, op);
    tflite::MulOptionsT opts;
    opts.fused_activation_function = act;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddAdd(
      LiteRtTensorT& a, LiteRtTensorT& b, std::vector<int32_t> dims,
      tflite::ActivationFunctionType act = tflite::ActivationFunctionType_NONE,
      LiteRtOpT** op_out = nullptr) {
    auto& out = MakeTensor(NextName("add"),
                           a.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflAdd);
    litert::internal::AttachInput(&a, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachOutput(&out, op);
    tflite::AddOptionsT opts;
    opts.fused_activation_function = act;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddSlice(LiteRtTensorT& in, const std::vector<int32_t>& begin,
                          const std::vector<int32_t>& size,
                          std::vector<int32_t> out_dims) {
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
    return out;
  }

  LiteRtTensorT& AddStridedSlice(LiteRtTensorT& in,
                                 const std::vector<int32_t>& begin,
                                 const std::vector<int32_t>& end,
                                 const std::vector<int32_t>& strides,
                                 std::vector<int32_t> out_dims,
                                 int32_t begin_mask = 0, int32_t end_mask = 0,
                                 int32_t shrink_mask = 0) {
    auto& b = MakeInt32Const(NextName("ss_b"), begin);
    auto& e = MakeInt32Const(NextName("ss_e"), end);
    auto& st = MakeInt32Const(NextName("ss_s"), strides);
    auto& out = MakeTensor(NextName("sslice"),
                           in.Type().second.ranked_tensor_type.element_type,
                           std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflStridedSlice);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachInput(&e, op);
    litert::internal::AttachInput(&st, op);
    litert::internal::AttachOutput(&out, op);
    tflite::StridedSliceOptionsT opts;
    opts.begin_mask = begin_mask;
    opts.end_mask = end_mask;
    opts.shrink_axis_mask = shrink_mask;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    return out;
  }

  LiteRtTensorT& AddRmsNorm(LiteRtTensorT& x, std::vector<int32_t> dims,
                            float eps, const std::vector<float>& w_vals,
                            bool include_weight = true) {
    auto& out = MakeTensor(NextName("rmsnorm"),
                           x.Type().second.ranked_tensor_type.element_type,
                           std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    litert::internal::AttachInput(&x, op);
    if (include_weight) {
      auto& w = MakeFloatConst(NextName("rn_w"),
                               {static_cast<int32_t>(w_vals.size())}, w_vals);
      litert::internal::AttachInput(&w, op);
    }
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

  std::unordered_map<LiteRtOp, size_t> BuildOrder() const {
    std::unordered_map<LiteRtOp, size_t> order;
    const auto& ops = sg->Ops();
    for (size_t i = 0; i < ops.size(); ++i) {
      order[ops[i]] = i;
    }
    return order;
  }

  std::vector<HcInjectNormMatch> Match(
      const std::unordered_set<LiteRtOp>& excluded = {},
      const std::unordered_set<LiteRtTensor>& graph_outputs = {}) const {
    const litert::compiler::Subgraph view(LrtGetCompilerContext(), sg);
    return FindHcInjectNormMatches(view, BuildOrder(), excluded, graph_outputs);
  }
};

TEST(HcInjectNormMatchTest, MatchesAttentionInjectWithSliceAndGroupedNorm) {
  GraphBuilder g;
  constexpr int32_t kStreams = 4;
  constexpr int32_t kWidth = 64;
  constexpr int32_t kStride = 68;
  constexpr int32_t kOffset = 64;

  auto& h_in =
      g.MakeTensor("h_in", kLiteRtElementTypeFloat32, {1, 1, kStreams, kWidth});
  auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, kWidth});
  auto& down_inj =
      g.MakeTensor("down_inj", kLiteRtElementTypeFloat32, {1, 1, kStride});
  // Another consumer of `down_inj` (like the SiLU branch) stays untouched.
  g.AddConsumer(down_inj, {1, 1, kStride});

  auto& l_slice =
      g.AddSlice(down_inj, {0, 0, kOffset}, {1, 1, kStreams}, {1, 1, kStreams});
  auto& sig = g.AddLogistic(l_slice, {1, 1, kStreams});
  auto& two = g.MakeFloatConst("two", {1}, {2.0f});
  auto& gate = g.AddMul(sig, two, {1, 1, kStreams});
  auto& gate_r = g.AddReshape(gate, {1, 1, kStreams, 1});
  auto& sub_r = g.AddReshape(sub, {1, 1, 1, kWidth});
  auto& inj = g.AddMul(sub_r, gate_r, {1, 1, kStreams, kWidth});
  auto& h_out = g.AddAdd(h_in, inj, {1, 1, kStreams, kWidth});

  auto& rn = g.AddRmsNorm(h_out, {1, 1, kStreams, kWidth}, 1e-5f,
                          std::vector<float>(kWidth, 1.0f));
  auto& rn_flat = g.AddReshape(rn, {1, 1, kStreams * kWidth});
  auto& scale = g.MakeFloatConst("scale", {kStreams * kWidth},
                                 std::vector<float>(kStreams * kWidth, 1.25f));
  LiteRtOpT* scale_mul_op = nullptr;
  auto& z = g.AddMul(rn_flat, scale, {1, 1, kStreams * kWidth},
                     tflite::ActivationFunctionType_NONE, &scale_mul_op);

  // Both H' (next inject) and Z (down||inject + mixer gate) have external uses.
  g.AddConsumer(h_out, {1, 1, kStreams, kWidth});
  g.AddConsumer(z, {1, 1, kStreams * kWidth});
  g.AddConsumer(z, {1, 1, kStreams * kWidth});

  const auto matches = g.Match();
  ASSERT_EQ(matches.size(), 1u);
  const HcInjectNormMatch& m = matches[0];
  EXPECT_EQ(m.kind, HcInjectNormKind::kSub);
  EXPECT_TRUE(m.has_norm);
  EXPECT_EQ(m.rows, 1);
  EXPECT_EQ(m.streams, kStreams);
  EXPECT_EQ(m.width, kWidth);
  EXPECT_EQ(m.logits_stride, kStride);
  EXPECT_EQ(m.logits_offset, kOffset);
  EXPECT_FLOAT_EQ(m.eps, 1e-5f);
  EXPECT_EQ(m.streams_in, &h_in);
  EXPECT_EQ(m.sub, &sub);
  EXPECT_EQ(m.shared, nullptr);
  EXPECT_EQ(m.gate_logit, nullptr);
  EXPECT_EQ(m.inject_logits, &down_inj);
  EXPECT_EQ(m.scale, &scale);
  ASSERT_EQ(m.streams_out_views.size(), 1u);
  EXPECT_EQ(m.streams_out_views[0], &h_out);
  EXPECT_EQ(m.normed_out, &z);
  EXPECT_EQ(m.anchor, scale_mul_op);
  // slice + logistic + mul2 + resh_g + resh_s + inj_mul + add + rmsnorm +
  // resh_flat + scale_mul = 10 ops.
  EXPECT_EQ(m.members.size(), 10u);
}

TEST(HcInjectNormMatchTest, MatchesMoeSharedGateWithStridedSliceAndCast) {
  GraphBuilder g;
  constexpr int32_t kRows = 8;
  constexpr int32_t kStreams = 4;
  constexpr int32_t kWidth = 32;
  constexpr int32_t kStride = 36;
  constexpr int32_t kOffset = 32;

  auto& h_in = g.MakeTensor("h_in", kLiteRtElementTypeFloat32,
                            {1, kRows, kStreams, kWidth});
  auto& experts =
      g.MakeTensor("experts", kLiteRtElementTypeFloat32, {1, kRows, kWidth});
  auto& shared =
      g.MakeTensor("shared", kLiteRtElementTypeFloat32, {1, kRows, kWidth});
  auto& gate_logit_raw =
      g.MakeTensor("gate_logit", kLiteRtElementTypeFloat32, {1, kRows, 1});
  auto& down_inj =
      g.MakeTensor("down_inj", kLiteRtElementTypeFloat32, {1, kRows, kStride});

  // MoE shared-expert gate with explicit float->float CAST and commuted ops.
  auto& gate_cast =
      g.AddCast(gate_logit_raw, kLiteRtElementTypeFloat16, {1, kRows, 1});
  auto& gate_sig = g.AddLogistic(gate_cast, {1, kRows, 1});
  auto& gated_shared = g.AddMul(shared, gate_sig, {1, kRows, kWidth});
  auto& sub = g.AddAdd(gated_shared, experts, {1, kRows, kWidth});

  // Inject logits via STRIDED_SLICE with begin_mask/end_mask on leading axes.
  auto& l_slice =
      g.AddStridedSlice(down_inj, {0, 0, kOffset}, {0, 0, kStride}, {1, 1, 1},
                        {1, kRows, kStreams}, /*begin_mask=*/3, /*end_mask=*/3);
  auto& sig = g.AddLogistic(l_slice, {1, kRows, kStreams});
  // Rank-0 scalar 2.0f constant, commuted to input 0.
  auto& two = g.MakeFloatConst("two_0d", {}, {2.0f});
  auto& gate = g.AddMul(two, sig, {1, kRows, kStreams});
  auto& gate_r = g.AddReshape(gate, {1, kRows, kStreams, 1});
  auto& sub_r = g.AddReshape(sub, {1, kRows, 1, kWidth});
  auto& inj = g.AddMul(gate_r, sub_r, {1, kRows, kStreams, kWidth});
  auto& h_out = g.AddAdd(inj, h_in, {1, kRows, kStreams, kWidth});

  // Grouped RMSNorm with FP16 [streams, width] scale.
  auto& rn = g.AddRmsNorm(h_out, {1, kRows, kStreams, kWidth}, 1e-6f,
                          std::vector<float>(kWidth, 1.0f));
  auto& scale = g.MakeHalfConst("scale_fp16", {kStreams, kWidth},
                                std::vector<float>(kStreams * kWidth, 1.5f));
  auto& z = g.AddMul(scale, rn, {1, kRows, kStreams, kWidth});

  g.AddConsumer(h_out, {1, kRows, kStreams, kWidth});
  g.AddConsumer(z, {1, kRows, kStreams, kWidth});

  const auto matches = g.Match();
  ASSERT_EQ(matches.size(), 1u);
  const HcInjectNormMatch& m = matches[0];
  EXPECT_EQ(m.kind, HcInjectNormKind::kMoe);
  EXPECT_TRUE(m.has_norm);
  EXPECT_EQ(m.rows, kRows);
  EXPECT_EQ(m.streams, kStreams);
  EXPECT_EQ(m.width, kWidth);
  EXPECT_EQ(m.logits_stride, kStride);
  EXPECT_EQ(m.logits_offset, kOffset);
  EXPECT_EQ(m.streams_in, &h_in);
  EXPECT_EQ(m.sub, &experts);
  EXPECT_EQ(m.shared, &shared);
  EXPECT_EQ(m.gate_logit, &gate_logit_raw);
  EXPECT_EQ(m.inject_logits, &down_inj);
  EXPECT_EQ(m.scale, &scale);
  ASSERT_EQ(m.streams_out_views.size(), 1u);
  EXPECT_EQ(m.streams_out_views[0], &h_out);
  EXPECT_EQ(m.normed_out, &z);
  // cast + gate_sig + gated_shared + sub_add + sslice + sig + mul2 + resh_g +
  // resh_s + inj_mul + h_add + rmsnorm + scale_mul = 13 ops.
  EXPECT_EQ(m.members.size(), 13u);
}

TEST(HcInjectNormMatchTest, StandaloneNormMatchesGroupedAndSkipsHeadNorms) {
  GraphBuilder g;
  // Layer 0 grouped norm (streams=4, per-stream scale): MUST match.
  auto& h0 = g.MakeTensor("h0", kLiteRtElementTypeFloat32, {1, 1, 256});
  auto& h0_r = g.AddReshape(h0, {1, 1, 4, 64});
  auto& rn0 =
      g.AddRmsNorm(h0_r, {1, 1, 4, 64}, 1e-6f, std::vector<float>(64, 1.0f));
  auto& rn0_flat = g.AddReshape(rn0, {1, 1, 256});
  auto& sc0 = g.MakeFloatConst("sc0", {256}, std::vector<float>(256, 1.0f));
  auto& z0 = g.AddMul(rn0_flat, sc0, {1, 1, 256});
  g.AddConsumer(z0, {1, 1, 256});

  // Q/K head norm (streams=4, NO outer per-stream scale): MUST NOT match.
  auto& q = g.MakeTensor("q", kLiteRtElementTypeFloat32, {1, 1, 4, 64});
  auto& q_norm =
      g.AddRmsNorm(q, {1, 1, 4, 64}, 1e-6f, std::vector<float>(64, 1.0f));
  g.AddConsumer(q_norm, {1, 1, 4, 64});

  // Q/K head norm followed by scalar attention scale: MUST NOT match.
  auto& k = g.MakeTensor("k", kLiteRtElementTypeFloat32, {1, 1, 4, 64});
  auto& k_norm =
      g.AddRmsNorm(k, {1, 1, 4, 64}, 1e-6f, std::vector<float>(64, 1.0f));
  auto& inv_sqrt_d = g.MakeFloatConst("inv_sqrt_d", {1}, {0.125f});
  auto& k_scaled = g.AddMul(k_norm, inv_sqrt_d, {1, 1, 4, 64});
  g.AddConsumer(k_scaled, {1, 1, 4, 64});

  // Single-stream norm (streams=1) with scale: MUST NOT match standalone.
  auto& s1 = g.MakeTensor("s1", kLiteRtElementTypeFloat32, {1, 1, 1, 64});
  auto& s1_rn =
      g.AddRmsNorm(s1, {1, 1, 1, 64}, 1e-6f, std::vector<float>(64, 1.0f));
  auto& s1_sc = g.MakeFloatConst("s1_sc", {64}, std::vector<float>(64, 1.0f));
  auto& s1_out = g.AddMul(s1_rn, s1_sc, {1, 1, 1, 64});
  g.AddConsumer(s1_out, {1, 1, 1, 64});

  const auto matches = g.Match();
  ASSERT_EQ(matches.size(), 1u);
  EXPECT_EQ(matches[0].kind, HcInjectNormKind::kNone);
  EXPECT_TRUE(matches[0].has_norm);
  EXPECT_EQ(matches[0].streams, 4);
  EXPECT_EQ(matches[0].width, 64);
  EXPECT_EQ(matches[0].streams_in, &h0);
  EXPECT_EQ(matches[0].scale, &sc0);
  EXPECT_EQ(matches[0].normed_out, &z0);
  EXPECT_TRUE(matches[0].streams_out_views.empty());
  EXPECT_EQ(matches[0].members.size(), 4u);
}

TEST(HcInjectNormMatchTest, ChainsMultiLayerAndHandlesSharedBridgeReshape) {
  GraphBuilder g;
  constexpr int32_t kStreams = 4;
  constexpr int32_t kWidth = 32;
  auto& h0 =
      g.MakeTensor("h0", kLiteRtElementTypeFloat32, {1, 1, kStreams * kWidth});

  // Match 0: standalone grouped norm.
  auto& h0_g = g.AddReshape(h0, {1, 1, kStreams, kWidth});
  auto& rn0 = g.AddRmsNorm(h0_g, {1, 1, kStreams, kWidth}, 1e-6f,
                           std::vector<float>(kWidth, 1.0f));
  auto& rn0_f = g.AddReshape(rn0, {1, 1, kStreams * kWidth});
  auto& sc0 = g.MakeFloatConst("sc0", {kStreams * kWidth},
                               std::vector<float>(kStreams * kWidth, 1.0f));
  auto& z0 = g.AddMul(rn0_f, sc0, {1, 1, kStreams * kWidth});
  g.AddConsumer(z0, {1, 1, kStreams * kWidth});

  // Match 1: attn inject + norm, with a SHARED bridge reshape between ADD and
  // rms_norm that also feeds the next inject's ADD!
  auto& sub1 = g.MakeTensor("sub1", kLiteRtElementTypeFloat32, {1, 1, kWidth});
  auto& l1 = g.MakeTensor("l1", kLiteRtElementTypeFloat32, {1, 1, kStreams});
  auto& sig1 = g.AddLogistic(l1, {1, 1, kStreams});
  auto& two1 = g.MakeFloatConst("two1", {1}, {2.0f});
  auto& g1 = g.AddMul(sig1, two1, {1, 1, kStreams});
  auto& g1_r = g.AddReshape(g1, {1, 1, kStreams, 1});
  auto& s1_r = g.AddReshape(sub1, {1, 1, 1, kWidth});
  auto& inj1 = g.AddMul(s1_r, g1_r, {1, 1, kStreams, kWidth});
  auto& h0_for_add = g.AddReshape(h0, {1, 1, kStreams, kWidth});
  auto& h1_raw = g.AddAdd(h0_for_add, inj1, {1, 1, kStreams, kWidth});
  auto& h1_flat = g.AddReshape(h1_raw, {1, 1, kStreams * kWidth});
  auto& h1_for_rn = g.AddReshape(h1_flat, {1, 1, kStreams, kWidth});
  auto& rn1 = g.AddRmsNorm(h1_for_rn, {1, 1, kStreams, kWidth}, 1e-6f,
                           std::vector<float>(kWidth, 1.0f));
  auto& rn1_f = g.AddReshape(rn1, {1, 1, kStreams * kWidth});
  auto& sc1 = g.MakeFloatConst("sc1", {kStreams * kWidth},
                               std::vector<float>(kStreams * kWidth, 1.0f));
  auto& z1 = g.AddMul(rn1_f, sc1, {1, 1, kStreams * kWidth});
  g.AddConsumer(z1, {1, 1, kStreams * kWidth});

  // Match 2: final standalone inject-only (reads h1_flat, no following norm).
  auto& sub2 = g.MakeTensor("sub2", kLiteRtElementTypeFloat32, {1, 1, kWidth});
  auto& l2 = g.MakeTensor("l2", kLiteRtElementTypeFloat32, {1, 1, kStreams});
  auto& sig2 = g.AddLogistic(l2, {1, 1, kStreams});
  auto& two2 = g.MakeFloatConst("two2", {1}, {2.0f});
  auto& g2 = g.AddMul(sig2, two2, {1, 1, kStreams});
  auto& g2_r = g.AddReshape(g2, {1, 1, kStreams, 1});
  auto& s2_r = g.AddReshape(sub2, {1, 1, 1, kWidth});
  auto& inj2 = g.AddMul(s2_r, g2_r, {1, 1, kStreams, kWidth});
  auto& h1_for_add2 = g.AddReshape(h1_flat, {1, 1, kStreams, kWidth});
  auto& h2 = g.AddAdd(h1_for_add2, inj2, {1, 1, kStreams, kWidth});

  const auto matches = g.Match({}, /*graph_outputs=*/{&h2});
  ASSERT_EQ(matches.size(), 3u);
  EXPECT_EQ(matches[0].kind, HcInjectNormKind::kNone);
  EXPECT_TRUE(matches[0].has_norm);

  EXPECT_EQ(matches[1].kind, HcInjectNormKind::kSub);
  EXPECT_TRUE(matches[1].has_norm);
  EXPECT_EQ(matches[1].streams_in, &h0);
  ASSERT_EQ(matches[1].streams_out_views.size(), 1u);
  EXPECT_EQ(matches[1].streams_out_views[0], &h1_flat);

  EXPECT_EQ(matches[2].kind, HcInjectNormKind::kSub);
  EXPECT_FALSE(matches[2].has_norm);
  EXPECT_EQ(matches[2].streams_in, &h1_flat);
  ASSERT_EQ(matches[2].streams_out_views.size(), 1u);
  EXPECT_EQ(matches[2].streams_out_views[0], &h2);
}

TEST(HcInjectNormMatchTest, RejectsExactnessOrderingAndOptionViolations) {
  // 1. Non-1.0f FP32 weight inside odml.rms_norm: norm must NOT match, while
  //    the preceding inject still matches cleanly as inject-only.
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 4, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& l = g.MakeTensor("l", kLiteRtElementTypeFloat32, {1, 1, 4});
    auto& sig = g.AddLogistic(l, {1, 1, 4});
    auto& two = g.MakeFloatConst("two", {1}, {2.0f});
    auto& gate = g.AddReshape(g.AddMul(sig, two, {1, 1, 4}), {1, 1, 4, 1});
    auto& inj = g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 4, 32});
    auto& h_out = g.AddAdd(h, inj, {1, 1, 4, 32});
    std::vector<float> bad_w(32, 1.0f);
    bad_w[7] = 1.01f;
    auto& rn = g.AddRmsNorm(h_out, {1, 1, 4, 32}, 1e-6f, bad_w);
    g.AddConsumer(rn, {1, 1, 4, 32});
    const auto matches = g.Match();
    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0].kind, HcInjectNormKind::kSub);
    EXPECT_FALSE(matches[0].has_norm);
  }

  // 2. Inject multiplier != 2.0f: rejected.
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 4, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& l = g.MakeTensor("l", kLiteRtElementTypeFloat32, {1, 1, 4});
    auto& sig = g.AddLogistic(l, {1, 1, 4});
    auto& bad = g.MakeFloatConst("not_two", {1}, {1.5f});
    auto& gate = g.AddReshape(g.AddMul(sig, bad, {1, 1, 4}), {1, 1, 4, 1});
    auto& inj = g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 4, 32});
    auto& h_out = g.AddAdd(h, inj, {1, 1, 4, 32});
    g.AddConsumer(h_out, {1, 1, 4, 32});
    EXPECT_TRUE(g.Match().empty());
  }

  // 3. Fused RELU activation on ADD: rejected.
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 4, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& l = g.MakeTensor("l", kLiteRtElementTypeFloat32, {1, 1, 4});
    auto& sig = g.AddLogistic(l, {1, 1, 4});
    auto& two = g.MakeFloatConst("two", {1}, {2.0f});
    auto& gate = g.AddReshape(g.AddMul(sig, two, {1, 1, 4}), {1, 1, 4, 1});
    auto& inj = g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 4, 32});
    auto& h_out =
        g.AddAdd(h, inj, {1, 1, 4, 32}, tflite::ActivationFunctionType_RELU);
    g.AddConsumer(h_out, {1, 1, 4, 32});
    EXPECT_TRUE(g.Match().empty());
  }

  // 4. External consumer of H' ordered BEFORE the norm anchor: must NOT fuse
  //    inject+norm (falls back cleanly to separate norm-only + inject-only).
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 4, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& l = g.MakeTensor("l", kLiteRtElementTypeFloat32, {1, 1, 4});
    auto& sig = g.AddLogistic(l, {1, 1, 4});
    auto& two = g.MakeFloatConst("two", {1}, {2.0f});
    auto& gate = g.AddReshape(g.AddMul(sig, two, {1, 1, 4}), {1, 1, 4, 1});
    auto& inj = g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 4, 32});
    auto& h_out = g.AddAdd(h, inj, {1, 1, 4, 32});
    // Early external consumer emitted BEFORE rms_norm / scale_mul!
    g.AddConsumer(h_out, {1, 1, 4, 32});
    auto& rn =
        g.AddRmsNorm(h_out, {1, 1, 4, 32}, 1e-6f, std::vector<float>(32, 1.0f));
    auto& sc = g.MakeFloatConst("sc", {4, 32}, std::vector<float>(128, 1.0f));
    auto& z = g.AddMul(rn, sc, {1, 1, 4, 32});
    g.AddConsumer(z, {1, 1, 4, 32});
    const auto matches = g.Match();
    ASSERT_EQ(matches.size(), 2u);
    EXPECT_EQ(matches[0].kind, HcInjectNormKind::kNone);
    EXPECT_TRUE(matches[0].has_norm);
    EXPECT_EQ(matches[1].kind, HcInjectNormKind::kSub);
    EXPECT_FALSE(matches[1].has_norm);
  }

  // 5. External consumer of intermediate `inj`: rejected.
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 4, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& l = g.MakeTensor("l", kLiteRtElementTypeFloat32, {1, 1, 4});
    auto& sig = g.AddLogistic(l, {1, 1, 4});
    auto& two = g.MakeFloatConst("two", {1}, {2.0f});
    auto& gate = g.AddReshape(g.AddMul(sig, two, {1, 1, 4}), {1, 1, 4, 1});
    auto& inj = g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 4, 32});
    auto& h_out = g.AddAdd(h, inj, {1, 1, 4, 32});
    g.AddConsumer(inj, {1, 1, 4, 32});
    g.AddConsumer(h_out, {1, 1, 4, 32});
    EXPECT_TRUE(g.Match().empty());
  }

  // 6. Non-unit stride STRIDED_SLICE on inject_logits: slice NOT absorbed,
  //    match still succeeds reading the slice output directly.
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 4, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& wide = g.MakeTensor("wide", kLiteRtElementTypeFloat32, {1, 1, 16});
    auto& l =
        g.AddStridedSlice(wide, {0, 0, 0}, {1, 1, 8}, {1, 1, 2}, {1, 1, 4});
    auto& sig = g.AddLogistic(l, {1, 1, 4});
    auto& two = g.MakeFloatConst("two", {1}, {2.0f});
    auto& gate = g.AddReshape(g.AddMul(sig, two, {1, 1, 4}), {1, 1, 4, 1});
    auto& inj = g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 4, 32});
    auto& h_out = g.AddAdd(h, inj, {1, 1, 4, 32});
    g.AddConsumer(h_out, {1, 1, 4, 32});
    const auto matches = g.Match();
    ASSERT_EQ(matches.size(), 1u);
    EXPECT_EQ(matches[0].inject_logits, &l);
    EXPECT_EQ(matches[0].logits_stride, 4);
    EXPECT_EQ(matches[0].logits_offset, 0);
  }

  // 7. Streams > 8 and excluded ops are rejected.
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 16, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& l = g.MakeTensor("l", kLiteRtElementTypeFloat32, {1, 1, 16});
    auto& sig = g.AddLogistic(l, {1, 1, 16});
    auto& two = g.MakeFloatConst("two", {1}, {2.0f});
    auto& gate = g.AddReshape(g.AddMul(sig, two, {1, 1, 16}), {1, 1, 16, 1});
    auto& inj =
        g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 16, 32});
    auto& h_out = g.AddAdd(h, inj, {1, 1, 16, 32});
    g.AddConsumer(h_out, {1, 1, 16, 32});
    EXPECT_TRUE(g.Match().empty());
  }
  {
    GraphBuilder g;
    auto& h = g.MakeTensor("h", kLiteRtElementTypeFloat32, {1, 1, 4, 32});
    auto& sub = g.MakeTensor("sub", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& l = g.MakeTensor("l", kLiteRtElementTypeFloat32, {1, 1, 4});
    auto& sig = g.AddLogistic(l, {1, 1, 4});
    auto& two = g.MakeFloatConst("two", {1}, {2.0f});
    auto& gate = g.AddReshape(g.AddMul(sig, two, {1, 1, 4}), {1, 1, 4, 1});
    auto& inj = g.AddMul(g.AddReshape(sub, {1, 1, 1, 32}), gate, {1, 1, 4, 32});
    LiteRtOpT* add_op = nullptr;
    auto& h_out = g.AddAdd(h, inj, {1, 1, 4, 32},
                           tflite::ActivationFunctionType_NONE, &add_op);
    g.AddConsumer(h_out, {1, 1, 4, 32});
    EXPECT_TRUE(g.Match(/*excluded=*/{add_op}).empty());
  }
}

}  // namespace
}  // namespace litert::nvidia
