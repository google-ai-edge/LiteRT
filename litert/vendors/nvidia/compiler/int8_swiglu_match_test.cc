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

#include "litert/vendors/nvidia/compiler/int8_swiglu_match.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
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

constexpr int32_t kGateSize = 32;
constexpr int32_t kInputSize = 64;

struct GraphBuilder {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  int id = 0;

  GraphBuilder() : sg(&model.EmplaceSubgraph()) {}

  std::string Next(const std::string& p) {
    return p + "_" + std::to_string(id++);
  }

  LiteRtTensorT& MakeTensor(const std::string& name, LiteRtElementType type,
                            std::vector<int32_t> dims) {
    auto& t = sg->EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, std::move(dims)));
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

  LiteRtTensorT& MakeInt8Weights(const std::string& name, int32_t rows,
                                 int32_t cols) {
    auto& t = MakeTensor(name, kLiteRtElementTypeInt8, {rows, cols});
    std::vector<uint8_t> bytes(static_cast<size_t>(rows) * cols, 1u);
    SetWeightsFromOwnedBuffer(
        t.Weights(),
        litert::OwningBufferRef<uint8_t>(
            static_cast<const uint8_t*>(bytes.data()), bytes.size()));
    std::vector<float> scales(rows, 0.01f);
    std::vector<int64_t> zps(rows, 0);
    t.SetQarams(MakePerChannelQuantization(scales, zps, 0, t));
    return t;
  }

  LiteRtTensorT& AddFullyConnected(
      LiteRtTensorT& in, LiteRtTensorT& weights, std::vector<int32_t> out_dims,
      LiteRtTensorT* bias = nullptr,
      tflite::ActivationFunctionType act = tflite::ActivationFunctionType_NONE,
      LiteRtOpT** op_out = nullptr) {
    auto& out =
        MakeTensor(Next("fc"), kLiteRtElementTypeFloat32, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&weights, op);
    if (bias != nullptr) {
      litert::internal::AttachInput(bias, op);
    }
    litert::internal::AttachOutput(&out, op);
    tflite::FullyConnectedOptionsT opts;
    opts.fused_activation_function = act;
    opts.keep_num_dims = true;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddSwigluComposite(LiteRtTensorT& in,
                                    std::vector<int32_t> out_dims,
                                    int32_t gate_size,
                                    std::optional<std::string> activation,
                                    LiteRtOpT** op_out = nullptr) {
    auto& out = MakeTensor(Next("swiglu"), kLiteRtElementTypeFloat32,
                           std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachOutput(&out, op);
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("gate_size", gate_size);
      if (activation.has_value()) {
        fbb.String("activation", *activation);
      }
    });
    fbb.Finish();
    tflite::StableHLOCompositeOptionsT opts;
    opts.name = "odml.swiglu";
    opts.decomposition_subgraph_index = -1;
    opts.composite_attributes = fbb.GetBuffer();
    tflite::BuiltinOptions2Union u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions2(op, std::move(u));
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddSlice(LiteRtTensorT& in, const std::vector<int32_t>& begin,
                          const std::vector<int32_t>& size,
                          std::vector<int32_t> out_dims,
                          LiteRtOpT** op_out = nullptr) {
    auto& b = MakeInt32Const(Next("b"), begin);
    auto& s = MakeInt32Const(Next("s"), size);
    auto& out =
        MakeTensor(Next("sl"), kLiteRtElementTypeFloat32, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSlice);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachInput(&s, op);
    litert::internal::AttachOutput(&out, op);
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddLogistic(LiteRtTensorT& in, std::vector<int32_t> dims,
                             LiteRtOpT** op_out = nullptr) {
    auto& out =
        MakeTensor(Next("sig"), kLiteRtElementTypeFloat32, std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflLogistic);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachOutput(&out, op);
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  LiteRtTensorT& AddMul(
      LiteRtTensorT& a, LiteRtTensorT& b, std::vector<int32_t> dims,
      tflite::ActivationFunctionType act = tflite::ActivationFunctionType_NONE,
      LiteRtOpT** op_out = nullptr) {
    auto& out =
        MakeTensor(Next("mul"), kLiteRtElementTypeFloat32, std::move(dims));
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

  LiteRtTensorT& AddReshape(LiteRtTensorT& in, std::vector<int32_t> dims) {
    auto& sh = MakeInt32Const(Next("sh"), dims);
    auto& out =
        MakeTensor(Next("resh"), kLiteRtElementTypeFloat32, std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&sh, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  }

  std::optional<SiluSwigluSite> Match(
      LiteRtOpT* fc, const std::unordered_set<LiteRtTensor>& graph_outputs = {},
      const char** decline = nullptr) {
    return MatchSiluSwiglu(litert::compiler::Op(LrtGetCompilerContext(), fc),
                           graph_outputs, decline);
  }
};

struct OpsHandles {
  LiteRtOpT* fc = nullptr;
  LiteRtTensorT* y = nullptr;
  LiteRtOpT* g_slice = nullptr;
  LiteRtOpT* u_slice = nullptr;
  LiteRtTensorT* g = nullptr;
  LiteRtTensorT* u = nullptr;
  LiteRtOpT* logistic = nullptr;
  LiteRtTensorT* sig_g = nullptr;
  LiteRtOpT* silu_mul = nullptr;
  LiteRtTensorT* silu_g = nullptr;
  LiteRtOpT* prod_mul = nullptr;
  LiteRtTensorT* out = nullptr;
};

OpsHandles BuildDecomposedSwiglu(
    GraphBuilder& g, bool swap_mul1 = false, bool swap_mul2 = false,
    int32_t g_count = kGateSize,
    tflite::ActivationFunctionType act1 = tflite::ActivationFunctionType_NONE,
    tflite::ActivationFunctionType act2 = tflite::ActivationFunctionType_NONE) {
  OpsHandles h;
  auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
  auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
  h.y = &g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, nullptr,
                             tflite::ActivationFunctionType_NONE, &h.fc);
  h.g = &g.AddSlice(*h.y, {0, 0, 0}, {1, 1, g_count}, {1, 1, g_count},
                    &h.g_slice);
  h.u = &g.AddSlice(*h.y, {0, 0, kGateSize}, {1, 1, kGateSize},
                    {1, 1, kGateSize}, &h.u_slice);
  h.sig_g = &g.AddLogistic(*h.g, {1, 1, g_count}, &h.logistic);
  h.silu_g = swap_mul1
                 ? &g.AddMul(*h.sig_g, *h.g, {1, 1, g_count}, act1, &h.silu_mul)
                 : &g.AddMul(*h.g, *h.sig_g, {1, 1, g_count}, act1,
                             &h.silu_mul);
  if (g_count == kGateSize) {
    h.out =
        swap_mul2
            ? &g.AddMul(*h.u, *h.silu_g, {1, 1, kGateSize}, act2, &h.prod_mul)
            : &g.AddMul(*h.silu_g, *h.u, {1, 1, kGateSize}, act2, &h.prod_mul);
  }
  return h;
}

// Case 1: Spelling (a) without activation attribute, and with "silu".
TEST(Int8SwigluMatchTest, MatchesCompositeAbsentAndSiluActivation) {
  for (const std::optional<std::string>& act :
       {std::optional<std::string>(std::nullopt),
        std::optional<std::string>("silu")}) {
    GraphBuilder g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
    auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
    LiteRtOpT* fc = nullptr;
    auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, nullptr,
                                  tflite::ActivationFunctionType_NONE, &fc);
    LiteRtOpT* comp = nullptr;
    auto& out =
        g.AddSwigluComposite(y, {1, 1, kGateSize}, kGateSize, act, &comp);

    const char* reason = "untouched";
    const auto site = g.Match(fc, {}, &reason);
    ASSERT_TRUE(site.has_value()) << (reason ? reason : "<null>");
    EXPECT_EQ(reason, nullptr);
    EXPECT_EQ(site->gate_size, kGateSize);
    ASSERT_TRUE(site->output.has_value());
    EXPECT_EQ(site->output->Get(), &out);
    ASSERT_EQ(site->members.size(), 1u);
    EXPECT_EQ(site->members[0], comp);
  }
}

// Case 2: Spelling (a) with "gelu_tanh"; with gate_size != N.
TEST(Int8SwigluMatchTest, DeclinesCompositeNonSiluOrWrongGateSize) {
  {
    GraphBuilder g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
    auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
    LiteRtOpT* fc = nullptr;
    auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, nullptr,
                                  tflite::ActivationFunctionType_NONE, &fc);
    g.AddSwigluComposite(y, {1, 1, kGateSize}, kGateSize, "gelu_tanh");
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "swiglu composite activation is not silu");
  }
  {
    GraphBuilder g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
    auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
    LiteRtOpT* fc = nullptr;
    auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, nullptr,
                                  tflite::ActivationFunctionType_NONE, &fc);
    g.AddSwigluComposite(y, {1, 1, kGateSize}, kGateSize - 1, "silu");
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason,
                 "swiglu composite gate_size does not match projection");
  }
}

// Case 3: Spelling (b) matches; five members; operand swaps of both MULs match.
TEST(Int8SwigluMatchTest, MatchesDecomposedOpsAndOperandSwaps) {
  for (const bool swap1 : {false, true}) {
    for (const bool swap2 : {false, true}) {
      GraphBuilder g;
      const OpsHandles h = BuildDecomposedSwiglu(g, swap1, swap2);
      const char* reason = "untouched";
      const auto site = g.Match(h.fc, {}, &reason);
      ASSERT_TRUE(site.has_value()) << (reason ? reason : "<null>");
      EXPECT_EQ(reason, nullptr);
      EXPECT_EQ(site->gate_size, kGateSize);
      ASSERT_TRUE(site->output.has_value());
      EXPECT_EQ(site->output->Get(), h.out);
      const std::unordered_set<LiteRtOp> got(site->members.begin(),
                                             site->members.end());
      const std::unordered_set<LiteRtOp> want = {h.g_slice, h.u_slice,
                                                 h.logistic, h.silu_mul,
                                                 h.prod_mul};
      EXPECT_EQ(got, want);
    }
  }
}

// Case 4: Spelling (b) malformed slices, extra readers, and fused activations.
TEST(Int8SwigluMatchTest, DeclinesInvalidDecomposedOps) {
  // Slices [0, N - 1) and [N, 2N).
  {
    GraphBuilder g;
    const OpsHandles h =
        BuildDecomposedSwiglu(g, false, false, kGateSize - 1);
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "swiglu slices are not [0, N) and [N, 2N)");
  }
  // Third reader of y.
  {
    GraphBuilder g;
    const OpsHandles h = BuildDecomposedSwiglu(g);
    g.AddLogistic(*h.y, {1, 1, 2 * kGateSize});
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "projection output has extra readers");
  }
  // Third reader of g.
  {
    GraphBuilder g;
    const OpsHandles h = BuildDecomposedSwiglu(g);
    g.AddReshape(*h.g, {1, kGateSize});
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "gate slice has extra readers");
  }
  // u with two readers.
  {
    GraphBuilder g;
    const OpsHandles h = BuildDecomposedSwiglu(g);
    g.AddReshape(*h.u, {1, kGateSize});
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "up slice has multiple readers");
  }
  // silu's result with two readers.
  {
    GraphBuilder g;
    const OpsHandles h = BuildDecomposedSwiglu(g);
    g.AddReshape(*h.silu_g, {1, kGateSize});
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "silu output has multiple readers");
  }
  // Fused activation on first MUL.
  {
    GraphBuilder g;
    const OpsHandles h = BuildDecomposedSwiglu(
        g, false, false, kGateSize, tflite::ActivationFunctionType_RELU,
        tflite::ActivationFunctionType_NONE);
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "silu mul has fused activation");
  }
  // Fused activation on second MUL.
  {
    GraphBuilder g;
    const OpsHandles h = BuildDecomposedSwiglu(
        g, false, false, kGateSize, tflite::ActivationFunctionType_NONE,
        tflite::ActivationFunctionType_RELU);
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "gated product mul has fused activation");
  }
}

// Case 5: y a subgraph output; g (and other intermediates) subgraph outputs.
TEST(Int8SwigluMatchTest, DeclinesSubgraphOutputsOnIntermediates) {
  GraphBuilder g;
  const OpsHandles h = BuildDecomposedSwiglu(g);
  {
    const char* reason = "untouched";
    EXPECT_FALSE(g.Match(h.fc, {h.y}, &reason).has_value());
    EXPECT_EQ(reason, nullptr);
  }
  for (LiteRtTensorT* mid : {h.g, h.u, h.sig_g, h.silu_g}) {
    const char* reason = nullptr;
    EXPECT_FALSE(g.Match(h.fc, {mid}, &reason).has_value());
    ASSERT_NE(reason, nullptr);
    EXPECT_STREQ(reason, "intermediate result is a subgraph output");
  }
  // Output itself as a subgraph output still matches.
  {
    const char* reason = nullptr;
    EXPECT_TRUE(g.Match(h.fc, {h.out}, &reason).has_value());
    EXPECT_EQ(reason, nullptr);
  }
}

// Case 6: fc with a bias input; with a fused activation; with odd rows.
TEST(Int8SwigluMatchTest, SilentDeclineOnUnsupportedFullyConnected) {
  // With bias.
  {
    GraphBuilder g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
    auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
    auto& bias = g.MakeFloatConst("b", {2 * kGateSize},
                                  std::vector<float>(2 * kGateSize, 0.0f));
    LiteRtOpT* fc = nullptr;
    auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, &bias,
                                  tflite::ActivationFunctionType_NONE, &fc);
    g.AddSwigluComposite(y, {1, 1, kGateSize}, kGateSize, "silu");
    const char* reason = "untouched";
    EXPECT_FALSE(g.Match(fc, {}, &reason).has_value());
    EXPECT_EQ(reason, nullptr);
  }
  // With fused activation.
  {
    GraphBuilder g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
    auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
    LiteRtOpT* fc = nullptr;
    auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, nullptr,
                                  tflite::ActivationFunctionType_RELU, &fc);
    g.AddSwigluComposite(y, {1, 1, kGateSize}, kGateSize, "silu");
    const char* reason = "untouched";
    EXPECT_FALSE(g.Match(fc, {}, &reason).has_value());
    EXPECT_EQ(reason, nullptr);
  }
  // With odd number of rows.
  {
    GraphBuilder g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
    auto& w = g.MakeInt8Weights("w", 2 * kGateSize + 1, kInputSize);
    LiteRtOpT* fc = nullptr;
    auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize + 1}, nullptr,
                                  tflite::ActivationFunctionType_NONE, &fc);
    g.AddSwigluComposite(y, {1, 1, kGateSize}, kGateSize, "silu");
    const char* reason = "untouched";
    EXPECT_FALSE(g.Match(fc, {}, &reason).has_value());
    EXPECT_EQ(reason, nullptr);
  }
}

// Case 7: output with several readers still matches (both spellings).
TEST(Int8SwigluMatchTest, MatchesOutputWithMultipleReaders) {
  {
    GraphBuilder g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
    auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
    LiteRtOpT* fc = nullptr;
    auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, nullptr,
                                  tflite::ActivationFunctionType_NONE, &fc);
    auto& out = g.AddSwigluComposite(y, {1, 1, kGateSize}, kGateSize, "silu");
    g.AddLogistic(out, {1, 1, kGateSize});
    g.AddReshape(out, {1, kGateSize});
    const char* reason = nullptr;
    EXPECT_TRUE(g.Match(fc, {}, &reason).has_value());
    EXPECT_EQ(reason, nullptr);
  }
  {
    GraphBuilder g;
    const OpsHandles h = BuildDecomposedSwiglu(g);
    g.AddLogistic(*h.out, {1, 1, kGateSize});
    g.AddReshape(*h.out, {1, kGateSize});
    const char* reason = nullptr;
    EXPECT_TRUE(g.Match(h.fc, {}, &reason).has_value());
    EXPECT_EQ(reason, nullptr);
  }
}

// Case 8: FULLY_CONNECTED whose result goes to a RESHAPE: silent decline.
TEST(Int8SwigluMatchTest, SilentDeclineWhenProjectionFeedsReshape) {
  GraphBuilder g;
  auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, kInputSize});
  auto& w = g.MakeInt8Weights("w", 2 * kGateSize, kInputSize);
  LiteRtOpT* fc = nullptr;
  auto& y = g.AddFullyConnected(x, w, {1, 1, 2 * kGateSize}, nullptr,
                                tflite::ActivationFunctionType_NONE, &fc);
  g.AddReshape(y, {1, 2 * kGateSize});
  const char* reason = "untouched";
  EXPECT_FALSE(g.Match(fc, {}, &reason).has_value());
  EXPECT_EQ(reason, nullptr);
}

// Case 9: LayoutInt8SwigluGroup cases.
TEST(Int8SwigluMatchTest, LayoutInt8SwigluGroup) {
  {
    const auto layout = LayoutInt8SwigluGroup({1024, 256}, /*gated_member=*/0);
    EXPECT_EQ(layout.gate_first, 0);
    EXPECT_EQ(layout.gate_size, 512);
    EXPECT_EQ(layout.plain_rows, 256);
    EXPECT_EQ(layout.plain_offset, (std::vector<int32_t>{-1, 0}));
  }
  {
    const auto layout = LayoutInt8SwigluGroup({256, 1024}, /*gated_member=*/1);
    EXPECT_EQ(layout.gate_first, 256);
    EXPECT_EQ(layout.gate_size, 512);
    EXPECT_EQ(layout.plain_rows, 256);
    EXPECT_EQ(layout.plain_offset, (std::vector<int32_t>{0, -1}));
  }
  {
    const auto layout =
        LayoutInt8SwigluGroup({128, 1024, 256}, /*gated_member=*/1);
    EXPECT_EQ(layout.gate_first, 128);
    EXPECT_EQ(layout.gate_size, 512);
    EXPECT_EQ(layout.plain_rows, 384);
    EXPECT_EQ(layout.plain_offset, (std::vector<int32_t>{0, -1, 128}));
  }
  {
    const auto layout = LayoutInt8SwigluGroup({1024}, /*gated_member=*/0);
    EXPECT_EQ(layout.gate_first, 0);
    EXPECT_EQ(layout.gate_size, 512);
    EXPECT_EQ(layout.plain_rows, 0);
    EXPECT_EQ(layout.plain_offset, (std::vector<int32_t>{-1}));
  }
}

}  // namespace
}  // namespace litert::nvidia
