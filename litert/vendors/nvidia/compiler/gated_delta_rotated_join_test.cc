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

#include "litert/vendors/nvidia/compiler/gated_delta_rotated_join.h"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

struct JoinGraph {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;

  JoinGraph() : sg(&model.EmplaceSubgraph()) {}

  LiteRtTensorT& MakeTensor(const std::string& name, LiteRtElementType type,
                            std::vector<int32_t> dims) {
    auto& t = sg->EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, std::move(dims)));
    return t;
  }

  LiteRtTensorT& AddComposite(
      const std::string& name, LiteRtTensorT& x, LiteRtElementType weight_type,
      std::vector<int32_t> out_dims,
      LiteRtElementType out_type = kLiteRtElementTypeFloat32) {
    auto& w = MakeTensor(name + "_w", weight_type, {out_dims.back(), 32});
    auto& y = MakeTensor(name + "_y", out_type, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    litert::internal::AttachInput(&x, op);
    litert::internal::AttachInput(&w, op);
    litert::internal::AttachOutput(&y, op);
    tflite::StableHLOCompositeOptionsT opts;
    opts.name = name;
    opts.decomposition_subgraph_index = -1;
    tflite::BuiltinOptions2Union u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions2(op, std::move(u));
    return y;
  }

  LiteRtTensorT& AddPlainFc(LiteRtTensorT& x, std::vector<int32_t> out_dims) {
    auto& w = MakeTensor("fc_w", kLiteRtElementTypeInt4, {out_dims.back(), 32});
    auto& y =
        MakeTensor("fc_y", kLiteRtElementTypeFloat32, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    litert::internal::AttachInput(&x, op);
    litert::internal::AttachInput(&w, op);
    litert::internal::AttachOutput(&y, op);
    return y;
  }

  LiteRtTensorT& AddConcat(const std::vector<LiteRtTensorT*>& pieces,
                           int32_t axis, std::vector<int32_t> out_dims,
                           tflite::ActivationFunctionType act =
                               tflite::ActivationFunctionType_NONE) {
    auto& y =
        MakeTensor("concat_y", kLiteRtElementTypeFloat32, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflConcatenation);
    for (auto* p : pieces) litert::internal::AttachInput(p, op);
    litert::internal::AttachOutput(&y, op);
    tflite::ConcatenationOptionsT opts;
    opts.axis = axis;
    opts.fused_activation_function = act;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    return y;
  }

  void AddConsumer(LiteRtTensorT& in, const std::string& name = "consumer") {
    auto& out = MakeTensor(name + "_out", kLiteRtElementTypeFloat32, {1, 1, 1});
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflRelu);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachOutput(&out, op);
  }
};

TEST(GatedDeltaRotatedJoinTest, AcceptsSingleRotatedLinearAcrossWeightTypes) {
  for (LiteRtElementType wt : {kLiteRtElementTypeInt2, kLiteRtElementTypeInt4,
                               kLiteRtElementTypeInt8}) {
    for (LiteRtElementType act :
         {kLiteRtElementTypeFloat32, kLiteRtElementTypeFloat16}) {
      JoinGraph g;
      auto& x = g.MakeTensor("x", act, {1, 4, 32});
      auto& y = g.AddComposite("odml.rotated_linear", x, wt, {1, 4, 64}, act);
      g.AddConsumer(y);
      const litert::compiler::Tensor view(LrtGetCompilerContext(), &y);
      EXPECT_TRUE(IsSingleRotatedLinearProjection(view));
      EXPECT_TRUE(IsRotatedLinearProjection(view));
    }
  }
}

TEST(GatedDeltaRotatedJoinTest, AcceptsMixedBitwidthLastAxisConcatenation) {
  const std::vector<std::vector<LiteRtElementType>> combos = {
      {kLiteRtElementTypeInt4, kLiteRtElementTypeInt4, kLiteRtElementTypeInt2},
      {kLiteRtElementTypeInt2, kLiteRtElementTypeInt4, kLiteRtElementTypeInt8},
      {kLiteRtElementTypeInt8, kLiteRtElementTypeInt4, kLiteRtElementTypeInt8},
      {kLiteRtElementTypeInt4, kLiteRtElementTypeInt2},
  };
  for (int32_t axis : {2, -1}) {
    for (const auto& combo : combos) {
      JoinGraph g;
      auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 8, 32});
      std::vector<LiteRtTensorT*> pieces;
      int32_t total = 0;
      for (size_t i = 0; i < combo.size(); ++i) {
        const int32_t w = i == 0 ? 128 : 4;
        total += w;
        pieces.push_back(
            &g.AddComposite("odml.rotated_linear", x, combo[i], {1, 8, w}));
      }
      auto& cat = g.AddConcat(pieces, axis, {1, 8, total});
      g.AddConsumer(cat);
      const litert::compiler::Tensor view(LrtGetCompilerContext(), &cat);
      EXPECT_FALSE(IsSingleRotatedLinearProjection(view));
      EXPECT_TRUE(IsRotatedLinearProjection(view));
    }
  }
}

TEST(GatedDeltaRotatedJoinTest, RejectsPlainFcAndInvalidConcatShapes) {
  // Plain FULLY_CONNECTED must never match (keeps public models untouched).
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& fc = g.AddPlainFc(x, {1, 1, 64});
    g.AddConsumer(fc);
    const litert::compiler::Tensor view(LrtGetCompilerContext(), &fc);
    EXPECT_FALSE(IsSingleRotatedLinearProjection(view));
    EXPECT_FALSE(IsRotatedLinearProjection(view));
  }

  // Concatenation containing any plain FULLY_CONNECTED must be rejected.
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& p0 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                              {1, 1, 128});
    auto& p1 = g.AddPlainFc(x, {1, 1, 4});
    auto& cat = g.AddConcat({&p0, &p1}, 2, {1, 1, 132});
    g.AddConsumer(cat);
    const litert::compiler::Tensor view(LrtGetCompilerContext(), &cat);
    EXPECT_FALSE(IsRotatedLinearProjection(view));
  }

  // Wrong concat axis (axis=1).
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 2, 32});
    auto& p0 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                              {1, 2, 16});
    auto& p1 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt8,
                              {1, 2, 16});
    auto& cat = g.AddConcat({&p0, &p1}, 1, {1, 4, 16});
    g.AddConsumer(cat);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &cat)));
  }

  // Concatenation with fused activation (RELU).
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& p0 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                              {1, 1, 128});
    auto& p1 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt8,
                              {1, 1, 8});
    auto& cat = g.AddConcat({&p0, &p1}, 2, {1, 1, 136},
                            tflite::ActivationFunctionType_RELU);
    g.AddConsumer(cat);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &cat)));
  }

  // Multi-consumer composite output and multi-consumer concat output.
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& y = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                             {1, 1, 64});
    g.AddConsumer(y, "c0");
    g.AddConsumer(y, "c1");
    const litert::compiler::Tensor view(LrtGetCompilerContext(), &y);
    EXPECT_FALSE(IsSingleRotatedLinearProjection(view));
    EXPECT_FALSE(IsRotatedLinearProjection(view));
  }
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& p0 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                              {1, 1, 128});
    auto& p1 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt8,
                              {1, 1, 8});
    g.AddConsumer(p0, "extra_piece_consumer");
    auto& cat = g.AddConcat({&p0, &p1}, 2, {1, 1, 136});
    g.AddConsumer(cat);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &cat)));
  }

  // Tensor exported in graph_outputs must be rejected.
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& y = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                             {1, 1, 64});
    g.AddConsumer(y);
    std::unordered_set<LiteRtTensor> outs = {&y};
    const litert::compiler::Tensor view(LrtGetCompilerContext(), &y);
    EXPECT_FALSE(IsSingleRotatedLinearProjection(view, &outs));
    EXPECT_FALSE(IsRotatedLinearProjection(view, &outs));
  }

  // Different composite name (odml.rms_norm), non-rank-3, and non-float dtype.
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& y =
        g.AddComposite("odml.rms_norm", x, kLiteRtElementTypeInt4, {1, 1, 32});
    g.AddConsumer(y);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &y)));
  }
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 32});
    auto& y = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                             {1, 64});
    g.AddConsumer(y);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &y)));
  }
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 1, 32});
    auto& y = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                             {1, 1, 64}, kLiteRtElementTypeInt32);
    g.AddConsumer(y);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &y)));
  }

  // Concatenation with mismatched leading dims or wrong summed width.
  {
    JoinGraph g;
    auto& x0 = g.MakeTensor("x0", kLiteRtElementTypeFloat32, {1, 4, 32});
    auto& x1 = g.MakeTensor("x1", kLiteRtElementTypeFloat32, {1, 8, 32});
    auto& p0 = g.AddComposite("odml.rotated_linear", x0, kLiteRtElementTypeInt4,
                              {1, 4, 64});
    auto& p1 = g.AddComposite("odml.rotated_linear", x1, kLiteRtElementTypeInt8,
                              {1, 8, 64});
    auto& cat = g.AddConcat({&p0, &p1}, 2, {1, 4, 128});
    g.AddConsumer(cat);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &cat)));
  }
  {
    JoinGraph g;
    auto& x = g.MakeTensor("x", kLiteRtElementTypeFloat32, {1, 4, 32});
    auto& p0 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt4,
                              {1, 4, 64});
    auto& p1 = g.AddComposite("odml.rotated_linear", x, kLiteRtElementTypeInt8,
                              {1, 4, 64});
    auto& cat = g.AddConcat({&p0, &p1}, 2, {1, 4, 120});
    g.AddConsumer(cat);
    EXPECT_FALSE(IsRotatedLinearProjection(
        litert::compiler::Tensor(LrtGetCompilerContext(), &cat)));
  }
}

}  // namespace
}  // namespace litert::nvidia
