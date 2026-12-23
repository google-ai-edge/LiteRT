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

#include "litert/vendors/nvidia/compiler/vision_pooling_ops.h"

#include <unordered_set>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;
constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kBool = kLiteRtElementTypeBool;

litert::compiler::Subgraph View(Graph& graph) {
  return litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get());
}

TEST(VisionPoolingOpsTest, TakesOnlyIntegerDivisionAndBooleanMaskOps) {
  Graph graph;
  auto& xy = graph.Input("vision_8_positions_xy:0", kI32, {1, 8, 2});
  auto& images = graph.Input("vision_8_images:1", kF32, {1, 8, 2});
  auto& quotient = graph.Tensor("quotient", kI32, {1, 8, 2});
  graph.Op(kLiteRtOpCodeTflDiv, {&xy, &graph.Constant("two", {2})},
           {&quotient});
  auto& signs = graph.Tensor("signs", kI32, {1, 8, 2});
  auto& sign = graph.Op(kLiteRtOpCodeTflSign, {&xy}, {&signs});
  auto& equal = graph.Tensor("equal", kBool, {1, 8, 2});
  graph.Op(kLiteRtOpCodeTflEqual, {&signs, &graph.Constant("one", {1})},
           {&equal});
  auto& chosen = graph.Tensor("chosen", kI32, {1, 8, 2});
  auto& select =
      graph.Op(kLiteRtOpCodeTflSelect, {&equal, &quotient, &xy}, {&chosen});
  auto& different = graph.Tensor("different", kBool, {1, 8, 2});
  auto& invert = graph.Op(kLiteRtOpCodeTflLogicalNot, {&equal}, {&different});
  auto& axis = graph.Constant("axis", {-1});
  auto& any = graph.Tensor("any", kBool, {1, 8});
  auto& reduce =
      graph.Op(kLiteRtOpCodeTflReduceAny, {&different, &axis}, {&any});
  auto& mask = graph.Tensor("mask", kBool, {1, 8});
  auto& finish = graph.Op(kLiteRtOpCodeTflLogicalNot, {&any}, {&mask});
  graph.Output(mask);

  // Similar ops in the same signature must not enter the extra set.
  auto& floats = graph.Tensor("float_sign", kF32, {1, 8, 2});
  graph.Op(kLiteRtOpCodeTflSign, {&images}, {&floats});
  graph.Op(kLiteRtOpCodeTflSelect, {&equal, &images, &floats},
           {&graph.Tensor("float_select", kF32, {1, 8, 2})});
  graph.Op(kLiteRtOpCodeTflSelectV2, {&equal, &xy, &chosen},
           {&graph.Tensor("v2", kI32, {1, 8, 2})});
  graph.Op(kLiteRtOpCodeTflReduceMax, {&chosen, &axis},
           {&graph.Tensor("max", kI32, {1, 8})});

  const std::unordered_set<LiteRtOp> expected = {&sign, &select, &invert,
                                                 &reduce, &finish};
  EXPECT_EQ(VisionPoolingOps(View(graph)), expected);
}

TEST(VisionPoolingOpsTest, RequiresExactlyTheTwoSignatureKeys) {
  Graph graph;
  auto& xy = graph.Input("positions_xy", kI32, {1, 8, 2});
  auto& signs = graph.Tensor("signs", kI32, {1, 8, 2});
  auto& sign = graph.Op(kLiteRtOpCodeTflSign, {&xy}, {&signs});
  graph.Output(signs);
  EXPECT_TRUE(VisionPoolingOps(View(graph)).empty());

  auto& images = graph.Input("images", kLiteRtElementTypeFloat16, {1, 8, 4});
  EXPECT_EQ(VisionPoolingOps(View(graph)), std::unordered_set<LiteRtOp>{&sign});
  xy.SetName("positions");
  EXPECT_TRUE(VisionPoolingOps(View(graph)).empty());
  xy.SetName("decode_input_pos");
  images.SetName("decode_embeddings");
  EXPECT_TRUE(VisionPoolingOps(View(graph)).empty());
  xy.SetName("encoder_positions_xy");
  EXPECT_TRUE(VisionPoolingOps(View(graph)).empty());
  images.SetName("encoder_images");
  EXPECT_EQ(VisionPoolingOps(View(graph)), std::unordered_set<LiteRtOp>{&sign});
  graph.Input("vit_positions", kI32, {1, 8});
  EXPECT_TRUE(VisionPoolingOps(View(graph)).empty());
}

TEST(VisionPoolingOpsTest, RequiresStaticMatchingPatchAndCoordinateShapes) {
  Graph graph;
  auto& images = graph.Input("images", kF32, {1, 8, 4});
  auto& xy = graph.Input("positions_xy", kI32, {1, 8, 2});
  EXPECT_TRUE(IsPatchPositionVisionGraph(View(graph)));
  xy.SetType(MakeRankedTensorType(kF32, {1, 8, 2}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  xy.SetType(MakeRankedTensorType(kLiteRtElementTypeInt64, {1, 8, 2}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  xy.SetType(MakeRankedTensorType(kI32, {1, 8}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  xy.SetType(MakeRankedTensorType(kI32, {1, 8, 3}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  xy.SetType(MakeRankedTensorType(kI32, {1, 6, 2}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  xy.SetType(MakeRankedTensorType(kI32, {2, 8, 2}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  xy.SetType(MakeRankedTensorType(kI32, {1, 8, 2}));
  images.SetType(MakeRankedTensorType(kI32, {1, 8, 4}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  images.SetType(MakeRankedTensorType(kF32, {1, 8, -1}));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
  images.SetType(MakeRankedTensorType(kF32, {1, 8, 4}));
  xy.SetQarams(MakePerTensorQuantization(0.5f, 0));
  EXPECT_FALSE(IsPatchPositionVisionGraph(View(graph)));
}

}  // namespace
}  // namespace litert::nvidia
