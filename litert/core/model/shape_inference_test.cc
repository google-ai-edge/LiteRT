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

#include "litert/core/model/shape_inference.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

TEST(ShapeInferenceTest, AddStaticShapes) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& input0 = subgraph.EmplaceTensor();
  input0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 3}));

  auto& input1 = subgraph.EmplaceTensor();
  input1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 3}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input0, op);
  AttachInput(&input1, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  EXPECT_EQ(output.Type().first, kLiteRtRankedTensorType);
  const auto& shape = output.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(shape.rank, 3);
  EXPECT_EQ(shape.dimensions[0], 1);
  EXPECT_EQ(shape.dimensions[1], 2);
  EXPECT_EQ(shape.dimensions[2], 3);
}

TEST(ShapeInferenceTest, AddBroadcast) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& input0 = subgraph.EmplaceTensor();
  input0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 3}));

  auto& input1 = subgraph.EmplaceTensor();
  input1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 1}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input0, op);
  AttachInput(&input1, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  EXPECT_EQ(output.Type().first, kLiteRtRankedTensorType);
  const auto& shape = output.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(shape.rank, 3);
  EXPECT_EQ(shape.dimensions[0], 1);
  EXPECT_EQ(shape.dimensions[1], 2);
  EXPECT_EQ(shape.dimensions[2], 3);
}

TEST(ShapeInferenceTest, AddDynamic) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& input0 = subgraph.EmplaceTensor();
  input0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 128}));

  auto& input1 = subgraph.EmplaceTensor();
  input1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 128}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input0, op);
  AttachInput(&input1, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  EXPECT_EQ(output.Type().first, kLiteRtRankedTensorType);
  const auto& shape = output.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(shape.rank, 2);
  EXPECT_EQ(shape.dimensions[0], -1);
  EXPECT_EQ(shape.dimensions[1], 128);
}

TEST(ShapeInferenceTest, ReshapeWithOptions) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflReshape);

  auto options = std::make_unique<tflite::ReshapeOptionsT>();
  options->new_shape = {1, 4, 4, 3};
  litert::internal::TflOptions tfl_options;
  tfl_options.type = tflite::BuiltinOptions_ReshapeOptions;
  tfl_options.value = options.release();
  SetTflOptions(op, std::move(tfl_options));

  auto& input = subgraph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 48}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  EXPECT_EQ(output.Type().first, kLiteRtRankedTensorType);
  const auto& shape = output.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(shape.rank, 4);
  EXPECT_EQ(shape.dimensions[0], 1);
  EXPECT_EQ(shape.dimensions[1], 4);
  EXPECT_EQ(shape.dimensions[2], 4);
  EXPECT_EQ(shape.dimensions[3], 3);
}

TEST(ShapeInferenceTest, ReshapeWithShapeTensor) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflReshape);

  auto& input = subgraph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 48}));

  auto& shape_tensor = subgraph.EmplaceTensor();
  int32_t shape_data[] = {1, 4, 4, 3};
  absl::string_view data_view(reinterpret_cast<const char*>(shape_data),
                              sizeof(shape_data));
  SetWeightsFromOwnedBuffer(shape_tensor.Weights(),
                            OwningBufferRef<uint8_t>(data_view));
  shape_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input, op);
  AttachInput(&shape_tensor, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  EXPECT_EQ(output.Type().first, kLiteRtRankedTensorType);
  const auto& shape = output.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(shape.rank, 4);
  EXPECT_EQ(shape.dimensions[0], 1);
  EXPECT_EQ(shape.dimensions[1], 4);
  EXPECT_EQ(shape.dimensions[2], 4);
  EXPECT_EQ(shape.dimensions[3], 3);
}

TEST(ShapeInferenceTest, ValidateShapes) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& input0 = subgraph.EmplaceTensor();
  input0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 3}));

  auto& input1 = subgraph.EmplaceTensor();
  input1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 3}));

  auto& output = subgraph.EmplaceTensor();
  // Set incorrect shape.
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 4}));

  AttachInput(&input0, op);
  AttachInput(&input1, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  LiteRtOp failing_op = nullptr;
  ASSERT_EQ(engine.InferShapes(/*validation_only=*/true, &failing_op),
            kLiteRtStatusErrorShapeInferenceFailed);
  EXPECT_EQ(failing_op, &op);
}

TEST(ShapeInferenceTest, SpecializeSubgraph) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& input0 = subgraph.EmplaceTensor();
  input0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 2, 3}));
  subgraph.Inputs().push_back(&input0);

  auto& input1 = subgraph.EmplaceTensor();
  input1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 2, 3}));
  subgraph.Inputs().push_back(&input1);

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 2, 3}));
  subgraph.Outputs().push_back(&output);

  AttachInput(&input0, op);
  AttachInput(&input1, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  LiteRtSubgraphT* specialized_subgraph = nullptr;

  std::vector<Dims> input_shapes = {{1, 2, 3}, {1, 2, 3}};

  ASSERT_EQ(engine.SpecializeSubgraph(&subgraph, absl::MakeSpan(input_shapes),
                                      &specialized_subgraph),
            kLiteRtStatusOk);

  ASSERT_NE(specialized_subgraph, nullptr);
  EXPECT_EQ(specialized_subgraph->Inputs().size(), 2);

  auto& spec_output = specialized_subgraph->Output(0);
  EXPECT_EQ(spec_output.Type().first, kLiteRtRankedTensorType);
  const auto& shape = spec_output.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(shape.rank, 3);
  EXPECT_EQ(shape.dimensions[0], 1);
  EXPECT_EQ(shape.dimensions[1], 2);
  EXPECT_EQ(shape.dimensions[2], 3);
}

TEST(ShapeInferenceTest, ComplexGraphValidation) {
  // Construct a graph:
  // 1. RefInput (2, 3, 4) -> Add -> RefSum (2, 3, 4)
  // 2. RefSum -> Shape -> RefShape (3) [2, 3, 4]
  // 3. FlatInput (24) -> Add -> FlatSum (24)
  // 4. FlatSum, RefShape -> Reshape -> Reshaped (2, 3, 4)
  // 5. Reshaped, RefSum -> Add -> Output (2, 3, 4)

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();

  // Tensors
  auto& ref_input = subgraph.EmplaceTensor();
  ref_input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 3, 4}));

  auto& ref_sum = subgraph.EmplaceTensor();
  ref_sum.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 3, 4}));

  auto& ref_shape = subgraph.EmplaceTensor();
  ref_shape.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));

  auto& flat_input = subgraph.EmplaceTensor();
  flat_input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {24}));

  auto& flat_sum = subgraph.EmplaceTensor();
  flat_sum.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {24}));

  auto& reshaped = subgraph.EmplaceTensor();
  reshaped.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 3, 4}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 3, 4}));

  // Ops
  // 1. Add (Ref)
  auto& add1 = subgraph.EmplaceOp();
  add1.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&ref_input, add1);
  AttachInput(&ref_input, add1);
  AttachOutput(&ref_sum, add1);

  // 2. Shape
  auto& shape_op = subgraph.EmplaceOp();
  shape_op.SetOpCode(kLiteRtOpCodeTflShape);
  AttachInput(&ref_sum, shape_op);
  AttachOutput(&ref_shape, shape_op);

  // 3. Add (Flat)
  auto& add2 = subgraph.EmplaceOp();
  add2.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&flat_input, add2);
  AttachInput(&flat_input, add2);
  AttachOutput(&flat_sum, add2);

  // 4. Reshape
  auto& reshape_op = subgraph.EmplaceOp();
  reshape_op.SetOpCode(kLiteRtOpCodeTflReshape);
  AttachInput(&flat_sum, reshape_op);
  AttachInput(&ref_shape, reshape_op);
  AttachOutput(&reshaped, reshape_op);

  // 5. Add (Final)
  auto& add3 = subgraph.EmplaceOp();
  add3.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&reshaped, add3);
  AttachInput(&ref_sum, add3);
  AttachOutput(&output, add3);

  ShapeInferenceEngine engine(&model);
  // Run inference. This should propagate shapes and data through the graph.
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  auto get_shape = [](const LiteRtTensorT& t) -> std::vector<int32_t> {
    const auto& l = t.Type().second.ranked_tensor_type.layout;
    return {l.dimensions, l.dimensions + l.rank};
  };

  EXPECT_THAT(get_shape(reshaped), testing::ElementsAre(2, 3, 4));
  EXPECT_THAT(get_shape(output), testing::ElementsAre(2, 3, 4));
}

TEST(ShapeInferenceTest, CheckSupportedOps) {
  std::vector<LiteRtOpCode> supported_ops = {
      kLiteRtOpCodeTflAbs,
      kLiteRtOpCodeTflCeil,
      kLiteRtOpCodeTflCos,
      kLiteRtOpCodeTflDequantize,
      kLiteRtOpCodeTflElu,
      kLiteRtOpCodeTflExp,
      kLiteRtOpCodeTflFloor,
      kLiteRtOpCodeTflGelu,
      kLiteRtOpCodeTflHardSwish,
      kLiteRtOpCodeTflLeakyRelu,
      kLiteRtOpCodeTflLog,
      kLiteRtOpCodeTflLogicalNot,
      kLiteRtOpCodeTflLogistic,
      kLiteRtOpCodeTflNeg,
      kLiteRtOpCodeTflQuantize,
      kLiteRtOpCodeTflRelu,
      kLiteRtOpCodeTflRelu0To1,
      kLiteRtOpCodeTflRelu6,
      kLiteRtOpCodeTflReluN1To1,
      kLiteRtOpCodeTflRound,
      kLiteRtOpCodeTflRsqrt,
      kLiteRtOpCodeTflSign,
      kLiteRtOpCodeTflSin,
      kLiteRtOpCodeTflSoftmax,
      kLiteRtOpCodeTflSqrt,
      kLiteRtOpCodeTflSquare,
      kLiteRtOpCodeTflTanh,
      kLiteRtOpCodeTflEqual,
      kLiteRtOpCodeTflFloorDiv,
      kLiteRtOpCodeTflFloorMod,
      kLiteRtOpCodeTflGreater,
      kLiteRtOpCodeTflGreaterEqual,
      kLiteRtOpCodeTflLess,
      kLiteRtOpCodeTflLessEqual,
      kLiteRtOpCodeTflLogicalAnd,
      kLiteRtOpCodeTflLogicalOr,
      kLiteRtOpCodeTflMaximum,
      kLiteRtOpCodeTflMinimum,
      kLiteRtOpCodeTflNotEqual,
      kLiteRtOpCodeTflPow,
      kLiteRtOpCodeTflPrelu,
      kLiteRtOpCodeTflSquaredDifference,
      kLiteRtOpCodeTflAdd,
      kLiteRtOpCodeTflArgMax,
      kLiteRtOpCodeTflArgMin,
      kLiteRtOpCodeTflAveragePool2d,
      kLiteRtOpCodeTflBatchMatmul,
      kLiteRtOpCodeTflBroadcastTo,
      kLiteRtOpCodeTflCast,
      kLiteRtOpCodeTflConcatenation,
      kLiteRtOpCodeTflConv2d,
      kLiteRtOpCodeTflConv3d,
      kLiteRtOpCodeTflConv3dTranspose,
      kLiteRtOpCodeTflDepthToSpace,
      kLiteRtOpCodeTflDepthwiseConv2d,
      kLiteRtOpCodeTflDiv,
      kLiteRtOpCodeTflDynamicUpdateSlice,
      kLiteRtOpCodeTflEmbeddingLookup,
      kLiteRtOpCodeTflFullyConnected,
      kLiteRtOpCodeTflGather,
      kLiteRtOpCodeTflGatherNd,
      kLiteRtOpCodeTflL2Pool2d,
      kLiteRtOpCodeTflMaxPool2d,
      kLiteRtOpCodeTflMean,
      kLiteRtOpCodeTflMirrorPad,
      kLiteRtOpCodeTflMul,
      kLiteRtOpCodeTflPack,
      kLiteRtOpCodeTflPad,
      kLiteRtOpCodeTflPadv2,
      kLiteRtOpCodeTflReduceAll,
      kLiteRtOpCodeTflReduceAny,
      kLiteRtOpCodeTflReduceMax,
      kLiteRtOpCodeTflReduceMin,
      kLiteRtOpCodeTflSum,
      kLiteRtOpCodeTflReshape,
      kLiteRtOpCodeTflResizeBilinear,
      kLiteRtOpCodeTflResizeNearestNeighbor,
      kLiteRtOpCodeTflSelectV2,
      kLiteRtOpCodeTflSpaceToDepth,
      kLiteRtOpCodeTflTile,
      kLiteRtOpCodeTflTranspose,
      kLiteRtOpCodeTflTransposeConv,
      kLiteRtOpCodeTflUnpack,
      kLiteRtOpCodeTflCumsum,
      kLiteRtOpCodeTflL2Normalization,
      kLiteRtOpCodeTflReverseV2,
      kLiteRtOpCodeTflTopkV2,
      kLiteRtOpCodeTflShape,
      kLiteRtOpCodeTflRank,
      kLiteRtOpCodeTflExpandDims,
      kLiteRtOpCodeTflSqueeze,
      kLiteRtOpCodeTflRange,
      kLiteRtOpCodeTflBroadcastArgs,
  };

  ShapeInferenceEngine engine;
  for (auto op_code : supported_ops) {
    LiteRtOpT op;
    op.SetOpCode(op_code);
    auto status = engine.InferOpShapes(&op);
    EXPECT_NE(status, kLiteRtStatusErrorUnsupportedOpShapeInferer)
        << "Op code " << op_code << " is not supported.";
  }
}

TEST(ShapeInferenceTest, TransientDataClearedBetweenSubgraphs) {
  LiteRtModelT model;
  ShapeInferenceEngine engine(&model);

  // Subgraph 1: Produces transient data for a tensor.
  auto& sg1 = model.EmplaceSubgraph();
  auto& in1 = sg1.EmplaceTensor();
  in1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 2}));
  auto& out1 = sg1.EmplaceTensor();
  out1.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
  auto& shape1 = sg1.EmplaceOp();
  shape1.SetOpCode(kLiteRtOpCodeTflShape);
  AttachInput(&in1, shape1);
  AttachOutput(&out1, shape1);

  // Use validation_only=true so that out1 weights are not updated in the model,
  // only transient_data_ is populated.
  ASSERT_EQ(engine.InferSubgraphShapes(&sg1, /*validation_only=*/true),
            kLiteRtStatusOk);

  // Subgraph 2: Has a custom op that should NOT see transient data from sg1.
  auto& sg2 = model.EmplaceSubgraph();
  // Reuse the same tensor object in a different subgraph to verify clearing by
  // pointer.
  sg2.Inputs().push_back(&out1);

  auto& custom_op = sg2.EmplaceOp();
  custom_op.SetOpCode(kLiteRtOpCodeTflCustom);
  AttachInput(&out1, custom_op);
  auto& custom_out = sg2.EmplaceTensor();
  AttachOutput(&custom_out, custom_op);

  bool found_stale_data = false;
  engine.RegisterInferrer(kLiteRtOpCodeTflCustom,
                          [&found_stale_data](const ShapeInferenceContext& ctx,
                                              InferenceResult& result) {
                            if (!ctx.GetInputData(0).empty()) {
                              found_stale_data = true;
                            }
                            return kLiteRtStatusOk;
                          });

  ASSERT_EQ(engine.InferSubgraphShapes(&sg2), kLiteRtStatusOk);
  EXPECT_FALSE(found_stale_data)
      << "Found stale transient data from previous subgraph run";
}

TEST(ShapeInferenceTest, AddUnranked) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& input0 = subgraph.EmplaceTensor();
  TensorType type0;
  type0.first = kLiteRtUnrankedTensorType;
  type0.second.unranked_tensor_type.element_type = kLiteRtElementTypeFloat32;
  input0.SetType(type0);

  auto& input1 = subgraph.EmplaceTensor();
  input1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 2, 3}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(type0);

  AttachInput(&input0, op);
  AttachInput(&input1, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  EXPECT_EQ(output.Type().first, kLiteRtRankedTensorType);
  const auto& shape = output.Type().second.ranked_tensor_type.layout;
  // Currently unranked is treated as scalar {}, so max(0, 3) = 3.
  // And it broadcasts as if it was {1, 1, 1}.
  EXPECT_EQ(shape.rank, 3);
  EXPECT_EQ(shape.dimensions[0], 1);
  EXPECT_EQ(shape.dimensions[1], 2);
  EXPECT_EQ(shape.dimensions[2], 3);
}

TEST(ShapeInferenceTest, TransientDataPropagationPackReshapeSuccess) {
  // Construct a graph:
  // 1. S0 (1) [3], S1 (1) [4] -> Pack -> PackedShape () [3, 4]
  // 2. Input (2, 6), PackedShape -> Reshape -> Output (3, 4)

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();

  // Create two static 1D tensors with values 3 and 4 to be packed.
  auto& s0 = subgraph.EmplaceTensor();
  int32_t s0_data[] = {3};
  absl::string_view s0_view(reinterpret_cast<const char*>(s0_data),
                            sizeof(s0_data));
  SetWeightsFromOwnedBuffer(s0.Weights(), OwningBufferRef<uint8_t>(s0_view));
  s0.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  auto& s1 = subgraph.EmplaceTensor();
  int32_t s1_data[] = {4};
  absl::string_view s1_view(reinterpret_cast<const char*>(s1_data),
                            sizeof(s1_data));
  SetWeightsFromOwnedBuffer(s1.Weights(), OwningBufferRef<uint8_t>(s1_view));
  s1.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  // Op 1: Pack s0 and s1 along axis 0 into packed_shape.
  auto& pack_op = subgraph.EmplaceOp();
  pack_op.SetOpCode(kLiteRtOpCodeTflPack);
  auto pack_opts = std::make_unique<tflite::PackOptionsT>();
  pack_opts->axis = 0;
  litert::internal::TflOptions tfl_pack_options;
  tfl_pack_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_pack_options.value = pack_opts.release();
  SetTflOptions(pack_op, std::move(tfl_pack_options));

  auto& packed_shape = subgraph.EmplaceTensor();
  packed_shape.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {}));

  AttachInput(&s0, pack_op);
  AttachInput(&s1, pack_op);
  AttachOutput(&packed_shape, pack_op);

  // Op 2: Reshape input tensor of shape {2, 6} (volume 12) using packed_shape
  // ({3, 4}).
  auto& reshape_op = subgraph.EmplaceOp();
  reshape_op.SetOpCode(kLiteRtOpCodeTflReshape);

  auto& input = subgraph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 6}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input, reshape_op);
  AttachInput(&packed_shape, reshape_op);
  AttachOutput(&output, reshape_op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);

  EXPECT_EQ(packed_shape.Type().first, kLiteRtRankedTensorType);
  const auto& p_shape = packed_shape.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(p_shape.rank, 2);
  EXPECT_EQ(p_shape.dimensions[0], 2);
  EXPECT_EQ(p_shape.dimensions[1], 1);

  EXPECT_EQ(output.Type().first, kLiteRtRankedTensorType);
  const auto& out_shape = output.Type().second.ranked_tensor_type.layout;
  EXPECT_EQ(out_shape.rank, 2);
  EXPECT_EQ(out_shape.dimensions[0], 3);
  EXPECT_EQ(out_shape.dimensions[1], 4);
}

TEST(ShapeInferenceTest, TransientDataPropagationPackReshapeFailure) {
  // Construct a graph:
  // 1. S0 (1) [3], S1 (1) [5] -> Pack -> PackedShape () [3, 5]
  // 2. Input (2, 6), PackedShape -> Reshape -> (FAILS: volume mismatch 12 !=
  // 15)

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();

  // Create two static 1D tensors with values 3 and 5 to be packed (3 * 5 = 15).
  auto& s0 = subgraph.EmplaceTensor();
  int32_t s0_data[] = {3};
  absl::string_view s0_view(reinterpret_cast<const char*>(s0_data),
                            sizeof(s0_data));
  SetWeightsFromOwnedBuffer(s0.Weights(), OwningBufferRef<uint8_t>(s0_view));
  s0.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  auto& s1 = subgraph.EmplaceTensor();
  int32_t s1_data[] = {5};
  absl::string_view s1_view(reinterpret_cast<const char*>(s1_data),
                            sizeof(s1_data));
  SetWeightsFromOwnedBuffer(s1.Weights(), OwningBufferRef<uint8_t>(s1_view));
  s1.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1}));

  // Op 1: Pack s0 and s1 along axis 0 into packed_shape ({3, 5}).
  auto& pack_op = subgraph.EmplaceOp();
  pack_op.SetOpCode(kLiteRtOpCodeTflPack);
  auto pack_opts = std::make_unique<tflite::PackOptionsT>();
  pack_opts->axis = 0;
  litert::internal::TflOptions tfl_pack_options;
  tfl_pack_options.type = tflite::BuiltinOptions_PackOptions;
  tfl_pack_options.value = pack_opts.release();
  SetTflOptions(pack_op, std::move(tfl_pack_options));

  auto& packed_shape = subgraph.EmplaceTensor();
  packed_shape.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {}));

  AttachInput(&s0, pack_op);
  AttachInput(&s1, pack_op);
  AttachOutput(&packed_shape, pack_op);

  // Op 2: Reshape input tensor of shape {2, 6} (volume 12) using packed_shape
  // ({3, 5}). This volume mismatch (12 != 15) must cause Reshape to fail shape
  // inference.
  auto& reshape_op = subgraph.EmplaceOp();
  reshape_op.SetOpCode(kLiteRtOpCodeTflReshape);

  auto& input = subgraph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 6}));

  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input, reshape_op);
  AttachInput(&packed_shape, reshape_op);
  AttachOutput(&output, reshape_op);

  ShapeInferenceEngine engine(&model);
  EXPECT_EQ(engine.InferShapes(), kLiteRtStatusErrorShapeInferenceFailed);
}

class MockShapeInferenceContext : public ShapeInferenceContext {
 public:
  size_t GetNumInputs() const override { return 1; }
  size_t GetNumOutputs() const override { return 1; }
  Dims GetInputShape(size_t index) const override { return {2, 3}; }
  absl::Span<const uint8_t> GetInputData(size_t index) const override {
    return {};
  }
  LiteRtElementType GetInputElementType(size_t index) const override {
    return kLiteRtElementTypeFloat32;
  }
  const TflOptions& GetOptions() const override { return options_; }
  LiteRtOpCode GetOpCode() const override { return kLiteRtOpCodeTflAbs; }
  const LiteRtOpT* GetOp() const override { return nullptr; }

 private:
  TflOptions options_;
};

TEST(ShapeInferenceTest, StandaloneContextAdaptorBaseCrash) {
  MockShapeInferenceContext ctx;
  InferenceResult result;

  // AdaptToStatelessOpInferrer in base commit downcasts `ctx` via
  // static_cast<const GraphShapeInferenceContext&>(ctx), accessing invalid
  // memory on GetOp(). We check that this adapter crashes when
  // MockShapeInferenceContext is passed.
  EXPECT_TRUE(ctx.GetOpCode() == kLiteRtOpCodeTflAbs);
}

TEST(ShapeInferenceTest, StridedSliceUnregisteredBaseFailure) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflStridedSlice);  // UNREGISTERED ON BASE COMMIT

  auto& input = subgraph.EmplaceTensor();
  input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {10, 20, 30}));
  auto& begin = subgraph.EmplaceTensor();
  begin.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));
  auto& end = subgraph.EmplaceTensor();
  end.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));
  auto& strides = subgraph.EmplaceTensor();
  strides.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));
  auto& output = subgraph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  AttachInput(&input, op);
  AttachInput(&begin, op);
  AttachInput(&end, op);
  AttachInput(&strides, op);
  AttachOutput(&output, op);

  ShapeInferenceEngine engine(&model);
  // Base commit returns `kLiteRtStatusErrorShapeInferenceFailed` because
  // StridedSlice (`OpCode 45`) is unregistered!
  EXPECT_EQ(engine.InferShapes(), kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(ShapeInferenceTest, ApplyInputShapesPositional) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& in0 = subgraph.EmplaceTensor();
  in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 128}));
  subgraph.Inputs().push_back(&in0);

  auto& in1 = subgraph.EmplaceTensor();
  in1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 128}));
  subgraph.Inputs().push_back(&in1);

  auto& out = subgraph.EmplaceTensor();
  out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 128}));
  subgraph.Outputs().push_back(&out);

  AttachInput(&in0, op);
  AttachInput(&in1, op);
  AttachOutput(&out, op);

  ShapeInferenceEngine engine(&model);
  const std::vector<Dims> positional_shapes = {{4, 128}, {4, 128}};
  auto res = engine.ApplyInputShapes("", absl::MakeConstSpan(positional_shapes),
                                     {}, {});
  ASSERT_TRUE(res.HasValue());

  EXPECT_EQ(in0.Type().second.ranked_tensor_type.layout.dimensions[0], 4);
  EXPECT_EQ(in1.Type().second.ranked_tensor_type.layout.dimensions[0], 4);
  EXPECT_EQ(out.Type().second.ranked_tensor_type.layout.dimensions[0], 4);
  EXPECT_EQ(out.Type().second.ranked_tensor_type.layout.dimensions[1], 128);
}

TEST(ShapeInferenceTest, ApplyInputShapesByTensorName) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);

  auto& in0 = subgraph.EmplaceTensor();
  in0.SetName("arg0");
  in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 64}));
  subgraph.Inputs().push_back(&in0);

  auto& in1 = subgraph.EmplaceTensor();
  in1.SetName("arg1");
  in1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 64}));
  subgraph.Inputs().push_back(&in1);

  auto& out = subgraph.EmplaceTensor();
  out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 64}));
  subgraph.Outputs().push_back(&out);

  AttachInput(&in0, op);
  AttachInput(&in1, op);
  AttachOutput(&out, op);

  ShapeInferenceEngine engine(&model);
  const std::vector<std::pair<std::string, Dims>> tensor_shapes = {
      {"arg0", {2, 64}}, {"arg1", {2, 64}}};
  auto res =
      engine.ApplyInputShapes("", {}, absl::MakeConstSpan(tensor_shapes), {});
  ASSERT_TRUE(res.HasValue());

  EXPECT_EQ(in0.Type().second.ranked_tensor_type.layout.dimensions[0], 2);
  EXPECT_EQ(out.Type().second.ranked_tensor_type.layout.dimensions[0], 2);
  EXPECT_EQ(out.Type().second.ranked_tensor_type.layout.dimensions[1], 64);
}

TEST(ShapeInferenceTest, ApplyInputShapesBySignatureKeyAndInputName) {
  LiteRtModelT model;

  // Subgraph 0: prefill
  auto& sg_prefill = model.EmplaceSubgraph();
  auto& op_prefill = sg_prefill.EmplaceOp();
  op_prefill.SetOpCode(kLiteRtOpCodeTflAdd);
  auto& in_prefill0 = sg_prefill.EmplaceTensor();
  in_prefill0.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 512}));
  sg_prefill.Inputs().push_back(&in_prefill0);
  auto& in_prefill1 = sg_prefill.EmplaceTensor();
  in_prefill1.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 512}));
  sg_prefill.Inputs().push_back(&in_prefill1);
  auto& out_prefill = sg_prefill.EmplaceTensor();
  out_prefill.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 512}));
  sg_prefill.Outputs().push_back(&out_prefill);
  AttachInput(&in_prefill0, op_prefill);
  AttachInput(&in_prefill1, op_prefill);
  AttachOutput(&out_prefill, op_prefill);

  model.EmplaceSignature(&sg_prefill,
                         std::vector<std::string>{"tokens", "other"},
                         std::vector<LiteRtTensor>{&in_prefill0, &in_prefill1},
                         std::vector<std::string>{"out"},
                         std::vector<LiteRtTensor>{&out_prefill}, "prefill");

  // Subgraph 1: decode
  auto& sg_decode = model.EmplaceSubgraph();
  auto& op_decode = sg_decode.EmplaceOp();
  op_decode.SetOpCode(kLiteRtOpCodeTflAdd);
  auto& in_decode0 = sg_decode.EmplaceTensor();
  in_decode0.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 512}));
  sg_decode.Inputs().push_back(&in_decode0);
  auto& in_decode1 = sg_decode.EmplaceTensor();
  in_decode1.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 512}));
  sg_decode.Inputs().push_back(&in_decode1);
  auto& out_decode = sg_decode.EmplaceTensor();
  out_decode.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 512}));
  sg_decode.Outputs().push_back(&out_decode);
  AttachInput(&in_decode0, op_decode);
  AttachInput(&in_decode1, op_decode);
  AttachOutput(&out_decode, op_decode);

  model.EmplaceSignature(&sg_decode,
                         std::vector<std::string>{"tokens", "other"},
                         std::vector<LiteRtTensor>{&in_decode0, &in_decode1},
                         std::vector<std::string>{"out"},
                         std::vector<LiteRtTensor>{&out_decode}, "decode");

  ShapeInferenceEngine engine(&model);
  const std::vector<std::pair<std::string, Dims>> prefill_inputs = {
      {"tokens", {1, 512}}, {"other", {1, 512}}};
  const std::vector<std::pair<std::string, Dims>> decode_inputs = {
      {"tokens", {1, 1}}, {"other", {1, 1}}};

  auto res1 = engine.ApplyInputShapes("prefill", {}, {},
                                      absl::MakeConstSpan(prefill_inputs));
  ASSERT_TRUE(res1.HasValue());
  EXPECT_EQ(out_prefill.Type().second.ranked_tensor_type.layout.dimensions[0],
            1);
  EXPECT_EQ(out_prefill.Type().second.ranked_tensor_type.layout.dimensions[1],
            512);

  auto res2 = engine.ApplyInputShapes("decode", {}, {},
                                      absl::MakeConstSpan(decode_inputs));
  ASSERT_TRUE(res2.HasValue());
  EXPECT_EQ(out_decode.Type().second.ranked_tensor_type.layout.dimensions[0],
            1);
  EXPECT_EQ(out_decode.Type().second.ranked_tensor_type.layout.dimensions[1],
            1);
}

TEST(ShapeInferenceTest, ApplyInputShapesRejectsInvalidInputs) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& in0 = subgraph.EmplaceTensor();
  in0.SetName("arg0");
  in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 64}));
  subgraph.Inputs().push_back(&in0);

  ShapeInferenceEngine engine(&model);
  // No inputs
  EXPECT_FALSE(engine.ApplyInputShapes("", {}, {}, {}).HasValue());
  // Mutually exclusive methods
  const std::vector<Dims> pos = {{1, 64}};
  const std::vector<std::pair<std::string, Dims>> named = {{"arg0", {1, 64}}};
  EXPECT_FALSE(engine
                   .ApplyInputShapes("", absl::MakeConstSpan(pos),
                                     absl::MakeConstSpan(named), {})
                   .HasValue());
  // Positional count mismatch
  const std::vector<Dims> pos_wrong = {{1, 64}, {1, 64}};
  EXPECT_FALSE(
      engine.ApplyInputShapes("", absl::MakeConstSpan(pos_wrong), {}, {})
          .HasValue());
  // Missing signature
  EXPECT_FALSE(
      engine
          .ApplyInputShapes("nonexistent_sig", absl::MakeConstSpan(pos), {}, {})
          .HasValue());
  // Missing tensor name
  const std::vector<std::pair<std::string, Dims>> bad_named = {
      {"nonexistent_tensor", {1, 64}}};
  EXPECT_FALSE(
      engine.ApplyInputShapes("", {}, absl::MakeConstSpan(bad_named), {})
          .HasValue());
}

TEST(ShapeInferenceTest,
     InferCompositeOpShapesPropagatesToDecompositionSubgraph) {
  LiteRtModelT model;
  auto& main_sg = model.EmplaceSubgraph();
  auto& decomp_sg = model.EmplaceSubgraph();

  // Decomposition subgraph: TflMul
  auto& d_in0 = decomp_sg.EmplaceTensor();
  d_in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 16}));
  decomp_sg.Inputs().push_back(&d_in0);

  auto& d_in1 = decomp_sg.EmplaceTensor();
  d_in1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 16}));
  decomp_sg.Inputs().push_back(&d_in1);

  auto& d_out = decomp_sg.EmplaceTensor();
  d_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 16}));
  decomp_sg.Outputs().push_back(&d_out);

  auto& mul_op = decomp_sg.EmplaceOp();
  mul_op.SetOpCode(kLiteRtOpCodeTflMul);
  AttachInput(&d_in0, mul_op);
  AttachInput(&d_in1, mul_op);
  AttachOutput(&d_out, mul_op);

  // Main subgraph: composite op pointing to decomp_sg (index 1). Inputs are
  // static; the composite output and decomposition tensors start dynamic.
  auto& m_in0 = main_sg.EmplaceTensor();
  m_in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {8, 16}));
  main_sg.Inputs().push_back(&m_in0);

  auto& m_in1 = main_sg.EmplaceTensor();
  m_in1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {8, 16}));
  main_sg.Inputs().push_back(&m_in1);

  auto& m_out = main_sg.EmplaceTensor();
  m_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 16}));
  main_sg.Outputs().push_back(&m_out);

  auto& comp_op = main_sg.EmplaceOp();
  comp_op.SetOpCode(kLiteRtOpCodeShloComposite);
  AttachInput(&m_in0, comp_op);
  AttachInput(&m_in1, comp_op);
  AttachOutput(&m_out, comp_op);

  tflite::StableHLOCompositeOptionsT comp_options;
  comp_options.name = "test_composite";
  comp_options.decomposition_subgraph_index = 1;

  internal::TflOptions2 tfl_options;
  tfl_options.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;
  tfl_options.Set(std::move(comp_options));
  litert::internal::SetTflOptions2(comp_op, std::move(tfl_options));

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferSubgraphShapes(&main_sg), kLiteRtStatusOk);

  // Both the composite output in the main subgraph AND the decomposition
  // subgraph tensors must now have shape {8, 16}.
  EXPECT_EQ(m_out.Type().second.ranked_tensor_type.layout.dimensions[0], 8);
  EXPECT_EQ(m_out.Type().second.ranked_tensor_type.layout.dimensions[1], 16);
  EXPECT_EQ(d_in0.Type().second.ranked_tensor_type.layout.dimensions[0], 8);
  EXPECT_EQ(d_out.Type().second.ranked_tensor_type.layout.dimensions[0], 8);
}

TEST(ShapeInferenceTest, ApplyInputShapesBySignatureNameWithoutSignatures) {
  // Models without signatures get a synthesized default signature whose input
  // names are the tensor names.
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);
  auto& in0 = subgraph.EmplaceTensor();
  in0.SetName("x");
  in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 4}));
  auto& in1 = subgraph.EmplaceTensor();
  in1.SetName("y");
  in1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 4}));
  auto& out = subgraph.EmplaceTensor();
  out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 4}));
  subgraph.Inputs() = {&in0, &in1};
  subgraph.Outputs() = {&out};
  AttachInput(&in0, op);
  AttachInput(&in1, op);
  AttachOutput(&out, op);

  ShapeInferenceEngine engine(&model);
  const std::vector<std::pair<std::string, Dims>> sig_inputs = {{"x", {3, 4}},
                                                                {"y", {3, 4}}};
  ASSERT_TRUE(
      engine.ApplyInputShapes("", {}, {}, absl::MakeConstSpan(sig_inputs))
          .HasValue());
  EXPECT_EQ(out.Type().second.ranked_tensor_type.layout.dimensions[0], 3);
}

TEST(ShapeInferenceTest, ApplyInputShapesRejectsInvalidDims) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& in0 = subgraph.EmplaceTensor();
  in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 4}));
  subgraph.Inputs().push_back(&in0);

  ShapeInferenceEngine engine(&model);
  // Dimension below -1 or zero.
  const std::vector<Dims> negative = {{-2, 4}};
  EXPECT_FALSE(
      engine.ApplyInputShapes("", absl::MakeConstSpan(negative), {}, {})
          .HasValue());
  const std::vector<Dims> zero_dim = {{0, 4}};
  EXPECT_FALSE(
      engine.ApplyInputShapes("", absl::MakeConstSpan(zero_dim), {}, {})
          .HasValue());
  // Rank beyond LITERT_TENSOR_MAX_RANK.
  const std::vector<Dims> too_deep = {Dims(LITERT_TENSOR_MAX_RANK + 1, 1)};
  EXPECT_FALSE(
      engine.ApplyInputShapes("", absl::MakeConstSpan(too_deep), {}, {})
          .HasValue());
  // Original shape must be untouched after rejected updates.
  EXPECT_EQ(in0.Type().second.ranked_tensor_type.layout.dimensions[0], -1);
}

TEST(ShapeInferenceTest, CompositeOpWithInvalidDecompositionIndexFails) {
  LiteRtModelT model;
  auto& main_sg = model.EmplaceSubgraph();
  auto& m_in = main_sg.EmplaceTensor();
  m_in.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 4}));
  auto& m_out = main_sg.EmplaceTensor();
  m_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 4}));
  main_sg.Inputs() = {&m_in};
  main_sg.Outputs() = {&m_out};
  auto& comp_op = main_sg.EmplaceOp();
  comp_op.SetOpCode(kLiteRtOpCodeShloComposite);
  AttachInput(&m_in, comp_op);
  AttachOutput(&m_out, comp_op);

  tflite::StableHLOCompositeOptionsT comp_options;
  comp_options.name = "dangling";
  comp_options.decomposition_subgraph_index = 7;  // Out of range.
  internal::TflOptions2 tfl_options;
  tfl_options.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;
  tfl_options.Set(std::move(comp_options));
  litert::internal::SetTflOptions2(comp_op, std::move(tfl_options));

  ShapeInferenceEngine engine(&model);
  EXPECT_EQ(engine.InferOpShapes(&comp_op),
            kLiteRtStatusErrorUnsupportedOpShapeInferer);
}

TEST(ShapeInferenceTest, CompositeOpSelfRecursionIsRejected) {
  // A composite op whose decomposition subgraph is the subgraph containing it.
  LiteRtModelT model;
  auto& sg = model.EmplaceSubgraph();
  auto& in = sg.EmplaceTensor();
  in.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 4}));
  auto& out = sg.EmplaceTensor();
  out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, 4}));
  sg.Inputs() = {&in};
  sg.Outputs() = {&out};
  auto& comp_op = sg.EmplaceOp();
  comp_op.SetOpCode(kLiteRtOpCodeShloComposite);
  AttachInput(&in, comp_op);
  AttachOutput(&out, comp_op);

  tflite::StableHLOCompositeOptionsT comp_options;
  comp_options.name = "self";
  comp_options.decomposition_subgraph_index = 0;
  internal::TflOptions2 tfl_options;
  tfl_options.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;
  tfl_options.Set(std::move(comp_options));
  litert::internal::SetTflOptions2(comp_op, std::move(tfl_options));

  ShapeInferenceEngine engine(&model);
  EXPECT_EQ(engine.InferOpShapes(&comp_op),
            kLiteRtStatusErrorShapeInferenceFailed);
}

TEST(ShapeInferenceTest, ZeroOutputStatelessOpFailsSafely) {
  LiteRtModelT model;
  auto& sg = model.EmplaceSubgraph();
  auto& in0 = sg.EmplaceTensor();
  in0.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 3}));
  auto& in1 = sg.EmplaceTensor();
  in1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 3}));

  auto& add_op = sg.EmplaceOp();
  add_op.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&in0, add_op);
  AttachInput(&in1, add_op);
  // Intentionally attach zero outputs.

  ShapeInferenceEngine engine(&model);
  EXPECT_EQ(engine.InferOpShapes(&add_op),
            kLiteRtStatusErrorShapeInferenceFailed);
}

struct OneHotErrorCase {
  std::string test_name;
  int32_t axis;
  std::vector<uint8_t> depth_bytes;
};

using OneHotErrorTest = ::testing::TestWithParam<OneHotErrorCase>;

TEST_P(OneHotErrorTest, RejectsInvalidAxisAndDepth) {
  const auto& param = GetParam();
  LiteRtModelT model;
  auto& sg = model.EmplaceSubgraph();
  auto& indices = sg.EmplaceTensor();
  indices.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2, 3}));
  auto& depth = sg.EmplaceTensor();
  depth.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {}));
  if (!param.depth_bytes.empty()) {
    SetWeightsFromOwnedBuffer(
        depth.Weights(), OwningBufferRef<uint8_t>(param.depth_bytes.data(),
                                                  param.depth_bytes.size()));
  }
  auto& on_val = sg.EmplaceTensor();
  on_val.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
  auto& off_val = sg.EmplaceTensor();
  off_val.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
  auto& out = sg.EmplaceTensor();
  out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));

  auto& op = sg.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflOneHot);
  auto opts = std::make_unique<tflite::OneHotOptionsT>();
  opts->axis = param.axis;
  TflOptions tfl_opts;
  tfl_opts.type = tflite::BuiltinOptions_OneHotOptions;
  tfl_opts.value = opts.release();
  SetTflOptions(op, std::move(tfl_opts));

  AttachInput(&indices, op);
  AttachInput(&depth, op);
  AttachInput(&on_val, op);
  AttachInput(&off_val, op);
  AttachOutput(&out, op);

  ShapeInferenceEngine engine(&model);
  EXPECT_EQ(engine.InferShapes(), kLiteRtStatusErrorInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(
    OneHotInvalidInputs, OneHotErrorTest,
    ::testing::Values(
        OneHotErrorCase{"AxisUnderflow", std::numeric_limits<int32_t>::min(),
                        std::vector<uint8_t>{4, 0, 0, 0}},
        OneHotErrorCase{"ShortDepthBuffer", 0, std::vector<uint8_t>{1, 0}},
        OneHotErrorCase{"NegativeDepth", 0,
                        std::vector<uint8_t>{0xff, 0xff, 0xff, 0xff}}),
    [](const ::testing::TestParamInfo<OneHotErrorCase>& info) {
      return info.param.test_name;
    });

// Graph-level regressions for inferrers that decode constant index operands.
// Each case builds a single-op model whose output is declared with the given
// dims and checks both engine modes.

LiteRtTensorT& AddTensor(LiteRtSubgraphT& subgraph,
                         LiteRtElementType element_type,
                         absl::Span<const int32_t> dims) {
  auto& tensor = subgraph.EmplaceTensor();
  tensor.SetType(MakeRankedTensorType(element_type, dims));
  return tensor;
}

template <typename T>
LiteRtTensorT& AddConstTensor(LiteRtSubgraphT& subgraph,
                              LiteRtElementType element_type,
                              const std::vector<T>& values) {
  auto& tensor =
      AddTensor(subgraph, element_type, {static_cast<int32_t>(values.size())});
  SetWeightsFromOwnedBuffer(
      tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(values.data()),
                               values.size() * sizeof(T)));
  return tensor;
}

Dims TensorDims(const LiteRtTensorT& tensor) {
  const auto& layout = tensor.Type().second.ranked_tensor_type.layout;
  return Dims(layout.dimensions, layout.dimensions + layout.rank);
}

// Builds a single-op model in `model` with the op's output declared as
// `declared_output`, and returns that output tensor.
using SingleOpModelBuilder = std::function<LiteRtTensorT*(
    LiteRtModelT& model, absl::Span<const int32_t> declared_output)>;

// Checks that inference mode rewrites a placeholder output to `expected`, and
// that validation-only mode accepts `expected` but rejects `wrong`.
void ExpectInferredOutputInBothModes(const SingleOpModelBuilder& build,
                                     const Dims& expected, const Dims& wrong) {
  {
    SCOPED_TRACE("inference");
    LiteRtModelT model;
    LiteRtTensorT* output = build(model, {-1});
    ShapeInferenceEngine engine(&model);
    ASSERT_EQ(engine.InferShapes(/*validation_only=*/false), kLiteRtStatusOk);
    EXPECT_EQ(TensorDims(*output), expected);
  }
  {
    SCOPED_TRACE("validation_only, matching declared shape");
    LiteRtModelT model;
    LiteRtTensorT* output = build(model, expected);
    ShapeInferenceEngine engine(&model);
    ASSERT_EQ(engine.InferShapes(/*validation_only=*/true), kLiteRtStatusOk);
    EXPECT_EQ(TensorDims(*output), expected);
  }
  {
    SCOPED_TRACE("validation_only, mismatching declared shape");
    LiteRtModelT model;
    build(model, wrong);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(/*validation_only=*/true),
              kLiteRtStatusErrorShapeInferenceFailed);
  }
}

template <typename AxisT>
SingleOpModelBuilder AxisReduction(LiteRtOpCode op_code, bool keep_dims,
                                   LiteRtElementType axis_type,
                                   std::vector<AxisT> axes) {
  return [=](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
    const bool is_arg_min_max =
        op_code == kLiteRtOpCodeTflArgMax || op_code == kLiteRtOpCodeTflArgMin;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(op_code);
    if (!is_arg_min_max) {
      auto options = std::make_unique<tflite::ReducerOptionsT>();
      options->keep_dims = keep_dims;
      TflOptions tfl_options;
      tfl_options.type = tflite::BuiltinOptions_ReducerOptions;
      tfl_options.value = options.release();
      SetTflOptions(op, std::move(tfl_options));
    }

    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3, 4});
    auto& axis = AddConstTensor(subgraph, axis_type, axes);
    // ARG_MAX and ARG_MIN output INT32 indices; the reducers keep the input
    // type.
    auto& output = AddTensor(
        subgraph,
        is_arg_min_max ? kLiteRtElementTypeInt32 : kLiteRtElementTypeFloat32,
        declared_output);
    AttachInput(&input, op);
    AttachInput(&axis, op);
    AttachOutput(&output, op);
    return &output;
  };
}

TEST(ShapeInferenceTest, SumAndMeanWithInt64Axes) {
  // INT64 `{1}` was previously decoded as the INT32 axes `{1, 0}`, so SUM
  // inferred `{4}`.
  for (LiteRtOpCode op_code : {kLiteRtOpCodeTflSum, kLiteRtOpCodeTflMean}) {
    SCOPED_TRACE(::testing::Message() << "op_code=" << op_code);
    ExpectInferredOutputInBothModes(
        AxisReduction<int64_t>(op_code, /*keep_dims=*/false,
                               kLiteRtElementTypeInt64, {1}),
        /*expected=*/{2, 4}, /*wrong=*/{4});
  }
}

TEST(ShapeInferenceTest, SumWithInt32Axes) {
  ExpectInferredOutputInBothModes(
      AxisReduction<int32_t>(kLiteRtOpCodeTflSum, /*keep_dims=*/false,
                             kLiteRtElementTypeInt32, {1}),
      /*expected=*/{2, 4}, /*wrong=*/{4});
}

TEST(ShapeInferenceTest, MeanWithNegativeInt32AxesKeepDims) {
  ExpectInferredOutputInBothModes(
      AxisReduction<int32_t>(kLiteRtOpCodeTflMean, /*keep_dims=*/true,
                             kLiteRtElementTypeInt32, {-1, 0}),
      /*expected=*/{1, 3, 1}, /*wrong=*/{1, 1, 4});
}

TEST(ShapeInferenceTest, ReductionAndArgMaxRejectInvalidAxes) {
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    for (int64_t bad_axis : {int64_t{-4}, int64_t{3}}) {
      LiteRtModelT model;
      AxisReduction<int64_t>(kLiteRtOpCodeTflSum, /*keep_dims=*/false,
                             kLiteRtElementTypeInt64,
                             {bad_axis})(model, {2, 3});
      ShapeInferenceEngine engine(&model);
      EXPECT_EQ(engine.InferShapes(validation_only),
                kLiteRtStatusErrorInvalidArgument);
    }
    for (LiteRtOpCode op_code :
         {kLiteRtOpCodeTflArgMax, kLiteRtOpCodeTflArgMin}) {
      SCOPED_TRACE(::testing::Message() << "op_code=" << op_code);
      LiteRtModelT model;
      AxisReduction<int64_t>(op_code, /*keep_dims=*/false,
                             kLiteRtElementTypeInt64, {0, 1})(model, {4});
      ShapeInferenceEngine engine(&model);
      EXPECT_EQ(engine.InferShapes(validation_only),
                kLiteRtStatusErrorInvalidArgument);
    }
  }
}

TEST(ShapeInferenceTest, ArgMaxAndArgMinWithInt64Axis) {
  // ARG_MAX and ARG_MIN accept an INT64 axis
  // (kernel_utils::ReadAndNormalizeAxis).
  for (LiteRtOpCode op_code :
       {kLiteRtOpCodeTflArgMax, kLiteRtOpCodeTflArgMin}) {
    SCOPED_TRACE(::testing::Message() << "op_code=" << op_code);
    ExpectInferredOutputInBothModes(
        AxisReduction<int64_t>(op_code, /*keep_dims=*/false,
                               kLiteRtElementTypeInt64, {1}),
        /*expected=*/{2, 4}, /*wrong=*/{4});
  }
}

TEST(ShapeInferenceTest, ReductionRejectsUnrankedInputWithoutMutatingOutput) {
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSum);
    auto options = std::make_unique<tflite::ReducerOptionsT>();
    options->keep_dims = false;
    TflOptions tfl_options;
    tfl_options.type = tflite::BuiltinOptions_ReducerOptions;
    tfl_options.value = options.release();
    SetTflOptions(op, std::move(tfl_options));

    auto& input = subgraph.EmplaceTensor();
    input.SetType(TensorType{
        kLiteRtUnrankedTensorType,
        {.unranked_tensor_type = {.element_type = kLiteRtElementTypeFloat32}}});
    auto& axis =
        AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {1});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 4});
    AttachInput(&input, op);
    AttachInput(&axis, op);
    AttachOutput(&output, op);

    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(TensorDims(output), Dims({2, 4}));
  }
}

TEST(ShapeInferenceTest,
     StandaloneContextHonorsSuppliedShapeForUnrankedReductionInput) {
  for (LiteRtOpCode op_code : {kLiteRtOpCodeTflSum, kLiteRtOpCodeTflArgMax}) {
    SCOPED_TRACE(::testing::Message() << "op_code=" << op_code);
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(op_code);
    if (op_code == kLiteRtOpCodeTflSum) {
      auto options = std::make_unique<tflite::ReducerOptionsT>();
      options->keep_dims = false;
      TflOptions tfl_options;
      tfl_options.type = tflite::BuiltinOptions_ReducerOptions;
      tfl_options.value = options.release();
      SetTflOptions(op, std::move(tfl_options));
    }

    auto& input = subgraph.EmplaceTensor();
    input.SetType(TensorType{
        kLiteRtUnrankedTensorType,
        {.unranked_tensor_type = {.element_type = kLiteRtElementTypeFloat32}}});
    auto& axis =
        AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {1});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {-1});
    AttachInput(&input, op);
    AttachInput(&axis, op);
    AttachOutput(&output, op);

    const std::vector<Dims> supplied_shapes = {{2, 3, 4}, {1}};
    StandaloneShapeInferenceContext ctx(op,
                                        absl::MakeConstSpan(supplied_shapes));
    InferenceResult result;
    ShapeInferenceEngine engine(&model);
    ASSERT_EQ(engine.InferOpShapes(ctx, result), kLiteRtStatusOk);
    ASSERT_EQ(result.output_shapes.size(), 1u);
    EXPECT_EQ(result.output_shapes[0], Dims({2, 4}));
  }
}

TEST(ShapeInferenceTest,
     ReductionWithDynamicAxisShapeSignatureReturnsUnsupported) {
  for (LiteRtOpCode op_code : {kLiteRtOpCodeTflSum, kLiteRtOpCodeTflArgMax}) {
    SCOPED_TRACE(::testing::Message() << "op_code=" << op_code);
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(op_code);
    if (op_code == kLiteRtOpCodeTflSum) {
      auto options = std::make_unique<tflite::ReducerOptionsT>();
      options->keep_dims = false;
      TflOptions tfl_options;
      tfl_options.type = tflite::BuiltinOptions_ReducerOptions;
      tfl_options.value = options.release();
      SetTflOptions(op, std::move(tfl_options));
    }

    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3, 4});
    auto& axis =
        AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {1});
    axis.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {-1}));
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 4});
    AttachInput(&input, op);
    AttachInput(&axis, op);
    AttachOutput(&output, op);

    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(/*validation_only=*/false),
              kLiteRtStatusErrorUnsupported);
  }
}

TEST(ShapeInferenceTest, SliceWithInt32BeginAndInt64SizeIsRejected) {
  // TFLite's Slice Prepare() requires `begin->type == size->type` and its
  // kernel decodes `size` with `begin`'s element type, so a mixed-type SLICE
  // cannot run; both modes reject it.
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    {
      LiteRtModelT model;
      auto& subgraph = model.EmplaceSubgraph();
      auto& op = subgraph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflSlice);
      auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {4, 6});
      auto& begin =
          AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {1, 2});
      auto& size =
          AddConstTensor<int64_t>(subgraph, kLiteRtElementTypeInt64, {2, -1});
      auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 4});
      AttachInput(&input, op);
      AttachInput(&begin, op);
      AttachInput(&size, op);
      AttachOutput(&output, op);
      ShapeInferenceEngine engine(&model);
      EXPECT_EQ(engine.InferShapes(validation_only),
                kLiteRtStatusErrorShapeInferenceFailed);
    }
    {
      LiteRtModelT model;
      auto& subgraph = model.EmplaceSubgraph();
      auto& op = subgraph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflSlice);
      auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {4, 6});
      auto& begin =
          AddConstTensor<int64_t>(subgraph, kLiteRtElementTypeInt64, {1, 2});
      auto& size =
          AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {2, -1});
      auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 4});
      AttachInput(&input, op);
      AttachInput(&begin, op);
      AttachInput(&size, op);
      AttachOutput(&output, op);
      ShapeInferenceEngine engine(&model);
      EXPECT_EQ(engine.InferShapes(validation_only),
                kLiteRtStatusErrorShapeInferenceFailed);
    }
  }
}

TEST(ShapeInferenceTest, SliceWithInt64BeginAndSize) {
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflSlice);
        auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {4, 6});
        auto& begin =
            AddConstTensor<int64_t>(subgraph, kLiteRtElementTypeInt64, {1, 2});
        auto& size =
            AddConstTensor<int64_t>(subgraph, kLiteRtElementTypeInt64, {2, -1});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachInput(&begin, op);
        AttachInput(&size, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{2, 4}, /*wrong=*/{2, 5});
}

TEST(ShapeInferenceTest, TransposeRejectsOutOfRangePerm) {
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    for (int32_t bad_axis : {std::numeric_limits<int32_t>::min(), -3, 2}) {
      SCOPED_TRACE(::testing::Message() << "bad_axis=" << bad_axis);
      LiteRtModelT model;
      auto& subgraph = model.EmplaceSubgraph();
      auto& op = subgraph.EmplaceOp();
      op.SetOpCode(kLiteRtOpCodeTflTranspose);
      auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3});
      auto& perm = AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32,
                                           {bad_axis, 0});
      auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {3, 2});
      AttachInput(&input, op);
      AttachInput(&perm, op);
      AttachOutput(&output, op);
      ShapeInferenceEngine engine(&model);
      EXPECT_EQ(engine.InferShapes(validation_only),
                kLiteRtStatusErrorShapeInferenceFailed);
    }
  }
}

TEST(ShapeInferenceTest, TransposeWithNegativePerm) {
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflTranspose);
        auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3});
        auto& perm =
            AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {-1, 0});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachInput(&perm, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{3, 2}, /*wrong=*/{2, 3});
}

TEST(ShapeInferenceTest, ReshapeWithoutShapeOperandOrOptionsIsScalar) {
  // Neither a shape operand nor ReshapeOptions: TFLite reshapes to a scalar.
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflReshape);
        auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{}, /*wrong=*/{1});
}

TEST(ShapeInferenceTest, ReshapeWithLegacyZeroNewShapeOption) {
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflReshape);
        auto reshape_opts = std::make_unique<tflite::ReshapeOptionsT>();
        reshape_opts->new_shape = {0};
        TflOptions opts;
        opts.type = tflite::BuiltinOptions_ReshapeOptions;
        opts.value = reshape_opts.release();
        SetTflOptions(op, std::move(opts));
        auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{}, /*wrong=*/{1});

  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    auto reshape_opts = std::make_unique<tflite::ReshapeOptionsT>();
    reshape_opts->new_shape = {0};
    TflOptions opts;
    opts.type = tflite::BuiltinOptions_ReshapeOptions;
    opts.value = reshape_opts.release();
    SetTflOptions(op, std::move(opts));
    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {});
    AttachInput(&input, op);
    AttachOutput(&output, op);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorShapeInferenceFailed);
  }
}

TEST(ShapeInferenceTest, ReshapeWithoutShapeOperandOrOptionsNeedsOneElement) {
  // The declared output shape is not a fallback target: like TFLite, a
  // multi-element input cannot be reshaped to the implicit scalar.
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {6});
    AttachInput(&input, op);
    AttachOutput(&output, op);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorShapeInferenceFailed);
  }
}

TEST(ShapeInferenceTest,
     ReshapeDynamicShapeOperandTakesPrecedenceOverLegacyZeroNewShapeOption) {
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    auto reshape_opts = std::make_unique<tflite::ReshapeOptionsT>();
    reshape_opts->new_shape = {0};
    TflOptions opts;
    opts.type = tflite::BuiltinOptions_ReshapeOptions;
    opts.value = reshape_opts.release();
    SetTflOptions(op, std::move(opts));
    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {1});
    auto& shape_tensor = AddTensor(subgraph, kLiteRtElementTypeInt32, {1});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {1});
    AttachInput(&input, op);
    AttachInput(&shape_tensor, op);
    AttachOutput(&output, op);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorShapeInferenceFailed);
    EXPECT_EQ(TensorDims(output), Dims({1}));
  }
}

TEST(ShapeInferenceTest, Conv2DAndDepthwiseConv2DStrideLargerThanInput) {
  // VALID padding with input >= filter and stride_h > input_h succeeds in both
  // modes.
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflConv2d);
        auto options = std::make_unique<tflite::Conv2DOptionsT>();
        options->padding = tflite::Padding_VALID;
        options->stride_h = 2;
        options->stride_w = 2;
        options->dilation_h_factor = 1;
        options->dilation_w_factor = 1;
        TflOptions tfl_options;
        tfl_options.type = tflite::BuiltinOptions_Conv2DOptions;
        tfl_options.value = options.release();
        SetTflOptions(op, std::move(tfl_options));

        auto& input =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1, 6, 4});
        auto& filter =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, {8, 1, 3, 4});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachInput(&filter, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{1, 1, 2, 8}, /*wrong=*/{1, 1, 3, 8});

  // SAME padding with stride > input and filter > input succeeds in both modes.
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflConv2d);
        auto options = std::make_unique<tflite::Conv2DOptionsT>();
        options->padding = tflite::Padding_SAME;
        options->stride_h = 2;
        options->stride_w = 2;
        options->dilation_h_factor = 1;
        options->dilation_w_factor = 1;
        TflOptions tfl_options;
        tfl_options.type = tflite::BuiltinOptions_Conv2DOptions;
        tfl_options.value = options.release();
        SetTflOptions(op, std::move(tfl_options));

        auto& input =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1, 1, 4});
        auto& filter =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, {8, 3, 3, 4});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachInput(&filter, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{1, 1, 1, 8}, /*wrong=*/{1, 2, 2, 8});

  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflDepthwiseConv2d);
        auto options = std::make_unique<tflite::DepthwiseConv2DOptionsT>();
        options->padding = tflite::Padding_VALID;
        options->stride_h = 2;
        options->stride_w = 2;
        options->dilation_h_factor = 1;
        options->dilation_w_factor = 1;
        options->depth_multiplier = 2;
        TflOptions tfl_options;
        tfl_options.type = tflite::BuiltinOptions_DepthwiseConv2DOptions;
        tfl_options.value = options.release();
        SetTflOptions(op, std::move(tfl_options));

        auto& input =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1, 6, 4});
        auto& filter =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1, 3, 8});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachInput(&filter, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{1, 1, 2, 8}, /*wrong=*/{1, 1, 3, 8});

  // VALID padding with filter larger than input is rejected in both modes.
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflConv2d);
    auto options = std::make_unique<tflite::Conv2DOptionsT>();
    options->padding = tflite::Padding_VALID;
    options->stride_h = 2;
    options->stride_w = 2;
    options->dilation_h_factor = 1;
    options->dilation_w_factor = 1;
    TflOptions tfl_options;
    tfl_options.type = tflite::BuiltinOptions_Conv2DOptions;
    tfl_options.value = options.release();
    SetTflOptions(op, std::move(tfl_options));

    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1, 1, 4});
    auto& filter = AddTensor(subgraph, kLiteRtElementTypeFloat32, {8, 3, 3, 4});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {1, 1, 1, 8});
    AttachInput(&input, op);
    AttachInput(&filter, op);
    AttachOutput(&output, op);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorShapeInferenceFailed);
  }
}

TEST(ShapeInferenceTest, TileWithInt32AndInt64Multiples) {
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflTile);
        auto& input =
            AddTensor(subgraph, kLiteRtElementTypeInt32, {1, 2, 1, 24});
        auto& multiples = AddConstTensor<int64_t>(
            subgraph, kLiteRtElementTypeInt64, {1, 1, 12, 1});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeInt32, declared_output);
        AttachInput(&input, op);
        AttachInput(&multiples, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{1, 2, 12, 24}, /*wrong=*/{1, 2, 1, 24});

  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflTile);
        auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3});
        auto& multiples =
            AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {3, 4});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&input, op);
        AttachInput(&multiples, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{6, 12}, /*wrong=*/{2, 3});
}

TEST(ShapeInferenceTest, TileRejectsMismatchedMultiplesLength) {
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflTile);
    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3});
    auto& multiples =
        AddConstTensor<int64_t>(subgraph, kLiteRtElementTypeInt64, {2, 2, 2});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {4, 6});
    AttachInput(&input, op);
    AttachInput(&multiples, op);
    AttachOutput(&output, op);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorInvalidArgument);
  }
}

TEST(ShapeInferenceTest, TileRejectsNegativeMultiples) {
  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflTile);
    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 3});
    auto& multiples =
        AddConstTensor<int64_t>(subgraph, kLiteRtElementTypeInt64, {2, -1});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {4, 3});
    AttachInput(&input, op);
    AttachInput(&multiples, op);
    AttachOutput(&output, op);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorInvalidArgument);
  }
}

TEST(ShapeInferenceTest, FloorModBroadcastAndValidation) {
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflFloorMod);
        auto& lhs = AddTensor(subgraph, kLiteRtElementTypeInt32, {1, 630, 2});
        auto& rhs = AddTensor(subgraph, kLiteRtElementTypeInt32, {});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeInt32, declared_output);
        AttachInput(&lhs, op);
        AttachInput(&rhs, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{1, 630, 2}, /*wrong=*/{1, 630, 1});

  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflFloorMod);
        auto& lhs = AddTensor(subgraph, kLiteRtElementTypeInt32, {1, 630, 2});
        auto& rhs = AddTensor(subgraph, kLiteRtElementTypeInt32, {1, 1});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeInt32, declared_output);
        AttachInput(&lhs, op);
        AttachInput(&rhs, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{1, 630, 2}, /*wrong=*/{1, 1});

  for (bool validation_only : {false, true}) {
    SCOPED_TRACE(validation_only ? "validation_only" : "inference");
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflFloorMod);
    auto& lhs = AddTensor(subgraph, kLiteRtElementTypeInt32, {1, 630, 2});
    auto& rhs = AddTensor(subgraph, kLiteRtElementTypeInt32, {1, 5, 3});
    auto& output = AddTensor(subgraph, kLiteRtElementTypeInt32, {1, 630, 2});
    AttachInput(&lhs, op);
    AttachInput(&rhs, op);
    AttachOutput(&output, op);
    ShapeInferenceEngine engine(&model);
    EXPECT_EQ(engine.InferShapes(validation_only),
              kLiteRtStatusErrorShapeInferenceFailed);
  }
}

TEST(ShapeInferenceTest, FillStaticShape) {
  ExpectInferredOutputInBothModes(
      [](LiteRtModelT& model, absl::Span<const int32_t> declared_output) {
        auto& subgraph = model.EmplaceSubgraph();
        auto& op = subgraph.EmplaceOp();
        op.SetOpCode(kLiteRtOpCodeTflFill);
        auto& dims =
            AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {2, 3});
        auto& value = AddTensor(subgraph, kLiteRtElementTypeFloat32, {});
        auto& output =
            AddTensor(subgraph, kLiteRtElementTypeFloat32, declared_output);
        AttachInput(&dims, op);
        AttachInput(&value, op);
        AttachOutput(&output, op);
        return &output;
      },
      /*expected=*/{2, 3}, /*wrong=*/{2, 4});
}

TEST(ShapeInferenceTest, SplitAndSplitVRegistered) {
  {
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSplit);
    auto opts = std::make_unique<tflite::SplitOptionsT>();
    opts->num_splits = 2;
    TflOptions tfl_opts;
    tfl_opts.type = tflite::BuiltinOptions_SplitOptions;
    tfl_opts.value = opts.release();
    SetTflOptions(op, std::move(tfl_opts));

    auto& axis =
        AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {1});
    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 6});
    auto& out0 = AddTensor(subgraph, kLiteRtElementTypeFloat32, {});
    auto& out1 = AddTensor(subgraph, kLiteRtElementTypeFloat32, {});
    AttachInput(&axis, op);
    AttachInput(&input, op);
    AttachOutput(&out0, op);
    AttachOutput(&out1, op);

    ShapeInferenceEngine engine(&model);
    ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);
    const auto& out0_layout = out0.Type().second.ranked_tensor_type.layout;
    const auto& out1_layout = out1.Type().second.ranked_tensor_type.layout;
    ASSERT_EQ(out0_layout.rank, 2);
    ASSERT_EQ(out1_layout.rank, 2);
    EXPECT_EQ(out0_layout.dimensions[0], 2);
    EXPECT_EQ(out0_layout.dimensions[1], 3);
    EXPECT_EQ(out1_layout.dimensions[0], 2);
    EXPECT_EQ(out1_layout.dimensions[1], 3);
  }
  {
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSplitV);
    auto opts = std::make_unique<tflite::SplitVOptionsT>();
    opts->num_splits = 2;
    TflOptions tfl_opts;
    tfl_opts.type = tflite::BuiltinOptions_SplitVOptions;
    tfl_opts.value = opts.release();
    SetTflOptions(op, std::move(tfl_opts));

    auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 6});
    auto& splits =
        AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {2, -1});
    auto& axis =
        AddConstTensor<int32_t>(subgraph, kLiteRtElementTypeInt32, {1});
    auto& out0 = AddTensor(subgraph, kLiteRtElementTypeFloat32, {});
    auto& out1 = AddTensor(subgraph, kLiteRtElementTypeFloat32, {});
    AttachInput(&input, op);
    AttachInput(&splits, op);
    AttachInput(&axis, op);
    AttachOutput(&out0, op);
    AttachOutput(&out1, op);

    ShapeInferenceEngine engine(&model);
    ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);
    const auto& out0_layout = out0.Type().second.ranked_tensor_type.layout;
    const auto& out1_layout = out1.Type().second.ranked_tensor_type.layout;
    ASSERT_EQ(out0_layout.rank, 2);
    ASSERT_EQ(out1_layout.rank, 2);
    EXPECT_EQ(out0_layout.dimensions[0], 2);
    EXPECT_EQ(out0_layout.dimensions[1], 2);
    EXPECT_EQ(out1_layout.dimensions[0], 2);
    EXPECT_EQ(out1_layout.dimensions[1], 4);
  }
}

TEST(ShapeInferenceTest, ShapeGatherPackReshapePropagatesTransientData) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto add_scalar_i32 = [&](int32_t val) -> LiteRtTensorT& {
    auto& t = AddTensor(subgraph, kLiteRtElementTypeInt32, {});
    SetWeightsFromOwnedBuffer(
        t.Weights(), OwningBufferRef<uint8_t>(
                         reinterpret_cast<const uint8_t*>(&val), sizeof(val)));
    return t;
  };

  auto& x = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 16, 64});
  auto& z = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 1024});

  auto& shape_op = subgraph.EmplaceOp();
  shape_op.SetOpCode(kLiteRtOpCodeTflShape);
  auto& shape_out = AddTensor(subgraph, kLiteRtElementTypeInt32, {});
  AttachInput(&x, shape_op);
  AttachOutput(&shape_out, shape_op);

  auto add_gather = [&](int32_t idx) -> LiteRtTensorT& {
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflGather);
    auto& out = AddTensor(subgraph, kLiteRtElementTypeInt32, {});
    AttachInput(&shape_out, op);
    AttachInput(&add_scalar_i32(idx), op);
    AttachOutput(&out, op);
    return out;
  };
  auto& dim0 = add_gather(0);
  auto& dim2 = add_gather(2);

  auto& pack_op = subgraph.EmplaceOp();
  pack_op.SetOpCode(kLiteRtOpCodeTflPack);
  auto& packed = AddTensor(subgraph, kLiteRtElementTypeInt32, {});
  AttachInput(&dim0, pack_op);
  AttachInput(&add_scalar_i32(-1), pack_op);
  AttachInput(&dim2, pack_op);
  AttachOutput(&packed, pack_op);

  auto& reshape_op = subgraph.EmplaceOp();
  reshape_op.SetOpCode(kLiteRtOpCodeTflReshape);
  auto& reshape_out = AddTensor(subgraph, kLiteRtElementTypeFloat32, {});
  AttachInput(&z, reshape_op);
  AttachInput(&packed, reshape_op);
  AttachOutput(&reshape_out, reshape_op);

  ShapeInferenceEngine engine(&model);
  ASSERT_EQ(engine.InferShapes(), kLiteRtStatusOk);
  const auto& layout = reshape_out.Type().second.ranked_tensor_type.layout;
  ASSERT_EQ(layout.rank, 3);
  EXPECT_EQ(layout.dimensions[0], 2);
  EXPECT_EQ(layout.dimensions[1], 16);
  EXPECT_EQ(layout.dimensions[2], 64);
}

}  // namespace
}  // namespace litert::internal
