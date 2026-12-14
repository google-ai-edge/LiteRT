// Copyright 2025 Google LLC.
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

#include "litert/test/generators/graph_helpers.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_rng.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_layout.h"
#include "litert/core/model/model.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/generators/common.h"
#include "litert/test/matchers.h"
#include "litert/test/simple_buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tflite/converter/schema/schema_generated.h"
#include "tflite/types/half.h"

namespace litert::testing {
namespace {

using ::litert::internal::GetTflOptions;
using ::litert::internal::TflOptions;
using ::testing::AllOf;
using ::testing::AnyOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::FloatEq;
using ::testing::Ge;
using ::testing::Le;
using ::testing::Pair;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::litert::IsError;
using ::testing::litert::IsOkAndHolds;

TEST(GraphHelpersTest, TestSingleOpModel) {
  TensorDetails lhs = {{1, 2, 3}, kLiteRtElementTypeInt32, "lhs"};

  TensorDetails rhs = {
      {}, kLiteRtElementTypeInt32, "cst", MakeBufferRef<int32_t>({1})};

  TensorDetails output = {{1, 2, 3}, kLiteRtElementTypeInt32, "output"};

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtModelT::Ptr model,
      SingleOpModel<kLiteRtOpCodeTflAdd>(
          {std::move(lhs), std::move(rhs)}, {std::move(output)},
          tflite::ActivationFunctionType_NONE, false));

  ASSERT_EQ(model->NumSubgraphs(), 1);
  const LiteRtSubgraphT& sg = model->Subgraph(0);
  {
    EXPECT_EQ(sg.Inputs().size(), 1);
    EXPECT_EQ(sg.Inputs()[0]->Name(), "lhs");

    EXPECT_EQ(sg.Outputs().size(), 1);
    EXPECT_EQ(sg.Outputs()[0]->Name(), "output");

    ASSERT_EQ(sg.Tensors().size(), 3);
  }

  {
    ASSERT_EQ(sg.Ops().size(), 1);
    const LiteRtOpT& op = sg.Op(0);
    EXPECT_EQ(op.OpCode(), kLiteRtOpCodeTflAdd);
    EXPECT_THAT(GetOpVersion(*model, op), IsOkAndHolds(1));
    const TflOptions& tfl_opts = GetTflOptions(op);
    ASSERT_EQ(tfl_opts.type, tflite::BuiltinOptions_AddOptions);
    const tflite::AddOptionsT* add_opts = tfl_opts.AsAddOptions();
    ASSERT_NE(add_opts, nullptr);
    EXPECT_EQ(add_opts->fused_activation_function,
              tflite::ActivationFunctionType_NONE);
    EXPECT_EQ(add_opts->pot_scale_int16, false);
    EXPECT_EQ(op.NumInputs(), 2);
    EXPECT_EQ(op.NumOutputs(), 1);
  }

  {
    const LiteRtTensorT& lhs_tensor = sg.Tensor(0);
    EXPECT_EQ(lhs_tensor.Name(), "lhs");
  }

  {
    const LiteRtTensorT& rhs_tensor = sg.Tensor(1);
    EXPECT_EQ(rhs_tensor.Name(), "cst");
    EXPECT_EQ(rhs_tensor.Weights().Buffer().Size(), sizeof(int32_t));
  }

  {
    const LiteRtTensorT& output_tensor = sg.Tensor(2);
    EXPECT_EQ(output_tensor.Name(), "output");
  }
}

TEST(GraphHelpersTest, SingleOpModelPropagatesOpVersion) {
  TensorDetails input = {{1, 3}, kLiteRtElementTypeFloat32, "input"};
  TensorDetails output = {{1, 3}, kLiteRtElementTypeFloat32, "output"};

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtModelT::Ptr model,
      SingleOpModel<kLiteRtOpCodeTflRelu>({std::move(input)},
                                          {std::move(output)}, OpVersion{2}));

  ASSERT_EQ(model->NumSubgraphs(), 1);
  const LiteRtSubgraphT& sg = model->Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  const LiteRtOpT& op = sg.Op(0);
  EXPECT_EQ(op.OpCode(), kLiteRtOpCodeTflRelu);
  EXPECT_THAT(GetOpVersion(*model, op), IsOkAndHolds(2));
}

TEST(GraphHelpersTest, SingleOpModelPropagatesOpVersionWithVariadicOptions) {
  TensorDetails lhs = {{1, 2}, kLiteRtElementTypeFloat32, "lhs"};
  TensorDetails rhs = {{1, 2}, kLiteRtElementTypeFloat32, "rhs"};
  TensorDetails output = {{1, 2}, kLiteRtElementTypeFloat32, "output"};

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtModelT::Ptr model,
      SingleOpModel<kLiteRtOpCodeTflAdd>(
          {std::move(lhs), std::move(rhs)}, {std::move(output)}, OpVersion{2},
          tflite::ActivationFunctionType_RELU, /*pot_scale_int16=*/true));

  ASSERT_EQ(model->NumSubgraphs(), 1);
  const LiteRtSubgraphT& sg = model->Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  const LiteRtOpT& op = sg.Op(0);
  EXPECT_EQ(op.OpCode(), kLiteRtOpCodeTflAdd);
  EXPECT_THAT(GetOpVersion(*model, op), IsOkAndHolds(2));
  const tflite::AddOptionsT* add_opts = GetTflOptions(op).AsAddOptions();
  ASSERT_NE(add_opts, nullptr);
  EXPECT_EQ(add_opts->fused_activation_function,
            tflite::ActivationFunctionType_RELU);
  EXPECT_TRUE(add_opts->pot_scale_int16);
}

TEST(GraphHelpersTest, SingleOpModelRejectsNonPositiveOpVersion) {
  TensorDetails input = {{1, 2}, kLiteRtElementTypeFloat32, "input"};
  TensorDetails output = {{1, 2}, kLiteRtElementTypeFloat32, "output"};

  EXPECT_THAT(SingleOpModel<kLiteRtOpCodeTflRelu>(
                  {std::move(input)}, {std::move(output)}, OpVersion{0}),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(GraphHelpersTest, SingleOpModelWithOptionsSetsTypedOptionsAndVersion) {
  TensorDetails lhs = {{1, 2}, kLiteRtElementTypeFloat32, "lhs"};
  TensorDetails rhs = {{1, 2}, kLiteRtElementTypeFloat32, "rhs"};
  TensorDetails output = {{1, 2}, kLiteRtElementTypeFloat32, "output"};
  tflite::AddOptionsT opts;
  opts.fused_activation_function = tflite::ActivationFunctionType_RELU;
  opts.pot_scale_int16 = true;

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtModelT::Ptr model,
      SingleOpModelWithOptions<kLiteRtOpCodeTflAdd>(
          {std::move(lhs), std::move(rhs)}, {std::move(output)},
          std::move(opts), OpVersion{3}));

  ASSERT_EQ(model->NumSubgraphs(), 1);
  const LiteRtSubgraphT& sg = model->Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  const LiteRtOpT& op = sg.Op(0);
  EXPECT_EQ(op.OpCode(), kLiteRtOpCodeTflAdd);
  EXPECT_THAT(GetOpVersion(*model, op), IsOkAndHolds(3));
  const tflite::AddOptionsT* add_opts = GetTflOptions(op).AsAddOptions();
  ASSERT_NE(add_opts, nullptr);
  EXPECT_EQ(add_opts->fused_activation_function,
            tflite::ActivationFunctionType_RELU);
  EXPECT_TRUE(add_opts->pot_scale_int16);
}

TEST(GraphHelpersTest, SingleOpModelWithOptionsDefaultsToVersionOne) {
  TensorDetails lhs = {{1, 2}, kLiteRtElementTypeFloat32, "lhs"};
  TensorDetails rhs = {{1, 2}, kLiteRtElementTypeFloat32, "rhs"};
  TensorDetails output = {{1, 2}, kLiteRtElementTypeFloat32, "output"};
  tflite::AddOptionsT opts;

  LITERT_ASSERT_OK_AND_ASSIGN(LiteRtModelT::Ptr model,
                              SingleOpModelWithOptions<kLiteRtOpCodeTflAdd>(
                                  {std::move(lhs), std::move(rhs)},
                                  {std::move(output)}, std::move(opts)));

  ASSERT_EQ(model->NumSubgraphs(), 1);
  const LiteRtSubgraphT& sg = model->Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(*model, sg.Op(0)), IsOkAndHolds(1));
}

TEST(GraphHelpersTest, SingleOpModelPreservesInputAndOutputQuantization) {
  TensorDetails lhs = {{2, 3}, kLiteRtElementTypeInt8, "lhs"};
  TensorDetails rhs = {{2, 3}, kLiteRtElementTypeInt8, "rhs"};
  TensorDetails output = {{2, 3}, kLiteRtElementTypeInt8, "output"};
  MaybeSetTensorDetailsQuant<int8_t>(lhs, AffineQuantSpec{0.05f, -3});
  MaybeSetTensorDetailsQuant<int8_t>(rhs, AffineQuantSpec{0.025f, 4});
  MaybeSetTensorDetailsQuant<int8_t>(output, AffineQuantSpec{0.1f, -1});

  LITERT_ASSERT_OK_AND_ASSIGN(
      LiteRtModelT::Ptr model,
      SingleOpModel<kLiteRtOpCodeTflAdd>(
          {std::move(lhs), std::move(rhs)}, {std::move(output)},
          tflite::ActivationFunctionType_NONE, false));

  ASSERT_EQ(model->NumSubgraphs(), 1);
  const LiteRtSubgraphT& sg = model->Subgraph(0);
  ASSERT_EQ(sg.Inputs().size(), 2);
  ASSERT_EQ(sg.Outputs().size(), 1);

  const Quantization& lhs_q = sg.Inputs()[0]->Qparams();
  ASSERT_EQ(lhs_q.first, kLiteRtQuantizationPerTensor);
  EXPECT_THAT(lhs_q.second.per_tensor.scale, FloatEq(0.05f));
  EXPECT_EQ(lhs_q.second.per_tensor.zero_point, -3);

  const Quantization& rhs_q = sg.Inputs()[1]->Qparams();
  ASSERT_EQ(rhs_q.first, kLiteRtQuantizationPerTensor);
  EXPECT_THAT(rhs_q.second.per_tensor.scale, FloatEq(0.025f));
  EXPECT_EQ(rhs_q.second.per_tensor.zero_point, 4);

  const Quantization& out_q = sg.Outputs()[0]->Qparams();
  ASSERT_EQ(out_q.first, kLiteRtQuantizationPerTensor);
  EXPECT_THAT(out_q.second.per_tensor.scale, FloatEq(0.1f));
  EXPECT_EQ(out_q.second.per_tensor.zero_point, -1);
}

TEST(GraphHelpersTest, OpDetailsSupportsNonConstCopyConstruction) {
  OpDetails<kLiteRtOpCodeTflAdd> original(tflite::ActivationFunctionType_RELU6,
                                          /*pot_scale_int16=*/true);

  OpDetails<kLiteRtOpCodeTflAdd> copied(original);

  TflOptions opts = copied.MakeTflOptions();
  const tflite::AddOptionsT* add_opts = opts.AsAddOptions();
  ASSERT_NE(add_opts, nullptr);
  EXPECT_EQ(add_opts->fused_activation_function,
            tflite::ActivationFunctionType_RELU6);
  EXPECT_TRUE(add_opts->pot_scale_int16);
}

TEST(GraphHelpersTest, MaybeSetQuantAppliesOnlyToQuantizedIntegerTypes) {
  litert::tensor::TensorHandle int8_tensor = litert::tensor::Create(
      "i8", litert::tensor::ApiType<int8_t>::value, {2, 2});
  litert::tensor::TensorHandle int16_tensor = litert::tensor::Create(
      "i16", litert::tensor::ApiType<int16_t>::value, {2, 2});
  litert::tensor::TensorHandle float_tensor = litert::tensor::Create(
      "f32", litert::tensor::ApiType<float>::value, {2, 2});
  litert::tensor::TensorHandle int32_tensor = litert::tensor::Create(
      "i32", litert::tensor::ApiType<int32_t>::value, {2, 2});

  MaybeSetQuant<int8_t>(int8_tensor);
  MaybeSetQuant<int16_t>(int16_tensor, AffineQuantSpec{0.125f, 7});
  MaybeSetQuant<float>(float_tensor, AffineQuantSpec{0.5f, 1});
  MaybeSetQuant<int32_t>(int32_tensor, 0.5f, 1);

  ASSERT_NE(int8_tensor.GetQuantization(), nullptr);
  absl::StatusOr<const litert::tensor::PerChannelAffineQuantization&> i8_q =
      int8_tensor.GetQuantization()
          ->As<const litert::tensor::PerChannelAffineQuantization>();
  ASSERT_TRUE(i8_q.ok());
  EXPECT_THAT(i8_q->scales, ElementsAre(FloatEq(kDefaultTestQuantSpec.scale)));
  EXPECT_EQ(i8_q->zero_points,
            litert::tensor::graph::ZeroPoints(
                std::vector<int64_t>{kDefaultTestQuantSpec.zero_point}));

  ASSERT_NE(int16_tensor.GetQuantization(), nullptr);
  absl::StatusOr<const litert::tensor::PerChannelAffineQuantization&> i16_q =
      int16_tensor.GetQuantization()
          ->As<const litert::tensor::PerChannelAffineQuantization>();
  ASSERT_TRUE(i16_q.ok());
  EXPECT_THAT(i16_q->scales, ElementsAre(FloatEq(0.125f)));
  EXPECT_EQ(i16_q->zero_points,
            litert::tensor::graph::ZeroPoints(std::vector<int64_t>{7}));

  EXPECT_EQ(float_tensor.GetQuantization(), nullptr);
  EXPECT_EQ(int32_tensor.GetQuantization(), nullptr);
}

TEST(GraphHelpersTest, MaybeSetTensorDetailsQuantAppliesOnlyToQuantizedTypes) {
  TensorDetails i8 = {{2}, kLiteRtElementTypeInt8, "i8"};
  TensorDetails i16 = {{2}, kLiteRtElementTypeInt16, "i16"};
  TensorDetails f32 = {{2}, kLiteRtElementTypeFloat32, "f32"};
  TensorDetails i32 = {{2}, kLiteRtElementTypeInt32, "i32"};

  MaybeSetTensorDetailsQuant<int8_t>(i8);
  MaybeSetTensorDetailsQuant<int16_t>(i16, AffineQuantSpec{0.25f, -2});
  MaybeSetTensorDetailsQuant<float>(f32, AffineQuantSpec{0.25f, -2});
  MaybeSetTensorDetailsQuant<int32_t>(i32, AffineQuantSpec{0.25f, -2});

  ASSERT_TRUE(i8.quantization.has_value());
  EXPECT_EQ(i8.quantization->first, kLiteRtQuantizationPerTensor);
  EXPECT_THAT(i8.quantization->second.per_tensor.scale,
              FloatEq(kDefaultTestQuantSpec.scale));
  EXPECT_EQ(i8.quantization->second.per_tensor.zero_point,
            kDefaultTestQuantSpec.zero_point);

  ASSERT_TRUE(i16.quantization.has_value());
  EXPECT_EQ(i16.quantization->first, kLiteRtQuantizationPerTensor);
  EXPECT_THAT(i16.quantization->second.per_tensor.scale, FloatEq(0.25f));
  EXPECT_EQ(i16.quantization->second.per_tensor.zero_point, -2);

  EXPECT_FALSE(f32.quantization.has_value());
  EXPECT_FALSE(i32.quantization.has_value());
}

TEST(CommonHelpersTest, ToTensorViewAndToConstTensorViewAdaptBufferViews) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      SimpleBuffer buf,
      SimpleBuffer::Create<float>({2, 3}, {1, 2, 3, 4, 5, 6}));

  TensorView<float> mutable_view = ToTensorView(buf.AsView<float>());
  EXPECT_EQ(mutable_view.data.data(), buf.Span<float>().data());
  EXPECT_EQ(mutable_view.data.size(), 6);
  EXPECT_THAT(mutable_view.dims, ElementsAre(2, 3));

  mutable_view.data[0] = 42.0f;
  EXPECT_THAT(buf.Span<float>()[0], FloatEq(42.0f));

  ConstTensorView<float> const_from_mut =
      ToConstTensorView(buf.AsView<float>());
  EXPECT_EQ(const_from_mut.data.data(), buf.Span<float>().data());
  EXPECT_THAT(const_from_mut.dims, ElementsAre(2, 3));
  EXPECT_THAT(const_from_mut.data[0], FloatEq(42.0f));

  const SimpleBuffer& const_buf = buf;
  ConstTensorView<float> const_from_const =
      ToConstTensorView(const_buf.AsView<float>());
  EXPECT_EQ(const_from_const.data.data(), const_buf.Span<float>().data());
  EXPECT_THAT(const_from_const.dims, ElementsAre(2, 3));
}

TEST(CommonHelpersTest, ValidatePositiveShapeAcceptsValidAndRejectsInvalid) {
  static constexpr std::array<Layout::Dim, 3> kValid = {2, 3, 4};
  static constexpr std::array<Layout::Dim, 0> kScalar = {};
  static constexpr std::array<Layout::Dim, 3> kZero = {2, 0, 4};
  static constexpr std::array<Layout::Dim, 3> kNegative = {2, -1, 4};
  static constexpr int32_t kMaxInt = std::numeric_limits<int32_t>::max();
  static constexpr std::array<Layout::Dim, 3> kOverflow = {kMaxInt, kMaxInt,
                                                           kMaxInt};

  EXPECT_THAT(ValidatePositiveShape(kValid), IsOkAndHolds(24));
  EXPECT_THAT(ValidatePositiveShape(kScalar), IsOkAndHolds(1));
  EXPECT_THAT(ValidatePositiveShape(kZero),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ValidatePositiveShape(kNegative),
              IsError(kLiteRtStatusErrorInvalidArgument));
  EXPECT_THAT(ValidatePositiveShape(kOverflow),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(CommonHelpersTest, ExactSpecReturnsExactComparator) {
  ConformanceSpec spec = ExactSpec();
  EXPECT_EQ(spec.comparator_kind, ConformanceComparatorKind::kExact);
}

TEST(CommonHelpersTest, MakeRandomBufferHonorsFloatRangeAndDummyMode) {
  DefaultDevice device(42);
  static constexpr std::array<Layout::Dim, 2> kShape = {4, 8};

  RandomTensorDataBuilder ranged_builder;
  LITERT_ASSERT_OK_AND_ASSIGN(
      SimpleBuffer f32_buf,
      MakeRandomBuffer<float>(kShape, device, ranged_builder, 0.5f, 1.5f));
  EXPECT_THAT(f32_buf.Span<float>(), Each(AllOf(Ge(0.5f), Le(1.5f))));

  RandomTensorDataBuilder dummy_builder;
  dummy_builder.SetFloatDummy();
  LITERT_ASSERT_OK_AND_ASSIGN(
      SimpleBuffer dummy_buf,
      MakeRandomBuffer<float>({4}, device, dummy_builder, 100.0f, 200.0f));
  EXPECT_THAT(
      dummy_buf.Span<float>(),
      ElementsAre(FloatEq(0.0f), FloatEq(1.0f), FloatEq(2.0f), FloatEq(3.0f)));
}

TEST(CommonHelpersTest, MakeRandomBufferHonorsRangeForHalfAndBfloat16) {
  DefaultDevice device(123);
  RandomTensorDataBuilder builder;
  static constexpr std::array<Layout::Dim, 2> kShape = {4, 8};

  LITERT_ASSERT_OK_AND_ASSIGN(
      SimpleBuffer f16_buf,
      MakeRandomBuffer<tflite::half>(kShape, device, builder, 1.0f, 2.0f));
  for (tflite::half value : f16_buf.Span<tflite::half>()) {
    EXPECT_THAT(static_cast<float>(value), AllOf(Ge(1.0f), Le(2.0f)));
  }

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer bf16_buf,
                              MakeRandomBuffer<litert::tensor::bf16_t>(
                                  kShape, device, builder, 1.0f, 2.0f));
  for (litert::tensor::bf16_t value : bf16_buf.Span<litert::tensor::bf16_t>()) {
    EXPECT_THAT(static_cast<float>(value), AllOf(Ge(1.0f), Le(2.0f)));
  }
}

TEST(CommonHelpersTest, MakeRandomBufferSupportsIntegersAndRejectsInvalidArgs) {
  DefaultDevice device(7);
  RandomTensorDataBuilder builder;
  builder.SetIntRange(-5, 5);
  static constexpr std::array<Layout::Dim, 2> kShape = {2, 4};

  LITERT_ASSERT_OK_AND_ASSIGN(
      SimpleBuffer i32_buf, MakeRandomBuffer<int32_t>(kShape, device, builder));
  EXPECT_EQ(i32_buf.ElementType(), ElementType::Int32);
  EXPECT_THAT(i32_buf.Span<int32_t>(), Each(AllOf(Ge(-5), Le(5))));

  EXPECT_THAT(MakeRandomBuffer<float>(kShape, device, builder, 5.0f, 1.0f),
              IsError(kLiteRtStatusErrorInvalidArgument));
  static constexpr std::array<Layout::Dim, 2> kInvalidShape = {2, -1};
  EXPECT_THAT(MakeRandomBuffer<float>(kInvalidShape, device, builder),
              IsError(kLiteRtStatusErrorInvalidArgument));

  LITERT_ASSERT_OK_AND_ASSIGN(
      VarBuffers single_input,
      MakeSingleRandomInput<float>(kShape, device, builder, -2.0f, 2.0f));
  ASSERT_EQ(single_input.size(), 1);
  EXPECT_EQ(single_input[0].ElementType(), ElementType::Float32);
  EXPECT_THAT(single_input[0].Span<float>(), Each(AllOf(Ge(-2.0f), Le(2.0f))));
}

using SampleBroadcastShapesBidirectionalTest = TestWithParam<int>;

TEST_P(SampleBroadcastShapesBidirectionalTest,
       ForcesCompatibleBroadcastWithinBounds) {
  std::mt19937 rng(GetParam());
  BroadcastShapeOptions options;
  options.min_dim = 2;
  options.max_dim = 5;
  options.broadcast_prob = 0.2;
  options.force_broadcast = true;

  BroadcastShapes<3, 3> shapes = SampleBroadcastShapes<3, 3>(rng, options);

  EXPECT_NE(shapes.lhs, shapes.rhs);
  EXPECT_THAT(shapes.output, Each(AllOf(Ge(2), Le(5))));
  EXPECT_THAT(std::make_pair(shapes.lhs[0], shapes.rhs[0]),
              AnyOf(Pair(Eq(shapes.output[0]), Eq(shapes.output[0])),
                    Pair(Eq(1), Eq(shapes.output[0])),
                    Pair(Eq(shapes.output[0]), Eq(1))));
  EXPECT_THAT(std::make_pair(shapes.lhs[1], shapes.rhs[1]),
              AnyOf(Pair(Eq(shapes.output[1]), Eq(shapes.output[1])),
                    Pair(Eq(1), Eq(shapes.output[1])),
                    Pair(Eq(shapes.output[1]), Eq(1))));
  EXPECT_THAT(std::make_pair(shapes.lhs[2], shapes.rhs[2]),
              AnyOf(Pair(Eq(shapes.output[2]), Eq(shapes.output[2])),
                    Pair(Eq(1), Eq(shapes.output[2])),
                    Pair(Eq(shapes.output[2]), Eq(1))));
}

INSTANTIATE_TEST_SUITE_P(FixedSeeds, SampleBroadcastShapesBidirectionalTest,
                         Values(1, 7, 42, 99, 123, 256, 512, 1024, 4096, 12345),
                         [](const TestParamInfo<int>& info) {
                           return absl::StrCat("Seed", info.param);
                         });

TEST(GraphHelpersTest,
     SampleBroadcastShapesBidirectionalCoversBothBroadcastSides) {
  bool saw_lhs_unit = false;
  bool saw_rhs_unit = false;
  BroadcastShapeOptions options;
  options.min_dim = 2;
  options.max_dim = 5;
  options.broadcast_prob = 0.5;
  options.force_broadcast = true;

  for (int seed = 1; seed <= 32; ++seed) {
    std::mt19937 rng(seed);
    BroadcastShapes<3, 3> shapes = SampleBroadcastShapes<3, 3>(rng, options);
    for (size_t i = 0; i < 3; ++i) {
      if (shapes.lhs[i] == 1 && shapes.rhs[i] > 1) {
        saw_lhs_unit = true;
      }
      if (shapes.rhs[i] == 1 && shapes.lhs[i] > 1) {
        saw_rhs_unit = true;
      }
    }
  }

  EXPECT_TRUE(saw_lhs_unit);
  EXPECT_TRUE(saw_rhs_unit);
}

using SampleBroadcastShapesUnidirectionalTest = TestWithParam<int>;

TEST_P(SampleBroadcastShapesUnidirectionalTest,
       PreservesLhsShapeAndBroadcastsRhs) {
  std::mt19937 rng(GetParam());
  BroadcastShapeOptions options;
  options.min_dim = 2;
  options.max_dim = 5;
  options.broadcast_prob = 0.5;
  options.force_broadcast = false;
  options.direction = BroadcastDirection::kRhsToLhs;

  BroadcastShapes<4, 2> shapes = SampleBroadcastShapes<4, 2>(rng, options);

  EXPECT_EQ(shapes.output, shapes.lhs);
  EXPECT_THAT(shapes.lhs, Each(AllOf(Ge(2), Le(5))));
  EXPECT_THAT(shapes.rhs[0], AnyOf(Eq(1), Eq(shapes.lhs[2])));
  EXPECT_THAT(shapes.rhs[1], AnyOf(Eq(1), Eq(shapes.lhs[3])));
}

INSTANTIATE_TEST_SUITE_P(FixedSeeds, SampleBroadcastShapesUnidirectionalTest,
                         Values(1, 7, 42, 99, 123, 256, 512, 1024, 4096, 12345),
                         [](const TestParamInfo<int>& info) {
                           return absl::StrCat("Seed", info.param);
                         });

TEST(GraphHelpersTest,
     SampleBroadcastShapesForceBroadcastTriggersAtZeroProbability) {
  std::mt19937 rng(42);
  BroadcastShapeOptions options;
  options.min_dim = 3;
  options.max_dim = 3;
  options.broadcast_prob = 0.0;
  options.force_broadcast = true;

  BroadcastShapes<3, 3> shapes = SampleBroadcastShapes<3, 3>(rng, options);

  EXPECT_THAT(shapes.output, ElementsAre(3, 3, 3));
  EXPECT_EQ(shapes.lhs[0], 3);
  EXPECT_EQ(shapes.rhs[0], 3);
  EXPECT_EQ(shapes.lhs[1], 3);
  EXPECT_EQ(shapes.rhs[1], 3);
  EXPECT_NE(shapes.lhs, shapes.rhs);
  EXPECT_THAT(std::make_pair(shapes.lhs[2], shapes.rhs[2]),
              AnyOf(Pair(Eq(1), Eq(3)), Pair(Eq(3), Eq(1))));
}

TEST(GraphHelpersTest,
     SampleBroadcastShapesUnidirectionalForceBroadcastSetsLastRhsToOne) {
  std::mt19937 rng(42);
  BroadcastShapeOptions options;
  options.min_dim = 3;
  options.max_dim = 3;
  options.broadcast_prob = 0.0;
  options.force_broadcast = true;
  options.direction = BroadcastDirection::kRhsToLhs;

  BroadcastShapes<3, 3> shapes = SampleBroadcastShapes<3, 3>(rng, options);

  EXPECT_THAT(shapes.output, ElementsAre(3, 3, 3));
  EXPECT_THAT(shapes.lhs, ElementsAre(3, 3, 3));
  EXPECT_THAT(shapes.rhs, ElementsAre(3, 3, 1));
}

TEST(GraphHelpersTest,
     SampleBroadcastShapesForceBroadcastWithMinDimOneStillBroadcasts) {
  BroadcastShapeOptions options;
  options.min_dim = 1;
  options.max_dim = 4;
  options.broadcast_prob = 0.0;
  options.force_broadcast = true;

  for (int seed = 1; seed <= 20; ++seed) {
    std::mt19937 rng(seed);
    BroadcastShapes<2, 2> shapes = SampleBroadcastShapes<2, 2>(rng, options);
    EXPECT_NE(shapes.lhs, shapes.rhs) << "seed=" << seed;
    EXPECT_THAT(shapes.output, Each(AllOf(Ge(1), Le(4))));
  }
}

TEST(GraphHelpersTest,
     SampleBroadcastShapesBroadcastsSmallerLhsRankToRhsShape) {
  std::mt19937 rng(42);
  BroadcastShapeOptions options;
  options.min_dim = 2;
  options.max_dim = 5;
  options.broadcast_prob = 0.5;
  options.force_broadcast = false;

  BroadcastShapes<2, 4> shapes = SampleBroadcastShapes<2, 4>(rng, options);

  EXPECT_THAT(shapes.output, Each(AllOf(Ge(2), Le(5))));
  EXPECT_EQ(shapes.output[0], shapes.rhs[0]);
  EXPECT_EQ(shapes.output[1], shapes.rhs[1]);
  EXPECT_THAT(std::make_pair(shapes.lhs[0], shapes.rhs[2]),
              AnyOf(Pair(Eq(shapes.output[2]), Eq(shapes.output[2])),
                    Pair(Eq(1), Eq(shapes.output[2])),
                    Pair(Eq(shapes.output[2]), Eq(1))));
  EXPECT_THAT(std::make_pair(shapes.lhs[1], shapes.rhs[3]),
              AnyOf(Pair(Eq(shapes.output[3]), Eq(shapes.output[3])),
                    Pair(Eq(1), Eq(shapes.output[3])),
                    Pair(Eq(shapes.output[3]), Eq(1))));
}

TEST(GraphHelpersTest,
     SampleBroadcastShapesUnidirectionalSmallerLhsRankSetsLeadingRhsToOne) {
  std::mt19937 rng(42);
  BroadcastShapeOptions options;
  options.min_dim = 2;
  options.max_dim = 5;
  options.broadcast_prob = 0.5;
  options.force_broadcast = false;
  options.direction = BroadcastDirection::kRhsToLhs;

  BroadcastShapes<2, 4> shapes = SampleBroadcastShapes<2, 4>(rng, options);

  EXPECT_THAT(shapes.lhs, Each(AllOf(Ge(2), Le(5))));
  EXPECT_EQ(shapes.rhs[0], 1);
  EXPECT_EQ(shapes.rhs[1], 1);
  EXPECT_THAT(shapes.rhs[2], AnyOf(Eq(1), Eq(shapes.lhs[0])));
  EXPECT_THAT(shapes.rhs[3], AnyOf(Eq(1), Eq(shapes.lhs[1])));
  EXPECT_EQ(shapes.output[0], 1);
  EXPECT_EQ(shapes.output[1], 1);
  EXPECT_EQ(shapes.output[2], shapes.lhs[0]);
  EXPECT_EQ(shapes.output[3], shapes.lhs[1]);
}

TEST(GraphHelpersTest, SampleBroadcastShapesSupportsScalarRankZero) {
  std::mt19937 rng(42);
  BroadcastShapeOptions options;
  options.min_dim = 2;
  options.max_dim = 5;
  options.broadcast_prob = 0.5;
  options.force_broadcast = true;

  BroadcastShapes<0, 0> scalar_both = SampleBroadcastShapes<0, 0>(rng, options);
  EXPECT_TRUE(scalar_both.lhs.empty());
  EXPECT_TRUE(scalar_both.rhs.empty());
  EXPECT_TRUE(scalar_both.output.empty());

  BroadcastShapes<0, 3> scalar_lhs = SampleBroadcastShapes<0, 3>(rng, options);
  EXPECT_TRUE(scalar_lhs.lhs.empty());
  EXPECT_THAT(scalar_lhs.rhs, Each(AllOf(Ge(2), Le(5))));
  EXPECT_EQ(scalar_lhs.output, scalar_lhs.rhs);
}

}  // namespace
}  // namespace litert::testing
