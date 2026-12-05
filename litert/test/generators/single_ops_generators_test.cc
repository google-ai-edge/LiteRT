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

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_rng.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/core/model/model.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/generators/activations.h"
#include "litert/test/generators/arg_min_max.h"
#include "litert/test/generators/arithmetic_ops.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/graph_helpers.h"
#include "litert/test/generators/indexing.h"
#include "litert/test/generators/logical_bitwise.h"
#include "litert/test/generators/pack_split.h"
#include "litert/test/generators/pad.h"
#include "litert/test/generators/quantize_cast.h"
#include "litert/test/generators/reduction.h"
#include "litert/test/generators/shape_manip.h"
#include "litert/test/generators/spatial_ops.h"
#include "litert/test/generators/transpose_conv.h"
#include "litert/test/matchers.h"
#include "litert/test/simple_buffer.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert::testing {
namespace {

using ::litert::internal::GetTflOptions;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::Ge;
using ::testing::Le;
using ::testing::Pointwise;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;
using ::testing::litert::IsOkAndHolds;

// Creates a `SimpleBuffer` with shape `dims`, checking that `values.size()`
// matches the tensor element count (unlike `SimpleBuffer::Write`, which
// silently truncates).
template <typename T>
SimpleBuffer MakeBuffer(absl::Span<const Layout::Dim> dims,
                        std::initializer_list<T> values) {
  Expected<SimpleBuffer> buf = SimpleBuffer::Create<T>(dims);
  ABSL_CHECK(buf.HasValue());
  SimpleBuffer::View<T> view = buf->template AsView<T>();
  ABSL_CHECK_EQ(view.data.size(), values.size());
  std::copy(values.begin(), values.end(), view.data.begin());
  return std::move(*buf);
}

// Allocates output buffers matching `gen`'s signature, executes
// `gen.Reference(inputs, outputs)`, and returns all output buffers.
Expected<VarBuffers> RunMultiOutputReference(const TestGraph& gen,
                                             const VarBuffers& inputs) {
  const LiteRtSubgraphT& sg = gen.Graph().Subgraph(0);
  Expected<VarBuffers> outputs =
      SimpleBuffer::LikeSignature(sg.Outputs().begin(), sg.Outputs().end());
  if (!outputs) {
    return outputs.Error();
  }
  if (Expected<void> status = gen.Reference(inputs, *outputs); !status) {
    return status.Error();
  }
  return outputs;
}

// Allocates output buffers matching `gen`'s signature, executes
// `gen.Reference(inputs, outputs)`, and returns the single output buffer.
Expected<SimpleBuffer> RunSingleOutputReference(const TestGraph& gen,
                                                const VarBuffers& inputs) {
  Expected<VarBuffers> outputs = RunMultiOutputReference(gen, inputs);
  if (!outputs) {
    return outputs.Error();
  }
  if (outputs->size() != 1) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Expected a single output tensor.");
  }
  return std::move((*outputs)[0]);
}

// Smoke-tests `Gen::Create(rng)` -> `MakeInputs` -> `Reference` with a fixed
// seed (works for both single-output and multi-output generators).
template <typename Gen>
Expected<void> RunRandomizedRoundTrip(int seed) {
  std::mt19937 rng(seed);
  Expected<typename Gen::Ptr> gen = Gen::Create(rng);
  if (!gen) {
    return gen.Error();
  }
  DefaultDevice device(seed);
  RandomTensorDataBuilder builder;
  Expected<VarBuffers> inputs = (*gen)->MakeInputs(device, builder);
  if (!inputs) {
    return inputs.Error();
  }
  Expected<VarBuffers> outputs = RunMultiOutputReference(**gen, *inputs);
  if (!outputs) {
    return outputs.Error();
  }
  return {};
}

TEST(SingleOpsGeneratorsTest, LeakyReluFloatExportsNamedSingleOpGraph) {
  using Gen = LeakyRelu<SizeC<1>, float>;
  typename Gen::Params params;
  params.shape = {4};
  params.alpha = 0.25f;

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflLeakyRelu);
  const tflite::LeakyReluOptionsT* opts =
      GetTflOptions(sg.Op(0)).AsLeakyReluOptions();
  ASSERT_NE(opts, nullptr);
  EXPECT_FLOAT_EQ(opts->alpha, 0.25f);
  ASSERT_EQ(sg.Inputs().size(), 1);
  ASSERT_EQ(sg.Outputs().size(), 1);
  EXPECT_EQ(sg.Inputs()[0]->Name(), "input");
  EXPECT_EQ(sg.Outputs()[0]->Name(), "output");
}

TEST(SingleOpsGeneratorsTest, LeakyReluFloatReferenceScalesNegativesByAlpha) {
  using Gen = LeakyRelu<SizeC<1>, float>;
  typename Gen::Params params;
  params.shape = {4};
  params.alpha = 0.25f;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({4}, {-4.0f, 0.0f, 2.0f, -1.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<float>().data,
              ElementsAre(-1.0f, 0.0f, 2.0f, -0.25f));
}

TEST(SingleOpsGeneratorsTest, LeakyReluRejectsNonFiniteAlphaAndMismatchedSize) {
  using Gen = LeakyRelu<SizeC<1>, float>;
  typename Gen::Params nan_params;
  nan_params.shape = {4};
  nan_params.alpha = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THAT(Gen::Create(nan_params),
              IsError(kLiteRtStatusErrorInvalidArgument));

  typename Gen::Params inf_params;
  inf_params.shape = {4};
  inf_params.alpha = std::numeric_limits<float>::infinity();
  EXPECT_THAT(Gen::Create(inf_params),
              IsError(kLiteRtStatusErrorInvalidArgument));

  typename Gen::Params valid_params;
  valid_params.shape = {4};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(valid_params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({4}, {1.0f, 2.0f, 3.0f, 4.0f}));
  VarBuffers short_outputs;
  short_outputs.push_back(MakeBuffer<float>({2}, {0.0f, 0.0f}));
  EXPECT_THAT(gen->Reference(inputs, short_outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest,
     LeakyReluInt8SetsQuantizationAndComputesQuantizedReference) {
  // Input {0.02, -5}, output {0.04, 10}, alpha = 0.25:
  //   -5 -> x=0.0  -> y=0.0  -> q=10
  //   15 -> x=0.4  -> y=0.4  -> q=20
  //  -45 -> x=-0.8 -> y=-0.2 -> q=5
  using Gen = LeakyRelu<SizeC<1>, int8_t>;
  typename Gen::Params params;
  params.shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int8_t>({3}, {-5, 15, -45}));

  EXPECT_EQ(gen->GetConformanceSpec().comparator_kind,
            ConformanceComparatorKind::kQuantizedBucket);
  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflLeakyRelu);
  EXPECT_EQ(sg.Inputs()[0]->Qparams().first, kLiteRtQuantizationPerTensor);
  EXPECT_EQ(sg.Outputs()[0]->Qparams().first, kLiteRtQuantizationPerTensor);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(10, 20, 5));
}

TEST(SingleOpsGeneratorsTest, LeakyReluInt16ReferenceComputesQuantizedOutput) {
  // Input {0.002, 0}, output {0.004, 0}, alpha = 0.25:
  //     0 -> x=0.0  -> y=0.0  -> q=0
  //   100 -> x=0.2  -> y=0.2  -> q=50
  //  -400 -> x=-0.8 -> y=-0.2 -> q=-50
  using Gen = LeakyRelu<SizeC<1>, int16_t>;
  typename Gen::Params params;
  params.shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int16_t>({3}, {0, 100, -400}));

  EXPECT_EQ(gen->GetConformanceSpec().comparator_kind,
            ConformanceComparatorKind::kQuantizedBucket);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int16_t>().data, ElementsAre(0, 50, -50));
}

TEST(SingleOpsGeneratorsTest, PreluExportsExplicitInputAndOutputNames) {
  using Gen = Prelu<SizeC<2>, float>;
  typename Gen::Params params;
  params.shape = {2, 2};
  params.alpha_shape = {1, 2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflPrelu);
  ASSERT_EQ(sg.Inputs().size(), 2);
  EXPECT_EQ(sg.Inputs()[0]->Name(), "input");
  EXPECT_EQ(sg.Inputs()[1]->Name(), "alpha");
  ASSERT_EQ(sg.Outputs().size(), 1);
  EXPECT_EQ(sg.Outputs()[0]->Name(), "output");
}

TEST(SingleOpsGeneratorsTest, PreluMakeInputsMatchesSubgraphInputOrder) {
  using Gen = Prelu<SizeC<2>, float>;
  typename Gen::Params params;
  params.shape = {2, 2};
  params.alpha_shape = {1, 2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  DefaultDevice device(123);
  RandomTensorDataBuilder data_builder;

  LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers rand_inputs,
                              gen->MakeInputs(device, data_builder));

  ASSERT_EQ(rand_inputs.size(), 2);
  EXPECT_EQ(rand_inputs[0].AsView<float>().NumElements(), 4);
  EXPECT_EQ(rand_inputs[1].AsView<float>().NumElements(), 2);
}

TEST(SingleOpsGeneratorsTest,
     PreluMakeInputsBoundsQuantizedAlphaAndRespectsIntDummy) {
  {
    using Gen = Prelu<SizeC<2>, int8_t>;
    typename Gen::Params params;
    params.shape = {2, 4};
    params.alpha_shape = {1, 4};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    DefaultDevice device(42);
    RandomTensorDataBuilder rand_builder;

    LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers rand_inputs,
                                gen->MakeInputs(device, rand_builder));
    ASSERT_EQ(rand_inputs.size(), 2);
    EXPECT_THAT(rand_inputs[1].Span<int8_t>(), Each(AllOf(Ge(5), Le(50))));

    RandomTensorDataBuilder dummy_builder;
    dummy_builder.SetIntDummy();
    LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers dummy_inputs,
                                gen->MakeInputs(device, dummy_builder));
    ASSERT_EQ(dummy_inputs.size(), 2);
    EXPECT_THAT(dummy_inputs[1].Span<int8_t>(), ElementsAre(0, 1, 2, 3));
  }
  {
    using Gen = Prelu<SizeC<2>, int16_t>;
    typename Gen::Params params;
    params.shape = {2, 4};
    params.alpha_shape = {1, 4};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    DefaultDevice device(43);
    RandomTensorDataBuilder rand_builder;

    LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers rand_inputs,
                                gen->MakeInputs(device, rand_builder));
    ASSERT_EQ(rand_inputs.size(), 2);
    EXPECT_THAT(rand_inputs[1].Span<int8_t>(), Each(AllOf(Ge(5), Le(50))));

    RandomTensorDataBuilder dummy_builder;
    dummy_builder.SetIntDummy();
    LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers dummy_inputs,
                                gen->MakeInputs(device, dummy_builder));
    ASSERT_EQ(dummy_inputs.size(), 2);
    EXPECT_THAT(dummy_inputs[1].Span<int8_t>(), ElementsAre(0, 1, 2, 3));
  }
}

TEST(SingleOpsGeneratorsTest, PreluReferenceBroadcastsAlpha) {
  using Gen = Prelu<SizeC<2>, float>;
  typename Gen::Params params;
  params.shape = {2, 2};
  params.alpha_shape = {1, 2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({2, 2}, {-2.0f, 3.0f, -4.0f, -1.0f}));
  inputs.push_back(MakeBuffer<float>({1, 2}, {0.5f, 0.25f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<float>().data,
              ElementsAre(-1.0f, 3.0f, -2.0f, -0.25f));
}

TEST(SingleOpsGeneratorsTest, PreluSupportsGeneralMiddleAxisBroadcastAlpha) {
  using Gen = Prelu<SizeC<3>, float>;
  typename Gen::Params params;
  params.shape = {2, 2, 2};
  params.alpha_shape = {1, 2, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>(
      {2, 2, 2}, {-2.0f, -4.0f, -8.0f, 3.0f, -6.0f, 1.0f, -12.0f, -16.0f}));
  inputs.push_back(MakeBuffer<float>({1, 2, 1}, {0.5f, 0.25f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(
      output.AsView<float>().data,
      ElementsAre(-1.0f, -2.0f, -2.0f, 3.0f, -3.0f, 1.0f, -3.0f, -4.0f));
}

TEST(SingleOpsGeneratorsTest, PreluQuantizedReferenceComputesInt8AndInt16) {
  // int8: in {0.02, -5}, alpha {0.01, 0}, out {0.04, 10}.
  //   in={15, -45} -> x={0.4, -0.8}, alpha={50, 25} -> a={0.5, 0.25}
  //   -> y={0.4, -0.2} -> q_out={20, 5}.
  {
    using Gen = Prelu<SizeC<2>, int8_t>;
    typename Gen::Params params;
    params.shape = {1, 2};
    params.alpha_shape = {1, 2};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int8_t>({1, 2}, {15, -45}));
    inputs.push_back(MakeBuffer<int8_t>({1, 2}, {50, 25}));

    EXPECT_EQ(gen->GetConformanceSpec().comparator_kind,
              ConformanceComparatorKind::kQuantizedBucket);
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(20, 5));
  }
  // int16 (16x8): in {0.002, 0}, int8 alpha {0.01, 0}, out {0.004, 0}.
  //   in={100, -400} -> x={0.2, -0.8}, alpha={50, 25} -> a={0.5, 0.25}
  //   -> y={0.2, -0.2} -> q_out={50, -50}.
  {
    using Gen = Prelu<SizeC<2>, int16_t>;
    typename Gen::Params params;
    params.shape = {1, 2};
    params.alpha_shape = {1, 2};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Inputs().size(), 2);
    EXPECT_EQ(sg.Inputs()[0]->Type().second.ranked_tensor_type.element_type,
              kLiteRtElementTypeInt16);
    EXPECT_EQ(sg.Inputs()[1]->Type().second.ranked_tensor_type.element_type,
              kLiteRtElementTypeInt8);
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int16_t>({1, 2}, {100, -400}));
    inputs.push_back(MakeBuffer<int8_t>({1, 2}, {50, 25}));

    EXPECT_EQ(gen->GetConformanceSpec().comparator_kind,
              ConformanceComparatorKind::kQuantizedBucket);
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int16_t>().data, ElementsAre(50, -50));
  }
}

TEST(SingleOpsGeneratorsTest, PreluRejectsIncompatibleAndExpandingAlphaShapes) {
  using Gen = Prelu<SizeC<2>, float>;
  typename Gen::Params incompatible;
  incompatible.shape = {2, 3};
  incompatible.alpha_shape = {2, 4};

  EXPECT_THAT(Gen::Create(incompatible),
              IsError(kLiteRtStatusErrorInvalidArgument));

  typename Gen::Params expanding;
  expanding.shape = {1, 3};
  expanding.alpha_shape = {2, 3};

  EXPECT_THAT(Gen::Create(expanding),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, AddNExportsThreeInputGraph) {
  using Gen = AddN<SizeC<1>, float, SizeC<3>>;
  typename Gen::Params params;
  params.shape = {3};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflAddN);
  EXPECT_EQ(sg.Inputs().size(), 3);
}

TEST(SingleOpsGeneratorsTest, AddNReferenceSumsThreeInputsElementwise) {
  using Gen = AddN<SizeC<1>, float, SizeC<3>>;
  typename Gen::Params params;
  params.shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({3}, {1.0f, 2.0f, 3.0f}));
  inputs.push_back(MakeBuffer<float>({3}, {4.0f, -2.0f, 0.5f}));
  inputs.push_back(MakeBuffer<float>({3}, {-1.0f, 5.0f, 1.5f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<float>().data, ElementsAre(4.0f, 5.0f, 5.0f));
}

TEST(SingleOpsGeneratorsTest, AddNInt32ReferenceSumsExactIntegers) {
  using Gen = AddN<SizeC<1>, int32_t, SizeC<3>>;
  typename Gen::Params params;
  params.shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({3}, {10, -25, 0}));
  inputs.push_back(MakeBuffer<int32_t>({3}, {20, 10, -7}));
  inputs.push_back(MakeBuffer<int32_t>({3}, {-5, -15, 7}));

  EXPECT_EQ(gen->GetConformanceSpec().comparator_kind,
            ConformanceComparatorKind::kExact);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(25, -30, 0));
}

TEST(SingleOpsGeneratorsTest,
     AddNReferenceRejectsWrongInputCountAndMismatchedBufferSize) {
  using Gen = AddN<SizeC<1>, float, SizeC<3>>;
  typename Gen::Params params;
  params.shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  VarBuffers too_few;
  too_few.push_back(MakeBuffer<float>({3}, {1.0f, 2.0f, 3.0f}));
  too_few.push_back(MakeBuffer<float>({3}, {1.0f, 2.0f, 3.0f}));
  EXPECT_THAT(RunSingleOutputReference(*gen, too_few),
              IsError(kLiteRtStatusErrorInvalidArgument));

  VarBuffers mismatched_size;
  mismatched_size.push_back(MakeBuffer<float>({3}, {1.0f, 2.0f, 3.0f}));
  mismatched_size.push_back(MakeBuffer<float>({2}, {1.0f, 2.0f}));
  mismatched_size.push_back(MakeBuffer<float>({3}, {1.0f, 2.0f, 3.0f}));
  EXPECT_THAT(RunSingleOutputReference(*gen, mismatched_size),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest,
     FloorDivExportsSingleRuntimeInputWithConstDivisor) {
  using Gen =
      FloorConstDiv<SizeC<1>, int32_t, OpCodeC<kLiteRtOpCodeTflFloorDiv>>;
  typename Gen::Params params;
  params.shape = {4};
  params.divisor = 3;

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflFloorDiv);
  EXPECT_EQ(sg.Inputs().size(), 1);
  EXPECT_EQ(sg.Op(0).NumInputs(), 2);
}

TEST(SingleOpsGeneratorsTest,
     FloorDivConstDivisorReferenceRoundsTowardNegativeInfinity) {
  using Gen =
      FloorConstDiv<SizeC<1>, int32_t, OpCodeC<kLiteRtOpCodeTflFloorDiv>>;
  typename Gen::Params params;
  params.shape = {4};
  params.divisor = 3;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({4}, {-7, -6, 0, 7}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(-3, -2, 0, 2));
}

TEST(SingleOpsGeneratorsTest, FloorConstDivRejectsZeroDivisor) {
  using Gen =
      FloorConstDiv<SizeC<1>, int32_t, OpCodeC<kLiteRtOpCodeTflFloorDiv>>;
  typename Gen::Params params;
  params.shape = {4};
  params.divisor = 0;

  EXPECT_THAT(Gen::Create(params), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest,
     FloorModExportsSingleRuntimeInputWithConstDivisor) {
  using Gen =
      FloorConstDiv<SizeC<1>, int32_t, OpCodeC<kLiteRtOpCodeTflFloorMod>>;
  typename Gen::Params params;
  params.shape = {4};
  params.divisor = 3;

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflFloorMod);
  EXPECT_EQ(sg.Inputs().size(), 1);
  EXPECT_EQ(sg.Op(0).NumInputs(), 2);
}

TEST(SingleOpsGeneratorsTest,
     FloorModConstDivisorReferenceComputesPositiveRemainder) {
  using Gen =
      FloorConstDiv<SizeC<1>, int32_t, OpCodeC<kLiteRtOpCodeTflFloorMod>>;
  typename Gen::Params params;
  params.shape = {4};
  params.divisor = 3;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({4}, {-7, -6, 0, 7}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(2, 0, 0, 1));
}

TEST(SingleOpsGeneratorsTest, LogicalNotExportsSingleLogicalNotOp) {
  using Gen = LogicalNot<SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflLogicalNot);
}

TEST(SingleOpsGeneratorsTest,
     LogicalNotReferenceInvertsInputAndRejectsSizeMismatch) {
  using Gen = LogicalNot<SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<bool>({3}, {true, false, true}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<bool>().data, ElementsAre(false, true, false));

  VarBuffers short_outputs;
  short_outputs.push_back(MakeBuffer<bool>({2}, {false, false}));
  EXPECT_THAT(gen->Reference(inputs, short_outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, LogicalAndExportsLhsAndRhsNamedInputs) {
  using Gen =
      LogicalBinary<SizeC<2>, SizeC<1>, OpCodeC<kLiteRtOpCodeTflLogicalAnd>>;
  typename Gen::Params params;
  params.input1_shape = {2, 2};
  params.input2_shape = {2};
  params.output_shape = {2, 2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflLogicalAnd);
  ASSERT_EQ(sg.Inputs().size(), 2);
  EXPECT_EQ(sg.Inputs()[0]->Name(), "lhs");
  EXPECT_EQ(sg.Inputs()[1]->Name(), "rhs");
}

TEST(SingleOpsGeneratorsTest, LogicalAndReferenceBroadcastsRhsMask) {
  using Gen =
      LogicalBinary<SizeC<2>, SizeC<1>, OpCodeC<kLiteRtOpCodeTflLogicalAnd>>;
  typename Gen::Params params;
  params.input1_shape = {2, 2};
  params.input2_shape = {2};
  params.output_shape = {2, 2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<bool>({2, 2}, {true, false, false, true}));
  inputs.push_back(MakeBuffer<bool>({2}, {true, false}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<bool>().data,
              ElementsAre(true, false, false, false));
}

TEST(SingleOpsGeneratorsTest, LogicalOrExportsOpAndBroadcastsReference) {
  using Gen =
      LogicalBinary<SizeC<2>, SizeC<1>, OpCodeC<kLiteRtOpCodeTflLogicalOr>>;
  typename Gen::Params params;
  params.input1_shape = {2, 2};
  params.input2_shape = {2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<bool>({2, 2}, {true, false, false, false}));
  inputs.push_back(MakeBuffer<bool>({2}, {false, true}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflLogicalOr);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<bool>().data, ElementsAre(true, true, false, true));
}

TEST(SingleOpsGeneratorsTest, Padv2Int8ExportsQuantizedThreeInputOp) {
  using Gen = Padv2<SizeC<1>, int8_t>;
  typename Gen::Params params;
  params.input_shape = {2};
  params.paddings = {1, 2};
  params.constant_value = -7;

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflPadv2);
  ASSERT_EQ(sg.Inputs().size(), 1);
  ASSERT_EQ(sg.Outputs().size(), 1);
  EXPECT_EQ(sg.Op(0).NumInputs(), 3);
  EXPECT_EQ(sg.Inputs()[0]->Qparams().first, kLiteRtQuantizationPerTensor);
  EXPECT_EQ(sg.Outputs()[0]->Qparams().first, kLiteRtQuantizationPerTensor);
}

TEST(SingleOpsGeneratorsTest, Padv2Int8ReferencePadsWithConstantValue) {
  using Gen = Padv2<SizeC<1>, int8_t>;
  typename Gen::Params params;
  params.input_shape = {2};
  params.paddings = {1, 2};
  params.constant_value = -7;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int8_t>({2}, {10, 20}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(-7, 10, 20, -7, -7));
}

TEST(SingleOpsGeneratorsTest, MirrorPadReflectExportsSingleMirrorPadOp) {
  using Gen = MirrorPad<SizeC<1>, float,
                        std::integral_constant<tflite::MirrorPadMode,
                                               tflite::MirrorPadMode_REFLECT>>;
  typename Gen::Params params;
  params.input_shape = {3};
  params.paddings = {1, 1};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflMirrorPad);
}

TEST(SingleOpsGeneratorsTest, MirrorPadReflectReferenceReflectsBorders) {
  using Gen = MirrorPad<SizeC<1>, float,
                        std::integral_constant<tflite::MirrorPadMode,
                                               tflite::MirrorPadMode_REFLECT>>;
  typename Gen::Params params;
  params.input_shape = {3};
  params.paddings = {1, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({3}, {1.0f, 2.0f, 3.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<float>().data,
              ElementsAre(2.0f, 1.0f, 2.0f, 3.0f, 2.0f));
}

TEST(SingleOpsGeneratorsTest, ResizeBilinearHalfPixelCentersUsesVersion3) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int8_t,
                       std::false_type, std::true_type>;
  typename Gen::Params params;
  params.input_shape = {1, 2, 2, 1};
  params.target_size = {2, 2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflResizeBilinear);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(3));
  const tflite::ResizeBilinearOptionsT* opts =
      GetTflOptions(sg.Op(0)).AsResizeBilinearOptions();
  ASSERT_NE(opts, nullptr);
  EXPECT_FALSE(opts->align_corners);
  EXPECT_TRUE(opts->half_pixel_centers);
}

TEST(SingleOpsGeneratorsTest, ResizeBilinearFloatDefaultOptionsUsesVersion1) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, float,
                       std::false_type, std::false_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(1));
}

TEST(SingleOpsGeneratorsTest, ResizeBilinearInt8DefaultOptionsUsesVersion2) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int8_t,
                       std::false_type, std::false_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(2));
}

TEST(SingleOpsGeneratorsTest, ResizeBilinearInt16DefaultOptionsUsesVersion4) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int16_t,
                       std::false_type, std::false_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(4));
}

TEST(SingleOpsGeneratorsTest, ResizeBilinearInt16HalfPixelCentersUsesVersion4) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int16_t,
                       std::false_type, std::true_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(4));
}

TEST(SingleOpsGeneratorsTest,
     ResizeBilinearInt16IdentityUsesExactConformanceSpec) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int16_t,
                       std::false_type, std::false_type>;
  LITERT_ASSERT_OK_AND_ASSIGN(
      Gen::Ptr identity,
      Gen::Create(typename Gen::Params{{1, 2, 2, 1}, {2, 2}}));

  EXPECT_EQ(identity->GetConformanceSpec().comparator_kind,
            ConformanceComparatorKind::kExact);
}

TEST(SingleOpsGeneratorsTest,
     ResizeBilinearFloatIdentityUsesFloatElementwiseConformanceSpec) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, float,
                       std::false_type, std::false_type>;
  LITERT_ASSERT_OK_AND_ASSIGN(
      Gen::Ptr identity,
      Gen::Create(typename Gen::Params{{1, 2, 2, 1}, {2, 2}}));

  const ConformanceSpec spec = identity->GetConformanceSpec();
  EXPECT_EQ(spec.comparator_kind, ConformanceComparatorKind::kFloatElementwise);
  EXPECT_DOUBLE_EQ(spec.absolute_tolerance, 1e-4);
  EXPECT_DOUBLE_EQ(spec.relative_tolerance, 1e-4);
}

TEST(SingleOpsGeneratorsTest,
     ResizeBilinearInt16UpsampleUsesQuantizedBucketConformanceSpec) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int16_t,
                       std::false_type, std::false_type>;
  LITERT_ASSERT_OK_AND_ASSIGN(
      Gen::Ptr upsample,
      Gen::Create(typename Gen::Params{{1, 2, 2, 1}, {4, 4}}));

  EXPECT_EQ(upsample->GetConformanceSpec().comparator_kind,
            ConformanceComparatorKind::kQuantizedBucket);
}

TEST(SingleOpsGeneratorsTest,
     ResizeBilinearInt8ReferenceInterpolatesSignedValues) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int8_t,
                       std::true_type, std::false_type>;
  typename Gen::Params params{{1, 1, 2, 1}, {1, 3}};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int8_t>({1, 1, 2, 1}, {-10, -20}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(-10, -15, -20));
}

TEST(SingleOpsGeneratorsTest,
     ResizeBilinearInt16ReferencePreservesSignedIdentityValues) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>, int16_t,
                       std::false_type, std::false_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int16_t>({1, 2, 2, 1}, {-10, -20, -30, -40}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int16_t>().data, ElementsAre(-10, -20, -30, -40));
}

TEST(SingleOpsGeneratorsTest,
     ResizeNearestNeighborHalfPixelCentersUsesVersion3) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeNearestNeighbor>, float,
                       std::false_type, std::true_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(3));
}

TEST(SingleOpsGeneratorsTest, ResizeNearestNeighborAlignCornersUsesVersion3) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeNearestNeighbor>, float,
                       std::true_type, std::false_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(3));
}

TEST(SingleOpsGeneratorsTest, ResizeNearestNeighborInt8DefaultUsesVersion2) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeNearestNeighbor>, int8_t,
                       std::false_type, std::false_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(2));
}

TEST(SingleOpsGeneratorsTest, ResizeNearestNeighborInt16UsesVersion4) {
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeNearestNeighbor>, int16_t,
                       std::false_type, std::false_type>;
  typename Gen::Params params{{1, 2, 2, 1}, {2, 2}};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(4));
}

TEST(SingleOpsGeneratorsTest,
     ResizeNearestNeighborHalfPixelCentersReferenceSelectsHalfPixelIndices) {
  // scale = 4 / 2 = 2.0: floor((0 + 0.5) * 2) = 1 -> 20,
  //                      floor((1 + 0.5) * 2) = 3 -> 40.
  using Gen = ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeNearestNeighbor>, float,
                       std::false_type, std::true_type>;
  typename Gen::Params params{{1, 1, 4, 1}, {1, 2}};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(
      MakeBuffer<float>({1, 1, 4, 1}, {10.0f, 20.0f, 30.0f, 40.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<float>().data, ElementsAre(20.0f, 40.0f));
}

TEST(SingleOpsGeneratorsTest, TransposeConvExportsSingleFusedVersion4Op) {
  using Gen = TransposeConv<
      float, std::integral_constant<tflite::Padding, tflite::Padding_VALID>,
      SizeC<1>, FaC<tflite::ActivationFunctionType_RELU>>;
  typename Gen::Params params;
  params.input_shape = {1, 1, 1, 1};
  params.filter_shape = {1, 3, 3, 1};
  params.output_shape = {1, 3, 3, 1};
  params.filter_data.assign(9, 0.0f);
  params.bias_data = {0.0f};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflTransposeConv);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(4));
  EXPECT_EQ(sg.Op(0).NumInputs(), 4);
  ASSERT_EQ(sg.Inputs().size(), 1);
  EXPECT_EQ(sg.Inputs()[0]->Name(), "input");
  const tflite::TransposeConvOptionsT* tc_opts =
      GetTflOptions(sg.Op(0)).AsTransposeConvOptions();
  ASSERT_NE(tc_opts, nullptr);
  EXPECT_EQ(tc_opts->fused_activation_function,
            tflite::ActivationFunctionType_RELU);
}

TEST(SingleOpsGeneratorsTest, TransposeConvReferenceAppliesWeightsBiasAndRelu) {
  using Gen = TransposeConv<
      float, std::integral_constant<tflite::Padding, tflite::Padding_VALID>,
      SizeC<1>, FaC<tflite::ActivationFunctionType_RELU>>;
  typename Gen::Params params;
  params.input_shape = {1, 1, 1, 1};
  params.filter_shape = {1, 3, 3, 1};
  params.output_shape = {1, 3, 3, 1};
  params.filter_data = {1.0f,  -2.0f, 3.0f,  0.0f, 1.0f,
                        -1.0f, 2.0f,  -3.0f, 0.5f};
  params.bias_data = {0.5f};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({1, 1, 1, 1}, {2.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  // ReLU(2 * filter + 0.5):
  //   {2.5, -3.5->0, 6.5, 0.5, 2.5, -1.5->0, 4.5, -5.5->0, 1.5}.
  EXPECT_THAT(output.AsView<float>().data,
              Pointwise(FloatNear(1e-6f), {2.5f, 0.0f, 6.5f, 0.5f, 2.5f, 0.0f,
                                           4.5f, 0.0f, 1.5f}));
}

TEST(SingleOpsGeneratorsTest, PackPreservesExplicitInputNames) {
  using Gen = Pack<SizeC<1>, int32_t, SizeC<0>>;
  typename Gen::Params params;
  params.input_shape = {2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflPack);
  ASSERT_EQ(sg.Inputs().size(), 2);
  EXPECT_EQ(sg.Inputs()[0]->Name(), "input_0");
  EXPECT_EQ(sg.Inputs()[1]->Name(), "input_1");
}

TEST(SingleOpsGeneratorsTest, PackReferenceStacksInputsAlongAxisZero) {
  using Gen = Pack<SizeC<1>, int32_t, SizeC<0>>;
  typename Gen::Params params;
  params.input_shape = {2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2}, {10, 20}));
  inputs.push_back(MakeBuffer<int32_t>({2}, {30, 40}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(10, 20, 30, 40));
}

TEST(SingleOpsGeneratorsTest, BroadcastToExportsVersion2Op) {
  using Gen = BroadcastTo<SizeC<1>, SizeC<2>, int32_t>;
  typename Gen::Params params;
  params.input_shape = {2};
  params.output_shape = {2, 2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflBroadcastTo);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(2));
}

TEST(SingleOpsGeneratorsTest, BroadcastToReferenceRepeatsInputAcrossRows) {
  using Gen = BroadcastTo<SizeC<1>, SizeC<2>, int32_t>;
  typename Gen::Params params;
  params.input_shape = {2};
  params.output_shape = {2, 2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2}, {7, 9}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(7, 9, 7, 9));
}

TEST(SingleOpsGeneratorsTest, StridedSliceExportsSingleStridedSliceOp) {
  using Gen = StridedSlice<SizeC<2>, int32_t, SizeC<0>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.begin = {0, 1};
  params.end = {2, 3};
  params.strides = {1, 1};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflStridedSlice);
}

TEST(SingleOpsGeneratorsTest, StridedSliceReferenceExtractsSubmatrix) {
  using Gen = StridedSlice<SizeC<2>, int32_t, SizeC<0>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.begin = {0, 1};
  params.end = {2, 3};
  params.strides = {1, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {0, 1, 2, 3, 4, 5}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(1, 2, 4, 5));
}

TEST(SingleOpsGeneratorsTest, StridedSliceReverseStrideComputesExactOutput) {
  using Gen = StridedSlice<SizeC<1>, int32_t, SizeC<0>>;
  typename Gen::Params params;
  params.input_shape = {4};
  params.begin = {3};
  params.end = {0};
  params.strides = {-1};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({4}, {10, 20, 30, 40}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Outputs().size(), 1);
  ASSERT_EQ(sg.Outputs()[0]->Type().first, kLiteRtRankedTensorType);
  const LiteRtLayout& out_layout =
      sg.Outputs()[0]->Type().second.ranked_tensor_type.layout;
  EXPECT_THAT(absl::MakeConstSpan(out_layout.dimensions, out_layout.rank),
              ElementsAre(3));
  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(40, 30, 20));
}

TEST(SingleOpsGeneratorsTest,
     StridedSliceUnitStrideRejectsNonUnitStrideParams) {
  using Gen = StridedSlice<SizeC<1>, float, SizeC<0>, std::true_type>;
  typename Gen::Params params;
  params.input_shape = {4};
  params.begin = {0};
  params.end = {4};
  params.strides = {2};

  EXPECT_THAT(Gen::Create(params), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, TransposeConvRejectsMismatchedOutputShape) {
  using Gen = TransposeConv<
      float, std::integral_constant<tflite::Padding, tflite::Padding_VALID>,
      SizeC<1>, FaC<tflite::ActivationFunctionType_NONE>>;
  typename Gen::Params bad_params;
  bad_params.input_shape = {1, 2, 2, 1};
  bad_params.filter_shape = {1, 2, 2, 1};
  bad_params.output_shape = {1, 4, 4, 1};  // Expected 3x3 for VALID 2x2 kernel.
  bad_params.filter_data.assign(4, 1.0f);
  bad_params.bias_data = {0.0f};

  EXPECT_THAT(Gen::Create(bad_params),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest,
     TransposeConvReferenceUsesParamsFilterKernelDimensions) {
  using Gen = TransposeConv<
      float, std::integral_constant<tflite::Padding, tflite::Padding_VALID>,
      SizeC<1>, FaC<tflite::ActivationFunctionType_NONE>>;
  typename Gen::Params custom_kernel;
  custom_kernel.input_shape = {1, 1, 1, 1};
  custom_kernel.filter_shape = {1, 2, 2, 1};
  custom_kernel.output_shape = {1, 2, 2, 1};
  custom_kernel.filter_data = {1.0f, 2.0f, 3.0f, 4.0f};
  custom_kernel.bias_data = {1.0f};
  LITERT_ASSERT_OK_AND_ASSIGN(auto gen, Gen::Create(custom_kernel));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({1, 1, 1, 1}, {2.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(auto output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<float>().data, ElementsAre(3.0f, 5.0f, 7.0f, 9.0f));
}

TEST(SingleOpsGeneratorsTest, LogicalBinaryDerivesOmittedOutputShape) {
  using Gen =
      LogicalBinary<SizeC<2>, SizeC<1>, OpCodeC<kLiteRtOpCodeTflLogicalAnd>>;
  typename Gen::Params derived_params;
  derived_params.input1_shape = {2, 1};
  derived_params.input2_shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(derived_params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<bool>({2, 1}, {true, false}));
  inputs.push_back(MakeBuffer<bool>({3}, {true, false, true}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<bool>().data,
              ElementsAre(true, false, true, false, false, false));
}

TEST(SingleOpsGeneratorsTest,
     LogicalBinaryRejectsMismatchedExplicitOutputShape) {
  using Gen =
      LogicalBinary<SizeC<2>, SizeC<1>, OpCodeC<kLiteRtOpCodeTflLogicalAnd>>;
  typename Gen::Params bad_params;
  bad_params.input1_shape = {2, 1};
  bad_params.input2_shape = {3};
  bad_params.output_shape = {2, 4};

  EXPECT_THAT(Gen::Create(bad_params),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, BitwiseXorExportsSingleBitwiseXorOp) {
  using Gen = BitwiseXor<SizeC<1>, SizeC<1>>;
  typename Gen::Params params;
  params.input1_shape = {2};
  params.input2_shape = {2};
  params.output_shape = {2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflBitwiseXor);
}

TEST(SingleOpsGeneratorsTest,
     BitwiseXorReferenceHandlesBitPatternsAndSignedValues) {
  using Gen = BitwiseXor<SizeC<1>, SizeC<1>>;
  typename Gen::Params params;
  params.input1_shape = {2};
  params.input2_shape = {2};
  params.output_shape = {2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2}, {0b1010, -1}));
  inputs.push_back(MakeBuffer<int32_t>({2}, {0b1100, 1}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(0b0110, -2));
}

TEST(SingleOpsGeneratorsTest,
     RightShiftExportsSingleRuntimeInputWithConstShift) {
  using Gen = RightShift<SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};
  params.shift = 2;

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflRightShift);
  EXPECT_EQ(sg.Inputs().size(), 1);
  EXPECT_EQ(sg.Op(0).NumInputs(), 2);
}

TEST(SingleOpsGeneratorsTest, RightShiftReferencePerformsLogicalUnsignedShift) {
  using Gen = RightShift<SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};
  params.shift = 2;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<uint32_t>({3}, {16u, 9u, 0x80000000u}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<uint32_t>().data, ElementsAre(4u, 2u, 0x20000000u));
}

TEST(SingleOpsGeneratorsTest, RightShiftRejectsShiftOutOfRange) {
  using Gen = RightShift<SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};
  params.shift = 32;

  EXPECT_THAT(Gen::Create(params), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, ArgMaxExportsInt32OutputOp) {
  using Gen = ArgMinMax<SizeC<2>, float, OpCodeC<kLiteRtOpCodeTflArgMax>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.axis = 1;

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflArgMax);
  ASSERT_EQ(sg.Outputs().size(), 1);
  ASSERT_EQ(sg.Outputs()[0]->Type().first, kLiteRtRankedTensorType);
  EXPECT_EQ(sg.Outputs()[0]->Type().second.ranked_tensor_type.element_type,
            kLiteRtElementTypeInt32);
}

TEST(SingleOpsGeneratorsTest, ArgMaxReferenceSelectsRowMaxIndices) {
  using Gen = ArgMinMax<SizeC<2>, float, OpCodeC<kLiteRtOpCodeTflArgMax>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.axis = 1;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(
      MakeBuffer<float>({2, 3}, {1.0f, 5.0f, 2.0f, 9.0f, 0.0f, 3.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(1, 0));
}

TEST(SingleOpsGeneratorsTest, ArgMinExportsSingleArgMinOp) {
  using Gen = ArgMinMax<SizeC<2>, float, OpCodeC<kLiteRtOpCodeTflArgMin>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.axis = 1;

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflArgMin);
}

TEST(SingleOpsGeneratorsTest,
     ArgMinReferenceSupportsNegativeAxisAndQuantizedTypes) {
  {
    using Gen = ArgMinMax<SizeC<2>, float, OpCodeC<kLiteRtOpCodeTflArgMin>>;
    typename Gen::Params params;
    params.input_shape = {2, 3};
    params.axis = -1;
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(
        MakeBuffer<float>({2, 3}, {1.0f, 5.0f, 2.0f, 9.0f, 0.0f, 3.0f}));

    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(0, 1));
  }
  {
    using Gen = ArgMinMax<SizeC<2>, int8_t, OpCodeC<kLiteRtOpCodeTflArgMin>>;
    typename Gen::Params params;
    params.input_shape = {2, 3};
    params.axis = 1;
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int8_t>({2, 3}, {10, -20, 5, 3, 2, -1}));

    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(1, 2));
  }
  {
    using Gen = ArgMinMax<SizeC<2>, int16_t, OpCodeC<kLiteRtOpCodeTflArgMin>>;
    typename Gen::Params params;
    params.input_shape = {2, 3};
    params.axis = 1;
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int16_t>({2, 3}, {100, 200, -50, -10, -20, 0}));

    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(2, 1));
  }
}

TEST(SingleOpsGeneratorsTest, ArgMinRejectsOutOfBoundsAxisAndBadBufferSize) {
  using Gen = ArgMinMax<SizeC<2>, float, OpCodeC<kLiteRtOpCodeTflArgMin>>;
  typename Gen::Params pos_oob;
  pos_oob.input_shape = {2, 3};
  pos_oob.axis = 2;
  EXPECT_THAT(Gen::Create(pos_oob), IsError(kLiteRtStatusErrorInvalidArgument));

  typename Gen::Params neg_oob;
  neg_oob.input_shape = {2, 3};
  neg_oob.axis = -3;
  EXPECT_THAT(Gen::Create(neg_oob), IsError(kLiteRtStatusErrorInvalidArgument));

  typename Gen::Params valid;
  valid.input_shape = {2, 3};
  valid.axis = 1;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(valid));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({2, 3}, {1, 2, 3, 4, 5, 6}));
  VarBuffers bad_outputs;
  bad_outputs.push_back(MakeBuffer<int32_t>({1}, {0}));
  EXPECT_THAT(gen->Reference(inputs, bad_outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, ReductionBoolExportsExactConformanceOp) {
  using Gen = Reduction<SizeC<2>, bool, OpCodeC<kLiteRtOpCodeTflReduceAll>,
                        /*KeepDims=*/std::false_type,
                        /*AllowScalarOutput=*/std::false_type>;
  typename Gen::Params params;
  params.input_shape = {2, 2};
  params.axes = {-1};
  params.output_shape = {2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  EXPECT_EQ(gen->GetConformanceSpec().comparator_kind,
            ConformanceComparatorKind::kExact);
  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflReduceAll);
}

TEST(SingleOpsGeneratorsTest,
     ReductionBoolInfersOutputShapeWhenOmittedInParams) {
  using Gen = Reduction<SizeC<2>, bool, OpCodeC<kLiteRtOpCodeTflReduceAll>,
                        /*KeepDims=*/std::false_type,
                        /*AllowScalarOutput=*/std::false_type>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.axes = {-1};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Outputs().size(), 1);
  ASSERT_EQ(sg.Outputs()[0]->Type().first, kLiteRtRankedTensorType);
  const LiteRtLayout& layout =
      sg.Outputs()[0]->Type().second.ranked_tensor_type.layout;
  EXPECT_THAT(absl::MakeConstSpan(layout.dimensions, layout.rank),
              ElementsAre(2));
}

TEST(SingleOpsGeneratorsTest,
     ReductionBoolReferenceSupportsReduceAllAndReduceAny) {
  {
    using Gen = Reduction<SizeC<2>, bool, OpCodeC<kLiteRtOpCodeTflReduceAll>,
                          /*KeepDims=*/std::false_type,
                          /*AllowScalarOutput=*/std::false_type>;
    typename Gen::Params params;
    params.input_shape = {2, 2};
    params.axes = {-1};
    params.output_shape = {2};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<bool>({2, 2}, {true, true, true, false}));

    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<bool>().data, ElementsAre(true, false));
  }
  {
    using Gen = Reduction<SizeC<2>, bool, OpCodeC<kLiteRtOpCodeTflReduceAny>,
                          /*KeepDims=*/std::false_type,
                          /*AllowScalarOutput=*/std::false_type>;
    typename Gen::Params params;
    params.input_shape = {2, 2};
    params.axes = {-1};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<bool>({2, 2}, {false, false, false, true}));

    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Ops().size(), 1);
    EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflReduceAny);
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<bool>().data, ElementsAre(false, true));
  }
}

TEST(SingleOpsGeneratorsTest,
     ReductionDisallowScalarOutputValidatesParamsAndRngSampling) {
  using Gen = Reduction<SizeC<2>, bool, OpCodeC<kLiteRtOpCodeTflReduceAny>,
                        /*KeepDims=*/std::false_type,
                        /*AllowScalarOutput=*/std::false_type>;
  // Explicit mismatched output shape must be rejected.
  typename Gen::Params bad_out;
  bad_out.input_shape = {2, 3};
  bad_out.axes = {1};
  bad_out.output_shape = {5};
  EXPECT_THAT(Gen::Create(bad_out), IsError(kLiteRtStatusErrorInvalidArgument));

  // Reducing all axes produces scalar output, which is disallowed here.
  typename Gen::Params scalar_params;
  scalar_params.input_shape = {2, 3};
  scalar_params.axes = {0, 1};
  EXPECT_THAT(Gen::Create(scalar_params),
              IsError(kLiteRtStatusErrorInvalidArgument));

  // Randomized Create(rng) must always produce rank >= 1 output.
  for (int seed = 1; seed <= 10; ++seed) {
    std::mt19937 rng(seed);
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(rng));
    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Outputs().size(), 1);
    EXPECT_GE(sg.Outputs()[0]->Type().second.ranked_tensor_type.layout.rank, 1);
  }
}

TEST(SingleOpsGeneratorsTest,
     ReductionBoolKeepDimsAllowsFullAxisReductionOnRankOne) {
  {
    using Gen = Reduction<SizeC<1>, bool, OpCodeC<kLiteRtOpCodeTflReduceAll>,
                          /*KeepDims=*/std::true_type,
                          /*AllowScalarOutput=*/std::false_type>;
    typename Gen::Params params;
    params.input_shape = {3};
    params.axes = {0};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Outputs().size(), 1);
    const LiteRtLayout& layout =
        sg.Outputs()[0]->Type().second.ranked_tensor_type.layout;
    EXPECT_THAT(absl::MakeConstSpan(layout.dimensions, layout.rank),
                ElementsAre(1));

    VarBuffers inputs;
    inputs.push_back(MakeBuffer<bool>({3}, {true, false, true}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<bool>().data, ElementsAre(false));

    for (int seed = 1; seed <= 5; ++seed) {
      std::mt19937 rng(seed);
      LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr rand_gen, Gen::Create(rng));
      const LiteRtLayout& rand_layout = rand_gen->Graph()
                                            .Subgraph(0)
                                            .Outputs()[0]
                                            ->Type()
                                            .second.ranked_tensor_type.layout;
      EXPECT_THAT(absl::MakeConstSpan(rand_layout.dimensions, rand_layout.rank),
                  ElementsAre(1));
    }
  }
  {
    using Gen = Reduction<SizeC<1>, bool, OpCodeC<kLiteRtOpCodeTflReduceAny>,
                          /*KeepDims=*/std::true_type,
                          /*AllowScalarOutput=*/std::false_type>;
    typename Gen::Params params;
    params.input_shape = {3};
    params.axes = {0};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<bool>({3}, {false, true, false}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<bool>().data, ElementsAre(true));
  }
}

TEST(SingleOpsGeneratorsTest, QuantizeFloatToInt8ExportsOutputQuantParams) {
  using Gen = Quantize<float, int8_t, SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflQuantize);
  ASSERT_EQ(sg.Outputs().size(), 1);
  ASSERT_EQ(sg.Outputs()[0]->Qparams().first, kLiteRtQuantizationPerTensor);
  EXPECT_FLOAT_EQ(sg.Outputs()[0]->Qparams().second.per_tensor.scale, 0.04f);
  EXPECT_EQ(sg.Outputs()[0]->Qparams().second.per_tensor.zero_point, 10);
}

TEST(SingleOpsGeneratorsTest,
     QuantizeFloatToInt8ReferenceQuantizesUsingGeneratorSpec) {
  // Quantize<float, int8_t> configures output {scale=0.04, zero_point=10}:
  //   round(-0.4 / 0.04) + 10 = 0, 0 + 10 = 10, round(0.4 / 0.04) + 10 = 20.
  using Gen = Quantize<float, int8_t, SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({3}, {-0.4f, 0.0f, 0.4f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(0, 10, 20));
}

TEST(SingleOpsGeneratorsTest,
     QuantizeSupportsAllTypePairsAndRejectsSizeMismatch) {
  // float -> int16: output {0.004, 0}: {-0.4, 0.0, 0.4} -> {-100, 0, 100}.
  {
    using Gen = Quantize<float, int16_t, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<float>({3}, {-0.4f, 0.0f, 0.4f}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int16_t>().data, ElementsAre(-100, 0, 100));
  }
  // int8 -> int8: in {0.02, -5}, out {0.04, 10}:
  //   {-25, -5, 15} -> real {-0.4, 0.0, 0.4} -> {0, 10, 20}.
  {
    using Gen = Quantize<int8_t, int8_t, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int8_t>({3}, {-25, -5, 15}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(0, 10, 20));
  }
  // int8 -> int16: in {0.02, -5}, out {0.004, 0}:
  //   {-25, -5, 15} -> real {-0.4, 0.0, 0.4} -> {-100, 0, 100}.
  {
    using Gen = Quantize<int8_t, int16_t, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int8_t>({3}, {-25, -5, 15}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int16_t>().data, ElementsAre(-100, 0, 100));
  }
  // int16 -> int8: in {0.002, 0}, out {0.04, 10}:
  //   {-200, 0, 200} -> real {-0.4, 0.0, 0.4} -> {0, 10, 20}.
  {
    using Gen = Quantize<int16_t, int8_t, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    DefaultDevice device(123);
    RandomTensorDataBuilder builder;
    LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers rand_inputs,
                                gen->MakeInputs(device, builder));
    EXPECT_THAT(rand_inputs[0].Span<int16_t>(),
                Each(AllOf(Ge(-2500), Le(2500))));

    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int16_t>({3}, {-200, 0, 200}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(0, 10, 20));

    VarBuffers bad_outputs;
    bad_outputs.push_back(MakeBuffer<int8_t>({2}, {0, 0}));
    EXPECT_THAT(gen->Reference(inputs, bad_outputs),
                IsError(kLiteRtStatusErrorInvalidArgument));
  }
}

TEST(SingleOpsGeneratorsTest, CastInt32ToFloatExportsSingleCastOp) {
  using Gen = Cast<int32_t, float, SizeC<1>>;
  typename Gen::Params params;
  params.shape = {3};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflCast);
}

TEST(SingleOpsGeneratorsTest, CastReferenceSupportsNumericAndBoolConversions) {
  {
    using Gen = Cast<int32_t, float, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int32_t>({3}, {-3, 0, 7}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<float>().data, ElementsAre(-3.0f, 0.0f, 7.0f));
  }
  {
    using Gen = Cast<int32_t, bool, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    DefaultDevice device(123);
    RandomTensorDataBuilder builder;
    LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers rand_inputs,
                                gen->MakeInputs(device, builder));
    EXPECT_THAT(rand_inputs[0].Span<int32_t>(), Each(AllOf(Ge(-5), Le(5))));

    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int32_t>({3}, {-2, 0, 3}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<bool>().data, ElementsAre(true, false, true));
  }
  {
    using Gen = Cast<int32_t, int8_t, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    DefaultDevice device(123);
    RandomTensorDataBuilder builder;
    LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers rand_inputs,
                                gen->MakeInputs(device, builder));
    EXPECT_THAT(rand_inputs[0].Span<int32_t>(), Each(AllOf(Ge(-300), Le(300))));

    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int32_t>({3}, {-10, 0, 42}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(-10, 0, 42));

    VarBuffers bad_outputs;
    bad_outputs.push_back(MakeBuffer<int8_t>({2}, {0, 0}));
    EXPECT_THAT(gen->Reference(inputs, bad_outputs),
                IsError(kLiteRtStatusErrorInvalidArgument));
  }
  {
    using Gen = Cast<float, int32_t, SizeC<1>>;
    typename Gen::Params params;
    params.shape = {3};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<float>({3}, {-3.7f, 0.0f, 7.9f}));
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(-3, 0, 7));
  }
}

TEST(SingleOpsGeneratorsTest, RandomizedCreateMakeInputsReferenceRoundTrips) {
  EXPECT_THAT((RunRandomizedRoundTrip<LeakyRelu<SizeC<2>, float>>(11)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<LeakyRelu<SizeC<2>, int8_t>>(12)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<LeakyRelu<SizeC<2>, int16_t>>(28)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Prelu<SizeC<3>, float>>(13)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Prelu<SizeC<3>, int8_t>>(14)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Prelu<SizeC<3>, int16_t>>(29)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<AddN<SizeC<2>, float, SizeC<3>>>(15)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<AddN<SizeC<2>, int32_t, SizeC<3>>>(30)),
              IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          FloorConstDiv<SizeC<2>, int32_t, OpCodeC<kLiteRtOpCodeTflFloorDiv>>>(
          16)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          FloorConstDiv<SizeC<2>, int32_t, OpCodeC<kLiteRtOpCodeTflFloorMod>>>(
          17)),
      IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<LogicalNot<SizeC<2>>>(18)), IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<LogicalBinary<
           SizeC<2>, SizeC<1>, OpCodeC<kLiteRtOpCodeTflLogicalAnd>>>(19)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<LogicalBinary<
           SizeC<2>, SizeC<2>, OpCodeC<kLiteRtOpCodeTflLogicalOr>>>(20)),
      IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<BitwiseXor<SizeC<2>, SizeC<1>>>(21)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<RightShift<SizeC<2>>>(22)), IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          ArgMinMax<SizeC<2>, float, OpCodeC<kLiteRtOpCodeTflArgMax>>>(23)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          ArgMinMax<SizeC<2>, int8_t, OpCodeC<kLiteRtOpCodeTflArgMin>>>(24)),
      IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<
                  Reduction<SizeC<2>, bool, OpCodeC<kLiteRtOpCodeTflReduceAll>,
                            std::false_type, std::false_type>>(25)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<
                  Reduction<SizeC<1>, bool, OpCodeC<kLiteRtOpCodeTflReduceAny>,
                            std::true_type, std::false_type>>(30)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Quantize<float, int8_t, SizeC<2>>>(26)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Cast<float, int32_t, SizeC<2>>>(27)),
              IsOk());
}

TEST(SingleOpsGeneratorsTest, GatherExportsAndReferencesAxisOneIndices) {
  using Gen = Gather<SizeC<2>, SizeC<1>, int32_t>;
  typename Gen::Params params;
  params.params_shape = {2, 3};
  params.indices_shape = {2};
  params.indices_data = {2, 0};
  params.axis = 1;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {10, 20, 30, 40, 50, 60}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflGather);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(30, 10, 60, 40));
}

TEST(SingleOpsGeneratorsTest, GatherRejectsOutOfBoundsIndex) {
  using Gen = Gather<SizeC<2>, SizeC<1>, int32_t>;
  typename Gen::Params high_oob;
  high_oob.params_shape = {2, 3};
  high_oob.indices_shape = {2};
  high_oob.indices_data = {3, 0};
  high_oob.axis = 1;
  EXPECT_THAT(Gen::Create(high_oob),
              IsError(kLiteRtStatusErrorInvalidArgument));

  typename Gen::Params neg_oob = high_oob;
  neg_oob.indices_data = {-1, 0};
  EXPECT_THAT(Gen::Create(neg_oob), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, GatherNdExportsAndReferencesCoordinateTuples) {
  using Gen = GatherNd<SizeC<2>, SizeC<2>, SizeC<2>, int32_t>;
  typename Gen::Params params;
  params.params_shape = {2, 3};
  params.indices_shape = {2, 2};
  params.indices_data = {1, 2, 0, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {10, 20, 30, 40, 50, 60}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflGatherNd);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(60, 20));
}

TEST(SingleOpsGeneratorsTest, GatherNdRejectsOutOfBoundsCoordinate) {
  using Gen = GatherNd<SizeC<2>, SizeC<2>, SizeC<2>, int32_t>;
  typename Gen::Params bad;
  bad.params_shape = {2, 3};
  bad.indices_shape = {2, 2};
  bad.indices_data = {2, 0, 0, 1};

  EXPECT_THAT(Gen::Create(bad), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, StridedSliceShrinkDropsShrunkAxis) {
  using Gen = StridedSlice<SizeC<2>, int32_t, SizeC<1>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.begin = {1, 0};
  params.end = {2, 3};
  params.strides = {1, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {10, 20, 30, 40, 50, 60}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflStridedSlice);
  const LiteRtLayout& out_layout =
      sg.Outputs()[0]->Type().second.ranked_tensor_type.layout;
  EXPECT_THAT(absl::MakeConstSpan(out_layout.dimensions, out_layout.rank),
              ElementsAre(3));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(40, 50, 60));
}

TEST(SingleOpsGeneratorsTest, MirrorPadSymmetricIncludesBorderAndValidatesPad) {
  using SymGen =
      MirrorPad<SizeC<1>, float,
                std::integral_constant<tflite::MirrorPadMode,
                                       tflite::MirrorPadMode_SYMMETRIC>>;
  typename SymGen::Params params;
  params.input_shape = {3};
  params.paddings = {2, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(SymGen::Ptr gen, SymGen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({3}, {1.0f, 2.0f, 3.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<float>().data,
              ElementsAre(2.0f, 1.0f, 1.0f, 2.0f, 3.0f, 3.0f));

  typename SymGen::Params sym_oob;
  sym_oob.input_shape = {2};
  sym_oob.paddings = {3, 0};
  EXPECT_THAT(SymGen::Create(sym_oob),
              IsError(kLiteRtStatusErrorInvalidArgument));

  using RefGen =
      MirrorPad<SizeC<1>, float,
                std::integral_constant<tflite::MirrorPadMode,
                                       tflite::MirrorPadMode_REFLECT>>;
  typename RefGen::Params ref_oob;
  ref_oob.input_shape = {2};
  ref_oob.paddings = {2, 0};
  EXPECT_THAT(RefGen::Create(ref_oob),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, UnpackExportsTwoOutputsAndValidatesAxisSize) {
  using Gen = Unpack<SizeC<2>, int32_t, SizeC<0>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {1, 2, 3, 4, 5, 6}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflUnpack);
  ASSERT_EQ(sg.Outputs().size(), 2);
  LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers outputs,
                              RunMultiOutputReference(*gen, inputs));
  ASSERT_EQ(outputs.size(), 2);
  EXPECT_THAT(outputs[0].AsView<int32_t>().data, ElementsAre(1, 2, 3));
  EXPECT_THAT(outputs[1].AsView<int32_t>().data, ElementsAre(4, 5, 6));

  typename Gen::Params bad;
  bad.input_shape = {3, 3};
  EXPECT_THAT(Gen::Create(bad), IsError(kLiteRtStatusErrorInvalidArgument));

  typename Gen::Params unit_axis;
  unit_axis.input_shape = {1, 4};
  Gen direct_gen(unit_axis, nullptr);
  VarBuffers bad_inputs;
  bad_inputs.push_back(MakeBuffer<int32_t>({1, 4}, {1, 2, 3, 4}));
  VarBuffers bad_outputs;
  bad_outputs.push_back(MakeBuffer<int32_t>({2}, {0, 0}));
  bad_outputs.push_back(MakeBuffer<int32_t>({2}, {0, 0}));
  EXPECT_THAT(direct_gen.Reference(bad_inputs, bad_outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, SplitExportsTwoEqualOutputsAndRejectsOddAxis) {
  using Gen = Split<SizeC<2>, int32_t, SizeC<1>>;
  typename Gen::Params params;
  params.input_shape = {2, 4};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflSplit);
  LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers outputs,
                              RunMultiOutputReference(*gen, inputs));
  ASSERT_EQ(outputs.size(), 2);
  EXPECT_THAT(outputs[0].AsView<int32_t>().data, ElementsAre(1, 2, 5, 6));
  EXPECT_THAT(outputs[1].AsView<int32_t>().data, ElementsAre(3, 4, 7, 8));

  typename Gen::Params bad;
  bad.input_shape = {2, 3};
  EXPECT_THAT(Gen::Create(bad), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, SplitVExportsUnequalSplitsAndValidatesSum) {
  using Gen = SplitV<SizeC<2>, int32_t, SizeC<1>>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.split_sizes = {1, 2};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {1, 2, 3, 4, 5, 6}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflSplitV);
  LITERT_ASSERT_OK_AND_ASSIGN(VarBuffers outputs,
                              RunMultiOutputReference(*gen, inputs));
  ASSERT_EQ(outputs.size(), 2);
  EXPECT_THAT(outputs[0].AsView<int32_t>().data, ElementsAre(1, 4));
  EXPECT_THAT(outputs[1].AsView<int32_t>().data, ElementsAre(2, 3, 5, 6));

  typename Gen::Params bad;
  bad.input_shape = {2, 3};
  bad.split_sizes = {2, 2};
  EXPECT_THAT(Gen::Create(bad), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, ExpandDimsExportsCopiesDataAndValidatesBounds) {
  using Gen = ExpandDims<SizeC<2>, int32_t>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.axis = 1;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {1, 2, 3, 4, 5, 6}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflExpandDims);
  const LiteRtLayout& out_layout =
      sg.Outputs()[0]->Type().second.ranked_tensor_type.layout;
  EXPECT_THAT(absl::MakeConstSpan(out_layout.dimensions, out_layout.rank),
              ElementsAre(2, 1, 3));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(1, 2, 3, 4, 5, 6));

  typename Gen::Params bad_axis = params;
  bad_axis.axis = 3;
  EXPECT_THAT(Gen::Create(bad_axis),
              IsError(kLiteRtStatusErrorInvalidArgument));

  VarBuffers bad_outputs;
  bad_outputs.push_back(MakeBuffer<int32_t>({2}, {0, 0}));
  EXPECT_THAT(gen->Reference(inputs, bad_outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, SqueezeExportsCopiesDataAndValidatesAxis) {
  using Gen = Squeeze<SizeC<3>, int32_t>;
  typename Gen::Params params;
  params.input_shape = {2, 1, 3};
  params.axis = 1;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 1, 3}, {1, 2, 3, 4, 5, 6}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflSqueeze);
  const LiteRtLayout& out_layout =
      sg.Outputs()[0]->Type().second.ranked_tensor_type.layout;
  EXPECT_THAT(absl::MakeConstSpan(out_layout.dimensions, out_layout.rank),
              ElementsAre(2, 3));
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(1, 2, 3, 4, 5, 6));

  typename Gen::Params non_unit = params;
  non_unit.axis = 0;
  EXPECT_THAT(Gen::Create(non_unit),
              IsError(kLiteRtStatusErrorInvalidArgument));

  VarBuffers bad_outputs;
  bad_outputs.push_back(MakeBuffer<int32_t>({2}, {0, 0}));
  EXPECT_THAT(gen->Reference(inputs, bad_outputs),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, TileExportsRepeatsTensorAndRejectsZeroMultiple) {
  using Gen = Tile<SizeC<2>, int32_t>;
  typename Gen::Params params;
  params.input_shape = {1, 2};
  params.multiples = {2, 3};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({1, 2}, {7, 8}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflTile);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int32_t>().data,
              ElementsAre(7, 8, 7, 8, 7, 8, 7, 8, 7, 8, 7, 8));

  typename Gen::Params bad = params;
  bad.multiples = {0, 2};
  EXPECT_THAT(Gen::Create(bad), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, ReverseV2ExportsReversesAxisAndValidatesBounds) {
  using Gen = ReverseV2<SizeC<2>, int32_t>;
  typename Gen::Params params;
  params.input_shape = {2, 3};
  params.axis = 1;
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int32_t>({2, 3}, {1, 2, 3, 4, 5, 6}));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflReverseV2);
  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));
  EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(3, 2, 1, 6, 5, 4));

  typename Gen::Params bad = params;
  bad.axis = 2;
  EXPECT_THAT(Gen::Create(bad), IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, BroadcastToInt8ExportsVersion3Op) {
  using Gen = BroadcastTo<SizeC<1>, SizeC<2>, int8_t>;
  typename Gen::Params params;
  params.input_shape = {2};
  params.output_shape = {2, 2};

  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));

  const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
  ASSERT_EQ(sg.Ops().size(), 1);
  EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflBroadcastTo);
  EXPECT_THAT(GetOpVersion(gen->Graph(), sg.Op(0)), IsOkAndHolds(3));
}

TEST(SingleOpsGeneratorsTest, SpaceToDepthAndDepthToSpaceRearrangeBlocks) {
  {
    using Gen = SpaceDepthOp<OpCodeC<kLiteRtOpCodeTflSpaceToDepth>, int32_t>;
    typename Gen::Params params{{1, 2, 4, 1}};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(
        MakeBuffer<int32_t>({1, 2, 4, 1}, {1, 2, 5, 6, 3, 4, 7, 8}));

    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Ops().size(), 1);
    EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflSpaceToDepth);
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data,
                ElementsAre(1, 2, 3, 4, 5, 6, 7, 8));

    EXPECT_THAT(Gen::Create(typename Gen::Params{{1, 3, 2, 1}}),
                IsError(kLiteRtStatusErrorInvalidArgument));
  }
  {
    using Gen = SpaceDepthOp<OpCodeC<kLiteRtOpCodeTflDepthToSpace>, int32_t>;
    typename Gen::Params params{{1, 1, 2, 4}};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(
        MakeBuffer<int32_t>({1, 1, 2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}));

    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Ops().size(), 1);
    EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflDepthToSpace);
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data,
                ElementsAre(1, 2, 5, 6, 3, 4, 7, 8));

    EXPECT_THAT(Gen::Create(typename Gen::Params{{1, 1, 1, 3}}),
                IsError(kLiteRtStatusErrorInvalidArgument));
  }
}

TEST(SingleOpsGeneratorsTest, SpaceToBatchNdAndBatchToSpaceNdApplyPadAndCrop) {
  {
    using Gen =
        SpaceBatchNdOp<OpCodeC<kLiteRtOpCodeTflSpaceToBatchNd>, int32_t>;
    typename Gen::Params params{{1, 1, 2, 1}, {2, 2}, {1, 0, 0, 0}};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int32_t>({1, 1, 2, 1}, {10, 20}));

    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Ops().size(), 1);
    EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflSpaceToBatchNd);
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(0, 0, 10, 20));

    EXPECT_THAT(
        Gen::Create(typename Gen::Params{{1, 3, 2, 1}, {2, 2}, {0, 0, 0, 0}}),
        IsError(kLiteRtStatusErrorInvalidArgument));
  }
  {
    using Gen =
        SpaceBatchNdOp<OpCodeC<kLiteRtOpCodeTflBatchToSpaceNd>, int32_t>;
    typename Gen::Params params{{4, 1, 1, 1}, {2, 2}, {1, 0, 0, 0}};
    LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
    VarBuffers inputs;
    inputs.push_back(MakeBuffer<int32_t>({4, 1, 1, 1}, {1, 2, 3, 4}));

    const LiteRtSubgraphT& sg = gen->Graph().Subgraph(0);
    ASSERT_EQ(sg.Ops().size(), 1);
    EXPECT_EQ(sg.Op(0).OpCode(), kLiteRtOpCodeTflBatchToSpaceNd);
    LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                                RunSingleOutputReference(*gen, inputs));
    EXPECT_THAT(output.AsView<int32_t>().data, ElementsAre(3, 4));

    EXPECT_THAT(
        Gen::Create(typename Gen::Params{{4, 1, 1, 1}, {2, 2}, {2, 0, 0, 0}}),
        IsError(kLiteRtStatusErrorInvalidArgument));
  }
}

TEST(SingleOpsGeneratorsTest,
     TransposeConvInt8ReferenceAppliesExactQuantizedScale) {
  using Gen = TransposeConv<
      int8_t, std::integral_constant<tflite::Padding, tflite::Padding_VALID>,
      SizeC<1>, FaC<tflite::ActivationFunctionType_NONE>>;
  typename Gen::Params params;
  params.input_shape = {1, 1, 1, 1};
  params.filter_shape = {1, 2, 2, 1};
  params.output_shape = {1, 2, 2, 1};
  params.filter_data = {1, -2, 3, 4};
  params.bias_data = {2};
  params.quant.input = {0.5f, 0};
  params.quant.weight_scale = 0.5f;
  params.quant.output = {0.25f, 0};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<int8_t>({1, 1, 1, 1}, {2}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  // input_scale * weight_scale == output_scale == 0.25 -> out = 2 * w + 2.
  EXPECT_THAT(output.AsView<int8_t>().data, ElementsAre(4, -2, 8, 10));
}

TEST(SingleOpsGeneratorsTest, TransposeConvSameStrideTwoAccumulatesOverlap) {
  using Gen = TransposeConv<
      float, std::integral_constant<tflite::Padding, tflite::Padding_SAME>,
      SizeC<2>, FaC<tflite::ActivationFunctionType_NONE>>;
  typename Gen::Params params;
  params.input_shape = {1, 2, 2, 1};
  params.filter_shape = {1, 3, 3, 1};
  params.output_shape = {1, 4, 4, 1};
  params.filter_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
  params.bias_data = {0.0f};
  LITERT_ASSERT_OK_AND_ASSIGN(Gen::Ptr gen, Gen::Create(params));
  VarBuffers inputs;
  inputs.push_back(MakeBuffer<float>({1, 2, 2, 1}, {1.0f, 0.0f, 0.0f, 1.0f}));

  LITERT_ASSERT_OK_AND_ASSIGN(SimpleBuffer output,
                              RunSingleOutputReference(*gen, inputs));

  // pad_t = pad_l = max(0, (2-1)*2 + 3 - 4) / 2 = 0.
  // Input (0,0)=1 stamps filter at [0..2, 0..2]; input (1,1)=1 stamps top-left
  // 2x2 of filter at [2..3, 2..3], summing 9+1=10 at (2,2).
  EXPECT_THAT(output.AsView<float>().data,
              Pointwise(FloatNear(1e-6f),
                        {1.0f, 2.0f, 3.0f, 0.0f, 4.0f, 5.0f, 6.0f, 0.0f, 7.0f,
                         8.0f, 10.0f, 2.0f, 0.0f, 0.0f, 4.0f, 5.0f}));
}

TEST(SingleOpsGeneratorsTest,
     TransposeConvRejectsInvalidQuantParamsAndShapeOverflow) {
  using Int8Gen = TransposeConv<
      int8_t, std::integral_constant<tflite::Padding, tflite::Padding_VALID>,
      SizeC<1>, FaC<tflite::ActivationFunctionType_NONE>>;
  typename Int8Gen::Params base;
  base.input_shape = {1, 1, 1, 1};
  base.filter_shape = {1, 2, 2, 1};
  base.output_shape = {1, 2, 2, 1};
  base.filter_data.assign(4, 1);
  base.bias_data = {0};

  typename Int8Gen::Params bad_zp = base;
  bad_zp.quant.input.zero_point = 200;
  EXPECT_THAT(Int8Gen::Create(bad_zp),
              IsError(kLiteRtStatusErrorInvalidArgument));

  typename Int8Gen::Params underflow_bias = base;
  underflow_bias.quant.input.scale = 1e-30f;
  underflow_bias.quant.weight_scale = 1e-30f;
  EXPECT_THAT(Int8Gen::Create(underflow_bias),
              IsError(kLiteRtStatusErrorInvalidArgument));

  using OverflowGen = TransposeConv<
      float, std::integral_constant<tflite::Padding, tflite::Padding_SAME>,
      SizeC<2>, FaC<tflite::ActivationFunctionType_NONE>>;
  typename OverflowGen::Params overflow;
  overflow.input_shape = {1, std::numeric_limits<int32_t>::max(), 1, 1};
  overflow.filter_shape = {1, 3, 3, 1};
  overflow.output_shape = {1, 2, 2, 1};
  overflow.filter_data.assign(9, 1.0f);
  overflow.bias_data = {0.0f};
  EXPECT_THAT(OverflowGen::Create(overflow),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(SingleOpsGeneratorsTest, RandomizedRoundTripsCoverShapeManip) {
  EXPECT_THAT((RunRandomizedRoundTrip<ExpandDims<SizeC<2>, float>>(41)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Squeeze<SizeC<3>, float>>(42)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Tile<SizeC<2>, float>>(43)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<ReverseV2<SizeC<2>, float>>(44)), IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<BroadcastTo<SizeC<1>, SizeC<3>, int8_t>>(45)),
      IsOk());
}

TEST(SingleOpsGeneratorsTest, RandomizedRoundTripsCoverIndexing) {
  EXPECT_THAT((RunRandomizedRoundTrip<Gather<SizeC<2>, SizeC<1>, float>>(31)),
              IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<GatherNd<SizeC<3>, SizeC<2>, SizeC<2>, float>>(
          32)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<StridedSlice<SizeC<2>, float, SizeC<0>>>(33)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<StridedSlice<SizeC<2>, float, SizeC<1>>>(34)),
      IsOk());
}

TEST(SingleOpsGeneratorsTest, RandomizedRoundTripsCoverPackSplit) {
  EXPECT_THAT((RunRandomizedRoundTrip<Pack<SizeC<2>, float, SizeC<1>>>(37)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Unpack<SizeC<2>, float, SizeC<0>>>(38)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Split<SizeC<2>, float, SizeC<1>>>(39)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<SplitV<SizeC<2>, float, SizeC<1>>>(40)),
              IsOk());
}

TEST(SingleOpsGeneratorsTest, RandomizedRoundTripsCoverPad) {
  EXPECT_THAT((RunRandomizedRoundTrip<Padv2<SizeC<2>, float>>(35)), IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          MirrorPad<SizeC<2>, float,
                    std::integral_constant<tflite::MirrorPadMode,
                                           tflite::MirrorPadMode_SYMMETRIC>>>(
          36)),
      IsOk());
}

TEST(SingleOpsGeneratorsTest, RandomizedRoundTripsCoverSpatial) {
  EXPECT_THAT(
      (RunRandomizedRoundTrip<ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeBilinear>,
                                       float, std::false_type, std::true_type>>(
          46)),
      IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<
                  ResizeOp<OpCodeC<kLiteRtOpCodeTflResizeNearestNeighbor>,
                           int8_t, std::true_type, std::false_type>>(47)),
              IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          SpaceDepthOp<OpCodeC<kLiteRtOpCodeTflSpaceToDepth>, float>>(48)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          SpaceDepthOp<OpCodeC<kLiteRtOpCodeTflDepthToSpace>, float>>(49)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          SpaceBatchNdOp<OpCodeC<kLiteRtOpCodeTflSpaceToBatchNd>, float>>(50)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<
          SpaceBatchNdOp<OpCodeC<kLiteRtOpCodeTflBatchToSpaceNd>, float>>(51)),
      IsOk());
}

TEST(SingleOpsGeneratorsTest, RandomizedRoundTripsCoverTransposeConv) {
  EXPECT_THAT(
      (RunRandomizedRoundTrip<TransposeConv<
           float, std::integral_constant<tflite::Padding, tflite::Padding_SAME>,
           SizeC<2>, FaC<tflite::ActivationFunctionType_RELU>>>(52)),
      IsOk());
  EXPECT_THAT(
      (RunRandomizedRoundTrip<TransposeConv<
           int8_t,
           std::integral_constant<tflite::Padding, tflite::Padding_VALID>,
           SizeC<1>, FaC<tflite::ActivationFunctionType_NONE>>>(53)),
      IsOk());
}
}  // namespace
}  // namespace litert::testing
