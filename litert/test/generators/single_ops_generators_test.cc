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
#include "litert/test/generators/common.h"
#include "litert/test/generators/reduction.h"
#include "litert/test/matchers.h"
#include "litert/test/simple_buffer.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert::testing {
namespace {

using ::litert::internal::GetTflOptions;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Ge;
using ::testing::Le;
using ::testing::litert::IsError;
using ::testing::litert::IsOk;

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
// `gen.Reference(inputs, outputs)`, and returns the single output buffer.
Expected<SimpleBuffer> RunSingleOutputReference(const TestGraph& gen,
                                                const VarBuffers& inputs) {
  const LiteRtSubgraphT& sg = gen.Graph().Subgraph(0);
  Expected<VarBuffers> outputs =
      SimpleBuffer::LikeSignature(sg.Outputs().begin(), sg.Outputs().end());
  if (!outputs) {
    return outputs.Error();
  }
  if (outputs->size() != 1) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Expected a single output tensor.");
  }
  if (Expected<void> status = gen.Reference(inputs, *outputs); !status) {
    return status.Error();
  }
  return std::move((*outputs)[0]);
}

// Smoke-tests `Gen::Create(rng)` -> `MakeInputs` -> `Reference` with a fixed
// seed.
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
  Expected<SimpleBuffer> output = RunSingleOutputReference(**gen, *inputs);
  if (!output) {
    return output.Error();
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

TEST(SingleOpsGeneratorsTest, RandomizedCreateMakeInputsReferenceRoundTrips) {
  EXPECT_THAT((RunRandomizedRoundTrip<LeakyRelu<SizeC<2>, float>>(11)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<LeakyRelu<SizeC<2>, int8_t>>(12)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<LeakyRelu<SizeC<2>, int16_t>>(28)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Prelu<SizeC<3>, float>>(13)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Prelu<SizeC<3>, int8_t>>(14)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<Prelu<SizeC<3>, int16_t>>(29)), IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<
                  Reduction<SizeC<2>, bool, OpCodeC<kLiteRtOpCodeTflReduceAll>,
                            std::false_type, std::false_type>>(25)),
              IsOk());
  EXPECT_THAT((RunRandomizedRoundTrip<
                  Reduction<SizeC<1>, bool, OpCodeC<kLiteRtOpCodeTflReduceAny>,
                            std::true_type, std::false_type>>(30)),
              IsOk());
}

}  // namespace
}  // namespace litert::testing
