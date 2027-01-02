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

#include "litert/vendors/nvidia/compiler/diffusion_tensor_ops.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

// A FLOAT32 tensor of `dims` computed at run time.
DiffusionOpTensor Runtime(std::vector<int64_t> dims) {
  DiffusionOpTensor tensor;
  tensor.runtime = true;
  tensor.float32_unquantized = true;
  tensor.is_static = true;
  tensor.dims = std::move(dims);
  return tensor;
}

// The ways a tensor is not FLOAT32 data of a static shape, each applied to a
// copy of `tensor`. The first two only matter for the data an op reads.
std::vector<DiffusionOpTensor> NotStaticFloat32(
    const DiffusionOpTensor& tensor) {
  std::vector<DiffusionOpTensor> out;
  DiffusionOpTensor other_type = tensor;
  other_type.float32_unquantized = false;
  out.push_back(other_type);
  DiffusionOpTensor dynamic = tensor;
  dynamic.is_static = false;
  out.push_back(dynamic);
  if (!tensor.dims.empty()) {
    DiffusionOpTensor empty = tensor;
    empty.dims[0] = 0;
    out.push_back(empty);
  }
  DiffusionOpTensor too_many = tensor;
  too_many.dims.assign(kMaxDiffusionTensorRank + 1, 1);
  out.push_back(too_many);
  return out;
}

TEST(DiffusionOpTensorTest, StaticFloat32HasPositiveDimensionsWithinTheRank) {
  EXPECT_TRUE(IsDiffusionStaticFloat32(Runtime({1, 2, 3})));
  EXPECT_TRUE(IsDiffusionStaticFloat32(Runtime({})));
  EXPECT_TRUE(IsDiffusionStaticFloat32(
      Runtime(std::vector<int64_t>(kMaxDiffusionTensorRank, 2))));
  for (const DiffusionOpTensor& tensor : NotStaticFloat32(Runtime({1, 2, 3}))) {
    EXPECT_FALSE(IsDiffusionStaticFloat32(tensor));
    EXPECT_FALSE(IsDiffusionRuntimeFloat32(tensor));
  }
}

TEST(DiffusionOpTensorTest, RuntimeFloat32IsNotAConstant) {
  DiffusionOpTensor constant = Runtime({4});
  constant.runtime = false;
  EXPECT_TRUE(IsDiffusionStaticFloat32(constant));
  EXPECT_FALSE(IsDiffusionRuntimeFloat32(constant));
  EXPECT_TRUE(IsDiffusionRuntimeFloat32(Runtime({4})));
}

TEST(DiffusionRoundingTest, TakenUnderDiffusionForOneShape) {
  EXPECT_TRUE(
      AcceptsDiffusionRounding(true, Runtime({1, 64}), Runtime({1, 64})));
  EXPECT_TRUE(AcceptsDiffusionRounding(true, Runtime({}), Runtime({})));
}

TEST(DiffusionRoundingTest, DeclinedOutsideTheRule) {
  const DiffusionOpTensor value = Runtime({1, 64});
  EXPECT_FALSE(AcceptsDiffusionRounding(false, value, value));
  EXPECT_FALSE(AcceptsDiffusionRounding(true, value, Runtime({64, 1})));
  DiffusionOpTensor constant = value;
  constant.runtime = false;
  EXPECT_FALSE(AcceptsDiffusionRounding(true, constant, value));
  for (const DiffusionOpTensor& bad : NotStaticFloat32(value)) {
    EXPECT_FALSE(AcceptsDiffusionRounding(true, bad, value));
    EXPECT_FALSE(AcceptsDiffusionRounding(true, value, bad));
  }
}

TEST(DiffusionLeakyReluTest, TakenForAlphaFromZeroToOne) {
  const DiffusionOpTensor value = Runtime({1, 32, 8});
  for (const float alpha : {0.0f, 0.01f, 0.1f, 1.0f}) {
    EXPECT_TRUE(AcceptsDiffusionLeakyRelu(true, value, value, alpha)) << alpha;
  }
}

TEST(DiffusionLeakyReluTest, DeclinedOutsideTheRule) {
  const DiffusionOpTensor value = Runtime({1, 32, 8});
  EXPECT_FALSE(AcceptsDiffusionLeakyRelu(false, value, value, 0.1f));
  EXPECT_FALSE(
      AcceptsDiffusionLeakyRelu(true, value, Runtime({1, 8, 32}), 0.1f));
  for (const float alpha : {-0.1f, 1.5f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_FALSE(AcceptsDiffusionLeakyRelu(true, value, value, alpha)) << alpha;
  }
  for (const DiffusionOpTensor& bad : NotStaticFloat32(value)) {
    EXPECT_FALSE(AcceptsDiffusionLeakyRelu(true, bad, value, 0.1f));
    EXPECT_FALSE(AcceptsDiffusionLeakyRelu(true, value, bad, 0.1f));
  }
}

// max(x, alpha * x) is the leaky ReLU for every alpha the rule takes.
TEST(DiffusionLeakyReluTest, TheLoweringIsTheOpForTheAlphasTaken) {
  for (const float alpha : {0.0f, 0.01f, 0.1f, 1.0f}) {
    for (const float x : {-1000.0f, -2.5f, -0.0f, 0.0f, 0.75f, 300.0f}) {
      const float expected = x >= 0.0f ? x : alpha * x;
      EXPECT_EQ(std::fmax(x, alpha * x), expected) << alpha << " " << x;
    }
  }
}

DiffusionPadFacts PadFacts(std::vector<int64_t> in, std::vector<int32_t> pads,
                           std::vector<int64_t> out) {
  DiffusionPadFacts facts;
  facts.input = Runtime(std::move(in));
  facts.output = Runtime(std::move(out));
  facts.paddings_constant_int32 = true;
  facts.paddings_dims = {static_cast<int64_t>(pads.size() / 2), 2};
  facts.paddings = std::move(pads);
  return facts;
}

TEST(DiffusionPadTest, PadsBothSidesOfOneAxisOfRankThree) {
  const auto plan = PlanDiffusionPad(
      true, PadFacts({1, 16, 40}, {0, 0, 0, 0, 1, 1}, {1, 16, 42}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->before, ElementsAre(0, 0, 1));
  EXPECT_THAT(plan->after, ElementsAre(0, 0, 1));
}

TEST(DiffusionPadTest, PadsBeforeOnly) {
  const auto plan = PlanDiffusionPad(
      true, PadFacts({1, 16, 40}, {0, 0, 0, 0, 2, 0}, {1, 16, 42}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->before, ElementsAre(0, 0, 2));
  EXPECT_THAT(plan->after, ElementsAre(0, 0, 0));
}

TEST(DiffusionPadTest, PadsSeveralAxesOfRankFour) {
  const auto plan = PlanDiffusionPad(
      true, PadFacts({1, 1, 90, 8}, {0, 0, 0, 0, 5, 6, 0, 3}, {1, 1, 101, 11}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->before, ElementsAre(0, 0, 5, 0));
  EXPECT_THAT(plan->after, ElementsAre(0, 0, 6, 3));
}

TEST(DiffusionPadTest, PaddingOfNothingIsTaken) {
  const auto plan =
      PlanDiffusionPad(true, PadFacts({2, 3}, {0, 0, 0, 0}, {2, 3}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->before, ElementsAre(0, 0));
  EXPECT_THAT(plan->after, ElementsAre(0, 0));
}

// The output is compared with the input and the paddings without a sum that
// overflows.
TEST(DiffusionPadTest, SizesNearTheLargestAreComparedExactly) {
  const int64_t max = std::numeric_limits<int64_t>::max();
  const auto plan = PlanDiffusionPad(true, PadFacts({max - 3}, {1, 2}, {max}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->before, ElementsAre(1));
  EXPECT_THAT(plan->after, ElementsAre(2));
  // Paddings that would grow the input past the largest size.
  EXPECT_FALSE(
      PlanDiffusionPad(true, PadFacts({max - 1}, {1, 2}, {max})).has_value());
  EXPECT_FALSE(
      PlanDiffusionPad(true, PadFacts({max}, {1, 0}, {max})).has_value());
  const int32_t most = std::numeric_limits<int32_t>::max();
  EXPECT_FALSE(
      PlanDiffusionPad(true, PadFacts({max}, {most, most}, {1})).has_value());
}

TEST(DiffusionPadTest, DeclinedOutsideTheRule) {
  const DiffusionPadFacts base =
      PadFacts({1, 16, 40}, {0, 0, 0, 0, 1, 1}, {1, 16, 42});
  ASSERT_TRUE(PlanDiffusionPad(true, base).has_value());
  EXPECT_FALSE(PlanDiffusionPad(false, base).has_value());

  const std::vector<std::function<void(DiffusionPadFacts&)>> changes = {
      // Paddings computed at run time, or of another type.
      [](DiffusionPadFacts& f) { f.paddings_constant_int32 = false; },
      // Paddings that are not [rank, 2].
      [](DiffusionPadFacts& f) { f.paddings_dims = {6}; },
      [](DiffusionPadFacts& f) { f.paddings_dims = {2, 3}; },
      [](DiffusionPadFacts& f) { f.paddings_dims = {3, 1}; },
      [](DiffusionPadFacts& f) { f.paddings.pop_back(); },
      // A negative padding, which crops.
      [](DiffusionPadFacts& f) { f.paddings = {0, 0, 0, 0, -1, 3}; },
      // An output that is not the input grown by the paddings.
      [](DiffusionPadFacts& f) { f.output.dims = {1, 16, 41}; },
      [](DiffusionPadFacts& f) { f.output.dims = {1, 1, 16, 42}; },
      // A constant input.
      [](DiffusionPadFacts& f) { f.input.runtime = false; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    DiffusionPadFacts facts = base;
    changes[i](facts);
    EXPECT_FALSE(PlanDiffusionPad(true, facts).has_value()) << "change " << i;
  }
  for (const DiffusionOpTensor& bad : NotStaticFloat32(base.input)) {
    DiffusionPadFacts facts = base;
    facts.input = bad;
    EXPECT_FALSE(PlanDiffusionPad(true, facts).has_value());
    facts = base;
    facts.output = bad;
    EXPECT_FALSE(PlanDiffusionPad(true, facts).has_value());
  }
  // A scalar has no axis to pad.
  DiffusionPadFacts scalar = PadFacts({}, {}, {});
  EXPECT_FALSE(PlanDiffusionPad(true, scalar).has_value());
}

DiffusionStridedSliceFacts SliceFacts(std::vector<int64_t> in,
                                      std::vector<int32_t> begin,
                                      std::vector<int32_t> end,
                                      std::vector<int32_t> strides,
                                      std::vector<int64_t> out) {
  DiffusionStridedSliceFacts facts;
  facts.input = Runtime(std::move(in));
  facts.output = Runtime(std::move(out));
  facts.indices_constant_int32 = true;
  facts.begin = std::move(begin);
  facts.end = std::move(end);
  facts.strides = std::move(strides);
  facts.options_read = true;
  return facts;
}

TEST(DiffusionStridedSliceTest, EveryFourthOfTheLastAxis) {
  const auto plan = PlanDiffusionStridedSlice(
      true, SliceFacts({1, 1, 1, 96}, {0, 0, 0, 0}, {1, 1, 1, 96}, {1, 1, 1, 4},
                       {1, 1, 1, 24}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->start, ElementsAre(0, 0, 0, 0));
  EXPECT_THAT(plan->size, ElementsAre(1, 1, 1, 24));
  EXPECT_THAT(plan->stride, ElementsAre(1, 1, 1, 4));
}

TEST(DiffusionStridedSliceTest, AStrideThatDoesNotDivideRoundsUp) {
  // Elements 1, 4, 7 of ten.
  const auto plan =
      PlanDiffusionStridedSlice(true, SliceFacts({10}, {1}, {9}, {3}, {3}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->start, ElementsAre(1));
  EXPECT_THAT(plan->size, ElementsAre(3));
  EXPECT_THAT(plan->stride, ElementsAre(3));
}

TEST(DiffusionStridedSliceTest, MasksTakeTheWholeOfTheirSide) {
  DiffusionStridedSliceFacts facts =
      SliceFacts({4, 10}, {3, 5}, {1, 7}, {1, 1}, {4, 2});
  // Axis 0 ignores both its begin and its end; axis 1 keeps [5, 7).
  facts.begin_mask = 1;
  facts.end_mask = 1;
  auto plan = PlanDiffusionStridedSlice(true, facts);
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->start, ElementsAre(0, 5));
  EXPECT_THAT(plan->size, ElementsAre(4, 2));

  // Axis 1 from its begin to the end of the axis.
  facts = SliceFacts({4, 10}, {0, 6}, {4, 0}, {1, 1}, {4, 4});
  facts.end_mask = 2;
  plan = PlanDiffusionStridedSlice(true, facts);
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->start, ElementsAre(0, 6));
  EXPECT_THAT(plan->size, ElementsAre(4, 4));
}

TEST(DiffusionStridedSliceTest, NegativeBeginAndEndCountFromTheEnd) {
  const auto plan = PlanDiffusionStridedSlice(
      true, SliceFacts({2, 10}, {0, -4}, {2, -1}, {1, 1}, {2, 3}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->start, ElementsAre(0, 6));
  EXPECT_THAT(plan->size, ElementsAre(2, 3));
}

// The elements kept are counted without a sum that overflows: every second
// element of the longest axis.
TEST(DiffusionStridedSliceTest, SizesNearTheLargestAreCountedExactly) {
  const int64_t max = std::numeric_limits<int64_t>::max();
  DiffusionStridedSliceFacts facts =
      SliceFacts({max}, {0}, {0}, {2}, {(max - 1) / 2 + 1});
  facts.end_mask = 1;
  const auto plan = PlanDiffusionStridedSlice(true, facts);
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->start, ElementsAre(0));
  EXPECT_THAT(plan->size, ElementsAre((max - 1) / 2 + 1));
  facts.output.dims = {(max - 1) / 2};
  EXPECT_FALSE(PlanDiffusionStridedSlice(true, facts).has_value());
}

TEST(DiffusionStridedSliceTest, DeclinedOutsideTheRule) {
  const DiffusionStridedSliceFacts base =
      SliceFacts({2, 10}, {0, 2}, {2, 8}, {1, 2}, {2, 3});
  ASSERT_TRUE(PlanDiffusionStridedSlice(true, base).has_value());
  EXPECT_FALSE(PlanDiffusionStridedSlice(false, base).has_value());

  const std::vector<std::function<void(DiffusionStridedSliceFacts&)>> changes =
      {
          [](DiffusionStridedSliceFacts& f) {
            f.indices_constant_int32 = false;
          },
          [](DiffusionStridedSliceFacts& f) { f.options_read = false; },
          // Masks that change the rank, and end read as an offset.
          [](DiffusionStridedSliceFacts& f) { f.shrink_axis_mask = 1; },
          [](DiffusionStridedSliceFacts& f) { f.new_axis_mask = 1; },
          [](DiffusionStridedSliceFacts& f) { f.ellipsis_mask = 2; },
          [](DiffusionStridedSliceFacts& f) { f.offset = true; },
          // Fewer indices than axes.
          [](DiffusionStridedSliceFacts& f) { f.begin = {0}; },
          [](DiffusionStridedSliceFacts& f) { f.end = {2}; },
          [](DiffusionStridedSliceFacts& f) { f.strides = {1}; },
          // A stride that does not advance, and one that walks back.
          [](DiffusionStridedSliceFacts& f) { f.strides = {1, 0}; },
          [](DiffusionStridedSliceFacts& f) { f.strides = {1, -1}; },
          // A slice that would be clamped to the axis, and an empty one.
          [](DiffusionStridedSliceFacts& f) { f.end = {2, 11}; },
          [](DiffusionStridedSliceFacts& f) { f.begin = {0, -11}; },
          [](DiffusionStridedSliceFacts& f) { f.begin = {0, 8}; },
          [](DiffusionStridedSliceFacts& f) { f.begin = {0, 10}; },
          // An output of another shape.
          [](DiffusionStridedSliceFacts& f) { f.output.dims = {2, 4}; },
          [](DiffusionStridedSliceFacts& f) { f.output.dims = {6}; },
          // A constant input.
          [](DiffusionStridedSliceFacts& f) { f.input.runtime = false; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    DiffusionStridedSliceFacts facts = base;
    changes[i](facts);
    EXPECT_FALSE(PlanDiffusionStridedSlice(true, facts).has_value())
        << "change " << i;
  }
  for (const DiffusionOpTensor& bad : NotStaticFloat32(base.input)) {
    DiffusionStridedSliceFacts facts = base;
    facts.input = bad;
    EXPECT_FALSE(PlanDiffusionStridedSlice(true, facts).has_value());
    facts = base;
    facts.output = bad;
    EXPECT_FALSE(PlanDiffusionStridedSlice(true, facts).has_value());
  }
}

DiffusionReverseFacts ReverseFacts(std::vector<int64_t> dims,
                                   std::vector<int32_t> axes) {
  DiffusionReverseFacts facts;
  facts.input = Runtime(dims);
  facts.output = Runtime(std::move(dims));
  facts.axes_constant_int32 = true;
  facts.axes = std::move(axes);
  return facts;
}

TEST(DiffusionReverseTest, TheLastAxisOfRankThree) {
  const auto plan = PlanDiffusionReverse(true, ReverseFacts({1, 1, 8}, {2}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->axes, ElementsAre(2));
}

TEST(DiffusionReverseTest, AxesAreNormalizedAndOrdered) {
  const auto plan =
      PlanDiffusionReverse(true, ReverseFacts({2, 3, 4, 5}, {-1, 1}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->axes, ElementsAre(1, 3));
}

TEST(DiffusionReverseTest, NoAxisReversesNothing) {
  const auto plan = PlanDiffusionReverse(true, ReverseFacts({2, 3}, {}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_THAT(plan->axes, IsEmpty());
}

TEST(DiffusionReverseTest, DeclinedOutsideTheRule) {
  const DiffusionReverseFacts base = ReverseFacts({1, 1, 8}, {2});
  ASSERT_TRUE(PlanDiffusionReverse(true, base).has_value());
  EXPECT_FALSE(PlanDiffusionReverse(false, base).has_value());

  const std::vector<std::function<void(DiffusionReverseFacts&)>> changes = {
      [](DiffusionReverseFacts& f) { f.axes_constant_int32 = false; },
      // An axis out of range, from either end, and one given twice.
      [](DiffusionReverseFacts& f) { f.axes = {3}; },
      [](DiffusionReverseFacts& f) { f.axes = {-4}; },
      [](DiffusionReverseFacts& f) { f.axes = {2, -1}; },
      // An output of another shape.
      [](DiffusionReverseFacts& f) { f.output.dims = {1, 8, 1}; },
      // A constant input.
      [](DiffusionReverseFacts& f) { f.input.runtime = false; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    DiffusionReverseFacts facts = base;
    changes[i](facts);
    EXPECT_FALSE(PlanDiffusionReverse(true, facts).has_value())
        << "change " << i;
  }
  for (const DiffusionOpTensor& bad : NotStaticFloat32(base.input)) {
    DiffusionReverseFacts facts = base;
    facts.input = bad;
    facts.output = bad;
    EXPECT_FALSE(PlanDiffusionReverse(true, facts).has_value());
  }
  // A scalar has no axis.
  EXPECT_FALSE(PlanDiffusionReverse(true, ReverseFacts({}, {})).has_value());
}

TEST(DiffusionReverseTest, ReversedPositionsRunFromTheLastToTheFirst) {
  EXPECT_THAT(DiffusionReversedPositions(4), ElementsAre(3, 2, 1, 0));
  EXPECT_THAT(DiffusionReversedPositions(1), ElementsAre(0));
  EXPECT_THAT(DiffusionReversedPositions(0), IsEmpty());
}

DiffusionAveragePoolFacts PoolFacts(std::vector<int64_t> in, int32_t filter_h,
                                    int32_t filter_w, int32_t stride_h,
                                    int32_t stride_w,
                                    std::vector<int64_t> out) {
  DiffusionAveragePoolFacts facts;
  facts.input = Runtime(std::move(in));
  facts.output = Runtime(std::move(out));
  facts.options_read = true;
  facts.padding_valid = true;
  facts.filter_h = filter_h;
  facts.filter_w = filter_w;
  facts.stride_h = stride_h;
  facts.stride_w = stride_w;
  facts.activation_supported = true;
  return facts;
}

TEST(DiffusionAveragePoolTest, ARowOfWindowsOfFive) {
  const auto plan = PlanDiffusionAveragePool(
      true, PoolFacts({1, 1, 30, 12}, 1, 5, 1, 5, {1, 1, 6, 12}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->window_h, 1);
  EXPECT_EQ(plan->window_w, 5);
  EXPECT_EQ(plan->output_h, 1);
  EXPECT_EQ(plan->output_w, 6);
}

TEST(DiffusionAveragePoolTest, WindowsOfBothAxes) {
  const auto plan = PlanDiffusionAveragePool(
      true, PoolFacts({2, 6, 8, 3}, 3, 2, 3, 2, {2, 2, 4, 3}));
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->window_h, 3);
  EXPECT_EQ(plan->window_w, 2);
  EXPECT_EQ(plan->output_h, 2);
  EXPECT_EQ(plan->output_w, 4);
}

TEST(DiffusionAveragePoolTest, DeclinedOutsideTheRule) {
  const DiffusionAveragePoolFacts base =
      PoolFacts({1, 1, 30, 12}, 1, 5, 1, 5, {1, 1, 6, 12});
  ASSERT_TRUE(PlanDiffusionAveragePool(true, base).has_value());
  EXPECT_FALSE(PlanDiffusionAveragePool(false, base).has_value());

  const std::vector<std::function<void(DiffusionAveragePoolFacts&)>> changes = {
      [](DiffusionAveragePoolFacts& f) { f.options_read = false; },
      // SAME padding.
      [](DiffusionAveragePoolFacts& f) { f.padding_valid = false; },
      [](DiffusionAveragePoolFacts& f) { f.activation_supported = false; },
      // Overlapping windows, and windows with gaps.
      [](DiffusionAveragePoolFacts& f) {
        f.stride_w = 1;
        f.output.dims = {1, 1, 26, 12};
      },
      [](DiffusionAveragePoolFacts& f) {
        f.stride_w = 10;
        f.output.dims = {1, 1, 3, 12};
      },
      [](DiffusionAveragePoolFacts& f) { f.stride_h = 2; },
      // No window.
      [](DiffusionAveragePoolFacts& f) {
        f.filter_h = 0;
        f.stride_h = 0;
      },
      // An input that is not whole windows.
      [](DiffusionAveragePoolFacts& f) { f.input.dims = {1, 1, 32, 12}; },
      // An output of another shape.
      [](DiffusionAveragePoolFacts& f) { f.output.dims = {1, 1, 6, 7}; },
      [](DiffusionAveragePoolFacts& f) { f.output.dims = {1, 1, 7, 12}; },
      [](DiffusionAveragePoolFacts& f) { f.output.dims = {1, 6, 12}; },
      // An input that is not NHWC, and a constant one.
      [](DiffusionAveragePoolFacts& f) { f.input.dims = {1, 30, 12}; },
      [](DiffusionAveragePoolFacts& f) { f.input.runtime = false; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    DiffusionAveragePoolFacts facts = base;
    changes[i](facts);
    EXPECT_FALSE(PlanDiffusionAveragePool(true, facts).has_value())
        << "change " << i;
  }
  for (const DiffusionOpTensor& bad : NotStaticFloat32(base.input)) {
    DiffusionAveragePoolFacts facts = base;
    facts.input = bad;
    EXPECT_FALSE(PlanDiffusionAveragePool(true, facts).has_value());
    facts = base;
    facts.output = bad;
    EXPECT_FALSE(PlanDiffusionAveragePool(true, facts).has_value());
  }
}

}  // namespace
}  // namespace litert::nvidia
