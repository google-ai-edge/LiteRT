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

// What rotated_linear_graph_test relies on of its models and inputs, held
// without a GPU: the plugin takes every composite, as the partition function
// would see it; the references are finite and not zero; and the data tells
// the right result from those of a transposed rotation factor, of a missing
// centered term, and of another form of dynamic_int8, by more than the
// engine may differ from the reference.

#include "litert/vendors/nvidia/compiler/rotated_linear_graph_cases.h"

#include <cmath>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/decomposition_source.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_decomposition.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_op.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_reference.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_test_model.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::rotated_linear_cases {
namespace {

constexpr reference::Form kForms[] = {reference::Form::kSpec,
                                      reference::Form::kReference,
                                      reference::Form::kFloat};

TEST(RotatedLinearGraphCasesTest, ThePluginTakesEveryComposite) {
  std::vector<Case> cases = AllCases();
  for (const Factor& weight :
       {Int4PerRow(), Int8PerRow(), Int2PerRow(),
        Factor{tflite::TensorType_INT4, Record::kPerTensor}}) {
    cases.push_back(ExactCase(weight));
  }
  EXPECT_GE(cases.size(), 75u);
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const rotated_linear_test::Model model = rotated_linear_test::Build(c.spec);
    ASSERT_TRUE(model.ok());
    const ScopedDecompositionSource source(model.Get());
    RotatedLinearOp op;
    ASSERT_STREQ(ParseRotatedLinear(model.Composite(), {}, &op), nullptr);
    ASSERT_STREQ(RotatedLinearDecompositionReason(model.Composite(), op),
                 nullptr);
    EXPECT_EQ(op.rows, c.rows());
    EXPECT_EQ(c.x.size(), static_cast<size_t>(op.rows) * op.in_features);
    EXPECT_EQ(op.CenteredWeight(), ReferenceOf(c.spec).centered);
    // The values the plugin reads of the factors are the reference's.
    const auto inputs = model.Composite().Inputs();
    const reference::Linear linear = ReferenceOf(c.spec);
    if (op.rot_d_input >= 0) {
      std::vector<float> values;
      ASSERT_TRUE(RotatedLinearConstantValues(inputs[op.rot_d_input], op.rot_d,
                                              op.rot_d, &values));
      EXPECT_EQ(values, linear.rot_d);
    }
    if (op.rot_m_input >= 0) {
      std::vector<float> values;
      ASSERT_TRUE(RotatedLinearConstantValues(inputs[op.rot_m_input], op.rot_m,
                                              op.rot_m, &values));
      EXPECT_EQ(values, linear.rot_m);
    }
    if (op.bias_input >= 0) {
      std::vector<float> values;
      ASSERT_TRUE(RotatedLinearConstantValues(inputs[op.bias_input], 1,
                                              op.out_features, &values));
      EXPECT_EQ(values, linear.bias);
    }
    // And of the weight: its symmetric part.
    std::vector<float> weight;
    ASSERT_TRUE(RotatedLinearConstantValues(inputs[1], op.out_features,
                                            op.in_features, &weight));
    for (int o = 0; o < op.out_features; ++o) {
      for (int k = 0; k < op.in_features; ++k) {
        const size_t i = static_cast<size_t>(o) * op.in_features + k;
        ASSERT_EQ(weight[i],
                  linear.weight[i] * reference::WeightScale(linear, o, k))
            << "at " << i;
      }
    }
  }
}

TEST(RotatedLinearGraphCasesTest, XIsWhatBf16Holds) {
  for (const Case& c : AllCases()) {
    for (const float value : c.x) {
      ASSERT_EQ(value, RoundToBf16(value)) << c.name;
    }
  }
}

TEST(RotatedLinearGraphCasesTest, TheDataTellsATransposedFactor) {
  for (const Case& c : AllCases()) {
    SCOPED_TRACE(c.name);
    const reference::Linear linear = ReferenceOf(c.spec);
    for (const reference::Form form : kForms) {
      const std::vector<float> expected = c.Expected(form);
      const float largest = LargestMagnitude(expected);
      ASSERT_TRUE(std::isfinite(largest));
      ASSERT_GT(largest, 0.0f);
      const float tolerance = c.tolerance() * largest;
      if (linear.d > 1) {
        ASSERT_NE(linear.rot_d, Transposed(linear.rot_d, linear.d));
        reference::Linear other = linear;
        other.rot_d = Transposed(linear.rot_d, linear.d);
        EXPECT_GT(LargestDifference(expected, reference::Evaluate(
                                                  other, c.x, c.rows(), form)),
                  5.0f * tolerance);
      }
      if (!linear.rot_m.empty() && linear.m > 1) {
        ASSERT_NE(linear.rot_m, Transposed(linear.rot_m, linear.m));
        reference::Linear other = linear;
        other.rot_m = Transposed(linear.rot_m, linear.m);
        EXPECT_GT(LargestDifference(expected, reference::Evaluate(
                                                  other, c.x, c.rows(), form)),
                  5.0f * tolerance);
      }
    }
  }
}

TEST(RotatedLinearGraphCasesTest, TheDataTellsAMissingCenteredTerm) {
  for (const Case& c : CenteredCases()) {
    SCOPED_TRACE(c.name);
    reference::Linear symmetric = ReferenceOf(c.spec);
    ASSERT_TRUE(symmetric.centered);
    symmetric.centered = false;
    for (const reference::Form form : kForms) {
      const std::vector<float> expected = c.Expected(form);
      EXPECT_GT(
          LargestDifference(
              expected, reference::Evaluate(symmetric, c.x, c.rows(), form)),
          5.0f * c.tolerance() * LargestMagnitude(expected));
    }
  }
}

TEST(RotatedLinearGraphCasesTest, TheCompositesOfOneXHaveResultsOfTheirOwn) {
  for (const Case& c : SharedCases()) {
    SCOPED_TRACE(c.name);
    ASSERT_GE(c.composites(), 2u);
    const rotated_linear_test::Model model = rotated_linear_test::Build(c.spec);
    ASSERT_TRUE(model.ok());
    const ScopedDecompositionSource source(model.Get());
    const auto composites = model.Composites();
    ASSERT_EQ(composites.size(), c.composites());
    for (size_t copy = 0; copy < composites.size(); ++copy) {
      RotatedLinearOp op;
      ASSERT_STREQ(ParseRotatedLinear(composites[copy], {}, &op), nullptr);
      ASSERT_STREQ(RotatedLinearDecompositionReason(composites[copy], op),
                   nullptr);
      // They read one x and the same optional operands, and their own
      // weight.
      const auto inputs = composites[copy].Inputs();
      const auto first = composites[0].Inputs();
      ASSERT_EQ(inputs.size(), first.size());
      for (size_t i = 0; i < inputs.size(); ++i) {
        EXPECT_EQ(inputs[i].Get() == first[i].Get(), copy == 0 || i != 1) << i;
      }
      const reference::Linear linear = ReferenceOf(c.spec, copy);
      std::vector<float> weight;
      ASSERT_TRUE(RotatedLinearConstantValues(inputs[1], op.out_features,
                                              op.in_features, &weight));
      for (size_t i = 0; i < weight.size(); ++i) {
        ASSERT_EQ(
            weight[i],
            linear.weight[i] * reference::WeightScale(
                                   linear, static_cast<int>(i / op.in_features),
                                   static_cast<int>(i % op.in_features)))
            << "at " << i;
      }
    }
    // A result is not another composite's.
    for (const reference::Form form : kForms) {
      for (size_t a = 0; a < c.composites(); ++a) {
        const std::vector<float> expected = c.Expected(form, a);
        const float tolerance = c.tolerance() * LargestMagnitude(expected);
        ASSERT_GT(tolerance, 0.0f);
        for (size_t b = 0; b < c.composites(); ++b) {
          if (a == b) continue;
          EXPECT_GT(LargestDifference(expected, c.Expected(form, b)),
                    5.0f * tolerance)
              << a << " and " << b;
        }
      }
    }
  }
}

TEST(RotatedLinearGraphCasesTest, TheExactCaseHasThreeExactResults) {
  for (const Factor& weight :
       {Int4PerRow(), Int8PerRow(),
        Factor{tflite::TensorType_INT4, Record::kPerTensor}}) {
    const Case exact = ExactCase(weight);
    SCOPED_TRACE(exact.name);
    const reference::Linear linear = ReferenceOf(exact.spec);
    ASSERT_FALSE(linear.centered);
    ASSERT_NE(linear.rot_d, Transposed(linear.rot_d, linear.d));
    // What the engine reads of x: 0.3 as 0.30078125.
    const std::vector<float> x = AsBf16(exact.x);
    EXPECT_EQ(x[1], 0.30078125f);
    EXPECT_EQ(x[0], exact.x[0]);
    const std::vector<float> spec_form =
        reference::Evaluate(linear, x, 2, reference::Form::kSpec);
    const std::vector<float> reference_form =
        reference::Evaluate(linear, x, 2, reference::Form::kReference);
    const std::vector<float> float_form =
        reference::Evaluate(linear, x, 2, reference::Form::kFloat);
    // The first result reads y0 = x1 + x2 by 1/8.
    EXPECT_EQ(spec_form[0], 0.5f * 0.125f);
    EXPECT_EQ(reference_form[0], 1.0f * 0.125f);
    EXPECT_EQ(float_form[0], 0.6015625f * 0.125f);
    // Every expected value is one BF16 holds, so the engine's is equal.
    for (const auto* form : {&spec_form, &reference_form, &float_form}) {
      ASSERT_EQ(form->size(), 32u);
      for (const float value : *form) {
        ASSERT_EQ(value, RoundToBf16(value));
      }
    }
    // The rotation as one matrix gives the float form.
    EXPECT_EQ(float_form, reference::EvaluateDense(linear, x, 2));
    // The transposed factor gives another result in every form.
    reference::Linear other = linear;
    other.rot_d = Transposed(linear.rot_d, linear.d);
    for (const reference::Form form : kForms) {
      EXPECT_NE(reference::Evaluate(other, x, 2, form),
                reference::Evaluate(linear, x, 2, form));
    }
  }
}

TEST(RotatedLinearGraphCasesTest, TheExactCenteredCaseTellsItsTerm) {
  const Case exact = ExactCase(Int2PerRow());
  const reference::Linear linear = ReferenceOf(exact.spec);
  ASSERT_TRUE(linear.centered);
  reference::Linear symmetric = linear;
  symmetric.centered = false;
  const std::vector<float> x = AsBf16(exact.x);
  for (const reference::Form form : kForms) {
    const std::vector<float> expected = reference::Evaluate(linear, x, 2, form);
    const std::vector<float> without =
        reference::Evaluate(symmetric, x, 2, form);
    for (size_t i = 0; i < expected.size(); ++i) {
      // The engine's result is within a BF16 unit of the reference's, and
      // the term is many of them.
      const float unit = std::fabs(RoundToBf16(expected[i])) / 128.0f;
      EXPECT_GT(std::fabs(expected[i] - without[i]), 8.0f * unit) << i;
    }
  }
}

TEST(RotatedLinearGraphCasesTest, ExactCenteredInt2GemmCaseIsExactAndDistinct) {
  const Case exact = ExactCenteredInt2GemmCase();
  const rotated_linear_test::Model model =
      rotated_linear_test::Build(exact.spec);
  ASSERT_TRUE(model.ok());
  const ScopedDecompositionSource source(model.Get());
  RotatedLinearOp op;
  ASSERT_STREQ(ParseRotatedLinear(model.Composite(), {}, &op), nullptr);
  ASSERT_STREQ(RotatedLinearDecompositionReason(model.Composite(), op),
               nullptr);
  EXPECT_EQ(op.rows, 128);
  EXPECT_TRUE(op.CenteredWeight());

  const reference::Linear linear = ReferenceOf(exact.spec);
  reference::Linear symmetric = linear;
  symmetric.centered = false;
  const std::vector<float> expected = exact.Expected(reference::Form::kSpec);
  const std::vector<float> without =
      reference::Evaluate(symmetric, exact.x, 128, reference::Form::kSpec);
  ASSERT_EQ(expected.size(), 128u * 16u);
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(expected[i], RoundToBf16(expected[i])) << i;
    EXPECT_NE(expected[i], 0.0f) << i;
    EXPECT_GE(std::fabs(expected[i] - without[i]), 1.0f) << i;
  }
}

TEST(RotatedLinearGraphCasesTest, Rank4PlainRotationChainLoadsCleanly) {
  Random random(508);
  const auto make_int8_factor = [&](int n) {
    Factor factor = {tflite::TensorType_INT8, Record::kPerRow, 0.03125f};
    std::vector<int> codes(static_cast<size_t>(n) * n);
    for (int& code : codes) code = random.Int(-4, 4);
    factor.bytes = PackCodes(codes, 8);
    return factor;
  };
  const Factor rot_d = make_int8_factor(24);
  const Factor rot_m = make_int8_factor(12);
  const rotated_linear_test::Model model =
      rotated_linear_test::BuildRank4PlainRotationChain(1, 24, 12, rot_d,
                                                        rot_m);
  ASSERT_TRUE(model.ok());
  EXPECT_EQ(model.model->Subgraph(0).Ops().size(), 6u);
  reference::Linear linear;
  linear.in_features = 24 * 12;
  linear.d = 24;
  linear.m = 12;
  linear.rot_d = RotationValues(rot_d, 24);
  linear.rot_m = RotationValues(rot_m, 12);
  std::vector<float> x(24 * 12);
  for (float& value : x) {
    value = static_cast<float>(random.Int(-100, 100)) / 16.0f;
  }
  const std::vector<float> expected =
      reference::Rotate(linear, x, 1, reference::Form::kSpec);
  const float tolerance = 0.02f * LargestMagnitude(expected);
  ASSERT_GT(tolerance, 0.0f);
  reference::Linear other_d = linear;
  other_d.rot_d = Transposed(linear.rot_d, 24);
  EXPECT_GT(
      LargestDifference(
          expected, reference::Rotate(other_d, x, 1, reference::Form::kSpec)),
      5.0f * tolerance);
  reference::Linear other_m = linear;
  other_m.rot_m = Transposed(linear.rot_m, 12);
  EXPECT_GT(
      LargestDifference(
          expected, reference::Rotate(other_m, x, 1, reference::Form::kSpec)),
      5.0f * tolerance);
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_cases
