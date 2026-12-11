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

#include "litert/vendors/nvidia/compiler/rotated_linear_decomposition.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/litert_op_code.h"
#include "litert/vendors/nvidia/compiler/decomposition_source.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_op.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_test_model.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using rotated_linear_test::Build;
using rotated_linear_test::Builder;
using rotated_linear_test::Factor;
using rotated_linear_test::Float16;
using rotated_linear_test::Float32;
using rotated_linear_test::Int2CenteredBlockwise;
using rotated_linear_test::Int2PerRow;
using rotated_linear_test::Int4PerRow;
using rotated_linear_test::Int8PerRow;
using rotated_linear_test::Model;
using rotated_linear_test::Record;
using rotated_linear_test::Spec;
using rotated_linear_test::Tensors;

constexpr char kForm[] = "decomposition_form";
constexpr char kTail[] = "decomposition_tail";
constexpr char kUnavailable[] = "decomposition_unavailable";

// The token MatchRotatedLinearDecomposition gives the body of `spec`'s
// composite, "" when it is one of the forms, and what it says in `*out`.
// The composite itself is one the parser takes.
std::string Match(const Spec& spec, RotatedLinearDecomposition* out = nullptr) {
  const Model model = Build(spec);
  if (!model.ok()) {
    return "(not loaded)";
  }
  RotatedLinearOp op;
  const char* declined = ParseRotatedLinear(model.Composite(), {}, &op);
  if (declined != nullptr) {
    return std::string("(parser: ") + declined + ")";
  }
  RotatedLinearDecomposition decomposition;
  const char* reason = MatchRotatedLinearDecomposition(
      model.BodyGraph(), op, model.Composite(), &decomposition);
  if (out != nullptr) {
    *out = decomposition;
  }
  return reason == nullptr ? "" : reason;
}

// The three rotations: none, rot_d [16, 16], and rot_d with rot_m [4, 4].
std::vector<Spec> Rotations() {
  std::vector<Spec> specs(3);
  specs[1].d = 16;
  specs[2].d = 16;
  specs[2].rot_m = true;
  return specs;
}

Spec Rotated() { return Rotations()[2]; }

Spec RotatedInt2() {
  Spec spec = Rotated();
  spec.weight = Int2PerRow();
  return spec;
}

TEST(RotatedLinearDecompositionTest, TakesTheBodiesOfSymmetricWeights) {
  for (const Spec& rotation : Rotations()) {
    for (const Factor& weight : {Int4PerRow(), Int8PerRow()}) {
      Spec spec = rotation;
      spec.weight = weight;
      RotatedLinearDecomposition decomposition;
      decomposition.centered_tail = true;
      EXPECT_EQ(Match(spec, &decomposition), "")
          << spec.d << " " << spec.rot_m << " " << weight.type;
      EXPECT_FALSE(decomposition.centered_tail);
    }
  }
}

TEST(RotatedLinearDecompositionTest, TakesTheBodiesOfCenteredInt2Weights) {
  for (const Spec& rotation : Rotations()) {
    for (const Record record : {Record::kPerRow, Record::kPerTensor}) {
      Spec spec = rotation;
      spec.weight = {tflite::TensorType_INT2, record};
      RotatedLinearDecomposition decomposition;
      EXPECT_EQ(Match(spec, &decomposition), "") << spec.d << " " << spec.rot_m;
      EXPECT_TRUE(decomposition.centered_tail);
    }
  }
}

TEST(RotatedLinearDecompositionTest, TakesRank4RotationAndSymmetricHybrid) {
  // Rank-4 Kronecker rotation without intermediate rank-2 reshapes, with both
  // asymmetric_quantize_inputs=false (symmetric hybrid) and true.
  for (const Spec& rotation : Rotations()) {
    for (const Factor& weight :
         {Int4PerRow(), Int8PerRow(), Int2PerRow(), Int2CenteredBlockwise()}) {
      for (const int asym : {0, 1}) {
        Spec spec = rotation;
        spec.weight = weight;
        spec.body.rank4_rotation = true;
        spec.body.asymmetric = asym;
        RotatedLinearDecomposition decomposition;
        EXPECT_EQ(Match(spec, &decomposition), "")
            << spec.d << " " << spec.rot_m << " " << weight.type << " "
            << static_cast<int>(weight.record) << " asym=" << asym;
        EXPECT_EQ(decomposition.centered_tail,
                  weight.record == Record::kPerRow &&
                      weight.type == tflite::TensorType_INT2);
      }
    }
  }
}

TEST(RotatedLinearDecompositionTest, CenteredBlockwiseInt2ForbidsExtraTail) {
  Spec spec = Rotated();
  spec.weight = Int2CenteredBlockwise();
  spec.body.rank4_rotation = true;
  EXPECT_EQ(Match(spec), "");

  // An extra ADD/MUL/SUM centered tail would double-count the -0.5 zero point.
  spec.body.tail = 1;
  EXPECT_EQ(Match(spec), kTail);
}

TEST(RotatedLinearDecompositionTest, TakesTheTermHoweverItsOperandsAreOrdered) {
  for (const bool swap_add : {false, true}) {
    for (const bool swap_mul : {false, true}) {
      Spec spec = RotatedInt2();
      spec.body.swap_add = swap_add;
      spec.body.swap_mul = swap_mul;
      EXPECT_EQ(Match(spec), "") << swap_add << swap_mul;
    }
  }
  // The last axis by its negative name, and the constant as a vector.
  Spec spec = RotatedInt2();
  spec.body.sum_axis = -1;
  spec.body.half_scales_shape = {16};
  EXPECT_EQ(Match(spec), "");
}

TEST(RotatedLinearDecompositionTest, TakesXOfEveryRankAndFloatType) {
  const std::vector<std::vector<int32_t>> shapes = {
      {5, 64}, {1, 3, 64}, {2, 1, 3, 64}};
  for (const auto& shape : shapes) {
    for (const auto type :
         {tflite::TensorType_FLOAT32, tflite::TensorType_FLOAT16}) {
      for (const Factor& weight : {Int4PerRow(), Int2PerRow()}) {
        Spec spec = Rotated();
        spec.x_shape = shape;
        spec.x_type = type;
        spec.weight = weight;
        EXPECT_EQ(Match(spec), "") << shape.size() << " " << weight.type;
      }
    }
  }
}

TEST(RotatedLinearDecompositionTest, TakesTheOperandsInEveryOrder) {
  for (const std::string order : {"dmb", "dbm", "mdb", "mbd", "bdm", "bmd"}) {
    Spec spec = Rotated();
    spec.bias = true;
    spec.order = order;
    EXPECT_EQ(Match(spec), "") << order;
  }
}

TEST(RotatedLinearDecompositionTest, TakesFloatFactors) {
  for (const Factor& factor : {Float32(), Float16()}) {
    Spec spec = Rotated();
    spec.weight = factor;
    spec.rot = factor;
    EXPECT_EQ(Match(spec), "") << factor.type;
    // A float product has no input quantization to ask for.
    spec.body.asymmetric = 0;
    EXPECT_EQ(Match(spec), "") << factor.type;
  }
}

// The bodies of the composite's specification for the attributes that the
// models the plugin was written against do not have.
TEST(RotatedLinearDecompositionTest, TakesTheBodiesOfTheOtherAttributes) {
  Spec none = Rotated();
  none.act_quant = "none";
  EXPECT_EQ(Match(none), "");

  Spec static_int8 = Rotated();
  static_int8.act_quant = "static_int8";
  static_int8.in_scale = 0.25f;
  EXPECT_EQ(Match(static_int8), "");

  Spec bias = Rotated();
  bias.bias = true;
  EXPECT_EQ(Match(bias), "");

  Spec out_scale = Rotated();
  out_scale.out_scale = 0.5f;
  EXPECT_EQ(Match(out_scale), "");

  Spec all = Rotated();
  all.act_quant = "static_int8";
  all.in_scale = 0.25f;
  all.out_scale = 0.5f;
  all.bias = true;
  EXPECT_EQ(Match(all), "");
}

// A case of what the matcher declines: a change to a body it takes, and the
// token.
struct Declined {
  const char* what;
  std::function<void(Spec&)> change;
  const char* token;
};

void ExpectDeclined(const Spec& base, const std::vector<Declined>& cases) {
  ASSERT_EQ(Match(base), "");
  for (const Declined& c : cases) {
    Spec spec = base;
    c.change(spec);
    EXPECT_EQ(Match(spec), c.token) << c.what;
  }
}

TEST(RotatedLinearDecompositionTest, AnInt2WeightNeedsTheExactTerm) {
  ExpectDeclined(
      RotatedInt2(),
      {
          {"no term", [](Spec& s) { s.body.tail = 0; }, kTail},
          {"one scale off by one unit in the last place",
           [](Spec& s) {
             s.body.edit_half_scales = [](std::vector<float>& half) {
               half[9] = std::nextafter(half[9], 1.0f);
             };
           },
           kTail},
          {"the scales themselves, not their halves",
           [](Spec& s) {
             s.body.edit_half_scales = [](std::vector<float>& half) {
               for (float& value : half) value *= 2.0f;
             };
           },
           kTail},
          {"the negated halves",
           [](Spec& s) {
             s.body.edit_half_scales = [](std::vector<float>& half) {
               for (float& value : half) value = -value;
             };
           },
           kTail},
          {"a constant of fewer values",
           [](Spec& s) {
             s.body.edit_half_scales = [](std::vector<float>& half) {
               half.resize(8);
             };
           },
           kTail},
          {"a constant of one value",
           [](Spec& s) {
             s.body.edit_half_scales = [](std::vector<float>& half) {
               half.resize(1);
             };
           },
           kTail},
          {"a constant along another axis",
           [](Spec& s) { s.body.half_scales_shape = {1, 16, 1}; }, kTail},
          {"a sum over another axis", [](Spec& s) { s.body.sum_axis = 1; },
           kTail},
          {"a sum that drops the axis",
           [](Spec& s) { s.body.sum_keep_dims = false; }, kTail},
          {"a sum of x before its rotation",
           [](Spec& s) { s.body.sum_of_x = true; }, kTail},
          {"a fused activation on the ADD",
           [](Spec& s) {
             s.body.edit = [](Builder& b, const Tensors&) {
               for (auto& op : b.graph().operators) {
                 if (op->builtin_options.type ==
                     tflite::BuiltinOptions_AddOptions) {
                   op->builtin_options.AsAddOptions()
                       ->fused_activation_function =
                       tflite::ActivationFunctionType_RELU;
                 }
               }
             };
           },
           kTail},
          {"a fused activation on the MUL",
           [](Spec& s) {
             s.body.edit = [](Builder& b, const Tensors&) {
               for (auto& op : b.graph().operators) {
                 if (op->builtin_options.type ==
                     tflite::BuiltinOptions_MulOptions) {
                   op->builtin_options.AsMulOptions()
                       ->fused_activation_function =
                       tflite::ActivationFunctionType_RELU6;
                 }
               }
             };
           },
           kTail},
          {"another activation quantization",
           [](Spec& s) { s.act_quant = "none"; }, kTail},
          {"a bias", [](Spec& s) { s.bias = true; }, kTail},
          {"an out_scale", [](Spec& s) { s.out_scale = 0.5f; }, kTail},
      });
}

TEST(RotatedLinearDecompositionTest, OnlyAnInt2WeightHasTheTerm) {
  for (const Factor& weight : {Int4PerRow(), Int8PerRow(), Float32()}) {
    Spec spec = Rotated();
    spec.weight = weight;
    ASSERT_EQ(Match(spec), "") << weight.type;
    spec.body.tail = 1;
    EXPECT_EQ(Match(spec), kTail) << weight.type;
  }
}

TEST(RotatedLinearDecompositionTest, TheBodyIsExactlyTheChain) {
  for (const Factor& weight : {Int4PerRow(), Int2PerRow()}) {
    Spec base = Rotated();
    base.weight = weight;
    // An op after the term hides it: the body then lacks what INT2 requires.
    const char* const after_result =
        weight.type == tflite::TensorType_INT2 ? kTail : kForm;
    ExpectDeclined(
        base, {
                  {"a second reader of the product's input",
                   [](Spec& s) { s.body.extra_reader = true; }, kForm},
                  {"an op after the result",
                   [](Spec& s) { s.body.extra_op = true; }, after_result},
                  {"no rotation", [](Spec& s) { s.body.skip_rotation = true; },
                   kForm},
                  {"a permutation of other dimensions",
                   [](Spec& s) { s.body.perm = {0, 2, 1, 3}; }, kForm},
                  {"the identity permutation",
                   [](Spec& s) { s.body.perm = {0, 1, 2, 3}; }, kForm},
                  {"a rotation by a constant of the body",
                   [](Spec& s) { s.body.rot_d_from_constant = true; }, kForm},
                  {"a bias the composite does not have",
                   [](Spec& s) { s.body.stray_bias = true; }, kForm},
                  {"a product that flattens its input",
                   [](Spec& s) { s.body.keep_num_dims = false; }, kForm},
                  {"a fused activation on a product",
                   [](Spec& s) {
                     s.body.edit = [](Builder& b, const Tensors&) {
                       for (auto& op : b.graph().operators) {
                         if (op->builtin_options.type ==
                             tflite::BuiltinOptions_FullyConnectedOptions) {
                           op->builtin_options.AsFullyConnectedOptions()
                               ->fused_activation_function =
                               tflite::ActivationFunctionType_RELU;
                         }
                       }
                     };
                   },
                   kForm},
                  {"two results",
                   [](Spec& s) {
                     s.body.edit = [](Builder& b, const Tensors& t) {
                       b.Output(t.x);
                     };
                   },
                   kForm},
                  {"an input more",
                   [](Spec& s) {
                     s.body.edit = [](Builder& b, const Tensors&) {
                       b.Input(b.F32("more", {1}));
                     };
                   },
                   kForm},
                  {"a result of another shape",
                   [](Spec& s) {
                     s.body.edit = [](Builder& b, const Tensors& t) {
                       b.graph().tensors[t.y]->shape = {1, 3, 4, 4};
                     };
                   },
                   kForm},
              });
  }
}

TEST(RotatedLinearDecompositionTest, TheRotationOfOneFactorIsExactToo) {
  Spec base;
  base.d = 16;
  ExpectDeclined(
      base,
      {
          {"no rotation", [](Spec& s) { s.body.skip_rotation = true; }, kForm},
          {"a rotation by a constant of the body",
           [](Spec& s) { s.body.rot_d_from_constant = true; }, kForm},
          {"rows of another size than the factor's",
           [](Spec& s) {
             s.body.edit = [](Builder& b, const Tensors&) {
               // The first RESHAPE and the product give rows of 8, not 16.
               for (auto& tensor : b.graph().tensors) {
                 if (tensor->shape == std::vector<int32_t>{12, 16}) {
                   tensor->shape = {24, 8};
                 }
               }
             };
           },
           kForm},
      });
}

TEST(RotatedLinearDecompositionTest, AFactorIsReadAsTheActivationsAre) {
  // Float activations: a quantized factor is dequantized first.
  Spec none = Rotated();
  none.act_quant = "none";
  ASSERT_EQ(Match(none), "");
  none.body.direct_factors = true;
  EXPECT_EQ(Match(none), kForm);
  none.body.asymmetric = 1;
  EXPECT_EQ(Match(none), kForm);

  // Quantized activations: the hybrid product reads the codes.
  Spec dynamic = Rotated();
  ASSERT_EQ(Match(dynamic), "");
  dynamic.body.edit = [](Builder& b, const Tensors& t) {
    // A DEQUANTIZE between the weight and the product.
    const int32_t dequantized = b.Dequantize(t.weight);
    for (auto& op : b.graph().operators) {
      if (op->inputs.size() >= 2 && op->inputs[1] == t.weight) {
        op->inputs[1] = dequantized;
      }
    }
  };
  EXPECT_EQ(Match(dynamic), kForm);
}

TEST(RotatedLinearDecompositionTest, TheStaticScalesAreTheAttributes) {
  Spec in = Rotated();
  in.act_quant = "static_int8";
  in.in_scale = 0.25f;
  ASSERT_EQ(Match(in), "");
  in.body.edit = [](Builder& b, const Tensors&) {
    for (auto& tensor : b.graph().tensors) {
      if (tensor->type == tflite::TensorType_INT8 && tensor->quantization &&
          tensor->quantization->scale.size() == 1 && tensor->buffer == 0 &&
          tensor->shape == std::vector<int32_t>{1, 3, 64}) {
        tensor->quantization->scale[0] = 0.125f;
      }
    }
  };
  EXPECT_EQ(Match(in), kForm);

  Spec out = Rotated();
  out.out_scale = 0.5f;
  ASSERT_EQ(Match(out), "");
  out.body.edit = [](Builder& b, const Tensors&) {
    for (auto& tensor : b.graph().tensors) {
      if (tensor->type == tflite::TensorType_INT8 && tensor->quantization &&
          tensor->quantization->scale.size() == 1 && tensor->buffer == 0 &&
          tensor->shape == std::vector<int32_t>{1, 3, 16}) {
        tensor->quantization->zero_point[0] = 1;
      }
    }
  };
  EXPECT_EQ(Match(out), kForm);
}

// The reason of a composite as the partition function gets it: through the
// model of the call.
std::string Reason(const Model& model) {
  RotatedLinearOp op;
  const char* declined = ParseRotatedLinear(model.Composite(), {}, &op);
  if (declined != nullptr) {
    return std::string("(parser: ") + declined + ")";
  }
  const char* reason = RotatedLinearDecompositionReason(model.Composite(), op);
  return reason == nullptr ? "" : reason;
}

TEST(RotatedLinearDecompositionTest, TheModelOfThePartitionCallGivesTheBody) {
  const Model centered = Build(RotatedInt2());
  Spec bare_spec = RotatedInt2();
  bare_spec.body.tail = 0;
  const Model bare = Build(bare_spec);
  Spec other_spec = Rotated();
  other_spec.body.extra_op = true;
  const Model other = Build(other_spec);
  ASSERT_TRUE(centered.ok() && bare.ok() && other.ok());

  // The composite's op gives a subgraph of the published model: its body.
  EXPECT_FALSE(CompositeDecomposition(centered.Composite()).has_value());
  {
    const ScopedDecompositionSource source(centered.Get());
    const auto body = CompositeDecomposition(centered.Composite());
    ASSERT_TRUE(body.has_value());
    EXPECT_EQ(body->Get(), centered.BodyGraph().Get());
    EXPECT_EQ(body->Inputs().size(), 4u);
    EXPECT_EQ(Reason(centered), "");
  }
  // What the body holds decides.
  {
    const ScopedDecompositionSource source(bare.Get());
    EXPECT_EQ(Reason(bare), kTail);
  }
  {
    const ScopedDecompositionSource source(other.Get());
    EXPECT_EQ(Reason(other), kForm);
  }
}

TEST(RotatedLinearDecompositionTest, WithoutABodyOnlyInt2IsDeclined) {
  // No model of a partition call: nothing says whether INT2 is centered.
  const Model int2 = Build(RotatedInt2());
  Spec int4_spec = Rotated();
  int4_spec.body.extra_op = true;  // Not read.
  const Model int4 = Build(int4_spec);
  ASSERT_TRUE(int2.ok() && int4.ok());
  EXPECT_EQ(ScopedDecompositionSource::Model(), nullptr);
  EXPECT_EQ(Reason(int2), kUnavailable);
  EXPECT_EQ(Reason(int4), "");

  // A composite without a decomposition, in a partition call.
  for (const Factor& weight :
       {Int2PerRow(), Int2CenteredBlockwise(), Int4PerRow(), Int8PerRow()}) {
    Spec spec = Rotated();
    spec.weight = weight;
    spec.body.present = false;
    const Model model = Build(spec);
    ASSERT_TRUE(model.ok());
    const ScopedDecompositionSource source(model.Get());
    EXPECT_FALSE(CompositeDecomposition(model.Composite()).has_value());
    const bool needs_body = weight.type == tflite::TensorType_INT2 &&
                            weight.record != Record::kCenteredInt2Blockwise;
    EXPECT_EQ(Reason(model), needs_body ? kUnavailable : "")
        << weight.type << " " << static_cast<int>(weight.record);
  }
}

TEST(RotatedLinearDecompositionTest, TheModelIsPublishedForTheScopeOnly) {
  const Model outer = Build(Rotated());
  const Model inner = Build(RotatedInt2());
  ASSERT_TRUE(outer.ok() && inner.ok());
  EXPECT_EQ(ScopedDecompositionSource::Model(), nullptr);
  {
    const ScopedDecompositionSource first(outer.Get());
    EXPECT_EQ(ScopedDecompositionSource::Model(), outer.Get());
    {
      const ScopedDecompositionSource second(inner.Get());
      EXPECT_EQ(ScopedDecompositionSource::Model(), inner.Get());
    }
    EXPECT_EQ(ScopedDecompositionSource::Model(), outer.Get());
  }
  EXPECT_EQ(ScopedDecompositionSource::Model(), nullptr);
  // An op that is not a composite has no decomposition.
  const ScopedDecompositionSource source(outer.Get());
  for (const auto& op : outer.BodyGraph().Ops()) {
    EXPECT_FALSE(CompositeDecomposition(op).has_value());
  }
}

}  // namespace
}  // namespace litert::nvidia
