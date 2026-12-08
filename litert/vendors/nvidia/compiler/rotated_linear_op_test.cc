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

#include "litert/vendors/nvidia/compiler/rotated_linear_op.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/vendors/nvidia/compiler/rotated_linear_reference.h"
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

constexpr uint64_t kNoCap = std::numeric_limits<uint64_t>::max();

// The token ParseRotatedLinear gives the composite of `spec`, "" when it
// takes it, and what it read in `*parsed`.
std::string Token(const Spec& spec, RotatedLinearOp* parsed = nullptr,
                  const RotatedLinearSwitches& switches = {},
                  uint64_t max_float_weight_bytes = kNoCap) {
  const Model model = Build(spec);
  if (!model.ok()) {
    return "(not loaded)";
  }
  RotatedLinearOp op;
  const char* reason = ParseRotatedLinear(model.Composite(), switches, &op,
                                          max_float_weight_bytes);
  if (parsed != nullptr) {
    *parsed = op;
  }
  return reason == nullptr ? "" : reason;
}

// The attributes of the composite of the main graph.
tflite::StableHLOCompositeOptionsT& CompositeOptions(Builder& b) {
  return *b.graph()
              .operators.back()
              ->builtin_options_2.AsStableHLOCompositeOptions();
}

// A composite with rot_d [16, 16] and rot_m [4, 4] over 64 features.
Spec Rotated() {
  Spec spec;
  spec.d = 16;
  spec.rot_m = true;
  return spec;
}

TEST(RotatedLinearSwitchesTest, TheDynamicInt8FormsHaveTheirNames) {
  using Form = RotatedLinearDynamicInt8;
  bool unknown = true;
  EXPECT_EQ(ParseRotatedLinearDynamicInt8(nullptr, &unknown), Form::kSpec);
  EXPECT_FALSE(unknown);
  for (const char* value : {"", "spec", "1"}) {
    unknown = true;
    EXPECT_EQ(ParseRotatedLinearDynamicInt8(value, &unknown), Form::kSpec)
        << value;
    EXPECT_FALSE(unknown) << value;
  }
  EXPECT_EQ(ParseRotatedLinearDynamicInt8("reference", &unknown),
            Form::kReference);
  EXPECT_FALSE(unknown);
  for (const char* value : {"float", "0"}) {
    EXPECT_EQ(ParseRotatedLinearDynamicInt8(value, &unknown), Form::kFloat)
        << value;
    EXPECT_FALSE(unknown) << value;
  }
  for (const char* value : {"Spec", "exact", "2", "reference "}) {
    unknown = false;
    EXPECT_EQ(ParseRotatedLinearDynamicInt8(value, &unknown), Form::kSpec)
        << value;
    EXPECT_TRUE(unknown) << value;
  }
  EXPECT_EQ(ParseRotatedLinearDynamicInt8("float"), Form::kFloat);
  EXPECT_STREQ(RotatedLinearDynamicInt8Name(Form::kSpec), "spec");
  EXPECT_STREQ(RotatedLinearDynamicInt8Name(Form::kReference), "reference");
  EXPECT_STREQ(RotatedLinearDynamicInt8Name(Form::kFloat), "float");
}

TEST(RotatedLinearSwitchesTest, TheDefaultsAreOnAndSpec) {
  const RotatedLinearSwitches switches;
  EXPECT_TRUE(switches.enabled);
  EXPECT_EQ(switches.dynamic_int8, RotatedLinearDynamicInt8::kSpec);
  EXPECT_FALSE(switches.dynamic_int8_unknown);
}

TEST(ParseRotatedLinearTest, TakesAnUnrotatedLinear) {
  Spec spec;
  spec.weight = Int8PerRow();
  RotatedLinearOp op;
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.act_quant, RotatedLinearActQuant::kDynamicInt8);
  EXPECT_EQ(op.in_scale, 0.0f);
  EXPECT_EQ(op.out_scale, 0.0f);
  EXPECT_EQ(op.bias_input, -1);
  EXPECT_EQ(op.rot_d_input, -1);
  EXPECT_EQ(op.rot_m_input, -1);
  EXPECT_EQ(op.in_features, 64);
  EXPECT_EQ(op.out_features, 16);
  EXPECT_EQ(op.rot_d, 0);
  EXPECT_EQ(op.rot_m, 0);
  EXPECT_EQ(op.rows, 3);
  EXPECT_EQ(op.weight_bits, 8);
  EXPECT_EQ(op.weight_quantization, RotatedLinearQuantization::kPerRow);
  EXPECT_FALSE(op.CenteredWeight());
}

TEST(ParseRotatedLinearTest, TakesABias) {
  Spec spec;
  spec.bias = true;
  RotatedLinearOp op;
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.bias_input, 2);
  spec.bias_type = tflite::TensorType_FLOAT16;
  EXPECT_EQ(Token(spec), "");
}

TEST(ParseRotatedLinearTest, TakesOneRotationFactor) {
  Spec spec;
  spec.d = 16;
  RotatedLinearOp op;
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.rot_d_input, 2);
  EXPECT_EQ(op.rot_m_input, -1);
  EXPECT_EQ(op.rot_d, 16);
  // x is read as [.., 4, 16] with the one factor too.
  EXPECT_EQ(op.rot_m, 4);
}

TEST(ParseRotatedLinearTest, TakesTwoRotationFactors) {
  RotatedLinearOp op;
  ASSERT_EQ(Token(Rotated(), &op), "");
  EXPECT_EQ(op.rot_d_input, 2);
  EXPECT_EQ(op.rot_m_input, 3);
  EXPECT_EQ(op.rot_d, 16);
  EXPECT_EQ(op.rot_m, 4);
  EXPECT_EQ(op.weight_bits, 4);
}

TEST(ParseRotatedLinearTest, TakesARotationOfOneBlock) {
  Spec spec;
  spec.d = 64;
  spec.rot_m = true;  // [1, 1]
  RotatedLinearOp op;
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.rot_d, 64);
  EXPECT_EQ(op.rot_m, 1);
}

TEST(ParseRotatedLinearTest, TakesTheOptionalOperandsInEveryOrder) {
  for (const std::string order : {"dmb", "dbm", "mdb", "mbd", "bdm", "bmd"}) {
    Spec spec = Rotated();
    spec.bias = true;
    spec.order = order;
    RotatedLinearOp op;
    ASSERT_EQ(Token(spec, &op), "") << order;
    EXPECT_EQ(op.bias_input, 2 + static_cast<int>(order.find('b'))) << order;
    EXPECT_EQ(op.rot_d_input, 2 + static_cast<int>(order.find('d'))) << order;
    EXPECT_EQ(op.rot_m_input, 2 + static_cast<int>(order.find('m'))) << order;
  }
}

TEST(ParseRotatedLinearTest, TakesEachActivationQuantization) {
  Spec spec;
  RotatedLinearOp op;
  spec.act_quant = "none";
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.act_quant, RotatedLinearActQuant::kNone);

  spec.act_quant = "static_int8";
  spec.in_scale = 0.25f;
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.act_quant, RotatedLinearActQuant::kStaticInt8);
  EXPECT_EQ(op.in_scale, 0.25f);

  // A scale that the form does not use is checked and left out.
  spec.act_quant = "dynamic_int8";
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.act_quant, RotatedLinearActQuant::kDynamicInt8);
  EXPECT_EQ(op.in_scale, 0.0f);

  spec.in_scale = 0.0f;
  spec.out_scale = 0.5f;
  ASSERT_EQ(Token(spec, &op), "");
  EXPECT_EQ(op.out_scale, 0.5f);
}

TEST(ParseRotatedLinearTest, TakesXOfRankTwoToFourAndBothFloatTypes) {
  const std::vector<std::pair<std::vector<int32_t>, int64_t>> shapes = {
      {{5, 64}, 5}, {{1, 3, 64}, 3}, {{2, 1, 3, 64}, 6}, {{1, 64}, 1}};
  for (const auto& [shape, rows] : shapes) {
    for (const auto type :
         {tflite::TensorType_FLOAT32, tflite::TensorType_FLOAT16}) {
      Spec spec = Rotated();
      spec.x_shape = shape;
      spec.x_type = type;
      RotatedLinearOp op;
      ASSERT_EQ(Token(spec, &op), "") << shape.size();
      EXPECT_EQ(op.rows, rows);
    }
  }
}

TEST(ParseRotatedLinearTest, TakesTheWeightForms) {
  struct Case {
    Factor weight;
    int bits;
    RotatedLinearQuantization quantization;
  };
  const Case cases[] = {
      {Int8PerRow(), 8, RotatedLinearQuantization::kPerRow},
      {Int4PerRow(), 4, RotatedLinearQuantization::kPerRow},
      {Int2PerRow(), 2, RotatedLinearQuantization::kPerRow},
      {Int2CenteredBlockwise(), 2, RotatedLinearQuantization::kPerRow},
      {{tflite::TensorType_INT8, Record::kPerTensor},
       8,
       RotatedLinearQuantization::kPerTensor},
      {{tflite::TensorType_INT4, Record::kPerTensor},
       4,
       RotatedLinearQuantization::kPerTensor},
      {{tflite::TensorType_INT2, Record::kPerTensor},
       2,
       RotatedLinearQuantization::kPerTensor},
      {{tflite::TensorType_INT4, Record::kBlocksOf32},
       4,
       RotatedLinearQuantization::kBlocksOf32},
      {Float32(), 0, RotatedLinearQuantization::kFloat},
      {Float16(), 0, RotatedLinearQuantization::kFloat},
  };
  for (const Case& c : cases) {
    Spec spec;
    spec.weight = c.weight;
    RotatedLinearOp op;
    ASSERT_EQ(Token(spec, &op), "") << c.bits;
    EXPECT_EQ(op.weight_bits, c.bits);
    EXPECT_EQ(op.weight_quantization, c.quantization) << c.bits;
    EXPECT_EQ(op.CenteredWeight(), c.bits == 2);
  }
}

TEST(ParseRotatedLinearTest, TakesAWeightWithAnOddNumberOfPackedValues) {
  // 3 x 5 values of 4 and of 2 bits end inside a byte.
  for (const Factor& weight : {Int4PerRow(), Int2PerRow()}) {
    Spec spec;
    spec.x_shape = {1, 1, 5};
    spec.out_features = 3;
    spec.weight = weight;
    EXPECT_EQ(Token(spec), "");
  }
}

TEST(ParseRotatedLinearTest, TakesTheRotationFactorForms) {
  std::vector<Factor> factors = {Float32(), Float16(), Int8PerRow(),
                                 Int4PerRow()};
  factors.push_back({tflite::TensorType_INT8, Record::kPerRow, 0.015625f, 3});
  factors.push_back({tflite::TensorType_INT4, Record::kPerRow, 0.015625f, -2});
  factors.push_back({tflite::TensorType_INT8, Record::kPerTensor});
  factors.push_back(
      {tflite::TensorType_INT8, Record::kPerTensor, 0.015625f, -128});
  for (const Factor& rot : factors) {
    Spec spec = Rotated();
    spec.rot = rot;
    EXPECT_EQ(Token(spec), "") << rot.type << " " << rot.zero_point;
  }
}

TEST(ParseRotatedLinearTest, DeclinesWhenSwitchedOff) {
  RotatedLinearSwitches off;
  off.enabled = false;
  EXPECT_EQ(Token(Spec(), nullptr, off), "switch_off");
  // The form of dynamic_int8 does not decide what the plugin takes.
  RotatedLinearSwitches other;
  other.dynamic_int8 = RotatedLinearDynamicInt8::kFloat;
  EXPECT_EQ(Token(Spec(), nullptr, other), "");
}

// A case of what the parser declines: a composite and the token for it.
struct Declined {
  const char* what;
  std::function<void(Spec&)> make;
  const char* token;
};

void ExpectDeclined(const std::vector<Declined>& cases) {
  for (const Declined& c : cases) {
    Spec spec;
    c.make(spec);
    EXPECT_EQ(Token(spec), c.token) << c.what;
  }
}

// Attributes that are `write` after act_quant "dynamic_int8".
std::function<void(Spec&)> WithAttrs(
    std::function<void(flexbuffers::Builder*)> write) {
  return [write](Spec& spec) {
    spec.attrs = [write](flexbuffers::Builder* f) {
      f->String("act_quant", "dynamic_int8");
      write(f);
    };
  };
}

TEST(ParseRotatedLinearTest, DeclinesBadAttributes) {
  ExpectDeclined({
      {"no attributes",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors&) {
           CompositeOptions(b).composite_attributes.clear();
         };
       },
       "attrs_missing"},
      {"attributes that are not a map",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors&) {
           flexbuffers::Builder f;
           f.Int(5);
           f.Finish();
           CompositeOptions(b).composite_attributes = f.GetBuffer();
         };
       },
       "attrs_malformed"},
      {"a truncated buffer",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors&) {
           auto& attributes = CompositeOptions(b).composite_attributes;
           attributes.resize(attributes.size() / 2);
         };
       },
       "attrs_malformed"},
      {"an unknown key",
       WithAttrs([](flexbuffers::Builder* f) { f->Int("groups", 1); }),
       "attr_unknown_key"},
      {"an unknown key that looks like a known one",
       WithAttrs([](flexbuffers::Builder* f) { f->Float("in_scales", 1.0f); }),
       "attr_unknown_key"},
      {"no act_quant", [](Spec& s) { s.attrs = [](flexbuffers::Builder*) {}; },
       "act_quant_missing"},
      {"an act_quant that is not a string",
       [](Spec& s) {
         s.attrs = [](flexbuffers::Builder* f) { f->Int("act_quant", 8); };
       },
       "act_quant_unknown"},
      {"an unknown act_quant", [](Spec& s) { s.act_quant = "dynamic_int4"; },
       "act_quant_unknown"},
      {"an act_quant of another case", [](Spec& s) { s.act_quant = "None"; },
       "act_quant_unknown"},
      {"static_int8 without in_scale",
       [](Spec& s) { s.act_quant = "static_int8"; }, "in_scale_missing"},
  });
}

TEST(ParseRotatedLinearTest, DeclinesBadScales) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  for (const char* key : {"in_scale", "out_scale"}) {
    const std::string token = std::string(key) + "_invalid";
    const std::string name(key);
    const std::vector<
        std::pair<const char*, std::function<void(flexbuffers::Builder*)>>>
        values = {
            {"zero",
             [name](flexbuffers::Builder* f) { f->Float(name.c_str(), 0.0f); }},
            {"negative",
             [name](flexbuffers::Builder* f) {
               f->Float(name.c_str(), -0.5f);
             }},
            {"NaN",
             [name, nan](flexbuffers::Builder* f) {
               f->Float(name.c_str(), nan);
             }},
            {"infinite",
             [name, infinity](flexbuffers::Builder* f) {
               f->Float(name.c_str(), infinity);
             }},
            {"a double beyond float",
             [name](flexbuffers::Builder* f) {
               f->Double(name.c_str(), 1e300);
             }},
            {"a double below float",
             [name](flexbuffers::Builder* f) {
               f->Double(name.c_str(), 1e-300);
             }},
            {"a string",
             [name](flexbuffers::Builder* f) {
               f->String(name.c_str(), "0.5");
             }},
            {"a boolean",
             [name](flexbuffers::Builder* f) { f->Bool(name.c_str(), true); }},
    };
    for (const auto& [what, write] : values) {
      Spec spec;
      WithAttrs(write)(spec);
      EXPECT_EQ(Token(spec), token) << key << " " << what;
    }
    // An integer is a number.
    Spec spec;
    WithAttrs([name](flexbuffers::Builder* f) { f->Int(name.c_str(), 2); })(
        spec);
    EXPECT_EQ(Token(spec), "") << key;
  }
}

TEST(ParseRotatedLinearTest, DeclinesBadOperandIndexes) {
  ExpectDeclined({
      {"an index that is a float",
       [](Spec& s) {
         s.bias = true;
         WithAttrs([](flexbuffers::Builder* f) { f->Float("bias_idx", 2.0f); })(
             s);
       },
       "index_type"},
      {"an index that is a string",
       [](Spec& s) {
         s.d = 16;
         WithAttrs(
             [](flexbuffers::Builder* f) { f->String("rot_d_idx", "2"); })(s);
       },
       "index_type"},
      {"an index of the weight",
       [](Spec& s) {
         s.d = 16;
         WithAttrs([](flexbuffers::Builder* f) { f->Int("rot_d_idx", 1); })(s);
       },
       "index_range"},
      {"an index of x",
       [](Spec& s) {
         s.bias = true;
         WithAttrs([](flexbuffers::Builder* f) { f->Int("bias_idx", 0); })(s);
       },
       "index_range"},
      {"a negative index",
       [](Spec& s) {
         s.bias = true;
         WithAttrs([](flexbuffers::Builder* f) { f->Int("bias_idx", -1); })(s);
       },
       "index_range"},
      {"an index past the operands",
       [](Spec& s) {
         s.d = 16;
         WithAttrs([](flexbuffers::Builder* f) { f->Int("rot_d_idx", 3); })(s);
       },
       "index_range"},
      {"two attributes with one index",
       [](Spec& s) {
         s = Rotated();
         WithAttrs([](flexbuffers::Builder* f) {
           f->Int("rot_d_idx", 2);
           f->Int("rot_m_idx", 2);
         })(s);
       },
       "index_duplicate"},
      {"rot_m without rot_d",
       [](Spec& s) {
         s.d = 16;
         WithAttrs([](flexbuffers::Builder* f) { f->Int("rot_m_idx", 2); })(s);
       },
       "rot_m_without_rot_d"},
      {"an operand that no attribute names",
       [](Spec& s) {
         s = Rotated();
         WithAttrs([](flexbuffers::Builder* f) { f->Int("rot_d_idx", 2); })(s);
       },
       "input_count"},
      {"an operand past the weight without attributes",
       [](Spec& s) {
         s.bias = true;
         WithAttrs([](flexbuffers::Builder*) {})(s);
       },
       "input_count"},
      {"one operand",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors&) {
           b.graph().operators.back()->inputs.resize(1);
         };
       },
       "input_count"},
      {"two results",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors&) {
           b.graph().operators.back()->outputs.push_back(
               b.F32("second", {1, 3, 16}));
         };
       },
       "output_count"},
  });
}

TEST(ParseRotatedLinearTest, DeclinesBadActivations) {
  ExpectDeclined({
      {"a constant x",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors&) {
           b.graph().operators.back()->inputs[0] = b.ConstF32(
               "constant_x", {1, 3, 64}, std::vector<float>(3 * 64, 0.0f));
         };
       },
       "x_constant"},
      {"x of rank 1", [](Spec& s) { s.x_shape = {64}; }, "x_rank"},
      {"x of rank 5", [](Spec& s) { s.x_shape = {1, 1, 1, 3, 64}; }, "x_rank"},
      {"an integer x", [](Spec& s) { s.x_type = tflite::TensorType_INT32; },
       "x_dtype"},
      {"a quantized x", [](Spec& s) { s.x_type = tflite::TensorType_INT8; },
       "x_dtype"},
      {"x of a dynamic shape",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors& t) {
           auto& x = *b.graph().tensors[t.x];
           x.shape = {1, 1, 64};
           x.shape_signature = {1, -1, 64};
           x.has_rank = true;
         };
       },
       "x_dynamic_shape"},
      {"x with more rows than int32 holds",
       [](Spec& s) {
         s.x_shape = {65536, 65536, 64};
         s.body.present = false;
       },
       "x_rows_overflow"},
      {"x whose rows would overflow int64",
       [](Spec& s) {
         s.x_shape = {10000000, 10000000, 10000000, 64};
         s.body.present = false;
       },
       "x_rows_overflow"},
      {"y of another last dimension", [](Spec& s) { s.y_shape = {1, 3, 8}; },
       "output_shape"},
      {"y of other rows", [](Spec& s) { s.y_shape = {1, 4, 16}; },
       "output_shape"},
      {"y of another rank", [](Spec& s) { s.y_shape = {3, 16}; },
       "output_shape"},
      {"y of another type",
       [](Spec& s) {
         s.y_type_as_x = false;
         s.y_type = tflite::TensorType_FLOAT16;
       },
       "output_dtype"},
  });
}

TEST(ParseRotatedLinearTest, DeclinesBadWeights) {
  ExpectDeclined({
      {"a weight of rank 3",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.weight]->shape = {16, 64, 1};
         };
       },
       "weight_rank"},
      {"a weight that is not a constant",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.weight]->buffer = 0;
           b.Input(t.weight);
         };
       },
       "weight_not_constant"},
      {"a weight of another type",
       [](Spec& s) { s.weight = {tflite::TensorType_INT16, Record::kPerRow}; },
       "weight_dtype"},
      {"a weight with the bytes of another type",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.weight]->type = tflite::TensorType_INT8;
         };
       },
       "weight_bytes"},
      {"a weight of other columns", [](Spec& s) { s.weight_columns = 32; },
       "in_features_mismatch"},
      {"scales along the columns",
       [](Spec& s) { s.weight.quantized_dimension = 1; },
       "weight_quantization"},
      {"a scale too few",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors& t) {
           auto& q = *b.graph().tensors[t.weight]->quantization;
           q.scale.pop_back();
           q.zero_point.pop_back();
         };
       },
       "weight_quantization"},
      {"integer codes without a record",
       [](Spec& s) { s.weight = {tflite::TensorType_INT8, Record::kNone}; },
       "weight_quantization"},
      {"a float weight with a record",
       [](Spec& s) {
         s.weight = {tflite::TensorType_FLOAT32, Record::kPerTensor};
       },
       "weight_quantization"},
      {"INT8 blocks",
       [](Spec& s) {
         s.weight = {tflite::TensorType_INT8, Record::kBlocksOf32};
       },
       "weight_quantization"},
      {"INT2 blocks",
       [](Spec& s) {
         s.weight = {tflite::TensorType_INT2, Record::kBlocksOf32};
       },
       "weight_quantization"},
      {"blocks of 64 columns",
       [](Spec& s) {
         s.weight = {tflite::TensorType_INT4, Record::kBlocksOf32};
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph()
               .tensors[t.weight]
               ->quantization->details.AsBlockwiseQuantization()
               ->block_size = 64;
         };
       },
       "weight_quantization"},
      {"blocks with zero points",
       [](Spec& s) {
         s.weight = {tflite::TensorType_INT4, Record::kBlocksOf32};
         s.edit = [](Builder& b, const Tensors& t) {
           auto* blocks = b.graph()
                              .tensors[t.weight]
                              ->quantization->details.AsBlockwiseQuantization();
           blocks->zero_points = blocks->scales;
         };
       },
       "weight_quantization"},
      {"a negative scale", [](Spec& s) { s.weight.scale = -0.5f; },
       "weight_scale"},
      {"a NaN scale",
       [](Spec& s) {
         s.weight.scale = std::numeric_limits<float>::quiet_NaN();
       },
       "weight_scale"},
      {"an infinite scale",
       [](Spec& s) {
         s.weight = {tflite::TensorType_INT8, Record::kPerTensor,
                     std::numeric_limits<float>::infinity()};
       },
       "weight_scale"},
      {"one zero scale",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.weight]->quantization->scale[7] = 0.0f;
         };
       },
       "weight_scale"},
      {"a zero point", [](Spec& s) { s.weight.zero_point = 1; },
       "weight_zero_point"},
      {"one zero point",
       [](Spec& s) {
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.weight]->quantization->zero_point[15] = -1;
         };
       },
       "weight_zero_point"},
      {"a zero point of the tensor",
       [](Spec& s) {
         s.weight = {tflite::TensorType_INT8, Record::kPerTensor, 0.015625f,
                     -3};
       },
       "weight_zero_point"},
  });
}

TEST(ParseRotatedLinearTest, DeclinesAFloatWeightOverTheCap) {
  for (const Factor& weight : {Float32(), Float16()}) {
    Spec spec;
    spec.weight = weight;
    const uint64_t bytes =
        16 * 64 * (weight.type == tflite::TensorType_FLOAT32 ? 4 : 2);
    EXPECT_EQ(Token(spec, nullptr, {}, bytes), "");
    EXPECT_EQ(Token(spec, nullptr, {}, bytes - 1), "weight_float_too_large");
  }
  // The cap is on float weights only.
  EXPECT_EQ(Token(Spec(), nullptr, {}, 1), "");
}

TEST(ParseRotatedLinearTest, DeclinesBadBiases) {
  ExpectDeclined({
      {"a bias of another size",
       [](Spec& s) {
         s.bias = true;
         s.bias_size = 17;
       },
       "bias_tensor"},
      {"an integer bias",
       [](Spec& s) {
         s.bias = true;
         s.bias_type = tflite::TensorType_INT32;
       },
       "bias_tensor"},
      {"a bias that is not a constant",
       [](Spec& s) {
         s.bias = true;
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.bias]->buffer = 0;
           b.Input(t.bias);
         };
       },
       "bias_tensor"},
      {"a bias of rank 2",
       [](Spec& s) {
         s.bias = true;
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.bias]->shape = {1, 16};
         };
       },
       "bias_tensor"},
  });
}

TEST(ParseRotatedLinearTest, DeclinesBadRotationFactors) {
  ExpectDeclined({
      {"rot_d that is not square",
       [](Spec& s) {
         s.d = 16;
         s.rot_d_shape = {16, 32};
       },
       "rot_d_dims"},
      {"rot_d that does not divide the features", [](Spec& s) { s.d = 48; },
       "rot_d_dims"},
      {"rot_d of another type",
       [](Spec& s) {
         s.d = 16;
         s.rot = {tflite::TensorType_INT16, Record::kPerRow};
       },
       "rot_d_tensor"},
      {"rot_d of INT2 codes",
       [](Spec& s) {
         s.d = 16;
         s.rot = Int2PerRow();
       },
       "rot_d_tensor"},
      {"rot_d with scales along the columns",
       [](Spec& s) {
         s.d = 16;
         s.rot.quantized_dimension = 1;
       },
       "rot_d_tensor"},
      {"rot_d with a negative scale",
       [](Spec& s) {
         s.d = 16;
         s.rot.scale = -1.0f;
       },
       "rot_d_tensor"},
      {"rot_d of integer codes without a record",
       [](Spec& s) {
         s.d = 16;
         s.rot = {tflite::TensorType_INT8, Record::kNone};
       },
       "rot_d_tensor"},
      {"a float rot_d with a record",
       [](Spec& s) {
         s.d = 16;
         s.rot = {tflite::TensorType_FLOAT32, Record::kPerTensor};
       },
       "rot_d_tensor"},
      {"rot_d that is not a constant",
       [](Spec& s) {
         s.d = 16;
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.rot_d]->buffer = 0;
           b.Input(t.rot_d);
         };
       },
       "rot_d_tensor"},
      {"rot_d of rank 3",
       [](Spec& s) {
         s.d = 16;
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.rot_d]->shape = {16, 16, 1};
         };
       },
       "rot_d_tensor"},
      {"rot_d with the bytes of another type",
       [](Spec& s) {
         s.d = 16;
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.rot_d]->type = tflite::TensorType_INT4;
         };
       },
       "rot_d_tensor"},
      {"rot_m of another size",
       [](Spec& s) {
         s = Rotated();
         s.rot_m_shape = {8, 8};
       },
       "rot_m_dims"},
      {"rot_m that is not square",
       [](Spec& s) {
         s = Rotated();
         s.rot_m_shape = {4, 8};
       },
       "rot_m_dims"},
      {"rot_m with scales along the columns",
       [](Spec& s) {
         s = Rotated();
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.rot_m]->quantization->quantized_dimension = 1;
         };
       },
       "rot_m_tensor"},
      {"rot_m that is not a constant",
       [](Spec& s) {
         s = Rotated();
         s.edit = [](Builder& b, const Tensors& t) {
           b.graph().tensors[t.rot_m]->buffer = 0;
           b.Input(t.rot_m);
         };
       },
       "rot_m_tensor"},
  });
}

// The bytes of a factor of `count` values with every bit pattern in turn.
std::vector<uint8_t> CountingBytes(tflite::TensorType type, size_t count) {
  std::vector<uint8_t> bytes(rotated_linear_test::PackedBytes(type, count));
  for (size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<uint8_t>(i * 29 + 3);
  }
  return bytes;
}

TEST(RotatedLinearConstantValuesTest, DequantizesIntegerCodesPerRow) {
  namespace reference = rotated_linear_reference;
  for (const auto type : {tflite::TensorType_INT8, tflite::TensorType_INT4,
                          tflite::TensorType_INT2}) {
    const int bits = type == tflite::TensorType_INT8
                         ? 8
                         : (type == tflite::TensorType_INT4 ? 4 : 2);
    Spec spec;
    spec.x_shape = {1, 2, 24};
    spec.out_features = 7;  // 168 values: whole bytes for every type.
    spec.weight = {type, Record::kPerRow};
    spec.weight.bytes = CountingBytes(type, 7 * 24);
    const Model model = Build(spec);
    ASSERT_TRUE(model.ok());
    const auto weight = model.Composite().Inputs()[1];
    std::vector<float> values;
    ASSERT_TRUE(RotatedLinearConstantValues(weight, 7, 24, &values)) << bits;
    std::vector<float> scales;
    for (int row = 0; row < 7; ++row) {
      scales.push_back(rotated_linear_test::RowScale(spec.weight, row));
    }
    EXPECT_EQ(values,
              reference::Dequantize(reference::UnpackCodes(
                                        spec.weight.bytes.data(), 7 * 24, bits),
                                    7, 24, scales, {}))
        << bits;
    std::vector<float> row_scales;
    ASSERT_TRUE(RotatedLinearRowScales(weight, 7, &row_scales));
    EXPECT_EQ(row_scales, scales);
    EXPECT_FALSE(RotatedLinearRowScales(weight, 6, &row_scales));
    // Another shape than the tensor's.
    EXPECT_FALSE(RotatedLinearConstantValues(weight, 7, 23, &values));
    EXPECT_FALSE(RotatedLinearConstantValues(weight, 0, 24, &values));
  }
}

TEST(RotatedLinearConstantValuesTest, DequantizesFactorsWithZeroPoints) {
  namespace reference = rotated_linear_reference;
  for (const Record record : {Record::kPerRow, Record::kPerTensor}) {
    for (const auto type : {tflite::TensorType_INT8, tflite::TensorType_INT4}) {
      Spec spec = Rotated();
      spec.rot = {type, record, 0.03125f, /*zero_point=*/-3};
      spec.rot.bytes = CountingBytes(type, 16 * 16);
      spec.rot_m_bytes = CountingBytes(type, 4 * 4);
      const Model model = Build(spec);
      ASSERT_TRUE(model.ok());
      const int bits = type == tflite::TensorType_INT8 ? 8 : 4;
      const auto inputs = model.Composite().Inputs();
      const std::pair<int, const std::vector<uint8_t>*> factors[] = {
          {16, &spec.rot.bytes}, {4, &spec.rot_m_bytes}};
      for (int which = 0; which < 2; ++which) {
        const int n = factors[which].first;
        std::vector<float> scales;
        for (int row = 0; row < (record == Record::kPerTensor ? 1 : n); ++row) {
          scales.push_back(rotated_linear_test::RowScale(spec.rot, row));
        }
        std::vector<float> values;
        ASSERT_TRUE(
            RotatedLinearConstantValues(inputs[2 + which], n, n, &values));
        EXPECT_EQ(values,
                  reference::Dequantize(
                      reference::UnpackCodes(factors[which].second->data(),
                                             static_cast<size_t>(n) * n, bits),
                      n, n, scales, {-3}))
            << n << " " << bits;
      }
    }
  }
}

TEST(RotatedLinearConstantValuesTest, ReadsFloatFactorsAndBiases) {
  namespace reference = rotated_linear_reference;
  const std::vector<float> wanted = {0.0f, 1.0f,   -2.0f,  0.5f,
                                     1.5f, -0.25f, 100.0f, -65504.0f};
  // FLOAT32 as it is.
  Spec spec;
  spec.x_shape = {1, 1, 4};
  spec.out_features = 2;
  spec.weight = Float32();
  spec.weight.bytes.resize(wanted.size() * sizeof(float));
  std::memcpy(spec.weight.bytes.data(), wanted.data(),
              spec.weight.bytes.size());
  spec.bias = true;
  spec.bias_values = {0.75f, -3.0f};
  Model model = Build(spec);
  ASSERT_TRUE(model.ok());
  std::vector<float> values;
  ASSERT_TRUE(RotatedLinearConstantValues(model.Composite().Inputs()[1], 2, 4,
                                          &values));
  EXPECT_EQ(values, wanted);
  ASSERT_TRUE(RotatedLinearConstantValues(model.Composite().Inputs()[2], 1, 2,
                                          &values));
  EXPECT_EQ(values, spec.bias_values);
  std::vector<float> scales;
  EXPECT_FALSE(
      RotatedLinearRowScales(model.Composite().Inputs()[1], 2, &scales));

  // FLOAT16 by its bits: 0, 1, -2, 0.5, 1.5, -0.25, 100, -65504.
  const std::vector<uint16_t> halves = {0x0000, 0x3c00, 0xc000, 0x3800,
                                        0x3e00, 0xb400, 0x5640, 0xfbff};
  spec.weight = Float16();
  spec.weight.bytes.resize(halves.size() * sizeof(uint16_t));
  std::memcpy(spec.weight.bytes.data(), halves.data(),
              spec.weight.bytes.size());
  model = Build(spec);
  ASSERT_TRUE(model.ok());
  ASSERT_TRUE(RotatedLinearConstantValues(model.Composite().Inputs()[1], 2, 4,
                                          &values));
  EXPECT_EQ(values, wanted);
  for (size_t i = 0; i < halves.size(); ++i) {
    EXPECT_EQ(reference::HalfToFloat(halves[i]), wanted[i]) << i;
  }
}

TEST(RotatedLinearConstantValuesTest, DequantizesBlocksOf32Columns) {
  namespace reference = rotated_linear_reference;
  Spec spec;
  spec.out_features = 3;
  spec.weight = {tflite::TensorType_INT4, Record::kBlocksOf32};
  spec.weight.bytes = CountingBytes(tflite::TensorType_INT4, 3 * 64);
  const Model model = Build(spec);
  ASSERT_TRUE(model.ok());
  std::vector<float> values;
  ASSERT_TRUE(RotatedLinearConstantValues(model.Composite().Inputs()[1], 3, 64,
                                          &values));
  // The test model's block scales are 1.
  EXPECT_EQ(values,
            reference::UnpackCodes(spec.weight.bytes.data(), 3 * 64, 4));
  std::vector<float> scales;
  EXPECT_FALSE(
      RotatedLinearRowScales(model.Composite().Inputs()[1], 3, &scales));
}

TEST(ParseRotatedLinearTest, CenteredInt2BlockwiseChecksScalesAndZeroPoint) {
  Spec good = Rotated();
  good.weight = Int2CenteredBlockwise();
  RotatedLinearOp op;
  ASSERT_EQ(Token(good, &op), "");
  EXPECT_EQ(op.weight_bits, 2);
  EXPECT_EQ(op.weight_quantization, RotatedLinearQuantization::kPerRow);
  EXPECT_TRUE(op.CenteredWeight());
  EXPECT_TRUE(op.weight_centered_record);

  Spec bad_zp = good;
  bad_zp.weight.float_zero_point = 0.0f;
  EXPECT_EQ(Token(bad_zp), "weight_zero_point");

  Spec bad_scale = good;
  bad_scale.weight.scales.assign(bad_scale.out_features, 0.015625f);
  bad_scale.weight.scales[3] = 0.0f;
  EXPECT_EQ(Token(bad_scale), "weight_scale");

  // Scales and symmetric dequantization values are read from the blockwise
  // record.
  Spec vals = good;
  vals.out_features = 4;
  vals.x_shape = {1, 2, 16};
  vals.d = 4;
  vals.weight.bytes = CountingBytes(tflite::TensorType_INT2, 4 * 16);
  const Model model = Build(vals);
  ASSERT_TRUE(model.ok());
  std::vector<float> row_scales;
  ASSERT_TRUE(
      RotatedLinearRowScales(model.Composite().Inputs()[1], 4, &row_scales));
  ASSERT_EQ(row_scales.size(), 4u);
  for (int r = 0; r < 4; ++r) {
    EXPECT_EQ(row_scales[r], rotated_linear_test::RowScale(vals.weight, r));
  }
  std::vector<float> dequant;
  ASSERT_TRUE(RotatedLinearConstantValues(model.Composite().Inputs()[1], 4, 16,
                                          &dequant));
  EXPECT_EQ(dequant, rotated_linear_reference::Dequantize(
                         rotated_linear_reference::UnpackCodes(
                             vals.weight.bytes.data(), 4 * 16, 2),
                         4, 16, row_scales, {0}));
}

TEST(RotatedLinearSummaryTest, CountsEachCompositeOnce) {
  RotatedLinearCounts counts;
  RotatedLinearOp op;

  Spec plain;
  plain.weight = Int8PerRow();
  ASSERT_EQ(Token(plain, &op), "");
  CountRotatedLinear(op, &counts);

  Spec one = Rotated();
  one.rot_m = false;
  one.act_quant = "none";
  one.bias = true;
  ASSERT_EQ(Token(one, &op), "");
  CountRotatedLinear(op, &counts);

  Spec two = Rotated();
  two.weight = Int2PerRow();
  ASSERT_EQ(Token(two, &op), "");
  CountRotatedLinear(op, &counts);
  CountRotatedLinear(op, &counts);

  Spec fixed = Rotated();
  fixed.weight = Float32();
  fixed.act_quant = "static_int8";
  fixed.in_scale = 0.5f;
  fixed.out_scale = 0.25f;
  ASSERT_EQ(Token(fixed, &op), "");
  CountRotatedLinear(op, &counts);

  counts.product_gemv = 3;
  counts.product_gemm = 1;
  counts.product_tensorrt = 1;
  counts.memo_hits = 2;
  counts.prologue = 3;
  EXPECT_EQ(
      RotatedLinearSummaryLine(counts, RotatedLinearDynamicInt8::kReference),
      "NVIDIA TensorRT-RTX odml.rotated_linear summary: ops=5 "
      "rot_none=1 rot_d=1 rot_dm=3 act_none=1 act_dynamic_int8=3 "
      "act_static_int8=1 form=reference out_scale=1 bias=1 w_int2=2 "
      "w_int4=1 w_int8=1 w_float=1 w_centered=2 product_gemv=3 "
      "product_gemm=1 product_tensorrt=1 memo_hits=2 prologue=3");
  EXPECT_EQ(RotatedLinearSummaryLine(RotatedLinearCounts(),
                                     RotatedLinearDynamicInt8::kSpec),
            "NVIDIA TensorRT-RTX odml.rotated_linear summary: ops=0 "
            "rot_none=0 rot_d=0 rot_dm=0 act_none=0 act_dynamic_int8=0 "
            "act_static_int8=0 form=spec out_scale=0 bias=0 w_int2=0 w_int4=0 "
            "w_int8=0 w_float=0 w_centered=0 product_gemv=0 product_gemm=0 "
            "product_tensorrt=0 memo_hits=0 prologue=0");
}

}  // namespace
}  // namespace litert::nvidia
