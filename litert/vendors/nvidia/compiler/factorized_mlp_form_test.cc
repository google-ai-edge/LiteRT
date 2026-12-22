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

#include "litert/vendors/nvidia/compiler/factorized_mlp_form.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers

namespace litert::nvidia {
namespace {

constexpr float kTestScales[6] = {
    0.02716f, 0.06822f, 0.114f, 0.05113f, 0.02303f, 0.02726f,
};

template <typename Fn>
std::vector<uint8_t> BuildMap(Fn&& fill) {
  flexbuffers::Builder builder;
  const auto map = builder.StartMap();
  fill(builder);
  builder.EndMap(map);
  builder.Finish();
  return builder.GetBuffer();
}

const char* ParseFromBuffer(FactorizedMlpForm form,
                            const std::vector<uint8_t>& buf, float scales[6]) {
  return ParseFactorizedMlpAttributes(
      form, flexbuffers::GetRoot(buf.data(), buf.size()).AsMap(), scales);
}

void AddAllExportedScales(flexbuffers::Builder& b, const char* omit = nullptr) {
  const std::pair<const char*, float> entries[8] = {
      {"u1_in_scale", kTestScales[0]}, {"u1_out_scale", kTestScales[1]},
      {"u2_in_scale", kTestScales[1]}, {"u2_out_scale", kTestScales[2]},
      {"d1_in_scale", kTestScales[3]}, {"d1_out_scale", kTestScales[4]},
      {"d2_in_scale", kTestScales[4]}, {"d2_out_scale", kTestScales[5]},
  };
  for (const auto& [name, value] : entries) {
    if (omit != nullptr && std::string(name) == omit) {
      continue;
    }
    b.Float(name, value);
  }
}

FactorizedMlpOperandFacts MakeValidFacts(bool rank4_blocks) {
  FactorizedMlpOperandFacts facts;
  facts.num_inputs = 7;
  facts.num_outputs = 1;
  facts.x_constant = false;
  facts.x_is_float16 = true;
  facts.out_is_float16 = true;
  facts.x_dims = {1, 6, 64};
  facts.out_dims = {1, 6, 64};
  facts.weight_dims[0] = {64, 32};
  facts.weight_dims[1] = {64, 32};
  facts.weight_dims[2] = rank4_blocks ? std::vector<int64_t>{1, 4, 32, 48}
                                      : std::vector<int64_t>{4, 32, 48};
  facts.weight_dims[3] = rank4_blocks ? std::vector<int64_t>{1, 4, 48, 32}
                                      : std::vector<int64_t>{4, 48, 32};
  facts.weight_dims[4] = {32, 64};
  facts.weight_dims[5] = {32, 64};
  facts.weight_centered_int2 = {true, true, true, true, true, true};
  return facts;
}

TEST(FactorizedMlpFormTest, ClassifiesCompositeNames) {
  EXPECT_EQ(FactorizedMlpFormOf("odml.factorized_mlp"),
            FactorizedMlpForm::kCarved);
  EXPECT_EQ(FactorizedMlpFormOf("odml.blocked_ffw"),
            FactorizedMlpForm::kExported);
  EXPECT_EQ(FactorizedMlpFormOf("odml.block_ffw"),
            FactorizedMlpForm::kExported);
  EXPECT_EQ(FactorizedMlpFormOf("odml.rms_norm"), FactorizedMlpForm::kNone);
  EXPECT_EQ(FactorizedMlpFormOf("blocked_ffw"), FactorizedMlpForm::kNone);
  EXPECT_EQ(FactorizedMlpFormOf(""), FactorizedMlpForm::kNone);
}

TEST(FactorizedMlpFormTest, CarvedAcceptsVersionAndAbsentOrSiluActivation) {
  for (const char* act : {static_cast<const char*>(nullptr), "silu"}) {
    const auto buf = BuildMap([&](flexbuffers::Builder& b) {
      b.Int("version", 1);
      b.String("extra_ignored", "value");
      if (act != nullptr) b.String("activation", act);
      b.Float("scale_in", kTestScales[0]);
      b.Float("scale_up1", kTestScales[1]);
      b.Float("scale_up2", kTestScales[2]);
      b.Float("scale_act", kTestScales[3]);
      b.Float("scale_down1", kTestScales[4]);
      b.Float("scale_out", kTestScales[5]);
    });
    float scales[6] = {};
    EXPECT_EQ(ParseFromBuffer(FactorizedMlpForm::kCarved, buf, scales),
              nullptr);
    for (int i = 0; i < 6; ++i) {
      EXPECT_FLOAT_EQ(scales[i], kTestScales[i]);
    }
  }
  // Carved keeps rejecting non-"silu" activations (including "swish").
  const auto swish = BuildMap([](flexbuffers::Builder& b) {
    b.String("activation", "swish");
    b.Float("scale_in", kTestScales[0]);
    b.Float("scale_up1", kTestScales[1]);
    b.Float("scale_up2", kTestScales[2]);
    b.Float("scale_act", kTestScales[3]);
    b.Float("scale_down1", kTestScales[4]);
    b.Float("scale_out", kTestScales[5]);
  });
  float scales[6] = {};
  EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kCarved, swish, scales),
               "activation");
}

TEST(FactorizedMlpFormTest, ExportedAcceptsBothNamesAndSiluOrSwishOrAbsent) {
  for (const char* name : {"odml.blocked_ffw", "odml.block_ffw"}) {
    const FactorizedMlpForm form = FactorizedMlpFormOf(name);
    ASSERT_EQ(form, FactorizedMlpForm::kExported);
    for (const char* act :
         {static_cast<const char*>(nullptr), "silu", "swish"}) {
      const auto buf = BuildMap([&](flexbuffers::Builder& b) {
        if (act != nullptr) b.String("activation", act);
        AddAllExportedScales(b);
      });
      float scales[6] = {};
      EXPECT_EQ(ParseFromBuffer(form, buf, scales), nullptr);
      for (int i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(scales[i], kTestScales[i]);
      }
    }
  }
}

TEST(FactorizedMlpFormTest, ExportedRejectsAnyMissingScale) {
  constexpr const char* kAllScales[8] = {
      "u1_in_scale", "u1_out_scale", "u2_in_scale", "u2_out_scale",
      "d1_in_scale", "d1_out_scale", "d2_in_scale", "d2_out_scale",
  };
  for (const char* missing : kAllScales) {
    SCOPED_TRACE(missing);
    const auto buf = BuildMap([&](flexbuffers::Builder& b) {
      b.String("activation", "silu");
      AddAllExportedScales(b, /*omit=*/missing);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "scale_missing");
  }
}

TEST(FactorizedMlpFormTest, ExportedRejectsNonNumericAndBadScaleValues) {
  // String-typed scale.
  {
    const auto buf = BuildMap([](flexbuffers::Builder& b) {
      AddAllExportedScales(b, /*omit=*/"u1_in_scale");
      b.String("u1_in_scale", "0.02");
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "scale_type");
  }
  // Boolean-typed scale.
  {
    const auto buf = BuildMap([](flexbuffers::Builder& b) {
      AddAllExportedScales(b, /*omit=*/"d2_in_scale");
      b.Bool("d2_in_scale", true);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "scale_type");
  }
  // Zero, negative, NaN, +Inf, -Inf.
  const float bad_values[] = {
      0.0f,
      -0.01f,
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  for (const float bad : bad_values) {
    const auto buf = BuildMap([&](flexbuffers::Builder& b) {
      AddAllExportedScales(b, /*omit=*/"u2_out_scale");
      b.Float("u2_out_scale", bad);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "scale_value");
  }
}

TEST(FactorizedMlpFormTest, ExportedRejectsUnequalPairedScales) {
  // u2_in_scale != u1_out_scale
  {
    const auto buf = BuildMap([](flexbuffers::Builder& b) {
      AddAllExportedScales(b, /*omit=*/"u2_in_scale");
      b.Float("u2_in_scale", kTestScales[1] * 1.1f);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "scale_pair");
  }
  // d2_in_scale != d1_out_scale
  {
    const auto buf = BuildMap([](flexbuffers::Builder& b) {
      AddAllExportedScales(b, /*omit=*/"d2_in_scale");
      b.Float("d2_in_scale", kTestScales[4] * 0.9f);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "scale_pair");
  }
}

TEST(FactorizedMlpFormTest,
     ExportedRejectsBadActivationDynamicQuantAndUnknown) {
  // Wrong activation string ("relu").
  {
    const auto buf = BuildMap([](flexbuffers::Builder& b) {
      b.String("activation", "relu");
      AddAllExportedScales(b);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "activation");
  }
  // Non-string activation.
  {
    const auto buf = BuildMap([](flexbuffers::Builder& b) {
      b.Int("activation", 1);
      AddAllExportedScales(b);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "activation");
  }
  // Dynamic quantization spec on each stage.
  for (const char* key :
       {"u1_quant_spec", "u2_quant_spec", "d1_quant_spec", "d2_quant_spec"}) {
    SCOPED_TRACE(key);
    const auto buf = BuildMap([&](flexbuffers::Builder& b) {
      b.String(key, "dynamic");
      AddAllExportedScales(b);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "dynamic_quant");
  }
  // Unknown attribute outside allow-list.
  {
    const auto buf = BuildMap([](flexbuffers::Builder& b) {
      b.Float("extra_scale", 1.0f);
      AddAllExportedScales(b);
    });
    float scales[6] = {};
    EXPECT_STREQ(ParseFromBuffer(FactorizedMlpForm::kExported, buf, scales),
                 "unknown_attribute");
  }
}

TEST(FactorizedMlpFormTest, ValidatesOperandsAndShapes) {
  // Rank-3 and rank-4 [1, B, I, O] block weights both accepted.
  for (const bool rank4 : {false, true}) {
    FactorizedMlpShape shape;
    EXPECT_EQ(FactorizedMlpOperandReason(MakeValidFacts(rank4), &shape),
              nullptr);
    EXPECT_EQ(shape.up1_rows, 64);
    EXPECT_EQ(shape.up1_columns, 32);
    EXPECT_EQ(shape.blocks, 4);
    EXPECT_EQ(shape.up2_in, 32);
    EXPECT_EQ(shape.up2_out, 48);
    EXPECT_EQ(shape.down1_out, 32);
    EXPECT_EQ(shape.down2_rows, 32);
    EXPECT_EQ(shape.down2_columns, 64);
  }

  // Wrong input counts (6 and 8), wrong output count, constant x.
  for (const size_t n : {size_t{6}, size_t{8}}) {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.num_inputs = n;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "operands");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.num_outputs = 2;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "operands");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.x_constant = true;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "operands");
  }

  // FLOAT32 x or FLOAT32 out.
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.x_is_float16 = false;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "x_type");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.out_is_float16 = false;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "x_type");
  }

  // Non-centered-INT2 weight.
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.weight_centered_int2[2] = false;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "weights_form");
  }

  // Rank-4 block weight with non-unit leading dim rejected.
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/true);
    facts.weight_dims[2][0] = 2;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  // Inconsistent block dimensions (mismatched blocks, mismatched hidden,
  // mismatched up1 pair, mismatched down2_columns).
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.weight_dims[3][0] = 8;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.weight_dims[3][1] = 32;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.weight_dims[1][0] = 32;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.weight_dims[4][1] = 32;
    facts.weight_dims[5][1] = 32;
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  // Kernel alignment violation (up1_columns not divisible by 16).
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.weight_dims[0][1] = 24;
    facts.weight_dims[1][1] = 24;
    facts.x_dims = {1, 6, 48};
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  // x / out shape mismatch (width or leading dims).
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.x_dims = {1, 6, 32};
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.out_dims = {1, 4, 64};
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
  {
    auto facts = MakeValidFacts(/*rank4_blocks=*/false);
    facts.out_dims = {1, 6, 32};
    EXPECT_STREQ(FactorizedMlpOperandReason(facts), "shape");
  }
}

std::vector<uint8_t> FloatBytes(const std::vector<float>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(float));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

TEST(FactorizedMlpFormTest, AcceptsPerOutputAndUnitCenteredInt2ZeroPoints) {
  // Valid per-output forms: [O, 1], [K2, 1, O], [1, K2, 1, O].
  EXPECT_TRUE(IsCenteredInt2ZeroPoints(
      std::vector<int64_t>{64, 32}, /*input_axis=*/1,
      std::vector<int64_t>{64, 1}, FloatBytes(std::vector<float>(64, -0.5f))));
  EXPECT_TRUE(
      IsCenteredInt2ZeroPoints(std::vector<int64_t>{4, 32, 48},
                               /*input_axis=*/1, std::vector<int64_t>{4, 1, 48},
                               FloatBytes(std::vector<float>(4 * 48, -0.5f))));
  EXPECT_TRUE(IsCenteredInt2ZeroPoints(
      std::vector<int64_t>{1, 4, 32, 48}, /*input_axis=*/2,
      std::vector<int64_t>{1, 4, 1, 48},
      FloatBytes(std::vector<float>(4 * 48, -0.5f))));

  // Valid one-element [1] * rank forms: [1, 1], [1, 1, 1], [1, 1, 1, 1].
  const std::vector<uint8_t> one_centered = FloatBytes({-0.5f});
  EXPECT_TRUE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 1,
                                       std::vector<int64_t>{1, 1},
                                       one_centered));
  EXPECT_TRUE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{4, 32, 48}, 1,
                                       std::vector<int64_t>{1, 1, 1},
                                       one_centered));
  EXPECT_TRUE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{1, 4, 32, 48}, 2,
                                       std::vector<int64_t>{1, 1, 1, 1},
                                       one_centered));
}

TEST(FactorizedMlpFormTest, RejectsInvalidCenteredInt2ZeroPoints) {
  const std::vector<uint8_t> one_centered = FloatBytes({-0.5f});

  // Non--0.5f one-element values.
  for (const float bad :
       {0.0f, 0.5f, -0.25f, std::numeric_limits<float>::quiet_NaN(),
        -std::numeric_limits<float>::infinity()}) {
    EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 1,
                                          std::vector<int64_t>{1, 1},
                                          FloatBytes({bad})));
  }

  // Per-output with one non--0.5f entry.
  {
    std::vector<float> values(4 * 48, -0.5f);
    values[97] = 0.0f;
    EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{4, 32, 48}, 1,
                                          std::vector<int64_t>{4, 1, 48},
                                          FloatBytes(values)));
  }

  // Wrong rank: rank-0 [], [1] for rank-2, [1, 1] for rank-3, empty weights.
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 1,
                                        std::vector<int64_t>{}, one_centered));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 1,
                                        std::vector<int64_t>{1}, one_centered));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{4, 32, 48}, 1,
                                        std::vector<int64_t>{1, 1},
                                        one_centered));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{}, 0,
                                        std::vector<int64_t>{}, one_centered));

  // Partial broadcast [K2, 1, 1] when O > 1.
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(
      std::vector<int64_t>{4, 32, 48}, 1, std::vector<int64_t>{4, 1, 1},
      FloatBytes(std::vector<float>(4, -0.5f))));

  // Wrong byte count (too short, too long, or unit dims with per-output bytes).
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 1,
                                        std::vector<int64_t>{1, 1},
                                        std::vector<uint8_t>{0, 0}));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 1,
                                        std::vector<int64_t>{1, 1},
                                        FloatBytes({-0.5f, -0.5f})));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(
      std::vector<int64_t>{64, 32}, 1, std::vector<int64_t>{64, 1},
      FloatBytes(std::vector<float>(63, -0.5f))));

  // input_axis >= rank and non-positive dimensions.
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 2,
                                        std::vector<int64_t>{1, 1},
                                        one_centered));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{-1, 32}, 1,
                                        std::vector<int64_t>{1, 1},
                                        one_centered));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 0}, 1,
                                        std::vector<int64_t>{1, 1},
                                        one_centered));
  EXPECT_FALSE(IsCenteredInt2ZeroPoints(std::vector<int64_t>{64, 32}, 1,
                                        std::vector<int64_t>{0, 1},
                                        one_centered));
}

}  // namespace
}  // namespace litert::nvidia
