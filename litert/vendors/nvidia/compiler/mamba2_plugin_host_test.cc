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

#include "litert/vendors/nvidia/compiler/mamba2_plugin_fields.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using Fields = Mamba2PluginFields;
constexpr LiteRtNvidiaMamba2BlockShape kShape = {
    24, 8, 16, 32, 2, 4, 4,
    kLiteRtNvidiaMamba2HasValid | kLiteRtNvidiaMamba2ClampMin |
        kLiteRtNvidiaMamba2ClampMax,
    1e-5f, 0.001f, 0.5f, 20.0f};

TEST(Mamba2PluginFieldsTest, RoundTripsNamedIntegersWithoutPinningRows) {
  auto blob = Fields::FromShape(kShape, /*activation_type=*/1,
                                /*output_type=*/0).Serialize();
  EXPECT_STREQ(blob[11].name, "dt_max");
  EXPECT_EQ(blob[11].value, 0x3f000000);  // IEEE-754 bits of 0.5f.
  std::reverse(blob.begin(), blob.end());

  const auto parsed = Fields::Parse(blob);

  ASSERT_TRUE(parsed.has_value());
  EXPECT_EQ(parsed->activation_type, 1);
  EXPECT_EQ(parsed->output_type, 0);
  EXPECT_EQ(parsed->NumInputs(), 6);
  const auto shape = parsed->Shape(/*rows=*/128);
  EXPECT_EQ(shape.rows, 128);
  EXPECT_EQ(shape.heads, 8);
  EXPECT_EQ(shape.head_dim, 16);
  EXPECT_EQ(shape.state_size, 32);
  EXPECT_EQ(shape.groups, 2);
  EXPECT_EQ(shape.norm_groups, 4);
  EXPECT_EQ(shape.conv_kernel, 4);
  EXPECT_EQ(shape.flags, 7);
  EXPECT_EQ(shape.eps, 1e-5f);
  EXPECT_EQ(shape.dt_min, 0.001f);
  EXPECT_EQ(shape.dt_max, 0.5f);
  EXPECT_EQ(shape.softplus_threshold, 20.0f);
}

TEST(Mamba2PluginFieldsTest, RequiresEveryFieldExactlyOnce) {
  auto blob = Fields::FromShape(kShape, 0, 0).Serialize();
  // Dropping activation_type would otherwise silently default it to FP32.
  blob[7] = blob[8];
  EXPECT_FALSE(Fields::Parse(blob));
  blob[7].name = "unknown";
  EXPECT_FALSE(Fields::Parse(blob));
  blob[7].name = nullptr;
  EXPECT_FALSE(Fields::Parse(blob));
}

TEST(Mamba2PluginFieldsTest, RejectsInvalidTypesFlagsAndBounds) {
  EXPECT_FALSE(Fields::FromShape(kShape, -1, 1).Valid(24));
  EXPECT_FALSE(Fields::FromShape(kShape, 0, 2).Valid(24));
  Fields fields = Fields::FromShape(kShape, 1, 1);
  fields.flags |= 8;
  EXPECT_FALSE(Fields::Parse(fields.Serialize()));
  auto shape = kShape;
  shape.dt_min = 0.6f;  // Greater than the upper bound.
  EXPECT_FALSE(Fields::FromShape(shape, 0, 0).Valid(24));
  shape = kShape;
  shape.eps = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(Fields::FromShape(shape, 0, 0).Valid(24));
}

// The same inference code runs on plain extents and TensorRT's Dims.
struct Dims {
  int32_t nbDims;
  int64_t d[8];
};

// Inner = 8*16 = 128; channels = 128+2*2*32 = 256. The projection has
// 128+256+8 columns; parameters have 256+3*8+128 elements.
constexpr Dims kInputs[] = {{3, {1, 24, 392}}, {3, {1, 3, 256}},
                            {4, {1, 8, 16, 32}}, {2, {4, 256}},
                            {1, {408}}, {1, {24}}};

TEST(Mamba2PluginFieldsTest, PreservesProjectionPrefixAndBothStateShapes) {
  const Fields fields = Fields::FromShape(kShape, 0, 1);
  Dims outputs[3];

  ASSERT_EQ(fields.Infer(kInputs, 6, outputs), 24);
  EXPECT_EQ(outputs[0].nbDims, 3);
  EXPECT_EQ(outputs[0].d[0], 1);
  EXPECT_EQ(outputs[0].d[1], 24);
  EXPECT_EQ(outputs[0].d[2], 128);
  EXPECT_EQ(outputs[1].nbDims, 3);
  EXPECT_EQ(outputs[1].d[0], 1);
  EXPECT_EQ(outputs[1].d[1], 3);
  EXPECT_EQ(outputs[1].d[2], 256);
  EXPECT_EQ(outputs[2].nbDims, 4);
  EXPECT_EQ(outputs[2].d[0], 1);
  EXPECT_EQ(outputs[2].d[1], 8);
  EXPECT_EQ(outputs[2].d[2], 16);
  EXPECT_EQ(outputs[2].d[3], 32);
}

TEST(Mamba2PluginFieldsTest, MaskIsRequiredExactlyWhenFlagged) {
  auto shape = kShape;
  shape.flags = 0;
  const Fields unmasked = Fields::FromShape(shape, 1, 1);
  const Fields masked = Fields::FromShape(kShape, 1, 1);
  Dims outputs[3];

  EXPECT_EQ(unmasked.Infer(kInputs, 5, outputs), 24);
  EXPECT_EQ(unmasked.Infer(kInputs, 6, outputs), 0);
  EXPECT_EQ(masked.Infer(kInputs, 5, outputs), 0);
}

TEST(Mamba2PluginFieldsTest, RejectsIncompatibleTensorShapes) {
  const Fields fields = Fields::FromShape(kShape, 0, 0);
  Dims inputs[6];
  Dims outputs[3];
  std::copy_n(kInputs, 6, inputs);

  inputs[1] = {3, {1, 256, 3}};
  EXPECT_EQ(fields.Infer(inputs, 6, outputs), 0);
  inputs[1] = kInputs[1];
  inputs[2] = {4, {1, 8, 32, 16}};
  EXPECT_EQ(fields.Infer(inputs, 6, outputs), 0);
  inputs[2] = kInputs[2];
  inputs[3] = {2, {256, 4}};
  EXPECT_EQ(fields.Infer(inputs, 6, outputs), 0);
  inputs[3] = kInputs[3];
  inputs[4] = {1, {407}};
  EXPECT_EQ(fields.Infer(inputs, 6, outputs), 0);
  inputs[4] = kInputs[4];
  inputs[5] = {1, {23}};
  EXPECT_EQ(fields.Infer(inputs, 6, outputs), 0);
}

TEST(Mamba2PluginFieldsTest, RejectsBadProjectionBeforeMultiplyingExtents) {
  Fields fields = Fields::FromShape(kShape, 0, 0);
  EXPECT_EQ(fields.Rows(Dims{2, {1, 392}}), 1);
  EXPECT_EQ(fields.Rows(Dims{3, {2, 2048, 392}}), 4096);
  EXPECT_EQ(fields.Rows(Dims{3, {2, 2049, 392}}), 0);
  EXPECT_EQ(fields.Rows(Dims{2, {1, 391}}), 0);
  EXPECT_EQ(fields.Rows(Dims{2, {-1, 392}}), 0);
  EXPECT_EQ(fields.Rows(Dims{2, {0, 392}}), 0);
  EXPECT_EQ(fields.Rows(Dims{9, {}}), 0);
  EXPECT_EQ(fields.Rows(Dims{3, {2, std::numeric_limits<int64_t>::max(), 392}}),
            0);
  fields.heads = std::numeric_limits<int32_t>::max();
  EXPECT_EQ(fields.Rows(Dims{2, {1, 392}}), 0);
}

}  // namespace
}  // namespace litert::nvidia
