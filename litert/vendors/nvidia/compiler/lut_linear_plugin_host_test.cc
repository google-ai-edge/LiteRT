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

#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"

#include <limits>

#include <gtest/gtest.h>

namespace litert::nvidia::lut_plugin {
namespace {

TEST(LutLinearPluginTest, FieldsRoundTrip) {
  Linear input;
  input.rows = 32;
  input.columns = 64;
  input.code_bits = 8;
  input.block = 32;
  input.tensor_scale = 0.5f;
  input.activation_fn = 2;
  input.activation_limit = 16.0f;
  input.code_format = 2;
  input.scale_format = 2;
  input.weight_offset = 16;
  input.holder_granule = 4096;

  PackedFields<> packed(input);
  Linear parsed;
  ASSERT_TRUE(Unpack(packed.fields.data(), packed.count, &parsed));
  EXPECT_EQ(parsed.rows, 32);
  EXPECT_EQ(parsed.columns, 64);
  EXPECT_EQ(parsed.code_bits, 8);
  EXPECT_EQ(parsed.block, 32);
  EXPECT_EQ(parsed.tensor_scale, 0.5f);
  EXPECT_EQ(parsed.activation_fn, 2);
  EXPECT_EQ(parsed.activation_limit, 16.0f);
  EXPECT_EQ(parsed.code_format, 2);
  EXPECT_EQ(parsed.scale_format, 2);
  EXPECT_EQ(parsed.weight_offset, 16);
  EXPECT_EQ(parsed.holder_granule, 4096);
}

TEST(LutLinearPluginTest, MissingOptionalFieldsKeepOldBehaviour) {
  // A legacy custom table can use 8-bit codes with 16-element blocks.
  Linear input;
  input.rows = 3;
  input.columns = 64;
  input.code_bits = 8;
  input.block = 16;
  input.tables.code[255] = -1.5f;
  input.tables.scale[255] = 0.25f;

  PackedFields<> packed(input);
  Linear parsed;
  ASSERT_TRUE(Unpack(packed.fields.data(), /*count=*/12, &parsed));
  EXPECT_EQ(parsed.activation_limit, 0.0f);
  EXPECT_EQ(parsed.code_format, 0);
  EXPECT_EQ(parsed.scale_format, 0);
  EXPECT_EQ(parsed.tables.code[255], -1.5f);
  EXPECT_EQ(parsed.tables.scale[255], 0.25f);
}

TEST(LutLinearPluginTest, FormatMustAgreeWithCodeBitsAndBlock) {
  Linear input;
  input.rows = 3;
  input.columns = 64;
  input.code_bits = 4;
  input.block = 16;
  input.code_format = 1;
  input.scale_format = 1;
  EXPECT_TRUE(Valid(input));
  input.block = 32;
  EXPECT_FALSE(Valid(input));
  input.scale_format = 2;
  EXPECT_TRUE(Valid(input));
  input.code_bits = 8;
  EXPECT_FALSE(Valid(input));
  input.code_format = 2;
  input.block = 0;
  input.scale_format = 0;
  EXPECT_TRUE(Valid(input));
  input.activation_limit = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(Valid(input));
}

}  // namespace
}  // namespace litert::nvidia::lut_plugin
