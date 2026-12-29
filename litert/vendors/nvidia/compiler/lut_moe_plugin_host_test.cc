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

#include <array>
#include <cstdint>
#include <limits>
#include <utility>

#include <gtest/gtest.h>

namespace litert::nvidia::lut_plugin {
namespace {

LutMoeCacheSpec StreamSpec() {
  return {/*external_buffer_id=*/0x80000001u, /*experts=*/8, /*top_k=*/2,
          /*model_dim=*/64, /*hidden_dim=*/128, /*code_format=*/1,
          /*scale_format=*/2, /*block=*/32, /*activation_fn=*/2,
          /*activation_type=*/1, /*output_type=*/0, /*activation_limit=*/16.0f};
}

Resident ResidentParams() {
  Resident r;
  r.spec = StreamSpec();
  r.code_bits = 4;
  // 4096 bytes of codes and 256 bytes of scales per projection.
  r.layout = {8704, 0, 8192, 4096, 8448};
  r.tables.code[15] = -6.0f;
  r.tables.scale[127] = 1.0f;
  return r;
}

TEST(LutMoePluginTest, FieldsRoundTrip) {
  auto input = StreamSpec();
  PackedFields<> packed(input);
  std::swap(packed.fields[0], packed.fields[5]);

  LutMoeCacheSpec parsed;
  ASSERT_TRUE(Unpack(packed.fields.data(), packed.count, &parsed));
  EXPECT_EQ(parsed.external_buffer_id, 0x80000001u);
  EXPECT_EQ(parsed.experts, 8);
  EXPECT_EQ(parsed.top_k, 2);
  EXPECT_EQ(parsed.model_dim, 64);
  EXPECT_EQ(parsed.hidden_dim, 128);
  EXPECT_EQ(parsed.code_format, 1);
  EXPECT_EQ(parsed.scale_format, 2);
  EXPECT_EQ(parsed.block, 32);
  EXPECT_EQ(parsed.activation_fn, 2);
  EXPECT_EQ(parsed.activation_type, 1);
  EXPECT_EQ(parsed.output_type, 0);
  EXPECT_EQ(parsed.activation_limit, 16.0f);
}

TEST(LutMoePluginTest, MissingOptionalFieldsKeepOldBehaviour) {
  Resident input = ResidentParams();
  PackedFields<> packed(input);

  Resident parsed;
  ASSERT_TRUE(Unpack(packed.fields.data(), /*count=*/14, &parsed));
  EXPECT_EQ(parsed.spec.activation_limit, 0.0f);
  EXPECT_EQ(parsed.spec.activation_fn, 2);
  EXPECT_EQ(parsed.layout, input.layout);
  EXPECT_EQ(parsed.tables.code[15], -6.0f);
  EXPECT_EQ(parsed.tables.scale[127], 1.0f);
}

TEST(LutMoePluginTest, StreamedFieldsCarryNoPathOffsetOrBankBytes) {
  auto input = StreamSpec();
  PackedFields<> packed(input);
  constexpr std::array<const char*, 12> kNames = {
      "external_buffer_id", "experts",     "top_k",          "model_dim",
      "hidden_dim",         "code_format", "scale_format",   "block",
      "activation_fn",      "activation_type", "output_type", "activation_limit"};

  ASSERT_EQ(packed.count, kNames.size());
  for (int32_t i = 0; i < packed.count; ++i) {
    SCOPED_TRACE(kNames[i]);
    EXPECT_STREQ(packed.fields[i].name, kNames[i]);
    EXPECT_EQ(packed.fields[i].length, 1);
    EXPECT_EQ(packed.fields[i].type,
              i == 11 ? Type::kFLOAT32 : Type::kINT32);
  }
}

TEST(LutMoePluginTest, RejectsGeometryTheKernelsDoNotTake) {
  auto s = StreamSpec();
  s.model_dim = 96;
  EXPECT_FALSE(Valid(s));
  s.model_dim = 64;
  s.block = 16;
  EXPECT_FALSE(Valid(s));  // UE8M0 requires block 32.
  s.block = 32;
  s.experts = 1025;
  EXPECT_FALSE(Valid(s));
  s.experts = 64;
  s.top_k = 33;
  EXPECT_FALSE(Valid(s));
  s.top_k = 2;
  s.activation_limit = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(Valid(s));
}

TEST(LutMoePluginTest, RejectsInvalidResidentOffsets) {
  Resident input = ResidentParams();
  input.layout[4] = 8464;  // Last scale block overruns the stride.
  EXPECT_FALSE(Valid(input));
  input.layout[4] = 8448;
  input.layout[1] = -16;
  EXPECT_FALSE(Valid(input));
  input.layout[1] = 0;
  input.layout[0] = std::numeric_limits<int64_t>::max() - 15;
  EXPECT_FALSE(Valid(input));
}

TEST(LutMoePluginTest, RejectsMalformedFieldsBeforeReadingTheirData) {
  auto input = StreamSpec();
  PackedFields<> packed(input);
  LutMoeCacheSpec parsed;
  EXPECT_FALSE(Unpack(packed.fields.data(), packed.count - 1, &parsed));
  packed.fields[1].length = 2;
  EXPECT_FALSE(Unpack(packed.fields.data(), packed.count, &parsed));
  packed.fields[1] = packed.fields[0];
  EXPECT_FALSE(Unpack(packed.fields.data(), packed.count, &parsed));
}

}  // namespace
}  // namespace litert::nvidia::lut_plugin
