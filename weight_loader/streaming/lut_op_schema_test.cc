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

#include "weight_loader/streaming/lut_op_schema.h"

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"

namespace weight_loader::streaming {
namespace {

std::vector<uint8_t> Attrs(bool explicit_offsets, int code = 1, int scale = 2,
                           int block = 32) {
  flexbuffers::Builder b;
  b.Map([&] {
    b.Int("num_experts", 4);
    b.Int("top_k", 2);
    b.Int("model_dim", 64);
    b.Int("hidden_dim", 128);
    b.Int("code_format", code);
    b.Int("scale_format", scale);
    b.Int("block", block);
    if (explicit_offsets) {
      b.Int("record_alignment", 8192);
      b.Int("record_stride", 16384);
      b.Int("header_bytes", 8192);
      b.Int("up_codes_offset", 4096);
      b.Int("down_codes_offset", 0);
      b.Int("up_scales_offset", 8448);
      b.Int("down_scales_offset", 8192);
      b.Int("tensor_scales_offset", 0);
      b.String("activation", "relu2");
      b.Float("activation_limit", 16.0f);
    }
  });
  b.Finish();
  return b.GetBuffer();
}

TEST(LutOpSchemaTest, ParsesEveryAttribute) {
  const auto bytes = Attrs(true);
  LutMoeParams p;
  ASSERT_EQ(ParseLutMoe(bytes.data(), bytes.size(), &p), kLiteRtStatusOk);
  EXPECT_EQ(p.top_k, 2);
  const auto& l = p.layout;
  EXPECT_EQ(l.num_experts, 4);
  EXPECT_EQ(l.model_dim, 64);
  EXPECT_EQ(l.hidden_dim, 128);
  EXPECT_EQ(l.code_format, kLutMoeCodeFormatE2m1);
  EXPECT_EQ(l.scale_format, kLutMoeScaleFormatUe8m0);
  EXPECT_EQ(l.block, 32);
  EXPECT_EQ(l.record_alignment, 8192);
  EXPECT_EQ(l.record_stride, 16384);
  EXPECT_EQ(l.header_bytes, 8192);
  EXPECT_EQ(l.up_codes_offset, 4096);
  EXPECT_EQ(l.down_codes_offset, 0);
  EXPECT_EQ(l.up_scales_offset, 8448);
  EXPECT_EQ(l.down_scales_offset, 8192);
  EXPECT_EQ(l.tensor_scales_offset, 0);
  EXPECT_EQ(l.activation, kLutMoeActivationReluSquare);
  EXPECT_EQ(l.activation_limit, 16);
}

TEST(LutOpSchemaTest, DefaultsAreCanonicalOffsets) {
  const auto bytes = Attrs(false);
  LutMoeParams p;
  ASSERT_EQ(ParseLutMoe(bytes.data(), bytes.size(), &p), kLiteRtStatusOk);
  EXPECT_EQ(p.layout.up_codes_offset, 0);
  EXPECT_EQ(p.layout.down_codes_offset, 4096);
  EXPECT_EQ(p.layout.up_scales_offset, 8192);
  EXPECT_EQ(p.layout.down_scales_offset, 8448);
  EXPECT_EQ(p.layout.record_stride, 12288);
  EXPECT_EQ(p.layout.record_alignment, 4096);
  EXPECT_EQ(p.layout.header_bytes, 4096);
}

TEST(LutOpSchemaTest, RejectsUnknownFormatBlockCombination) {
  for (const auto& bytes : {Attrs(false, 1, 1, 32), Attrs(false, 1, 2, 16),
                            Attrs(false, 2, 2, 16), Attrs(false, 3, 2, 32),
                            Attrs(false, 1, 3, 32), Attrs(false, 2, 0, 0)}) {
    LutMoeParams p;
    EXPECT_EQ(ParseLutMoe(bytes.data(), bytes.size(), &p),
              kLiteRtStatusErrorInvalidArgument);
  }
}

TEST(LutOpSchemaTest, SerializeThenParseIsIdentity) {
  const auto bytes = Attrs(true);
  LutMoeParams p, copy;
  ASSERT_EQ(ParseLutMoe(bytes.data(), bytes.size(), &p), kLiteRtStatusOk);
  const auto wire = SerializeLutMoe(p);
  ASSERT_EQ(ParseLutMoe(wire.data(), wire.size(), &copy), kLiteRtStatusOk);
  EXPECT_EQ(SerializeLutMoe(copy), wire);
  EXPECT_EQ(copy.layout.up_codes_offset, 4096);
  EXPECT_EQ(copy.layout.activation_limit, 16);

  LutLinearParams linear{2, 2, 32, 0.5f, 1, 0.0f}, restored;
  const auto dense = SerializeLutLinear(linear);
  ASSERT_EQ(ParseLutLinear(dense.data(), dense.size(), &restored), kLiteRtStatusOk);
  EXPECT_EQ(SerializeLutLinear(restored), dense);
  EXPECT_EQ(restored.tensor_scale, 0.5f);
  EXPECT_EQ(restored.activation, kLutMoeActivationRelu);
}

TEST(LutOpSchemaTest, ActivationLimitDefaultsToZero) {
  const auto bytes = Attrs(false);
  LutMoeParams p;
  ASSERT_EQ(ParseLutMoe(bytes.data(), bytes.size(), &p), kLiteRtStatusOk);
  EXPECT_EQ(p.layout.activation_limit, 0);
  const auto dense = Attrs(false, 2, 0, 0);
  LutLinearParams linear;
  ASSERT_EQ(ParseLutLinear(dense.data(), dense.size(), &linear), kLiteRtStatusOk);
  EXPECT_EQ(linear.activation_limit, 0);
  EXPECT_EQ(linear.tensor_scale, 1);
}

TEST(LutOpSchemaTest, RejectsOverlappingOffsetsAndNonfiniteLimits) {
  const auto bytes = Attrs(false);
  LutMoeParams p;
  ASSERT_EQ(ParseLutMoe(bytes.data(), bytes.size(), &p), kLiteRtStatusOk);
  p.layout.down_codes_offset = p.layout.up_codes_offset;
  const auto overlap = SerializeLutMoe(p);
  EXPECT_EQ(ParseLutMoe(overlap.data(), overlap.size(), &p),
            kLiteRtStatusErrorInvalidArgument);
  LutLinearParams linear{2, 0, 0, 1, 2, std::numeric_limits<float>::infinity()};
  const auto invalid = SerializeLutLinear(linear);
  EXPECT_EQ(ParseLutLinear(invalid.data(), invalid.size(), &linear),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseLutLinear(invalid.data(), 2, &linear),
            kLiteRtStatusErrorInvalidArgument);
}

}  // namespace
}  // namespace weight_loader::streaming
