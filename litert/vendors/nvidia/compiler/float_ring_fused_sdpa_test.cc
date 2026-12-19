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

#include "litert/vendors/nvidia/compiler/float_ring_fused_sdpa.h"

#include <cstdint>
#include <optional>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

FloatRingFusedSdpaDesc MakeValidDesc(int32_t heads = 2, int32_t group = 4,
                                     int32_t tokens = 16, int32_t ring = 64,
                                     int32_t depth = 128) {
  FloatRingFusedSdpaDesc desc;
  desc.num_inputs = 7;
  desc.num_outputs = 3;
  desc.q_dims = {1, heads, group * tokens, depth};
  desc.k_cache_dims = {1, heads, ring, depth};
  desc.v_cache_dims = {1, heads, depth, ring};
  desc.k_new_dims = {1, heads, tokens, depth};
  desc.v_new_dims = {1, heads, depth, tokens};
  desc.mask_dims = {1, 1, tokens, ring + tokens};
  desc.params_dims = {1, 1, 1, 7};
  desc.out_dims = desc.q_dims;
  desc.k_out_dims = desc.k_cache_dims;
  desc.v_out_dims = desc.v_cache_dims;

  desc.q_type = FloatRingValueType::kFloat16;
  desc.k_cache_type = FloatRingValueType::kFloat16;
  desc.v_cache_type = FloatRingValueType::kFloat16;
  desc.k_new_type = FloatRingValueType::kFloat16;
  desc.v_new_type = FloatRingValueType::kFloat16;
  desc.mask_type = FloatRingValueType::kBool;
  desc.params_type = FloatRingValueType::kInt32;
  desc.out_type = FloatRingValueType::kFloat16;
  desc.k_out_type = FloatRingValueType::kFloat16;
  desc.v_out_type = FloatRingValueType::kFloat16;

  desc.any_tensor_quantized = false;
  desc.fp16_cache_storage = true;
  desc.k_cache_is_graph_input = true;
  desc.v_cache_is_graph_input = true;
  desc.k_cache_readers = 1;
  desc.v_cache_readers = 1;
  desc.k_out_readers = 0;
  desc.v_out_readers = 0;
  desc.has_cache_size = true;
  desc.cache_size = ring;
  desc.update_cache = true;
  return desc;
}

TEST(FloatRingFusedSdpaTest, AcceptsFloat16Caches) {
  const FloatRingFusedSdpaDesc desc =
      MakeValidDesc(/*heads=*/2, /*group=*/8, /*tokens=*/32, /*ring=*/128);
  const std::optional<FloatRingFusedSdpaMatch> match =
      MatchFloatRingFusedSdpa(desc);
  ASSERT_TRUE(match.has_value());
  EXPECT_EQ(match->heads, 2);
  EXPECT_EQ(match->rows, 256);
  EXPECT_EQ(match->tokens, 32);
  EXPECT_EQ(match->ring, 128);
  EXPECT_EQ(match->depth, 128);
}

TEST(FloatRingFusedSdpaTest, AcceptsFp16StoredFloat32Caches) {
  FloatRingFusedSdpaDesc desc = MakeValidDesc();
  desc.k_cache_type = FloatRingValueType::kFloat32;
  desc.v_cache_type = FloatRingValueType::kFloat32;
  desc.k_out_type = FloatRingValueType::kFloat32;
  desc.v_out_type = FloatRingValueType::kFloat32;
  desc.fp16_cache_storage = true;
  EXPECT_TRUE(MatchFloatRingFusedSdpa(desc).has_value());

  desc.fp16_cache_storage = false;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
}

TEST(FloatRingFusedSdpaTest, AcceptsTokensEqualToRing) {
  const FloatRingFusedSdpaDesc desc =
      MakeValidDesc(/*heads=*/2, /*group=*/4, /*tokens=*/64, /*ring=*/64);
  EXPECT_TRUE(MatchFloatRingFusedSdpa(desc).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsInt8AndInt4Caches) {
  FloatRingFusedSdpaDesc int8_desc = MakeValidDesc();
  int8_desc.k_cache_type = FloatRingValueType::kInt8;
  int8_desc.v_cache_type = FloatRingValueType::kInt8;
  int8_desc.k_out_type = FloatRingValueType::kInt8;
  int8_desc.v_out_type = FloatRingValueType::kInt8;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(int8_desc).has_value());

  FloatRingFusedSdpaDesc int4_desc = MakeValidDesc();
  int4_desc.k_cache_type = FloatRingValueType::kInt4;
  int4_desc.v_cache_type = FloatRingValueType::kInt4;
  int4_desc.k_out_type = FloatRingValueType::kInt4;
  int4_desc.v_out_type = FloatRingValueType::kInt4;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(int4_desc).has_value());

  FloatRingFusedSdpaDesc quant_flag = MakeValidDesc();
  quant_flag.any_tensor_quantized = true;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(quant_flag).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsNonGraphInputCaches) {
  FloatRingFusedSdpaDesc k_not_in = MakeValidDesc();
  k_not_in.k_cache_is_graph_input = false;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(k_not_in).has_value());

  FloatRingFusedSdpaDesc v_not_in = MakeValidDesc();
  v_not_in.v_cache_is_graph_input = false;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(v_not_in).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsSecondReaderOfCache) {
  FloatRingFusedSdpaDesc k_two = MakeValidDesc();
  k_two.k_cache_readers = 2;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(k_two).has_value());

  FloatRingFusedSdpaDesc v_two = MakeValidDesc();
  v_two.v_cache_readers = 2;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(v_two).has_value());

  FloatRingFusedSdpaDesc k_zero = MakeValidDesc();
  k_zero.k_cache_readers = 0;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(k_zero).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsCacheOutputsReadInGraph) {
  FloatRingFusedSdpaDesc k_read = MakeValidDesc();
  k_read.k_out_readers = 1;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(k_read).has_value());

  FloatRingFusedSdpaDesc v_read = MakeValidDesc();
  v_read.v_out_readers = 1;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(v_read).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsRingNotDivisibleByTokensAndTokensGtRing) {
  EXPECT_FALSE(
      MatchFloatRingFusedSdpa(MakeValidDesc(2, 4, /*tokens=*/24, /*ring=*/64))
          .has_value());
  EXPECT_FALSE(
      MatchFloatRingFusedSdpa(MakeValidDesc(2, 4, /*tokens=*/64, /*ring=*/32))
          .has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsWrongMaskDimsAndType) {
  {
    FloatRingFusedSdpaDesc desc = MakeValidDesc(2, 4, 16, 64);
    desc.mask_dims = {1, 1, 16, 64};  // Missing + tokens.
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
  {
    FloatRingFusedSdpaDesc desc = MakeValidDesc(2, 4, 16, 64);
    desc.mask_dims = {1, 1, 1, 80};  // Wrong mask rows.
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
  {
    FloatRingFusedSdpaDesc desc = MakeValidDesc(2, 4, 16, 64);
    desc.mask_dims = {1, 2, 16, 80};  // Broadcast head axis must be 1.
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
  {
    FloatRingFusedSdpaDesc desc = MakeValidDesc(2, 4, 16, 64);
    desc.mask_type = FloatRingValueType::kFloat16;
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
}

TEST(FloatRingFusedSdpaTest, RejectsDepthNot128) {
  EXPECT_FALSE(
      MatchFloatRingFusedSdpa(MakeValidDesc(2, 4, 16, 64, 64)).has_value());
  EXPECT_FALSE(
      MatchFloatRingFusedSdpa(MakeValidDesc(2, 4, 16, 64, 256)).has_value());
  EXPECT_FALSE(
      MatchFloatRingFusedSdpa(MakeValidDesc(2, 4, 16, 64, 512)).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsBadParamsTensor) {
  {
    FloatRingFusedSdpaDesc desc = MakeValidDesc();
    desc.params_dims = {1, 1, 1, 6};
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
  {
    FloatRingFusedSdpaDesc desc = MakeValidDesc();
    desc.params_dims = {1, 1, 2, 7};
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
  {
    FloatRingFusedSdpaDesc desc = MakeValidDesc();
    desc.params_type = FloatRingValueType::kFloat32;
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
}

TEST(FloatRingFusedSdpaTest, RejectsWrongOutputOrInputCount) {
  FloatRingFusedSdpaDesc one_out = MakeValidDesc();
  one_out.num_outputs = 1;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(one_out).has_value());

  FloatRingFusedSdpaDesc six_in = MakeValidDesc();
  six_in.num_inputs = 6;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(six_in).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsCacheSizeMismatchAndUpdateCacheFalse) {
  FloatRingFusedSdpaDesc wrong_size = MakeValidDesc(2, 4, 16, 64);
  wrong_size.cache_size = 128;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(wrong_size).has_value());

  FloatRingFusedSdpaDesc no_size = MakeValidDesc(2, 4, 16, 64);
  no_size.has_cache_size = false;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(no_size).has_value());

  FloatRingFusedSdpaDesc no_update = MakeValidDesc(2, 4, 16, 64);
  no_update.update_cache = false;
  EXPECT_FALSE(MatchFloatRingFusedSdpa(no_update).has_value());
}

TEST(FloatRingFusedSdpaTest, RejectsMismatchedNewValueLayoutAndOutputTypes) {
  {
    // v_new must be transposed [1, H, D, T], not [1, H, T, D].
    FloatRingFusedSdpaDesc desc = MakeValidDesc(2, 4, 16, 64, 128);
    desc.v_new_dims = {1, 2, 16, 128};
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
  {
    // Cache output type must match cache input type.
    FloatRingFusedSdpaDesc desc = MakeValidDesc();
    desc.k_out_type = FloatRingValueType::kFloat32;
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
  {
    // Query rows must be a multiple of tokens.
    FloatRingFusedSdpaDesc desc = MakeValidDesc(2, 4, 16, 64, 128);
    desc.q_dims[2] = 50;
    desc.out_dims[2] = 50;
    EXPECT_FALSE(MatchFloatRingFusedSdpa(desc).has_value());
  }
}

}  // namespace
}  // namespace litert::nvidia
