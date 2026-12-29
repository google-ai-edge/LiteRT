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

#include "litert/vendors/nvidia/compiler/dsa_plugin.h"

#include <array>
#include <cstdint>
#include <initializer_list>

#include <gtest/gtest.h>
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/dsa_attention.h"

namespace litert::nvidia {
namespace {

using Type = nvinfer1::DataType;
using Desc = nvinfer1::PluginTensorDesc;
using Field = nvinfer1::PluginField;
using FieldType = nvinfer1::PluginFieldType;

TEST(DsaPluginFields, IndexerRequiresEveryNamedInt32InAnyOrder) {
  const DsaIndexerPluginParams params{17, 1e-6f, -0.0f};
  const auto words = DsaIndexerPluginToFields(params);
  EXPECT_EQ(words[0], 17);
  EXPECT_EQ(words[2], INT32_MIN);
  Field fields[] = {{"weight_scale_bits", &words[2], FieldType::kINT32, 1},
                    {"topk", &words[0], FieldType::kINT32, 1},
                    {"norm_eps_bits", &words[1], FieldType::kINT32, 1}};
  nvinfer1::PluginFieldCollection fc{3, fields};
  DsaIndexerPluginParams result;
  ASSERT_TRUE(DsaIndexerPluginFromFields(&fc, &result));
  EXPECT_EQ(DsaIndexerPluginToFields(result), words);
  EXPECT_FALSE(DsaIndexerPluginFromFields(nullptr, &result));
  EXPECT_FALSE(DsaIndexerPluginFromFields(&fc, nullptr));
  fc.nbFields = 2;
  EXPECT_FALSE(DsaIndexerPluginFromFields(&fc, &result));
  fc.nbFields = 3;
  fields[2].type = FieldType::kFLOAT32;
  EXPECT_FALSE(DsaIndexerPluginFromFields(&fc, &result));
  fields[2] = fields[1];
  EXPECT_FALSE(DsaIndexerPluginFromFields(&fc, &result));
}

TEST(DsaPluginFields, AttentionRequiresScaleAndBooleanWriteFlag) {
  auto words = DsaSparseAttentionPluginToFields({0.0625f, true});
  EXPECT_EQ(words[0], 0x3d800000);
  EXPECT_EQ(words[1], 1);
  Field fields[] = {{"scale_bits", &words[0], FieldType::kINT32, 1},
                    {"has_write", &words[1], FieldType::kINT32, 1}};
  nvinfer1::PluginFieldCollection fc{2, fields};
  DsaSparseAttentionPluginParams result;
  ASSERT_TRUE(DsaSparseAttentionPluginFromFields(&fc, &result));
  EXPECT_EQ(DsaSparseAttentionPluginToFields(result), words);
  words[1] = 2;
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&fc, &result));
  words[1] = 0;
  fc.nbFields = 1;
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&fc, &result));
  fc.nbFields = 2;
  fields[0].length = 2;
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&fc, &result));
  fields[0].length = 1;
  fields[0].type = FieldType::kFLOAT32;
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&fc, &result));
  fields[0].type = FieldType::kINT32;
  fields[1].data = nullptr;
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&fc, &result));
}

TEST(DsaPluginFields, AttentionSupportsOptionalTokenMajorField) {
  for (bool token_major : {false, true}) {
    SCOPED_TRACE(token_major);
    auto words = DsaSparseAttentionPluginToFields({0.0625f, false, token_major});
    EXPECT_EQ(words[0], 0x3d800000);
    EXPECT_EQ(words[1], 0);
    EXPECT_EQ(words[2], token_major ? 1 : 0);
    Field fields[] = {
        {"cache_token_major", &words[2], FieldType::kINT32, 1},
        {"has_write", &words[1], FieldType::kINT32, 1},
        {"scale_bits", &words[0], FieldType::kINT32, 1}};
    nvinfer1::PluginFieldCollection fc{3, fields};
    DsaSparseAttentionPluginParams result;
    ASSERT_TRUE(DsaSparseAttentionPluginFromFields(&fc, &result));
    EXPECT_EQ(result.scale, 0.0625f);
    EXPECT_FALSE(result.has_write);
    EXPECT_EQ(result.cache_token_major, token_major);
    EXPECT_EQ(DsaSparseAttentionPluginToFields(result), words);
  }

  // Absent optional field defaults to false; required fields cannot be omitted.
  auto words = DsaSparseAttentionPluginToFields({0.0625f, false, true});
  Field two[] = {{"has_write", &words[1], FieldType::kINT32, 1},
                 {"scale_bits", &words[0], FieldType::kINT32, 1}};
  nvinfer1::PluginFieldCollection legacy{2, two};
  DsaSparseAttentionPluginParams result;
  ASSERT_TRUE(DsaSparseAttentionPluginFromFields(&legacy, &result));
  EXPECT_FALSE(result.cache_token_major);

  Field missing_write[] = {
      {"scale_bits", &words[0], FieldType::kINT32, 1},
      {"cache_token_major", &words[2], FieldType::kINT32, 1}};
  nvinfer1::PluginFieldCollection bad_fc{2, missing_write};
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&bad_fc, &result));

  int32_t invalid = 2;
  Field bad_val[] = {{"scale_bits", &words[0], FieldType::kINT32, 1},
                     {"has_write", &words[1], FieldType::kINT32, 1},
                     {"cache_token_major", &invalid, FieldType::kINT32, 1}};
  bad_fc = {3, bad_val};
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&bad_fc, &result));
  invalid = -1;
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&bad_fc, &result));
  bad_val[2].data = &words[2];
  bad_val[2].name = "unknown";
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&bad_fc, &result));
  bad_val[2].name = "has_write";
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&bad_fc, &result));
  Field extra[] = {{"scale_bits", &words[0], FieldType::kINT32, 1},
                   {"has_write", &words[1], FieldType::kINT32, 1},
                   {"cache_token_major", &words[2], FieldType::kINT32, 1},
                   {"cache_token_major", &words[2], FieldType::kINT32, 1}};
  bad_fc = {4, extra};
  EXPECT_FALSE(DsaSparseAttentionPluginFromFields(&bad_fc, &result));
}

Desc Tensor(Type type, std::initializer_list<int64_t> dims) {
  Desc desc{};
  desc.format = nvinfer1::TensorFormat::kLINEAR;
  desc.type = type;
  for (auto d : dims) desc.dims.d[desc.dims.nbDims++] = d;
  return desc;
}

std::array<Desc, 8> Indexer(int rows, Type act, Type cache) {
  return {Tensor(act, {2, rows, 4, 128}), Tensor(act, {2, rows, 128}),
          Tensor(act, {2, rows, 3072}), Tensor(Type::kFLOAT, {4, 3072}),
          Tensor(Type::kFLOAT, {128}), Tensor(Type::kFLOAT, {128}),
          Tensor(cache, {2, 131072, cache == Type::kINT8 ? 132 : 128}),
          Tensor(Type::kINT32, {1})};
}

std::array<Desc, 7> Attention(int rows, Type act, Type cache) {
  const Desc state =
      Tensor(cache, {2, 2, 131072, cache == Type::kINT8 ? 260 : 256});
  return {Tensor(act, {2, rows, 16, 256}), state, state,
          Tensor(Type::kINT32, {2, rows, 2048}), Tensor(Type::kINT32, {}),
          Tensor(act, {2, rows, 2, 256}), Tensor(act, {2, rows, 2, 256})};
}

TEST(DsaPluginShape, ResolvesActivationAndCacheTypesIndependently) {
  for (Type act : {Type::kFLOAT, Type::kHALF, Type::kBF16}) {
    SCOPED_TRACE(static_cast<int>(act));
    for (Type cache : {Type::kFLOAT, Type::kHALF, Type::kINT8}) {
      SCOPED_TRACE(static_cast<int>(cache));
      const int a = act == Type::kFLOAT ? 0 : act == Type::kHALF ? 1 : 2;
      const int c = cache == Type::kFLOAT ? 0 : cache == Type::kHALF ? 1 : 3;
      const Type ix_types[] = {act, act, act, Type::kFLOAT, Type::kFLOAT,
                               Type::kFLOAT, cache, Type::kINT32};
      const Type attn_types[] = {act, cache, cache, Type::kINT32,
                                 Type::kINT32, act, act};
      Type out[3];
      ASSERT_TRUE(DsaIndexerPluginOutputTypes({}, ix_types, 8, out, 2));
      EXPECT_EQ(out[0], Type::kINT32);
      EXPECT_EQ(out[1], cache);
      for (int rows : {1, 2, 128, 512, 1024}) {
        SCOPED_TRACE(rows);
        const auto ix = Indexer(rows, act, cache);
        LiteRtNvidiaDsaIndexerParams ip;
        ASSERT_TRUE(DsaIndexerPluginResolve({2048, 1e-6f, 0.25f}, ix.data(),
                                            8, &ip));
        EXPECT_EQ(ip.batch, 2);
        EXPECT_EQ(ip.rows, rows);
        EXPECT_EQ(ip.act_type, a);
        EXPECT_EQ(ip.cache_type, c);
        EXPECT_EQ(ip.index_heads, 4);
        EXPECT_EQ(ip.index_dim, 128);
        EXPECT_EQ(ip.model_dim, 3072);
        EXPECT_EQ(ip.cache_len, 131072);
        EXPECT_EQ(ip.weight_scale, 0.25f);
        const auto attn = Attention(rows, act, cache);
        for (bool write : {false, true}) {
          SCOPED_TRACE(write);
          const DsaSparseAttentionPluginParams p{0.0625f, write};
          const int n = write ? 7 : 5;
          ASSERT_TRUE(DsaSparseAttentionPluginOutputTypes(
              p, attn_types, n, out, write ? 3 : 1));
          EXPECT_EQ(out[0], act);
          if (write) {
            EXPECT_EQ(out[1], cache);
            EXPECT_EQ(out[2], cache);
          }
          LiteRtNvidiaDsaAttentionParams ap;
          ASSERT_TRUE(DsaSparseAttentionPluginResolve(p, attn.data(), n, &ap));
          EXPECT_EQ(ap.batch, 2);
          EXPECT_EQ(ap.rows, rows);
          EXPECT_EQ(ap.write, write);
          EXPECT_EQ(ap.q_heads, 16);
          EXPECT_EQ(ap.kv_heads, 2);
          EXPECT_EQ(ap.head_dim, 256);
          EXPECT_EQ(ap.cache_len, 131072);
          EXPECT_EQ(ap.topk, 2048);
          EXPECT_EQ(ap.act_type, a);
          EXPECT_EQ(ap.cache_type, c);
          EXPECT_EQ(ap.scale, 0.0625f);
        }
      }
    }
  }
}

TEST(DsaPluginShape, ReadOnlyAttentionAvoidsOnlyLosslessCacheCasts) {
  for (Type cache : {Type::kFLOAT, Type::kHALF, Type::kBF16}) {
    SCOPED_TRACE(static_cast<int>(cache));
    EXPECT_EQ(DsaSparseAttentionReadType(Type::kFLOAT, cache, cache), cache);
    EXPECT_EQ(DsaSparseAttentionReadType(Type::kHALF, cache, cache),
              Type::kHALF);
  }
  EXPECT_EQ(DsaSparseAttentionReadType(Type::kFLOAT, Type::kHALF, Type::kBF16),
            Type::kFLOAT);
  EXPECT_EQ(DsaSparseAttentionReadType(Type::kFLOAT, Type::kFLOAT, Type::kHALF),
            Type::kFLOAT);
  EXPECT_EQ(DsaSparseAttentionReadType(Type::kINT8, Type::kINT8, Type::kINT8),
            Type::kINT8);
}

TEST(DsaPluginShape, Bfloat16CachesRequireMatchingReadOnlyInputs) {
  auto in = Attention(1, Type::kFLOAT, Type::kBF16);
  Type types[] = {Type::kFLOAT, Type::kBF16, Type::kBF16, Type::kINT32,
                  Type::kINT32, Type::kFLOAT, Type::kFLOAT};
  Type out[3];
  LiteRtNvidiaDsaAttentionParams launch;
  ASSERT_TRUE(DsaSparseAttentionPluginOutputTypes({}, types, 5, out, 1));
  EXPECT_EQ(out[0], Type::kFLOAT);
  ASSERT_TRUE(DsaSparseAttentionPluginResolve({}, in.data(), 5, &launch));
  EXPECT_EQ(launch.cache_type, kLiteRtNvidiaDsaBFloat16);

  const DsaSparseAttentionPluginParams write{0.0625f, true};
  EXPECT_FALSE(DsaSparseAttentionPluginOutputTypes(write, types, 7, out, 3));
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(write, in.data(), 7, &launch));
  types[2] = Type::kHALF;
  in[2].type = Type::kHALF;
  EXPECT_FALSE(DsaSparseAttentionPluginOutputTypes({}, types, 5, out, 1));
  EXPECT_FALSE(DsaSparseAttentionPluginResolve({}, in.data(), 5, &launch));
}

TEST(DsaPluginShape, AttentionResolvesTokenMajorSingleKvHeadCaches) {
  const DsaSparseAttentionPluginParams token_major{0.0625f, false, true};
  const DsaSparseAttentionPluginParams head_major{0.0625f, false, false};
  for (Type act : {Type::kFLOAT, Type::kHALF, Type::kBF16}) {
    SCOPED_TRACE(static_cast<int>(act));
    for (Type cache : {Type::kFLOAT, Type::kHALF, Type::kBF16, Type::kINT8}) {
      SCOPED_TRACE(static_cast<int>(cache));
      const int64_t width = cache == Type::kINT8 ? 260 : 256;
      for (int64_t len : {1, 131072}) {
        SCOPED_TRACE(len);
        const Desc state = Tensor(cache, {2, len, 1, width});
        const std::array<Desc, 5> in = {
            Tensor(act, {2, 1, 16, 256}), state, state,
            Tensor(Type::kINT32, {2, 1, 2048}), Tensor(Type::kINT32, {})};
        LiteRtNvidiaDsaAttentionParams ap;
        ASSERT_TRUE(
            DsaSparseAttentionPluginResolve(token_major, in.data(), 5, &ap));
        EXPECT_EQ(ap.batch, 2);
        EXPECT_EQ(ap.rows, 1);
        EXPECT_EQ(ap.q_heads, 16);
        EXPECT_EQ(ap.kv_heads, 1);
        EXPECT_EQ(ap.head_dim, 256);
        EXPECT_EQ(ap.cache_len, len);
        EXPECT_EQ(ap.write, 0);

        if (len == 1) {
          ASSERT_TRUE(
              DsaSparseAttentionPluginResolve(head_major, in.data(), 5, &ap));
          EXPECT_EQ(ap.kv_heads, 1);
          EXPECT_EQ(ap.cache_len, 1);
        } else {
          // Head-major [B, 1, L, W] must be rejected when token-major is set.
          auto wrong_axis = in;
          wrong_axis[1] = Tensor(cache, {2, 1, len, width});
          wrong_axis[2] = wrong_axis[1];
          EXPECT_FALSE(DsaSparseAttentionPluginResolve(
              token_major, wrong_axis.data(), 5, &ap));

          // Mismatched K/V layouts must be rejected.
          auto mixed = in;
          mixed[2] = Tensor(cache, {2, 1, len, width});
          EXPECT_FALSE(
              DsaSparseAttentionPluginResolve(token_major, mixed.data(), 5, &ap));
        }

        // Multiple KV heads in dim 2 cannot pass through without a transpose.
        auto multi_head = in;
        multi_head[1] = Tensor(cache, {2, len, 2, width});
        multi_head[2] = multi_head[1];
        EXPECT_FALSE(DsaSparseAttentionPluginResolve(
            token_major, multi_head.data(), 5, &ap));
      }
    }
  }
}

TEST(DsaPluginShape, IndexerRejectsMismatchedProjectionsAndUnpaddedInt8) {
  const auto in = Indexer(128, Type::kHALF, Type::kINT8);
  LiteRtNvidiaDsaIndexerParams p;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, in.data(), 7, &p));
  auto bad = in;
  bad[0].dims.nbDims = 3;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, bad.data(), 8, &p));
  bad = in;
  bad[6].dims.d[2] = 128;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, bad.data(), 8, &p));
  bad = in;
  bad[2].type = Type::kBF16;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, bad.data(), 8, &p));
  bad = in;
  bad[3].dims.d[1] = 128;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, bad.data(), 8, &p));
  bad = in;
  bad[4].type = Type::kHALF;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, bad.data(), 8, &p));
  bad = in;
  bad[5].format = nvinfer1::TensorFormat::kCHW4;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, bad.data(), 8, &p));
  bad = in;
  bad[7].dims.d[0] = 2;
  EXPECT_FALSE(DsaIndexerPluginResolve({}, bad.data(), 8, &p));
}

TEST(DsaPluginShape, AttentionRejectsMixedCachesAndMalformedWriteInputs) {
  const auto in = Attention(2, Type::kFLOAT, Type::kHALF);
  const DsaSparseAttentionPluginParams params{0.0625f, true};
  LiteRtNvidiaDsaAttentionParams p;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, in.data(), 5, &p));
  auto bad = in;
  bad[0].dims.d[0] += int64_t{1} << 32;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, bad.data(), 7, &p));
  bad = in;
  bad[1].type = Type::kFLOAT;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, bad.data(), 7, &p));
  bad = in;
  bad[2].dims.d[2] = 64;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, bad.data(), 7, &p));
  bad = in;
  bad[3].dims.nbDims = 4;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, bad.data(), 7, &p));
  bad = in;
  bad[3].type = Type::kFLOAT;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, bad.data(), 7, &p));
  bad = in;
  bad[5].format = nvinfer1::TensorFormat::kCHW4;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, bad.data(), 7, &p));
  bad = in;
  bad[6].type = Type::kHALF;
  EXPECT_FALSE(DsaSparseAttentionPluginResolve(params, bad.data(), 7, &p));
}

}  // namespace
}  // namespace litert::nvidia
