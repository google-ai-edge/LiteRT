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

// The sparse attention plugin's descriptors, before anything reaches a
// device: the caches it takes (float ones, or INT8 ones when it has their
// scales), the workspace it asks for, and its fields through an engine, one
// built before the scales existed included.

#include "litert/vendors/nvidia/compiler/qsa_attention_plugin.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>

#include <gtest/gtest.h>
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/qsa_indexer.h"
#include "litert/vendors/nvidia/trtllm/qsa_sparse_attention.h"

namespace litert::nvidia {
namespace {

constexpr float kScale = 0.125f;
constexpr float kKeyScale = 0.01f;
constexpr float kValueScale = 0.02f;

using Descriptors = std::array<nvinfer1::DynamicPluginTensorDesc, 6>;

// A decode step of 8 query heads on 2 KV heads of 128 over 4,096 keys, the
// values as columns, with 64 selected blocks: the query, the caches (of type
// `cache`), the selection, the mask and the result.
Descriptors StepDescriptors(nvinfer1::DataType cache) {
  Descriptors d{};
  const auto set = [&d](int i, nvinfer1::DataType type,
                        const nvinfer1::Dims& dims) {
    d[i].desc.type = type;
    d[i].desc.format = nvinfer1::TensorFormat::kLINEAR;
    d[i].desc.dims = dims;
    d[i].min = d[i].opt = d[i].max = dims;
  };
  set(0, nvinfer1::DataType::kBF16, nvinfer1::Dims4{1, 8, 1, 128});
  set(1, cache, nvinfer1::Dims4{1, 2, 4096, 128});
  set(2, cache, nvinfer1::Dims4{1, 2, 128, 4096});
  set(3, nvinfer1::DataType::kINT32, nvinfer1::Dims3{1, 1, 64});
  set(4, nvinfer1::DataType::kBOOL, nvinfer1::Dims4{1, 1, 1, 4096});
  set(5, nvinfer1::DataType::kBF16, nvinfer1::Dims4{1, 1, 8, 128});
  return d;
}

nvinfer1::IPluginV3OneBuild* Build(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
}

const nvinfer1::PluginFieldCollection* Fields(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneRuntime*>(
             plugin->getCapabilityInterface(
                 nvinfer1::PluginCapabilityType::kRUNTIME))
      ->getFieldsToSerialize();
}

int32_t Field(const nvinfer1::PluginFieldCollection* fields, int i) {
  return *static_cast<const int32_t*>(fields->fields[i].data);
}

int32_t Bits(float value) {
  int32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Whether the plugin takes every tensor of the step with caches of `cache`.
bool Takes(nvinfer1::IPluginV3* plugin, nvinfer1::DataType cache) {
  Descriptors d = StepDescriptors(cache);
  for (int i = 0; i < 6; ++i) {
    if (!Build(plugin)->supportsFormatCombination(i, d.data(), 5, 1)) {
      return false;
    }
  }
  return true;
}

std::unique_ptr<nvinfer1::IPluginV3> OfFloatCaches() {
  return std::unique_ptr<nvinfer1::IPluginV3>(
      CreateQsaAttentionPlugin(kScale, /*value_columns=*/true));
}

std::unique_ptr<nvinfer1::IPluginV3> OfInt8Caches() {
  return std::unique_ptr<nvinfer1::IPluginV3>(CreateQsaAttentionPlugin(
      kScale, /*value_columns=*/true, kKeyScale, kValueScale));
}

TEST(QsaAttentionPluginTest, Int8CachesComeWithTwoPositiveFiniteScales) {
  const float bad[] = {0.0f, -0.01f, std::numeric_limits<float>::infinity(),
                       std::numeric_limits<float>::quiet_NaN()};
  for (const float scale : bad) {
    EXPECT_EQ(CreateQsaAttentionPlugin(kScale, true, scale, kValueScale),
              nullptr)
        << "k " << scale;
    EXPECT_EQ(CreateQsaAttentionPlugin(kScale, true, kKeyScale, scale), nullptr)
        << "v " << scale;
  }
  EXPECT_NE(OfInt8Caches(), nullptr);
  EXPECT_NE(OfFloatCaches(), nullptr);
}

TEST(QsaAttentionPluginTest, TakesFloatCachesOrInt8CachesWithTheirScales) {
  const auto of_floats = OfFloatCaches();
  ASSERT_NE(of_floats, nullptr);
  EXPECT_TRUE(Takes(of_floats.get(), nvinfer1::DataType::kHALF));
  EXPECT_TRUE(Takes(of_floats.get(), nvinfer1::DataType::kFLOAT));
  EXPECT_FALSE(Takes(of_floats.get(), nvinfer1::DataType::kINT8));

  const auto of_int8 = OfInt8Caches();
  ASSERT_NE(of_int8, nullptr);
  EXPECT_TRUE(Takes(of_int8.get(), nvinfer1::DataType::kINT8));
  EXPECT_FALSE(Takes(of_int8.get(), nvinfer1::DataType::kHALF));
  EXPECT_FALSE(Takes(of_int8.get(), nvinfer1::DataType::kFLOAT));
  // Both caches are of one type.
  Descriptors mixed = StepDescriptors(nvinfer1::DataType::kINT8);
  mixed[2].desc.type = nvinfer1::DataType::kHALF;
  EXPECT_FALSE(
      Build(of_int8.get())->supportsFormatCombination(2, mixed.data(), 5, 1));
  // The result has the query's type, whatever the caches'.
  const std::array<nvinfer1::DataType, 5> inputs = {
      nvinfer1::DataType::kBF16, nvinfer1::DataType::kINT8,
      nvinfer1::DataType::kINT8, nvinfer1::DataType::kINT32,
      nvinfer1::DataType::kBOOL};
  nvinfer1::DataType output = nvinfer1::DataType::kINT8;
  EXPECT_EQ(
      Build(of_int8.get())->getOutputDataTypes(&output, 1, inputs.data(), 5),
      0);
  EXPECT_EQ(output, nvinfer1::DataType::kBF16);
}

TEST(QsaAttentionPluginTest, AsksForTheWorkspaceOfItsOwnCaches) {
  LiteRtNvidiaQsaAttentionParams params = {};
  params.rows = 1;
  params.q_heads = 8;
  params.kv_heads = 2;
  params.head_dim = 128;
  params.cache_len = 4096;
  params.block_topk = 64;
  params.q_type = kLiteRtNvidiaQsaBFloat16;
  params.cache_type = kLiteRtNvidiaQsaCacheInt8;
  params.value_columns = 1;
  params.mask_type = kLiteRtNvidiaQsaMaskBool;
  params.scale = kScale;
  params.k_scale = kKeyScale;
  params.v_scale = kValueScale;
  const size_t bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&params);
  ASSERT_GT(bytes, 0u);

  const auto of_int8 = OfInt8Caches();
  ASSERT_NE(of_int8, nullptr);
  Descriptors d = StepDescriptors(nvinfer1::DataType::kINT8);
  EXPECT_EQ(Build(of_int8.get())->getWorkspaceSize(d.data(), 5, &d[5], 1),
            bytes);
  // Caches of the other kind are not its own.
  d = StepDescriptors(nvinfer1::DataType::kHALF);
  EXPECT_EQ(Build(of_int8.get())->getWorkspaceSize(d.data(), 5, &d[5], 1), 0u);
  const auto of_floats = OfFloatCaches();
  ASSERT_NE(of_floats, nullptr);
  EXPECT_GT(Build(of_floats.get())->getWorkspaceSize(d.data(), 5, &d[5], 1),
            0u);
  d = StepDescriptors(nvinfer1::DataType::kINT8);
  EXPECT_EQ(Build(of_floats.get())->getWorkspaceSize(d.data(), 5, &d[5], 1),
            0u);
}

TEST(QsaAttentionPluginTest, AnEngineKeepsTheScalesAndOneBuiltBeforeHasNone) {
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaQsaAttention", "1", ""));
  ASSERT_NE(creator, nullptr);
  const auto source = OfInt8Caches();
  ASSERT_NE(source, nullptr);
  const nvinfer1::PluginFieldCollection* fields = Fields(source.get());
  ASSERT_EQ(fields->nbFields, 8);
  EXPECT_STREQ(fields->fields[2].name, "k_scale_bits");
  EXPECT_STREQ(fields->fields[3].name, "v_scale_bits");
  EXPECT_STREQ(fields->fields[4].name, "int8_tiled");
  EXPECT_STREQ(fields->fields[5].name, "has_mask_rows");
  EXPECT_STREQ(fields->fields[6].name, "out_type");
  EXPECT_STREQ(fields->fields[7].name, "q_round_type");
  EXPECT_EQ(Field(fields, 2), Bits(kKeyScale));
  EXPECT_EQ(Field(fields, 3), Bits(kValueScale));
  EXPECT_EQ(Field(fields, 4), 0);
  EXPECT_EQ(Field(fields, 5), 0);
  EXPECT_EQ(Field(fields, 6), 0);
  EXPECT_EQ(Field(fields, 7), 0);

  const std::unique_ptr<nvinfer1::IPluginV3> copy(
      creator->createPlugin("copy", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(copy, nullptr);
  const nvinfer1::PluginFieldCollection* copied = Fields(copy.get());
  ASSERT_EQ(copied->nbFields, 8);
  for (int i = 0; i < 8; ++i) {
    EXPECT_STREQ(copied->fields[i].name, fields->fields[i].name);
    EXPECT_EQ(Field(copied, i), Field(fields, i)) << fields->fields[i].name;
  }
  EXPECT_TRUE(Takes(copy.get(), nvinfer1::DataType::kINT8));
  EXPECT_FALSE(Takes(copy.get(), nvinfer1::DataType::kHALF));

  // An engine built before the scales existed has the first two fields
  // alone: float caches, int8_tiled = 0, has_mask_rows = 0.
  const nvinfer1::PluginFieldCollection before{2, fields->fields};
  const std::unique_ptr<nvinfer1::IPluginV3> old(
      creator->createPlugin("old", &before, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(old, nullptr);
  EXPECT_EQ(Field(Fields(old.get()), 0), Bits(kScale));
  EXPECT_EQ(Field(Fields(old.get()), 1), 1);
  EXPECT_EQ(Field(Fields(old.get()), 2), 0);
  EXPECT_EQ(Field(Fields(old.get()), 3), 0);
  EXPECT_EQ(Field(Fields(old.get()), 4), 0);
  EXPECT_EQ(Field(Fields(old.get()), 5), 0);
  EXPECT_TRUE(Takes(old.get(), nvinfer1::DataType::kHALF));
  EXPECT_FALSE(Takes(old.get(), nvinfer1::DataType::kINT8));

  // An INT8 tiled plugin (values as rows) serializes int8_tiled = 1 (fast) or
  // 2 (high-precision) and asks for the tiled workspace; an older 4-field
  // serialization without int8_tiled deserializes as 0 and keeps the non-tiled
  // workspace.
  const std::unique_ptr<nvinfer1::IPluginV3> tiled_fast(
      CreateQsaAttentionPlugin(kScale, /*value_columns=*/false, kKeyScale,
                               kValueScale, /*int8_tiled=*/1));
  ASSERT_NE(tiled_fast, nullptr);
  const nvinfer1::PluginFieldCollection* tiled_fast_fields =
      Fields(tiled_fast.get());
  ASSERT_EQ(tiled_fast_fields->nbFields, 8);
  EXPECT_EQ(Field(tiled_fast_fields, 1), 0);
  EXPECT_EQ(Field(tiled_fast_fields, 4), 1);
  EXPECT_EQ(Field(tiled_fast_fields, 5), 0);
  EXPECT_EQ(Field(tiled_fast_fields, 6), 0);
  EXPECT_EQ(Field(tiled_fast_fields, 7), 0);

  const std::unique_ptr<nvinfer1::IPluginV3> tiled_fast_copy(
      creator->createPlugin("tiled_fast_copy", tiled_fast_fields,
                            nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(tiled_fast_copy, nullptr);
  EXPECT_EQ(Field(Fields(tiled_fast_copy.get()), 4), 1);

  const std::unique_ptr<nvinfer1::IPluginV3> tiled_high(
      CreateQsaAttentionPlugin(kScale, /*value_columns=*/false, kKeyScale,
                               kValueScale, /*int8_tiled=*/2));
  ASSERT_NE(tiled_high, nullptr);
  const nvinfer1::PluginFieldCollection* tiled_high_fields =
      Fields(tiled_high.get());
  ASSERT_EQ(tiled_high_fields->nbFields, 8);
  EXPECT_EQ(Field(tiled_high_fields, 1), 0);
  EXPECT_EQ(Field(tiled_high_fields, 4), 2);
  EXPECT_EQ(Field(tiled_high_fields, 5), 0);

  const std::unique_ptr<nvinfer1::IPluginV3> tiled_high_copy(
      creator->createPlugin("tiled_high_copy", tiled_high_fields,
                            nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(tiled_high_copy, nullptr);
  EXPECT_EQ(Field(Fields(tiled_high_copy.get()), 4), 2);

  // Any non-zero mode other than 1 normalizes to 2; column-major values always
  // serialize 0.
  const std::unique_ptr<nvinfer1::IPluginV3> tiled_other(
      CreateQsaAttentionPlugin(kScale, /*value_columns=*/false, kKeyScale,
                               kValueScale, /*int8_tiled=*/3));
  ASSERT_NE(tiled_other, nullptr);
  EXPECT_EQ(Field(Fields(tiled_other.get()), 4), 2);
  const std::unique_ptr<nvinfer1::IPluginV3> cols_mode(CreateQsaAttentionPlugin(
      kScale, /*value_columns=*/true, kKeyScale, kValueScale,
      /*int8_tiled=*/2));
  ASSERT_NE(cols_mode, nullptr);
  EXPECT_EQ(Field(Fields(cols_mode.get()), 4), 0);

  const nvinfer1::PluginFieldCollection before_tiled{4,
                                                     tiled_fast_fields->fields};
  const std::unique_ptr<nvinfer1::IPluginV3> legacy_int8(creator->createPlugin(
      "legacy_int8", &before_tiled, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(legacy_int8, nullptr);
  EXPECT_EQ(Field(Fields(legacy_int8.get()), 1), 0);
  EXPECT_EQ(Field(Fields(legacy_int8.get()), 4), 0);

  // Multi-row descriptors over 32,768 keys with 512 selected blocks: tiled
  // modes (1 and 2) share the same workspace size, distinct from legacy (0).
  Descriptors multi{};
  const auto set = [&multi](int i, nvinfer1::DataType type,
                            const nvinfer1::Dims& dims) {
    multi[i].desc.type = type;
    multi[i].desc.format = nvinfer1::TensorFormat::kLINEAR;
    multi[i].desc.dims = dims;
    multi[i].min = multi[i].opt = multi[i].max = dims;
  };
  set(0, nvinfer1::DataType::kBF16, nvinfer1::Dims4{1, 16, 1024, 256});
  set(1, nvinfer1::DataType::kINT8, nvinfer1::Dims4{1, 2, 32768, 256});
  set(2, nvinfer1::DataType::kINT8, nvinfer1::Dims4{1, 2, 32768, 256});
  set(3, nvinfer1::DataType::kINT32, nvinfer1::Dims3{1, 1024, 512});
  set(4, nvinfer1::DataType::kBOOL, nvinfer1::Dims4{1, 1, 1024, 32768});
  set(5, nvinfer1::DataType::kBF16, nvinfer1::Dims4{1, 1024, 16, 256});

  LiteRtNvidiaQsaAttentionParams p = {};
  p.rows = 1024;
  p.q_heads = 16;
  p.kv_heads = 2;
  p.head_dim = 256;
  p.cache_len = 32768;
  p.block_topk = 512;
  p.q_type = kLiteRtNvidiaQsaBFloat16;
  p.cache_type = kLiteRtNvidiaQsaCacheInt8;
  p.value_columns = 0;
  p.mask_type = kLiteRtNvidiaQsaMaskBool;
  p.scale = kScale;
  p.k_scale = kKeyScale;
  p.v_scale = kValueScale;
  p.int8_tiled = 0;
  const size_t legacy_ws = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
  p.int8_tiled = 1;
  const size_t tiled_ws = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
  p.int8_tiled = 2;
  EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), tiled_ws);
  ASSERT_NE(tiled_ws, legacy_ws);
  EXPECT_EQ(Build(tiled_fast_copy.get())
                ->getWorkspaceSize(multi.data(), 5, &multi[5], 1),
            tiled_ws);
  EXPECT_EQ(Build(tiled_high_copy.get())
                ->getWorkspaceSize(multi.data(), 5, &multi[5], 1),
            tiled_ws);
  EXPECT_EQ(
      Build(legacy_int8.get())->getWorkspaceSize(multi.data(), 5, &multi[5], 1),
      legacy_ws);
}

TEST(QsaAttentionPluginTest, MaskRowsPluginAndOptionalTrailingInputCompat) {
  // MaskRows plugin: 1 BOOL/FP32 input -> 1 INT32 output, 0 fields, 0 ws.
  auto* mr_creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaQsaMaskRows", "1", ""));
  ASSERT_NE(mr_creator, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> mr(CreateQsaMaskRowsPlugin());
  ASSERT_NE(mr, nullptr);
  EXPECT_EQ(Fields(mr.get())->nbFields, 0);
  std::array<nvinfer1::DynamicPluginTensorDesc, 2> mr_desc{};
  mr_desc[0].desc.type = nvinfer1::DataType::kBOOL;
  mr_desc[0].desc.format = nvinfer1::TensorFormat::kLINEAR;
  mr_desc[0].desc.dims = nvinfer1::Dims4{1, 1, 64, 4096};
  mr_desc[0].min = mr_desc[0].opt = mr_desc[0].max = mr_desc[0].desc.dims;
  mr_desc[1].desc.type = nvinfer1::DataType::kINT32;
  mr_desc[1].desc.format = nvinfer1::TensorFormat::kLINEAR;
  mr_desc[1].desc.dims = nvinfer1::Dims3{1, 64, 4};
  mr_desc[1].min = mr_desc[1].opt = mr_desc[1].max = mr_desc[1].desc.dims;
  EXPECT_TRUE(
      Build(mr.get())->supportsFormatCombination(0, mr_desc.data(), 1, 1));
  EXPECT_TRUE(
      Build(mr.get())->supportsFormatCombination(1, mr_desc.data(), 1, 1));
  EXPECT_EQ(Build(mr.get())->getWorkspaceSize(&mr_desc[0], 1, &mr_desc[1], 1),
            0u);
  nvinfer1::DataType mr_out = nvinfer1::DataType::kFLOAT;
  const nvinfer1::DataType mr_in = nvinfer1::DataType::kBOOL;
  EXPECT_EQ(Build(mr.get())->getOutputDataTypes(&mr_out, 1, &mr_in, 1), 0);
  EXPECT_EQ(mr_out, nvinfer1::DataType::kINT32);

  // QsaAttention with has_mask_rows=true takes 6 inputs (5 + INT32 mask_rows)
  // and rejects 5 inputs; an older 5-field blob deserializes with 5 inputs.
  auto* att_creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaQsaAttention", "1", ""));
  ASSERT_NE(att_creator, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> att_mr(CreateQsaAttentionPlugin(
      kScale, /*value_columns=*/true, 0.0f, 0.0f, 0, /*has_mask_rows=*/true));
  ASSERT_NE(att_mr, nullptr);
  const nvinfer1::PluginFieldCollection* att_fields = Fields(att_mr.get());
  ASSERT_EQ(att_fields->nbFields, 8);
  EXPECT_EQ(Field(att_fields, 5), 1);
  const std::unique_ptr<nvinfer1::IPluginV3> att_mr_copy(
      att_creator->createPlugin("att_mr_copy", att_fields,
                                nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(att_mr_copy, nullptr);
  EXPECT_EQ(Field(Fields(att_mr_copy.get()), 5), 1);
  Descriptors base = StepDescriptors(nvinfer1::DataType::kHALF);
  std::array<nvinfer1::DynamicPluginTensorDesc, 7> ext{};
  for (int i = 0; i < 5; ++i) ext[i] = base[i];
  ext[5] = mr_desc[1];
  ext[6] = base[5];
  for (int i = 0; i < 7; ++i) {
    EXPECT_TRUE(Build(att_mr_copy.get())
                    ->supportsFormatCombination(i, ext.data(), 6, 1))
        << i;
  }
  EXPECT_FALSE(Build(att_mr_copy.get())
                   ->supportsFormatCombination(0, base.data(), 5, 1));
  const nvinfer1::PluginFieldCollection legacy5{5, att_fields->fields};
  const std::unique_ptr<nvinfer1::IPluginV3> att_legacy(
      att_creator->createPlugin("att_legacy", &legacy5,
                                nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(att_legacy, nullptr);
  EXPECT_EQ(Field(Fields(att_legacy.get()), 5), 0);
  EXPECT_TRUE(Takes(att_legacy.get(), nvinfer1::DataType::kHALF));

  // QsaIndexer with has_mask_rows=true serializes 4 fields and takes 10 inputs;
  // an older 3-field blob deserializes with has_mask_rows=0 (9 inputs).
  auto* idx_creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaQsaIndexer", "1", ""));
  ASSERT_NE(idx_creator, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> idx_mr(
      CreateQsaIndexerPlugin(64, 1e-6f, kScale, /*has_mask_rows=*/true));
  ASSERT_NE(idx_mr, nullptr);
  const nvinfer1::PluginFieldCollection* idx_fields = Fields(idx_mr.get());
  ASSERT_EQ(idx_fields->nbFields, 4);
  EXPECT_STREQ(idx_fields->fields[3].name, "has_mask_rows");
  EXPECT_EQ(Field(idx_fields, 3), 1);
  const nvinfer1::PluginFieldCollection legacy3{3, idx_fields->fields};
  const std::unique_ptr<nvinfer1::IPluginV3> idx_legacy(
      idx_creator->createPlugin("idx_legacy", &legacy3,
                                nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(idx_legacy, nullptr);
  EXPECT_EQ(Field(Fields(idx_legacy.get()), 3), 0);
}

TEST(QsaAttentionPluginTest, OutTypeAndQueryRoundingNegotiationAndCompat) {
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaQsaAttention", "1", ""));
  ASSERT_NE(creator, nullptr);

  // Invalid out_type or q_round_type codes are rejected.
  EXPECT_EQ(CreateQsaAttentionPlugin(kScale, false, kKeyScale, kValueScale, 2,
                                     false, /*out_type=*/4, 0),
            nullptr);
  EXPECT_EQ(CreateQsaAttentionPlugin(kScale, false, kKeyScale, kValueScale, 2,
                                     false, /*out_type=*/0,
                                     /*q_round_type=*/-1),
            nullptr);

  // Folded BF16 -> FP16 cast: requires BF16 query, emits FP16 output,
  // round-trips through serialization, and keeps workspace size unchanged.
  const std::unique_ptr<nvinfer1::IPluginV3> folded_fp16(
      CreateQsaAttentionPlugin(kScale, /*value_columns=*/false, kKeyScale,
                               kValueScale, /*int8_tiled=*/2,
                               /*has_mask_rows=*/false,
                               kLiteRtNvidiaQsaTypeFloat16,
                               kLiteRtNvidiaQsaTypeFloat16));
  ASSERT_NE(folded_fp16, nullptr);
  const nvinfer1::PluginFieldCollection* fields = Fields(folded_fp16.get());
  ASSERT_EQ(fields->nbFields, 8);
  EXPECT_EQ(Field(fields, 6), kLiteRtNvidiaQsaTypeFloat16);
  EXPECT_EQ(Field(fields, 7), kLiteRtNvidiaQsaTypeFloat16);

  const std::unique_ptr<nvinfer1::IPluginV3> copy(
      creator->createPlugin("copy", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(copy, nullptr);
  EXPECT_EQ(Field(Fields(copy.get()), 6), kLiteRtNvidiaQsaTypeFloat16);
  EXPECT_EQ(Field(Fields(copy.get()), 7), kLiteRtNvidiaQsaTypeFloat16);

  const std::array<nvinfer1::DataType, 5> in_types = {
      nvinfer1::DataType::kBF16, nvinfer1::DataType::kINT8,
      nvinfer1::DataType::kINT8, nvinfer1::DataType::kINT32,
      nvinfer1::DataType::kBOOL};
  nvinfer1::DataType out_type = nvinfer1::DataType::kFLOAT;
  EXPECT_EQ(
      Build(copy.get())->getOutputDataTypes(&out_type, 1, in_types.data(), 5),
      0);
  EXPECT_EQ(out_type, nvinfer1::DataType::kHALF);

  Descriptors d = StepDescriptors(nvinfer1::DataType::kINT8);
  d[0].desc.type = nvinfer1::DataType::kBF16;
  d[5].desc.type = nvinfer1::DataType::kHALF;
  for (int i = 0; i < 6; ++i) {
    EXPECT_TRUE(Build(copy.get())->supportsFormatCombination(i, d.data(), 5, 1))
        << i;
  }
  // Rejects non-BF16 query when q_round_type is set (prevents TRT from
  // inserting a cast before the plugin) and rejects non-FP16 output.
  d[0].desc.type = nvinfer1::DataType::kHALF;
  EXPECT_FALSE(Build(copy.get())->supportsFormatCombination(0, d.data(), 5, 1));
  d[0].desc.type = nvinfer1::DataType::kBF16;
  d[5].desc.type = nvinfer1::DataType::kBF16;
  EXPECT_FALSE(Build(copy.get())->supportsFormatCombination(5, d.data(), 5, 1));

  // Explicit out_type with q_round_type == 0 accepts any activation query type.
  const std::unique_ptr<nvinfer1::IPluginV3> out_fp32_only(
      CreateQsaAttentionPlugin(kScale, /*value_columns=*/false, kKeyScale,
                               kValueScale, /*int8_tiled=*/2,
                               /*has_mask_rows=*/false,
                               kLiteRtNvidiaQsaTypeFloat32,
                               kLiteRtNvidiaQsaTypeDefault));
  ASSERT_NE(out_fp32_only, nullptr);
  d[5].desc.type = nvinfer1::DataType::kFLOAT;
  for (nvinfer1::DataType qt :
       {nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kHALF,
        nvinfer1::DataType::kBF16}) {
    d[0].desc.type = qt;
    EXPECT_TRUE(Build(out_fp32_only.get())
                    ->supportsFormatCombination(0, d.data(), 5, 1));
    EXPECT_TRUE(Build(out_fp32_only.get())
                    ->supportsFormatCombination(5, d.data(), 5, 1));
  }
  d[5].desc.type = nvinfer1::DataType::kHALF;
  EXPECT_FALSE(
      Build(out_fp32_only.get())->supportsFormatCombination(5, d.data(), 5, 1));

  // Legacy 6-field engine blob deserializes with out_type=0, q_round_type=0
  // (output follows q's type).
  const nvinfer1::PluginFieldCollection legacy6{6, fields->fields};
  const std::unique_ptr<nvinfer1::IPluginV3> legacy(creator->createPlugin(
      "legacy6", &legacy6, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(legacy, nullptr);
  EXPECT_EQ(Field(Fields(legacy.get()), 6), 0);
  EXPECT_EQ(Field(Fields(legacy.get()), 7), 0);
  EXPECT_EQ(
      Build(legacy.get())->getOutputDataTypes(&out_type, 1, in_types.data(), 5),
      0);
  EXPECT_EQ(out_type, nvinfer1::DataType::kBF16);
}

}  // namespace
}  // namespace litert::nvidia
