/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/backends/ml_drift/ml_drift_tuning_config.h"

#include <cstddef>
#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::tensor {
namespace {

using ::testing::Optional;

KernelTuningKey ValidFcKey(uint32_t spatial = 64) {
  return KernelTuningKey::ForFullyConnected(spatial, 128, 128, 4, 2, 32, 1);
}

KernelTuningKey ValidPrefillKey() {
  return KernelTuningKey::ForSdpaPrefill(64, 64, 8, 2, 128, 2, 1);
}

KernelTuningKey ValidDecodeKey() {
  return KernelTuningKey::ForSdpaDecode(512, 8, 2, 128, 2, 1);
}

KernelTuningKey ValidMoeKey() {
  return KernelTuningKey::ForGroupedMoe(1, 8, 512, 1024, 2, 4, 2, 32, 1);
}

TEST(KernelTuningConfigTest, RejectsOutOfRangeEnumsAndWrongSchema) {
  KernelTuningTable table;
  const KernelTuningKey fc_key = ValidFcKey();
  EXPECT_FALSE(table.Insert(
      fc_key,
      KernelTuningConfig{.fc_variant = static_cast<FcKernelVariant>(99)}));
  EXPECT_FALSE(table.Insert(
      fc_key,
      KernelTuningConfig{.fc_tiled_preset = static_cast<FcTiledPreset>(99)}));
  EXPECT_FALSE(table.Insert(
      ValidPrefillKey(),
      KernelTuningConfig{
          .sdpa_prefill_family = static_cast<SdpaPrefillFamily>(99)}));
  EXPECT_FALSE(table.Insert(
      ValidDecodeKey(),
      KernelTuningConfig{
          .sdpa_decode_family = static_cast<SdpaDecodeFamily>(99)}));
  EXPECT_FALSE(table.Insert(
      ValidMoeKey(),
      KernelTuningConfig{.moe_mode = static_cast<MoeKernelMode>(99)}));

  KernelTuningKey bad_schema = fc_key;
  bad_schema.kernel_schema_version = kKernelTuningSchemaVersion + 1;
  EXPECT_FALSE(table.Insert(bad_schema, KernelTuningConfig{}));
  EXPECT_FALSE(table.Insert(KernelTuningKey{}, KernelTuningConfig{}));
}

TEST(KernelTuningConfigTest, RejectsInvalidKeys) {
  EXPECT_FALSE(KernelTuningKey{}.IsValid());
  KernelTuningKey bad_kind = ValidFcKey();
  bad_kind.op_kind = static_cast<KernelTuningOpKind>(99);
  EXPECT_FALSE(bad_kind.IsValid());

  // FullyConnected: dim0/dim1/dim2 > 0, dim3/dim4 == 0.
  EXPECT_TRUE(ValidFcKey().IsValid());
  for (uint32_t KernelTuningKey::*req :
       {&KernelTuningKey::dim0, &KernelTuningKey::dim1,
        &KernelTuningKey::dim2}) {
    KernelTuningKey k = ValidFcKey();
    k.*req = 0;
    EXPECT_FALSE(k.IsValid());
  }
  for (uint32_t KernelTuningKey::*unused :
       {&KernelTuningKey::dim3, &KernelTuningKey::dim4}) {
    KernelTuningKey k = ValidFcKey();
    k.*unused = 1;
    EXPECT_FALSE(k.IsValid());
  }

  // SDPA prefill: block_size == 0, equal dtypes, dim0..dim4 > 0.
  EXPECT_TRUE(ValidPrefillKey().IsValid());
  {
    KernelTuningKey k = ValidPrefillKey();
    k.block_size = 32;
    EXPECT_FALSE(k.IsValid());
  }
  {
    KernelTuningKey k = ValidPrefillKey();
    k.activation_dtype = 7;
    EXPECT_FALSE(k.IsValid());
  }
  {
    KernelTuningKey k = ValidPrefillKey();
    k.dim0 = 0;
    EXPECT_FALSE(k.IsValid());
  }

  // SDPA decode: block_size == 0, equal dtypes, dim0 == 0, dim1..dim4 > 0.
  EXPECT_TRUE(ValidDecodeKey().IsValid());
  {
    KernelTuningKey k = ValidDecodeKey();
    k.dim0 = 1;
    EXPECT_FALSE(k.IsValid());
  }
  {
    KernelTuningKey k = ValidDecodeKey();
    k.block_size = 32;
    EXPECT_FALSE(k.IsValid());
  }
  {
    KernelTuningKey k = ValidDecodeKey();
    k.activation_dtype = 7;
    EXPECT_FALSE(k.IsValid());
  }

  // GroupedMoE: dim0..dim4 > 0.
  EXPECT_TRUE(ValidMoeKey().IsValid());
  KernelTuningKey bad_moe = ValidMoeKey();
  bad_moe.dim4 = 0;
  EXPECT_FALSE(bad_moe.IsValid());
}

TEST(KernelTuningConfigTest, RejectsCrossOpAndContradictoryFields) {
  const KernelTuningKey fc_key = ValidFcKey();
  const KernelTuningKey pre_key = ValidPrefillKey();
  const KernelTuningKey dec_key = ValidDecodeKey();
  const KernelTuningKey moe_key = ValidMoeKey();
  KernelTuningTable table;

  // Cross-op FC fields on non-FC ops.
  for (const KernelTuningKey& k : {pre_key, dec_key, moe_key}) {
    EXPECT_FALSE(
        table.Insert(k, KernelTuningConfig{.fc_variant = FcKernelVariant::kHoisted}));
    EXPECT_FALSE(
        table.Insert(k, KernelTuningConfig{.fc_tiled_preset = FcTiledPreset::k64x64}));
  }
  // Cross-op SDPA prefill fields on non-prefill ops.
  for (const KernelTuningKey& k : {fc_key, dec_key, moe_key}) {
    EXPECT_FALSE(table.Insert(
        k, KernelTuningConfig{.sdpa_prefill_family = SdpaPrefillFamily::kGemm}));
    EXPECT_FALSE(table.Insert(k, KernelTuningConfig{.sdpa_flash_threads = 128}));
    EXPECT_FALSE(
        table.Insert(k, KernelTuningConfig{.sdpa_flash_threads_per_row = 8}));
    EXPECT_FALSE(table.Insert(k, KernelTuningConfig{.sdpa_flash_key_block = 8}));
    EXPECT_FALSE(
        table.Insert(k, KernelTuningConfig{.sdpa_flash_q_per_thread = 1}));
  }
  // Cross-op decode and MoE fields on FC.
  EXPECT_FALSE(
      table.Insert(fc_key, KernelTuningConfig{.sdpa_decode_splits = 8}));
  EXPECT_FALSE(table.Insert(
      fc_key, KernelTuningConfig{.sdpa_decode_family = SdpaDecodeFamily::kD128}));
  EXPECT_FALSE(table.Insert(fc_key, KernelTuningConfig{.sdpa_decode_heads = 2}));
  EXPECT_FALSE(
      table.Insert(fc_key, KernelTuningConfig{.moe_mode = MoeKernelMode::kMpp}));
  EXPECT_FALSE(table.Insert(fc_key, KernelTuningConfig{.moe_wg_size = 64}));

  // Contradictory intra-op combinations.
  EXPECT_FALSE(table.Insert(
      fc_key, KernelTuningConfig{.fc_variant = FcKernelVariant::kDefault,
                                 .fc_tiled_preset = FcTiledPreset::k64x64}));
  EXPECT_FALSE(table.Insert(
      fc_key, KernelTuningConfig{.fc_variant = FcKernelVariant::kHoisted,
                                 .fc_tiled_preset = FcTiledPreset::k128x64}));
  EXPECT_TRUE(table.Insert(
      fc_key, KernelTuningConfig{.fc_variant = FcKernelVariant::kAuto,
                                 .fc_tiled_preset = FcTiledPreset::k64x64}));
  EXPECT_FALSE(table.Insert(
      pre_key, KernelTuningConfig{.sdpa_prefill_family = SdpaPrefillFamily::kGemm,
                                  .sdpa_flash_threads = 128,
                                  .sdpa_flash_threads_per_row = 8,
                                  .sdpa_flash_key_block = 8,
                                  .sdpa_flash_q_per_thread = 1}));
  EXPECT_FALSE(table.Insert(
      pre_key, KernelTuningConfig{.sdpa_prefill_family = SdpaPrefillFamily::kFlash2,
                                  .sdpa_flash_threads = 128,
                                  .sdpa_flash_threads_per_row = 8,
                                  .sdpa_flash_key_block = 8,
                                  .sdpa_flash_q_per_thread = 1}));
  EXPECT_FALSE(table.Insert(
      dec_key, KernelTuningConfig{.sdpa_decode_family = SdpaDecodeFamily::kGeneric,
                                  .sdpa_decode_splits = 4}));
  EXPECT_FALSE(table.Insert(
      dec_key, KernelTuningConfig{.sdpa_decode_family = SdpaDecodeFamily::kGeneric,
                                  .sdpa_decode_heads = 2}));
  EXPECT_TRUE(table.Insert(
      dec_key, KernelTuningConfig{.sdpa_decode_family = SdpaDecodeFamily::kGeneric}));
}

TEST(KernelTuningConfigTest, ValidatesNumericBoundsAndDivisibility) {
  const KernelTuningKey pre_key = ValidPrefillKey();
  const KernelTuningKey dec_key = ValidDecodeKey();
  const KernelTuningKey moe_key = ValidMoeKey();
  KernelTuningTable table;

  // SDPA flash partial params, bounds, and divisibility.
  EXPECT_FALSE(table.Insert(pre_key, KernelTuningConfig{.sdpa_flash_threads = 128}));
  EXPECT_FALSE(
      table.Insert(pre_key, KernelTuningConfig{.sdpa_flash_threads_per_row = 8}));
  EXPECT_FALSE(
      table.Insert(pre_key, KernelTuningConfig{.sdpa_flash_key_block = 8}));
  EXPECT_FALSE(
      table.Insert(pre_key, KernelTuningConfig{.sdpa_flash_q_per_thread = 1}));
  EXPECT_FALSE(table.Insert(pre_key, KernelTuningConfig{
                                         .sdpa_flash_threads = 1025,
                                         .sdpa_flash_threads_per_row = 1,
                                         .sdpa_flash_key_block = 8,
                                         .sdpa_flash_q_per_thread = 1}));
  EXPECT_FALSE(table.Insert(pre_key, KernelTuningConfig{
                                         .sdpa_flash_threads = 128,
                                         .sdpa_flash_threads_per_row = 1025,
                                         .sdpa_flash_key_block = 8,
                                         .sdpa_flash_q_per_thread = 1}));
  EXPECT_FALSE(table.Insert(pre_key, KernelTuningConfig{
                                         .sdpa_flash_threads = 128,
                                         .sdpa_flash_threads_per_row = 8,
                                         .sdpa_flash_key_block = 257,
                                         .sdpa_flash_q_per_thread = 1}));
  EXPECT_FALSE(table.Insert(pre_key, KernelTuningConfig{
                                         .sdpa_flash_threads = 128,
                                         .sdpa_flash_threads_per_row = 8,
                                         .sdpa_flash_key_block = 8,
                                         .sdpa_flash_q_per_thread = 5}));
  // threads not divisible by tpr.
  EXPECT_FALSE(table.Insert(pre_key, KernelTuningConfig{
                                         .sdpa_flash_threads = 128,
                                         .sdpa_flash_threads_per_row = 6,
                                         .sdpa_flash_key_block = 6,
                                         .sdpa_flash_q_per_thread = 1}));
  // Neither total_scores % tpr == 0 nor tpr % total_scores == 0.
  EXPECT_FALSE(table.Insert(pre_key, KernelTuningConfig{
                                         .sdpa_flash_threads = 120,
                                         .sdpa_flash_threads_per_row = 12,
                                         .sdpa_flash_key_block = 8,
                                         .sdpa_flash_q_per_thread = 1}));
  // q_per_thread == 0 defaults to 1; tpr divisible by total_scores is valid.
  EXPECT_TRUE(table.Insert(pre_key, KernelTuningConfig{
                                        .sdpa_flash_threads = 128,
                                        .sdpa_flash_threads_per_row = 16,
                                        .sdpa_flash_key_block = 8,
                                        .sdpa_flash_q_per_thread = 0}));

  // SDPA decode and GroupedMoE bounds.
  EXPECT_TRUE(table.Insert(dec_key, KernelTuningConfig{.sdpa_decode_splits = 256,
                                                       .sdpa_decode_heads = 8}));
  EXPECT_FALSE(
      table.Insert(dec_key, KernelTuningConfig{.sdpa_decode_splits = 257}));
  EXPECT_FALSE(
      table.Insert(dec_key, KernelTuningConfig{.sdpa_decode_heads = 9}));
  EXPECT_TRUE(table.Insert(moe_key, KernelTuningConfig{.moe_wg_size = 1024}));
  EXPECT_FALSE(table.Insert(moe_key, KernelTuningConfig{.moe_wg_size = 1025}));
}

TEST(KernelTuningConfigTest, EnforcesMaxEntriesAndAllowsOverwrite) {
  KernelTuningTable table;
  for (size_t i = 0; i < KernelTuningTable::kMaxEntries; ++i) {
    ASSERT_TRUE(table.Insert(ValidFcKey(static_cast<uint32_t>(i + 1)),
                             KernelTuningConfig{}));
  }
  EXPECT_EQ(table.size(), KernelTuningTable::kMaxEntries);
  EXPECT_FALSE(table.Insert(
      ValidFcKey(static_cast<uint32_t>(KernelTuningTable::kMaxEntries + 1)),
      KernelTuningConfig{}));
  const KernelTuningConfig updated{.fc_variant = FcKernelVariant::kHoisted};
  EXPECT_TRUE(table.Insert(ValidFcKey(1), updated));
  EXPECT_EQ(table.size(), KernelTuningTable::kMaxEntries);
  EXPECT_THAT(table.Lookup(ValidFcKey(1)), Optional(updated));
}

}  // namespace
}  // namespace litert::tensor
