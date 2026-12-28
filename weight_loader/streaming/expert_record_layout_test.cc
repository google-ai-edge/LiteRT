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

#include "weight_loader/streaming/expert_record_layout.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"

namespace weight_loader::streaming {
namespace {

using ::testing::HasSubstr;

// E = 16, F = 64, L = 32, 2 bits: 512 bytes per packed matrix.
ExpertRecordLayout SmallLayout(uint32_t alignment = 4096) {
  return ExpertRecordLayout::Canonical(16, 64, 32, 2, 1.5f, alignment);
}

LiteRtStatus Validate(const ExpertRecordLayout& layout, uint64_t bank_length,
                      std::string* error = nullptr) {
  std::string local;
  return ValidateExpertRecordLayout(layout, bank_length,
                                    error == nullptr ? &local : error);
}

TEST(ExpertRecordLayoutTest, CanonicalOffsets) {
  const ExpertRecordLayout layout = SmallLayout();
  EXPECT_EQ(layout.num_experts, 16);
  EXPECT_EQ(layout.ffw_dim, 64);
  EXPECT_EQ(layout.latent_dim, 32);
  EXPECT_EQ(layout.weight_bits, 2);
  EXPECT_EQ(layout.weight_zero_point_offset, 1.5f);
  // F * L * 2 / 8 = 512 bytes of codes per matrix, 2 bytes per scale.
  EXPECT_EQ(layout.gate_packed_bytes(), 512);
  EXPECT_EQ(layout.down_packed_bytes(), 512);
  EXPECT_EQ(layout.gate_scale_bytes(), 128);
  EXPECT_EQ(layout.down_scale_bytes(), 64);
  EXPECT_EQ(layout.gate_row_bytes(), 8);   // L = 32 columns
  EXPECT_EQ(layout.down_row_bytes(), 16);  // F = 64 columns
  // gate_packed, down_packed, gate_scale, down_scale, with no gaps.
  EXPECT_EQ(layout.gate_packed_offset, 0);
  EXPECT_EQ(layout.down_packed_offset, 512);
  EXPECT_EQ(layout.gate_scale_offset, 1024);
  EXPECT_EQ(layout.down_scale_offset, 1152);
  EXPECT_EQ(layout.payload_bytes(), 1216);
  EXPECT_EQ(layout.record_alignment, 4096);
  EXPECT_EQ(layout.record_stride, 4096);
  EXPECT_EQ(layout.bank_bytes(), 16u * 4096u);
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusOk);
  EXPECT_EQ(Validate(layout, 16 * 4096), kLiteRtStatusOk);

  // 4 bits, and a payload larger than one alignment unit: the stride rounds
  // up to the next multiple.
  const ExpertRecordLayout int4 =
      ExpertRecordLayout::Canonical(8, 128, 64, 4, 8.0f);
  EXPECT_EQ(int4.gate_packed_bytes(), 4096);
  EXPECT_EQ(int4.down_packed_offset, 4096);
  EXPECT_EQ(int4.gate_scale_offset, 8192);
  EXPECT_EQ(int4.down_scale_offset, 8192 + 256);
  EXPECT_EQ(int4.payload_bytes(), 8192 + 256 + 128);
  EXPECT_EQ(int4.record_stride, 3 * 4096);
  EXPECT_EQ(int4.gate_row_bytes(), 32);
  EXPECT_EQ(int4.down_row_bytes(), 64);
  EXPECT_EQ(Validate(int4, 0), kLiteRtStatusOk);
}

TEST(ExpertRecordLayoutTest, DefaultZeroPointOffsets) {
  EXPECT_EQ(DefaultWeightZeroPointOffset(2), 1.5f);
  EXPECT_EQ(DefaultWeightZeroPointOffset(4), 8.0f);
}

TEST(ExpertRecordLayoutTest, RejectsOverlap) {
  std::string error;
  ExpertRecordLayout layout = SmallLayout();
  layout.down_packed_offset = 511;  // One byte into gate_packed.
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("overlaps"));

  layout = SmallLayout();
  layout.down_scale_offset = layout.gate_scale_offset + 127;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("overlaps"));

  // Two fields at the same offset.
  layout = SmallLayout();
  layout.gate_scale_offset = layout.down_scale_offset;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("overlaps"));

  // Fields that touch do not overlap, in any order.
  layout = SmallLayout();
  layout.down_scale_offset = 0;
  layout.gate_scale_offset = 64;
  layout.down_packed_offset = 192;
  layout.gate_packed_offset = 704;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusOk) << error;
}

TEST(ExpertRecordLayoutTest, RejectsFieldOutsideRecord) {
  std::string error;
  ExpertRecordLayout layout = SmallLayout();
  layout.down_scale_offset = 4096 - 63;  // 64 bytes: one too many.
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("down_scale"));
  layout.down_scale_offset = 4096 - 64;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusOk) << error;
  // An offset near 2^32 must not wrap around.
  layout.down_scale_offset = std::numeric_limits<uint32_t>::max() - 8;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
}

TEST(ExpertRecordLayoutTest, RejectsMisalignedStride) {
  std::string error;
  ExpertRecordLayout layout = SmallLayout();
  layout.record_stride = 4097;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("record_stride"));
  layout.record_stride = 2048;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout.record_stride = 0;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  // A multiple of 4096 that is not a multiple of the record alignment.
  layout = SmallLayout(16384);
  EXPECT_EQ(layout.record_stride, 16384);
  layout.record_stride = 16384 + 4096;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout.record_stride = 2 * 16384;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusOk);
}

TEST(ExpertRecordLayoutTest, RejectsWrongBankLength) {
  std::string error;
  const ExpertRecordLayout layout = SmallLayout();
  EXPECT_EQ(Validate(layout, 16 * 4096 - 1, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("65536"));
  EXPECT_EQ(Validate(layout, 16 * 4096 + 4096),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Validate(layout, 15 * 4096), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Validate(layout, 1), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Validate(layout, 16 * 4096), kLiteRtStatusOk);
  // 0 skips the check.
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusOk);
}

TEST(ExpertRecordLayoutTest, AcceptsPowerOfTwoAlignments) {
  for (const uint32_t alignment :
       {4096u, 8192u, 16384u, 32768u, 65536u, 1u << 20, 1u << 31}) {
    SCOPED_TRACE(alignment);
    EXPECT_TRUE(IsValidRecordAlignment(alignment));
    const ExpertRecordLayout layout = SmallLayout(alignment);
    EXPECT_EQ(layout.record_alignment, alignment);
    EXPECT_EQ(layout.record_stride, alignment);
    std::string error;
    EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusOk) << error;
    EXPECT_EQ(Validate(layout, uint64_t{16} * alignment, &error),
              kLiteRtStatusOk)
        << error;
  }
}

TEST(ExpertRecordLayoutTest, RejectsNonPowerOfTwoAlignment) {
  for (const uint32_t alignment : {0u, 1u, 512u, 2048u, 4095u, 4097u, 6144u,
                                   12288u, 20480u, 49152u, 65535u, 3u << 30}) {
    SCOPED_TRACE(alignment);
    EXPECT_FALSE(IsValidRecordAlignment(alignment));
    ExpertRecordLayout layout = SmallLayout();
    layout.record_alignment = alignment;
    // A stride that is a multiple of the alignment, so only the alignment
    // itself is at fault.
    layout.record_stride = alignment == 0 ? 4096 : alignment;
    if (layout.record_stride < 4096) {
      layout.record_stride = 4096 * alignment;
    }
    std::string error;
    EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
    EXPECT_THAT(error, HasSubstr("record_alignment"));
  }
}

TEST(ExpertRecordLayoutTest, RejectsBadDimensionsAndBits) {
  ExpertRecordLayout layout = SmallLayout();
  layout.num_experts = 0;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout = SmallLayout();
  layout.ffw_dim = 0;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout = SmallLayout();
  layout.latent_dim = 0;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  for (const uint32_t bits : {0u, 1u, 3u, 8u, 16u}) {
    layout = SmallLayout();
    layout.weight_bits = bits;
    EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument) << bits;
  }
  // Rows of codes are whole bytes: 4 columns per byte at 2 bits, 2 at 4 bits.
  EXPECT_EQ(Validate(ExpertRecordLayout::Canonical(4, 64, 30, 2, 1.5f), 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Validate(ExpertRecordLayout::Canonical(4, 62, 32, 2, 1.5f), 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Validate(ExpertRecordLayout::Canonical(4, 64, 31, 4, 8.0f), 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Validate(ExpertRecordLayout::Canonical(4, 62, 30, 4, 8.0f), 0),
            kLiteRtStatusOk);
  // More experts than int32 holds.
  layout = SmallLayout();
  layout.num_experts = 0x80000000u;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout.num_experts = 0x7FFFFFFFu;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusOk);
  EXPECT_EQ(layout.bank_bytes(), uint64_t{0x7FFFFFFF} * 4096);
}

TEST(ExpertRecordLayoutTest, RejectsNonFiniteZeroPoint) {
  ExpertRecordLayout layout = SmallLayout();
  layout.weight_zero_point_offset = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout.weight_zero_point_offset = std::numeric_limits<float>::infinity();
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout.weight_zero_point_offset = 2.0f;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusOk);
  layout.weight_zero_point_offset = -0.25f;
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusOk);
}

TEST(ExpertRecordLayoutTest, HugeDimensionsDoNotWrap) {
  // F * L * bits / 8 = 2^32 bytes would wrap to 0 in 32 bits.
  ExpertRecordLayout layout =
      ExpertRecordLayout::Canonical(4, 1u << 17, 1u << 17, 2, 1.5f);
  EXPECT_EQ(layout.record_stride, 0);
  EXPECT_EQ(layout.gate_packed_bytes(), std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(Validate(layout, 0), kLiteRtStatusErrorInvalidArgument);
  layout.record_stride = 4096;
  layout.gate_packed_offset = 0;
  layout.down_packed_offset = 0;
  std::string error;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("does not fit"));
}

TEST(ExpertRecordLayoutTest, NullErrorIsAllowed) {
  ExpertRecordLayout layout = SmallLayout();
  EXPECT_EQ(ValidateExpertRecordLayout(layout, 0, nullptr), kLiteRtStatusOk);
  layout.record_alignment = 12288;
  layout.record_stride = 12288;
  EXPECT_EQ(ValidateExpertRecordLayout(layout, 0, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

// The bytes of a record that a consumer needs: the payload rounded up to a
// multiple of 64, never more than the record.
TEST(ExpertRecordLayoutTest, ActivePayloadBytes) {
  // Canonical, with a payload that is a multiple of 64 already.
  const ExpertRecordLayout canonical = SmallLayout();
  ASSERT_EQ(canonical.payload_bytes(), 1216);
  EXPECT_EQ(canonical.active_payload_bytes(), 1216);
  EXPECT_EQ(canonical.record_stride, 4096);

  // A payload that is not: 180 + 180 + 72 + 40 = 472 bytes.
  const ExpertRecordLayout odd =
      ExpertRecordLayout::Canonical(16, 36, 20, 2, 1.5f);
  ASSERT_EQ(Validate(odd, 0), kLiteRtStatusOk);
  ASSERT_EQ(odd.payload_bytes(), 472);
  EXPECT_EQ(odd.active_payload_bytes(), 512);
  // One byte past a multiple of 64 takes the whole next 64, and 4 bits too.
  const ExpertRecordLayout int4 =
      ExpertRecordLayout::Canonical(8, 128, 64, 4, 8.0f);
  ASSERT_EQ(int4.payload_bytes(), 8192 + 256 + 128);
  EXPECT_EQ(int4.active_payload_bytes(), 8576);
  ExpertRecordLayout one_more = canonical;
  one_more.down_scale_offset += 1;
  ASSERT_EQ(one_more.payload_bytes(), 1217);
  EXPECT_EQ(one_more.active_payload_bytes(), 1280);

  // The fields in another order, gate_packed last and after a gap: the
  // payload ends where the last field ends, wherever the others are.
  ExpertRecordLayout reordered = canonical;
  reordered.down_packed_offset = 0;
  reordered.gate_scale_offset = 512;
  reordered.down_scale_offset = 640;
  reordered.gate_packed_offset = 1000;
  ASSERT_EQ(Validate(reordered, 0), kLiteRtStatusOk);
  ASSERT_EQ(reordered.payload_bytes(), 1512);
  EXPECT_EQ(reordered.active_payload_bytes(), 1536);

  // A payload that ends within 63 bytes of the end of the record: all of the
  // record.
  ExpertRecordLayout full = reordered;
  full.gate_packed_offset = 4096 - 512 - 10;
  ASSERT_EQ(Validate(full, 0), kLiteRtStatusOk);
  ASSERT_EQ(full.payload_bytes(), 4086);
  EXPECT_EQ(full.active_payload_bytes(), 4096);
  full.gate_packed_offset = 4096 - 512;
  ASSERT_EQ(full.payload_bytes(), 4096);
  EXPECT_EQ(full.active_payload_bytes(), 4096);

  // Never more than the record, also for a layout that is not valid: a
  // stride that is no multiple of 64, a payload beyond the stride, and sizes
  // that saturate.
  ExpertRecordLayout clamped = one_more;
  clamped.record_stride = 1250;
  EXPECT_EQ(clamped.active_payload_bytes(), 1250);
  clamped.record_stride = 1000;
  EXPECT_EQ(clamped.active_payload_bytes(), 1000);
  clamped.record_stride = 0;
  EXPECT_EQ(clamped.active_payload_bytes(), 0);
  const ExpertRecordLayout huge =
      ExpertRecordLayout::Canonical(4, 1u << 17, 1u << 17, 2, 1.5f);
  EXPECT_EQ(huge.active_payload_bytes(), 0);

  // Whatever the layout, between the payload and the record.
  for (const uint32_t alignment : {4096u, 8192u, 65536u}) {
    for (const uint32_t bits : {2u, 4u}) {
      for (const uint32_t ffw : {8u, 32u, 96u, 200u}) {
        for (const uint32_t latent : {8u, 32u, 64u, 120u}) {
          const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
              16, ffw, latent, bits, DefaultWeightZeroPointOffset(bits),
              alignment);
          ASSERT_EQ(Validate(layout, 0), kLiteRtStatusOk);
          const uint32_t active = layout.active_payload_bytes();
          EXPECT_GE(active, layout.payload_bytes());
          EXPECT_LT(active - layout.payload_bytes(), 64);
          EXPECT_EQ(active % 64, 0);
          EXPECT_LE(active, layout.record_stride);
        }
      }
    }
  }
}

// E = 16, F = 64, L = 32, 2 bits, the scales in a table of the bank.
ExpertRecordLayout SmallLayoutV2(uint32_t alignment = 4096) {
  return ExpertRecordLayout::CanonicalV2(16, 64, 32, 2, 1.5f, alignment);
}

// The bytes of a record that are read and copied in place of the record: the
// payload rounded up to a multiple of 4096, never more than the record.
TEST(ExpertRecordLayoutTest, AlignedPayloadBytes) {
  // L = 1024, F = 256, 2 bits: two matrices of 64 KiB and 2560 bytes of
  // scales, in records aligned to 16 KiB.
  const ExpertRecordLayout big =
      ExpertRecordLayout::Canonical(1024, 256, 1024, 2, 1.5f, 16384);
  ASSERT_EQ(Validate(big, big.bank_bytes()), kLiteRtStatusOk);
  ASSERT_EQ(big.payload_bytes(), 133632);
  ASSERT_EQ(big.record_stride, 147456);
  EXPECT_EQ(big.active_payload_bytes(), 133632);
  EXPECT_EQ(big.aligned_payload_bytes(), 135168);
  // In records aligned to 4096 the aligned payload is the record.
  const ExpertRecordLayout big_4k =
      ExpertRecordLayout::Canonical(1024, 256, 1024, 2, 1.5f);
  ASSERT_EQ(big_4k.record_stride, 135168);
  EXPECT_EQ(big_4k.aligned_payload_bytes(), 135168);

  // A small payload takes one block, in a record of one block or of four.
  EXPECT_EQ(SmallLayout().aligned_payload_bytes(), 4096);
  EXPECT_EQ(SmallLayout(16384).record_stride, 16384);
  EXPECT_EQ(SmallLayout(16384).aligned_payload_bytes(), 4096);
  // A payload that is a multiple of 4096 already is not rounded further, and
  // one byte more takes the next block.
  ExpertRecordLayout exact = SmallLayout(16384);
  exact.down_scale_offset = 8192 - exact.down_scale_bytes();
  ASSERT_EQ(Validate(exact, 0), kLiteRtStatusOk);
  ASSERT_EQ(exact.payload_bytes(), 8192);
  EXPECT_EQ(exact.aligned_payload_bytes(), 8192);
  exact.down_scale_offset += 1;
  ASSERT_EQ(exact.payload_bytes(), 8193);
  EXPECT_EQ(exact.aligned_payload_bytes(), 12288);

  // With the scales in a table a record has codes only: 2 * 512 bytes here,
  // and exactly 128 KiB for the big layout, whatever the alignment.
  EXPECT_EQ(SmallLayoutV2().payload_bytes(), 1024);
  EXPECT_EQ(SmallLayoutV2().aligned_payload_bytes(), 4096);
  EXPECT_EQ(SmallLayoutV2(16384).aligned_payload_bytes(), 4096);
  for (const uint32_t alignment : {4096u, 16384u, 131072u}) {
    const ExpertRecordLayout big_v2 =
        ExpertRecordLayout::CanonicalV2(1024, 256, 1024, 2, 1.5f, alignment);
    EXPECT_EQ(big_v2.payload_bytes(), 131072) << alignment;
    EXPECT_EQ(big_v2.aligned_payload_bytes(), 131072) << alignment;
    EXPECT_EQ(big_v2.record_stride, 131072) << alignment;
  }

  // Never more than the record, also for a layout that is not valid.
  ExpertRecordLayout clamped = SmallLayout();
  clamped.record_stride = 1000;
  EXPECT_EQ(clamped.aligned_payload_bytes(), 1000);
  clamped.record_stride = 0;
  EXPECT_EQ(clamped.aligned_payload_bytes(), 0);
  const ExpertRecordLayout huge =
      ExpertRecordLayout::Canonical(4, 1u << 17, 1u << 17, 2, 1.5f);
  EXPECT_EQ(huge.aligned_payload_bytes(), 0);

  // Whatever the layout and its format: a multiple of 4096 between the
  // payload and the record, less than one block above the payload.
  for (const bool v2 : {false, true}) {
    for (const uint32_t alignment : {4096u, 8192u, 65536u}) {
      for (const uint32_t bits : {2u, 4u}) {
        for (const uint32_t ffw : {8u, 32u, 96u, 200u, 1024u}) {
          for (const uint32_t latent : {8u, 32u, 64u, 120u, 512u}) {
            SCOPED_TRACE(testing::Message()
                         << "v2=" << v2 << " alignment=" << alignment
                         << " bits=" << bits << " F=" << ffw
                         << " L=" << latent);
            const float zero_point = DefaultWeightZeroPointOffset(bits);
            const ExpertRecordLayout layout =
                v2 ? ExpertRecordLayout::CanonicalV2(16, ffw, latent, bits,
                                                     zero_point, alignment)
                   : ExpertRecordLayout::Canonical(16, ffw, latent, bits,
                                                   zero_point, alignment);
            ASSERT_EQ(Validate(layout, layout.bank_bytes()), kLiteRtStatusOk);
            const uint32_t aligned = layout.aligned_payload_bytes();
            EXPECT_GE(aligned, layout.payload_bytes());
            EXPECT_GE(aligned, layout.active_payload_bytes());
            EXPECT_LT(aligned - layout.payload_bytes(), 4096);
            EXPECT_EQ(aligned % 4096, 0);
            EXPECT_LE(aligned, layout.record_stride);
          }
        }
      }
    }
  }
}

// The canonical layout with the scales in a table: codes in the record, the
// scales of an expert in its entry of the table.
TEST(ExpertRecordLayoutTest, CanonicalV2) {
  const ExpertRecordLayout layout = SmallLayoutV2();
  EXPECT_EQ(layout.record_format, kExpertRecordFormatV2);
  EXPECT_TRUE(layout.resident_scales());
  EXPECT_EQ(layout.num_experts, 16);
  EXPECT_EQ(layout.ffw_dim, 64);
  EXPECT_EQ(layout.latent_dim, 32);
  EXPECT_EQ(layout.weight_bits, 2);
  EXPECT_EQ(layout.weight_zero_point_offset, 1.5f);
  EXPECT_EQ(layout.record_alignment, 4096);
  // The record: gate_packed, then down_packed.
  EXPECT_EQ(layout.gate_packed_offset, 0);
  EXPECT_EQ(layout.down_packed_offset, 512);
  EXPECT_EQ(layout.payload_bytes(), 1024);
  EXPECT_EQ(layout.record_stride, 4096);
  // The scale entry: gate_scale, then down_scale; 2 * F + 2 * L bytes.
  EXPECT_EQ(layout.gate_scale_offset, 0);
  EXPECT_EQ(layout.down_scale_offset, 128);
  EXPECT_EQ(layout.scale_entry_bytes(), 192);
  EXPECT_EQ(layout.scale_table_bytes(), 16 * 192);
  // The records start after the table and its padding.
  EXPECT_EQ(layout.weights_base_offset(), 4096);
  EXPECT_EQ(layout.record_offset(0), 4096);
  EXPECT_EQ(layout.record_offset(3), 4096 + 3 * 4096);
  EXPECT_EQ(layout.bank_bytes(), 4096 + 16 * 4096);
  std::string error;
  EXPECT_EQ(Validate(layout, layout.bank_bytes(), &error), kLiteRtStatusOk)
      << error;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusOk) << error;

  // A record of format 1 has neither table nor base, and its records start
  // at the start of the bank.
  const ExpertRecordLayout v1 = SmallLayout();
  EXPECT_EQ(v1.record_format, kExpertRecordFormatV1);
  EXPECT_FALSE(v1.resident_scales());
  EXPECT_EQ(v1.scale_entry_bytes(), 0);
  EXPECT_EQ(v1.scale_table_bytes(), 0);
  EXPECT_EQ(v1.weights_base_offset(), 0);
  EXPECT_EQ(v1.record_offset(0), 0);
  EXPECT_EQ(v1.record_offset(3), 3 * 4096);
  EXPECT_EQ(v1.bank_bytes(), 16 * 4096);
  EXPECT_EQ(ExpertRecordLayout().record_format, kExpertRecordFormatV1);

  // L = 1024, F = 256, 2 bits: a record is exactly the two matrices of
  // 64 KiB, and an entry of the table is 2560 bytes.
  struct Case {
    uint32_t experts;
    uint32_t alignment;
    uint64_t base;
  };
  // A table that is a multiple of the alignment already has no padding; one
  // that is not is padded up to it.
  for (const Case& c : {Case{1, 4096, 4096}, Case{1, 16384, 16384},
                        Case{3, 4096, 8192}, Case{3, 16384, 16384},
                        Case{1024, 4096, 2621440}, Case{1024, 16384, 2621440},
                        Case{1000, 16384, 2572288},
                        Case{16384, 4096, 41943040},
                        Case{16384, 131072, 41943040}}) {
    SCOPED_TRACE(testing::Message()
                 << "E=" << c.experts << " alignment=" << c.alignment);
    const ExpertRecordLayout big = ExpertRecordLayout::CanonicalV2(
        c.experts, 256, 1024, 2, 1.5f, c.alignment);
    EXPECT_EQ(big.record_stride, 131072);
    EXPECT_EQ(big.scale_entry_bytes(), 2560);
    EXPECT_EQ(big.scale_table_bytes(), uint64_t{2560} * c.experts);
    EXPECT_EQ(big.weights_base_offset(), c.base);
    EXPECT_EQ(big.weights_base_offset() % c.alignment, 0);
    EXPECT_EQ(big.record_offset(c.experts - 1),
              c.base + uint64_t{131072} * (c.experts - 1));
    EXPECT_EQ(big.bank_bytes(), c.base + uint64_t{131072} * c.experts);
    EXPECT_EQ(Validate(big, big.bank_bytes(), &error), kLiteRtStatusOk)
        << error;
  }

  // SetCanonicalOffsets() follows the format of the layout.
  ExpertRecordLayout moved = SmallLayout();
  moved.record_format = kExpertRecordFormatV2;
  moved.SetCanonicalOffsets();
  EXPECT_EQ(moved.gate_packed_offset, 0);
  EXPECT_EQ(moved.down_packed_offset, 512);
  EXPECT_EQ(moved.gate_scale_offset, 0);
  EXPECT_EQ(moved.down_scale_offset, 128);
  moved.record_format = kExpertRecordFormatV1;
  moved.SetCanonicalOffsets();
  EXPECT_EQ(moved.gate_scale_offset, 1024);
  EXPECT_EQ(moved.down_scale_offset, 1152);

  // Sizes that do not fit saturate instead of wrapping, and such a layout is
  // not valid.
  const ExpertRecordLayout huge =
      ExpertRecordLayout::CanonicalV2(4, 1u << 31, 1u << 31, 2, 1.5f);
  EXPECT_EQ(huge.scale_entry_bytes(), std::numeric_limits<uint32_t>::max());
  EXPECT_EQ(huge.record_stride, 0);
  EXPECT_EQ(Validate(huge, 0), kLiteRtStatusErrorInvalidArgument);
}

TEST(ExpertRecordLayoutTest, ValidatesFormat2) {
  const ExpertRecordLayout valid = SmallLayoutV2();
  std::string error;
  ASSERT_EQ(Validate(valid, valid.bank_bytes(), &error), kLiteRtStatusOk)
      << error;

  // The format is 1 or 2.
  for (const uint32_t format : {0u, 3u, 0xFFFFFFFFu}) {
    ExpertRecordLayout layout = valid;
    layout.record_format = format;
    EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
    EXPECT_THAT(error, HasSubstr("record_format must be 1 or 2"));
    layout = SmallLayout();
    layout.record_format = format;
    EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
    EXPECT_THAT(error, HasSubstr("record_format must be 1 or 2"));
  }

  // The length of the bank counts the table: the length of the bank of
  // format 1 is not it, and neither is one byte more or less.
  for (const uint64_t length :
       {uint64_t{16} * 4096, valid.bank_bytes() - 1, valid.bank_bytes() + 1,
        valid.bank_bytes() + 4096}) {
    EXPECT_EQ(Validate(valid, length, &error),
              kLiteRtStatusErrorInvalidArgument)
        << length;
    EXPECT_THAT(error, HasSubstr("weights_base_offset 4096"));
    EXPECT_THAT(error, HasSubstr("69632"));
  }

  // The two fields of codes lie inside the record and do not overlap.
  ExpertRecordLayout layout = valid;
  layout.down_packed_offset = 511;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("gate_packed overlaps down_packed"));
  layout = valid;
  layout.gate_packed_offset = 4096 - 511;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error,
              HasSubstr("gate_packed does not fit inside record_stride 4096"));
  // Anywhere else in the record they are fine, in either order.
  layout = valid;
  layout.down_packed_offset = 0;
  layout.gate_packed_offset = 4096 - 512;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusOk) << error;
  EXPECT_EQ(layout.payload_bytes(), 4096);

  // The two fields of scales lie inside the scale entry, of 192 bytes here,
  // and do not overlap.
  layout = valid;
  layout.gate_scale_offset = 65;
  layout.down_scale_offset = 0;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("gate_scale does not fit inside the scale "
                               "entry of 192 bytes"));
  layout = valid;
  layout.down_scale_offset = 129;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("down_scale does not fit inside the scale "
                               "entry of 192 bytes"));
  layout = valid;
  layout.down_scale_offset = 127;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("gate_scale overlaps down_scale"));
  // down_scale, then gate_scale, fills the entry as well.
  layout = valid;
  layout.down_scale_offset = 0;
  layout.gate_scale_offset = 64;
  EXPECT_EQ(Validate(layout, layout.bank_bytes(), &error), kLiteRtStatusOk)
      << error;

  // The scales and the codes are in different places of the bank: offsets
  // that are fine with format 2 overlap in a record of format 1.
  layout = valid;
  layout.record_format = kExpertRecordFormatV1;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("overlaps"));
  // And the canonical offsets of format 1 put the scales outside the entry.
  layout = SmallLayout();
  layout.record_format = kExpertRecordFormatV2;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("does not fit inside the scale entry"));

  // What holds for format 1 holds for format 2.
  layout = valid;
  layout.record_stride = 4096 + 512;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("record_alignment"));
  layout = valid;
  layout.weight_bits = 3;
  EXPECT_EQ(Validate(layout, 0, &error), kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("weight_bits"));
}

// A consumer that knows the fields of a layout and the length of its bank,
// but not its format, tells the format from the length.
TEST(ExpertRecordLayoutTest, InfersRecordFormatFromBankLength) {
  const uint64_t v1_length = SmallLayout().bank_bytes();
  const uint64_t v2_length = SmallLayoutV2().bank_bytes();
  ASSERT_EQ(v1_length, 65536);
  ASSERT_EQ(v2_length, 69632);

  // Whatever the format field says before, it is what the length says after.
  for (const uint32_t before : {kExpertRecordFormatV1, kExpertRecordFormatV2}) {
    ExpertRecordLayout layout = SmallLayoutV2();
    layout.record_format = before;
    ASSERT_TRUE(InferExpertRecordFormat(&layout, v1_length));
    EXPECT_EQ(layout.record_format, kExpertRecordFormatV1);
    layout.record_format = before;
    ASSERT_TRUE(InferExpertRecordFormat(&layout, v2_length));
    EXPECT_EQ(layout.record_format, kExpertRecordFormatV2);
    // Nothing else of the layout changes.
    EXPECT_EQ(layout.gate_packed_offset, 0);
    EXPECT_EQ(layout.down_packed_offset, 512);
    EXPECT_EQ(layout.gate_scale_offset, 0);
    EXPECT_EQ(layout.down_scale_offset, 128);
    EXPECT_EQ(layout.record_stride, 4096);
    EXPECT_EQ(layout.record_alignment, 4096);
  }

  // A length that is neither leaves the layout as it is.
  for (const uint64_t length :
       {uint64_t{0}, uint64_t{1}, v1_length - 1, v1_length + 1, v2_length - 1,
        v2_length + 1, v1_length + 16 * 192, 2 * v2_length}) {
    for (const uint32_t before :
         {kExpertRecordFormatV1, kExpertRecordFormatV2}) {
      ExpertRecordLayout layout = SmallLayoutV2();
      layout.record_format = before;
      EXPECT_FALSE(InferExpertRecordFormat(&layout, length)) << length;
      EXPECT_EQ(layout.record_format, before);
    }
  }
  EXPECT_FALSE(InferExpertRecordFormat(nullptr, v1_length));

  // The base follows the alignment of the layout: the same experts in
  // records of 16 KiB have a table of 16 KiB.
  ExpertRecordLayout wide = SmallLayoutV2(16384);
  wide.record_format = kExpertRecordFormatV1;
  EXPECT_FALSE(InferExpertRecordFormat(&wide, 4096 + 16 * 16384));
  ASSERT_TRUE(InferExpertRecordFormat(&wide, 16384 + 16 * 16384));
  EXPECT_EQ(wide.record_format, kExpertRecordFormatV2);
  ASSERT_TRUE(InferExpertRecordFormat(&wide, 16 * 16384));
  EXPECT_EQ(wide.record_format, kExpertRecordFormatV1);

  // The two lengths differ for every layout that can be valid, so the format
  // that is inferred is the format that the bank was written with.
  for (const uint32_t alignment : {4096u, 16384u, 65536u}) {
    for (const uint32_t experts : {1u, 2u, 17u, 1024u, 16384u}) {
      for (const uint32_t ffw : {8u, 64u, 256u}) {
        for (const uint32_t latent : {8u, 32u, 1024u}) {
          for (const bool v2 : {false, true}) {
            const ExpertRecordLayout written =
                v2 ? ExpertRecordLayout::CanonicalV2(experts, ffw, latent, 2,
                                                     1.5f, alignment)
                   : ExpertRecordLayout::Canonical(experts, ffw, latent, 2,
                                                   1.5f, alignment);
            ExpertRecordLayout read = written;
            read.record_format =
                v2 ? kExpertRecordFormatV1 : kExpertRecordFormatV2;
            ASSERT_TRUE(InferExpertRecordFormat(&read, written.bank_bytes()));
            EXPECT_EQ(read.record_format, written.record_format);
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace weight_loader::streaming
