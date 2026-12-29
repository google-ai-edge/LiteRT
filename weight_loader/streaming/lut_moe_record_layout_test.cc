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

#include "weight_loader/streaming/lut_moe_record_layout.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"

namespace weight_loader::streaming {
namespace {

constexpr uint32_t kExperts = 512;

// Shape A: E2M1 codes with UE8M0 scales per block of 32, D = 768, H = 4096.
LutMoeRecordLayout ShapeA(uint32_t alignment = 4096) {
  return LutMoeRecordLayout::Canonical(kExperts, 768, 4096,
                                       kLutMoeCodeFormatE2m1,
                                       kLutMoeScaleFormatUe8m0, 32, alignment);
}

// Shape B: E2M1 codes with E4M3 scales per block of 16, D = 1024, H = 2688.
LutMoeRecordLayout ShapeB(uint32_t alignment = 4096) {
  return LutMoeRecordLayout::Canonical(kExperts, 1024, 2688,
                                       kLutMoeCodeFormatE2m1,
                                       kLutMoeScaleFormatE4m3, 16, alignment);
}

// A small layout of 8-bit codes: 12 experts, D = 64, H = 128.
LutMoeRecordLayout Small() {
  return LutMoeRecordLayout::Canonical(12, 64, 128, kLutMoeCodeFormatE4m3,
                                       kLutMoeScaleFormatUe8m0, 32);
}

LiteRtStatus Validate(const LutMoeRecordLayout& layout,
                      uint64_t bank_length = 0, std::string* error = nullptr) {
  return ValidateLutMoeRecordLayout(layout, bank_length, error);
}

std::vector<uint8_t> HeaderOf(const LutMoeRecordLayout& layout) {
  std::vector<uint8_t> header(kLutMoeBankHeaderStructBytes, 0xEE);
  SerializeLutMoeBankHeader(layout, header.data());
  return header;
}

// Writes `value` at byte `at` of `header` and makes the checksum match again,
// so that a parser reaches the field.
void Patch(std::vector<uint8_t>* header, size_t at, uint32_t value) {
  lut_moe_internal::PutU32(header->data() + at, value);
  lut_moe_internal::PutU32(header->data() + 124,
                           LutMoeCrc32c(header->data(), 124));
}

LiteRtStatus Parse(const std::vector<uint8_t>& header,
                   uint64_t bank_length = 0,
                   LutMoeRecordLayout* layout = nullptr,
                   std::string* error = nullptr) {
  LutMoeRecordLayout scratch;
  return ParseLutMoeBankHeader(header.data(), header.size(), bank_length,
                               layout != nullptr ? layout : &scratch, error);
}

TEST(LutMoeRecordLayoutTest, CanonicalShapeAIs816Pages) {
  const LutMoeRecordLayout layout = ShapeA();
  ASSERT_EQ(Validate(layout), kLiteRtStatusOk);
  EXPECT_EQ(layout.code_bits(), 4);
  // Two matrices of 4-bit codes and their scales per block of 32, with no
  // padding: the payload is whole pages.
  EXPECT_EQ(layout.up_codes_bytes(), 4096u * 768 / 2);
  EXPECT_EQ(layout.down_codes_bytes(), 768u * 4096 / 2);
  EXPECT_EQ(layout.up_scales_bytes(), 4096u * (768 / 32));
  EXPECT_EQ(layout.down_scales_bytes(), 768u * (4096 / 32));
  EXPECT_EQ(layout.payload_bytes(), 3342336u);
  EXPECT_EQ(layout.record_stride, 3342336u);
  EXPECT_EQ(layout.record_stride, 816u * 4096);
  // The canonical order of the pieces.
  EXPECT_EQ(layout.up_codes_offset, 0u);
  EXPECT_EQ(layout.down_codes_offset, 1572864u);
  EXPECT_EQ(layout.up_scales_offset, 3145728u);
  EXPECT_EQ(layout.down_scales_offset, 3244032u);
  // UE8M0 scales: no per-tensor scales. Region 0 still has room for them.
  EXPECT_FALSE(layout.has_tensor_scales());
  EXPECT_EQ(layout.header_bytes, 8192u);
  EXPECT_EQ(layout.bank_bytes(), 8192u + uint64_t{kExperts} * 3342336u);
  EXPECT_EQ(Validate(layout, layout.bank_bytes()), kLiteRtStatusOk);
}

TEST(LutMoeRecordLayoutTest, CanonicalShapeBIs756Pages) {
  const LutMoeRecordLayout layout = ShapeB();
  ASSERT_EQ(Validate(layout), kLiteRtStatusOk);
  EXPECT_EQ(layout.up_codes_bytes(), 2688u * 1024 / 2);
  EXPECT_EQ(layout.up_scales_bytes(), 2688u * (1024 / 16));
  EXPECT_EQ(layout.down_scales_bytes(), 1024u * (2688 / 16));
  EXPECT_EQ(layout.payload_bytes(), 3096576u);
  EXPECT_EQ(layout.record_stride, 3096576u);
  EXPECT_EQ(layout.record_stride, 756u * 4096);
  EXPECT_EQ(layout.bank_bytes(), 8192u + uint64_t{kExperts} * 3096576u);
  EXPECT_EQ(Validate(layout, layout.bank_bytes()), kLiteRtStatusOk);

  // A larger alignment pads the stride and region 0 to it, and nothing else.
  const LutMoeRecordLayout wide = ShapeB(65536);
  ASSERT_EQ(Validate(wide), kLiteRtStatusOk);
  EXPECT_EQ(wide.payload_bytes(), 3096576u);
  EXPECT_EQ(wide.record_stride, 3145728u);
  EXPECT_EQ(wide.header_bytes, 65536u);
}

TEST(LutMoeRecordLayoutTest, HeaderRoundTripsAndChecksCrc) {
  for (LutMoeRecordLayout layout :
       {ShapeA(), ShapeB(), ShapeB(16384), Small()}) {
    layout.activation = kLutMoeActivationReluSquare;
    layout.activation_limit = 16.0f;
    const std::vector<uint8_t> header = HeaderOf(layout);
    ASSERT_EQ(header.size(), 128u);
    EXPECT_EQ(0, std::memcmp(header.data(), "ODMLLUTM", 8));
    // Little-endian fields at the offsets of the format.
    EXPECT_EQ(lut_moe_internal::GetU32(header.data() + 8), 1u);
    EXPECT_EQ(lut_moe_internal::GetU32(header.data() + 12),
              layout.header_bytes);
    EXPECT_EQ(lut_moe_internal::GetU32(header.data() + 16),
              layout.num_experts);
    EXPECT_EQ(lut_moe_internal::GetU32(header.data() + 40),
              layout.record_stride);
    EXPECT_EQ(lut_moe_internal::GetU32(header.data() + 48),
              layout.payload_bytes());
    // The reserved bytes are zero, and the last word is the checksum of the
    // rest.
    for (size_t i = 84; i < 124; ++i) {
      EXPECT_EQ(header[i], 0) << i;
    }
    EXPECT_EQ(lut_moe_internal::GetU32(header.data() + 124),
              LutMoeCrc32c(header.data(), 124));

    LutMoeRecordLayout parsed;
    std::string error;
    ASSERT_EQ(Parse(header, layout.bank_bytes(), &parsed, &error),
              kLiteRtStatusOk)
        << error;
    EXPECT_EQ(parsed.num_experts, layout.num_experts);
    EXPECT_EQ(parsed.model_dim, layout.model_dim);
    EXPECT_EQ(parsed.hidden_dim, layout.hidden_dim);
    EXPECT_EQ(parsed.code_format, layout.code_format);
    EXPECT_EQ(parsed.scale_format, layout.scale_format);
    EXPECT_EQ(parsed.block, layout.block);
    EXPECT_EQ(parsed.header_bytes, layout.header_bytes);
    EXPECT_EQ(parsed.record_stride, layout.record_stride);
    EXPECT_EQ(parsed.record_alignment, layout.record_alignment);
    EXPECT_EQ(parsed.up_codes_offset, layout.up_codes_offset);
    EXPECT_EQ(parsed.up_scales_offset, layout.up_scales_offset);
    EXPECT_EQ(parsed.down_codes_offset, layout.down_codes_offset);
    EXPECT_EQ(parsed.down_scales_offset, layout.down_scales_offset);
    EXPECT_EQ(parsed.tensor_scales_offset, layout.tensor_scales_offset);
    EXPECT_EQ(parsed.activation, kLutMoeActivationReluSquare);
    EXPECT_EQ(parsed.activation_limit, 16.0f);
    EXPECT_EQ(parsed.flags, 0u);
  }
  // The checksum is CRC-32C: its check value.
  const char digits[] = "123456789";
  EXPECT_EQ(LutMoeCrc32c(reinterpret_cast<const uint8_t*>(digits), 9),
            0xE3069283u);

  // Any bit of the header that flips is caught by the checksum.
  const std::vector<uint8_t> good = HeaderOf(ShapeA());
  for (size_t byte = 0; byte < 128; ++byte) {
    std::vector<uint8_t> bad = good;
    bad[byte] ^= 0x10;
    EXPECT_EQ(Parse(bad), kLiteRtStatusErrorInvalidArgument) << byte;
  }
}

TEST(LutMoeRecordLayoutTest, RejectsWrongMagicVersionCrcAndLength) {
  const LutMoeRecordLayout layout = ShapeA();
  const std::vector<uint8_t> good = HeaderOf(layout);
  std::string error;
  ASSERT_EQ(Parse(good, layout.bank_bytes()), kLiteRtStatusOk);
  // An unknown length is not checked.
  ASSERT_EQ(Parse(good, 0), kLiteRtStatusOk);

  // Fewer bytes than a header.
  {
    LutMoeRecordLayout parsed;
    EXPECT_EQ(ParseLutMoeBankHeader(good.data(), 127, 0, &parsed, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("128 bytes"), std::string::npos) << error;
    EXPECT_EQ(ParseLutMoeBankHeader(nullptr, 128, 0, &parsed, &error),
              kLiteRtStatusErrorInvalidArgument);
  }
  // Another magic, with a checksum that matches it.
  {
    std::vector<uint8_t> bad = good;
    bad[0] = 'o';
    Patch(&bad, 8, kLutMoeBankVersion);
    EXPECT_EQ(Parse(bad, 0, nullptr, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("ODMLLUTM"), std::string::npos) << error;
  }
  // Another version.
  for (const uint32_t version : {0u, 2u, 0x01000000u}) {
    std::vector<uint8_t> bad = good;
    Patch(&bad, 8, version);
    EXPECT_EQ(Parse(bad, 0, nullptr, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("version"), std::string::npos) << error;
  }
  // A checksum that does not match.
  {
    std::vector<uint8_t> bad = good;
    bad[124] ^= 1;
    EXPECT_EQ(Parse(bad, 0, nullptr, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("checksum"), std::string::npos) << error;
  }
  // Reserved bytes and flags that are not zero.
  {
    std::vector<uint8_t> bad = good;
    Patch(&bad, 100, 1);
    EXPECT_EQ(Parse(bad, 0, nullptr, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("reserved"), std::string::npos) << error;
    bad = good;
    Patch(&bad, 80, 1);
    EXPECT_EQ(Parse(bad, 0, nullptr, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("flags"), std::string::npos) << error;
  }
  // A payload_bytes that is not the end of the last piece.
  {
    std::vector<uint8_t> bad = good;
    Patch(&bad, 48, static_cast<uint32_t>(layout.payload_bytes()) - 16);
    EXPECT_EQ(Parse(bad, 0, nullptr, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("payload_bytes"), std::string::npos) << error;
  }
  // A bank of another length: a record short, a record long, a byte off.
  for (const uint64_t length :
       {layout.bank_bytes() - layout.record_stride,
        layout.bank_bytes() + layout.record_stride, layout.bank_bytes() - 1,
        layout.bank_bytes() + 1, uint64_t{layout.header_bytes}}) {
    EXPECT_EQ(Parse(good, length, nullptr, &error),
              kLiteRtStatusErrorInvalidArgument)
        << length;
    EXPECT_NE(error.find("the bank has"), std::string::npos) << error;
    EXPECT_EQ(Validate(layout, length), kLiteRtStatusErrorInvalidArgument);
  }
  // A parse that fails leaves the layout of the caller as it was.
  {
    LutMoeRecordLayout parsed = Small();
    std::vector<uint8_t> bad = good;
    bad[124] ^= 1;
    EXPECT_EQ(Parse(bad, 0, &parsed), kLiteRtStatusErrorInvalidArgument);
    EXPECT_EQ(parsed.num_experts, 12u);
  }
}

TEST(LutMoeRecordLayoutTest, RejectsOverlappingOrMisalignedPieces) {
  const LutMoeRecordLayout good = ShapeB();
  ASSERT_EQ(Validate(good), kLiteRtStatusOk);
  std::string error;

  // A piece that does not start at a multiple of 16.
  for (uint32_t LutMoeRecordLayout::* field :
       {&LutMoeRecordLayout::up_codes_offset,
        &LutMoeRecordLayout::down_codes_offset,
        &LutMoeRecordLayout::up_scales_offset,
        &LutMoeRecordLayout::down_scales_offset}) {
    LutMoeRecordLayout bad = good;
    bad.record_stride += 4096;  // Room, so that only the alignment is wrong.
    bad.*field += 8;
    EXPECT_EQ(Validate(bad, 0, &error), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("multiple of 16"), std::string::npos) << error;
  }
  // Two pieces that overlap.
  {
    LutMoeRecordLayout bad = good;
    bad.down_codes_offset = good.up_codes_offset + 16;
    EXPECT_EQ(Validate(bad, 0, &error), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("overlaps"), std::string::npos) << error;
    bad = good;
    bad.down_scales_offset = good.up_scales_offset;
    EXPECT_EQ(Validate(bad, 0, &error), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("overlaps"), std::string::npos) << error;
  }
  // A piece that ends beyond the record.
  {
    LutMoeRecordLayout bad = good;
    bad.down_scales_offset += 16;
    EXPECT_EQ(Validate(bad, 0, &error), kLiteRtStatusErrorInvalidArgument);
    EXPECT_NE(error.find("does not fit"), std::string::npos) << error;
    bad = good;
    bad.up_codes_offset = std::numeric_limits<uint32_t>::max() - 15;
    EXPECT_EQ(Validate(bad, 0, &error), kLiteRtStatusErrorInvalidArgument);
  }
  // Pieces in another order, apart and inside the record, are a layout.
  {
    LutMoeRecordLayout other = good;
    other.up_scales_offset = 0;
    other.down_scales_offset = 172032;
    other.up_codes_offset = 344064;
    other.down_codes_offset = 344064 + 1376256;
    EXPECT_EQ(Validate(other, 0, &error), kLiteRtStatusOk) << error;
    EXPECT_EQ(other.payload_bytes(), good.payload_bytes());
  }
  // The stride and region 0 are multiples of the alignment, which is a
  // power-of-two multiple of 4096.
  {
    LutMoeRecordLayout bad = good;
    bad.record_stride += 16;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad = good;
    bad.record_stride = 0;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad = good;
    bad.header_bytes += 128;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad = good;
    bad.header_bytes = 0;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    for (const uint32_t alignment : {0u, 512u, 4097u, 12288u}) {
      bad = good;
      bad.record_alignment = alignment;
      EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument) << alignment;
    }
  }
}

TEST(LutMoeRecordLayoutTest,
     RejectsFormatBlockCombinationsTheKernelsDoNotTake) {
  // The three combinations that there are kernels for.
  EXPECT_TRUE(IsLutMoeFormatCombination(kLutMoeCodeFormatE2m1,
                                        kLutMoeScaleFormatE4m3, 16));
  EXPECT_TRUE(IsLutMoeFormatCombination(kLutMoeCodeFormatE2m1,
                                        kLutMoeScaleFormatUe8m0, 32));
  EXPECT_TRUE(IsLutMoeFormatCombination(kLutMoeCodeFormatE4m3,
                                        kLutMoeScaleFormatUe8m0, 32));
  int taken = 0;
  for (uint32_t code = 0; code <= 3; ++code) {
    for (uint32_t scale = 0; scale <= 3; ++scale) {
      for (const uint32_t block : {0u, 8u, 16u, 32u, 64u}) {
        const LutMoeRecordLayout layout =
            LutMoeRecordLayout::Canonical(16, 64, 128, code, scale, block);
        const bool combination = IsLutMoeFormatCombination(code, scale, block);
        taken += combination ? 1 : 0;
        std::string error;
        EXPECT_EQ(Validate(layout, 0, &error) == kLiteRtStatusOk, combination)
            << code << " " << scale << " " << block << ": " << error;
        if (!combination) {
          EXPECT_NE(error.find("combination"), std::string::npos) << error;
        }
      }
    }
  }
  EXPECT_EQ(taken, 3);
  EXPECT_EQ(LutMoeCodeBits(kLutMoeCodeFormatE2m1), 4u);
  EXPECT_EQ(LutMoeCodeBits(kLutMoeCodeFormatE4m3), 8u);
  EXPECT_EQ(LutMoeCodeBits(0), 0u);
  EXPECT_EQ(LutMoeCodeBits(3), 0u);

  // Dimensions that the kernels do not take: zero, and not multiples of 64.
  const LutMoeRecordLayout good = Small();
  ASSERT_EQ(Validate(good), kLiteRtStatusOk);
  for (const uint32_t dim : {0u, 32u, 96u, 100u}) {
    LutMoeRecordLayout bad = LutMoeRecordLayout::Canonical(
        12, dim, 128, kLutMoeCodeFormatE4m3, kLutMoeScaleFormatUe8m0, 32);
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument) << dim;
    bad = LutMoeRecordLayout::Canonical(12, 64, dim, kLutMoeCodeFormatE4m3,
                                        kLutMoeScaleFormatUe8m0, 32);
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument) << dim;
  }
  {
    LutMoeRecordLayout bad = good;
    bad.num_experts = 0;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad.num_experts = 0x80000000u;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
  }
  // An activation that is neither, and a limit that is no limit.
  {
    LutMoeRecordLayout bad = good;
    bad.activation = 0;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad.activation = 3;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad = good;
    bad.activation_limit = -1.0f;
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad.activation_limit = std::numeric_limits<float>::infinity();
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad.activation_limit = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(Validate(bad), kLiteRtStatusErrorInvalidArgument);
    bad = good;
    bad.activation = kLutMoeActivationRelu;
    bad.activation_limit = 16.0f;
    EXPECT_EQ(Validate(bad), kLiteRtStatusOk);
  }
}

TEST(LutMoeRecordLayoutTest, TensorScalesAreInRegionZero) {
  // E4M3 block scales come with FP32 per-tensor scales, [2][E], right after
  // the header; region 0 is that rounded up to the alignment.
  const LutMoeRecordLayout layout = ShapeB();
  ASSERT_TRUE(layout.has_tensor_scales());
  EXPECT_EQ(layout.tensor_scales_offset, 128u);
  EXPECT_EQ(layout.tensor_scales_bytes(), 8u * kExperts);
  EXPECT_EQ(layout.header_bytes, 8192u);
  EXPECT_LE(layout.tensor_scales_offset + layout.tensor_scales_bytes(),
            layout.header_bytes);
  // Record 0 starts after region 0.
  EXPECT_EQ(layout.record_offset(0), layout.header_bytes);
  EXPECT_EQ(layout.record_offset(3),
            layout.header_bytes + 3u * uint64_t{layout.record_stride});

  // Region 0 grows with the experts: 128 + 8 * E, rounded up.
  EXPECT_EQ(LutMoeRecordLayout::Canonical(496, 1024, 2688,
                                          kLutMoeCodeFormatE2m1,
                                          kLutMoeScaleFormatE4m3, 16)
                .header_bytes,
            4096u);
  EXPECT_EQ(LutMoeRecordLayout::Canonical(497, 1024, 2688,
                                          kLutMoeCodeFormatE2m1,
                                          kLutMoeScaleFormatE4m3, 16)
                .header_bytes,
            8192u);

  std::string error;
  // The table may be anywhere in region 0 after the header, at a multiple
  // of 16.
  {
    LutMoeRecordLayout other = layout;
    other.tensor_scales_offset = 4096;
    EXPECT_EQ(Validate(other, 0, &error), kLiteRtStatusOk) << error;
    other.tensor_scales_offset = layout.header_bytes - 8 * kExperts;
    EXPECT_EQ(Validate(other, 0, &error), kLiteRtStatusOk) << error;
  }
  // Not over the header, not misaligned, and not beyond region 0.
  for (const uint32_t offset :
       {16u, 112u, 136u, layout.header_bytes - 8 * kExperts + 16,
        layout.header_bytes, 0xfffffff0u}) {
    LutMoeRecordLayout bad = layout;
    bad.tensor_scales_offset = offset;
    EXPECT_EQ(Validate(bad, 0, &error), kLiteRtStatusErrorInvalidArgument)
        << offset;
    EXPECT_NE(error.find("scales"), std::string::npos) << error;
  }
  // A bank without the table has per-tensor scales of 1: offset 0.
  {
    LutMoeRecordLayout none = layout;
    none.tensor_scales_offset = 0;
    EXPECT_FALSE(none.has_tensor_scales());
    EXPECT_EQ(Validate(none, 0, &error), kLiteRtStatusOk) << error;
  }
  // The offset is in the header, and comes back from it.
  LutMoeRecordLayout parsed;
  ASSERT_EQ(Parse(HeaderOf(layout), layout.bank_bytes(), &parsed),
            kLiteRtStatusOk);
  EXPECT_EQ(parsed.tensor_scales_offset, 128u);
}

// What a record source needs of a bank: the records after region 0, read a
// payload at a time.
TEST(LutMoeRecordLayoutTest, GeometryIsTheRecordsAfterRegionZero) {
  for (const LutMoeRecordLayout& layout :
       {ShapeA(), ShapeB(), ShapeB(65536), Small()}) {
    const RecordGeometry geometry = layout.geometry();
    EXPECT_EQ(geometry.base_offset, layout.header_bytes);
    EXPECT_EQ(geometry.record_stride, layout.record_stride);
    EXPECT_EQ(geometry.record_alignment, layout.record_alignment);
    EXPECT_EQ(geometry.num_records, layout.num_experts);
    EXPECT_EQ(geometry.bank_bytes(), layout.bank_bytes());
    EXPECT_EQ(geometry.record_offset(5), layout.record_offset(5));
    // A read takes the payload in blocks of direct I/O, not the padding of a
    // wider alignment.
    EXPECT_GE(geometry.read_bytes, layout.payload_bytes());
    EXPECT_LT(geometry.read_bytes - layout.payload_bytes(), 4096u);
    EXPECT_EQ(geometry.read_bytes % 4096, 0u);
    EXPECT_LE(geometry.read_bytes, layout.record_stride);
    std::string error;
    EXPECT_EQ(ValidateRecordGeometry(geometry, layout.bank_bytes(), &error),
              kLiteRtStatusOk)
        << error;
  }
  EXPECT_EQ(ShapeB(65536).geometry().read_bytes, 3096576u);
  // The small layout: 2 * 8192 bytes of codes and 2 * 256 of scales.
  EXPECT_EQ(Small().payload_bytes(), 16896u);
  EXPECT_EQ(Small().geometry().read_bytes, 20480u);
  EXPECT_EQ(Small().record_stride, 20480u);
}

// The geometry of a bank of the windowed MoE op is what its layout says, and
// a geometry is checked as a layout is.
TEST(RecordGeometryTest, OfAnExpertRecordLayoutAndValidation) {
  const ExpertRecordLayout v1 =
      ExpertRecordLayout::Canonical(24, 16, 8, 2, 1.5f);
  RecordGeometry geometry = RecordGeometryOf(v1);
  EXPECT_EQ(geometry.base_offset, 0u);
  EXPECT_EQ(geometry.record_stride, v1.record_stride);
  EXPECT_EQ(geometry.record_alignment, v1.record_alignment);
  EXPECT_EQ(geometry.num_records, 24u);
  EXPECT_EQ(geometry.read_bytes, v1.payload_bytes());
  EXPECT_EQ(geometry.bank_bytes(), v1.bank_bytes());
  const ExpertRecordLayout v2 =
      ExpertRecordLayout::CanonicalV2(24, 16, 8, 2, 1.5f);
  geometry = RecordGeometryOf(v2);
  EXPECT_EQ(geometry.base_offset, v2.weights_base_offset());
  EXPECT_GT(geometry.base_offset, 0u);
  EXPECT_EQ(geometry.record_offset(7), v2.record_offset(7));
  EXPECT_EQ(geometry.bank_bytes(), v2.bank_bytes());

  std::string error;
  ASSERT_EQ(ValidateRecordGeometry(geometry, v2.bank_bytes(), &error),
            kLiteRtStatusOk)
      << error;
  ASSERT_EQ(ValidateRecordGeometry(geometry, 0, &error), kLiteRtStatusOk);
  EXPECT_EQ(ValidateRecordGeometry(geometry, v2.bank_bytes() + 1, &error),
            kLiteRtStatusErrorInvalidArgument);
  const auto invalid = [&geometry](void (*change)(RecordGeometry*)) {
    RecordGeometry bad = geometry;
    change(&bad);
    return ValidateRecordGeometry(bad, 0, nullptr) ==
           kLiteRtStatusErrorInvalidArgument;
  };
  EXPECT_TRUE(invalid([](RecordGeometry* g) { g->num_records = 0; }));
  EXPECT_TRUE(invalid([](RecordGeometry* g) { g->num_records = 0x80000000u; }));
  EXPECT_TRUE(invalid([](RecordGeometry* g) { g->record_alignment = 1024; }));
  EXPECT_TRUE(invalid([](RecordGeometry* g) { g->record_stride = 0; }));
  EXPECT_TRUE(invalid([](RecordGeometry* g) { g->record_stride += 512; }));
  EXPECT_TRUE(invalid([](RecordGeometry* g) { g->base_offset += 512; }));
  EXPECT_TRUE(invalid([](RecordGeometry* g) { g->read_bytes = 0; }));
  EXPECT_TRUE(invalid(
      [](RecordGeometry* g) { g->read_bytes = g->record_stride + 1; }));
  EXPECT_TRUE(invalid([](RecordGeometry* g) {
    g->base_offset = std::numeric_limits<uint64_t>::max() - 4095;
  }));

  // The layout that stands for a geometry has its counts and no field.
  const ExpertRecordLayout placeholder = PlaceholderLayoutOf(geometry);
  EXPECT_EQ(placeholder.num_experts, 24u);
  EXPECT_EQ(placeholder.record_stride, geometry.record_stride);
  EXPECT_EQ(placeholder.record_alignment, geometry.record_alignment);
  EXPECT_EQ(placeholder.ffw_dim, 0u);
  EXPECT_NE(ValidateExpertRecordLayout(placeholder, 0, nullptr),
            kLiteRtStatusOk);
}

}  // namespace
}  // namespace weight_loader::streaming
