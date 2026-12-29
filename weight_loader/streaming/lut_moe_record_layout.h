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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_LUT_MOE_RECORD_LAYOUT_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_LUT_MOE_RECORD_LAYOUT_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"

// The bank of one MoE layer whose experts are block-scaled lookup-table codes:
// packing "odml.lut_moe_records.v1" (stream_packing.h). One external buffer per
// layer, little-endian:
//
//   region 0   bytes [0, header_bytes): the header below at byte 0, then, at
//              tensor_scales_offset if it is not 0, the per-tensor scales of
//              the experts as FP32 [2][E] (the E scales of the up matrices,
//              then the E of the down matrices), then zeros.
//   records    one record of record_stride bytes per expert, expert e at byte
//              header_bytes + e * record_stride. A record holds four pieces
//              at the offsets that the header gives, and zeros up to
//              record_stride:
//                up_codes    [H][D * bits / 8]
//                down_codes  [D][H * bits / 8]
//                up_scales   [H][D / block]   one scale code per block
//                down_scales [D][H / block]
//              With 4-bit codes a byte holds two codes, the even element in
//              its low nibble.
//
// The bytes of a record are the bytes that the kernels compute from: a record
// that was read is a usable slot, with no conversion.
//
// The header, 128 bytes:
//    0  char[8] magic "ODMLLUTM"          48  u32 payload_bytes
//    8  u32 version = 1                   52  u32 up_codes_offset
//   12  u32 header_bytes                  56  u32 up_scales_offset
//   16  u32 num_experts (E)               60  u32 down_codes_offset
//   20  u32 model_dim (D)                 64  u32 down_scales_offset
//   24  u32 hidden_dim (H)                68  u32 tensor_scales_offset
//   28  u32 code_format                   72  u32 activation, informational
//   32  u32 scale_format                  76  f32 activation_limit, the same
//   36  u32 block                         80  u32 flags = 0
//   40  u32 record_stride                 84  u8[40] zero
//   44  u32 record_alignment             124  u32 CRC-32C of bytes [0, 124)

namespace weight_loader::streaming {

inline constexpr char kLutMoeBankMagic[] = "ODMLLUTM";  // 8 bytes, no NUL.
inline constexpr uint32_t kLutMoeBankVersion = 1;
// The bytes of the header at the start of region 0.
inline constexpr uint32_t kLutMoeBankHeaderStructBytes = 128;
// The alignment of the pieces of a record and of the table of tensor scales.
inline constexpr uint32_t kLutMoePieceAlignment = 16;

// The codes of a weight (code_format). The numbers are those of the header.
inline constexpr uint32_t kLutMoeCodeFormatE2m1 = 1;  // 4 bits
inline constexpr uint32_t kLutMoeCodeFormatE4m3 = 2;  // 8 bits
// The codes of the scale of a block (scale_format).
inline constexpr uint32_t kLutMoeScaleFormatE4m3 = 1;
inline constexpr uint32_t kLutMoeScaleFormatUe8m0 = 2;
// The activation between the two matrices (informational in a bank: the op
// says what the model computes).
inline constexpr uint32_t kLutMoeActivationRelu = 1;
inline constexpr uint32_t kLutMoeActivationReluSquare = 2;

// The bits of a code of `code_format`, 0 if it is not a format.
inline constexpr uint32_t LutMoeCodeBits(uint32_t code_format) {
  return code_format == kLutMoeCodeFormatE2m1
             ? 4u
             : code_format == kLutMoeCodeFormatE4m3 ? 8u : 0u;
}

// Whether the kernels take experts of these formats with this block:
//   E2M1 codes, E4M3 scales, blocks of 16   (per-tensor FP32 scales)
//   E2M1 codes, UE8M0 scales, blocks of 32
//   E4M3 codes, UE8M0 scales, blocks of 32
inline constexpr bool IsLutMoeFormatCombination(uint32_t code_format,
                                                uint32_t scale_format,
                                                uint32_t block) {
  return (code_format == kLutMoeCodeFormatE2m1 &&
          scale_format == kLutMoeScaleFormatE4m3 && block == 16) ||
         (code_format == kLutMoeCodeFormatE2m1 &&
          scale_format == kLutMoeScaleFormatUe8m0 && block == 32) ||
         (code_format == kLutMoeCodeFormatE4m3 &&
          scale_format == kLutMoeScaleFormatUe8m0 && block == 32);
}

// CRC-32C (Castagnoli, reflected, initial value and final xor ~0) of `size`
// bytes: the checksum of the header.
inline uint32_t LutMoeCrc32c(const uint8_t* data, size_t size) {
  uint32_t crc = 0xffffffffu;
  for (size_t i = 0; i < size; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ (0x82f63b78u & (0u - (crc & 1u)));
    }
  }
  return ~crc;
}

// The layout of a bank: what its header says.
struct LutMoeRecordLayout {
  uint32_t num_experts = 0;  // E
  uint32_t model_dim = 0;    // D
  uint32_t hidden_dim = 0;   // H
  uint32_t code_format = 0;
  uint32_t scale_format = 0;
  uint32_t block = 0;
  // Bytes of region 0: a multiple of record_alignment.
  uint32_t header_bytes = 0;
  // Bytes from one record to the next: a multiple of record_alignment.
  uint32_t record_stride = 0;
  // A power-of-two multiple of 4096.
  uint32_t record_alignment = kMinRecordAlignment;
  // Byte offsets of the pieces inside a record: multiples of 16.
  uint32_t up_codes_offset = 0;
  uint32_t up_scales_offset = 0;
  uint32_t down_codes_offset = 0;
  uint32_t down_scales_offset = 0;
  // The byte of region 0 where the FP32 [2][E] per-tensor scales start, a
  // multiple of 16 that is at least 128. 0: the bank has none, and every
  // per-tensor scale is 1.
  uint32_t tensor_scales_offset = 0;
  uint32_t activation = kLutMoeActivationReluSquare;
  float activation_limit = 0.0f;
  uint32_t flags = 0;

  uint32_t code_bits() const { return LutMoeCodeBits(code_format); }
  bool has_tensor_scales() const { return tensor_scales_offset != 0; }

  // Sizes of the pieces, bytes, in 64 bits: a layout with huge dimensions is
  // rejected by ValidateLutMoeRecordLayout() instead of wrapping.
  uint64_t up_codes_bytes() const {
    return uint64_t{hidden_dim} * model_dim * code_bits() / 8;
  }
  uint64_t down_codes_bytes() const { return up_codes_bytes(); }
  uint64_t up_scales_bytes() const {
    return block == 0 ? 0 : uint64_t{hidden_dim} * (model_dim / block);
  }
  uint64_t down_scales_bytes() const {
    return block == 0 ? 0 : uint64_t{model_dim} * (hidden_dim / block);
  }
  // Bytes of the table of per-tensor scales: 8 * E.
  uint64_t tensor_scales_bytes() const { return 8 * uint64_t{num_experts}; }
  // The end of the last piece of a record: the bytes of a record that carry
  // content.
  uint64_t payload_bytes() const {
    return std::max(
        std::max(up_codes_offset + up_codes_bytes(),
                 down_codes_offset + down_codes_bytes()),
        std::max(up_scales_offset + up_scales_bytes(),
                 down_scales_offset + down_scales_bytes()));
  }
  // The byte of the bank where the record of `expert` starts.
  uint64_t record_offset(uint32_t expert) const {
    return header_bytes + uint64_t{expert} * record_stride;
  }
  // Bytes of the bank: region 0 and E records.
  uint64_t bank_bytes() const { return record_offset(num_experts); }

  // What a record source needs of the layout (expert_record_source.h). A read
  // takes the payload rounded up to 4096 bytes, the block of direct I/O.
  RecordGeometry geometry() const {
    RecordGeometry geometry;
    geometry.base_offset = header_bytes;
    geometry.record_stride = record_stride;
    geometry.record_alignment = record_alignment;
    geometry.num_records = num_experts;
    const uint64_t read =
        std::min<uint64_t>((payload_bytes() + kMinRecordAlignment - 1) /
                               kMinRecordAlignment * kMinRecordAlignment,
                           record_stride);
    geometry.read_bytes = static_cast<uint32_t>(read);
    return geometry;
  }

  // The canonical layout: the pieces in the order up_codes, down_codes,
  // up_scales, down_scales, each at the next multiple of 16;
  // record_stride = payload_bytes() rounded up to `record_alignment`;
  // header_bytes = 128 + 8 * E rounded up to `record_alignment`; and the
  // per-tensor scales at byte 128 for E4M3 scales, none for UE8M0 scales. As
  // valid as its arguments: check it with ValidateLutMoeRecordLayout().
  static LutMoeRecordLayout Canonical(
      uint32_t num_experts, uint32_t model_dim, uint32_t hidden_dim,
      uint32_t code_format, uint32_t scale_format, uint32_t block,
      uint32_t record_alignment = kMinRecordAlignment) {
    LutMoeRecordLayout layout;
    layout.num_experts = num_experts;
    layout.model_dim = model_dim;
    layout.hidden_dim = hidden_dim;
    layout.code_format = code_format;
    layout.scale_format = scale_format;
    layout.block = block;
    layout.record_alignment = record_alignment;
    uint64_t next = 0;
    const auto place = [&next](uint64_t bytes) {
      const uint64_t at = RoundUp(next, kLutMoePieceAlignment);
      next = at + bytes;
      return Saturate(at);
    };
    layout.up_codes_offset = place(layout.up_codes_bytes());
    layout.down_codes_offset = place(layout.down_codes_bytes());
    layout.up_scales_offset = place(layout.up_scales_bytes());
    layout.down_scales_offset = place(layout.down_scales_bytes());
    // A size that does not fit 32 bits becomes 0, which is not valid.
    const uint64_t stride = RoundUp(next, record_alignment);
    layout.record_stride = stride > std::numeric_limits<uint32_t>::max()
                               ? 0
                               : static_cast<uint32_t>(stride);
    const uint64_t header =
        RoundUp(kLutMoeBankHeaderStructBytes + layout.tensor_scales_bytes(),
                record_alignment);
    layout.header_bytes = header > std::numeric_limits<uint32_t>::max()
                              ? 0
                              : static_cast<uint32_t>(header);
    layout.tensor_scales_offset = scale_format == kLutMoeScaleFormatE4m3
                                      ? kLutMoeBankHeaderStructBytes
                                      : 0;
    return layout;
  }

 private:
  static uint32_t Saturate(uint64_t value) {
    return value > std::numeric_limits<uint32_t>::max()
               ? std::numeric_limits<uint32_t>::max()
               : static_cast<uint32_t>(value);
  }
  static uint64_t RoundUp(uint64_t value, uint64_t multiple) {
    return multiple <= 1 ? value : (value + multiple - 1) / multiple * multiple;
  }
};

// Checks a layout: the first step of every consumer of a bank.
//   - E, D and H are positive, E fits int32, and D and H are multiples of 64;
//   - the formats and the block are a combination that the kernels take;
//   - record_alignment is a power-of-two multiple of 4096, and record_stride
//     and header_bytes are positive multiples of it;
//   - the four pieces start at multiples of 16, lie inside the record and do
//     not overlap;
//   - the per-tensor scales, if the bank has them, start at a multiple of 16
//     after the header and lie inside region 0;
//   - activation is relu or relu^2, activation_limit is finite and not
//     negative, and flags is 0;
//   - bank_length, unless it is 0 (unknown), equals bank_bytes().
// Returns kLiteRtStatusErrorInvalidArgument and sets `*error` (if given) to
// what is wrong.
inline LiteRtStatus ValidateLutMoeRecordLayout(const LutMoeRecordLayout& layout,
                                               uint64_t bank_length,
                                               std::string* error) {
  const auto fail = [error](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return kLiteRtStatusErrorInvalidArgument;
  };
  if (layout.num_experts == 0 || layout.model_dim == 0 ||
      layout.hidden_dim == 0) {
    return fail(
        "LUT MoE records: num_experts, model_dim and hidden_dim must be "
        "positive");
  }
  if (layout.num_experts >
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return fail("LUT MoE records: num_experts does not fit int32");
  }
  if (layout.model_dim % 64 != 0 || layout.hidden_dim % 64 != 0) {
    return fail("LUT MoE records: model_dim " +
                std::to_string(layout.model_dim) + " and hidden_dim " +
                std::to_string(layout.hidden_dim) +
                " must be multiples of 64");
  }
  if (!IsLutMoeFormatCombination(layout.code_format, layout.scale_format,
                                 layout.block)) {
    return fail("LUT MoE records: code_format " +
                std::to_string(layout.code_format) + ", scale_format " +
                std::to_string(layout.scale_format) + " and block " +
                std::to_string(layout.block) +
                " are not a combination that the kernels take");
  }
  if (!IsValidRecordAlignment(layout.record_alignment)) {
    return fail(
        "LUT MoE records: record_alignment must be a power-of-two multiple "
        "of 4096, got " +
        std::to_string(layout.record_alignment));
  }
  if (layout.record_stride == 0 ||
      layout.record_stride % layout.record_alignment != 0) {
    return fail("LUT MoE records: record_stride " +
                std::to_string(layout.record_stride) +
                " must be a positive multiple of record_alignment " +
                std::to_string(layout.record_alignment));
  }
  if (layout.header_bytes < kLutMoeBankHeaderStructBytes ||
      layout.header_bytes % layout.record_alignment != 0) {
    return fail("LUT MoE records: header_bytes " +
                std::to_string(layout.header_bytes) +
                " must be a positive multiple of record_alignment " +
                std::to_string(layout.record_alignment));
  }
  struct Piece {
    const char* name;
    uint64_t begin;
    uint64_t size;
  };
  std::array<Piece, 4> pieces = {{
      {"up_codes", layout.up_codes_offset, layout.up_codes_bytes()},
      {"down_codes", layout.down_codes_offset, layout.down_codes_bytes()},
      {"up_scales", layout.up_scales_offset, layout.up_scales_bytes()},
      {"down_scales", layout.down_scales_offset, layout.down_scales_bytes()},
  }};
  for (const Piece& piece : pieces) {
    if (piece.begin % kLutMoePieceAlignment != 0) {
      return fail(std::string("LUT MoE records: ") + piece.name +
                  " does not start at a multiple of 16");
    }
    if (piece.size > layout.record_stride ||
        piece.begin > layout.record_stride - piece.size) {
      return fail(std::string("LUT MoE records: ") + piece.name +
                  " does not fit inside record_stride " +
                  std::to_string(layout.record_stride));
    }
  }
  std::sort(pieces.begin(), pieces.end(),
            [](const Piece& a, const Piece& b) { return a.begin < b.begin; });
  for (size_t i = 1; i < pieces.size(); ++i) {
    if (pieces[i - 1].begin + pieces[i - 1].size > pieces[i].begin) {
      return fail(std::string("LUT MoE records: ") + pieces[i - 1].name +
                  " overlaps " + pieces[i].name);
    }
  }
  if (layout.has_tensor_scales()) {
    if (layout.tensor_scales_offset < kLutMoeBankHeaderStructBytes ||
        layout.tensor_scales_offset % kLutMoePieceAlignment != 0) {
      return fail(
          "LUT MoE records: tensor_scales_offset must be a multiple of 16 "
          "that is at least 128, got " +
          std::to_string(layout.tensor_scales_offset));
    }
    if (layout.tensor_scales_bytes() > layout.header_bytes ||
        layout.tensor_scales_offset >
            layout.header_bytes - layout.tensor_scales_bytes()) {
      return fail(
          "LUT MoE records: the per-tensor scales do not fit inside "
          "header_bytes " +
          std::to_string(layout.header_bytes));
    }
  }
  if (layout.activation != kLutMoeActivationRelu &&
      layout.activation != kLutMoeActivationReluSquare) {
    return fail("LUT MoE records: activation must be 1 or 2, got " +
                std::to_string(layout.activation));
  }
  if (!std::isfinite(layout.activation_limit) ||
      layout.activation_limit < 0.0f) {
    return fail(
        "LUT MoE records: activation_limit must be finite and not negative");
  }
  if (layout.flags != 0) {
    return fail("LUT MoE records: flags must be 0, got " +
                std::to_string(layout.flags));
  }
  if (bank_length != 0 && bank_length != layout.bank_bytes()) {
    return fail("LUT MoE records: the bank has " + std::to_string(bank_length) +
                " bytes, expected header_bytes " +
                std::to_string(layout.header_bytes) +
                " + num_experts * record_stride = " +
                std::to_string(layout.bank_bytes()));
  }
  return kLiteRtStatusOk;
}

namespace lut_moe_internal {

inline void PutU32(uint8_t* at, uint32_t value) {
  at[0] = static_cast<uint8_t>(value);
  at[1] = static_cast<uint8_t>(value >> 8);
  at[2] = static_cast<uint8_t>(value >> 16);
  at[3] = static_cast<uint8_t>(value >> 24);
}

inline uint32_t GetU32(const uint8_t* at) {
  return uint32_t{at[0]} | uint32_t{at[1]} << 8 | uint32_t{at[2]} << 16 |
         uint32_t{at[3]} << 24;
}

}  // namespace lut_moe_internal

// Writes the header of a bank of `layout` to the 128 bytes at `header`, with
// its checksum. The layout is written as it is: validate it first.
inline void SerializeLutMoeBankHeader(const LutMoeRecordLayout& layout,
                                      uint8_t* header) {
  using lut_moe_internal::PutU32;
  std::memset(header, 0, kLutMoeBankHeaderStructBytes);
  std::memcpy(header, kLutMoeBankMagic, 8);
  PutU32(header + 8, kLutMoeBankVersion);
  PutU32(header + 12, layout.header_bytes);
  PutU32(header + 16, layout.num_experts);
  PutU32(header + 20, layout.model_dim);
  PutU32(header + 24, layout.hidden_dim);
  PutU32(header + 28, layout.code_format);
  PutU32(header + 32, layout.scale_format);
  PutU32(header + 36, layout.block);
  PutU32(header + 40, layout.record_stride);
  PutU32(header + 44, layout.record_alignment);
  const uint64_t payload = layout.payload_bytes();
  PutU32(header + 48, payload > std::numeric_limits<uint32_t>::max()
                          ? std::numeric_limits<uint32_t>::max()
                          : static_cast<uint32_t>(payload));
  PutU32(header + 52, layout.up_codes_offset);
  PutU32(header + 56, layout.up_scales_offset);
  PutU32(header + 60, layout.down_codes_offset);
  PutU32(header + 64, layout.down_scales_offset);
  PutU32(header + 68, layout.tensor_scales_offset);
  PutU32(header + 72, layout.activation);
  uint32_t limit_bits = 0;
  std::memcpy(&limit_bits, &layout.activation_limit, sizeof(limit_bits));
  PutU32(header + 76, limit_bits);
  PutU32(header + 80, layout.flags);
  PutU32(header + 124, LutMoeCrc32c(header, 124));
}

// Reads the header of a bank from the `size` bytes at `header` (the start of
// region 0), and checks the layout that it describes against `bank_length`
// (0: unknown) with ValidateLutMoeRecordLayout().
//   kLiteRtStatusErrorInvalidArgument  fewer than 128 bytes, another magic or
//                                      version, a checksum that does not
//                                      match, reserved bytes that are not 0,
//                                      a payload_bytes that is not the end of
//                                      the last piece, or a layout that is
//                                      not valid. `*error` (if given) says
//                                      which.
// On success `*layout` is the layout of the bank.
inline LiteRtStatus ParseLutMoeBankHeader(const uint8_t* header, size_t size,
                                          uint64_t bank_length,
                                          LutMoeRecordLayout* layout,
                                          std::string* error) {
  using lut_moe_internal::GetU32;
  const auto fail = [error](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return kLiteRtStatusErrorInvalidArgument;
  };
  if (header == nullptr || layout == nullptr ||
      size < kLutMoeBankHeaderStructBytes) {
    return fail("LUT MoE records: the header needs 128 bytes");
  }
  if (std::memcmp(header, kLutMoeBankMagic, 8) != 0) {
    return fail("LUT MoE records: the bank does not start with \"ODMLLUTM\"");
  }
  if (GetU32(header + 8) != kLutMoeBankVersion) {
    return fail("LUT MoE records: version " +
                std::to_string(GetU32(header + 8)) + " is not supported");
  }
  if (GetU32(header + 124) != LutMoeCrc32c(header, 124)) {
    return fail("LUT MoE records: the checksum of the header does not match");
  }
  for (size_t i = 84; i < 124; ++i) {
    if (header[i] != 0) {
      return fail("LUT MoE records: reserved bytes of the header are not 0");
    }
  }
  LutMoeRecordLayout parsed;
  parsed.header_bytes = GetU32(header + 12);
  parsed.num_experts = GetU32(header + 16);
  parsed.model_dim = GetU32(header + 20);
  parsed.hidden_dim = GetU32(header + 24);
  parsed.code_format = GetU32(header + 28);
  parsed.scale_format = GetU32(header + 32);
  parsed.block = GetU32(header + 36);
  parsed.record_stride = GetU32(header + 40);
  parsed.record_alignment = GetU32(header + 44);
  const uint32_t payload_bytes = GetU32(header + 48);
  parsed.up_codes_offset = GetU32(header + 52);
  parsed.up_scales_offset = GetU32(header + 56);
  parsed.down_codes_offset = GetU32(header + 60);
  parsed.down_scales_offset = GetU32(header + 64);
  parsed.tensor_scales_offset = GetU32(header + 68);
  parsed.activation = GetU32(header + 72);
  const uint32_t limit_bits = GetU32(header + 76);
  std::memcpy(&parsed.activation_limit, &limit_bits, sizeof(limit_bits));
  parsed.flags = GetU32(header + 80);
  if (const LiteRtStatus status =
          ValidateLutMoeRecordLayout(parsed, bank_length, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (payload_bytes != parsed.payload_bytes()) {
    return fail("LUT MoE records: payload_bytes " +
                std::to_string(payload_bytes) +
                " is not the end of the last piece, " +
                std::to_string(parsed.payload_bytes()));
  }
  *layout = parsed;
  return kLiteRtStatusOk;
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_LUT_MOE_RECORD_LAYOUT_H_
