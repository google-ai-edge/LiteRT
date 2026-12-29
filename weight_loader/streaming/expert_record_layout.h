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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_RECORD_LAYOUT_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_RECORD_LAYOUT_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "litert/c/litert_common.h"

namespace weight_loader::streaming {

// The smallest record alignment: the block size that direct I/O needs.
inline constexpr uint32_t kMinRecordAlignment = 4096;

// Whether `alignment` is a power-of-two multiple of 4096 (4096, 8192, 16384,
// ..., 65536, ...).
inline constexpr bool IsValidRecordAlignment(uint32_t alignment) {
  return alignment >= kMinRecordAlignment && (alignment & (alignment - 1)) == 0;
}

// The zero point of the unsigned codes when a model does not say: 1.5 for
// 2-bit codes, 8 for 4-bit codes.
inline constexpr float DefaultWeightZeroPointOffset(uint32_t weight_bits) {
  return weight_bits == 4 ? 8.0f : 1.5f;
}

// The formats of a bank of expert records (ExpertRecordLayout::record_format).
//   1  packing "odml.expert_records.v1": a record holds the codes and the
//      scales of its expert.
//   2  packing "odml.expert_records.v2": the scales of every expert are in one
//      table at the start of the bank, and a record holds codes only.
inline constexpr uint32_t kExpertRecordFormatV1 = 1;
inline constexpr uint32_t kExpertRecordFormatV2 = 2;

// The layout of the records of one bank with packing "odml.expert_records.v1"
// (record_format 1) or "odml.expert_records.v2" (record_format 2).
//
// Format 1. A bank holds one record of `record_stride` bytes per expert,
// expert e at byte e * record_stride of the bank. A record holds, for one
// expert:
//
//   gate_packed  F * L * weight_bits / 8 bytes: the codes of W_gate [F, L]
//   down_packed  L * F * weight_bits / 8 bytes: the codes of W_down [L, F]
//   gate_scale   2 * F bytes: one IEEE-754 binary16 per row of W_gate
//   down_scale   2 * L bytes: one IEEE-754 binary16 per row of W_down
//
// and padding up to `record_stride`, which readers ignore. Everything is
// little-endian and row-major. A row of codes starts on a byte; column c of
// a row is bits [weight_bits * (c % n), weight_bits * (c % n + 1)) of byte
// c / n of the row, with n = 8 / weight_bits (the first column is in the low
// bits). A code u is unsigned, and the weight it stands for is
// (u - weight_zero_point_offset) * scale of its row.
//
// Format 2. The same codes and scales, with the scales of all experts apart
// from the codes:
//
//   scale table     bytes [0, weights_base_offset()) of the bank: one entry
//                   of scale_entry_bytes() = 2 * F + 2 * L bytes per expert,
//                   expert e at byte e * scale_entry_bytes(), then zero
//                   padding up to a multiple of `record_alignment`. An entry
//                   holds gate_scale at `gate_scale_offset` and down_scale at
//                   `down_scale_offset` of the entry.
//   weight records  one record of `record_stride` bytes per expert, expert e
//                   at byte record_offset(e) of the bank. A record holds
//                   gate_packed at `gate_packed_offset` and down_packed at
//                   `down_packed_offset` of the record, and padding up to
//                   `record_stride`.
struct ExpertRecordLayout {
  uint32_t num_experts = 0;  // E
  uint32_t ffw_dim = 0;      // F
  uint32_t latent_dim = 0;   // L
  uint32_t weight_bits = 2;  // 2 or 4
  float weight_zero_point_offset = 1.5f;
  // Bytes from one record to the next: a multiple of `record_alignment`.
  uint32_t record_stride = 0;
  // A power-of-two multiple of 4096. Records are read into memory that is
  // aligned to it.
  uint32_t record_alignment = kMinRecordAlignment;
  // Byte offsets of the fields inside a record. With format 2 the two scale
  // offsets are offsets inside a scale entry.
  uint32_t gate_packed_offset = 0;
  uint32_t down_packed_offset = 0;
  uint32_t gate_scale_offset = 0;
  uint32_t down_scale_offset = 0;
  // kExpertRecordFormatV1 or kExpertRecordFormatV2.
  uint32_t record_format = kExpertRecordFormatV1;

  // Whether the scales are in a table of the bank (format 2) and not in the
  // records.
  bool resident_scales() const {
    return record_format == kExpertRecordFormatV2;
  }
  // Format 2: the bytes of the scales of one expert, 2 * F + 2 * L. 0 for a
  // bank without a scale table.
  uint32_t scale_entry_bytes() const {
    return resident_scales()
               ? Saturate(2 * uint64_t{ffw_dim} + 2 * uint64_t{latent_dim})
               : 0u;
  }
  // Format 2: the bytes of the scale entries of all experts, without the
  // padding that follows them. 0 for a bank without a scale table.
  uint64_t scale_table_bytes() const {
    return uint64_t{num_experts} * scale_entry_bytes();
  }
  // The byte of the bank where the record of expert 0 starts. Format 2:
  // scale_table_bytes() rounded up to `record_alignment`. Format 1: 0.
  uint64_t weights_base_offset() const {
    return resident_scales() ? RoundUp(scale_table_bytes(), record_alignment)
                             : 0u;
  }
  // The byte of the bank where the record of `expert` starts.
  uint64_t record_offset(uint32_t expert) const {
    return SaturatingAdd(weights_base_offset(),
                         uint64_t{expert} * record_stride);
  }

  // Sizes of the fields, bytes. A size that does not fit 32 bits saturates,
  // which ValidateExpertRecordLayout() then rejects.
  uint32_t gate_packed_bytes() const { return PackedBytes(); }
  uint32_t down_packed_bytes() const { return PackedBytes(); }
  uint32_t gate_scale_bytes() const { return Saturate(2 * uint64_t{ffw_dim}); }
  uint32_t down_scale_bytes() const {
    return Saturate(2 * uint64_t{latent_dim});
  }
  // Bytes of one row of codes of W_gate (L columns) and of W_down (F columns).
  uint32_t gate_row_bytes() const {
    return Saturate(uint64_t{latent_dim} * weight_bits / 8);
  }
  uint32_t down_row_bytes() const {
    return Saturate(uint64_t{ffw_dim} * weight_bits / 8);
  }
  // The end of the last field of a record: the bytes of a record that carry
  // content. With format 2 a record has the two fields of codes only.
  uint32_t payload_bytes() const {
    uint64_t end = std::max(uint64_t{gate_packed_offset} + gate_packed_bytes(),
                            uint64_t{down_packed_offset} + down_packed_bytes());
    if (!resident_scales()) {
      end = std::max(
          end, std::max(uint64_t{gate_scale_offset} + gate_scale_bytes(),
                        uint64_t{down_scale_offset} + down_scale_bytes()));
    }
    return Saturate(end);
  }
  // The bytes at the start of a record that a consumer has to have to read
  // every field: payload_bytes() rounded up to a multiple of 64, and at most
  // record_stride. The rest of the record is padding.
  uint32_t active_payload_bytes() const {
    const uint64_t rounded = (uint64_t{payload_bytes()} + 63) / 64 * 64;
    return static_cast<uint32_t>(std::min<uint64_t>(rounded, record_stride));
  }
  // The bytes at the start of a record that are read from storage and copied
  // to a device in place of the whole record: payload_bytes() rounded up to a
  // multiple of 4096, the block of direct I/O, and at most record_stride.
  uint32_t aligned_payload_bytes() const {
    return static_cast<uint32_t>(std::min<uint64_t>(
        RoundUp(payload_bytes(), kMinRecordAlignment), record_stride));
  }
  // Bytes of the bank: E * record_stride, after the scale table if the bank
  // has one.
  uint64_t bank_bytes() const {
    return SaturatingAdd(weights_base_offset(),
                         uint64_t{num_experts} * record_stride);
  }

  // The canonical layout of format 1: the fields in the order gate_packed,
  // down_packed, gate_scale, down_scale with no gaps, and record_stride =
  // payload_bytes() rounded up to `record_alignment`. The result is as valid
  // as the arguments: check it with ValidateExpertRecordLayout().
  static ExpertRecordLayout Canonical(
      uint32_t num_experts, uint32_t ffw_dim, uint32_t latent_dim,
      uint32_t weight_bits, float zero_point_offset,
      uint32_t record_alignment = kMinRecordAlignment) {
    return CanonicalOfFormat(kExpertRecordFormatV1, num_experts, ffw_dim,
                             latent_dim, weight_bits, zero_point_offset,
                             record_alignment);
  }

  // The canonical layout of format 2: a record holds gate_packed, then
  // down_packed, and record_stride = payload_bytes() rounded up to
  // `record_alignment`; a scale entry holds gate_scale, then down_scale. As
  // valid as the arguments, like Canonical().
  static ExpertRecordLayout CanonicalV2(
      uint32_t num_experts, uint32_t ffw_dim, uint32_t latent_dim,
      uint32_t weight_bits, float zero_point_offset,
      uint32_t record_alignment = kMinRecordAlignment) {
    return CanonicalOfFormat(kExpertRecordFormatV2, num_experts, ffw_dim,
                             latent_dim, weight_bits, zero_point_offset,
                             record_alignment);
  }

  // Puts the four fields in the canonical order of `record_format` with no
  // gaps. Format 1: gate_packed, down_packed, gate_scale, down_scale in the
  // record. Format 2: gate_packed, down_packed in the record, and gate_scale,
  // down_scale in the scale entry.
  void SetCanonicalOffsets() {
    gate_packed_offset = 0;
    down_packed_offset = Saturate(uint64_t{gate_packed_bytes()});
    if (resident_scales()) {
      gate_scale_offset = 0;
      down_scale_offset = gate_scale_bytes();
      return;
    }
    gate_scale_offset =
        Saturate(uint64_t{down_packed_offset} + down_packed_bytes());
    down_scale_offset =
        Saturate(uint64_t{gate_scale_offset} + gate_scale_bytes());
  }

 private:
  static ExpertRecordLayout CanonicalOfFormat(
      uint32_t record_format, uint32_t num_experts, uint32_t ffw_dim,
      uint32_t latent_dim, uint32_t weight_bits, float zero_point_offset,
      uint32_t record_alignment) {
    ExpertRecordLayout layout;
    layout.num_experts = num_experts;
    layout.ffw_dim = ffw_dim;
    layout.latent_dim = latent_dim;
    layout.weight_bits = weight_bits;
    layout.weight_zero_point_offset = zero_point_offset;
    layout.record_alignment = record_alignment;
    layout.record_format = record_format;
    layout.SetCanonicalOffsets();
    const uint64_t stride = RoundUp(layout.payload_bytes(), record_alignment);
    // A stride that does not fit 32 bits becomes 0, which is invalid.
    layout.record_stride = stride > std::numeric_limits<uint32_t>::max()
                               ? 0
                               : static_cast<uint32_t>(stride);
    return layout;
  }

  static uint32_t Saturate(uint64_t value) {
    return value > std::numeric_limits<uint32_t>::max()
               ? std::numeric_limits<uint32_t>::max()
               : static_cast<uint32_t>(value);
  }
  // `value` rounded up to a multiple of `multiple` (0 counts as 1). Saturates
  // instead of wrapping.
  static uint64_t RoundUp(uint64_t value, uint64_t multiple) {
    if (multiple <= 1) return value;
    const uint64_t remainder = value % multiple;
    return remainder == 0 ? value : SaturatingAdd(value, multiple - remainder);
  }
  static uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b
               ? std::numeric_limits<uint64_t>::max()
               : a + b;
  }
  uint32_t PackedBytes() const {
    // F and L are below 2^32 and weight_bits is small in a layout that can be
    // valid; the product of the two dimensions fits 64 bits.
    const uint64_t codes = uint64_t{ffw_dim} * latent_dim;
    if (weight_bits == 0 ||
        codes > std::numeric_limits<uint64_t>::max() / weight_bits) {
      return weight_bits == 0 ? 0 : std::numeric_limits<uint32_t>::max();
    }
    return Saturate(codes * weight_bits / 8);
  }
};

// Checks a layout: the first step of every consumer of a bank.
//   - E, F and L are positive, and weight_bits is 2 or 4;
//   - L and F are multiples of 8 / weight_bits (rows of codes are whole bytes);
//   - weight_zero_point_offset is finite;
//   - record_alignment is a power-of-two multiple of 4096 and record_stride a
//     positive multiple of it;
//   - record_format is 1 or 2;
//   - format 1: the four fields lie inside the record and do not overlap;
//   - format 2: the two fields of codes lie inside the record and do not
//     overlap, and the two fields of scales lie inside the scale entry and do
//     not overlap;
//   - bank_length, unless it is 0 (unknown), equals bank_bytes().
// Returns kLiteRtStatusErrorInvalidArgument and sets `*error` (if given) to
// what is wrong.
inline LiteRtStatus ValidateExpertRecordLayout(const ExpertRecordLayout& layout,
                                               uint64_t bank_length,
                                               std::string* error) {
  const auto fail = [error](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return kLiteRtStatusErrorInvalidArgument;
  };
  if (layout.num_experts == 0 || layout.ffw_dim == 0 ||
      layout.latent_dim == 0) {
    return fail(
        "expert records: num_experts, expert_ffw_dim and latent_dim "
        "must be positive");
  }
  if (layout.num_experts >
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return fail("expert records: num_experts does not fit int32");
  }
  if (layout.weight_bits != 2 && layout.weight_bits != 4) {
    return fail("expert records: weight_bits must be 2 or 4, got " +
                std::to_string(layout.weight_bits));
  }
  const uint32_t codes_per_byte = 8 / layout.weight_bits;
  if (layout.latent_dim % codes_per_byte != 0 ||
      layout.ffw_dim % codes_per_byte != 0) {
    return fail(
        "expert records: latent_dim and expert_ffw_dim must be "
        "multiples of " +
        std::to_string(codes_per_byte));
  }
  if (!std::isfinite(layout.weight_zero_point_offset)) {
    return fail("expert records: weight_zero_point_offset must be finite");
  }
  if (!IsValidRecordAlignment(layout.record_alignment)) {
    return fail(
        "expert records: record_alignment must be a power-of-two "
        "multiple of 4096, got " +
        std::to_string(layout.record_alignment));
  }
  if (layout.record_stride == 0 ||
      layout.record_stride % layout.record_alignment != 0) {
    return fail("expert records: record_stride " +
                std::to_string(layout.record_stride) +
                " must be a positive multiple of record_alignment " +
                std::to_string(layout.record_alignment));
  }
  if (layout.record_format != kExpertRecordFormatV1 &&
      layout.record_format != kExpertRecordFormatV2) {
    return fail("expert records: record_format must be 1 or 2, got " +
                std::to_string(layout.record_format));
  }
  struct Field {
    const char* name;
    uint64_t begin;
    uint64_t size;
  };
  // The `count` fields at `fields` lie inside `limit` bytes, which `where`
  // names, and do not overlap. Sorts them by where they begin.
  const auto check_fields = [&fail](Field* fields, size_t count, uint64_t limit,
                                    const std::string& where) {
    for (size_t i = 0; i < count; ++i) {
      if (fields[i].size > limit || fields[i].begin > limit - fields[i].size) {
        return fail(std::string("expert records: ") + fields[i].name +
                    " does not fit inside " + where);
      }
    }
    std::sort(fields, fields + count, [](const Field& a, const Field& b) {
      return a.begin < b.begin;
    });
    for (size_t i = 1; i < count; ++i) {
      if (fields[i - 1].begin + fields[i - 1].size > fields[i].begin) {
        return fail(std::string("expert records: ") + fields[i - 1].name +
                    " overlaps " + fields[i].name);
      }
    }
    return kLiteRtStatusOk;
  };
  // Sizes are computed in 64 bits here, so that a huge dimension is rejected
  // instead of wrapping.
  const uint64_t packed_bytes =
      uint64_t{layout.ffw_dim} * layout.latent_dim * layout.weight_bits / 8;
  // The fields of codes first, then the fields of scales.
  std::array<Field, 4> fields = {{
      {"gate_packed", layout.gate_packed_offset, packed_bytes},
      {"down_packed", layout.down_packed_offset, packed_bytes},
      {"gate_scale", layout.gate_scale_offset, 2 * uint64_t{layout.ffw_dim}},
      {"down_scale", layout.down_scale_offset, 2 * uint64_t{layout.latent_dim}},
  }};
  const std::string record =
      "record_stride " + std::to_string(layout.record_stride);
  if (!layout.resident_scales()) {
    if (auto status = check_fields(fields.data(), 4, layout.record_stride,
                                   record);
        status != kLiteRtStatusOk) {
      return status;
    }
    if (bank_length != 0 && bank_length != layout.bank_bytes()) {
      return fail("expert records: the bank has " +
                  std::to_string(bank_length) +
                  " bytes, expected num_experts * record_stride = " +
                  std::to_string(layout.bank_bytes()));
    }
    return kLiteRtStatusOk;
  }
  // Format 2: the codes in the record, the scales in the scale entry.
  const uint64_t scale_entry =
      2 * uint64_t{layout.ffw_dim} + 2 * uint64_t{layout.latent_dim};
  if (scale_entry > std::numeric_limits<uint32_t>::max()) {
    return fail("expert records: the scale entry of " +
                std::to_string(scale_entry) + " bytes does not fit 32 bits");
  }
  if (auto status =
          check_fields(fields.data(), 2, layout.record_stride, record);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (auto status = check_fields(
          fields.data() + 2, 2, scale_entry,
          "the scale entry of " + std::to_string(scale_entry) + " bytes");
      status != kLiteRtStatusOk) {
    return status;
  }
  if (bank_length != 0 && bank_length != layout.bank_bytes()) {
    return fail("expert records: the bank has " + std::to_string(bank_length) +
                " bytes, expected weights_base_offset " +
                std::to_string(layout.weights_base_offset()) +
                " + num_experts * record_stride = " +
                std::to_string(layout.bank_bytes()));
  }
  return kLiteRtStatusOk;
}

// Sets `layout->record_format` to the format whose bank of this layout has
// `bank_length` bytes: 1 for E * record_stride, 2 for that after a scale table
// (the scale entries of the E experts rounded up to record_alignment). The
// two lengths differ for every layout with experts and scales, so the answer
// is the only one. Returns false, and leaves the layout as it is, if the
// length is neither: for a consumer that is told the fields of a layout and
// the length of its bank, but not its format.
inline bool InferExpertRecordFormat(ExpertRecordLayout* layout,
                                    uint64_t bank_length) {
  if (layout == nullptr) {
    return false;
  }
  ExpertRecordLayout probe = *layout;
  probe.record_format = kExpertRecordFormatV1;
  if (bank_length == probe.bank_bytes()) {
    layout->record_format = kExpertRecordFormatV1;
    return true;
  }
  probe.record_format = kExpertRecordFormatV2;
  if (bank_length == probe.bank_bytes()) {
    layout->record_format = kExpertRecordFormatV2;
    return true;
  }
  return false;
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_RECORD_LAYOUT_H_
