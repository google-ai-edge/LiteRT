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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_SYNTHETIC_EXPERT_BANK_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_SYNTHETIC_EXPERT_BANK_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/packed_expert_codec.h"

// Test utilities: banks of expert records with deterministic content.
//
// The record of expert e of a bank with seed s depends only on (s, e) and the
// layout, and is the same on every platform, so a test can check any record
// that a reader or a device returns without holding the bank, and a bank with
// many experts needs no memory.

namespace weight_loader::streaming::stream_testing {

// A small deterministic generator (SplitMix64).
class SyntheticRandom {
 public:
  explicit SyntheticRandom(uint64_t seed) : state_(seed) {}

  uint64_t Next() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  // Uniform in [0, 1).
  float NextFloat() {
    return static_cast<float>(Next() >> 40) * (1.0f / 16777216.0f);
  }

  // Uniform in [low, high).
  float NextFloat(float low, float high) {
    return low + (high - low) * NextFloat();
  }

 private:
  uint64_t state_;
};

// Generates the deterministic codes and scales of `expert` of the bank with
// `seed` using identical RNG draws for formats 1 and 2 so a v2 bank carries
// the exact same expert weights as the corresponding v1 bank.
// `weight_dst` (if non-null) receives `layout.record_stride` zero-padded bytes
// with gate_packed and down_packed; `scale_dst` (if non-null) receives
// gate_scale and down_scale at `gate_scale_offset` / `down_scale_offset`.
inline void FillSyntheticExpertParts(const ExpertRecordLayout& layout,
                                     uint64_t seed, uint32_t expert,
                                     uint8_t* weight_dst, uint8_t* scale_dst) {
  if (weight_dst != nullptr) {
    std::memset(weight_dst, 0, layout.record_stride);
  }
  SyntheticRandom random(seed * 0x100000001B3ull + expert + 1);
  const auto fill_or_skip_bytes = [&random](uint8_t* bytes, size_t size) {
    size_t i = 0;
    while (i < size) {
      uint64_t word = random.Next();
      for (int b = 0; b < 8 && i < size; ++b, ++i) {
        if (bytes != nullptr) {
          bytes[i] = static_cast<uint8_t>(word & 0xFF);
        }
        word >>= 8;
      }
    }
  };
  fill_or_skip_bytes(
      weight_dst != nullptr ? weight_dst + layout.gate_packed_offset : nullptr,
      layout.gate_packed_bytes());
  fill_or_skip_bytes(
      weight_dst != nullptr ? weight_dst + layout.down_packed_offset : nullptr,
      layout.down_packed_bytes());
  if (scale_dst == nullptr) {
    return;
  }
  // The spread of (code - zero point) grows with the code range.
  const float code_spread = layout.weight_bits == 4 ? 4.0f : 1.0f;
  const float gate_norm =
      1.0f / (code_spread * std::sqrt(static_cast<float>(layout.latent_dim)));
  const float down_norm =
      1.0f / (code_spread * std::sqrt(static_cast<float>(layout.ffw_dim)));
  for (uint32_t f = 0; f < layout.ffw_dim; ++f) {
    StoreLittleEndian16(scale_dst + layout.gate_scale_offset + 2 * size_t{f},
                        FloatToFp16(random.NextFloat(0.5f, 1.5f) * gate_norm));
  }
  for (uint32_t l = 0; l < layout.latent_dim; ++l) {
    StoreLittleEndian16(scale_dst + layout.down_scale_offset + 2 * size_t{l},
                        FloatToFp16(random.NextFloat(0.5f, 1.5f) * down_norm));
  }
}

// Writes the record of `expert` of the bank with `seed` to `dst`
// (`layout.record_stride` bytes): for format 1, codes and scales; for format 2,
// codes only (scales live in the resident scale table). Zeros elsewhere.
inline void FillSyntheticExpertRecord(const ExpertRecordLayout& layout,
                                      uint64_t seed, uint32_t expert,
                                      uint8_t* dst) {
  FillSyntheticExpertParts(layout, seed, expert, dst,
                           layout.resident_scales() ? nullptr : dst);
}

// Writes the scale entry (`layout.scale_entry_bytes()` bytes) of `expert` for
// a format-2 layout. Does nothing for format 1.
inline void FillSyntheticExpertScaleEntry(const ExpertRecordLayout& layout,
                                          uint64_t seed, uint32_t expert,
                                          uint8_t* dst) {
  if (!layout.resident_scales()) return;
  std::memset(dst, 0, layout.scale_entry_bytes());
  FillSyntheticExpertParts(layout, seed, expert, /*weight_dst=*/nullptr, dst);
}

// Region 0 of a format-2 bank (`layout.weights_base_offset()` bytes, zero
// padded after `layout.scale_table_bytes()`). Empty for format 1.
inline std::vector<uint8_t> MakeSyntheticExpertScaleTable(
    const ExpertRecordLayout& layout, uint64_t seed) {
  std::vector<uint8_t> table(layout.weights_base_offset(), 0);
  if (!layout.resident_scales()) return table;
  const size_t entry_bytes = layout.scale_entry_bytes();
  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    FillSyntheticExpertScaleEntry(layout, seed, e,
                                  table.data() + size_t{e} * entry_bytes);
  }
  return table;
}

// The record of `expert` of the bank with `seed`.
inline std::vector<uint8_t> MakeSyntheticExpertRecord(
    const ExpertRecordLayout& layout, uint64_t seed, uint32_t expert) {
  std::vector<uint8_t> record(layout.record_stride);
  FillSyntheticExpertRecord(layout, seed, expert, record.data());
  return record;
}

// All of the bank with `seed`: `layout.bank_bytes()` bytes (including region 0
// for format 2).
inline std::vector<uint8_t> MakeSyntheticExpertBank(
    const ExpertRecordLayout& layout, uint64_t seed) {
  std::vector<uint8_t> bank(layout.bank_bytes(), 0);
  if (layout.resident_scales()) {
    const size_t entry_bytes = layout.scale_entry_bytes();
    for (uint32_t e = 0; e < layout.num_experts; ++e) {
      FillSyntheticExpertParts(layout, seed, e,
                               bank.data() + layout.record_offset(e),
                               bank.data() + size_t{e} * entry_bytes);
    }
    return bank;
  }
  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    FillSyntheticExpertRecord(layout, seed, e,
                              bank.data() + size_t{e} * layout.record_stride);
  }
  return bank;
}

// The byte that WriteSyntheticExpertBankFile() puts around the bank.
inline constexpr uint8_t kSyntheticBankFillByte = 0xA5;

// Writes a file that holds `leading_bytes` filler bytes, the bank with `seed`,
// then `trailing_bytes` filler bytes, so the bank starts at offset
// `leading_bytes`. Returns false if the file cannot be written.
inline bool WriteSyntheticExpertBankFile(const std::string& path,
                                         const ExpertRecordLayout& layout,
                                         uint64_t seed,
                                         uint64_t leading_bytes = 0,
                                         uint64_t trailing_bytes = 0) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  bool ok = true;
  const auto write_bytes = [&](uint8_t fill, uint64_t size) {
    const std::vector<uint8_t> chunk_buf(4096, fill);
    while (ok && size > 0) {
      const size_t chunk = size < chunk_buf.size() ? static_cast<size_t>(size)
                                                   : chunk_buf.size();
      ok = std::fwrite(chunk_buf.data(), 1, chunk, file) == chunk;
      size -= chunk;
    }
  };
  write_bytes(kSyntheticBankFillByte, leading_bytes);
  if (layout.resident_scales()) {
    std::vector<uint8_t> entry(layout.scale_entry_bytes());
    for (uint32_t e = 0; ok && e < layout.num_experts; ++e) {
      FillSyntheticExpertScaleEntry(layout, seed, e, entry.data());
      ok = std::fwrite(entry.data(), 1, entry.size(), file) == entry.size();
    }
    const uint64_t pad =
        layout.weights_base_offset() - layout.scale_table_bytes();
    write_bytes(0, pad);
  }
  std::vector<uint8_t> record(layout.record_stride);
  for (uint32_t e = 0; ok && e < layout.num_experts; ++e) {
    FillSyntheticExpertRecord(layout, seed, e, record.data());
    ok = std::fwrite(record.data(), 1, record.size(), file) == record.size();
  }
  write_bytes(kSyntheticBankFillByte, trailing_bytes);
  if (std::fclose(file) != 0) {
    ok = false;
  }
  return ok;
}

// The weights of one expert as dense float matrices, decoded from its record
// without the helpers that the reference uses: gate [F, L] and down [L, F],
// row-major, each weight (code - zero point) * scale of its row.
struct DenseExpert {
  std::vector<float> gate;  // [F * L]
  std::vector<float> down;  // [L * F]
};

inline DenseExpert DecodeDenseExpert(const ExpertRecordLayout& layout,
                                     const uint8_t* record) {
  const size_t ffw = layout.ffw_dim;
  const size_t latent = layout.latent_dim;
  const uint32_t bits = layout.weight_bits;
  const uint32_t mask = (1u << bits) - 1;
  // Bit position of column c in a row of codes: columns are packed from the
  // lowest bit of the first byte upward.
  const auto code = [&](const uint8_t* row, size_t column) {
    const size_t bit = column * bits;
    return static_cast<float>((row[bit / 8] >> (bit % 8)) & mask);
  };
  const auto scale = [](const uint8_t* scales, size_t index) {
    return Fp16ToFloat(static_cast<uint16_t>(
        scales[2 * index] |
        (static_cast<uint16_t>(scales[2 * index + 1]) << 8)));
  };
  DenseExpert dense;
  dense.gate.resize(ffw * latent);
  dense.down.resize(latent * ffw);
  const size_t gate_row_bytes = latent * bits / 8;
  const size_t down_row_bytes = ffw * bits / 8;
  for (size_t f = 0; f < ffw; ++f) {
    const uint8_t* row =
        record + layout.gate_packed_offset + f * gate_row_bytes;
    const float row_scale = scale(record + layout.gate_scale_offset, f);
    for (size_t l = 0; l < latent; ++l) {
      dense.gate[f * latent + l] =
          (code(row, l) - layout.weight_zero_point_offset) * row_scale;
    }
  }
  for (size_t l = 0; l < latent; ++l) {
    const uint8_t* row =
        record + layout.down_packed_offset + l * down_row_bytes;
    const float row_scale = scale(record + layout.down_scale_offset, l);
    for (size_t f = 0; f < ffw; ++f) {
      dense.down[l * ffw + f] =
          (code(row, f) - layout.weight_zero_point_offset) * row_scale;
    }
  }
  return dense;
}

// Memory aligned to `alignment` (a power of two), as a record destination
// must be. Zero-filled.
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  AlignedBuffer(size_t size, size_t alignment)
      : size_(size), alignment_(alignment) {
    data_ = static_cast<uint8_t*>(
        ::operator new(size == 0 ? 1 : size, std::align_val_t(alignment)));
    std::memset(data_, 0, size);
  }
  ~AlignedBuffer() { Free(); }

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(other.data_), size_(other.size_), alignment_(other.alignment_) {
    other.data_ = nullptr;
    other.size_ = 0;
  }
  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      Free();
      data_ = other.data_;
      size_ = other.size_;
      alignment_ = other.alignment_;
      other.data_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  uint8_t* data() { return data_; }
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  void Free() {
    if (data_ != nullptr) {
      ::operator delete(data_, std::align_val_t(alignment_));
      data_ = nullptr;
    }
  }

  uint8_t* data_ = nullptr;
  size_t size_ = 0;
  size_t alignment_ = 1;
};

}  // namespace weight_loader::streaming::stream_testing

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_SYNTHETIC_EXPERT_BANK_H_
