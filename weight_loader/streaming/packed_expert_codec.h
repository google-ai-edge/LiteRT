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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_PACKED_EXPERT_CODEC_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_PACKED_EXPERT_CODEC_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

// The encodings inside an expert record (expert_record_layout.h): sub-byte
// unsigned codes and IEEE-754 binary16 scales. Plain functions with no state,
// written so that they give the same result on every platform.

namespace weight_loader::streaming {

// The code of `column` in a row of packed codes that starts at `bytes`.
// `weight_bits` is 2 or 4. Column c is bits
// [weight_bits * (c % n), weight_bits * (c % n + 1)) of byte c / n, with
// n = 8 / weight_bits: the first column of a byte is in its low bits.
inline uint32_t UnpackCode(const uint8_t* bytes, size_t column,
                           uint32_t weight_bits) {
  if (weight_bits == 2) {
    return (bytes[column >> 2] >> ((column & 3) * 2)) & 0x3u;
  }
  return (bytes[column >> 1] >> ((column & 1) * 4)) & 0xFu;
}

// Stores `code` (its low `weight_bits` bits) as the code of `column`; the
// inverse of UnpackCode().
inline void PackCode(uint8_t* bytes, size_t column, uint32_t weight_bits,
                     uint32_t code) {
  if (weight_bits == 2) {
    const unsigned shift = (column & 3) * 2;
    uint8_t& byte = bytes[column >> 2];
    byte = static_cast<uint8_t>((byte & ~(0x3u << shift)) |
                                ((code & 0x3u) << shift));
    return;
  }
  const unsigned shift = (column & 1) * 4;
  uint8_t& byte = bytes[column >> 1];
  byte = static_cast<uint8_t>((byte & ~(0xFu << shift)) |
                              ((code & 0xFu) << shift));
}

// The value of an IEEE-754 binary16. Exact: every binary16 is a float.
inline float Fp16ToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  uint32_t exponent = (half >> 10) & 0x1Fu;
  uint32_t mantissa = half & 0x3FFu;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;  // Zero.
    } else {
      // Subnormal: mantissa * 2^-24. Normalize it.
      uint32_t shift = 0;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        ++shift;
      }
      mantissa &= 0x3FFu;
      bits = sign | ((113 - shift) << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7F800000u | (mantissa << 13);  // Infinity or NaN.
  } else {
    bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// The binary16 nearest to `value` (ties to even). Overflow gives infinity.
inline uint16_t FloatToFp16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t float_exponent = (bits >> 23) & 0xFFu;
  uint32_t mantissa = bits & 0x7FFFFFu;
  if (float_exponent == 0xFF) {
    // Infinity, or NaN (kept a NaN).
    return static_cast<uint16_t>(
        sign | 0x7C00u | (mantissa != 0 ? (0x200u | (mantissa >> 13)) : 0));
  }
  const int exponent = static_cast<int>(float_exponent) - 127 + 15;
  if (exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exponent <= 0) {
    // Zero, or a result that is subnormal as a binary16.
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exponent);  // [14, 24]
    uint32_t half = mantissa >> shift;
    const uint32_t remainder = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half & 1u) != 0)) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t remainder = mantissa & 0x1FFFu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (half & 1u) != 0)) {
    ++half;  // May carry into the exponent, up to infinity: both are right.
  }
  return static_cast<uint16_t>(sign | half);
}

// A little-endian 16-bit value at `bytes` (any alignment, any host order).
inline uint16_t LoadLittleEndian16(const uint8_t* bytes) {
  return static_cast<uint16_t>(bytes[0] |
                               (static_cast<uint16_t>(bytes[1]) << 8));
}

inline void StoreLittleEndian16(uint8_t* bytes, uint16_t value) {
  bytes[0] = static_cast<uint8_t>(value & 0xFFu);
  bytes[1] = static_cast<uint8_t>(value >> 8);
}

// Scale `index` of a field of binary16 scales that starts at `scales`.
inline float LoadFp16Scale(const uint8_t* scales, size_t index) {
  return Fp16ToFloat(LoadLittleEndian16(scales + 2 * index));
}

// Decodes one row of `columns` packed codes to
// out[c] = (code(c) - zero_point_offset) * scale.
inline void DequantizeRow(const uint8_t* packed_row, size_t columns,
                          uint32_t weight_bits, float zero_point_offset,
                          float scale, float* out) {
  if (weight_bits == 2) {
    size_t c = 0;
    for (; c + 4 <= columns; c += 4) {
      const uint32_t byte = packed_row[c >> 2];
      out[c] = (static_cast<float>(byte & 0x3u) - zero_point_offset) * scale;
      out[c + 1] =
          (static_cast<float>((byte >> 2) & 0x3u) - zero_point_offset) * scale;
      out[c + 2] =
          (static_cast<float>((byte >> 4) & 0x3u) - zero_point_offset) * scale;
      out[c + 3] =
          (static_cast<float>((byte >> 6) & 0x3u) - zero_point_offset) * scale;
    }
    for (; c < columns; ++c) {
      out[c] = (static_cast<float>(UnpackCode(packed_row, c, 2)) -
                zero_point_offset) *
               scale;
    }
    return;
  }
  for (size_t c = 0; c < columns; ++c) {
    out[c] = (static_cast<float>(UnpackCode(packed_row, c, weight_bits)) -
              zero_point_offset) *
             scale;
  }
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_PACKED_EXPERT_CODEC_H_
