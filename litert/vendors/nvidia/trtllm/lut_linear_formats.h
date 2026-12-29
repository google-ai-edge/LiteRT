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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_FORMATS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_FORMATS_H_

#include <cmath>
#include <cstdint>
#include <limits>

// Host tables passed to both the dense and expert launches.
struct LiteRtNvidiaLutTables {
  float code[256];   // 16 entries for 4-bit codes, 256 for 8-bit ones
  float scale[256];  // the block scale codes' table
};

namespace litert::nvidia::lut {

// Numeric values match the serialized format identifiers.
enum class LutCodeFormat : int32_t { kE2m1 = 1, kE4m3 = 2 };
enum class LutScaleFormat : int32_t { kNone = 0, kE4m3 = 1, kUe8m0 = 2 };

// For a finite weight code, code * scale must be zero or a normal BF16
// value, exactly representable when staged for tensor core products. For
// UE8M0 this bounds the exponent shift using the smallest and largest
// nonzero magnitudes: [1/2, 6] for E2M1, [2^-9, 448] for E4M3.
constexpr bool LutScaleCodeIsValid(LutCodeFormat code, LutScaleFormat scale,
                                   uint8_t value) {
  switch (scale) {
    case LutScaleFormat::kNone:
      return true;  // No scale byte is read.
    case LutScaleFormat::kE4m3:
      return (value & 0x7f) != 0x7f;
    case LutScaleFormat::kUe8m0:
      if (code == LutCodeFormat::kE2m1) return value >= 2 && value <= 252;
      return code == LutCodeFormat::kE4m3 && value >= 10 && value <= 246;
  }
  return false;
}

// Decode all bit patterns, including reserved NaNs. Callers validate scale
// bytes separately: finite UE8M0 entries can be outside the BF16 window.
inline LiteRtNvidiaLutTables MakeLutTables(LutCodeFormat code,
                                           LutScaleFormat scale) {
  constexpr float kE2m1[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  LiteRtNvidiaLutTables tables{};
  for (int i = 0; i < 256; ++i) {
    // E4M3 has bias 7 and three fractional bits. Exponent zero has no
    // implicit leading one, and only the all-ones magnitude encodes NaN.
    const int exponent = (i >> 3) & 15;
    const int fraction = i & 7;
    float e4m3 = exponent == 0 ? std::ldexp(static_cast<float>(fraction), -9)
                              : std::ldexp(static_cast<float>(8 + fraction),
                                           exponent - 10);
    if ((i & 0x7f) == 0x7f) e4m3 = kNan;
    if (i & 0x80) e4m3 = -e4m3;
    if (code == LutCodeFormat::kE4m3) {
      tables.code[i] = e4m3;
    } else if (i < 16) {
      tables.code[i] = (i & 8) ? -kE2m1[i & 7] : kE2m1[i & 7];
    }
    switch (scale) {
      case LutScaleFormat::kNone:
        tables.scale[i] = 1.0f;
        break;
      case LutScaleFormat::kE4m3:
        tables.scale[i] = e4m3;
        break;
      case LutScaleFormat::kUe8m0:
        tables.scale[i] = i == 255 ? kNan : std::ldexp(1.0f, i - 127);
        break;
    }
  }
  return tables;
}

}  // namespace litert::nvidia::lut

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_FORMATS_H_
