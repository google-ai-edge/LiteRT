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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_SCALE_VALIDATION_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_SCALE_VALIDATION_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif  // defined(__AVX2__)

// Fast finite-value validation for IEEE-754 binary16 scale arrays stored in
// little-endian byte order at any alignment.

namespace weight_loader::streaming {

namespace scale_validation_internal {

inline constexpr bool kIsLittleEndianHost =
#if defined(_WIN32) ||                                                \
    (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) &&   \
     __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    true;
#else
    false;
#endif

}  // namespace scale_validation_internal

// Scalar reference: returns true iff every one of the `count` little-endian
// IEEE-754 binary16 values at `scales` is finite (not +/-inf or NaN).
inline bool ScalesAreFiniteScalar(const uint8_t* scales, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    const uint16_t bits = static_cast<uint16_t>(
        scales[2 * i] | (static_cast<uint16_t>(scales[2 * i + 1]) << 8));
    // Infinities and NaNs have all five exponent bits (bits 10..14) set.
    if ((bits & 0x7C00u) == 0x7C00u) {
      return false;
    }
  }
  return true;
}

// SWAR implementation checking 4 binary16 lanes per 64-bit word on
// little-endian hosts (falls back to scalar on big-endian hosts).
//
// For each 16-bit lane h: m = h & 0x7C00 is a multiple of 0x0400 in
// [0x0000, 0x7C00]. Thus m + 0x0400 is in [0x0400, 0x8000] (no carry out of
// any 16-bit lane), and bit 15 is set iff m == 0x7C00 (non-finite).
inline bool ScalesAreFiniteSwar(const uint8_t* scales, size_t count) {
  if (count == 0) {
    return true;
  }
  if constexpr (!scale_validation_internal::kIsLittleEndianHost) {
    return ScalesAreFiniteScalar(scales, count);
  }
  constexpr uint64_t kExpMask = 0x7C007C007C007C00ull;
  constexpr uint64_t kAddMask = 0x0400040004000400ull;
  constexpr uint64_t kSignMask = 0x8000800080008000ull;
  size_t i = 0;
  for (; i + 4 <= count; i += 4) {
    uint64_t word = 0;
    std::memcpy(&word, scales + 2 * i, sizeof(word));
    if ((((word & kExpMask) + kAddMask) & kSignMask) != 0) {
      return false;
    }
  }
  return ScalesAreFiniteScalar(scales + 2 * i, count - i);
}

#if defined(__AVX2__)
// AVX2 implementation checking 16 binary16 lanes per 256-bit vector.
inline bool ScalesAreFiniteAvx2(const uint8_t* scales, size_t count) {
  if (count == 0) {
    return true;
  }
  const __m256i exp_mask = _mm256_set1_epi16(0x7C00);
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m256i vec = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(scales + 2 * i));
    const __m256i masked = _mm256_and_si256(vec, exp_mask);
    const __m256i non_finite = _mm256_cmpeq_epi16(masked, exp_mask);
    if (!_mm256_testz_si256(non_finite, non_finite)) {
      return false;
    }
  }
  return ScalesAreFiniteSwar(scales + 2 * i, count - i);
}
#endif  // defined(__AVX2__)

// Returns true iff every one of the `count` little-endian IEEE-754 binary16
// scales at `scales` (at any alignment) is finite.
inline bool ScalesAreFinite(const uint8_t* scales, size_t count) {
#if defined(__AVX2__)
  return ScalesAreFiniteAvx2(scales, count);
#else
  if constexpr (scale_validation_internal::kIsLittleEndianHost) {
    return ScalesAreFiniteSwar(scales, count);
  } else {
    return ScalesAreFiniteScalar(scales, count);
  }
#endif
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_SCALE_VALIDATION_H_
