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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WIDE_RESIDUAL_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WIDE_RESIDUAL_REFERENCE_H_

// Host references of odml.wide_residual_read and odml.wide_residual_write
// (wide_residual.h) in double precision, for tests. No dependency: the shapes
// and the weights come from any struct with the fields of
// LiteRtNvidiaWideResidualParams.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace litert::nvidia::wide_residual_reference {

// The activation types, as LiteRtNvidiaWideResidualType numbers them.
inline constexpr int kFloat32 = 0;
inline constexpr int kFloat16 = 1;
inline constexpr int kBFloat16 = 2;

inline float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  uint32_t exponent = (bits >> 10) & 0x1Fu;
  uint32_t mantissa = bits & 0x3FFu;
  uint32_t out;
  if (exponent == 0) {
    if (mantissa == 0) {
      out = sign;
    } else {
      exponent = 127 - 15 + 1;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        --exponent;
      }
      mantissa &= 0x3FFu;
      out = sign | (exponent << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    out = sign | 0x7F800000u | (mantissa << 13);
  } else {
    out = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

// Round to nearest even.
inline uint16_t FloatToHalfBits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  uint32_t mantissa = bits & 0x7FFFFFu;
  if (exponent == 0xFF) {
    return sign | 0x7C00u | (mantissa != 0 ? 0x200u : 0u);
  }
  const int32_t e = static_cast<int32_t>(exponent) - 127 + 15;
  if (e >= 31) return sign | 0x7C00u;
  if (e <= 0) {
    if (e < -10) return sign;
    mantissa |= 0x800000u;
    const int shift = 14 - e;
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1);
    const uint32_t mid = 1u << (shift - 1);
    if (rest > mid || (rest == mid && (half & 1u) != 0)) ++half;
    return sign | static_cast<uint16_t>(half);
  }
  uint32_t half = (static_cast<uint32_t>(e) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1FFFu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u) != 0)) ++half;
  return sign | static_cast<uint16_t>(half);
}

// Round to nearest even.
inline uint16_t FloatToBf16Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// What a kernel stores for `value` in a tensor of `act_type`: rounded to
// nearest even, float16 saturated at +-65500 first.
inline float Stored(int act_type, double value) {
  const float narrow = static_cast<float>(value);
  if (act_type == kFloat16) {
    const float clamped = narrow > 65500.0f
                              ? 65500.0f
                              : (narrow < -65500.0f ? -65500.0f : narrow);
    return HalfBitsToFloat(FloatToHalfBits(clamped));
  }
  if (act_type == kBFloat16) return Bf16BitsToFloat(FloatToBf16Bits(narrow));
  return narrow;
}

// What a comparison within a tolerance expects of the stored `value`: the
// exact value, which the rounding leaves within half a unit in the last
// place (a rounded reference can sit a whole unit from a kernel's result on
// the other side of a rounding midpoint), saturated for float16.
inline double Expected(int act_type, double value) {
  if (act_type != kFloat16) return value;
  return value > 65504.0 ? 65504.0 : (value < -65504.0 ? -65504.0 : value);
}

// `value` as a tensor of `act_type` holds it when a test uploads it: rounded
// to nearest even, no saturation.
inline float Rounded(int act_type, float value) {
  if (act_type == kFloat16) return HalfBitsToFloat(FloatToHalfBits(value));
  if (act_type == kBFloat16) return Bf16BitsToFloat(FloatToBf16Bits(value));
  return value;
}

// odml.wide_residual_read: `streams` [rows][C][D] as the kernel sees them,
// `norm_w` [D]; `out` [rows][D] before it is stored. `Params` has the fields
// of LiteRtNvidiaWideResidualParams (read_w in w0).
template <class Params>
void Read(const Params& p, const std::vector<float>& streams,
          const std::vector<float>& norm_w, std::vector<double>& out) {
  const size_t rows = p.rows, count = p.streams, dim = p.dim;
  out.assign(rows * dim, 0.0);
  std::vector<double> acc(dim);
  for (size_t row = 0; row < rows; ++row) {
    double squares = 0.0;
    for (size_t d = 0; d < dim; ++d) {
      double sum = 0.0;
      for (size_t s = 0; s < count; ++s) {
        sum +=
            static_cast<double>(p.w0[s]) * streams[(row * count + s) * dim + d];
      }
      acc[d] = sum;
      squares += sum * sum;
    }
    const double factor = 1.0 / std::sqrt(squares / dim + p.eps);
    for (size_t d = 0; d < dim; ++d) {
      out[row * dim + d] = acc[d] * factor * norm_w[d];
    }
  }
}

// odml.wide_residual_write: `streams` [rows][C][D] and `update` [rows][D] as
// the kernel sees them; `out` [rows][C][D] before it is stored (ret_w in w0,
// write_w in w1).
template <class Params>
void Write(const Params& p, const std::vector<float>& streams,
           const std::vector<float>& update, std::vector<double>& out) {
  const size_t rows = p.rows, count = p.streams, dim = p.dim;
  out.assign(rows * count * dim, 0.0);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t s = 0; s < count; ++s) {
      for (size_t d = 0; d < dim; ++d) {
        const size_t at = (row * count + s) * dim + d;
        out[at] = static_cast<double>(streams[at]) * p.w0[s] +
                  static_cast<double>(update[row * dim + d]) * p.w1[s];
      }
    }
  }
}

}  // namespace litert::nvidia::wide_residual_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WIDE_RESIDUAL_REFERENCE_H_
