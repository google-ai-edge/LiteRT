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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_GEMM_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_GEMM_REFERENCE_H_

// Host arithmetic of the prefill rotated-linear GEMM group
// (rotated_linear_gemm.h): the weights' code sums the launch takes as a
// constant, and the product of one row, operation for operation. No CUDA.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace litert::nvidia::rotated_linear_gemm_reference {

// The two's-complement code of input dim k in a packed weight row: bit_width
// 2, 4 or 8, the least significant code of a byte first.
inline int32_t WeightCode(const uint8_t* packed_row, int32_t bit_width,
                          int64_t k) {
  if (bit_width == 8) {
    return static_cast<int32_t>(static_cast<int8_t>(packed_row[k]));
  }
  const int64_t codes_per_byte = 8 / bit_width;
  const uint32_t mask = (1u << bit_width) - 1u;
  const uint32_t sign = 1u << (bit_width - 1);
  const uint32_t bits =
      (static_cast<uint32_t>(packed_row[k / codes_per_byte]) >>
       static_cast<uint32_t>((k % codes_per_byte) * bit_width)) &
      mask;
  return static_cast<int32_t>(bits ^ sign) - static_cast<int32_t>(sign);
}

// W[n] = sum_k code[n][k] of row-major packed weights [output_size,
// input_size * bit_width / 8], as the floats
// LiteRtNvidiaRotatedLinearGemmMember::weight_sums holds: exact, since
// |W| <= 128 * 8192 < 2^24.
inline void RotatedLinearGemmWeightSums(const uint8_t* packed,
                                        int32_t bit_width, int32_t output_size,
                                        int32_t input_size, float* sums) {
  const size_t row_bytes =
      static_cast<size_t>(input_size) * static_cast<size_t>(bit_width) / 8;
  for (int32_t n = 0; n < output_size; ++n) {
    const uint8_t* row = packed + static_cast<size_t>(n) * row_bytes;
    int64_t sum = 0;
    for (int32_t k = 0; k < input_size; ++k) {
      sum += WeightCode(row, bit_width, k);
    }
    sums[n] = static_cast<float>(sum);
  }
}

// FP32 -> BF16 bits, round to nearest even.
inline uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// One activation row times a member's weights: `integers` are the row's
// input_size exact integers a = q - zp, `out` takes output_size FP32 values t
// (a BF16 output is FloatToBf16Bits(t)):
//   acc = sum_k a[k] * code[n][k]                    exact integer
//   t = float(acc) * row_scale                       rounded
//   t = t * scales[n]                                rounded
//   centered: t = fma(0.5f * scales[n], row_sum, t)  rounded once
// No product feeds an addition outside the explicit fma, so a compiler that
// contracts expressions computes the same bits.
inline void RotatedLinearGemmReferenceRow(
    const int32_t* integers, float row_scale, float row_sum,
    const uint8_t* packed, int32_t bit_width, const float* scales,
    int32_t output_size, int32_t input_size, bool centered, float* out) {
  const size_t row_bytes =
      static_cast<size_t>(input_size) * static_cast<size_t>(bit_width) / 8;
  for (int32_t n = 0; n < output_size; ++n) {
    const uint8_t* row = packed + static_cast<size_t>(n) * row_bytes;
    int64_t acc = 0;
    for (int32_t k = 0; k < input_size; ++k) {
      acc += static_cast<int64_t>(integers[k]) * WeightCode(row, bit_width, k);
    }
    const float scaled = static_cast<float>(acc) * row_scale;
    float t = scaled * scales[n];
    if (centered) {
      const float half_scale = 0.5f * scales[n];
      t = std::fma(half_scale, row_sum, t);
    }
    out[n] = t;
  }
}

}  // namespace litert::nvidia::rotated_linear_gemm_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_GEMM_REFERENCE_H_
