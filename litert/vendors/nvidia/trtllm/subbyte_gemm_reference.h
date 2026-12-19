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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_REFERENCE_H_

#include <cmath>
#include <cstdint>
#include <cstring>

#include "litert/vendors/nvidia/trtllm/subbyte_gemm_scale_blocks.h"

// Host references of the dense INT4 GEMM with blockwise scales and zero
// points (subbyte_gemm.h, LiteRtNvidiaLaunchBf16Int4GemmNormedZeroPoints):
//   y[m][n] = sum_k x[m][k] * s[n][block(k)] * (q[n][k] - z[n][block(k)])
// as the sum it is (in double), as the two terms the launch computes
//   sum_k x[m][k] * (q[n][k] * s[n][block(k)])
//       + sum_b blocksum(x[m])[b] * -(s[n][b] * z[n][b])
// (in FP32), and the parts of the launch that a host can repeat bit for bit:
// the activation pre-pass of a row, its block sums and the zero-point term.
// The GPU test (subbyte_gemm_test.cc) holds the launch to them; a host test
// (subbyte_gemm_scale_blocks_test.cc) holds them to each other.
namespace litert::nvidia::subbyte_gemm {

// FP32 to FP16 bits, rounded to nearest even, for every value: subnormal
// results, overflow to infinity and NaN included.
inline uint16_t HalfBitsOf(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t biased = (bits >> 23) & 0xffu;
  const uint32_t mantissa = bits & 0x7fffffu;
  if (biased == 0xffu) {
    return static_cast<uint16_t>(sign | 0x7c00u |
                                 (mantissa != 0 ? 0x200u : 0u));
  }
  const int exponent = static_cast<int>(biased) - 127;
  // Below half of the smallest FP16 subnormal (2^-24): zero.
  if (biased == 0 || exponent < -25) {
    return static_cast<uint16_t>(sign);
  }
  if (exponent > 15) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  // The value is significand * 2^(exponent - 23). A normal result keeps 11
  // bits of it, a subnormal one the bits above 2^-24.
  const uint32_t significand = mantissa | 0x800000u;
  const int shift = exponent >= -14 ? 13 : 13 + (-14 - exponent);
  uint32_t kept = significand >> shift;
  const uint32_t remainder = significand & ((1u << shift) - 1u);
  const uint32_t half = 1u << (shift - 1);
  if (remainder > half || (remainder == half && (kept & 1u) != 0)) {
    ++kept;
  }
  // `kept` holds the implicit bit of a normal result, so a carry out of the
  // mantissa lands in the exponent: up to infinity from the largest values.
  const uint32_t magnitude =
      exponent >= -14 ? (static_cast<uint32_t>(exponent + 14) << 10) + kept
                      : kept;
  return static_cast<uint16_t>(sign | magnitude);
}

// The value of FP16 bits.
inline float HalfValueOf(uint16_t bits) {
  const int exponent = (bits >> 10) & 0x1f;
  const int mantissa = bits & 0x3ff;
  float magnitude;
  if (exponent == 0) {
    magnitude = std::ldexp(static_cast<float>(mantissa), -24);
  } else if (exponent == 31) {
    magnitude = mantissa == 0 ? INFINITY : NAN;
  } else {
    magnitude = std::ldexp(static_cast<float>(mantissa | 0x400), exponent - 25);
  }
  return (bits & 0x8000u) != 0 ? -magnitude : magnitude;
}

// The value of BF16 bits: the upper half of an FP32 value.
inline float Bf16ValueOf(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// Value `k` of a packed INT4 weight row: two two's-complement values per
// byte, least-significant first.
inline int Int4At(const uint8_t* packed, int k) {
  const int nibble = (packed[k / 2] >> ((k & 1) * 4)) & 15;
  return (nibble ^ 8) - 8;
}

// The activation pre-pass of the GEMM over one row of `input_size` BF16
// values without a norm, bit for bit: returns the row's scale, the power of
// two that brings its largest magnitude into [0.5, 1) (1 for a row of zeros
// or with an infinity), and writes the row times it as FP16 bits to `scaled`.
inline float ScaleRowReference(const uint16_t* row, int input_size,
                               uint16_t* scaled) {
  float largest = 0.0f;
  for (int i = 0; i < input_size; ++i) {
    largest = std::fmax(largest, std::fabs(Bf16ValueOf(row[i])));
  }
  int exponent = 0;
  if (largest > 0.0f && largest < INFINITY) {
    std::frexp(largest, &exponent);
  }
  const float scale = std::ldexp(1.0f, -exponent);
  for (int i = 0; i < input_size; ++i) {
    scaled[i] = HalfBitsOf(Bf16ValueOf(row[i]) * scale);
  }
  return scale;
}

// The sums of a row of FP16 activations (`scaled`, input_size bits in the
// row's order) over each scale block, in FP32 and in the order of the launch
// (BlockSumsKernel), so bit for bit: 32 running sums, one per position within
// a 32-dim segment, over the segments of the block in order, then added in
// pairs (i and i + 16, then 8, 4, 2, 1 apart).
inline void BlockSumsReference(const uint16_t* scaled, int input_size,
                               int scale_block, float* sums) {
  const int segments = ScaleBlockSegments(scale_block);
  const int blocks = ScaleBlocks(scale_block, input_size);
  for (int block = 0; block < blocks; ++block) {
    float lanes[kScaleSegment];
    for (int lane = 0; lane < kScaleSegment; ++lane) {
      float sum = 0.0f;
      for (int segment = 0; segment < segments; ++segment) {
        sum += HalfValueOf(
            scaled[(block * segments + segment) * kScaleSegment + lane]);
      }
      lanes[lane] = sum;
    }
    for (int offset = kScaleSegment / 2; offset > 0; offset /= 2) {
      float next[kScaleSegment];
      for (int lane = 0; lane < kScaleSegment; ++lane) {
        next[lane] = lanes[lane] + lanes[lane ^ offset];
      }
      std::memcpy(lanes, next, sizeof(lanes));
    }
    sums[block] = lanes[0];
  }
}

// The zero-point term of one output, in FP32 and in the order of the launch,
// so bit for bit: sum_b sums[b] * -(s[b] * z[b]) over the row's block sums,
// the channel's FP16 scales (bits) and its FP32 zero points, each product
// fused into the running sum. In the units of the scaled activations: the
// launch divides the sum of both terms by the row's scale.
inline float ZeroPointTermReference(const float* sums, const uint16_t* scales,
                                    const float* zero_points, int blocks) {
  float term = 0.0f;
  for (int block = 0; block < blocks; ++block) {
    const float factor = -(HalfValueOf(scales[block]) * zero_points[block]);
    term = std::fma(sums[block], factor, term);
  }
  return term;
}

// One output as the sum it is, in double: a row of BF16 activations times a
// packed INT4 weight row with FP16 scales (bits) and FP32 zero points (null:
// zeros) per block of `scale_block` input dims.
inline double AffineDotReference(const uint16_t* row, const uint8_t* packed,
                                 const uint16_t* scales,
                                 const float* zero_points, int input_size,
                                 int scale_block) {
  double sum = 0.0;
  for (int k = 0; k < input_size; ++k) {
    const int block = k / scale_block;
    const double zero_point =
        zero_points != nullptr ? static_cast<double>(zero_points[block]) : 0.0;
    sum += static_cast<double>(Bf16ValueOf(row[k])) *
           static_cast<double>(HalfValueOf(scales[block])) *
           (static_cast<double>(Int4At(packed, k)) - zero_point);
  }
  return sum;
}

// The same output as the two terms the launch computes, each in FP32:
// `product` = sum_k x[k] * (q[k] * s[block(k)]) and `zero_point` =
// sum_b blocksum(x)[b] * -(s[b] * z[b]). Their sum is the output.
struct TwoTerms {
  float product;
  float zero_point;
};

inline TwoTerms TwoTermReference(const uint16_t* row, const uint8_t* packed,
                                 const uint16_t* scales,
                                 const float* zero_points, int input_size,
                                 int scale_block) {
  TwoTerms terms = {0.0f, 0.0f};
  const int blocks = ScaleBlocks(scale_block, input_size);
  for (int block = 0; block < blocks; ++block) {
    const float scale = HalfValueOf(scales[block]);
    float block_sum = 0.0f;
    for (int k = block * scale_block; k < (block + 1) * scale_block; ++k) {
      const float x = Bf16ValueOf(row[k]);
      terms.product += x * (static_cast<float>(Int4At(packed, k)) * scale);
      block_sum += x;
    }
    if (zero_points != nullptr) {
      terms.zero_point += block_sum * -(scale * zero_points[block]);
    }
  }
  return terms;
}

}  // namespace litert::nvidia::subbyte_gemm

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_SUBBYTE_GEMM_REFERENCE_H_
