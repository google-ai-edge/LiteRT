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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_REFERENCE_H_

// The host model of hc_inject_norm.h's arithmetic, operation for operation,
// with no CUDA dependency: what the kernel's bits are compared with. Finite
// values only (a NaN's bits differ).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace litert::nvidia::hc_inject_norm_reference {

// The bits of fl16(value): rounded to nearest even BF16.
inline uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// fl16(value) as FP32.
inline float RoundBf16(float value) {
  return Bf16BitsToFloat(FloatToBf16Bits(value));
}

// fl16(sigmoid(value)): the sigmoid in double precision, rounded once.
inline float SigmoidBf16(float value) {
  const double sigmoid = 1.0 / (1.0 + std::exp(-static_cast<double>(value)));
  return RoundBf16(static_cast<float>(sigmoid));
}

// The sum of the squares of `width` values in the kernel's order: 4-element
// group q (elements 4*q .. 4*q + 3) belongs to virtual lane q mod 256, a lane
// adds its elements in ascending order from 0; the 32 lanes of a group as a
// warp's shuffle tree adds them (16, 8, 4, 2, 1 apart); the eight groups in
// ascending order from 0.
inline float SumSquares(const float* values, int32_t width) {
  constexpr int kLanes = 256;
  constexpr int kWarp = 32;
  constexpr int kVec = 4;
  const int32_t chunks = (width + kVec - 1) / kVec;
  float lanes[kLanes];
  for (int lane = 0; lane < kLanes; ++lane) {
    float sum = 0.0f;
    for (int32_t q = lane; q < chunks; q += kLanes) {
      const int32_t base = q * kVec;
      for (int k = 0; k < kVec && base + k < width; ++k) {
        const float square = values[base + k] * values[base + k];
        sum = sum + square;
      }
    }
    lanes[lane] = sum;
  }
  float total = 0.0f;
  for (int group = 0; group < kLanes / kWarp; ++group) {
    float* warp = lanes + group * kWarp;
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
      for (int lane = 0; lane < offset; ++lane) {
        warp[lane] = warp[lane] + warp[lane + offset];
      }
    }
    total = total + warp[0];
  }
  return total;
}

// 1 / sqrt(sum_squares / width + eps), each operation rounded.
inline float NormFactor(float sum_squares, int32_t width, float eps) {
  const float mean = sum_squares / static_cast<float>(width);
  const float shifted = mean + eps;
  return 1.0f / std::sqrt(shifted);
}

// LiteRtNvidiaHcInjectNormParams, and its enum's values for `inject`.
struct Params {
  int32_t rows = 1;
  int32_t streams = 1;
  int32_t width = 1;
  int32_t inject = 0;  // 0 none, 1 a sublayer's output, 2 mixture of experts
  bool norm = true;
  int32_t logits_stride = 0;
  int32_t logits_offset = 0;
  float eps = 1e-6f;
};

// LiteRtNvidiaLaunchHcInjectNorm over BF16 bits. `gate_logit` [rows] holds
// the gate logits as FP32 values (BF16 ones widened), which are rounded to
// BF16 here. `streams_out` and `normed_out` may be null; `streams_out` may
// be `streams`.
inline void Eval(const Params& p, const uint16_t* streams, const uint16_t* sub,
                 const uint16_t* shared, const float* gate_logit,
                 const uint16_t* inject_logits, const uint16_t* scale,
                 uint16_t* streams_out, uint16_t* normed_out) {
  const size_t width = static_cast<size_t>(p.width);
  std::vector<float> values(width);
  for (int32_t row = 0; row < p.rows; ++row) {
    const size_t row_base = static_cast<size_t>(row) * width;
    float moe_gate = 0.0f;
    if (p.inject == 2) {
      moe_gate = SigmoidBf16(RoundBf16(gate_logit[row]));
    }
    for (int32_t stream = 0; stream < p.streams; ++stream) {
      const size_t base =
          (static_cast<size_t>(row) * p.streams + stream) * width;
      float inject_gate = 0.0f;
      if (p.inject != 0) {
        const uint16_t logit =
            inject_logits[static_cast<size_t>(row) * p.logits_stride +
                          p.logits_offset + stream];
        inject_gate = 2.0f * SigmoidBf16(Bf16BitsToFloat(logit));
      }
      for (size_t j = 0; j < width; ++j) {
        float value = Bf16BitsToFloat(streams[base + j]);
        if (p.inject != 0) {
          float sub_value = Bf16BitsToFloat(sub[row_base + j]);
          if (p.inject == 2) {
            const float gated =
                RoundBf16(moe_gate * Bf16BitsToFloat(shared[row_base + j]));
            sub_value = RoundBf16(sub_value + gated);
          }
          const float injected = RoundBf16(sub_value * inject_gate);
          value = RoundBf16(value + injected);
          if (streams_out != nullptr) {
            streams_out[base + j] = FloatToBf16Bits(value);
          }
        }
        values[j] = value;
      }
      if (!p.norm || normed_out == nullptr) continue;
      const float factor =
          NormFactor(SumSquares(values.data(), p.width), p.width, p.eps);
      const size_t scale_base = static_cast<size_t>(stream) * width;
      for (size_t j = 0; j < width; ++j) {
        const float normed = RoundBf16(values[j] * factor);
        normed_out[base + j] =
            FloatToBf16Bits(normed * Bf16BitsToFloat(scale[scale_base + j]));
      }
    }
  }
}

}  // namespace litert::nvidia::hc_inject_norm_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_REFERENCE_H_
