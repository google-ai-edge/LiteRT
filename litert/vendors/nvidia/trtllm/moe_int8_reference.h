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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_INT8_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_INT8_REFERENCE_H_

// Host-only reference for the INT8 MoE kernels of moe_int8.h, with zero CUDA
// dependency. Reproduces the exact FP32 fmaf accumulation and warp/CTA
// reduction order of moe_int8.cu so dot-product sums and the down/combine
// launch match bit-for-bit, and end-to-end BF16 outputs match within 1 ULP
// (accounting for device transcendental approximations in Gelu).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace litert::nvidia::moe_int8_reference {

inline constexpr int kWarpSize = 32;
inline constexpr int kChunk = 4;
inline constexpr int kHiddenThreads = 128;
inline constexpr int kDownSlotThreads = 32;

struct Shape {
  int32_t rows = 0;
  int32_t top_k = 0;
  int32_t experts = 0;
  int32_t model_dim = 0;
  int32_t hidden_dim = 0;
  int32_t gate = 1;  // 1: tanh GELU, 2: erf GELU, 3: SiLU
};

struct Weights {
  const int8_t* gate = nullptr;
  const int8_t* up = nullptr;
  const int8_t* down = nullptr;
  const float* gate_scale = nullptr;
  const float* up_scale = nullptr;
  const float* down_scale = nullptr;
};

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

// Signed integer order for finite BF16 values (+0 and -0 share key 0).
inline int32_t Bf16OrderedKey(uint16_t bits) {
  const int32_t mag = static_cast<int32_t>(bits & 0x7fffu);
  return (bits & 0x8000u) != 0 ? -mag : mag;
}

// Distance in BF16 ULPs between two finite BF16 values.
inline int32_t Bf16UlpDistance(uint16_t a, uint16_t b) {
  const int32_t diff = Bf16OrderedKey(a) - Bf16OrderedKey(b);
  return diff < 0 ? -diff : diff;
}

// Gate activation matching litert::nvidia::int4_block::Gelu in
// int4_block_gemv.cuh: 1 tanh GELU, 2 erf GELU, 3 SiLU.
inline float Gelu(float x, int gate) {
  if (gate == 3) {
    return x / (1.0f + std::exp(-x));
  }
  if (gate == 1) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
  }
  return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
}

// Exact FP32 fmaf dot product reproducing moe_int8.cu's per-thread strided
// kChunk accumulation, warp __shfl_down_sync reduction (offsets 16, 8, 4, 2,
// 1), and ascending warp summation.
inline float DotProductInt8InKernelOrder(const float* x, const int8_t* w,
                                         int dim, int threads) {
  const int chunks = dim / kChunk;
  const int warps = threads / kWarpSize;
  std::vector<float> per_thread(static_cast<size_t>(threads), 0.0f);
  for (int t = 0; t < threads; ++t) {
    float acc = 0.0f;
    for (int c = t; c < chunks; c += threads) {
      const size_t base = static_cast<size_t>(c) * kChunk;
      for (int k = 0; k < kChunk; ++k) {
        acc = std::fma(x[base + k], static_cast<float>(w[base + k]), acc);
      }
    }
    per_thread[static_cast<size_t>(t)] = acc;
  }
  float total = 0.0f;
  for (int warp = 0; warp < warps; ++warp) {
    float lanes[kWarpSize];
    for (int lane = 0; lane < kWarpSize; ++lane) {
      lanes[lane] = per_thread[static_cast<size_t>(warp) * kWarpSize + lane];
    }
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      for (int lane = 0; lane < offset; ++lane) {
        lanes[lane] += lanes[lane + offset];
      }
    }
    if (warps == 1) {
      return lanes[0];
    }
    total += lanes[0];
  }
  return total;
}

// Reference for LiteRtNvidiaLaunchMoeInt8Hidden: returns FP32 hidden
// [rows * top_k, hidden_dim]. Out-of-range expert indices produce zero rows.
// When `half_gu` is non-null, populates 0.5f * |g * u| per element (0.0f for
// out-of-range rows), which bounds the sensitivity of Gelu(g, gate) * u to
// FP32 ULP differences in erff/tanhf under negative-tail cancellation.
inline std::vector<float> MoeInt8Hidden(const Shape& shape,
                                        const Weights& weights,
                                        const uint16_t* activation_bf16,
                                        const int32_t* top_indices,
                                        std::vector<float>* half_gu = nullptr) {
  const size_t pairs =
      static_cast<size_t>(shape.rows) * static_cast<size_t>(shape.top_k);
  const size_t total = pairs * static_cast<size_t>(shape.hidden_dim);
  std::vector<float> hidden(total, 0.0f);
  if (half_gu != nullptr) {
    half_gu->assign(total, 0.0f);
  }
  std::vector<float> x_row(static_cast<size_t>(shape.model_dim));
  for (int r = 0; r < shape.rows; ++r) {
    const size_t act_base =
        static_cast<size_t>(r) * static_cast<size_t>(shape.model_dim);
    for (int k = 0; k < shape.model_dim; ++k) {
      x_row[static_cast<size_t>(k)] =
          Bf16BitsToFloat(activation_bf16[act_base + k]);
    }
    for (int j = 0; j < shape.top_k; ++j) {
      const size_t pair = static_cast<size_t>(r) * shape.top_k + j;
      const int32_t expert = top_indices[pair];
      if (expert < 0 || expert >= shape.experts) {
        continue;
      }
      float* out_row =
          hidden.data() + pair * static_cast<size_t>(shape.hidden_dim);
      float* half_gu_row =
          half_gu != nullptr
              ? half_gu->data() + pair * static_cast<size_t>(shape.hidden_dim)
              : nullptr;
      for (int o = 0; o < shape.hidden_dim; ++o) {
        const size_t weight_row =
            static_cast<size_t>(o) * shape.experts + expert;
        const float g_sum = DotProductInt8InKernelOrder(
            x_row.data(),
            weights.gate + weight_row * static_cast<size_t>(shape.model_dim),
            shape.model_dim, kHiddenThreads);
        const float u_sum = DotProductInt8InKernelOrder(
            x_row.data(),
            weights.up + weight_row * static_cast<size_t>(shape.model_dim),
            shape.model_dim, kHiddenThreads);
        const float g = g_sum * weights.gate_scale[weight_row];
        const float u = u_sum * weights.up_scale[weight_row];
        out_row[o] = Gelu(g, shape.gate) * u;
        if (half_gu_row != nullptr) {
          half_gu_row[o] = 0.5f * std::fabs(g * u);
        }
      }
    }
  }
  return hidden;
}

// FP32 pre-rounding reference for LiteRtNvidiaLaunchMoeInt8Down: returns FP32
// combined output [rows, model_dim]. Out-of-range expert indices are skipped.
inline std::vector<float> MoeInt8DownFp32(const Shape& shape,
                                          const Weights& weights,
                                          const float* hidden,
                                          const int32_t* top_indices,
                                          const float* top_weights,
                                          const float* per_expert_scale) {
  std::vector<float> output(
      static_cast<size_t>(shape.rows) * static_cast<size_t>(shape.model_dim),
      0.0f);
  for (int r = 0; r < shape.rows; ++r) {
    float* out_row = output.data() + static_cast<size_t>(r) * shape.model_dim;
    for (int o = 0; o < shape.model_dim; ++o) {
      float sum = 0.0f;
      for (int j = 0; j < shape.top_k; ++j) {
        const size_t pair = static_cast<size_t>(r) * shape.top_k + j;
        const int32_t expert = top_indices[pair];
        if (expert < 0 || expert >= shape.experts) {
          continue;
        }
        const size_t weight_row =
            static_cast<size_t>(o) * shape.experts + expert;
        const float dot = DotProductInt8InKernelOrder(
            hidden + pair * static_cast<size_t>(shape.hidden_dim),
            weights.down + weight_row * static_cast<size_t>(shape.hidden_dim),
            shape.hidden_dim, kDownSlotThreads);
        const float down_val = dot * weights.down_scale[weight_row];
        const float weight = top_weights[pair] * per_expert_scale[expert];
        sum = std::fma(weight, down_val, sum);
      }
      out_row[o] = sum;
    }
  }
  return output;
}

// BF16 reference for LiteRtNvidiaLaunchMoeInt8Down (round to nearest even).
inline std::vector<uint16_t> MoeInt8DownBf16(const Shape& shape,
                                             const Weights& weights,
                                             const float* hidden,
                                             const int32_t* top_indices,
                                             const float* top_weights,
                                             const float* per_expert_scale) {
  const std::vector<float> fp32 = MoeInt8DownFp32(
      shape, weights, hidden, top_indices, top_weights, per_expert_scale);
  std::vector<uint16_t> bf16(fp32.size());
  for (size_t i = 0; i < fp32.size(); ++i) {
    bf16[i] = FloatToBf16Bits(fp32[i]);
  }
  return bf16;
}

// End-to-end BF16 reference (MoeInt8Hidden followed by MoeInt8DownBf16).
inline std::vector<uint16_t> MoeInt8EndToEndBf16(
    const Shape& shape, const Weights& weights, const uint16_t* activation_bf16,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale) {
  const std::vector<float> hidden =
      MoeInt8Hidden(shape, weights, activation_bf16, top_indices);
  return MoeInt8DownBf16(shape, weights, hidden.data(), top_indices,
                         top_weights, per_expert_scale);
}

}  // namespace litert::nvidia::moe_int8_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_INT8_REFERENCE_H_
