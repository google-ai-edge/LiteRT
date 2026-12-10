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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_EXT_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_EXT_REFERENCE_H_

// Pure host C++ references (no CUDA dependency) for MoE subbyte weight
// unpacking, INT2->INT4 re-encoding, Kronecker hidden rotation (exact fmaf
// order matching moe_hidden_rotation.cu), and full MoE feed-forward evaluation.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace litert::nvidia::moe_ext_reference {

enum class WeightEncoding : int32_t {
  kInt4 = 0,
  kInt2 = 1,
  kCenteredInt2 = 2,
  kInt8 = 3,
};

// IEEE-754 round-to-nearest-even FP32 -> BF16 bits, matching
// __float2bfloat16_rn on CUDA devices.
inline uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

inline float RoundToBf16(float value) {
  return Bf16BitsToFloat(FloatToBf16Bits(value));
}

// IEEE-754 round-to-nearest-even FP32 -> binary16 bits.
inline uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127;
  uint32_t mant = bits & 0x7fffffu;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7c00u | (mant != 0 ? 0x0200u : 0u));
  }
  if (exp > 15) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (exp < -14) {
    if (exp < -25) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = -14 - exp + 13;
    const uint32_t half_lsb = 1u << (shift - 1);
    const uint32_t mask = (1u << shift) - 1u;
    uint32_t rounded = mant >> shift;
    const uint32_t rem = mant & mask;
    if (rem > half_lsb || (rem == half_lsb && (rounded & 1u) != 0)) {
      ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t half_exp = static_cast<uint32_t>(exp + 15) << 10;
  uint32_t rounded = mant >> 13;
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u) != 0)) {
    ++rounded;
  }
  return static_cast<uint16_t>(sign | (half_exp + rounded));
}

inline float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(bits) >> 10) & 0x1fu;
  uint32_t mant = static_cast<uint32_t>(bits) & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float result = 0.0f;
  std::memcpy(&result, &out, sizeof(result));
  return result;
}

// Signed 4-bit two's-complement unpack (2 values per byte, even in low nibble).
inline int UnpackInt4(const uint8_t* packed, size_t index) {
  const uint8_t byte = packed[index / 2];
  const int nibble = (byte >> ((index & 1u) * 4u)) & 0xf;
  return (nibble & 0x8) ? (nibble - 16) : nibble;
}

// Signed 2-bit two's-complement unpack (4 values per byte, LSB-first).
inline int UnpackInt2(const uint8_t* packed, size_t index) {
  const uint8_t byte = packed[index / 4];
  const int code = (byte >> ((index & 3u) * 2u)) & 0x3;
  return (code & 0x2) ? (code - 4) : code;
}

// Packs four signed INT4 values (range [-8, 7]) into a little-endian uint16_t
// holding two packed INT4 bytes (even element in low nibble).
inline uint16_t ReencodeInt2ByteToInt4(uint8_t byte, bool centered) {
  uint16_t out = 0;
  for (int i = 0; i < 4; ++i) {
    const int raw = (byte >> (2 * i)) & 0x3;
    const int q = (raw & 0x2) ? (raw - 4) : raw;
    const int c = centered ? (2 * q + 1) : q;
    const uint16_t nib = static_cast<uint16_t>(c & 0xf);
    out |= static_cast<uint16_t>(nib << (4 * i));
  }
  return out;
}

inline std::vector<uint8_t> ReencodeInt2ToInt4(const uint8_t* src,
                                               size_t src_bytes,
                                               bool centered) {
  std::vector<uint8_t> dst(src_bytes * 2);
  for (size_t i = 0; i < src_bytes; ++i) {
    const uint16_t pair = ReencodeInt2ByteToInt4(src[i], centered);
    dst[2 * i] = static_cast<uint8_t>(pair & 0xffu);
    dst[2 * i + 1] = static_cast<uint8_t>((pair >> 8) & 0xffu);
  }
  return dst;
}

// The FP32 weight the kernels of INT2 experts form from a two-bit `code` and
// its block's scale `s` (Crumb, CrumbMul and CrumbAdd of
// trtllm/int4_block_gemv.cuh, the same operations): the code's value q, or
// with `centered` 2q + 1, times s. It has the bits of the product of the
// nibble ReencodeInt2ByteToInt4 widens the code to and s, for a finite s
// (centered: one whose double is finite too).
inline float Int2Weight(uint32_t code, bool centered, float s) {
  const float q =
      static_cast<float>(static_cast<int>(((code & 0x3u) ^ 0x2u) - 0x2u));
  const float mul = centered ? s + s : s;
  const float add = centered && s != 0.0f ? s : -0.0f;
  return std::fma(q, mul, add);
}

// Dequantizes weight element (row, col) of a [rows, cols] matrix with
// `scale_cols` FP32 scales per row (`cols % scale_cols == 0`).
inline float DequantWeightValue(const uint8_t* weights, WeightEncoding encoding,
                                size_t row, size_t col, size_t cols,
                                const float* scales, size_t scale_cols) {
  const size_t block = cols / scale_cols;
  const float scale = scales[row * scale_cols + col / block];
  const size_t flat = row * cols + col;
  switch (encoding) {
    case WeightEncoding::kInt4:
      return static_cast<float>(UnpackInt4(weights, flat)) * scale;
    case WeightEncoding::kInt2:
      return static_cast<float>(UnpackInt2(weights, flat)) * scale;
    case WeightEncoding::kCenteredInt2:
      return (static_cast<float>(UnpackInt2(weights, flat)) + 0.5f) * scale;
    case WeightEncoding::kInt8:
      return static_cast<float>(static_cast<int8_t>(weights[flat])) * scale;
  }
  return 0.0f;
}

// Exact fmaf in-place FP32 hidden rotation reference matching
// LiteRtNvidiaLaunchMoeHiddenRotation(..., kLiteRtNvidiaMoeHiddenFp32, ...).
inline void RotateHiddenFp32(float* hidden, int32_t rows, int32_t hidden_dim,
                             int32_t d, const float* q2, const float* q1) {
  const int32_t m = hidden_dim / d;
  std::vector<float> tmp(static_cast<size_t>(hidden_dim));
  for (int32_t r = 0; r < rows; ++r) {
    float* row = hidden + static_cast<size_t>(r) * hidden_dim;
    for (int32_t b = 0; b < m; ++b) {
      float* blk = row + static_cast<size_t>(b) * d;
      std::copy(blk, blk + d, tmp.begin());
      for (int32_t o = 0; o < d; ++o) {
        const float* q2_row = q2 + static_cast<size_t>(o) * d;
        float acc = 0.0f;
        for (int32_t i = 0; i < d; ++i) {
          acc = std::fma(tmp[i], q2_row[i], acc);
        }
        blk[o] = acc;
      }
    }
    if (q1 == nullptr) continue;
    std::copy(row, row + hidden_dim, tmp.begin());
    for (int32_t o = 0; o < m; ++o) {
      const float* q1_row = q1 + static_cast<size_t>(o) * m;
      for (int32_t j = 0; j < d; ++j) {
        float acc = 0.0f;
        for (int32_t k = 0; k < m; ++k) {
          acc = std::fma(q1_row[k], tmp[static_cast<size_t>(k) * d + j], acc);
        }
        row[static_cast<size_t>(o) * d + j] = acc;
      }
    }
  }
}

// Exact fmaf in-place BF16 hidden rotation reference matching
// LiteRtNvidiaLaunchMoeHiddenRotation(..., kLiteRtNvidiaMoeHiddenBf16, ...)
// when it runs one launch per stage, including BF16 rounding between stage 1
// and stage 2.
inline void RotateHiddenBf16(uint16_t* hidden_bf16, int32_t rows,
                             int32_t hidden_dim, int32_t d, const float* q2,
                             const float* q1) {
  const int32_t m = hidden_dim / d;
  std::vector<float> tmp(static_cast<size_t>(hidden_dim));
  for (int32_t r = 0; r < rows; ++r) {
    uint16_t* row = hidden_bf16 + static_cast<size_t>(r) * hidden_dim;
    for (int32_t b = 0; b < m; ++b) {
      uint16_t* blk = row + static_cast<size_t>(b) * d;
      for (int32_t i = 0; i < d; ++i) {
        tmp[i] = Bf16BitsToFloat(blk[i]);
      }
      for (int32_t o = 0; o < d; ++o) {
        const float* q2_row = q2 + static_cast<size_t>(o) * d;
        float acc = 0.0f;
        for (int32_t i = 0; i < d; ++i) {
          acc = std::fma(tmp[i], q2_row[i], acc);
        }
        blk[o] = FloatToBf16Bits(acc);
      }
    }
    if (q1 == nullptr) continue;
    for (int32_t idx = 0; idx < hidden_dim; ++idx) {
      tmp[idx] = Bf16BitsToFloat(row[idx]);
    }
    for (int32_t o = 0; o < m; ++o) {
      const float* q1_row = q1 + static_cast<size_t>(o) * m;
      for (int32_t j = 0; j < d; ++j) {
        float acc = 0.0f;
        for (int32_t k = 0; k < m; ++k) {
          acc = std::fma(q1_row[k], tmp[static_cast<size_t>(k) * d + j], acc);
        }
        row[static_cast<size_t>(o) * d + j] = FloatToBf16Bits(acc);
      }
    }
  }
}

// Exact fmaf in-place BF16 hidden rotation reference matching
// LiteRtNvidiaLaunchMoeHiddenRotation(..., kLiteRtNvidiaMoeHiddenBf16, ...)
// when it runs both stages in one launch: the stages of RotateHiddenFp32 on
// the row's FP32 values, rounded to BF16 once at the end.
inline void RotateHiddenBf16Fused(uint16_t* hidden_bf16, int32_t rows,
                                  int32_t hidden_dim, int32_t d,
                                  const float* q2, const float* q1) {
  std::vector<float> wide(static_cast<size_t>(hidden_dim));
  for (int32_t r = 0; r < rows; ++r) {
    uint16_t* row = hidden_bf16 + static_cast<size_t>(r) * hidden_dim;
    for (int32_t idx = 0; idx < hidden_dim; ++idx) {
      wide[idx] = Bf16BitsToFloat(row[idx]);
    }
    RotateHiddenFp32(wide.data(), /*rows=*/1, hidden_dim, d, q2, q1);
    for (int32_t idx = 0; idx < hidden_dim; ++idx) {
      row[idx] = FloatToBf16Bits(wide[idx]);
    }
  }
}

// The widest row whose two stages LiteRtNvidiaLaunchMoeHiddenRotation runs in
// one launch: kLiteRtNvidiaMoeHiddenRotationFusedMaxDim of
// trtllm/moe_hidden_rotation.h, which a host-only header cannot include.
inline constexpr int32_t kHiddenRotationFusedMaxDim = 5632;

// The BF16 rotation with the rounding of the launches that
// LiteRtNvidiaLaunchMoeHiddenRotation(..., kLiteRtNvidiaMoeHiddenBf16, ...)
// makes: RotateHiddenBf16Fused for two stages over a row that fits one launch
// when `fused` (LiteRtNvidiaMoeHiddenRotationFused()), RotateHiddenBf16
// otherwise. It mirrors that launch only: a caller that rotates through
// another kernel where it can (the input-rotation plugin, out of place) is
// rounded once at widths beyond kHiddenRotationFusedMaxDim too.
inline void RotateHiddenBf16AsLaunched(uint16_t* hidden_bf16, int32_t rows,
                                       int32_t hidden_dim, int32_t d,
                                       const float* q2, const float* q1,
                                       bool fused) {
  if (fused && q1 != nullptr && hidden_dim <= kHiddenRotationFusedMaxDim) {
    RotateHiddenBf16Fused(hidden_bf16, rows, hidden_dim, d, q2, q1);
  } else {
    RotateHiddenBf16(hidden_bf16, rows, hidden_dim, d, q2, q1);
  }
}

// Builds the explicit [hidden_dim, hidden_dim] Kronecker rotation matrix
// K = (q1 ? q1 : I_m) (x) q2 such that (K * vec(X))[o * d + j] equals
// stage2(stage1(X))[o][j].
inline std::vector<float> BuildExplicitKronecker(const float* q1, int32_t m,
                                                 const float* q2, int32_t d) {
  const int32_t hidden_dim = m * d;
  std::vector<float> k_mat(static_cast<size_t>(hidden_dim) * hidden_dim, 0.0f);
  for (int32_t o = 0; o < m; ++o) {
    for (int32_t k = 0; k < m; ++k) {
      const float q1_ok = q1 != nullptr ? q1[static_cast<size_t>(o) * m + k]
                                        : (o == k ? 1.0f : 0.0f);
      for (int32_t j = 0; j < d; ++j) {
        for (int32_t i = 0; i < d; ++i) {
          const float q2_ji = q2[static_cast<size_t>(j) * d + i];
          k_mat[(static_cast<size_t>(o) * d + j) * hidden_dim +
                (static_cast<size_t>(k) * d + i)] = q1_ok * q2_ji;
        }
      }
    }
  }
  return k_mat;
}

// Gate activations matching int4_block_gemv.h (`gate`: 1=gelu_tanh, 2=gelu_erf,
// 3=silu).
inline double GateActivate(double x, int32_t gate_mode) {
  if (gate_mode == 1) {
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    return 0.5 * x *
           (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x)));
  }
  if (gate_mode == 2) {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    return 0.5 * x * (1.0 + std::erf(x * kInvSqrt2));
  }
  // gate_mode == 3 (SiLU)
  return x / (1.0 + std::exp(-x));
}

struct MoeRefParams {
  int32_t rows = 0;
  int32_t top_k = 0;
  int32_t experts = 0;
  int32_t model_dim = 0;
  int32_t hidden_dim = 0;
  int32_t gate_mode = 1;  // 1: gelu_tanh, 2: gelu_erf, 3: silu
  WeightEncoding weight_encoding = WeightEncoding::kInt4;
  int32_t gate_scale_cols = 1;
  int32_t up_scale_cols = 1;
  int32_t down_scale_cols = 1;
  int32_t hidden_rot_d = 0;
  const float* hidden_rot_q2 = nullptr;
  const float* hidden_rot_q1 = nullptr;
  // False: model's interleaved order (row o * experts + e).
  // True: expert-major order (row e * out_dim + o).
  bool expert_major = false;
};

// Brute-force float/double reference evaluation of CUSTOM "moe" with optional
// centered INT2 weights and optional hidden Kronecker rotation.
inline std::vector<float> EvalMoeOp(const MoeRefParams& p,
                                    const std::vector<float>& activation,
                                    const std::vector<int32_t>& top_indices,
                                    const std::vector<float>& top_weights,
                                    const uint8_t* gate_w, const float* gate_s,
                                    const uint8_t* up_w, const float* up_s,
                                    const uint8_t* down_w, const float* down_s,
                                    const float* per_expert_scale) {
  auto row_index = [&](int32_t e, int32_t o, int32_t out_dim) -> size_t {
    return p.expert_major ? static_cast<size_t>(e) * out_dim + o
                          : static_cast<size_t>(o) * p.experts + e;
  };
  std::vector<float> output(static_cast<size_t>(p.rows) * p.model_dim, 0.0f);
  std::vector<float> hidden(static_cast<size_t>(p.hidden_dim));
  for (int32_t r = 0; r < p.rows; ++r) {
    const float* x = activation.data() + static_cast<size_t>(r) * p.model_dim;
    std::vector<double> acc_out(static_cast<size_t>(p.model_dim), 0.0);
    for (int32_t k = 0; k < p.top_k; ++k) {
      const int32_t e = top_indices[static_cast<size_t>(r) * p.top_k + k];
      const double w = static_cast<double>(
                           top_weights[static_cast<size_t>(r) * p.top_k + k]) *
                       static_cast<double>(per_expert_scale[e]);
      for (int32_t h = 0; h < p.hidden_dim; ++h) {
        const size_t wrow = row_index(e, h, p.hidden_dim);
        double g = 0.0;
        double u = 0.0;
        for (int32_t c = 0; c < p.model_dim; ++c) {
          const double xv = static_cast<double>(x[c]);
          g += xv * static_cast<double>(DequantWeightValue(
                        gate_w, p.weight_encoding, wrow, c, p.model_dim, gate_s,
                        p.gate_scale_cols));
          u += xv * static_cast<double>(
                        DequantWeightValue(up_w, p.weight_encoding, wrow, c,
                                           p.model_dim, up_s, p.up_scale_cols));
        }
        hidden[h] = static_cast<float>(GateActivate(g, p.gate_mode) * u);
      }
      if (p.hidden_rot_q2 != nullptr) {
        RotateHiddenFp32(hidden.data(), /*rows=*/1, p.hidden_dim,
                         p.hidden_rot_d, p.hidden_rot_q2, p.hidden_rot_q1);
      }
      for (int32_t m = 0; m < p.model_dim; ++m) {
        const size_t wrow = row_index(e, m, p.model_dim);
        double dsum = 0.0;
        for (int32_t h = 0; h < p.hidden_dim; ++h) {
          dsum += static_cast<double>(hidden[h]) *
                  static_cast<double>(DequantWeightValue(
                      down_w, p.weight_encoding, wrow, h, p.hidden_dim, down_s,
                      p.down_scale_cols));
        }
        acc_out[m] += w * dsum;
      }
    }
    for (int32_t m = 0; m < p.model_dim; ++m) {
      output[static_cast<size_t>(r) * p.model_dim + m] =
          static_cast<float>(acc_out[m]);
    }
  }
  return output;
}

// Softmax + top-k routing reference from BF16-rounded logits matching
// LiteRtNvidiaLaunchMoeInt4BlockLogits.
inline void RouteFromLogits(const std::vector<float>& logits, int32_t rows,
                            int32_t experts, int32_t top_k, bool renormalize,
                            bool select_bf16_prob,
                            std::vector<int32_t>& top_indices,
                            std::vector<float>& top_weights) {
  top_indices.assign(static_cast<size_t>(rows) * top_k, 0);
  top_weights.assign(static_cast<size_t>(rows) * top_k, 0.0f);
  std::vector<float> probs(static_cast<size_t>(experts));
  std::vector<int32_t> order(static_cast<size_t>(experts));
  for (int32_t r = 0; r < rows; ++r) {
    const float* row = logits.data() + static_cast<size_t>(r) * experts;
    float max_v = row[0];
    for (int32_t e = 1; e < experts; ++e) max_v = std::max(max_v, row[e]);
    float sum_exp = 0.0f;
    for (int32_t e = 0; e < experts; ++e) {
      probs[e] = std::exp(row[e] - max_v);
      sum_exp += probs[e];
    }
    for (int32_t e = 0; e < experts; ++e) {
      probs[e] /= sum_exp;
      if (select_bf16_prob) probs[e] = RoundToBf16(probs[e]);
    }
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
    float denom = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      top_indices[static_cast<size_t>(r) * top_k + k] = order[k];
      top_weights[static_cast<size_t>(r) * top_k + k] = probs[order[k]];
      denom += probs[order[k]];
    }
    if (renormalize && denom > 0.0f) {
      if (select_bf16_prob) denom = RoundToBf16(denom);
      for (int32_t k = 0; k < top_k; ++k) {
        float w = top_weights[static_cast<size_t>(r) * top_k + k] / denom;
        if (select_bf16_prob) w = RoundToBf16(w);
        top_weights[static_cast<size_t>(r) * top_k + k] = w;
      }
    }
  }
}

}  // namespace litert::nvidia::moe_ext_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_EXT_REFERENCE_H_
