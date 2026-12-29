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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GDP3_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GDP3_REFERENCE_H_

// Host reference of odml.gdp3_block (gdp3_block.h) in double precision, for
// tests. No dependency: the shapes come from any struct with the fields of
// LiteRtNvidiaGdp3Params, and any head, key and value sizes work.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace litert::nvidia::gdp3_reference {

// The activation types, as LiteRtNvidiaGdp3Type numbers them.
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

inline double Softplus(double x) {
  return x > 20.0 ? x : std::log1p(std::exp(x));
}

inline double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-std::min(std::max(x, -80.0), 80.0)));
}

inline double Silu(double x) { return x * Sigmoid(x); }

// The decay of a token's first update, from the raw gate and the constants.
inline double Decay(double a_neg_exp, double alpha, double dt_bias,
                    double decay_min) {
  double g = a_neg_exp * Softplus(alpha + dt_bias);
  if (decay_min < 0.0) g = std::min(std::max(g, decay_min), 0.0);
  double decay = std::exp(std::min(std::max(g, -80.0), 0.0));
  if (decay_min > 0.0) decay = std::max(decay, decay_min);
  return decay;
}

// The operands as the kernel sees them: the activations already rounded to
// their type.
struct Operands {
  std::vector<float> conv_out;   // [B][T][H * (Dk + R * (Dk + Dv))]
  std::vector<float> alpha;      // [B][T][H]
  std::vector<float> beta;       // [B][T][R * H]
  std::vector<float> z_gate;     // [B][T][H * Dv]
  std::vector<float> a_neg_exp;  // [H]
  std::vector<float> dt_bias;    // [H]
  std::vector<float> o_norm;     // [H * Dv]
  std::vector<float> state;      // [B][H][Dv][Dk]
  std::optional<int32_t> valid_len;
};

// `out` [B][T][H * Dv] before it is stored (Stored() rounds it) and the new
// state. `Params` has the fields of LiteRtNvidiaGdp3Params.
template <class Params>
void Block(const Params& p, const Operands& in, std::vector<double>& out,
           std::vector<float>& new_state) {
  const size_t batch = p.batch, tokens = p.tokens, heads = p.heads;
  const size_t dk = p.key_dim, dv = p.value_dim, updates = p.householder;
  const size_t width = heads * (dk + updates * (dk + dv));
  const size_t active =
      in.valid_len.has_value()
          ? static_cast<size_t>(std::clamp<int64_t>(
                *in.valid_len, 0, static_cast<int64_t>(tokens)))
          : tokens;
  out.assign(batch * tokens * heads * dv, 0.0);
  new_state.assign(in.state.size(), 0.0f);
  std::vector<double> s(dv * dk), k(dk), q(dk), y(dv);
  for (size_t b = 0; b < batch; ++b) {
    for (size_t h = 0; h < heads; ++h) {
      const size_t state_at = (b * heads + h) * dv * dk;
      for (size_t i = 0; i < dv * dk; ++i) s[i] = in.state[state_at + i];
      for (size_t t = 0; t < active; ++t) {
        const size_t row = b * tokens + t;
        const float* c = &in.conv_out[row * width];
        const double decay = Decay(in.a_neg_exp[h], in.alpha[row * heads + h],
                                   in.dt_bias[h], p.decay_min);
        for (size_t r = 0; r < updates; ++r) {
          const float* k_raw = c + heads * dk + (r * heads + h) * dk;
          const float* v =
              c + heads * (1 + updates) * dk + (r * heads + h) * dv;
          double squares = 0.0;
          for (size_t j = 0; j < dk; ++j) {
            squares += static_cast<double>(k_raw[j]) * k_raw[j];
          }
          const double factor = 1.0 / std::sqrt(squares + p.l2_eps);
          for (size_t j = 0; j < dk; ++j) k[j] = k_raw[j] * factor;
          const double write =
              Sigmoid(in.beta[row * updates * heads + r * heads + h]);
          const double d = r == 0 ? decay : 1.0;
          for (size_t i = 0; i < dv; ++i) {
            double* s_row = &s[i * dk];
            double sk = 0.0;
            for (size_t j = 0; j < dk; ++j) sk += s_row[j] * k[j];
            const double delta = (v[i] - d * sk) * write;
            for (size_t j = 0; j < dk; ++j) {
              s_row[j] = d * s_row[j] + delta * k[j];
            }
          }
        }
        const float* q_raw = c + h * dk;
        double squares = 0.0;
        for (size_t j = 0; j < dk; ++j) {
          squares += static_cast<double>(q_raw[j]) * q_raw[j];
        }
        const double factor = 1.0 / std::sqrt(squares + p.l2_eps) /
                              std::sqrt(static_cast<double>(dk));
        for (size_t j = 0; j < dk; ++j) q[j] = q_raw[j] * factor;
        double mean = 0.0;
        for (size_t i = 0; i < dv; ++i) {
          double acc = 0.0;
          for (size_t j = 0; j < dk; ++j) acc += s[i * dk + j] * q[j];
          y[i] = acc * Silu(in.z_gate[(row * heads + h) * dv + i]);
          mean += y[i] * y[i];
        }
        const double norm = 1.0 / std::sqrt(mean / dv + p.rms_eps);
        for (size_t i = 0; i < dv; ++i) {
          out[(row * heads + h) * dv + i] = y[i] * norm * in.o_norm[h * dv + i];
        }
      }
      for (size_t i = 0; i < dv * dk; ++i) {
        new_state[state_at + i] = static_cast<float>(s[i]);
      }
    }
  }
}

}  // namespace litert::nvidia::gdp3_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GDP3_REFERENCE_H_
