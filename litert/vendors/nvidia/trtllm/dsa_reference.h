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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DSA_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DSA_REFERENCE_H_

// Double-precision host references for the DSA indexer and sparse attention.
// P is the corresponding launch parameter struct. Inputs are floats already
// rounded to their activation type. Read and write the actual cache bytes, not
// a higher precision shadow copy. No device or runtime headers required.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace litert::nvidia::dsa_reference {

// The wire values of LiteRtNvidiaDsaType.
inline constexpr int kFloat32 = 0;
inline constexpr int kFloat16 = 1;
inline constexpr int kBFloat16 = 2;
inline constexpr int kInt8Rows = 3;

// Byte buffers need not have the alignment or object type of T.
template <typename T>
inline T Read(const void* src) {
  T value;
  std::memcpy(&value, src, sizeof(value));
  return value;
}

inline float HalfBitsToFloat(uint16_t bits) {
  const int exponent = (bits >> 10) & 31;
  const int fraction = bits & 1023;
  if (exponent == 0) {
    return (bits & 0x8000 ? -0x1p-24f : 0x1p-24f) * fraction;
  }
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000) << 16;
  const uint32_t wide = sign | ((exponent == 31 ? 255 : exponent + 112) << 23) |
                        (fraction << 13);
  return Read<float>(&wide);
}

// Scale to units of the last representable place and round to nearest even.
// A carry from the significand increments the exponent, including at overflow.
inline uint16_t FloatToHalfBits(float value) {
  const uint16_t sign = std::signbit(value) ? 0x8000 : 0;
  const float x = std::abs(value);
  if (std::isnan(x)) return sign | 0x7e00;
  if (x >= 65536.0f) return sign | 0x7c00;
  if (x < 0x1p-14f) {
    return sign | static_cast<uint16_t>(std::nearbyint(x * 0x1p24f));
  }
  int exponent;
  const float fraction = std::frexp(x, &exponent);
  const int significand = static_cast<int>(std::nearbyint(fraction * 2048));
  return sign | ((exponent + 13) * 1024 + significand);
}

inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  return Read<float>(&wide);
}

inline uint16_t FloatToBf16Bits(float value) {
  if (std::isnan(value)) return 0x7fc0;
  const uint32_t bits = Read<uint32_t>(&value);
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline uint16_t SaturatedHalf(float value) {
  if (std::isnan(value)) return 0x7e00;
  if (std::abs(value) >= 65500.0f) return value < 0 ? 0xfbff : 0x7bff;
  return FloatToHalfBits(value);
}

inline float RoundActivation(int type, float value) {
  if (type == kFloat16) return HalfBitsToFloat(SaturatedHalf(value));
  if (type == kBFloat16) return Bf16BitsToFloat(FloatToBf16Bits(value));
  return value;
}

inline size_t RowBytes(int type, int dim) {
  if (type == kFloat32) return dim * sizeof(float);
  if (type == kFloat16 || type == kBFloat16) return dim * sizeof(uint16_t);
  return dim + sizeof(float);
}

inline void StoreRow(int type, int dim, const float* values, void* row) {
  auto* bytes = static_cast<uint8_t*>(row);
  if (type == kFloat32) {
    std::memcpy(row, values, dim * sizeof(float));
    return;
  }
  if (type == kFloat16 || type == kBFloat16) {
    for (int d = 0; d < dim; ++d) {
      const uint16_t bits = type == kFloat16 ? SaturatedHalf(values[d])
                                             : FloatToBf16Bits(values[d]);
      std::memcpy(bytes + d * sizeof(bits), &bits, sizeof(bits));
    }
    return;
  }

  // Symmetric int8 quantization uses the stored FP32 scale, including for
  // half-way products. The four scale bytes follow the codes, little-endian.
  auto sanitize = [](float x) {
    return std::isnan(x) ? 0.0f : std::clamp(x, -65500.0f, 65500.0f);
  };
  float peak = 0;
  for (int d = 0; d < dim; ++d) {
    peak = std::max(peak, std::abs(sanitize(values[d])));
  }
  const float scale = peak > 1e-12f ? peak / 127.0f : 0.0f;
  const float inverse = scale > 0 ? 1.0f / scale : 0.0f;
  for (int d = 0; d < dim; ++d) {
    const float code = std::nearbyint(sanitize(values[d]) * inverse);
    bytes[d] = static_cast<int8_t>(std::clamp(code, -127.0f, 127.0f));
  }
  const uint32_t bits = Read<uint32_t>(&scale);
  for (int i = 0; i < 4; ++i) bytes[dim + i] = (bits >> (8 * i)) & 255;
}

inline float RowScale(int type, int dim, const uint8_t* row) {
  if (type != kInt8Rows) return 1.0f;
  uint32_t bits = 0;
  for (int i = 0; i < 4; ++i) bits |= uint32_t{row[dim + i]} << (8 * i);
  return Read<float>(&bits);
}

inline float RawValue(int type, const uint8_t* row, int d) {
  if (type == kFloat32) return Read<float>(row + d * sizeof(float));
  if (type == kFloat16) {
    return HalfBitsToFloat(Read<uint16_t>(row + d * sizeof(uint16_t)));
  }
  if (type == kBFloat16) {
    return Bf16BitsToFloat(Read<uint16_t>(row + d * sizeof(uint16_t)));
  }
  return Read<int8_t>(row + d);
}

inline float Load(int type, int dim, const void* row, int d) {
  const auto* bytes = static_cast<const uint8_t*>(row);
  return RawValue(type, bytes, d) * RowScale(type, dim, bytes);
}

inline void LayerNorm(int dim, const float* key, const float* weight,
                      const float* bias, float eps, float* out) {
  const double mean = std::accumulate(key, key + dim, 0.0) / dim;
  double sum = 0;
  for (int d = 0; d < dim; ++d) {
    const double centered = key[d] - mean;
    sum += centered * centered;
  }
  const double inv = 1.0 / std::sqrt(sum / dim + eps);
  for (int d = 0; d < dim; ++d) {
    out[d] = static_cast<float>(
        std::fma((key[d] - mean) * inv, weight[d], bias[d]));
  }
}

// Independent of the packed representation: even a NaN beats an invalid slot.
inline bool Better(double a, int32_t i, double b, int32_t j) {
  if (i < 0 || j < 0) return i >= 0;
  if (std::isnan(a) != std::isnan(b)) return std::isnan(b);
  if (!std::isnan(a) && a != b) return a > b;
  return i < j;
}

inline double Dot(const float* x, const float* y, int dim) {
  double sum = 0;
  for (int d = 0; d < dim; ++d) sum += static_cast<double>(x[d]) * y[d];
  return sum;
}

inline int VisibleKeys(int start_pos, int t, int len) {
  const int64_t start = std::max(start_pos, 0);
  return static_cast<int>(std::min<int64_t>(start + t + 1, len));
}

// One row's scores, in token order. Pass the full tensors (including the
// updated cache); x is the raw input, not the normalized projection input.
template <typename P>
inline std::vector<double> Scores(const P& p, const float* q, const float* x,
                                  const float* proj, const void* cache,
                                  int start_pos, int b, int t) {
  const size_t r = static_cast<size_t>(b) * p.rows + t;
  const int dim = p.index_dim;
  std::vector<double> weights(p.index_heads);
  for (int h = 0; h < p.index_heads; ++h) {
    weights[h] = Dot(x + r * p.model_dim, proj + h * p.model_dim, p.model_dim) *
                 p.weight_scale;
  }
  const size_t stride = RowBytes(p.cache_type, dim);
  const auto* keys =
      static_cast<const uint8_t*>(cache) + b * stride * p.cache_len;
  const int n = VisibleKeys(start_pos, t, p.cache_len);
  std::vector<double> scores(n);
  std::vector<float> key(dim);
  for (int j = 0; j < n; ++j) {
    const uint8_t* row = keys + j * stride;
    const double scale = RowScale(p.cache_type, dim, row);
    for (int d = 0; d < dim; ++d) key[d] = RawValue(p.cache_type, row, d);
    for (int h = 0; h < p.index_heads; ++h) {
      const float* query = q + (r * p.index_heads + h) * dim;
      const double dot = Dot(query, key.data(), dim) * scale;
      // Keep a NaN dot product: fmax would turn it into an ordinary zero.
      scores[j] = std::fma(weights[h], std::max(dot, 0.0), scores[j]);
    }
  }
  return scores;
}

// q [B,T,Hi,Di], k_new [B,T,Di], x [B,T,Dx], proj [Hi,Dx], affine
// parameters [Di], in-place cache [B,L,bytes], ids [B,T,K]. Causality lets
// us write each row immediately before selecting its keys.
template <typename P>
inline void Indexer(const P& p, const float* q, const float* k_new,
                    const float* x, const float* proj, const float* norm_w,
                    const float* norm_b, void* cache, int start_pos,
                    int32_t* ids) {
  const int64_t start = std::max(start_pos, 0);
  const size_t stride = RowBytes(p.cache_type, p.index_dim);
  std::vector<float> normalized(p.index_dim);
  for (int b = 0; b < p.batch; ++b) {
    for (int t = 0; t < p.rows; ++t) {
      const size_t r = static_cast<size_t>(b) * p.rows + t;
      if (start + t < p.cache_len) {
        LayerNorm(p.index_dim, k_new + r * p.index_dim, norm_w, norm_b,
                  p.norm_eps, normalized.data());
        const size_t dst = static_cast<size_t>(b) * p.cache_len + start + t;
        StoreRow(p.cache_type, p.index_dim, normalized.data(),
                 static_cast<uint8_t*>(cache) + dst * stride);
      }
      const int n = VisibleKeys(start_pos, t, p.cache_len);
      int32_t* result = ids + r * p.topk;
      if (n <= p.topk) {
        std::iota(result, result + n, 0);
        std::fill(result + n, result + p.topk, -1);
        continue;
      }
      const auto scores = Scores(p, q, x, proj, cache, start_pos, b, t);
      std::vector<int32_t> order(n);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + p.topk, order.end(),
                        [&](int i, int j) {
                          return Better(scores[i], i, scores[j], j);
                        });
      std::copy_n(order.begin(), p.topk, result);
    }
  }
}

// One query head. Use the ordinary two-pass stable softmax, with a distinct
// term for each occurrence of a valid token, independent of device splits.
template <typename P>
inline void AttendHead(const P& p, const float* q, const uint8_t* keys,
                       const uint8_t* values, const std::vector<int>& tokens,
                       double* out) {
  const int dim = p.head_dim;
  std::fill_n(out, dim, 0.0);
  if (tokens.empty()) return;
  const size_t stride = RowBytes(p.cache_type, dim);
  std::vector<double> logits(tokens.size());
  for (size_t i = 0; i < tokens.size(); ++i) {
    const uint8_t* key = keys + tokens[i] * stride;
    double dot = 0;
    for (int d = 0; d < dim; ++d) {
      dot += static_cast<double>(q[d]) * Load(p.cache_type, dim, key, d);
    }
    logits[i] = dot * p.scale;
  }
  const double peak = *std::max_element(logits.begin(), logits.end());
  double sum = 0;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const double weight = std::exp(logits[i] - peak);
    sum += weight;
    const uint8_t* value = values + tokens[i] * stride;
    for (int d = 0; d < dim; ++d) {
      out[d] += weight * Load(p.cache_type, dim, value, d);
    }
  }
  for (int d = 0; d < dim; ++d) {
    out[d] = RoundActivation(p.act_type, static_cast<float>(out[d] / sum));
  }
}

// q and out [B,T,Hq,Dh], caches [B,Hkv,L,bytes], ids [B,T,K], optional
// k_new and v_new [B,T,Hkv,Dh]. The output includes the activation store.
template <typename P>
inline void SparseAttention(const P& p, const float* q, void* kc, void* vc,
                            const int32_t* ids, int start_pos,
                            const float* k_new, const float* v_new,
                            double* out) {
  const int64_t start = std::max(start_pos, 0);
  const size_t stride = RowBytes(p.cache_type, p.head_dim);
  auto* keys = static_cast<uint8_t*>(kc);
  auto* values = static_cast<uint8_t*>(vc);
  for (int b = 0; b < p.batch; ++b) {
    for (int t = 0; t < p.rows; ++t) {
      const size_t r = static_cast<size_t>(b) * p.rows + t;
      const size_t first = static_cast<size_t>(b) * p.kv_heads;
      if (p.write && start + t < p.cache_len) {
        for (int g = 0; g < p.kv_heads; ++g) {
          const size_t src = (r * p.kv_heads + g) * p.head_dim;
          const size_t dst = ((first + g) * p.cache_len + start + t) * stride;
          StoreRow(p.cache_type, p.head_dim, k_new + src, keys + dst);
          StoreRow(p.cache_type, p.head_dim, v_new + src, values + dst);
        }
      }
      const int n = VisibleKeys(start_pos, t, p.cache_len);
      std::vector<int> tokens;
      if (n <= p.topk) {
        tokens.resize(n);
        std::iota(tokens.begin(), tokens.end(), 0);
      } else {
        for (int i = 0; i < p.topk; ++i) {
          const int j = ids[r * p.topk + i];
          if (j >= 0 && j < n) tokens.push_back(j);
        }
      }
      for (int h = 0; h < p.q_heads; ++h) {
        const int g = h / (p.q_heads / p.kv_heads);
        const size_t offset = (first + g) * p.cache_len * stride;
        const size_t head = (r * p.q_heads + h) * p.head_dim;
        AttendHead(p, q + head, keys + offset, values + offset, tokens,
                   out + head);
      }
    }
  }
}

}  // namespace litert::nvidia::dsa_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DSA_REFERENCE_H_
