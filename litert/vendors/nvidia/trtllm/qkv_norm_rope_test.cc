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

#include "litert/vendors/nvidia/trtllm/qkv_norm_rope.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"

namespace {

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation Upload(const void* data, size_t bytes) {
  void* pointer = nullptr;
  EXPECT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
  if (data != nullptr) {
    EXPECT_EQ(cudaMemcpy(pointer, data, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return CudaAllocation(pointer);
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

uint16_t FloatToFp16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t abs_bits = bits & 0x7fffffffu;
  if (abs_bits > 0x7f800000u) {
    const uint16_t payload =
        static_cast<uint16_t>((abs_bits & 0x7fffffu) >> 13);
    return static_cast<uint16_t>(sign | 0x7e00u | payload | 1u);
  }
  if (abs_bits >= 0x47800000u) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  const int32_t exponent = static_cast<int32_t>((abs_bits >> 23) & 0xffu) - 112;
  uint32_t mantissa = abs_bits & 0x7fffffu;
  if (exponent <= 0) {
    if (exponent < -10) return static_cast<uint16_t>(sign);
    mantissa |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exponent);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (rest > halfway || (rest == halfway && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half =
      sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1fffu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(half);
}

// The composite's decomposition: per-head RMS norm (scale for q and k, none
// for v), then the half-rotation RoPE whose first rotary / 2 pairs
// (i, i + depth / 2) turn, with timescales spaced over all depth / 2 pairs.
void Reference(const LiteRtNvidiaQkvNormRopeParams& p,
               const std::vector<uint16_t>& qkv,
               const std::vector<int32_t>& positions,
               const std::vector<float>& q_scale,
               const std::vector<float>& k_scale, std::vector<float>& q,
               std::vector<float>& k, std::vector<float>& v) {
  const int total = p.heads + 2 * p.kv_heads;
  std::vector<double> head(p.depth);
  for (int t = 0; t < p.tokens; ++t) {
    for (int h = 0; h < total; ++h) {
      double sum = 0.0;
      for (int i = 0; i < p.depth; ++i) {
        head[i] = Bf16BitsToFloat(
            qkv[(static_cast<size_t>(t) * total + h) * p.depth + i]);
        sum += head[i] * head[i];
      }
      const bool is_q = h < p.heads;
      const bool is_k = !is_q && h < p.heads + p.kv_heads;
      if (is_q || is_k || p.has_v_norm) {
        const double inv = 1.0 / std::sqrt(sum / p.depth + p.epsilon);
        for (int i = 0; i < p.depth; ++i) {
          head[i] *= inv * (is_q ? q_scale[i] : (is_k ? k_scale[i] : 1.0));
        }
      }
      if (is_q || is_k) {
        const int half = p.rotary / 2;
        const double log_step =
            std::log(p.max_timescale / p.min_timescale) / (p.depth / 2);
        for (int i = 0; i < half; ++i) {
          const double inv_timescale =
              std::exp(-i * log_step) / p.min_timescale;
          const double angle = positions[t] * inv_timescale;
          const double x1 = head[i];
          const double x2 = head[i + p.depth / 2];
          head[i] = x1 * std::cos(angle) - x2 * std::sin(angle);
          head[i + p.depth / 2] = x2 * std::cos(angle) + x1 * std::sin(angle);
        }
      }
      std::vector<float>& out = is_q ? q : (is_k ? k : v);
      const int local =
          is_q ? h : (is_k ? h - p.heads : h - p.heads - p.kv_heads);
      const int heads = is_q ? p.heads : p.kv_heads;
      static_cast<void>(heads);
      for (int i = 0; i < p.depth; ++i) {
        out[(static_cast<size_t>(local) * p.tokens + t) * p.depth + i] =
            static_cast<float>(head[i]);
      }
    }
  }
}

void RunCase(LiteRtNvidiaQkvNormRopeParams p) {
  SCOPED_TRACE(::testing::Message()
               << "tokens=" << p.tokens << " heads=" << p.heads
               << " kv=" << p.kv_heads << " depth=" << p.depth
               << " rotary=" << p.rotary << " v_norm=" << p.has_v_norm);
  ASSERT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&p));
  const int total = p.heads + 2 * p.kv_heads;
  std::vector<uint16_t> qkv(static_cast<size_t>(p.tokens) * total * p.depth);
  for (size_t i = 0; i < qkv.size(); ++i) {
    qkv[i] =
        FloatToBf16Bits(static_cast<float>((i * 37 + 11) % 211) / 53.0f - 2.0f);
  }
  std::vector<int32_t> positions(p.tokens);
  for (int t = 0; t < p.tokens; ++t) positions[t] = 1000 + 7 * t;
  std::vector<float> q_scale(p.depth);
  std::vector<float> k_scale(p.depth);
  for (int i = 0; i < p.depth; ++i) {
    q_scale[i] = 0.5f + 0.01f * static_cast<float>(i % 17);
    k_scale[i] = 1.5f - 0.02f * static_cast<float>(i % 13);
  }
  auto d_qkv = Upload(qkv.data(), qkv.size() * 2);
  auto d_pos = Upload(positions.data(), positions.size() * 4);
  auto d_qs = Upload(q_scale.data(), q_scale.size() * 4);
  auto d_ks = Upload(k_scale.data(), k_scale.size() * 4);
  const size_t q_count = static_cast<size_t>(p.heads) * p.tokens * p.depth;
  const size_t kv_count = static_cast<size_t>(p.kv_heads) * p.tokens * p.depth;
  auto d_q = Upload(nullptr, q_count * 2);
  auto d_k = Upload(nullptr, kv_count * 2);
  auto d_v = Upload(nullptr, kv_count * 2);
  ASSERT_EQ(LiteRtNvidiaLaunchQkvNormRope(
                &p, d_qkv.get(), static_cast<const int32_t*>(d_pos.get()),
                static_cast<const float*>(d_qs.get()),
                static_cast<const float*>(d_ks.get()), d_q.get(), d_k.get(),
                d_v.get(), nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> q(q_count), k(kv_count), v(kv_count);
  ASSERT_EQ(
      cudaMemcpy(q.data(), d_q.get(), q_count * 2, cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(k.data(), d_k.get(), kv_count * 2, cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(v.data(), d_v.get(), kv_count * 2, cudaMemcpyDeviceToHost),
      cudaSuccess);
  std::vector<float> rq(q_count), rk(kv_count), rv(kv_count);
  Reference(p, qkv, positions, q_scale, k_scale, rq, rk, rv);
  const auto check = [](const std::vector<uint16_t>& got,
                        const std::vector<float>& want, const char* what) {
    for (size_t i = 0; i < got.size(); ++i) {
      const float value = Bf16BitsToFloat(got[i]);
      ASSERT_NEAR(value, want[i], 1e-2f * std::fabs(want[i]) + 2e-2f)
          << what << " index " << i;
    }
  };
  check(q, rq, "q");
  check(k, rk, "k");
  check(v, rv, "v");
}

TEST(QkvNormRopeTest, MatchesReference) {
  // Gemma 4 26B-A4B's local layers: 16 query heads, 8 KV heads of depth 256,
  // full rotation at base 10,000, value norm; decode and a prefill chunk.
  RunCase({1, 16, 8, 256, 256, 1, 1e-6f, 1.0f, 10000.0f});
  RunCase({37, 16, 8, 256, 256, 1, 1e-6f, 1.0f, 10000.0f});
  // Proportional RoPE with depth 512, a quarter of the pairs turning.
  RunCase({5, 16, 2, 512, 128, 0, 1e-6f, 1.0f, 1000000.0f});
  // Qwen 3.5's full-attention layers: 24 query heads, 4 KV heads of depth
  // 256, a quarter of the pairs turning, no value norm.
  RunCase({1, 24, 4, 256, 64, 0, 1e-6f, 1.0f, 1e28f});
  RunCase({70, 24, 4, 256, 64, 0, 1e-6f, 1.0f, 1e28f});
  // Small odd shapes.
  RunCase({3, 2, 1, 64, 32, 1, 1e-5f, 1.0f, 500.0f});
}

// Qwen 3.5 rotates 64 of its 256 dims at base 1e7; its export states this as
// proportion 0.25 and max_timescale 1e7^(256 / 64) = 1e28 over the whole
// depth. The composite's timescales must reproduce the model's
// 1e7^(-2i / 64), the frequencies of its exported decomposition.
TEST(QkvNormRopeTest, ProportionalTimescalesMatchQwen35) {
  constexpr int kDepth = 256;
  constexpr int kRotary = 64;
  const double log_step = std::log(1e28) / (kDepth / 2);
  for (int i = 0; i < kRotary / 2; ++i) {
    const double composite = std::exp(-i * log_step);
    const double model = std::pow(1e7, -2.0 * i / kRotary);
    EXPECT_NEAR(composite / model, 1.0, 1e-9) << "pair " << i;
  }
}

TEST(QkvNormRopeTest, RejectsInvalidParams) {
  LiteRtNvidiaQkvNormRopeParams p = {1, 16, 8, 256, 256, 1, 1e-6f, 1.0f, 1e4f};
  EXPECT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p.kv_fp16 = 1;
  EXPECT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p.kv_fp16 = -1;
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p.kv_fp16 = 2;
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p.kv_fp16 = 0;
  p.rotary = 258;
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p = {1, 16, 8, 2048, 256, 1, 1e-6f, 1.0f, 1e4f};
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p = {0, 16, 8, 256, 256, 1, 1e-6f, 1.0f, 1e4f};
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(&p));
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(nullptr));
}

TEST(QkvNormRopeTest, KvFp16MatchesBf16OutputCastToFp16BitExact) {
  const std::vector<LiteRtNvidiaQkvNormRopeParams> cases = {
      {1, 16, 8, 256, 256, 1, 1e-6f, 1.0f, 10000.0f, 0},
      {5, 16, 8, 256, 256, 1, 1e-6f, 1.0f, 10000.0f, 0},
      {5, 16, 8, 256, 64, 0, 1e-6f, 1.0f, 1e28f, 0},
      {3, 4, 2, 128, 64, 1, 1e-5f, 1.0f, 500.0f, 0},
  };
  for (LiteRtNvidiaQkvNormRopeParams bf16_p : cases) {
    LiteRtNvidiaQkvNormRopeParams fp16_p = bf16_p;
    fp16_p.kv_fp16 = 1;
    ASSERT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&bf16_p));
    ASSERT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&fp16_p));
    SCOPED_TRACE(::testing::Message()
                 << "tokens=" << bf16_p.tokens << " depth=" << bf16_p.depth
                 << " rotary=" << bf16_p.rotary
                 << " has_v_norm=" << bf16_p.has_v_norm);

    const int total = bf16_p.heads + 2 * bf16_p.kv_heads;
    std::vector<uint16_t> qkv(static_cast<size_t>(bf16_p.tokens) * total *
                              bf16_p.depth);
    for (size_t i = 0; i < qkv.size(); ++i) {
      const float val =
          static_cast<float>(static_cast<int>(i * 41 + 17) % 251) / 37.0f -
          3.4f;
      qkv[i] = FloatToBf16Bits(val);
    }
    std::vector<int32_t> positions(bf16_p.tokens);
    for (int t = 0; t < bf16_p.tokens; ++t) positions[t] = 1021 + 13 * t;
    std::vector<float> q_scale(bf16_p.depth), k_scale(bf16_p.depth);
    for (int i = 0; i < bf16_p.depth; ++i) {
      q_scale[i] = 0.6f + 0.015f * static_cast<float>(i % 19);
      // Include subnormal/large dynamic range scales to test rounding parity.
      k_scale[i] = (i % 29 == 0) ? 1e-6f : (i % 31 == 0 ? 40.0f : 1.3f);
    }

    auto d_qkv = Upload(qkv.data(), qkv.size() * 2);
    auto d_pos = Upload(positions.data(), positions.size() * 4);
    auto d_qs = Upload(q_scale.data(), q_scale.size() * 4);
    auto d_ks = Upload(k_scale.data(), k_scale.size() * 4);
    const size_t q_count =
        static_cast<size_t>(bf16_p.heads) * bf16_p.tokens * bf16_p.depth;
    const size_t kv_count =
        static_cast<size_t>(bf16_p.kv_heads) * bf16_p.tokens * bf16_p.depth;
    auto d_q_bf16 = Upload(nullptr, q_count * 2);
    auto d_k_bf16 = Upload(nullptr, kv_count * 2);
    auto d_v_bf16 = Upload(nullptr, kv_count * 2);
    auto d_q_fp16 = Upload(nullptr, q_count * 2);
    auto d_k_fp16 = Upload(nullptr, kv_count * 2);
    auto d_v_fp16 = Upload(nullptr, kv_count * 2);

    ASSERT_EQ(
        LiteRtNvidiaLaunchQkvNormRope(
            &bf16_p, d_qkv.get(), static_cast<const int32_t*>(d_pos.get()),
            static_cast<const float*>(d_qs.get()),
            static_cast<const float*>(d_ks.get()), d_q_bf16.get(),
            d_k_bf16.get(), d_v_bf16.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchQkvNormRope(
            &fp16_p, d_qkv.get(), static_cast<const int32_t*>(d_pos.get()),
            static_cast<const float*>(d_qs.get()),
            static_cast<const float*>(d_ks.get()), d_q_fp16.get(),
            d_k_fp16.get(), d_v_fp16.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> q_bf16(q_count), k_bf16(kv_count), v_bf16(kv_count);
    std::vector<uint16_t> q_fp16(q_count), k_fp16(kv_count), v_fp16(kv_count);
    ASSERT_EQ(cudaMemcpy(q_bf16.data(), d_q_bf16.get(), q_count * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(k_bf16.data(), d_k_bf16.get(), kv_count * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(v_bf16.data(), d_v_bf16.get(), kv_count * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(q_fp16.data(), d_q_fp16.get(), q_count * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(k_fp16.data(), d_k_fp16.get(), kv_count * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(v_fp16.data(), d_v_fp16.get(), kv_count * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    EXPECT_EQ(std::memcmp(q_fp16.data(), q_bf16.data(), q_count * 2), 0);
    std::vector<uint16_t> expected_k(kv_count), expected_v(kv_count);
    for (size_t i = 0; i < kv_count; ++i) {
      expected_k[i] = FloatToFp16Bits(Bf16BitsToFloat(k_bf16[i]));
      expected_v[i] = FloatToFp16Bits(Bf16BitsToFloat(v_bf16[i]));
    }
    EXPECT_EQ(k_fp16, expected_k);
    EXPECT_EQ(v_fp16, expected_v);
  }
}

// The fused KV write (LiteRtNvidiaLaunchQkvNormRopeKvWrite). Its reference is
// the base kernel's FP16 k and v, written on the host into a copy of the
// caches at the rows the header gives for the update's two forms.

struct KvWriteInputs {
  std::vector<uint16_t> qkv;
  std::vector<int32_t> positions;
  std::vector<float> q_scale;
  std::vector<float> k_scale;
};

KvWriteInputs MakeKvWriteInputs(const LiteRtNvidiaQkvNormRopeParams& p,
                                uint32_t seed) {
  KvWriteInputs in;
  const int total = p.heads + 2 * p.kv_heads;
  in.qkv.resize(static_cast<size_t>(p.tokens) * total * p.depth);
  uint32_t state = seed * 2654435761u + 12345u;
  for (uint16_t& value : in.qkv) {
    state = state * 1664525u + 1013904223u;
    value = FloatToBf16Bits(
        static_cast<float>(static_cast<int>(state >> 8) % 4001 - 2000) /
        317.0f);
  }
  in.positions.resize(p.tokens);
  for (int t = 0; t < p.tokens; ++t) {
    in.positions[t] = static_cast<int32_t>(seed % 5000) + 3 * t;
  }
  in.q_scale.resize(p.depth);
  in.k_scale.resize(p.depth);
  for (int i = 0; i < p.depth; ++i) {
    in.q_scale[i] = 0.5f + 0.01f * static_cast<float>((i + seed) % 17);
    in.k_scale[i] = 1.5f - 0.02f * static_cast<float>((i + seed) % 13);
  }
  return in;
}

// Bytes no kernel output looks like: what a cache holds before a write.
std::vector<uint16_t> CacheNoise(size_t count, uint32_t seed) {
  std::vector<uint16_t> noise(count);
  uint32_t state = seed * 747796405u + 2891336453u;
  for (uint16_t& value : noise) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<uint16_t>(state >> 13);
  }
  return noise;
}

std::vector<uint16_t> Download(const void* device, size_t count) {
  std::vector<uint16_t> host(count);
  EXPECT_EQ(cudaMemcpy(host.data(), device, count * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return host;
}

// q, k and v of the base kernel with FP16 keys and values.
struct BaseOutputs {
  std::vector<uint16_t> q;
  std::vector<uint16_t> k;
  std::vector<uint16_t> v;
};

BaseOutputs RunBaseFp16(LiteRtNvidiaQkvNormRopeParams p,
                        const KvWriteInputs& in) {
  p.kv_fp16 = 1;
  const size_t q_count = static_cast<size_t>(p.heads) * p.tokens * p.depth;
  const size_t kv_count = static_cast<size_t>(p.kv_heads) * p.tokens * p.depth;
  auto d_qkv = Upload(in.qkv.data(), in.qkv.size() * 2);
  auto d_pos = Upload(in.positions.data(), in.positions.size() * 4);
  auto d_qs = Upload(in.q_scale.data(), in.q_scale.size() * 4);
  auto d_ks = Upload(in.k_scale.data(), in.k_scale.size() * 4);
  auto d_q = Upload(nullptr, q_count * 2);
  auto d_k = Upload(nullptr, kv_count * 2);
  auto d_v = Upload(nullptr, kv_count * 2);
  EXPECT_EQ(LiteRtNvidiaLaunchQkvNormRope(
                &p, d_qkv.get(), static_cast<const int32_t*>(d_pos.get()),
                static_cast<const float*>(d_qs.get()),
                static_cast<const float*>(d_ks.get()), d_q.get(), d_k.get(),
                d_v.get(), nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return {Download(d_q.get(), q_count), Download(d_k.get(), kv_count),
          Download(d_v.get(), kv_count)};
}

// What the update writes: `ring` and the device arrays of its form.
struct KvWriteSpec {
  int cache_rows = 0;
  bool ring = false;
  int32_t params[7] = {0, 0, 0, 0, 0, 0, 0};
  int32_t start_k[4] = {0, 0, 0, 0};
  int32_t start_v[4] = {0, 0, 0, 0};
};

// The rows `update` [kv_heads, tokens, depth] of the base kernel go to in
// `cache` [kv_heads, cache_rows, depth], written on the host; `start` is the
// linear form's start index of this cache.
void ApplyReferenceWrite(const LiteRtNvidiaQkvNormRopeParams& p,
                         const KvWriteSpec& spec, int32_t start,
                         const std::vector<uint16_t>& update,
                         std::vector<uint16_t>& cache) {
  const int rows = spec.cache_rows;
  for (int t = 0; t < p.tokens; ++t) {
    int row = -1;
    if (spec.ring) {
      const int32_t write = spec.params[0];
      const int32_t valid = spec.params[3];
      if (write < 0 || valid <= 0 || valid > p.tokens || t >= valid) continue;
      row = (write % rows + t) % rows;
    } else {
      const int last = rows - p.tokens;
      row = (start < 0 ? 0 : (start > last ? last : start)) + t;
    }
    for (int h = 0; h < p.kv_heads; ++h) {
      std::memcpy(&cache[(static_cast<size_t>(h) * rows + row) * p.depth],
                  &update[(static_cast<size_t>(h) * p.tokens + t) * p.depth],
                  static_cast<size_t>(p.depth) * sizeof(uint16_t));
    }
  }
}

// One fused launch against the reference: q equal to the base kernel's, both
// caches equal, byte for byte, to the noise with the base kernel's rows
// written where the update writes them.
void RunKvWriteCase(LiteRtNvidiaQkvNormRopeParams p, const KvWriteSpec& spec,
                    uint32_t seed) {
  p.kv_fp16 = 1;
  SCOPED_TRACE(::testing::Message()
               << "tokens=" << p.tokens << " heads=" << p.heads
               << " kv=" << p.kv_heads << " depth=" << p.depth
               << " rows=" << spec.cache_rows << " ring=" << spec.ring
               << " write=" << spec.params[0] << " valid=" << spec.params[3]
               << " start_k=" << spec.start_k[2]
               << " start_v=" << spec.start_v[3]);
  ASSERT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&p));
  const KvWriteInputs in = MakeKvWriteInputs(p, seed);
  const BaseOutputs base = RunBaseFp16(p, in);
  const size_t cache_count =
      static_cast<size_t>(p.kv_heads) * spec.cache_rows * p.depth;
  const std::vector<uint16_t> noise_k = CacheNoise(cache_count, seed + 1);
  const std::vector<uint16_t> noise_v = CacheNoise(cache_count, seed + 2);
  std::vector<uint16_t> want_k = noise_k;
  std::vector<uint16_t> want_v = noise_v;
  ApplyReferenceWrite(p, spec, spec.start_k[2], base.k, want_k);
  ApplyReferenceWrite(p, spec, spec.start_v[3], base.v, want_v);

  auto d_qkv = Upload(in.qkv.data(), in.qkv.size() * 2);
  auto d_pos = Upload(in.positions.data(), in.positions.size() * 4);
  auto d_qs = Upload(in.q_scale.data(), in.q_scale.size() * 4);
  auto d_ks = Upload(in.k_scale.data(), in.k_scale.size() * 4);
  auto d_q = Upload(nullptr, base.q.size() * 2);
  auto d_cache_k = Upload(noise_k.data(), cache_count * 2);
  auto d_cache_v = Upload(noise_v.data(), cache_count * 2);
  auto d_params = Upload(spec.params, sizeof(spec.params));
  auto d_start_k = Upload(spec.start_k, sizeof(spec.start_k));
  auto d_start_v = Upload(spec.start_v, sizeof(spec.start_v));
  // Only the arrays of the update's form are given.
  const LiteRtNvidiaQkvKvWrite write = {
      d_cache_k.get(),
      d_cache_v.get(),
      spec.cache_rows,
      spec.ring ? 1 : 0,
      spec.ring ? static_cast<const int32_t*>(d_params.get()) : nullptr,
      spec.ring ? nullptr : static_cast<const int32_t*>(d_start_k.get()),
      spec.ring ? nullptr : static_cast<const int32_t*>(d_start_v.get())};
  ASSERT_EQ(
      LiteRtNvidiaLaunchQkvNormRopeKvWrite(
          &p, &write, d_qkv.get(), static_cast<const int32_t*>(d_pos.get()),
          static_cast<const float*>(d_qs.get()),
          static_cast<const float*>(d_ks.get()), d_q.get(), nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const std::vector<uint16_t> q = Download(d_q.get(), base.q.size());
  const std::vector<uint16_t> got_k = Download(d_cache_k.get(), cache_count);
  const std::vector<uint16_t> got_v = Download(d_cache_v.get(), cache_count);
  EXPECT_EQ(std::memcmp(q.data(), base.q.data(), q.size() * 2), 0) << "q";
  EXPECT_EQ(std::memcmp(got_k.data(), want_k.data(), cache_count * 2), 0)
      << "key cache";
  EXPECT_EQ(std::memcmp(got_v.data(), want_v.data(), cache_count * 2), 0)
      << "value cache";
}

// Gemma 4 26B-A4B's layers (16 query heads, 8 KV heads of depth 256, full
// rotation, value norm), a proportional RoPE of depth 512 without a value
// norm, and a small shape.
std::vector<LiteRtNvidiaQkvNormRopeParams> KvWriteShapes(int tokens) {
  return {
      {tokens, 16, 8, 256, 256, 1, 1e-6f, 1.0f, 10000.0f, 1},
      {tokens, 4, 1, 512, 128, 0, 1e-6f, 1.0f, 1000000.0f, 1},
      {tokens, 2, 1, 64, 64, 1, 1e-5f, 1.0f, 500.0f, 1},
  };
}

// Values of the arrays' unused elements: a kernel that read one of them as a
// position would write a wrong row or outside the cache.
constexpr int32_t kUnusedLarge = 0x3fffffff;
constexpr int32_t kUnusedNegative = -77777;

TEST(QkvNormRopeKvWriteTest, LinearWriteMatchesTheBaseKernelAndTheUpdate) {
  uint32_t seed = 1;
  for (int tokens : {1, 2, 5, 8}) {
    for (const LiteRtNvidiaQkvNormRopeParams& p : KvWriteShapes(tokens)) {
      for (int rows : {tokens, 64, 1024}) {
        // In range, the last start that fits, past it and negative (both
        // clamped as the slice update clamps them).
        const int32_t starts[] = {0, 5, rows - tokens, rows - tokens + 3, -4};
        const int count = static_cast<int>(std::size(starts));
        for (int i = 0; i < count; ++i) {
          KvWriteSpec spec;
          spec.cache_rows = rows;
          spec.ring = false;
          // The keys and the values start at different rows; the ring's
          // parameters are not read.
          const int32_t start_k = starts[i];
          const int32_t start_v = starts[(i + 2) % count];
          const int32_t k_indices[4] = {kUnusedLarge, kUnusedNegative, start_k,
                                        kUnusedLarge};
          const int32_t v_indices[4] = {kUnusedNegative, kUnusedLarge,
                                        kUnusedLarge, start_v};
          std::memcpy(spec.start_k, k_indices, sizeof(k_indices));
          std::memcpy(spec.start_v, v_indices, sizeof(v_indices));
          for (int32_t& value : spec.params) value = kUnusedNegative;
          RunKvWriteCase(p, spec, seed++);
        }
      }
    }
  }
}

TEST(QkvNormRopeKvWriteTest, RingWriteMatchesTheBaseKernelAndTheUpdate) {
  uint32_t seed = 1000;
  for (int tokens : {1, 2, 5, 8}) {
    for (const LiteRtNvidiaQkvNormRopeParams& p : KvWriteShapes(tokens)) {
      for (int rows : {tokens, 64, 1024}) {
        // At the start, across the end of the ring, and positions beyond it.
        for (int32_t write : {0, rows - 2, rows + 7, 3 * rows - 1}) {
          if (write < 0) continue;
          for (int32_t valid : {tokens, tokens - 1, 1}) {
            KvWriteSpec spec;
            spec.cache_rows = rows;
            spec.ring = true;
            const int32_t params[7] = {
                write,        kUnusedLarge,    kUnusedNegative, valid,
                kUnusedLarge, kUnusedNegative, kUnusedLarge};
            std::memcpy(spec.params, params, sizeof(params));
            // The linear form's start indices are not read.
            for (int32_t& value : spec.start_k) value = kUnusedNegative;
            for (int32_t& value : spec.start_v) value = kUnusedLarge;
            RunKvWriteCase(p, spec, seed++);
          }
        }
      }
    }
  }
}

TEST(QkvNormRopeKvWriteTest, AnInvalidRingUpdateWritesNoRow) {
  uint32_t seed = 5000;
  for (int tokens : {1, 5, 8}) {
    const LiteRtNvidiaQkvNormRopeParams p = {tokens, 16,    8,    256,      256,
                                             1,      1e-6f, 1.0f, 10000.0f, 1};
    const int rows = 64;
    // A negative position, no valid token, more valid tokens than tokens.
    const int32_t cases[][2] = {
        {-1, tokens}, {5, 0}, {5, -3}, {5, tokens + 1}, {-9, 0}};
    for (const auto& c : cases) {
      KvWriteSpec spec;
      spec.cache_rows = rows;
      spec.ring = true;
      spec.params[0] = c[0];
      spec.params[3] = c[1];
      // The reference leaves both caches as they were; q is still computed.
      RunKvWriteCase(p, spec, seed++);
    }
  }
}

TEST(QkvNormRopeKvWriteTest, RejectsInvalidArguments) {
  LiteRtNvidiaQkvNormRopeParams p = {2, 16,    8,    256,      256,
                                     1, 1e-6f, 1.0f, 10000.0f, 1};
  const KvWriteInputs in = MakeKvWriteInputs(p, 7);
  const int rows = 16;
  const size_t cache_count = static_cast<size_t>(p.kv_heads) * rows * p.depth;
  const std::vector<uint16_t> noise = CacheNoise(cache_count, 9);
  auto d_qkv = Upload(in.qkv.data(), in.qkv.size() * 2);
  auto d_pos = Upload(in.positions.data(), in.positions.size() * 4);
  auto d_qs = Upload(in.q_scale.data(), in.q_scale.size() * 4);
  auto d_ks = Upload(in.k_scale.data(), in.k_scale.size() * 4);
  const size_t q_count = static_cast<size_t>(p.heads) * p.tokens * p.depth;
  const std::vector<uint16_t> q_noise = CacheNoise(q_count, 10);
  auto d_q = Upload(q_noise.data(), q_count * 2);
  auto d_cache_k = Upload(noise.data(), cache_count * 2);
  auto d_cache_v = Upload(noise.data(), cache_count * 2);
  const int32_t values[7] = {1, 0, 0, 2, 0, 0, 0};
  auto d_params = Upload(values, sizeof(values));
  auto d_start_k = Upload(values, 4 * sizeof(int32_t));
  auto d_start_v = Upload(values, 4 * sizeof(int32_t));
  const auto* positions = static_cast<const int32_t*>(d_pos.get());
  const auto* q_scale = static_cast<const float*>(d_qs.get());
  const auto* k_scale = static_cast<const float*>(d_ks.get());
  const LiteRtNvidiaQkvKvWrite linear = {
      d_cache_k.get(),
      d_cache_v.get(),
      rows,
      0,
      nullptr,
      static_cast<const int32_t*>(d_start_k.get()),
      static_cast<const int32_t*>(d_start_v.get())};
  const LiteRtNvidiaQkvKvWrite ring = {
      d_cache_k.get(),
      d_cache_v.get(),
      rows,
      1,
      static_cast<const int32_t*>(d_params.get()),
      nullptr,
      nullptr};
  const auto launch = [&](const LiteRtNvidiaQkvNormRopeParams* params,
                          const LiteRtNvidiaQkvKvWrite* write, const void* qkv,
                          const int32_t* pos, const float* qs, const float* ks,
                          void* q) {
    return LiteRtNvidiaLaunchQkvNormRopeKvWrite(params, write, qkv, pos, qs, ks,
                                                q, nullptr);
  };
  // Missing arguments.
  EXPECT_EQ(launch(nullptr, &linear, d_qkv.get(), positions, q_scale, k_scale,
                   d_q.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(
      launch(&p, nullptr, d_qkv.get(), positions, q_scale, k_scale, d_q.get()),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      launch(&p, &linear, nullptr, positions, q_scale, k_scale, d_q.get()),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      launch(&p, &linear, d_qkv.get(), nullptr, q_scale, k_scale, d_q.get()),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      launch(&p, &linear, d_qkv.get(), positions, nullptr, k_scale, d_q.get()),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      launch(&p, &linear, d_qkv.get(), positions, q_scale, nullptr, d_q.get()),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      launch(&p, &linear, d_qkv.get(), positions, q_scale, k_scale, nullptr),
      cudaErrorInvalidValue);
  // BF16 keys and values are not what the caches hold.
  LiteRtNvidiaQkvNormRopeParams bf16 = p;
  bf16.kv_fp16 = 0;
  EXPECT_EQ(launch(&bf16, &linear, d_qkv.get(), positions, q_scale, k_scale,
                   d_q.get()),
            cudaErrorInvalidValue);
  // Parameters the base kernel rejects.
  LiteRtNvidiaQkvNormRopeParams odd = p;
  odd.rotary = 258;
  EXPECT_EQ(launch(&odd, &linear, d_qkv.get(), positions, q_scale, k_scale,
                   d_q.get()),
            cudaErrorInvalidValue);
  // The caches and their form.
  const auto with = [](LiteRtNvidiaQkvKvWrite write, auto change) {
    change(write);
    return write;
  };
  const LiteRtNvidiaQkvKvWrite invalid[] = {
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.cache_k = nullptr; }),
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.cache_v = nullptr; }),
      // Fewer rows than tokens: two tokens would share a row.
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.cache_rows = 1; }),
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.cache_rows = 0; }),
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.cache_rows = -4; }),
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.ring = 2; }),
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.ring = -1; }),
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.start_k = nullptr; }),
      with(linear, [](LiteRtNvidiaQkvKvWrite& w) { w.start_v = nullptr; }),
      with(ring, [](LiteRtNvidiaQkvKvWrite& w) { w.params = nullptr; }),
      with(ring, [](LiteRtNvidiaQkvKvWrite& w) { w.cache_rows = 1; }),
  };
  for (size_t i = 0; i < std::size(invalid); ++i) {
    EXPECT_EQ(launch(&p, &invalid[i], d_qkv.get(), positions, q_scale, k_scale,
                     d_q.get()),
              cudaErrorInvalidValue)
        << "case " << i;
  }
  // None of them launched anything: q and the caches are untouched.
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(Download(d_q.get(), q_count), q_noise);
  EXPECT_EQ(Download(d_cache_k.get(), cache_count), noise);
  EXPECT_EQ(Download(d_cache_v.get(), cache_count), noise);
  // And the two forms themselves are accepted, the unused arrays being null.
  EXPECT_EQ(
      launch(&p, &linear, d_qkv.get(), positions, q_scale, k_scale, d_q.get()),
      cudaSuccess);
  EXPECT_EQ(
      launch(&p, &ring, d_qkv.get(), positions, q_scale, k_scale, d_q.get()),
      cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// A launch captured in a CUDA graph reads its positions from the device at
// each replay: the dispatch captures a step once and replays it for every
// later step, with new start indices (or ring parameters) and new inputs in
// the same buffers.
TEST(QkvNormRopeKvWriteTest, ACapturedLaunchFollowsTheDevicePositions) {
  for (bool ring : {false, true}) {
    SCOPED_TRACE(ring ? "ring" : "linear");
    const int tokens = ring ? 5 : 1;
    const int rows = 64;
    LiteRtNvidiaQkvNormRopeParams p = {tokens, 16,    8,    256,      256,
                                       1,      1e-6f, 1.0f, 10000.0f, 1};
    const size_t cache_count = static_cast<size_t>(p.kv_heads) * rows * p.depth;
    const size_t q_count = static_cast<size_t>(p.heads) * p.tokens * p.depth;
    const KvWriteInputs captured = MakeKvWriteInputs(p, 21);
    // The buffers the graph is captured over; every step rewrites them.
    auto d_qkv = Upload(captured.qkv.data(), captured.qkv.size() * 2);
    auto d_pos =
        Upload(captured.positions.data(), captured.positions.size() * 4);
    auto d_qs = Upload(captured.q_scale.data(), captured.q_scale.size() * 4);
    auto d_ks = Upload(captured.k_scale.data(), captured.k_scale.size() * 4);
    auto d_q = Upload(nullptr, q_count * 2);
    std::vector<uint16_t> want_k = CacheNoise(cache_count, 31);
    std::vector<uint16_t> want_v = CacheNoise(cache_count, 32);
    auto d_cache_k = Upload(want_k.data(), cache_count * 2);
    auto d_cache_v = Upload(want_v.data(), cache_count * 2);
    KvWriteSpec spec;
    spec.cache_rows = rows;
    spec.ring = ring;
    spec.params[0] = 3;
    spec.params[3] = tokens;
    spec.start_k[2] = 3;
    spec.start_v[3] = 3;
    auto d_params = Upload(spec.params, sizeof(spec.params));
    auto d_start_k = Upload(spec.start_k, sizeof(spec.start_k));
    auto d_start_v = Upload(spec.start_v, sizeof(spec.start_v));
    const LiteRtNvidiaQkvKvWrite write = {
        d_cache_k.get(),
        d_cache_v.get(),
        rows,
        ring ? 1 : 0,
        ring ? static_cast<const int32_t*>(d_params.get()) : nullptr,
        ring ? nullptr : static_cast<const int32_t*>(d_start_k.get()),
        ring ? nullptr : static_cast<const int32_t*>(d_start_v.get())};

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchQkvNormRopeKvWrite(
            &p, &write, d_qkv.get(), static_cast<const int32_t*>(d_pos.get()),
            static_cast<const float*>(d_qs.get()),
            static_cast<const float*>(d_ks.get()), d_q.get(), stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);
    // The capture ran nothing.
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(Download(d_cache_k.get(), cache_count), want_k);
    EXPECT_EQ(Download(d_cache_v.get(), cache_count), want_v);

    // Two replays, each a later step: new inputs and positions, and a write
    // position that for the ring crosses its end. The caches accumulate.
    const int32_t steps[2] = {40, rows - 2};
    for (int replay = 0; replay < 2; ++replay) {
      SCOPED_TRACE(::testing::Message() << "replay " << replay);
      const KvWriteInputs in = MakeKvWriteInputs(p, 50 + replay);
      const BaseOutputs base = RunBaseFp16(p, in);
      spec.params[0] = steps[replay] + (ring ? rows : 0);
      spec.params[3] = tokens - replay;
      spec.start_k[2] = steps[replay] - 7 * replay;
      spec.start_v[3] = steps[replay] - 9;
      ApplyReferenceWrite(p, spec, spec.start_k[2], base.k, want_k);
      ApplyReferenceWrite(p, spec, spec.start_v[3], base.v, want_v);
      ASSERT_EQ(cudaMemcpy(d_qkv.get(), in.qkv.data(), in.qkv.size() * 2,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_pos.get(), in.positions.data(),
                           in.positions.size() * 4, cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_qs.get(), in.q_scale.data(), in.q_scale.size() * 4,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_ks.get(), in.k_scale.data(), in.k_scale.size() * 4,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_params.get(), spec.params, sizeof(spec.params),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_start_k.get(), spec.start_k, sizeof(spec.start_k),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_start_v.get(), spec.start_v, sizeof(spec.start_v),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const std::vector<uint16_t> q = Download(d_q.get(), q_count);
      EXPECT_EQ(std::memcmp(q.data(), base.q.data(), q_count * 2), 0) << "q";
      EXPECT_EQ(Download(d_cache_k.get(), cache_count), want_k);
      EXPECT_EQ(Download(d_cache_v.get(), cache_count), want_v);
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  }
}

// shared_kv = 1 on [Q | K] must produce bit-for-bit identical q, k and v to
// shared_kv = 0 on [Q | K | K] (the same projection with keys repeated for
// values), for both BF16 and FP16 k/v outputs and for the fused KV-write form.
std::vector<uint16_t> RepeatKeysForValues(const LiteRtNvidiaQkvNormRopeParams& p,
                                          const std::vector<uint16_t>& qk) {
  const size_t q_row = static_cast<size_t>(p.heads) * p.depth;
  const size_t k_row = static_cast<size_t>(p.kv_heads) * p.depth;
  const size_t qk_stride = q_row + k_row;
  const size_t qkv_stride = q_row + 2 * k_row;
  std::vector<uint16_t> qkv(static_cast<size_t>(p.tokens) * qkv_stride);
  for (int t = 0; t < p.tokens; ++t) {
    const uint16_t* src = qk.data() + static_cast<size_t>(t) * qk_stride;
    uint16_t* dst = qkv.data() + static_cast<size_t>(t) * qkv_stride;
    std::memcpy(dst, src, q_row * sizeof(uint16_t));
    std::memcpy(dst + q_row, src + q_row, k_row * sizeof(uint16_t));
    std::memcpy(dst + q_row + k_row, src + q_row, k_row * sizeof(uint16_t));
  }
  return qkv;
}

std::vector<uint16_t> MakeSharedQkInput(const LiteRtNvidiaQkvNormRopeParams& p,
                                        uint32_t seed) {
  const size_t count =
      static_cast<size_t>(p.tokens) * (p.heads + p.kv_heads) * p.depth;
  std::vector<uint16_t> qk(count);
  uint32_t state = seed * 2654435761u + 97u;
  for (uint16_t& value : qk) {
    state = state * 1664525u + 1013904223u;
    value = FloatToBf16Bits(
        static_cast<float>(static_cast<int>(state >> 8) % 4001 - 2000) /
        317.0f);
  }
  return qk;
}

TEST(QkvNormRopeTest, SharedKvMatchesRepeatedKeysBitForBit) {
  struct Shape {
    int heads, kv_heads, depth, rotary, has_v_norm;
  };
  const Shape shapes[] = {
      {16, 2, 512, 512, 1},
      {16, 2, 512, 128, 1},
      {4, 2, 64, 64, 1},
      {4, 2, 64, 32, 0},
  };
  uint32_t seed = 301;
  for (int tokens : {1, 4}) {
    for (int kv_fp16 : {0, 1}) {
      for (const Shape& shape : shapes) {
        LiteRtNvidiaQkvNormRopeParams shared = {
            tokens,        shape.heads,    shape.kv_heads, shape.depth,
            shape.rotary,  shape.has_v_norm, 1e-6f,         1.0f,
            10000.0f,      kv_fp16,        /*shared_kv=*/1};
        LiteRtNvidiaQkvNormRopeParams repeated = shared;
        repeated.shared_kv = 0;
        SCOPED_TRACE(::testing::Message()
                     << "tokens=" << tokens << " kv_fp16=" << kv_fp16
                     << " heads=" << shape.heads << " kv=" << shape.kv_heads
                     << " depth=" << shape.depth << " rotary=" << shape.rotary);
        ASSERT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&shared));
        ASSERT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&repeated));

        const std::vector<uint16_t> qk = MakeSharedQkInput(shared, seed);
        const std::vector<uint16_t> qkv = RepeatKeysForValues(shared, qk);
        std::vector<int32_t> positions(tokens);
        for (int t = 0; t < tokens; ++t) {
          positions[t] = static_cast<int32_t>(seed % 4096) + 5 * t;
        }
        std::vector<float> q_scale(shape.depth), k_scale(shape.depth);
        for (int i = 0; i < shape.depth; ++i) {
          q_scale[i] = 0.5f + 0.01f * static_cast<float>((i + seed) % 17);
          k_scale[i] = 1.5f - 0.02f * static_cast<float>((i + seed) % 13);
        }
        ++seed;

        const size_t q_count =
            static_cast<size_t>(shape.heads) * tokens * shape.depth;
        const size_t kv_count =
            static_cast<size_t>(shape.kv_heads) * tokens * shape.depth;
        auto d_qk = Upload(qk.data(), qk.size() * 2);
        auto d_qkv = Upload(qkv.data(), qkv.size() * 2);
        auto d_pos = Upload(positions.data(), positions.size() * 4);
        auto d_qs = Upload(q_scale.data(), q_scale.size() * 4);
        auto d_ks = Upload(k_scale.data(), k_scale.size() * 4);
        auto d_q0 = Upload(nullptr, q_count * 2);
        auto d_k0 = Upload(nullptr, kv_count * 2);
        auto d_v0 = Upload(nullptr, kv_count * 2);
        auto d_q1 = Upload(nullptr, q_count * 2);
        auto d_k1 = Upload(nullptr, kv_count * 2);
        auto d_v1 = Upload(nullptr, kv_count * 2);

        ASSERT_EQ(LiteRtNvidiaLaunchQkvNormRope(
                      &repeated, d_qkv.get(),
                      static_cast<const int32_t*>(d_pos.get()),
                      static_cast<const float*>(d_qs.get()),
                      static_cast<const float*>(d_ks.get()), d_q0.get(),
                      d_k0.get(), d_v0.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchQkvNormRope(
                      &shared, d_qk.get(),
                      static_cast<const int32_t*>(d_pos.get()),
                      static_cast<const float*>(d_qs.get()),
                      static_cast<const float*>(d_ks.get()), d_q1.get(),
                      d_k1.get(), d_v1.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_EQ(Download(d_q1.get(), q_count), Download(d_q0.get(), q_count));
        EXPECT_EQ(Download(d_k1.get(), kv_count),
                  Download(d_k0.get(), kv_count));
        EXPECT_EQ(Download(d_v1.get(), kv_count),
                  Download(d_v0.get(), kv_count));
      }
    }
  }
}

TEST(QkvNormRopeKvWriteTest, SharedKvLinearWriteMatchesRepeatedKeysBitForBit) {
  struct Shape {
    int heads, kv_heads, depth, rotary;
  };
  const Shape shapes[] = {
      {16, 2, 512, 512},
      {16, 2, 512, 128},
      {4, 2, 64, 64},
  };
  constexpr int kCacheRows = 64;
  uint32_t seed = 501;
  for (int tokens : {1, 4}) {
    for (const Shape& shape : shapes) {
      LiteRtNvidiaQkvNormRopeParams shared = {
          tokens,   shape.heads, shape.kv_heads, shape.depth, shape.rotary,
          1,        1e-6f,       1.0f,           10000.0f,    /*kv_fp16=*/1,
          /*shared_kv=*/1};
      LiteRtNvidiaQkvNormRopeParams repeated = shared;
      repeated.shared_kv = 0;
      SCOPED_TRACE(::testing::Message()
                   << "tokens=" << tokens << " heads=" << shape.heads
                   << " kv=" << shape.kv_heads << " depth=" << shape.depth
                   << " rotary=" << shape.rotary);
      ASSERT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&shared));

      const std::vector<uint16_t> qk = MakeSharedQkInput(shared, seed);
      const std::vector<uint16_t> qkv = RepeatKeysForValues(shared, qk);
      std::vector<int32_t> positions(tokens);
      for (int t = 0; t < tokens; ++t) positions[t] = 17 + 3 * t;
      std::vector<float> q_scale(shape.depth), k_scale(shape.depth);
      for (int i = 0; i < shape.depth; ++i) {
        q_scale[i] = 0.6f + 0.01f * static_cast<float>((i + seed) % 19);
        k_scale[i] = 1.4f - 0.02f * static_cast<float>((i + seed) % 11);
      }
      const size_t q_count =
          static_cast<size_t>(shape.heads) * tokens * shape.depth;
      const size_t cache_count =
          static_cast<size_t>(shape.kv_heads) * kCacheRows * shape.depth;
      const std::vector<uint16_t> noise_k = CacheNoise(cache_count, seed + 1);
      const std::vector<uint16_t> noise_v = CacheNoise(cache_count, seed + 2);
      const int32_t start_k[4] = {0, 0, 11, 0};
      const int32_t start_v[4] = {0, 0, 0, 23};
      ++seed;

      auto d_qk = Upload(qk.data(), qk.size() * 2);
      auto d_qkv = Upload(qkv.data(), qkv.size() * 2);
      auto d_pos = Upload(positions.data(), positions.size() * 4);
      auto d_qs = Upload(q_scale.data(), q_scale.size() * 4);
      auto d_ks = Upload(k_scale.data(), k_scale.size() * 4);
      auto d_start_k = Upload(start_k, sizeof(start_k));
      auto d_start_v = Upload(start_v, sizeof(start_v));
      auto d_q0 = Upload(nullptr, q_count * 2);
      auto d_q1 = Upload(nullptr, q_count * 2);
      auto d_ck0 = Upload(noise_k.data(), cache_count * 2);
      auto d_cv0 = Upload(noise_v.data(), cache_count * 2);
      auto d_ck1 = Upload(noise_k.data(), cache_count * 2);
      auto d_cv1 = Upload(noise_v.data(), cache_count * 2);

      const LiteRtNvidiaQkvKvWrite write0 = {
          d_ck0.get(),
          d_cv0.get(),
          kCacheRows,
          /*ring=*/0,
          nullptr,
          static_cast<const int32_t*>(d_start_k.get()),
          static_cast<const int32_t*>(d_start_v.get())};
      const LiteRtNvidiaQkvKvWrite write1 = {
          d_ck1.get(),
          d_cv1.get(),
          kCacheRows,
          /*ring=*/0,
          nullptr,
          static_cast<const int32_t*>(d_start_k.get()),
          static_cast<const int32_t*>(d_start_v.get())};

      ASSERT_EQ(LiteRtNvidiaLaunchQkvNormRopeKvWrite(
                    &repeated, &write0, d_qkv.get(),
                    static_cast<const int32_t*>(d_pos.get()),
                    static_cast<const float*>(d_qs.get()),
                    static_cast<const float*>(d_ks.get()), d_q0.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchQkvNormRopeKvWrite(
                    &shared, &write1, d_qk.get(),
                    static_cast<const int32_t*>(d_pos.get()),
                    static_cast<const float*>(d_qs.get()),
                    static_cast<const float*>(d_ks.get()), d_q1.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      EXPECT_EQ(Download(d_q1.get(), q_count), Download(d_q0.get(), q_count));
      EXPECT_EQ(Download(d_ck1.get(), cache_count),
                Download(d_ck0.get(), cache_count));
      EXPECT_EQ(Download(d_cv1.get(), cache_count),
                Download(d_cv0.get(), cache_count));
    }
  }
}

TEST(QkvNormRopeTest, SupportsRejectsInvalidSharedKv) {
  LiteRtNvidiaQkvNormRopeParams p = {1, 16,    2,    512,      512, 1,
                                     1e-6f, 1.0f, 10000.0f, 0,   0};
  EXPECT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p.shared_kv = 1;
  EXPECT_TRUE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p.shared_kv = 2;
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(&p));
  p.shared_kv = -1;
  EXPECT_FALSE(LiteRtNvidiaQkvNormRopeSupports(&p));
}

}  // namespace
