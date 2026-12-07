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
#include <cstdint>
#include <cstring>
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

}  // namespace
