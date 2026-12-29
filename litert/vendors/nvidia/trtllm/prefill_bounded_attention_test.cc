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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/grouped_prefill_attention.h"
#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

namespace {

struct CudaDeleter {
  void operator()(void* ptr) const { cudaFree(ptr); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(ptr);
}

template <typename T>
CudaAllocation Upload(const std::vector<T>& host) {
  auto dev = AllocateCuda(host.size() * sizeof(T));
  if (dev != nullptr && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(dev.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return dev;
}

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffu) - 112;
  const uint32_t mantissa = bits & 0x7fffffu;
  if (exponent <= 0 || exponent >= 31) {
    return static_cast<uint16_t>(sign);
  }
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rem = mantissa & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
    ++half;
  }
  return static_cast<uint16_t>(sign | half);
}

float HalfBitsToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  const uint32_t exponent = (half >> 10) & 0x1fu;
  const uint32_t mantissa = half & 0x3ffu;
  if (exponent == 0) {
    const float mag = std::ldexp(static_cast<float>(mantissa), -24);
    return (half & 0x8000u) ? -mag : mag;
  }
  const uint32_t bits =
      exponent == 31 ? sign | 0x7f800000u | (mantissa << 13)
                     : sign | ((exponent + 112) << 23) | (mantissa << 13);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float Bf16BitsToFloat(uint16_t bf16) {
  const uint32_t bits = static_cast<uint32_t>(bf16) << 16;
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float DecodeQ(uint16_t bits, bool q_bf16) {
  return q_bf16 ? Bf16BitsToFloat(bits) : HalfBitsToFloat(bits);
}

class ScopedPrefillSettings {
 public:
  ScopedPrefillSettings() = default;
  ~ScopedPrefillSettings() {
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(-1);
    LiteRtNvidiaSetPrefillBiasAttention128Row(-1);
  }
};

bool HasCapableGpu() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    return false;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return false;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    return false;
  }
  return prop.major >= 8;
}

constexpr int32_t kDepth = 128;
constexpr float kFill = -10000.0f;

struct AttentionBuffers {
  std::vector<uint16_t> q;
  std::vector<uint16_t> k;
  std::vector<uint16_t> v;
};

AttentionBuffers MakeRandomQkv(int32_t heads, int32_t rows, int32_t seq,
                               bool q_bf16, uint32_t seed) {
  AttentionBuffers buf;
  const size_t q_count = static_cast<size_t>(heads) * rows * kDepth;
  const size_t kv_count = static_cast<size_t>(heads) * seq * kDepth;
  buf.q.resize(q_count);
  buf.k.resize(kv_count);
  buf.v.resize(kv_count);
  uint32_t state = seed;
  auto next = [&]() -> float {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>((state >> 8) & 0xffffu) / 32768.0f - 1.0f;
  };
  for (uint16_t& x : buf.q) {
    const float val = next() * 0.35f;
    x = q_bf16 ? FloatToBf16Bits(val) : FloatToHalfBits(val);
  }
  for (uint16_t& x : buf.k) {
    x = FloatToHalfBits(next() * 0.35f);
  }
  for (uint16_t& x : buf.v) {
    x = FloatToHalfBits(next() * 0.75f);
  }
  return buf;
}

std::vector<uint16_t> RunLaunch(int32_t heads, int32_t rows, int32_t tokens,
                                int32_t seq, bool q_bf16, const void* d_q,
                                const void* d_k, const void* d_v,
                                const void* d_mask, const void* d_pos,
                                int32_t window, cudaStream_t stream = nullptr) {
  const size_t out_count = static_cast<size_t>(heads) * rows * kDepth;
  auto d_out = AllocateCuda(out_count * sizeof(uint16_t));
  EXPECT_EQ(cudaMemset(d_out.get(), 0x55, out_count * sizeof(uint16_t)),
            cudaSuccess);
  LiteRtNvidiaPrefillBiasParams bias = {};
  bias.pos = static_cast<const int32_t*>(d_pos);
  bias.window = window;
  EXPECT_EQ(LiteRtNvidiaLaunchPrefillBiasAttention(
                d_q, q_bf16, d_k, d_v, static_cast<const bool*>(d_mask), tokens,
                heads, rows, seq, kDepth, kFill, &bias, d_out.get(), stream),
            cudaSuccess);
  EXPECT_EQ(stream == nullptr ? cudaDeviceSynchronize()
                              : cudaStreamSynchronize(stream),
            cudaSuccess);
  std::vector<uint16_t> host(out_count);
  EXPECT_EQ(cudaMemcpy(host.data(), d_out.get(), out_count * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return host;
}

std::vector<uint16_t> RunBoundsLaunch(int32_t heads, int32_t rows,
                                      int32_t tokens, int32_t seq, bool q_bf16,
                                      const void* d_q, const void* d_k,
                                      const void* d_v, const void* d_bounds,
                                      const void* d_pos, int32_t window,
                                      cudaStream_t stream = nullptr) {
  const size_t out_count = static_cast<size_t>(heads) * rows * kDepth;
  auto d_out = AllocateCuda(out_count * sizeof(uint16_t));
  EXPECT_EQ(cudaMemset(d_out.get(), 0x55, out_count * sizeof(uint16_t)),
            cudaSuccess);
  LiteRtNvidiaPrefillBiasParams bias = {};
  bias.pos = static_cast<const int32_t*>(d_pos);
  bias.window = window;
  EXPECT_EQ(LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
                d_q, q_bf16, d_k, d_v, static_cast<const int32_t*>(d_bounds),
                tokens, heads, rows, seq, kDepth, kFill, &bias, d_out.get(),
                stream),
            cudaSuccess);
  EXPECT_EQ(stream == nullptr ? cudaDeviceSynchronize()
                              : cudaStreamSynchronize(stream),
            cudaSuccess);
  std::vector<uint16_t> host(out_count);
  EXPECT_EQ(cudaMemcpy(host.data(), d_out.get(), out_count * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return host;
}

TEST(PrefillBoundedAttentionTest, CausalMaskBoundedMatchesUnboundedBitExact) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  struct Case {
    int32_t heads;
    int32_t group;
    int32_t tokens;
    int32_t seq;
    int32_t start;
    int32_t valid;
    bool q_bf16;
  };
  const Case cases[] = {
      // Early full chunk in a large 64k context.
      {2, 16, 128, 65536, 0, 128, false},
      // Partial chunk crossing CTA row boundary (64) at mid-context.
      {2, 16, 128, 32768, 2048, 65, false},
      // Exact CTA boundary valid count (64) with BF16 queries.
      {2, 8, 128, 4096, 1024, 64, true},
      // Single valid token in a 1024-token prefill chunk (most CTAs padded).
      {2, 4, 1024, 8192, 0, 1, false},
      // Partial 1024-token chunk at mid-context.
      {2, 4, 1024, 16384, 4096, 195, true},
      // Full chunk ending at exact cache capacity.
      {2, 8, 128, 2048, 1920, 128, false},
  };
  uint32_t seed = 0x12345678u;
  for (const auto& tc : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "H=" << tc.heads << " G=" << tc.group << " T=" << tc.tokens
                 << " S=" << tc.seq << " start=" << tc.start
                 << " valid=" << tc.valid << " bf16=" << tc.q_bf16);
    seed += 0x9e3779b9u;
    const int32_t rows = tc.group * tc.tokens;
    const auto qkv = MakeRandomQkv(tc.heads, rows, tc.seq, tc.q_bf16, seed);

    std::vector<uint8_t> mask(static_cast<size_t>(tc.tokens) * tc.seq, 0u);
    for (int32_t t = 0; t < tc.valid; ++t) {
      const int32_t q_pos = tc.start + t;
      for (int32_t j = 0; j <= q_pos && j < tc.seq; ++j) {
        mask[static_cast<size_t>(t) * tc.seq + j] = 1u;
      }
    }
    const std::array<int32_t, 7> params = {tc.start, tc.start + tc.valid,
                                           tc.start + tc.valid, tc.valid, 0, 0,
                                           0};
    const std::vector<int32_t> bounded_pos =
        litert::nvidia::ComputeBoundedPrefillPositions(params, tc.tokens,
                                                       tc.seq);
    const std::vector<int32_t> zero_pos(tc.tokens, 0);

    auto d_q = Upload(qkv.q);
    auto d_k = Upload(qkv.k);
    auto d_v = Upload(qkv.v);
    auto d_mask = Upload(mask);
    auto d_bounded_pos = Upload(bounded_pos);
    auto d_zero_pos = Upload(zero_pos);

    const auto bounded_out =
        RunLaunch(tc.heads, rows, tc.tokens, tc.seq, tc.q_bf16, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_bounded_pos.get(),
                  /*window=*/tc.seq);
    const auto unbounded_out =
        RunLaunch(tc.heads, rows, tc.tokens, tc.seq, tc.q_bf16, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_zero_pos.get(),
                  /*window=*/0);
    EXPECT_EQ(bounded_out, unbounded_out);

    // Padded rows (t >= valid) must be exact zero.
    for (int32_t h = 0; h < tc.heads; ++h) {
      for (int32_t g = 0; g < tc.group; ++g) {
        for (int32_t t = tc.valid; t < tc.tokens; ++t) {
          const int32_t r = g * tc.tokens + t;
          const size_t base =
              (static_cast<size_t>(h) * rows + r) * kDepth;
          for (int32_t d = 0; d < kDepth; ++d) {
            ASSERT_EQ(bounded_out[base + d], 0u)
                << "h=" << h << " g=" << g << " t=" << t << " d=" << d;
          }
        }
      }
    }
  }
}

TEST(PrefillBoundedAttentionTest,
     BidirectionalAndVisionBlockMaskBoundedMatchesUnboundedBitExact) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 8;
  constexpr int32_t kTokens = 128;
  constexpr int32_t kRows = kGroup * kTokens;
  constexpr int32_t kSeq = 4096;
  constexpr int32_t kStart = 300;
  constexpr int32_t kValid = 90;  // partial chunk: rows 90..127 padded
  constexpr int32_t kActive = kStart + kValid;

  const auto qkv = MakeRandomQkv(kHeads, kRows, kSeq, /*q_bf16=*/false,
                                 0x55aacc33u);
  auto d_q = Upload(qkv.q);
  auto d_k = Upload(qkv.k);
  auto d_v = Upload(qkv.v);

  const std::array<int32_t, 7> params = {kStart, kActive, kActive, kValid, 0, 0,
                                         0};
  const std::vector<int32_t> bounded_pos =
      litert::nvidia::ComputeBoundedPrefillPositions(params, kTokens, kSeq);
  const std::vector<int32_t> zero_pos(kTokens, 0);
  auto d_bounded_pos = Upload(bounded_pos);
  auto d_zero_pos = Upload(zero_pos);

  // 1. Full bidirectional mask limited to keys [0, kActive), partial chunk.
  {
    std::vector<uint8_t> bidir_mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    for (int32_t t = 0; t < kValid; ++t) {
      for (int32_t j = 0; j < kActive; ++j) {
        bidir_mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    auto d_mask = Upload(bidir_mask);
    const auto bounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_bounded_pos.get(),
                  /*window=*/kSeq);
    const auto unbounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_zero_pos.get(),
                  /*window=*/0);
    EXPECT_EQ(bounded, unbounded);
  }

  // 2. Vision-bidirectional mask: text prefix causal [0..19], bidirectional
  //    image block [20..69] (attends forward up to kStart + 69), text suffix
  //    causal [70..89], padded tail [90..127] all false.
  {
    std::vector<uint8_t> vision_mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    for (int32_t t = 0; t < kValid; ++t) {
      const int32_t q_pos = kStart + t;
      const int32_t end_k =
          (t >= 20 && t < 70) ? (kStart + 70) : (q_pos + 1);
      for (int32_t j = 0; j < end_k; ++j) {
        vision_mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    auto d_mask = Upload(vision_mask);
    const auto bounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_bounded_pos.get(),
                  /*window=*/kSeq);
    const auto unbounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_zero_pos.get(),
                  /*window=*/0);
    EXPECT_EQ(bounded, unbounded);

    // Sanity check: per-token causal positions would drop the future keys of
    // the image block and disagree with the unbounded launch.
    std::vector<int32_t> causal_pos(kTokens, 0);
    for (int32_t t = 0; t < kValid; ++t) causal_pos[t] = kStart + t;
    auto d_causal_pos = Upload(causal_pos);
    const auto wrong_causal =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_causal_pos.get(),
                  /*window=*/kSeq);
    EXPECT_NE(wrong_causal, unbounded);
  }
}

TEST(PrefillBoundedAttentionTest, FallbackParamsMatchUnboundedBitExact) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 4;
  constexpr int32_t kTokens = 64;
  constexpr int32_t kRows = kGroup * kTokens;
  constexpr int32_t kSeq = 512;

  const auto qkv = MakeRandomQkv(kHeads, kRows, kSeq, /*q_bf16=*/false,
                                 0x77112233u);
  // Mask with visible keys across the whole capacity for all rows.
  std::vector<uint8_t> full_mask(static_cast<size_t>(kTokens) * kSeq, 1u);
  auto d_q = Upload(qkv.q);
  auto d_k = Upload(qkv.k);
  auto d_v = Upload(qkv.v);
  auto d_mask = Upload(full_mask);
  const std::vector<int32_t> zero_pos(kTokens, 0);
  auto d_zero_pos = Upload(zero_pos);
  const auto unbounded =
      RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                d_k.get(), d_v.get(), d_mask.get(), d_zero_pos.get(),
                /*window=*/0);

  // Out-of-range / uninitialized params fall back to full capacity without
  // dropping any key or row.
  const std::array<int32_t, 7> fallback_cases[] = {
      {0, 0, 0, 0, 0, 0, 0},
      {0, 10, -1, 0, 0, 0, 0},
      {500, kSeq + 1, kSeq + 1, 0, 0, 0, 0},
  };
  for (const auto& params : fallback_cases) {
    const auto pos =
        litert::nvidia::ComputeBoundedPrefillPositions(params, kTokens, kSeq);
    auto d_pos = Upload(pos);
    const auto bounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_pos.get(),
                  /*window=*/kSeq);
    EXPECT_EQ(bounded, unbounded);
  }
}

TEST(PrefillBoundedAttentionTest, CudaGraphCaptureReplayBitExact) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 8;
  constexpr int32_t kTokens = 128;
  constexpr int32_t kRows = kGroup * kTokens;
  constexpr int32_t kSeq = 4096;

  const auto qkv = MakeRandomQkv(kHeads, kRows, kSeq, /*q_bf16=*/false,
                                 0x99887766u);
  auto d_q = Upload(qkv.q);
  auto d_k = Upload(qkv.k);
  auto d_v = Upload(qkv.v);
  auto d_mask = AllocateCuda(static_cast<size_t>(kTokens) * kSeq);
  auto d_pos = AllocateCuda(kTokens * sizeof(int32_t));
  const size_t out_count = static_cast<size_t>(kHeads) * kRows * kDepth;
  auto d_out = AllocateCuda(out_count * sizeof(uint16_t));
  const std::vector<int32_t> zero_pos(kTokens, 0);
  auto d_zero_pos = Upload(zero_pos);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  LiteRtNvidiaPrefillBiasParams bias = {};
  bias.pos = static_cast<const int32_t*>(d_pos.get());
  bias.window = kSeq;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchPrefillBiasAttention(
                d_q.get(), /*q_bf16=*/false, d_k.get(), d_v.get(),
                static_cast<const bool*>(d_mask.get()), kTokens, kHeads, kRows,
                kSeq, kDepth, kFill, &bias, d_out.get(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);

  struct Replay {
    int32_t start;
    int32_t valid;
  };
  const Replay replays[] = {{0, 128}, {128, 37}, {1024, 128}};
  std::vector<uint16_t> graph_out(out_count);
  for (const auto& rp : replays) {
    std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    for (int32_t t = 0; t < rp.valid; ++t) {
      for (int32_t j = 0; j <= rp.start + t; ++j) {
        mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    const std::array<int32_t, 7> params = {rp.start, rp.start + rp.valid,
                                           rp.start + rp.valid, rp.valid, 0, 0,
                                           0};
    const auto pos =
        litert::nvidia::ComputeBoundedPrefillPositions(params, kTokens, kSeq);
    ASSERT_EQ(cudaMemcpy(d_mask.get(), mask.data(), mask.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_pos.get(), pos.data(),
                         pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out.get(), 0x55, out_count * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(graph_out.data(), d_out.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);

    const auto eager_unbounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_mask.get(), d_zero_pos.get(),
                  /*window=*/0);
    EXPECT_EQ(graph_out, eager_unbounded)
        << "start=" << rp.start << " valid=" << rp.valid;
  }

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PrefillBoundedAttentionTest, BoundsMaskFastPathMatchesBoolMaskBitExact) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 8;
  constexpr int32_t kTokens = 128;
  constexpr int32_t kRows = kGroup * kTokens;
  constexpr int32_t kSeq = 4096;

  // Null mask_bounds must be rejected.
  const auto qkv_check =
      MakeRandomQkv(kHeads, kRows, kSeq, /*q_bf16=*/false, 0x1111u);
  auto d_q0 = Upload(qkv_check.q);
  auto d_k0 = Upload(qkv_check.k);
  auto d_v0 = Upload(qkv_check.v);
  auto d_out0 = AllocateCuda(static_cast<size_t>(kHeads) * kRows * kDepth *
                             sizeof(uint16_t));
  EXPECT_EQ(LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
                d_q0.get(), /*q_bf16=*/false, d_k0.get(), d_v0.get(),
                /*mask_bounds=*/nullptr, kTokens, kHeads, kRows, kSeq, kDepth,
                kFill, /*bias=*/nullptr, d_out0.get(), nullptr),
            cudaErrorInvalidValue);

  for (const bool q_bf16 : {false, true}) {
    const auto qkv = MakeRandomQkv(kHeads, kRows, kSeq, q_bf16,
                                   q_bf16 ? 0x22334455u : 0x55443322u);
    auto d_q = Upload(qkv.q);
    auto d_k = Upload(qkv.k);
    auto d_v = Upload(qkv.v);

    // Mix causal intervals, shifted sliding windows, empty/inverted rows, and
    // out-of-range clamped bounds in one table.
    std::vector<uint8_t> bool_mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    std::vector<int32_t> bounds((static_cast<size_t>(kTokens) + 1) * 2, 0);
    for (int32_t t = 0; t < kTokens; ++t) {
      int32_t lo = 0;
      int32_t hi = 0;
      if (t < 40) {
        lo = 0;
        hi = 512 + t + 1;
      } else if (t < 80) {
        lo = 1000 + t;
        hi = 1500 + t;
      } else if (t < 96) {
        lo = 0;
        hi = 0;  // padded empty row
      } else if (t < 112) {
        lo = 100;
        hi = 50;  // inverted empty interval
      } else {
        lo = -8;
        hi = kSeq + 16;  // out-of-range bounds clamped to [0, seq)
      }
      bounds[static_cast<size_t>(t) * 2] = lo;
      bounds[static_cast<size_t>(t) * 2 + 1] = hi;
      const int32_t clamped_lo = std::max(0, lo);
      const int32_t clamped_hi = std::min(kSeq, hi);
      for (int32_t j = clamped_lo; j < clamped_hi; ++j) {
        bool_mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    litert::nvidia::PackMaskBoundsFallbackPtr(
        0, bounds.data() + static_cast<size_t>(kTokens) * 2);

    auto d_mask = Upload(bool_mask);
    auto d_bounds = Upload(bounds);
    const std::vector<int32_t> zero_pos(kTokens, 0);
    auto d_zero_pos = Upload(zero_pos);

    // Unbounded pos (window=0): bounds alone tighten the tile loop.
    const auto ref_unbounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, q_bf16, d_q.get(), d_k.get(),
                  d_v.get(), d_mask.get(), d_zero_pos.get(), /*window=*/0);
    const auto got_unbounded =
        RunBoundsLaunch(kHeads, kRows, kTokens, kSeq, q_bf16, d_q.get(),
                        d_k.get(), d_v.get(), d_bounds.get(), d_zero_pos.get(),
                        /*window=*/0);
    EXPECT_EQ(got_unbounded, ref_unbounded) << "q_bf16=" << q_bf16;

    // Combined with bounded positions (window=seq): intersects both bounds.
    const std::array<int32_t, 7> params = {1024, 1152, 1600, 128, 0, 0, 0};
    const auto pos =
        litert::nvidia::ComputeBoundedPrefillPositions(params, kTokens, kSeq);
    auto d_pos = Upload(pos);
    const auto ref_bounded =
        RunLaunch(kHeads, kRows, kTokens, kSeq, q_bf16, d_q.get(), d_k.get(),
                  d_v.get(), d_mask.get(), d_pos.get(), /*window=*/kSeq);
    const auto got_bounded =
        RunBoundsLaunch(kHeads, kRows, kTokens, kSeq, q_bf16, d_q.get(),
                        d_k.get(), d_v.get(), d_bounds.get(), d_pos.get(),
                        /*window=*/kSeq);
    EXPECT_EQ(got_bounded, ref_bounded) << "q_bf16=" << q_bf16;
  }
}

TEST(PrefillBoundedAttentionTest,
     BoundsMaskDisjointFallbackMatchesBoolMaskBitExact) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 8;
  constexpr int32_t kTokens = 128;
  constexpr int32_t kRows = kGroup * kTokens;
  constexpr int32_t kSeq = 2048;

  for (const bool q_bf16 : {false, true}) {
    const auto qkv = MakeRandomQkv(kHeads, kRows, kSeq, q_bf16,
                                   q_bf16 ? 0xaabbccddu : 0xddccbbaau);
    auto d_q = Upload(qkv.q);
    auto d_k = Upload(qkv.k);
    auto d_v = Upload(qkv.v);

    std::vector<uint8_t> disjoint_mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    for (int32_t t = 0; t < kTokens; ++t) {
      if (t % 11 == 0) {
        continue;  // empty row
      }
      for (int32_t j = 0; j < 19; ++j) {
        disjoint_mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
      for (int32_t j = 256 + t; j < 320 + t; ++j) {
        disjoint_mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
      for (int32_t j = 1500; j < 1537; ++j) {
        disjoint_mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    auto d_mask = Upload(disjoint_mask);

    // Fill rows 0..tokens-1 with garbage to prove the fallback path ignores
    // interval entries when the trailing 64-bit device pointer is non-zero.
    std::vector<int32_t> bounds((static_cast<size_t>(kTokens) + 1) * 2, 0);
    for (int32_t t = 0; t < kTokens; ++t) {
      bounds[static_cast<size_t>(t) * 2] = 999999;
      bounds[static_cast<size_t>(t) * 2 + 1] = -1;
    }
    const uint64_t fb_bits =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_mask.get()));
    litert::nvidia::PackMaskBoundsFallbackPtr(
        fb_bits, bounds.data() + static_cast<size_t>(kTokens) * 2);
    auto d_bounds = Upload(bounds);
    const std::vector<int32_t> zero_pos(kTokens, 0);
    auto d_zero_pos = Upload(zero_pos);

    const auto ref =
        RunLaunch(kHeads, kRows, kTokens, kSeq, q_bf16, d_q.get(), d_k.get(),
                  d_v.get(), d_mask.get(), d_zero_pos.get(), /*window=*/0);
    const auto got =
        RunBoundsLaunch(kHeads, kRows, kTokens, kSeq, q_bf16, d_q.get(),
                        d_k.get(), d_v.get(), d_bounds.get(), d_zero_pos.get(),
                        /*window=*/0);
    EXPECT_EQ(got, ref) << "q_bf16=" << q_bf16;
  }
}

TEST(PrefillBoundedAttentionTest,
     BoundsMaskCudaGraphSwitchesFastAndFallbackBitExact) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 8;
  constexpr int32_t kTokens = 128;
  constexpr int32_t kRows = kGroup * kTokens;
  constexpr int32_t kSeq = 2048;

  const auto qkv =
      MakeRandomQkv(kHeads, kRows, kSeq, /*q_bf16=*/false, 0x31415926u);
  auto d_q = Upload(qkv.q);
  auto d_k = Upload(qkv.k);
  auto d_v = Upload(qkv.v);
  const size_t bounds_elems = (static_cast<size_t>(kTokens) + 1) * 2;
  auto d_bounds = AllocateCuda(bounds_elems * sizeof(int32_t));
  const std::vector<int32_t> zero_pos(kTokens, 0);
  auto d_zero_pos = Upload(zero_pos);
  const size_t out_count = static_cast<size_t>(kHeads) * kRows * kDepth;
  auto d_out = AllocateCuda(out_count * sizeof(uint16_t));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  LiteRtNvidiaPrefillBiasParams bias = {};
  bias.pos = static_cast<const int32_t*>(d_zero_pos.get());
  bias.window = 0;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
                d_q.get(), /*q_bf16=*/false, d_k.get(), d_v.get(),
                static_cast<const int32_t*>(d_bounds.get()), kTokens, kHeads,
                kRows, kSeq, kDepth, kFill, &bias, d_out.get(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);

  std::vector<uint16_t> graph_out(out_count);
  auto replay_and_check = [&](const std::vector<int32_t>& host_bounds,
                              const std::vector<uint8_t>& ref_mask,
                              const char* label) {
    auto d_ref_mask = Upload(ref_mask);
    ASSERT_EQ(cudaMemcpy(d_bounds.get(), host_bounds.data(),
                         host_bounds.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out.get(), 0x55, out_count * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(graph_out.data(), d_out.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    const auto expected =
        RunLaunch(kHeads, kRows, kTokens, kSeq, /*q_bf16=*/false, d_q.get(),
                  d_k.get(), d_v.get(), d_ref_mask.get(), d_zero_pos.get(),
                  /*window=*/0);
    EXPECT_EQ(graph_out, expected) << label;
  };

  // 1. Contiguous fast path (fallback pointer = 0).
  {
    std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    std::vector<int32_t> bounds(bounds_elems, 0);
    for (int32_t t = 0; t < kTokens; ++t) {
      bounds[static_cast<size_t>(t) * 2] = 0;
      bounds[static_cast<size_t>(t) * 2 + 1] = 256 + t + 1;
      for (int32_t j = 0; j < 256 + t + 1; ++j) {
        mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    litert::nvidia::PackMaskBoundsFallbackPtr(
        0, bounds.data() + static_cast<size_t>(kTokens) * 2);
    replay_and_check(bounds, mask, "fast_causal");
  }

  // 2. Disjoint fallback path using first transient device allocation.
  {
    std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    for (int32_t t = 0; t < kTokens; ++t) {
      for (int32_t j = 10; j < 25; ++j) {
        mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
      for (int32_t j = 700; j < 740; ++j) {
        mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    auto d_fallback = Upload(mask);
    std::vector<int32_t> bounds(bounds_elems, 0);
    litert::nvidia::PackMaskBoundsFallbackPtr(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_fallback.get())),
        bounds.data() + static_cast<size_t>(kTokens) * 2);
    replay_and_check(bounds, mask, "disjoint_fallback_1");
  }

  // 3. Back to contiguous fast path with padded tail (fallback pointer = 0).
  {
    std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    std::vector<int32_t> bounds(bounds_elems, 0);
    for (int32_t t = 0; t < 37; ++t) {
      bounds[static_cast<size_t>(t) * 2] = 100;
      bounds[static_cast<size_t>(t) * 2 + 1] = 300 + t;
      for (int32_t j = 100; j < 300 + t; ++j) {
        mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    litert::nvidia::PackMaskBoundsFallbackPtr(
        0, bounds.data() + static_cast<size_t>(kTokens) * 2);
    replay_and_check(bounds, mask, "fast_partial_padded");
  }

  // 4. Second disjoint fallback at a distinct device pointer address.
  {
    std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0u);
    for (int32_t t = 0; t < kTokens; ++t) {
      for (int32_t j = 0; j < 8; ++j) {
        mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
      for (int32_t j = 1800 + (t % 32); j < 1900; ++j) {
        mask[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    auto d_spacer = AllocateCuda(4096);
    auto d_fallback = Upload(mask);
    std::vector<int32_t> bounds(bounds_elems, 0);
    litert::nvidia::PackMaskBoundsFallbackPtr(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_fallback.get())),
        bounds.data() + static_cast<size_t>(kTokens) * 2);
    replay_and_check(bounds, mask, "disjoint_fallback_2");
    static_cast<void>(d_spacer);
  }

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Exact FP64 CPU reference for one (head, row) of depth-128 prefill attention.
std::vector<float> CpuReferenceRow(
    const AttentionBuffers& qkv, bool q_bf16, int32_t heads, int32_t rows,
    int32_t tokens, int32_t seq, int32_t h, int32_t row,
    const std::vector<uint8_t>* mask, const std::vector<int32_t>* pos,
    int32_t window, const std::vector<uint16_t>* rel_bias, int32_t rel_len,
    const std::vector<uint16_t>* sink) {
  const int32_t group = rows / tokens;
  const int32_t num_q_heads = heads * group;
  const int32_t tok = row % tokens;
  const int32_t g = row / tokens;
  const int32_t p = pos != nullptr ? (*pos)[tok] : 0;
  const int32_t k_start =
      (pos != nullptr && window > 0) ? std::max(0, p - window + 1) : 0;
  const int32_t k_end =
      (pos != nullptr && window > 0) ? std::min(seq, std::max(0, p + 1)) : seq;

  const size_t q_off = (static_cast<size_t>(h) * rows + row) * kDepth;
  std::vector<double> scores;
  std::vector<int32_t> keys;
  double max_s = -std::numeric_limits<double>::infinity();
  if (sink != nullptr) {
    max_s = DecodeQ((*sink)[static_cast<size_t>(h) * rows + row], q_bf16);
  }
  for (int32_t j = k_start; j < k_end; ++j) {
    if (mask != nullptr && (*mask)[static_cast<size_t>(tok) * seq + j] == 0u) {
      continue;
    }
    const size_t k_off = (static_cast<size_t>(h) * seq + j) * kDepth;
    double dot = 0.0;
    for (int32_t d = 0; d < kDepth; ++d) {
      dot += static_cast<double>(DecodeQ(qkv.q[q_off + d], q_bf16)) *
             static_cast<double>(HalfBitsToFloat(qkv.k[k_off + d]));
    }
    if (rel_bias != nullptr && pos != nullptr) {
      const int32_t dist = p - j;
      if (dist >= 0 && dist < rel_len) {
        const size_t rb_off =
            (static_cast<size_t>(tok) * num_q_heads + (h * group + g)) *
                rel_len +
            dist;
        dot += static_cast<double>(DecodeQ((*rel_bias)[rb_off], q_bf16));
      }
    }
    scores.push_back(dot);
    keys.push_back(j);
    max_s = std::max(max_s, dot);
  }

  std::vector<float> out(kDepth, 0.0f);
  if (keys.empty()) {
    return out;
  }
  double denom = 0.0;
  if (sink != nullptr) {
    const double sv =
        DecodeQ((*sink)[static_cast<size_t>(h) * rows + row], q_bf16);
    denom += std::exp(sv - max_s);
  }
  for (double& s : scores) {
    s = std::exp(s - max_s);
    denom += s;
  }
  const double inv = denom > 0.0 ? 1.0 / denom : 0.0;
  for (int32_t d = 0; d < kDepth; ++d) {
    double acc = 0.0;
    for (size_t i = 0; i < keys.size(); ++i) {
      const size_t v_off = (static_cast<size_t>(h) * seq + keys[i]) * kDepth;
      acc += scores[i] * HalfBitsToFloat(qkv.v[v_off + d]);
    }
    out[d] = static_cast<float>(acc * inv);
  }
  return out;
}

TEST(PrefillBoundedAttentionTest, SplitKMatchesSinglePassAndCpuReference) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  ScopedPrefillSettings scoped;

  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 16;
  constexpr int32_t kTokens = 128;
  constexpr int32_t kRows = kGroup * kTokens;

  struct SplitCase {
    int32_t seq;
    int32_t start;
    int32_t valid;
    int32_t window;
    bool q_bf16;
    bool use_bounds;
    bool use_rel_bias;
    bool use_sink;
    const char* name;
  };
  const SplitCase cases[] = {
      // Partial prefix + padded tail (all-masked rows), bounds-mask, FP16/BF16.
      {16384, 4096, 97, 0, false, true, false, false,
       "16k_partial_bounds_fp16"},
      {16384, 4096, 97, 0, true, true, false, false,
       "16k_partial_bounds_bf16"},
      // Full causal/visible mask, bool-mask + bounds-mask at 64k.
      {65536, 65408, 128, 0, false, false, false, false, "64k_full_bool_fp16"},
      {65536, 65408, 128, 0, true, true, false, false, "64k_full_bounds_bf16"},
      // Sliding window + rel_bias + sink + padded rows, bool & bounds.
      {16384, 9000, 100, 1024, false, false, true, true,
       "16k_win_rel_sink_bool_fp16"},
      {16384, 9000, 100, 1024, true, true, true, true,
       "16k_win_rel_sink_bounds_bf16"},
      // All-masked rows with and without sink.
      {16384, 0, 0, 0, false, true, false, false, "16k_allmasked_nosink"},
      {16384, 0, 0, 0, true, true, false, true, "16k_allmasked_sink"},
  };

  uint32_t seed = 0x41424344u;
  for (const auto& tc : cases) {
    seed += 0x9e3779b9u;
    const auto qkv = MakeRandomQkv(kHeads, kRows, tc.seq, tc.q_bf16, seed);
    const size_t out_count = static_cast<size_t>(kHeads) * kRows * kDepth;
    const size_t ws_bytes = LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(
        kHeads, kRows, kTokens, tc.seq, kDepth);
    ASSERT_EQ(
        LiteRtNvidiaPrefillBiasAttentionSplits(kHeads, kRows, kTokens, tc.seq,
                                               kDepth),
        4);
    ASSERT_EQ(ws_bytes, size_t{4} * kHeads * kRows * (kDepth + 2) *
                            sizeof(float));

    std::vector<uint8_t> bool_mask(static_cast<size_t>(kTokens) * tc.seq, 0u);
    std::vector<int32_t> bounds((static_cast<size_t>(kTokens) + 1) * 2, 0);
    std::vector<int32_t> pos(kTokens, 0);
    for (int32_t t = 0; t < kTokens; ++t) {
      if (t < tc.valid) {
        const int32_t q_pos = tc.start + t;
        pos[t] = q_pos;
        const int32_t hi = std::min(tc.seq, q_pos + 1);
        bounds[static_cast<size_t>(t) * 2] = 0;
        bounds[static_cast<size_t>(t) * 2 + 1] = hi;
        for (int32_t j = 0; j < hi; ++j) {
          bool_mask[static_cast<size_t>(t) * tc.seq + j] = 1u;
        }
      } else {
        pos[t] = -1;
        bounds[static_cast<size_t>(t) * 2] = 0;
        bounds[static_cast<size_t>(t) * 2 + 1] = 0;
      }
    }
    litert::nvidia::PackMaskBoundsFallbackPtr(
        0, bounds.data() + static_cast<size_t>(kTokens) * 2);

    constexpr int32_t kRelLen = 1024;
    std::vector<uint16_t> rel_host;
    CudaAllocation d_rel;
    if (tc.use_rel_bias) {
      const size_t rel_count =
          static_cast<size_t>(kTokens) * (kHeads * kGroup) * kRelLen;
      rel_host.resize(rel_count);
      uint32_t rs = seed ^ 0x5555u;
      for (uint16_t& x : rel_host) {
        rs = rs * 1664525u + 1013904223u;
        const float val =
            (static_cast<float>((rs >> 8) & 0xffffu) / 32768.0f - 1.0f) * 0.5f;
        x = tc.q_bf16 ? FloatToBf16Bits(val) : FloatToHalfBits(val);
      }
      d_rel = Upload(rel_host);
    }
    std::vector<uint16_t> sink_host;
    CudaAllocation d_sink;
    if (tc.use_sink) {
      sink_host.resize(static_cast<size_t>(kHeads) * kRows);
      uint32_t ss = seed ^ 0xaaaau;
      for (uint16_t& x : sink_host) {
        ss = ss * 1664525u + 1013904223u;
        const float val =
            (static_cast<float>((ss >> 8) & 0xffffu) / 32768.0f - 1.0f) * 2.0f;
        x = tc.q_bf16 ? FloatToBf16Bits(val) : FloatToHalfBits(val);
      }
      d_sink = Upload(sink_host);
    }

    auto d_q = Upload(qkv.q);
    auto d_k = Upload(qkv.k);
    auto d_v = Upload(qkv.v);
    auto d_mask = tc.use_bounds ? CudaAllocation(nullptr) : Upload(bool_mask);
    auto d_bounds = tc.use_bounds ? Upload(bounds) : CudaAllocation(nullptr);
    auto d_pos = Upload(pos);
    auto d_ws = AllocateCuda(ws_bytes);
    auto d_out_split = AllocateCuda(out_count * sizeof(uint16_t));
    auto d_out_single = AllocateCuda(out_count * sizeof(uint16_t));

    LiteRtNvidiaPrefillBiasParams bias = {};
    if (tc.use_rel_bias) {
      bias.rel_bias = d_rel.get();
      bias.rel_len = kRelLen;
    }
    if (tc.use_sink) {
      bias.sink = d_sink.get();
    }
    if (tc.use_rel_bias || tc.window > 0) {
      bias.pos = static_cast<const int32_t*>(d_pos.get());
    }
    bias.window = tc.window;

    auto launch = [&](void* out_ptr, void* ws_ptr) {
      if (tc.use_bounds) {
        return LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
            d_q.get(), tc.q_bf16, d_k.get(), d_v.get(),
            static_cast<const int32_t*>(d_bounds.get()), kTokens, kHeads, kRows,
            tc.seq, kDepth, kFill, &bias, out_ptr, nullptr, ws_ptr);
      }
      return LiteRtNvidiaLaunchPrefillBiasAttention(
          d_q.get(), tc.q_bf16, d_k.get(), d_v.get(),
          static_cast<const bool*>(d_mask.get()), kTokens, kHeads, kRows,
          tc.seq, kDepth, kFill, &bias, out_ptr, nullptr, ws_ptr);
    };

    // Poison workspace with NaN bytes to prove zero uninitialized reads.
    ASSERT_EQ(cudaMemset(d_ws.get(), 0xFF, ws_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_split.get(), 0x55, out_count * sizeof(uint16_t)),
              cudaSuccess);
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(1);
    ASSERT_EQ(launch(d_out_split.get(), d_ws.get()), cudaSuccess);

    ASSERT_EQ(
        cudaMemset(d_out_single.get(), 0x55, out_count * sizeof(uint16_t)),
        cudaSuccess);
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(0);
    ASSERT_EQ(launch(d_out_single.get(), d_ws.get()), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> split_host(out_count);
    std::vector<uint16_t> single_host(out_count);
    ASSERT_EQ(cudaMemcpy(split_host.data(), d_out_split.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(single_host.data(), d_out_single.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);

    const float tol = tc.q_bf16 ? 1.5e-2f : 2.5e-3f;
    size_t nonfin = 0;
    float max_diff_single = 0.0f;
    for (size_t i = 0; i < out_count; ++i) {
      const float a = DecodeQ(split_host[i], tc.q_bf16);
      const float b = DecodeQ(single_host[i], tc.q_bf16);
      if (!std::isfinite(a) || !std::isfinite(b)) {
        ++nonfin;
        continue;
      }
      max_diff_single = std::max(max_diff_single, std::fabs(a - b));
    }

    // Check representative rows against exact FP64 CPU reference.
    const std::vector<int32_t> sample_rows = {
        0, 63, 64, std::max(0, tc.valid - 1),
        std::min(kRows - 1, tc.valid), kRows / 2, kRows - 1};
    float max_diff_cpu = 0.0f;
    for (int32_t h = 0; h < kHeads; ++h) {
      for (int32_t row : sample_rows) {
        const auto ref = CpuReferenceRow(
            qkv, tc.q_bf16, kHeads, kRows, kTokens, tc.seq, h, row, &bool_mask,
            (tc.use_rel_bias || tc.window > 0) ? &pos : nullptr, tc.window,
            tc.use_rel_bias ? &rel_host : nullptr,
            tc.use_rel_bias ? kRelLen : 0, tc.use_sink ? &sink_host : nullptr);
        const size_t base = (static_cast<size_t>(h) * kRows + row) * kDepth;
        for (int32_t d = 0; d < kDepth; ++d) {
          const float got = DecodeQ(split_host[base + d], tc.q_bf16);
          if (std::isfinite(got)) {
            max_diff_cpu = std::max(max_diff_cpu, std::fabs(got - ref[d]));
          }
        }
      }
    }

    std::printf("[prefill_splitk] %s diff_vs_s1=%.6f diff_vs_cpu=%.6f\n",
                tc.name, max_diff_single, max_diff_cpu);
    std::fflush(stdout);
    EXPECT_EQ(nonfin, 0u) << tc.name;
    EXPECT_LE(max_diff_single, tol) << tc.name;
    EXPECT_LE(max_diff_cpu, tol) << tc.name;
  }

  // CUDA graph capture & replay with Split-K (bounds-mask, seq=16384).
  {
    constexpr int32_t kSeq = 16384;
    const auto qkv = MakeRandomQkv(kHeads, kRows, kSeq, /*q_bf16=*/true,
                                   0x77778888u);
    auto d_q = Upload(qkv.q);
    auto d_k = Upload(qkv.k);
    auto d_v = Upload(qkv.v);
    const size_t bounds_elems = (static_cast<size_t>(kTokens) + 1) * 2;
    auto d_bounds = AllocateCuda(bounds_elems * sizeof(int32_t));
    const size_t out_count = static_cast<size_t>(kHeads) * kRows * kDepth;
    auto d_out = AllocateCuda(out_count * sizeof(uint16_t));
    auto d_ref = AllocateCuda(out_count * sizeof(uint16_t));
    const size_t ws_bytes = LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(
        kHeads, kRows, kTokens, kSeq, kDepth);
    auto d_ws = AllocateCuda(ws_bytes);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(1);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
                  d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
                  static_cast<const int32_t*>(d_bounds.get()), kTokens, kHeads,
                  kRows, kSeq, kDepth, kFill, /*bias=*/nullptr, d_out.get(),
                  stream, d_ws.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);

    for (const std::array<int32_t, 2> rp :
         {std::array<int32_t, 2>{2048, 128},
          std::array<int32_t, 2>{12000, 53}}) {
      std::vector<int32_t> bounds(bounds_elems, 0);
      for (int32_t t = 0; t < rp[1]; ++t) {
        bounds[static_cast<size_t>(t) * 2] = 0;
        bounds[static_cast<size_t>(t) * 2 + 1] = rp[0] + t + 1;
      }
      litert::nvidia::PackMaskBoundsFallbackPtr(
          0, bounds.data() + static_cast<size_t>(kTokens) * 2);
      ASSERT_EQ(cudaMemcpy(d_bounds.get(), bounds.data(),
                           bounds.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(d_ws.get(), 0xFF, ws_bytes), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      LiteRtNvidiaSetPrefillBiasAttentionSplitK(0);
      ASSERT_EQ(LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
                    d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
                    static_cast<const int32_t*>(d_bounds.get()), kTokens,
                    kHeads, kRows, kSeq, kDepth, kFill, /*bias=*/nullptr,
                    d_ref.get(), nullptr, d_ws.get()),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      LiteRtNvidiaSetPrefillBiasAttentionSplitK(1);

      std::vector<uint16_t> got(out_count);
      std::vector<uint16_t> ref(out_count);
      ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(),
                           out_count * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ref.data(), d_ref.get(),
                           out_count * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      float max_diff = 0.0f;
      for (size_t i = 0; i < out_count; ++i) {
        max_diff = std::max(max_diff, std::fabs(DecodeQ(got[i], true) -
                                                DecodeQ(ref[i], true)));
      }
      EXPECT_LE(max_diff, 1.5e-2f) << "start=" << rp[0] << " valid=" << rp[1];
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  }
}

TEST(PrefillBoundedAttentionTest, Wide128RowTileMatches64RowAndCpuReference) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  ScopedPrefillSettings scoped;

  struct WideCase {
    int32_t heads;
    int32_t tokens;
    int32_t rows;
    int32_t seq;
    int32_t valid;
    bool q_bf16;
    bool use_bounds;
    const char* name;
  };
  const WideCase cases[] = {
      {2, 256, 4096, 4096, 200, false, true, "t256_r4096_4k_bounds_fp16"},
      {2, 256, 4096, 4096, 200, true, false, "t256_r4096_4k_bool_bf16"},
      {2, 1024, 16384, 4096, 777, false, false, "t1024_r16384_4k_bool_fp16"},
      {2, 1024, 16384, 4096, 777, true, true, "t1024_r16384_4k_bounds_bf16"},
      {2, 1024, 16384, 16384, 1024, false, true,
       "t1024_r16384_16k_bounds_fp16"},
      {2, 1024, 16384, 16384, 900, true, true,
       "t1024_r16384_16k_bounds_bf16"},
  };

  uint32_t seed = 0x13572468u;
  for (const auto& tc : cases) {
    seed += 0x9e3779b9u;
    const auto qkv = MakeRandomQkv(tc.heads, tc.rows, tc.seq, tc.q_bf16, seed);
    const size_t out_count = static_cast<size_t>(tc.heads) * tc.rows * kDepth;

    std::vector<uint8_t> bool_mask(static_cast<size_t>(tc.tokens) * tc.seq, 0u);
    std::vector<int32_t> bounds((static_cast<size_t>(tc.tokens) + 1) * 2, 0);
    const int32_t start = tc.seq - tc.tokens;
    for (int32_t t = 0; t < tc.valid; ++t) {
      const int32_t hi = std::min(tc.seq, start + t + 1);
      bounds[static_cast<size_t>(t) * 2] = 0;
      bounds[static_cast<size_t>(t) * 2 + 1] = hi;
      for (int32_t j = 0; j < hi; ++j) {
        bool_mask[static_cast<size_t>(t) * tc.seq + j] = 1u;
      }
    }
    litert::nvidia::PackMaskBoundsFallbackPtr(
        0, bounds.data() + static_cast<size_t>(tc.tokens) * 2);

    auto d_q = Upload(qkv.q);
    auto d_k = Upload(qkv.k);
    auto d_v = Upload(qkv.v);
    auto d_mask = tc.use_bounds ? CudaAllocation(nullptr) : Upload(bool_mask);
    auto d_bounds = tc.use_bounds ? Upload(bounds) : CudaAllocation(nullptr);
    auto d_out_128 = AllocateCuda(out_count * sizeof(uint16_t));
    auto d_out_64 = AllocateCuda(out_count * sizeof(uint16_t));

    auto launch = [&](void* out_ptr) {
      if (tc.use_bounds) {
        return LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
            d_q.get(), tc.q_bf16, d_k.get(), d_v.get(),
            static_cast<const int32_t*>(d_bounds.get()), tc.tokens, tc.heads,
            tc.rows, tc.seq, kDepth, kFill, /*bias=*/nullptr, out_ptr, nullptr,
            nullptr);
      }
      return LiteRtNvidiaLaunchPrefillBiasAttention(
          d_q.get(), tc.q_bf16, d_k.get(), d_v.get(),
          static_cast<const bool*>(d_mask.get()), tc.tokens, tc.heads, tc.rows,
          tc.seq, kDepth, kFill, /*bias=*/nullptr, out_ptr, nullptr, nullptr);
    };

    LiteRtNvidiaSetPrefillBiasAttentionSplitK(0);
    LiteRtNvidiaSetPrefillBiasAttention128Row(1);
    ASSERT_EQ(cudaMemset(d_out_128.get(), 0x55, out_count * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(launch(d_out_128.get()), cudaSuccess);

    LiteRtNvidiaSetPrefillBiasAttention128Row(0);
    ASSERT_EQ(cudaMemset(d_out_64.get(), 0x55, out_count * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(launch(d_out_64.get()), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> out128(out_count);
    std::vector<uint16_t> out64(out_count);
    ASSERT_EQ(cudaMemcpy(out128.data(), d_out_128.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out64.data(), d_out_64.get(),
                         out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);

    const float tol = tc.q_bf16 ? 1.5e-2f : 2.5e-3f;
    size_t nonfin = 0;
    float max_diff_64 = 0.0f;
    for (size_t i = 0; i < out_count; ++i) {
      const float a = DecodeQ(out128[i], tc.q_bf16);
      const float b = DecodeQ(out64[i], tc.q_bf16);
      if (!std::isfinite(a) || !std::isfinite(b)) {
        ++nonfin;
        continue;
      }
      max_diff_64 = std::max(max_diff_64, std::fabs(a - b));
    }

    const std::vector<int32_t> sample_rows = {
        0, 63, 64, 127, 128, std::max(0, tc.valid - 1),
        std::min(tc.rows - 1, tc.valid), tc.rows - 1};
    float max_diff_cpu = 0.0f;
    for (int32_t h = 0; h < tc.heads; ++h) {
      for (int32_t row : sample_rows) {
        const auto ref = CpuReferenceRow(qkv, tc.q_bf16, tc.heads, tc.rows,
                                         tc.tokens, tc.seq, h, row, &bool_mask,
                                         nullptr, 0, nullptr, 0, nullptr);
        const size_t base = (static_cast<size_t>(h) * tc.rows + row) * kDepth;
        for (int32_t d = 0; d < kDepth; ++d) {
          const float got = DecodeQ(out128[base + d], tc.q_bf16);
          if (std::isfinite(got)) {
            max_diff_cpu = std::max(max_diff_cpu, std::fabs(got - ref[d]));
          }
        }
      }
    }

    std::printf("[prefill_128row] %s diff_vs_64=%.6f diff_vs_cpu=%.6f\n",
                tc.name, max_diff_64, max_diff_cpu);
    std::fflush(stdout);
    EXPECT_EQ(nonfin, 0u) << tc.name;
    EXPECT_LE(max_diff_64, tol) << tc.name;
    EXPECT_LE(max_diff_cpu, tol) << tc.name;
  }
}

TEST(PrefillBoundedAttentionTest, TimingSweep) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  ScopedPrefillSettings scoped;

  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 16;
  constexpr int32_t kMaxTokens = 1024;
  constexpr int32_t kMaxRows = kGroup * kMaxTokens;
  constexpr int32_t kMaxSeq = 393216;
  const std::vector<int32_t> seqs = {65536, 262144, 393216};

  const size_t q_bytes =
      static_cast<size_t>(kHeads) * kMaxRows * kDepth * sizeof(uint16_t);
  const size_t kv_bytes =
      static_cast<size_t>(kHeads) * kMaxSeq * kDepth * sizeof(uint16_t);
  auto d_q = AllocateCuda(q_bytes);
  auto d_k = AllocateCuda(kv_bytes);
  auto d_v = AllocateCuda(kv_bytes);
  auto d_out = AllocateCuda(q_bytes);
  const size_t ws_bytes = LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(
      kHeads, kGroup * 128, 128, kMaxSeq, kDepth);
  auto d_ws = AllocateCuda(ws_bytes);
  ASSERT_EQ(cudaMemset(d_q.get(), 0, q_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_k.get(), 0, kv_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_v.get(), 0, kv_bytes), cudaSuccess);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);

  auto measure_graph_us = [&](auto launch_fn, int iters) -> double {
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(launch_fn(), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    EXPECT_EQ(launch_fn(), cudaSuccess);
    EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<double> samples;
    samples.reserve(iters);
    constexpr int kBatch = 5;
    for (int i = 0; i < iters; ++i) {
      EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      for (int b = 0; b < kBatch; ++b) {
        EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      }
      EXPECT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      samples.push_back(static_cast<double>(ms) * 1000.0 / kBatch);
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  std::printf(
      "\n=== PrefillBiasAttention128 TimingSweep (heads=%d depth=%d "
      "BF16-Q/FP16-KV, bounds-mask, CUDA Graph median) ===\n",
      kHeads, kDepth);
  std::printf("%-12s %-10s %-14s %10s %10s\n", "shape", "seq", "variant",
              "us/call", "speedup");

  // (i) prefill_128 (tokens=128, rows=2048): splits=1 vs splits=4.
  for (const int32_t seq : seqs) {
    constexpr int32_t kT = 128;
    constexpr int32_t kR = kGroup * kT;
    std::vector<int32_t> bounds((static_cast<size_t>(kT) + 1) * 2, 0);
    for (int32_t t = 0; t < kT; ++t) {
      bounds[static_cast<size_t>(t) * 2] = 0;
      bounds[static_cast<size_t>(t) * 2 + 1] = seq;
    }
    litert::nvidia::PackMaskBoundsFallbackPtr(
        0, bounds.data() + static_cast<size_t>(kT) * 2);
    auto d_bounds = Upload(bounds);
    const int iters = seq >= 262144 ? 7 : 11;

    auto launch = [&]() {
      return LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
          d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
          static_cast<const int32_t*>(d_bounds.get()), kT, kHeads, kR, seq,
          kDepth, kFill, /*bias=*/nullptr, d_out.get(), stream, d_ws.get());
    };

    LiteRtNvidiaSetPrefillBiasAttentionSplitK(0);
    const double s1_us = measure_graph_us(launch, iters);
    std::printf("%-12s %-10d %-14s %10.2f %9.2fx\n", "prefill_128", seq,
                "splits=1", s1_us, 1.0);

    LiteRtNvidiaSetPrefillBiasAttentionSplitK(1);
    const double s4_us = measure_graph_us(launch, iters);
    std::printf("%-12s %-10d %-14s %10.2f %9.2fx\n", "prefill_128", seq,
                "splits=4", s4_us, s1_us / s4_us);
  }

  // (ii) prefill_1024 (tokens=1024, rows=16384): 64-row vs 128-row.
  for (const int32_t seq : seqs) {
    constexpr int32_t kT = 1024;
    constexpr int32_t kR = kGroup * kT;
    std::vector<int32_t> bounds((static_cast<size_t>(kT) + 1) * 2, 0);
    for (int32_t t = 0; t < kT; ++t) {
      bounds[static_cast<size_t>(t) * 2] = 0;
      bounds[static_cast<size_t>(t) * 2 + 1] = seq;
    }
    litert::nvidia::PackMaskBoundsFallbackPtr(
        0, bounds.data() + static_cast<size_t>(kT) * 2);
    auto d_bounds = Upload(bounds);
    const int iters = seq >= 262144 ? 5 : 9;

    auto launch = [&]() {
      return LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
          d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
          static_cast<const int32_t*>(d_bounds.get()), kT, kHeads, kR, seq,
          kDepth, kFill, /*bias=*/nullptr, d_out.get(), stream, nullptr);
    };

    LiteRtNvidiaSetPrefillBiasAttentionSplitK(0);
    LiteRtNvidiaSetPrefillBiasAttention128Row(0);
    const double r64_us = measure_graph_us(launch, iters);
    std::printf("%-12s %-10d %-14s %10.2f %9.2fx\n", "prefill_1024", seq,
                "64-row", r64_us, 1.0);

    LiteRtNvidiaSetPrefillBiasAttention128Row(1);
    const double r128_us = measure_graph_us(launch, iters);
    std::printf("%-12s %-10d %-14s %10.2f %9.2fx\n", "prefill_1024", seq,
                "128-row", r128_us, r64_us / r128_us);
  }
  std::fflush(stdout);

  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(stop), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// A prefill chunk of `tokens` tokens for each of `group` query heads on each
// of `heads` heads of keys: token t is at position start + t and sees keys
// [0, start + t], within `window` keys of itself when there is a window;
// tokens from `valid` on are padding and see nothing.
struct LptCase {
  const char* name;
  int32_t heads;
  int32_t group;
  int32_t tokens;
  int32_t seq;
  int32_t start;
  int32_t valid;
  int32_t window;
  bool q_bf16;
  bool null_mask;   // no mask at all: every key (of the window) is visible
  bool use_bounds;  // the bounds table rather than the bool mask
  bool use_rel_bias;
  bool use_sink;
  bool wide;     // blocks of 128 rows where the launch has them
  bool split_k;  // a workspace, for the launch to split the keys
};

// What a launch leaves behind: the output and the whole workspace, each
// overwritten with a known byte before the launch.
struct LptLaunch {
  std::vector<uint16_t> out;
  std::vector<uint8_t> workspace;
};

constexpr int kLptOutPoison = 0xff;
constexpr int kLptWorkspacePoison = 0xa5;

// Launches `tc` from an overwritten output and workspace, returns both as
// the launch left them and holds sampled rows to the CPU reference.
void LaunchLptCase(const LptCase& tc, LptLaunch* result) {
  SCOPED_TRACE(tc.name);
  ScopedPrefillSettings scoped;
  const int32_t rows = tc.group * tc.tokens;
  ASSERT_TRUE(LiteRtNvidiaPrefillBiasAttentionSupports(
      tc.heads, rows, tc.tokens, kDepth, tc.seq));
  // Random tensors of its own for every shape.
  const uint32_t seed =
      0x9e3779b9u *
      static_cast<uint32_t>(tc.heads * 131 + tc.group * 31 + tc.tokens * 7 +
                            tc.seq + tc.start + tc.valid + tc.window);
  const auto qkv = MakeRandomQkv(tc.heads, rows, tc.seq, tc.q_bf16, seed);
  const size_t out_count = static_cast<size_t>(tc.heads) * rows * kDepth;
  const size_t out_bytes = out_count * sizeof(uint16_t);

  std::vector<uint8_t> bool_mask(static_cast<size_t>(tc.tokens) * tc.seq,
                                 tc.null_mask ? 1u : 0u);
  std::vector<int32_t> bounds((static_cast<size_t>(tc.tokens) + 1) * 2, 0);
  std::vector<int32_t> pos(tc.tokens, -1);
  for (int32_t t = 0; t < tc.tokens; ++t) {
    if (tc.null_mask) {
      pos[t] = tc.start + t;
      continue;
    }
    if (t >= tc.valid) continue;
    pos[t] = tc.start + t;
    const int32_t hi = std::min(tc.seq, tc.start + t + 1);
    bounds[static_cast<size_t>(t) * 2 + 1] = hi;
    std::fill_n(bool_mask.begin() + static_cast<size_t>(t) * tc.seq, hi, 1u);
  }
  litert::nvidia::PackMaskBoundsFallbackPtr(
      0, bounds.data() + static_cast<size_t>(tc.tokens) * 2);

  constexpr int32_t kRelLen = 1024;
  const auto random_bits = [&](size_t count, uint32_t state, float scale) {
    std::vector<uint16_t> bits(count);
    for (uint16_t& x : bits) {
      state = state * 1664525u + 1013904223u;
      const float value =
          (static_cast<float>((state >> 8) & 0xffffu) / 32768.0f - 1.0f) *
          scale;
      x = tc.q_bf16 ? FloatToBf16Bits(value) : FloatToHalfBits(value);
    }
    return bits;
  };
  std::vector<uint16_t> rel_host;
  if (tc.use_rel_bias) {
    rel_host = random_bits(
        static_cast<size_t>(tc.tokens) * (tc.heads * tc.group) * kRelLen,
        seed ^ 0x5555u, 0.5f);
  }
  std::vector<uint16_t> sink_host;
  if (tc.use_sink) {
    sink_host =
        random_bits(static_cast<size_t>(tc.heads) * rows, seed ^ 0xaaaau, 2.0f);
  }
  const bool uses_pos = tc.use_rel_bias || tc.window > 0;

  auto d_q = Upload(qkv.q);
  auto d_k = Upload(qkv.k);
  auto d_v = Upload(qkv.v);
  auto d_mask = Upload(bool_mask);
  auto d_bounds = Upload(bounds);
  auto d_pos = Upload(pos);
  auto d_rel = Upload(rel_host);
  auto d_sink = Upload(sink_host);
  auto d_out = AllocateCuda(out_bytes);
  size_t ws_bytes = 0;
  if (tc.split_k) {
    ASSERT_GT(LiteRtNvidiaPrefillBiasAttentionSplits(tc.heads, rows, tc.tokens,
                                                     tc.seq, kDepth),
              1);
    ws_bytes = LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(
        tc.heads, rows, tc.tokens, tc.seq, kDepth);
    ASSERT_GT(ws_bytes, 0u);
  }
  auto d_ws = AllocateCuda(ws_bytes);
  ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_bounds && d_pos && d_rel &&
              d_sink && d_out && d_ws);

  LiteRtNvidiaPrefillBiasParams bias = {};
  if (tc.use_rel_bias) {
    bias.rel_bias = d_rel.get();
    bias.rel_len = kRelLen;
  }
  if (tc.use_sink) {
    bias.sink = d_sink.get();
  }
  if (uses_pos) {
    bias.pos = static_cast<const int32_t*>(d_pos.get());
  }
  bias.window = tc.window;

  LiteRtNvidiaSetPrefillBiasAttentionSplitK(tc.split_k ? 1 : 0);
  LiteRtNvidiaSetPrefillBiasAttention128Row(tc.wide ? 1 : 0);
  ASSERT_EQ(cudaMemset(d_out.get(), kLptOutPoison, out_bytes), cudaSuccess);
  if (ws_bytes > 0) {
    ASSERT_EQ(cudaMemset(d_ws.get(), kLptWorkspacePoison, ws_bytes),
              cudaSuccess);
  }
  void* const workspace = tc.split_k ? d_ws.get() : nullptr;
  if (tc.use_bounds) {
    ASSERT_EQ(LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
                  d_q.get(), tc.q_bf16, d_k.get(), d_v.get(),
                  static_cast<const int32_t*>(d_bounds.get()), tc.tokens,
                  tc.heads, rows, tc.seq, kDepth, kFill, &bias, d_out.get(),
                  /*stream=*/nullptr, workspace),
              cudaSuccess);
  } else {
    ASSERT_EQ(
        LiteRtNvidiaLaunchPrefillBiasAttention(
            d_q.get(), tc.q_bf16, d_k.get(), d_v.get(),
            tc.null_mask ? nullptr : static_cast<const bool*>(d_mask.get()),
            tc.tokens, tc.heads, rows, tc.seq, kDepth, kFill, &bias,
            d_out.get(), /*stream=*/nullptr, workspace),
        cudaSuccess);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  result->out.resize(out_count);
  ASSERT_EQ(cudaMemcpy(result->out.data(), d_out.get(), out_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  result->workspace.resize(ws_bytes);
  if (ws_bytes > 0) {
    ASSERT_EQ(cudaMemcpy(result->workspace.data(), d_ws.get(), ws_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }

  const float tolerance = tc.q_bf16 ? 1.5e-2f : 2.5e-3f;
  const std::vector<int32_t> sample_rows = {0,
                                            std::min(rows - 1, 63),
                                            std::min(rows - 1, 64),
                                            std::min(rows - 1, 127),
                                            std::min(rows - 1, 128),
                                            std::max(0, tc.valid - 1),
                                            std::min(rows - 1, tc.valid),
                                            rows / 2,
                                            rows - tc.tokens,
                                            rows - 1};
  for (const int32_t h : {0, tc.heads - 1}) {
    for (const int32_t row : sample_rows) {
      const auto ref = CpuReferenceRow(
          qkv, tc.q_bf16, tc.heads, rows, tc.tokens, tc.seq, h, row, &bool_mask,
          uses_pos ? &pos : nullptr, tc.window,
          tc.use_rel_bias ? &rel_host : nullptr, tc.use_rel_bias ? kRelLen : 0,
          tc.use_sink ? &sink_host : nullptr);
      const size_t base = (static_cast<size_t>(h) * rows + row) * kDepth;
      float worst = 0.0f;
      for (int32_t d = 0; d < kDepth; ++d) {
        const float got = DecodeQ(result->out[base + d], tc.q_bf16);
        ASSERT_TRUE(std::isfinite(got))
            << "head=" << h << " row=" << row << " dim=" << d;
        worst = std::max(worst, std::fabs(got - ref[d]));
      }
      EXPECT_LE(worst, tolerance) << "head=" << h << " row=" << row;
    }
  }
}

// Chunks of 128, 256 and 1024 tokens of sixteen query heads on two heads of
// keys with blocks of 64 and of 128 rows, the bool mask and the bounds table,
// chunks of a length that is not whole blocks, padded tails, a sliding window
// with a relative-position bias and a sink, no mask, and a launch that splits
// the keys.
std::vector<LptCase> LptOrderCases() {
  return {
      {"h2_g16_t128_s2048_bool_fp16", 2, 16, 128, 2048, 1000, 128, 0, false,
       false, false, false, false, false, false},
      {"h2_g16_t256_s4096_bounds_bf16_rows128", 2, 16, 256, 4096, 3000, 256, 0,
       true, false, true, false, false, true, false},
      {"h2_g16_t256_s4096_bounds_bf16_rows64", 2, 16, 256, 4096, 3000, 256, 0,
       true, false, true, false, false, false, false},
      {"h2_g16_t1024_s4096_bool_fp16_rows128", 2, 16, 1024, 4096, 2048, 1024, 0,
       false, false, false, false, false, true, false},
      {"h2_g16_t1024_s4096_bounds_bf16_padded_rows128", 2, 16, 1024, 4096, 3072,
       777, 0, true, false, true, false, false, true, false},
      {"h2_g16_t1024_s4096_bounds_fp16_padded_rows64", 2, 16, 1024, 4096, 3072,
       777, 0, false, false, true, false, false, false, false},
      {"h2_g8_t100_s2048_bool_fp16_partial_block", 2, 8, 100, 2048, 500, 100, 0,
       false, false, false, false, false, false, false},
      {"h3_g3_t192_s2048_bool_bf16_padded", 3, 3, 192, 2048, 1700, 150, 0, true,
       false, false, false, false, false, false},
      {"h2_g16_t128_s16384_window_rel_sink_bool_fp16", 2, 16, 128, 16384, 9000,
       100, 1024, false, false, false, true, true, false, false},
      {"h2_g16_t128_s16384_window_rel_sink_bounds_bf16", 2, 16, 128, 16384,
       9000, 100, 1024, true, false, true, true, true, false, false},
      {"h1_g2_t128_s1024_no_mask_fp16", 1, 2, 128, 1024, 0, 128, 0, false, true,
       false, false, false, false, false},
      {"h2_g16_t128_s16384_bounds_bf16_split_k", 2, 16, 128, 16384, 4096, 97, 0,
       true, false, true, false, false, false, true},
  };
}

// The median time in microseconds of `launch`, which launches on `stream`:
// one launch captured in a CUDA graph, nine samples of five replays.
template <typename Launch>
void MedianGraphMicros(cudaStream_t stream, const Launch& launch,
                       double* micros) {
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(launch(), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t captured = launch();
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(captured, cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  constexpr int kSamples = 9;
  constexpr int kReplays = 5;
  std::vector<double> samples;
  for (int i = 0; i < kSamples; ++i) {
    ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
    for (int replay = 0; replay < kReplays; ++replay) {
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    }
    ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
    samples.push_back(static_cast<double>(ms) * 1000.0 / kReplays);
  }
  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(stop), cudaSuccess);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  std::sort(samples.begin(), samples.end());
  *micros = samples[samples.size() / 2];
}

struct ScopedPrefillLptOrder {
  explicit ScopedPrefillLptOrder(int32_t enabled) {
    LiteRtNvidiaSetPrefillBiasAttentionLptOrder(enabled);
  }
  ~ScopedPrefillLptOrder() { LiteRtNvidiaSetPrefillBiasAttentionLptOrder(-1); }
  ScopedPrefillLptOrder(const ScopedPrefillLptOrder&) = delete;
  ScopedPrefillLptOrder& operator=(const ScopedPrefillLptOrder&) = delete;
};

// A launch that starts the last block of every mask period first leaves the
// bits of one that starts the blocks in ascending order, in the output and,
// where the launch splits the keys, in the whole workspace.
TEST(PrefillBoundedAttentionTest, LptOrderMatchesAscendingBitForBit) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // The cases of LptOrderCases, and more heads and more query heads on a head
  // of keys: one head and one group, eight heads, three and eight groups,
  // blocks of 128 rows with a window, a mask period of one block and one
  // shorter than a block, and chunks without a mask in whole blocks.
  std::vector<LptCase> cases = LptOrderCases();
  const LptCase more[] = {
      {"h1_g1_t1024_s2048_bool_fp16", 1, 1, 1024, 2048, 512, 1024, 0, false,
       false, false, false, false, false, false},
      {"h8_g2_t256_s1024_bounds_bf16_padded", 8, 2, 256, 1024, 700, 201, 0,
       true, false, true, false, false, false, false},
      {"h3_g8_t128_s2048_bool_bf16", 3, 8, 128, 2048, 1500, 128, 0, true, false,
       false, false, false, false, false},
      {"h1_g8_t512_s4096_window_bounds_fp16_rows128", 1, 8, 512, 4096, 3000,
       500, 700, false, false, true, false, false, true, false},
      {"h2_g3_t64_s1024_bool_fp16", 2, 3, 64, 1024, 900, 64, 0, false, false,
       false, false, false, false, false},
      {"h2_g16_t32_s1024_bounds_bf16", 2, 16, 32, 1024, 400, 32, 0, true, false,
       true, false, false, false, false},
      {"h2_g16_t256_s2048_no_mask_bf16_rows128", 2, 16, 256, 2048, 0, 256, 0,
       true, true, false, false, false, true, false},
      {"h3_g2_t192_s1024_no_mask_window_sink_fp16", 3, 2, 192, 1024, 600, 192,
       300, false, true, false, false, true, false, false},
  };
  cases.insert(cases.end(), std::begin(more), std::end(more));
  for (const LptCase& tc : cases) {
    SCOPED_TRACE(tc.name);
    LptLaunch lpt, ascending;
    {
      const ScopedPrefillLptOrder on(1);
      ASSERT_NO_FATAL_FAILURE(LaunchLptCase(tc, &lpt));
    }
    {
      const ScopedPrefillLptOrder off(0);
      ASSERT_NO_FATAL_FAILURE(LaunchLptCase(tc, &ascending));
    }
    ASSERT_EQ(lpt.out.size(), ascending.out.size());
    EXPECT_EQ(std::memcmp(lpt.out.data(), ascending.out.data(),
                          lpt.out.size() * sizeof(uint16_t)),
              0);
    ASSERT_EQ(lpt.workspace.size(), ascending.workspace.size());
    if (!lpt.workspace.empty()) {
      EXPECT_EQ(std::memcmp(lpt.workspace.data(), ascending.workspace.data(),
                            lpt.workspace.size()),
                0);
    }
  }
}

// Times the launches of the chunks of a prompt under a causal mask, with the
// blocks in ascending order and with the last block of every mask period
// first: 1024 tokens for each of sixteen query heads on each of two heads of
// keys, at position p0 of a cache of `seq` keys, where token t sees keys
// [0, p0 + t]. With blocks of 128 and of 64 rows, and with the bool mask (and
// positions that bound the keys of a token) and the bounds table.
TEST(PrefillBoundedAttentionTest, DISABLED_BenchmarkLptOrder) {
  if (!HasCapableGpu()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  ScopedPrefillSettings scoped;
  LiteRtNvidiaSetPrefillBiasAttentionSplitK(0);
  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 16;
  constexpr int32_t kTokens = 1024;
  constexpr int32_t kRows = kGroup * kTokens;

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  for (const int32_t seq : {2048, 65536}) {
    const size_t q_bytes =
        static_cast<size_t>(kHeads) * kRows * kDepth * sizeof(uint16_t);
    const size_t kv_bytes =
        static_cast<size_t>(kHeads) * seq * kDepth * sizeof(uint16_t);
    std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * seq);
    std::vector<int32_t> bounds((static_cast<size_t>(kTokens) + 1) * 2, 0);
    std::vector<int32_t> pos(kTokens, 0);
    auto d_q = AllocateCuda(q_bytes);
    auto d_k = AllocateCuda(kv_bytes);
    auto d_v = AllocateCuda(kv_bytes);
    auto d_out = AllocateCuda(q_bytes);
    auto d_mask = AllocateCuda(mask.size());
    auto d_bounds = AllocateCuda(bounds.size() * sizeof(int32_t));
    auto d_pos = AllocateCuda(pos.size() * sizeof(int32_t));
    ASSERT_TRUE(d_q && d_k && d_v && d_out && d_mask && d_bounds && d_pos);
    ASSERT_EQ(cudaMemset(d_q.get(), 0x30, q_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_k.get(), 0x30, kv_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_v.get(), 0x30, kv_bytes), cudaSuccess);
    // Positions that bound the keys of token t to [0, p0 + t].
    LiteRtNvidiaPrefillBiasParams bounded = {};
    bounded.pos = static_cast<const int32_t*>(d_pos.get());
    bounded.window = seq;

    for (const int32_t p0 : {0, 1024, 2048, 4096, 8192, 16384, 32768, 63488}) {
      // A prompt leaves the last chunk of the cache free.
      if (p0 >= seq - kTokens) continue;
      std::fill(mask.begin(), mask.end(), 0);
      for (int32_t t = 0; t < kTokens; ++t) {
        const int32_t hi = p0 + t + 1;
        std::fill_n(mask.begin() + static_cast<size_t>(t) * seq, hi, 1);
        bounds[static_cast<size_t>(t) * 2] = 0;
        bounds[static_cast<size_t>(t) * 2 + 1] = hi;
        pos[t] = p0 + t;
      }
      litert::nvidia::PackMaskBoundsFallbackPtr(
          0, bounds.data() + static_cast<size_t>(kTokens) * 2);
      ASSERT_EQ(cudaMemcpy(d_mask.get(), mask.data(), mask.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_bounds.get(), bounds.data(),
                     bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_pos.get(), pos.data(), pos.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      for (const bool wide : {true, false}) {
        for (const bool use_bounds : {true, false}) {
          LiteRtNvidiaSetPrefillBiasAttention128Row(wide ? 1 : 0);
          const auto launch = [&]() {
            if (use_bounds) {
              return LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
                  d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
                  static_cast<const int32_t*>(d_bounds.get()), kTokens, kHeads,
                  kRows, seq, kDepth, kFill, /*bias=*/nullptr, d_out.get(),
                  stream, /*workspace=*/nullptr);
            }
            return LiteRtNvidiaLaunchPrefillBiasAttention(
                d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
                static_cast<const bool*>(d_mask.get()), kTokens, kHeads, kRows,
                seq, kDepth, kFill, &bounded, d_out.get(), stream,
                /*workspace=*/nullptr);
          };
          // The graph of a launch holds its grid, so each order is captured
          // anew.
          double ascending_us = 0.0;
          double lpt_us = 0.0;
          {
            const ScopedPrefillLptOrder off(0);
            ASSERT_NO_FATAL_FAILURE(
                MedianGraphMicros(stream, launch, &ascending_us));
          }
          {
            const ScopedPrefillLptOrder on(1);
            ASSERT_NO_FATAL_FAILURE(MedianGraphMicros(stream, launch, &lpt_us));
          }
          std::printf(
              "[prefill_lpt_order] heads=%d group=%d tokens=%d seq=%6d p0=%5d "
              "rows=%3d mask=%-6s  ascending %10.2f us  lpt %10.2f us  "
              "lpt/ascending %.3f\n",
              kHeads, kGroup, kTokens, seq, p0, wide ? 128 : 64,
              use_bounds ? "bounds" : "bool", ascending_us, lpt_us,
              lpt_us / ascending_us);
          std::fflush(stdout);
        }
      }
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
