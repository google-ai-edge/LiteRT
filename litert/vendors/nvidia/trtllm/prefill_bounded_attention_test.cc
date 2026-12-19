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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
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

}  // namespace
