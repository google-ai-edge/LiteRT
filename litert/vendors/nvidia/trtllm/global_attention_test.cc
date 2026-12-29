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

#include "litert/vendors/nvidia/trtllm/global_attention.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"
#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

namespace {

constexpr int kDepth = 512;

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(pointer);
}

template <typename T>
CudaAllocation Upload(const std::vector<T>& host) {
  auto device = AllocateCuda(host.size() * sizeof(T));
  if (device != nullptr) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

// Round to nearest even; the test values stay inside the FP16 range.
uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 112;
  uint32_t mantissa = bits & 0x7FFFFF;
  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000;
    const uint32_t shift = static_cast<uint32_t>(14 - exponent);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1);
    const uint32_t halfway = 1u << (shift - 1);
    if (rest > halfway || (rest == halfway && (half & 1))) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  if (exponent >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00);
  }
  uint32_t half =
      sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) {
    ++half;
  }
  return static_cast<uint16_t>(half);
}

float HalfBitsToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000) << 16;
  const uint32_t exponent = (half >> 10) & 0x1F;
  const uint32_t mantissa = half & 0x3FF;
  if (exponent == 0) {
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return (half & 0x8000) ? -magnitude : magnitude;
  }
  uint32_t bits = exponent == 31
                      ? sign | 0x7F800000 | (mantissa << 13)
                      : sign | ((exponent + 112) << 23) | (mantissa << 13);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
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

bool HasComputeCapability80() {
  int device = 0;
  int major = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                device) == cudaSuccess &&
         major >= 8;
}

struct Case {
  int rows;
  int mask_rows;
  int seq;
  // Mask row t sees keys [0, position + t] except every `hole`-th one
  // (0: no holes). Rows listed in `hidden_mask_row` see nothing.
  int position;
  int hole;
  int hidden_mask_row;
  float fill;
  bool bf16;
};

// softmax_j(mask ? q . k_j : fill) . v over the whole sequence, in double.
std::vector<double> Reference(const Case& test_case,
                              const std::vector<float>& q,
                              const std::vector<float>& k,
                              const std::vector<float>& v,
                              const std::vector<uint8_t>& mask, int row) {
  const int seq = test_case.seq;
  const uint8_t* mask_row =
      mask.data() + static_cast<size_t>(row % test_case.mask_rows) * seq;
  std::vector<double> scores(seq);
  double max_score = -INFINITY;
  for (int j = 0; j < seq; ++j) {
    double score = test_case.fill;
    if (mask_row[j]) {
      score = 0.0;
      for (int d = 0; d < kDepth; ++d) {
        score += static_cast<double>(q[static_cast<size_t>(row) * kDepth + d]) *
                 k[static_cast<size_t>(j) * kDepth + d];
      }
    }
    scores[j] = score;
    max_score = std::max(max_score, score);
  }
  std::vector<double> out(kDepth, 0.0);
  double sum = 0.0;
  for (int j = 0; j < seq; ++j) {
    const double p =
        std::isinf(max_score) ? 0.0 : std::exp(scores[j] - max_score);
    sum += p;
    for (int d = 0; d < kDepth; ++d) {
      out[d] += p * v[static_cast<size_t>(j) * kDepth + d];
    }
  }
  for (double& value : out) {
    value = sum > 0.0 ? value / sum : 0.0;
  }
  return out;
}

void RunCase(const Case& test_case) {
  SCOPED_TRACE(::testing::Message()
               << "rows=" << test_case.rows
               << " mask_rows=" << test_case.mask_rows
               << " seq=" << test_case.seq << " position=" << test_case.position
               << " hole=" << test_case.hole << " bf16=" << test_case.bf16);
  const int rows = test_case.rows;
  const int seq = test_case.seq;
  uint32_t state = 2463534242u + rows + seq;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  std::vector<uint16_t> q_bits(static_cast<size_t>(rows) * kDepth);
  std::vector<float> q(q_bits.size());
  for (size_t i = 0; i < q_bits.size(); ++i) {
    const float value = next();
    if (test_case.bf16) {
      q_bits[i] = FloatToBf16Bits(value);
      // The kernel multiplies queries as FP16.
      q[i] = HalfBitsToFloat(FloatToHalfBits(Bf16BitsToFloat(q_bits[i])));
    } else {
      q_bits[i] = FloatToHalfBits(value);
      q[i] = HalfBitsToFloat(q_bits[i]);
    }
  }
  std::vector<uint16_t> k_bits(static_cast<size_t>(seq) * kDepth);
  std::vector<uint16_t> v_bits(k_bits.size());
  std::vector<float> k(k_bits.size());
  std::vector<float> v(k_bits.size());
  for (size_t i = 0; i < k_bits.size(); ++i) {
    k_bits[i] = FloatToHalfBits(0.5f * next());
    v_bits[i] = FloatToHalfBits(4.0f * next());
    k[i] = HalfBitsToFloat(k_bits[i]);
    v[i] = HalfBitsToFloat(v_bits[i]);
  }
  std::vector<uint8_t> mask(static_cast<size_t>(test_case.mask_rows) * seq, 0);
  for (int t = 0; t < test_case.mask_rows; ++t) {
    if (t == test_case.hidden_mask_row) continue;
    for (int j = 0; j <= std::min(test_case.position + t, seq - 1); ++j) {
      mask[static_cast<size_t>(t) * seq + j] =
          test_case.hole == 0 || j % test_case.hole != test_case.hole - 1;
    }
  }

  const size_t workspace_bytes = LiteRtNvidiaGlobalAttentionWorkspaceBytes(
      rows, test_case.mask_rows, seq, kDepth);
  ASSERT_GT(workspace_bytes, 0u);
  auto q_device = Upload(q_bits);
  auto k_device = Upload(k_bits);
  auto v_device = Upload(v_bits);
  auto mask_device = Upload(mask);
  auto out_device = AllocateCuda(q_bits.size() * sizeof(uint16_t));
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(
      cudaMemset(out_device.get(), 0xff, q_bits.size() * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchGlobalAttention(
                q_device.get(), test_case.bf16, k_device.get(), v_device.get(),
                static_cast<const bool*>(mask_device.get()),
                test_case.mask_rows, rows, seq, kDepth, test_case.fill,
                out_device.get(), workspace.get(), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> out_bits(q_bits.size());
  ASSERT_EQ(
      cudaMemcpy(out_bits.data(), out_device.get(),
                 out_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);

  // Every row of the first and last blocks and a sample of the others.
  const double tolerance = test_case.bf16 ? 1.0e-2 : 1.5e-3;
  for (int row = 0; row < rows; ++row) {
    if (row >= 32 && row < rows - 32 && row % 37 != 0) continue;
    const std::vector<double> expected =
        Reference(test_case, q, k, v, mask, row);
    double worst = 0.0;
    double scale = 1.0;
    for (int d = 0; d < kDepth; ++d) {
      const uint16_t bits = out_bits[static_cast<size_t>(row) * kDepth + d];
      const double value =
          test_case.bf16 ? Bf16BitsToFloat(bits) : HalfBitsToFloat(bits);
      ASSERT_TRUE(std::isfinite(value)) << "row=" << row << " dim=" << d;
      worst = std::max(worst, std::fabs(value - expected[d]));
      scale = std::max(scale, std::fabs(expected[d]));
    }
    EXPECT_LE(worst, tolerance * scale) << "row=" << row;
  }
}

// The shared memory a block of three row tiles asks for is past what every
// device grants a block (trtllm/global_attention.cu, ThreeTileShared).
constexpr int kThreeTileSharedBytes = 62400;

bool GrantsThreeTileBlocks() {
  int device = 0;
  int bytes = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                device) == cudaSuccess &&
         bytes >= kThreeTileSharedBytes;
}

// Whether the token launches of a scope take blocks of three row tiles where
// they can (1) or blocks of two (0); the environment's word again after it.
// Entering a scope also has the next launch ask the device for such blocks
// anew (LiteRtNvidiaSetGlobalAttentionThreeTiles).
class ScopedThreeTiles {
 public:
  explicit ScopedThreeTiles(int enabled) {
    LiteRtNvidiaSetGlobalAttentionThreeTiles(enabled);
  }
  ~ScopedThreeTiles() { LiteRtNvidiaSetGlobalAttentionThreeTiles(-1); }
  ScopedThreeTiles(const ScopedThreeTiles&) = delete;
  ScopedThreeTiles& operator=(const ScopedThreeTiles&) = delete;
};

// Whether the streaming kernel uses dual-half probability accumulation and
// exact expf (1) or single-half probabilities and __expf (0); restores the
// environment default on exit.
class ScopedHighPrecision {
 public:
  explicit ScopedHighPrecision(int enabled) {
    LiteRtNvidiaSetGlobalAttentionHighPrecision(enabled);
  }
  ~ScopedHighPrecision() { LiteRtNvidiaSetGlobalAttentionHighPrecision(-1); }
  ScopedHighPrecision(const ScopedHighPrecision&) = delete;
  ScopedHighPrecision& operator=(const ScopedHighPrecision&) = delete;
};

// A few tokens of several query heads (row = head * tokens + token): the
// token launch against the 16-row launches it stands for, one per 16 / heads
// tokens with the tokens' mask rows repeated per head, bit for bit.
struct TokenCase {
  int heads;
  int tokens;
  int seq;
  // Mask row t sees keys [0, position + t] except every `hole`-th one (0: no
  // holes); `hidden_token`'s row sees nothing. A shared mask is row 0 alone.
  int position;
  int hole;
  int hidden_token;
  bool shared_mask;
  float fill;
  bool bf16;
};

void RunTokenCase(const TokenCase& test_case) {
  SCOPED_TRACE(::testing::Message()
               << "heads=" << test_case.heads << " tokens=" << test_case.tokens
               << " seq=" << test_case.seq << " position=" << test_case.position
               << " hole=" << test_case.hole
               << " hidden=" << test_case.hidden_token << " shared_mask="
               << test_case.shared_mask << " bf16=" << test_case.bf16);
  const int heads = test_case.heads;
  const int tokens = test_case.tokens;
  const int rows = heads * tokens;
  const int chunk = 16 / heads;
  const int seq = test_case.seq;
  const int mask_rows = test_case.shared_mask ? 1 : tokens;
  ASSERT_TRUE(LiteRtNvidiaGlobalAttentionTokensSupports(rows, tokens, mask_rows,
                                                        kDepth));
  uint32_t state = 88172645u + rows + seq + test_case.position;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  std::vector<uint16_t> q(static_cast<size_t>(rows) * kDepth);
  for (uint16_t& bits : q) {
    bits = test_case.bf16 ? FloatToBf16Bits(next()) : FloatToHalfBits(next());
  }
  std::vector<uint16_t> k(static_cast<size_t>(seq) * kDepth);
  std::vector<uint16_t> v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = FloatToHalfBits(0.5f * next());
    v[i] = FloatToHalfBits(4.0f * next());
  }
  std::vector<uint8_t> mask(static_cast<size_t>(mask_rows) * seq, 0);
  for (int t = 0; t < mask_rows; ++t) {
    if (t == test_case.hidden_token) continue;
    for (int j = 0; j <= std::min(test_case.position + t, seq - 1); ++j) {
      mask[static_cast<size_t>(t) * seq + j] =
          test_case.hole == 0 || j % test_case.hole != test_case.hole - 1;
    }
  }

  auto k_device = Upload(k);
  auto v_device = Upload(v);
  const auto run = [&](const std::vector<uint16_t>& q_host,
                       const std::vector<uint8_t>& mask_host, int launch_rows,
                       int launch_mask_rows, bool by_token,
                       std::vector<uint16_t>* out) {
    const size_t workspace_bytes =
        by_token ? LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
                       launch_rows, tokens, launch_mask_rows, seq, kDepth)
                 : LiteRtNvidiaGlobalAttentionWorkspaceBytes(
                       launch_rows, launch_mask_rows, seq, kDepth);
    ASSERT_GT(workspace_bytes, 0u);
    auto q_device = Upload(q_host);
    auto mask_device = Upload(mask_host);
    auto out_device = AllocateCuda(q_host.size() * sizeof(uint16_t));
    auto workspace = AllocateCuda(workspace_bytes);
    ASSERT_NE(out_device, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_EQ(
        cudaMemset(out_device.get(), 0xff, q_host.size() * sizeof(uint16_t)),
        cudaSuccess);
    const cudaError_t status =
        by_token
            ? LiteRtNvidiaLaunchGlobalAttentionTokens(
                  q_device.get(), test_case.bf16, k_device.get(),
                  v_device.get(), static_cast<const bool*>(mask_device.get()),
                  launch_mask_rows, tokens, launch_rows, seq, kDepth,
                  test_case.fill, out_device.get(), workspace.get(),
                  /*stream=*/nullptr)
            : LiteRtNvidiaLaunchGlobalAttention(
                  q_device.get(), test_case.bf16, k_device.get(),
                  v_device.get(), static_cast<const bool*>(mask_device.get()),
                  launch_mask_rows, launch_rows, seq, kDepth, test_case.fill,
                  out_device.get(), workspace.get(),
                  /*stream=*/nullptr);
    ASSERT_EQ(status, cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    out->resize(q_host.size());
    ASSERT_EQ(
        cudaMemcpy(out->data(), out_device.get(),
                   out->size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
  };

  std::vector<uint16_t> out;
  run(q, mask, rows, mask_rows, /*by_token=*/true, &out);
  if (::testing::Test::HasFatalFailure()) return;
  for (int tile = 0; tile < tokens / chunk; ++tile) {
    // The tile's rows as a launch of its own takes them: head-major over the
    // tile's tokens, a mask row per query row (or the one a single token or a
    // shared mask has).
    const int tile_mask_rows = test_case.shared_mask || chunk == 1 ? 1 : 16;
    std::vector<uint16_t> tile_q(static_cast<size_t>(16) * kDepth);
    std::vector<uint8_t> tile_mask(static_cast<size_t>(tile_mask_rows) * seq);
    std::vector<int> source(16);
    for (int r = 0; r < 16; ++r) {
      const int token = tile * chunk + r % chunk;
      source[r] = (r / chunk) * tokens + token;
      std::copy_n(q.begin() + static_cast<size_t>(source[r]) * kDepth, kDepth,
                  tile_q.begin() + static_cast<size_t>(r) * kDepth);
      if (r < tile_mask_rows) {
        std::copy_n(mask.begin() + static_cast<size_t>(token % mask_rows) * seq,
                    seq, tile_mask.begin() + static_cast<size_t>(r) * seq);
      }
    }
    std::vector<uint16_t> tile_out;
    run(tile_q, tile_mask, 16, tile_mask_rows, /*by_token=*/false, &tile_out);
    if (::testing::Test::HasFatalFailure()) return;
    for (int r = 0; r < 16; ++r) {
      EXPECT_EQ(std::memcmp(&out[static_cast<size_t>(source[r]) * kDepth],
                            &tile_out[static_cast<size_t>(r) * kDepth],
                            kDepth * sizeof(uint16_t)),
                0)
          << "tile=" << tile << " row=" << r;
    }
  }
}

TEST(GlobalAttentionTest, SupportsDepth512RowsInMultiplesOf16) {
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionSupports(16, 1, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionSupports(16, 16, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionSupports(2048, 128, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionSupports(16384, 1024, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionSupports(16, 1, 256));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionSupports(8, 1, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionSupports(24, 1, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionSupports(32, 3, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionSupports(0, 1, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionSupports(16, 0, 512));
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionWorkspaceBytes(8, 1, 1024, 512), 0u);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionWorkspaceBytes(16, 1, 0, 512), 0u);
}

TEST(GlobalAttentionTest, RejectsInvalidArguments) {
  uint16_t sentinel = 0;
  bool mask = true;
  EXPECT_NE(LiteRtNvidiaLaunchGlobalAttention(
                nullptr, false, &sentinel, &sentinel, &mask, 1, 16, 64, 512,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
  EXPECT_NE(LiteRtNvidiaLaunchGlobalAttention(
                &sentinel, false, &sentinel, &sentinel, &mask, 1, 16, 64, 512,
                -1.0e4f, &sentinel, nullptr, nullptr),
            cudaSuccess);
  EXPECT_NE(LiteRtNvidiaLaunchGlobalAttention(
                &sentinel, false, &sentinel, &sentinel, &mask, 1, 20, 64, 512,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
  EXPECT_NE(LiteRtNvidiaLaunchGlobalAttention(
                &sentinel, false, &sentinel, &sentinel, &mask, 1, 16, 64, 256,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
  EXPECT_NE(LiteRtNvidiaLaunchGlobalAttention(
                &sentinel, false, &sentinel, &sentinel, &mask, 1, 16, 0, 512,
                -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
}

TEST(GlobalAttentionTest, DecodeRowsMatchReference) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // One query token (16 heads): a short cache with a partial last tile, a
  // cache walked by several blocks, holes in the mask, -inf and finite fills.
  RunCase({16, 1, 100, 60, 0, -1, -1.0e4f, false});
  RunCase({16, 1, 1000, 700, 7, -1, -INFINITY, false});
  RunCase({16, 1, 40000, 39999, 0, -1, -45824.0f, false});
  RunCase({16, 1, 40000, 12345, 5, -1, -45824.0f, true});
  RunCase({16, 16, 3000, 1000, 3, -1, -1.0e4f, false});
}

TEST(GlobalAttentionTest, PrefillRowsMatchReference) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // 4, 8 and 16 tokens (streaming kernel, several row tiles) and 64 and 128
  // tokens (tiled kernel) at the start, the middle and the end of a cache.
  RunCase({64, 4, 3000, 0, 0, -1, -1.0e4f, false});
  RunCase({64, 4, 3000, 1500, 9, -1, -INFINITY, true});
  RunCase({128, 8, 2000, 0, 0, -1, -45824.0f, false});
  RunCase({256, 16, 2100, 1111, 0, -1, -45824.0f, false});
  RunCase({256, 16, 2100, 2084, 11, -1, -INFINITY, false});
  RunCase({1024, 64, 2100, 0, 0, -1, -45824.0f, false});
  RunCase({1024, 64, 2100, 2036, 11, -1, -INFINITY, false});
  RunCase({2048, 128, 5000, 3333, 0, -1, -45824.0f, true});
  RunCase({2048, 128, 5000, 4872, 0, -1, -45824.0f, false});
}

TEST(GlobalAttentionTest, RowsWithoutVisibleKeysAverageTheSequence) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // With a finite fill a row that sees no key weighs every key equally; the
  // other rows of its block must not be disturbed.
  RunCase({16, 1, 700, 300, 0, 0, -1.0e4f, false});
  RunCase({64, 4, 900, 300, 0, 2, -1.0e4f, false});
  RunCase({256, 16, 900, 300, 0, 5, -1.0e4f, false});
  RunCase({1024, 64, 900, 300, 0, 5, -1.0e4f, false});
}

TEST(GlobalAttentionTest, TokenTilesSupportAFewTokensOfSeveralHeads) {
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionTokensSupports(32, 4, 4, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionTokensSupports(32, 4, 1, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionTokensSupports(64, 4, 4, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionTokensSupports(48, 12, 12, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionTokensSupports(16, 2, 2, 512));
  // Five tokens of eight heads: the fifth fills half a tile.
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionTokensSupports(40, 5, 5, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionTokensSupports(32, 4, 2, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionTokensSupports(32, 4, 4, 256));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionTokensSupports(24, 4, 4, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionTokensSupports(128, 4, 4, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionTokensSupports(32, 0, 1, 512));
  EXPECT_EQ(
      LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(40, 5, 5, 1024, 512), 0u);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(32, 4, 4, 0, 512),
            0u);
  uint16_t sentinel = 0;
  bool mask = true;
  EXPECT_NE(LiteRtNvidiaLaunchGlobalAttentionTokens(
                &sentinel, false, &sentinel, &sentinel, &mask, 5, 5, 40, 64,
                512, -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
  EXPECT_NE(LiteRtNvidiaLaunchGlobalAttentionTokens(
                &sentinel, false, &sentinel, &sentinel, &mask, 4, 4, 32, 64,
                512, -1.0e4f, &sentinel, nullptr, nullptr),
            cudaSuccess);
}

TEST(GlobalAttentionTest, TokenTilesMatchTheirOwnLaunches) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // Gemma 4 26B's verify step (8 query heads, 4 of its 5 tokens): a cache of
  // one key tile, of one tile per block, and one the blocks walk; the tokens
  // at the start and the end of the cache and across a 64-key tile boundary
  // (the two row tiles then end at different key tiles).
  RunTokenCase({8, 4, 60, 20, 0, -1, false, -1.0e4f, true});
  RunTokenCase({8, 4, 3000, 0, 0, -1, false, -1.0e4f, true});
  RunTokenCase({8, 4, 3000, 1500, 7, -1, false, -INFINITY, false});
  for (const int position : {8125, 8126, 8127, 8128, 9212}) {
    RunTokenCase({8, 4, 9216, position, 0, -1, false, -1.0e4f, true});
  }
  RunTokenCase({8, 4, 40000, 39996, 0, -1, false, -1.0e4f, true});
  RunTokenCase({8, 4, 40000, 21310, 5, -1, false, -45824.0f, false});
  // A token that sees nothing takes the whole sequence; its tile's other
  // token and the other tile are not disturbed.
  RunTokenCase({8, 4, 3000, 700, 0, 1, false, -1.0e4f, true});
  RunTokenCase({8, 4, 3000, 700, 0, 2, false, -1.0e4f, false});
  // One mask row for every token.
  RunTokenCase({8, 4, 3000, 1000, 3, -1, true, -1.0e4f, true});
  // Other head counts: a token per tile, an odd number of tiles (the last
  // block owns one), tiles of 4 and 8 tokens, and rows that are in order.
  RunTokenCase({16, 4, 3000, 2040, 0, -1, false, -1.0e4f, true});
  RunTokenCase({16, 3, 20000, 12345, 0, -1, false, -1.0e4f, false});
  RunTokenCase({4, 12, 3000, 250, 9, -1, false, -1.0e4f, true});
  RunTokenCase({2, 16, 3000, 2970, 0, -1, false, -INFINITY, false});
  RunTokenCase({1, 48, 3000, 100, 0, -1, false, -1.0e4f, true});
  // One tile: the 16-row launch itself.
  RunTokenCase({8, 2, 3000, 1500, 0, -1, false, -1.0e4f, true});
}

TEST(GlobalAttentionTest, TokenTilesInThreesShareABlock) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // Six tokens of eight query heads are three row tiles: one block's, where
  // the device grants the block its shared memory, and a block of two and a
  // block of one otherwise or when told so.
  const int granted = GrantsThreeTileBlocks() ? 3 : 2;
  {
    const ScopedThreeTiles three_tiles(1);
    for (const bool bf16 : {false, true}) {
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(48, 6, bf16),
                granted);
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(96, 12, bf16),
                granted);
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(48, 3, bf16),
                granted);
      // One row tile is its own launch; two and four stay blocks of two.
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(16, 2, bf16), 1);
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(32, 4, bf16), 2);
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(64, 8, bf16), 2);
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(40, 5, bf16), 0);
    }
  }
  const ScopedThreeTiles two_tiles(0);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(48, 6, true), 2);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionTokensBlockTiles(16, 2, true), 1);
}

TEST(GlobalAttentionTest, TokenTilesInThreesFirstAskedInsideACapture) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // An engine's step is recorded into a CUDA graph, and the launch recorded
  // may be the first to ask the device for blocks of three row tiles. The
  // capture must come through, the graph must hold such a block's launch
  // where the device grants one, the device's answer must stand after the
  // capture, and the graph's replays must give the bits of a launch outside
  // any capture.
  constexpr int kHeads = 8;
  constexpr int kTokens = 6;
  constexpr int kRows = kHeads * kTokens;
  constexpr int kSeq = 3000;
  const int granted = GrantsThreeTileBlocks() ? 3 : 2;
  for (const int high_precision : {1, 0}) {
    const ScopedHighPrecision precision_scope(high_precision);
    for (const bool bf16 : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "high_precision=" << high_precision << " bf16=" << bf16);
      uint32_t state = 362436069u + (bf16 ? 1 : 0);
      const auto next = [&]() -> float {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
      };
      std::vector<uint16_t> q(static_cast<size_t>(kRows) * kDepth);
      for (uint16_t& bits : q) {
        bits = bf16 ? FloatToBf16Bits(next()) : FloatToHalfBits(next());
      }
      std::vector<uint16_t> k(static_cast<size_t>(kSeq) * kDepth);
      std::vector<uint16_t> v(k.size());
      for (size_t i = 0; i < k.size(); ++i) {
        k[i] = FloatToHalfBits(0.5f * next());
        v[i] = FloatToHalfBits(4.0f * next());
      }
      std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0);
      for (int t = 0; t < kTokens; ++t) {
        for (int j = 0; j <= 2500 + t; ++j) {
          mask[static_cast<size_t>(t) * kSeq + j] = j % 9 != 8;
        }
      }
      auto q_device = Upload(q);
      auto k_device = Upload(k);
      auto v_device = Upload(v);
      auto mask_device = Upload(mask);
      const size_t out_bytes = q.size() * sizeof(uint16_t);
      auto out_device = AllocateCuda(out_bytes);
      auto workspace =
          AllocateCuda(LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
              kRows, kTokens, kTokens, kSeq, kDepth));
      ASSERT_NE(out_device, nullptr);
      ASSERT_NE(workspace, nullptr);
      const auto launch = [&](cudaStream_t stream) {
        return LiteRtNvidiaLaunchGlobalAttentionTokens(
            q_device.get(), bf16, k_device.get(), v_device.get(),
            static_cast<const bool*>(mask_device.get()), kTokens, kTokens,
            kRows, kSeq, kDepth, -1.0e4f, out_device.get(), workspace.get(),
            stream);
      };
      const auto read = [&](std::vector<uint16_t>* out) {
        out->resize(q.size());
        ASSERT_EQ(cudaMemcpy(out->data(), out_device.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
      };

      // The scope has the launch inside the capture ask the device.
      const ScopedThreeTiles three_tiles(1);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      const cudaError_t captured_launch = launch(stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(captured_launch, cudaSuccess);
      ASSERT_NE(graph, nullptr);
      EXPECT_EQ(
          LiteRtNvidiaGlobalAttentionTokensBlockTiles(kRows, kTokens, bf16),
          granted);
      size_t node_count = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &node_count), cudaSuccess);
      std::vector<cudaGraphNode_t> nodes(node_count);
      ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &node_count),
                cudaSuccess);
      int three_tile_launches = 0;
      for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type;
        ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params;
        ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &params), cudaSuccess);
        if (params.sharedMemBytes ==
            static_cast<unsigned int>(kThreeTileSharedBytes)) {
          ++three_tile_launches;
          EXPECT_EQ(params.gridDim.y,
                    1u);  // three row tiles, one block of them
        }
      }
      EXPECT_EQ(three_tile_launches, granted == 3 ? 1 : 0);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
      std::vector<uint16_t> replayed[2];
      for (std::vector<uint16_t>& out : replayed) {
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        read(&out);
        if (::testing::Test::HasFatalFailure()) return;
      }
      ASSERT_EQ(launch(stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<uint16_t> direct;
      read(&direct);
      if (::testing::Test::HasFatalFailure()) return;
      EXPECT_EQ(replayed[0], direct);
      EXPECT_EQ(replayed[1], direct);
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

TEST(GlobalAttentionTest, TokenTilesInThreesMatchTheirOwnLaunches) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // Blocks of three row tiles, and the blocks of two that the same launches
  // take without them: every row tile has its own launch's bits either way.
  for (const int three_tiles : {1, 0}) {
    SCOPED_TRACE(::testing::Message() << "three_tiles=" << three_tiles);
    const ScopedThreeTiles scope(three_tiles);
    // Two, four and six tokens of eight query heads per KV head (verify
    // step) at the end of a cache of a few key tiles, of more key tiles than
    // blocks, and of 128k keys, with a mask row per token and one for all.
    for (const int tokens : {2, 4, 6}) {
      for (const int seq : {1000, 33000, 131072}) {
        for (const bool shared_mask : {false, true}) {
          RunTokenCase({8, tokens, seq, seq - tokens - 3, 0, -1, shared_mask,
                        -1.0e4f, true});
        }
      }
    }
    // The three row tiles end at different key tiles, or two of them do.
    for (const int position : {8121, 8122, 8123, 8124, 8125, 8126, 8127}) {
      RunTokenCase({8, 6, 9216, position, 0, -1, false, -1.0e4f, true});
    }
    // The start of a cache, holes in the mask, an infinite fill, FP16
    // queries.
    RunTokenCase({8, 6, 60, 20, 0, -1, false, -1.0e4f, true});
    RunTokenCase({8, 6, 3000, 0, 0, -1, false, -1.0e4f, false});
    RunTokenCase({8, 6, 40000, 21310, 5, -1, false, -INFINITY, false});
    RunTokenCase({8, 6, 40000, 21310, 7, -1, true, -45824.0f, true});
    // A token that sees nothing takes the whole sequence; its tile's other
    // token and the other two tiles are not disturbed.
    RunTokenCase({8, 6, 3000, 700, 0, 0, false, -1.0e4f, true});
    RunTokenCase({8, 6, 3000, 700, 0, 3, false, -1.0e4f, false});
    RunTokenCase({8, 6, 3000, 700, 0, 5, false, -1.0e4f, true});
    // Two blocks of three row tiles, and three of them at other head counts.
    RunTokenCase({8, 12, 20000, 12345, 0, -1, false, -1.0e4f, true});
    RunTokenCase({16, 9, 3000, 2040, 0, -1, false, -1.0e4f, false});
    RunTokenCase({2, 48, 3000, 2900, 9, -1, false, -INFINITY, true});
  }
}

// Dual-half probability accumulation + exact expf removes the 10-bit FP16
// softmax truncation error exposed by opposing value clusters across 1-, 2-,
// and 3-tile streaming blocks and multi-split sequences, while closely
// matching FP32 decode attention on random inputs.
TEST(GlobalAttentionTest, HighPrecisionReducesSoftmaxError) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }

  // Part A: adversarial cancellation case across seq in {256, 2048, 4096,
  // 32768} (32768 -> 512 > kMaxStreamSplits = 336 key tiles, guaranteeing
  // multi-iteration loop reuse of ScoreProbTile on every CTA) and block tile
  // counts 1, 2, and 3. Each 64-key tile has two score-0 anchor keys (V = 0),
  // 31 keys at s_pos = -1.34375 (16384 * exp(s_pos) rounds UP in FP16) with
  // V = +128 + offset, and 31 keys at s_neg = -0.64501953125
  // (16384 * exp(s_neg) rounds DOWN in FP16) with V = -63.65625 + offset.
  struct CancelConfig {
    int seq;
    int heads;
    int tokens;  // 0: 16-row LiteRtNvidiaLaunchGlobalAttention
  };
  const CancelConfig cancel_cases[] = {
      {256, 16, 0}, {2048, 16, 0}, {4096, 16, 0}, {32768, 16, 0},
      {2048, 8, 4}, {32768, 8, 4}, {2048, 8, 6},  {32768, 8, 6},
  };
  for (const CancelConfig& cfg : cancel_cases) {
    const int rows = cfg.tokens > 0 ? cfg.heads * cfg.tokens : 16;
    SCOPED_TRACE(::testing::Message()
                 << "seq=" << cfg.seq << " heads=" << cfg.heads
                 << " tokens=" << cfg.tokens << " rows=" << rows);
    std::vector<uint16_t> q_bits(static_cast<size_t>(rows) * kDepth, 0);
    std::vector<float> q_ref(q_bits.size(), 0.0f);
    for (int r = 0; r < rows; ++r) {
      q_bits[static_cast<size_t>(r) * kDepth] = FloatToHalfBits(1.0f);
      q_ref[static_cast<size_t>(r) * kDepth] = 1.0f;
    }
    std::vector<uint16_t> k_bits(static_cast<size_t>(cfg.seq) * kDepth, 0);
    std::vector<uint16_t> v_bits(k_bits.size(), 0);
    std::vector<float> k_ref(k_bits.size(), 0.0f);
    std::vector<float> v_ref(k_bits.size(), 0.0f);
    constexpr float kScorePos = -1.34375f;
    constexpr float kScoreNeg = -0.64501953125f;
    for (int j = 0; j < cfg.seq; ++j) {
      const int lane = j % 64;
      if (lane < 2) {
        continue;  // score 0.0, V = 0.0 anchors max = 0 across every split
      }
      const bool positive = (lane % 2) == 0;
      const float score = positive ? kScorePos : kScoreNeg;
      const uint16_t score_half = FloatToHalfBits(score);
      k_bits[static_cast<size_t>(j) * kDepth] = score_half;
      k_ref[static_cast<size_t>(j) * kDepth] = HalfBitsToFloat(score_half);
      const float base_v = positive ? 128.0f : -63.65625f;
      for (int d = 0; d < kDepth; ++d) {
        const float offset = 1.0f + 0.125f * static_cast<float>(d % 8);
        const uint16_t vh = FloatToHalfBits(base_v + offset);
        v_bits[static_cast<size_t>(j) * kDepth + d] = vh;
        v_ref[static_cast<size_t>(j) * kDepth + d] = HalfBitsToFloat(vh);
      }
    }
    const std::vector<uint8_t> mask(cfg.seq, 1);
    const Case ref_case = {rows, 1,  cfg.seq, cfg.seq - 1,
                           0,    -1, -1.0e4f, false};
    const std::vector<double> expected =
        Reference(ref_case, q_ref, k_ref, v_ref, mask, /*row=*/0);
    double scale = 1.0;
    for (const double value : expected) {
      scale = std::max(scale, std::fabs(value));
    }

    auto q_device = Upload(q_bits);
    auto k_device = Upload(k_bits);
    auto v_device = Upload(v_bits);
    auto mask_device = Upload(mask);
    const size_t out_bytes = q_bits.size() * sizeof(uint16_t);
    auto out_device = AllocateCuda(out_bytes);
    const size_t workspace_bytes =
        cfg.tokens > 0 ? LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
                             rows, cfg.tokens, /*mask_rows=*/1, cfg.seq, kDepth)
                       : LiteRtNvidiaGlobalAttentionWorkspaceBytes(
                             rows, /*mask_rows=*/1, cfg.seq, kDepth);
    ASSERT_GT(workspace_bytes, 0u);
    auto workspace = AllocateCuda(workspace_bytes);

    auto measure_worst_error = [&](int high_precision) -> double {
      const ScopedThreeTiles three_tiles(1);
      const ScopedHighPrecision precision_scope(high_precision);
      EXPECT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
      const cudaError_t status =
          cfg.tokens > 0
              ? LiteRtNvidiaLaunchGlobalAttentionTokens(
                    q_device.get(), /*q_bf16=*/false, k_device.get(),
                    v_device.get(), static_cast<const bool*>(mask_device.get()),
                    /*mask_rows=*/1, cfg.tokens, rows, cfg.seq, kDepth, -1.0e4f,
                    out_device.get(), workspace.get(), /*stream=*/nullptr)
              : LiteRtNvidiaLaunchGlobalAttention(
                    q_device.get(), /*q_bf16=*/false, k_device.get(),
                    v_device.get(), static_cast<const bool*>(mask_device.get()),
                    /*mask_rows=*/1, rows, cfg.seq, kDepth, -1.0e4f,
                    out_device.get(), workspace.get(), /*stream=*/nullptr);
      EXPECT_EQ(status, cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> out_bits(q_bits.size());
      EXPECT_EQ(cudaMemcpy(out_bits.data(), out_device.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      double worst = 0.0;
      for (int r = 0; r < rows; ++r) {
        for (int d = 0; d < kDepth; ++d) {
          const double got =
              HalfBitsToFloat(out_bits[static_cast<size_t>(r) * kDepth + d]);
          EXPECT_TRUE(std::isfinite(got)) << "row=" << r << " dim=" << d;
          worst = std::max(worst, std::fabs(got - expected[d]));
        }
      }
      return worst;
    };

    const double err_hi = measure_worst_error(1);
    const double err_lo = measure_worst_error(0);
    EXPECT_LE(err_hi, 5.0e-4 * scale) << "high-precision error too large";
    EXPECT_GT(err_lo, 2.0e-3) << "low-precision mode did not show expected "
                                 "FP16 probability truncation error";
  }

  // Part B: direct parity against FP32 LiteRtNvidiaLaunchDecodeAttention on
  // random inputs (FP16 and BF16 queries, multi-split & multi-chunk sequences).
  for (const int seq : {2048, 4096, 32768}) {
    for (const bool bf16 : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "decode_parity seq=" << seq << " bf16=" << bf16);
      constexpr int kRows = 16;
      uint32_t state = 551133u + static_cast<uint32_t>(seq) + (bf16 ? 7u : 0u);
      const auto next = [&]() -> float {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
      };
      std::vector<uint16_t> q_bits(static_cast<size_t>(kRows) * kDepth);
      for (uint16_t& bits : q_bits) {
        bits = bf16 ? FloatToBf16Bits(next()) : FloatToHalfBits(next());
      }
      std::vector<uint16_t> k_bits(static_cast<size_t>(seq) * kDepth);
      std::vector<uint16_t> v_bits(k_bits.size());
      for (size_t i = 0; i < k_bits.size(); ++i) {
        k_bits[i] = FloatToHalfBits(0.5f * next());
        v_bits[i] = FloatToHalfBits(4.0f * next());
      }
      std::vector<uint8_t> mask(seq, 0);
      for (int j = 0; j <= seq - 137; ++j) {
        mask[j] = (j % 11 != 10) ? 1 : 0;
      }

      auto q_device = Upload(q_bits);
      auto k_device = Upload(k_bits);
      auto v_device = Upload(v_bits);
      auto mask_device = Upload(mask);
      const size_t out_bytes = q_bits.size() * sizeof(uint16_t);
      auto out_global = AllocateCuda(out_bytes);
      auto out_decode = AllocateCuda(out_bytes);
      auto ws_global = AllocateCuda(
          LiteRtNvidiaGlobalAttentionWorkspaceBytes(kRows, 1, seq, kDepth));
      auto ws_decode = AllocateCuda(
          LiteRtNvidiaDecodeAttentionWorkspaceBytes(1, kRows, seq, kDepth));

      const ScopedHighPrecision precision_scope(1);
      ASSERT_EQ(
          LiteRtNvidiaLaunchGlobalAttention(
              q_device.get(), bf16, k_device.get(), v_device.get(),
              static_cast<const bool*>(mask_device.get()), 1, kRows, seq,
              kDepth, -45824.0f, out_global.get(), ws_global.get(), nullptr),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                    q_device.get(), bf16, k_device.get(), v_device.get(),
                    static_cast<const bool*>(mask_device.get()), 1, /*heads=*/1,
                    kRows, seq, kDepth, -45824.0f, out_decode.get(),
                    ws_decode.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> got(q_bits.size()), ref(q_bits.size());
      ASSERT_EQ(cudaMemcpy(got.data(), out_global.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ref.data(), out_decode.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      double worst = 0.0;
      double scale = 1.0;
      for (size_t i = 0; i < got.size(); ++i) {
        const double a =
            bf16 ? Bf16BitsToFloat(got[i]) : HalfBitsToFloat(got[i]);
        const double b =
            bf16 ? Bf16BitsToFloat(ref[i]) : HalfBitsToFloat(ref[i]);
        ASSERT_TRUE(std::isfinite(a)) << "index=" << i;
        worst = std::max(worst, std::fabs(a - b));
        scale = std::max(scale, std::fabs(b));
      }
      const double limit = bf16 ? 8.0e-3 : 1.5e-3;
      EXPECT_LE(worst, limit * scale)
          << "max diff vs decode_attention=" << worst << " scale=" << scale;
    }
  }

  // Part C: 6-token StreamingAttentionKernel3 parity with per-tile launches
  // under both precision modes.
  for (const int high_precision : {1, 0}) {
    SCOPED_TRACE(::testing::Message()
                 << "token_case high_precision=" << high_precision);
    const ScopedThreeTiles three_tiles(1);
    const ScopedHighPrecision precision_scope(high_precision);
    RunTokenCase({8, 6, 3000, 1500, 7, -1, false, -1.0e4f, true});
    RunTokenCase({8, 6, 3000, 1500, 7, -1, false, -1.0e4f, false});
  }
}

// Verifies precision parity between the tiled prefill path
// (`LiteRtNvidiaLaunchGlobalAttention` with rows=128 -> `tiled_attention.cu`),
// streaming global attention, FP32 `decode_attention.cu`, and FP64 reference:
//   Mode 1: kProbScale = 2^14 softmax dynamic range (sc - max < -11.78)
//   Mode 2: FP32 Q@K^T score cancellation & overflow protection (BF16)
//   Mode 3: FP32 P@V multi-tile accumulation & opposing-value rounding
TEST(GlobalAttentionTest, TiledPathDriftVsStreamingAndDecode) {
  if (!HasComputeCapability80() || !LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0+ and tiled attention.";
  }

  constexpr int kRows = 128;
  constexpr int kDecodeRows = 16;

  struct ErrorStats {
    double max_abs = 0.0;
    double rel_rms = 0.0;
    double max_vs_decode = 0.0;
    int non_finite = 0;
  };

  auto evaluate = [&](const char* label, int seq, bool bf16,
                      const std::vector<uint16_t>& q_bits,
                      const std::vector<float>& q_ref,
                      const std::vector<uint16_t>& k_bits,
                      const std::vector<float>& k_ref,
                      const std::vector<uint16_t>& v_bits,
                      const std::vector<float>& v_ref, ErrorStats* tiled_stats,
                      ErrorStats* stream_lp_stats, ErrorStats* stream_hp_stats,
                      ErrorStats* decode_stats) {
    const std::vector<uint8_t> mask(static_cast<size_t>(kRows) * seq, 1);
    const std::vector<uint8_t> mask_decode(
        static_cast<size_t>(kDecodeRows) * seq, 1);
    const Case ref_case = {kRows, kRows, seq, seq - 1, 0, -1, -1.0e4f, bf16};
    const std::vector<double> expected =
        Reference(ref_case, q_ref, k_ref, v_ref, mask, /*row=*/0);

    auto d_q = Upload(q_bits);
    auto d_k = Upload(k_bits);
    auto d_v = Upload(v_bits);
    auto d_mask = Upload(mask);
    auto d_mask_decode = Upload(mask_decode);

    const size_t out_bytes = q_bits.size() * sizeof(uint16_t);
    const size_t decode_out_bytes =
        static_cast<size_t>(kDecodeRows) * kDepth * sizeof(uint16_t);
    auto d_out_tiled = AllocateCuda(out_bytes);
    auto d_out_stream_lp = AllocateCuda(out_bytes);
    auto d_out_stream_hp = AllocateCuda(out_bytes);
    auto d_out_decode = AllocateCuda(decode_out_bytes);

    auto ws_tiled = AllocateCuda(
        LiteRtNvidiaGlobalAttentionWorkspaceBytes(kRows, kRows, seq, kDepth));
    auto ws_stream =
        AllocateCuda(LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
            kRows, kRows, kRows, seq, kDepth));
    auto ws_decode = AllocateCuda(
        LiteRtNvidiaDecodeAttentionWorkspaceBytes(1, kDecodeRows, seq, kDepth));

    ASSERT_EQ(cudaMemset(d_out_tiled.get(), 0xff, out_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_stream_lp.get(), 0xff, out_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_stream_hp.get(), 0xff, out_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_decode.get(), 0xff, decode_out_bytes),
              cudaSuccess);

    // 1) Tiled path via LiteRtNvidiaLaunchGlobalAttention (rows=128 >= 128).
    ASSERT_EQ(LiteRtNvidiaLaunchGlobalAttention(
                  d_q.get(), bf16, d_k.get(), d_v.get(),
                  static_cast<const bool*>(d_mask.get()), kRows, kRows, seq,
                  kDepth, -1.0e4f, d_out_tiled.get(), ws_tiled.get(), nullptr),
              cudaSuccess);

    // 2) Streaming path, single-FP16 kProbScale=2^14 + FP32 MMA (low-prec).
    {
      const ScopedHighPrecision hp(0);
      ASSERT_EQ(
          LiteRtNvidiaLaunchGlobalAttentionTokens(
              d_q.get(), bf16, d_k.get(), d_v.get(),
              static_cast<const bool*>(d_mask.get()), kRows, kRows, kRows, seq,
              kDepth, -1.0e4f, d_out_stream_lp.get(), ws_stream.get(), nullptr),
          cudaSuccess);
    }

    // 3) Streaming path, dual-half kProbScale=2^14 + FP32 MMA + expf (hi-prec).
    {
      const ScopedHighPrecision hp(1);
      ASSERT_EQ(
          LiteRtNvidiaLaunchGlobalAttentionTokens(
              d_q.get(), bf16, d_k.get(), d_v.get(),
              static_cast<const bool*>(d_mask.get()), kRows, kRows, kRows, seq,
              kDepth, -1.0e4f, d_out_stream_hp.get(), ws_stream.get(), nullptr),
          cudaSuccess);
    }

    // 4) Pure FP32 decode path on the first 16 rows.
    ASSERT_EQ(LiteRtNvidiaLaunchDecodeAttention(
                  d_q.get(), bf16, d_k.get(), d_v.get(),
                  static_cast<const bool*>(d_mask_decode.get()), kDecodeRows,
                  /*heads=*/1, kDecodeRows, seq, kDepth, -1.0e4f,
                  d_out_decode.get(), ws_decode.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> h_tiled(q_bits.size());
    std::vector<uint16_t> h_stream_lp(q_bits.size());
    std::vector<uint16_t> h_stream_hp(q_bits.size());
    std::vector<uint16_t> h_decode(static_cast<size_t>(kDecodeRows) * kDepth);
    ASSERT_EQ(cudaMemcpy(h_tiled.data(), d_out_tiled.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_stream_lp.data(), d_out_stream_lp.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_stream_hp.data(), d_out_stream_hp.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_decode.data(), d_out_decode.get(), decode_out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    auto to_double = [bf16](uint16_t bits) -> double {
      return bf16 ? static_cast<double>(Bf16BitsToFloat(bits))
                  : static_cast<double>(HalfBitsToFloat(bits));
    };

    auto compute_stats = [&](const std::vector<uint16_t>& got,
                             int eval_rows) -> ErrorStats {
      ErrorStats s;
      double err_sq = 0.0;
      double ref_sq = 0.0;
      for (int r = 0; r < eval_rows; ++r) {
        for (int d = 0; d < kDepth; ++d) {
          const size_t idx = static_cast<size_t>(r) * kDepth + d;
          const double v = to_double(got[idx]);
          const double e = expected[d];
          ref_sq += e * e;
          if (!std::isfinite(v)) {
            ++s.non_finite;
            continue;
          }
          const double diff = std::fabs(v - e);
          s.max_abs = std::max(s.max_abs, diff);
          err_sq += diff * diff;
          if (r < kDecodeRows) {
            const double dec = to_double(h_decode[idx]);
            if (std::isfinite(dec)) {
              s.max_vs_decode = std::max(s.max_vs_decode, std::fabs(v - dec));
            }
          }
        }
      }
      s.rel_rms = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
      return s;
    };

    *tiled_stats = compute_stats(h_tiled, kRows);
    *stream_lp_stats = compute_stats(h_stream_lp, kRows);
    *stream_hp_stats = compute_stats(h_stream_hp, kRows);
    *decode_stats = compute_stats(h_decode, kDecodeRows);
    SCOPED_TRACE(::testing::Message()
                 << label << " seq=" << seq << " bf16=" << bf16);
  };

  // Mode 1: Subnormal softmax flush/bias from kUnit = 1/128.
  // Anchor key 0 has score 0 (V = 0); remaining keys have score = bg_score
  // with V = 4.0 + 0.125 * (d % 8). At bg_score = -12.5 (< -11.78),
  // exp(-12.5) / 128 = 2.91e-8 < 2^-25 flushes to exact 0 in FP16.
  for (const float bg_score : {-9.0f, -12.5f}) {
    for (const int seq : {8192, 32768}) {
      for (const bool bf16 : {false, true}) {
        std::vector<uint16_t> q_bits(static_cast<size_t>(kRows) * kDepth, 0);
        std::vector<float> q_ref(q_bits.size(), 0.0f);
        for (int r = 0; r < kRows; ++r) {
          q_bits[static_cast<size_t>(r) * kDepth] =
              bf16 ? FloatToBf16Bits(1.0f) : FloatToHalfBits(1.0f);
          q_ref[static_cast<size_t>(r) * kDepth] = 1.0f;
        }
        std::vector<uint16_t> k_bits(static_cast<size_t>(seq) * kDepth, 0);
        std::vector<uint16_t> v_bits(k_bits.size(), 0);
        std::vector<float> k_ref(k_bits.size(), 0.0f);
        std::vector<float> v_ref(k_bits.size(), 0.0f);
        const uint16_t bg_h = FloatToHalfBits(bg_score);
        const float bg_f = HalfBitsToFloat(bg_h);
        for (int j = 1; j < seq; ++j) {
          k_bits[static_cast<size_t>(j) * kDepth] = bg_h;
          k_ref[static_cast<size_t>(j) * kDepth] = bg_f;
          for (int d = 0; d < kDepth; ++d) {
            const uint16_t vh =
                FloatToHalfBits(4.0f + 0.125f * static_cast<float>(d % 8));
            v_bits[static_cast<size_t>(j) * kDepth + d] = vh;
            v_ref[static_cast<size_t>(j) * kDepth + d] = HalfBitsToFloat(vh);
          }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "M1_subnormal_sc%.1f", bg_score);
        ErrorStats tiled_s, lp_s, hp_s, dec_s;
        evaluate(label, seq, bf16, q_bits, q_ref, k_bits, k_ref, v_bits, v_ref,
                 &tiled_s, &lp_s, &hp_s, &dec_s);
        const double tol = bf16 ? 1.5e-2 : 2.0e-3;
        EXPECT_EQ(tiled_s.non_finite, 0) << label;
        EXPECT_LE(tiled_s.rel_rms, tol)
            << label << " seq=" << seq << " bf16=" << bf16;
        EXPECT_LE(tiled_s.max_vs_decode, tol * 5.0)
            << label << " seq=" << seq << " bf16=" << bf16;
      }
    }
  }

  // Mode 2a: kHalfScores = true FP16 score accumulation cancellation (BF16).
  // Dims 1..63 contribute +16128 (FP16 ULP = 8.0), dims 64..126 contribute
  // -16128; dim 0 carries +/-1.5 signal, completely erased by FP16 rounding.
  {
    constexpr int kSeq = 64;
    std::vector<uint16_t> q_bits(static_cast<size_t>(kRows) * kDepth, 0);
    std::vector<float> q_ref(q_bits.size(), 0.0f);
    for (int r = 0; r < kRows; ++r) {
      const size_t base = static_cast<size_t>(r) * kDepth;
      q_bits[base] = FloatToBf16Bits(1.0f);
      q_ref[base] = 1.0f;
      for (int d = 1; d < 127; ++d) {
        q_bits[base + d] = FloatToBf16Bits(16.0f);
        q_ref[base + d] = 16.0f;
      }
    }
    std::vector<uint16_t> k_bits(static_cast<size_t>(kSeq) * kDepth, 0);
    std::vector<uint16_t> v_bits(k_bits.size(), 0);
    std::vector<float> k_ref(k_bits.size(), 0.0f);
    std::vector<float> v_ref(k_bits.size(), 0.0f);
    for (int j = 0; j < kSeq; ++j) {
      const bool pos = (j % 2) == 0;
      const size_t base = static_cast<size_t>(j) * kDepth;
      const float sig = pos ? 1.5f : -1.5f;
      k_bits[base] = FloatToHalfBits(sig);
      k_ref[base] = sig;
      for (int d = 1; d <= 63; ++d) {
        k_bits[base + d] = FloatToHalfBits(16.0f);
        k_ref[base + d] = 16.0f;
      }
      for (int d = 64; d <= 126; ++d) {
        k_bits[base + d] = FloatToHalfBits(-16.0f);
        k_ref[base + d] = -16.0f;
      }
      const float val = pos ? 4.0f : -4.0f;
      for (int d = 0; d < kDepth; ++d) {
        v_bits[base + d] = FloatToHalfBits(val);
        v_ref[base + d] = val;
      }
    }
    ErrorStats tiled_s, lp_s, hp_s, dec_s;
    evaluate("M2a_half_score_cancel", kSeq, /*bf16=*/true, q_bits, q_ref,
             k_bits, k_ref, v_bits, v_ref, &tiled_s, &lp_s, &hp_s, &dec_s);
    EXPECT_EQ(tiled_s.non_finite, 0);
    EXPECT_LE(tiled_s.rel_rms, 1.5e-2);
  }

  // Mode 2b: kHalfScores = true FP16 score partial-sum overflow to NaN (BF16).
  // Dims 0..63 sum to +65536 (> FP16 max 65504 -> +inf), dims 64..127 sum to
  // -65536 (-inf), yielding NaN even though true dot product is exact 0.0.
  {
    constexpr int kSeq = 64;
    std::vector<uint16_t> q_bits(static_cast<size_t>(kRows) * kDepth, 0);
    std::vector<float> q_ref(q_bits.size(), 0.0f);
    for (int r = 0; r < kRows; ++r) {
      const size_t base = static_cast<size_t>(r) * kDepth;
      for (int d = 0; d < 128; ++d) {
        q_bits[base + d] = FloatToBf16Bits(32.0f);
        q_ref[base + d] = 32.0f;
      }
    }
    std::vector<uint16_t> k_bits(static_cast<size_t>(kSeq) * kDepth, 0);
    std::vector<uint16_t> v_bits(k_bits.size(), 0);
    std::vector<float> k_ref(k_bits.size(), 0.0f);
    std::vector<float> v_ref(k_bits.size(), 0.0f);
    for (int j = 0; j < kSeq; ++j) {
      const size_t base = static_cast<size_t>(j) * kDepth;
      for (int d = 0; d < 64; ++d) {
        k_bits[base + d] = FloatToHalfBits(32.0f);
        k_ref[base + d] = 32.0f;
      }
      for (int d = 64; d < 128; ++d) {
        k_bits[base + d] = FloatToHalfBits(-32.0f);
        k_ref[base + d] = -32.0f;
      }
      for (int d = 0; d < kDepth; ++d) {
        v_bits[base + d] = FloatToHalfBits(1.5f);
        v_ref[base + d] = 1.5f;
      }
    }
    ErrorStats tiled_s, lp_s, hp_s, dec_s;
    evaluate("M2b_half_score_overflow_nan", kSeq, /*bf16=*/true, q_bits, q_ref,
             k_bits, k_ref, v_bits, v_ref, &tiled_s, &lp_s, &hp_s, &dec_s);
    EXPECT_EQ(tiled_s.non_finite, 0);
    EXPECT_LE(tiled_s.rel_rms, 1.5e-2);
  }

  // Mode 3a: FP32 P@V accumulation across multi-tile splits (seq = 1024 -> 64
  // tiles = 8 tiles per split at max splits = 8; exact equal scores = 0.0 ->
  // weights are bit-exact in FP16, isolating P@V accumulation precision).
  {
    constexpr int kSeq = 1024;
    std::vector<uint16_t> q_bits(static_cast<size_t>(kRows) * kDepth, 0);
    std::vector<float> q_ref(q_bits.size(), 0.0f);
    std::vector<uint16_t> k_bits(static_cast<size_t>(kSeq) * kDepth, 0);
    std::vector<float> k_ref(k_bits.size(), 0.0f);
    std::vector<uint16_t> v_bits(k_bits.size(), 0);
    std::vector<float> v_ref(k_bits.size(), 0.0f);
    for (int j = 0; j < kSeq; ++j) {
      const float val = j < (kSeq / 2) ? 4096.0f : -4095.0f;
      const uint16_t vh = FloatToHalfBits(val);
      const float vf = HalfBitsToFloat(vh);
      for (int d = 0; d < kDepth; ++d) {
        v_bits[static_cast<size_t>(j) * kDepth + d] = vh;
        v_ref[static_cast<size_t>(j) * kDepth + d] = vf;
      }
    }
    ErrorStats tiled_s, lp_s, hp_s, dec_s;
    evaluate("M3a_pv_chain_half_cancel", kSeq, /*bf16=*/false, q_bits, q_ref,
             k_bits, k_ref, v_bits, v_ref, &tiled_s, &lp_s, &hp_s, &dec_s);
    EXPECT_EQ(tiled_s.non_finite, 0);
    EXPECT_LE(tiled_s.rel_rms, 2.0e-3);
    EXPECT_LE(tiled_s.max_vs_decode, 2.0e-3);
  }

  // Mode 3b: Adversarial opposing-value softmax cancellation (same structure as
  // HighPrecisionReducesSoftmaxError Part A). Single-FP16 kProbScale=2^14 tiled
  // attention matches single-FP16 streaming (`stream_lp`).
  {
    constexpr int kSeq = 4096;
    constexpr float kScorePos = -1.34375f;
    constexpr float kScoreNeg = -0.64501953125f;
    std::vector<uint16_t> q_bits(static_cast<size_t>(kRows) * kDepth, 0);
    std::vector<float> q_ref(q_bits.size(), 0.0f);
    for (int r = 0; r < kRows; ++r) {
      q_bits[static_cast<size_t>(r) * kDepth] = FloatToHalfBits(1.0f);
      q_ref[static_cast<size_t>(r) * kDepth] = 1.0f;
    }
    std::vector<uint16_t> k_bits(static_cast<size_t>(kSeq) * kDepth, 0);
    std::vector<uint16_t> v_bits(k_bits.size(), 0);
    std::vector<float> k_ref(k_bits.size(), 0.0f);
    std::vector<float> v_ref(k_bits.size(), 0.0f);
    for (int j = 0; j < kSeq; ++j) {
      const int lane = j % 64;
      if (lane < 2) continue;
      const bool positive = (lane % 2) == 0;
      const uint16_t score_h =
          FloatToHalfBits(positive ? kScorePos : kScoreNeg);
      k_bits[static_cast<size_t>(j) * kDepth] = score_h;
      k_ref[static_cast<size_t>(j) * kDepth] = HalfBitsToFloat(score_h);
      const float base_v = positive ? 128.0f : -63.65625f;
      for (int d = 0; d < kDepth; ++d) {
        const uint16_t vh =
            FloatToHalfBits(base_v + 1.0f + 0.125f * static_cast<float>(d % 8));
        v_bits[static_cast<size_t>(j) * kDepth + d] = vh;
        v_ref[static_cast<size_t>(j) * kDepth + d] = HalfBitsToFloat(vh);
      }
    }
    ErrorStats tiled_s, lp_s, hp_s, dec_s;
    evaluate("M3b_opposing_prob_rounding", kSeq, /*bf16=*/false, q_bits, q_ref,
             k_bits, k_ref, v_bits, v_ref, &tiled_s, &lp_s, &hp_s, &dec_s);
    EXPECT_EQ(tiled_s.non_finite, 0);
    EXPECT_LE(tiled_s.rel_rms, std::max(lp_s.rel_rms * 1.05, 2.0e-3));
  }
}

// -----------------------------------------------------------------------------
// LiteRtNvidiaLaunchGlobalAttentionHeads: the tokens of several KV heads in one
// launch, any number of tokens.
// -----------------------------------------------------------------------------

// The switches of the launch for a scope; the environment's word again after
// it. Entering a ScopedWide also has the next launch ask the device for the
// wide blocks anew (LiteRtNvidiaSetGlobalAttentionWide).
class ScopedWide {
 public:
  explicit ScopedWide(int enabled) {
    LiteRtNvidiaSetGlobalAttentionWide(enabled);
  }
  ~ScopedWide() { LiteRtNvidiaSetGlobalAttentionWide(-1); }
  ScopedWide(const ScopedWide&) = delete;
  ScopedWide& operator=(const ScopedWide&) = delete;
};

class ScopedHeadBatch {
 public:
  explicit ScopedHeadBatch(int enabled) {
    LiteRtNvidiaSetGlobalAttentionHeadBatch(enabled);
  }
  ~ScopedHeadBatch() { LiteRtNvidiaSetGlobalAttentionHeadBatch(-1); }
  ScopedHeadBatch(const ScopedHeadBatch&) = delete;
  ScopedHeadBatch& operator=(const ScopedHeadBatch&) = delete;
};

class ScopedSplits {
 public:
  explicit ScopedSplits(int splits) {
    LiteRtNvidiaSetGlobalAttentionSplits(splits);
  }
  ~ScopedSplits() { LiteRtNvidiaSetGlobalAttentionSplits(-1); }
  ScopedSplits(const ScopedSplits&) = delete;
  ScopedSplits& operator=(const ScopedSplits&) = delete;
};

// The value of every FP16 bit pattern.
const std::vector<float>& HalfValues() {
  static const std::vector<float>* const values = [] {
    auto* table = new std::vector<float>(65536);
    for (int bits = 0; bits < 65536; ++bits) {
      (*table)[bits] = HalfBitsToFloat(static_cast<uint16_t>(bits));
    }
    return table;
  }();
  return *values;
}

// FP16 values scale * n / 32768 with n uniform in [-32768, 32768).
void FillRandomHalf(uint32_t seed, float scale, std::vector<uint16_t>* bits) {
  std::vector<uint16_t> table(65536);
  for (int n = 0; n < 65536; ++n) {
    table[n] = FloatToHalfBits(
        scale * static_cast<float>(static_cast<int16_t>(n)) / 32768.0f);
  }
  uint32_t state = seed | 1u;
  const size_t size = bits->size();
  for (size_t i = 0; i < size; i += 2) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    (*bits)[i] = table[state & 0xffff];
    if (i + 1 < size) {
      (*bits)[i + 1] = table[state >> 16];
    }
  }
}

enum class MaskKind { kPerToken, kShared, kNone, kTailOnly };

struct HeadsCase {
  int kv_heads;
  int query_heads;  // per KV head
  int tokens;
  int seq;
  // Mask row t sees keys [0, position + t] except every `hole`-th one (0: no
  // holes); `hidden_token`'s row sees nothing (-1: every token sees its
  // keys). A shared mask is row 0 alone; kNone launches without a mask.
  int position;
  int hole;
  int hidden_token;
  MaskKind mask_kind;
  float fill;
  bool bf16;
};

std::string Describe(const HeadsCase& test_case) {
  char text[256];
  std::snprintf(
      text, sizeof(text),
      "kv_heads=%d query_heads=%d tokens=%d seq=%d position=%d hole=%d "
      "hidden=%d mask=%s fill=%g bf16=%d",
      test_case.kv_heads, test_case.query_heads, test_case.tokens,
      test_case.seq, test_case.position, test_case.hole, test_case.hidden_token,
      test_case.mask_kind == MaskKind::kPerToken   ? "per_token"
      : test_case.mask_kind == MaskKind::kShared   ? "shared"
      : test_case.mask_kind == MaskKind::kTailOnly ? "tail_only"
                                                   : "none",
      static_cast<double>(test_case.fill), test_case.bf16 ? 1 : 0);
  return text;
}

struct HeadsData {
  // [kv_heads][query_heads * tokens][kDepth], row = query head * tokens +
  // token, FP16 or BF16 bits.
  std::vector<uint16_t> q;
  // [kv_heads][seq][kDepth] FP16 bits.
  std::vector<uint16_t> k;
  std::vector<uint16_t> v;
  // [mask_rows][seq]; empty without a mask.
  std::vector<uint8_t> mask;
  int mask_rows = 1;
};

void MakeHeadsQueries(const HeadsCase& test_case, uint32_t seed,
                      HeadsData* data) {
  uint32_t state = seed | 1u;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  data->q.resize(static_cast<size_t>(test_case.kv_heads) *
                 test_case.query_heads * test_case.tokens * kDepth);
  for (uint16_t& bits : data->q) {
    bits = test_case.bf16 ? FloatToBf16Bits(next()) : FloatToHalfBits(next());
  }
}

void MakeHeadsMask(const HeadsCase& test_case, HeadsData* data) {
  const int seq = test_case.seq;
  data->mask.clear();
  data->mask_rows = 1;
  if (test_case.mask_kind == MaskKind::kNone) {
    return;
  }
  data->mask_rows =
      test_case.mask_kind == MaskKind::kShared ? 1 : test_case.tokens;
  data->mask.assign(static_cast<size_t>(data->mask_rows) * seq, 0);
  if (test_case.mask_kind == MaskKind::kTailOnly) {
    // Only keys in the trailing partial window ending at seq - 1 are visible,
    // so dropping or misreading odd tail keys fails loudly.
    const int first = std::max(0, seq - std::max(1, data->mask_rows));
    for (int t = 0; t < data->mask_rows; ++t) {
      if (t == test_case.hidden_token) continue;
      for (int j = first; j <= std::min(first + t, seq - 1); ++j) {
        data->mask[static_cast<size_t>(t) * seq + j] = 1;
      }
    }
    return;
  }
  for (int t = 0; t < data->mask_rows; ++t) {
    if (t == test_case.hidden_token) continue;
    for (int j = 0; j <= std::min(test_case.position + t, seq - 1); ++j) {
      data->mask[static_cast<size_t>(t) * seq + j] =
          test_case.hole == 0 || j % test_case.hole != test_case.hole - 1;
    }
  }
}

HeadsData MakeHeadsData(const HeadsCase& test_case) {
  HeadsData data;
  const uint32_t seed = 2463534242u +
                        7919u * static_cast<uint32_t>(test_case.kv_heads) +
                        104729u * static_cast<uint32_t>(test_case.query_heads) +
                        1299709u * static_cast<uint32_t>(test_case.tokens) +
                        static_cast<uint32_t>(test_case.seq);
  MakeHeadsQueries(test_case, seed, &data);
  const size_t cache =
      static_cast<size_t>(test_case.kv_heads) * test_case.seq * kDepth;
  data.k.resize(cache);
  data.v.resize(cache);
  FillRandomHalf(seed * 31u + 1u, 0.5f, &data.k);
  FillRandomHalf(seed * 131u + 7u, 4.0f, &data.v);
  MakeHeadsMask(test_case, &data);
  return data;
}

struct HeadsDevice {
  CudaAllocation q;
  CudaAllocation k;
  CudaAllocation v;
  CudaAllocation mask;  // null without a mask
};

HeadsDevice UploadHeads(const HeadsData& data) {
  HeadsDevice device;
  device.q = Upload(data.q);
  device.k = Upload(data.k);
  device.v = Upload(data.v);
  if (!data.mask.empty()) {
    device.mask = Upload(data.mask);
  }
  return device;
}

// One launch's arguments on the device.
struct HeadsLaunch {
  const void* q;
  const void* k;
  const void* v;
  const void* mask;  // null: no mask
  int mask_rows;
  int tokens;
  int kv_heads;
  int rows;  // per KV head
  int seq;
  float fill;
  bool bf16;
};

HeadsLaunch LaunchOf(const HeadsCase& test_case, const HeadsData& data,
                     const HeadsDevice& device) {
  return {device.q.get(),     device.k.get(),
          device.v.get(),     device.mask.get(),
          data.mask_rows,     test_case.tokens,
          test_case.kv_heads, test_case.query_heads * test_case.tokens,
          test_case.seq,      test_case.fill,
          test_case.bf16};
}

cudaError_t LaunchHeads(const HeadsLaunch& launch, void* out, void* workspace,
                        cudaStream_t stream) {
  return LiteRtNvidiaLaunchGlobalAttentionHeads(
      launch.q, launch.bf16, launch.k, launch.v,
      static_cast<const bool*>(launch.mask), launch.mask_rows, launch.tokens,
      launch.kv_heads, launch.rows, launch.seq, kDepth, launch.fill, out,
      workspace, stream);
}

// Launches into an output of 0xffff words and a workspace of exactly
// LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(), each followed by guard
// bytes the launch must leave alone, and returns the output's bits.
void RunHeads(const HeadsLaunch& launch, std::vector<uint16_t>* out) {
  constexpr size_t kGuardBytes = 4096;
  out->clear();
  const size_t out_bytes = static_cast<size_t>(launch.kv_heads) * launch.rows *
                           kDepth * sizeof(uint16_t);
  const size_t workspace_bytes = LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
      launch.kv_heads, launch.rows, launch.tokens, launch.mask_rows, launch.seq,
      kDepth);
  ASSERT_GT(workspace_bytes, 0u);
  auto out_device = AllocateCuda(out_bytes + kGuardBytes);
  auto workspace = AllocateCuda(workspace_bytes + kGuardBytes);
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes + kGuardBytes),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(static_cast<char*>(workspace.get()) + workspace_bytes,
                       0xa5, kGuardBytes),
            cudaSuccess);
  ASSERT_EQ(LaunchHeads(launch, out_device.get(), workspace.get(),
                        /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> bits((out_bytes + kGuardBytes) / sizeof(uint16_t));
  ASSERT_EQ(cudaMemcpy(bits.data(), out_device.get(), out_bytes + kGuardBytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  std::vector<uint8_t> guard(kGuardBytes);
  ASSERT_EQ(cudaMemcpy(guard.data(),
                       static_cast<char*>(workspace.get()) + workspace_bytes,
                       kGuardBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(std::count(bits.begin() + out_bytes / sizeof(uint16_t), bits.end(),
                       static_cast<uint16_t>(0xffff)),
            static_cast<ptrdiff_t>(kGuardBytes / sizeof(uint16_t)))
      << "the launch wrote past the output";
  EXPECT_EQ(std::count(guard.begin(), guard.end(), static_cast<uint8_t>(0xa5)),
            static_cast<ptrdiff_t>(kGuardBytes))
      << "the launch wrote past its workspace";
  bits.resize(out_bytes / sizeof(uint16_t));
  *out = std::move(bits);
}

// Runs fn(i) for every i in [0, count) on a few threads.
template <typename Fn>
void ParallelFor(int count, const Fn& fn) {
  const unsigned hardware = std::thread::hardware_concurrency();
  const int threads = std::max(
      1, std::min({count, 8, hardware == 0 ? 1 : static_cast<int>(hardware)}));
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      for (int i = next.fetch_add(1); i < count; i = next.fetch_add(1)) {
        fn(i);
      }
    });
  }
  for (std::thread& thread : pool) {
    thread.join();
  }
}

// softmax_j(visible_j ? q . k_j : fill) . v over the whole sequence in FP64
// for query row `row` of KV head `head`: the row's token is row % tokens and
// its mask row that token's (or the shared one).
std::vector<double> HeadsReference(const HeadsCase& test_case,
                                   const HeadsData& data, int head, int row) {
  const std::vector<float>& half = HalfValues();
  const int seq = test_case.seq;
  const int rows = test_case.query_heads * test_case.tokens;
  const uint16_t* q_bits =
      &data.q[(static_cast<size_t>(head) * rows + row) * kDepth];
  std::vector<double> q(kDepth);
  for (int d = 0; d < kDepth; ++d) {
    // The kernel multiplies queries as FP16.
    q[d] = test_case.bf16 ? half[FloatToHalfBits(Bf16BitsToFloat(q_bits[d]))]
                          : half[q_bits[d]];
  }
  const uint8_t* mask_row =
      data.mask.empty()
          ? nullptr
          : &data.mask[static_cast<size_t>((row % test_case.tokens) %
                                           data.mask_rows) *
                       seq];
  const uint16_t* k = &data.k[static_cast<size_t>(head) * seq * kDepth];
  const uint16_t* v = &data.v[static_cast<size_t>(head) * seq * kDepth];
  std::vector<double> scores(seq);
  double max_score = -INFINITY;
  for (int j = 0; j < seq; ++j) {
    double score = test_case.fill;
    if (mask_row == nullptr || mask_row[j]) {
      const uint16_t* key = k + static_cast<size_t>(j) * kDepth;
      double sums[4] = {0.0, 0.0, 0.0, 0.0};
      for (int d = 0; d < kDepth; d += 4) {
        sums[0] += q[d] * half[key[d]];
        sums[1] += q[d + 1] * half[key[d + 1]];
        sums[2] += q[d + 2] * half[key[d + 2]];
        sums[3] += q[d + 3] * half[key[d + 3]];
      }
      score = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    }
    scores[j] = score;
    max_score = std::max(max_score, score);
  }
  std::vector<double> out(kDepth, 0.0);
  double sum = 0.0;
  for (int j = 0; j < seq; ++j) {
    const double p =
        std::isinf(max_score) ? 0.0 : std::exp(scores[j] - max_score);
    if (p == 0.0) continue;  // adds nothing to either sum
    sum += p;
    const uint16_t* value = v + static_cast<size_t>(j) * kDepth;
    for (int d = 0; d < kDepth; ++d) {
      out[d] += p * half[value[d]];
    }
  }
  for (double& value : out) {
    value = sum > 0.0 ? value / sum : 0.0;
  }
  return out;
}

// The spacing of the output type's values at `value`.
double OutputUlp(double value, bool bf16) {
  const double magnitude = std::fabs(value);
  const int floor_exponent = bf16 ? -126 : -14;  // smallest normal
  const int exponent = magnitude > 0.0
                           ? std::max(std::ilogb(magnitude), floor_exponent)
                           : floor_exponent;
  return std::ldexp(1.0, exponent - (bf16 ? 7 : 10));
}

// A query row: KV head and row within the head.
struct HeadRow {
  int head;
  int row;
};

// The rows of a case that are compared with the reference: every row of a
// small case; of a large one, all the tokens of the first, the middle and
// the last query head of the first, the middle and the last KV head.
std::vector<HeadRow> SampledRows(const HeadsCase& test_case) {
  const auto sample = [](int count) {
    std::vector<int> picked;
    for (int i = 0; i < count; ++i) {
      if (count <= 2 || i == 0 || i == count / 2 || i == count - 1) {
        picked.push_back(i);
      }
    }
    return picked;
  };
  std::vector<HeadRow> rows;
  for (const int head : sample(test_case.kv_heads)) {
    for (const int query_head : sample(test_case.query_heads)) {
      for (int token = 0; token < test_case.tokens; ++token) {
        rows.push_back({head, query_head * test_case.tokens + token});
      }
    }
  }
  return rows;
}

// Six rows per KV head of a long cache: the first and the last token of the
// first, a middle and the last query head (the six heads around them when
// there is one token).
std::vector<HeadRow> LongCacheRows(const HeadsCase& test_case) {
  std::vector<HeadRow> rows;
  for (int head = 0; head < test_case.kv_heads; ++head) {
    if (test_case.tokens == 1) {
      for (const int query_head : {0, 1, 3, 4, 6, 7}) {
        rows.push_back({head, query_head % test_case.query_heads});
      }
      continue;
    }
    for (const int query_head :
         {0, test_case.query_heads / 2 - 1, test_case.query_heads - 1}) {
      for (const int token : {0, test_case.tokens - 1}) {
        rows.push_back({head, query_head * test_case.tokens + token});
      }
    }
  }
  return rows;
}

// How `out` compares with the FP64 reference on `rows`. With the dual-half
// probabilities and exact expf of the default mode (`high_precision`) an
// output value may be off by half a unit of the output type (the rounding of
// the result) plus 1e-4 times the larger of 1 and the row's largest reference
// value. The single-half probabilities of the other mode are held to what
// RunCase holds the kernel to: 1.5e-3 (FP16) or 1e-2 (BF16) times that scale.
// Returns the largest error as a fraction of what is allowed.
double ExpectRowsMatchReference(const HeadsCase& test_case,
                                const HeadsData& data,
                                const std::vector<uint16_t>& out,
                                const std::vector<HeadRow>& rows,
                                bool high_precision) {
  struct RowResult {
    bool finite = true;
    int failures = 0;
    int worst_dim = 0;
    double worst_error = 0.0;
    double worst_allowed = 0.0;
    double worst_fraction = 0.0;
  };
  const int head_rows = test_case.query_heads * test_case.tokens;
  std::vector<RowResult> results(rows.size());
  ParallelFor(static_cast<int>(rows.size()), [&](int i) {
    const std::vector<double> expected =
        HeadsReference(test_case, data, rows[i].head, rows[i].row);
    double scale = 1.0;
    for (const double value : expected) {
      scale = std::max(scale, std::fabs(value));
    }
    RowResult& result = results[i];
    const uint16_t* bits =
        &out[(static_cast<size_t>(rows[i].head) * head_rows + rows[i].row) *
             kDepth];
    for (int d = 0; d < kDepth; ++d) {
      const double value =
          test_case.bf16 ? Bf16BitsToFloat(bits[d]) : HalfBitsToFloat(bits[d]);
      if (!std::isfinite(value)) {
        result.finite = false;
        continue;
      }
      const double error = std::fabs(value - expected[d]);
      const double allowed =
          high_precision
              ? 0.5 * OutputUlp(expected[d], test_case.bf16) + 1.0e-4 * scale
              : (test_case.bf16 ? 1.0e-2 : 1.5e-3) * scale;
      if (error > allowed) {
        ++result.failures;
      }
      if (error / allowed > result.worst_fraction) {
        result.worst_fraction = error / allowed;
        result.worst_error = error;
        result.worst_allowed = allowed;
        result.worst_dim = d;
      }
    }
  });
  double worst_fraction = 0.0;
  for (size_t i = 0; i < rows.size(); ++i) {
    const RowResult& result = results[i];
    EXPECT_TRUE(result.finite)
        << "head=" << rows[i].head << " row=" << rows[i].row;
    EXPECT_EQ(result.failures, 0)
        << "head=" << rows[i].head << " row=" << rows[i].row
        << " worst dim=" << result.worst_dim << " error=" << result.worst_error
        << " allowed=" << result.worst_allowed;
    worst_fraction = std::max(worst_fraction, result.worst_fraction);
  }
  return worst_fraction;
}

void PrintReferenceError(const HeadsCase& test_case, bool high_precision,
                         double worst_fraction) {
  std::printf(
      "[heads reference] high_precision=%d %s: worst error %.3f of "
      "the allowed\n",
      high_precision ? 1 : 0, Describe(test_case).c_str(), worst_fraction);
}

// Launches the case in a precision mode and compares the sampled rows with
// the reference.
void RunHeadsReferenceCase(const HeadsCase& test_case, bool high_precision) {
  const ScopedHighPrecision precision(high_precision ? 1 : 0);
  SCOPED_TRACE(::testing::Message() << "high_precision=" << high_precision
                                    << " " << Describe(test_case));
  ASSERT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(
      test_case.kv_heads, test_case.query_heads * test_case.tokens,
      test_case.tokens,
      test_case.mask_kind == MaskKind::kPerToken ||
              test_case.mask_kind == MaskKind::kTailOnly
          ? test_case.tokens
          : 1,
      kDepth));
  const HeadsData data = MakeHeadsData(test_case);
  const HeadsDevice device = UploadHeads(data);
  std::vector<uint16_t> out;
  RunHeads(LaunchOf(test_case, data, device), &out);
  if (::testing::Test::HasFatalFailure()) return;
  PrintReferenceError(
      test_case, high_precision,
      ExpectRowsMatchReference(test_case, data, out, SampledRows(test_case),
                               high_precision));
}

TEST(GlobalAttentionTest, HeadsRejectsInvalidArguments) {
  // Two KV heads of eight query heads: one to seven tokens, a mask row per
  // token or one for all; other head counts; one KV head.
  for (int tokens = 1; tokens <= 7; ++tokens) {
    EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 8 * tokens, tokens,
                                                         tokens, 512));
    EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 8 * tokens, tokens,
                                                         1, 512));
  }
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(1, 8, 1, 1, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(8, 112, 7, 7, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(4, 3, 3, 3, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(1, 16, 16, 16, 512));
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsSupports(1, 80, 5, 5, 512));
  // Depth, counts that are not positive, rows that are not whole tokens,
  // query heads that are not a power of two up to 16, other mask rows.
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 40, 5, 5, 256));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(0, 40, 5, 5, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(-1, 40, 5, 5, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 0, 5, 5, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 40, 0, 1, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 40, 6, 6, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 30, 5, 5, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 160, 5, 5, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 40, 5, 2, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 40, 5, 40, 512));
  EXPECT_FALSE(LiteRtNvidiaGlobalAttentionHeadsSupports(2, 40, 5, 0, 512));

  // The workspace: none for shapes the launch does not take; the token
  // launch's for tokens that fill their row tiles (a plan built for that
  // launch runs this one in its workspace) and for the padded tiles of those
  // that do not; the same for any number of KV heads.
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(2, 40, 5, 5, 0, 512),
            0u);
  EXPECT_EQ(
      LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(2, 40, 6, 6, 1024, 512),
      0u);
  EXPECT_EQ(
      LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(2, 40, 5, 5, 1024, 256),
      0u);
  for (const int seq : {60, 1000, 32768, 262144}) {
    for (const int mask_rows : {1, 4}) {
      EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
                    2, 32, 4, mask_rows, seq, 512),
                LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
                    32, 4, mask_rows, seq, 512))
          << "seq=" << seq << " mask_rows=" << mask_rows;
    }
    EXPECT_EQ(
        LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(2, 40, 5, 1, seq, 512),
        LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(48, 6, 1, seq, 512))
        << "seq=" << seq;
    EXPECT_EQ(
        LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(2, 8, 1, 1, seq, 512),
        LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(16, 2, 1, seq, 512))
        << "seq=" << seq;
    EXPECT_EQ(
        LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(8, 40, 5, 5, seq, 512),
        LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(1, 40, 5, 5, seq, 512))
        << "seq=" << seq;
  }

  uint16_t sentinel = 0;
  bool mask = true;
  const auto launch = [&](const void* q, const void* k, const void* v,
                          const void* out, const void* workspace, int mask_rows,
                          int tokens, int kv_heads, int rows, int seq,
                          int depth) {
    return LiteRtNvidiaLaunchGlobalAttentionHeads(
        q, /*q_bf16=*/false, k, v, &mask, mask_rows, tokens, kv_heads, rows,
        seq, depth, -1.0e4f, const_cast<void*>(out),
        const_cast<void*>(workspace), /*stream=*/nullptr);
  };
  const void* buffer = &sentinel;
  EXPECT_NE(
      launch(nullptr, buffer, buffer, buffer, buffer, 5, 5, 2, 40, 64, 512),
      cudaSuccess);
  EXPECT_NE(
      launch(buffer, nullptr, buffer, buffer, buffer, 5, 5, 2, 40, 64, 512),
      cudaSuccess);
  EXPECT_NE(
      launch(buffer, buffer, nullptr, buffer, buffer, 5, 5, 2, 40, 64, 512),
      cudaSuccess);
  EXPECT_NE(
      launch(buffer, buffer, buffer, nullptr, buffer, 5, 5, 2, 40, 64, 512),
      cudaSuccess);
  EXPECT_NE(
      launch(buffer, buffer, buffer, buffer, nullptr, 5, 5, 2, 40, 64, 512),
      cudaSuccess);
  EXPECT_NE(
      launch(buffer, buffer, buffer, buffer, buffer, 5, 5, 2, 41, 64, 512),
      cudaSuccess);
  EXPECT_NE(
      launch(buffer, buffer, buffer, buffer, buffer, 2, 5, 2, 40, 64, 512),
      cudaSuccess);
  EXPECT_NE(
      launch(buffer, buffer, buffer, buffer, buffer, 5, 5, 0, 40, 64, 512),
      cudaSuccess);
  EXPECT_NE(launch(buffer, buffer, buffer, buffer, buffer, 5, 5, 2, 40, 0, 512),
            cudaSuccess);
  EXPECT_NE(
      launch(buffer, buffer, buffer, buffer, buffer, 5, 5, 2, 40, 64, 256),
      cudaSuccess);
}

TEST(GlobalAttentionTest, HeadsTokensMatchReference) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // One to seven tokens of 1, 2, 4, 8 and 16 query heads, each pair once,
  // over 1, 2, 4 and 8 KV heads and caches of whole and partial key tiles,
  // with FP16 and BF16 queries in both precision modes. The masks in turn: a
  // causal row per token at the end of the cache, holes, a token that sees
  // nothing, a short visible prefix (the rest of the cache masked), one row
  // for all the tokens, and none.
  constexpr int kKvHeads[] = {1, 2, 4, 8};
  constexpr int kSeqs[] = {1024, 1000, 4096, 4100};
  constexpr float kFills[] = {-1.0e4f, -45824.0f, -INFINITY};
  int index = 0;
  for (const int query_heads : {1, 2, 4, 8, 16}) {
    for (int tokens = 1; tokens <= 7; ++tokens, ++index) {
      const int kv_heads = kKvHeads[index % 4];
      const int seq = kSeqs[(index / 4 + index) % 4];
      const float fill = kFills[(index / 6 + index) % 3];
      const bool bf16 = (index / 2) % 2 == 0;
      HeadsCase test_case = {kv_heads, query_heads,         tokens, seq, 0, 0,
                             -1,       MaskKind::kPerToken, fill,   bf16};
      switch (index % 6) {
        case 0:  // causal, at the end of the cache
          test_case.position = seq - tokens - 3;
          break;
        case 1:  // holes
          test_case.position = seq / 2 + 17;
          test_case.hole = 7;
          break;
        case 2:  // a token that sees nothing
          test_case.position = seq / 3;
          test_case.hidden_token = (index / 6) % tokens;
          break;
        case 3:  // a short visible prefix
          test_case.position = seq / 16;
          break;
        case 4:  // one mask row for every token
          test_case.position = seq - 70;
          test_case.hole = 5;
          test_case.mask_kind = MaskKind::kShared;
          break;
        default:  // no mask
          test_case.mask_kind = MaskKind::kNone;
          break;
      }
      RunHeadsReferenceCase(test_case,
                            /*high_precision=*/(index / 3) % 2 == 0);
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
  // The verify step and the decode step of two KV heads of eight query heads
  // over 64k keys: five tokens and one, at the end of the cache and with a
  // short visible prefix, in both precision modes.
  for (const int tokens : {5, 1}) {
    for (const int high_precision : {1, 0}) {
      const ScopedHighPrecision precision(high_precision);
      SCOPED_TRACE(::testing::Message() << "high_precision=" << high_precision);
      const HeadsCase test_case = {
          2,
          8,
          tokens,
          65536,
          high_precision != 0 ? 65536 - tokens - 3 : 65536 / 16,
          high_precision != 0 ? 0 : 9,
          -1,
          MaskKind::kPerToken,
          -45824.0f,
          /*bf16=*/high_precision != 0};
      SCOPED_TRACE(Describe(test_case));
      const HeadsData data = MakeHeadsData(test_case);
      const HeadsDevice device = UploadHeads(data);
      std::vector<uint16_t> out;
      RunHeads(LaunchOf(test_case, data, device), &out);
      if (::testing::Test::HasFatalFailure()) return;
      PrintReferenceError(test_case, high_precision != 0,
                          ExpectRowsMatchReference(test_case, data, out,
                                                   LongCacheRows(test_case),
                                                   high_precision != 0));
    }
  }
}

TEST(GlobalAttentionTest, HeadsTokensLongCache262144) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // Two KV heads of eight query heads over 256k keys (1 GiB of keys and
  // values): the five tokens of a verify step and the one of a decode step,
  // at the end of the cache and with a short visible prefix. Six rows of
  // each head are compared with the reference.
  constexpr int kSeq = 262144;
  HeadsCase test_case = {2,         8,
                         5,         kSeq,
                         kSeq - 8,  0,
                         -1,        MaskKind::kPerToken,
                         -45824.0f, /*bf16=*/true};
  HeadsData data = MakeHeadsData(test_case);
  HeadsDevice device = UploadHeads(data);
  if (::testing::Test::HasFailure()) return;
  for (const int tokens : {5, 1}) {
    for (const bool masked_tail : {false, true}) {
      test_case.tokens = tokens;
      test_case.position = masked_tail ? kSeq / 16 : kSeq - tokens - 3;
      SCOPED_TRACE(Describe(test_case));
      // The same caches under other queries and another mask.
      MakeHeadsQueries(test_case, 97u * tokens + (masked_tail ? 5u : 3u),
                       &data);
      MakeHeadsMask(test_case, &data);
      device.q = Upload(data.q);
      device.mask = Upload(data.mask);
      std::vector<uint16_t> out;
      RunHeads(LaunchOf(test_case, data, device), &out);
      if (::testing::Test::HasFatalFailure()) return;
      PrintReferenceError(test_case, /*high_precision=*/true,
                          ExpectRowsMatchReference(test_case, data, out,
                                                   LongCacheRows(test_case),
                                                   /*high_precision=*/true));
    }
  }
}

TEST(GlobalAttentionTest, HeadBatchMatchesPerHeadLaunchesBitForBit) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // The KV heads in one launch and in a launch each, which take the same
  // splits: the same bits, with one split (a short cache) and with several,
  // for tokens that fill their row tiles and tokens that do not.
  const HeadsCase cases[] = {
      {2, 8, 5, 60, 40, 0, -1, MaskKind::kPerToken, -1.0e4f, true},
      {2, 8, 5, 3000, 1500, 7, -1, MaskKind::kPerToken, -1.0e4f, true},
      {2, 8, 5, 40000, 39990, 0, -1, MaskKind::kPerToken, -45824.0f, true},
      {2, 8, 1, 40000, 39990, 0, -1, MaskKind::kPerToken, -45824.0f, true},
      {2, 8, 4, 9216, 8126, 0, -1, MaskKind::kPerToken, -1.0e4f, false},
      {4, 8, 7, 9216, 8121, 5, 3, MaskKind::kPerToken, -1.0e4f, true},
      {8, 4, 3, 3000, 2900, 0, -1, MaskKind::kShared, -INFINITY, false},
      {3, 16, 2, 20000, 0, 0, -1, MaskKind::kNone, -1.0e4f, true},
  };
  for (const int high_precision : {1, 0}) {
    const ScopedHighPrecision precision(high_precision);
    for (const HeadsCase& test_case : cases) {
      SCOPED_TRACE(::testing::Message() << "high_precision=" << high_precision
                                        << " " << Describe(test_case));
      const HeadsData data = MakeHeadsData(test_case);
      const HeadsDevice device = UploadHeads(data);
      std::vector<uint16_t> batched;
      std::vector<uint16_t> per_head;
      {
        const ScopedHeadBatch batch(1);
        RunHeads(LaunchOf(test_case, data, device), &batched);
      }
      {
        const ScopedHeadBatch batch(0);
        RunHeads(LaunchOf(test_case, data, device), &per_head);
      }
      if (::testing::Test::HasFatalFailure()) return;
      EXPECT_EQ(std::count(batched.begin(), batched.end(),
                           static_cast<uint16_t>(0xffff)),
                0)
          << "a row was not written";
      EXPECT_TRUE(batched == per_head);
    }
  }
}

TEST(GlobalAttentionTest, OddTokenTilesMatchTheirOwnLaunchesBitForBit) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // Tokens that leave the last row tile partly filled: every row tile of a
  // KV head has the bits of a launch of its tokens alone (one KV head, the
  // tile's tokens of every query head and their mask rows), when both take
  // the same splits. The pad rows of a launch leave the real ones alone.
  struct OddCase {
    int kv_heads;
    int query_heads;
    int seq;
    int position;
    int hole;
    int hidden_token;
    MaskKind mask_kind;
    float fill;
    bool bf16;
    int splits;
  };
  const OddCase cases[] = {
      {1, 8, 3000, 1500, 0, -1, MaskKind::kPerToken, -1.0e4f, true, 1},
      {2, 8, 3000, 2990, 7, -1, MaskKind::kPerToken, -1.0e4f, true, 4},
      {2, 8, 9216, 8125, 0, -1, MaskKind::kPerToken, -45824.0f, true, 9},
      {2, 8, 40000, 39990, 0, 0, MaskKind::kPerToken, -1.0e4f, false, 20},
      {1, 4, 3000, 250, 9, -1, MaskKind::kShared, -INFINITY, false, 5},
      {3, 2, 3000, 2970, 0, -1, MaskKind::kNone, -1.0e4f, true, 3},
  };
  for (const OddCase& odd : cases) {
    for (const int tokens : {1, 3, 5, 7}) {
      for (const int high_precision : {1, 0}) {
        const ScopedHighPrecision precision(high_precision);
        const ScopedSplits splits(odd.splits);
        const HeadsCase test_case = {
            odd.kv_heads, odd.query_heads, tokens,           odd.seq,
            odd.position, odd.hole,        odd.hidden_token, odd.mask_kind,
            odd.fill,     odd.bf16};
        SCOPED_TRACE(::testing::Message()
                     << "high_precision=" << high_precision
                     << " splits=" << odd.splits << " " << Describe(test_case));
        const int rows = odd.query_heads * tokens;
        const int chunk = 16 / odd.query_heads;
        const HeadsData data = MakeHeadsData(test_case);
        const HeadsDevice device = UploadHeads(data);
        // Both launches take the splits asked for.
        ASSERT_EQ(LiteRtNvidiaGlobalAttentionHeadsSplits(
                      odd.kv_heads, rows, tokens, odd.seq, odd.bf16),
                  odd.splits);
        std::vector<uint16_t> out;
        RunHeads(LaunchOf(test_case, data, device), &out);
        if (::testing::Test::HasFatalFailure()) return;
        EXPECT_EQ(
            std::count(out.begin(), out.end(), static_cast<uint16_t>(0xffff)),
            0)
            << "a row was not written";
        for (int head = 0; head < odd.kv_heads; ++head) {
          for (int first = 0; first < tokens; first += chunk) {
            const int tile_tokens = std::min(chunk, tokens - first);
            const int tile_rows = odd.query_heads * tile_tokens;
            ASSERT_EQ(LiteRtNvidiaGlobalAttentionHeadsSplits(
                          1, tile_rows, tile_tokens, odd.seq, odd.bf16),
                      odd.splits);
            // The tile's rows of this KV head, and where they are in `out`.
            std::vector<uint16_t> tile_q(static_cast<size_t>(tile_rows) *
                                         kDepth);
            std::vector<size_t> source(tile_rows);
            for (int r = 0; r < tile_rows; ++r) {
              source[r] = static_cast<size_t>(head) * rows +
                          (r / tile_tokens) * tokens + first + r % tile_tokens;
              std::copy_n(data.q.begin() + source[r] * kDepth, kDepth,
                          tile_q.begin() + static_cast<size_t>(r) * kDepth);
            }
            const bool per_token = odd.mask_kind == MaskKind::kPerToken;
            auto tile_q_device = Upload(tile_q);
            const size_t cache_bytes =
                static_cast<size_t>(head) * odd.seq * kDepth * sizeof(uint16_t);
            const HeadsLaunch tile_launch = {
                tile_q_device.get(),
                static_cast<const char*>(device.k.get()) + cache_bytes,
                static_cast<const char*>(device.v.get()) + cache_bytes,
                device.mask == nullptr
                    ? nullptr
                    : static_cast<const char*>(device.mask.get()) +
                          (per_token ? static_cast<size_t>(first) * odd.seq
                                     : 0),
                per_token ? tile_tokens : 1,
                tile_tokens,
                /*kv_heads=*/1,
                tile_rows,
                odd.seq,
                odd.fill,
                odd.bf16};
            std::vector<uint16_t> tile_out;
            RunHeads(tile_launch, &tile_out);
            if (::testing::Test::HasFatalFailure()) return;
            for (int r = 0; r < tile_rows; ++r) {
              EXPECT_EQ(std::memcmp(&out[source[r] * kDepth],
                                    &tile_out[static_cast<size_t>(r) * kDepth],
                                    kDepth * sizeof(uint16_t)),
                        0)
                  << "head=" << head << " first token=" << first
                  << " row=" << r;
            }
          }
        }
      }
    }
  }
}

TEST(GlobalAttentionTest, WideOffMatchesLegacyTokensLaunchBitForBit) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // With the wide blocks off, tokens that fill their row tiles run as the
  // token launch of each KV head, in the token launch's workspace.
  for (const int head_batch : {0, 1}) {
    const ScopedWide wide(0);
    const ScopedHeadBatch batch(head_batch);
    for (const int tokens : {2, 4, 6}) {
      for (const int seq : {60, 3000, 40000}) {
        for (const bool bf16 : {true, false}) {
          const HeadsCase test_case = {
              2,
              8,
              tokens,
              seq,
              seq - tokens - 3,
              seq == 3000 ? 7 : 0,
              tokens == 4 && seq == 3000 ? 1 : -1,
              seq == 60 ? MaskKind::kShared : MaskKind::kPerToken,
              -1.0e4f,
              bf16};
          SCOPED_TRACE(::testing::Message() << "head_batch=" << head_batch
                                            << " " << Describe(test_case));
          const int rows = 8 * tokens;
          EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsSplits(2, rows, tokens, seq,
                                                           bf16),
                    0);
          const HeadsData data = MakeHeadsData(test_case);
          const HeadsDevice device = UploadHeads(data);
          std::vector<uint16_t> out;
          RunHeads(LaunchOf(test_case, data, device), &out);
          if (::testing::Test::HasFatalFailure()) return;
          const size_t head_bytes =
              static_cast<size_t>(rows) * kDepth * sizeof(uint16_t);
          const size_t cache_bytes =
              static_cast<size_t>(seq) * kDepth * sizeof(uint16_t);
          auto out_device = AllocateCuda(head_bytes);
          auto workspace =
              AllocateCuda(LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
                  rows, tokens, data.mask_rows, seq, kDepth));
          ASSERT_NE(out_device, nullptr);
          ASSERT_NE(workspace, nullptr);
          for (int head = 0; head < 2; ++head) {
            ASSERT_EQ(cudaMemset(out_device.get(), 0xff, head_bytes),
                      cudaSuccess);
            ASSERT_EQ(
                LiteRtNvidiaLaunchGlobalAttentionTokens(
                    static_cast<const char*>(device.q.get()) +
                        head * head_bytes,
                    bf16,
                    static_cast<const char*>(device.k.get()) +
                        head * cache_bytes,
                    static_cast<const char*>(device.v.get()) +
                        head * cache_bytes,
                    static_cast<const bool*>(device.mask.get()), data.mask_rows,
                    tokens, rows, seq, kDepth, test_case.fill, out_device.get(),
                    workspace.get(), /*stream=*/nullptr),
                cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<uint16_t> legacy(head_bytes / sizeof(uint16_t));
            ASSERT_EQ(cudaMemcpy(legacy.data(), out_device.get(), head_bytes,
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(
                std::memcmp(&out[static_cast<size_t>(head) * rows * kDepth],
                            legacy.data(), head_bytes),
                0)
                << "head=" << head;
          }
        }
      }
    }
  }
}

TEST(GlobalAttentionTest, WideMatchesLegacyBitForBitAtEqualSplits) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // The wide blocks do the token launch's sums: asked for the splits that
  // launch takes on this device (two blocks per multiprocessor, at most 336
  // and at most a key tile each), the launch of one KV head has its bits, in
  // both precision modes. The short cache has fewer key tiles than the
  // device has such blocks (a split per key tile), the long one more.
  int device_id = 0;
  int multiprocessors = 0;
  ASSERT_EQ(cudaGetDevice(&device_id), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&multiprocessors,
                                   cudaDevAttrMultiProcessorCount, device_id),
            cudaSuccess);
  for (const int high_precision : {1, 0}) {
    const ScopedHighPrecision precision(high_precision);
    for (const int tokens : {2, 4, 6}) {
      for (const int seq : {1000, 65536}) {
        for (const bool bf16 : {true, false}) {
          const HeadsCase test_case = {
              1,
              8,
              tokens,
              seq,
              seq - tokens - 3,
              seq == 1000 ? 7 : 0,
              -1,
              tokens == 4 ? MaskKind::kShared : MaskKind::kPerToken,
              -1.0e4f,
              bf16};
          SCOPED_TRACE(::testing::Message()
                       << "high_precision=" << high_precision << " "
                       << Describe(test_case));
          const int rows = 8 * tokens;
          const int tiles = (seq + 63) / 64;
          const int legacy_splits = std::min({2 * multiprocessors, 336, tiles});
          if (seq == 1000) {
            ASSERT_EQ(legacy_splits, tiles);
          } else {
            ASSERT_LT(legacy_splits, tiles);
          }
          const HeadsData data = MakeHeadsData(test_case);
          const HeadsDevice device = UploadHeads(data);
          std::vector<uint16_t> wide_out;
          {
            const ScopedWide wide(1);
            const ScopedSplits splits(legacy_splits);
            ASSERT_EQ(LiteRtNvidiaGlobalAttentionHeadsSplits(1, rows, tokens,
                                                             seq, bf16),
                      legacy_splits);
            RunHeads(LaunchOf(test_case, data, device), &wide_out);
          }
          if (::testing::Test::HasFatalFailure()) return;
          const size_t out_bytes = data.q.size() * sizeof(uint16_t);
          auto out_device = AllocateCuda(out_bytes);
          auto workspace =
              AllocateCuda(LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
                  rows, tokens, data.mask_rows, seq, kDepth));
          ASSERT_NE(out_device, nullptr);
          ASSERT_NE(workspace, nullptr);
          ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
          ASSERT_EQ(LiteRtNvidiaLaunchGlobalAttentionTokens(
                        device.q.get(), bf16, device.k.get(), device.v.get(),
                        static_cast<const bool*>(device.mask.get()),
                        data.mask_rows, tokens, rows, seq, kDepth,
                        test_case.fill, out_device.get(), workspace.get(),
                        /*stream=*/nullptr),
                    cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          std::vector<uint16_t> legacy_out(data.q.size());
          ASSERT_EQ(cudaMemcpy(legacy_out.data(), out_device.get(), out_bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(wide_out.size(), legacy_out.size());
          for (size_t i = 0; i < wide_out.size(); ++i) {
            if (wide_out[i] != legacy_out[i]) {
              ADD_FAILURE()
                  << "splits=" << legacy_splits << ": row " << i / kDepth
                  << " dim " << i % kDepth << " is " << wide_out[i]
                  << ", the token launch's " << legacy_out[i];
              break;
            }
          }
        }
      }
    }
  }
}

// The kernel launches a capture of the launch records, and of those the ones
// with the wide blocks' shared memory and their grids' KV heads.
struct CapturedLaunches {
  int kernels = 0;
  int wide = 0;
  unsigned int wide_heads = 0;
};

void CountLaunches(cudaGraph_t graph, CapturedLaunches* launches) {
  size_t node_count = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &node_count), cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(node_count);
  ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &node_count), cudaSuccess);
  for (const cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
    if (type != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeParams params;
    ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &params), cudaSuccess);
    ++launches->kernels;
    if (params.sharedMemBytes ==
        static_cast<unsigned int>(kThreeTileSharedBytes)) {
      ++launches->wide;
      launches->wide_heads += params.gridDim.z;
    }
  }
}

TEST(GlobalAttentionTest, HeadsTokensGraphCaptureReplay) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // An engine's step is recorded into a CUDA graph, and the launch recorded
  // may be the first to ask the device for the wide blocks. The capture must
  // come through and hold one launch of the wide blocks for the KV heads,
  // and the graph's replays must give the bits of a launch outside any
  // capture over what the buffers hold then: the keys, the values and the
  // mask are rewritten in place between the replays, as a model's caches and
  // mask are between steps.
  for (const int tokens : {5, 1}) {
    for (const bool bf16 : {true, false}) {
      const int high_precision = bf16 ? 1 : 0;
      const ScopedHighPrecision precision(high_precision);
      HeadsCase test_case = {
          2, 8, tokens, 3000, 2500, 9, -1, MaskKind::kPerToken, -1.0e4f, bf16};
      SCOPED_TRACE(::testing::Message() << "high_precision=" << high_precision
                                        << " " << Describe(test_case));
      const HeadsData first = MakeHeadsData(test_case);
      // Other keys and values, and a mask that ends at another key tile.
      HeadsData second = first;
      FillRandomHalf(12345u, 0.5f, &second.k);
      FillRandomHalf(54321u, 4.0f, &second.v);
      test_case.position = 1203;
      test_case.hole = 0;
      MakeHeadsMask(test_case, &second);
      const HeadsDevice device = UploadHeads(first);
      const HeadsLaunch launch = LaunchOf(test_case, first, device);
      const size_t out_bytes = first.q.size() * sizeof(uint16_t);
      auto out_device = AllocateCuda(out_bytes);
      auto workspace =
          AllocateCuda(LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
              launch.kv_heads, launch.rows, launch.tokens, launch.mask_rows,
              launch.seq, kDepth));
      ASSERT_NE(out_device, nullptr);
      ASSERT_NE(workspace, nullptr);
      const auto write = [&](const HeadsData& data) {
        ASSERT_EQ(cudaMemcpy(device.k.get(), data.k.data(),
                             data.k.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device.v.get(), data.v.data(),
                             data.v.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device.mask.get(), data.mask.data(),
                             data.mask.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
      };
      const auto read = [&](std::vector<uint16_t>* out) {
        out->resize(first.q.size());
        ASSERT_EQ(cudaMemcpy(out->data(), out_device.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
      };

      // The scope has the launch inside the capture ask the device.
      const ScopedWide wide(1);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      const cudaError_t captured_launch =
          LaunchHeads(launch, out_device.get(), workspace.get(), stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(captured_launch, cudaSuccess);
      ASSERT_NE(graph, nullptr);
      CapturedLaunches launches;
      CountLaunches(graph, &launches);
      if (::testing::Test::HasFatalFailure()) return;
      EXPECT_EQ(launches.wide, 1);
      EXPECT_EQ(launches.wide_heads, 2u);
      // The mask's summary, the blocks, and the merge of their splits.
      EXPECT_EQ(launches.kernels, 3);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
      std::vector<uint16_t> replayed[2];
      std::vector<uint16_t> direct[2];
      for (int step = 0; step < 2; ++step) {
        write(step == 0 ? first : second);
        if (::testing::Test::HasFatalFailure()) return;
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        read(&replayed[step]);
        if (::testing::Test::HasFatalFailure()) return;
        ASSERT_EQ(
            LaunchHeads(launch, out_device.get(), workspace.get(), stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        read(&direct[step]);
        if (::testing::Test::HasFatalFailure()) return;
        EXPECT_EQ(std::count(replayed[step].begin(), replayed[step].end(),
                             static_cast<uint16_t>(0xffff)),
                  0)
            << "step=" << step << ": a row was not written";
        EXPECT_TRUE(replayed[step] == direct[step]) << "step=" << step;
      }
      EXPECT_FALSE(replayed[0] == replayed[1]);
      // The replay over the second step's buffers is the reference's.
      PrintReferenceError(test_case, high_precision != 0,
                          ExpectRowsMatchReference(
                              test_case, second, replayed[1],
                              SampledRows(test_case), high_precision != 0));
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

TEST(GlobalAttentionTest, NonMultipleOf16CacheLengthsMatchReference) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // Cache lengths that are not multiples of 16 (including odd lengths across
  // 16-key and 64-key tile boundaries) across every kernel path
  // PlanAttentionRows can choose:
  //   1) LiteRtNvidiaLaunchGlobalAttention (16-row decode & >=128-row tiled),
  //   2) LiteRtNvidiaLaunchGlobalAttentionTokens (whole-tile grouped forms),
  //   3) LiteRtNvidiaLaunchGlobalAttentionHeads (all grouped token counts <=16,
  //      with wide blocks, head-batch on/off, and tail-only visibility).
  const Case base_cases[] = {
      {16, 1, 1, 0, 0, -1, -1.0e4f, false},
      {16, 1, 5, 4, 0, -1, -1.0e4f, true},
      {16, 2, 15, 13, 0, -1, -INFINITY, false},
      {16, 4, 17, 13, 0, -1, -1.0e4f, true},
      {16, 8, 63, 55, 0, -1, -45824.0f, false},
      {16, 16, 65, 49, 7, -1, -1.0e4f, true},
      {16, 1, 513, 512, 0, -1, -1.0e4f, true},
      {16, 4, 517, 513, 5, -1, -INFINITY, false},
      {16, 8, 1029, 1021, 0, 3, -1.0e4f, true},
      {16, 16, 4101, 4085, 9, -1, -45824.0f, false},
      {32, 4, 517, 513, 0, -1, -1.0e4f, true},
      {128, 64, 517, 453, 0, -1, -1.0e4f, false},
      {128, 128, 1029, 901, 7, -1, -INFINITY, true},
  };
  for (const Case& c : base_cases) {
    RunCase(c);
  }

  // Whole-tile grouped token launches (PlanAttentionRows shared_tokens path).
  const TokenCase token_cases[] = {
      {16, 1, 17, 16, 0, -1, false, -1.0e4f, true},
      {16, 3, 517, 514, 0, -1, false, -1.0e4f, false},
      {8, 2, 63, 61, 0, -1, false, -1.0e4f, true},
      {8, 4, 65, 61, 7, -1, false, -INFINITY, false},
      {8, 6, 513, 507, 0, -1, false, -1.0e4f, true},
      {8, 8, 1029, 1021, 5, -1, true, -45824.0f, false},
      {4, 4, 131, 127, 0, -1, false, -1.0e4f, true},
      {4, 12, 517, 505, 0, 5, false, -1.0e4f, false},
      {2, 8, 517, 509, 0, -1, false, -INFINITY, true},
      {2, 16, 1029, 1013, 0, -1, false, -1.0e4f, true},
      {1, 16, 4101, 4085, 7, -1, true, -1.0e4f, false},
  };
  for (const TokenCase& c : token_cases) {
    RunTokenCase(c);
  }

  // Grouped multi-KV-head launches (PlanAttentionRows default fused path),
  // covering tokens up to 16, partial and whole row tiles, odd cache lengths,
  // and tail-only masks that make only the trailing partial keys visible.
  const HeadsCase heads_cases[] = {
      {1, 8, 1, 1, 0, 0, -1, MaskKind::kTailOnly, -1.0e4f, true},
      {2, 8, 3, 5, 2, 0, -1, MaskKind::kTailOnly, -1.0e4f, false},
      {2, 8, 5, 15, 10, 0, -1, MaskKind::kPerToken, -1.0e4f, true},
      {2, 8, 5, 17, 12, 0, -1, MaskKind::kTailOnly, -INFINITY, true},
      {2, 8, 7, 63, 56, 0, -1, MaskKind::kTailOnly, -1.0e4f, false},
      {2, 8, 9, 65, 56, 5, -1, MaskKind::kPerToken, -45824.0f, true},
      {2, 8, 15, 513, 498, 0, -1, MaskKind::kTailOnly, -1.0e4f, true},
      {2, 8, 16, 517, 501, 0, -1, MaskKind::kTailOnly, -1.0e4f, false},
      {4, 4, 3, 131, 128, 0, -1, MaskKind::kTailOnly, -1.0e4f, true},
      {4, 4, 5, 517, 512, 0, -1, MaskKind::kTailOnly, -INFINITY, false},
      {4, 4, 13, 1025, 1012, 7, -1, MaskKind::kPerToken, -1.0e4f, true},
      {2, 2, 5, 517, 512, 0, -1, MaskKind::kTailOnly, -1.0e4f, true},
      {2, 2, 11, 1029, 1018, 0, -1, MaskKind::kShared, -1.0e4f, false},
      {2, 2, 15, 4097, 4082, 0, -1, MaskKind::kTailOnly, -45824.0f, true},
      {1, 16, 3, 517, 514, 0, -1, MaskKind::kTailOnly, -1.0e4f, true},
      {1, 16, 5, 4101, 4096, 0, -1, MaskKind::kNone, -1.0e4f, false},
      {2, 1, 13, 517, 504, 0, -1, MaskKind::kTailOnly, -1.0e4f, true},
  };
  for (const HeadsCase& c : heads_cases) {
    RunHeadsReferenceCase(c, /*high_precision=*/true);
    if (::testing::Test::HasFatalFailure()) return;
  }
  // Low-precision mode and head-batch off parity on odd tail-only caches.
  RunHeadsReferenceCase({2, 8, 5, 517, 512, 0, -1, MaskKind::kTailOnly,
                         -1.0e4f, true},
                        /*high_precision=*/false);
  RunHeadsReferenceCase({2, 8, 12, 1029, 1017, 0, -1, MaskKind::kTailOnly,
                         -1.0e4f, false},
                        /*high_precision=*/false);
  {
    const HeadsCase odd_batch = {2,         8,
                                 5,         517,
                                 512,       0,
                                 -1,        MaskKind::kTailOnly,
                                 -1.0e4f,   true};
    const HeadsData data = MakeHeadsData(odd_batch);
    const HeadsDevice device = UploadHeads(data);
    std::vector<uint16_t> batched;
    std::vector<uint16_t> per_head;
    {
      const ScopedHeadBatch batch(1);
      RunHeads(LaunchOf(odd_batch, data, device), &batched);
    }
    {
      const ScopedHeadBatch batch(0);
      RunHeads(LaunchOf(odd_batch, data, device), &per_head);
    }
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(batched, per_head);
  }
}

TEST(GlobalAttentionTest, SwitchesRestoreEnvironmentDefault) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  // Every switch is on unless the environment says otherwise (the tests run
  // without the variables): an override stands until -1 restores that.
  constexpr int kSeq = 9216;  // 144 key tiles
  const auto splits = [&](int tokens) {
    return LiteRtNvidiaGlobalAttentionHeadsSplits(2, 8 * tokens, tokens, kSeq,
                                                  /*q_bf16=*/true);
  };
  // The wide blocks: off for tokens the token launch takes, never for others.
  const int automatic = splits(4);
  EXPECT_GT(automatic, 0);
  EXPECT_LE(2 * automatic, 144);
  EXPECT_GT(splits(5), 0);
  LiteRtNvidiaSetGlobalAttentionWide(0);
  EXPECT_EQ(splits(4), 0);
  EXPECT_GT(splits(5), 0);
  LiteRtNvidiaSetGlobalAttentionWide(1);
  EXPECT_EQ(splits(4), automatic);
  LiteRtNvidiaSetGlobalAttentionWide(0);
  LiteRtNvidiaSetGlobalAttentionWide(-1);
  EXPECT_EQ(splits(4), automatic);

  // The split count: what is asked for within what the workspace holds for
  // the two heads (144 key tiles: 72 splits each), the launch's own again
  // with 0 and with -1.
  LiteRtNvidiaSetGlobalAttentionSplits(3);
  EXPECT_EQ(splits(4), 3);
  EXPECT_EQ(splits(5), 3);
  LiteRtNvidiaSetGlobalAttentionSplits(100000);
  EXPECT_EQ(splits(4), 72);
  // Seven tokens are four row tiles, two blocks of three: 36 splits each.
  EXPECT_EQ(splits(7), 36);
  LiteRtNvidiaSetGlobalAttentionSplits(0);
  EXPECT_EQ(splits(4), automatic);
  LiteRtNvidiaSetGlobalAttentionSplits(3);
  LiteRtNvidiaSetGlobalAttentionSplits(-1);
  EXPECT_EQ(splits(4), automatic);

  // The heads' launch: one launch of the wide blocks for the two heads, or
  // one each, as a capture records them.
  const HeadsCase test_case = {
      2, 8, 5, kSeq, 9000, 0, -1, MaskKind::kPerToken, -1.0e4f, true};
  const HeadsData data = MakeHeadsData(test_case);
  const HeadsDevice device = UploadHeads(data);
  const HeadsLaunch launch = LaunchOf(test_case, data, device);
  auto out_device = AllocateCuda(data.q.size() * sizeof(uint16_t));
  auto workspace = AllocateCuda(LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
      launch.kv_heads, launch.rows, launch.tokens, launch.mask_rows, launch.seq,
      kDepth));
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  const auto capture = [&](CapturedLaunches* launches) {
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    const cudaError_t status =
        LaunchHeads(launch, out_device.get(), workspace.get(), stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    ASSERT_NE(graph, nullptr);
    CountLaunches(graph, launches);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  };
  for (const int head_batch : {-1, 0, 1, 0, -1}) {
    SCOPED_TRACE(::testing::Message() << "head_batch=" << head_batch);
    LiteRtNvidiaSetGlobalAttentionHeadBatch(head_batch);
    CapturedLaunches launches;
    capture(&launches);
    if (::testing::Test::HasFatalFailure()) break;
    // The mask's summary once; the blocks and the merge once, or per head.
    EXPECT_EQ(launches.wide, head_batch == 0 ? 2 : 1);
    EXPECT_EQ(launches.wide_heads, 2u);
    EXPECT_EQ(launches.kernels, head_batch == 0 ? 5 : 3);
  }
  LiteRtNvidiaSetGlobalAttentionHeadBatch(-1);
}

// Prints what a verify step's and a decode step's attention over the global
// caches of two KV heads cost, as a stream's launches and as the replays of
// a CUDA graph: the launch of this file for five tokens, for four and for
// one, with its switches on and off, against the launches they replace (the
// token launch of four tokens per KV head and the decode kernel for the
// fifth; the decode kernel for one). Run it by name with the disabled tests
// included: --gunit_also_run_disabled_tests
// --gunit_filter='*BenchmarkVerifyTokens*' (--gtest_... with open-source
// GoogleTest).
TEST(GlobalAttentionTest, DISABLED_BenchmarkVerifyTokens) {
  if (!HasComputeCapability80()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
  }
  constexpr int kKvHeads = 2;
  constexpr int kQueryHeads = 8;
  constexpr int kTokens = 5;
  constexpr float kFill = -45824.0f;
  int device_id = 0;
  int multiprocessors = 0;
  ASSERT_EQ(cudaGetDevice(&device_id), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&multiprocessors,
                                   cudaDevAttrMultiProcessorCount, device_id),
            cudaSuccess);
  std::printf(
      "[benchmark] %d multiprocessors; %d KV heads x %d query heads, "
      "depth %d, BF16 queries\n",
      multiprocessors, kKvHeads, kQueryHeads, kDepth);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (const int seq : {4096, 65536, 131072, 262144}) {
    const int iterations = seq <= 4096 ? 200 : seq <= 65536 ? 60 : 30;
    // Five tokens at the end of the cache, a mask row each.
    const HeadsCase five = {
        kKvHeads, kQueryHeads,         kTokens, seq, seq - kTokens, 0,
        -1,       MaskKind::kPerToken, kFill,   true};
    const HeadsData data = MakeHeadsData(five);
    const HeadsDevice device = UploadHeads(data);
    // The rows of the first four tokens, of the fifth and of the first, as
    // launches of those tokens take them.
    const auto rows_of = [&](int first, int count) {
      std::vector<uint16_t> q(static_cast<size_t>(kKvHeads) * kQueryHeads *
                              count * kDepth);
      for (int head = 0; head < kKvHeads; ++head) {
        for (int query_head = 0; query_head < kQueryHeads; ++query_head) {
          for (int token = 0; token < count; ++token) {
            std::copy_n(
                data.q.begin() +
                    ((static_cast<size_t>(head) * kQueryHeads + query_head) *
                         kTokens +
                     first + token) *
                        kDepth,
                kDepth,
                q.begin() +
                    ((static_cast<size_t>(head) * kQueryHeads + query_head) *
                         count +
                     token) *
                        kDepth);
          }
        }
      }
      return Upload(q);
    };
    auto q_four = rows_of(0, 4);
    auto q_fifth = rows_of(4, 1);
    auto q_first = rows_of(0, 1);
    const size_t out_bytes = data.q.size() * sizeof(uint16_t);
    auto out_device = AllocateCuda(out_bytes);
    auto workspace = AllocateCuda(std::max(
        {LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
             kKvHeads, kQueryHeads * kTokens, kTokens, kTokens, seq, kDepth),
         LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(kQueryHeads * 4, 4, 4,
                                                         seq, kDepth),
         LiteRtNvidiaDecodeAttentionWorkspaceBytes(kKvHeads, kQueryHeads, seq,
                                                   kDepth)}));
    ASSERT_NE(out_device, nullptr);
    ASSERT_NE(workspace, nullptr);
    const bool* mask = static_cast<const bool*>(device.mask.get());
    const size_t cache_bytes =
        static_cast<size_t>(seq) * kDepth * sizeof(uint16_t);

    const auto heads = [&](const void* q, int tokens, cudaStream_t s) {
      return LiteRtNvidiaLaunchGlobalAttentionHeads(
          q, /*q_bf16=*/true, device.k.get(), device.v.get(), mask, tokens,
          tokens, kKvHeads, kQueryHeads * tokens, seq, kDepth, kFill,
          out_device.get(), workspace.get(), s);
    };
    // The launches of the plan before this one: the first four tokens of
    // each KV head as a token launch and the fifth on the decode kernel.
    const auto before_five = [&](cudaStream_t s) {
      const size_t head_bytes =
          static_cast<size_t>(kQueryHeads) * 4 * kDepth * sizeof(uint16_t);
      for (int head = 0; head < kKvHeads; ++head) {
        const cudaError_t status = LiteRtNvidiaLaunchGlobalAttentionTokens(
            static_cast<const char*>(q_four.get()) + head * head_bytes,
            /*q_bf16=*/true,
            static_cast<const char*>(device.k.get()) + head * cache_bytes,
            static_cast<const char*>(device.v.get()) + head * cache_bytes, mask,
            4, 4, kQueryHeads * 4, seq, kDepth, kFill,
            static_cast<char*>(out_device.get()) + head * head_bytes,
            workspace.get(), s);
        if (status != cudaSuccess) return status;
      }
      return LiteRtNvidiaLaunchDecodeAttention(
          q_fifth.get(), /*q_bf16=*/true, device.k.get(), device.v.get(),
          mask + static_cast<size_t>(4) * seq, /*mask_rows=*/1, kKvHeads,
          kQueryHeads, seq, kDepth, kFill, out_device.get(), workspace.get(),
          s);
    };
    const auto before_one = [&](cudaStream_t s) {
      return LiteRtNvidiaLaunchDecodeAttention(
          q_first.get(), /*q_bf16=*/true, device.k.get(), device.v.get(), mask,
          /*mask_rows=*/1, kKvHeads, kQueryHeads, seq, kDepth, kFill,
          out_device.get(), workspace.get(), s);
    };

    struct Variant {
      const char* name;
      int wide;
      int head_batch;
      std::function<cudaError_t(cudaStream_t)> launch;
    };
    const Variant variants[] = {
        {"T=5 heads launch", 1, 1,
         [&](cudaStream_t s) { return heads(device.q.get(), 5, s); }},
        {"T=5 heads launch, HEAD_BATCH=0", 1, 0,
         [&](cudaStream_t s) { return heads(device.q.get(), 5, s); }},
        {"T=5 before (4 tokens/head + decode)", 1, 1, before_five},
        {"T=4 heads launch", 1, 1,
         [&](cudaStream_t s) { return heads(q_four.get(), 4, s); }},
        {"T=4 heads launch, HEAD_BATCH=0", 1, 0,
         [&](cudaStream_t s) { return heads(q_four.get(), 4, s); }},
        {"T=4 heads launch, WIDE=0", 0, 1,
         [&](cudaStream_t s) { return heads(q_four.get(), 4, s); }},
        {"T=1 heads launch", 1, 1,
         [&](cudaStream_t s) { return heads(q_first.get(), 1, s); }},
        {"T=1 heads launch, HEAD_BATCH=0", 1, 0,
         [&](cudaStream_t s) { return heads(q_first.get(), 1, s); }},
        {"T=1 before (decode kernel)", 1, 1, before_one},
    };
    const double cache_gigabytes =
        2.0 * kKvHeads * static_cast<double>(cache_bytes) / 1.0e9;
    for (const Variant& variant : variants) {
      const ScopedWide wide(variant.wide);
      const ScopedHeadBatch batch(variant.head_batch);
      const auto microseconds = [&](const std::function<cudaError_t()>& run) {
        for (int i = 0; i < 3; ++i) {
          EXPECT_EQ(run(), cudaSuccess);
        }
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
          EXPECT_EQ(run(), cudaSuccess);
        }
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const std::chrono::duration<double, std::micro> elapsed =
            std::chrono::steady_clock::now() - start;
        return elapsed.count() / iterations;
      };
      const double stream_us =
          microseconds([&] { return variant.launch(stream); });
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      const cudaError_t captured = variant.launch(stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(captured, cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      const double graph_us =
          microseconds([&] { return cudaGraphLaunch(exec, stream); });
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      std::printf(
          "[benchmark] seq=%-6d %-36s stream %9.1f us  graph %9.1f us  "
          "(%.2f GB of keys and values: %.0f GB/s per read)\n",
          seq, variant.name, stream_us, graph_us, cache_gigabytes,
          cache_gigabytes / (graph_us * 1.0e-6));
    }
    std::printf("[benchmark] seq=%-6d splits: T=5 %d, T=4 %d, T=1 %d\n", seq,
                LiteRtNvidiaGlobalAttentionHeadsSplits(
                    kKvHeads, kQueryHeads * 5, 5, seq, true),
                LiteRtNvidiaGlobalAttentionHeadsSplits(
                    kKvHeads, kQueryHeads * 4, 4, seq, true),
                LiteRtNvidiaGlobalAttentionHeadsSplits(kKvHeads, kQueryHeads, 1,
                                                       seq, true));
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// -----------------------------------------------------------------------------
// The launch of several KV heads' tokens over INT8 caches
// (LiteRtNvidiaLaunchGlobalAttentionHeadsInt8): the keys as rows
// [kv_heads][seq][kDepth] and the values as columns [kv_heads][kDepth][seq],
// real = (quantized - zero point) * scale.
// -----------------------------------------------------------------------------

// The quantizations of the caches the cases take in turn: the scale of a
// model's caches, zero points that are not zero, and other scales.
constexpr LiteRtNvidiaInt8CacheParams kInt8Quantizations[] = {
    {1.0f / 127.0f, 0, 1.0f / 127.0f, 0, /*value_columns=*/true},
    {0.0039f, -17, 0.0317f, 29, /*value_columns=*/true},
    {0.002f, 0, 0.02f, 0, /*value_columns=*/true},
};

// Whether the device runs the launch, as this file finds out.
bool RunsHeadsInt8() {
  return HasComputeCapability80() && GrantsThreeTileBlocks();
}

struct HeadsInt8Data {
  // The query rows, the mask and its rows, as a HeadsCase's; the FP16 caches
  // stay empty.
  HeadsData rows;
  // [kv_heads][seq][kDepth].
  std::vector<int8_t> k;
  // [kv_heads][kDepth][seq].
  std::vector<int8_t> v;
  LiteRtNvidiaInt8CacheParams params;
};

// Every INT8 value, -128 included.
void FillRandomInt8(uint32_t seed, std::vector<int8_t>* bytes) {
  uint32_t state = seed | 1u;
  const size_t size = bytes->size();
  for (size_t i = 0; i < size; i += 4) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    for (size_t b = 0; b < 4 && i + b < size; ++b) {
      (*bytes)[i + b] = static_cast<int8_t>(state >> (8 * b));
    }
  }
}

uint32_t HeadsInt8Seed(const HeadsCase& test_case) {
  return 2463534242u + 7919u * static_cast<uint32_t>(test_case.kv_heads) +
         104729u * static_cast<uint32_t>(test_case.query_heads) +
         1299709u * static_cast<uint32_t>(test_case.tokens) +
         static_cast<uint32_t>(test_case.seq);
}

// The case's queries and mask (a mask is required: not MaskKind::kNone) over
// random caches. `hide_all` leaves no token a visible key.
HeadsInt8Data MakeHeadsInt8Data(const HeadsCase& test_case,
                                const LiteRtNvidiaInt8CacheParams& params,
                                bool hide_all = false) {
  HeadsInt8Data data;
  data.params = params;
  const uint32_t seed = HeadsInt8Seed(test_case);
  MakeHeadsQueries(test_case, seed, &data.rows);
  const size_t cache =
      static_cast<size_t>(test_case.kv_heads) * test_case.seq * kDepth;
  data.k.resize(cache);
  data.v.resize(cache);
  FillRandomInt8(seed * 31u + 1u, &data.k);
  FillRandomInt8(seed * 131u + 7u, &data.v);
  MakeHeadsMask(test_case, &data.rows);
  if (hide_all) {
    std::fill(data.rows.mask.begin(), data.rows.mask.end(), 0);
  }
  return data;
}

struct HeadsInt8Device {
  CudaAllocation q;
  CudaAllocation k;
  CudaAllocation v;
  CudaAllocation mask;
};

HeadsInt8Device UploadHeadsInt8(const HeadsInt8Data& data) {
  HeadsInt8Device device;
  device.q = Upload(data.rows.q);
  device.k = Upload(data.k);
  device.v = Upload(data.v);
  device.mask = Upload(data.rows.mask);
  return device;
}

cudaError_t LaunchHeadsInt8(const HeadsCase& test_case,
                            const HeadsInt8Data& data,
                            const HeadsInt8Device& device, void* out,
                            void* workspace, cudaStream_t stream) {
  return LiteRtNvidiaLaunchGlobalAttentionHeadsInt8(
      device.q.get(), test_case.bf16, device.k.get(), device.v.get(),
      &data.params, static_cast<const bool*>(device.mask.get()),
      data.rows.mask_rows, test_case.tokens, test_case.kv_heads,
      test_case.query_heads * test_case.tokens, test_case.seq, kDepth,
      test_case.fill, out, workspace, stream);
}

// RunHeads for the INT8 launch: an output of 0xffff words and a workspace of
// exactly LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(), each followed
// by guard bytes the launch must leave alone. Returns the output's bits.
void RunHeadsInt8(const HeadsCase& test_case, const HeadsInt8Data& data,
                  const HeadsInt8Device& device, std::vector<uint16_t>* out) {
  constexpr size_t kGuardBytes = 4096;
  out->clear();
  const int rows = test_case.query_heads * test_case.tokens;
  const size_t out_bytes = static_cast<size_t>(test_case.kv_heads) * rows *
                           kDepth * sizeof(uint16_t);
  const size_t workspace_bytes =
      LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(
          test_case.kv_heads, rows, test_case.tokens, data.rows.mask_rows,
          test_case.seq, kDepth);
  ASSERT_GT(workspace_bytes, 0u);
  auto out_device = AllocateCuda(out_bytes + kGuardBytes);
  auto workspace = AllocateCuda(workspace_bytes + kGuardBytes);
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes + kGuardBytes),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(static_cast<char*>(workspace.get()) + workspace_bytes,
                       0xa5, kGuardBytes),
            cudaSuccess);
  ASSERT_EQ(LaunchHeadsInt8(test_case, data, device, out_device.get(),
                            workspace.get(), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> bits((out_bytes + kGuardBytes) / sizeof(uint16_t));
  ASSERT_EQ(cudaMemcpy(bits.data(), out_device.get(), out_bytes + kGuardBytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  std::vector<uint8_t> guard(kGuardBytes);
  ASSERT_EQ(cudaMemcpy(guard.data(),
                       static_cast<char*>(workspace.get()) + workspace_bytes,
                       kGuardBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(std::count(bits.begin() + out_bytes / sizeof(uint16_t), bits.end(),
                       static_cast<uint16_t>(0xffff)),
            static_cast<ptrdiff_t>(kGuardBytes / sizeof(uint16_t)))
      << "the launch wrote past the output";
  EXPECT_EQ(std::count(guard.begin(), guard.end(), static_cast<uint8_t>(0xa5)),
            static_cast<ptrdiff_t>(kGuardBytes))
      << "the launch wrote past its workspace";
  bits.resize(out_bytes / sizeof(uint16_t));
  *out = std::move(bits);
}

// For query row `row` of KV head `head`, in FP64 from the caches' bytes:
//   score[j] = visible[j] ? k_scale * (q . (k[j] - k_zero)) : fill
//   out[d]   = v_scale * (softmax_j(score) . (v[d] - v_zero))
// over the whole sequence. The row's token is row % tokens and its mask row
// that token's (or the shared one). A row that sees no key gets the average
// of all the values with a finite fill and zero with a fill of -inf.
std::vector<double> HeadsInt8Reference(const HeadsCase& test_case,
                                       const HeadsInt8Data& data, int head,
                                       int row) {
  const std::vector<float>& half = HalfValues();
  const int seq = test_case.seq;
  const int rows = test_case.query_heads * test_case.tokens;
  const uint16_t* q_bits =
      &data.rows.q[(static_cast<size_t>(head) * rows + row) * kDepth];
  std::vector<double> q(kDepth);
  for (int d = 0; d < kDepth; ++d) {
    // The kernel multiplies queries as FP16.
    q[d] = test_case.bf16 ? half[FloatToHalfBits(Bf16BitsToFloat(q_bits[d]))]
                          : half[q_bits[d]];
  }
  const uint8_t* mask_row =
      &data.rows.mask[static_cast<size_t>((row % test_case.tokens) %
                                          data.rows.mask_rows) *
                      seq];
  const int8_t* k = &data.k[static_cast<size_t>(head) * seq * kDepth];
  const int8_t* v = &data.v[static_cast<size_t>(head) * kDepth * seq];
  const double k_scale = data.params.k_scale;
  const double v_scale = data.params.v_scale;
  const int k_zero = data.params.k_zero_point;
  const int v_zero = data.params.v_zero_point;
  std::vector<double> scores(seq);
  double max_score = -INFINITY;
  for (int j = 0; j < seq; ++j) {
    double score = test_case.fill;
    if (mask_row[j]) {
      const int8_t* key = k + static_cast<size_t>(j) * kDepth;
      double sums[4] = {0.0, 0.0, 0.0, 0.0};
      for (int d = 0; d < kDepth; d += 4) {
        sums[0] += q[d] * (key[d] - k_zero);
        sums[1] += q[d + 1] * (key[d + 1] - k_zero);
        sums[2] += q[d + 2] * (key[d + 2] - k_zero);
        sums[3] += q[d + 3] * (key[d + 3] - k_zero);
      }
      score = k_scale * ((sums[0] + sums[1]) + (sums[2] + sums[3]));
    }
    scores[j] = score;
    max_score = std::max(max_score, score);
  }
  // The keys with a weight, and the weights.
  std::vector<int> keys;
  std::vector<double> weights;
  double sum = 0.0;
  for (int j = 0; j < seq; ++j) {
    const double p =
        std::isinf(max_score) ? 0.0 : std::exp(scores[j] - max_score);
    if (p == 0.0) continue;  // adds nothing to either sum
    sum += p;
    keys.push_back(j);
    weights.push_back(p);
  }
  std::vector<double> out(kDepth, 0.0);
  for (int d = 0; d < kDepth; ++d) {
    const int8_t* column = v + static_cast<size_t>(d) * seq;
    double value = 0.0;
    for (size_t n = 0; n < keys.size(); ++n) {
      value += weights[n] * (column[keys[n]] - v_zero);
    }
    out[d] = sum > 0.0 ? v_scale * value / sum : 0.0;
  }
  return out;
}

// ExpectRowsMatchReference against HeadsInt8Reference, with its tolerances:
// in the default mode half a unit of the output type plus 1e-4 times the
// larger of 1 and the row's largest reference value, in the other 1.5e-3
// (FP16) or 1e-2 (BF16) times that scale. No output value may be non-finite.
// Returns the largest error as a fraction of what is allowed.
double ExpectInt8RowsMatchReference(const HeadsCase& test_case,
                                    const HeadsInt8Data& data,
                                    const std::vector<uint16_t>& out,
                                    const std::vector<HeadRow>& rows,
                                    bool high_precision) {
  struct RowResult {
    int non_finite = 0;
    int failures = 0;
    int worst_dim = 0;
    double worst_error = 0.0;
    double worst_allowed = 0.0;
    double worst_fraction = 0.0;
  };
  const int head_rows = test_case.query_heads * test_case.tokens;
  std::vector<RowResult> results(rows.size());
  ParallelFor(static_cast<int>(rows.size()), [&](int i) {
    const std::vector<double> expected =
        HeadsInt8Reference(test_case, data, rows[i].head, rows[i].row);
    double scale = 1.0;
    for (const double value : expected) {
      scale = std::max(scale, std::fabs(value));
    }
    RowResult& result = results[i];
    const uint16_t* bits =
        &out[(static_cast<size_t>(rows[i].head) * head_rows + rows[i].row) *
             kDepth];
    for (int d = 0; d < kDepth; ++d) {
      const double value =
          test_case.bf16 ? Bf16BitsToFloat(bits[d]) : HalfBitsToFloat(bits[d]);
      if (!std::isfinite(value)) {
        ++result.non_finite;
        continue;
      }
      const double error = std::fabs(value - expected[d]);
      const double allowed =
          high_precision
              ? 0.5 * OutputUlp(expected[d], test_case.bf16) + 1.0e-4 * scale
              : (test_case.bf16 ? 1.0e-2 : 1.5e-3) * scale;
      if (error > allowed) {
        ++result.failures;
      }
      if (error / allowed > result.worst_fraction) {
        result.worst_fraction = error / allowed;
        result.worst_error = error;
        result.worst_allowed = allowed;
        result.worst_dim = d;
      }
    }
  });
  double worst_fraction = 0.0;
  for (size_t i = 0; i < rows.size(); ++i) {
    const RowResult& result = results[i];
    EXPECT_EQ(result.non_finite, 0)
        << "head=" << rows[i].head << " row=" << rows[i].row;
    EXPECT_EQ(result.failures, 0)
        << "head=" << rows[i].head << " row=" << rows[i].row
        << " worst dim=" << result.worst_dim << " error=" << result.worst_error
        << " allowed=" << result.worst_allowed;
    worst_fraction = std::max(worst_fraction, result.worst_fraction);
  }
  return worst_fraction;
}

std::string DescribeInt8(const HeadsCase& test_case,
                         const HeadsInt8Data& data) {
  char text[128];
  std::snprintf(
      text, sizeof(text), " k_scale=%g k_zero=%d v_scale=%g v_zero=%d",
      static_cast<double>(data.params.k_scale), data.params.k_zero_point,
      static_cast<double>(data.params.v_scale), data.params.v_zero_point);
  return Describe(test_case) + text;
}

void PrintInt8ReferenceError(const HeadsCase& test_case,
                             const HeadsInt8Data& data, bool high_precision,
                             double worst_fraction) {
  std::printf(
      "[heads int8 reference] high_precision=%d %s: worst error %.3f of the "
      "allowed\n",
      high_precision ? 1 : 0, DescribeInt8(test_case, data).c_str(),
      worst_fraction);
}

// The number of non-finite values among the output's bits.
ptrdiff_t CountNonFinite(const std::vector<uint16_t>& out, bool bf16) {
  return std::count_if(out.begin(), out.end(), [bf16](uint16_t bits) {
    return !std::isfinite(bf16 ? Bf16BitsToFloat(bits) : HalfBitsToFloat(bits));
  });
}

// Launches the case in a precision mode and compares `rows` with the
// reference; the whole output must have been written, with finite values.
void RunHeadsInt8ReferenceCase(const HeadsCase& test_case,
                               const HeadsInt8Data& data,
                               const HeadsInt8Device& device,
                               const std::vector<HeadRow>& rows,
                               bool high_precision) {
  const ScopedHighPrecision precision(high_precision ? 1 : 0);
  SCOPED_TRACE(::testing::Message() << "high_precision=" << high_precision
                                    << " " << DescribeInt8(test_case, data));
  ASSERT_TRUE(LiteRtNvidiaGlobalAttentionHeadsInt8Supports(
      test_case.kv_heads, test_case.query_heads * test_case.tokens,
      test_case.tokens, data.rows.mask_rows, test_case.seq, kDepth));
  std::vector<uint16_t> out;
  RunHeadsInt8(test_case, data, device, &out);
  if (::testing::Test::HasFatalFailure()) return;
  // A row that was not written is 0xffff words, which are NaNs.
  EXPECT_EQ(CountNonFinite(out, test_case.bf16), 0);
  PrintInt8ReferenceError(
      test_case, data, high_precision,
      ExpectInt8RowsMatchReference(test_case, data, out, rows, high_precision));
}

TEST(GlobalAttentionTest, HeadsInt8RejectsInvalidArguments) {
  const auto supports = [](int kv_heads, int rows, int tokens, int mask_rows,
                           int seq, int depth) {
    return LiteRtNvidiaGlobalAttentionHeadsInt8Supports(kv_heads, rows, tokens,
                                                        mask_rows, seq, depth);
  };
  // One to seven tokens and sixteen of eight query heads, a mask row per
  // token or one for all; other head counts; cache lengths of whole and
  // partial key tiles down to one 16-key vector; the most KV heads.
  for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 16}) {
    EXPECT_TRUE(supports(2, 8 * tokens, tokens, tokens, 1024, 512)) << tokens;
    EXPECT_TRUE(supports(2, 8 * tokens, tokens, 1, 1024, 512)) << tokens;
  }
  EXPECT_TRUE(supports(1, 8, 1, 1, 16, 512));
  EXPECT_TRUE(supports(8, 112, 7, 7, 4112, 512));
  EXPECT_TRUE(supports(4, 3, 3, 3, 1008, 512));
  EXPECT_TRUE(supports(1, 16, 16, 16, 1024, 512));
  EXPECT_TRUE(supports(1, 80, 5, 5, 1024, 512));
  EXPECT_TRUE(supports(1, 256, 16, 16, 1024, 512));
  EXPECT_TRUE(supports(4, 40, 5, 5, 65536, 512));
  EXPECT_TRUE(supports(4, 40, 5, 5, 262144, 512));
  EXPECT_TRUE(supports(65535, 40, 5, 5, 1024, 512));
  // Depth, counts that are not positive, too many KV heads, more than 16
  // tokens, rows that are not whole tokens, query heads that are not a power
  // of two up to 16, other mask rows, and cache lengths that are not a
  // multiple of 16.
  EXPECT_FALSE(supports(2, 40, 5, 5, 1024, 256));
  EXPECT_FALSE(supports(2, 40, 5, 5, 1024, 128));
  EXPECT_FALSE(supports(0, 40, 5, 5, 1024, 512));
  EXPECT_FALSE(supports(-1, 40, 5, 5, 1024, 512));
  EXPECT_FALSE(supports(65536, 40, 5, 5, 1024, 512));
  EXPECT_FALSE(supports(2, 0, 5, 5, 1024, 512));
  EXPECT_FALSE(supports(2, 40, 0, 1, 1024, 512));
  EXPECT_FALSE(supports(2, 40, -5, 1, 1024, 512));
  EXPECT_FALSE(supports(2, 136, 17, 17, 1024, 512));
  EXPECT_FALSE(supports(2, 136, 17, 1, 1024, 512));
  EXPECT_FALSE(supports(2, 64, 64, 64, 1024, 512));
  EXPECT_FALSE(supports(2, 40, 6, 6, 1024, 512));
  EXPECT_FALSE(supports(2, 41, 5, 5, 1024, 512));
  EXPECT_FALSE(supports(2, 30, 5, 5, 1024, 512));
  EXPECT_FALSE(supports(2, 160, 5, 5, 1024, 512));
  EXPECT_FALSE(supports(2, 40, 5, 2, 1024, 512));
  EXPECT_FALSE(supports(2, 40, 5, 40, 1024, 512));
  EXPECT_FALSE(supports(2, 40, 5, 0, 1024, 512));
  EXPECT_FALSE(supports(2, 40, 5, 5, 1000, 512));
  EXPECT_FALSE(supports(2, 40, 5, 5, 1025, 512));
  EXPECT_FALSE(supports(2, 40, 5, 5, 8, 512));
  EXPECT_FALSE(supports(2, 40, 5, 5, 0, 512));
  EXPECT_FALSE(supports(2, 40, 5, 5, -16, 512));

  // The device runs the launch where it has the tensor cores and grants the
  // blocks their shared memory.
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8Available(), RunsHeadsInt8());

  // The workspace: the FP16 launch's for the shapes the launch takes (a
  // verify step over 64k keys: 33,160,192 bytes), whatever the KV heads, and
  // none for the others.
  struct Shape {
    int kv_heads;
    int rows;
    int tokens;
    int mask_rows;
  };
  const Shape shapes[] = {{2, 40, 5, 5}, {2, 40, 5, 1},  {4, 40, 5, 5},
                          {1, 8, 1, 1},  {8, 112, 7, 7}, {1, 256, 16, 16},
                          {4, 3, 3, 3},  {2, 32, 4, 4},  {3, 32, 16, 1}};
  for (const int seq : {16, 1008, 1024, 4112, 65536, 262144}) {
    for (const Shape& shape : shapes) {
      const size_t bytes = LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(
          shape.kv_heads, shape.rows, shape.tokens, shape.mask_rows, seq, 512);
      EXPECT_GT(bytes, 0u);
      EXPECT_EQ(bytes, LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
                           shape.kv_heads, shape.rows, shape.tokens,
                           shape.mask_rows, seq, 512))
          << "kv_heads=" << shape.kv_heads << " rows=" << shape.rows
          << " tokens=" << shape.tokens << " mask_rows=" << shape.mask_rows
          << " seq=" << seq;
    }
    EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(8, 40, 5, 5,
                                                                 seq, 512),
              LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(1, 40, 5, 5,
                                                                 seq, 512))
        << "seq=" << seq;
  }
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(4, 40, 5, 5,
                                                               65536, 512),
            33160192u);
  EXPECT_EQ(
      LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(2, 40, 5, 5, 0, 512),
      0u);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(2, 40, 5, 5,
                                                               1000, 512),
            0u);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(2, 40, 6, 6,
                                                               1024, 512),
            0u);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(2, 136, 17, 17,
                                                               1024, 512),
            0u);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(2, 40, 5, 5,
                                                               1024, 256),
            0u);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(65536, 40, 5, 5,
                                                               1024, 512),
            0u);

  // The split count of shapes the launch does not take.
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8Splits(2, 40, 5, 1000,
                                                       /*q_bf16=*/true),
            0);
  EXPECT_EQ(LiteRtNvidiaGlobalAttentionHeadsInt8Splits(2, 136, 17, 1024,
                                                       /*q_bf16=*/false),
            0);

  // Invalid launches are refused before anything is read or launched.
  uint16_t sentinel = 0;
  bool mask_value = true;
  const void* buffer = &sentinel;
  const LiteRtNvidiaInt8CacheParams good = kInt8Quantizations[1];
  struct Launch {
    const void* q;
    const void* k;
    const void* v;
    const LiteRtNvidiaInt8CacheParams* params;
    const bool* mask;
    const void* out;
    const void* workspace;
    int mask_rows = 5;
    int tokens = 5;
    int kv_heads = 2;
    int rows = 40;
    int seq = 64;
    int depth = 512;
  };
  const Launch valid = {buffer,      buffer, buffer, &good,
                        &mask_value, buffer, buffer};
  const auto launch = [](const Launch& args) {
    return LiteRtNvidiaLaunchGlobalAttentionHeadsInt8(
        args.q, /*q_bf16=*/false, args.k, args.v, args.params, args.mask,
        args.mask_rows, args.tokens, args.kv_heads, args.rows, args.seq,
        args.depth, -1.0e4f, const_cast<void*>(args.out),
        const_cast<void*>(args.workspace), /*stream=*/nullptr);
  };
  const auto expect_invalid = [&](const char* what,
                                  const std::function<void(Launch*)>& edit) {
    Launch args = valid;
    edit(&args);
    EXPECT_EQ(launch(args), cudaErrorInvalidValue) << what;
  };
  expect_invalid("q", [](Launch* args) { args->q = nullptr; });
  expect_invalid("k", [](Launch* args) { args->k = nullptr; });
  expect_invalid("v", [](Launch* args) { args->v = nullptr; });
  expect_invalid("params", [](Launch* args) { args->params = nullptr; });
  expect_invalid("mask", [](Launch* args) { args->mask = nullptr; });
  expect_invalid("out", [](Launch* args) { args->out = nullptr; });
  expect_invalid("workspace", [](Launch* args) { args->workspace = nullptr; });
  expect_invalid("rows", [](Launch* args) { args->rows = 41; });
  expect_invalid("query heads", [](Launch* args) { args->rows = 30; });
  expect_invalid("mask_rows", [](Launch* args) { args->mask_rows = 2; });
  expect_invalid("mask row per row",
                 [](Launch* args) { args->mask_rows = 40; });
  expect_invalid("kv_heads", [](Launch* args) { args->kv_heads = 0; });
  expect_invalid("too many kv_heads",
                 [](Launch* args) { args->kv_heads = 65536; });
  expect_invalid("tokens", [](Launch* args) {
    args->tokens = 17;
    args->mask_rows = 17;
    args->rows = 136;
  });
  expect_invalid("seq 0", [](Launch* args) { args->seq = 0; });
  expect_invalid("seq 8", [](Launch* args) { args->seq = 8; });
  expect_invalid("seq 1000", [](Launch* args) { args->seq = 1000; });
  expect_invalid("depth", [](Launch* args) { args->depth = 256; });
  // The caches' quantization: value columns, finite positive scales and zero
  // points an INT8 holds.
  LiteRtNvidiaInt8CacheParams bad = good;
  const auto expect_invalid_params = [&](const char* what) {
    Launch args = valid;
    args.params = &bad;
    EXPECT_EQ(launch(args), cudaErrorInvalidValue) << what;
    bad = good;
  };
  bad.value_columns = false;
  expect_invalid_params("value rows");
  bad.k_scale = 0.0f;
  expect_invalid_params("k_scale 0");
  bad.k_scale = -0.01f;
  expect_invalid_params("k_scale < 0");
  bad.k_scale = INFINITY;
  expect_invalid_params("k_scale inf");
  bad.k_scale = NAN;
  expect_invalid_params("k_scale nan");
  bad.v_scale = 0.0f;
  expect_invalid_params("v_scale 0");
  bad.v_scale = -0.01f;
  expect_invalid_params("v_scale < 0");
  bad.v_scale = INFINITY;
  expect_invalid_params("v_scale inf");
  bad.v_scale = NAN;
  expect_invalid_params("v_scale nan");
  bad.k_zero_point = -129;
  expect_invalid_params("k_zero_point -129");
  bad.k_zero_point = 128;
  expect_invalid_params("k_zero_point 128");
  bad.v_zero_point = -129;
  expect_invalid_params("v_zero_point -129");
  bad.v_zero_point = 128;
  expect_invalid_params("v_zero_point 128");
  // Nothing was written through the arguments.
  EXPECT_EQ(sentinel, 0);
}

TEST(GlobalAttentionTest, HeadsInt8TokensMatchReference) {
  if (!RunsHeadsInt8()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 62 KB of "
                    "shared memory per block.";
  }
  // One to seven tokens and sixteen of 1, 2, 4, 8 and 16 query heads, each
  // pair once (one row tile to sixteen, with and without pad rows), over 1,
  // 2, 4 and 8 KV heads and caches of whole and partial key tiles, with FP16
  // and BF16 queries, in both precision modes, under the three
  // quantizations. The masks in turn: a causal row per token at the end of
  // the cache, holes, a token that sees nothing, a short visible prefix (the
  // rest of the cache masked), one row for all the tokens, and every token
  // hidden.
  constexpr int kKvHeads[] = {1, 2, 4, 8};
  constexpr int kSeqs[] = {1024, 1008, 4096, 4112};
  constexpr float kFills[] = {-1.0e4f, -45824.0f, -INFINITY};
  int index = 0;
  for (const int query_heads : {1, 2, 4, 8, 16}) {
    for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 16}) {
      const int kv_heads = kKvHeads[index % 4];
      const int seq = kSeqs[(index / 4 + index) % 4];
      const float fill = kFills[(index / 6 + index) % 3];
      const bool bf16 = (index / 2) % 2 == 0;
      const LiteRtNvidiaInt8CacheParams& params =
          kInt8Quantizations[(index / 9 + index) % 3];
      HeadsCase test_case = {kv_heads, query_heads,         tokens, seq, 0, 0,
                             -1,       MaskKind::kPerToken, fill,   bf16};
      bool hide_all = false;
      switch (index % 6) {
        case 0:  // causal, at the end of the cache
          test_case.position = seq - tokens - 3;
          break;
        case 1:  // holes
          test_case.position = seq / 2 + 17;
          test_case.hole = 7;
          break;
        case 2:  // a token that sees nothing
          test_case.position = seq / 3;
          test_case.hidden_token = (index / 6) % tokens;
          break;
        case 3:  // a short visible prefix
          test_case.position = seq / 16;
          break;
        case 4:  // one mask row for every token
          test_case.position = seq - 70;
          test_case.hole = 5;
          test_case.mask_kind = MaskKind::kShared;
          break;
        default:  // no token sees a key
          test_case.position = seq / 2;
          hide_all = true;
          break;
      }
      const HeadsInt8Data data = MakeHeadsInt8Data(test_case, params, hide_all);
      const HeadsInt8Device device = UploadHeadsInt8(data);
      RunHeadsInt8ReferenceCase(test_case, data, device, SampledRows(test_case),
                                /*high_precision=*/(index / 3) % 2 == 0);
      if (::testing::Test::HasFatalFailure()) return;
      ++index;
    }
  }

  // The verify step of four KV heads of eight query heads, five tokens.
  constexpr int kKv = 4;
  constexpr int kQueryHeads = 8;
  constexpr int kTokens = 5;
  // Over 64k keys with BF16 queries: token t sees the keys before
  // prefix + t, for prefixes that end in the first key tiles, in the middle
  // and in the last tile, none at a tile's or a 16-key vector's boundary.
  {
    constexpr int kSeq = 65536;
    HeadsCase test_case = {
        kKv, kQueryHeads,         kTokens, kSeq,         0, 0,
        -1,  MaskKind::kPerToken, -1.0e4f, /*bf16=*/true};
    HeadsInt8Data data = MakeHeadsInt8Data(test_case, kInt8Quantizations[0]);
    HeadsInt8Device device = UploadHeadsInt8(data);
    if (::testing::Test::HasFailure()) return;
    for (const int prefix : {636, 2045, 32805, 65528}) {
      test_case.position = prefix - 1;
      // The same caches under other queries and another mask.
      MakeHeadsQueries(test_case, 97u * static_cast<uint32_t>(prefix) + 3u,
                       &data.rows);
      MakeHeadsMask(test_case, &data.rows);
      device.q = Upload(data.rows.q);
      device.mask = Upload(data.rows.mask);
      RunHeadsInt8ReferenceCase(test_case, data, device,
                                LongCacheRows(test_case),
                                /*high_precision=*/true);
      if (::testing::Test::HasFatalFailure()) return;
    }

    // A verify step whose last two tokens are padding: their mask rows are
    // all false. Those rows get the average of all 65536 values of their KV
    // head, whatever their queries, and the other rows what they got before.
    test_case.position = 2045 - 1;
    MakeHeadsQueries(test_case, 4099u, &data.rows);
    MakeHeadsMask(test_case, &data.rows);
    for (const int token : {3, 4}) {
      std::fill_n(data.rows.mask.begin() + static_cast<size_t>(token) * kSeq,
                  kSeq, 0);
    }
    device.q = Upload(data.rows.q);
    device.mask = Upload(data.rows.mask);
    SCOPED_TRACE("tokens 3 and 4 hidden");
    std::vector<uint16_t> out;
    RunHeadsInt8(test_case, data, device, &out);
    if (::testing::Test::HasFatalFailure()) return;
    EXPECT_EQ(CountNonFinite(out, test_case.bf16), 0);
    // Every token of the first and the last query head of every KV head.
    std::vector<HeadRow> rows;
    for (int head = 0; head < kKv; ++head) {
      for (const int query_head : {0, kQueryHeads - 1}) {
        for (int token = 0; token < kTokens; ++token) {
          rows.push_back({head, query_head * kTokens + token});
        }
      }
    }
    PrintInt8ReferenceError(
        test_case, data, /*high_precision=*/true,
        ExpectInt8RowsMatchReference(test_case, data, out, rows,
                                     /*high_precision=*/true));
    // The average, computed on its own: every hidden row of a KV head holds
    // it.
    for (int head = 0; head < kKv; ++head) {
      std::vector<double> mean(kDepth);
      for (int d = 0; d < kDepth; ++d) {
        const int8_t* column =
            &data.v[(static_cast<size_t>(head) * kDepth + d) * kSeq];
        int64_t sum = 0;
        for (int j = 0; j < kSeq; ++j) {
          sum += column[j];
        }
        mean[d] = static_cast<double>(data.params.v_scale) *
                  (static_cast<double>(sum) / kSeq - data.params.v_zero_point);
      }
      double worst = 0.0;
      for (int query_head = 0; query_head < kQueryHeads; ++query_head) {
        for (const int token : {3, 4}) {
          const uint16_t* bits =
              &out[((static_cast<size_t>(head) * kQueryHeads + query_head) *
                        kTokens +
                    token) *
                   kDepth];
          for (int d = 0; d < kDepth; ++d) {
            worst =
                std::max(worst, std::fabs(Bf16BitsToFloat(bits[d]) - mean[d]));
          }
        }
      }
      // Averages of 65536 values of magnitude up to 1: far below 1e-3 off.
      EXPECT_LT(worst, 1.0e-3) << "head=" << head;
    }
  }

  // Over 4096 keys with FP16 queries and zero points that are not zero, in
  // both precision modes.
  for (const bool high_precision : {true, false}) {
    const HeadsCase test_case = {
        kKv, kQueryHeads,         kTokens, 4096,          1320 - 1, 0,
        -1,  MaskKind::kPerToken, -1.0e4f, /*bf16=*/false};
    const HeadsInt8Data data =
        MakeHeadsInt8Data(test_case, kInt8Quantizations[1]);
    const HeadsInt8Device device = UploadHeadsInt8(data);
    RunHeadsInt8ReferenceCase(test_case, data, device, SampledRows(test_case),
                              high_precision);
    if (::testing::Test::HasFatalFailure()) return;
  }
}

TEST(GlobalAttentionTest, HeadsInt8GraphCaptureReplay) {
  if (!RunsHeadsInt8()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 62 KB of "
                    "shared memory per block.";
  }
  // As HeadsTokensGraphCaptureReplay: the launch a CUDA graph records may be
  // the first to ask the device for the blocks' shared memory. The capture
  // must come through and hold the launch's three kernels, one of them the
  // blocks of all the KV heads, and the graph's replays must give the bits of
  // a launch outside any capture over what the buffers hold then: the keys,
  // the values and the mask are rewritten in place between the replays, as a
  // model's caches and mask are between steps.
  constexpr int kKv = 4;
  for (const int tokens : {5, 1}) {
    for (const bool bf16 : {true, false}) {
      const int high_precision = bf16 ? 1 : 0;
      const ScopedHighPrecision precision(high_precision);
      HeadsCase test_case = {kKv,     8,   tokens, 3008,
                             2500,    9,   -1,     MaskKind::kPerToken,
                             -1.0e4f, bf16};
      const HeadsInt8Data first =
          MakeHeadsInt8Data(test_case, kInt8Quantizations[bf16 ? 0 : 1]);
      SCOPED_TRACE(::testing::Message()
                   << "high_precision=" << high_precision << " "
                   << DescribeInt8(test_case, first));
      // Other keys and values, and a mask that ends at another key tile and
      // hides a token.
      HeadsInt8Data second = first;
      FillRandomInt8(12345u, &second.k);
      FillRandomInt8(54321u, &second.v);
      test_case.position = 1203;
      test_case.hole = 0;
      test_case.hidden_token = tokens / 2;
      MakeHeadsMask(test_case, &second.rows);
      ASSERT_EQ(second.rows.mask.size(), first.rows.mask.size());
      const HeadsInt8Device device = UploadHeadsInt8(first);
      const size_t out_bytes = first.rows.q.size() * sizeof(uint16_t);
      auto out_device = AllocateCuda(out_bytes);
      auto workspace =
          AllocateCuda(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(
              kKv, 8 * tokens, tokens, first.rows.mask_rows, test_case.seq,
              kDepth));
      ASSERT_NE(out_device, nullptr);
      ASSERT_NE(workspace, nullptr);
      const auto write = [&](const HeadsInt8Data& data) {
        ASSERT_EQ(cudaMemcpy(device.k.get(), data.k.data(), data.k.size(),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device.v.get(), data.v.data(), data.v.size(),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device.mask.get(), data.rows.mask.data(),
                             data.rows.mask.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
      };
      const auto read = [&](std::vector<uint16_t>* out) {
        out->resize(first.rows.q.size());
        ASSERT_EQ(cudaMemcpy(out->data(), out_device.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
      };

      // The scope has the launch inside the capture ask the device.
      const ScopedWide wide(1);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      const cudaError_t captured_launch = LaunchHeadsInt8(
          test_case, first, device, out_device.get(), workspace.get(), stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(captured_launch, cudaSuccess);
      ASSERT_NE(graph, nullptr);
      CapturedLaunches launches;
      CountLaunches(graph, &launches);
      if (::testing::Test::HasFatalFailure()) return;
      EXPECT_EQ(launches.wide, 1);
      EXPECT_EQ(launches.wide_heads, static_cast<unsigned int>(kKv));
      // The mask's summary, the blocks, and the merge of their splits.
      EXPECT_EQ(launches.kernels, 3);
      EXPECT_GT(LiteRtNvidiaGlobalAttentionHeadsInt8Splits(
                    kKv, 8 * tokens, tokens, test_case.seq, bf16),
                1);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
      std::vector<uint16_t> replayed[2];
      std::vector<uint16_t> direct[2];
      for (int step = 0; step < 2; ++step) {
        const HeadsInt8Data& data = step == 0 ? first : second;
        write(data);
        if (::testing::Test::HasFatalFailure()) return;
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        read(&replayed[step]);
        if (::testing::Test::HasFatalFailure()) return;
        ASSERT_EQ(LaunchHeadsInt8(test_case, data, device, out_device.get(),
                                  workspace.get(), stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        read(&direct[step]);
        if (::testing::Test::HasFatalFailure()) return;
        // A row that was not written is 0xffff words, which are NaNs.
        EXPECT_EQ(CountNonFinite(replayed[step], bf16), 0)
            << "step=" << step << ": a row was not written";
        EXPECT_TRUE(replayed[step] == direct[step]) << "step=" << step;
        // Each replay is the reference's over what the buffers held.
        PrintInt8ReferenceError(
            test_case, data, high_precision != 0,
            ExpectInt8RowsMatchReference(test_case, data, replayed[step],
                                         SampledRows(test_case),
                                         high_precision != 0));
      }
      EXPECT_FALSE(replayed[0] == replayed[1]);
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

TEST(GlobalAttentionTest, HeadsInt8HeadBatchAndSplits) {
  if (!RunsHeadsInt8()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 62 KB of "
                    "shared memory per block.";
  }
  // The KV heads in one launch and in a launch each take the same splits:
  // the same bits. A pinned split count of one has the blocks write the
  // output themselves, without the merge; one and three splits and the
  // launch's own all give the reference's rows. The cases: the verify step
  // over a cache whose last key tile is partial, seven row tiles of one KV
  // head (three blocks, the last of one row tile) with a hidden token, and
  // tokens under one mask row in the other precision mode.
  struct Int8Case {
    HeadsCase heads;
    int quantization;
    bool high_precision;
  };
  const Int8Case cases[] = {
      {{2, 8, 5, 2000, 1500, 7, -1, MaskKind::kPerToken, -1.0e4f, true},
       1,
       true},
      {{1, 16, 7, 2000, 1990, 0, 2, MaskKind::kPerToken, -45824.0f, false},
       0,
       true},
      {{3, 4, 6, 4112, 4100, 5, -1, MaskKind::kShared, -INFINITY, true},
       2,
       false},
  };
  for (const Int8Case& int8_case : cases) {
    const HeadsCase& test_case = int8_case.heads;
    const bool high_precision = int8_case.high_precision;
    const ScopedHighPrecision precision(high_precision ? 1 : 0);
    const HeadsInt8Data data = MakeHeadsInt8Data(
        test_case, kInt8Quantizations[int8_case.quantization]);
    SCOPED_TRACE(::testing::Message() << "high_precision=" << high_precision
                                      << " " << DescribeInt8(test_case, data));
    const HeadsInt8Device device = UploadHeadsInt8(data);
    const int rows = test_case.query_heads * test_case.tokens;
    const auto splits = [&] {
      return LiteRtNvidiaGlobalAttentionHeadsInt8Splits(
          test_case.kv_heads, rows, test_case.tokens, test_case.seq,
          test_case.bf16);
    };
    for (const int pinned : {0, 1, 3}) {
      SCOPED_TRACE(::testing::Message() << "pinned splits=" << pinned);
      const ScopedSplits scoped_splits(pinned);
      if (pinned != 0) {
        EXPECT_EQ(splits(), pinned);
      } else {
        EXPECT_GE(splits(), 1);
      }
      std::vector<uint16_t> batched;
      std::vector<uint16_t> per_head;
      {
        const ScopedHeadBatch batch(1);
        RunHeadsInt8(test_case, data, device, &batched);
      }
      {
        const ScopedHeadBatch batch(0);
        RunHeadsInt8(test_case, data, device, &per_head);
      }
      if (::testing::Test::HasFatalFailure()) return;
      // A row that was not written is 0xffff words, which are NaNs.
      EXPECT_EQ(CountNonFinite(batched, test_case.bf16), 0);
      EXPECT_TRUE(batched == per_head);
      PrintInt8ReferenceError(
          test_case, data, high_precision,
          ExpectInt8RowsMatchReference(test_case, data, batched,
                                       SampledRows(test_case), high_precision));
    }
  }
}

// What a verify step's attention over INT8 caches costs on the device: five
// tokens of eight query heads over four KV heads of 64k keys, as one launch
// that reads each quantized cache once, for visible prefixes of a short, a
// half-full and a full cache and for a step with a padding token (whose rows
// see no key: their block reads the whole of both caches). Prints, per case,
// the mean microseconds of a stream launch and of a CUDA graph replay, the
// bytes of keys and values read and the split count. Run it by name with the
// disabled tests included: --gunit_also_run_disabled_tests
// --gunit_filter='*BenchmarkVerifyTokensInt8*' (--gtest_... with open-source
// GoogleTest).
TEST(GlobalAttentionTest, DISABLED_BenchmarkVerifyTokensInt8) {
  if (!RunsHeadsInt8()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 62 KB of "
                    "shared memory per block.";
  }
  constexpr int kKv = 4;
  constexpr int kQueryHeads = 8;
  constexpr int kTokens = 5;
  constexpr int kSeq = 65536;
  constexpr int kKeyTile = 64;
  constexpr float kFill = -1.0e4f;
  constexpr int kIterations = 100;
  int device_id = 0;
  int multiprocessors = 0;
  ASSERT_EQ(cudaGetDevice(&device_id), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&multiprocessors,
                                   cudaDevAttrMultiProcessorCount, device_id),
            cudaSuccess);
  const int splits = LiteRtNvidiaGlobalAttentionHeadsInt8Splits(
      kKv, kQueryHeads * kTokens, kTokens, kSeq, /*q_bf16=*/true);
  std::printf(
      "[benchmark-int8] %d multiprocessors; %d KV heads x %d query heads x %d "
      "tokens, depth %d, seq %d, BF16 queries, INT8 caches of scale 1/127; "
      "%d splits\n",
      multiprocessors, kKv, kQueryHeads, kTokens, kDepth, kSeq, splits);
  HeadsCase test_case = {kKv, kQueryHeads,         kTokens, kSeq,         0, 0,
                         -1,  MaskKind::kPerToken, kFill,   /*bf16=*/true};
  HeadsInt8Data data = MakeHeadsInt8Data(test_case, kInt8Quantizations[0]);
  const HeadsInt8Device device = UploadHeadsInt8(data);
  const size_t out_bytes = data.rows.q.size() * sizeof(uint16_t);
  auto out_device = AllocateCuda(out_bytes);
  auto workspace =
      AllocateCuda(LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(
          kKv, kQueryHeads * kTokens, kTokens, kTokens, kSeq, kDepth));
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  struct Fill {
    int prefix;
    int hidden_token;
  };
  for (const Fill fill : {Fill{636, -1}, Fill{2045, -1}, Fill{32768, -1},
                          Fill{65531, -1}, Fill{2045, kTokens - 1}}) {
    // Token t sees the keys before prefix + t; a hidden token sees none.
    test_case.position = fill.prefix - 1;
    test_case.hidden_token = fill.hidden_token;
    MakeHeadsMask(test_case, &data.rows);
    ASSERT_EQ(cudaMemcpy(device.mask.get(), data.rows.mask.data(),
                         data.rows.mask.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    const auto launch = [&](cudaStream_t s) {
      return LaunchHeadsInt8(test_case, data, device, out_device.get(),
                             workspace.get(), s);
    };
    const auto microseconds = [&](const std::function<cudaError_t()>& run) {
      for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(run(), cudaSuccess);
      }
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < kIterations; ++i) {
        EXPECT_EQ(run(), cudaSuccess);
      }
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const std::chrono::duration<double, std::micro> elapsed =
          std::chrono::steady_clock::now() - start;
      return elapsed.count() / kIterations;
    };
    const double stream_us = microseconds([&] { return launch(stream); });
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    const cudaError_t captured = launch(stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(captured, cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    const double graph_us =
        microseconds([&] { return cudaGraphLaunch(exec, stream); });
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    // The key tiles a KV head's block visits: those up to the last visible
    // key, or all of them for a row that sees none. Keys and values.
    const int visible = fill.prefix + kTokens - 1;
    const int keys_read =
        fill.hidden_token >= 0
            ? kSeq
            : std::min(kSeq, (visible + kKeyTile - 1) / kKeyTile * kKeyTile);
    const double megabytes_read =
        2.0 * kKv * static_cast<double>(keys_read) * kDepth / 1.0e6;
    std::printf(
        "[benchmark-int8] seq=%d prefix=%-5d hidden_token=%-2d stream %9.1f "
        "us  graph %9.1f us  read %8.2f MB of keys and values (%.0f GB/s)  "
        "splits %d\n",
        kSeq, fill.prefix, fill.hidden_token, stream_us, graph_us,
        megabytes_read, megabytes_read * 1.0e-3 / (graph_us * 1.0e-6), splits);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
