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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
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

}  // namespace
