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

#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"

namespace {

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
  if (device != nullptr && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

// What a launch leaves behind: the output and the whole workspace, each
// overwritten with a known byte before the launch.
struct LaunchResult {
  std::vector<uint16_t> out;
  std::vector<uint8_t> workspace;
};

constexpr int kOutPoison = 0xff;
constexpr int kWorkspacePoison = 0xa5;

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

enum class MaskKind {
  kNone,    // no mask: every key is visible
  kCausal,  // mask row t sees keys [0, position + t]
  // A ring cache of cache_len slots holds the positions before `position`
  // (slot = position % cache_len); mask row t is token position + t and sees
  // the `window` positions up to itself, in the cache or among the new keys.
  kRing,
};

struct Case {
  LiteRtNvidiaAttentionShape shape;
  MaskKind mask_kind;
  int position;
  int window;
  // Every `hole`-th key is hidden from the rows that see it (0: no holes).
  int hole;
  // This mask row and the ones from `first_padded_mask_row` on see nothing.
  int hidden_mask_row;
  int first_padded_mask_row;
  float fill;
  bool bf16;
};

struct Tensors {
  std::vector<uint16_t> q_bits, k_bits, v_bits, k_new_bits, v_new_bits;
  std::vector<float> q, k, v, k_new, v_new;
  std::vector<uint8_t> mask;
};

Tensors MakeTensors(const Case& test_case) {
  const auto& shape = test_case.shape;
  const int seq = shape.cache_len + shape.new_len;
  uint32_t state = 2463534242u + shape.rows + seq + shape.heads;
  const auto next = [&]() -> float {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  Tensors tensors;
  tensors.q_bits.resize(static_cast<size_t>(shape.heads) * shape.rows *
                        shape.depth);
  tensors.q.resize(tensors.q_bits.size());
  for (size_t i = 0; i < tensors.q_bits.size(); ++i) {
    const float value = next();
    if (test_case.bf16) {
      tensors.q_bits[i] = FloatToBf16Bits(value);
      // The kernel multiplies queries as FP16.
      tensors.q[i] =
          HalfBitsToFloat(FloatToHalfBits(Bf16BitsToFloat(tensors.q_bits[i])));
    } else {
      tensors.q_bits[i] = FloatToHalfBits(value);
      tensors.q[i] = HalfBitsToFloat(tensors.q_bits[i]);
    }
  }
  const auto fill_cache = [&](int length, float scale,
                              std::vector<uint16_t>* bits,
                              std::vector<float>* values) {
    bits->resize(static_cast<size_t>(shape.heads) * length * shape.depth);
    values->resize(bits->size());
    for (size_t i = 0; i < bits->size(); ++i) {
      (*bits)[i] = FloatToHalfBits(scale * next());
      (*values)[i] = HalfBitsToFloat((*bits)[i]);
    }
  };
  fill_cache(shape.cache_len, 0.5f, &tensors.k_bits, &tensors.k);
  fill_cache(shape.cache_len, 4.0f, &tensors.v_bits, &tensors.v);
  fill_cache(shape.new_len, 0.5f, &tensors.k_new_bits, &tensors.k_new);
  fill_cache(shape.new_len, 4.0f, &tensors.v_new_bits, &tensors.v_new);

  tensors.mask.assign(static_cast<size_t>(shape.mask_rows) * seq,
                      test_case.mask_kind == MaskKind::kNone ? 1 : 0);
  for (int t = 0; t < shape.mask_rows; ++t) {
    if (test_case.mask_kind == MaskKind::kNone ||
        t == test_case.hidden_mask_row ||
        (test_case.first_padded_mask_row >= 0 &&
         t >= test_case.first_padded_mask_row)) {
      continue;
    }
    uint8_t* row = tensors.mask.data() + static_cast<size_t>(t) * seq;
    const auto show = [&](int key) {
      row[key] =
          test_case.hole == 0 || key % test_case.hole != test_case.hole - 1;
    };
    if (test_case.mask_kind == MaskKind::kCausal) {
      for (int j = 0; j <= std::min(test_case.position + t, seq - 1); ++j) {
        show(j);
      }
      continue;
    }
    const int token = test_case.position + t;
    const int oldest = std::max({0, token - test_case.window + 1,
                                 test_case.position - shape.cache_len});
    for (int p = oldest; p < test_case.position; ++p) {
      show(p % shape.cache_len);
    }
    for (int j = std::max(0, t - test_case.window + 1);
         j <= std::min(t, shape.new_len - 1); ++j) {
      show(shape.cache_len + j);
    }
  }
  return tensors;
}

// softmax_j(mask ? q . key_j : fill) . value over all keys, in double.
std::vector<double> Reference(const Case& test_case, const Tensors& tensors,
                              int head, int row) {
  const auto& shape = test_case.shape;
  const int seq = shape.cache_len + shape.new_len;
  const int depth = shape.depth;
  const uint8_t* mask_row =
      tensors.mask.data() + static_cast<size_t>(row % shape.mask_rows) * seq;
  const float* q =
      tensors.q.data() + (static_cast<size_t>(head) * shape.rows + row) * depth;
  const auto cache_row = [&](const std::vector<float>& cache,
                             const std::vector<float>& fresh, int key) {
    return key < shape.cache_len
               ? cache.data() +
                     (static_cast<size_t>(head) * shape.cache_len + key) * depth
               : fresh.data() + (static_cast<size_t>(head) * shape.new_len +
                                 key - shape.cache_len) *
                                    depth;
  };
  std::vector<double> scores(seq);
  double max_score = -INFINITY;
  for (int j = 0; j < seq; ++j) {
    double score = test_case.fill;
    if (mask_row[j]) {
      const float* key = cache_row(tensors.k, tensors.k_new, j);
      score = 0.0;
      for (int d = 0; d < depth; ++d) {
        score += static_cast<double>(q[d]) * key[d];
      }
    }
    scores[j] = score;
    max_score = std::max(max_score, score);
  }
  std::vector<double> out(depth, 0.0);
  double sum = 0.0;
  for (int j = 0; j < seq; ++j) {
    const double p =
        std::isinf(max_score) ? 0.0 : std::exp(scores[j] - max_score);
    if (p == 0.0) continue;
    sum += p;
    const float* value = cache_row(tensors.v, tensors.v_new, j);
    for (int d = 0; d < depth; ++d) {
      out[d] += p * value[d];
    }
  }
  for (double& value : out) {
    value = sum > 0.0 ? value / sum : 0.0;
  }
  return out;
}

// Compares the rows of `out_bits` with the reference: every row of the first
// and last row groups of the first and last heads, the rows that see no key
// when `blind_rows` asks for them, and a sample of the others.
void ExpectMatchesReference(const Case& test_case, const Tensors& tensors,
                            const std::vector<uint16_t>& out_bits,
                            bool blind_rows = false) {
  const auto& shape = test_case.shape;
  const double tolerance = test_case.bf16 ? 1.0e-2 : 1.5e-3;
  for (int head = 0; head < shape.heads; ++head) {
    for (int row = 0; row < shape.rows; ++row) {
      const bool edge = (head == 0 || head == shape.heads - 1) &&
                        (row < 16 || row >= shape.rows - 16);
      const int mask_row = row % shape.mask_rows;
      const bool blind =
          blind_rows &&
          (mask_row == test_case.hidden_mask_row ||
           (test_case.first_padded_mask_row >= 0 &&
            mask_row >= test_case.first_padded_mask_row && row % 5 == 0));
      if (!edge && !blind && (head * shape.rows + row) % 61 != 0) continue;
      const std::vector<double> expected =
          Reference(test_case, tensors, head, row);
      double worst = 0.0;
      double scale = 1.0;
      for (int d = 0; d < shape.depth; ++d) {
        const uint16_t bits =
            out_bits[(static_cast<size_t>(head) * shape.rows + row) *
                         shape.depth +
                     d];
        const double value =
            test_case.bf16 ? Bf16BitsToFloat(bits) : HalfBitsToFloat(bits);
        ASSERT_TRUE(std::isfinite(value))
            << "head=" << head << " row=" << row << " dim=" << d;
        worst = std::max(worst, std::fabs(value - expected[d]));
        scale = std::max(scale, std::fabs(expected[d]));
      }
      EXPECT_LE(worst, tolerance * scale) << "head=" << head << " row=" << row;
    }
  }
}

void RunCase(const Case& test_case) {
  const auto& shape = test_case.shape;
  SCOPED_TRACE(::testing::Message()
               << "heads=" << shape.heads << " rows=" << shape.rows
               << " mask_rows=" << shape.mask_rows << " depth=" << shape.depth
               << " cache_len=" << shape.cache_len << " new_len="
               << shape.new_len << " position=" << test_case.position
               << " hole=" << test_case.hole << " bf16=" << test_case.bf16);
  ASSERT_TRUE(LiteRtNvidiaTiledAttentionSupports(&shape));
  const Tensors tensors = MakeTensors(test_case);
  const size_t workspace_bytes =
      LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  auto q_device = Upload(tensors.q_bits);
  auto k_device = Upload(tensors.k_bits);
  auto v_device = Upload(tensors.v_bits);
  auto k_new_device = Upload(tensors.k_new_bits);
  auto v_new_device = Upload(tensors.v_new_bits);
  auto mask_device = Upload(tensors.mask);
  auto out_device = AllocateCuda(tensors.q_bits.size() * sizeof(uint16_t));
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(out_device.get(), 0xff,
                       tensors.q_bits.size() * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                &shape, q_device.get(), test_case.bf16, k_device.get(),
                v_device.get(), k_new_device.get(), v_new_device.get(),
                test_case.mask_kind == MaskKind::kNone
                    ? nullptr
                    : static_cast<const bool*>(mask_device.get()),
                test_case.fill, out_device.get(), workspace.get(),
                /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> out_bits(tensors.q_bits.size());
  ASSERT_EQ(
      cudaMemcpy(out_bits.data(), out_device.get(),
                 out_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ExpectMatchesReference(test_case, tensors, out_bits);
}

// The same attention over INT8 caches as the model stores them: the keys
// quantized as rows, the values as columns [heads, depth, cache_len]. The
// reference reads the values the kernel stages, dequantized and rounded to
// FP16.
void RunInt8Case(const Case& test_case,
                 const LiteRtNvidiaInt8CacheParams& params,
                 LaunchResult* result = nullptr) {
  const auto& shape = test_case.shape;
  SCOPED_TRACE(::testing::Message()
               << "int8 heads=" << shape.heads << " rows=" << shape.rows
               << " mask_rows=" << shape.mask_rows << " cache_len="
               << shape.cache_len << " position=" << test_case.position
               << " hole=" << test_case.hole << " bf16=" << test_case.bf16
               << " hidden=" << test_case.hidden_mask_row
               << " padded=" << test_case.first_padded_mask_row);
  ASSERT_TRUE(LiteRtNvidiaTiledAttentionInt8Supports(&shape));
  Tensors tensors = MakeTensors(test_case);
  const size_t cache_elements =
      static_cast<size_t>(shape.heads) * shape.cache_len * shape.depth;
  std::vector<int8_t> k_bytes(cache_elements), v_bytes(cache_elements);
  uint32_t state = 88172645u + shape.rows + shape.cache_len;
  const auto next_byte = [&]() -> int8_t {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<int8_t>(state >> 11);
  };
  const auto staged = [](int8_t value, float scale, int32_t zero_point) {
    return HalfBitsToFloat(
        FloatToHalfBits(std::fma(static_cast<float>(value), scale,
                                 -static_cast<float>(zero_point) * scale)));
  };
  for (int head = 0; head < shape.heads; ++head) {
    for (int key = 0; key < shape.cache_len; ++key) {
      for (int d = 0; d < shape.depth; ++d) {
        const size_t row_index =
            (static_cast<size_t>(head) * shape.cache_len + key) * shape.depth +
            d;
        const size_t column_index =
            (static_cast<size_t>(head) * shape.depth + d) * shape.cache_len +
            key;
        k_bytes[row_index] = next_byte();
        v_bytes[column_index] = next_byte();
        tensors.k[row_index] =
            staged(k_bytes[row_index], params.k_scale, params.k_zero_point);
        tensors.v[row_index] =
            staged(v_bytes[column_index], params.v_scale, params.v_zero_point);
      }
    }
  }
  const size_t workspace_bytes =
      LiteRtNvidiaTiledAttentionInt8WorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  // A guard behind the workspace: the kernels must stay inside what the shape
  // asks for.
  constexpr size_t kGuardBytes = 4096;
  auto q_device = Upload(tensors.q_bits);
  auto k_device = Upload(k_bytes);
  auto v_device = Upload(v_bytes);
  auto mask_device = Upload(tensors.mask);
  auto out_device = AllocateCuda(tensors.q_bits.size() * sizeof(uint16_t));
  auto workspace = AllocateCuda(workspace_bytes + kGuardBytes);
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(out_device.get(), 0xff,
                       tensors.q_bits.size() * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(workspace.get(), 0xa5, workspace_bytes + kGuardBytes),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchTiledAttentionInt8(
                &shape, q_device.get(), test_case.bf16, k_device.get(),
                v_device.get(), &params,
                static_cast<const bool*>(mask_device.get()), test_case.fill,
                out_device.get(), workspace.get(), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> out_bits(tensors.q_bits.size());
  ASSERT_EQ(
      cudaMemcpy(out_bits.data(), out_device.get(),
                 out_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  std::vector<uint8_t> guard(kGuardBytes);
  ASSERT_EQ(
      cudaMemcpy(guard.data(),
                 static_cast<const char*>(workspace.get()) + workspace_bytes,
                 kGuardBytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  EXPECT_EQ(std::count(guard.begin(), guard.end(), 0xa5),
            static_cast<ptrdiff_t>(kGuardBytes));
  ExpectMatchesReference(test_case, tensors, out_bits, /*blind_rows=*/true);
  if (result != nullptr) {
    result->out = out_bits;
    result->workspace.resize(workspace_bytes);
    ASSERT_EQ(cudaMemcpy(result->workspace.data(), workspace.get(),
                         workspace_bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
}

TEST(TiledAttentionTest, SupportsBlocksOf32768QueryElements) {
  const auto supports = [](LiteRtNvidiaAttentionShape shape) {
    return LiteRtNvidiaTiledAttentionSupports(&shape);
  };
  EXPECT_TRUE(supports({1, 2048, 128, 512, 130816, 0}));
  EXPECT_TRUE(supports({1, 16384, 1024, 512, 2048, 0}));
  EXPECT_TRUE(supports({1, 64, 64, 512, 100, 0}));
  EXPECT_TRUE(supports({8, 2048, 1024, 256, 1152, 1024}));
  EXPECT_TRUE(supports({8, 256, 128, 256, 1152, 128}));
  EXPECT_TRUE(supports({8, 256, 256, 256, 1152, 100}));
  // Rows and mask rows in whole blocks.
  EXPECT_FALSE(supports({1, 2048, 16, 512, 4096, 0}));
  EXPECT_FALSE(supports({1, 96, 96, 512, 4096, 0}));
  EXPECT_FALSE(supports({8, 64, 64, 256, 1152, 64}));
  EXPECT_FALSE(supports({1, 128, 192, 512, 4096, 0}));
  // The new keys start a tile.
  EXPECT_FALSE(supports({8, 256, 128, 256, 1150, 128}));
  EXPECT_FALSE(supports({1, 2048, 128, 128, 4096, 0}));
  EXPECT_FALSE(supports({0, 2048, 128, 512, 4096, 0}));
  EXPECT_FALSE(supports({1, 2048, 128, 512, 0, 128}));
  EXPECT_FALSE(supports({1, 2048, 128, 512, 300000, 0}));
  EXPECT_FALSE(LiteRtNvidiaTiledAttentionSupports(nullptr));
  LiteRtNvidiaAttentionShape unsupported = {1, 96, 96, 512, 4096, 0};
  EXPECT_EQ(LiteRtNvidiaTiledAttentionWorkspaceBytes(&unsupported), 0u);
}

TEST(TiledAttentionTest, RejectsInvalidArguments) {
  uint16_t sentinel = 0;
  bool mask = true;
  LiteRtNvidiaAttentionShape shape = {8, 256, 128, 256, 1152, 128};
  EXPECT_NE(LiteRtNvidiaLaunchTiledAttention(
                &shape, nullptr, false, &sentinel, &sentinel, &sentinel,
                &sentinel, &mask, -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
  EXPECT_NE(LiteRtNvidiaLaunchTiledAttention(
                &shape, &sentinel, false, &sentinel, &sentinel, nullptr,
                &sentinel, &mask, -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
  EXPECT_NE(LiteRtNvidiaLaunchTiledAttention(
                &shape, &sentinel, false, &sentinel, &sentinel, &sentinel,
                &sentinel, &mask, -1.0e4f, &sentinel, nullptr, nullptr),
            cudaSuccess);
  shape.rows = 100;
  EXPECT_NE(LiteRtNvidiaLaunchTiledAttention(
                &shape, &sentinel, false, &sentinel, &sentinel, &sentinel,
                &sentinel, &mask, -1.0e4f, &sentinel, &sentinel, nullptr),
            cudaSuccess);
}

struct ScopedRegStage {
  explicit ScopedRegStage(int32_t enabled) {
    LiteRtNvidiaSetTiledAttnRegStage(enabled);
  }
  ~ScopedRegStage() { LiteRtNvidiaSetTiledAttnRegStage(-1); }
  ScopedRegStage(const ScopedRegStage&) = delete;
  ScopedRegStage& operator=(const ScopedRegStage&) = delete;
};

struct ScopedFastBlockMask {
  explicit ScopedFastBlockMask(int32_t enabled) {
    LiteRtNvidiaSetTiledAttnFastBlockMask(enabled);
  }
  ~ScopedFastBlockMask() { LiteRtNvidiaSetTiledAttnFastBlockMask(-1); }
  ScopedFastBlockMask(const ScopedFastBlockMask&) = delete;
  ScopedFastBlockMask& operator=(const ScopedFastBlockMask&) = delete;
};

// Runs before any uncaptured GPU launch so the first launch of every
// register-staged FP16 instantiation and FastBlockBitmapKernel caches its
// device/shared-memory attributes inside
// cudaStreamBeginCapture(cudaStreamCaptureModeGlobal), then verifies graph
// replay matches the legacy (REG_STAGE=0, FAST_BLOCK_MASK=0) path bit-for-bit.
TEST(TiledAttentionTest, RegStageGraphCaptureReplay) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  const Case cases[] = {
      {{2, 128, 64, 512, 512, 0},
       MaskKind::kCausal,
       400,
       0,
       0,
       -1,
       -1,
       -1.0e4f,
       true},
      {{1, 64, 64, 512, 256, 0},
       MaskKind::kCausal,
       180,
       0,
       0,
       -1,
       -1,
       -1.0e4f,
       false},
      {{2, 256, 128, 256, 256, 64},
       MaskKind::kRing,
       400,
       256,
       0,
       -1,
       -1,
       -1.0e4f,
       true},
      {{2, 256, 128, 256, 256, 64},
       MaskKind::kRing,
       400,
       256,
       0,
       -1,
       -1,
       -1.0e4f,
       false},
  };
  for (const Case& base_case : cases) {
    const auto& shape = base_case.shape;
    SCOPED_TRACE(::testing::Message()
                 << "depth=" << shape.depth << " bf16=" << base_case.bf16);
    const Tensors t0 = MakeTensors(base_case);
    Case second_case = base_case;
    second_case.position = std::max(0, base_case.position - 40);
    second_case.hole = 5;
    Tensors t1 = MakeTensors(second_case);
    for (uint16_t& bits : t1.k_bits) bits ^= 0x0011u;
    for (uint16_t& bits : t1.v_bits) bits ^= 0x0022u;

    const size_t out_bytes = t0.q_bits.size() * sizeof(uint16_t);
    auto d_q = Upload(t0.q_bits);
    auto d_k = Upload(t0.k_bits);
    auto d_v = Upload(t0.v_bits);
    auto d_k_new = Upload(t0.k_new_bits);
    auto d_v_new = Upload(t0.v_new_bits);
    auto d_mask = Upload(t0.mask);
    auto d_out = AllocateCuda(out_bytes);
    auto d_ws = AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape));
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);

    auto launch = [&](cudaStream_t s) {
      return LiteRtNvidiaLaunchTiledAttention(
          &shape, d_q.get(), base_case.bf16, d_k.get(), d_v.get(),
          shape.new_len > 0 ? d_k_new.get() : nullptr,
          shape.new_len > 0 ? d_v_new.get() : nullptr,
          static_cast<const bool*>(d_mask.get()), base_case.fill, d_out.get(),
          d_ws.get(), s);
    };

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    cudaGraph_t graph = nullptr;
    {
      const ScopedRegStage reg_guard(1);
      const ScopedFastBlockMask block_guard(1);
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      const cudaError_t captured = launch(stream);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(captured, cudaSuccess);
    }
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

    auto run_both = [&](std::vector<uint16_t>* replayed,
                        std::vector<uint16_t>* legacy_direct) {
      replayed->resize(t0.q_bits.size());
      legacy_direct->resize(t0.q_bits.size());
      ASSERT_EQ(cudaMemsetAsync(d_out.get(), 0xff, out_bytes, stream),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(replayed->data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      {
        const ScopedRegStage legacy_reg(0);
        const ScopedFastBlockMask legacy_block(0);
        ASSERT_EQ(cudaMemsetAsync(d_out.get(), 0xee, out_bytes, stream),
                  cudaSuccess);
        ASSERT_EQ(launch(stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      }
      ASSERT_EQ(cudaMemcpy(legacy_direct->data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint16_t> replay1, direct1;
    run_both(&replay1, &direct1);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(std::memcmp(replay1.data(), direct1.data(), out_bytes), 0);
    EXPECT_NE(replay1, std::vector<uint16_t>(replay1.size(), 0xffffu));

    // Rewrite K, V, and mask in place and replay.
    ASSERT_EQ(
        cudaMemcpy(d_k.get(), t1.k_bits.data(),
                   t1.k_bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_v.get(), t1.v_bits.data(),
                   t1.v_bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_mask.get(), t1.mask.data(), t1.mask.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    std::vector<uint16_t> replay2, direct2;
    run_both(&replay2, &direct2);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    EXPECT_EQ(std::memcmp(replay2.data(), direct2.data(), out_bytes), 0);
    EXPECT_NE(std::memcmp(replay1.data(), replay2.data(), out_bytes), 0);

    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  }
}

TEST(TiledAttentionTest, SingleHeadCacheMatchesReference) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  // One block and a partial last tile; several row tiles at the start, the
  // middle and the end of a cache; holes in the mask; no mask.
  RunCase({{1, 64, 64, 512, 100, 0},
           MaskKind::kCausal,
           30,
           0,
           0,
           -1,
           -1,
           -1.0e4f,
           false});
  RunCase({{1, 256, 64, 512, 2100, 0},
           MaskKind::kCausal,
           0,
           0,
           0,
           -1,
           -1,
           -45824.0f,
           false});
  RunCase({{1, 2048, 128, 512, 5000, 0},
           MaskKind::kCausal,
           3333,
           0,
           0,
           -1,
           -1,
           -45824.0f,
           true});
  RunCase({{1, 2048, 128, 512, 5000, 0},
           MaskKind::kCausal,
           4872,
           0,
           7,
           -1,
           -1,
           -INFINITY,
           false});
  RunCase({{1, 128, 128, 512, 700, 0},
           MaskKind::kNone,
           0,
           0,
           0,
           -1,
           -1,
           -1.0e4f,
           false});
}

TEST(TiledAttentionTest, RingCacheAndNewKeysMatchReference) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  // Eight heads with two query heads each over a ring cache: the first chunk,
  // a cache that has not wrapped, one that has, and a padded chunk.
  RunCase({{8, 256, 128, 256, 1152, 128},
           MaskKind::kRing,
           0,
           1024,
           0,
           -1,
           -1,
           -45824.0f,
           false});
  RunCase({{8, 256, 128, 256, 1152, 128},
           MaskKind::kRing,
           700,
           1024,
           0,
           -1,
           -1,
           -45824.0f,
           true});
  RunCase({{8, 256, 128, 256, 1152, 128},
           MaskKind::kRing,
           3000,
           1024,
           5,
           -1,
           -1,
           -INFINITY,
           false});
  RunCase({{8, 256, 128, 256, 1152, 128},
           MaskKind::kRing,
           3000,
           1024,
           0,
           -1,
           100,
           -45824.0f,
           false});
  RunCase({{2, 2048, 1024, 256, 1152, 1024},
           MaskKind::kRing,
           5000,
           1024,
           0,
           -1,
           -1,
           -45824.0f,
           false});
  // New keys that end inside a tile.
  RunCase({{2, 256, 128, 256, 1152, 100},
           MaskKind::kRing,
           2000,
           1024,
           0,
           -1,
           -1,
           -1.0e4f,
           false});
}

TEST(TiledAttentionTest, RowsWithoutVisibleKeysAverageAllKeys) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  // With a finite fill a row that sees no key weighs every key equally; the
  // other rows of its block must not be disturbed.
  RunCase({{1, 128, 64, 512, 900, 0},
           MaskKind::kCausal,
           300,
           0,
           0,
           5,
           -1,
           -1.0e4f,
           false});
  RunCase({{4, 256, 128, 256, 1152, 128},
           MaskKind::kRing,
           2000,
           1024,
           0,
           77,
           -1,
           -1.0e4f,
           false});
}

TEST(TiledAttentionTest, Int8SupportsDepth512CachesInWholeTiles) {
  const auto supports = [](LiteRtNvidiaAttentionShape shape) {
    return LiteRtNvidiaTiledAttentionInt8Supports(&shape);
  };
  // Gemma 4 E2B and E4B prefill chunks of 1,024 and 128 tokens.
  EXPECT_TRUE(supports({1, 8192, 1024, 512, 31744, 0}));
  EXPECT_TRUE(supports({2, 4096, 1024, 512, 2048, 0}));
  EXPECT_TRUE(supports({1, 1024, 128, 512, 2048, 0}));
  // No new keys, depth 512 only, 16-byte loads of the value columns.
  EXPECT_FALSE(supports({1, 8192, 1024, 512, 2048, 1024}));
  EXPECT_FALSE(supports({1, 2048, 1024, 256, 2048, 0}));
  EXPECT_FALSE(supports({1, 8192, 1024, 512, 32003, 0}));
  EXPECT_FALSE(supports({1, 32, 4, 512, 2048, 0}));
  EXPECT_FALSE(LiteRtNvidiaTiledAttentionInt8Supports(nullptr));
  LiteRtNvidiaAttentionShape unsupported = {1, 8192, 1024, 512, 32003, 0};
  EXPECT_EQ(LiteRtNvidiaTiledAttentionInt8WorkspaceBytes(&unsupported), 0u);
  // A whole chunk runs in one split and needs no partial sums; its workspace
  // does not grow with the rows the way the FP16 one does.
  LiteRtNvidiaAttentionShape chunk = {1, 8192, 1024, 512, 31744, 0};
  EXPECT_LT(LiteRtNvidiaTiledAttentionInt8WorkspaceBytes(&chunk),
            size_t{1} << 20);
}

TEST(TiledAttentionTest, Int8RejectsInvalidArguments) {
  uint16_t sentinel = 0;
  bool mask = true;
  LiteRtNvidiaInt8CacheParams params = {0.01f, 0, 0.02f, 0,
                                        /*value_columns=*/true};
  LiteRtNvidiaAttentionShape shape = {1, 64, 64, 512, 256, 0};
  const auto launch = [&](const void* q, const void* k, const void* v,
                          const LiteRtNvidiaInt8CacheParams* int8,
                          const bool* mask_pointer, void* workspace) {
    return LiteRtNvidiaLaunchTiledAttentionInt8(&shape, q, false, k, v, int8,
                                                mask_pointer, -1.0e4f,
                                                &sentinel, workspace, nullptr);
  };
  EXPECT_NE(launch(nullptr, &sentinel, &sentinel, &params, &mask, &sentinel),
            cudaSuccess);
  EXPECT_NE(launch(&sentinel, &sentinel, &sentinel, nullptr, &mask, &sentinel),
            cudaSuccess);
  // The mask is required, as is a workspace.
  EXPECT_NE(
      launch(&sentinel, &sentinel, &sentinel, &params, nullptr, &sentinel),
      cudaSuccess);
  EXPECT_NE(launch(&sentinel, &sentinel, &sentinel, &params, &mask, nullptr),
            cudaSuccess);
  // Value rows are not read.
  params.value_columns = false;
  EXPECT_NE(launch(&sentinel, &sentinel, &sentinel, &params, &mask, &sentinel),
            cudaSuccess);
  params.value_columns = true;
  shape.cache_len = 250;
  EXPECT_NE(launch(&sentinel, &sentinel, &sentinel, &params, &mask, &sentinel),
            cudaSuccess);
}

TEST(TiledAttentionTest, Int8CachesMatchReference) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  const LiteRtNvidiaInt8CacheParams symmetric = {0.002f, 0, 0.03f, 0,
                                                 /*value_columns=*/true};
  const LiteRtNvidiaInt8CacheParams offset = {0.002f, -9, 0.03f, 17,
                                              /*value_columns=*/true};
  // One block that splits over the tiles; several blocks at the start, the
  // middle and the end of a cache; holes in the mask; zero points.
  RunInt8Case({{1, 64, 64, 512, 112, 0},
               MaskKind::kCausal,
               30,
               0,
               0,
               -1,
               -1,
               -1.0e4f,
               false},
              symmetric);
  RunInt8Case({{1, 256, 64, 512, 2096, 0},
               MaskKind::kCausal,
               0,
               0,
               0,
               -1,
               -1,
               -1.0e30f,
               false},
              offset);
  RunInt8Case({{1, 2048, 128, 512, 4992, 0},
               MaskKind::kCausal,
               3333,
               0,
               0,
               -1,
               -1,
               -1.0e30f,
               true},
              symmetric);
  RunInt8Case({{1, 2048, 128, 512, 4992, 0},
               MaskKind::kCausal,
               4864,
               0,
               7,
               -1,
               -1,
               -INFINITY,
               false},
              offset);
  // The chunks of Gemma 4 E2B (one KV head, eight query heads) and E4B (two
  // KV heads, four query heads each): one split, no partial sums.
  RunInt8Case({{1, 8192, 1024, 512, 4096, 0},
               MaskKind::kCausal,
               2048,
               0,
               0,
               -1,
               -1,
               -1.0e30f,
               true},
              symmetric);
  RunInt8Case({{2, 4096, 1024, 512, 2048, 0},
               MaskKind::kCausal,
               1024,
               0,
               0,
               -1,
               -1,
               -1.0e30f,
               true},
              symmetric);
}

TEST(TiledAttentionTest, Int8RowsWithoutVisibleKeysAverageAllValues) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  const LiteRtNvidiaInt8CacheParams params = {0.002f, 3, 0.03f, -5,
                                              /*value_columns=*/true};
  // A row that sees nothing among rows that do, with partial sums and
  // without; a padded chunk, whose last blocks see nothing at all; and the
  // same with a fill of -inf, which leaves such rows zero.
  RunInt8Case({{1, 128, 64, 512, 912, 0},
               MaskKind::kCausal,
               300,
               0,
               0,
               5,
               -1,
               -1.0e4f,
               false},
              params);
  RunInt8Case({{1, 8192, 1024, 512, 4096, 0},
               MaskKind::kCausal,
               1000,
               0,
               0,
               77,
               -1,
               -1.0e30f,
               true},
              params);
  RunInt8Case({{2, 4096, 1024, 512, 2048, 0},
               MaskKind::kCausal,
               600,
               0,
               0,
               -1,
               901,
               -1.0e30f,
               true},
              params);
  RunInt8Case({{1, 1024, 128, 512, 2048, 0},
               MaskKind::kCausal,
               1500,
               0,
               0,
               -1,
               100,
               -1.0e30f,
               false},
              params);
  RunInt8Case({{1, 1024, 128, 512, 2048, 0},
               MaskKind::kCausal,
               1500,
               0,
               0,
               3,
               100,
               -INFINITY,
               false},
              params);
  // Every row padded.
  RunInt8Case({{1, 128, 64, 512, 512, 0},
               MaskKind::kCausal,
               100,
               0,
               0,
               -1,
               0,
               -1.0e30f,
               false},
              params);
}

struct ScopedFastMask {
  explicit ScopedFastMask(int32_t enabled) {
    LiteRtNvidiaSetTiledAttnFastMask(enabled);
  }
  ~ScopedFastMask() { LiteRtNvidiaSetTiledAttnFastMask(-1); }
};

TEST(TiledAttentionTest, RowBitmapFastMatchesSwitchOffBitForBit) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  const Case cases[] = {
      // Non-multiple-of-16 tail (seq=269), plus non-0/1 mask bytes tested
      // below.
      {{2, 256, 128, 512, 256, 13},
       MaskKind::kCausal,
       95,
       0,
       0,
       3,
       90,
       -1.0e4f,
       true},
      // Depth 256 with odd tail and ring new keys (seq=1252).
      {{4, 256, 128, 256, 1152, 100},
       MaskKind::kRing,
       2000,
       1024,
       5,
       7,
       110,
       -45824.0f,
       false},
  };
  for (const Case& base_case : cases) {
    const auto& shape = base_case.shape;
    Tensors tensors = MakeTensors(base_case);
    // Replace true bytes with varied non-zero patterns (1, 2, 7, 128, 255) to
    // verify byte-nonzero SWAR parity against the scalar path.
    const uint8_t nonzero_bytes[] = {1, 2, 7, 128, 255};
    for (size_t i = 0; i < tensors.mask.size(); ++i) {
      if (tensors.mask[i] != 0) {
        tensors.mask[i] = nonzero_bytes[i % 5];
      }
    }
    const size_t workspace_bytes =
        LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape);
    auto q_device = Upload(tensors.q_bits);
    auto k_device = Upload(tensors.k_bits);
    auto v_device = Upload(tensors.v_bits);
    auto k_new_device = Upload(tensors.k_new_bits);
    auto v_new_device = Upload(tensors.v_new_bits);
    auto mask_device = Upload(tensors.mask);
    auto out_fast = AllocateCuda(tensors.q_bits.size() * sizeof(uint16_t));
    auto out_slow = AllocateCuda(tensors.q_bits.size() * sizeof(uint16_t));
    auto workspace = AllocateCuda(workspace_bytes);

    auto run_mask_mode = [&](int32_t fast_mask, void* out_ptr,
                             std::vector<uint16_t>* host_out) {
      ScopedFastMask mask_guard(fast_mask);
      ASSERT_EQ(
          cudaMemset(out_ptr, 0xff, tensors.q_bits.size() * sizeof(uint16_t)),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                    &shape, q_device.get(), base_case.bf16, k_device.get(),
                    v_device.get(), k_new_device.get(), v_new_device.get(),
                    static_cast<const bool*>(mask_device.get()), base_case.fill,
                    out_ptr, workspace.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      host_out->resize(tensors.q_bits.size());
      ASSERT_EQ(cudaMemcpy(host_out->data(), out_ptr,
                           host_out->size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };
    std::vector<uint16_t> fast_bits, slow_bits;
    ASSERT_NO_FATAL_FAILURE(run_mask_mode(1, out_fast.get(), &fast_bits));
    ASSERT_NO_FATAL_FAILURE(run_mask_mode(0, out_slow.get(), &slow_bits));
    EXPECT_EQ(fast_bits, slow_bits) << "depth=" << shape.depth;
    ExpectMatchesReference(base_case, tensors, fast_bits,
                           /*blind_rows=*/true);
  }
}

TEST(TiledAttentionTest, FastBlockBitmapMatchesSwitchOffBitForBit) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  const bool default_fast_block = LiteRtNvidiaTiledAttnFastBlockMaskEnabled();
  if (std::getenv("LITERT_NVIDIA_TILED_ATTN_FAST_BLOCK_MASK") == nullptr) {
    EXPECT_TRUE(default_fast_block);
  }
  {
    const ScopedFastBlockMask off(0);
    EXPECT_FALSE(LiteRtNvidiaTiledAttnFastBlockMaskEnabled());
  }
  EXPECT_EQ(LiteRtNvidiaTiledAttnFastBlockMaskEnabled(), default_fast_block);
  {
    const ScopedFastBlockMask on(1);
    EXPECT_TRUE(LiteRtNvidiaTiledAttnFastBlockMaskEnabled());
  }
  EXPECT_EQ(LiteRtNvidiaTiledAttnFastBlockMaskEnabled(), default_fast_block);

  auto block_bitmap_span = [](const LiteRtNvidiaAttentionShape& shape) {
    const size_t block_rows = static_cast<size_t>(32768 / shape.depth);
    const size_t seq = static_cast<size_t>(shape.cache_len) + shape.new_len;
    const size_t tiles = (seq + 15) / 16;
    const size_t words = (tiles + 31) / 32;
    const size_t row_words = static_cast<size_t>(shape.mask_rows) * 2 * words;
    const size_t block_words =
        (static_cast<size_t>(shape.mask_rows) / block_rows) * 2 * words;
    return std::pair<size_t, size_t>{row_words * sizeof(uint32_t), block_words};
  };

  const Case cases[] = {
      {{2, 256, 128, 512, 256, 13},
       MaskKind::kCausal,
       95,
       0,
       0,
       3,
       90,
       -1.0e4f,
       true},
      {{4, 256, 128, 256, 1152, 100},
       MaskKind::kRing,
       2000,
       1024,
       5,
       7,
       110,
       -45824.0f,
       false},
      // Multi-head depth 512 with zero blind rows (fast all-visible path).
      {{2, 1024, 128, 512, 4096, 0},
       MaskKind::kCausal,
       3000,
       0,
       0,
       -1,
       -1,
       -1.0e4f,
       true},
      // Depth 256 with an all-blind trailing block.
      {{2, 256, 256, 256, 512, 0},
       MaskKind::kCausal,
       200,
       0,
       0,
       -1,
       128,
       -1.0e4f,
       true},
  };
  for (const Case& base_case : cases) {
    const auto& shape = base_case.shape;
    SCOPED_TRACE(::testing::Message()
                 << "heads=" << shape.heads << " rows=" << shape.rows
                 << " depth=" << shape.depth << " cache=" << shape.cache_len
                 << " new=" << shape.new_len);
    const Tensors tensors = MakeTensors(base_case);
    const size_t out_bytes = tensors.q_bits.size() * sizeof(uint16_t);
    const size_t ws_bytes = LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape);
    const auto [block_offset_bytes, block_word_count] =
        block_bitmap_span(shape);
    auto d_q = Upload(tensors.q_bits);
    auto d_k = Upload(tensors.k_bits);
    auto d_v = Upload(tensors.v_bits);
    auto d_k_new = Upload(tensors.k_new_bits);
    auto d_v_new = Upload(tensors.v_new_bits);
    auto d_mask = Upload(tensors.mask);
    auto d_out = AllocateCuda(out_bytes);
    auto d_ws = AllocateCuda(ws_bytes);
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);

    auto run_block_mode = [&](int32_t fast_block_mask,
                              std::vector<uint16_t>* host_out,
                              std::vector<uint32_t>* host_block_bits) {
      const ScopedFastBlockMask block_guard(fast_block_mask);
      ASSERT_EQ(cudaMemset(d_out.get(), 0xff, out_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(d_ws.get(), 0xa5, ws_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                    &shape, d_q.get(), base_case.bf16, d_k.get(), d_v.get(),
                    shape.new_len > 0 ? d_k_new.get() : nullptr,
                    shape.new_len > 0 ? d_v_new.get() : nullptr,
                    static_cast<const bool*>(d_mask.get()), base_case.fill,
                    d_out.get(), d_ws.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      host_out->resize(tensors.q_bits.size());
      ASSERT_EQ(cudaMemcpy(host_out->data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      host_block_bits->resize(block_word_count);
      ASSERT_EQ(
          cudaMemcpy(host_block_bits->data(),
                     static_cast<const char*>(d_ws.get()) + block_offset_bytes,
                     block_word_count * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost),
          cudaSuccess);
    };
    std::vector<uint16_t> fast_bits, slow_bits;
    std::vector<uint32_t> fast_block_bits, slow_block_bits;
    ASSERT_NO_FATAL_FAILURE(run_block_mode(1, &fast_bits, &fast_block_bits));
    ASSERT_NO_FATAL_FAILURE(run_block_mode(0, &slow_bits, &slow_block_bits));
    EXPECT_EQ(fast_bits, slow_bits);
    EXPECT_EQ(fast_block_bits, slow_block_bits);
    ExpectMatchesReference(base_case, tensors, fast_bits,
                           /*blind_rows=*/true);
  }

  // Full 256k sequence (words = 512 = kFastBlockBitmapThreads) verifying both
  // a causal mask (word 511 bit 31 active) and a tail-only mask (visible keys
  // exclusively in word 511, words 0..510 all zero so any blind-detection bug
  // above word 255 would falsely mark the block blind).
  {
    const LiteRtNvidiaAttentionShape shape = {1, 64, 64, 512, 262144, 0};
    const size_t q_elems =
        static_cast<size_t>(shape.heads) * shape.rows * shape.depth;
    const size_t kv_elems =
        static_cast<size_t>(shape.heads) * shape.cache_len * shape.depth;
    const size_t mask_elems =
        static_cast<size_t>(shape.mask_rows) * shape.cache_len;
    const size_t ws_bytes = LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape);
    const auto [block_offset_bytes, block_word_count] =
        block_bitmap_span(shape);
    std::vector<uint16_t> q(q_elems);
    for (size_t i = 0; i < q_elems; ++i) {
      q[i] = FloatToBf16Bits(0.05f * static_cast<float>((i % 19) - 9));
    }
    auto d_q = Upload(q);
    auto d_k = AllocateCuda(kv_elems * sizeof(uint16_t));
    auto d_v = AllocateCuda(kv_elems * sizeof(uint16_t));
    auto d_mask = AllocateCuda(mask_elems);
    auto d_out = AllocateCuda(q_elems * sizeof(uint16_t));
    auto d_ws = AllocateCuda(ws_bytes);
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);
    ASSERT_EQ(cudaMemset(d_k.get(), 0x30, kv_elems * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(d_v.get(), 0x34, kv_elems * sizeof(uint16_t)),
              cudaSuccess);

    for (const bool tail_only : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "256k tail_only=" << tail_only);
      std::vector<uint8_t> mask(mask_elems, 0);
      for (int r = 0; r < shape.mask_rows; ++r) {
        if (tail_only) {
          // Only keys in bitmap word 511 (last 64 keys) are visible.
          const int first = shape.cache_len - shape.mask_rows;
          std::fill_n(
              mask.begin() + static_cast<size_t>(r) * shape.cache_len + first,
              r + 1, 1);
        } else {
          // Leave the very last key visible so bitmap word 511 bit 31 is
          // active.
          const int last = shape.cache_len - shape.mask_rows + r;
          std::fill_n(mask.begin() + static_cast<size_t>(r) * shape.cache_len,
                      last + 1, 1);
        }
      }
      ASSERT_EQ(cudaMemcpy(d_mask.get(), mask.data(), mask_elems,
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      auto run_256k = [&](int32_t fast_block_mask,
                          std::vector<uint16_t>* host_out,
                          std::vector<uint32_t>* host_block_bits) {
        const ScopedFastBlockMask block_guard(fast_block_mask);
        ASSERT_EQ(cudaMemset(d_out.get(), 0xff, q_elems * sizeof(uint16_t)),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_ws.get(), 0xa5, ws_bytes), cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                      &shape, d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(),
                      nullptr, nullptr, static_cast<const bool*>(d_mask.get()),
                      -1.0e4f, d_out.get(), d_ws.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        host_out->resize(q_elems);
        ASSERT_EQ(
            cudaMemcpy(host_out->data(), d_out.get(),
                       q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
        host_block_bits->resize(block_word_count);
        ASSERT_EQ(
            cudaMemcpy(
                host_block_bits->data(),
                static_cast<const char*>(d_ws.get()) + block_offset_bytes,
                block_word_count * sizeof(uint32_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
      };
      std::vector<uint16_t> fast_256k, slow_256k;
      std::vector<uint32_t> fast_block_256k, slow_block_256k;
      ASSERT_NO_FATAL_FAILURE(run_256k(1, &fast_256k, &fast_block_256k));
      ASSERT_NO_FATAL_FAILURE(run_256k(0, &slow_256k, &slow_block_256k));
      EXPECT_EQ(fast_256k, slow_256k);
      EXPECT_EQ(fast_block_256k, slow_block_256k);
      if (tail_only) {
        ASSERT_EQ(fast_block_256k.size(), 1024u);
        EXPECT_EQ(fast_block_256k[0], 0u);
        EXPECT_NE(fast_block_256k[511], 0u);
      }
    }
  }
}

TEST(TiledAttentionTest, RegStageMatchesLegacyBitForBit) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  const bool default_reg = LiteRtNvidiaTiledAttnRegStageEnabled();
  if (std::getenv("LITERT_NVIDIA_TILED_ATTN_REG_STAGE") == nullptr) {
    EXPECT_TRUE(default_reg);
  }
  {
    const ScopedRegStage off(0);
    EXPECT_FALSE(LiteRtNvidiaTiledAttnRegStageEnabled());
  }
  EXPECT_EQ(LiteRtNvidiaTiledAttnRegStageEnabled(), default_reg);

  const Case cases[] = {
      {{1, 64, 64, 512, 100, 0},
       MaskKind::kCausal,
       30,
       0,
       0,
       -1,
       -1,
       -1.0e4f,
       false},
      {{2, 256, 128, 512, 256, 13},
       MaskKind::kCausal,
       95,
       0,
       0,
       3,
       90,
       -1.0e4f,
       true},
      {{2, 2048, 128, 512, 4096, 0},
       MaskKind::kCausal,
       3000,
       0,
       7,
       -1,
       -1,
       -45824.0f,
       true},
      {{1, 128, 128, 512, 700, 0},
       MaskKind::kNone,
       0,
       0,
       0,
       -1,
       -1,
       -1.0e4f,
       false},
      {{4, 256, 128, 256, 1152, 100},
       MaskKind::kRing,
       2000,
       1024,
       5,
       7,
       110,
       -45824.0f,
       false},
      {{2, 512, 128, 256, 1152, 128},
       MaskKind::kRing,
       3000,
       1024,
       0,
       -1,
       -1,
       -INFINITY,
       true},
  };
  for (const Case& base_case : cases) {
    const auto& shape = base_case.shape;
    SCOPED_TRACE(::testing::Message()
                 << "heads=" << shape.heads << " rows=" << shape.rows
                 << " depth=" << shape.depth << " cache=" << shape.cache_len
                 << " new=" << shape.new_len << " bf16=" << base_case.bf16);
    const Tensors tensors = MakeTensors(base_case);
    const size_t out_bytes = tensors.q_bits.size() * sizeof(uint16_t);
    auto d_q = Upload(tensors.q_bits);
    auto d_k = Upload(tensors.k_bits);
    auto d_v = Upload(tensors.v_bits);
    auto d_k_new = Upload(tensors.k_new_bits);
    auto d_v_new = Upload(tensors.v_new_bits);
    auto d_mask = Upload(tensors.mask);
    auto d_out = AllocateCuda(out_bytes);
    auto d_ws = AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape));
    ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);

    auto run_reg_mode = [&](int32_t reg_stage,
                            std::vector<uint16_t>* host_out) {
      const ScopedRegStage reg_guard(reg_stage);
      ASSERT_EQ(cudaMemset(d_out.get(), 0xff, out_bytes), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                    &shape, d_q.get(), base_case.bf16, d_k.get(), d_v.get(),
                    shape.new_len > 0 ? d_k_new.get() : nullptr,
                    shape.new_len > 0 ? d_v_new.get() : nullptr,
                    base_case.mask_kind == MaskKind::kNone
                        ? nullptr
                        : static_cast<const bool*>(d_mask.get()),
                    base_case.fill, d_out.get(), d_ws.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      host_out->resize(tensors.q_bits.size());
      ASSERT_EQ(cudaMemcpy(host_out->data(), d_out.get(), out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint16_t> reg_bits, legacy_bits;
    ASSERT_NO_FATAL_FAILURE(run_reg_mode(1, &reg_bits));
    ASSERT_NO_FATAL_FAILURE(run_reg_mode(0, &legacy_bits));
    EXPECT_EQ(std::memcmp(reg_bits.data(), legacy_bits.data(), out_bytes), 0);
    ExpectMatchesReference(base_case, tensors, reg_bits, /*blind_rows=*/true);
  }
}

// Verifies kProbScale = 2^14 softmax dynamic range (including single-split
// chunks where a single CTA spans the anchor and all tail keys) and FP32
// Q@K^T + P@V accumulation across both depth=256 and depth=512.
TEST(TiledAttentionTest, HighDynamicRangeSoftmaxAndFp32Accumulation) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }

  // Case 1: Single-split (splits=1) subnormal-tail preservation for D=512
  // (256 blocks -> ChooseSplits picks splits=1 on every GPU) and multi-split
  // D=256. Anchor key 0 has score 0 (V=0); remaining keys have score -12.5
  // (< -11.78, which previously flushed 100% of tail weights to 0).
  struct TailConfig {
    LiteRtNvidiaAttentionShape shape;
    bool bf16;
  };
  const TailConfig tail_configs[] = {
      {{2, 8192, 1024, 512, 4096, 0}, false},
      {{2, 8192, 1024, 512, 4096, 0}, true},
      {{1, 128, 128, 256, 8192, 0}, false},
      {{1, 128, 128, 256, 8192, 0}, true},
  };
  for (const TailConfig& cfg : tail_configs) {
    const auto& s = cfg.shape;
    SCOPED_TRACE(::testing::Message()
                 << "tail heads=" << s.heads << " rows=" << s.rows << " depth="
                 << s.depth << " seq=" << s.cache_len << " bf16=" << cfg.bf16);
    const size_t q_elems = static_cast<size_t>(s.heads) * s.rows * s.depth;
    const size_t kv_elems =
        static_cast<size_t>(s.heads) * s.cache_len * s.depth;
    std::vector<uint16_t> q_bits(q_elems, 0);
    for (int h = 0; h < s.heads; ++h) {
      for (int r = 0; r < s.rows; ++r) {
        q_bits[(static_cast<size_t>(h) * s.rows + r) * s.depth] =
            cfg.bf16 ? FloatToBf16Bits(1.0f) : FloatToHalfBits(1.0f);
      }
    }
    std::vector<uint16_t> k_bits(kv_elems, 0);
    std::vector<uint16_t> v_bits(kv_elems, 0);
    const uint16_t bg_h = FloatToHalfBits(-12.5f);
    for (int h = 0; h < s.heads; ++h) {
      for (int j = 1; j < s.cache_len; ++j) {
        const size_t base =
            (static_cast<size_t>(h) * s.cache_len + j) * s.depth;
        k_bits[base] = bg_h;
        for (int d = 0; d < s.depth; ++d) {
          v_bits[base + d] =
              FloatToHalfBits(4.0f + 0.125f * static_cast<float>(d % 8));
        }
      }
    }
    const std::vector<uint8_t> mask(
        static_cast<size_t>(s.mask_rows) * s.cache_len, 1);
    auto d_q = Upload(q_bits);
    auto d_k = Upload(k_bits);
    auto d_v = Upload(v_bits);
    auto d_mask = Upload(mask);
    auto d_out = AllocateCuda(q_elems * sizeof(uint16_t));
    auto d_ws = AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&s));
    ASSERT_EQ(cudaMemset(d_out.get(), 0xff, q_elems * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                  &s, d_q.get(), cfg.bf16, d_k.get(), d_v.get(), nullptr,
                  nullptr, static_cast<const bool*>(d_mask.get()), -1.0e4f,
                  d_out.get(), d_ws.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> out_bits(q_elems);
    ASSERT_EQ(cudaMemcpy(out_bits.data(), d_out.get(),
                         q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    const double bg_mass =
        static_cast<double>(s.cache_len - 1) * std::exp(-12.5);
    const double frac = bg_mass / (1.0 + bg_mass);
    const double tol = cfg.bf16 ? 1.5e-2 : 2.0e-3;
    for (const int h : {0, s.heads - 1}) {
      for (const int r : {0, s.rows - 1}) {
        for (int d = 0; d < s.depth; ++d) {
          const uint16_t bits =
              out_bits[(static_cast<size_t>(h) * s.rows + r) * s.depth + d];
          const double got =
              cfg.bf16 ? Bf16BitsToFloat(bits) : HalfBitsToFloat(bits);
          const double expected =
              frac * (4.0 + 0.125 * static_cast<double>(d % 8));
          ASSERT_TRUE(std::isfinite(got));
          EXPECT_LE(std::fabs(got - expected), tol * std::max(expected, 1e-6))
              << "h=" << h << " r=" << r << " d=" << d;
        }
      }
    }
  }

  // Case 2: BF16 D=256 FP32 score accumulation (partial sums +/-65536 cancel to
  // 0 instead of overflowing FP16 to NaN, and +/-16128 preserves +/-1.5).
  {
    const LiteRtNvidiaAttentionShape s = {1, 128, 128, 256, 64, 0};
    const size_t q_elems = static_cast<size_t>(s.rows) * s.depth;
    const size_t kv_elems = static_cast<size_t>(s.cache_len) * s.depth;
    std::vector<uint16_t> q_bits(q_elems, 0);
    std::vector<uint16_t> k_bits(kv_elems, 0);
    std::vector<uint16_t> v_bits(kv_elems, 0);
    for (int r = 0; r < s.rows; ++r) {
      const size_t base = static_cast<size_t>(r) * s.depth;
      q_bits[base + 128] = FloatToBf16Bits(1.0f);
      for (int d = 0; d < 128; ++d) {
        q_bits[base + d] = FloatToBf16Bits(32.0f);
      }
    }
    for (int j = 0; j < s.cache_len; ++j) {
      const size_t base = static_cast<size_t>(j) * s.depth;
      const bool pos = (j % 2) == 0;
      k_bits[base + 128] = FloatToHalfBits(pos ? 1.5f : -1.5f);
      for (int d = 0; d < 64; ++d) {
        k_bits[base + d] = FloatToHalfBits(32.0f);
      }
      for (int d = 64; d < 128; ++d) {
        k_bits[base + d] = FloatToHalfBits(-32.0f);
      }
      const uint16_t vh = FloatToHalfBits(pos ? 4.0f : -4.0f);
      for (int d = 0; d < s.depth; ++d) {
        v_bits[base + d] = vh;
      }
    }
    const std::vector<uint8_t> mask(
        static_cast<size_t>(s.mask_rows) * s.cache_len, 1);
    auto d_q = Upload(q_bits);
    auto d_k = Upload(k_bits);
    auto d_v = Upload(v_bits);
    auto d_mask = Upload(mask);
    auto d_out = AllocateCuda(q_elems * sizeof(uint16_t));
    auto d_ws = AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&s));
    ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                  &s, d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(), nullptr,
                  nullptr, static_cast<const bool*>(d_mask.get()), -1.0e4f,
                  d_out.get(), d_ws.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> out_bits(q_elems);
    ASSERT_EQ(cudaMemcpy(out_bits.data(), d_out.get(),
                         q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    const double w_pos = std::exp(1.5) / (std::exp(1.5) + std::exp(-1.5));
    const double expected = 4.0 * w_pos - 4.0 * (1.0 - w_pos);
    for (int r = 0; r < s.rows; ++r) {
      for (int d = 0; d < s.depth; ++d) {
        const double got =
            Bf16BitsToFloat(out_bits[static_cast<size_t>(r) * s.depth + d]);
        ASSERT_TRUE(std::isfinite(got)) << "r=" << r << " d=" << d;
        EXPECT_LE(std::fabs(got - expected), 1.5e-2 * std::fabs(expected))
            << "r=" << r << " d=" << d;
      }
    }
  }
}

TEST(TiledAttentionTest, TimesPrefillShapes) {
  if (std::getenv("TILED_ATTENTION_TIMING") == nullptr ||
      !LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Set TILED_ATTENTION_TIMING=1 on a capable GPU.";
  }
  for (const int cache_len : {1024, 32768, 131072}) {
    const LiteRtNvidiaAttentionShape shape = {8, 1024, 1024, 512, cache_len, 0};
    const size_t q_elems =
        static_cast<size_t>(shape.heads) * shape.rows * shape.depth;
    const size_t kv_elems =
        static_cast<size_t>(shape.heads) * shape.cache_len * shape.depth;
    const size_t mask_elems =
        static_cast<size_t>(shape.mask_rows) * shape.cache_len;
    std::vector<uint16_t> q(q_elems, FloatToBf16Bits(0.25f));
    std::vector<uint16_t> kv(kv_elems, FloatToHalfBits(0.125f));
    std::vector<uint8_t> mask(mask_elems, 0);
    for (int r = 0; r < shape.mask_rows; ++r) {
      const int vis = cache_len - shape.mask_rows + r;
      for (int c = 0; c <= vis && c < cache_len; ++c) {
        mask[static_cast<size_t>(r) * cache_len + c] = 1;
      }
    }
    auto d_q = Upload(q);
    auto d_k = Upload(kv);
    auto d_v = Upload(kv);
    auto d_mask = Upload(mask);
    auto d_out = AllocateCuda(q_elems * sizeof(uint16_t));
    auto d_ws = AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape));
    for (const int32_t fast_mask : {0, 1}) {
      ScopedFastMask mask_guard(fast_mask);
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchTiledAttention(
            &shape, d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(), nullptr,
            nullptr, static_cast<const bool*>(d_mask.get()), -1.0e4f,
            d_out.get(), d_ws.get(), nullptr);
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      const int iters = cache_len >= 131072 ? 5 : 10;
      cudaEventRecord(start);
      for (int i = 0; i < iters; ++i) ASSERT_EQ(launch(), cudaSuccess);
      cudaEventRecord(stop);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      std::printf("D=512 bf16 cache=%6d fast_mask=%d  %9.1f us\n", cache_len,
                  fast_mask, ms * 1000.0f / iters);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    }
  }
}

TEST(TiledAttentionTest, DISABLED_BenchmarkPrefill) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  for (const int heads : {1, 2}) {
    for (const int cache_len : {4096, 65536, 131072, 262144}) {
      const LiteRtNvidiaAttentionShape shape = {heads, 8192,      1024,
                                                512,   cache_len, 0};
      const size_t q_elems =
          static_cast<size_t>(shape.heads) * shape.rows * shape.depth;
      const size_t kv_elems =
          static_cast<size_t>(shape.heads) * shape.cache_len * shape.depth;
      const size_t mask_elems =
          static_cast<size_t>(shape.mask_rows) * shape.cache_len;
      std::vector<uint16_t> q(q_elems, FloatToBf16Bits(0.125f));
      std::vector<uint8_t> mask(mask_elems, 0);
      for (int r = 0; r < shape.mask_rows; ++r) {
        const int vis = cache_len - shape.mask_rows + r;
        if (vis >= 0) {
          std::fill_n(mask.begin() + static_cast<size_t>(r) * cache_len,
                      std::min(vis + 1, cache_len), 1);
        }
      }
      auto d_q = Upload(q);
      auto d_k = AllocateCuda(kv_elems * sizeof(uint16_t));
      auto d_v = AllocateCuda(kv_elems * sizeof(uint16_t));
      auto d_mask = Upload(mask);
      auto d_out = AllocateCuda(q_elems * sizeof(uint16_t));
      auto d_ws =
          AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape));
      ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);
      ASSERT_EQ(cudaMemset(d_k.get(), 0x30, kv_elems * sizeof(uint16_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(d_v.get(), 0x30, kv_elems * sizeof(uint16_t)),
                cudaSuccess);

      cudaEvent_t start = nullptr, stop = nullptr;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
      const int iters = cache_len >= 131072 ? 5 : 15;
      struct Mode {
        int32_t fast_block_mask;
        int32_t reg_stage;
      };
      const Mode modes[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
      for (const Mode mode : modes) {
        const ScopedFastBlockMask block_guard(mode.fast_block_mask);
        const ScopedRegStage reg_guard(mode.reg_stage);
        auto launch = [&]() {
          return LiteRtNvidiaLaunchTiledAttention(
              &shape, d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(), nullptr,
              nullptr, static_cast<const bool*>(d_mask.get()), -1.0e4f,
              d_out.get(), d_ws.get(), nullptr);
        };
        ASSERT_EQ(launch(), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
        for (int i = 0; i < iters; ++i) ASSERT_EQ(launch(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        std::printf(
            "TILED_BENCH d=512 h=%d r=8192 mask=1024 seq=%6d "
            "FAST_BLOCK_MASK=%d REG_STAGE=%d  %8.2f ms/call\n",
            heads, cache_len, mode.fast_block_mask, mode.reg_stage, ms / iters);
      }
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    }
  }
}

// Launches `test_case` from an overwritten output and workspace and returns
// both as the launch left them.
void LaunchTiledCase(const Case& test_case, const Tensors& tensors,
                     LaunchResult* result) {
  const auto& shape = test_case.shape;
  ASSERT_TRUE(LiteRtNvidiaTiledAttentionSupports(&shape));
  const size_t out_bytes = tensors.q_bits.size() * sizeof(uint16_t);
  const size_t workspace_bytes =
      LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);
  auto d_q = Upload(tensors.q_bits);
  auto d_k = Upload(tensors.k_bits);
  auto d_v = Upload(tensors.v_bits);
  auto d_k_new = Upload(tensors.k_new_bits);
  auto d_v_new = Upload(tensors.v_new_bits);
  auto d_mask = Upload(tensors.mask);
  auto d_out = AllocateCuda(out_bytes);
  auto d_ws = AllocateCuda(workspace_bytes);
  ASSERT_TRUE(d_q && d_k && d_v && d_k_new && d_v_new && d_mask && d_out &&
              d_ws);
  ASSERT_EQ(cudaMemset(d_out.get(), kOutPoison, out_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_ws.get(), kWorkspacePoison, workspace_bytes),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                &shape, d_q.get(), test_case.bf16, d_k.get(), d_v.get(),
                shape.new_len > 0 ? d_k_new.get() : nullptr,
                shape.new_len > 0 ? d_v_new.get() : nullptr,
                test_case.mask_kind == MaskKind::kNone
                    ? nullptr
                    : static_cast<const bool*>(d_mask.get()),
                test_case.fill, d_out.get(), d_ws.get(), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  result->out.resize(tensors.q_bits.size());
  ASSERT_EQ(cudaMemcpy(result->out.data(), d_out.get(), out_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  result->workspace.resize(workspace_bytes);
  ASSERT_EQ(cudaMemcpy(result->workspace.data(), d_ws.get(), workspace_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
}

struct LptOrderCase {
  const char* name;
  Case test_case;
};

// Prefill launches over FP16 caches: chunks of several query heads on a head
// of keys (rows = groups x mask_rows) with many blocks and with few (which
// split over the tiles), mask periods of one block and of several, a ring
// cache with new keys, no mask, and masks with holes and with rows that see
// nothing.
std::vector<LptOrderCase> LptOrderCases() {
  return {
      {"causal_h2_g8_t1024_d512_bf16",
       {{2, 8192, 1024, 512, 4096, 0},
        MaskKind::kCausal,
        3000,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        true}},
      {"causal_h2_g4_t128_d512_long_cache_fp16",
       {{2, 512, 128, 512, 8192, 0},
        MaskKind::kCausal,
        8000,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        false}},
      {"causal_h3_g3_t192_d512_fp16",
       {{3, 576, 192, 512, 2048, 0},
        MaskKind::kCausal,
        1500,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        false}},
      {"causal_h1_g1_t256_d512_partial_tile_bf16",
       {{1, 256, 256, 512, 1000, 0},
        MaskKind::kCausal,
        700,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        true}},
      {"causal_h2_g16_t128_d512_holes_bf16",
       {{2, 2048, 128, 512, 4096, 0},
        MaskKind::kCausal,
        3000,
        0,
        7,
        -1,
        -1,
        -45824.0f,
        true}},
      {"causal_h2_g2_t128_d512_new_keys_blind_rows_bf16",
       {{2, 256, 128, 512, 256, 13},
        MaskKind::kCausal,
        95,
        0,
        0,
        3,
        90,
        -1.0e4f,
        true}},
      {"no_mask_h1_g1_t128_d512_fp16",
       {{1, 128, 128, 512, 700, 0},
        MaskKind::kNone,
        0,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        false}},
      {"ring_h2_g2_t256_d256_bf16",
       {{2, 512, 256, 256, 1152, 256},
        MaskKind::kRing,
        3000,
        1024,
        0,
        -1,
        -1,
        -INFINITY,
        true}},
      {"ring_h4_g2_t128_d256_holes_blind_rows_fp16",
       {{4, 256, 128, 256, 1152, 100},
        MaskKind::kRing,
        2000,
        1024,
        5,
        7,
        110,
        -45824.0f,
        false}},
      {"causal_h3_g3_t256_d256_fp16",
       {{3, 768, 256, 256, 2048, 0},
        MaskKind::kCausal,
        1200,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        false}},
  };
}

struct Int8LptOrderCase {
  const char* name;
  Case test_case;
  LiteRtNvidiaInt8CacheParams params;
};

// The same over INT8 caches: a padded chunk of several query heads on a head
// of keys, and short chunks that split over the tiles.
std::vector<Int8LptOrderCase> Int8LptOrderCases() {
  return {
      {"causal_h2_g4_t1024_padded_bf16",
       {{2, 4096, 1024, 512, 2048, 0},
        MaskKind::kCausal,
        600,
        0,
        0,
        -1,
        901,
        -1.0e30f,
        true},
       {0.002f, 3, 0.03f, -5, /*value_columns=*/true}},
      {"causal_h1_g16_t128_bf16",
       {{1, 2048, 128, 512, 4992, 0},
        MaskKind::kCausal,
        3333,
        0,
        0,
        -1,
        -1,
        -1.0e30f,
        true},
       {0.002f, 0, 0.03f, 0, /*value_columns=*/true}},
      {"causal_h1_g8_t128_blind_rows_fp16",
       {{1, 1024, 128, 512, 2048, 0},
        MaskKind::kCausal,
        1500,
        0,
        0,
        3,
        100,
        -INFINITY,
        false},
       {0.002f, 3, 0.03f, -5, /*value_columns=*/true}},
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
  cudaEvent_t start = nullptr, stop = nullptr;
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

struct ScopedLptOrder {
  explicit ScopedLptOrder(int32_t enabled) {
    LiteRtNvidiaSetTiledAttnLptOrder(enabled);
  }
  ~ScopedLptOrder() { LiteRtNvidiaSetTiledAttnLptOrder(-1); }
  ScopedLptOrder(const ScopedLptOrder&) = delete;
  ScopedLptOrder& operator=(const ScopedLptOrder&) = delete;
};

// A launch that starts the last block of every mask period first leaves the
// bits of one that starts the blocks in ascending order, in the output and
// in the whole workspace (the bitmaps and the partial sums of the splits).
TEST(TiledAttentionTest, LptOrderMatchesAscendingBitForBit) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  const bool default_order = LiteRtNvidiaTiledAttnLptOrderEnabled();
  if (std::getenv("LITERT_NVIDIA_TILED_ATTN_LPT_ORDER") == nullptr) {
    EXPECT_TRUE(default_order);
  }
  {
    const ScopedLptOrder off(0);
    EXPECT_FALSE(LiteRtNvidiaTiledAttnLptOrderEnabled());
  }
  EXPECT_EQ(LiteRtNvidiaTiledAttnLptOrderEnabled(), default_order);
  {
    const ScopedLptOrder on(1);
    EXPECT_TRUE(LiteRtNvidiaTiledAttnLptOrderEnabled());
  }
  EXPECT_EQ(LiteRtNvidiaTiledAttnLptOrderEnabled(), default_order);

  // The cases of LptOrderCases, and more heads and more query heads on a head
  // of keys: one head of sixteen groups, eight heads of eight groups and of
  // one, an odd number of heads whose blocks split over the tiles, and both
  // sources without a mask.
  std::vector<LptOrderCase> cases = LptOrderCases();
  const LptOrderCase more[] = {
      {"causal_h1_g16_t192_d512_bf16",
       {{1, 3072, 192, 512, 1024, 0},
        MaskKind::kCausal,
        800,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        true}},
      {"causal_h8_g8_t192_d512_padded_fp16",
       {{8, 1536, 192, 512, 1024, 0},
        MaskKind::kCausal,
        700,
        0,
        0,
        -1,
        150,
        -1.0e4f,
        false}},
      {"ring_h8_g1_t256_d256_fp16",
       {{8, 256, 256, 256, 1152, 256},
        MaskKind::kRing,
        5000,
        1024,
        0,
        -1,
        -1,
        -1.0e4f,
        false}},
      {"causal_h3_g2_t128_d512_long_cache_bf16",
       {{3, 256, 128, 512, 8192, 0},
        MaskKind::kCausal,
        8000,
        0,
        3,
        -1,
        -1,
        -1.0e4f,
        true}},
      {"no_mask_h2_g3_t256_d512_bf16",
       {{2, 768, 256, 512, 1500, 0},
        MaskKind::kNone,
        0,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        true}},
      {"no_mask_h3_g2_t256_d256_new_keys_fp16",
       {{3, 512, 256, 256, 1152, 256},
        MaskKind::kNone,
        0,
        0,
        0,
        -1,
        -1,
        -1.0e4f,
        false}},
  };
  cases.insert(cases.end(), std::begin(more), std::end(more));
  for (const LptOrderCase& order_case : cases) {
    SCOPED_TRACE(order_case.name);
    const Tensors tensors = MakeTensors(order_case.test_case);
    LaunchResult lpt, ascending;
    {
      const ScopedLptOrder on(1);
      ASSERT_NO_FATAL_FAILURE(
          LaunchTiledCase(order_case.test_case, tensors, &lpt));
    }
    {
      const ScopedLptOrder off(0);
      ASSERT_NO_FATAL_FAILURE(
          LaunchTiledCase(order_case.test_case, tensors, &ascending));
    }
    ASSERT_EQ(lpt.out.size(), ascending.out.size());
    EXPECT_EQ(std::memcmp(lpt.out.data(), ascending.out.data(),
                          lpt.out.size() * sizeof(uint16_t)),
              0);
    ASSERT_EQ(lpt.workspace.size(), ascending.workspace.size());
    EXPECT_EQ(std::memcmp(lpt.workspace.data(), ascending.workspace.data(),
                          lpt.workspace.size()),
              0);
    ExpectMatchesReference(order_case.test_case, tensors, lpt.out,
                           /*blind_rows=*/true);
  }
  for (const Int8LptOrderCase& order_case : Int8LptOrderCases()) {
    SCOPED_TRACE(order_case.name);
    LaunchResult lpt, ascending;
    {
      const ScopedLptOrder on(1);
      ASSERT_NO_FATAL_FAILURE(
          RunInt8Case(order_case.test_case, order_case.params, &lpt));
    }
    {
      const ScopedLptOrder off(0);
      ASSERT_NO_FATAL_FAILURE(
          RunInt8Case(order_case.test_case, order_case.params, &ascending));
    }
    ASSERT_EQ(lpt.out.size(), ascending.out.size());
    EXPECT_EQ(std::memcmp(lpt.out.data(), ascending.out.data(),
                          lpt.out.size() * sizeof(uint16_t)),
              0);
    ASSERT_EQ(lpt.workspace.size(), ascending.workspace.size());
    EXPECT_EQ(std::memcmp(lpt.workspace.data(), ascending.workspace.data(),
                          lpt.workspace.size()),
              0);
  }
}

// Times the launches of the chunks of a prompt under a causal mask, with the
// blocks in ascending order and with the last block of every mask period
// first: 1024 query rows for each of `group` query heads on each of `heads`
// heads of keys, at position p0 of a cache of `seq` keys, where mask row t
// sees keys [0, p0 + t]. The order matters to a launch that fills the device
// more than once. The last point is a chunk of a sliding window: a ring cache
// followed by the chunk's keys.
TEST(TiledAttentionTest, DISABLED_BenchmarkLptOrder) {
  if (!LiteRtNvidiaTiledAttentionAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 100 KB of "
                    "shared memory per block.";
  }
  constexpr int kTokens = 1024;
  struct Geometry {
    int heads;
    int group;
    int depth;
  };
  const Geometry geometries[] = {{2, 8, 512}, {4, 6, 256}, {8, 2, 256}};
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  // The graph of a launch holds its grid, so each order is captured anew.
  const auto time_orders = [&](const auto& launch, double* ascending_us,
                               double* lpt_us) {
    {
      const ScopedLptOrder off(0);
      ASSERT_NO_FATAL_FAILURE(MedianGraphMicros(stream, launch, ascending_us));
    }
    const ScopedLptOrder on(1);
    ASSERT_NO_FATAL_FAILURE(MedianGraphMicros(stream, launch, lpt_us));
  };
  for (const Geometry& geometry : geometries) {
    for (const int seq : {2048, 65536}) {
      const LiteRtNvidiaAttentionShape shape = {geometry.heads,
                                                geometry.group * kTokens,
                                                kTokens,
                                                geometry.depth,
                                                seq,
                                                0};
      ASSERT_TRUE(LiteRtNvidiaTiledAttentionSupports(&shape));
      const size_t q_elems =
          static_cast<size_t>(shape.heads) * shape.rows * shape.depth;
      const size_t kv_bytes = static_cast<size_t>(shape.heads) *
                              shape.cache_len * shape.depth * sizeof(uint16_t);
      const std::vector<uint16_t> q(q_elems, FloatToBf16Bits(0.125f));
      std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * seq);
      auto d_q = Upload(q);
      auto d_k = AllocateCuda(kv_bytes);
      auto d_v = AllocateCuda(kv_bytes);
      auto d_mask = AllocateCuda(mask.size());
      auto d_out = AllocateCuda(q_elems * sizeof(uint16_t));
      auto d_ws =
          AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape));
      ASSERT_TRUE(d_q && d_k && d_v && d_mask && d_out && d_ws);
      ASSERT_EQ(cudaMemset(d_k.get(), 0x30, kv_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(d_v.get(), 0x30, kv_bytes), cudaSuccess);
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchTiledAttention(
            &shape, d_q.get(), /*q_bf16=*/true, d_k.get(), d_v.get(), nullptr,
            nullptr, static_cast<const bool*>(d_mask.get()), -1.0e4f,
            d_out.get(), d_ws.get(), stream);
      };
      for (const int p0 : {0, 1024, 2048, 4096, 8192, 16384, 32768, 63488}) {
        // A prompt leaves the last chunk of the cache free.
        if (p0 >= seq - kTokens) continue;
        std::fill(mask.begin(), mask.end(), 0);
        for (int t = 0; t < kTokens; ++t) {
          std::fill_n(mask.begin() + static_cast<size_t>(t) * seq, p0 + t + 1,
                      1);
        }
        ASSERT_EQ(cudaMemcpy(d_mask.get(), mask.data(), mask.size(),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        double ascending_us = 0.0;
        double lpt_us = 0.0;
        ASSERT_NO_FATAL_FAILURE(time_orders(launch, &ascending_us, &lpt_us));
        std::printf(
            "TILED_LPT_BENCH d=%d h=%d group=%d mask=%d seq=%6d p0=%5d  "
            "ascending %9.2f us  lpt %9.2f us  lpt/ascending %.3f\n",
            geometry.depth, geometry.heads, geometry.group, kTokens, seq, p0,
            ascending_us, lpt_us, lpt_us / ascending_us);
        std::fflush(stdout);
      }
    }
  }
  {
    constexpr int kWindow = 1024;
    constexpr int kPosition = 4096;
    const Case ring = {{8, 2 * kTokens, kTokens, 256, kWindow + 128, kTokens},
                       MaskKind::kRing,
                       kPosition,
                       kWindow,
                       0,
                       -1,
                       -1,
                       -1.0e4f,
                       true};
    ASSERT_TRUE(LiteRtNvidiaTiledAttentionSupports(&ring.shape));
    const Tensors tensors = MakeTensors(ring);
    auto d_q = Upload(tensors.q_bits);
    auto d_k = Upload(tensors.k_bits);
    auto d_v = Upload(tensors.v_bits);
    auto d_k_new = Upload(tensors.k_new_bits);
    auto d_v_new = Upload(tensors.v_new_bits);
    auto d_mask = Upload(tensors.mask);
    auto d_out = AllocateCuda(tensors.q_bits.size() * sizeof(uint16_t));
    auto d_ws =
        AllocateCuda(LiteRtNvidiaTiledAttentionWorkspaceBytes(&ring.shape));
    ASSERT_TRUE(d_q && d_k && d_v && d_k_new && d_v_new && d_mask && d_out &&
                d_ws);
    const auto launch = [&]() {
      return LiteRtNvidiaLaunchTiledAttention(
          &ring.shape, d_q.get(), ring.bf16, d_k.get(), d_v.get(),
          d_k_new.get(), d_v_new.get(), static_cast<const bool*>(d_mask.get()),
          ring.fill, d_out.get(), d_ws.get(), stream);
    };
    double ascending_us = 0.0;
    double lpt_us = 0.0;
    ASSERT_NO_FATAL_FAILURE(time_orders(launch, &ascending_us, &lpt_us));
    std::printf(
        "TILED_LPT_BENCH d=256 h=8 group=2 mask=%d ring=%d new=%d p0=%5d  "
        "ascending %9.2f us  lpt %9.2f us  lpt/ascending %.3f\n",
        kTokens, ring.shape.cache_len, kTokens, kPosition, ascending_us, lpt_us,
        lpt_us / ascending_us);
    std::fflush(stdout);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
