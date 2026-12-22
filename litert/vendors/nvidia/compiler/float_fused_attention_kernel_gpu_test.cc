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

// The two kernels the float form of odml.fused_sdpa_cache_update runs on
// (float_fused_attention.h), chained as the graph builder chains them: the
// tiled attention over a ring cache followed by the chunk's own keys, then
// the cache update patch with the ring parameters the builder derives from
// the composite's (FusedRingWriteOf), which also forwards the attention. The
// attention is held to the host reference of the composite's decomposition
// and the caches, bit for bit, to the composite's ring write.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/compiler/cache_update_kernel.h"
#include "litert/vendors/nvidia/compiler/float_fused_attention.h"
#include "litert/vendors/nvidia/trtllm/general_attention_reference.h"
#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

namespace {

namespace ref = litert::nvidia::general_reference;

// A block the tiled kernels take: depth 256, whose blocks own 128 query rows,
// and a ring of whole tiles of 16 keys that is no power of two.
constexpr int kHeads = 2;
constexpr int kDepth = 256;
constexpr int kRing = 272;
constexpr int kTokens = 128;
constexpr float kFill = -10000.0f;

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

template <typename T>
std::vector<T> Download(const CudaAllocation& device, size_t count) {
  std::vector<T> host(count);
  EXPECT_EQ(cudaMemcpy(host.data(), device.get(), count * sizeof(T),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return host;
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
  const uint32_t bits =
      exponent == 31 ? sign | 0x7F800000 | (mantissa << 13)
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

// A chunk of kTokens tokens written at the composite's ring parameters: p0,
// the position of its first token, and p1, the position after its last.
struct Case {
  int rows;  // query rows per KV head, a multiple of kTokens
  int32_t p0;
  int32_t p1;
  bool bf16;  // the query's and the attention's type
};

struct Tensors {
  // As the kernels read them: the query [heads, rows, depth], the caches
  // [heads, ring, depth] (the values held as rows) and the chunk
  // [heads, tokens, depth], all FP16 but a BF16 query.
  std::vector<uint16_t> q_bits, k_bits, v_bits, k_new_bits, v_new_bits;
  // The values those bits hold.
  std::vector<float> q, k, v, k_new, v_new;
  // [tokens, ring + tokens]
  std::vector<uint8_t> mask;
};

Tensors MakeTensors(const Case& test_case) {
  uint32_t state = 2463534242u + static_cast<uint32_t>(test_case.rows) +
                   static_cast<uint32_t>(test_case.p0) * 31u;
  const auto next_bits = [&]() -> uint32_t {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  };
  const auto next = [&]() -> float {  // [-1, 1)
    return static_cast<float>(next_bits() >> 8) / 8388608.0f - 1.0f;
  };
  Tensors tensors;
  tensors.q_bits.resize(static_cast<size_t>(kHeads) * test_case.rows * kDepth);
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
  const auto fill = [&](int length, float scale, std::vector<uint16_t>* bits,
                        std::vector<float>* values) {
    bits->resize(static_cast<size_t>(kHeads) * length * kDepth);
    values->resize(bits->size());
    for (size_t i = 0; i < bits->size(); ++i) {
      (*bits)[i] = FloatToHalfBits(scale * next());
      (*values)[i] = HalfBitsToFloat((*bits)[i]);
    }
  };
  fill(kRing, 0.5f, &tensors.k_bits, &tensors.k);
  fill(kRing, 4.0f, &tensors.v_bits, &tensors.v);
  fill(kTokens, 0.5f, &tensors.k_new_bits, &tensors.k_new);
  fill(kTokens, 4.0f, &tensors.v_new_bits, &tensors.v_new);

  // Token t sees about three in four of the cached keys and the chunk's
  // tokens up to itself: every row sees a key.
  const int keys = kRing + kTokens;
  tensors.mask.assign(static_cast<size_t>(kTokens) * keys, 0);
  for (int t = 0; t < kTokens; ++t) {
    uint8_t* row = tensors.mask.data() + static_cast<size_t>(t) * keys;
    for (int j = 0; j < kRing; ++j) {
      row[j] = (next_bits() >> 9) % 4 != 0 ? 1 : 0;
    }
    for (int j = 0; j <= t; ++j) {
      row[kRing + j] = 1;
    }
  }
  return tensors;
}

// The caches the composite leaves (trtllm/general_attention.h, the ring
// write): of the chunk's n = clamp(p1 - p0, 0, tokens) valid tokens, token t
// in slot (p0 + t) % ring, none when p0 < 0. `cache` and `chunk` are rows
// [heads, ., depth].
std::vector<uint16_t> RingWritten(const std::vector<uint16_t>& cache,
                                  const std::vector<uint16_t>& chunk,
                                  int64_t p0, int64_t p1) {
  std::vector<uint16_t> written = cache;
  if (p0 < 0) {
    return written;
  }
  const int64_t valid =
      std::min<int64_t>(std::max<int64_t>(p1 - p0, 0), kTokens);
  for (int h = 0; h < kHeads; ++h) {
    for (int64_t t = 0; t < valid; ++t) {
      const int64_t slot = (p0 + t) % kRing;
      std::copy_n(
          chunk.begin() + (static_cast<size_t>(h) * kTokens + t) * kDepth,
          kDepth,
          written.begin() + (static_cast<size_t>(h) * kRing + slot) * kDepth);
    }
  }
  return written;
}

void RunCase(const Case& test_case) {
  SCOPED_TRACE(::testing::Message()
               << "rows=" << test_case.rows << " p0=" << test_case.p0
               << " p1=" << test_case.p1 << " bf16=" << test_case.bf16);
  const LiteRtNvidiaAttentionShape shape = {kHeads, test_case.rows, kTokens,
                                            kDepth, kRing,          kTokens};
  ASSERT_TRUE(LiteRtNvidiaTiledAttentionSupports(&shape));
  ASSERT_TRUE(LiteRtNvidiaTiledAttentionAvailable());
  const Tensors tensors = MakeTensors(test_case);
  const size_t out_elements = tensors.q_bits.size();
  const size_t cache_elements = tensors.k_bits.size();
  const size_t workspace_bytes =
      LiteRtNvidiaTiledAttentionWorkspaceBytes(&shape);
  ASSERT_GT(workspace_bytes, 0u);

  auto q_device = Upload(tensors.q_bits);
  auto k_device = Upload(tensors.k_bits);
  auto v_device = Upload(tensors.v_bits);
  auto k_new_device = Upload(tensors.k_new_bits);
  auto v_new_device = Upload(tensors.v_new_bits);
  auto mask_device = Upload(tensors.mask);
  auto out_device = AllocateCuda(out_elements * sizeof(uint16_t));
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_elements * sizeof(uint16_t)),
            cudaSuccess);
  // The attention reads the caches as they are before the chunk goes in.
  ASSERT_EQ(LiteRtNvidiaLaunchTiledAttention(
                &shape, q_device.get(), test_case.bf16, k_device.get(),
                v_device.get(), k_new_device.get(), v_new_device.get(),
                static_cast<const bool*>(mask_device.get()), kFill,
                out_device.get(), workspace.get(), /*stream=*/nullptr),
            cudaSuccess);

  // The cache update's parameters, as the builder's layers compute them from
  // the composite's: [0] the write position, [3] the rows written.
  const litert::nvidia::FusedRingWrite write =
      litert::nvidia::FusedRingWriteOf(test_case.p0, test_case.p1, kTokens);
  const std::vector<int32_t> params = {write.write, 0, 0, write.valid, 0, 0, 0};
  auto params_device = Upload(params);
  auto patch_k = AllocateCuda(cache_elements * sizeof(uint16_t));
  auto patch_v = AllocateCuda(cache_elements * sizeof(uint16_t));
  auto forwarded = AllocateCuda(out_elements * sizeof(uint16_t));
  ASSERT_NE(patch_k, nullptr);
  ASSERT_NE(patch_v, nullptr);
  ASSERT_NE(forwarded, nullptr);
  ASSERT_EQ(
      litert::nvidia::LaunchCacheUpdatePatch(
          k_device.get(), v_device.get(), k_new_device.get(),
          v_new_device.get(), static_cast<const int32_t*>(params_device.get()),
          kHeads, kRing, kTokens, kDepth, /*ring_buffer=*/true,
          /*transposed_value_cache=*/true, patch_k.get(), patch_v.get(),
          /*stream=*/nullptr, out_device.get(), forwarded.get(),
          out_elements * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // The attention against the decomposition's reference, over the old caches
  // followed by the chunk.
  const std::vector<uint16_t> out_bits =
      Download<uint16_t>(out_device, out_elements);
  ref::Caches caches;
  caches.heads = kHeads;
  caches.len = kRing;
  caches.depth = kDepth;
  caches.bits = 0;
  caches.k = tensors.k;
  caches.v.resize(tensors.v.size());
  for (int h = 0; h < kHeads; ++h) {
    for (int j = 0; j < kRing; ++j) {
      for (int d = 0; d < kDepth; ++d) {
        caches.v[(static_cast<size_t>(h) * kDepth + d) * kRing + j] =
            tensors.v[(static_cast<size_t>(h) * kRing + j) * kDepth + d];
      }
    }
  }
  ref::AttentionCase attention;
  attention.kv_heads = kHeads;
  attention.rows = test_case.rows;
  attention.depth = kDepth;
  attention.new_len = kTokens;
  attention.mask_rows = kTokens;
  attention.bool_mask = true;
  const std::vector<float> mask(tensors.mask.begin(), tensors.mask.end());
  const std::vector<double> expected = ref::Attention(
      attention, caches, tensors.q, tensors.k_new, tensors.v_new, mask);
  ASSERT_EQ(expected.size(), out_elements);
  // The tolerances of the tiled kernels' own test.
  const double tolerance = test_case.bf16 ? 1.0e-2 : 1.5e-3;
  for (int row = 0; row < kHeads * test_case.rows; ++row) {
    double worst = 0.0;
    double scale = 1.0;
    for (int d = 0; d < kDepth; ++d) {
      const size_t i = static_cast<size_t>(row) * kDepth + d;
      const double value = test_case.bf16 ? Bf16BitsToFloat(out_bits[i])
                                          : HalfBitsToFloat(out_bits[i]);
      ASSERT_TRUE(std::isfinite(value)) << "row=" << row << " dim=" << d;
      worst = std::max(worst, std::fabs(value - expected[i]));
      scale = std::max(scale, std::fabs(expected[i]));
    }
    EXPECT_LE(worst, tolerance * scale) << "row=" << row;
  }
  // What reads the attention reads the copy the cache update forwards.
  EXPECT_EQ(Download<uint16_t>(forwarded, out_elements), out_bits);

  // The patches are the whole ring as the composite leaves it; the caches the
  // attention read are untouched.
  EXPECT_EQ(Download<uint16_t>(patch_k, cache_elements),
            RingWritten(tensors.k_bits, tensors.k_new_bits, test_case.p0,
                        test_case.p1));
  EXPECT_EQ(Download<uint16_t>(patch_v, cache_elements),
            RingWritten(tensors.v_bits, tensors.v_new_bits, test_case.p0,
                        test_case.p1));
  EXPECT_EQ(Download<uint16_t>(k_device, cache_elements), tensors.k_bits);
  EXPECT_EQ(Download<uint16_t>(v_device, cache_elements), tensors.v_bits);
}

TEST(FloatFusedAttentionKernelTest, WholeChunkWithoutWrap) {
  RunCase({kTokens, 3, 3 + kTokens, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, WholeChunkAcrossTheRingsEnd) {
  RunCase({kTokens, kRing - 5, kRing - 5 + kTokens, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, PartialChunk) {
  RunCase({kTokens, 40, 47, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, PartialChunkAcrossTheRingsEnd) {
  RunCase({kTokens, kRing - 3, kRing + 4, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, NegativePositionWritesNothing) {
  RunCase({kTokens, -1, kTokens - 1, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, EmptyChunkWritesNothing) {
  RunCase({kTokens, 20, 20, /*bf16=*/false});
  RunCase({kTokens, 20, 9, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, MoreThanTheChunkWritesTheChunk) {
  RunCase({kTokens, 10, 10 + 3 * kTokens, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, PositionPastTheRing) {
  RunCase({kTokens, 5 * kRing + 7, 5 * kRing + 7 + kTokens, /*bf16=*/false});
}

TEST(FloatFusedAttentionKernelTest, SeveralQueryHeadsPerKvHeadBf16) {
  RunCase({2 * kTokens, kRing - 60, kRing - 60 + kTokens, /*bf16=*/true});
  RunCase({4 * kTokens, 17, 17 + kTokens - 9, /*bf16=*/true});
}

}  // namespace
