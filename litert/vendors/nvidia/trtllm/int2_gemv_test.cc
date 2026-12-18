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

// The per-channel GEMV with its fused RMS norm against a double-precision
// reference, and against the plain kernel over rows normed on the host.

#include "litert/vendors/nvidia/trtllm/int2_gemv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

namespace {

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, bytes);
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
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
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

int DecodeInt4(const std::vector<uint8_t>& packed, size_t index) {
  const int nibble = (packed[index / 2] >> (4 * (index % 2))) & 15;
  return (nibble ^ 8) - 8;
}

// A deterministic pseudo-random float in [-1, 1).
struct Random {
  uint32_t state;
  float Next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
};

struct Case {
  int rows;
  int input_size;
  int output_size;
};

TEST(Int2GemvTest, NormedPerChannelGemvMatchesReference) {
  const Case cases[] = {
      {1, 256, 40}, {3, 3840, 72}, {8, 4096, 24}, {2, 8192, 16}};
  for (const Case& c : cases) {
    Random random{2463534242u +
                  static_cast<uint32_t>(c.rows * 7 + c.input_size)};
    std::vector<uint16_t> activation(static_cast<size_t>(c.rows) *
                                     c.input_size);
    for (size_t i = 0; i < activation.size(); ++i) {
      // Rows of different magnitude: the norm's factor differs per row.
      activation[i] = FloatToBf16Bits(
          random.Next() * (1.0f + static_cast<float>(i / c.input_size)));
    }
    std::vector<uint8_t> weights(static_cast<size_t>(c.output_size) *
                                 c.input_size / 2);
    for (auto& byte : weights) {
      byte = static_cast<uint8_t>(random.state >> 24);
      random.Next();
    }
    std::vector<uint16_t> scales(c.output_size);
    for (auto& scale : scales)
      scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(random.Next()));
    std::vector<float> norm_scale(c.input_size);
    for (auto& value : norm_scale) value = 1.0f + 0.5f * random.Next();
    const float eps = 1e-6f;
    const float multiplier = 1.5f;

    auto device_activation = AllocateCuda(activation.size() * 2);
    auto device_weights = AllocateCuda(weights.size());
    auto device_scales = AllocateCuda(scales.size() * 2);
    auto device_norm = AllocateCuda(norm_scale.size() * 4);
    auto device_output =
        AllocateCuda(static_cast<size_t>(c.rows) * c.output_size * 2);
    ASSERT_EQ(cudaMemcpy(device_activation.get(), activation.data(),
                         activation.size() * 2, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_weights.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_scales.get(), scales.data(), scales.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_norm.get(), norm_scale.data(),
                         norm_scale.size() * 4, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
            device_activation.get(),
            static_cast<const uint8_t*>(device_weights.get()),
            device_scales.get(), static_cast<const float*>(device_norm.get()),
            eps, multiplier, device_output.get(), 4, c.rows, c.input_size,
            c.output_size, nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> output(static_cast<size_t>(c.rows) * c.output_size);
    ASSERT_EQ(cudaMemcpy(output.data(), device_output.get(), output.size() * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    // The plain kernel over the rows normed on the host in double, rounded to
    // BF16: the fused kernel skips that rounding, so it is closer to the
    // reference than the plain path is.
    std::vector<uint16_t> normed(activation.size());
    std::vector<double> factor(c.rows);
    for (int r = 0; r < c.rows; ++r) {
      double squares = 0.0;
      for (int k = 0; k < c.input_size; ++k) {
        const double x = Bf16BitsToFloat(
            activation[static_cast<size_t>(r) * c.input_size + k]);
        squares += x * x;
      }
      factor[r] = 1.0 / std::sqrt(squares / c.input_size + eps) * multiplier;
      for (int k = 0; k < c.input_size; ++k) {
        const double x = Bf16BitsToFloat(
            activation[static_cast<size_t>(r) * c.input_size + k]);
        normed[static_cast<size_t>(r) * c.input_size + k] =
            FloatToBf16Bits(static_cast<float>(x * factor[r] * norm_scale[k]));
      }
    }
    for (int r = 0; r < c.rows; ++r) {
      double error = 0.0, norm = 0.0, plain_error = 0.0;
      for (int n = 0; n < c.output_size; ++n) {
        double expected = 0.0, plain = 0.0;
        for (int k = 0; k < c.input_size; ++k) {
          const int w =
              DecodeInt4(weights, static_cast<size_t>(n) * c.input_size + k);
          const double x = Bf16BitsToFloat(
              activation[static_cast<size_t>(r) * c.input_size + k]);
          expected += w * x * norm_scale[k];
          plain += w * static_cast<double>(Bf16BitsToFloat(
                           normed[static_cast<size_t>(r) * c.input_size + k]));
        }
        expected *= factor[r] * Bf16BitsToFloat(scales[n]);
        plain *= Bf16BitsToFloat(scales[n]);
        const double got =
            Bf16BitsToFloat(output[static_cast<size_t>(r) * c.output_size + n]);
        error += (got - expected) * (got - expected);
        plain_error += (plain - expected) * (plain - expected);
        norm += expected * expected;
      }
      // BF16 output rounding is about 1.7e-3 of a row's norm.
      EXPECT_LE(std::sqrt(error), 3.0e-3 * std::sqrt(norm))
          << "rows=" << c.rows << " input=" << c.input_size << " row=" << r;
      EXPECT_LE(std::sqrt(error),
                std::sqrt(plain_error) + 3.0e-3 * std::sqrt(norm))
          << "the fused norm is no worse than the host-normed plain path";
    }
  }
}

TEST(Int2GemvTest, NormedLauncherRefusesOtherWidthsAndFallsBackWithoutScale) {
  const int rows = 1, input_size = 256, output_size = 8;
  std::vector<uint16_t> activation(input_size, FloatToBf16Bits(0.5f));
  std::vector<uint8_t> weights(
      static_cast<size_t>(output_size) * input_size / 2, 0x5a);
  std::vector<uint16_t> scales(output_size, FloatToBf16Bits(0.01f));
  auto device_activation = AllocateCuda(activation.size() * 2);
  auto device_weights = AllocateCuda(weights.size());
  auto device_scales = AllocateCuda(scales.size() * 2);
  auto device_norm = AllocateCuda(input_size * 4);
  auto device_output = AllocateCuda(output_size * 2);
  ASSERT_EQ(cudaMemcpy(device_activation.get(), activation.data(),
                       activation.size() * 2, cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_weights.get(), weights.data(), weights.size(),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_scales.get(), scales.data(), scales.size() * 2,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  // INT2 weights have no fused norm.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
                device_activation.get(),
                static_cast<const uint8_t*>(device_weights.get()),
                device_scales.get(),
                static_cast<const float*>(device_norm.get()), 1e-6f, 1.0f,
                device_output.get(), 2, rows, input_size, output_size, nullptr),
            cudaErrorInvalidValue);
  // A negative epsilon is no norm.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
                device_activation.get(),
                static_cast<const uint8_t*>(device_weights.get()),
                device_scales.get(),
                static_cast<const float*>(device_norm.get()), -1.0f, 1.0f,
                device_output.get(), 4, rows, input_size, output_size, nullptr),
            cudaErrorInvalidValue);
  // Without a scale vector the plain product runs.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
                device_activation.get(),
                static_cast<const uint8_t*>(device_weights.get()),
                device_scales.get(), nullptr, 1e-6f, 1.0f, device_output.get(),
                2, rows, input_size, output_size, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

struct ScopedAdaptiveTiles {
  explicit ScopedAdaptiveTiles(int32_t enabled) {
    LiteRtNvidiaSetSubbyteGemvAdaptiveTiles(enabled);
  }
  ~ScopedAdaptiveTiles() { LiteRtNvidiaSetSubbyteGemvAdaptiveTiles(-1); }
};

struct ScopedOutputsPerBlock {
  explicit ScopedOutputsPerBlock(int32_t outputs_per_block) {
    LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(outputs_per_block);
  }
  ~ScopedOutputsPerBlock() { LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(0); }
};

struct ScopedSubbyteGemvFlat {
  explicit ScopedSubbyteGemvFlat(int32_t enabled) {
    LiteRtNvidiaSetSubbyteGemvFlatForTest(enabled);
  }
  ~ScopedSubbyteGemvFlat() { LiteRtNvidiaSetSubbyteGemvFlatForTest(-1); }
};

TEST(Int2GemvTest, AdaptiveTilesMatchDefaultBitForBit) {
  struct ParityCase {
    int bit_width;
    int rows;
    int input_size;
    int output_size;
    bool normed;
  };
  const ParityCase cases[] = {
      // Adaptive OutputsPerBlock = 1 (output_size <= 384), 128 and 256 threads.
      {2, 1, 512, 256, false},
      {4, 1, 2048, 264, false},
      {8, 1, 4096, 264, false},
      {8, 1, 4096, 259, false},
      {4, 1, 4096, 264, true},
      {4, 1, 2048, 256, true},
      // Adaptive OutputsPerBlock = 2 (384 < output_size <= 2048).
      {2, 1, 512, 1280, false},
      {4, 1, 2048, 1280, false},
      {8, 1, 2048, 1280, false},
      {8, 1, 4096, 1281, false},
      {8, 1, 4096, 2048, false},
      {4, 1, 2048, 1280, true},
      {4, 1, 4096, 2048, true},
      // Fixed OutputsPerBlock = 8 (output_size > 2048) and multi-row verify.
      {2, 1, 512, 8192, false},
      {4, 1, 4096, 8192, false},
      {8, 1, 2048, 8192, false},
      {4, 1, 4096, 8192, true},
      {8, 2, 2048, 264, false},
      {4, 5, 4096, 1280, true},
  };

  for (const ParityCase& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "bits=" << c.bit_width << " rows=" << c.rows
                 << " in=" << c.input_size << " out=" << c.output_size
                 << " normed=" << c.normed);
    Random random{314159265u +
                  static_cast<uint32_t>(c.bit_width * 97 + c.rows * 31 +
                                        c.input_size + c.output_size * 7 +
                                        (c.normed ? 53 : 0))};
    std::vector<uint16_t> activation(static_cast<size_t>(c.rows) *
                                     c.input_size);
    for (auto& value : activation) {
      value = FloatToBf16Bits(random.Next() * 2.0f);
    }
    const size_t weight_bytes =
        static_cast<size_t>(c.output_size) * c.input_size * c.bit_width / 8;
    std::vector<uint8_t> weights(weight_bytes);
    for (auto& byte : weights) {
      byte = static_cast<uint8_t>(random.state >> 24);
      random.Next();
    }
    std::vector<uint16_t> scales(c.output_size);
    for (auto& scale : scales) {
      scale = FloatToBf16Bits(0.002f + 0.004f * std::fabs(random.Next()));
    }
    std::vector<float> norm_scale;
    if (c.normed) {
      norm_scale.resize(c.input_size);
      for (auto& value : norm_scale) {
        value = 0.8f + 0.4f * random.Next();
      }
    }

    auto d_act = AllocateCuda(activation.size() * sizeof(uint16_t));
    auto d_weights = AllocateCuda(weights.size());
    auto d_scales = AllocateCuda(scales.size() * sizeof(uint16_t));
    auto d_norm = c.normed ? AllocateCuda(norm_scale.size() * sizeof(float))
                           : CudaAllocation();
    const size_t out_bytes =
        static_cast<size_t>(c.rows) * c.output_size * sizeof(uint16_t);
    auto d_out_default = AllocateCuda(out_bytes);
    auto d_out_variant = AllocateCuda(out_bytes);

    ASSERT_EQ(cudaMemcpy(d_act.get(), activation.data(),
                         activation.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_weights.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_scales.get(), scales.data(),
                   scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    if (c.normed) {
      ASSERT_EQ(
          cudaMemcpy(d_norm.get(), norm_scale.data(),
                     norm_scale.size() * sizeof(float), cudaMemcpyHostToDevice),
          cudaSuccess);
    }

    const auto run_launch = [&](void* d_out, std::vector<uint8_t>* host_bytes) {
      ASSERT_EQ(cudaMemset(d_out, 0xa5, out_bytes), cudaSuccess);
      cudaError_t status = cudaSuccess;
      if (c.normed) {
        status = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
            d_act.get(), static_cast<const uint8_t*>(d_weights.get()),
            d_scales.get(), static_cast<const float*>(d_norm.get()), 1e-6f,
            1.25f, d_out, c.bit_width, c.rows, c.input_size, c.output_size,
            nullptr);
      } else {
        status = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
            d_act.get(), static_cast<const uint8_t*>(d_weights.get()),
            d_scales.get(), d_out, c.bit_width, c.rows, c.input_size,
            c.output_size, nullptr);
      }
      ASSERT_EQ(status, cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      host_bytes->resize(out_bytes);
      ASSERT_EQ(cudaMemcpy(host_bytes->data(), d_out, out_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    };

    std::vector<uint8_t> baseline;
    {
      ScopedAdaptiveTiles off(0);
      ASSERT_NO_FATAL_FAILURE(run_launch(d_out_default.get(), &baseline));
    }
    std::vector<uint8_t> adaptive;
    {
      ScopedAdaptiveTiles on(1);
      ASSERT_NO_FATAL_FAILURE(run_launch(d_out_variant.get(), &adaptive));
    }
    EXPECT_EQ(std::memcmp(adaptive.data(), baseline.data(), out_bytes), 0);

    if (c.rows == 1) {
      for (const int32_t tile : {1, 2, 4}) {
        std::vector<uint8_t> forced;
        ScopedOutputsPerBlock tile_guard(tile);
        ASSERT_NO_FATAL_FAILURE(run_launch(d_out_variant.get(), &forced));
        EXPECT_EQ(std::memcmp(forced.data(), baseline.data(), out_bytes), 0)
            << "outputs_per_block=" << tile;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The one-launch rotated group (LiteRtNvidiaLaunchRotatedGroupFused) against
// the launches it replaces: the rotation of each key
// (LiteRtNvidiaLaunchRotatedLinearRotation) and the group GEMV.

struct ScopedRotatedGroupFused {
  explicit ScopedRotatedGroupFused(int32_t enabled) {
    LiteRtNvidiaSetRotatedGroupFusedForTest(enabled);
  }
  ~ScopedRotatedGroupFused() { LiteRtNvidiaSetRotatedGroupFusedForTest(-1); }
};

struct ScopedRotatedGroupFusedDebug {
  ScopedRotatedGroupFusedDebug(int32_t help_after, uint32_t skip_tile_mask) {
    LiteRtNvidiaSetRotatedGroupFusedDebugForTest(help_after, skip_tile_mask);
  }
  ~ScopedRotatedGroupFusedDebug() {
    LiteRtNvidiaSetRotatedGroupFusedDebugForTest(-1, 0);
  }
};

struct ScopedRotatedGroupInline {
  explicit ScopedRotatedGroupInline(int32_t enabled) {
    LiteRtNvidiaSetRotatedGroupInlineForTest(enabled);
  }
  ~ScopedRotatedGroupInline() { LiteRtNvidiaSetRotatedGroupInlineForTest(-1); }
};

bool DeviceBytesEqual(const void* a, const void* b, size_t bytes) {
  std::vector<uint8_t> ha(bytes);
  std::vector<uint8_t> hb(bytes);
  EXPECT_EQ(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  return std::memcmp(ha.data(), hb.data(), bytes) == 0;
}

struct FusedKeySpec {
  int d;
  int two_stage;
  int tiles;  // 0: LiteRtNvidiaRotatedLinearRotationTiles
};

struct FusedMemberSpec {
  int key;
  int bit_width;
  int output_size;
  int centered;
  int output_fp32;
};

constexpr size_t kFusedSmemBudget = size_t{44} * 1024;
constexpr int kFusedStateWords = 4;

// A rotated group of one activation row on the device. Everything a launch
// writes exists twice: for the separate launches ("two") and for the fused
// launch, whose rotated rows, tile ranges and outputs can be filled with NaN
// bits first so that anything read too early, or not written, shows.
class FusedGroup {
 public:
  FusedGroup(int input_size, const std::vector<FusedKeySpec>& keys,
             const std::vector<FusedMemberSpec>& members, uint32_t seed,
             void* shared_state = nullptr)
      : input_size_(input_size) {
    Random random{seed};
    x_two_ = AllocateCuda(XBytes());
    x_fused_ = AllocateCuda(XBytes());
    for (const FusedKeySpec& spec : keys) {
      Key key;
      key.d = spec.d;
      key.two_stage = spec.two_stage;
      const LiteRtNvidiaRotatedLinearRotationShape shape = Shape(key);
      key.tiles = spec.tiles > 0
                      ? spec.tiles
                      : LiteRtNvidiaRotatedLinearRotationTiles(&shape);
      key.padded_tiles =
          (key.tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
          ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
      const int m = input_size / spec.d;
      key.rot_d =
          Upload(RandomFloats(random, static_cast<size_t>(spec.d) * spec.d,
                              std::sqrt(3.0f / spec.d)));
      if (spec.two_stage != 0) {
        key.rot_m = Upload(RandomFloats(random, static_cast<size_t>(m) * m,
                                        std::sqrt(3.0f / m)));
      }
      key.rotated_two = AllocateCuda(RotatedBytes());
      key.rotated_fused = AllocateCuda(RotatedBytes());
      key.ranges_two = AllocateCuda(RangeBytes(key));
      key.ranges_fused = AllocateCuda(RangeBytes(key));
      keys_.push_back(std::move(key));
    }
    for (const FusedMemberSpec& spec : members) {
      Member member;
      member.spec = spec;
      std::vector<uint8_t> weights(static_cast<size_t>(spec.output_size) *
                                   input_size * spec.bit_width / 8);
      for (uint8_t& byte : weights) {
        random.Next();
        byte = static_cast<uint8_t>(random.state >> 11);
      }
      member.weights = Upload(weights);
      std::vector<float> scales(spec.output_size);
      for (float& scale : scales) {
        scale = (0.5f + 0.5f * std::fabs(random.Next())) /
                (4.0f * std::sqrt(static_cast<float>(input_size)));
      }
      member.scales = Upload(scales);
      member.out_bytes =
          static_cast<size_t>(spec.output_size) *
          (spec.output_fp32 != 0 ? sizeof(float) : sizeof(uint16_t));
      member.out_two = AllocateCuda(member.out_bytes);
      member.out_fused = AllocateCuda(member.out_bytes);
      members_.push_back(std::move(member));
    }
    own_state_ = AllocateCuda(kFusedStateWords * sizeof(uint32_t));
    EXPECT_EQ(
        cudaMemset(own_state_.get(), 0, kFusedStateWords * sizeof(uint32_t)),
        cudaSuccess);
    state_ = shared_state != nullptr ? shared_state : own_state_.get();
    EXPECT_EQ(LiteRtNvidiaRotatedGroupFusedStateBytes(),
              kFusedStateWords * sizeof(uint32_t));

    for (const Key& key : keys_) {
      LiteRtNvidiaRotatedGroupKey fused = {};
      fused.rot_d = static_cast<const float*>(key.rot_d.get());
      fused.rot_m = static_cast<const float*>(key.rot_m.get());
      fused.rotated = static_cast<float*>(key.rotated_fused.get());
      fused.tile_ranges = static_cast<float*>(key.ranges_fused.get());
      fused.d = key.d;
      fused.two_stage = key.two_stage;
      fused.tiles = key.tiles;
      keys_fused_.push_back(fused);
    }
    for (const Member& member : members_) {
      const Key& key = keys_[member.spec.key];
      LiteRtNvidiaSubbyteGemvGroupMember gm = {};
      gm.num_tiles = key.tiles;
      gm.act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
      gm.packed_weights = static_cast<const uint8_t*>(member.weights.get());
      gm.scales = member.scales.get();
      gm.bit_width = member.spec.bit_width;
      gm.output_size = member.spec.output_size;
      gm.output_stride = member.spec.output_size;
      gm.output_offset = 0;
      gm.centered = member.spec.centered;
      gm.output_fp32 = member.spec.output_fp32;
      gm.activation = key.rotated_two.get();
      gm.tile_ranges = static_cast<const float*>(key.ranges_two.get());
      gm.output = member.out_two.get();
      members_two_.push_back(gm);
      gm.activation = key.rotated_fused.get();
      gm.tile_ranges = static_cast<const float*>(key.ranges_fused.get());
      gm.output = member.out_fused.get();
      members_fused_.push_back(gm);
    }
    SetInput(seed * 2654435761u + 1u);
  }

  int input_size() const { return input_size_; }
  int num_keys() const { return static_cast<int>(keys_.size()); }
  int num_members() const { return static_cast<int>(members_.size()); }
  int tiles() const {
    int tiles = 0;
    for (const Key& key : keys_) tiles += key.tiles;
    return tiles;
  }
  size_t XBytes() const { return static_cast<size_t>(input_size_) * 2; }
  void* x_two() const { return x_two_.get(); }
  void* x_fused() const { return x_fused_.get(); }
  void* out_two(int member) const { return members_[member].out_two.get(); }
  void* out_fused(int member) const { return members_[member].out_fused.get(); }
  size_t out_bytes(int member) const { return members_[member].out_bytes; }
  void* state() const { return state_; }
  const LiteRtNvidiaRotatedGroupKey* fused_keys() const {
    return keys_fused_.data();
  }
  const LiteRtNvidiaSubbyteGemvGroupMember* fused_members() const {
    return members_fused_.data();
  }

  // Whether the fused launch takes the group: at most 4 keys and 32 tiles,
  // every key the vectorized swizzled rotation within the shared memory.
  bool Supported() const {
    if (keys_.size() > 4 || tiles() > 32) return false;
    for (const Key& key : keys_) {
      const LiteRtNvidiaRotatedLinearRotationShape shape = Shape(key);
      LiteRtNvidiaRotatedLinearRotationPlan plan = {};
      if (!LiteRtNvidiaPlanRotatedLinearRotation(
              &shape, x_fused_.get(),
              static_cast<const float*>(key.rot_d.get()),
              static_cast<const float*>(key.rot_m.get()),
              key.rotated_fused.get(), key.tiles, kFusedSmemBudget, &plan) ||
          plan.swizzle == 0) {
        return false;
      }
    }
    return true;
  }

  // The same row for both sets.
  void SetInputBits(const std::vector<uint16_t>& bits) {
    ASSERT_EQ(bits.size(), static_cast<size_t>(input_size_));
    ASSERT_EQ(
        cudaMemcpy(x_two_.get(), bits.data(), XBytes(), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(x_fused_.get(), bits.data(), XBytes(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  void SetInput(uint32_t seed) {
    Random random{seed | 1u};
    std::vector<uint16_t> bits(input_size_);
    for (uint16_t& value : bits) value = FloatToBf16Bits(2.0f * random.Next());
    SetInputBits(bits);
  }

  // NaN bits into everything the fused launch is to write.
  void Poison() {
    for (const Key& key : keys_) {
      ASSERT_EQ(cudaMemset(key.rotated_fused.get(), 0xff, RotatedBytes()),
                cudaSuccess);
      ASSERT_EQ(cudaMemset(key.ranges_fused.get(), 0xff, RangeBytes(key)),
                cudaSuccess);
    }
    for (const Member& member : members_) {
      ASSERT_EQ(cudaMemset(member.out_fused.get(), 0xff, member.out_bytes),
                cudaSuccess);
    }
  }

  cudaError_t LaunchA(cudaStream_t stream) const {
    for (const Key& key : keys_) {
      const LiteRtNvidiaRotatedLinearRotationShape shape = Shape(key);
      const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearRotation(
          &shape, x_two_.get(), static_cast<const float*>(key.rot_d.get()),
          static_cast<const float*>(key.rot_m.get()), key.rotated_two.get(),
          static_cast<float*>(key.ranges_two.get()), key.tiles, stream);
      if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
  }

  cudaError_t LaunchB(cudaStream_t stream) const {
    return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
        members_two_.data(), num_members(), 1, input_size_, stream);
  }

  cudaError_t LaunchTwo(cudaStream_t stream) const {
    const cudaError_t status = LaunchA(stream);
    if (status != cudaSuccess) return status;
    return LaunchB(stream);
  }

  cudaError_t LaunchFused(cudaStream_t stream) const {
    return LiteRtNvidiaLaunchRotatedGroupFused(
        x_fused_.get(), keys_fused_.data(), num_keys(), members_fused_.data(),
        num_members(), 1, input_size_, state_, stream);
  }

  std::vector<uint32_t> State() const {
    std::vector<uint32_t> words(kFusedStateWords, 0xdeadbeefu);
    EXPECT_EQ(
        cudaMemcpy(words.data(), state_, kFusedStateWords * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        cudaSuccess);
    return words;
  }

  // The fused launch's rotated rows, tile ranges and outputs are those of
  // the separate launches, bit for bit. Waits for the device first.
  void ExpectFusedMatchesTwo() const {
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (size_t k = 0; k < keys_.size(); ++k) {
      const Key& key = keys_[k];
      EXPECT_TRUE(SameBytes(key.rotated_two.get(), key.rotated_fused.get(),
                            RotatedBytes()))
          << "rotated row of key " << k;
      EXPECT_TRUE(SameBytes(key.ranges_two.get(), key.ranges_fused.get(),
                            RangeBytes(key)))
          << "tile ranges of key " << k;
    }
    for (size_t m = 0; m < members_.size(); ++m) {
      const Member& member = members_[m];
      EXPECT_TRUE(SameBytes(member.out_two.get(), member.out_fused.get(),
                            member.out_bytes))
          << "output of member " << m;
    }
  }

  // The outputs of member `member` from the separate launches.
  std::vector<uint8_t> OutTwoBytes(int member) const {
    return Download(members_[member].out_two.get(), members_[member].out_bytes);
  }

 private:
  struct Key {
    int d = 0;
    int two_stage = 0;
    int tiles = 0;
    int padded_tiles = 0;
    CudaAllocation rot_d;
    CudaAllocation rot_m;
    CudaAllocation rotated_two;
    CudaAllocation rotated_fused;
    CudaAllocation ranges_two;
    CudaAllocation ranges_fused;
  };
  struct Member {
    FusedMemberSpec spec = {};
    CudaAllocation weights;
    CudaAllocation scales;
    size_t out_bytes = 0;
    CudaAllocation out_two;
    CudaAllocation out_fused;
  };

  LiteRtNvidiaRotatedLinearRotationShape Shape(const Key& key) const {
    return {1, input_size_, key.d, key.two_stage,
            kLiteRtNvidiaRotatedLinearRotationOutFp32};
  }
  size_t RotatedBytes() const {
    return static_cast<size_t>(input_size_) * sizeof(float);
  }
  static size_t RangeBytes(const Key& key) {
    return static_cast<size_t>(key.padded_tiles) * 2 * sizeof(float);
  }
  static std::vector<float> RandomFloats(Random& random, size_t count,
                                         float scale) {
    std::vector<float> values(count);
    for (float& value : values) value = scale * random.Next();
    return values;
  }
  template <typename T>
  static CudaAllocation Upload(const std::vector<T>& values) {
    CudaAllocation device = AllocateCuda(values.size() * sizeof(T));
    EXPECT_EQ(cudaMemcpy(device.get(), values.data(), values.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
  }
  static std::vector<uint8_t> Download(const void* device, size_t bytes) {
    std::vector<uint8_t> host(bytes);
    EXPECT_EQ(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }
  static bool SameBytes(const void* a, const void* b, size_t bytes) {
    return Download(a, bytes) == Download(b, bytes);
  }

  int input_size_;
  CudaAllocation x_two_;
  CudaAllocation x_fused_;
  std::vector<Key> keys_;
  std::vector<Member> members_;
  CudaAllocation own_state_;
  void* state_ = nullptr;
  std::vector<LiteRtNvidiaRotatedGroupKey> keys_fused_;
  std::vector<LiteRtNvidiaSubbyteGemvGroupMember> members_two_;
  std::vector<LiteRtNvidiaSubbyteGemvGroupMember> members_fused_;
};

// Waits for the streams' work. Past the deadline the process ends with a
// message instead of the test hanging until its timeout: launches that never
// finish cannot be cancelled.
void AwaitStreamsOrDie(const std::vector<cudaStream_t>& streams,
                       std::chrono::steady_clock::time_point deadline) {
  for (;;) {
    bool busy = false;
    for (cudaStream_t stream : streams) {
      const cudaError_t status = cudaStreamQuery(stream);
      if (status == cudaErrorNotReady) {
        busy = true;
      } else {
        ASSERT_EQ(status, cudaSuccess);
      }
    }
    if (!busy) return;
    if (std::chrono::steady_clock::now() > deadline) {
      std::fprintf(stderr,
                   "Fused launches did not finish before the deadline.\n");
      std::fflush(stderr);
      std::abort();
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

// Microseconds per call of `launch`: stream launches, and the same calls
// replayed in a CUDA graph (as TensorRT-RTX runs an engine).
struct FusedTiming {
  float stream_us = 0.0f;
  float graph_us = 0.0f;
};

FusedTiming TimeLaunches(
    const std::function<cudaError_t(cudaStream_t)>& launch) {
  FusedTiming timing;
  cudaStream_t stream = nullptr;
  EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (int i = 0; i < 50; ++i) EXPECT_EQ(launch(stream), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  EXPECT_EQ(cudaEventCreate(&start), cudaSuccess);
  EXPECT_EQ(cudaEventCreate(&stop), cudaSuccess);
  constexpr int kIterations = 200;
  EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
  for (int i = 0; i < kIterations; ++i) {
    EXPECT_EQ(launch(stream), cudaSuccess);
  }
  EXPECT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
  EXPECT_EQ(cudaEventSynchronize(stop), cudaSuccess);
  float ms = 0.0f;
  EXPECT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
  timing.stream_us = ms * 1000.0f / kIterations;

  constexpr int kGraphCalls = 20;
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  cudaError_t captured = cudaSuccess;
  for (int i = 0; i < kGraphCalls && captured == cudaSuccess; ++i) {
    captured = launch(stream);
  }
  EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  EXPECT_EQ(captured, cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  constexpr int kGraphIterations = 20;
  EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
  for (int i = 0; i < kGraphIterations; ++i) {
    EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  EXPECT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
  EXPECT_EQ(cudaEventSynchronize(stop), cudaSuccess);
  float graph_ms = 0.0f;
  EXPECT_EQ(cudaEventElapsedTime(&graph_ms, start, stop), cudaSuccess);
  timing.graph_us = graph_ms * 1000.0f / (kGraphIterations * kGraphCalls);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(stop), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  return timing;
}

// The fused launch of decode-shaped groups against the rotation launch and
// the group GEMV launch it replaces, in three rounds (the order of a round
// alternates). `helped` is the count of column tiles that GEMV blocks computed
// in place of tile CTAs: 0 unless the device left tile CTAs waiting.
void TimeFusedGroups() {
  struct TimedGroup {
    const char* name;
    int input_size;
    std::vector<FusedKeySpec> keys;
    std::vector<FusedMemberSpec> members;
  };
  const TimedGroup groups[] = {
      {"[2048] 2st d64 -> i4 2048", 2048, {{64, 1, 0}}, {{0, 4, 2048, 0, 0}}},
      {"[2048] 2st d64 -> i4 128", 2048, {{64, 1, 0}}, {{0, 4, 128, 0, 0}}},
      {"[2048] 2st d64 -> i4 256", 2048, {{64, 1, 0}}, {{0, 4, 256, 0, 0}}},
      {"[2048] 2st d64 -> i8 1280", 2048, {{64, 1, 0}}, {{0, 8, 1280, 0, 0}}},
      {"[2048] 2st d64 -> i2c 4096", 2048, {{64, 1, 0}}, {{0, 2, 4096, 1, 0}}},
      {"[2048] 1st d64 -> i4 2048", 2048, {{64, 0, 0}}, {{0, 4, 2048, 0, 0}}},
      {"[2048] 2st d64 -> 3 mixed",
       2048,
       {{64, 1, 0}},
       {{0, 2, 1024, 1, 0}, {0, 4, 512, 0, 0}, {0, 8, 256, 0, 0}}},
      {"[4096] 2st d64 -> i4 1024", 4096, {{64, 1, 0}}, {{0, 4, 1024, 0, 0}}},
      {"[4096] 2st d64 -> i8 264", 4096, {{64, 1, 0}}, {{0, 8, 264, 0, 0}}},
      {"[1024] 2st d32 -> i4 4096", 1024, {{32, 1, 0}}, {{0, 4, 4096, 0, 0}}},
      {"[2048] 2 keys -> 2 x i4",
       2048,
       {{64, 1, 0}, {64, 0, 0}},
       {{0, 4, 1024, 0, 0}, {1, 4, 1024, 0, 0}}},
  };
  std::printf(
      "fused rotated group, us per group (stream / graph), 3 rounds:\n");
  uint32_t seed = 777u;
  for (const TimedGroup& g : groups) {
    FusedGroup group(g.input_size, g.keys, g.members, ++seed);
    ASSERT_TRUE(group.Supported()) << g.name;
    const uint32_t helped_before = group.State()[2];
    const auto only_a = [&](cudaStream_t stream) {
      return group.LaunchA(stream);
    };
    const auto only_b = [&](cudaStream_t stream) {
      return group.LaunchB(stream);
    };
    const FusedTiming t_a = TimeLaunches(only_a);
    const FusedTiming t_b = TimeLaunches(only_b);
    std::printf("fused_group %-28s A=%5.2f/%5.2f  B=%5.2f/%5.2f\n", g.name,
                t_a.stream_us, t_a.graph_us, t_b.stream_us, t_b.graph_us);
    const auto two = [&](cudaStream_t stream) {
      return group.LaunchTwo(stream);
    };
    const auto fused = [&](cudaStream_t stream) {
      return group.LaunchFused(stream);
    };
    for (int round = 0; round < 3; ++round) {
      FusedTiming t_two;
      FusedTiming t_fused;
      if (round % 2 == 0) {
        t_two = TimeLaunches(two);
        t_fused = TimeLaunches(fused);
      } else {
        t_fused = TimeLaunches(fused);
        t_two = TimeLaunches(two);
      }
      std::printf(
          "fused_group %-28s tiles=%2d A+B %7.2f / %7.2f  fused %7.2f / %7.2f"
          "  ratio %.2f / %.2f\n",
          g.name, group.tiles(), t_two.stream_us, t_two.graph_us,
          t_fused.stream_us, t_fused.graph_us,
          t_fused.stream_us / t_two.stream_us,
          t_fused.graph_us / t_two.graph_us);
    }
    group.ExpectFusedMatchesTwo();
    const std::vector<uint32_t> state = group.State();
    EXPECT_EQ(state[0], 0u);
    EXPECT_EQ(state[1], 0u);
    std::printf("fused_group %-28s helped=%u\n", g.name,
                state[2] - helped_before);
  }
}

TEST(Int2GemvTest, TimesSubbyteGemvShapes) {
  if (std::getenv("INT2_GEMV_TIMING") == nullptr) {
    GTEST_SKIP() << "Set INT2_GEMV_TIMING=1 on a capable GPU.";
  }
  struct BenchCase {
    const char* name;
    int bit_width;
    int input_size;
    int output_size;
    int tiles[4];
    int num_tiles;
  };
  const BenchCase cases[] = {
      {"[4096->264] int8", 8, 4096, 264, {1, 2, 8, 0}, 3},
      {"[2048->1280] int8", 8, 2048, 1280, {2, 4, 8, 0}, 3},
      {"[2048->8192] int8", 8, 2048, 8192, {4, 8, 0, 0}, 2},
      {"[2048->8192] int4", 4, 2048, 8192, {4, 8, 0, 0}, 2},
  };
  for (const BenchCase& c : cases) {
    std::vector<uint16_t> activation(c.input_size, FloatToBf16Bits(0.25f));
    const size_t weight_bytes =
        static_cast<size_t>(c.output_size) * c.input_size * c.bit_width / 8;
    std::vector<uint8_t> weights(weight_bytes, 0x3cu);
    std::vector<uint16_t> scales(c.output_size, FloatToBf16Bits(0.01f));
    auto d_act = AllocateCuda(activation.size() * sizeof(uint16_t));
    auto d_weights = AllocateCuda(weights.size());
    auto d_scales = AllocateCuda(scales.size() * sizeof(uint16_t));
    auto d_out =
        AllocateCuda(static_cast<size_t>(c.output_size) * sizeof(uint16_t));
    ASSERT_EQ(cudaMemcpy(d_act.get(), activation.data(),
                         activation.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_weights.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_scales.get(), scales.data(),
                   scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);

    const auto benchmark_variant = [&](const char* label) {
      const auto launch = [&]() {
        return LiteRtNvidiaLaunchBf16SubbytePerChannelGemv(
            d_act.get(), static_cast<const uint8_t*>(d_weights.get()),
            d_scales.get(), d_out.get(), c.bit_width, c.input_size,
            c.output_size, nullptr);
      };
      for (int w = 0; w < 5; ++w) {
        ASSERT_EQ(launch(), cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
      constexpr int kIterations = 100;
      ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
      for (int i = 0; i < kIterations; ++i) {
        ASSERT_EQ(launch(), cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      std::printf("%-22s %-12s %7.2f us\n", c.name, label,
                  ms * 1000.0f / kIterations);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    };

    {
      ScopedAdaptiveTiles guard(0);
      ASSERT_NO_FATAL_FAILURE(benchmark_variant("adaptive=0"));
    }
    {
      ScopedAdaptiveTiles guard(1);
      ASSERT_NO_FATAL_FAILURE(benchmark_variant("adaptive=1"));
    }
    for (int t = 0; t < c.num_tiles; ++t) {
      char label[24];
      std::snprintf(label, sizeof(label), "outputs=%d", c.tiles[t]);
      ScopedOutputsPerBlock guard(c.tiles[t]);
      ASSERT_NO_FATAL_FAILURE(benchmark_variant(label));
    }
  }

  // Group dynamic-INT8 GEMV benchmark (OutputsPerBlock 1/2/4/8, rows 1 and 8)
  // against separate prologue + single GEMV launches.
  for (const int rows : {1, 8}) {
    constexpr int kIn = 2048;
    constexpr int kOut0 = 1024;
    constexpr int kOut1 = 512;
    constexpr int kOut2 = 256;
    constexpr int kTotalOut = kOut0 + kOut1 + kOut2;
    constexpr int kTiles = 8;
    constexpr int kPaddedTiles =
        (kTiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
        ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
    auto d_x_bf16 = AllocateCuda(static_cast<size_t>(rows) * kIn * 2);
    auto d_x_fp32 = AllocateCuda(static_cast<size_t>(rows) * kIn * 4);
    auto d_ranges = AllocateCuda(static_cast<size_t>(rows) * kPaddedTiles * 8);
    auto d_pro_act = AllocateCuda(static_cast<size_t>(rows) * kIn * 2);
    auto d_w0 = AllocateCuda(static_cast<size_t>(kOut0) * kIn * 2 / 8);
    auto d_w1 = AllocateCuda(static_cast<size_t>(kOut1) * kIn * 4 / 8);
    auto d_w2 = AllocateCuda(static_cast<size_t>(kOut2) * kIn * 8 / 8);
    auto d_s_f32 = AllocateCuda(static_cast<size_t>(kTotalOut) * 4);
    auto d_s_bf16 = AllocateCuda(static_cast<size_t>(kTotalOut) * 2);
    auto d_out = AllocateCuda(static_cast<size_t>(rows) * kTotalOut * 2);
    ASSERT_EQ(
        cudaMemset(d_x_bf16.get(), 0x3c, static_cast<size_t>(rows) * kIn * 2),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_x_fp32.get(), 0, static_cast<size_t>(rows) * kIn * 4),
        cudaSuccess);
    ASSERT_EQ(cudaMemset(d_ranges.get(), 0,
                         static_cast<size_t>(rows) * kPaddedTiles * 8),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_w0.get(), 0x55, static_cast<size_t>(kOut0) * kIn * 2 / 8),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_w1.get(), 0x33, static_cast<size_t>(kOut1) * kIn * 4 / 8),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_w2.get(), 0x11, static_cast<size_t>(kOut2) * kIn * 8 / 8),
        cudaSuccess);
    ASSERT_EQ(cudaMemset(d_s_f32.get(), 0, static_cast<size_t>(kTotalOut) * 4),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_s_bf16.get(), 0x3c, static_cast<size_t>(kTotalOut) * 2),
        cudaSuccess);

    LiteRtNvidiaSubbyteGemvGroupMember members[3] = {};
    members[0].activation = d_x_fp32.get();
    members[0].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[0].num_tiles = kTiles;
    members[0].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[0].packed_weights = static_cast<const uint8_t*>(d_w0.get());
    members[0].scales = d_s_f32.get();
    members[0].output = d_out.get();
    members[0].bit_width = 2;
    members[0].output_size = kOut0;
    members[0].output_stride = kTotalOut;
    members[0].output_offset = 0;
    members[0].centered = 1;

    members[1].activation = d_x_fp32.get();
    members[1].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[1].num_tiles = kTiles;
    members[1].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[1].packed_weights = static_cast<const uint8_t*>(d_w1.get());
    members[1].scales = static_cast<const float*>(d_s_f32.get()) + kOut0;
    members[1].output = d_out.get();
    members[1].bit_width = 4;
    members[1].output_size = kOut1;
    members[1].output_stride = kTotalOut;
    members[1].output_offset = kOut0;
    members[1].centered = 0;

    members[2].activation = d_x_bf16.get();
    members[2].tile_ranges = nullptr;
    members[2].num_tiles = 0;
    members[2].act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
    members[2].packed_weights = static_cast<const uint8_t*>(d_w2.get());
    members[2].scales =
        static_cast<const float*>(d_s_f32.get()) + kOut0 + kOut1;
    members[2].output = d_out.get();
    members[2].bit_width = 8;
    members[2].output_size = kOut2;
    members[2].output_stride = kTotalOut;
    members[2].output_offset = kOut0 + kOut1;
    members[2].centered = 0;

    auto time_fn = [&](const char* label, auto&& fn) {
      for (int w = 0; w < 5; ++w) ASSERT_EQ(fn(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start, stop;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
      constexpr int kIters = 100;
      ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
      for (int i = 0; i < kIters; ++i) ASSERT_EQ(fn(), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      std::printf("group_dyn rows=%d %-14s %7.2f us\n", rows, label,
                  ms * 1000.0f / kIters);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    };

    const LiteRtNvidiaRotatedLinearPrologueShape pro_shape = {
        rows,
        kIn,
        0,
        0,
        kLiteRtNvidiaRotatedLinearQuantMain,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    time_fn("pro+3x_single", [&]() -> cudaError_t {
      cudaError_t s = LiteRtNvidiaLaunchRotatedLinearPrologue(
          &pro_shape, d_x_bf16.get(), nullptr, nullptr, d_pro_act.get(),
          nullptr, nullptr, nullptr);
      if (s != cudaSuccess) return s;
      s = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w0.get()),
          d_s_bf16.get(), d_out.get(), 2, rows, kIn, kOut0, nullptr);
      if (s != cudaSuccess) return s;
      s = LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w1.get()),
          d_s_bf16.get(), d_out.get(), 4, rows, kIn, kOut1, nullptr);
      if (s != cudaSuccess) return s;
      return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w2.get()),
          d_s_bf16.get(), d_out.get(), 8, rows, kIn, kOut2, nullptr);
    });
    time_fn("dyn_mixed_def", [&]() {
      return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(members, 3, rows, kIn,
                                                    nullptr);
    });
    // Also time realistic rotated-only (kActKind=1) and uniform-bit groups.
    LiteRtNvidiaSubbyteGemvGroupMember rot_members[3] = {members[0], members[1],
                                                         members[2]};
    rot_members[2].activation = d_x_fp32.get();
    rot_members[2].tile_ranges = static_cast<const float*>(d_ranges.get());
    rot_members[2].num_tiles = kTiles;
    rot_members[2].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    time_fn("dyn_rot_def", [&]() {
      return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(rot_members, 3, rows, kIn,
                                                    nullptr);
    });
    for (const int opb : {1, 2, 4, 8}) {
      char label[24];
      std::snprintf(label, sizeof(label), "dyn_rot_opb=%d", opb);
      ScopedOutputsPerBlock guard(opb);
      time_fn(label, [&]() {
        return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(rot_members, 3, rows, kIn,
                                                      nullptr);
      });
    }
    LiteRtNvidiaSubbyteGemvGroupMember unif_rot = rot_members[1];
    unif_rot.output_offset = 0;
    time_fn("single_w4_512", [&]() {
      return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
          d_pro_act.get(), static_cast<const uint8_t*>(d_w1.get()),
          d_s_bf16.get(), d_out.get(), 4, rows, kIn, kOut1, nullptr);
    });
    time_fn("dyn_rot_w4_512", [&]() {
      return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&unif_rot, 1, rows, kIn,
                                                    nullptr);
    });
  }

  ASSERT_NO_FATAL_FAILURE(TimeFusedGroups());

  // Flat vs looped dynamic-INT8 group GEMV timing (warm and 256 MiB L2-evicted
  // cold) for the tiny decode shapes targeted by the flat body.
  {
    struct FlatBenchCase {
      const char* name;
      int input_size;
      int output_size;
      int bit_width;
      int act_mode;
      int num_tiles;
    };
    const FlatBenchCase flat_cases[] = {
        {"[8192->4] int8 bf16_dyn", 8192, 4, 8,
         kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0},
        {"[8192->256] int4 fp32_tiled", 8192, 256, 4,
         kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 32},
        {"[2048->256] int8 bf16_dyn", 2048, 256, 8,
         kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0},
    };

    constexpr size_t kEvictBytes = size_t{256} * 1024 * 1024;
    CudaAllocation d_evict = AllocateCuda(kEvictBytes);
    ASSERT_EQ(cudaMemset(d_evict.get(), 0, kEvictBytes), cudaSuccess);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    constexpr int kWarmIters = 200;
    constexpr int kColdIters = 50;
    cudaEvent_t warm_start = nullptr;
    cudaEvent_t warm_stop = nullptr;
    ASSERT_EQ(cudaEventCreate(&warm_start), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&warm_stop), cudaSuccess);
    std::vector<cudaEvent_t> cold_starts(kColdIters, nullptr);
    std::vector<cudaEvent_t> cold_stops(kColdIters, nullptr);
    for (int i = 0; i < kColdIters; ++i) {
      ASSERT_EQ(cudaEventCreate(&cold_starts[i]), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&cold_stops[i]), cudaSuccess);
    }

    auto measure_warm = [&](const auto& launch) -> float {
      for (int w = 0; w < 20; ++w) {
        EXPECT_EQ(launch(stream), cudaSuccess);
      }
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      EXPECT_EQ(cudaEventRecord(warm_start, stream), cudaSuccess);
      for (int i = 0; i < kWarmIters; ++i) {
        EXPECT_EQ(launch(stream), cudaSuccess);
      }
      EXPECT_EQ(cudaEventRecord(warm_stop, stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(warm_stop), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, warm_start, warm_stop), cudaSuccess);
      return ms * 1000.0f / static_cast<float>(kWarmIters);
    };

    auto measure_cold = [&](const auto& launch) -> float {
      for (int w = 0; w < 5; ++w) {
        EXPECT_EQ(cudaMemsetAsync(d_evict.get(), w & 0xff, kEvictBytes, stream),
                  cudaSuccess);
        EXPECT_EQ(launch(stream), cudaSuccess);
      }
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      for (int i = 0; i < kColdIters; ++i) {
        EXPECT_EQ(
            cudaMemsetAsync(d_evict.get(), (i + 1) & 0xff, kEvictBytes, stream),
            cudaSuccess);
        EXPECT_EQ(cudaEventRecord(cold_starts[i], stream), cudaSuccess);
        EXPECT_EQ(launch(stream), cudaSuccess);
        EXPECT_EQ(cudaEventRecord(cold_stops[i], stream), cudaSuccess);
      }
      EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      std::vector<float> samples(kColdIters, 0.0f);
      for (int i = 0; i < kColdIters; ++i) {
        float ms = 0.0f;
        EXPECT_EQ(cudaEventElapsedTime(&ms, cold_starts[i], cold_stops[i]),
                  cudaSuccess);
        samples[i] = ms * 1000.0f;
      }
      std::sort(samples.begin(), samples.end());
      return samples[kColdIters / 2];
    };

    int device = 0;
    int sm_count = 0;
    cudaDeviceProp props = {};
    if (cudaGetDevice(&device) == cudaSuccess) {
      cudaGetDeviceProperties(&props, device);
      sm_count = props.multiProcessorCount;
    }
    std::printf(
        "flat dynamic-INT8 group GEMV [%s, %d SMs] (us, warm=mean/%d, "
        "cold=median/%d with 256 MiB L2 evict):\n",
        props.name, sm_count, kWarmIters, kColdIters);
    Random rng{135792468u};
    for (const FlatBenchCase& fc : flat_cases) {
      const bool is_fp32 =
          fc.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
      CudaAllocation d_act;
      CudaAllocation d_ranges;
      if (is_fp32) {
        std::vector<float> h_act(fc.input_size);
        for (float& v : h_act) {
          v = 0.25f + rng.Next() * 1.5f;
        }
        d_act = AllocateCuda(h_act.size() * sizeof(float));
        ASSERT_EQ(
            cudaMemcpy(d_act.get(), h_act.data(), h_act.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
        const int padded_tiles =
            (fc.num_tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
            ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
        std::vector<float> h_ranges(static_cast<size_t>(padded_tiles) * 2,
                                    0.0f);
        for (int t = 0; t < fc.num_tiles; ++t) {
          const int begin = t * fc.input_size / fc.num_tiles;
          const int end = (t + 1) * fc.input_size / fc.num_tiles;
          float mn = 0.0f;
          float mx = 0.0f;
          for (int k = begin; k < end; ++k) {
            mn = std::fmin(mn, h_act[k]);
            mx = std::fmax(mx, h_act[k]);
          }
          h_ranges[static_cast<size_t>(t) * 2 + 0] = mn;
          h_ranges[static_cast<size_t>(t) * 2 + 1] = mx;
        }
        d_ranges = AllocateCuda(h_ranges.size() * sizeof(float));
        ASSERT_EQ(
            cudaMemcpy(d_ranges.get(), h_ranges.data(),
                       h_ranges.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
      } else {
        std::vector<uint16_t> h_act(fc.input_size);
        for (uint16_t& v : h_act) {
          v = FloatToBf16Bits(0.25f + rng.Next() * 1.5f);
        }
        d_act = AllocateCuda(h_act.size() * sizeof(uint16_t));
        ASSERT_EQ(
            cudaMemcpy(d_act.get(), h_act.data(),
                       h_act.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
            cudaSuccess);
      }

      const size_t w_bytes = static_cast<size_t>(fc.output_size) *
                             fc.input_size * fc.bit_width / 8;
      std::vector<uint8_t> h_w(w_bytes);
      for (uint8_t& byte : h_w) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      std::vector<float> h_scales(fc.output_size);
      for (float& s : h_scales) {
        s = 0.004f + 0.003f * std::fabs(rng.Next());
      }
      CudaAllocation d_w = AllocateCuda(w_bytes);
      CudaAllocation d_scales = AllocateCuda(h_scales.size() * sizeof(float));
      const size_t out_bytes =
          static_cast<size_t>(fc.output_size) * sizeof(uint16_t);
      CudaAllocation d_out_looped = AllocateCuda(out_bytes);
      CudaAllocation d_out_flat = AllocateCuda(out_bytes);
      ASSERT_EQ(
          cudaMemcpy(d_w.get(), h_w.data(), w_bytes, cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_scales.get(), h_scales.data(),
                     h_scales.size() * sizeof(float), cudaMemcpyHostToDevice),
          cudaSuccess);

      LiteRtNvidiaSubbyteGemvGroupMember member = {};
      member.activation = d_act.get();
      member.tile_ranges =
          is_fp32 ? static_cast<const float*>(d_ranges.get()) : nullptr;
      member.num_tiles = fc.num_tiles;
      member.act_mode = fc.act_mode;
      member.packed_weights = static_cast<const uint8_t*>(d_w.get());
      member.scales = d_scales.get();
      member.bit_width = fc.bit_width;
      member.output_size = fc.output_size;
      member.output_stride = fc.output_size;
      member.output_offset = 0;
      member.centered = 0;
      member.output_fp32 = 0;

      auto launch_into = [&](void* dst) {
        return [&, dst](cudaStream_t s) {
          LiteRtNvidiaSubbyteGemvGroupMember m = member;
          m.output = dst;
          return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&m, 1, 1, fc.input_size,
                                                        s);
        };
      };

      const auto run_bench = [&](const char* suffix, int forced_opb) {
        ScopedOutputsPerBlock opb_guard(forced_opb);
        float warm_looped = 0.0f;
        float warm_flat = 0.0f;
        float cold_looped = 0.0f;
        float cold_flat = 0.0f;
        {
          ScopedSubbyteGemvFlat off(0);
          warm_looped = measure_warm(launch_into(d_out_looped.get()));
          cold_looped = measure_cold(launch_into(d_out_looped.get()));
        }
        {
          ScopedSubbyteGemvFlat on(1);
          warm_flat = measure_warm(launch_into(d_out_flat.get()));
          cold_flat = measure_cold(launch_into(d_out_flat.get()));
        }
        std::vector<uint8_t> h_looped(out_bytes);
        std::vector<uint8_t> h_flat(out_bytes);
        ASSERT_EQ(cudaMemcpy(h_looped.data(), d_out_looped.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(h_flat.data(), d_out_flat.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(h_flat.data(), h_looped.data(), out_bytes), 0)
            << fc.name << suffix;
        std::printf(
            "flat_dyn_gemv %-28s%-10s warm: looped=%6.2f flat=%6.2f (%.2fx)  "
            "cold: looped=%6.2f flat=%6.2f (%.2fx)\n",
            fc.name, suffix, warm_looped, warm_flat, warm_flat / warm_looped,
            cold_looped, cold_flat, cold_flat / cold_looped);
      };

      const int auto_opb =
          (sm_count > 0 && fc.output_size >= sm_count * 8)
              ? 8
              : ((sm_count > 0 && fc.output_size >= sm_count * 4)
                     ? 4
                     : ((sm_count > 0 && fc.output_size >= sm_count * 2) ? 2
                                                                         : 1));
      char opb_label[16];
      std::snprintf(opb_label, sizeof(opb_label), " opb=%d", auto_opb);
      ASSERT_NO_FATAL_FAILURE(run_bench(opb_label, 0));
      if (auto_opb > 2) {
        ASSERT_NO_FATAL_FAILURE(run_bench(" (opb=2)", 2));
      }
    }

    // Forced-OPB sweep (1, 2 flat when eligible; 4, 8 looped) for wide-I FP32
    // tiled INT4 shapes, warm and 256 MiB L2-evicted cold.
    const FlatBenchCase opb_cases[] = {
        {"[8192->256] int4 fp32_tiled", 8192, 256, 4,
         kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 32},
        {"[8192->2048] int4 fp32_tiled", 8192, 2048, 4,
         kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 32},
    };
    std::printf(
        "opb dynamic-INT8 group GEMV [%s, %d SMs] (us, warm=mean/%d, "
        "cold=median/%d with 256 MiB L2 evict):\n",
        props.name, sm_count, kWarmIters, kColdIters);
    for (const FlatBenchCase& oc : opb_cases) {
      std::vector<float> h_act(oc.input_size);
      for (float& v : h_act) {
        v = 0.25f + rng.Next() * 1.5f;
      }
      CudaAllocation d_act = AllocateCuda(h_act.size() * sizeof(float));
      ASSERT_EQ(
          cudaMemcpy(d_act.get(), h_act.data(), h_act.size() * sizeof(float),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      const int padded_tiles =
          (oc.num_tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
          ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
      std::vector<float> h_ranges(static_cast<size_t>(padded_tiles) * 2, 0.0f);
      for (int t = 0; t < oc.num_tiles; ++t) {
        const int begin = t * oc.input_size / oc.num_tiles;
        const int end = (t + 1) * oc.input_size / oc.num_tiles;
        float mn = 0.0f;
        float mx = 0.0f;
        for (int k = begin; k < end; ++k) {
          mn = std::fmin(mn, h_act[k]);
          mx = std::fmax(mx, h_act[k]);
        }
        h_ranges[static_cast<size_t>(t) * 2 + 0] = mn;
        h_ranges[static_cast<size_t>(t) * 2 + 1] = mx;
      }
      CudaAllocation d_ranges = AllocateCuda(h_ranges.size() * sizeof(float));
      ASSERT_EQ(
          cudaMemcpy(d_ranges.get(), h_ranges.data(),
                     h_ranges.size() * sizeof(float), cudaMemcpyHostToDevice),
          cudaSuccess);

      const size_t w_bytes = static_cast<size_t>(oc.output_size) *
                             oc.input_size * oc.bit_width / 8;
      std::vector<uint8_t> h_w(w_bytes);
      for (uint8_t& byte : h_w) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      std::vector<float> h_scales(oc.output_size);
      for (float& s : h_scales) {
        s = 0.004f + 0.003f * std::fabs(rng.Next());
      }
      CudaAllocation d_w = AllocateCuda(w_bytes);
      CudaAllocation d_scales = AllocateCuda(h_scales.size() * sizeof(float));
      const size_t out_bytes =
          static_cast<size_t>(oc.output_size) * sizeof(uint16_t);
      CudaAllocation d_out = AllocateCuda(out_bytes);
      ASSERT_EQ(
          cudaMemcpy(d_w.get(), h_w.data(), w_bytes, cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_scales.get(), h_scales.data(),
                     h_scales.size() * sizeof(float), cudaMemcpyHostToDevice),
          cudaSuccess);

      LiteRtNvidiaSubbyteGemvGroupMember member = {};
      member.activation = d_act.get();
      member.tile_ranges = static_cast<const float*>(d_ranges.get());
      member.num_tiles = oc.num_tiles;
      member.act_mode = oc.act_mode;
      member.packed_weights = static_cast<const uint8_t*>(d_w.get());
      member.scales = d_scales.get();
      member.output = d_out.get();
      member.bit_width = oc.bit_width;
      member.output_size = oc.output_size;
      member.output_stride = oc.output_size;
      member.output_offset = 0;
      member.centered = 0;
      member.output_fp32 = 0;

      const auto launch = [&](cudaStream_t s) {
        return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&member, 1, 1,
                                                      oc.input_size, s);
      };

      std::vector<uint8_t> ref_out;
      for (const int forced_opb : {1, 2, 4, 8}) {
        const int blocks = (oc.output_size + forced_opb - 1) / forced_opb;
        const bool want_flat = forced_opb <= 2 && blocks <= 256;
        ScopedOutputsPerBlock opb_guard(forced_opb);
        ScopedSubbyteGemvFlat flat_guard(want_flat ? 1 : 0);
        const float warm_us = measure_warm(launch);
        const float cold_us = measure_cold(launch);
        std::vector<uint8_t> got(out_bytes);
        ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), out_bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        if (ref_out.empty()) {
          ref_out = std::move(got);
        } else {
          EXPECT_EQ(std::memcmp(got.data(), ref_out.data(), out_bytes), 0)
              << oc.name << " opb=" << forced_opb;
        }
        std::printf(
            "opb_dyn_gemv  %-28s opb=%d (%-6s, %4d blks)  warm=%6.2f us  "
            "cold=%6.2f us\n",
            oc.name, forced_opb, want_flat ? "flat" : "looped", blocks, warm_us,
            cold_us);
      }
    }

    // Inline rotation-in-GEMV vs two-launch path (Launch A + Launch B) for
    // I <= 512 decode groups, warm and 256 MiB L2-evicted cold.
    {
      struct InlineBenchCase {
        const char* name;
        int input_size;
        int d;
        int two_stage;
        int bit_width;
        int output_size;
        int centered;
        int second_bit_width;
        int second_output_size;
      };
      const InlineBenchCase inline_cases[] = {
          {"[512->2048] d=32 2s int4", 512, 32, 1, 4, 2048, 0, 0, 0},
          {"[512->256] d=32 2s int4", 512, 32, 1, 4, 256, 0, 0, 0},
          {"[512->2048] d=16 2s int4", 512, 16, 1, 4, 2048, 0, 0, 0},
          {"[256->2048] d=16 2s int4", 256, 16, 1, 4, 2048, 0, 0, 0},
          {"[512->256] d=32 2s int2c", 512, 32, 1, 2, 256, 1, 0, 0},
          {"[512->512+512] d=32 2s 4+8", 512, 32, 1, 4, 512, 0, 8, 512},
      };
      std::printf(
          "inline_rot_gemv [%s, %d SMs] (us, warm=mean/%d, cold=median/%d with "
          "256 MiB L2 evict):\n",
          props.name, sm_count, kWarmIters, kColdIters);
      ScopedRotatedGroupInline inline_on(1);
      for (const InlineBenchCase& ic : inline_cases) {
        std::vector<FusedMemberSpec> mspecs = {
            {0, ic.bit_width, ic.output_size, ic.centered, 0}};
        if (ic.second_output_size > 0) {
          mspecs.push_back(
              {0, ic.second_bit_width, ic.second_output_size, 0, 0});
        }
        FusedGroup grp(ic.input_size, {{ic.d, ic.two_stage, 0}}, mspecs,
                       24680u + static_cast<uint32_t>(ic.output_size + ic.d));
        const LiteRtNvidiaRotatedGroupKey* fk = grp.fused_keys();
        LiteRtNvidiaRotatedGroupInlineKey ik = {};
        ik.rot_d = fk[0].rot_d;
        ik.rot_m = fk[0].rot_m;
        ik.d = fk[0].d;
        ik.two_stage = fk[0].two_stage;
        std::vector<int32_t> mkeys(grp.num_members(), 0);
        std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers(
            grp.fused_members(), grp.fused_members() + grp.num_members());
        for (auto& m : imembers) {
          m.activation = nullptr;
          m.tile_ranges = nullptr;
          m.num_tiles = 0;
        }
        const auto run_two = [&](cudaStream_t s) { return grp.LaunchTwo(s); };
        const auto run_inline = [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedGroupInline(
              grp.x_fused(), &ik, 1, imembers.data(), mkeys.data(),
              grp.num_members(), 1, ic.input_size, s);
        };
        const float warm_two = measure_warm(run_two);
        const float cold_two = measure_cold(run_two);
        const float warm_in = measure_warm(run_inline);
        const float cold_in = measure_cold(run_inline);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (int m = 0; m < grp.num_members(); ++m) {
          EXPECT_TRUE(DeviceBytesEqual(grp.out_two(m), grp.out_fused(m),
                                       grp.out_bytes(m)))
              << ic.name << " member=" << m;
        }
        std::printf(
            "inline_rot_gemv %-28s warm: two=%6.2f in=%6.2f (%.2fx)  "
            "cold: two=%6.2f in=%6.2f (%.2fx)\n",
            ic.name, warm_two, warm_in, warm_in / warm_two, cold_two, cold_in,
            cold_in / cold_two);
      }
    }

    for (int i = 0; i < kColdIters; ++i) {
      EXPECT_EQ(cudaEventDestroy(cold_starts[i]), cudaSuccess);
      EXPECT_EQ(cudaEventDestroy(cold_stops[i]), cudaSuccess);
    }
    EXPECT_EQ(cudaEventDestroy(warm_start), cudaSuccess);
    EXPECT_EQ(cudaEventDestroy(warm_stop), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  }
}

TEST(Int2GemvTest, GroupGemvPlainMatchesSingleLaunchesBitForBit) {
  struct MemberSpec {
    int act_key;
    int bit_width;
    int output_size;
    int out_buf;  // members with same out_buf pack into one strided buffer
  };
  struct GroupCase {
    const char* name;
    int rows;
    int input_size;
    int num_act_keys;
    std::vector<MemberSpec> members;
    int pad_leading;
    int pad_trailing;
  };

  const std::vector<GroupCase> cases = {
      // K=1 single member with padding & offset.
      {"k1_rows1_i512_odd", 1, 512, 1, {{0, 2, 5, 0}}, 3, 4},
      // K=2 mixed bits sharing one concatenated output buffer, O below tile.
      {"k2_rows2_i1088_concat", 2, 1088, 1, {{0, 2, 3, 0}, {0, 8, 7, 0}}, 2, 5},
      // K=3 mixed {2, 4, 8} across 2 activation keys, rows=3, non-power-of-two
      // I.
      {"k3_rows3_i1088_mixed_keys",
       3,
       1088,
       2,
       {{0, 2, 1, 0}, {0, 4, 13, 0}, {1, 8, 17, 1}},
       1,
       3},
      // K=4 crossing adaptive tile thresholds (<=384, <=2048, >2048) at rows=1.
      {"k4_rows1_i4096_adaptive_tiers",
       1,
       4096,
       2,
       {{0, 2, 7, 0}, {0, 4, 385, 0}, {1, 8, 2051, 1}, {1, 4, 19, 1}},
       0,
       2},
      // Rows 4, 5, 6, 7 across I = 512, 4096, 8192.
      {"k5_rows4_i512",
       4,
       512,
       2,
       {{0, 2, 6, 0}, {0, 4, 9, 0}, {1, 8, 11, 1}, {1, 2, 4, 1}, {0, 8, 15, 2}},
       2,
       2},
      {"k6_rows5_i4096",
       5,
       4096,
       2,
       {{0, 8, 5, 0},
        {0, 4, 8, 0},
        {0, 2, 12, 0},
        {1, 4, 3, 1},
        {1, 8, 9, 1},
        {1, 2, 7, 1}},
       1,
       1},
      {"k7_rows6_i8192",
       6,
       8192,
       2,
       {{0, 2, 3, 0},
        {0, 4, 7, 0},
        {0, 8, 5, 0},
        {1, 2, 9, 1},
        {1, 4, 2, 1},
        {1, 8, 11, 1},
        {0, 4, 6, 2}},
       0,
       4},
      {"k8_rows7_i1088",
       7,
       1088,
       3,
       {{0, 2, 1, 0},
        {0, 4, 2, 0},
        {0, 8, 3, 0},
        {1, 2, 4, 1},
        {1, 4, 5, 1},
        {1, 8, 6, 1},
        {2, 2, 7, 2},
        {2, 4, 9, 2}},
       3,
       1},
      // K=8 at max rows=8 and I=8192.
      {"k8_rows8_i8192",
       8,
       8192,
       2,
       {{0, 2, 5, 0},
        {0, 4, 10, 0},
        {0, 8, 3, 0},
        {1, 4, 17, 1},
        {1, 8, 4, 1},
        {1, 2, 8, 1},
        {0, 8, 9, 2},
        {1, 4, 6, 2}},
       2,
       2},
      // K=10 > max members per launch (splits into 8 + 2 launches).
      {"k10_rows1_i512_split",
       1,
       512,
       2,
       {{0, 2, 3, 0},
        {0, 4, 5, 0},
        {0, 8, 7, 0},
        {1, 2, 9, 1},
        {1, 4, 11, 1},
        {1, 8, 2, 1},
        {0, 4, 6, 2},
        {1, 2, 8, 2},
        {0, 8, 4, 2},
        {1, 4, 13, 3}},
       1,
       2},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const GroupCase& c = cases[ci];
    SCOPED_TRACE(c.name);
    Random rng{700001u +
               static_cast<uint32_t>(ci * 131 + c.rows * 17 + c.input_size)};

    // Allocate distinct activation keys.
    std::vector<std::vector<uint16_t>> h_acts(c.num_act_keys);
    std::vector<CudaAllocation> d_acts;
    for (int k = 0; k < c.num_act_keys; ++k) {
      h_acts[k].resize(static_cast<size_t>(c.rows) * c.input_size);
      for (uint16_t& v : h_acts[k]) {
        v = FloatToBf16Bits(rng.Next() * 2.5f);
      }
      d_acts.push_back(AllocateCuda(h_acts[k].size() * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_acts[k].get(), h_acts[k].data(),
                           h_acts[k].size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    // Group output buffer layout: pack members sharing `out_buf` with leading
    // and trailing sentinel padding.
    int num_out_bufs = 0;
    for (const MemberSpec& ms : c.members) {
      if (ms.out_buf + 1 > num_out_bufs) num_out_bufs = ms.out_buf + 1;
    }
    std::vector<int> buf_stride(num_out_bufs, c.pad_leading);
    std::vector<int> member_offsets(c.members.size(), 0);
    for (size_t i = 0; i < c.members.size(); ++i) {
      member_offsets[i] = buf_stride[c.members[i].out_buf];
      buf_stride[c.members[i].out_buf] += c.members[i].output_size;
    }
    for (int b = 0; b < num_out_bufs; ++b) {
      buf_stride[b] += c.pad_trailing;
    }

    constexpr uint16_t kSentinel = 0x5aa5u;
    std::vector<CudaAllocation> d_group_outs;
    for (int b = 0; b < num_out_bufs; ++b) {
      const size_t elems = static_cast<size_t>(c.rows) * buf_stride[b];
      std::vector<uint16_t> init(elems, kSentinel);
      d_group_outs.push_back(AllocateCuda(elems * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_group_outs[b].get(), init.data(),
                           elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    std::vector<CudaAllocation> d_weights;
    std::vector<CudaAllocation> d_scales;
    std::vector<CudaAllocation> d_single_outs;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> group_members(
        c.members.size());

    for (size_t i = 0; i < c.members.size(); ++i) {
      const MemberSpec& ms = c.members[i];
      const size_t w_bytes =
          static_cast<size_t>(ms.output_size) * c.input_size * ms.bit_width / 8;
      std::vector<uint8_t> h_w(w_bytes);
      for (uint8_t& byte : h_w) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      std::vector<uint16_t> h_s(ms.output_size);
      for (uint16_t& s : h_s) {
        s = FloatToBf16Bits(0.002f + 0.005f * std::fabs(rng.Next()));
      }
      d_weights.push_back(AllocateCuda(w_bytes));
      d_scales.push_back(AllocateCuda(h_s.size() * sizeof(uint16_t)));
      d_single_outs.push_back(AllocateCuda(static_cast<size_t>(c.rows) *
                                           ms.output_size * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_weights[i].get(), h_w.data(), w_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_scales[i].get(), h_s.data(),
                     h_s.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          cudaSuccess);

      // Run standalone single-member launch as the bitwise oracle.
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
                    d_acts[ms.act_key].get(),
                    static_cast<const uint8_t*>(d_weights[i].get()),
                    d_scales[i].get(), d_single_outs[i].get(), ms.bit_width,
                    c.rows, c.input_size, ms.output_size, nullptr),
                cudaSuccess);

      LiteRtNvidiaSubbyteGemvGroupMember& gm = group_members[i];
      gm.activation = d_acts[ms.act_key].get();
      gm.tile_ranges = nullptr;
      gm.num_tiles = 0;
      gm.act_mode = kLiteRtNvidiaSubbyteGemvActBf16Plain;
      gm.packed_weights = static_cast<const uint8_t*>(d_weights[i].get());
      gm.scales = d_scales[i].get();
      gm.output = d_group_outs[ms.out_buf].get();
      gm.bit_width = ms.bit_width;
      gm.output_size = ms.output_size;
      gm.output_stride = buf_stride[ms.out_buf];
      gm.output_offset = member_offsets[i];
      gm.centered = 0;
    }

    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                  group_members.data(), static_cast<int>(group_members.size()),
                  c.rows, c.input_size, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::vector<uint16_t>> h_group_outs(num_out_bufs);
    for (int b = 0; b < num_out_bufs; ++b) {
      h_group_outs[b].resize(static_cast<size_t>(c.rows) * buf_stride[b]);
      ASSERT_EQ(cudaMemcpy(h_group_outs[b].data(), d_group_outs[b].get(),
                           h_group_outs[b].size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      // Verify leading and trailing sentinel columns were untouched.
      for (int r = 0; r < c.rows; ++r) {
        const size_t row_base = static_cast<size_t>(r) * buf_stride[b];
        for (int p = 0; p < c.pad_leading; ++p) {
          EXPECT_EQ(h_group_outs[b][row_base + p], kSentinel)
              << "leading pad clobbered buf=" << b << " r=" << r << " p=" << p;
        }
        for (int p = 0; p < c.pad_trailing; ++p) {
          EXPECT_EQ(h_group_outs[b][row_base + buf_stride[b] - 1 - p],
                    kSentinel)
              << "trailing pad clobbered buf=" << b << " r=" << r << " p=" << p;
        }
      }
    }

    for (size_t i = 0; i < c.members.size(); ++i) {
      const MemberSpec& ms = c.members[i];
      std::vector<uint16_t> expected(static_cast<size_t>(c.rows) *
                                     ms.output_size);
      ASSERT_EQ(cudaMemcpy(expected.data(), d_single_outs[i].get(),
                           expected.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (int r = 0; r < c.rows; ++r) {
        const uint16_t* got_row =
            h_group_outs[ms.out_buf].data() +
            static_cast<size_t>(r) * buf_stride[ms.out_buf] + member_offsets[i];
        const uint16_t* exp_row =
            expected.data() + static_cast<size_t>(r) * ms.output_size;
        ASSERT_EQ(
            std::memcmp(got_row, exp_row,
                        static_cast<size_t>(ms.output_size) * sizeof(uint16_t)),
            0)
            << "member=" << i << " bits=" << ms.bit_width << " row=" << r;
      }
    }

    // For rows == 1 with mixed {2, 4, 8} bit widths, also verify forced
    // OutputsPerBlock = 4 matches single launches bit-for-bit across every
    // output buffer.
    if (c.rows == 1 && ci == cases.size() - 1) {
      ScopedOutputsPerBlock tile_guard(4);
      ASSERT_EQ(
          LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
              group_members.data(), static_cast<int>(group_members.size()),
              c.rows, c.input_size, nullptr),
          cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (int b = 0; b < num_out_bufs; ++b) {
        std::vector<uint16_t> got_forced(buf_stride[b]);
        ASSERT_EQ(cudaMemcpy(got_forced.data(), d_group_outs[b].get(),
                             got_forced.size() * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(got_forced, h_group_outs[b]) << "buf=" << b;
      }
    }
  }
}

TEST(Int2GemvTest, GroupGemvRejectsInvalidArguments) {
  auto d_act = AllocateCuda(1024);
  auto d_weights = AllocateCuda(1024);
  auto d_scales = AllocateCuda(1024);
  auto d_out = AllocateCuda(1024);
  ASSERT_EQ(cudaMemset(d_act.get(), 0, 1024), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_weights.get(), 0, 1024), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_scales.get(), 0, 1024), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_out.get(), 0, 1024), cudaSuccess);
  LiteRtNvidiaSubbyteGemvGroupMember valid = {};
  valid.activation = d_act.get();
  valid.packed_weights = static_cast<const uint8_t*>(d_weights.get());
  valid.scales = d_scales.get();
  valid.output = d_out.get();
  valid.bit_width = 4;
  valid.output_size = 8;
  valid.output_stride = 8;
  valid.output_offset = 0;
  valid.act_mode = kLiteRtNvidiaSubbyteGemvActBf16Plain;

  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(nullptr, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 0, 1, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 0, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 9, 64, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 1, 48, nullptr),
            cudaSuccess);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&valid, 1, 1, 40, nullptr),
            cudaErrorInvalidValue);

  LiteRtNvidiaSubbyteGemvGroupMember bad = valid;
  bad.bit_width = 3;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.output_offset = 4;
  bad.output_stride = 11;  // < 4 + 8
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.output_offset = -1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.act_mode = 99;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  bad = valid;
  bad.centered = 1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);

  // DynamicInt8 validation rules.
  auto d_ranges = AllocateCuda(1024);
  ASSERT_EQ(cudaMemset(d_ranges.get(), 0, 1024), cudaSuccess);
  LiteRtNvidiaSubbyteGemvGroupMember dyn = valid;
  dyn.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
  dyn.centered = 1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaSuccess);
  dyn.centered = 2;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  dyn.centered = 0;
  dyn.tile_ranges = static_cast<const float*>(d_ranges.get());
  dyn.num_tiles = 2;  // tile_ranges only valid for Fp32DynamicInt8
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);

  dyn.act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
  dyn.tile_ranges = nullptr;
  dyn.num_tiles = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaSuccess);
  dyn.num_tiles = 2;  // non-zero num_tiles requires non-null tile_ranges
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  dyn.tile_ranges = static_cast<const float*>(d_ranges.get());
  dyn.num_tiles = 0;  // zero num_tiles requires null tile_ranges
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  dyn.num_tiles = -1;
  EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&dyn, 1, 1, 64, nullptr),
            cudaErrorInvalidValue);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

int DecodeSubbyte(const std::vector<uint8_t>& packed, size_t index, int bits) {
  const int per_byte = 8 / bits;
  const int mask = (1 << bits) - 1;
  const int sign = 1 << (bits - 1);
  const int raw =
      (packed[index / per_byte] >> ((index % per_byte) * bits)) & mask;
  return (raw ^ sign) - sign;
}

float RoundHalfToEvenHost(float value) {
  const float floor_val = std::floor(value);
  const float rest = value - floor_val;
  float rounded = floor_val;
  if (rest > 0.5f) {
    rounded = floor_val + 1.0f;
  } else if (rest == 0.5f) {
    rounded = std::fmod(floor_val, 2.0f) == 0.0f ? floor_val : floor_val + 1.0f;
  }
  return rounded == 0.0f ? 0.0f : rounded;
}

float ClampInt8Host(float value) {
  return std::fmin(std::fmax(value, -128.0f), 127.0f);
}

uint32_t FloatToU32Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Reproduces the exact thread stride, warp shuffle tree, ascending warp sum,
// dynamic INT8 quantization, and FP32 epilogue of Bf16SubbyteGroupGemvKernel,
// returning the exact FP32 value before BF16 rounding.
std::vector<float> EvalGroupGemvDynamicInt8HostFp32(
    const std::vector<float>& act_fp32, const std::vector<uint8_t>& packed,
    const std::vector<float>& scales, int bit_width, int rows, int input_size,
    int output_size, bool centered) {
  const int block_size = input_size >= 4096 ? 256 : 128;
  const int warps = block_size / 32;
  const int weights_per_word = 32 / bit_width;
  const int words_per_row = input_size / weights_per_word;
  std::vector<float> out(static_cast<size_t>(rows) * output_size);

  for (int r = 0; r < rows; ++r) {
    const float* row = act_fp32.data() + static_cast<size_t>(r) * input_size;
    float rmin = 0.0f;
    float rmax = 0.0f;
    for (int k = 0; k < input_size; ++k) {
      rmin = std::fmin(rmin, row[k]);
      rmax = std::fmax(rmax, row[k]);
    }
    const float range = rmax - rmin;
    const float row_scale = range / 255.0f;
    const float row_inv = 255.0f / std::fmax(range, 1e-30f);
    const float row_zp =
        ClampInt8Host(RoundHalfToEvenHost(std::fma(-rmin, row_inv, -128.0f)));

    // Compute row_sum in exact kernel reduction order (independent of channel).
    float total_row_sum = 0.0f;
    if (centered) {
      std::vector<float> thread_rsum(block_size, 0.0f);
      for (int tid = 0; tid < block_size; ++tid) {
        float acc = 0.0f;
        for (int pw = tid; pw < words_per_row; pw += block_size) {
          const int base = pw * weights_per_word;
          for (int k = 0; k < weights_per_word; ++k) {
            acc += row[base + k];
          }
        }
        thread_rsum[tid] = acc;
      }
      for (int w = 0; w < warps; ++w) {
        float lanes[32];
        for (int l = 0; l < 32; ++l) lanes[l] = thread_rsum[w * 32 + l];
        for (int offset = 16; offset > 0; offset /= 2) {
          for (int l = 0; l < offset; ++l) lanes[l] += lanes[l + offset];
        }
        total_row_sum += lanes[0];
      }
    }

    for (int o = 0; o < output_size; ++o) {
      std::vector<float> thread_acc(block_size, 0.0f);
      for (int tid = 0; tid < block_size; ++tid) {
        float acc = 0.0f;
        for (int pw = tid; pw < words_per_row; pw += block_size) {
          const int base = pw * weights_per_word;
          for (int k = 0; k < weights_per_word; ++k) {
            const float v = row[base + k];
            const float a = ClampInt8Host(RoundHalfToEvenHost(
                                std::fma(v, row_inv, row_zp))) -
                            row_zp;
            const float wval = static_cast<float>(DecodeSubbyte(
                packed, static_cast<size_t>(o) * input_size + base + k,
                bit_width));
            acc = std::fma(a, wval, acc);
          }
        }
        thread_acc[tid] = acc;
      }
      float total_acc = 0.0f;
      for (int w = 0; w < warps; ++w) {
        float lanes[32];
        for (int l = 0; l < 32; ++l) lanes[l] = thread_acc[w * 32 + l];
        for (int offset = 16; offset > 0; offset /= 2) {
          for (int l = 0; l < offset; ++l) lanes[l] += lanes[l + offset];
        }
        total_acc += lanes[0];
      }
      const float s = scales[o];
      float t = (total_acc * row_scale) * s;
      if (centered) {
        t = std::fma(0.5f * s, total_row_sum, t);
      }
      out[static_cast<size_t>(r) * output_size + o] = t;
    }
  }
  return out;
}

std::vector<uint16_t> EvalGroupGemvDynamicInt8Host(
    const std::vector<float>& act_fp32, const std::vector<uint8_t>& packed,
    const std::vector<float>& scales, int bit_width, int rows, int input_size,
    int output_size, bool centered) {
  const std::vector<float> fp32 =
      EvalGroupGemvDynamicInt8HostFp32(act_fp32, packed, scales, bit_width,
                                       rows, input_size, output_size, centered);
  std::vector<uint16_t> out(fp32.size());
  for (size_t i = 0; i < fp32.size(); ++i) {
    out[i] = FloatToBf16Bits(fp32[i]);
  }
  return out;
}

// Double-precision reference matching compiler/rotated_linear_reference.h.
std::vector<double> EvalRotatedLinearDoubleReference(
    const std::vector<float>& act_fp32, const std::vector<uint8_t>& packed,
    const std::vector<float>& scales, int bit_width, int rows, int input_size,
    int output_size, bool centered) {
  std::vector<double> out(static_cast<size_t>(rows) * output_size);
  std::vector<float> a_int(input_size);
  for (int r = 0; r < rows; ++r) {
    const float* row = act_fp32.data() + static_cast<size_t>(r) * input_size;
    float rmin = 0.0f;
    float rmax = 0.0f;
    double row_sum = 0.0;
    for (int k = 0; k < input_size; ++k) {
      rmin = std::fmin(rmin, row[k]);
      rmax = std::fmax(rmax, row[k]);
      row_sum += static_cast<double>(row[k]);
    }
    const float range = rmax - rmin;
    const float row_scale = range / 255.0f;
    const float row_inv = 255.0f / std::fmax(range, 1e-30f);
    const float row_zp =
        ClampInt8Host(RoundHalfToEvenHost(std::fma(-rmin, row_inv, -128.0f)));
    for (int k = 0; k < input_size; ++k) {
      a_int[k] = ClampInt8Host(
                     RoundHalfToEvenHost(std::fma(row[k], row_inv, row_zp))) -
                 row_zp;
    }
    for (int o = 0; o < output_size; ++o) {
      double sum = 0.0;
      for (int k = 0; k < input_size; ++k) {
        sum +=
            static_cast<double>(a_int[k]) *
            static_cast<double>(DecodeSubbyte(
                packed, static_cast<size_t>(o) * input_size + k, bit_width)) *
            static_cast<double>(scales[o]);
      }
      double val = sum * static_cast<double>(row_scale);
      if (centered) {
        val += 0.5 * static_cast<double>(scales[o]) * row_sum;
      }
      out[static_cast<size_t>(r) * output_size + o] = val;
    }
  }
  return out;
}

int Bf16UlpDistance(uint16_t a, uint16_t b) {
  auto to_ordered = [](uint16_t bits) -> int32_t {
    if ((bits & 0x7fffu) == 0u) return 0;  // +0 and -0 equal
    if ((bits & 0x8000u) != 0u) return -static_cast<int32_t>(bits & 0x7fffu);
    return static_cast<int32_t>(bits & 0x7fffu);
  };
  const int32_t diff = to_ordered(a) - to_ordered(b);
  return diff < 0 ? -diff : diff;
}

TEST(Int2GemvTest, GroupGemvDynamicInt8IntegersMatchPrologueBitForBit) {
  // Use an INT8 identity weight matrix [I, I] with scales = 1.0f so output[r,
  // k] equals bf16(a[r, k] * row_scale[r]), directly verifying that the
  // quantized integers `a = q - zp` match
  // LiteRtNvidiaLaunchRotatedLinearPrologue's emit=Integer output bit-for-bit
  // across all edge rows (with range=255 on positive, negative, tie-to-even,
  // and random rows so row_scale == 1.0f and BF16 separates every adjacent
  // integer, plus zero, constant, sub-1e-30, and extreme-magnitude rows).
  constexpr int kRows = 8;
  constexpr int kInput = 64;

  std::vector<uint16_t> h_x_bf16(static_cast<size_t>(kRows) * kInput, 0);
  // Row 0: all zeros (with -0.0).
  h_x_bf16[1] = 0x8000u;
  // Row 1: all positive, range = 255 (row_scale == 1.0f).
  h_x_bf16[1 * kInput + 0] = FloatToBf16Bits(255.0f);
  for (int k = 1; k < kInput; ++k) {
    h_x_bf16[1 * kInput + k] =
        FloatToBf16Bits(0.5f + 2.0f * static_cast<float>(k % 63));
  }
  // Row 2: all negative, range = 255 (row_scale == 1.0f).
  h_x_bf16[2 * kInput + 0] = FloatToBf16Bits(-255.0f);
  for (int k = 1; k < kInput; ++k) {
    h_x_bf16[2 * kInput + k] =
        FloatToBf16Bits(-0.5f - 2.0f * static_cast<float>(k % 63));
  }
  // Row 3: exact tie-to-even values on range [-128, 127] (scale = 1, zp = 0).
  h_x_bf16[3 * kInput + 0] = FloatToBf16Bits(-128.0f);
  h_x_bf16[3 * kInput + 1] = FloatToBf16Bits(127.0f);
  const float ties[6] = {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f};
  for (int k = 2; k < kInput; ++k) {
    h_x_bf16[3 * kInput + k] = FloatToBf16Bits(ties[k % 6]);
  }
  // Row 4: constant non-zero row.
  for (int k = 0; k < kInput; ++k) {
    h_x_bf16[4 * kInput + k] = FloatToBf16Bits(5.0f);
  }
  // Row 5: sub-1e-30 values (exercises fmaxf(range, 1e-30f) clamp).
  for (int k = 0; k < kInput; ++k) {
    h_x_bf16[5 * kInput + k] = FloatToBf16Bits((k & 1) == 0 ? 1e-35f : -1e-35f);
  }
  // Row 6: extreme range (rmax - rmin overflows to +inf in FP32).
  h_x_bf16[6 * kInput + 0] = FloatToBf16Bits(-2.0e38f);
  h_x_bf16[6 * kInput + 1] = FloatToBf16Bits(2.0e38f);
  for (int k = 2; k < kInput; ++k) {
    h_x_bf16[6 * kInput + k] = FloatToBf16Bits(static_cast<float>(k - 32));
  }
  // Row 7: general random values anchored to exact range 255 ([-100, 155]).
  Random rng{55123u};
  h_x_bf16[7 * kInput + 0] = FloatToBf16Bits(-100.0f);
  h_x_bf16[7 * kInput + 1] = FloatToBf16Bits(155.0f);
  for (int k = 2; k < kInput; ++k) {
    h_x_bf16[7 * kInput + k] = FloatToBf16Bits(rng.Next() * 90.0f + 20.0f);
  }

  std::vector<float> h_x_fp32(h_x_bf16.size());
  for (size_t i = 0; i < h_x_bf16.size(); ++i) {
    h_x_fp32[i] = Bf16BitsToFloat(h_x_bf16[i]);
  }
  // Build 4-tile per-tile (min, max) ranges padded to 16 pairs per row.
  constexpr int kTiles = 4;
  constexpr int kPaddedTiles =
      (kTiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
      ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
  std::vector<float> h_tile_ranges(
      static_cast<size_t>(kRows) * kPaddedTiles * 2, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    for (int t = 0; t < kTiles; ++t) {
      float tmin = 0.0f;
      float tmax = 0.0f;
      for (int k = t * (kInput / kTiles); k < (t + 1) * (kInput / kTiles);
           ++k) {
        const float v = h_x_fp32[static_cast<size_t>(r) * kInput + k];
        tmin = std::fmin(tmin, v);
        tmax = std::fmax(tmax, v);
      }
      h_tile_ranges[(static_cast<size_t>(r) * kPaddedTiles + t) * 2 + 0] = tmin;
      h_tile_ranges[(static_cast<size_t>(r) * kPaddedTiles + t) * 2 + 1] = tmax;
    }
  }

  std::vector<uint8_t> h_id(static_cast<size_t>(kInput) * kInput, 0);
  for (int i = 0; i < kInput; ++i) {
    h_id[static_cast<size_t>(i) * kInput + i] = 1u;
  }
  std::vector<float> h_scales(kInput, 1.0f);

  auto d_x_bf16 = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
  auto d_x_fp32 = AllocateCuda(h_x_fp32.size() * sizeof(float));
  auto d_tiles = AllocateCuda(h_tile_ranges.size() * sizeof(float));
  auto d_w = AllocateCuda(h_id.size());
  auto d_scales = AllocateCuda(h_scales.size() * sizeof(float));
  auto d_pro_int = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
  auto d_pro_scale = AllocateCuda(static_cast<size_t>(kRows) * sizeof(float));
  auto d_out_bf16 = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
  auto d_out_fp32 = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));

  ASSERT_EQ(
      cudaMemcpy(d_x_bf16.get(), h_x_bf16.data(),
                 h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x_fp32.get(), h_x_fp32.data(),
                       h_x_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_tiles.get(), h_tile_ranges.data(),
                 h_tile_ranges.size() * sizeof(float), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_w.get(), h_id.data(), h_id.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_scales.get(), h_scales.data(),
                       h_scales.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);

  const LiteRtNvidiaRotatedLinearPrologueShape pro_shape = {
      kRows,
      kInput,
      /*d=*/0,
      /*two_stage=*/0,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitInteger};
  ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                &pro_shape, d_x_bf16.get(), nullptr, nullptr, d_pro_int.get(),
                static_cast<float*>(d_pro_scale.get()), nullptr, nullptr),
            cudaSuccess);

  LiteRtNvidiaSubbyteGemvGroupMember members[2] = {};
  members[0].activation = d_x_bf16.get();
  members[0].act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
  members[0].packed_weights = static_cast<const uint8_t*>(d_w.get());
  members[0].scales = d_scales.get();
  members[0].output = d_out_bf16.get();
  members[0].bit_width = 8;
  members[0].output_size = kInput;
  members[0].output_stride = kInput;
  members[0].output_offset = 0;

  members[1] = members[0];
  members[1].activation = d_x_fp32.get();
  members[1].tile_ranges = static_cast<const float*>(d_tiles.get());
  members[1].num_tiles = kTiles;
  members[1].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
  members[1].output = d_out_fp32.get();

  ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(members, 2, kRows, kInput,
                                                   nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> h_pro_int(h_x_bf16.size());
  std::vector<float> h_pro_scale(kRows);
  std::vector<uint16_t> h_out_bf16(h_x_bf16.size());
  std::vector<uint16_t> h_out_fp32(h_x_bf16.size());
  ASSERT_EQ(
      cudaMemcpy(h_pro_int.data(), d_pro_int.get(),
                 h_pro_int.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(h_pro_scale.data(), d_pro_scale.get(),
                 h_pro_scale.size() * sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(h_out_bf16.data(), d_out_bf16.get(),
                 h_out_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(h_out_fp32.data(), d_out_fp32.get(),
                 h_out_fp32.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);

  for (int r = 0; r < kRows; ++r) {
    for (int k = 0; k < kInput; ++k) {
      const size_t idx = static_cast<size_t>(r) * kInput + k;
      const float expected_f = Bf16BitsToFloat(h_pro_int[idx]) * h_pro_scale[r];
      if (std::isnan(expected_f)) {
        EXPECT_TRUE(std::isnan(Bf16BitsToFloat(h_out_bf16[idx])))
            << "bf16 nan row=" << r << " k=" << k;
        EXPECT_TRUE(std::isnan(Bf16BitsToFloat(h_out_fp32[idx])))
            << "fp32 nan row=" << r << " k=" << k;
      } else {
        const uint16_t expected = FloatToBf16Bits(expected_f);
        EXPECT_EQ(h_out_bf16[idx], expected) << "bf16 row=" << r << " k=" << k;
        EXPECT_EQ(h_out_fp32[idx], expected) << "fp32 row=" << r << " k=" << k;
      }
      if (r == 1 || r == 2 || r == 3 || r == 7) {
        EXPECT_EQ(h_out_bf16[idx], h_pro_int[idx])
            << "exact-scale-1 row=" << r << " k=" << k;
        EXPECT_EQ(h_out_fp32[idx], h_pro_int[idx])
            << "exact-scale-1 fp32 row=" << r << " k=" << k;
      }
    }
  }
}

TEST(Int2GemvTest, GroupGemvDynamicInt8MatchesHostBitForBitAndReference) {
  struct DynMemberSpec {
    int act_mode;
    int num_tiles;
    int bit_width;
    int output_size;
    int centered;
    int out_buf;
  };
  struct DynCase {
    const char* name;
    int rows;
    int input_size;
    std::vector<DynMemberSpec> members;
  };

  const std::vector<DynCase> cases = {
      {"rows1_i512_mixed",
       1,
       512,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 8, 2, 7, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 8, 4, 13, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 8, 5, 0, 1},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 2, 9, 1, 1}}},
      {"rows4_i1088_mixed",
       4,
       1088,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 0, 2, 11, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 4, 4, 6, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 8, 17, 0, 1}}},
      {"rows2_i4096_256threads",
       2,
       4096,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 2, 9, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 4, 15, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 8, 12, 0, 1}}},
      {"rows3_i512_odd",
       3,
       512,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 4, 2, 7, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 9, 0, 0}}},
      {"rows5_i1088_odd",
       5,
       1088,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 8, 4, 6, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 2, 11, 1, 1}}},
      {"rows7_i4096_odd",
       7,
       4096,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 8, 5, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 16, 2, 8, 1, 0}}},
      {"rows1_i4096_tiles20_rot_only",
       1,
       4096,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 20, 2, 13, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 20, 2, 9, 0, 0}}},
      {"rows1_i512_bf16_uniform_w4",
       1,
       512,
       {{kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 15, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 11, 0, 0}}},
      {"rows8_i2048_tiles24_rot_only",
       8,
       2048,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 24, 2, 7, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 24, 4, 9, 0, 0},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 24, 8, 5, 0, 1}}},
      {"rows8_i8192_256threads",
       8,
       8192,
       {{kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 32, 2, 5, 1, 0},
        {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8, 0, 4, 10, 0, 1},
        {kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8, 1, 8, 7, 0, 1}}},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const DynCase& c = cases[ci];
    SCOPED_TRACE(c.name);
    Random rng{910001u + static_cast<uint32_t>(ci * 97 + c.input_size)};

    // Prepare one BF16 activation and one FP32 activation (non-BF16-exact).
    std::vector<uint16_t> h_act_bf16(static_cast<size_t>(c.rows) *
                                     c.input_size);
    std::vector<float> h_act_bf16_as_f32(h_act_bf16.size());
    std::vector<float> h_act_fp32(static_cast<size_t>(c.rows) * c.input_size);
    for (int r = 0; r < c.rows; ++r) {
      const float dc = (r & 1) ? 0.6f : -0.4f;
      for (int k = 0; k < c.input_size; ++k) {
        const size_t idx = static_cast<size_t>(r) * c.input_size + k;
        h_act_bf16[idx] = FloatToBf16Bits(dc + rng.Next() * 1.8f);
        h_act_bf16_as_f32[idx] = Bf16BitsToFloat(h_act_bf16[idx]);
        h_act_fp32[idx] = dc + rng.Next() * 1.8f + 0.00137f;
      }
    }
    auto d_act_bf16 = AllocateCuda(h_act_bf16.size() * sizeof(uint16_t));
    auto d_act_fp32 = AllocateCuda(h_act_fp32.size() * sizeof(float));
    ASSERT_EQ(cudaMemcpy(d_act_bf16.get(), h_act_bf16.data(),
                         h_act_bf16.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_act_fp32.get(), h_act_fp32.data(),
                   h_act_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);

    int num_out_bufs = 0;
    for (const DynMemberSpec& ms : c.members) {
      if (ms.out_buf + 1 > num_out_bufs) num_out_bufs = ms.out_buf + 1;
    }
    constexpr int kPad = 2;
    std::vector<int> buf_stride(num_out_bufs, kPad);
    std::vector<int> member_offsets(c.members.size(), 0);
    for (size_t i = 0; i < c.members.size(); ++i) {
      member_offsets[i] = buf_stride[c.members[i].out_buf];
      buf_stride[c.members[i].out_buf] += c.members[i].output_size;
    }
    for (int b = 0; b < num_out_bufs; ++b) buf_stride[b] += kPad;

    constexpr uint16_t kSentinel = 0xa55au;
    std::vector<CudaAllocation> d_outs;
    for (int b = 0; b < num_out_bufs; ++b) {
      const size_t elems = static_cast<size_t>(c.rows) * buf_stride[b];
      std::vector<uint16_t> init(elems, kSentinel);
      d_outs.push_back(AllocateCuda(elems * sizeof(uint16_t)));
      ASSERT_EQ(cudaMemcpy(d_outs[b].get(), init.data(),
                           elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    std::vector<std::vector<uint8_t>> h_weights(c.members.size());
    std::vector<std::vector<float>> h_scales(c.members.size());
    std::vector<CudaAllocation> d_weights;
    std::vector<CudaAllocation> d_scales;
    std::vector<CudaAllocation> d_tile_ranges;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> group_members(
        c.members.size());

    for (size_t i = 0; i < c.members.size(); ++i) {
      const DynMemberSpec& ms = c.members[i];
      const size_t w_bytes =
          static_cast<size_t>(ms.output_size) * c.input_size * ms.bit_width / 8;
      h_weights[i].resize(w_bytes);
      for (uint8_t& byte : h_weights[i]) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      h_scales[i].resize(ms.output_size);
      for (int o = 0; o < ms.output_size; ++o) {
        // Non-BF16-exact FP32 scales.
        h_scales[i][o] = 0.00317f + 0.00211f * std::fabs(rng.Next());
      }
      d_weights.push_back(AllocateCuda(w_bytes));
      d_scales.push_back(AllocateCuda(h_scales[i].size() * sizeof(float)));
      ASSERT_EQ(cudaMemcpy(d_weights[i].get(), h_weights[i].data(), w_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_scales[i].get(), h_scales[i].data(),
                           h_scales[i].size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      const float* tile_ptr = nullptr;
      if (ms.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8 &&
          ms.num_tiles > 0) {
        const int padded_tiles =
            (ms.num_tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
            ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
        std::vector<float> tr(static_cast<size_t>(c.rows) * padded_tiles * 2,
                              0.0f);
        for (int r = 0; r < c.rows; ++r) {
          for (int t = 0; t < ms.num_tiles; ++t) {
            const int begin = t * c.input_size / ms.num_tiles;
            const int end = (t + 1) * c.input_size / ms.num_tiles;
            float tmin = 0.0f;
            float tmax = 0.0f;
            for (int k = begin; k < end; ++k) {
              const float v =
                  h_act_fp32[static_cast<size_t>(r) * c.input_size + k];
              tmin = std::fmin(tmin, v);
              tmax = std::fmax(tmax, v);
            }
            tr[(static_cast<size_t>(r) * padded_tiles + t) * 2 + 0] = tmin;
            tr[(static_cast<size_t>(r) * padded_tiles + t) * 2 + 1] = tmax;
          }
        }
        d_tile_ranges.push_back(AllocateCuda(tr.size() * sizeof(float)));
        ASSERT_EQ(cudaMemcpy(d_tile_ranges.back().get(), tr.data(),
                             tr.size() * sizeof(float), cudaMemcpyHostToDevice),
                  cudaSuccess);
        tile_ptr = static_cast<const float*>(d_tile_ranges.back().get());
      }

      LiteRtNvidiaSubbyteGemvGroupMember& gm = group_members[i];
      gm.activation = ms.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8
                          ? d_act_fp32.get()
                          : d_act_bf16.get();
      gm.tile_ranges = tile_ptr;
      gm.num_tiles = ms.num_tiles;
      gm.act_mode = ms.act_mode;
      gm.packed_weights = static_cast<const uint8_t*>(d_weights[i].get());
      gm.scales = d_scales[i].get();
      gm.output = d_outs[ms.out_buf].get();
      gm.bit_width = ms.bit_width;
      gm.output_size = ms.output_size;
      gm.output_stride = buf_stride[ms.out_buf];
      gm.output_offset = member_offsets[i];
      gm.centered = ms.centered;
    }

    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                  group_members.data(), static_cast<int>(group_members.size()),
                  c.rows, c.input_size, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::vector<uint16_t>> h_outs(num_out_bufs);
    for (int b = 0; b < num_out_bufs; ++b) {
      h_outs[b].resize(static_cast<size_t>(c.rows) * buf_stride[b]);
      ASSERT_EQ(cudaMemcpy(h_outs[b].data(), d_outs[b].get(),
                           h_outs[b].size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (int r = 0; r < c.rows; ++r) {
        const size_t rb = static_cast<size_t>(r) * buf_stride[b];
        for (int p = 0; p < kPad; ++p) {
          EXPECT_EQ(h_outs[b][rb + p], kSentinel);
          EXPECT_EQ(h_outs[b][rb + buf_stride[b] - 1 - p], kSentinel);
        }
      }
    }

    for (size_t i = 0; i < c.members.size(); ++i) {
      const DynMemberSpec& ms = c.members[i];
      const std::vector<float>& act =
          ms.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8
              ? h_act_fp32
              : h_act_bf16_as_f32;
      const std::vector<uint16_t> host_exact = EvalGroupGemvDynamicInt8Host(
          act, h_weights[i], h_scales[i], ms.bit_width, c.rows, c.input_size,
          ms.output_size, ms.centered != 0);
      const std::vector<double> double_ref = EvalRotatedLinearDoubleReference(
          act, h_weights[i], h_scales[i], ms.bit_width, c.rows, c.input_size,
          ms.output_size, ms.centered != 0);

      for (int r = 0; r < c.rows; ++r) {
        const uint16_t* got_row =
            h_outs[ms.out_buf].data() +
            static_cast<size_t>(r) * buf_stride[ms.out_buf] + member_offsets[i];
        const uint16_t* exp_row =
            host_exact.data() + static_cast<size_t>(r) * ms.output_size;
        ASSERT_EQ(
            std::memcmp(got_row, exp_row,
                        static_cast<size_t>(ms.output_size) * sizeof(uint16_t)),
            0)
            << "host bit-exact mismatch member=" << i << " row=" << r;
        for (int o = 0; o < ms.output_size; ++o) {
          const uint16_t ref_bf16 = FloatToBf16Bits(static_cast<float>(
              double_ref[static_cast<size_t>(r) * ms.output_size + o]));
          EXPECT_LE(Bf16UlpDistance(got_row[o], ref_bf16), 1)
              << "member=" << i << " row=" << r << " o=" << o
              << " got=" << Bf16BitsToFloat(got_row[o]) << " ref="
              << double_ref[static_cast<size_t>(r) * ms.output_size + o];
        }
      }
    }
  }
}

TEST(Int2GemvTest, GroupGemvDynamicInt8ErrorNoLargerThanHeadOnDcInputs) {
  // Compare D2's exact-integer + FP32-epilogue group GEMV against HEAD's GPU
  // path (prologue emit=Dequantized -> BF16 GEMV with BF16 scales -> FP32
  // centered epilogue) on inputs with mean/std in {0, 0.35, 1.0}, both
  // centered INT2 and non-centered INT4/INT8.
  constexpr int kRows = 4;
  constexpr int kInput = 1024;
  constexpr int kOut = 64;
  struct ModeCase {
    int bit_width;
    bool centered;
  };
  const ModeCase mode_cases[] = {{2, true}, {4, false}, {8, false}};

  for (const ModeCase& mc : mode_cases) {
    for (const float dc_ratio : {0.0f, 0.35f, 1.0f}) {
      SCOPED_TRACE(::testing::Message()
                   << "bits=" << mc.bit_width << " centered=" << mc.centered
                   << " dc_ratio=" << dc_ratio);
      Random rng{330001u +
                 static_cast<uint32_t>(mc.bit_width * 97 +
                                       static_cast<int>(dc_ratio * 100))};
      std::vector<uint16_t> h_x_bf16(static_cast<size_t>(kRows) * kInput);
      std::vector<float> h_x_fp32(h_x_bf16.size());
      for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        // Uniform in [-sqrt(3), sqrt(3)] has std ~1.0, shifted by dc_ratio.
        const float v = dc_ratio + rng.Next() * 1.7320508f;
        h_x_bf16[i] = FloatToBf16Bits(v);
        h_x_fp32[i] = Bf16BitsToFloat(h_x_bf16[i]);
      }

      const size_t w_bytes =
          static_cast<size_t>(kOut) * kInput * mc.bit_width / 8;
      std::vector<uint8_t> h_w(w_bytes);
      for (uint8_t& byte : h_w) {
        byte = static_cast<uint8_t>(rng.state >> 24);
        rng.Next();
      }
      std::vector<float> h_scales_f32(kOut);
      std::vector<uint16_t> h_scales_bf16(kOut);
      for (int o = 0; o < kOut; ++o) {
        h_scales_f32[o] = 0.0113f + 0.0017f * static_cast<float>(o % 7);
        h_scales_bf16[o] = FloatToBf16Bits(h_scales_f32[o]);
      }

      auto d_x = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
      auto d_w = AllocateCuda(w_bytes);
      auto d_scales_f32 = AllocateCuda(h_scales_f32.size() * sizeof(float));
      auto d_scales_bf16 =
          AllocateCuda(h_scales_bf16.size() * sizeof(uint16_t));
      auto d_head_act = AllocateCuda(h_x_bf16.size() * sizeof(uint16_t));
      auto d_head_rsum =
          AllocateCuda(static_cast<size_t>(kRows) * sizeof(float));
      auto d_head_out =
          AllocateCuda(static_cast<size_t>(kRows) * kOut * sizeof(uint16_t));
      auto d_d2_out =
          AllocateCuda(static_cast<size_t>(kRows) * kOut * sizeof(uint16_t));

      ASSERT_EQ(cudaMemcpy(d_x.get(), h_x_bf16.data(),
                           h_x_bf16.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_w.get(), h_w.data(), w_bytes, cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_scales_f32.get(), h_scales_f32.data(),
                           h_scales_f32.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_scales_bf16.get(), h_scales_bf16.data(),
                           h_scales_bf16.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      // HEAD path: prologue emit=Dequantized -> plain GEMV -> FP32 centered
      // add.
      const LiteRtNvidiaRotatedLinearPrologueShape pro_shape = {
          kRows,
          kInput,
          /*d=*/0,
          /*two_stage=*/0,
          kLiteRtNvidiaRotatedLinearQuantMain,
          kLiteRtNvidiaRotatedLinearEmitDequantized};
      ASSERT_EQ(
          LiteRtNvidiaLaunchRotatedLinearPrologue(
              &pro_shape, d_x.get(), nullptr, nullptr, d_head_act.get(),
              nullptr,
              mc.centered ? static_cast<float*>(d_head_rsum.get()) : nullptr,
              nullptr),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
                    d_head_act.get(), static_cast<const uint8_t*>(d_w.get()),
                    d_scales_bf16.get(), d_head_out.get(), mc.bit_width, kRows,
                    kInput, kOut, nullptr),
                cudaSuccess);

      // D2 path: quantizing group GEMV with exact FP32 epilogue.
      LiteRtNvidiaSubbyteGemvGroupMember member = {};
      member.activation = d_x.get();
      member.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
      member.packed_weights = static_cast<const uint8_t*>(d_w.get());
      member.scales = d_scales_f32.get();
      member.output = d_d2_out.get();
      member.bit_width = mc.bit_width;
      member.output_size = kOut;
      member.output_stride = kOut;
      member.output_offset = 0;
      member.centered = mc.centered ? 1 : 0;
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&member, 1, kRows,
                                                       kInput, nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> h_head_out(static_cast<size_t>(kRows) * kOut);
      std::vector<float> h_head_rsum(kRows, 0.0f);
      std::vector<uint16_t> h_d2_out(static_cast<size_t>(kRows) * kOut);
      ASSERT_EQ(cudaMemcpy(h_head_out.data(), d_head_out.get(),
                           h_head_out.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      if (mc.centered) {
        ASSERT_EQ(cudaMemcpy(h_head_rsum.data(), d_head_rsum.get(),
                             h_head_rsum.size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaMemcpy(h_d2_out.data(), d_d2_out.get(),
                           h_d2_out.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);

      const std::vector<double> ref = EvalRotatedLinearDoubleReference(
          h_x_fp32, h_w, h_scales_f32, mc.bit_width, kRows, kInput, kOut,
          mc.centered);

      double head_sq = 0.0;
      double d2_sq = 0.0;
      double head_max = 0.0;
      double d2_max = 0.0;
      for (int r = 0; r < kRows; ++r) {
        for (int o = 0; o < kOut; ++o) {
          const size_t idx = static_cast<size_t>(r) * kOut + o;
          float head_val = Bf16BitsToFloat(h_head_out[idx]);
          if (mc.centered) {
            head_val = Bf16BitsToFloat(FloatToBf16Bits(
                head_val + 0.5f * h_scales_f32[o] * h_head_rsum[r]));
          }
          const float d2_val = Bf16BitsToFloat(h_d2_out[idx]);
          const double e_head =
              std::fabs(static_cast<double>(head_val) - ref[idx]);
          const double e_d2 = std::fabs(static_cast<double>(d2_val) - ref[idx]);
          head_sq += e_head * e_head;
          d2_sq += e_d2 * e_d2;
          head_max = std::max(head_max, e_head);
          d2_max = std::max(d2_max, e_d2);
          EXPECT_LE(
              Bf16UlpDistance(h_d2_out[idx],
                              FloatToBf16Bits(static_cast<float>(ref[idx]))),
              1)
              << "r=" << r << " o=" << o;
        }
      }
      const double head_rms =
          std::sqrt(head_sq / static_cast<double>(ref.size()));
      const double d2_rms = std::sqrt(d2_sq / static_cast<double>(ref.size()));
      EXPECT_LE(d2_rms, head_rms)
          << "d2_rms=" << d2_rms << " head_rms=" << head_rms;
      EXPECT_LE(d2_max, head_max)
          << "d2_max=" << d2_max << " head_max=" << head_max;
    }
  }
}

TEST(Int2GemvTest, PlainPerChannelGemvFp32OutputAndScalesMatchBitForBit) {
  // Verifies LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx with FP32 output
  // and/or FP32 per-channel scales across bit widths {2, 4, 8}, rows {1, 4},
  // short/long inputs, and fused INT4 RMS norm:
  //   1. output_fp32=1 rounded to BF16 matches output_fp32=0 bitwise.
  //   2. scales_fp32=1 with non-BF16-exact scales matches FP32 reference
  //   tightly
  //      and avoids both scale quantization and the 0.125 BF16 logit grid.
  //   3. Invalid flags are rejected cleanly.
  struct Case {
    int bit_width;
    int rows;
    int input_size;
    int output_size;
    bool normed;
  };
  const std::vector<Case> kCases = {
      {2, 1, 512, 37, false},  {4, 1, 512, 37, false},  {4, 4, 512, 29, true},
      {8, 1, 4096, 41, false}, {2, 3, 4096, 19, false},
  };

  for (const Case& c : kCases) {
    SCOPED_TRACE(::testing::Message()
                 << "bits=" << c.bit_width << " rows=" << c.rows
                 << " I=" << c.input_size << " O=" << c.output_size
                 << " normed=" << c.normed);
    const size_t x_count = static_cast<size_t>(c.rows) * c.input_size;
    const size_t w_bytes =
        static_cast<size_t>(c.output_size) * c.input_size * c.bit_width / 8;
    const size_t y_count = static_cast<size_t>(c.rows) * c.output_size;

    std::vector<uint16_t> h_x_bf16(x_count);
    std::vector<float> h_x_f32(x_count);
    for (size_t i = 0; i < x_count; ++i) {
      const float v =
          1.25f + 0.0625f * static_cast<float>(static_cast<int>(i % 31) - 15);
      h_x_bf16[i] = FloatToBf16Bits(v);
      h_x_f32[i] = Bf16BitsToFloat(h_x_bf16[i]);
    }
    std::vector<uint8_t> h_w(w_bytes);
    for (size_t i = 0; i < w_bytes; ++i) {
      h_w[i] = static_cast<uint8_t>((i * 53 + 17) & 0xffu);
    }
    // Non-BF16-exact FP32 scales producing logits in ~[16, 32) where BF16 has a
    // 0.125 grid spacing.
    std::vector<float> h_scales_f32(c.output_size);
    std::vector<uint16_t> h_scales_bf16(c.output_size);
    for (int o = 0; o < c.output_size; ++o) {
      h_scales_f32[o] = 0.037123f + 0.001319f * static_cast<float>(o % 11);
      h_scales_bf16[o] = FloatToBf16Bits(h_scales_f32[o]);
    }
    std::vector<float> h_norm_scale(c.input_size);
    for (int k = 0; k < c.input_size; ++k) {
      h_norm_scale[k] = 0.75f + 0.005f * static_cast<float>(k % 29);
    }

    auto d_x = AllocateCuda(x_count * sizeof(uint16_t));
    auto d_w = AllocateCuda(w_bytes);
    auto d_s_bf16 = AllocateCuda(c.output_size * sizeof(uint16_t));
    auto d_s_f32 = AllocateCuda(c.output_size * sizeof(float));
    auto d_norm = AllocateCuda(c.input_size * sizeof(float));
    auto d_out_bf16_sbf16 = AllocateCuda(y_count * sizeof(uint16_t));
    auto d_out_f32_sbf16 = AllocateCuda(y_count * sizeof(float));
    auto d_out_bf16_sf32 = AllocateCuda(y_count * sizeof(uint16_t));
    auto d_out_f32_sf32 = AllocateCuda(y_count * sizeof(float));

    ASSERT_EQ(cudaMemcpy(d_x.get(), h_x_bf16.data(), x_count * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_w.get(), h_w.data(), w_bytes, cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_s_bf16.get(), h_scales_bf16.data(),
                   c.output_size * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s_f32.get(), h_scales_f32.data(),
                         c.output_size * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_norm.get(), h_norm_scale.data(),
                         c.input_size * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);

    const float* norm_ptr =
        c.normed ? static_cast<const float*>(d_norm.get()) : nullptr;
    const float norm_eps = 1e-6f;
    const float norm_mult = 1.25f;

    ASSERT_EQ(
        LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
            d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s_bf16.get(),
            norm_ptr, norm_eps, norm_mult, d_out_bf16_sbf16.get(), c.bit_width,
            c.rows, c.input_size, c.output_size, nullptr),
        cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_bf16.get(), norm_ptr, norm_eps, norm_mult,
                  d_out_f32_sbf16.get(), c.bit_width, c.rows, c.input_size,
                  c.output_size, /*output_fp32=*/1, /*scales_fp32=*/0, nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), norm_ptr, norm_eps, norm_mult,
                  d_out_bf16_sf32.get(), c.bit_width, c.rows, c.input_size,
                  c.output_size, /*output_fp32=*/0, /*scales_fp32=*/1, nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), norm_ptr, norm_eps, norm_mult,
                  d_out_f32_sf32.get(), c.bit_width, c.rows, c.input_size,
                  c.output_size, /*output_fp32=*/1, /*scales_fp32=*/1, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> out_bf16_sbf16(y_count);
    std::vector<float> out_f32_sbf16(y_count);
    std::vector<uint16_t> out_bf16_sf32(y_count);
    std::vector<float> out_f32_sf32(y_count);
    ASSERT_EQ(cudaMemcpy(out_bf16_sbf16.data(), d_out_bf16_sbf16.get(),
                         y_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_f32_sbf16.data(), d_out_f32_sbf16.get(),
                         y_count * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_bf16_sf32.data(), d_out_bf16_sf32.get(),
                         y_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_f32_sf32.data(), d_out_f32_sf32.get(),
                         y_count * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    bool saw_sub_bf16_precision = false;
    for (int r = 0; r < c.rows; ++r) {
      double sum_sq = 0.0;
      for (int k = 0; k < c.input_size; ++k) {
        const double xk = h_x_f32[static_cast<size_t>(r) * c.input_size + k];
        sum_sq += xk * xk;
      }
      const double row_factor =
          c.normed
              ? (1.0 / std::sqrt(sum_sq / c.input_size + norm_eps)) * norm_mult
              : 1.0;
      for (int o = 0; o < c.output_size; ++o) {
        const size_t idx = static_cast<size_t>(r) * c.output_size + o;
        // Rounding the FP32 output to BF16 must match the BF16 store bitwise.
        EXPECT_EQ(FloatToBf16Bits(out_f32_sbf16[idx]), out_bf16_sbf16[idx])
            << "sbf16 r=" << r << " o=" << o;
        EXPECT_EQ(FloatToBf16Bits(out_f32_sf32[idx]), out_bf16_sf32[idx])
            << "sf32 r=" << r << " o=" << o;
        double acc = 0.0;
        for (int k = 0; k < c.input_size; ++k) {
          const double xk = h_x_f32[static_cast<size_t>(r) * c.input_size + k] *
                            (c.normed ? h_norm_scale[k] : 1.0);
          const double wv = static_cast<double>(DecodeSubbyte(
              h_w, static_cast<size_t>(o) * c.input_size + k, c.bit_width));
          acc += xk * wv;
        }
        const double ref_f32 = acc * h_scales_f32[o] * row_factor;
        EXPECT_NEAR(out_f32_sf32[idx], ref_f32,
                    1e-4 * (1.0 + std::fabs(ref_f32)))
            << "r=" << r << " o=" << o;
        if (FloatToU32Bits(out_f32_sf32[idx]) !=
            FloatToU32Bits(Bf16BitsToFloat(out_bf16_sf32[idx]))) {
          saw_sub_bf16_precision = true;
        }
      }
    }
    EXPECT_TRUE(saw_sub_bf16_precision);

    // Invalid flag values rejected.
    EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), nullptr, 0.0f, 1.0f, d_out_f32_sf32.get(),
                  c.bit_width, c.rows, c.input_size, c.output_size,
                  /*output_fp32=*/2, /*scales_fp32=*/1, nullptr),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()),
                  d_s_f32.get(), nullptr, 0.0f, 1.0f, d_out_f32_sf32.get(),
                  c.bit_width, c.rows, c.input_size, c.output_size,
                  /*output_fp32=*/1, /*scales_fp32=*/-1, nullptr),
              cudaErrorInvalidValue);
  }
}

TEST(Int2GemvTest, Int8SwigluGemvMatchesPlainBitsAndHostSilu) {
  struct Case {
    int input_size;
    int rows;
    int gate_first;
    int gate_size;
  };
  const std::vector<Case> kCases = {
      {2048, 1280, 0, 512},   {2048, 1280, 256, 512}, {2048, 1024, 0, 512},
      {2048, 1283, 129, 512}, {4096, 1280, 0, 512},   {512, 400, 16, 128},
  };
  auto bf16_ulp_diff = [](uint16_t a, uint16_t b) -> int32_t {
    const auto ord = [](uint16_t bits) -> int32_t {
      const int32_t s = static_cast<int32_t>(bits);
      return (bits & 0x8000u) ? (0x8000 - (s & 0x7fff)) : (0x8000 + s);
    };
    return std::abs(ord(a) - ord(b));
  };

  for (const Case& c : kCases) {
    SCOPED_TRACE(::testing::Message()
                 << "I=" << c.input_size << " rows=" << c.rows
                 << " gate_first=" << c.gate_first
                 << " gate_size=" << c.gate_size);
    ASSERT_TRUE(LiteRtNvidiaInt8SwigluGemvSupports(c.input_size, c.rows,
                                                   c.gate_first, c.gate_size));
    const int plain_rows = c.rows - 2 * c.gate_size;
    const size_t w_bytes = static_cast<size_t>(c.rows) * c.input_size;

    std::vector<uint16_t> h_x(c.input_size);
    for (int k = 0; k < c.input_size; ++k) {
      const float v =
          -1.25f + 0.0625f * static_cast<float>((k * 17 + 5) % 41);
      h_x[k] = FloatToBf16Bits(v);
    }
    std::vector<uint8_t> h_w(w_bytes);
    for (size_t i = 0; i < w_bytes; ++i) {
      h_w[i] = static_cast<uint8_t>((i * 61 + 29) & 0xffu);
    }
    std::vector<uint16_t> h_s(c.rows);
    for (int r = 0; r < c.rows; ++r) {
      const float s = 0.0025f + 0.00037f * static_cast<float>(r % 19);
      h_s[r] = FloatToBf16Bits(s);
    }

    auto d_x = AllocateCuda(static_cast<size_t>(c.input_size) * 2);
    auto d_w = AllocateCuda(w_bytes);
    auto d_s = AllocateCuda(static_cast<size_t>(c.rows) * 2);
    auto d_gated = AllocateCuda(static_cast<size_t>(c.gate_size) * 2);
    auto d_plain = plain_rows > 0
                       ? AllocateCuda(static_cast<size_t>(plain_rows) * 2)
                       : AllocateCuda(2);
    auto d_ref_bf16 = AllocateCuda(static_cast<size_t>(c.rows) * 2);
    auto d_ref_bf16_opb8 = AllocateCuda(static_cast<size_t>(c.rows) * 2);
    auto d_ref_f32 = AllocateCuda(static_cast<size_t>(c.rows) * sizeof(float));

    ASSERT_EQ(cudaMemcpy(d_x.get(), h_x.data(), h_x.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_w.get(), h_w.data(), w_bytes, cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s.get(), h_s.data(), h_s.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    void* plain_ptr = plain_rows > 0 ? d_plain.get() : nullptr;
    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  d_gated.get(), plain_ptr, c.input_size, c.rows, c.gate_first,
                  c.gate_size, nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  d_ref_bf16.get(), /*bit_width=*/8, /*rows=*/1, c.input_size,
                  c.rows, nullptr),
              cudaSuccess);
    LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(8);
    const cudaError_t opb8_status =
        LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
            d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
            d_ref_bf16_opb8.get(), /*bit_width=*/8, /*rows=*/1, c.input_size,
            c.rows, nullptr);
    LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(0);
    ASSERT_EQ(opb8_status, cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  nullptr, 0.0f, 1.0f, d_ref_f32.get(), /*bit_width=*/8,
                  /*rows=*/1, c.input_size, c.rows, /*output_fp32=*/1,
                  /*scales_fp32=*/0, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> got_gated(c.gate_size);
    std::vector<uint16_t> got_plain(plain_rows);
    std::vector<uint16_t> ref_bf16(c.rows);
    std::vector<uint16_t> ref_bf16_opb8(c.rows);
    std::vector<float> ref_f32(c.rows);
    ASSERT_EQ(cudaMemcpy(got_gated.data(), d_gated.get(), got_gated.size() * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    if (plain_rows > 0) {
      ASSERT_EQ(cudaMemcpy(got_plain.data(), d_plain.get(),
                           got_plain.size() * 2, cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    ASSERT_EQ(cudaMemcpy(ref_bf16.data(), d_ref_bf16.get(), ref_bf16.size() * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ref_bf16_opb8.data(), d_ref_bf16_opb8.get(),
                         ref_bf16_opb8.size() * 2, cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ref_f32.data(), d_ref_f32.get(),
                         ref_f32.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    int plain_idx = 0;
    for (int r = 0; r < c.rows; ++r) {
      if (r >= c.gate_first && r < c.gate_first + 2 * c.gate_size) continue;
      EXPECT_EQ(got_plain[plain_idx], ref_bf16[r]) << "plain r=" << r;
      EXPECT_EQ(got_plain[plain_idx], ref_bf16_opb8[r]) << "opb8 r=" << r;
      ++plain_idx;
    }
    EXPECT_EQ(plain_idx, plain_rows);

    int exact = 0;
    for (int n = 0; n < c.gate_size; ++n) {
      const float g = ref_f32[c.gate_first + n];
      const float u = ref_f32[c.gate_first + c.gate_size + n];
      const float host_val = g / (1.0f + std::exp(-g)) * u;
      const uint16_t want = FloatToBf16Bits(host_val);
      EXPECT_LE(bf16_ulp_diff(got_gated[n], want), 1) << "gated n=" << n;
      if (got_gated[n] == want) ++exact;
    }
    EXPECT_GE(exact * 100, c.gate_size * 99);

    // Second launch gives bit-identical results.
    ASSERT_EQ(cudaMemset(d_gated.get(), 0, got_gated.size() * 2), cudaSuccess);
    if (plain_rows > 0) {
      ASSERT_EQ(cudaMemset(d_plain.get(), 0, got_plain.size() * 2),
                cudaSuccess);
    }
    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                  d_x.get(), static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  d_gated.get(), plain_ptr, c.input_size, c.rows, c.gate_first,
                  c.gate_size, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> got_gated2(c.gate_size);
    ASSERT_EQ(cudaMemcpy(got_gated2.data(), d_gated.get(),
                         got_gated2.size() * 2, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(got_gated2, got_gated);
    if (plain_rows > 0) {
      std::vector<uint16_t> got_plain2(plain_rows);
      ASSERT_EQ(cudaMemcpy(got_plain2.data(), d_plain.get(),
                           got_plain2.size() * 2, cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(got_plain2, got_plain);
    }
  }

  // Unsupported shapes rejected by Supports and launcher.
  EXPECT_FALSE(LiteRtNvidiaInt8SwigluGemvSupports(2048, 384, 0, 128));
  EXPECT_FALSE(LiteRtNvidiaInt8SwigluGemvSupports(2048, 2049, 0, 512));
  EXPECT_FALSE(LiteRtNvidiaInt8SwigluGemvSupports(2048, 1024, 1, 512));
  EXPECT_FALSE(LiteRtNvidiaInt8SwigluGemvSupports(2056, 1280, 0, 512));
  auto d_dummy = AllocateCuda(64);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                d_dummy.get(), static_cast<const uint8_t*>(d_dummy.get()),
                d_dummy.get(), d_dummy.get(), d_dummy.get(), 2048, 384, 0, 128,
                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                d_dummy.get(), static_cast<const uint8_t*>(d_dummy.get()),
                d_dummy.get(), d_dummy.get(), d_dummy.get(), 2048, 2049, 0, 512,
                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                d_dummy.get(), static_cast<const uint8_t*>(d_dummy.get()),
                d_dummy.get(), d_dummy.get(), d_dummy.get(), 2048, 1024, 1, 512,
                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                d_dummy.get(), static_cast<const uint8_t*>(d_dummy.get()),
                d_dummy.get(), d_dummy.get(), d_dummy.get(), 2056, 1280, 0, 512,
                nullptr),
            cudaErrorInvalidValue);
  // Null plain rejected when rows > 2 * gate_size.
  EXPECT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                d_dummy.get(), static_cast<const uint8_t*>(d_dummy.get()),
                d_dummy.get(), d_dummy.get(), nullptr, 2048, 1280, 0, 512,
                nullptr),
            cudaErrorInvalidValue);
}

TEST(Int2GemvTest, GroupGemvDynamicInt8Fp32OutputMatchesPreRoundingBitForBit) {
  // Verifies LiteRtNvidiaSubbyteGemvGroupMember::output_fp32 == 1 produces
  // FP32 outputs bitwise equal to EvalGroupGemvDynamicInt8HostFp32 (the exact
  // FP32 value before BF16 rounding), including mixed FP32 + BF16 members in
  // one launch and rotated FP32 tiled activations.
  constexpr int kInput = 512;
  constexpr int kOut0 = 29;
  constexpr int kOut1 = 17;
  constexpr int kOut2 = 23;
  constexpr int kTiles = 8;
  constexpr int kPaddedTiles = kLiteRtNvidiaSubbyteGemvTileRangePad;

  for (const int rows : {1, 4}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows);
    const size_t x_count = static_cast<size_t>(rows) * kInput;
    std::vector<float> h_x_fp32(x_count);
    std::vector<uint16_t> h_x_bf16(x_count);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < kInput; ++k) {
        const float v =
            0.35f +
            0.0913f * static_cast<float>(
                          static_cast<int>((r * 37 + k * 13) % 41) - 20);
        h_x_fp32[static_cast<size_t>(r) * kInput + k] = v;
        h_x_bf16[static_cast<size_t>(r) * kInput + k] = FloatToBf16Bits(v);
      }
    }
    std::vector<float> h_x_bf16_f32(x_count);
    for (size_t i = 0; i < x_count; ++i) {
      h_x_bf16_f32[i] = Bf16BitsToFloat(h_x_bf16[i]);
    }
    // Build valid padded tile_ranges for h_x_fp32.
    std::vector<float> h_ranges(static_cast<size_t>(rows) * kPaddedTiles * 2,
                                0.0f);
    for (int r = 0; r < rows; ++r) {
      const int chunk = kInput / kTiles;
      for (int t = 0; t < kTiles; ++t) {
        float mn = 0.0f;
        float mx = 0.0f;
        for (int k = t * chunk; k < (t + 1) * chunk; ++k) {
          const float v = h_x_fp32[static_cast<size_t>(r) * kInput + k];
          mn = std::fmin(mn, v);
          mx = std::fmax(mx, v);
        }
        const size_t idx = (static_cast<size_t>(r) * kPaddedTiles + t) * 2;
        h_ranges[idx + 0] = mn;
        h_ranges[idx + 1] = mx;
      }
    }

    auto make_w = [&](int bits, int out_ch, uint32_t seed) {
      std::vector<uint8_t> w(static_cast<size_t>(out_ch) * kInput * bits / 8);
      for (size_t i = 0; i < w.size(); ++i) {
        w[i] = static_cast<uint8_t>((i * 41 + seed) & 0xffu);
      }
      return w;
    };
    auto make_s = [](int out_ch, float base) {
      std::vector<float> s(out_ch);
      for (int o = 0; o < out_ch; ++o) {
        s[o] = base + 0.00173f * static_cast<float>(o % 13);
      }
      return s;
    };
    const std::vector<uint8_t> h_w0 = make_w(2, kOut0, 11);
    const std::vector<uint8_t> h_w1 = make_w(4, kOut1, 29);
    const std::vector<uint8_t> h_w2 = make_w(8, kOut2, 53);
    const std::vector<float> h_s0 = make_s(kOut0, 0.0193f);
    const std::vector<float> h_s1 = make_s(kOut1, 0.0137f);
    const std::vector<float> h_s2 = make_s(kOut2, 0.0079f);

    auto d_x_fp32 = AllocateCuda(x_count * sizeof(float));
    auto d_x_bf16 = AllocateCuda(x_count * sizeof(uint16_t));
    auto d_ranges = AllocateCuda(h_ranges.size() * sizeof(float));
    auto d_w0 = AllocateCuda(h_w0.size());
    auto d_w1 = AllocateCuda(h_w1.size());
    auto d_w2 = AllocateCuda(h_w2.size());
    auto d_s0 = AllocateCuda(h_s0.size() * sizeof(float));
    auto d_s1 = AllocateCuda(h_s1.size() * sizeof(float));
    auto d_s2 = AllocateCuda(h_s2.size() * sizeof(float));
    auto d_y0_f32 =
        AllocateCuda(static_cast<size_t>(rows) * kOut0 * sizeof(float));
    auto d_y1_bf16 =
        AllocateCuda(static_cast<size_t>(rows) * kOut1 * sizeof(uint16_t));
    auto d_y2_f32 =
        AllocateCuda(static_cast<size_t>(rows) * kOut2 * sizeof(float));

    ASSERT_EQ(cudaMemcpy(d_x_fp32.get(), h_x_fp32.data(),
                         x_count * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_x_bf16.get(), h_x_bf16.data(),
                         x_count * sizeof(uint16_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_ranges.get(), h_ranges.data(),
                   h_ranges.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w0.get(), h_w0.data(), h_w0.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w1.get(), h_w1.data(), h_w1.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w2.get(), h_w2.data(), h_w2.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s0.get(), h_s0.data(), h_s0.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s1.get(), h_s1.data(), h_s1.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s2.get(), h_s2.data(), h_s2.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    // Mixed group: m0 centered INT2 FP32 output (tiled FP32 act), m1 INT4 BF16
    // output (tiled FP32 act), m2 INT8 FP32 output (unrotated BF16 act).
    LiteRtNvidiaSubbyteGemvGroupMember members[3] = {};
    members[0].activation = d_x_fp32.get();
    members[0].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[0].num_tiles = kTiles;
    members[0].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[0].packed_weights = static_cast<const uint8_t*>(d_w0.get());
    members[0].scales = d_s0.get();
    members[0].output = d_y0_f32.get();
    members[0].bit_width = 2;
    members[0].output_size = kOut0;
    members[0].output_stride = kOut0;
    members[0].output_offset = 0;
    members[0].centered = 1;
    members[0].output_fp32 = 1;

    members[1].activation = d_x_fp32.get();
    members[1].tile_ranges = static_cast<const float*>(d_ranges.get());
    members[1].num_tiles = kTiles;
    members[1].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[1].packed_weights = static_cast<const uint8_t*>(d_w1.get());
    members[1].scales = d_s1.get();
    members[1].output = d_y1_bf16.get();
    members[1].bit_width = 4;
    members[1].output_size = kOut1;
    members[1].output_stride = kOut1;
    members[1].output_offset = 0;
    members[1].centered = 0;
    members[1].output_fp32 = 0;

    members[2].activation = d_x_bf16.get();
    members[2].act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
    members[2].packed_weights = static_cast<const uint8_t*>(d_w2.get());
    members[2].scales = d_s2.get();
    members[2].output = d_y2_f32.get();
    members[2].bit_width = 8;
    members[2].output_size = kOut2;
    members[2].output_stride = kOut2;
    members[2].output_offset = 0;
    members[2].centered = 0;
    members[2].output_fp32 = 1;

    ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(members, 3, rows, kInput,
                                                     nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got0(static_cast<size_t>(rows) * kOut0);
    std::vector<uint16_t> got1(static_cast<size_t>(rows) * kOut1);
    std::vector<float> got2(static_cast<size_t>(rows) * kOut2);
    ASSERT_EQ(cudaMemcpy(got0.data(), d_y0_f32.get(),
                         got0.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(got1.data(), d_y1_bf16.get(), got1.size() * sizeof(uint16_t),
                   cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got2.data(), d_y2_f32.get(),
                         got2.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    const std::vector<float> exp0 = EvalGroupGemvDynamicInt8HostFp32(
        h_x_fp32, h_w0, h_s0, 2, rows, kInput, kOut0, /*centered=*/true);
    const std::vector<uint16_t> exp1 = EvalGroupGemvDynamicInt8Host(
        h_x_fp32, h_w1, h_s1, 4, rows, kInput, kOut1, /*centered=*/false);
    const std::vector<float> exp2 = EvalGroupGemvDynamicInt8HostFp32(
        h_x_bf16_f32, h_w2, h_s2, 8, rows, kInput, kOut2, /*centered=*/false);

    ASSERT_EQ(got0.size(), exp0.size());
    for (size_t i = 0; i < got0.size(); ++i) {
      EXPECT_EQ(FloatToU32Bits(got0[i]), FloatToU32Bits(exp0[i]))
          << "m0 i=" << i << " got=" << got0[i] << " exp=" << exp0[i];
    }
    EXPECT_EQ(got1, exp1);
    ASSERT_EQ(got2.size(), exp2.size());
    for (size_t i = 0; i < got2.size(); ++i) {
      EXPECT_EQ(FloatToU32Bits(got2[i]), FloatToU32Bits(exp2[i]))
          << "m2 i=" << i << " got=" << got2[i] << " exp=" << exp2[i];
    }

    // Invalid output_fp32 is rejected.
    LiteRtNvidiaSubbyteGemvGroupMember bad = members[0];
    bad.output_fp32 = 2;
    EXPECT_EQ(
        LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&bad, 1, rows, kInput, nullptr),
        cudaErrorInvalidValue);
  }
}

// Runs the separate launches and the fused launch of `group` on `stream` for
// the row it holds and compares everything they write; the state is left
// zero.
void CheckFusedGroup(FusedGroup& group, cudaStream_t stream) {
  ASSERT_NO_FATAL_FAILURE(group.Poison());
  ASSERT_EQ(group.LaunchTwo(stream), cudaSuccess);
  ASSERT_EQ(group.LaunchFused(stream), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(group.ExpectFusedMatchesTwo());
  const std::vector<uint32_t> state = group.State();
  EXPECT_EQ(state[0], 0u) << "done mask";
  EXPECT_EQ(state[1], 0u) << "exit count";
}

TEST(Int2GemvTest, RotatedGroupFusedMatchesTwoLaunchesBitForBit) {
  ScopedRotatedGroupFused enabled(1);
  int supported = 0;
  int declined = 0;
  uint32_t seed = 20261u;

  // Every rotation shape with one- and two-stage keys, the default tiles, and
  // members of all three widths (a centered INT2 one, an FP32 output).
  for (const int input_size : {256, 1024, 2048, 4096, 8192}) {
    for (const int d : {32, 64, 128, 256}) {
      if (input_size % d != 0) continue;
      for (const int two_stage : {0, 1}) {
        const LiteRtNvidiaRotatedLinearRotationShape shape = {
            1, input_size, d, two_stage,
            kLiteRtNvidiaRotatedLinearRotationOutFp32};
        if (!LiteRtNvidiaRotatedLinearRotationSupports(&shape)) continue;
        SCOPED_TRACE(::testing::Message() << "in=" << input_size << " d=" << d
                                          << " two_stage=" << two_stage);
        FusedGroup group(
            input_size, {{d, two_stage, 0}},
            {{0, 2, 257, 1, 0}, {0, 4, 96, 0, 1}, {0, 8, 40, 0, 0}}, ++seed);
        if (!group.Supported()) {
          ++declined;
          EXPECT_EQ(group.LaunchFused(nullptr), cudaErrorNotSupported);
          continue;
        }
        ++supported;
        ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
      }
    }
  }
  // The default tiles of d = 256 at 8192 inputs are 64, beyond the done
  // mask; an odd m of a two-stage key is not the vectorized rotation.
  EXPECT_GE(supported, 24);
  EXPECT_GE(declined, 1);

  // 128- and 256-thread blocks: every block width, every uniform weight
  // width (centered for INT2), one tile, the default and the most.
  for (const int input_size : {2048, 4096}) {
    for (const int opb : {1, 2, 4, 8}) {
      ScopedOutputsPerBlock forced(opb);
      for (const int bits : {2, 4, 8}) {
        for (const int tiles : {1, 0, 16}) {
          SCOPED_TRACE(::testing::Message()
                       << "in=" << input_size << " opb=" << opb
                       << " bits=" << bits << " tiles=" << tiles);
          FusedGroup group(
              input_size, {{64, input_size == 2048 ? 1 : 0, tiles}},
              {{0, bits, 523, bits == 2 ? 1 : 0, bits == 4 ? 1 : 0}}, ++seed);
          ASSERT_TRUE(group.Supported());
          ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
        }
      }
    }
  }

  // Two to four keys of one row, members over each; 32 tiles fill the mask.
  {
    SCOPED_TRACE("2 keys");
    FusedGroup group(2048, {{64, 1, 0}, {32, 0, 0}},
                     {{0, 4, 300, 0, 0}, {1, 2, 200, 1, 0}, {1, 8, 64, 0, 1}},
                     ++seed);
    ASSERT_TRUE(group.Supported());
    ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
  }
  {
    SCOPED_TRACE("3 keys");
    FusedGroup group(4096, {{64, 1, 5}, {128, 0, 7}, {256, 1, 3}},
                     {{2, 4, 130, 0, 0}, {0, 4, 70, 0, 0}, {1, 4, 9, 0, 0}},
                     ++seed);
    ASSERT_TRUE(group.Supported());
    ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
  }
  {
    SCOPED_TRACE("4 keys, 32 tiles");
    FusedGroup group(2048, {{64, 1, 8}, {32, 0, 8}, {128, 1, 8}, {64, 0, 8}},
                     {{3, 2, 100, 1, 0},
                      {2, 4, 100, 0, 0},
                      {1, 8, 100, 0, 0},
                      {0, 4, 100, 0, 1}},
                     ++seed);
    ASSERT_EQ(group.tiles(), 32);
    ASSERT_TRUE(group.Supported());
    ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
  }
  // More members than a launch holds: the rest are a group launch behind it.
  {
    SCOPED_TRACE("11 members");
    std::vector<FusedMemberSpec> members;
    for (int i = 0; i < 11; ++i) {
      const int bits = i % 3 == 0 ? 2 : (i % 3 == 1 ? 4 : 8);
      members.push_back(
          {i % 2, bits, 33 + 17 * i, bits == 2 ? 1 : 0, i % 4 == 3});
    }
    FusedGroup group(2048, {{64, 1, 0}, {128, 0, 0}}, members, ++seed);
    ASSERT_TRUE(group.Supported());
    ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
  }

  // Rows whose quantizer is degenerate or whose values are not finite.
  {
    FusedGroup group(2048, {{64, 1, 0}},
                     {{0, 2, 257, 1, 0}, {0, 4, 96, 0, 1}, {0, 8, 40, 0, 0}},
                     ++seed);
    ASSERT_TRUE(group.Supported());
    std::vector<uint16_t> row(2048, 0);
    {
      SCOPED_TRACE("all-zero row");
      group.SetInputBits(row);
      ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
    }
    {
      SCOPED_TRACE("negative zeros");
      for (size_t i = 0; i < row.size(); i += 3) row[i] = 0x8000u;
      group.SetInputBits(row);
      ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
    }
    {
      SCOPED_TRACE("an infinity and a NaN");
      Random random{99u};
      for (uint16_t& value : row) value = FloatToBf16Bits(random.Next());
      row[17] = 0x7f80u;
      row[1033] = 0x7fc0u;
      group.SetInputBits(row);
      ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
    }
  }
}

// GEMV blocks compute the tiles of tile CTAs that are not running, and the
// result is that of the separate launches whoever computes a tile.
TEST(Int2GemvTest, RotatedGroupFusedHelpPathBitExact) {
  ScopedRotatedGroupFused enabled(1);
  uint32_t seed = 4242u;
  struct HelpCase {
    int input_size;
    std::vector<FusedKeySpec> keys;
    std::vector<FusedMemberSpec> members;
  };
  const HelpCase cases[] = {
      {2048, {{64, 1, 0}}, {{0, 4, 2048, 0, 0}, {0, 2, 300, 1, 0}}},
      {4096,
       {{64, 1, 0}, {128, 0, 8}},
       {{0, 8, 264, 0, 0}, {1, 4, 1024, 0, 1}}},
      {1024, {{32, 0, 0}}, {{0, 4, 9, 0, 0}}},
  };
  for (const HelpCase& c : cases) {
    FusedGroup group(c.input_size, c.keys, c.members, ++seed);
    ASSERT_TRUE(group.Supported());
    const uint32_t all =
        group.tiles() == 32 ? 0xffffffffu : (1u << group.tiles()) - 1u;
    // No tile CTA runs, one does not, every other one does not.
    for (const uint32_t skip :
         {all, 1u << (group.tiles() / 2), 0x55555555u & all}) {
      for (const int32_t help_after : {0, 3, -1}) {
        SCOPED_TRACE(::testing::Message()
                     << "in=" << c.input_size << " skip=" << skip
                     << " help_after=" << help_after);
        ScopedRotatedGroupFusedDebug debug(help_after, skip);
        const uint32_t helped_before = group.State()[2];
        group.SetInput(++seed);
        ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
        uint32_t skipped = 0;
        for (uint32_t bits = skip; bits != 0; bits &= bits - 1) ++skipped;
        EXPECT_GE(group.State()[2] - helped_before, skipped);
      }
    }
    // Blocks that do not wait at all compute tiles alongside the tile CTAs.
    {
      SCOPED_TRACE(::testing::Message() << "in=" << c.input_size << " eager");
      ScopedRotatedGroupFusedDebug debug(0, 0);
      for (int i = 0; i < 20; ++i) {
        group.SetInput(++seed);
        ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
      }
    }
  }
}

// A thousand launches on one state without a wait in between: each leaves the
// mask and the exit count zero for the next.
TEST(Int2GemvTest, RotatedGroupFusedStateSelfResets) {
  ScopedRotatedGroupFused enabled(1);
  FusedGroup group(2048, {{64, 1, 0}, {64, 0, 0}},
                   {{0, 4, 700, 0, 0}, {1, 2, 300, 1, 0}}, 31337u);
  ASSERT_TRUE(group.Supported());
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(group.Poison());
  ASSERT_EQ(group.LaunchTwo(stream), cudaSuccess);
  for (int i = 0; i < 1000; ++i) {
    ASSERT_EQ(group.LaunchFused(stream), cudaSuccess);
  }
  ASSERT_NO_FATAL_FAILURE(group.ExpectFusedMatchesTwo());
  const std::vector<uint32_t> state = group.State();
  EXPECT_EQ(state[0], 0u);
  EXPECT_EQ(state[1], 0u);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// A chain of fused launches captured in a CUDA graph, each group's first
// output the next group's row, replayed with a new row each time: every
// replay is the chain of separate launches, bit for bit. The last two groups
// share one state, in sequence.
TEST(Int2GemvTest, RotatedGroupFusedGraphCaptureMultiReplay) {
  ScopedRotatedGroupFused enabled(1);
  constexpr int kInput = 1024;
  constexpr int kGroups = 10;
  constexpr int kReplays = 200;
  CudaAllocation shared_state =
      AllocateCuda(kFusedStateWords * sizeof(uint32_t));
  ASSERT_EQ(
      cudaMemset(shared_state.get(), 0, kFusedStateWords * sizeof(uint32_t)),
      cudaSuccess);
  std::vector<std::unique_ptr<FusedGroup>> groups;
  for (int i = 0; i < kGroups; ++i) {
    // Member 0 is the BF16 row of the next group.
    const std::vector<FusedKeySpec> keys =
        i % 3 == 2
            ? std::vector<FusedKeySpec>{{64, 1, 0}, {32, 0, 0}}
            : std::vector<FusedKeySpec>{{i % 2 == 0 ? 64 : 32, i % 2, 0}};
    std::vector<FusedMemberSpec> members = {
        {0, i % 2 == 0 ? 4 : 8, kInput, 0, 0}};
    if (i % 3 == 2) members.push_back({1, 2, 77, 1, 0});
    groups.push_back(std::make_unique<FusedGroup>(
        kInput, keys, members, 5000u + i,
        i >= kGroups - 2 ? shared_state.get() : nullptr));
    ASSERT_TRUE(groups.back()->Supported()) << i;
  }

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  const auto chain = [&](bool fused) -> cudaError_t {
    for (int i = 0; i < kGroups; ++i) {
      FusedGroup& group = *groups[i];
      cudaError_t status =
          fused ? group.LaunchFused(stream) : group.LaunchTwo(stream);
      if (status != cudaSuccess) return status;
      if (i + 1 < kGroups) {
        FusedGroup& next = *groups[i + 1];
        status =
            cudaMemcpyAsync(fused ? next.x_fused() : next.x_two(),
                            fused ? group.out_fused(0) : group.out_two(0),
                            next.XBytes(), cudaMemcpyDeviceToDevice, stream);
        if (status != cudaSuccess) return status;
      }
    }
    return cudaSuccess;
  };

  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  const cudaError_t captured = chain(/*fused=*/true);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(captured, cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

  for (int replay = 0; replay < kReplays; ++replay) {
    SCOPED_TRACE(::testing::Message() << "replay " << replay);
    for (const auto& group : groups) {
      ASSERT_NO_FATAL_FAILURE(group->Poison());
    }
    groups[0]->SetInput(900u + replay);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(chain(/*fused=*/false), cudaSuccess);
    for (const auto& group : groups) {
      ASSERT_NO_FATAL_FAILURE(group->ExpectFusedMatchesTwo());
      const std::vector<uint32_t> state = group->State();
      ASSERT_EQ(state[0], 0u);
      ASSERT_EQ(state[1], 0u);
    }
  }
  // The chain carried values, not NaN or infinities, to its end.
  const std::vector<uint8_t> last = groups.back()->OutTwoBytes(0);
  int finite = 0;
  int distinct = 0;
  for (size_t i = 0; i + 1 < last.size(); i += 2) {
    const uint16_t bits = static_cast<uint16_t>(last[i] | (last[i + 1] << 8));
    if (std::isfinite(Bf16BitsToFloat(bits))) ++finite;
    if (i >= 2 && (last[i] != last[i - 2] || last[i + 1] != last[i - 1])) {
      ++distinct;
    }
  }
  EXPECT_EQ(finite, kInput);
  EXPECT_GT(distinct, kInput / 2);

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Fused launches on two streams at once, their grids together far more CTAs
// than the device holds, with long launches of another kernel on a third
// stream: nothing waits for a CTA that is not running, so everything
// finishes (the test ends the process after 60 seconds instead of hanging),
// and the results are those of the separate launches. Then the same from two
// captured graphs.
TEST(Int2GemvTest, RotatedGroupFusedConcurrentStreamsNoHang) {
  ScopedRotatedGroupFused enabled(1);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  // 256-thread CTAs: 16 + 768 and 20 + 1024 of them.
  FusedGroup a(4096, {{64, 1, 0}}, {{0, 4, 4096, 0, 0}, {0, 8, 2048, 0, 0}},
               1u);
  FusedGroup b(4096, {{64, 1, 0}, {128, 0, 4}},
               {{0, 2, 4096, 1, 0}, {1, 4, 4096, 0, 1}}, 2u);
  ASSERT_TRUE(a.Supported());
  ASSERT_TRUE(b.Supported());
  ASSERT_NO_FATAL_FAILURE(a.Poison());
  ASSERT_NO_FATAL_FAILURE(b.Poison());
  ASSERT_EQ(a.LaunchTwo(nullptr), cudaSuccess);
  ASSERT_EQ(b.LaunchTwo(nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // The long launches: the unfused prologue over 1024 rows of 8192.
  constexpr int kLongRows = 1024;
  constexpr int kLongInput = 8192;
  CudaAllocation long_x = AllocateCuda(size_t{kLongRows} * kLongInput * 2);
  CudaAllocation long_out = AllocateCuda(size_t{kLongRows} * kLongInput * 2);
  CudaAllocation long_rot = AllocateCuda(size_t{256} * 256 * 4);
  ASSERT_EQ(cudaMemset(long_x.get(), 0x3c, size_t{kLongRows} * kLongInput * 2),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(long_rot.get(), 0, size_t{256} * 256 * 4), cudaSuccess);
  const LiteRtNvidiaRotatedLinearPrologueShape long_shape = {
      kLongRows,
      kLongInput,
      256,
      0,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitDequantized};

  cudaStream_t stream_a = nullptr;
  cudaStream_t stream_b = nullptr;
  cudaStream_t stream_long = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream_a), cudaSuccess);
  ASSERT_EQ(cudaStreamCreate(&stream_b), cudaSuccess);
  ASSERT_EQ(cudaStreamCreate(&stream_long), cudaSuccess);
  const std::vector<cudaStream_t> streams = {stream_a, stream_b, stream_long};

  constexpr int kBatches = 50;
  constexpr int kPerBatch = 100;
  for (int batch = 0; batch < kBatches; ++batch) {
    ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                  &long_shape, long_x.get(),
                  static_cast<const float*>(long_rot.get()), nullptr,
                  long_out.get(), nullptr, nullptr, stream_long),
              cudaSuccess);
    for (int i = 0; i < kPerBatch; ++i) {
      ASSERT_EQ(a.LaunchFused(stream_a), cudaSuccess);
      ASSERT_EQ(b.LaunchFused(stream_b), cudaSuccess);
    }
    ASSERT_NO_FATAL_FAILURE(AwaitStreamsOrDie(streams, deadline));
  }
  ASSERT_NO_FATAL_FAILURE(a.ExpectFusedMatchesTwo());
  ASSERT_NO_FATAL_FAILURE(b.ExpectFusedMatchesTwo());

  // Two captured graphs of fused launches, launched on the two streams.
  constexpr int kGraphCalls = 10;
  cudaGraph_t graphs[2] = {nullptr, nullptr};
  cudaGraphExec_t execs[2] = {nullptr, nullptr};
  FusedGroup* const groups[2] = {&a, &b};
  for (int g = 0; g < 2; ++g) {
    ASSERT_EQ(cudaStreamBeginCapture(streams[g], cudaStreamCaptureModeGlobal),
              cudaSuccess);
    cudaError_t captured = cudaSuccess;
    for (int i = 0; i < kGraphCalls && captured == cudaSuccess; ++i) {
      captured = groups[g]->LaunchFused(streams[g]);
    }
    ASSERT_EQ(cudaStreamEndCapture(streams[g], &graphs[g]), cudaSuccess);
    ASSERT_EQ(captured, cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&execs[g], graphs[g], 0), cudaSuccess);
  }
  ASSERT_NO_FATAL_FAILURE(a.Poison());
  ASSERT_NO_FATAL_FAILURE(b.Poison());
  for (int batch = 0; batch < 20; ++batch) {
    ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                  &long_shape, long_x.get(),
                  static_cast<const float*>(long_rot.get()), nullptr,
                  long_out.get(), nullptr, nullptr, stream_long),
              cudaSuccess);
    for (int i = 0; i < 10; ++i) {
      ASSERT_EQ(cudaGraphLaunch(execs[0], stream_a), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(execs[1], stream_b), cudaSuccess);
    }
    ASSERT_NO_FATAL_FAILURE(AwaitStreamsOrDie(streams, deadline));
  }
  ASSERT_NO_FATAL_FAILURE(a.ExpectFusedMatchesTwo());
  ASSERT_NO_FATAL_FAILURE(b.ExpectFusedMatchesTwo());
  for (FusedGroup* group : groups) {
    const std::vector<uint32_t> state = group->State();
    EXPECT_EQ(state[0], 0u);
    EXPECT_EQ(state[1], 0u);
    std::printf("concurrent fused launches: %d tiles, helped=%u\n",
                group->tiles(), state[2]);
  }
  for (int g = 0; g < 2; ++g) {
    EXPECT_EQ(cudaGraphExecDestroy(execs[g]), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graphs[g]), cudaSuccess);
  }
  for (cudaStream_t stream : streams) {
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  }
}

// Where the fused launch does not apply it launches nothing and says so.
TEST(Int2GemvTest, RotatedGroupFusedDeclinesWithoutLaunching) {
  ScopedRotatedGroupFused enabled(1);
  const std::vector<FusedMemberSpec> members = {{0, 4, 64, 0, 0}};

  // Nothing was launched: what the launch would write still holds the NaN
  // bits, and the state is zero.
  const auto expect_untouched = [](FusedGroup& group) {
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (int m = 0; m < group.num_members(); ++m) {
      std::vector<uint8_t> out(group.out_bytes(m));
      ASSERT_EQ(cudaMemcpy(out.data(), group.out_fused(m), out.size(),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(std::count(out.begin(), out.end(), 0xff),
                static_cast<std::ptrdiff_t>(out.size()));
    }
    const std::vector<uint32_t> state = group.State();
    EXPECT_EQ(state[0], 0u);
    EXPECT_EQ(state[1], 0u);
    EXPECT_EQ(state[2], 0u);
  };
  const auto launch =
      [](FusedGroup& group, const LiteRtNvidiaRotatedGroupKey* keys,
         int num_keys, const LiteRtNvidiaSubbyteGemvGroupMember* group_members,
         int num_members, int rows, void* state) {
        return LiteRtNvidiaLaunchRotatedGroupFused(
            group.x_fused(), keys, num_keys, group_members, num_members, rows,
            group.input_size(), state, nullptr);
      };

  FusedGroup group(1024, {{64, 1, 0}}, members, 11u);
  ASSERT_TRUE(group.Supported());
  ASSERT_NO_FATAL_FAILURE(group.Poison());
  const LiteRtNvidiaRotatedGroupKey* keys = group.fused_keys();
  const LiteRtNvidiaSubbyteGemvGroupMember* gm = group.fused_members();

  // More rows than one, no state, the switch off.
  for (int rows = 2; rows <= kLiteRtNvidiaSubbyteGemvMaxRows; ++rows) {
    EXPECT_EQ(launch(group, keys, 1, gm, 1, rows, group.state()),
              cudaErrorNotSupported);
  }
  EXPECT_EQ(launch(group, keys, 1, gm, 1, 1, nullptr), cudaErrorNotSupported);
  {
    ScopedRotatedGroupFused disabled(0);
    EXPECT_EQ(group.LaunchFused(nullptr), cudaErrorNotSupported);
  }
  LiteRtNvidiaSetRotatedGroupFusedForTest(1);

  // Operands the vectorized rotation does not take.
  {
    LiteRtNvidiaRotatedGroupKey key = keys[0];
    key.rot_d = keys[0].rot_d + 1;
    EXPECT_EQ(launch(group, &key, 1, gm, 1, 1, group.state()),
              cudaErrorNotSupported);
    key = keys[0];
    key.rot_m = keys[0].rot_m + 1;
    EXPECT_EQ(launch(group, &key, 1, gm, 1, 1, group.state()),
              cudaErrorNotSupported);
    key = keys[0];
    key.tiles = 17;  // more than d / 4
    LiteRtNvidiaSubbyteGemvGroupMember member = gm[0];
    member.num_tiles = 17;
    EXPECT_EQ(launch(group, &key, 1, &member, 1, 1, group.state()),
              cudaErrorNotSupported);
    key = keys[0];
    key.d = 0;  // an unrotated key
    EXPECT_EQ(launch(group, &key, 1, gm, 1, 1, group.state()),
              cudaErrorNotSupported);
  }
  // A member that is not over a key: an unrotated BF16 one, another row,
  // another key's tile ranges or tile count.
  {
    LiteRtNvidiaSubbyteGemvGroupMember member = gm[0];
    member.activation = group.x_fused();
    member.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
    member.tile_ranges = nullptr;
    member.num_tiles = 0;
    EXPECT_EQ(launch(group, keys, 1, &member, 1, 1, group.state()),
              cudaErrorNotSupported);
    LiteRtNvidiaSubbyteGemvGroupMember both[2] = {gm[0], member};
    EXPECT_EQ(launch(group, keys, 1, both, 2, 1, group.state()),
              cudaErrorNotSupported);
    member = gm[0];
    member.num_tiles = gm[0].num_tiles - 1;
    EXPECT_EQ(launch(group, keys, 1, &member, 1, 1, group.state()),
              cudaErrorNotSupported);
  }
  ASSERT_NO_FATAL_FAILURE(expect_untouched(group));

  // d = 16 is not the swizzled rotation; five keys; 40 tiles.
  {
    FusedGroup narrow(1024, {{16, 0, 0}}, members, 12u);
    EXPECT_FALSE(narrow.Supported());
    ASSERT_NO_FATAL_FAILURE(narrow.Poison());
    EXPECT_EQ(narrow.LaunchFused(nullptr), cudaErrorNotSupported);
    ASSERT_NO_FATAL_FAILURE(expect_untouched(narrow));
    // The separate launches take it.
    EXPECT_EQ(narrow.LaunchTwo(nullptr), cudaSuccess);
  }
  {
    FusedGroup many(
        1024, {{64, 0, 2}, {64, 1, 2}, {32, 0, 2}, {32, 1, 2}, {128, 0, 2}},
        members, 13u);
    ASSERT_NO_FATAL_FAILURE(many.Poison());
    EXPECT_EQ(many.LaunchFused(nullptr), cudaErrorNotSupported);
    ASSERT_NO_FATAL_FAILURE(expect_untouched(many));
  }
  {
    FusedGroup wide(2048, {{128, 0, 20}, {128, 1, 20}}, members, 14u);
    ASSERT_NO_FATAL_FAILURE(wide.Poison());
    EXPECT_EQ(wide.LaunchFused(nullptr), cudaErrorNotSupported);
    ASSERT_NO_FATAL_FAILURE(expect_untouched(wide));
  }

  // Arguments that no launch takes.
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedGroupFused(nullptr, keys, 1, gm, 1, 1,
                                                group.input_size(),
                                                group.state(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch(group, nullptr, 1, gm, 1, 1, group.state()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch(group, keys, 1, nullptr, 1, 1, group.state()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch(group, keys, 1, gm, 1, 0, group.state()),
            cudaErrorInvalidValue);
  {
    LiteRtNvidiaSubbyteGemvGroupMember member = gm[0];
    member.bit_width = 3;
    EXPECT_EQ(launch(group, keys, 1, &member, 1, 1, group.state()),
              cudaErrorInvalidValue);
  }
  ASSERT_NO_FATAL_FAILURE(expect_untouched(group));

  // And with nothing in the way it launches.
  ASSERT_NO_FATAL_FAILURE(CheckFusedGroup(group, nullptr));
}

// Helper to compute padded per-tile (min, max) pairs for FP32 dynamic-INT8.
std::vector<float> BuildTileRangesHost(const std::vector<float>& act_fp32,
                                       int rows, int input_size,
                                       int num_tiles) {
  const int padded_tiles =
      (num_tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
      ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
  std::vector<float> tr(static_cast<size_t>(rows) * padded_tiles * 2, 0.0f);
  for (int r = 0; r < rows; ++r) {
    for (int t = 0; t < num_tiles; ++t) {
      const int begin = t * input_size / num_tiles;
      const int end = (t + 1) * input_size / num_tiles;
      float tmin = 0.0f;
      float tmax = 0.0f;
      for (int k = begin; k < end; ++k) {
        const float v = act_fp32[static_cast<size_t>(r) * input_size + k];
        tmin = std::fmin(tmin, v);
        tmax = std::fmax(tmax, v);
      }
      tr[(static_cast<size_t>(r) * padded_tiles + t) * 2 + 0] = tmin;
      tr[(static_cast<size_t>(r) * padded_tiles + t) * 2 + 1] = tmax;
    }
  }
  return tr;
}

TEST(Int2GemvTest, FlatGroupGemvMatchesLoopedBitForBit) {
  // Part 1: exhaustive single-member sweep across bits {2,4,8}, act {BF16 dyn,
  // FP32 tiled}, I {256, 1024, 2048, 4080, 4096, 8176, 8192} (incl. 4080/8176
  // for partial trailing steps across all 24 flat instantiations), O {1, 2, 3,
  // 4, 8, 16, 17, 256}, centered {0,1}, output_fp32 {0,1}, and OPB {1,2}.
  constexpr int kMaxInput = 8208;
  constexpr int kMaxOut = 512;
  constexpr int kPad = 3;
  constexpr uint8_t kSentinel = 0xa5;

  Random rng{20261210u};
  std::vector<uint8_t> h_weights(static_cast<size_t>(kMaxOut) * kMaxInput);
  for (uint8_t& byte : h_weights) {
    byte = static_cast<uint8_t>(rng.state >> 24);
    rng.Next();
  }
  std::vector<float> h_scales(kMaxOut);
  for (int o = 0; o < kMaxOut; ++o) {
    h_scales[o] = 0.00313f + 0.00271f * std::fabs(rng.Next());
  }

  CudaAllocation d_weights = AllocateCuda(h_weights.size());
  CudaAllocation d_scales = AllocateCuda(h_scales.size() * sizeof(float));
  CudaAllocation d_act_bf16 =
      AllocateCuda(static_cast<size_t>(kMaxInput) * sizeof(uint16_t) + 16);
  CudaAllocation d_act_fp32 =
      AllocateCuda(static_cast<size_t>(kMaxInput) * sizeof(float) + 16);
  constexpr int kMaxPaddedTiles = 32;
  CudaAllocation d_ranges = AllocateCuda(
      static_cast<size_t>(kMaxPaddedTiles) * 2 * sizeof(float) + 16);
  const size_t max_out_bytes =
      static_cast<size_t>(kMaxOut + 2 * kPad) * sizeof(float);
  CudaAllocation d_out_looped = AllocateCuda(max_out_bytes);
  CudaAllocation d_out_flat = AllocateCuda(max_out_bytes);

  ASSERT_EQ(cudaMemcpy(d_weights.get(), h_weights.data(), h_weights.size(),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_scales.get(), h_scales.data(),
                       h_scales.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);

  std::vector<uint8_t> h_looped;
  std::vector<uint8_t> h_flat;

  const auto run_and_compare = [&](LiteRtNvidiaSubbyteGemvGroupMember member,
                                   int input_size) {
    const size_t elem_bytes =
        member.output_fp32 != 0 ? sizeof(float) : sizeof(uint16_t);
    const size_t total_bytes =
        static_cast<size_t>(member.output_stride) * elem_bytes;
    ASSERT_EQ(cudaMemset(d_out_looped.get(), kSentinel, total_bytes),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_flat.get(), kSentinel, total_bytes),
              cudaSuccess);

    member.output = d_out_looped.get();
    {
      ScopedSubbyteGemvFlat off(0);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&member, 1, 1,
                                                       input_size, nullptr),
                cudaSuccess);
    }
    member.output = d_out_flat.get();
    {
      ScopedSubbyteGemvFlat on(1);
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&member, 1, 1,
                                                       input_size, nullptr),
                cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    h_looped.resize(total_bytes);
    h_flat.resize(total_bytes);
    ASSERT_EQ(cudaMemcpy(h_looped.data(), d_out_looped.get(), total_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_flat.data(), d_out_flat.get(), total_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(std::memcmp(h_flat.data(), h_looped.data(), total_bytes), 0);

    const size_t lead_bytes =
        static_cast<size_t>(member.output_offset) * elem_bytes;
    const size_t tail_begin =
        static_cast<size_t>(member.output_offset + member.output_size) *
        elem_bytes;
    for (size_t b = 0; b < lead_bytes; ++b) {
      EXPECT_EQ(h_flat[b], kSentinel);
    }
    for (size_t b = tail_begin; b < total_bytes; ++b) {
      EXPECT_EQ(h_flat[b], kSentinel);
    }
  };

  for (const int input_size :
       {48, 256, 1024, 2048, 4080, 4096, 8176, 8192, 8208}) {
    std::vector<uint16_t> h_bf16(input_size);
    std::vector<float> h_fp32(input_size);
    for (int k = 0; k < input_size; ++k) {
      h_bf16[k] = FloatToBf16Bits(0.45f + 1.9f * rng.Next());
      h_fp32[k] = -0.35f + 1.9f * rng.Next() + 0.00117f;
    }
    const int num_tiles = input_size >= 4096 ? 32 : (input_size >= 256 ? 8 : 3);
    const std::vector<float> h_tr =
        BuildTileRangesHost(h_fp32, 1, input_size, num_tiles);
    ASSERT_EQ(
        cudaMemcpy(d_act_bf16.get(), h_bf16.data(),
                   h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_act_fp32.get(), h_fp32.data(),
                         h_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ranges.get(), h_tr.data(),
                         h_tr.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);

    const std::vector<int> output_sizes =
        (input_size == 48 || input_size == 8208)
            ? std::vector<int>{1, 17, 256}
            : std::vector<int>{1, 2, 3, 4, 8, 16, 17, 256};

    for (const int bit_width : {2, 4, 8}) {
      for (const int act_mode : {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8,
                                 kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8}) {
        const bool is_fp32 =
            act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
        for (const int opb : {1, 2}) {
          ScopedOutputsPerBlock opb_guard(opb);
          for (const int output_size : output_sizes) {
            for (const int centered : {0, 1}) {
              for (const int output_fp32 : {0, 1}) {
                SCOPED_TRACE(::testing::Message()
                             << "I=" << input_size << " bits=" << bit_width
                             << " fp32_act=" << is_fp32 << " opb=" << opb
                             << " O=" << output_size << " centered=" << centered
                             << " out_fp32=" << output_fp32);
                LiteRtNvidiaSubbyteGemvGroupMember m = {};
                m.activation = is_fp32 ? d_act_fp32.get() : d_act_bf16.get();
                m.tile_ranges = is_fp32
                                    ? static_cast<const float*>(d_ranges.get())
                                    : nullptr;
                m.num_tiles = is_fp32 ? num_tiles : 0;
                m.act_mode = act_mode;
                m.packed_weights = static_cast<const uint8_t*>(d_weights.get());
                m.scales = d_scales.get();
                m.bit_width = bit_width;
                m.output_size = output_size;
                m.output_stride = output_size + 2 * kPad;
                m.output_offset = kPad;
                m.centered = centered;
                m.output_fp32 = output_fp32;
                ASSERT_NO_FATAL_FAILURE(run_and_compare(m, input_size));
              }
            }
          }
        }
      }
    }

    // Eligibility boundary on total_blocks: 256 (eligible at opb=2, O=512) and
    // 257 (ineligible at opb=1, O=257 -> looped fallback).
    if (input_size == 2048 || input_size == 8192) {
      for (const int act_mode : {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8,
                                 kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8}) {
        const bool is_fp32 =
            act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
        LiteRtNvidiaSubbyteGemvGroupMember m = {};
        m.activation = is_fp32 ? d_act_fp32.get() : d_act_bf16.get();
        m.tile_ranges =
            is_fp32 ? static_cast<const float*>(d_ranges.get()) : nullptr;
        m.num_tiles = is_fp32 ? num_tiles : 0;
        m.act_mode = act_mode;
        m.packed_weights = static_cast<const uint8_t*>(d_weights.get());
        m.scales = d_scales.get();
        m.bit_width = 4;
        m.centered = 1;
        m.output_fp32 = 0;
        {
          ScopedOutputsPerBlock opb_guard(2);
          m.output_size = 512;
          m.output_stride = 512 + 2 * kPad;
          m.output_offset = kPad;
          ASSERT_NO_FATAL_FAILURE(run_and_compare(m, input_size));
        }
        {
          ScopedOutputsPerBlock opb_guard(1);
          m.output_size = 257;
          m.output_stride = 257 + 2 * kPad;
          m.output_offset = kPad;
          ASSERT_NO_FATAL_FAILURE(run_and_compare(m, input_size));
        }
      }
    }
  }

  // Part 2: 1..8 members (uniform bits, all-BF16 and all-FP32-tiled) sharing
  // strided output buffers, across auto/1/2 OPB, plus 10 members (> chunk max).
  for (const int input_size : {256, 2048, 8192}) {
    std::vector<uint16_t> h_bf16(input_size);
    std::vector<float> h_fp32(input_size);
    for (int k = 0; k < input_size; ++k) {
      h_bf16[k] = FloatToBf16Bits(-0.25f + 2.1f * rng.Next());
      h_fp32[k] = 0.55f + 1.7f * rng.Next();
    }
    const int num_tiles = input_size >= 4096 ? 32 : 8;
    const std::vector<float> h_tr =
        BuildTileRangesHost(h_fp32, 1, input_size, num_tiles);
    ASSERT_EQ(
        cudaMemcpy(d_act_bf16.get(), h_bf16.data(),
                   h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_act_fp32.get(), h_fp32.data(),
                         h_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ranges.get(), h_tr.data(),
                         h_tr.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);

    const int member_outputs[10] = {1, 2, 3, 4, 8, 16, 17, 31, 5, 9};
    for (const int num_members : {1, 2, 3, 4, 5, 6, 7, 8, 10}) {
      for (const int bit_width : {2, 4, 8}) {
        for (const int act_mode :
             {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8,
              kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8}) {
          const bool is_fp32 =
              act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
          SCOPED_TRACE(::testing::Message()
                       << "multi I=" << input_size << " M=" << num_members
                       << " bits=" << bit_width << " fp32_act=" << is_fp32);
          int bf16_stride = kPad;
          int fp32_stride = kPad;
          std::vector<int> offsets(num_members, 0);
          for (int i = 0; i < num_members; ++i) {
            const bool out_f32 = (i & 1) != 0;
            if (out_f32) {
              offsets[i] = fp32_stride;
              fp32_stride += member_outputs[i];
            } else {
              offsets[i] = bf16_stride;
              bf16_stride += member_outputs[i];
            }
          }
          bf16_stride += kPad;
          fp32_stride += kPad;

          const size_t bf16_bytes =
              static_cast<size_t>(bf16_stride) * sizeof(uint16_t);
          const size_t fp32_bytes =
              static_cast<size_t>(fp32_stride) * sizeof(float);
          CudaAllocation d_bf16_looped = AllocateCuda(bf16_bytes);
          CudaAllocation d_bf16_flat = AllocateCuda(bf16_bytes);
          CudaAllocation d_fp32_looped = AllocateCuda(fp32_bytes);
          CudaAllocation d_fp32_flat = AllocateCuda(fp32_bytes);
          ASSERT_EQ(cudaMemset(d_bf16_looped.get(), kSentinel, bf16_bytes),
                    cudaSuccess);
          ASSERT_EQ(cudaMemset(d_bf16_flat.get(), kSentinel, bf16_bytes),
                    cudaSuccess);
          ASSERT_EQ(cudaMemset(d_fp32_looped.get(), kSentinel, fp32_bytes),
                    cudaSuccess);
          ASSERT_EQ(cudaMemset(d_fp32_flat.get(), kSentinel, fp32_bytes),
                    cudaSuccess);

          std::vector<LiteRtNvidiaSubbyteGemvGroupMember> looped_members(
              num_members);
          std::vector<LiteRtNvidiaSubbyteGemvGroupMember> flat_members(
              num_members);
          int scale_offset = 0;
          for (int i = 0; i < num_members; ++i) {
            const bool out_f32 = (i & 1) != 0;
            LiteRtNvidiaSubbyteGemvGroupMember m = {};
            m.activation = is_fp32 ? d_act_fp32.get() : d_act_bf16.get();
            m.tile_ranges =
                is_fp32 ? static_cast<const float*>(d_ranges.get()) : nullptr;
            m.num_tiles = is_fp32 ? num_tiles : 0;
            m.act_mode = act_mode;
            m.packed_weights =
                static_cast<const uint8_t*>(d_weights.get()) +
                static_cast<size_t>(scale_offset) * input_size * bit_width / 8;
            m.scales = static_cast<const float*>(d_scales.get()) + scale_offset;
            m.bit_width = bit_width;
            m.output_size = member_outputs[i];
            m.output_stride = out_f32 ? fp32_stride : bf16_stride;
            m.output_offset = offsets[i];
            m.centered = (i % 3 == 0) ? 1 : 0;
            m.output_fp32 = out_f32 ? 1 : 0;
            m.output = out_f32 ? d_fp32_looped.get() : d_bf16_looped.get();
            looped_members[i] = m;
            m.output = out_f32 ? d_fp32_flat.get() : d_bf16_flat.get();
            flat_members[i] = m;
            scale_offset += member_outputs[i];
          }

          {
            ScopedSubbyteGemvFlat off(0);
            ASSERT_EQ(
                LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                    looped_members.data(), num_members, 1, input_size, nullptr),
                cudaSuccess);
          }
          {
            ScopedSubbyteGemvFlat on(1);
            ASSERT_EQ(
                LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                    flat_members.data(), num_members, 1, input_size, nullptr),
                cudaSuccess);
          }
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

          std::vector<uint8_t> hb_looped(bf16_bytes), hb_flat(bf16_bytes);
          std::vector<uint8_t> hf_looped(fp32_bytes), hf_flat(fp32_bytes);
          ASSERT_EQ(cudaMemcpy(hb_looped.data(), d_bf16_looped.get(),
                               bf16_bytes, cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(hb_flat.data(), d_bf16_flat.get(), bf16_bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(hf_looped.data(), d_fp32_looped.get(),
                               fp32_bytes, cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(hf_flat.data(), d_fp32_flat.get(), fp32_bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_EQ(std::memcmp(hb_flat.data(), hb_looped.data(), bf16_bytes),
                    0);
          EXPECT_EQ(std::memcmp(hf_flat.data(), hf_looped.data(), fp32_bytes),
                    0);
        }
      }
    }
  }

  // Part 3: alignment fallback paths (4-byte aligned BF16/FP32 activations,
  // 8-byte aligned FP32 activations and tile_ranges) and edge activation rows.
  for (const int input_size : {2048, 8192}) {
    const int num_tiles = input_size >= 4096 ? 32 : 8;
    const auto run_edge_row = [&](const char* label,
                                  const std::vector<uint16_t>& h_bf16,
                                  const std::vector<float>& h_fp32) {
      const std::vector<float> h_tr =
          BuildTileRangesHost(h_fp32, 1, input_size, num_tiles);
      for (const size_t byte_off : {size_t{0}, size_t{4}, size_t{8}}) {
        ASSERT_EQ(cudaMemcpy(static_cast<uint8_t*>(d_act_bf16.get()) + byte_off,
                             h_bf16.data(), h_bf16.size() * sizeof(uint16_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(static_cast<uint8_t*>(d_act_fp32.get()) + byte_off,
                             h_fp32.data(), h_fp32.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        const size_t tr_off = byte_off == 8 ? 8 : 0;
        ASSERT_EQ(cudaMemcpy(static_cast<uint8_t*>(d_ranges.get()) + tr_off,
                             h_tr.data(), h_tr.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        for (const int bit_width : {2, 4, 8}) {
          for (const int act_mode :
               {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8,
                kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8}) {
            const bool is_fp32 =
                act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
            for (const int opb : {1, 2}) {
              ScopedOutputsPerBlock opb_guard(opb);
              SCOPED_TRACE(::testing::Message()
                           << label << " I=" << input_size
                           << " off=" << byte_off << " bits=" << bit_width
                           << " fp32=" << is_fp32 << " opb=" << opb);
              LiteRtNvidiaSubbyteGemvGroupMember m = {};
              m.activation =
                  static_cast<const uint8_t*>(is_fp32 ? d_act_fp32.get()
                                                      : d_act_bf16.get()) +
                  byte_off;
              m.tile_ranges =
                  is_fp32 ? reinterpret_cast<const float*>(
                                static_cast<const uint8_t*>(d_ranges.get()) +
                                tr_off)
                          : nullptr;
              m.num_tiles = is_fp32 ? num_tiles : 0;
              m.act_mode = act_mode;
              m.packed_weights = static_cast<const uint8_t*>(d_weights.get());
              m.scales = d_scales.get();
              m.bit_width = bit_width;
              m.output_size = 17;
              m.output_stride = 17 + 2 * kPad;
              m.output_offset = kPad;
              m.centered = bit_width == 2 ? 1 : 0;
              m.output_fp32 = bit_width == 4 ? 1 : 0;
              ASSERT_NO_FATAL_FAILURE(run_and_compare(m, input_size));
            }
          }
        }
      }
    };

    // All zeros with -0.0.
    {
      std::vector<uint16_t> bf(input_size, 0);
      std::vector<float> fp(input_size, 0.0f);
      for (int k = 1; k < input_size; k += 5) {
        bf[k] = 0x8000u;
        fp[k] = -0.0f;
      }
      ASSERT_NO_FATAL_FAILURE(run_edge_row("zeros", bf, fp));
    }
    // Single-sign negative + outlier.
    {
      std::vector<uint16_t> bf(input_size);
      std::vector<float> fp(input_size);
      for (int k = 0; k < input_size; ++k) {
        const float v = -0.1f - 2.0f * std::fabs(rng.Next());
        bf[k] = FloatToBf16Bits(v);
        fp[k] = v;
      }
      bf[input_size / 3] = FloatToBf16Bits(-193.0f);
      fp[input_size / 3] = -193.0f;
      ASSERT_NO_FATAL_FAILURE(run_edge_row("neg_outlier", bf, fp));
    }
    // Non-finite values (+inf and qNaN).
    {
      std::vector<uint16_t> bf(input_size);
      std::vector<float> fp(input_size);
      for (int k = 0; k < input_size; ++k) {
        const float v = rng.Next();
        bf[k] = FloatToBf16Bits(v);
        fp[k] = v;
      }
      bf[7] = 0x7f80u;
      bf[1029] = 0x7fc0u;
      fp[7] = std::numeric_limits<float>::infinity();
      fp[1029] = std::numeric_limits<float>::quiet_NaN();
      ASSERT_NO_FATAL_FAILURE(run_edge_row("nonfinite", bf, fp));
    }
  }

  // Part 4: rows 2..8 take the unchanged looped path and match bit-for-bit
  // with the flat switch on vs off.
  for (const int rows : {2, 3, 4, 5, 6, 7, 8}) {
    for (const int input_size : {256, 4096}) {
      std::vector<uint16_t> h_bf16(static_cast<size_t>(rows) * input_size);
      std::vector<float> h_fp32(static_cast<size_t>(rows) * input_size);
      for (size_t i = 0; i < h_bf16.size(); ++i) {
        const float v = 0.2f + 1.5f * rng.Next();
        h_bf16[i] = FloatToBf16Bits(v);
        h_fp32[i] = v + 0.0013f;
      }
      const int num_tiles = input_size >= 4096 ? 16 : 8;
      const std::vector<float> h_tr =
          BuildTileRangesHost(h_fp32, rows, input_size, num_tiles);
      CudaAllocation d_r_bf16 = AllocateCuda(h_bf16.size() * sizeof(uint16_t));
      CudaAllocation d_r_fp32 = AllocateCuda(h_fp32.size() * sizeof(float));
      CudaAllocation d_r_tr = AllocateCuda(h_tr.size() * sizeof(float));
      ASSERT_EQ(
          cudaMemcpy(d_r_bf16.get(), h_bf16.data(),
                     h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_r_fp32.get(), h_fp32.data(),
                     h_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_r_tr.get(), h_tr.data(),
                           h_tr.size() * sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess);

      constexpr int kOut = 17;
      const int stride = kOut + 2 * kPad;
      for (const int bit_width : {2, 4, 8}) {
        for (const int act_mode :
             {kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8,
              kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8}) {
          const bool is_fp32 =
              act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
          const int output_fp32 = (rows + bit_width) & 1;
          const size_t out_bytes =
              static_cast<size_t>(rows) * stride *
              (output_fp32 != 0 ? sizeof(float) : sizeof(uint16_t));
          CudaAllocation d_ro_looped = AllocateCuda(out_bytes);
          CudaAllocation d_ro_flat = AllocateCuda(out_bytes);
          ASSERT_EQ(cudaMemset(d_ro_looped.get(), kSentinel, out_bytes),
                    cudaSuccess);
          ASSERT_EQ(cudaMemset(d_ro_flat.get(), kSentinel, out_bytes),
                    cudaSuccess);

          LiteRtNvidiaSubbyteGemvGroupMember m = {};
          m.activation = is_fp32 ? d_r_fp32.get() : d_r_bf16.get();
          m.tile_ranges =
              is_fp32 ? static_cast<const float*>(d_r_tr.get()) : nullptr;
          m.num_tiles = is_fp32 ? num_tiles : 0;
          m.act_mode = act_mode;
          m.packed_weights = static_cast<const uint8_t*>(d_weights.get());
          m.scales = d_scales.get();
          m.bit_width = bit_width;
          m.output_size = kOut;
          m.output_stride = stride;
          m.output_offset = kPad;
          m.centered = bit_width == 2 ? 1 : 0;
          m.output_fp32 = output_fp32;

          m.output = d_ro_looped.get();
          {
            ScopedSubbyteGemvFlat off(0);
            ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                          &m, 1, rows, input_size, nullptr),
                      cudaSuccess);
          }
          m.output = d_ro_flat.get();
          {
            ScopedSubbyteGemvFlat on(1);
            ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                          &m, 1, rows, input_size, nullptr),
                      cudaSuccess);
          }
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

          std::vector<uint8_t> hr_looped(out_bytes), hr_flat(out_bytes);
          ASSERT_EQ(cudaMemcpy(hr_looped.data(), d_ro_looped.get(), out_bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(hr_flat.data(), d_ro_flat.get(), out_bytes,
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          EXPECT_EQ(std::memcmp(hr_flat.data(), hr_looped.data(), out_bytes), 0)
              << "rows=" << rows << " I=" << input_size << " bits=" << bit_width
              << " fp32=" << is_fp32;
        }
      }
    }
  }
}

TEST(Int2GemvTest, FlatGroupGemvGraphCaptureReplay) {
  // Captures flat-eligible dynamic-INT8 group launches (both BF16 dynamic and
  // FP32 dynamic tiled) using cudaStreamCaptureModeThreadLocal and replays 3x
  // over freshly uploaded inputs, verifying bit-for-bit equality against
  // uncaptured looped launches on every replay.
  constexpr int kInput = 8192;
  constexpr int kOutBf16 = 4;
  constexpr int kOutFp32 = 256;
  constexpr int kTiles = 32;

  Random rng{88442211u};
  std::vector<uint8_t> h_w_bf16(static_cast<size_t>(kOutBf16) * kInput);
  for (uint8_t& b : h_w_bf16) {
    b = static_cast<uint8_t>(rng.state >> 24);
    rng.Next();
  }
  std::vector<uint8_t> h_w_fp32(static_cast<size_t>(kOutFp32) * kInput / 2);
  for (uint8_t& b : h_w_fp32) {
    b = static_cast<uint8_t>(rng.state >> 24);
    rng.Next();
  }
  std::vector<float> h_s_bf16(kOutBf16);
  for (float& s : h_s_bf16) s = 0.005f + 0.003f * std::fabs(rng.Next());
  std::vector<float> h_s_fp32(kOutFp32);
  for (float& s : h_s_fp32) s = 0.004f + 0.002f * std::fabs(rng.Next());

  CudaAllocation d_x_bf16 =
      AllocateCuda(static_cast<size_t>(kInput) * sizeof(uint16_t));
  CudaAllocation d_x_fp32 =
      AllocateCuda(static_cast<size_t>(kInput) * sizeof(float));
  const int padded_tiles = (kTiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
                           ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
  CudaAllocation d_ranges =
      AllocateCuda(static_cast<size_t>(padded_tiles) * 2 * sizeof(float));
  CudaAllocation d_w_bf16 = AllocateCuda(h_w_bf16.size());
  CudaAllocation d_w_fp32 = AllocateCuda(h_w_fp32.size());
  CudaAllocation d_s_bf16 = AllocateCuda(h_s_bf16.size() * sizeof(float));
  CudaAllocation d_s_fp32 = AllocateCuda(h_s_fp32.size() * sizeof(float));

  const size_t out_bf16_bytes =
      static_cast<size_t>(kOutBf16) * sizeof(uint16_t);
  const size_t out_fp32_bytes = static_cast<size_t>(kOutFp32) * sizeof(float);
  CudaAllocation d_out_bf16_cap = AllocateCuda(out_bf16_bytes);
  CudaAllocation d_out_bf16_ref = AllocateCuda(out_bf16_bytes);
  CudaAllocation d_out_fp32_cap = AllocateCuda(out_fp32_bytes);
  CudaAllocation d_out_fp32_ref = AllocateCuda(out_fp32_bytes);

  ASSERT_EQ(cudaMemcpy(d_w_bf16.get(), h_w_bf16.data(), h_w_bf16.size(),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_w_fp32.get(), h_w_fp32.data(), h_w_fp32.size(),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_s_bf16.get(), h_s_bf16.data(),
                       h_s_bf16.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_s_fp32.get(), h_s_fp32.data(),
                       h_s_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess);

  LiteRtNvidiaSubbyteGemvGroupMember m_bf16 = {};
  m_bf16.activation = d_x_bf16.get();
  m_bf16.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
  m_bf16.packed_weights = static_cast<const uint8_t*>(d_w_bf16.get());
  m_bf16.scales = d_s_bf16.get();
  m_bf16.output = d_out_bf16_cap.get();
  m_bf16.bit_width = 8;
  m_bf16.output_size = kOutBf16;
  m_bf16.output_stride = kOutBf16;
  m_bf16.output_offset = 0;
  m_bf16.centered = 0;
  m_bf16.output_fp32 = 0;

  LiteRtNvidiaSubbyteGemvGroupMember m_fp32 = {};
  m_fp32.activation = d_x_fp32.get();
  m_fp32.tile_ranges = static_cast<const float*>(d_ranges.get());
  m_fp32.num_tiles = kTiles;
  m_fp32.act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
  m_fp32.packed_weights = static_cast<const uint8_t*>(d_w_fp32.get());
  m_fp32.scales = d_s_fp32.get();
  m_fp32.output = d_out_fp32_cap.get();
  m_fp32.bit_width = 4;
  m_fp32.output_size = kOutFp32;
  m_fp32.output_stride = kOutFp32;
  m_fp32.output_offset = 0;
  m_fp32.centered = 1;
  m_fp32.output_fp32 = 1;

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaGraph_t graph = nullptr;
  cudaError_t cap_bf16 = cudaSuccess;
  cudaError_t cap_fp32 = cudaSuccess;
  {
    ScopedSubbyteGemvFlat flat_on(1);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    cap_bf16 =
        LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&m_bf16, 1, 1, kInput, stream);
    {
      ScopedOutputsPerBlock opb2(2);
      cap_fp32 =
          LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&m_fp32, 1, 1, kInput, stream);
    }
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  }
  ASSERT_EQ(cap_bf16, cudaSuccess);
  ASSERT_EQ(cap_fp32, cudaSuccess);

  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 2u);

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

  std::vector<uint8_t> prev_bf16;
  std::vector<uint8_t> prev_fp32;
  for (int replay = 0; replay < 3; ++replay) {
    SCOPED_TRACE(::testing::Message() << "replay=" << replay);
    std::vector<uint16_t> h_x_bf16(kInput);
    std::vector<float> h_x_fp32(kInput);
    const float bias = static_cast<float>(replay - 1) * 0.7f;
    for (int k = 0; k < kInput; ++k) {
      h_x_bf16[k] = FloatToBf16Bits(bias + 1.8f * rng.Next());
      h_x_fp32[k] = bias + 1.8f * rng.Next();
    }
    const std::vector<float> h_tr =
        BuildTileRangesHost(h_x_fp32, 1, kInput, kTiles);
    ASSERT_EQ(
        cudaMemcpy(d_x_bf16.get(), h_x_bf16.data(),
                   h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_x_fp32.get(), h_x_fp32.data(),
                   h_x_fp32.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ranges.get(), h_tr.data(),
                         h_tr.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_bf16_cap.get(), 0xa5, out_bf16_bytes),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out_fp32_cap.get(), 0xa5, out_fp32_bytes),
              cudaSuccess);

    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    // Uncaptured looped references on the exact same inputs.
    {
      ScopedSubbyteGemvFlat flat_off(0);
      LiteRtNvidiaSubbyteGemvGroupMember ref_bf16 = m_bf16;
      ref_bf16.output = d_out_bf16_ref.get();
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&ref_bf16, 1, 1, kInput,
                                                       stream),
                cudaSuccess);
      LiteRtNvidiaSubbyteGemvGroupMember ref_fp32 = m_fp32;
      ref_fp32.output = d_out_fp32_ref.get();
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(&ref_fp32, 1, 1, kInput,
                                                       stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    std::vector<uint8_t> got_bf16(out_bf16_bytes), ref_bf16(out_bf16_bytes);
    std::vector<uint8_t> got_fp32(out_fp32_bytes), ref_fp32(out_fp32_bytes);
    ASSERT_EQ(cudaMemcpy(got_bf16.data(), d_out_bf16_cap.get(), out_bf16_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ref_bf16.data(), d_out_bf16_ref.get(), out_bf16_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got_fp32.data(), d_out_fp32_cap.get(), out_fp32_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ref_fp32.data(), d_out_fp32_ref.get(), out_fp32_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(got_bf16.data(), ref_bf16.data(), out_bf16_bytes), 0);
    EXPECT_EQ(std::memcmp(got_fp32.data(), ref_fp32.data(), out_fp32_bytes), 0);
    if (replay > 0) {
      EXPECT_NE(got_bf16, prev_bf16);
      EXPECT_NE(got_fp32, prev_fp32);
    }
    prev_bf16 = std::move(got_bf16);
    prev_fp32 = std::move(got_fp32);
  }

  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Builds inline key/member arrays referencing `group`'s buffers with null
// workspace activation/tile_ranges pointers (proving inline never reads them).
void BuildInlineDescriptors(
    const FusedGroup& group, const std::vector<int32_t>& member_keys,
    std::vector<LiteRtNvidiaRotatedGroupInlineKey>* inline_keys,
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember>* inline_members) {
  inline_keys->resize(group.num_keys());
  const LiteRtNvidiaRotatedGroupKey* fk = group.fused_keys();
  for (int k = 0; k < group.num_keys(); ++k) {
    (*inline_keys)[k] = {fk[k].rot_d, fk[k].rot_m, fk[k].d, fk[k].two_stage};
  }
  inline_members->assign(group.fused_members(),
                         group.fused_members() + group.num_members());
  for (auto& m : *inline_members) {
    m.activation = nullptr;
    m.tile_ranges = nullptr;
    m.num_tiles = 0;
  }
  ASSERT_EQ(static_cast<int>(member_keys.size()), group.num_members());
}

TEST(Int2GemvTest, InlineGroupMatchesTwoLaunchesBitForBit) {
  ScopedRotatedGroupInline enabled(1);

  // Part 1: sweep I {64, 128, 256, 512} x d {16, 32} x two_stage {0, 1} x
  // O {1, 8, 250, 2048} across widths {2, 4, 8}, centered, and FP32 outputs.
  uint32_t seed = 314159u;
  const int outputs[] = {1, 8, 250, 2048};
  int combo_idx = 0;
  for (const int input_size : {64, 128, 256, 512}) {
    for (const int d : {16, 32}) {
      for (const int two_stage : {0, 1}) {
        const int m = input_size / d;
        const bool plan_eligible = (two_stage == 0) || ((m & 3) == 0);
        for (const int out_size : outputs) {
          const int bit_width =
              (combo_idx % 3 == 0) ? 2 : ((combo_idx % 3 == 1) ? 4 : 8);
          const int centered = (combo_idx & 1);
          const int output_fp32 = ((combo_idx >> 1) & 1);
          ++combo_idx;
          SCOPED_TRACE(::testing::Message()
                       << "I=" << input_size << " d=" << d
                       << " two_stage=" << two_stage << " O=" << out_size
                       << " bits=" << bit_width << " centered=" << centered
                       << " fp32=" << output_fp32);
          FusedGroup group(input_size, {{d, two_stage, 0}},
                           {{0, bit_width, out_size, centered, output_fp32}},
                           seed++);
          ASSERT_NO_FATAL_FAILURE(group.Poison());
          std::vector<int32_t> mkeys = {0};
          std::vector<LiteRtNvidiaRotatedGroupInlineKey> ikeys;
          std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers;
          ASSERT_NO_FATAL_FAILURE(
              BuildInlineDescriptors(group, mkeys, &ikeys, &imembers));

          const cudaError_t status = LiteRtNvidiaLaunchRotatedGroupInline(
              group.x_fused(), ikeys.data(), group.num_keys(), imembers.data(),
              mkeys.data(), group.num_members(), 1, input_size, nullptr);
          if (!plan_eligible) {
            EXPECT_EQ(status, cudaErrorNotSupported);
            continue;
          }
          ASSERT_EQ(status, cudaSuccess);
          ASSERT_EQ(group.LaunchTwo(nullptr), cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          EXPECT_TRUE(DeviceBytesEqual(group.out_two(0), group.out_fused(0),
                                       group.out_bytes(0)));
        }
      }
    }
  }

  // Part 2: all 4 forced OPB instantiations {1, 2, 4, 8} across uniform widths
  // {2, 4, 8}, mixed widths, 1-stage, 2-stage, mixed stages, and d={16, 32}
  // (including padded-stride swizzle for d=16 and mixed d=16 + d=32).
  for (const int opb : {1, 2, 4, 8}) {
    ScopedOutputsPerBlock opb_guard(opb);
    for (const int d : {16, 32}) {
      for (const int two_stage : {0, 1}) {
        for (const int bit_width : {2, 4, 8}) {
          SCOPED_TRACE(::testing::Message()
                       << "opb=" << opb << " d=" << d
                       << " two_stage=" << two_stage << " bits=" << bit_width);
          FusedGroup group(512, {{d, two_stage, 0}},
                           {{0, bit_width, 67, bit_width == 2 ? 1 : 0, 0}},
                           seed++);
          ASSERT_NO_FATAL_FAILURE(group.Poison());
          std::vector<int32_t> mkeys = {0};
          std::vector<LiteRtNvidiaRotatedGroupInlineKey> ikeys;
          std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers;
          ASSERT_NO_FATAL_FAILURE(
              BuildInlineDescriptors(group, mkeys, &ikeys, &imembers));
          ASSERT_EQ(LiteRtNvidiaLaunchRotatedGroupInline(
                        group.x_fused(), ikeys.data(), 1, imembers.data(),
                        mkeys.data(), 1, 1, 512, nullptr),
                    cudaSuccess);
          ASSERT_EQ(group.LaunchTwo(nullptr), cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          EXPECT_TRUE(DeviceBytesEqual(group.out_two(0), group.out_fused(0),
                                       group.out_bytes(0)));
        }
      }
    }

    // Multi-key (4 keys: mixed 1-stage + 2-stage, mixed d=16 + d=32), mixed
    // bit widths, centered + plain, BF16 + FP32 outputs, 1..17 members
    // exercising multi-chunk launches.
    for (const int num_members : {1, 4, 8, 9, 17}) {
      SCOPED_TRACE(::testing::Message()
                   << "opb=" << opb << " num_members=" << num_members);
      const std::vector<FusedKeySpec> kspecs = {
          {32, 0, 0}, {32, 1, 0}, {16, 0, 0}, {16, 1, 0}};
      std::vector<FusedMemberSpec> mspecs;
      std::vector<int32_t> mkeys;
      const int kWidths[3] = {2, 4, 8};
      for (int m = 0; m < num_members; ++m) {
        const int key = m % 4;
        const int bits = kWidths[m % 3];
        const int out = 13 + (m * 7) % 35;
        mspecs.push_back({key, bits, out, m & 1, (m >> 1) & 1});
        mkeys.push_back(key);
      }
      FusedGroup group(512, kspecs, mspecs, seed++);
      ASSERT_NO_FATAL_FAILURE(group.Poison());
      std::vector<LiteRtNvidiaRotatedGroupInlineKey> ikeys;
      std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers;
      ASSERT_NO_FATAL_FAILURE(
          BuildInlineDescriptors(group, mkeys, &ikeys, &imembers));
      ASSERT_EQ(
          LiteRtNvidiaLaunchRotatedGroupInline(
              group.x_fused(), ikeys.data(), group.num_keys(), imembers.data(),
              mkeys.data(), num_members, 1, 512, nullptr),
          cudaSuccess);
      ASSERT_EQ(group.LaunchTwo(nullptr), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (int m = 0; m < num_members; ++m) {
        EXPECT_TRUE(DeviceBytesEqual(group.out_two(m), group.out_fused(m),
                                     group.out_bytes(m)))
            << "member=" << m;
      }
    }
  }

  // Part 3: shared concatenated output buffer (non-zero output_offset and
  // output_stride > output_size) plus edge activation rows (all zeros,
  // all negative, all positive, single outlier).
  {
    constexpr int kIn = 512;
    const int widths[3] = {19, 37, 24};
    const int total_out = widths[0] + widths[1] + widths[2];
    FusedGroup group(kIn, {{32, 1, 0}, {16, 1, 0}},
                     {{0, 2, widths[0], 1, 0},
                      {1, 4, widths[1], 0, 0},
                      {0, 8, widths[2], 1, 0}},
                     seed++);
    CudaAllocation d_cat_two = AllocateCuda(static_cast<size_t>(total_out) * 2);
    CudaAllocation d_cat_in = AllocateCuda(static_cast<size_t>(total_out) * 2);
    std::vector<int32_t> mkeys = {0, 1, 0};
    std::vector<LiteRtNvidiaRotatedGroupInlineKey> ikeys;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers;
    ASSERT_NO_FATAL_FAILURE(
        BuildInlineDescriptors(group, mkeys, &ikeys, &imembers));
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> two_members(
        group.fused_members(), group.fused_members() + 3);
    int offset = 0;
    for (int m = 0; m < 3; ++m) {
      two_members[m].activation = group.fused_keys()[mkeys[m]].rotated;
      two_members[m].tile_ranges = group.fused_keys()[mkeys[m]].tile_ranges;
      two_members[m].output = d_cat_two.get();
      two_members[m].output_stride = total_out;
      two_members[m].output_offset = offset;
      imembers[m].output = d_cat_in.get();
      imembers[m].output_stride = total_out;
      imembers[m].output_offset = offset;
      offset += widths[m];
    }

    std::vector<std::vector<uint16_t>> edge_rows(4, std::vector<uint16_t>(kIn));
    // Row 0: all zeros.
    for (int k = 0; k < kIn; ++k) {
      edge_rows[0][k] = FloatToBf16Bits(0.0f);
      edge_rows[1][k] =
          FloatToBf16Bits(-0.5f - 0.01f * static_cast<float>(k % 17));
      edge_rows[2][k] =
          FloatToBf16Bits(0.5f + 0.01f * static_cast<float>(k % 17));
      edge_rows[3][k] = FloatToBf16Bits(k == 137 ? 128.0f : -0.125f);
    }
    for (size_t e = 0; e < edge_rows.size(); ++e) {
      SCOPED_TRACE(::testing::Message() << "edge_row=" << e);
      group.SetInputBits(edge_rows[e]);
      ASSERT_EQ(
          cudaMemset(d_cat_two.get(), 0xaa, static_cast<size_t>(total_out) * 2),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemset(d_cat_in.get(), 0xff, static_cast<size_t>(total_out) * 2),
          cudaSuccess);
      for (int k = 0; k < 2; ++k) {
        const LiteRtNvidiaRotatedGroupKey& fk = group.fused_keys()[k];
        const LiteRtNvidiaRotatedLinearRotationShape rshape = {
            1, kIn, fk.d, fk.two_stage,
            kLiteRtNvidiaRotatedLinearRotationOutFp32};
        ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(
                      &rshape, group.x_fused(), fk.rot_d, fk.rot_m, fk.rotated,
                      fk.tile_ranges, fk.tiles, nullptr),
                  cudaSuccess);
      }
      ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(two_members.data(), 3, 1,
                                                       kIn, nullptr),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchRotatedGroupInline(
                    group.x_fused(), ikeys.data(), 2, imembers.data(),
                    mkeys.data(), 3, 1, kIn, nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_TRUE(DeviceBytesEqual(d_cat_two.get(), d_cat_in.get(),
                                   static_cast<size_t>(total_out) * 2));
    }
  }
}

TEST(Int2GemvTest, InlineGroupDeclinesWithoutLaunching) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // Helper that captures `fn(stream)` and verifies expected status and 0
  // captured CUDA graph nodes.
  auto expect_decline_no_launch = [&](const char* label,
                                      cudaError_t expected_status,
                                      const auto& fn) {
    SCOPED_TRACE(label);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t status = fn(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    EXPECT_EQ(status, expected_status);
    ASSERT_NE(graph, nullptr);
    size_t num_nodes = 999;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
    EXPECT_EQ(num_nodes, 0u);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  };

  auto expect_poisoned = [](const FusedGroup& group) {
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (int m = 0; m < group.num_members(); ++m) {
      std::vector<uint8_t> out(group.out_bytes(m));
      ASSERT_EQ(cudaMemcpy(out.data(), group.out_fused(m), out.size(),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(std::count(out.begin(), out.end(), 0xff),
                static_cast<std::ptrdiff_t>(out.size()));
    }
  };

  FusedGroup base(512, {{32, 1, 0}}, {{0, 4, 64, 0, 0}}, 9101u);
  ASSERT_NO_FATAL_FAILURE(base.Poison());
  std::vector<int32_t> mkeys = {0};
  std::vector<LiteRtNvidiaRotatedGroupInlineKey> ikeys;
  std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers;
  ASSERT_NO_FATAL_FAILURE(
      BuildInlineDescriptors(base, mkeys, &ikeys, &imembers));

  // 1. Switch off (explicit 0 and default when env unset).
  {
    ScopedRotatedGroupInline disabled(0);
    expect_decline_no_launch("switch_off", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), ikeys.data(), 1,
                                   imembers.data(), mkeys.data(), 1, 1, 512, s);
                             });
  }
  if (std::getenv("LITERT_NVIDIA_ROTATED_GROUP_INLINE") == nullptr) {
    ScopedRotatedGroupInline restore(-1);
    expect_decline_no_launch("default_off", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), ikeys.data(), 1,
                                   imembers.data(), mkeys.data(), 1, 1, 512, s);
                             });
  }

  ScopedRotatedGroupInline enabled(1);

  // 2. rows != 1.
  for (int rows = 2; rows <= kLiteRtNvidiaSubbyteGemvMaxRows; ++rows) {
    expect_decline_no_launch(
        "rows_gt_1", cudaErrorNotSupported, [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedGroupInline(
              base.x_fused(), ikeys.data(), 1, imembers.data(), mkeys.data(), 1,
              rows, 512, s);
        });
  }

  // 3. input_size > 512.
  {
    FusedGroup wide(1024, {{32, 1, 0}}, {{0, 4, 64, 0, 0}}, 9102u);
    ASSERT_NO_FATAL_FAILURE(wide.Poison());
    std::vector<LiteRtNvidiaRotatedGroupInlineKey> wkeys;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> wmembers;
    ASSERT_NO_FATAL_FAILURE(
        BuildInlineDescriptors(wide, mkeys, &wkeys, &wmembers));
    expect_decline_no_launch(
        "input_gt_512", cudaErrorNotSupported, [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedGroupInline(
              wide.x_fused(), wkeys.data(), 1, wmembers.data(), mkeys.data(), 1,
              1, 1024, s);
        });
    ASSERT_NO_FATAL_FAILURE(expect_poisoned(wide));
  }

  // 4. Unrotated key (d == 0) and non-FP32-dynamic-INT8 member.
  {
    LiteRtNvidiaRotatedGroupInlineKey unrot = ikeys[0];
    unrot.d = 0;
    expect_decline_no_launch("unrotated_key", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), &unrot, 1, imembers.data(),
                                   mkeys.data(), 1, 1, 512, s);
                             });
    LiteRtNvidiaSubbyteGemvGroupMember bf16_m = imembers[0];
    bf16_m.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
    expect_decline_no_launch("bf16_member", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), ikeys.data(), 1, &bf16_m,
                                   mkeys.data(), 1, 1, 512, s);
                             });
    LiteRtNvidiaSubbyteGemvGroupMember plain_m = imembers[0];
    plain_m.act_mode = kLiteRtNvidiaSubbyteGemvActBf16Plain;
    plain_m.centered = 0;
    expect_decline_no_launch("plain_member", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), ikeys.data(), 1, &plain_m,
                                   mkeys.data(), 1, 1, 512, s);
                             });
  }

  // 5. Key rejected by LiteRtNvidiaPlanRotatedLinearRotation (misaligned x,
  // misaligned rot_d/rot_m, m % 4 != 0 on two-stage, d % 4 != 0).
  {
    const void* misaligned_x = static_cast<const uint16_t*>(base.x_fused()) + 1;
    expect_decline_no_launch("misaligned_x", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   misaligned_x, ikeys.data(), 1,
                                   imembers.data(), mkeys.data(), 1, 1, 512, s);
                             });
    LiteRtNvidiaRotatedGroupInlineKey bad_rd = ikeys[0];
    bad_rd.rot_d = ikeys[0].rot_d + 1;
    expect_decline_no_launch("misaligned_rot_d", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), &bad_rd, 1, imembers.data(),
                                   mkeys.data(), 1, 1, 512, s);
                             });
    LiteRtNvidiaRotatedGroupInlineKey bad_rm = ikeys[0];
    bad_rm.rot_m = ikeys[0].rot_m + 1;
    expect_decline_no_launch("misaligned_rot_m", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), &bad_rm, 1, imembers.data(),
                                   mkeys.data(), 1, 1, 512, s);
                             });
    LiteRtNvidiaRotatedGroupInlineKey odd_d = ikeys[0];
    odd_d.d = 2;
    odd_d.two_stage = 0;
    odd_d.rot_m = nullptr;
    expect_decline_no_launch("d_not_mult_of_4", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), &odd_d, 1, imembers.data(),
                                   mkeys.data(), 1, 1, 64, s);
                             });
    LiteRtNvidiaRotatedGroupInlineKey odd_m = ikeys[0];
    odd_m.d = 32;
    odd_m.two_stage = 1;
    expect_decline_no_launch("m_not_mult_of_4", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), &odd_m, 1, imembers.data(),
                                   mkeys.data(), 1, 1, 64, s);
                             });
  }

  // 6. More than 4 keys (5 keys).
  {
    std::vector<LiteRtNvidiaRotatedGroupInlineKey> five_keys(5, ikeys[0]);
    expect_decline_no_launch("five_keys", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), five_keys.data(), 5,
                                   imembers.data(), mkeys.data(), 1, 1, 512, s);
                             });
  }

  // 7. More than 2,048 blocks (single member 2049 blocks AND multi-chunk
  // 10 members x 256 blocks = 2560 where chunk 0 alone is 2048).
  {
    ScopedOutputsPerBlock opb1(1);
    FusedGroup too_many(512, {{32, 1, 0}}, {{0, 4, 2049, 0, 0}}, 9103u);
    ASSERT_NO_FATAL_FAILURE(too_many.Poison());
    std::vector<LiteRtNvidiaRotatedGroupInlineKey> tkeys;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> tmembers;
    ASSERT_NO_FATAL_FAILURE(
        BuildInlineDescriptors(too_many, mkeys, &tkeys, &tmembers));
    expect_decline_no_launch("blocks_2049", cudaErrorNotSupported,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   too_many.x_fused(), tkeys.data(), 1,
                                   tmembers.data(), mkeys.data(), 1, 1, 512, s);
                             });
    ASSERT_NO_FATAL_FAILURE(expect_poisoned(too_many));

    std::vector<FusedMemberSpec> ten_specs(10, {0, 4, 256, 0, 0});
    std::vector<int32_t> ten_mkeys(10, 0);
    FusedGroup multi_chunk_over(512, {{32, 1, 0}}, ten_specs, 9104u);
    ASSERT_NO_FATAL_FAILURE(multi_chunk_over.Poison());
    std::vector<LiteRtNvidiaRotatedGroupInlineKey> mckeys;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> mcmembers;
    ASSERT_NO_FATAL_FAILURE(BuildInlineDescriptors(multi_chunk_over, ten_mkeys,
                                                   &mckeys, &mcmembers));
    expect_decline_no_launch(
        "multi_chunk_over_2048", cudaErrorNotSupported, [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedGroupInline(
              multi_chunk_over.x_fused(), mckeys.data(), 1, mcmembers.data(),
              ten_mkeys.data(), 10, 1, 512, s);
        });
    ASSERT_NO_FATAL_FAILURE(expect_poisoned(multi_chunk_over));
  }

  // 8. Invalid arguments return cudaErrorInvalidValue with 0 nodes launched.
  {
    expect_decline_no_launch("null_x", cudaErrorInvalidValue,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   nullptr, ikeys.data(), 1, imembers.data(),
                                   mkeys.data(), 1, 1, 512, s);
                             });
    expect_decline_no_launch("null_keys", cudaErrorInvalidValue,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), nullptr, 1, imembers.data(),
                                   mkeys.data(), 1, 1, 512, s);
                             });
    expect_decline_no_launch("null_member_keys", cudaErrorInvalidValue,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), ikeys.data(), 1,
                                   imembers.data(), nullptr, 1, 1, 512, s);
                             });
    int32_t oob_key = 1;
    expect_decline_no_launch("oob_member_key", cudaErrorInvalidValue,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), ikeys.data(), 1,
                                   imembers.data(), &oob_key, 1, 1, 512, s);
                             });
    LiteRtNvidiaSubbyteGemvGroupMember bad_bits = imembers[0];
    bad_bits.bit_width = 3;
    expect_decline_no_launch("bad_bits", cudaErrorInvalidValue,
                             [&](cudaStream_t s) {
                               return LiteRtNvidiaLaunchRotatedGroupInline(
                                   base.x_fused(), ikeys.data(), 1, &bad_bits,
                                   mkeys.data(), 1, 1, 512, s);
                             });
  }
  ASSERT_NO_FATAL_FAILURE(expect_poisoned(base));
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(Int2GemvTest, InlineGroupGraphCaptureReplay) {
  ScopedRotatedGroupInline enabled(1);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // Case 1: <= 8 members (2 keys: 1-stage d=32 and 2-stage d=16; 3 members
  // covering INT2 centered, INT4, INT8 + FP32 output) -> exactly 1 graph node.
  {
    FusedGroup group(512, {{32, 0, 0}, {16, 1, 0}},
                     {{0, 2, 64, 1, 0}, {1, 4, 96, 0, 0}, {1, 8, 32, 0, 1}},
                     9201u);
    std::vector<int32_t> mkeys = {0, 1, 1};
    std::vector<LiteRtNvidiaRotatedGroupInlineKey> ikeys;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers;
    ASSERT_NO_FATAL_FAILURE(
        BuildInlineDescriptors(group, mkeys, &ikeys, &imembers));

    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t cap_status = LiteRtNvidiaLaunchRotatedGroupInline(
        group.x_fused(), ikeys.data(), group.num_keys(), imembers.data(),
        mkeys.data(), group.num_members(), 1, 512, stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cap_status, cudaSuccess);

    size_t num_nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
    EXPECT_EQ(num_nodes, 1u);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

    std::vector<uint8_t> prev_out0;
    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "single_chunk replay=" << replay);
      group.SetInput(9300u + static_cast<uint32_t>(replay) * 37u);
      ASSERT_NO_FATAL_FAILURE(group.Poison());
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(group.LaunchTwo(stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      for (int m = 0; m < group.num_members(); ++m) {
        EXPECT_TRUE(DeviceBytesEqual(group.out_two(m), group.out_fused(m),
                                     group.out_bytes(m)))
            << "member=" << m;
      }
      const std::vector<uint8_t> cur0 = group.OutTwoBytes(0);
      if (replay > 0) {
        EXPECT_NE(cur0, prev_out0);
      }
      prev_out0 = cur0;
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }

  // Case 2: 10 members (> 8) -> exactly 2 captured graph nodes, 3 replays.
  {
    std::vector<FusedMemberSpec> mspecs;
    std::vector<int32_t> mkeys;
    for (int m = 0; m < 10; ++m) {
      mspecs.push_back({m & 1, (m % 3 == 0) ? 2 : ((m % 3 == 1) ? 4 : 8),
                        24 + m * 4, m & 1, (m == 9) ? 1 : 0});
      mkeys.push_back(m & 1);
    }
    FusedGroup group(256, {{32, 1, 0}, {16, 1, 0}}, mspecs, 9202u);
    std::vector<LiteRtNvidiaRotatedGroupInlineKey> ikeys;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> imembers;
    ASSERT_NO_FATAL_FAILURE(
        BuildInlineDescriptors(group, mkeys, &ikeys, &imembers));

    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t cap_status = LiteRtNvidiaLaunchRotatedGroupInline(
        group.x_fused(), ikeys.data(), group.num_keys(), imembers.data(),
        mkeys.data(), group.num_members(), 1, 256, stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cap_status, cudaSuccess);

    size_t num_nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
    EXPECT_EQ(num_nodes, 2u);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "multi_chunk replay=" << replay);
      group.SetInput(9400u + static_cast<uint32_t>(replay) * 41u);
      ASSERT_NO_FATAL_FAILURE(group.Poison());
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(group.LaunchTwo(stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      for (int m = 0; m < group.num_members(); ++m) {
        EXPECT_TRUE(DeviceBytesEqual(group.out_two(m), group.out_fused(m),
                                     group.out_bytes(m)))
            << "member=" << m;
      }
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }

  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
