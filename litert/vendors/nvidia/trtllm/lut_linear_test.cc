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

#include "litert/vendors/nvidia/trtllm/lut_linear.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

namespace litert::nvidia::lut {
namespace {

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

// The reference sees exactly the input bit patterns uploaded to the device.
uint16_t Bf16Bits(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

float FromBf16(uint16_t x) {
  const uint32_t bits = static_cast<uint32_t>(x) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

struct DeviceBuffer {
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() {
    if (data != nullptr) cudaFree(data);
  }

  template <typename T>
  cudaError_t Upload(const std::vector<T>& src) {
    if (src.empty()) return cudaSuccess;
    const size_t bytes = src.size() * sizeof(T);
    cudaError_t status = cudaMalloc(&data, bytes);
    if (status != cudaSuccess) return status;
    return cudaMemcpy(data, src.data(), bytes, cudaMemcpyHostToDevice);
  }

  void* data = nullptr;
};

// Supply the device pointers, run one linear launch, then convert the result
// to FP32 for comparison. The caller sets the shape, types and scales.
cudaError_t RunLinear(LiteRtNvidiaLutLinearArgs args,
                      const LiteRtNvidiaLutTables& tables,
                      const std::vector<float>& input,
                      const std::vector<uint8_t>& codes,
                      const std::vector<uint8_t>& scales,
                      std::vector<float>* output) {
  DeviceBuffer x, code, scale, y;
  cudaError_t status;
  if (args.activation_type == kLiteRtNvidiaLutBf16) {
    std::vector<uint16_t> bits(input.size());
    std::transform(input.begin(), input.end(), bits.begin(), Bf16Bits);
    status = x.Upload(bits);
  } else {
    status = x.Upload(input);
  }
  if (status != cudaSuccess) return status;
  status = code.Upload(codes);
  if (status != cudaSuccess) return status;
  status = scale.Upload(scales);
  if (status != cudaSuccess) return status;
  const size_t count = static_cast<size_t>(args.rows) * args.output_size;
  const bool bf16 = args.output_type == kLiteRtNvidiaLutBf16;
  const size_t bytes = count * (bf16 ? sizeof(uint16_t) : sizeof(float));
  status = cudaMalloc(&y.data, bytes);
  if (status != cudaSuccess) return status;
  args.activation = x.data;
  args.output = y.data;
  args.weights.codes = static_cast<const uint8_t*>(code.data);
  args.weights.scales = static_cast<const uint8_t*>(scale.data);
  status = LiteRtNvidiaLaunchLutLinear(&args, &tables, nullptr);
  if (status != cudaSuccess) return status;
  output->resize(count);
  if (!bf16) {
    return cudaMemcpy(output->data(), y.data, bytes, cudaMemcpyDeviceToHost);
  }
  std::vector<uint16_t> bits(count);
  status = cudaMemcpy(bits.data(), y.data, bytes, cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) return status;
  std::transform(bits.begin(), bits.end(), output->begin(), FromBf16);
  return cudaSuccess;
}

// As in the original kernel tests, bound accumulation error by the sum
// of absolute products; allow for rounding at a BF16 output.
::testing::AssertionResult MatchesDoubleReference(
    const LiteRtNvidiaLutLinearArgs& args, const std::vector<float>& input,
    const std::vector<double>& weights, const std::vector<float>& got) {
  const bool split = args.rows > kLiteRtNvidiaLutGemvMaxRows &&
                     args.activation_type == kLiteRtNvidiaLutFloat32;
  const bool bf16 = args.output_type == kLiteRtNvidiaLutBf16;
  const double rel = bf16 ? 8e-3 : (split ? 4e-5 : 2e-5);
  for (int r = 0; r < args.rows; ++r) {
    for (int n = 0; n < args.output_size; ++n) {
      double ref = 0;
      double mag = 0;
      for (int k = 0; k < args.input_size; ++k) {
        const double p = input[r * args.input_size + k] *
                         weights[n * args.input_size + k];
        ref += p;
        mag += std::abs(p);
      }
      const double tol = rel * mag + 1e-7 + (bf16 ? 8e-3 * std::abs(ref) : 0);
      const double value = got[r * args.output_size + n];
      if (!(std::abs(value - ref) <= tol)) {
        return ::testing::AssertionFailure()
               << "row " << r << ", channel " << n << ": got " << value
               << ", expected " << ref << " +/- " << tol;
      }
    }
  }
  return ::testing::AssertionSuccess();
}

TEST(LutFormatsTest, MatchesReference) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";
  struct Format {
    LutCodeFormat code;
    LutScaleFormat scale;
    int bits;
    int block;
    float tensor_scale;
  };
  constexpr Format kFormats[] = {
      {LutCodeFormat::kE2m1, LutScaleFormat::kE4m3, 4, 16, 0.0123f},
      {LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0, 4, 32, 1.0f},
      {LutCodeFormat::kE4m3, LutScaleFormat::kUe8m0, 8, 32, 1.0f},
      {LutCodeFormat::kE4m3, LutScaleFormat::kNone, 8, 0, 0.0123f},
  };
  constexpr int kInputs = 256;
  constexpr int kOutputs = 129;  // One full tensor core tile and a tail.
  constexpr int kTypes[] = {kLiteRtNvidiaLutFloat32, kLiteRtNvidiaLutBf16};
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  for (const Format& f : kFormats) {
    SCOPED_TRACE(f.bits);
    SCOPED_TRACE(f.block);
    const auto tables = MakeLutTables(f.code, f.scale);
    std::vector<uint8_t> scales;
    if (f.block != 0) {
      scales.resize(kOutputs * kInputs / f.block);
      for (uint8_t& s : scales) {
        // Positive scales in [1/4, 4].
        s = f.scale == LutScaleFormat::kE4m3 ? 0x28 + rng() % 33
                                             : 125 + rng() % 5;
      }
    }
    // Construct the double reference before packing the device codes.
    std::vector<double> weights(kOutputs * kInputs);
    std::vector<uint8_t> codes(kOutputs * kInputs * f.bits / 8);
    for (int i = 0; i < kOutputs * kInputs; ++i) {
      uint8_t c = rng() & (f.bits == 4 ? 15 : 255);
      if ((c & 0x7f) == 0x7f) --c;  // Avoid NaN weight codes.
      const double scale = f.block ? tables.scale[scales[i / f.block]] : 1.0;
      weights[i] = tables.code[c] * scale * f.tensor_scale;
      if (f.bits == 4) {
        codes[i / 2] |= c << (4 * (i % 2));
      } else {
        codes[i] = c;
      }
    }
    for (int rows : {1, 3, 8, 9, 128}) {
      SCOPED_TRACE(rows);
      for (int input_type : kTypes) {
        SCOPED_TRACE(input_type);
        std::vector<float> input(rows * kInputs);
        for (float& x : input) {
          x = value(rng);
          if (input_type == kLiteRtNvidiaLutBf16) x = FromBf16(Bf16Bits(x));
        }
        for (int output_type : kTypes) {
          SCOPED_TRACE(output_type);
          LiteRtNvidiaLutLinearArgs args{};
          args.rows = rows;
          args.input_size = kInputs;
          args.output_size = kOutputs;
          args.activation_type = input_type;
          args.output_type = output_type;
          args.activation_fn = kLiteRtNvidiaLutActivationNone;
          args.weights = {nullptr, nullptr, f.tensor_scale, f.bits, f.block};

          std::vector<float> got;
          ASSERT_EQ(RunLinear(args, tables, input, codes, scales, &got),
                    cudaSuccess);

          EXPECT_TRUE(MatchesDoubleReference(args, input, weights, got));
        }
      }
    }
  }
}

// Project each row onto itself using exact unit weights to isolate the
// activation from reduction order and BF16 staging in either launch path.
cudaError_t ActivateRows(const std::vector<float>& row, int rows, int fn,
                         float limit, std::vector<float>* output) {
  constexpr int kInputs = 64;
  if (row.size() > kInputs) return cudaErrorInvalidValue;
  std::vector<float> input(rows * kInputs);
  for (int r = 0; r < rows; ++r) {
    std::copy(row.begin(), row.end(), input.begin() + r * kInputs);
  }
  std::vector<uint8_t> codes(row.size() * kInputs);
  for (size_t n = 0; n < row.size(); ++n) codes[n * kInputs + n] = 0x38;
  LiteRtNvidiaLutLinearArgs args{};
  args.rows = rows;
  args.input_size = kInputs;
  args.output_size = static_cast<int>(row.size());
  args.activation_type = kLiteRtNvidiaLutFloat32;
  args.output_type = kLiteRtNvidiaLutFloat32;
  args.activation_fn = fn;
  args.activation_limit = limit;
  args.weights = {nullptr, nullptr, 1.0f, 8, 0};
  const auto tables =
      MakeLutTables(LutCodeFormat::kE4m3, LutScaleFormat::kNone);
  return RunLinear(args, tables, input, codes, {}, output);
}

TEST(LutActivationTest, LimitZeroIsBitIdenticalToReluSquare) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";
  const std::vector<float> row = {-16.0f, -0.5f, 0, 0.25f, 1.5f, 32.0f};
  constexpr float kExpected[] = {0, 0, 0, 0.0625f, 2.25f, 1024.0f};
  for (int rows : {1, 9}) {
    for (float limit : {0.0f, -1.0f}) {
      SCOPED_TRACE(limit);
      std::vector<float> got;
      ASSERT_EQ(ActivateRows(row, rows, kLiteRtNvidiaLutActivationReluSquare,
                             limit, &got),
                cudaSuccess);
      for (int r = 0; r < rows; ++r) {
        EXPECT_EQ(std::memcmp(got.data() + r * row.size(), kExpected,
                              sizeof(kExpected)),
                  0) << r;
      }
    }
  }
}

TEST(LutActivationTest, ClampedMatchesReference) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";
  const std::vector<float> row = {-8.0f, -1.0f, 0, 0.03125f, 1.5f, 3.25f,
                                  4.0f,  8.0f,  16.0f, 32.0f, 128.0f};
  constexpr float kLimit = 3.25f;
  std::vector<float> gemv, gemm;
  ASSERT_EQ(ActivateRows(row, 1, kLiteRtNvidiaLutActivationReluSquare, kLimit,
                         &gemv),
            cudaSuccess);
  ASSERT_EQ(ActivateRows(row, 9, kLiteRtNvidiaLutActivationReluSquare, kLimit,
                         &gemm),
            cudaSuccess);

  for (size_t i = 0; i < row.size(); ++i) {
    const double x = static_cast<double>(row[i]) / kLimit;
    const double y = kLimit * std::tanh(std::clamp(x, 0.0, 20.0));
    EXPECT_NEAR(gemv[i], y * y, 1e-5 * y * y) << i;
  }
  for (int r = 0; r < 9; ++r) {
    EXPECT_EQ(std::memcmp(gemm.data() + r * row.size(), gemv.data(),
                          row.size() * sizeof(float)),
              0) << r;
  }
}

TEST(LutActivationTest, SaturatesAtLimitSquared) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";
  for (int rows : {1, 9}) {
    std::vector<float> got;
    ASSERT_EQ(ActivateRows({1e6f}, rows, kLiteRtNvidiaLutActivationReluSquare,
                           16.0f, &got),
              cudaSuccess);
    for (int r = 0; r < rows; ++r) EXPECT_EQ(got[r], 256.0f) << r;
  }
}

TEST(LutActivationTest, LimitDoesNotChangeReluOrIdentity) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";
  std::vector<float> relu, identity;
  ASSERT_EQ(ActivateRows({-2, 4}, 1, kLiteRtNvidiaLutActivationRelu, 1.0f,
                         &relu),
            cudaSuccess);
  ASSERT_EQ(ActivateRows({-2, 4}, 1, kLiteRtNvidiaLutActivationNone, 1.0f,
                         &identity),
            cudaSuccess);
  EXPECT_EQ(relu, std::vector<float>({0, 4}));
  EXPECT_EQ(identity, std::vector<float>({-2, 4}));
}

}  // namespace
}  // namespace litert::nvidia::lut
