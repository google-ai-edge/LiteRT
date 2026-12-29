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

#include "litert/vendors/nvidia/trtllm/mamba2_block.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <cuda_bf16.h>  // from @local_cuda
#include "cuda_runtime_api.h"  // from @local_cuda
#include "litert/vendors/nvidia/trtllm/mamba2_reference.h"

namespace {

namespace ref = litert::nvidia::mamba2_reference;
using Shape = LiteRtNvidiaMamba2BlockShape;
using Weights = LiteRtNvidiaMamba2BlockWeights;
using Args = LiteRtNvidiaMamba2BlockArgs;
constexpr int kFp32 = 0, kBf16 = 1;
constexpr int kMask = kLiteRtNvidiaMamba2HasValid;
constexpr int kClamp = kLiteRtNvidiaMamba2ClampMin | kLiteRtNvidiaMamba2ClampMax;

size_t ElementBytes(int type) {
  return type == kBf16 ? sizeof(__nv_bfloat16) : sizeof(float);
}

struct Dims {
  int heads, head_dim, state_size, groups, kernel;
};
constexpr Dims kLarge = {128, 64, 128, 8, 4};

Shape MakeShape(Dims d, int rows, int flags) {
  return {rows, d.heads, d.head_dim, d.state_size, d.groups, d.groups,
          d.kernel, flags, 1e-5f, 0.35f, 0.8f, 20.0f};
}

std::vector<float> Values(int count, int seed, float low, float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> values(count);
  for (float& v : values) v = dist(rng);
  return values;
}

struct Inputs {
  Inputs(const Shape& s, int type, int valid_rows, int seed)
      : inner(s.heads * s.head_dim),
        channels(inner + 2 * s.groups * s.state_size),
        width(inner + channels + s.heads),
        projected(Values(s.rows * width, seed, -1, 1)),
        conv(Values((s.conv_kernel - 1) * channels, seed + 1, -0.5f, 0.5f)),
        ssm(Values(inner * s.state_size, seed + 2, -0.1f, 0.1f)),
        conv_weight(Values(s.conv_kernel * channels, 10, -0.4f, 0.4f)),
        conv_bias(Values(channels, 11, -0.1f, 0.1f)),
        dt_bias(Values(s.heads, 12, -1, 1)),
        a(Values(s.heads, 13, -2, -0.2f)),
        d(Values(s.heads, 14, 0.5f, 1.5f)),
        norm(Values(inner, 15, 0.5f, 1.5f)) {
    // Exercise the linear softplus branch (expf would overflow) and both
    // sides of the optional clamp, even for the smallest unmasked case.
    projected[width - 1] = 100;
    projected[width - 2] = -10;
    if (type == kBf16) {
      packed.reserve(projected.size());
      for (float& v : projected) {
        packed.push_back(__float2bfloat16_rn(v));
        v = __bfloat162float(packed.back());  // Oracle sees the same input.
      }
    }
    if (s.flags & kMask) {
      valid.resize(s.rows);
      std::fill_n(valid.begin(), valid_rows, 1.0f);
    }
  }

  int inner, channels, width;
  std::vector<float> projected, conv, ssm, conv_weight, conv_bias, dt_bias, a, d;
  std::vector<float> norm, valid;
  std::vector<__nv_bfloat16> packed;
};

// All uploads, resets and launches use the same non-default stream. The input
// states stay pristine so each in-place run can start from the same bytes.
struct DeviceBlock {
  DeviceBlock(const Shape& s, const Inputs& x, int output_type)
      : output_count(s.rows * x.inner),
        output_bytes(output_count * ElementBytes(output_type)),
        conv_count(x.conv.size()),
        ssm_count(x.ssm.size()) {
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    weights = {Upload(x.conv_weight), Upload(x.conv_bias), Upload(x.dt_bias),
               Upload(x.a), Upload(x.d), Upload(x.norm)};
    args.projected_type = x.packed.empty() ? kFp32 : kBf16;
    args.projected = projected = Allocate<uint8_t>(
        x.projected.size() * ElementBytes(args.projected_type));
    if (!x.valid.empty()) args.valid = valid = Allocate<float>(s.rows);
    args.conv_state_in = conv = Allocate<float>(conv_count);
    args.ssm_state_in = ssm = Allocate<float>(ssm_count);
    args.conv_state_out = Allocate<float>(conv_count);
    args.ssm_state_out = Allocate<float>(ssm_count);
    args.output = Allocate<uint8_t>(output_bytes);
    args.output_type = output_type;
    args.workspace = Allocate<uint8_t>(LiteRtNvidiaMamba2BlockWorkspaceBytes(&s));
    SetInputs(x);
  }
  DeviceBlock(const DeviceBlock&) = delete;
  DeviceBlock& operator=(const DeviceBlock&) = delete;
  ~DeviceBlock() {
    for (cudaEvent_t event : events) {
      if (event) {
        EXPECT_EQ(cudaEventDestroy(event), cudaSuccess);
      }
    }
    if (exec) {
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    }
    if (graph) {
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
    for (void* ptr : allocations) EXPECT_EQ(cudaFree(ptr), cudaSuccess);
    if (stream) {
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }

  template <typename T>
  T* Allocate(size_t count) {
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, count * sizeof(T)), cudaSuccess);
    allocations.push_back(ptr);
    return static_cast<T*>(ptr);
  }

  template <typename T>
  void Copy(void* dst, const std::vector<T>& src) const {
    EXPECT_EQ(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T),
                              cudaMemcpyHostToDevice, stream), cudaSuccess);
  }

  float* Upload(const std::vector<float>& src) {
    float* dst = Allocate<float>(src.size());
    Copy(dst, src);
    return dst;
  }

  void SetInputs(const Inputs& x) const {
    if (x.packed.empty()) {
      Copy(projected, x.projected);
    } else {
      Copy(projected, x.packed);
    }
    if (valid) Copy(valid, x.valid);
    Copy(conv, x.conv);
    Copy(ssm, x.ssm);
  }

  // Poison disjoint destinations so missed writes cannot pass on stale data.
  Args Reset(bool in_place) const {
    Args result = args;
    EXPECT_EQ(cudaMemsetAsync(args.output, 0xff, output_bytes, stream),
              cudaSuccess);
    if (in_place) {
      EXPECT_EQ(cudaMemcpyAsync(args.conv_state_out, conv,
                                conv_count * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                cudaSuccess);
      EXPECT_EQ(cudaMemcpyAsync(args.ssm_state_out, ssm,
                                ssm_count * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream),
                cudaSuccess);
      result.conv_state_in = args.conv_state_out;
      result.ssm_state_in = args.ssm_state_out;
    } else {
      EXPECT_EQ(cudaMemsetAsync(args.conv_state_out, 0xff,
                                conv_count * sizeof(float), stream), cudaSuccess);
      EXPECT_EQ(cudaMemsetAsync(args.ssm_state_out, 0xff,
                                ssm_count * sizeof(float), stream), cudaSuccess);
    }
    return result;
  }

  template <typename T>
  std::vector<T> Download(const void* src, size_t count) const {
    std::vector<T> dst(count);
    EXPECT_EQ(cudaMemcpy(dst.data(), src, count * sizeof(T),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    return dst;
  }

  ref::Result<float> Read() const {
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ref::Result<float> result;
    if (args.output_type == kBf16) {
      const auto packed = Download<__nv_bfloat16>(args.output, output_count);
      result.output.resize(output_count);
      for (size_t i = 0; i < output_count; ++i) {
        result.output[i] = __bfloat162float(packed[i]);
      }
    } else {
      result.output = Download<float>(args.output, output_count);
    }
    result.conv_state = Download<float>(args.conv_state_out, conv_count);
    result.ssm_state = Download<float>(args.ssm_state_out, ssm_count);
    return result;
  }

  size_t output_count, output_bytes, conv_count, ssm_count;
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  std::vector<cudaEvent_t> events;
  std::vector<void*> allocations;
  void* projected = nullptr;
  float* valid = nullptr;
  float* conv = nullptr;
  float* ssm = nullptr;
  Weights weights{};
  Args args{};
};

// FP32 has a tensor-wide error budget. BF16 has a per-element budget.
::testing::AssertionResult NearReference(const std::vector<float>& got,
                                         const std::vector<double>& want,
                                         int type = kFp32) {
  if (got.size() != want.size()) {
    return ::testing::AssertionFailure() << got.size() << " vs " << want.size();
  }
  double scale = 1, worst = 0;
  size_t index = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
      return ::testing::AssertionFailure()
             << "Non-finite value at " << i << ": " << got[i] << " vs " << want[i];
    }
    const double magnitude = std::max(1.0, std::abs(want[i]));
    scale = std::max(scale, magnitude);
    double error = std::abs(got[i] - want[i]);
    if (type == kBf16) error /= magnitude;
    if (error > worst) {
      worst = error;
      index = i;
    }
  }
  const double limit = type == kBf16 ? 8e-3 : 1e-4 * scale;
  if (worst <= limit) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << "error " << worst << " > " << limit << " at index " << index
         << ": " << got[index] << " vs " << want[index];
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void ExpectIdentical(const ref::Result<float>& got,
                     const ref::Result<float>& want) {
  EXPECT_TRUE(SameBits(got.output, want.output));
  EXPECT_TRUE(SameBits(got.conv_state, want.conv_state));
  EXPECT_TRUE(SameBits(got.ssm_state, want.ssm_state));
}

class Mamba2BlockTest
    : public ::testing::TestWithParam<std::tuple<Dims, int, int, int>> {};

TEST_P(Mamba2BlockTest, MatchesDoubleAndInPlaceSingleSteps) {
  const auto [dims, rows, flags, input_type] = GetParam();
  const Shape s = MakeShape(dims, rows, flags);
  ASSERT_TRUE(LiteRtNvidiaMamba2BlockSupports(&s));
  const Inputs x(s, input_type, 2 * rows / 3, /*seed=*/123);
  const Weights w = {x.conv_weight.data(), x.conv_bias.data(), x.dt_bias.data(),
                     x.a.data(), x.d.data(), x.norm.data()};
  const auto oracle = ref::Run<double>(s, w, x.projected.data(),
                                      x.valid.empty() ? nullptr : x.valid.data(),
                                      x.conv.data(), x.ssm.data());
  for (int output_type : {kFp32, kBf16}) {
    SCOPED_TRACE(::testing::Message() << "output_type=" << output_type);
    DeviceBlock gpu(s, x, output_type);
    const Args disjoint = gpu.Reset(/*in_place=*/false);
    ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &disjoint,
                                           gpu.stream), cudaSuccess);
    const auto direct = gpu.Read();
    EXPECT_TRUE(NearReference(direct.output, oracle.output, output_type));
    EXPECT_TRUE(NearReference(direct.conv_state, oracle.conv_state));
    EXPECT_TRUE(NearReference(direct.ssm_state, oracle.ssm_state));

    const Args aliased = gpu.Reset(/*in_place=*/true);
    ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &aliased,
                                           gpu.stream), cudaSuccess);
    ExpectIdentical(gpu.Read(), direct);

    Shape step = s;
    step.rows = 1;
    Args a = gpu.Reset(/*in_place=*/true);
    for (int t = 0; t < rows; ++t) {
      a.projected = static_cast<const uint8_t*>(aliased.projected) +
                    t * x.width * ElementBytes(input_type);
      a.output = static_cast<uint8_t*>(aliased.output) +
                 t * x.inner * ElementBytes(output_type);
      if (aliased.valid) a.valid = aliased.valid + t;
      ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&step, &gpu.weights, &a,
                                             gpu.stream), cudaSuccess) << t;
    }
    ExpectIdentical(gpu.Read(), direct);
  }
}

TEST_P(Mamba2BlockTest, CapturedBlockReadsNewProjectionStatesAndPrefix) {
  const auto [dims, rows, flags, input_type] = GetParam();
  const Shape s = MakeShape(dims, rows, flags);
  const Inputs full(s, input_type, rows, /*seed=*/321);
  const Inputs changed(s, input_type, rows / 2, /*seed=*/456);
  for (int output_type : {kFp32, kBf16}) {
    SCOPED_TRACE(::testing::Message() << "output_type=" << output_type);
    DeviceBlock gpu(s, full, output_type);
    const Args alias = gpu.Reset(/*in_place=*/true);
    ASSERT_EQ(cudaStreamBeginCapture(gpu.stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    const auto status = LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &alias,
                                                     gpu.stream);
    ASSERT_EQ(cudaStreamEndCapture(gpu.stream, &gpu.graph), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    size_t nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(gpu.graph, nullptr, &nodes), cudaSuccess);
    EXPECT_GT(nodes, 0u);
    EXPECT_LE(nodes, 4u);
    ASSERT_EQ(cudaGraphInstantiate(&gpu.exec, gpu.graph, 0), cudaSuccess);

    for (const Inputs* x : {&full, &changed}) {
      SCOPED_TRACE(x == &full ? "initial" : "changed");
      gpu.SetInputs(*x);
      gpu.Reset(/*in_place=*/true);
      ASSERT_EQ(cudaGraphLaunch(gpu.exec, gpu.stream), cudaSuccess);
      const auto replay = gpu.Read();
      const Args direct = gpu.Reset(/*in_place=*/false);
      ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &direct,
                                             gpu.stream), cudaSuccess);
      ExpectIdentical(replay, gpu.Read());
    }
  }
}

std::string CaseName(
    const ::testing::TestParamInfo<Mamba2BlockTest::ParamType>& info) {
  const auto [dims, rows, flags, input_type] = info.param;
  return "Heads" + std::to_string(dims.heads) + "Rows" + std::to_string(rows) +
         (flags & kMask ? "Masked" : "Unmasked") +
         (flags & kClamp ? "Clamped" : "Unclamped") +
         (input_type == kBf16 ? "BF16" : "FP32");
}

INSTANTIATE_TEST_SUITE_P(
    Matrix, Mamba2BlockTest,
    ::testing::Combine(::testing::Values(Dims{8, 16, 16, 2, 4},
                                        Dims{32, 32, 64, 4, 4}, kLarge),
                       ::testing::Values(1, 2, 3, 16, 128, 1024),
                       ::testing::Values(0, kMask, kClamp, kMask | kClamp),
                       ::testing::Values(kFp32, kBf16)),
    CaseName);

TEST(Mamba2LaunchTest, TensorRtWorkspaceOffsetPreservesOutputsAndGuardBytes) {
  // Four rows make the workspace an exact multiple of 256, without any
  // padding that could hide a shifted write from the trailing guard.
  const Shape s = MakeShape({8, 16, 16, 2, 4}, 4, 0);
  const Inputs x(s, kFp32, /*valid_rows=*/4, /*seed=*/42);
  DeviceBlock gpu(s, x, kFp32);
  Args args = gpu.Reset(/*in_place=*/false);
  ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &args, gpu.stream),
            cudaSuccess);
  const auto expected = gpu.Read();

  // Myelin suballocates from an arena, not a separate cudaMalloc per plugin.
  // The requested bytes must suffice without rounding the pointer up inside
  // the launch (which could overwrite the next suballocation).
  constexpr size_t kOffset = 128;
  const size_t bytes = LiteRtNvidiaMamba2BlockWorkspaceBytes(&s);
  auto* arena = gpu.Allocate<uint8_t>(bytes + 2 * kOffset);
  ASSERT_NE(arena, nullptr);
  ASSERT_EQ(cudaMemsetAsync(arena, 0xa5, bytes + 2 * kOffset, gpu.stream),
            cudaSuccess);
  args = gpu.Reset(/*in_place=*/true);
  args.workspace = arena + kOffset;
  ASSERT_EQ(reinterpret_cast<uintptr_t>(args.workspace) % 256, kOffset);
  ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &args, gpu.stream),
            cudaSuccess);
  ExpectIdentical(gpu.Read(), expected);
  const std::vector<uint8_t> guard(kOffset, 0xa5);
  EXPECT_EQ(gpu.Download<uint8_t>(arena, kOffset), guard);
  EXPECT_EQ(gpu.Download<uint8_t>(arena + kOffset + bytes, kOffset), guard);
  args.workspace = arena + kOffset + 1;
  EXPECT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &args, gpu.stream),
            cudaErrorInvalidValue);
}

TEST(Mamba2LaunchTest, RejectsMissingMaskWorkspaceAndUnknownType) {
  const Shape s = MakeShape({8, 16, 16, 2, 4}, 3, kMask);
  const Inputs x(s, kFp32, /*valid_rows=*/2, /*seed=*/42);
  DeviceBlock gpu(s, x, kFp32);
  Args args = gpu.args;
  args.valid = nullptr;
  EXPECT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &args, gpu.stream),
            cudaErrorInvalidValue);
  args = gpu.args;
  args.workspace = nullptr;
  EXPECT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &args, gpu.stream),
            cudaErrorInvalidValue);
  args = gpu.args;
  args.projected_type = 2;
  EXPECT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &args, gpu.stream),
            cudaErrorInvalidValue);
}

TEST(Mamba2LaunchTest, MedianDeviceTime) {
  constexpr int kSamples = 200;
  for (int rows : {1, 128, 1024}) {
    const Shape s = MakeShape(kLarge, rows, rows == 1 ? 0 : kMask);
    for (int type : {kFp32, kBf16}) {
      const Inputs x(s, type, rows, /*seed=*/42);
      DeviceBlock gpu(s, x, type);
      const Args a = gpu.Reset(/*in_place=*/true);
      auto& events = gpu.events;
      events.resize(kSamples + 1);
      for (auto& e : events) ASSERT_EQ(cudaEventCreate(&e), cudaSuccess);
      for (int i = 0; i < 10; ++i) {
        ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &a,
                                               gpu.stream), cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(events[0], gpu.stream), cudaSuccess);
      for (int i = 0; i < kSamples; ++i) {
        ASSERT_EQ(LiteRtNvidiaLaunchMamba2Block(&s, &gpu.weights, &a,
                                               gpu.stream), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(events[i + 1], gpu.stream), cudaSuccess);
      }
      ASSERT_EQ(cudaEventSynchronize(events[kSamples]), cudaSuccess);
      std::vector<float> ms(kSamples);
      for (int i = 0; i < kSamples; ++i) {
        ASSERT_EQ(cudaEventElapsedTime(&ms[i], events[i], events[i + 1]),
                  cudaSuccess);
      }
      std::sort(ms.begin(), ms.end());
      const float us = 1000 * (ms[kSamples / 2 - 1] + ms[kSamples / 2]) / 2;
      std::printf("MAMBA2_PERF shape=%d,%d,%d,%d,%d rows=%d us=%.3f type=%s\n",
                  s.heads, s.head_dim, s.state_size, s.groups, s.conv_kernel,
                  rows, us, type == kBf16 ? "BF16" : "FP32");
      EXPECT_GT(us, 0);
      EXPECT_LE(us, rows == 1 ? 250 : rows == 128 ? 1500 : 8000);
    }
  }
}

}  // namespace
