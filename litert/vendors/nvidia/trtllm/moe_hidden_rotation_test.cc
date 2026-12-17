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

#include "litert/vendors/nvidia/trtllm/moe_hidden_rotation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

namespace {

namespace ref = litert::nvidia::moe_ext_reference;

struct CudaDeleter {
  void operator()(void* ptr) const { cudaFree(ptr); }
};
using CudaPtr = std::unique_ptr<void, CudaDeleter>;

CudaPtr AllocateCuda(size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, bytes);
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaPtr(ptr);
}

template <typename T>
CudaPtr UploadCuda(const std::vector<T>& host) {
  auto ptr = AllocateCuda(host.size() * sizeof(T));
  EXPECT_EQ(cudaMemcpy(ptr.get(), host.data(), host.size() * sizeof(T),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return ptr;
}

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

float BitsToFloat(uint32_t bits) {
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

std::vector<float> MakeRandomFloats(size_t n, uint32_t seed, float lo = -1.5f,
                                    float hi = 1.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (float& v : out) v = dist(rng);
  return out;
}

// Builds a deterministic orthogonal matrix as a product of 3 Householder
// reflections so norms stay well-conditioned.
std::vector<float> MakeOrthogonal(int32_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<double> q(static_cast<size_t>(n) * n, 0.0);
  for (int32_t i = 0; i < n; ++i) q[static_cast<size_t>(i) * n + i] = 1.0;
  for (int step = 0; step < 3; ++step) {
    std::vector<double> v(n);
    double norm_sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
      v[i] = dist(rng);
      norm_sq += v[i] * v[i];
    }
    if (norm_sq < 1e-12) continue;
    const double scale = 2.0 / norm_sq;
    std::vector<double> next(q.size(), 0.0);
    for (int32_t r = 0; r < n; ++r) {
      double dot = 0.0;
      for (int32_t k = 0; k < n; ++k) dot += q[r * n + k] * v[k];
      for (int32_t c = 0; c < n; ++c) {
        next[r * n + c] = q[r * n + c] - scale * dot * v[c];
      }
    }
    q = std::move(next);
  }
  std::vector<float> out(q.size());
  for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
  return out;
}

std::vector<float> MakeIdentity(int32_t n) {
  std::vector<float> mat(static_cast<size_t>(n) * n, 0.0f);
  for (int32_t i = 0; i < n; ++i) mat[static_cast<size_t>(i) * n + i] = 1.0f;
  return mat;
}

std::vector<float> TransposeMatrix(const std::vector<float>& mat, int32_t n) {
  std::vector<float> out(mat.size());
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      out[static_cast<size_t>(c) * n + r] = mat[static_cast<size_t>(r) * n + c];
    }
  }
  return out;
}

void ExpectNonSymmetric(const std::vector<float>& mat, int32_t n) {
  if (n <= 1) return;
  float max_asym = 0.0f;
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = r + 1; c < n; ++c) {
      max_asym =
          std::max(max_asym, std::fabs(mat[static_cast<size_t>(r) * n + c] -
                                       mat[static_cast<size_t>(c) * n + r]));
    }
  }
  EXPECT_GT(max_asym, 1e-2f);
}

TEST(MoeHiddenRotationTest, SupportsBoundaries) {
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationSupports(96, 32));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationSupports(96, 8));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationSupports(96, 96));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationSupports(4096, 4096));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationSupports(4096, 1));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationSupports(4096 * 4096, 4096));

  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationSupports(0, 32));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationSupports(-96, 32));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationSupports(96, 0));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationSupports(96, -8));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationSupports(96, 7));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationSupports(4097, 4097));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationSupports(4097, 1));
}

TEST(MoeHiddenRotationTest, RejectsInvalidLaunchArguments) {
  auto d_hidden = AllocateCuda(96 * sizeof(float));
  auto d_q2 = AllocateCuda(32 * 32 * sizeof(float));
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(
                nullptr, kLiteRtNvidiaMoeHiddenFp32, 1, 96, 32,
                static_cast<const float*>(d_q2.get()), nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(
                d_hidden.get(), kLiteRtNvidiaMoeHiddenFp32, 1, 96, 32, nullptr,
                nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(
                d_hidden.get(), /*type=*/99, 1, 96, 32,
                static_cast<const float*>(d_q2.get()), nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(
                d_hidden.get(), kLiteRtNvidiaMoeHiddenFp32, /*rows=*/0, 96, 32,
                static_cast<const float*>(d_q2.get()), nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(
                d_hidden.get(), kLiteRtNvidiaMoeHiddenFp32, 1, 96, /*d=*/7,
                static_cast<const float*>(d_q2.get()), nullptr, nullptr),
            cudaErrorInvalidValue);
}

struct ShapeCase {
  int32_t rows;
  int32_t d;
  int32_t m;
};

// Rows 1, a verify step's and a prefill's; a block size of 1, of the whole
// row and an odd one; one block; the widest row rotated in one launch and the
// first that takes one launch per stage; a second stage of several chunks.
const std::vector<ShapeCase>& RotationCases() {
  static const std::vector<ShapeCase>* const cases =
      new std::vector<ShapeCase>({
          {1, 32, 3},
          {3, 32, 3},
          {8, 32, 3},
          {257, 32, 3},
          {1, 8, 12},
          {8, 8, 12},
          {257, 8, 12},
          {1, 96, 1},
          {257, 96, 1},
          {2, 128, 2},
          {130, 16, 8},
          {8, 1, 96},
          {3, 7, 5},
          {1, 33, 3},
          {2, 32, kLiteRtNvidiaMoeHiddenRotationFusedMaxDim / 32},
          {2, 32, kLiteRtNvidiaMoeHiddenRotationFusedMaxDim / 32 + 1},
          {2, 64, 256},  // multi-chunk stage 2
      });
  return *cases;
}

static_assert(ref::kHiddenRotationFusedMaxDim ==
              kLiteRtNvidiaMoeHiddenRotationFusedMaxDim);

// Whether the two stages of a row of the case run in one launch under `mode`
// (LiteRtNvidiaSetMoeHiddenRotationFusedForTest).
bool RotatesInOneLaunch(const ShapeCase& c, int32_t mode) {
  return mode != 0 && c.d * c.m <= kLiteRtNvidiaMoeHiddenRotationFusedMaxDim;
}

// Restores the environment's choice of the rotation kernels at scope exit.
struct RestoreRotationKernels {
  ~RestoreRotationKernels() {
    LiteRtNvidiaSetMoeHiddenRotationFusedForTest(-1);
    LiteRtNvidiaSetMoeHiddenRotationStagedForTest(-1);
  }
};

// A way of launching two stages: in a launch each, or in one launch with the
// one-output-a-thread kernel or with the staged kernel where it takes the
// shape.
struct KernelChoice {
  const char* label;
  int32_t fused;   // LiteRtNvidiaSetMoeHiddenRotationFusedForTest
  int32_t staged;  // LiteRtNvidiaSetMoeHiddenRotationStagedForTest
};

constexpr KernelChoice kKernelChoices[] = {
    {"staged", 1, 1},
    {"one_launch", 1, 0},
    {"per_stage", 0, 1},
};

void SetKernelChoice(const KernelChoice& choice) {
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(choice.fused);
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(choice.staged);
}

// The rotation of BF16 rows in double precision: what the BF16 kernels
// approximate.
std::vector<double> RotateDouble(const std::vector<uint16_t>& input,
                                 const ShapeCase& c, const float* q2,
                                 const float* q1) {
  const int32_t hidden_dim = c.d * c.m;
  std::vector<double> out(input.size());
  std::vector<double> mid(static_cast<size_t>(hidden_dim));
  for (int32_t r = 0; r < c.rows; ++r) {
    const size_t base = static_cast<size_t>(r) * hidden_dim;
    for (int32_t b = 0; b < c.m; ++b) {
      for (int32_t o = 0; o < c.d; ++o) {
        double acc = 0.0;
        for (int32_t i = 0; i < c.d; ++i) {
          acc += static_cast<double>(
                     ref::Bf16BitsToFloat(input[base + b * c.d + i])) *
                 static_cast<double>(q2[static_cast<size_t>(o) * c.d + i]);
        }
        mid[static_cast<size_t>(b) * c.d + o] = acc;
      }
    }
    for (int32_t p = 0; p < c.m; ++p) {
      for (int32_t j = 0; j < c.d; ++j) {
        double acc = 0.0;
        if (q1 == nullptr) {
          acc = mid[static_cast<size_t>(p) * c.d + j];
        } else {
          for (int32_t k = 0; k < c.m; ++k) {
            acc += static_cast<double>(q1[static_cast<size_t>(p) * c.m + k]) *
                   mid[static_cast<size_t>(k) * c.d + j];
          }
        }
        out[base + static_cast<size_t>(p) * c.d + j] = acc;
      }
    }
  }
  return out;
}

// The sum of squared errors and the largest error of BF16 values against
// `exact`, accumulated over calls.
struct ErrorSum {
  double squares = 0.0;
  double max = 0.0;
  size_t count = 0;

  void Add(const std::vector<uint16_t>& got, const std::vector<double>& exact) {
    for (size_t i = 0; i < got.size(); ++i) {
      const double error = std::fabs(
          static_cast<double>(ref::Bf16BitsToFloat(got[i])) - exact[i]);
      squares += error * error;
      max = std::max(max, error);
    }
    count += got.size();
  }

  double Rms() const {
    return count == 0 ? 0.0 : std::sqrt(squares / static_cast<double>(count));
  }
};

// Rotates `input` [rows, hidden_dim] on the device between two guard rows,
// which it expects untouched, and returns the rotated rows.
template <typename T>
std::vector<T> RotateOnDevice(const std::vector<T>& input, T guard,
                              int32_t type, const ShapeCase& c,
                              const float* d_q2, const float* d_q1) {
  const int32_t hidden_dim = c.d * c.m;
  const size_t total = static_cast<size_t>(c.rows + 2) * hidden_dim;
  std::vector<T> padded(total, guard);
  std::copy(input.begin(), input.end(), padded.begin() + hidden_dim);
  auto d_buf = UploadCuda(padded);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(
                static_cast<T*>(d_buf.get()) + hidden_dim, type, c.rows,
                hidden_dim, c.d, d_q2, d_q1, /*stream=*/nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<T> got(total);
  EXPECT_EQ(cudaMemcpy(got.data(), d_buf.get(), total * sizeof(T),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  size_t touched_guards = 0;
  for (int32_t i = 0; i < hidden_dim; ++i) {
    touched_guards += std::memcmp(&got[i], &guard, sizeof(T)) != 0;
    touched_guards +=
        std::memcmp(&got[static_cast<size_t>(c.rows + 1) * hidden_dim + i],
                    &guard, sizeof(T)) != 0;
  }
  EXPECT_EQ(touched_guards, 0u);
  return std::vector<T>(got.begin() + hidden_dim,
                        got.begin() + hidden_dim + input.size());
}

// Runs before any other launch, so a fresh process takes its first launch of
// a rotation kernel while a stream captures under cudaStreamCaptureModeGlobal:
// a launch that needed a host-side step the capture forbids would fail here.
// The captured graph copies a source into the hidden rows and rotates them in
// place, and every replay gives the bits of the host reference for what the
// source holds at that replay, so nothing of one replay reaches the next.
TEST(MoeHiddenRotationTest, CapturedLaunchesReplayBitExact) {
  const RestoreRotationKernels restore;
  // A decode step's rows, an odd shape, a row too wide for one launch, and
  // more rows than a staged launch has blocks.
  const std::vector<ShapeCase> cases = {
      {8, 32, 16},
      {3, 8, 12},
      {2, 32, kLiteRtNvidiaMoeHiddenRotationFusedMaxDim / 32 + 1},
      {4099, 8, 4},
  };
  constexpr int kReplays = 3;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (const ShapeCase& c : cases) {
    const int32_t hidden_dim = c.d * c.m;
    const size_t count = static_cast<size_t>(c.rows) * hidden_dim;
    const std::vector<float> q2 =
        MakeRandomFloats(static_cast<size_t>(c.d) * c.d, 610 + c.d + c.m);
    const std::vector<float> q1 =
        MakeRandomFloats(static_cast<size_t>(c.m) * c.m, 650 + c.d + c.m);
    auto d_q2 = UploadCuda(q2);
    auto d_q1 = UploadCuda(q1);
    for (int32_t type :
         {kLiteRtNvidiaMoeHiddenFp32, kLiteRtNvidiaMoeHiddenBf16}) {
      const bool fp32 = type == kLiteRtNvidiaMoeHiddenFp32;
      const size_t bytes = count * (fp32 ? sizeof(float) : sizeof(uint16_t));
      for (const KernelChoice& choice : kKernelChoices) {
        SCOPED_TRACE(testing::Message()
                     << "rows=" << c.rows << " d=" << c.d << " m=" << c.m
                     << " fp32=" << fp32 << " kernel=" << choice.label);
        SetKernelChoice(choice);
        auto d_source = AllocateCuda(bytes);
        auto d_hidden = AllocateCuda(bytes);
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                  cudaSuccess);
        const cudaError_t copy_status =
            cudaMemcpyAsync(d_hidden.get(), d_source.get(), bytes,
                            cudaMemcpyDeviceToDevice, stream);
        const cudaError_t launch_status = LiteRtNvidiaLaunchMoeHiddenRotation(
            d_hidden.get(), type, c.rows, hidden_dim, c.d,
            static_cast<const float*>(d_q2.get()),
            static_cast<const float*>(d_q1.get()), stream);
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        ASSERT_EQ(copy_status, cudaSuccess);
        ASSERT_EQ(launch_status, cudaSuccess);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        for (int replay = 0; replay < kReplays; ++replay) {
          const std::vector<float> values =
              MakeRandomFloats(count, 690 + c.rows + c.d + 7 * replay);
          if (fp32) {
            ASSERT_EQ(cudaMemcpy(d_source.get(), values.data(), bytes,
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            std::vector<float> got(count);
            ASSERT_EQ(cudaMemcpy(got.data(), d_hidden.get(), bytes,
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            std::vector<float> expected = values;
            ref::RotateHiddenFp32(expected.data(), c.rows, hidden_dim, c.d,
                                  q2.data(), q1.data());
            for (size_t i = 0; i < count; ++i) {
              ASSERT_EQ(FloatBits(got[i]), FloatBits(expected[i]))
                  << "replay=" << replay << " idx=" << i;
            }
          } else {
            std::vector<uint16_t> input(count);
            for (size_t i = 0; i < count; ++i) {
              input[i] = ref::FloatToBf16Bits(values[i]);
            }
            ASSERT_EQ(cudaMemcpy(d_source.get(), input.data(), bytes,
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            std::vector<uint16_t> got(count);
            ASSERT_EQ(cudaMemcpy(got.data(), d_hidden.get(), bytes,
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            std::vector<uint16_t> expected = input;
            ref::RotateHiddenBf16AsLaunched(expected.data(), c.rows, hidden_dim,
                                            c.d, q2.data(), q1.data(),
                                            choice.fused != 0);
            for (size_t i = 0; i < count; ++i) {
              ASSERT_EQ(got[i], expected[i])
                  << "replay=" << replay << " idx=" << i;
            }
          }
        }
        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      }
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// One launch and one launch per stage both give an FP32 row the bits of the
// host reference, hence each other's.
TEST(MoeHiddenRotationTest, Fp32BitExactMatchesReferenceAndPreservesGuards) {
  const RestoreRotationKernels restore;
  const float kGuardVal = BitsToFloat(0x3f812345u);

  for (const ShapeCase& c : RotationCases()) {
    const int32_t hidden_dim = c.d * c.m;
    const std::vector<float> q2 =
        MakeRandomFloats(static_cast<size_t>(c.d) * c.d, 10 + c.d + c.m);
    const std::vector<float> q1 =
        MakeRandomFloats(static_cast<size_t>(c.m) * c.m, 50 + c.d + c.m);
    ExpectNonSymmetric(q2, c.d);
    ExpectNonSymmetric(q1, c.m);
    const std::vector<float> input = MakeRandomFloats(
        static_cast<size_t>(c.rows) * hidden_dim, 90 + c.rows + c.d);

    auto d_q2 = UploadCuda(q2);
    auto d_q1 = UploadCuda(q1);

    for (bool with_q1 : {false, true}) {
      std::vector<float> expected = input;
      ref::RotateHiddenFp32(expected.data(), c.rows, hidden_dim, c.d, q2.data(),
                            with_q1 ? q1.data() : nullptr);
      for (int32_t mode : {0, 1}) {
        SCOPED_TRACE(testing::Message()
                     << "rows=" << c.rows << " d=" << c.d << " m=" << c.m
                     << " with_q1=" << with_q1 << " mode=" << mode);
        LiteRtNvidiaSetMoeHiddenRotationFusedForTest(mode);
        const std::vector<float> got = RotateOnDevice(
            input, kGuardVal, kLiteRtNvidiaMoeHiddenFp32, c,
            static_cast<const float*>(d_q2.get()),
            with_q1 ? static_cast<const float*>(d_q1.get()) : nullptr);
        ASSERT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
          ASSERT_EQ(FloatBits(got[i]), FloatBits(expected[i])) << "idx=" << i;
        }
      }
      // Control: transposing q2 (or q1 when m > 1) must produce a different
      // reference output so transpose bugs cannot hide behind symmetry.
      if (c.d > 1) {
        const std::vector<float> q2_t = TransposeMatrix(q2, c.d);
        std::vector<float> expected_q2_t = input;
        ref::RotateHiddenFp32(expected_q2_t.data(), c.rows, hidden_dim, c.d,
                              q2_t.data(), with_q1 ? q1.data() : nullptr);
        EXPECT_NE(expected, expected_q2_t);
      }
      if (with_q1 && c.m > 1) {
        const std::vector<float> q1_t = TransposeMatrix(q1, c.m);
        std::vector<float> expected_q1_t = input;
        ref::RotateHiddenFp32(expected_q1_t.data(), c.rows, hidden_dim, c.d,
                              q2.data(), q1_t.data());
        EXPECT_NE(expected, expected_q1_t);
      }
    }
  }
}

// A BF16 row whose two stages run in one launch has the bits of
// RotateHiddenBf16Fused (one rounding); with one launch per stage, those of
// RotateHiddenBf16 (a rounding per stage). The two differ wherever two stages
// run, which is what tells here that a row up to
// kLiteRtNvidiaMoeHiddenRotationFusedMaxDim took the one launch and a wider
// one did not. One stage has the same bits either way.
TEST(MoeHiddenRotationTest, Bf16BitExactMatchesReferenceAndPreservesGuards) {
  const RestoreRotationKernels restore;
  constexpr uint16_t kGuardBits = 0x5a3cu;
  ErrorSum one_launch_error;
  ErrorSum per_stage_error;

  for (const ShapeCase& c : RotationCases()) {
    const int32_t hidden_dim = c.d * c.m;
    const std::vector<float> q2 =
        MakeRandomFloats(static_cast<size_t>(c.d) * c.d, 210 + c.d + c.m);
    const std::vector<float> q1 =
        MakeRandomFloats(static_cast<size_t>(c.m) * c.m, 250 + c.d + c.m);
    ExpectNonSymmetric(q2, c.d);
    ExpectNonSymmetric(q1, c.m);
    const std::vector<float> input_f = MakeRandomFloats(
        static_cast<size_t>(c.rows) * hidden_dim, 290 + c.rows + c.d);
    std::vector<uint16_t> input_bf16(input_f.size());
    for (size_t i = 0; i < input_f.size(); ++i) {
      input_bf16[i] = ref::FloatToBf16Bits(input_f[i]);
    }

    auto d_q2 = UploadCuda(q2);
    auto d_q1 = UploadCuda(q1);

    for (bool with_q1 : {false, true}) {
      const float* host_q1 = with_q1 ? q1.data() : nullptr;
      std::vector<uint16_t> per_stage = input_bf16;
      ref::RotateHiddenBf16(per_stage.data(), c.rows, hidden_dim, c.d,
                            q2.data(), host_q1);
      std::vector<uint16_t> one_launch = input_bf16;
      ref::RotateHiddenBf16Fused(one_launch.data(), c.rows, hidden_dim, c.d,
                                 q2.data(), host_q1);
      if (with_q1) {
        // Otherwise the bits below could not tell the kernels apart.
        EXPECT_NE(one_launch, per_stage)
            << "rows=" << c.rows << " d=" << c.d << " m=" << c.m;
      } else {
        EXPECT_EQ(one_launch, per_stage)
            << "rows=" << c.rows << " d=" << c.d << " m=" << c.m;
      }
      const std::vector<double> exact =
          RotateDouble(input_bf16, c, q2.data(), host_q1);

      for (int32_t mode : {0, 1}) {
        SCOPED_TRACE(testing::Message()
                     << "rows=" << c.rows << " d=" << c.d << " m=" << c.m
                     << " with_q1=" << with_q1 << " mode=" << mode);
        LiteRtNvidiaSetMoeHiddenRotationFusedForTest(mode);
        const std::vector<uint16_t> got = RotateOnDevice(
            input_bf16, kGuardBits, kLiteRtNvidiaMoeHiddenBf16, c,
            static_cast<const float*>(d_q2.get()),
            with_q1 ? static_cast<const float*>(d_q1.get()) : nullptr);
        // The reference the plugin tests pick their expectation with.
        std::vector<uint16_t> expected = input_bf16;
        ref::RotateHiddenBf16AsLaunched(expected.data(), c.rows, hidden_dim,
                                        c.d, q2.data(), host_q1, mode != 0);
        EXPECT_EQ(expected, with_q1 && RotatesInOneLaunch(c, mode) ? one_launch
                                                                   : per_stage);
        ASSERT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
          ASSERT_EQ(got[i], expected[i]) << "idx=" << i;
        }
        // The rows both ways of launching can rotate, two stages each.
        if (with_q1 && RotatesInOneLaunch(c, 1)) {
          (mode != 0 ? one_launch_error : per_stage_error).Add(got, exact);
        }
      }
      if (c.d > 1) {
        const std::vector<float> q2_t = TransposeMatrix(q2, c.d);
        std::vector<uint16_t> expected_q2_t = input_bf16;
        ref::RotateHiddenBf16(expected_q2_t.data(), c.rows, hidden_dim, c.d,
                              q2_t.data(), host_q1);
        EXPECT_NE(per_stage, expected_q2_t);
      }
      if (with_q1 && c.m > 1) {
        const std::vector<float> q1_t = TransposeMatrix(q1, c.m);
        std::vector<uint16_t> expected_q1_t = input_bf16;
        ref::RotateHiddenBf16(expected_q1_t.data(), c.rows, hidden_dim, c.d,
                              q2.data(), q1_t.data());
        EXPECT_NE(per_stage, expected_q1_t);
      }
    }
  }

  // Rounding once is not less accurate than rounding after each stage.
  ASSERT_GT(one_launch_error.count, 0u);
  ASSERT_EQ(one_launch_error.count, per_stage_error.count);
  RecordProperty("one_launch_rms", std::to_string(one_launch_error.Rms()));
  RecordProperty("per_stage_rms", std::to_string(per_stage_error.Rms()));
  RecordProperty("one_launch_max", std::to_string(one_launch_error.max));
  RecordProperty("per_stage_max", std::to_string(per_stage_error.max));
  EXPECT_LE(one_launch_error.Rms(), per_stage_error.Rms());
  EXPECT_LE(one_launch_error.max, per_stage_error.max);
}

// Without the test override the environment decides: one launch unless
// LITERT_NVIDIA_MOE_ROTATION_FUSED is 0. LiteRtNvidiaMoeHiddenRotationFused
// tells which.
TEST(MoeHiddenRotationTest, RotatesInOneLaunchByDefault) {
  const RestoreRotationKernels restore;
  const ShapeCase c = {3, 16, 8};
  const int32_t hidden_dim = c.d * c.m;
  const std::vector<float> q2 = MakeRandomFloats(c.d * c.d, 31);
  const std::vector<float> q1 = MakeRandomFloats(c.m * c.m, 32);
  const std::vector<float> input_f = MakeRandomFloats(c.rows * hidden_dim, 33);
  std::vector<uint16_t> input(input_f.size());
  for (size_t i = 0; i < input_f.size(); ++i) {
    input[i] = ref::FloatToBf16Bits(input_f[i]);
  }
  auto d_q2 = UploadCuda(q2);
  auto d_q1 = UploadCuda(q1);

  const char* value = std::getenv("LITERT_NVIDIA_MOE_ROTATION_FUSED");
  const bool one_launch = value == nullptr || std::strcmp(value, "0") != 0;
  std::vector<uint16_t> expected = input;
  if (one_launch) {
    ref::RotateHiddenBf16Fused(expected.data(), c.rows, hidden_dim, c.d,
                               q2.data(), q1.data());
  } else {
    ref::RotateHiddenBf16(expected.data(), c.rows, hidden_dim, c.d, q2.data(),
                          q1.data());
  }
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(0);
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationFused());
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(1);
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationFused());
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(-1);
  EXPECT_EQ(LiteRtNvidiaMoeHiddenRotationFused(), one_launch);
  EXPECT_EQ(RotateOnDevice(input, uint16_t{0x5a3c}, kLiteRtNvidiaMoeHiddenBf16,
                           c, static_cast<const float*>(d_q2.get()),
                           static_cast<const float*>(d_q1.get())),
            expected);
}

// The rotated-linear prologue kernel without quantization is the rotation out
// of place in one launch, which the input-rotation plugin uses: its BF16
// output has the bits of RotateHiddenBf16Fused (FP32 between the stages, one
// rounding), for one stage and for two, and it leaves its input as it was.
TEST(MoeHiddenRotationTest, PrologueKernelRotatesOutOfPlaceWithOneRounding) {
  const std::vector<ShapeCase> cases = {
      {1, 32, 4},   {4, 32, 4},   {130, 32, 4}, {1, 16, 8},   {4, 16, 32},
      {4, 64, 1},   {3, 8, 12},   {2, 7, 5},    {2, 1, 24},   {2, 33, 3},
      {2, 256, 32}, {2, 32, 256}, {2, 32, 176}, {2, 32, 177},
  };
  constexpr uint16_t kGuardBits = 0x5a3cu;
  for (const ShapeCase& c : cases) {
    const int32_t dim = c.d * c.m;
    const std::vector<float> q2 =
        MakeRandomFloats(static_cast<size_t>(c.d) * c.d, 410 + c.d + c.m);
    const std::vector<float> q1 =
        MakeRandomFloats(static_cast<size_t>(c.m) * c.m, 450 + c.d + c.m);
    const std::vector<float> input_f =
        MakeRandomFloats(static_cast<size_t>(c.rows) * dim, 490 + c.rows + c.d);
    std::vector<uint16_t> input(input_f.size());
    for (size_t i = 0; i < input_f.size(); ++i) {
      input[i] = ref::FloatToBf16Bits(input_f[i]);
    }
    auto d_q2 = UploadCuda(q2);
    auto d_q1 = UploadCuda(q1);
    auto d_in = UploadCuda(input);
    for (bool two_stage : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "rows=" << c.rows << " d=" << c.d << " m=" << c.m
                   << " two_stage=" << two_stage);
      const LiteRtNvidiaRotatedLinearPrologueShape shape = {
          c.rows,
          dim,
          c.d,
          two_stage ? 1 : 0,
          kLiteRtNvidiaRotatedLinearQuantNone,
          kLiteRtNvidiaRotatedLinearEmitDequantized};
      ASSERT_TRUE(LiteRtNvidiaRotatedLinearPrologueSupports(&shape));
      // The output starts at an allocation, as a plugin's does, with a guard
      // row after it.
      const size_t total = static_cast<size_t>(c.rows + 1) * dim;
      auto d_out = UploadCuda(std::vector<uint16_t>(total, kGuardBits));
      ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                    &shape, d_in.get(), static_cast<const float*>(d_q2.get()),
                    two_stage ? static_cast<const float*>(d_q1.get()) : nullptr,
                    d_out.get(), /*row_scale=*/nullptr, /*row_sum=*/nullptr,
                    /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> got(total);
      ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), total * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      std::vector<uint16_t> source(input.size());
      ASSERT_EQ(
          cudaMemcpy(source.data(), d_in.get(),
                     source.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_EQ(source, input);

      std::vector<uint16_t> expected = input;
      ref::RotateHiddenBf16Fused(expected.data(), c.rows, dim, c.d, q2.data(),
                                 two_stage ? q1.data() : nullptr);
      if (two_stage) {
        // A rounding between the stages would show.
        std::vector<uint16_t> per_stage = input;
        ref::RotateHiddenBf16(per_stage.data(), c.rows, dim, c.d, q2.data(),
                              q1.data());
        EXPECT_NE(expected, per_stage);
      }
      size_t mismatches = 0;
      size_t first = 0;
      for (size_t i = 0; i < expected.size(); ++i) {
        if (got[i] != expected[i] && mismatches++ == 0) first = i;
      }
      EXPECT_EQ(mismatches, 0u)
          << "of " << expected.size() << ", first at " << first;
      size_t touched_guards = 0;
      for (int32_t i = 0; i < dim; ++i) {
        touched_guards +=
            got[static_cast<size_t>(c.rows) * dim + i] != kGuardBits;
      }
      EXPECT_EQ(touched_guards, 0u);
    }
  }
}

TEST(MoeHiddenRotationTest, Int4MoeHooksDecodeVerifyAndPrefill) {
  constexpr int32_t kExperts = 4;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kModelDim = 64;
  constexpr int32_t kHiddenDim = 128;
  constexpr int32_t kD = 32;
  constexpr int32_t kM = 4;

  std::mt19937 rng(4242);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.05f, 0.25f);

  const int32_t gate_rows = kHiddenDim * kExperts;
  const int32_t down_rows = kModelDim * kExperts;
  const int32_t model_blocks = kModelDim / 32;
  const int32_t hidden_blocks = kHiddenDim / 32;

  std::vector<uint8_t> gate_w(static_cast<size_t>(gate_rows) * kModelDim / 2);
  std::vector<uint8_t> up_w(static_cast<size_t>(gate_rows) * kModelDim / 2);
  std::vector<uint8_t> down_w(static_cast<size_t>(down_rows) * kHiddenDim / 2);
  for (uint8_t& b : gate_w) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : up_w) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : down_w) b = static_cast<uint8_t>(byte_dist(rng));

  // Use exact FP16-representable scales so GPU FP16 and host FP32 match.
  auto make_scales = [&](size_t count) {
    std::vector<uint16_t> half(count);
    std::vector<float> fp32(count);
    for (size_t i = 0; i < count; ++i) {
      half[i] = ref::FloatToHalfBits(scale_dist(rng));
      fp32[i] = ref::HalfBitsToFloat(half[i]);
    }
    return std::make_pair(std::move(half), std::move(fp32));
  };
  auto [gate_s16, gate_s32] =
      make_scales(static_cast<size_t>(gate_rows) * model_blocks);
  auto [up_s16, up_s32] =
      make_scales(static_cast<size_t>(gate_rows) * model_blocks);
  auto [down_s16, down_s32] =
      make_scales(static_cast<size_t>(down_rows) * hidden_blocks);

  std::vector<float> per_expert_scale = {1.0f, 0.75f, 1.25f, 0.5f};

  auto d_gate = UploadCuda(gate_w);
  auto d_up = UploadCuda(up_w);
  auto d_down = UploadCuda(down_w);
  auto d_gate_s = UploadCuda(gate_s16);
  auto d_up_s = UploadCuda(up_s16);
  auto d_down_s = UploadCuda(down_s16);
  auto d_pes = UploadCuda(per_expert_scale);

  const std::vector<float> id_q2 = MakeIdentity(kD);
  const std::vector<float> id_q1 = MakeIdentity(kM);
  const std::vector<float> rot_q2 = MakeOrthogonal(kD, 701);
  const std::vector<float> rot_q1 = MakeOrthogonal(kM, 702);
  ExpectNonSymmetric(rot_q2, kD);
  ExpectNonSymmetric(rot_q1, kM);
  const std::vector<float> rot_q2_t = TransposeMatrix(rot_q2, kD);
  const std::vector<float> rot_q1_t = TransposeMatrix(rot_q1, kM);
  auto d_id_q2 = UploadCuda(id_q2);
  auto d_id_q1 = UploadCuda(id_q1);
  auto d_rot_q2 = UploadCuda(rot_q2);
  auto d_rot_q1 = UploadCuda(rot_q1);

  // Invalid arena rotation configs are rejected before launch.
  {
    const LiteRtNvidiaMoeShape shape = {1,
                                        kTopK,
                                        kExperts,
                                        kModelDim,
                                        kHiddenDim,
                                        /*gate=*/1,
                                        /*unique_rows=*/0};
    auto d_act = AllocateCuda(kModelDim * sizeof(uint16_t));
    auto d_idx = AllocateCuda(kTopK * sizeof(int32_t));
    auto d_w = AllocateCuda(kTopK * sizeof(float));
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_out = AllocateCuda(kModelDim * sizeof(uint16_t));
    LiteRtNvidiaMoeArena bad = {static_cast<const uint8_t*>(d_gate.get()),
                                static_cast<const uint8_t*>(d_up.get()),
                                static_cast<const uint8_t*>(d_down.get()),
                                d_gate_s.get(),
                                d_up_s.get(),
                                d_down_s.get()};
    bad.hidden_rot_q1 = static_cast<const float*>(d_id_q1.get());
    EXPECT_EQ(
        LiteRtNvidiaLaunchMoeInt4Block(&shape, &bad, d_act.get(),
                                       static_cast<const int32_t*>(d_idx.get()),
                                       static_cast<const float*>(d_w.get()),
                                       static_cast<const float*>(d_pes.get()),
                                       d_ws.get(), d_out.get(), nullptr),
        cudaErrorInvalidValue);
    bad.hidden_rot_q2 = static_cast<const float*>(d_id_q2.get());
    bad.hidden_rot_d = 7;  // does not divide 128
    EXPECT_EQ(
        LiteRtNvidiaLaunchMoeInt4Block(&shape, &bad, d_act.get(),
                                       static_cast<const int32_t*>(d_idx.get()),
                                       static_cast<const float*>(d_w.get()),
                                       static_cast<const float*>(d_pes.get()),
                                       d_ws.get(), d_out.get(), nullptr),
        cudaErrorInvalidValue);
  }

  struct RunConfig {
    int32_t rows;
    int32_t unique_rows;
  };
  const std::vector<RunConfig> configs = {
      {1, 0},    // decode FP32
      {4, 0},    // verify FP32 (plain scales; compact+group_rows tested below)
      {128, 0},  // prefill BF16 padded
      {128, 1},  // prefill BF16 unique_rows
  };

  for (const RunConfig& cfg : configs) {
    const LiteRtNvidiaMoeShape shape = {cfg.rows,       kTopK,      kExperts,
                                        kModelDim,      kHiddenDim, /*gate=*/1,
                                        cfg.unique_rows};
    ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));

    const std::vector<float> act_f = MakeRandomFloats(
        static_cast<size_t>(cfg.rows) * kModelDim, 800 + cfg.rows, -0.5f, 0.5f);
    std::vector<uint16_t> act_bf16(act_f.size());
    std::vector<float> act_rounded(act_f.size());
    for (size_t i = 0; i < act_f.size(); ++i) {
      act_bf16[i] = ref::FloatToBf16Bits(act_f[i]);
      act_rounded[i] = ref::Bf16BitsToFloat(act_bf16[i]);
    }
    std::vector<int32_t> top_idx(static_cast<size_t>(cfg.rows) * kTopK);
    std::vector<float> top_w(static_cast<size_t>(cfg.rows) * kTopK);
    for (int32_t r = 0; r < cfg.rows; ++r) {
      top_idx[r * kTopK + 0] = r % kExperts;
      top_idx[r * kTopK + 1] = (r + 2) % kExperts;
      top_w[r * kTopK + 0] = 0.65f;
      top_w[r * kTopK + 1] = 0.35f;
    }

    auto d_act = UploadCuda(act_bf16);
    auto d_idx = UploadCuda(top_idx);
    auto d_w = UploadCuda(top_w);
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_out_base =
        AllocateCuda(static_cast<size_t>(cfg.rows) * kModelDim * 2);
    auto d_out_id = AllocateCuda(static_cast<size_t>(cfg.rows) * kModelDim * 2);
    auto d_out_rot =
        AllocateCuda(static_cast<size_t>(cfg.rows) * kModelDim * 2);

    LiteRtNvidiaMoeArena base_arena = {
        static_cast<const uint8_t*>(d_gate.get()),
        static_cast<const uint8_t*>(d_up.get()),
        static_cast<const uint8_t*>(d_down.get()),
        d_gate_s.get(),
        d_up_s.get(),
        d_down_s.get()};
    ASSERT_EQ(
        LiteRtNvidiaLaunchMoeInt4Block(&shape, &base_arena, d_act.get(),
                                       static_cast<const int32_t*>(d_idx.get()),
                                       static_cast<const float*>(d_w.get()),
                                       static_cast<const float*>(d_pes.get()),
                                       d_ws.get(), d_out_base.get(), nullptr),
        cudaSuccess);

    // Identity rotation must match unrotated bit-for-bit.
    LiteRtNvidiaMoeArena id_arena = base_arena;
    id_arena.hidden_rot_q2 = static_cast<const float*>(d_id_q2.get());
    id_arena.hidden_rot_q1 = static_cast<const float*>(d_id_q1.get());
    id_arena.hidden_rot_d = kD;
    ASSERT_EQ(
        LiteRtNvidiaLaunchMoeInt4Block(&shape, &id_arena, d_act.get(),
                                       static_cast<const int32_t*>(d_idx.get()),
                                       static_cast<const float*>(d_w.get()),
                                       static_cast<const float*>(d_pes.get()),
                                       d_ws.get(), d_out_id.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> out_base(static_cast<size_t>(cfg.rows) * kModelDim);
    std::vector<uint16_t> out_id(out_base.size());
    ASSERT_EQ(
        cudaMemcpy(out_base.data(), d_out_base.get(),
                   out_base.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(out_id.data(), d_out_id.get(),
                   out_id.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(out_id, out_base)
        << "rows=" << cfg.rows << " unique_rows=" << cfg.unique_rows;

    // Orthogonal rotation (both q2-only and q2+q1) vs host reference.
    for (bool with_q1 : {false, true}) {
      LiteRtNvidiaMoeArena rot_arena = base_arena;
      rot_arena.hidden_rot_q2 = static_cast<const float*>(d_rot_q2.get());
      rot_arena.hidden_rot_q1 =
          with_q1 ? static_cast<const float*>(d_rot_q1.get()) : nullptr;
      rot_arena.hidden_rot_d = kD;
      ASSERT_EQ(LiteRtNvidiaLaunchMoeInt4Block(
                    &shape, &rot_arena, d_act.get(),
                    static_cast<const int32_t*>(d_idx.get()),
                    static_cast<const float*>(d_w.get()),
                    static_cast<const float*>(d_pes.get()), d_ws.get(),
                    d_out_rot.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> out_rot(out_base.size());
      ASSERT_EQ(
          cudaMemcpy(out_rot.data(), d_out_rot.get(),
                     out_rot.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          cudaSuccess);

      ref::MoeRefParams rp;
      rp.rows = cfg.rows;
      rp.top_k = kTopK;
      rp.experts = kExperts;
      rp.model_dim = kModelDim;
      rp.hidden_dim = kHiddenDim;
      rp.gate_mode = 1;
      rp.weight_encoding = ref::WeightEncoding::kInt4;
      rp.gate_scale_cols = model_blocks;
      rp.up_scale_cols = model_blocks;
      rp.down_scale_cols = hidden_blocks;
      rp.hidden_rot_d = kD;
      rp.hidden_rot_q2 = rot_q2.data();
      rp.hidden_rot_q1 = with_q1 ? rot_q1.data() : nullptr;

      const std::vector<float> expected = ref::EvalMoeOp(
          rp, act_rounded, top_idx, top_w, gate_w.data(), gate_s32.data(),
          up_w.data(), up_s32.data(), down_w.data(), down_s32.data(),
          per_expert_scale.data());
      float max_abs = 0.0f;
      for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
      const float tol = std::max(0.05f, 0.05f * max_abs);
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(ref::Bf16BitsToFloat(out_rot[i]), expected[i], tol)
            << "rows=" << cfg.rows << " unique_rows=" << cfg.unique_rows
            << " with_q1=" << with_q1 << " idx=" << i;
      }
      // Control: transposed q2 (and q1) must yield a meaningfully different
      // MoE output than the GPU output.
      ref::MoeRefParams rp_q2_t = rp;
      rp_q2_t.hidden_rot_q2 = rot_q2_t.data();
      const std::vector<float> expected_q2_t = ref::EvalMoeOp(
          rp_q2_t, act_rounded, top_idx, top_w, gate_w.data(), gate_s32.data(),
          up_w.data(), up_s32.data(), down_w.data(), down_s32.data(),
          per_expert_scale.data());
      float max_diff_q2 = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        max_diff_q2 = std::max(
            max_diff_q2,
            std::fabs(ref::Bf16BitsToFloat(out_rot[i]) - expected_q2_t[i]));
      }
      EXPECT_GT(max_diff_q2, tol);
      if (with_q1) {
        ref::MoeRefParams rp_q1_t = rp;
        rp_q1_t.hidden_rot_q1 = rot_q1_t.data();
        const std::vector<float> expected_q1_t = ref::EvalMoeOp(
            rp_q1_t, act_rounded, top_idx, top_w, gate_w.data(),
            gate_s32.data(), up_w.data(), up_s32.data(), down_w.data(),
            down_s32.data(), per_expert_scale.data());
        float max_diff_q1 = 0.0f;
        for (size_t i = 0; i < expected.size(); ++i) {
          max_diff_q1 = std::max(
              max_diff_q1,
              std::fabs(ref::Bf16BitsToFloat(out_rot[i]) - expected_q1_t[i]));
        }
        EXPECT_GT(max_diff_q1, tol);
      }
    }
  }

  // Exercise GroupsRows guard directly: compact_scales = 1 and group_rows = 1
  // at rows = 4 must bypass the grouped MMA path so rotation is applied.
  {
    auto compact_piece = [](const std::vector<float>& fp32, int32_t rows_p,
                            int32_t blocks_p) {
      std::vector<uint8_t> fracs(static_cast<size_t>(rows_p) * blocks_p);
      std::vector<uint16_t> maxima(static_cast<size_t>(rows_p));
      for (int32_t r = 0; r < rows_p; ++r) {
        LiteRtNvidiaCompactScaleRow(
            fp32.data() + static_cast<size_t>(r) * blocks_p, blocks_p,
            fracs.data() + static_cast<size_t>(r) * blocks_p, &maxima[r]);
      }
      return std::make_pair(std::move(fracs), std::move(maxima));
    };
    auto [g_frac, g_max] = compact_piece(gate_s32, gate_rows, model_blocks);
    auto [u_frac, u_max] = compact_piece(up_s32, gate_rows, model_blocks);
    auto [d_frac, d_max] = compact_piece(down_s32, down_rows, hidden_blocks);
    auto d_g_frac = UploadCuda(g_frac);
    auto d_u_frac = UploadCuda(u_frac);
    auto d_d_frac = UploadCuda(d_frac);
    auto d_g_max = UploadCuda(g_max);
    auto d_u_max = UploadCuda(u_max);
    auto d_d_max = UploadCuda(d_max);

    constexpr int32_t kVerifyRows = 4;
    const LiteRtNvidiaMoeShape shape = {
        kVerifyRows,      kTopK, kExperts, kModelDim, kHiddenDim, /*gate=*/1,
        /*unique_rows=*/0};
    ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));
    const std::vector<float> act_f =
        MakeRandomFloats(kVerifyRows * kModelDim, 955, -0.5f, 0.5f);
    std::vector<uint16_t> act_bf16(act_f.size());
    std::vector<float> act_rounded(act_f.size());
    for (size_t i = 0; i < act_f.size(); ++i) {
      act_bf16[i] = ref::FloatToBf16Bits(act_f[i]);
      act_rounded[i] = ref::Bf16BitsToFloat(act_bf16[i]);
    }
    std::vector<int32_t> top_idx(kVerifyRows * kTopK);
    std::vector<float> top_w(kVerifyRows * kTopK);
    for (int32_t r = 0; r < kVerifyRows; ++r) {
      top_idx[r * kTopK + 0] = r % kExperts;
      top_idx[r * kTopK + 1] = (r + 1) % kExperts;
      top_w[r * kTopK + 0] = 0.6f;
      top_w[r * kTopK + 1] = 0.4f;
    }
    auto d_act = UploadCuda(act_bf16);
    auto d_idx = UploadCuda(top_idx);
    auto d_w = UploadCuda(top_w);
    auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
    auto d_out = AllocateCuda(kVerifyRows * kModelDim * sizeof(uint16_t));

    LiteRtNvidiaMoeArena compact_arena = {};
    compact_arena.gate = static_cast<const uint8_t*>(d_gate.get());
    compact_arena.up = static_cast<const uint8_t*>(d_up.get());
    compact_arena.down = static_cast<const uint8_t*>(d_down.get());
    compact_arena.gate_scales = d_g_frac.get();
    compact_arena.up_scales = d_u_frac.get();
    compact_arena.down_scales = d_d_frac.get();
    compact_arena.gate_scale_max = d_g_max.get();
    compact_arena.up_scale_max = d_u_max.get();
    compact_arena.down_scale_max = d_d_max.get();
    compact_arena.compact_scales = 1;
    compact_arena.group_rows = 1;
    compact_arena.hidden_rot_q2 = static_cast<const float*>(d_rot_q2.get());
    compact_arena.hidden_rot_q1 = static_cast<const float*>(d_rot_q1.get());
    compact_arena.hidden_rot_d = kD;
    ASSERT_EQ(
        LiteRtNvidiaLaunchMoeInt4Block(&shape, &compact_arena, d_act.get(),
                                       static_cast<const int32_t*>(d_idx.get()),
                                       static_cast<const float*>(d_w.get()),
                                       static_cast<const float*>(d_pes.get()),
                                       d_ws.get(), d_out.get(), nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> out(kVerifyRows * kModelDim);
    ASSERT_EQ(cudaMemcpy(out.data(), d_out.get(), out.size() * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    ref::MoeRefParams rp;
    rp.rows = kVerifyRows;
    rp.top_k = kTopK;
    rp.experts = kExperts;
    rp.model_dim = kModelDim;
    rp.hidden_dim = kHiddenDim;
    rp.gate_mode = 1;
    rp.weight_encoding = ref::WeightEncoding::kInt4;
    rp.gate_scale_cols = model_blocks;
    rp.up_scale_cols = model_blocks;
    rp.down_scale_cols = hidden_blocks;
    rp.hidden_rot_d = kD;
    rp.hidden_rot_q2 = rot_q2.data();
    rp.hidden_rot_q1 = rot_q1.data();
    const std::vector<float> expected =
        ref::EvalMoeOp(rp, act_rounded, top_idx, top_w, gate_w.data(),
                       gate_s32.data(), up_w.data(), up_s32.data(),
                       down_w.data(), down_s32.data(), per_expert_scale.data());
    ref::MoeRefParams rp_unrot = rp;
    rp_unrot.hidden_rot_d = 0;
    rp_unrot.hidden_rot_q2 = nullptr;
    rp_unrot.hidden_rot_q1 = nullptr;
    const std::vector<float> unrot =
        ref::EvalMoeOp(rp_unrot, act_rounded, top_idx, top_w, gate_w.data(),
                       gate_s32.data(), up_w.data(), up_s32.data(),
                       down_w.data(), down_s32.data(), per_expert_scale.data());
    float max_abs = 0.0f;
    for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
    const float tol = std::max(0.05f, 0.05f * max_abs);
    float max_diff_unrot = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
      const float v = ref::Bf16BitsToFloat(out[i]);
      EXPECT_NEAR(v, expected[i], tol) << "idx=" << i;
      max_diff_unrot = std::max(max_diff_unrot, std::fabs(v - unrot[i]));
    }
    EXPECT_GT(max_diff_unrot, tol);
  }
}

// Without the test override the environment decides which kernel the one
// launch takes: the staged one unless LITERT_NVIDIA_MOE_ROTATION_STAGED is 0.
TEST(MoeHiddenRotationTest, TakesTheStagedKernelByDefault) {
  const RestoreRotationKernels restore;
  const char* value = std::getenv("LITERT_NVIDIA_MOE_ROTATION_STAGED");
  const bool staged = value == nullptr || std::strcmp(value, "0") != 0;
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(0);
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationStaged());
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(1);
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationStaged());
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(-1);
  EXPECT_EQ(LiteRtNvidiaMoeHiddenRotationStaged(), staged);
}

// A shape of the staged kernel and what it keeps in shared memory
// (LiteRtNvidiaMoeHiddenRotationStagedPlan).
struct StagedCase {
  int32_t d;
  int32_t m;
  int32_t plan;
};

constexpr int32_t kStagedAll = kLiteRtNvidiaMoeHiddenRotationStagedRows |
                               kLiteRtNvidiaMoeHiddenRotationStagedQ2 |
                               kLiteRtNvidiaMoeHiddenRotationStagedQ1;

// Shapes with everything staged, with q1 and then q2 too read from global
// memory, the smallest blocks, and shapes the kernel does not take: a block
// size or count that is no multiple of 4, and rows whose padded copies
// exceed its shared memory.
const std::vector<StagedCase>& StagedCases() {
  static const std::vector<StagedCase>* const cases =
      new std::vector<StagedCase>({
          {32, 16, kStagedAll},
          {16, 32, kStagedAll},
          {64, 32, kStagedAll},
          {64, 8, kStagedAll},
          {8, 12, kStagedAll},
          {4, 4, kStagedAll},
          {16, 128,
           kLiteRtNvidiaMoeHiddenRotationStagedRows |
               kLiteRtNvidiaMoeHiddenRotationStagedQ2},
          {64, 64, kLiteRtNvidiaMoeHiddenRotationStagedRows},
          {32, 156, kLiteRtNvidiaMoeHiddenRotationStagedRows},
          {32, 3, 0},
          {6, 8, 0},
          {32, 160, 0},
          {32, kLiteRtNvidiaMoeHiddenRotationFusedMaxDim / 32, 0},
      });
  return *cases;
}

TEST(MoeHiddenRotationTest, StagedPlanFollowsTheShape) {
  for (const StagedCase& c : StagedCases()) {
    EXPECT_EQ(LiteRtNvidiaMoeHiddenRotationStagedPlan(c.d * c.m, c.d), c.plan)
        << "d=" << c.d << " m=" << c.m;
  }
  // No shape, and a row that takes a launch per stage.
  EXPECT_EQ(LiteRtNvidiaMoeHiddenRotationStagedPlan(0, 32), 0);
  EXPECT_EQ(LiteRtNvidiaMoeHiddenRotationStagedPlan(512, 0), 0);
  EXPECT_EQ(LiteRtNvidiaMoeHiddenRotationStagedPlan(500, 32), 0);
  EXPECT_EQ(LiteRtNvidiaMoeHiddenRotationStagedPlan(
                kLiteRtNvidiaMoeHiddenRotationFusedMaxDim + 32, 32),
            0);
}

// Whether two vectors hold the same bytes.
template <typename T>
bool SameBits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// The staged kernel gives rows the bits of the one-output-a-thread kernel,
// FP32 and BF16: one row, a decode step's, a row more, rows that do not fill
// their last warp of blocks, more rows than a launch has blocks (a block then
// rotates several) and a prefill chunk's. The few rows are also the host
// reference's. The shapes it does not take run the other kernel either way.
TEST(MoeHiddenRotationTest, StagedKernelMatchesOneOutputAThreadBitForBit) {
  const RestoreRotationKernels restore;
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(1);
  // The values of the largest case rotated: a prefill chunk's rows of 4096.
  constexpr size_t kMaxValues = size_t{1} << 25;
  const float kGuardVal = BitsToFloat(0x3f812345u);
  constexpr uint16_t kGuardBits = 0x5a3cu;
  size_t staged_cases = 0;
  for (const StagedCase& s : StagedCases()) {
    const int32_t hidden_dim = s.d * s.m;
    const std::vector<float> q2 =
        MakeRandomFloats(static_cast<size_t>(s.d) * s.d, 810 + s.d + s.m);
    const std::vector<float> q1 =
        MakeRandomFloats(static_cast<size_t>(s.m) * s.m, 850 + s.d + s.m);
    auto d_q2 = UploadCuda(q2);
    auto d_q1 = UploadCuda(q1);
    const auto* q2_ptr = static_cast<const float*>(d_q2.get());
    const auto* q1_ptr = static_cast<const float*>(d_q1.get());
    for (int32_t rows : {1, 8, 9, 257, 2049, 8192}) {
      const size_t count = static_cast<size_t>(rows) * hidden_dim;
      if (count > kMaxValues) continue;
      SCOPED_TRACE(testing::Message()
                   << "rows=" << rows << " d=" << s.d << " m=" << s.m);
      const ShapeCase c = {rows, s.d, s.m};
      const std::vector<float> input =
          MakeRandomFloats(count, 890 + rows + s.d);
      {
        LiteRtNvidiaSetMoeHiddenRotationStagedForTest(1);
        const std::vector<float> staged = RotateOnDevice(
            input, kGuardVal, kLiteRtNvidiaMoeHiddenFp32, c, q2_ptr, q1_ptr);
        LiteRtNvidiaSetMoeHiddenRotationStagedForTest(0);
        const std::vector<float> plain = RotateOnDevice(
            input, kGuardVal, kLiteRtNvidiaMoeHiddenFp32, c, q2_ptr, q1_ptr);
        EXPECT_TRUE(SameBits(staged, plain)) << "fp32";
        if (rows <= 9) {
          std::vector<float> expected = input;
          ref::RotateHiddenFp32(expected.data(), rows, hidden_dim, s.d,
                                q2.data(), q1.data());
          EXPECT_TRUE(SameBits(staged, expected)) << "fp32 host reference";
        }
      }
      {
        std::vector<uint16_t> input_bf16(count);
        for (size_t i = 0; i < count; ++i) {
          input_bf16[i] = ref::FloatToBf16Bits(input[i]);
        }
        LiteRtNvidiaSetMoeHiddenRotationStagedForTest(1);
        const std::vector<uint16_t> staged =
            RotateOnDevice(input_bf16, kGuardBits, kLiteRtNvidiaMoeHiddenBf16,
                           c, q2_ptr, q1_ptr);
        LiteRtNvidiaSetMoeHiddenRotationStagedForTest(0);
        const std::vector<uint16_t> plain =
            RotateOnDevice(input_bf16, kGuardBits, kLiteRtNvidiaMoeHiddenBf16,
                           c, q2_ptr, q1_ptr);
        EXPECT_TRUE(SameBits(staged, plain)) << "bf16";
        if (rows <= 9) {
          std::vector<uint16_t> expected = input_bf16;
          ref::RotateHiddenBf16Fused(expected.data(), rows, hidden_dim, s.d,
                                     q2.data(), q1.data());
          EXPECT_TRUE(SameBits(staged, expected)) << "bf16 host reference";
        }
      }
      staged_cases += s.plan != 0;
    }
  }
  EXPECT_GT(staged_cases, 0u);
}

// The staged kernel's float4 loads need the row aligned to four of its values
// and the matrices to 16 bytes: buffers that are not keep the
// one-output-a-thread kernel, and the bits of the host reference.
TEST(MoeHiddenRotationTest, UnalignedBuffersRotateWithoutTheStagedKernel) {
  const RestoreRotationKernels restore;
  // One launch, of the staged kernel where the buffers allow, whatever the
  // environment says: the expectation below is the one launch's.
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(1);
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(1);
  const ShapeCase c = {3, 32, 16};
  const int32_t hidden_dim = c.d * c.m;
  ASSERT_EQ(LiteRtNvidiaMoeHiddenRotationStagedPlan(hidden_dim, c.d),
            kStagedAll);
  const size_t count = static_cast<size_t>(c.rows) * hidden_dim;
  const std::vector<float> q2 = MakeRandomFloats(c.d * c.d, 910);
  const std::vector<float> q1 = MakeRandomFloats(c.m * c.m, 911);
  const std::vector<float> input = MakeRandomFloats(count, 912);
  // Each buffer one element past an allocation's start.
  std::vector<float> q2_shifted(q2.size() + 1, 0.0f);
  std::copy(q2.begin(), q2.end(), q2_shifted.begin() + 1);
  std::vector<float> q1_shifted(q1.size() + 1, 0.0f);
  std::copy(q1.begin(), q1.end(), q1_shifted.begin() + 1);
  auto d_q2 = UploadCuda(q2);
  auto d_q1 = UploadCuda(q1);
  auto d_q2_shifted = UploadCuda(q2_shifted);
  auto d_q1_shifted = UploadCuda(q1_shifted);
  const auto* q2_aligned = static_cast<const float*>(d_q2.get());
  const auto* q1_aligned = static_cast<const float*>(d_q1.get());
  const float* q2_unaligned = static_cast<const float*>(d_q2_shifted.get()) + 1;
  const float* q1_unaligned = static_cast<const float*>(d_q1_shifted.get()) + 1;

  std::vector<float> expected = input;
  ref::RotateHiddenFp32(expected.data(), c.rows, hidden_dim, c.d, q2.data(),
                        q1.data());
  std::vector<uint16_t> input_bf16(count);
  for (size_t i = 0; i < count; ++i) {
    input_bf16[i] = ref::FloatToBf16Bits(input[i]);
  }
  std::vector<uint16_t> expected_bf16 = input_bf16;
  ref::RotateHiddenBf16Fused(expected_bf16.data(), c.rows, hidden_dim, c.d,
                             q2.data(), q1.data());

  // Rotates rows that start `shift` elements into an allocation.
  const auto rotate = [&](int32_t type, const void* rows_host, size_t element,
                          size_t shift, const float* d_q2_ptr,
                          const float* d_q1_ptr, void* got) {
    auto d_buf = AllocateCuda((count + shift) * element);
    auto* d_rows = static_cast<char*>(d_buf.get()) + shift * element;
    ASSERT_EQ(
        cudaMemcpy(d_rows, rows_host, count * element, cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(d_rows, type, c.rows,
                                                  hidden_dim, c.d, d_q2_ptr,
                                                  d_q1_ptr, /*stream=*/nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got, d_rows, count * element, cudaMemcpyDeviceToHost),
              cudaSuccess);
  };
  struct Placement {
    const char* label;
    size_t shift;
    const float* q2;
    const float* q1;
  };
  const Placement placements[] = {
      {"aligned", 0, q2_aligned, q1_aligned},
      {"rows", 1, q2_aligned, q1_aligned},
      {"q2", 0, q2_unaligned, q1_aligned},
      {"q1", 0, q2_aligned, q1_unaligned},
  };
  for (const Placement& p : placements) {
    SCOPED_TRACE(p.label);
    std::vector<float> got(count);
    rotate(kLiteRtNvidiaMoeHiddenFp32, input.data(), sizeof(float), p.shift,
           p.q2, p.q1, got.data());
    EXPECT_TRUE(SameBits(got, expected)) << "fp32";
    std::vector<uint16_t> got_bf16(count);
    rotate(kLiteRtNvidiaMoeHiddenBf16, input_bf16.data(), sizeof(uint16_t),
           p.shift, p.q2, p.q1, got_bf16.data());
    EXPECT_TRUE(SameBits(got_bf16, expected_bf16)) << "bf16";
  }
}

// The rows a rotation benchmark rotates: a decode step's routed pairs (FP32)
// or a prefill chunk's (BF16).
struct TimingCase {
  const char* label;
  int32_t type;
  ShapeCase shape;
};

// Enqueues `launches` in-place rotations of `hidden` on `stream`.
cudaError_t EnqueueRotations(void* hidden, const TimingCase& t,
                             const float* d_q2, const float* d_q1, int launches,
                             cudaStream_t stream) {
  for (int i = 0; i < launches; ++i) {
    const cudaError_t status = LiteRtNvidiaLaunchMoeHiddenRotation(
        hidden, t.type, t.shape.rows, t.shape.d * t.shape.m, t.shape.d, d_q2,
        d_q1, stream);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// Microseconds per rotation launch (both stages), enqueued back to back on a
// stream and replayed from a CUDA graph, for a decode step's rows (FP32) and
// a prefill chunk's (BF16), with the stages in one launch of the staged
// kernel, in one of the one-output-a-thread kernel, and in a launch each. The
// matrices are orthogonal, so the rows stay bounded over the launches.
// MOE_HIDDEN_ROTATION_BENCH_SHAPE=rows,d,m adds a case of each type.
TEST(MoeHiddenRotationTest, TimesRotationLaunches) {
  if (std::getenv("MOE_HIDDEN_ROTATION_TIMING") == nullptr) {
    GTEST_SKIP() << "Set MOE_HIDDEN_ROTATION_TIMING=1.";
  }
  const RestoreRotationKernels restore;
  std::vector<TimingCase> cases = {
      {"decode", kLiteRtNvidiaMoeHiddenFp32, {1, 32, 16}},
      {"decode", kLiteRtNvidiaMoeHiddenFp32, {8, 32, 16}},
      {"decode", kLiteRtNvidiaMoeHiddenFp32, {8, 64, 8}},
      {"decode", kLiteRtNvidiaMoeHiddenFp32, {8, 16, 32}},
      {"decode", kLiteRtNvidiaMoeHiddenFp32, {8, 64, 32}},
      {"prefill", kLiteRtNvidiaMoeHiddenBf16, {1024, 32, 16}},
      {"prefill", kLiteRtNvidiaMoeHiddenBf16, {8192, 32, 16}},
      {"prefill", kLiteRtNvidiaMoeHiddenBf16, {8192, 64, 8}},
      {"prefill", kLiteRtNvidiaMoeHiddenBf16, {8192, 16, 32}},
  };
  if (const char* text = std::getenv("MOE_HIDDEN_ROTATION_BENCH_SHAPE")) {
    ShapeCase custom = {};
    ASSERT_EQ(std::sscanf(text, "%d,%d,%d", &custom.rows, &custom.d, &custom.m),
              3)
        << "MOE_HIDDEN_ROTATION_BENCH_SHAPE=rows,d,m";
    ASSERT_GT(custom.rows, 0);
    ASSERT_GT(custom.m, 0);
    ASSERT_TRUE(
        LiteRtNvidiaMoeHiddenRotationSupports(custom.d * custom.m, custom.d));
    cases.push_back({"custom", kLiteRtNvidiaMoeHiddenFp32, custom});
    cases.push_back({"custom", kLiteRtNvidiaMoeHiddenBf16, custom});
  }
  constexpr int kPasses = 3;
  constexpr int kGraphLaunches = 10;
  // The device the numbers are of: a slice of a GPU has fewer multiprocessors.
  int device = 0;
  cudaDeviceProp properties = {};
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
  std::printf("moe_hidden_rotation device: %s, sm_%d%d, %d multiprocessors\n",
              properties.name, properties.major, properties.minor,
              properties.multiProcessorCount);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaEvent_t start;
  cudaEvent_t stop;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  for (const TimingCase& t : cases) {
    const ShapeCase& c = t.shape;
    const bool fp32 = t.type == kLiteRtNvidiaMoeHiddenFp32;
    const size_t count = static_cast<size_t>(c.rows) * c.d * c.m;
    auto d_q2 = UploadCuda(MakeOrthogonal(c.d, 710 + c.d));
    auto d_q1 = UploadCuda(MakeOrthogonal(c.m, 750 + c.m));
    const auto* q2 = static_cast<const float*>(d_q2.get());
    const auto* q1 = static_cast<const float*>(d_q1.get());
    const std::vector<float> values = MakeRandomFloats(count, 790 + c.rows);
    CudaPtr d_hidden;
    if (fp32) {
      d_hidden = UploadCuda(values);
    } else {
      std::vector<uint16_t> bits(count);
      for (size_t i = 0; i < count; ++i) {
        bits[i] = ref::FloatToBf16Bits(values[i]);
      }
      d_hidden = UploadCuda(bits);
    }
    // Fewer launches of a prefill chunk's rows, a multiple of a graph's.
    const int launches = c.rows >= 1024 ? 20 : 200;
    const int replays = launches / kGraphLaunches;
    for (const KernelChoice& choice : kKernelChoices) {
      SetKernelChoice(choice);
      float direct_ms = 0.0f;
      for (int pass = 0; pass < kPasses; ++pass) {
        ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        ASSERT_EQ(EnqueueRotations(d_hidden.get(), t, q2, q1, launches, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        if (pass == 0 || ms < direct_ms) direct_ms = ms;
      }
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      const cudaError_t capture_status =
          EnqueueRotations(d_hidden.get(), t, q2, q1, kGraphLaunches, stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(capture_status, cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);  // warm-up
      float graph_ms = 0.0f;
      for (int pass = 0; pass < kPasses; ++pass) {
        ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        for (int i = 0; i < replays; ++i) {
          ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        }
        ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        if (pass == 0 || ms < graph_ms) graph_ms = ms;
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      std::printf(
          "moe_hidden_rotation %s %s rows=%d d=%d m=%d %s: %.2f us per launch, "
          "%.2f us in a graph\n",
          t.label, fp32 ? "fp32" : "bf16", c.rows, c.d, c.m, choice.label,
          1000.0f * direct_ms / launches,
          1000.0f * graph_ms / (replays * kGraphLaunches));
    }
  }
  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(stop), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Verifies LiteRtNvidiaLaunchMoeHiddenRotationScaled against unfused
// LiteRtNvidiaLaunchMoeHiddenRotation(BF16) +
// LiteRtNvidiaLaunchGemmScaleSourceRowsNormed bit for bit, leaving `hidden`,
// guard elements, and unwritten tail rows past `rows` untouched.
void ExpectScaledMatchesUnfusedBitForBit(
    const std::vector<uint16_t>& input_bf16, int32_t rows, int32_t hidden_dim,
    int32_t d, const std::vector<float>& q2, const std::vector<float>& q1) {
  constexpr size_t kRowScaleGuard = 16;
  constexpr size_t kScaledGuardElems = 128;  // 256 bytes (16-byte aligned).
  const float kRowScaleGuardVal = BitsToFloat(0x3f812345u);
  constexpr uint16_t kScaledGuardBits = 0x5a3cu;
  constexpr int32_t kTileRows = 128;

  const size_t padded_rows =
      static_cast<size_t>((rows + kTileRows - 1) / kTileRows) * kTileRows;
  const size_t scaled_elems = padded_rows * static_cast<size_t>(hidden_dim);

  auto d_q2 = UploadCuda(q2);
  auto d_q1 = UploadCuda(q1);
  auto d_hidden = UploadCuda(input_bf16);
  auto d_hidden_ref = UploadCuda(input_bf16);

  std::vector<float> row_scale_init(
      static_cast<size_t>(rows) + 2 * kRowScaleGuard, kRowScaleGuardVal);
  std::vector<uint16_t> scaled_init(scaled_elems + 2 * kScaledGuardElems,
                                    kScaledGuardBits);
  auto d_row_scale = UploadCuda(row_scale_init);
  auto d_scaled = UploadCuda(scaled_init);
  auto d_ref_row_scale =
      UploadCuda(std::vector<float>(rows, kRowScaleGuardVal));
  auto d_ref_scaled =
      UploadCuda(std::vector<uint16_t>(scaled_elems, kScaledGuardBits));

  float* row_scale_ptr =
      static_cast<float*>(d_row_scale.get()) + kRowScaleGuard;
  uint16_t* scaled_ptr =
      static_cast<uint16_t*>(d_scaled.get()) + kScaledGuardElems;

  ASSERT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), rows, hidden_dim, d,
                static_cast<const float*>(d_q2.get()),
                static_cast<const float*>(d_q1.get()), row_scale_ptr,
                scaled_ptr, /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchMoeHiddenRotation(
                d_hidden_ref.get(), kLiteRtNvidiaMoeHiddenBf16, rows,
                hidden_dim, d, static_cast<const float*>(d_q2.get()),
                static_cast<const float*>(d_q1.get()), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                d_hidden_ref.get(), rows, hidden_dim, /*norm_scale=*/nullptr,
                /*norm_eps=*/0.0f, /*norm_multiplier=*/1.0f,
                static_cast<float*>(d_ref_row_scale.get()), d_ref_scaled.get(),
                /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Input must remain unchanged.
  std::vector<uint16_t> hidden_after(input_bf16.size());
  ASSERT_EQ(cudaMemcpy(hidden_after.data(), d_hidden.get(),
                       hidden_after.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(hidden_after, input_bf16);

  // Download results and check guards.
  std::vector<float> got_row_scale_buf(row_scale_init.size());
  std::vector<float> ref_row_scale(rows);
  std::vector<uint16_t> got_scaled_buf(scaled_init.size());
  std::vector<uint16_t> ref_scaled(scaled_elems);
  ASSERT_EQ(cudaMemcpy(got_row_scale_buf.data(), d_row_scale.get(),
                       got_row_scale_buf.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(ref_row_scale.data(), d_ref_row_scale.get(),
                 ref_row_scale.size() * sizeof(float), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(got_scaled_buf.data(), d_scaled.get(),
                       got_scaled_buf.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(ref_scaled.data(), d_ref_scaled.get(),
                 ref_scaled.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);

  size_t touched_scale_guards = 0;
  for (size_t i = 0; i < kRowScaleGuard; ++i) {
    touched_scale_guards +=
        FloatBits(got_row_scale_buf[i]) != FloatBits(kRowScaleGuardVal);
    touched_scale_guards +=
        FloatBits(got_row_scale_buf[kRowScaleGuard + rows + i]) !=
        FloatBits(kRowScaleGuardVal);
  }
  EXPECT_EQ(touched_scale_guards, 0u);

  size_t touched_scaled_guards = 0;
  for (size_t i = 0; i < kScaledGuardElems; ++i) {
    touched_scaled_guards += got_scaled_buf[i] != kScaledGuardBits;
    touched_scaled_guards +=
        got_scaled_buf[kScaledGuardElems + scaled_elems + i] !=
        kScaledGuardBits;
  }
  EXPECT_EQ(touched_scaled_guards, 0u);

  // Rows past `rows` in the last 128-row tile must stay unwritten.
  size_t touched_tail = 0;
  for (int32_t r = rows; r < static_cast<int32_t>(padded_rows); ++r) {
    const size_t tile = static_cast<size_t>(r) / kTileRows;
    const size_t tile_row = static_cast<size_t>(r) % kTileRows;
    for (int32_t col = 0; col < hidden_dim; ++col) {
      const size_t idx = tile * kTileRows * static_cast<size_t>(hidden_dim) +
                         static_cast<size_t>(col / 64) * (kTileRows * 64) +
                         tile_row * 64 + static_cast<size_t>(col % 64);
      touched_tail +=
          got_scaled_buf[kScaledGuardElems + idx] != kScaledGuardBits;
    }
  }
  EXPECT_EQ(touched_tail, 0u);

  // Bit-exact comparison of row_scale and scaled.
  for (int32_t r = 0; r < rows; ++r) {
    ASSERT_EQ(FloatBits(got_row_scale_buf[kRowScaleGuard + r]),
              FloatBits(ref_row_scale[r]))
        << "row_scale mismatch at row=" << r;
  }
  for (size_t i = 0; i < scaled_elems; ++i) {
    ASSERT_EQ(got_scaled_buf[kScaledGuardElems + i], ref_scaled[i])
        << "scaled mismatch at elem=" << i;
  }
}

TEST(MoeHiddenRotationTest, ScaledMatchesRotateThenScaleRowsBitForBit) {
  const RestoreRotationKernels restore;
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(1);
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(1);

  struct ScaledShape {
    int32_t hidden_dim;
    int32_t d;
    std::vector<int32_t> row_counts;
  };
  const std::vector<ScaledShape> shapes = {
      {512, 32, {1, 5, 127, 128, 129, 2049, 8192}},
      {128, 32, {1, 5, 127, 128, 129, 2049, 8192}},
      {2048, 64, {1, 5, 127, 128, 129, 2049}},
      // q2 staged, q1 read from global memory (m = 128).
      {2048, 16, {1, 129}},
      // Neither q2 nor q1 staged (64x64).
      {4096, 64, {1, 129}},
  };

  for (const ScaledShape& s : shapes) {
    ASSERT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(s.hidden_dim, s.d))
        << "hidden_dim=" << s.hidden_dim << " d=" << s.d;
    const int32_t m = s.hidden_dim / s.d;
    const std::vector<float> q2 =
        MakeRandomFloats(static_cast<size_t>(s.d) * s.d, 1010 + s.d + m);
    const std::vector<float> q1 =
        MakeRandomFloats(static_cast<size_t>(m) * m, 1050 + s.d + m);
    for (int32_t rows : s.row_counts) {
      SCOPED_TRACE(testing::Message() << "hidden_dim=" << s.hidden_dim
                                      << " d=" << s.d << " rows=" << rows);
      const size_t count = static_cast<size_t>(rows) * s.hidden_dim;
      const std::vector<float> input_f =
          MakeRandomFloats(count, 1100 + rows + s.hidden_dim);
      std::vector<uint16_t> input_bf16(count);
      for (size_t i = 0; i < count; ++i) {
        input_bf16[i] = ref::FloatToBf16Bits(input_f[i]);
      }
      ExpectScaledMatchesUnfusedBitForBit(input_bf16, rows, s.hidden_dim, s.d,
                                          q2, q1);
    }
  }

  // Special-value rows: +0, -0, +Inf, -Inf, single NaN, all NaN, subnormals,
  // tiny normals, near-max finites, mixed Inf+NaN, across two 128-row tiles.
  {
    constexpr int32_t kRows = 130;
    constexpr int32_t kHiddenDim = 512;
    constexpr int32_t kD = 32;
    constexpr int32_t kM = kHiddenDim / kD;
    const std::vector<float> base_f =
        MakeRandomFloats(static_cast<size_t>(kRows) * kHiddenDim, 1234);
    std::vector<uint16_t> special(base_f.size());
    for (size_t i = 0; i < base_f.size(); ++i) {
      special[i] = ref::FloatToBf16Bits(base_f[i]);
    }
    auto fill_row = [&](int32_t r, uint16_t bits) {
      std::fill(special.begin() + static_cast<size_t>(r) * kHiddenDim,
                special.begin() + static_cast<size_t>(r + 1) * kHiddenDim,
                bits);
    };
    fill_row(0, 0x0000u);                     // +0.0
    fill_row(1, 0x8000u);                     // -0.0
    special[2 * kHiddenDim + 17] = 0x7f80u;   // finite + +Inf
    special[3 * kHiddenDim + 93] = 0xff80u;   // finite + -Inf
    special[4 * kHiddenDim + 211] = 0x7fc0u;  // finite + qNaN
    fill_row(5, 0x7fc0u);                     // all qNaN
    for (int32_t c = 0; c < kHiddenDim; ++c) {
      const uint16_t sub = static_cast<uint16_t>(
          ((c & 1) ? 0x8000u : 0x0000u) | static_cast<uint16_t>((c % 127) + 1));
      special[6 * kHiddenDim + c] = sub;  // BF16 subnormals
    }
    fill_row(7, 0x0080u);                   // smallest positive normal BF16
    special[8 * kHiddenDim + 5] = 0x7f7fu;  // max finite BF16
    special[9 * kHiddenDim + 0] = 0x7f80u;
    special[9 * kHiddenDim + 1] = 0x7fc0u;
    special[9 * kHiddenDim + 2] = 0x8000u;
    fill_row(128, 0x0000u);
    fill_row(129, 0x0001u);  // smallest positive BF16 subnormal

    {
      SCOPED_TRACE("special_values_identity");
      ExpectScaledMatchesUnfusedBitForBit(special, kRows, kHiddenDim, kD,
                                          MakeIdentity(kD), MakeIdentity(kM));
    }
    {
      SCOPED_TRACE("special_values_random");
      ExpectScaledMatchesUnfusedBitForBit(
          special, kRows, kHiddenDim, kD,
          MakeRandomFloats(static_cast<size_t>(kD) * kD, 1255),
          MakeRandomFloats(static_cast<size_t>(kM) * kM, 1256));
    }
  }

  // Captured replay under ThreadLocal capture mode: rewrite input in place
  // across three replays and compare bit for bit to eager launch.
  {
    constexpr int32_t kRows = 129;
    constexpr int32_t kHiddenDim = 512;
    constexpr int32_t kD = 32;
    constexpr int32_t kM = kHiddenDim / kD;
    constexpr size_t kPaddedRows = 256;
    const size_t count = static_cast<size_t>(kRows) * kHiddenDim;
    const size_t scaled_elems = kPaddedRows * kHiddenDim;
    const std::vector<float> q2 = MakeRandomFloats(kD * kD, 1301);
    const std::vector<float> q1 = MakeRandomFloats(kM * kM, 1302);
    auto d_q2 = UploadCuda(q2);
    auto d_q1 = UploadCuda(q1);
    auto d_hidden = AllocateCuda(count * sizeof(uint16_t));
    auto d_row_scale = AllocateCuda(kRows * sizeof(float));
    auto d_scaled = AllocateCuda(scaled_elems * sizeof(uint16_t));
    auto d_eager_row_scale = AllocateCuda(kRows * sizeof(float));
    auto d_eager_scaled = AllocateCuda(scaled_elems * sizeof(uint16_t));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t capture_status =
        LiteRtNvidiaLaunchMoeHiddenRotationScaled(
            d_hidden.get(), kRows, kHiddenDim, kD,
            static_cast<const float*>(d_q2.get()),
            static_cast<const float*>(d_q1.get()),
            static_cast<float*>(d_row_scale.get()), d_scaled.get(), stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(capture_status, cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

    for (int replay = 0; replay < 3; ++replay) {
      const std::vector<float> vals =
          MakeRandomFloats(count, 1310 + 17 * replay);
      std::vector<uint16_t> in_bf16(count);
      for (size_t i = 0; i < count; ++i) {
        in_bf16[i] = ref::FloatToBf16Bits(vals[i]);
      }
      ASSERT_EQ(cudaMemcpy(d_hidden.get(), in_bf16.data(),
                           count * sizeof(uint16_t), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemset(d_scaled.get(), 0x5a, scaled_elems * sizeof(uint16_t)),
          cudaSuccess);
      ASSERT_EQ(cudaMemset(d_eager_scaled.get(), 0x5a,
                           scaled_elems * sizeof(uint16_t)),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                    d_hidden.get(), kRows, kHiddenDim, kD,
                    static_cast<const float*>(d_q2.get()),
                    static_cast<const float*>(d_q1.get()),
                    static_cast<float*>(d_eager_row_scale.get()),
                    d_eager_scaled.get(), stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

      std::vector<float> got_rs(kRows), eager_rs(kRows);
      std::vector<uint16_t> got_sc(scaled_elems), eager_sc(scaled_elems);
      ASSERT_EQ(cudaMemcpy(got_rs.data(), d_row_scale.get(),
                           kRows * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(eager_rs.data(), d_eager_row_scale.get(),
                           kRows * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(got_sc.data(), d_scaled.get(),
                     scaled_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(eager_sc.data(), d_eager_scaled.get(),
                     scaled_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_TRUE(SameBits(got_rs, eager_rs)) << "replay=" << replay;
      EXPECT_EQ(got_sc, eager_sc) << "replay=" << replay;
    }

    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  }
}

TEST(MoeHiddenRotationTest, ScaledRejectsShapesAndAlignment) {
  const RestoreRotationKernels restore;
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(1);
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(1);

  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(512, 32));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(128, 32));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(2048, 64));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(64, 16));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(2048, 16));
  EXPECT_TRUE(LiteRtNvidiaMoeHiddenRotationScaledSupports(4096, 64));

  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(704, 32));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(96, 8));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(5120, 32));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(
      kLiteRtNvidiaMoeHiddenRotationFusedMaxDim, 32));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(512, 2));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(512, 256));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(0, 32));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(512, 0));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(-512, 32));
  EXPECT_FALSE(LiteRtNvidiaMoeHiddenRotationScaledSupports(512, 7));

  constexpr int32_t kRows = 4;
  constexpr int32_t kHiddenDim = 512;
  constexpr int32_t kD = 32;
  constexpr int32_t kM = kHiddenDim / kD;
  constexpr uint16_t kSentinel = 0x5a3cu;

  auto d_hidden = AllocateCuda((kRows * 5120 + 16) * sizeof(uint16_t));
  auto d_q2 = AllocateCuda((32 * 32 + 16) * sizeof(float));
  auto d_q1 = AllocateCuda((160 * 160 + 16) * sizeof(float));
  auto d_row_scale =
      UploadCuda(std::vector<float>(kRows, BitsToFloat(0x3f812345u)));
  auto d_scaled = UploadCuda(std::vector<uint16_t>(128 * 5120 + 16, kSentinel));

  const auto* q2_ptr = static_cast<const float*>(d_q2.get());
  const auto* q1_ptr = static_cast<const float*>(d_q1.get());
  auto* rs_ptr = static_cast<float*>(d_row_scale.get());
  auto* sc_ptr = static_cast<uint16_t*>(d_scaled.get());

  // Unsupported shapes (must return cudaErrorNotSupported, launching nothing).
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, /*hidden_dim=*/704, /*d=*/32, q2_ptr,
                q1_ptr, rs_ptr, sc_ptr, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, /*hidden_dim=*/96, /*d=*/8, q2_ptr,
                q1_ptr, rs_ptr, sc_ptr, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, /*hidden_dim=*/5120, /*d=*/32, q2_ptr,
                q1_ptr, rs_ptr, sc_ptr, nullptr),
            cudaErrorNotSupported);

  // Null q1.
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, nullptr, rs_ptr,
                sc_ptr, nullptr),
            cudaErrorNotSupported);

  // Misaligned buffers: hidden < 8B, q2/q1/scaled < 16B.
  const auto* hidden_u16 = static_cast<const uint16_t*>(d_hidden.get());
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                hidden_u16 + 1, kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                sc_ptr, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                hidden_u16 + 2, kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                sc_ptr, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                hidden_u16 + 3, kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                sc_ptr, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr + 1, q1_ptr,
                rs_ptr, sc_ptr, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, q1_ptr + 1,
                rs_ptr, sc_ptr, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                sc_ptr + 1, nullptr),
            cudaErrorNotSupported);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                sc_ptr + 4, nullptr),
            cudaErrorNotSupported);

  // Switches off.
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(0);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                sc_ptr, nullptr),
            cudaErrorNotSupported);
  LiteRtNvidiaSetMoeHiddenRotationFusedForTest(1);
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(0);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                sc_ptr, nullptr),
            cudaErrorNotSupported);
  LiteRtNvidiaSetMoeHiddenRotationStagedForTest(1);

  // Invalid mandatory arguments.
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                nullptr, kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr, sc_ptr,
                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, nullptr, q1_ptr, rs_ptr,
                sc_ptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, q1_ptr, nullptr,
                sc_ptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, kHiddenDim, kD, q2_ptr, q1_ptr, rs_ptr,
                nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), /*rows=*/0, kHiddenDim, kD, q2_ptr, q1_ptr,
                rs_ptr, sc_ptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchMoeHiddenRotationScaled(
                d_hidden.get(), kRows, /*hidden_dim=*/96, /*d=*/7, q2_ptr,
                q1_ptr, rs_ptr, sc_ptr, nullptr),
            cudaErrorInvalidValue);

  // Nothing was launched: CUDA error state is clean and outputs still hold
  // their sentinel bytes.
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> got_rs(kRows);
  std::vector<uint16_t> got_sc(128 * kHiddenDim);
  ASSERT_EQ(cudaMemcpy(got_rs.data(), rs_ptr, got_rs.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(got_sc.data(), sc_ptr, got_sc.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (float v : got_rs) {
    EXPECT_EQ(FloatBits(v), 0x3f812345u);
  }
  for (uint16_t v : got_sc) {
    EXPECT_EQ(v, kSentinel);
  }

  // An 8-byte aligned (not 16-byte aligned) `hidden` with 16-byte aligned
  // q2, q1, scaled must succeed.
  auto d_q2_ok = UploadCuda(MakeIdentity(kD));
  auto d_q1_ok = UploadCuda(MakeIdentity(kM));
  EXPECT_EQ(
      LiteRtNvidiaLaunchMoeHiddenRotationScaled(
          hidden_u16 + 4, kRows, kHiddenDim, kD,
          static_cast<const float*>(d_q2_ok.get()),
          static_cast<const float*>(d_q1_ok.get()), rs_ptr, sc_ptr, nullptr),
      cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// End-to-end check of device-resident INT4 and centered INT2 MoE launches with
// two-stage non-symmetric orthogonal hidden rotation against EvalMoeOp across
// decode (rows 1, 4) and prefill (rows 128, 1024), with q2^T and q1^T controls
// that must fail by more than the tolerance.
TEST(MoeHiddenRotationTest, Int4AndCenteredInt2RotatedMatchReference) {
  constexpr int32_t kExperts = 4;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kModelDim = 64;
  constexpr int32_t kHiddenDim = 128;
  constexpr int32_t kD = 32;
  constexpr int32_t kM = kHiddenDim / kD;
  constexpr int32_t kModelBlocks = kModelDim / 32;
  constexpr int32_t kHiddenBlocks = kHiddenDim / 32;

  const std::vector<float> rot_q2 = MakeOrthogonal(kD, 1401);
  const std::vector<float> rot_q1 = MakeOrthogonal(kM, 1402);
  ExpectNonSymmetric(rot_q2, kD);
  ExpectNonSymmetric(rot_q1, kM);
  const std::vector<float> rot_q2_t = TransposeMatrix(rot_q2, kD);
  const std::vector<float> rot_q1_t = TransposeMatrix(rot_q1, kM);
  auto d_rot_q2 = UploadCuda(rot_q2);
  auto d_rot_q1 = UploadCuda(rot_q1);

  const std::vector<float> per_expert_scale = {1.0f, 0.85f, 1.15f, 0.7f};
  auto d_pes = UploadCuda(per_expert_scale);

  struct CompactProj {
    std::vector<uint8_t> weights;
    std::vector<uint8_t> fracs;
    std::vector<uint16_t> maxima;
    std::vector<float> ref_scales;
    CudaPtr d_weights;
    CudaPtr d_fracs;
    CudaPtr d_maxima;
  };
  auto build_proj = [](int32_t rows_p, int32_t cols_p, bool centered_int2,
                       uint32_t seed) {
    CompactProj p;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> max_dist(0.03f, 0.14f);
    const size_t weight_bytes = static_cast<size_t>(rows_p) *
                                static_cast<size_t>(cols_p) /
                                (centered_int2 ? 4u : 2u);
    p.weights.resize(weight_bytes);
    for (uint8_t& b : p.weights) b = static_cast<uint8_t>(byte_dist(rng));
    const int32_t blocks = cols_p / 32;
    p.fracs.resize(static_cast<size_t>(rows_p) * blocks);
    for (uint8_t& f : p.fracs) {
      f = static_cast<uint8_t>(32 + (byte_dist(rng) % 224));
    }
    p.maxima.resize(rows_p);
    for (uint16_t& m : p.maxima) m = ref::FloatToHalfBits(max_dist(rng));
    p.ref_scales.resize(p.fracs.size());
    const float ref_factor = centered_int2 ? 2.0f : 1.0f;
    for (int32_t r = 0; r < rows_p; ++r) {
      const float row_max = ref::HalfBitsToFloat(p.maxima[r]);
      for (int32_t b = 0; b < blocks; ++b) {
        const size_t idx = static_cast<size_t>(r) * blocks + b;
        p.ref_scales[idx] = row_max * (1.0f / 255.0f) *
                            static_cast<float>(p.fracs[idx]) * ref_factor;
      }
    }
    p.d_weights = UploadCuda(p.weights);
    p.d_fracs = UploadCuda(p.fracs);
    p.d_maxima = UploadCuda(p.maxima);
    return p;
  };

  struct RunSpec {
    int32_t rows;
    int32_t unique_rows;
    float tol_factor;
  };
  const std::vector<RunSpec> runs = {
      {1, 0, 0.02f},   {4, 0, 0.02f},    {128, 0, 0.05f},
      {128, 1, 0.05f}, {1024, 1, 0.05f},
  };

  for (bool centered_int2 : {false, true}) {
    const uint32_t seed_base = centered_int2 ? 1500u : 1450u;
    CompactProj gate = build_proj(kExperts * kHiddenDim, kModelDim,
                                  centered_int2, seed_base + 1);
    CompactProj up = build_proj(kExperts * kHiddenDim, kModelDim, centered_int2,
                                seed_base + 2);
    CompactProj down = build_proj(kExperts * kModelDim, kHiddenDim,
                                  centered_int2, seed_base + 3);

    LiteRtNvidiaMoeArena arena = {};
    arena.gate = static_cast<const uint8_t*>(gate.d_weights.get());
    arena.up = static_cast<const uint8_t*>(up.d_weights.get());
    arena.down = static_cast<const uint8_t*>(down.d_weights.get());
    arena.gate_scales = gate.d_fracs.get();
    arena.up_scales = up.d_fracs.get();
    arena.down_scales = down.d_fracs.get();
    arena.gate_scale_max = gate.d_maxima.get();
    arena.up_scale_max = up.d_maxima.get();
    arena.down_scale_max = down.d_maxima.get();
    arena.compact_scales = 1;
    arena.expert_major = 1;
    arena.hidden_rot_q2 = static_cast<const float*>(d_rot_q2.get());
    arena.hidden_rot_q1 = static_cast<const float*>(d_rot_q1.get());
    arena.hidden_rot_d = kD;
    arena.weight_bits = centered_int2 ? 2 : 4;
    arena.centered = centered_int2 ? 1 : 0;

    for (const RunSpec& run : runs) {
      SCOPED_TRACE(testing::Message()
                   << "encoding=" << (centered_int2 ? "centered_int2" : "int4")
                   << " rows=" << run.rows
                   << " unique_rows=" << run.unique_rows);
      const LiteRtNvidiaMoeShape shape = {
          run.rows,   kTopK,      kExperts,       kModelDim,
          kHiddenDim, /*gate=*/1, run.unique_rows};
      ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));

      const std::vector<float> act_f =
          MakeRandomFloats(static_cast<size_t>(run.rows) * kModelDim,
                           seed_base + 20 + run.rows, -0.6f, 0.6f);
      std::vector<uint16_t> act_bf16(act_f.size());
      std::vector<float> act_rounded(act_f.size());
      for (size_t i = 0; i < act_f.size(); ++i) {
        act_bf16[i] = ref::FloatToBf16Bits(act_f[i]);
        act_rounded[i] = ref::Bf16BitsToFloat(act_bf16[i]);
      }
      std::vector<int32_t> top_idx(static_cast<size_t>(run.rows) * kTopK);
      std::vector<float> top_w(static_cast<size_t>(run.rows) * kTopK);
      for (int32_t r = 0; r < run.rows; ++r) {
        top_idx[static_cast<size_t>(r) * kTopK + 0] = r % kExperts;
        top_idx[static_cast<size_t>(r) * kTopK + 1] = (r + 1) % kExperts;
        top_w[static_cast<size_t>(r) * kTopK + 0] = 0.6f;
        top_w[static_cast<size_t>(r) * kTopK + 1] = 0.4f;
      }

      auto d_act = UploadCuda(act_bf16);
      auto d_idx = UploadCuda(top_idx);
      auto d_w = UploadCuda(top_w);
      auto d_ws = AllocateCuda(LiteRtNvidiaMoeWorkspaceBytes(&shape));
      auto d_out = AllocateCuda(static_cast<size_t>(run.rows) * kModelDim *
                                sizeof(uint16_t));

      ASSERT_EQ(LiteRtNvidiaLaunchMoeInt4Block(
                    &shape, &arena, d_act.get(),
                    static_cast<const int32_t*>(d_idx.get()),
                    static_cast<const float*>(d_w.get()),
                    static_cast<const float*>(d_pes.get()), d_ws.get(),
                    d_out.get(), /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> got_bf16(static_cast<size_t>(run.rows) * kModelDim);
      ASSERT_EQ(cudaMemcpy(got_bf16.data(), d_out.get(),
                           got_bf16.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);

      ref::MoeRefParams rp;
      rp.rows = run.rows;
      rp.top_k = kTopK;
      rp.experts = kExperts;
      rp.model_dim = kModelDim;
      rp.hidden_dim = kHiddenDim;
      rp.gate_mode = 1;
      rp.weight_encoding = centered_int2 ? ref::WeightEncoding::kCenteredInt2
                                         : ref::WeightEncoding::kInt4;
      rp.gate_scale_cols = kModelBlocks;
      rp.up_scale_cols = kModelBlocks;
      rp.down_scale_cols = kHiddenBlocks;
      rp.hidden_rot_d = kD;
      rp.hidden_rot_q2 = rot_q2.data();
      rp.hidden_rot_q1 = rot_q1.data();
      rp.expert_major = true;

      const std::vector<float> expected = ref::EvalMoeOp(
          rp, act_rounded, top_idx, top_w, gate.weights.data(),
          gate.ref_scales.data(), up.weights.data(), up.ref_scales.data(),
          down.weights.data(), down.ref_scales.data(), per_expert_scale.data());
      float max_abs = 0.0f;
      for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
      const float tol = std::max(run.tol_factor, run.tol_factor * max_abs);
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(ref::Bf16BitsToFloat(got_bf16[i]), expected[i], tol)
            << "idx=" << i;
      }

      // Transpose controls: q2^T and q1^T must each fail by more than tol.
      ref::MoeRefParams rp_q2_t = rp;
      rp_q2_t.hidden_rot_q2 = rot_q2_t.data();
      const std::vector<float> expected_q2_t = ref::EvalMoeOp(
          rp_q2_t, act_rounded, top_idx, top_w, gate.weights.data(),
          gate.ref_scales.data(), up.weights.data(), up.ref_scales.data(),
          down.weights.data(), down.ref_scales.data(), per_expert_scale.data());
      float max_diff_q2 = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        max_diff_q2 = std::max(
            max_diff_q2,
            std::fabs(ref::Bf16BitsToFloat(got_bf16[i]) - expected_q2_t[i]));
      }
      EXPECT_GT(max_diff_q2, tol);

      ref::MoeRefParams rp_q1_t = rp;
      rp_q1_t.hidden_rot_q1 = rot_q1_t.data();
      const std::vector<float> expected_q1_t = ref::EvalMoeOp(
          rp_q1_t, act_rounded, top_idx, top_w, gate.weights.data(),
          gate.ref_scales.data(), up.weights.data(), up.ref_scales.data(),
          down.weights.data(), down.ref_scales.data(), per_expert_scale.data());
      float max_diff_q1 = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        max_diff_q1 = std::max(
            max_diff_q1,
            std::fabs(ref::Bf16BitsToFloat(got_bf16[i]) - expected_q1_t[i]));
      }
      EXPECT_GT(max_diff_q1, tol);
    }
  }
}

}  // namespace
