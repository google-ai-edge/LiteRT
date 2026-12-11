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

#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_reference.h"

namespace litert::nvidia {
namespace {

namespace ref = rotated_linear_prologue_reference;

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  bool Allocate(size_t bytes) {
    if (bytes == 0) return true;
    return cudaMalloc(&ptr, bytes) == cudaSuccess;
  }
};

class DeterministicRng {
 public:
  explicit DeterministicRng(uint32_t seed) : state_(seed) {}
  float NextSigned() {
    state_ = state_ * 1664525u + 1013904223u;
    const int32_t centered =
        static_cast<int32_t>((state_ >> 8) & 0xfffu) - 2048;
    return static_cast<float>(centered) / 2048.0f;
  }

 private:
  uint32_t state_;
};

std::vector<float> MakeNonSymmetricMatrix(int32_t n, uint32_t seed) {
  DeterministicRng rng(seed);
  std::vector<float> mat(static_cast<size_t>(n) * static_cast<size_t>(n));
  const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      const float skew = r < c ? 0.65f : (r > c ? -0.45f : 0.25f);
      mat[static_cast<size_t>(r) * n + c] =
          (rng.NextSigned() * 0.5f + skew) * inv_sqrt_n;
    }
  }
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

struct ScopedStream {
  cudaStream_t stream = nullptr;
  ~ScopedStream() {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
  }
  bool Create() {
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
           cudaSuccess;
  }
};

struct ScopedEvent {
  cudaEvent_t event = nullptr;
  ~ScopedEvent() {
    if (event != nullptr) {
      cudaEventDestroy(event);
    }
  }
  bool Create() { return cudaEventCreate(&event) == cudaSuccess; }
};

void RunAndCheckBitExact(const LiteRtNvidiaRotatedLinearPrologueShape& shape,
                         const std::vector<uint16_t>& x_bf16,
                         const std::vector<float>& rot_d,
                         const std::vector<float>& rot_m,
                         bool check_transpose_control = false,
                         bool emit_scale = true, bool emit_sum = true) {
  ASSERT_TRUE(LiteRtNvidiaRotatedLinearPrologueSupports(&shape));
  const size_t total =
      static_cast<size_t>(shape.rows) * static_cast<size_t>(shape.input_size);
  ASSERT_EQ(x_bf16.size(), total);

  ScopedDeviceBuffer d_x;
  ScopedDeviceBuffer d_rot_d;
  ScopedDeviceBuffer d_rot_m;
  ScopedDeviceBuffer d_act;
  ScopedDeviceBuffer d_scale;
  ScopedDeviceBuffer d_sum;

  ASSERT_TRUE(d_x.Allocate(total * sizeof(uint16_t)));
  ASSERT_TRUE(d_rot_d.Allocate(rot_d.size() * sizeof(float)));
  ASSERT_TRUE(d_rot_m.Allocate(rot_m.size() * sizeof(float)));
  ASSERT_TRUE(d_act.Allocate(total * sizeof(uint16_t)));
  if (emit_scale) {
    ASSERT_TRUE(
        d_scale.Allocate(static_cast<size_t>(shape.rows) * sizeof(float)));
  }
  if (emit_sum) {
    ASSERT_TRUE(
        d_sum.Allocate(static_cast<size_t>(shape.rows) * sizeof(float)));
  }

  ASSERT_EQ(cudaMemcpy(d_x.ptr, x_bf16.data(), total * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  if (!rot_d.empty()) {
    ASSERT_EQ(cudaMemcpy(d_rot_d.ptr, rot_d.data(),
                         rot_d.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  if (!rot_m.empty()) {
    ASSERT_EQ(cudaMemcpy(d_rot_m.ptr, rot_m.data(),
                         rot_m.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  ASSERT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologue(
          &shape, d_x.ptr,
          shape.d > 0 ? static_cast<const float*>(d_rot_d.ptr) : nullptr,
          shape.two_stage != 0 ? static_cast<const float*>(d_rot_m.ptr)
                               : nullptr,
          d_act.ptr, emit_scale ? static_cast<float*>(d_scale.ptr) : nullptr,
          emit_sum ? static_cast<float*>(d_sum.ptr) : nullptr,
          /*stream=*/nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> got_act(total);
  std::vector<float> got_scale(emit_scale ? static_cast<size_t>(shape.rows)
                                          : 0);
  std::vector<float> got_sum(emit_sum ? static_cast<size_t>(shape.rows) : 0);
  ASSERT_EQ(cudaMemcpy(got_act.data(), d_act.ptr, total * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  if (emit_scale) {
    ASSERT_EQ(cudaMemcpy(got_scale.data(), d_scale.ptr,
                         static_cast<size_t>(shape.rows) * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  if (emit_sum) {
    ASSERT_EQ(cudaMemcpy(got_sum.data(), d_sum.ptr,
                         static_cast<size_t>(shape.rows) * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }

  const ref::Shape ref_shape = {shape.rows,      shape.input_size, shape.d,
                                shape.two_stage, shape.quant,      shape.emit};
  const ref::Output expected = ref::RunPrologue(
      ref_shape, x_bf16.data(), shape.d > 0 ? rot_d.data() : nullptr,
      shape.two_stage != 0 ? rot_m.data() : nullptr);

  for (int32_t r = 0; r < shape.rows; ++r) {
    if (emit_scale) {
      ASSERT_EQ(FloatBits(got_scale[static_cast<size_t>(r)]),
                FloatBits(expected.row_scale[static_cast<size_t>(r)]))
          << "row_scale mismatch at row " << r;
    }
    if (emit_sum) {
      ASSERT_EQ(FloatBits(got_sum[static_cast<size_t>(r)]),
                FloatBits(expected.row_sum[static_cast<size_t>(r)]))
          << "row_sum mismatch at row " << r;
    }
  }
  for (size_t i = 0; i < total; ++i) {
    ASSERT_EQ(got_act[i], expected.activation_bf16[i])
        << "activation mismatch at element " << i;
  }

  if (check_transpose_control) {
    if (shape.d > 1) {
      const std::vector<float> rot_d_t = TransposeMatrix(rot_d, shape.d);
      const ref::Output transposed =
          ref::RunPrologue(ref_shape, x_bf16.data(), rot_d_t.data(),
                           shape.two_stage != 0 ? rot_m.data() : nullptr);
      EXPECT_NE(got_act, transposed.activation_bf16)
          << "rot_d transpose control failed to differ";
    }
    if (shape.two_stage != 0 && shape.input_size / shape.d > 1) {
      const int32_t m = shape.input_size / shape.d;
      const std::vector<float> rot_m_t = TransposeMatrix(rot_m, m);
      const ref::Output transposed = ref::RunPrologue(
          ref_shape, x_bf16.data(), rot_d.data(), rot_m_t.data());
      EXPECT_NE(got_act, transposed.activation_bf16)
          << "rot_m transpose control failed to differ";
    }
  }
}

TEST(RotatedLinearPrologueTest, SupportsMatchesContract) {
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(nullptr));
  const LiteRtNvidiaRotatedLinearPrologueShape valid = {
      8,
      128,
      16,
      1,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitDequantized};
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearPrologueSupports(&valid));

  LiteRtNvidiaRotatedLinearPrologueShape bad = valid;
  bad.rows = 0;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad = valid;
  bad.input_size = 0;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad = valid;
  bad.input_size = 8193;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad = valid;
  bad.d = 0;
  bad.two_stage = 1;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad = valid;
  bad.d = 257;
  bad.input_size = 257;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad = valid;
  bad.input_size = 8192;
  bad.d = 16;
  bad.two_stage = 1;  // m = 512 > 256
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad.two_stage = 0;  // 1-stage permits m > 256
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad = valid;
  bad.quant = 3;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
  bad = valid;
  bad.emit = 2;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueSupports(&bad));
}

TEST(RotatedLinearPrologueTest, InvalidArgumentsReturnInvalidValue) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  const LiteRtNvidiaRotatedLinearPrologueShape shape = {
      1,
      64,
      8,
      1,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitDequantized};
  ScopedDeviceBuffer d_buf;
  ASSERT_TRUE(d_buf.Allocate(256));
  auto* fp = static_cast<float*>(d_buf.ptr);

  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(nullptr, d_buf.ptr, fp, fp,
                                                    d_buf.ptr, fp, fp, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(&shape, nullptr, fp, fp,
                                                    d_buf.ptr, fp, fp, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                &shape, d_buf.ptr, nullptr, fp, d_buf.ptr, fp, fp, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                &shape, d_buf.ptr, fp, nullptr, d_buf.ptr, fp, fp, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(&shape, d_buf.ptr, fp, fp,
                                                    nullptr, fp, fp, nullptr),
            cudaErrorInvalidValue);
  // row_scale and row_sum are optional outputs (nullptr skips their writes).
  ScopedDeviceBuffer d_act;
  ASSERT_TRUE(d_act.Allocate(256));
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                &shape, d_buf.ptr, fp, fp, d_act.ptr, nullptr, fp, nullptr),
            cudaSuccess);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                &shape, d_buf.ptr, fp, fp, d_act.ptr, fp, nullptr, nullptr),
            cudaSuccess);
  EXPECT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologue(
          &shape, d_buf.ptr, fp, fp, d_act.ptr, nullptr, nullptr, nullptr),
      cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(RotatedLinearPrologueTest, BitExactAcrossRowCountsModesAndRotations) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  struct DimCase {
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
  };
  const DimCase dim_cases[] = {
      {96, 0, 0},    // no rotation
      {64, 64, 0},   // 1-stage, m == 1
      {96, 16, 0},   // 1-stage, m == 6
      {600, 2, 0},   // 1-stage, m == 300 > 256 (multi-strip QuantAll)
      {128, 16, 1},  // 2-stage power-of-two
      {108, 12, 1},  // 2-stage non-power-of-two
  };
  const int32_t row_counts[] = {1, 3, 8, 128, 257};
  const int32_t quants[] = {kLiteRtNvidiaRotatedLinearQuantNone,
                            kLiteRtNvidiaRotatedLinearQuantMain,
                            kLiteRtNvidiaRotatedLinearQuantAll};
  const int32_t emits[] = {kLiteRtNvidiaRotatedLinearEmitDequantized,
                           kLiteRtNvidiaRotatedLinearEmitInteger};

  DeterministicRng rng(2026u);
  for (const DimCase& dc : dim_cases) {
    const std::vector<float> rot_d =
        dc.d > 0 ? MakeNonSymmetricMatrix(dc.d, 300u + dc.d)
                 : std::vector<float>{};
    const int32_t m = dc.d > 0 ? dc.input_size / dc.d : 0;
    const std::vector<float> rot_m = dc.two_stage != 0
                                         ? MakeNonSymmetricMatrix(m, 500u + m)
                                         : std::vector<float>{};
    for (int32_t rows : row_counts) {
      // Keep large row counts focused on representative dims to stay brisk.
      if (rows > 8 && dc.input_size == 600) continue;
      std::vector<uint16_t> x(static_cast<size_t>(rows) * dc.input_size);
      for (uint16_t& v : x) {
        v = ref::FloatToBf16Bits(rng.NextSigned() * 3.5f);
      }
      for (int32_t quant : quants) {
        for (int32_t emit : emits) {
          SCOPED_TRACE(::testing::Message()
                       << "rows=" << rows << " I=" << dc.input_size
                       << " d=" << dc.d << " two_stage=" << dc.two_stage
                       << " quant=" << quant << " emit=" << emit);
          const LiteRtNvidiaRotatedLinearPrologueShape shape = {
              rows, dc.input_size, dc.d, dc.two_stage, quant, emit};
          RunAndCheckBitExact(shape, x, rot_d, rot_m,
                              /*check_transpose_control=*/rows == 3);
        }
      }
    }
  }
}

TEST(RotatedLinearPrologueTest, EdgeRowsAndOddDimsBitExact) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  constexpr int32_t kRows = 5;
  constexpr int32_t kInput = 64;
  constexpr int32_t kD = 8;
  constexpr int32_t kM = kInput / kD;

  std::vector<uint16_t> x(static_cast<size_t>(kRows) * kInput, 0);
  // Row 0: all zeros (including -0.0bf16).
  x[1] = 0x8000u;
  // Row 1: all positive.
  for (int32_t k = 0; k < kInput; ++k) {
    x[static_cast<size_t>(1) * kInput + k] =
        ref::FloatToBf16Bits(0.25f + 0.125f * static_cast<float>(k % 16));
  }
  // Row 2: all negative.
  for (int32_t k = 0; k < kInput; ++k) {
    x[static_cast<size_t>(2) * kInput + k] =
        ref::FloatToBf16Bits(-0.25f - 0.125f * static_cast<float>(k % 16));
  }
  // Row 3: large outlier with tiny interior values.
  for (int32_t k = 0; k < kInput; ++k) {
    x[static_cast<size_t>(3) * kInput + k] =
        ref::FloatToBf16Bits(k == 17 ? -120.0f : (k == 41 ? 1.5f : 0.0625f));
  }
  // Row 4: exact tie-to-even integers/half-integers in [-128, 127].
  x[static_cast<size_t>(4) * kInput + 0] = ref::FloatToBf16Bits(-128.0f);
  x[static_cast<size_t>(4) * kInput + 1] = ref::FloatToBf16Bits(127.0f);
  const float ties[6] = {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f};
  for (int32_t k = 2; k < kInput; ++k) {
    x[static_cast<size_t>(4) * kInput + k] = ref::FloatToBf16Bits(ties[k % 6]);
  }

  const std::vector<float> rot_d = MakeNonSymmetricMatrix(kD, 701u);
  const std::vector<float> rot_m = MakeNonSymmetricMatrix(kM, 702u);

  for (int32_t quant : {kLiteRtNvidiaRotatedLinearQuantNone,
                        kLiteRtNvidiaRotatedLinearQuantMain,
                        kLiteRtNvidiaRotatedLinearQuantAll}) {
    for (int32_t emit : {kLiteRtNvidiaRotatedLinearEmitDequantized,
                         kLiteRtNvidiaRotatedLinearEmitInteger}) {
      // Unrotated edge rows (directly exercises exact tie-to-even in
      // quantizer).
      RunAndCheckBitExact({kRows, kInput, 0, 0, quant, emit}, x, {}, {});
      // Two-stage rotated edge rows.
      RunAndCheckBitExact({kRows, kInput, kD, 1, quant, emit}, x, rot_d, rot_m,
                          /*check_transpose_control=*/true);
    }
  }

  // Tiny / odd dimensions: I = 1 (unrotated and rotated), I = 7, I = 15 (5x3).
  const std::vector<uint16_t> x1 = {ref::FloatToBf16Bits(-1.75f),
                                    ref::FloatToBf16Bits(0.0f),
                                    ref::FloatToBf16Bits(2.25f)};
  const std::vector<float> r1_d = {1.25f};
  const std::vector<float> r1_m = {-0.75f};
  RunAndCheckBitExact({3, 1, 0, 0, kLiteRtNvidiaRotatedLinearQuantMain,
                       kLiteRtNvidiaRotatedLinearEmitDequantized},
                      x1, {}, {});
  RunAndCheckBitExact({3, 1, 1, 1, kLiteRtNvidiaRotatedLinearQuantAll,
                       kLiteRtNvidiaRotatedLinearEmitInteger},
                      x1, r1_d, r1_m);

  DeterministicRng rng(991u);
  std::vector<uint16_t> x7(3 * 7);
  for (uint16_t& v : x7) v = ref::FloatToBf16Bits(rng.NextSigned() * 2.0f);
  RunAndCheckBitExact({3, 7, 0, 0, kLiteRtNvidiaRotatedLinearQuantMain,
                       kLiteRtNvidiaRotatedLinearEmitDequantized},
                      x7, {}, {});

  std::vector<uint16_t> x15(3 * 15);
  for (uint16_t& v : x15) v = ref::FloatToBf16Bits(rng.NextSigned() * 2.0f);
  RunAndCheckBitExact({3, 15, 5, 1, kLiteRtNvidiaRotatedLinearQuantAll,
                       kLiteRtNvidiaRotatedLinearEmitDequantized},
                      x15, MakeNonSymmetricMatrix(5, 811u),
                      MakeNonSymmetricMatrix(3, 812u),
                      /*check_transpose_control=*/true);
}

TEST(RotatedLinearPrologueTest, MaxInputSizeOptInSharedMemoryBitExact) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  // I = 8192 with rotation requires 2 * 8192 * 4 = 65,536 bytes dynamic shared
  // memory (> 48 KiB default), exercising EnsureDynamicSharedMemory opt-in.
  constexpr int32_t kRows = 2;
  constexpr int32_t kInput = 8192;
  DeterministicRng rng(12345u);
  std::vector<uint16_t> x(static_cast<size_t>(kRows) * kInput);
  for (uint16_t& v : x) {
    v = ref::FloatToBf16Bits(rng.NextSigned() * 2.5f);
  }

  // Two-stage: d = 64, m = 128.
  const std::vector<float> rot_d64 = MakeNonSymmetricMatrix(64, 901u);
  const std::vector<float> rot_m128 = MakeNonSymmetricMatrix(128, 902u);
  for (int32_t quant : {kLiteRtNvidiaRotatedLinearQuantMain,
                        kLiteRtNvidiaRotatedLinearQuantAll}) {
    for (int32_t emit : {kLiteRtNvidiaRotatedLinearEmitDequantized,
                         kLiteRtNvidiaRotatedLinearEmitInteger}) {
      RunAndCheckBitExact(
          {kRows, kInput, 64, 1, quant, emit}, x, rot_d64, rot_m128,
          /*check_transpose_control=*/quant ==
                  kLiteRtNvidiaRotatedLinearQuantMain &&
              emit == kLiteRtNvidiaRotatedLinearEmitDequantized);
    }
  }

  // Single-stage with m = 512 > 256 (two strips) at max I = 8192.
  const std::vector<float> rot_d16 = MakeNonSymmetricMatrix(16, 903u);
  RunAndCheckBitExact({1, kInput, 16, 0, kLiteRtNvidiaRotatedLinearQuantAll,
                       kLiteRtNvidiaRotatedLinearEmitDequantized},
                      std::vector<uint16_t>(x.begin(), x.begin() + kInput),
                      rot_d16, {},
                      /*check_transpose_control=*/true);
}

TEST(RotatedLinearPrologueTest, OptimizedPathsAndNullableOutputsBitExact) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  struct PowerCase {
    int32_t rows;
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
  };
  const PowerCase cases[] = {
      // Unrotated vectorized & scalar tiers (d == 0).
      {3, 2048, 0, 0},
      {3, 4096, 0, 0},
      {2, 8192, 0, 0},
      // Padded odd-stride4 fast path (d == 16).
      {3, 256, 16, 0},
      {3, 256, 16, 1},
      // Swizzled 256-thread fast path: 1b x 4o, 2b x 4o, 2b x 8o + Stage m.
      {3, 512, 32, 1},
      {3, 2048, 64, 0},
      {3, 2048, 64, 1},
      {2, 4096, 64, 0},
      {2, 4096, 64, 1},
      // Swizzled 512-thread fast path (I == 8192, extended dynamic smem).
      {2, 8192, 128, 0},
      {2, 8192, 128, 1},
      {1, 8192, 256, 0},
      {1, 8192, 256, 1},
  };
  const struct {
    bool emit_scale;
    bool emit_sum;
  } output_modes[] = {
      {false, false},
      {false, true},
      {true, true},
  };

  DeterministicRng rng(4242u);
  for (const PowerCase& pc : cases) {
    std::vector<uint16_t> x(static_cast<size_t>(pc.rows) * pc.input_size);
    for (uint16_t& v : x) {
      v = ref::FloatToBf16Bits(rng.NextSigned() * 3.0f);
    }
    const std::vector<float> rot_d =
        pc.d > 0 ? MakeNonSymmetricMatrix(pc.d, 1100u + pc.d)
                 : std::vector<float>{};
    const int32_t m = pc.d > 0 ? pc.input_size / pc.d : 0;
    const std::vector<float> rot_m = pc.two_stage != 0
                                         ? MakeNonSymmetricMatrix(m, 1200u + m)
                                         : std::vector<float>{};
    for (int32_t quant : {kLiteRtNvidiaRotatedLinearQuantNone,
                          kLiteRtNvidiaRotatedLinearQuantMain}) {
      for (const auto& om : output_modes) {
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << pc.rows << " I=" << pc.input_size
                     << " d=" << pc.d << " two_stage=" << pc.two_stage
                     << " quant=" << quant << " emit_scale=" << om.emit_scale
                     << " emit_sum=" << om.emit_sum);
        const LiteRtNvidiaRotatedLinearPrologueShape shape = {
            pc.rows, pc.input_size,
            pc.d,    pc.two_stage,
            quant,   kLiteRtNvidiaRotatedLinearEmitDequantized};
        RunAndCheckBitExact(shape, x, rot_d, rot_m,
                            /*check_transpose_control=*/false, om.emit_scale,
                            om.emit_sum);
      }
    }
  }
}

TEST(RotatedLinearPrologueTest, BenchmarkPowerOfTwoShapes) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  struct BenchCase {
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
  };
  const BenchCase cases[] = {
      {2048, 0, 0},   {2048, 64, 0},  {2048, 64, 1},  {4096, 0, 0},
      {4096, 64, 0},  {4096, 64, 1},  {8192, 0, 0},   {8192, 128, 0},
      {8192, 128, 1}, {8192, 256, 0}, {8192, 256, 1},
  };
  constexpr int32_t kRowCounts[] = {1, 1024};
  constexpr int kWarmupIters = 10;
  constexpr int kTimedIters = 100;
  constexpr size_t kMaxElems = static_cast<size_t>(1024) * 8192;
  constexpr size_t kMaxRotElems = static_cast<size_t>(256) * 256;

  ScopedDeviceBuffer d_x;
  ScopedDeviceBuffer d_act;
  ScopedDeviceBuffer d_rot_out;
  ScopedDeviceBuffer d_tile_ranges;
  ScopedDeviceBuffer d_rot_d;
  ScopedDeviceBuffer d_rot_m;
  ASSERT_TRUE(d_x.Allocate(kMaxElems * sizeof(uint16_t)));
  ASSERT_TRUE(d_act.Allocate(kMaxElems * sizeof(uint16_t)));
  ASSERT_TRUE(d_rot_out.Allocate(kMaxElems * sizeof(float)));
  ASSERT_TRUE(d_tile_ranges.Allocate(static_cast<size_t>(1024) * 64 * 2 *
                                     sizeof(float)));
  ASSERT_TRUE(d_rot_d.Allocate(kMaxRotElems * sizeof(float)));
  ASSERT_TRUE(d_rot_m.Allocate(kMaxRotElems * sizeof(float)));

  DeterministicRng rng(202604u);
  std::vector<uint16_t> h_x(kMaxElems);
  for (uint16_t& v : h_x) {
    v = ref::FloatToBf16Bits(rng.NextSigned() * 2.0f);
  }
  ASSERT_EQ(cudaMemcpy(d_x.ptr, h_x.data(), kMaxElems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  ScopedStream stream;
  ScopedEvent start;
  ScopedEvent stop;
  ASSERT_TRUE(stream.Create());
  ASSERT_TRUE(start.Create());
  ASSERT_TRUE(stop.Create());

  std::printf(
      "\n[RotatedLinearPrologue Benchmark] quant=kMain emit=0 "
      "(%d warmup, %d timed launches):\n",
      kWarmupIters, kTimedIters);
  for (const BenchCase& bc : cases) {
    if (bc.d > 0) {
      const std::vector<float> rot_d =
          MakeNonSymmetricMatrix(bc.d, 3000u + bc.d);
      ASSERT_EQ(
          cudaMemcpy(d_rot_d.ptr, rot_d.data(), rot_d.size() * sizeof(float),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
    }
    if (bc.two_stage != 0) {
      const int32_t m = bc.input_size / bc.d;
      const std::vector<float> rot_m = MakeNonSymmetricMatrix(m, 4000u + m);
      ASSERT_EQ(
          cudaMemcpy(d_rot_m.ptr, rot_m.data(), rot_m.size() * sizeof(float),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
    }
    for (int32_t rows : kRowCounts) {
      const LiteRtNvidiaRotatedLinearPrologueShape shape = {
          rows,
          bc.input_size,
          bc.d,
          bc.two_stage,
          kLiteRtNvidiaRotatedLinearQuantMain,
          kLiteRtNvidiaRotatedLinearEmitDequantized};
      ASSERT_TRUE(LiteRtNvidiaRotatedLinearPrologueSupports(&shape));
      const float* rd_ptr =
          bc.d > 0 ? static_cast<const float*>(d_rot_d.ptr) : nullptr;
      const float* rm_ptr =
          bc.two_stage != 0 ? static_cast<const float*>(d_rot_m.ptr) : nullptr;

      for (int i = 0; i < kWarmupIters; ++i) {
        ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                      &shape, d_x.ptr, rd_ptr, rm_ptr, d_act.ptr, nullptr,
                      nullptr, stream.stream),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

      ASSERT_EQ(cudaEventRecord(start.event, stream.stream), cudaSuccess);
      for (int i = 0; i < kTimedIters; ++i) {
        ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                      &shape, d_x.ptr, rd_ptr, rm_ptr, d_act.ptr, nullptr,
                      nullptr, stream.stream),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaEventRecord(stop.event, stream.stream), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop.event), cudaSuccess);

      float elapsed_ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&elapsed_ms, start.event, stop.event),
                cudaSuccess);
      const float us_per_launch =
          (elapsed_ms * 1000.0f) / static_cast<float>(kTimedIters);
      std::printf("  rows=%4d I=%4d d=%3d m=%3d two_stage=%d : %7.2f us/launch",
                  rows, bc.input_size, bc.d,
                  bc.d > 0 ? (bc.input_size / bc.d) : 0, bc.two_stage,
                  us_per_launch);
      if (bc.d > 0) {
        const LiteRtNvidiaRotatedLinearRotationShape rot_shape = {
            rows, bc.input_size, bc.d, bc.two_stage,
            kLiteRtNvidiaRotatedLinearRotationOutFp32};
        const int32_t auto_tiles =
            LiteRtNvidiaRotatedLinearRotationTiles(&rot_shape);
        auto time_launch_a = [&](int32_t tile_count) -> float {
          for (int i = 0; i < kWarmupIters; ++i) {
            EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(
                          &rot_shape, d_x.ptr, rd_ptr, rm_ptr, d_rot_out.ptr,
                          static_cast<float*>(d_tile_ranges.ptr), tile_count,
                          stream.stream),
                      cudaSuccess);
          }
          EXPECT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
          EXPECT_EQ(cudaEventRecord(start.event, stream.stream), cudaSuccess);
          for (int i = 0; i < kTimedIters; ++i) {
            EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(
                          &rot_shape, d_x.ptr, rd_ptr, rm_ptr, d_rot_out.ptr,
                          static_cast<float*>(d_tile_ranges.ptr), tile_count,
                          stream.stream),
                      cudaSuccess);
          }
          EXPECT_EQ(cudaEventRecord(stop.event, stream.stream), cudaSuccess);
          EXPECT_EQ(cudaEventSynchronize(stop.event), cudaSuccess);
          float ms = 0.0f;
          EXPECT_EQ(cudaEventElapsedTime(&ms, start.event, stop.event),
                    cudaSuccess);
          return (ms * 1000.0f) / static_cast<float>(kTimedIters);
        };
        const float auto_us = time_launch_a(auto_tiles);
        std::printf(" | launchA(t=%2d)=%7.2f us", auto_tiles, auto_us);
        if (auto_tiles > 1) {
          const float one_us = time_launch_a(1);
          std::printf(" | launchA(t= 1)=%7.2f us", one_us);
        }
      }
      std::printf("\n");
    }
  }
  std::fflush(stdout);
}

struct ScopedForcedRotationTiles {
  explicit ScopedForcedRotationTiles(int32_t tiles) {
    LiteRtNvidiaSetRotatedLinearRotationTilesForTest(tiles);
  }
  ~ScopedForcedRotationTiles() {
    LiteRtNvidiaSetRotatedLinearRotationTilesForTest(0);
  }
};

TEST(RotatedLinearPrologueTest, TiledRotationSupportsAndValidationContract) {
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearRotationSupports(nullptr));
  const LiteRtNvidiaRotatedLinearRotationShape valid = {
      1, 2048, 64, 1, kLiteRtNvidiaRotatedLinearRotationOutFp32};
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearRotationSupports(&valid));
  EXPECT_GT(LiteRtNvidiaRotatedLinearRotationTiles(&valid), 1);

  LiteRtNvidiaRotatedLinearRotationShape bad = valid;
  bad.d = 0;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearRotationSupports(&bad));
  EXPECT_EQ(LiteRtNvidiaRotatedLinearRotationTiles(&bad), 0);
  bad = valid;
  bad.rows = 0;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearRotationSupports(&bad));
  bad = valid;
  bad.out_format = 2;
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearRotationSupports(&bad));
  bad = valid;
  bad.input_size = 8192;
  bad.d = 16;
  bad.two_stage = 1;  // m = 512 > 256
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearRotationSupports(&bad));
  bad.two_stage = 0;
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearRotationSupports(&bad));

  // Rows > 8 automatically uses 1 tile.
  LiteRtNvidiaRotatedLinearRotationShape many_rows = valid;
  many_rows.rows = 9;
  EXPECT_EQ(LiteRtNvidiaRotatedLinearRotationTiles(&many_rows), 1);

  if (!HaveGpu()) return;
  ScopedDeviceBuffer d_x, d_out, d_rot, d_ranges;
  ASSERT_TRUE(d_x.Allocate(1024));
  ASSERT_TRUE(d_out.Allocate(1024));
  ASSERT_TRUE(d_rot.Allocate(1024));
  ASSERT_TRUE(d_ranges.Allocate(1024));
  ASSERT_EQ(cudaMemset(d_x.ptr, 0, 1024), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_rot.ptr, 0, 1024), cudaSuccess);
  auto* fp_rot = static_cast<const float*>(d_rot.ptr);
  auto* fp_ranges = static_cast<float*>(d_ranges.ptr);
  const LiteRtNvidiaRotatedLinearRotationShape small_bf16 = {
      1, 64, 8, 1, kLiteRtNvidiaRotatedLinearRotationOutBf16};
  const LiteRtNvidiaRotatedLinearRotationShape small_fp32 = {
      1, 64, 8, 1, kLiteRtNvidiaRotatedLinearRotationOutFp32};
  // Out-of-place only: reject output == x.
  EXPECT_EQ(
      LiteRtNvidiaLaunchRotatedLinearRotation(
          &small_bf16, d_x.ptr, fp_rot, fp_rot, d_x.ptr, nullptr, 0, nullptr),
      cudaErrorInvalidValue);
  // tile_ranges must be nullptr in BF16 mode.
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(&small_bf16, d_x.ptr,
                                                    fp_rot, fp_rot, d_out.ptr,
                                                    fp_ranges, 0, nullptr),
            cudaErrorInvalidValue);
  // Missing rot_m when two_stage == 1.
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(&small_bf16, d_x.ptr,
                                                    fp_rot, nullptr, d_out.ptr,
                                                    nullptr, 0, nullptr),
            cudaErrorInvalidValue);
  // Explicit tiles bounds check: d = 8 -> max_tiles = 2.
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(&small_fp32, d_x.ptr,
                                                    fp_rot, fp_rot, d_out.ptr,
                                                    fp_ranges, -1, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(&small_fp32, d_x.ptr,
                                                    fp_rot, fp_rot, d_out.ptr,
                                                    fp_ranges, 3, nullptr),
            cudaErrorInvalidValue);
  // Valid explicit tiles (without global override).
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(&small_fp32, d_x.ptr,
                                                    fp_rot, fp_rot, d_out.ptr,
                                                    fp_ranges, 2, nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// The plan is host arithmetic over the shape, the tile count, the operands'
// alignment and the shared-memory budget; it reads none of the operands.
TEST(RotatedLinearPrologueTest, TiledRotationPlanContract) {
  alignas(16) static unsigned char storage[64];
  const void* x = storage;
  const float* rot = reinterpret_cast<const float*>(storage + 16);
  const void* out = storage + 32;
  constexpr size_t kMax = size_t{64} * 1024;
  constexpr int32_t kFp32 = kLiteRtNvidiaRotatedLinearRotationOutFp32;
  constexpr int32_t kBf16 = kLiteRtNvidiaRotatedLinearRotationOutBf16;
  LiteRtNvidiaRotatedLinearRotationPlan plan = {};

  // I = 2048 = 32 x 64 in 10 tiles: 16 float4 columns, a tile at most 2 of
  // them. Row and stage-d tile: 32 * (16 + 3) float4; this tile's rot_d rows:
  // 8 * 17; rot_m: 32 * 9.
  const LiteRtNvidiaRotatedLinearRotationShape two_stage = {1, 2048, 64, 1,
                                                            kFp32};
  ASSERT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                    out, 10, kMax, &plan));
  EXPECT_EQ(plan.swizzle, 1);
  EXPECT_EQ(plan.small_cta, 1);
  EXPECT_EQ(plan.x_stride4, 16);
  EXPECT_EQ(plan.tile_stride4, 3);
  EXPECT_EQ(plan.rd_stride4, 17);
  EXPECT_EQ(plan.rm_stride4, 9);
  EXPECT_EQ(plan.smem_bytes, 16512u);

  // A smaller budget drops rot_m, then rot_d, then the stride padding.
  ASSERT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                    out, 10, 11904, &plan));
  EXPECT_EQ(plan.rd_stride4, 17);
  EXPECT_EQ(plan.rm_stride4, 0);
  EXPECT_EQ(plan.smem_bytes, 11904u);
  ASSERT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                    out, 10, 9728, &plan));
  EXPECT_EQ(plan.tile_stride4, 3);
  EXPECT_EQ(plan.rd_stride4, 0);
  EXPECT_EQ(plan.rm_stride4, 0);
  EXPECT_EQ(plan.smem_bytes, 9728u);
  ASSERT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                    out, 10, 9727, &plan));
  EXPECT_EQ(plan.tile_stride4, 2);
  EXPECT_EQ(plan.rd_stride4, 0);
  EXPECT_EQ(plan.smem_bytes, 9216u);
  // The row and the tile alone exceed the budget; the plan is left as it was.
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                     out, 10, 9215, &plan));
  EXPECT_EQ(plan.smem_bytes, 9216u);

  // One stage: no stage-d tile and no rot_m; one tile is not a small CTA.
  const LiteRtNvidiaRotatedLinearRotationShape one_stage = {1, 2048, 64, 0,
                                                            kFp32};
  ASSERT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(&one_stage, x, rot, nullptr,
                                                    out, 1, kMax, &plan));
  EXPECT_EQ(plan.small_cta, 0);
  EXPECT_EQ(plan.tile_stride4, 0);
  EXPECT_EQ(plan.rd_stride4, 17);
  EXPECT_EQ(plan.rm_stride4, 0);
  EXPECT_EQ(plan.smem_bytes, size_t{32} * 16 * 16 + size_t{64} * 17 * 16);

  // d = 24 is not a multiple of 32: odd strides instead of the swizzle.
  const LiteRtNvidiaRotatedLinearRotationShape unswizzled = {1, 240, 24, 0,
                                                             kFp32};
  ASSERT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(
      &unswizzled, x, rot, nullptr, out, 2, kMax, &plan));
  EXPECT_EQ(plan.swizzle, 0);
  EXPECT_EQ(plan.x_stride4, 7);

  // The budget is clamped to the kernels' maximum: the largest shape fits it
  // exactly without padding or staged matrices, and not the default 44 KiB.
  const LiteRtNvidiaRotatedLinearRotationShape largest = {1, 8192, 128, 1,
                                                          kFp32};
  ASSERT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(
      &largest, x, rot, rot, out, 1, static_cast<size_t>(-1), &plan));
  EXPECT_EQ(plan.x_stride4, 32);
  EXPECT_EQ(plan.tile_stride4, 32);
  EXPECT_EQ(plan.rd_stride4, 0);
  EXPECT_EQ(plan.rm_stride4, 0);
  EXPECT_EQ(plan.smem_bytes, kMax);
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(
      &largest, x, rot, rot, out, 1, size_t{44} * 1024, &plan));

  // Where the vectorized body does not apply.
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                     out, 10, kMax, nullptr));
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(nullptr, x, rot, rot, out,
                                                     10, kMax, &plan));
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(
      &two_stage, x, rot, nullptr, out, 10, kMax, &plan));
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                     out, 0, kMax, &plan));
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(&two_stage, x, rot, rot,
                                                     out, 17, kMax, &plan));
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(
      &two_stage, storage + 4, rot, rot, out, 10, kMax, &plan));
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(
      &two_stage, x, reinterpret_cast<const float*>(storage + 8), rot, out, 10,
      kMax, &plan));
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(
      &two_stage, x, rot, reinterpret_cast<const float*>(storage + 8), out, 10,
      kMax, &plan));
  // FP32 rows are stored as float4, BF16 rows as four values in 8 bytes.
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(
      &two_stage, x, rot, rot, storage + 40, 10, kMax, &plan));
  LiteRtNvidiaRotatedLinearRotationShape bf16 = two_stage;
  bf16.out_format = kBf16;
  EXPECT_TRUE(LiteRtNvidiaPlanRotatedLinearRotation(
      &bf16, x, rot, rot, storage + 40, 10, kMax, &plan));
  const LiteRtNvidiaRotatedLinearRotationShape odd_d = {1, 60, 6, 0, kFp32};
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(&odd_d, x, rot, nullptr,
                                                     out, 1, kMax, &plan));
  const LiteRtNvidiaRotatedLinearRotationShape odd_m = {1, 384, 64, 1, kFp32};
  EXPECT_FALSE(LiteRtNvidiaPlanRotatedLinearRotation(&odd_m, x, rot, rot, out,
                                                     1, kMax, &plan));
}

TEST(RotatedLinearPrologueTest, TiledRotationFp32MatchesReferenceBitForBit) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  struct DimCase {
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
  };
  const DimCase dim_cases[] = {
      {64, 1, 1},      // 2-stage, d == 1 (max_tiles == 1)
      {64, 64, 0},     // 1-stage, m == 1, d % 32 == 0
      {96, 16, 0},     // 1-stage, d % 4 == 0, non-swizzled
      {128, 16, 1},    // 2-stage, d % 4 == 0, m % 4 == 0
      {108, 12, 1},    // 2-stage, d % 4 == 0, m = 9 (not % 4 -> general path)
      {15, 5, 1},      // 2-stage, odd d and m
      {35, 7, 0},      // 1-stage, odd d and m
      {60, 10, 1},     // 2-stage, even non-%4 d and m
      {1600, 40, 0},   // 1-stage, non-swizzled 256-thread vector path
      {1600, 40, 1},   // 2-stage, non-swizzled 256-thread vector path
      {1785, 35, 1},   // 2-stage, 256-thread scalar general path
      {2048, 64, 1},   // multi-tile decode swizzled (d=64, m=32)
      {2048, 256, 1},  // 2-stage, d == 256 (max factor)
      {4096, 64, 1},   // multi-tile decode swizzled (d=64, m=64)
      {8192, 128, 0},  // 1-stage max I
      {8192, 128, 1},  // 2-stage max I (d=128, m=64)
  };
  const int32_t row_counts[] = {1, 2, 8};

  DeterministicRng rng(202607u);
  for (const DimCase& dc : dim_cases) {
    const int32_t m = dc.input_size / dc.d;
    const std::vector<float> rot_d = MakeNonSymmetricMatrix(dc.d, 6100u + dc.d);
    const std::vector<float> rot_m = dc.two_stage != 0
                                         ? MakeNonSymmetricMatrix(m, 6200u + m)
                                         : std::vector<float>{};
    ScopedDeviceBuffer d_rd;
    ScopedDeviceBuffer d_rm;
    ASSERT_TRUE(d_rd.Allocate(rot_d.size() * sizeof(float)));
    ASSERT_EQ(cudaMemcpy(d_rd.ptr, rot_d.data(), rot_d.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    if (!rot_m.empty()) {
      ASSERT_TRUE(d_rm.Allocate(rot_m.size() * sizeof(float)));
      ASSERT_EQ(cudaMemcpy(d_rm.ptr, rot_m.data(), rot_m.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    for (const int32_t rows : row_counts) {
      if (dc.input_size >= 4096 && rows == 2) continue;
      const size_t total =
          static_cast<size_t>(rows) * static_cast<size_t>(dc.input_size);
      std::vector<uint16_t> h_x(total);
      for (uint16_t& v : h_x) {
        v = ref::FloatToBf16Bits(rng.NextSigned() * 3.0f + 0.5f);
      }
      ScopedDeviceBuffer d_x;
      ScopedDeviceBuffer d_out;
      ASSERT_TRUE(d_x.Allocate(total * sizeof(uint16_t)));
      ASSERT_TRUE(d_out.Allocate(total * sizeof(float)));
      ASSERT_EQ(cudaMemcpy(d_x.ptr, h_x.data(), total * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      // Test 1 tile, automatic tiling, and explicit multi-tile splits
      // including > 16 tiles (both non-multiple and multiple of 16).
      const int32_t tile_modes[] = {0, 1, 2, 7, 20, 32};
      const int32_t max_tiles = (dc.d & 3) == 0 ? (dc.d / 4) : dc.d;
      for (const int32_t forced : tile_modes) {
        const LiteRtNvidiaRotatedLinearRotationShape shape = {
            rows, dc.input_size, dc.d, dc.two_stage,
            kLiteRtNvidiaRotatedLinearRotationOutFp32};
        ASSERT_TRUE(LiteRtNvidiaRotatedLinearRotationSupports(&shape));
        const int32_t explicit_tiles =
            forced > 0 ? std::min(forced, max_tiles) : 0;
        const int32_t tiles =
            explicit_tiles > 0 ? explicit_tiles
                               : LiteRtNvidiaRotatedLinearRotationTiles(&shape);
        ASSERT_GE(tiles, 1);
        const int32_t padded_tiles =
            (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) &
            ~(kLiteRtNvidiaRotatedLinearTileRangePad - 1);

        SCOPED_TRACE(::testing::Message()
                     << "rows=" << rows << " I=" << dc.input_size
                     << " d=" << dc.d << " two_stage=" << dc.two_stage
                     << " forced=" << forced << " tiles=" << tiles);

        ScopedDeviceBuffer d_ranges;
        const size_t range_count =
            static_cast<size_t>(rows) * static_cast<size_t>(padded_tiles) * 2;
        ASSERT_TRUE(d_ranges.Allocate(range_count * sizeof(float)));
        ASSERT_EQ(cudaMemset(d_out.ptr, 0xa5, total * sizeof(float)),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_ranges.ptr, 0xa5, range_count * sizeof(float)),
                  cudaSuccess);

        ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(
                      &shape, d_x.ptr, static_cast<const float*>(d_rd.ptr),
                      dc.two_stage != 0 ? static_cast<const float*>(d_rm.ptr)
                                        : nullptr,
                      d_out.ptr, static_cast<float*>(d_ranges.ptr),
                      explicit_tiles, nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> got_out(total);
        std::vector<float> got_ranges(range_count);
        ASSERT_EQ(cudaMemcpy(got_out.data(), d_out.ptr, total * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(got_ranges.data(), d_ranges.ptr,
                       range_count * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);

        const ref::RotationShape ref_shape = {
            rows, dc.input_size, dc.d, dc.two_stage, ref::kRotationOutFp32};
        const ref::RotationOutput expected = ref::RunRotation(
            ref_shape, h_x.data(), rot_d.data(),
            dc.two_stage != 0 ? rot_m.data() : nullptr, forced);
        ASSERT_EQ(expected.tiles, tiles);
        for (size_t i = 0; i < total; ++i) {
          ASSERT_EQ(FloatBits(got_out[i]), FloatBits(expected.output_fp32[i]))
              << "output mismatch at " << i;
        }
        for (size_t i = 0; i < range_count; ++i) {
          ASSERT_EQ(FloatBits(got_ranges[i]),
                    FloatBits(expected.tile_ranges[i]))
              << "tile_range mismatch at " << i;
        }
        // Verify reducing tile ranges across tiles covers exact row (min, max).
        for (int32_t r = 0; r < rows; ++r) {
          float rmin = 0.0f;
          float rmax = 0.0f;
          for (int32_t k = 0; k < dc.input_size; ++k) {
            const float v = got_out[static_cast<size_t>(r) * dc.input_size + k];
            rmin = std::fmin(rmin, v);
            rmax = std::fmax(rmax, v);
          }
          float tmin = 0.0f;
          float tmax = 0.0f;
          for (int32_t t = 0; t < padded_tiles; ++t) {
            const size_t idx = (static_cast<size_t>(r) * padded_tiles + t) * 2;
            if (t >= tiles) {
              EXPECT_EQ(FloatBits(got_ranges[idx + 0]), 0u)
                  << "row=" << r << " pad=" << t;
              EXPECT_EQ(FloatBits(got_ranges[idx + 1]), 0u)
                  << "row=" << r << " pad=" << t;
            }
            tmin = std::fmin(tmin, got_ranges[idx + 0]);
            tmax = std::fmax(tmax, got_ranges[idx + 1]);
          }
          EXPECT_EQ(FloatBits(tmin), FloatBits(rmin)) << "row=" << r;
          EXPECT_EQ(FloatBits(tmax), FloatBits(rmax)) << "row=" << r;
        }

        // Also check nullable tile_ranges works cleanly.
        if (forced == 0) {
          ASSERT_EQ(
              LiteRtNvidiaLaunchRotatedLinearRotation(
                  &shape, d_x.ptr, static_cast<const float*>(d_rd.ptr),
                  dc.two_stage != 0 ? static_cast<const float*>(d_rm.ptr)
                                    : nullptr,
                  d_out.ptr, /*tile_ranges=*/nullptr, /*tiles=*/0, nullptr),
              cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        }
      }
    }
  }
}

TEST(RotatedLinearPrologueTest, TiledRotationBf16MatchesPrologueBitForBit) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  struct DimCase {
    int32_t rows;
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
  };
  const DimCase cases[] = {
      {1, 64, 16, 0},    {2, 128, 16, 1},  {8, 108, 12, 1},
      {1, 15, 5, 1},     {2, 2048, 64, 1}, {1, 4096, 64, 0},
      {1, 8192, 128, 1}, {16, 256, 32, 1},  // rows > 8
  };

  DeterministicRng rng(998877u);
  for (const DimCase& dc : cases) {
    const int32_t m = dc.input_size / dc.d;
    const size_t total =
        static_cast<size_t>(dc.rows) * static_cast<size_t>(dc.input_size);
    std::vector<uint16_t> h_x(total);
    for (uint16_t& v : h_x) {
      v = ref::FloatToBf16Bits(rng.NextSigned() * 3.5f);
    }
    const std::vector<float> rot_d = MakeNonSymmetricMatrix(dc.d, 7100u + dc.d);
    const std::vector<float> rot_m = dc.two_stage != 0
                                         ? MakeNonSymmetricMatrix(m, 7200u + m)
                                         : std::vector<float>{};

    ScopedDeviceBuffer d_x, d_rd, d_rm, d_pro_out, d_rot_out;
    ASSERT_TRUE(d_x.Allocate(total * sizeof(uint16_t)));
    ASSERT_TRUE(d_rd.Allocate(rot_d.size() * sizeof(float)));
    ASSERT_TRUE(d_pro_out.Allocate(total * sizeof(uint16_t)));
    ASSERT_TRUE(d_rot_out.Allocate(total * sizeof(uint16_t)));
    ASSERT_EQ(cudaMemcpy(d_x.ptr, h_x.data(), total * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_rd.ptr, rot_d.data(), rot_d.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    if (!rot_m.empty()) {
      ASSERT_TRUE(d_rm.Allocate(rot_m.size() * sizeof(float)));
      ASSERT_EQ(cudaMemcpy(d_rm.ptr, rot_m.data(), rot_m.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    const LiteRtNvidiaRotatedLinearPrologueShape pro_shape = {
        dc.rows,
        dc.input_size,
        dc.d,
        dc.two_stage,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    ASSERT_EQ(
        LiteRtNvidiaLaunchRotatedLinearPrologue(
            &pro_shape, d_x.ptr, static_cast<const float*>(d_rd.ptr),
            dc.two_stage != 0 ? static_cast<const float*>(d_rm.ptr) : nullptr,
            d_pro_out.ptr, nullptr, nullptr, nullptr),
        cudaSuccess);

    for (const int32_t forced : {0, 1, 5}) {
      ScopedForcedRotationTiles guard(forced);
      const LiteRtNvidiaRotatedLinearRotationShape rot_shape = {
          dc.rows, dc.input_size, dc.d, dc.two_stage,
          kLiteRtNvidiaRotatedLinearRotationOutBf16};
      ASSERT_EQ(cudaMemset(d_rot_out.ptr, 0x5a, total * sizeof(uint16_t)),
                cudaSuccess);
      ASSERT_EQ(
          LiteRtNvidiaLaunchRotatedLinearRotation(
              &rot_shape, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              dc.two_stage != 0 ? static_cast<const float*>(d_rm.ptr) : nullptr,
              d_rot_out.ptr, nullptr, /*tiles=*/0, nullptr),
          cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> h_pro(total);
      std::vector<uint16_t> h_rot(total);
      ASSERT_EQ(cudaMemcpy(h_pro.data(), d_pro_out.ptr,
                           total * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(h_rot.data(), d_rot_out.ptr,
                           total * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(h_rot, h_pro)
          << "rows=" << dc.rows << " I=" << dc.input_size << " d=" << dc.d
          << " two_stage=" << dc.two_stage << " forced=" << forced;
    }
  }
}

TEST(RotatedLinearPrologueTest, LaunchAIntoLaunchBEndToEndMatchesReference) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  // End-to-end kernel pipeline test: Launch A (column-tiled 2-stage
  // rotation -> FP32 workspace + tile_ranges) feeding Launch B (mixed-bit
  // INT2 centered + INT4 + INT8 quantizing group GEMV).
  constexpr int32_t kRows = 2;
  constexpr int32_t kInput = 2048;
  constexpr int32_t kD = 64;
  constexpr int32_t kM = kInput / kD;
  constexpr int32_t kOut0 = 13;  // INT2 centered
  constexpr int32_t kOut1 = 19;  // INT4
  constexpr int32_t kOut2 = 9;   // INT8
  constexpr int32_t kTotalOut = kOut0 + kOut1 + kOut2;

  DeterministicRng rng(202699u);
  std::vector<uint16_t> h_x(static_cast<size_t>(kRows) * kInput);
  for (uint16_t& v : h_x) {
    v = ref::FloatToBf16Bits(rng.NextSigned() * 2.5f + 0.8f);
  }
  const std::vector<float> rot_d = MakeNonSymmetricMatrix(kD, 8101u);
  const std::vector<float> rot_m = MakeNonSymmetricMatrix(kM, 8102u);

  const int32_t bits[3] = {2, 4, 8};
  const int32_t outs[3] = {kOut0, kOut1, kOut2};
  const int32_t centered[3] = {1, 0, 0};
  std::vector<std::vector<uint8_t>> h_w(3);
  std::vector<std::vector<float>> h_s(3);
  ScopedDeviceBuffer d_w[3], d_s[3];
  uint32_t wstate = 424242u;
  auto next_byte = [&]() {
    wstate = wstate * 1664525u + 1013904223u;
    return static_cast<uint8_t>(wstate >> 24);
  };
  for (int i = 0; i < 3; ++i) {
    h_w[i].resize(static_cast<size_t>(outs[i]) * kInput * bits[i] / 8);
    for (uint8_t& b : h_w[i]) b = next_byte();
    h_s[i].resize(outs[i]);
    for (int o = 0; o < outs[i]; ++o) {
      h_s[i][o] = 0.0053f + 0.0019f * static_cast<float>(o % 5);
    }
    ASSERT_TRUE(d_w[i].Allocate(h_w[i].size()));
    ASSERT_TRUE(d_s[i].Allocate(h_s[i].size() * sizeof(float)));
    ASSERT_EQ(cudaMemcpy(d_w[i].ptr, h_w[i].data(), h_w[i].size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s[i].ptr, h_s[i].data(),
                         h_s[i].size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  const LiteRtNvidiaRotatedLinearRotationShape rot_shape = {
      kRows, kInput, kD, 1, kLiteRtNvidiaRotatedLinearRotationOutFp32};
  const int32_t tiles = LiteRtNvidiaRotatedLinearRotationTiles(&rot_shape);
  ASSERT_GT(tiles, 1);
  const int32_t padded_tiles =
      (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) &
      ~(kLiteRtNvidiaRotatedLinearTileRangePad - 1);

  ScopedDeviceBuffer d_x, d_rd, d_rm, d_ws_rot, d_ws_ranges, d_out;
  ASSERT_TRUE(d_x.Allocate(h_x.size() * sizeof(uint16_t)));
  ASSERT_TRUE(d_rd.Allocate(rot_d.size() * sizeof(float)));
  ASSERT_TRUE(d_rm.Allocate(rot_m.size() * sizeof(float)));
  ASSERT_TRUE(
      d_ws_rot.Allocate(static_cast<size_t>(kRows) * kInput * sizeof(float)));
  ASSERT_TRUE(d_ws_ranges.Allocate(static_cast<size_t>(kRows) * padded_tiles *
                                   2 * sizeof(float)));
  ASSERT_TRUE(d_out.Allocate(static_cast<size_t>(kRows) * kTotalOut *
                             sizeof(uint16_t)));
  ASSERT_EQ(cudaMemcpy(d_x.ptr, h_x.data(), h_x.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rd.ptr, rot_d.data(), rot_d.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rm.ptr, rot_m.data(), rot_m.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  // Launch A: column-tiled rotation.
  ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(
                &rot_shape, d_x.ptr, static_cast<const float*>(d_rd.ptr),
                static_cast<const float*>(d_rm.ptr), d_ws_rot.ptr,
                static_cast<float*>(d_ws_ranges.ptr), tiles, nullptr),
            cudaSuccess);

  // Launch B: 3-member mixed-bit group GEMV writing directly into one
  // concatenated output buffer.
  LiteRtNvidiaSubbyteGemvGroupMember members[3] = {};
  int32_t col_offset = 0;
  for (int i = 0; i < 3; ++i) {
    members[i].activation = d_ws_rot.ptr;
    members[i].tile_ranges = static_cast<const float*>(d_ws_ranges.ptr);
    members[i].num_tiles = tiles;
    members[i].act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
    members[i].packed_weights = static_cast<const uint8_t*>(d_w[i].ptr);
    members[i].scales = d_s[i].ptr;
    members[i].output = d_out.ptr;
    members[i].bit_width = bits[i];
    members[i].output_size = outs[i];
    members[i].output_stride = kTotalOut;
    members[i].output_offset = col_offset;
    members[i].centered = centered[i];
    col_offset += outs[i];
  }
  ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(members, 3, kRows, kInput,
                                                   nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> got(static_cast<size_t>(kRows) * kTotalOut);
  ASSERT_EQ(cudaMemcpy(got.data(), d_out.ptr, got.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  // Check against double-precision reference (RotateRowInKernelOrder ->
  // QuantizeDynamicInt8 -> exact dot + centered row_sum).
  const ref::Shape pro_ref_shape = {kRows, kInput,          kD,
                                    1,     ref::kQuantMain, ref::kEmitInteger};
  int32_t off = 0;
  for (int i = 0; i < 3; ++i) {
    const int per_byte = 8 / bits[i];
    const int mask = (1 << bits[i]) - 1;
    const int sign = 1 << (bits[i] - 1);
    for (int r = 0; r < kRows; ++r) {
      const std::vector<float> rotated = ref::RotateRowInKernelOrder(
          h_x.data() + static_cast<size_t>(r) * kInput, rot_d.data(),
          rot_m.data(), pro_ref_shape);
      const ref::DynamicInt8 q =
          ref::QuantizeDynamicInt8(rotated.data(), kInput);
      double row_sum = 0.0;
      for (float v : rotated) row_sum += static_cast<double>(v);
      for (int o = 0; o < outs[i]; ++o) {
        double sum = 0.0;
        for (int k = 0; k < kInput; ++k) {
          const size_t idx = static_cast<size_t>(o) * kInput + k;
          const int raw =
              (h_w[i][idx / per_byte] >> ((idx % per_byte) * bits[i])) & mask;
          const int w = (raw ^ sign) - sign;
          sum += static_cast<double>(q.integers[k]) * static_cast<double>(w) *
                 static_cast<double>(h_s[i][o]);
        }
        double expected = sum * static_cast<double>(q.scale);
        if (centered[i] != 0) {
          expected += 0.5 * static_cast<double>(h_s[i][o]) * row_sum;
        }
        const uint16_t got_bits =
            got[static_cast<size_t>(r) * kTotalOut + off + o];
        const uint16_t exp_bits =
            ref::FloatToBf16Bits(static_cast<float>(expected));
        auto to_ord = [](uint16_t b) -> int32_t {
          if ((b & 0x7fffu) == 0u) return 0;
          return (b & 0x8000u) ? -static_cast<int32_t>(b & 0x7fffu)
                               : static_cast<int32_t>(b & 0x7fffu);
        };
        const int32_t ulp = std::abs(to_ord(got_bits) - to_ord(exp_bits));
        EXPECT_LE(ulp, 1) << "member=" << i << " r=" << r << " o=" << o
                          << " got=" << ref::Bf16BitsToFloat(got_bits)
                          << " exp=" << expected;
      }
    }
    off += outs[i];
  }
}

// LiteRtNvidiaLaunchRotatedLinearPrologueCodes: the prologue storing the
// prefill GEMM's operands.

TEST(RotatedLinearPrologueTest, CodesOffsetMatchesReferenceLayout) {
  static_assert(LiteRtNvidiaRotatedLinearCodesOffset(0, 0, 256) == 0);
  static_assert(LiteRtNvidiaRotatedLinearCodesOffset(129, 130, 256) ==
                32768 + 16384 + 128 + 2);
  EXPECT_EQ(kLiteRtNvidiaRotatedLinearCodesTileRows, ref::kCodesTileRows);
  EXPECT_EQ(kLiteRtNvidiaRotatedLinearCodesChunk, ref::kCodesChunk);
  for (const int32_t rows : {128, 384}) {
    for (const int32_t input_size : {128, 384, 8192}) {
      size_t mismatches = 0;
      for (int32_t row = 0; row < rows; ++row) {
        for (int32_t k = 0; k < input_size; ++k) {
          mismatches +=
              LiteRtNvidiaRotatedLinearCodesOffset(row, k, input_size) !=
                      ref::CodesOffset(row, k, input_size)
                  ? 1
                  : 0;
        }
      }
      EXPECT_EQ(mismatches, 0u)
          << "rows=" << rows << " input_size=" << input_size;
    }
  }
}

constexpr uint8_t kCodesCanary = 0x5A;

// What a codes launch left on the device.
struct CodesRun {
  std::vector<int8_t> codes;
  std::vector<int32_t> row_offset;
  std::vector<float> row_scale;
  std::vector<float> row_sum;  // empty without want_sum
  std::vector<float> rotated;  // empty without want_rotated
};

// Device operands of codes launches over one x and one rotation.
struct CodesDevice {
  ScopedDeviceBuffer x;
  ScopedDeviceBuffer rot_d;
  ScopedDeviceBuffer rot_m;
  ScopedDeviceBuffer codes;
  ScopedDeviceBuffer row_offset;
  ScopedDeviceBuffer row_scale;
  ScopedDeviceBuffer row_sum;
  ScopedDeviceBuffer rotated;
  size_t total = 0;
  size_t rows = 0;
};

void UploadCodesOperands(int32_t rows, int32_t input_size,
                         const std::vector<uint16_t>& x_bf16,
                         const std::vector<float>& rot_d,
                         const std::vector<float>& rot_m, CodesDevice* device) {
  device->rows = static_cast<size_t>(rows);
  device->total = device->rows * static_cast<size_t>(input_size);
  ASSERT_EQ(x_bf16.size(), device->total);
  ASSERT_TRUE(device->x.Allocate(device->total * sizeof(uint16_t)));
  ASSERT_TRUE(device->rot_d.Allocate(rot_d.size() * sizeof(float)));
  ASSERT_TRUE(device->rot_m.Allocate(rot_m.size() * sizeof(float)));
  ASSERT_TRUE(device->codes.Allocate(device->total));
  ASSERT_TRUE(device->row_offset.Allocate(device->rows * sizeof(int32_t)));
  ASSERT_TRUE(device->row_scale.Allocate(device->rows * sizeof(float)));
  ASSERT_TRUE(device->row_sum.Allocate(device->rows * sizeof(float)));
  ASSERT_TRUE(device->rotated.Allocate(device->total * sizeof(float)));
  ASSERT_EQ(
      cudaMemcpy(device->x.ptr, x_bf16.data(), device->total * sizeof(uint16_t),
                 cudaMemcpyHostToDevice),
      cudaSuccess);
  if (!rot_d.empty()) {
    ASSERT_EQ(cudaMemcpy(device->rot_d.ptr, rot_d.data(),
                         rot_d.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  if (!rot_m.empty()) {
    ASSERT_EQ(cudaMemcpy(device->rot_m.ptr, rot_m.data(),
                         rot_m.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
}

LiteRtNvidiaRotatedLinearCodesOutput CodesOutputOf(const CodesDevice& device,
                                                   bool want_sum,
                                                   bool want_rotated) {
  LiteRtNvidiaRotatedLinearCodesOutput output = {};
  output.codes = static_cast<int8_t*>(device.codes.ptr);
  output.row_offset = static_cast<int32_t*>(device.row_offset.ptr);
  output.row_scale = static_cast<float*>(device.row_scale.ptr);
  output.row_sum = want_sum ? static_cast<float*>(device.row_sum.ptr) : nullptr;
  output.rotated_fp32 =
      want_rotated ? static_cast<float*>(device.rotated.ptr) : nullptr;
  return output;
}

void ResetCodesOutputs(const CodesDevice& device) {
  ASSERT_EQ(cudaMemset(device.codes.ptr, kCodesCanary, device.total),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(device.row_offset.ptr, kCodesCanary,
                       device.rows * sizeof(int32_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(device.row_scale.ptr, kCodesCanary,
                       device.rows * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemset(device.row_sum.ptr, kCodesCanary, device.rows * sizeof(float)),
      cudaSuccess);
  ASSERT_EQ(cudaMemset(device.rotated.ptr, kCodesCanary,
                       device.total * sizeof(float)),
            cudaSuccess);
  // A device memset does not wait for itself, and a launch on a stream that
  // does not synchronize with the default one could run ahead of it.
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

void DownloadCodes(const CodesDevice& device, bool want_sum, bool want_rotated,
                   CodesRun* run) {
  run->codes.resize(device.total);
  run->row_offset.resize(device.rows);
  run->row_scale.resize(device.rows);
  ASSERT_EQ(cudaMemcpy(run->codes.data(), device.codes.ptr, device.total,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(run->row_offset.data(), device.row_offset.ptr,
                       device.rows * sizeof(int32_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(run->row_scale.data(), device.row_scale.ptr,
                       device.rows * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  // The buffers the launch was not given keep their canaries.
  std::vector<uint8_t> sum_bytes(device.rows * sizeof(float));
  ASSERT_EQ(cudaMemcpy(sum_bytes.data(), device.row_sum.ptr, sum_bytes.size(),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  if (want_sum) {
    run->row_sum.resize(device.rows);
    std::memcpy(run->row_sum.data(), sum_bytes.data(), sum_bytes.size());
  } else {
    run->row_sum.clear();
    EXPECT_EQ(sum_bytes, std::vector<uint8_t>(sum_bytes.size(), kCodesCanary));
  }
  if (want_rotated) {
    run->rotated.resize(device.total);
    ASSERT_EQ(cudaMemcpy(run->rotated.data(), device.rotated.ptr,
                         device.total * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
  } else {
    run->rotated.clear();
  }
}

// The unrotated key's buffers of a codes launch over a CodesDevice.
struct UnrotatedDevice {
  ScopedDeviceBuffer codes;
  ScopedDeviceBuffer row_offset;
  ScopedDeviceBuffer row_scale;
  ScopedDeviceBuffer row_sum;
};

void AllocateUnrotated(const CodesDevice& device, UnrotatedDevice* unrotated) {
  ASSERT_TRUE(unrotated->codes.Allocate(device.total));
  ASSERT_TRUE(unrotated->row_offset.Allocate(device.rows * sizeof(int32_t)));
  ASSERT_TRUE(unrotated->row_scale.Allocate(device.rows * sizeof(float)));
  ASSERT_TRUE(unrotated->row_sum.Allocate(device.rows * sizeof(float)));
}

LiteRtNvidiaRotatedLinearCodesOutput UnrotatedOutputOf(
    const UnrotatedDevice& unrotated, bool want_sum) {
  LiteRtNvidiaRotatedLinearCodesOutput output = {};
  output.codes = static_cast<int8_t*>(unrotated.codes.ptr);
  output.row_offset = static_cast<int32_t*>(unrotated.row_offset.ptr);
  output.row_scale = static_cast<float*>(unrotated.row_scale.ptr);
  output.row_sum =
      want_sum ? static_cast<float*>(unrotated.row_sum.ptr) : nullptr;
  return output;
}

// One codes launch of the rotated key and of the unrotated key with it, and
// what it stored for each.
void RunCodesWithUnrotated(const LiteRtNvidiaRotatedLinearPrologueShape& shape,
                           const CodesDevice& device,
                           const UnrotatedDevice& unrotated, bool want_sum,
                           bool want_unrotated_sum, int32_t math,
                           CodesRun* rotated_run, CodesRun* unrotated_run) {
  ASSERT_NO_FATAL_FAILURE(ResetCodesOutputs(device));
  ASSERT_EQ(cudaMemset(unrotated.codes.ptr, kCodesCanary, device.total),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(unrotated.row_offset.ptr, kCodesCanary,
                       device.rows * sizeof(int32_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(unrotated.row_scale.ptr, kCodesCanary,
                       device.rows * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(unrotated.row_sum.ptr, kCodesCanary,
                       device.rows * sizeof(float)),
            cudaSuccess);
  const LiteRtNvidiaRotatedLinearCodesOutput output =
      CodesOutputOf(device, want_sum, /*want_rotated=*/false);
  const LiteRtNvidiaRotatedLinearCodesOutput unrotated_output =
      UnrotatedOutputOf(unrotated, want_unrotated_sum);
  ASSERT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &shape, device.x.ptr, static_cast<const float*>(device.rot_d.ptr),
          shape.two_stage != 0 ? static_cast<const float*>(device.rot_m.ptr)
                               : nullptr,
          &output, &unrotated_output, math, /*stream=*/nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(
      DownloadCodes(device, want_sum, /*want_rotated=*/false, rotated_run));
  unrotated_run->codes.resize(device.total);
  unrotated_run->row_offset.resize(device.rows);
  unrotated_run->row_scale.resize(device.rows);
  unrotated_run->rotated.clear();
  ASSERT_EQ(cudaMemcpy(unrotated_run->codes.data(), unrotated.codes.ptr,
                       device.total, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(unrotated_run->row_offset.data(), unrotated.row_offset.ptr,
                 device.rows * sizeof(int32_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(unrotated_run->row_scale.data(), unrotated.row_scale.ptr,
                       device.rows * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  std::vector<uint8_t> sum_bytes(device.rows * sizeof(float));
  ASSERT_EQ(cudaMemcpy(sum_bytes.data(), unrotated.row_sum.ptr,
                       sum_bytes.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  if (want_unrotated_sum) {
    unrotated_run->row_sum.resize(device.rows);
    std::memcpy(unrotated_run->row_sum.data(), sum_bytes.data(),
                sum_bytes.size());
  } else {
    unrotated_run->row_sum.clear();
    EXPECT_EQ(sum_bytes, std::vector<uint8_t>(sum_bytes.size(), kCodesCanary));
  }
}

// One codes launch of the rotated key and what it stored.
void RunCodes(const LiteRtNvidiaRotatedLinearPrologueShape& shape,
              const CodesDevice& device, bool want_sum, bool want_rotated,
              int32_t math, CodesRun* run) {
  ASSERT_NO_FATAL_FAILURE(ResetCodesOutputs(device));
  const LiteRtNvidiaRotatedLinearCodesOutput output =
      CodesOutputOf(device, want_sum, want_rotated);
  ASSERT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &shape, device.x.ptr, static_cast<const float*>(device.rot_d.ptr),
          shape.two_stage != 0 ? static_cast<const float*>(device.rot_m.ptr)
                               : nullptr,
          &output, /*unrotated=*/nullptr, math, /*stream=*/nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(DownloadCodes(device, want_sum, want_rotated, run));
}

// Bit equality of a key's codes, offsets, scales, and of the sums and the
// rotated rows the launch was asked for, naming the first difference.
void ExpectCodesEqual(const ref::CodesOutput& expected, const CodesRun& got,
                      int32_t rows, int32_t input_size) {
  ASSERT_EQ(got.codes.size(), expected.codes.size());
  for (int32_t r = 0; r < rows; ++r) {
    ASSERT_EQ(got.row_offset[r], expected.row_offset[r])
        << "row_offset mismatch at row " << r;
    ASSERT_EQ(FloatBits(got.row_scale[r]), FloatBits(expected.row_scale[r]))
        << "row_scale mismatch at row " << r;
    if (!got.row_sum.empty()) {
      ASSERT_EQ(FloatBits(got.row_sum[r]), FloatBits(expected.row_sum[r]))
          << "row_sum mismatch at row " << r;
    }
  }
  if (std::memcmp(got.codes.data(), expected.codes.data(),
                  expected.codes.size()) != 0) {
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t k = 0; k < input_size; ++k) {
        const size_t at = ref::CodesOffset(r, k, input_size);
        ASSERT_EQ(static_cast<int>(got.codes[at]),
                  static_cast<int>(expected.codes[at]))
            << "code mismatch at row " << r << " k " << k;
      }
    }
  }
  if (!got.rotated.empty()) {
    ASSERT_EQ(got.rotated.size(), expected.rotated.size());
    if (std::memcmp(got.rotated.data(), expected.rotated.data(),
                    expected.rotated.size() * sizeof(float)) != 0) {
      for (size_t i = 0; i < expected.rotated.size(); ++i) {
        ASSERT_EQ(FloatBits(got.rotated[i]), FloatBits(expected.rotated[i]))
            << "rotated mismatch at row " << i / input_size << " k "
            << i % input_size;
      }
    }
  }
}

// `rows` rows that repeat `base`'s `period` rows (x [period, input_size]):
// the host rotates a period of rows, not every row. A period that does not
// divide the 128 rows of a codes tile puts every row's contents at another
// row of the next tile, so a row stored in the wrong tile does not go
// unnoticed.
constexpr int32_t kCodesRowPeriod = 96;

std::vector<uint16_t> RepeatRows(const std::vector<uint16_t>& base,
                                 int32_t period, int32_t rows,
                                 int32_t input_size) {
  std::vector<uint16_t> x(static_cast<size_t>(rows) * input_size);
  for (int32_t r = 0; r < rows; ++r) {
    std::memcpy(x.data() + static_cast<size_t>(r) * input_size,
                base.data() + static_cast<size_t>(r % period) * input_size,
                static_cast<size_t>(input_size) * sizeof(uint16_t));
  }
  return x;
}

ref::CodesOutput RepeatCodes(const ref::CodesOutput& base, int32_t period,
                             int32_t rows, int32_t input_size) {
  ref::CodesOutput out;
  out.codes.resize(static_cast<size_t>(rows) * input_size);
  out.row_offset.resize(static_cast<size_t>(rows));
  out.row_scale.resize(static_cast<size_t>(rows));
  out.row_sum.resize(static_cast<size_t>(rows));
  out.rotated.resize(static_cast<size_t>(rows) * input_size);
  for (int32_t r = 0; r < rows; ++r) {
    const int32_t from = r % period;
    out.row_offset[r] = base.row_offset[from];
    out.row_scale[r] = base.row_scale[from];
    out.row_sum[r] = base.row_sum[from];
    std::memcpy(out.rotated.data() + static_cast<size_t>(r) * input_size,
                base.rotated.data() + static_cast<size_t>(from) * input_size,
                static_cast<size_t>(input_size) * sizeof(float));
    for (int32_t k = 0; k < input_size; ++k) {
      out.codes[ref::CodesOffset(r, k, input_size)] =
          base.codes[ref::CodesOffset(from, k, input_size)];
    }
  }
  return out;
}

// Rows of the kinds the quantizer has edges for: random with outliers, all
// zeros (with a -0.0), nothing below zero, nothing above zero, one large
// outlier over tiny values, exact ties of the rounding.
std::vector<uint16_t> MakeCodesRows(int32_t rows, int32_t input_size,
                                    uint32_t seed) {
  DeterministicRng rng(seed);
  std::vector<uint16_t> x(static_cast<size_t>(rows) * input_size);
  const float ties[6] = {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f};
  for (int32_t r = 0; r < rows; ++r) {
    uint16_t* row = x.data() + static_cast<size_t>(r) * input_size;
    for (int32_t k = 0; k < input_size; ++k) {
      float value = rng.NextSigned() * 3.0f;
      if ((r * input_size + k) % 173 == 0) value *= 24.0f;
      switch (r % 12) {
        case 1:
          value = 0.0f;
          break;
        case 3:
          value = std::fabs(value);
          break;
        case 5:
          value = -std::fabs(value);
          break;
        case 7:
          value = k == 17 ? -120.0f : (k == 41 ? 1.5f : 0.0625f);
          break;
        case 9:
          value = k == 0 ? -128.0f : (k == 1 ? 127.0f : ties[k % 6]);
          break;
        default:
          break;
      }
      row[k] = ref::FloatToBf16Bits(value);
    }
    if (r % 12 == 1) row[1] = 0x8000u;  // -0.0
  }
  return x;
}

TEST(RotatedLinearPrologueTest, PrologueCodesFp32MatchesReferenceBitForBit) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  struct DimCase {
    int32_t input_size;
    int32_t d;
  };
  // The shapes of the prefill groups: every block size and both smem layouts
  // of the kernel (d = 16 pads its rows, the others swizzle them; I = 8192
  // runs 512 threads), and 128 dims of 8 where the edge rows' values are a
  // large part of a row.
  const DimCase dims[] = {{128, 8},   {256, 16},  {512, 32},
                          {2048, 64}, {4096, 64}, {8192, 128}};
  for (const DimCase& dc : dims) {
    for (const int32_t two_stage : {1, 0}) {
      const int32_t m = dc.input_size / dc.d;
      const std::vector<float> rot_d =
          MakeNonSymmetricMatrix(dc.d, 5100u + dc.d);
      const std::vector<float> rot_m =
          two_stage != 0 ? MakeNonSymmetricMatrix(m, 5200u + m)
                         : std::vector<float>{};
      const std::vector<uint16_t> base = MakeCodesRows(
          kCodesRowPeriod, dc.input_size, 5300u + dc.input_size + two_stage);
      const ref::Shape base_shape = {
          kCodesRowPeriod, dc.input_size,   dc.d,
          two_stage,       ref::kQuantMain, ref::kEmitInteger};
      const ref::CodesOutput base_expected =
          ref::RunPrologueCodes(base_shape, base.data(), rot_d.data(),
                                two_stage != 0 ? rot_m.data() : nullptr);
      // The unrotated key of the same x, which the launch can store too.
      const ref::CodesOutput base_unrotated =
          ref::RunUnrotatedCodes(kCodesRowPeriod, dc.input_size, base.data());
      for (const int32_t rows : {128, 256, 1024}) {
        const std::vector<uint16_t> x =
            RepeatRows(base, kCodesRowPeriod, rows, dc.input_size);
        const ref::CodesOutput expected =
            RepeatCodes(base_expected, kCodesRowPeriod, rows, dc.input_size);
        const ref::CodesOutput expected_unrotated =
            RepeatCodes(base_unrotated, kCodesRowPeriod, rows, dc.input_size);
        CodesDevice device;
        ASSERT_NO_FATAL_FAILURE(
            UploadCodesOperands(rows, dc.input_size, x, rot_d, rot_m, &device));
        UnrotatedDevice unrotated;
        ASSERT_NO_FATAL_FAILURE(AllocateUnrotated(device, &unrotated));
        const LiteRtNvidiaRotatedLinearPrologueShape shape = {
            rows,
            dc.input_size,
            dc.d,
            two_stage,
            kLiteRtNvidiaRotatedLinearQuantMain,
            kLiteRtNvidiaRotatedLinearEmitInteger};
        for (const bool want_sum : {true, false}) {
          // The rotated rows the quantizer read come out on request; ask
          // for them where the rows are few.
          const bool want_rotated = rows == 128;
          SCOPED_TRACE(::testing::Message()
                       << "rows=" << rows << " I=" << dc.input_size
                       << " d=" << dc.d << " two_stage=" << two_stage
                       << " want_sum=" << want_sum);
          CodesRun got;
          ASSERT_NO_FATAL_FAILURE(
              RunCodes(shape, device, want_sum, want_rotated,
                       kLiteRtNvidiaRotatedLinearCodesMathFp32, &got));
          ASSERT_NO_FATAL_FAILURE(
              ExpectCodesEqual(expected, got, rows, dc.input_size));
          if (rows == 128 && want_sum) {
            // Auto is Fp32's bits whenever the tensor cores are disabled (or
            // do not take the shape).
            LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest(0);
            CodesRun automatic;
            ASSERT_NO_FATAL_FAILURE(
                RunCodes(shape, device, want_sum, want_rotated,
                         kLiteRtNvidiaRotatedLinearCodesMathAuto, &automatic));
            LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest(-1);
            ASSERT_NO_FATAL_FAILURE(
                ExpectCodesEqual(expected, automatic, rows, dc.input_size));
            if (!LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape)) {
              CodesRun default_auto;
              ASSERT_NO_FATAL_FAILURE(RunCodes(
                  shape, device, want_sum, want_rotated,
                  kLiteRtNvidiaRotatedLinearCodesMathAuto, &default_auto));
              ASSERT_NO_FATAL_FAILURE(ExpectCodesEqual(expected, default_auto,
                                                       rows, dc.input_size));
            }
          }
          // With the unrotated key: its codes, offsets, scales and sums (in
          // the prep kernel's order), and the rotated key's as without it.
          // Each key's sums are asked for with and without the other's.
          for (const bool want_unrotated_sum : {true, false}) {
            SCOPED_TRACE(::testing::Message()
                         << "want_unrotated_sum=" << want_unrotated_sum);
            CodesRun got_rotated;
            CodesRun got_unrotated;
            ASSERT_NO_FATAL_FAILURE(RunCodesWithUnrotated(
                shape, device, unrotated, want_sum, want_unrotated_sum,
                kLiteRtNvidiaRotatedLinearCodesMathFp32, &got_rotated,
                &got_unrotated));
            ASSERT_NO_FATAL_FAILURE(
                ExpectCodesEqual(expected, got_rotated, rows, dc.input_size));
            ASSERT_NO_FATAL_FAILURE(ExpectCodesEqual(
                expected_unrotated, got_unrotated, rows, dc.input_size));
          }
        }
      }
    }
  }
}

TEST(RotatedLinearPrologueTest, PrologueCodesDeclinesWithoutLaunching) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  constexpr int32_t kRows = 128;
  constexpr int32_t kInput = 384;
  // Operands large enough for every shape below, the rotations' values
  // whatever the allocation holds: nothing that is declined reads them.
  CodesDevice device;
  const std::vector<uint16_t> x = MakeCodesRows(kRows + 1, kInput, 77u);
  ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(
      kRows + 1, kInput, x, std::vector<float>(128 * 128 + 4, 0.25f),
      std::vector<float>(64 * 64 + 4, 0.25f), &device));
  const LiteRtNvidiaRotatedLinearCodesOutput output =
      CodesOutputOf(device, /*want_sum=*/true, /*want_rotated=*/false);
  const auto* rot_d = static_cast<const float*>(device.rot_d.ptr);
  const auto* rot_m = static_cast<const float*>(device.rot_m.ptr);
  const LiteRtNvidiaRotatedLinearPrologueShape valid = {
      kRows,
      kInput,
      16,
      1,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitInteger};
  const int32_t fp32 = kLiteRtNvidiaRotatedLinearCodesMathFp32;

  // Arguments outside the contract.
  EXPECT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          nullptr, device.x.ptr, rot_d, rot_m, &output, nullptr, fp32, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
                &valid, nullptr, rot_d, rot_m, &output, nullptr, fp32, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
                &valid, device.x.ptr, nullptr, rot_m, &output, nullptr, fp32,
                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
                &valid, device.x.ptr, rot_d, nullptr, &output, nullptr, fp32,
                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &valid, device.x.ptr, rot_d, rot_m, nullptr, nullptr, fp32, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &valid, device.x.ptr, rot_d, rot_m, &output, nullptr, 7, nullptr),
      cudaErrorInvalidValue);
  for (int field = 0; field < 3; ++field) {
    LiteRtNvidiaRotatedLinearCodesOutput bad = output;
    if (field == 0) bad.codes = nullptr;
    if (field == 1) bad.row_offset = nullptr;
    if (field == 2) bad.row_scale = nullptr;
    EXPECT_EQ(
        LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
            &valid, device.x.ptr, rot_d, rot_m, &bad, nullptr, fp32, nullptr),
        cudaErrorInvalidValue)
        << "field=" << field;
    EXPECT_EQ(
        LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
            &valid, device.x.ptr, rot_d, rot_m, &output, &bad, fp32, nullptr),
        cudaErrorInvalidValue)
        << "unrotated field=" << field;
  }
  UnrotatedDevice unrotated;
  ASSERT_NO_FATAL_FAILURE(AllocateUnrotated(device, &unrotated));
  const LiteRtNvidiaRotatedLinearCodesOutput unrotated_output =
      UnrotatedOutputOf(unrotated, /*want_sum=*/true);
  {
    // The unrotated key has no rotated rows to give.
    LiteRtNvidiaRotatedLinearCodesOutput bad = unrotated_output;
    bad.rotated_fp32 = static_cast<float*>(device.rotated.ptr);
    EXPECT_EQ(
        LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
            &valid, device.x.ptr, rot_d, rot_m, &output, &bad, fp32, nullptr),
        cudaErrorInvalidValue);
  }
  {
    LiteRtNvidiaRotatedLinearPrologueShape bad = valid;
    bad.d = 20;  // does not divide the input
    EXPECT_EQ(
        LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
            &bad, device.x.ptr, rot_d, rot_m, &output, nullptr, fp32, nullptr),
        cudaErrorInvalidValue);
  }

  // Shapes and operands the fused kernel does not take: declined before
  // anything is launched, which a capture of the calls shows.
  struct Decline {
    const char* what;
    LiteRtNvidiaRotatedLinearPrologueShape shape;
    const void* x;
    const float* rot_d;
    const float* rot_m;
    LiteRtNvidiaRotatedLinearCodesOutput output;
    LiteRtNvidiaRotatedLinearCodesOutput unrotated;  // codes null: none
  };
  std::vector<Decline> declines;
  const auto add = [&](const char* what) -> Decline& {
    declines.push_back({what, valid, device.x.ptr, rot_d, rot_m, output, {}});
    return declines.back();
  };
  add("unrotated key").shape.d = 0;
  declines.back().shape.two_stage = 0;
  add("rows not a multiple of 128").shape.rows = 64;
  add("input not a multiple of 128").shape.input_size = 192;
  add("quant none").shape.quant = kLiteRtNvidiaRotatedLinearQuantNone;
  add("quant all").shape.quant = kLiteRtNvidiaRotatedLinearQuantAll;
  add("d % 4 != 0").shape.d = 6;
  add("m % 4 != 0").shape.d = 128;
  add("x aligned to 2 bytes").x =
      static_cast<const uint16_t*>(device.x.ptr) + 1;
  add("rot_d aligned to 4 bytes").rot_d = rot_d + 1;
  add("rot_m aligned to 4 bytes").rot_m = rot_m + 1;
  add("codes aligned to 1 byte").output.codes = output.codes + 1;
  add("rotated aligned to 4 bytes").output.rotated_fp32 =
      static_cast<float*>(device.rotated.ptr) + 1;
  add("unrotated codes aligned to 1 byte").unrotated = unrotated_output;
  declines.back().unrotated.codes = unrotated_output.codes + 1;
  // An unrotated key does not make a declined shape acceptable.
  add("d % 4 != 0 with an unrotated key").shape.d = 6;
  declines.back().unrotated = unrotated_output;
  {
    // One stage of d = 16 over 8192 dims: 512 blocks of padded rows are
    // more shared memory than a block has.
    Decline& wide = add("row does not fit shared memory");
    wide.shape.input_size = 8192;
    wide.shape.two_stage = 0;
  }

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());
  ASSERT_EQ(
      cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  for (const Decline& decline : declines) {
    EXPECT_EQ(
        LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
            &decline.shape, decline.x, decline.rot_d, decline.rot_m,
            &decline.output,
            decline.unrotated.codes != nullptr ? &decline.unrotated : nullptr,
            fp32, stream.stream),
        cudaErrorNotSupported)
        << decline.what;
  }
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream.stream, &graph), cudaSuccess);
  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 0u);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);

  // The shape they were variations of is one launch, and one launch with
  // the unrotated key.
  ASSERT_EQ(
      cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
                &valid, device.x.ptr, rot_d, rot_m, &output, nullptr, fp32,
                stream.stream),
            cudaSuccess);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
                &valid, device.x.ptr, rot_d, rot_m, &output, &unrotated_output,
                fp32, stream.stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream.stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 2u);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(RotatedLinearPrologueTest, PrologueCodesGraphCaptureFirstLaunch) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  // The widest row needs a block's shared memory opted in, which the first
  // launch of a kernel does: run alone (--gtest_filter), that launch is the
  // one captured here. Replayed over other rows, the graph gives their codes.
  constexpr int32_t kRows = 128;
  constexpr int32_t kInput = 8192;
  constexpr int32_t kD = 128;
  constexpr int32_t kM = kInput / kD;
  const std::vector<float> rot_d = MakeNonSymmetricMatrix(kD, 6100u);
  const std::vector<float> rot_m = MakeNonSymmetricMatrix(kM, 6200u);
  const LiteRtNvidiaRotatedLinearPrologueShape shape = {
      kRows,
      kInput,
      kD,
      1,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitInteger};
  const ref::Shape ref_shape = {kCodesRowPeriod, kInput,           kD, 1,
                                ref::kQuantMain, ref::kEmitInteger};
  std::vector<uint16_t> base = MakeCodesRows(kCodesRowPeriod, kInput, 6300u);
  CodesDevice device;
  ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(
      kRows, kInput, RepeatRows(base, kCodesRowPeriod, kRows, kInput), rot_d,
      rot_m, &device));
  ASSERT_NO_FATAL_FAILURE(ResetCodesOutputs(device));
  const LiteRtNvidiaRotatedLinearCodesOutput output =
      CodesOutputOf(device, /*want_sum=*/true, /*want_rotated=*/false);

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());
  ASSERT_EQ(
      cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  const cudaError_t launched = LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
      &shape, device.x.ptr, static_cast<const float*>(device.rot_d.ptr),
      static_cast<const float*>(device.rot_m.ptr), &output, nullptr,
      kLiteRtNvidiaRotatedLinearCodesMathFp32, stream.stream);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream.stream, &graph), cudaSuccess);
  ASSERT_EQ(launched, cudaSuccess);
  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 1u);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int replay = 0; replay < 2; ++replay) {
    SCOPED_TRACE(::testing::Message() << "replay=" << replay);
    if (replay > 0) {
      base = MakeCodesRows(kCodesRowPeriod, kInput, 6300u + replay);
      const std::vector<uint16_t> x =
          RepeatRows(base, kCodesRowPeriod, kRows, kInput);
      ASSERT_EQ(cudaMemcpy(device.x.ptr, x.data(), x.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    ASSERT_NO_FATAL_FAILURE(ResetCodesOutputs(device));
    ASSERT_EQ(cudaGraphLaunch(exec, stream.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    CodesRun got;
    ASSERT_NO_FATAL_FAILURE(DownloadCodes(device, /*want_sum=*/true,
                                          /*want_rotated=*/false, &got));
    const ref::CodesOutput expected =
        RepeatCodes(ref::RunPrologueCodes(ref_shape, base.data(), rot_d.data(),
                                          rot_m.data()),
                    kCodesRowPeriod, kRows, kInput);
    ASSERT_NO_FATAL_FAILURE(ExpectCodesEqual(expected, got, kRows, kInput));
  }
  ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

// The rotation of LiteRtNvidiaLaunchRotatedLinearPrologueCodes on the tensor
// cores.

// Sets LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest for a scope.
class ScopedTensorCores {
 public:
  explicit ScopedTensorCores(int32_t enabled) {
    LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest(enabled);
  }
  ~ScopedTensorCores() {
    LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest(-1);
  }
  ScopedTensorCores(const ScopedTensorCores&) = delete;
  ScopedTensorCores& operator=(const ScopedTensorCores&) = delete;
};

// Sets LiteRtNvidiaSetRotatedLinearPrologueTensorCoreBlocksForTest for a
// scope.
class ScopedTensorCoreBlocks {
 public:
  explicit ScopedTensorCoreBlocks(int32_t blocks) {
    LiteRtNvidiaSetRotatedLinearPrologueTensorCoreBlocksForTest(blocks);
  }
  ~ScopedTensorCoreBlocks() {
    LiteRtNvidiaSetRotatedLinearPrologueTensorCoreBlocksForTest(0);
  }
  ScopedTensorCoreBlocks(const ScopedTensorCoreBlocks&) = delete;
  ScopedTensorCoreBlocks& operator=(const ScopedTensorCoreBlocks&) = delete;
};

// The shapes the tensor-core kernel takes: the three two-stage shapes a
// model's prefill groups have.
struct TcDims {
  int32_t input_size;
  int32_t d;
  int32_t two_stage;
};
constexpr TcDims kTcDims[] = {{8192, 128, 1}, {4096, 64, 1}, {2048, 64, 1}};

LiteRtNvidiaRotatedLinearPrologueShape TcShape(const TcDims& dims,
                                               int32_t rows) {
  return {rows,
          dims.input_size,
          dims.d,
          dims.two_stage,
          kLiteRtNvidiaRotatedLinearQuantMain,
          kLiteRtNvidiaRotatedLinearEmitInteger};
}

// Whether the device runs the tensor-core kernel on every shape of kTcDims.
bool HaveTensorCores() {
  if (!HaveGpu()) return false;
  const ScopedTensorCores on(1);
  for (const TcDims& dims : kTcDims) {
    const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, 128);
    if (!LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape)) {
      return false;
    }
  }
  return true;
}

#define SKIP_WITHOUT_TENSOR_CORES()                                          \
  if (!HaveTensorCores()) {                                                  \
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 99 KB of " \
                    "shared memory per block.";                              \
  }

// Uniform integers from a seed, for the tests' matrices.
class IntRng {
 public:
  explicit IntRng(uint32_t seed) : state_(seed * 2654435761u + 0x9e3779b9u) {
    if (state_ == 0) state_ = 1;
  }
  uint32_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 17;
    state_ ^= state_ << 5;
    return state_;
  }
  // Uniform in [0, bound).
  int32_t Below(int32_t bound) {
    return static_cast<int32_t>(Next() % static_cast<uint32_t>(bound));
  }
  float Sign() { return (Next() & 0x100u) != 0 ? -1.0f : 1.0f; }

 private:
  uint32_t state_;
};

// A permutation matrix [n, n] with signs: one entry of +-1 in every row and
// column.
std::vector<float> MakeSignedPermutation(int32_t n, uint32_t seed) {
  IntRng rng(seed);
  std::vector<int32_t> columns(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) columns[i] = i;
  for (int32_t i = n - 1; i > 0; --i) {
    std::swap(columns[i], columns[rng.Below(i + 1)]);
  }
  std::vector<float> mat(static_cast<size_t>(n) * n, 0.0f);
  for (int32_t r = 0; r < n; ++r) {
    mat[static_cast<size_t>(r) * n + columns[r]] = rng.Sign();
  }
  return mat;
}

// A dense matrix [n, n] of entries +-2^-3, or with `fine` of +-2^-3 and
// +-2^-10 in equal parts.
std::vector<float> MakeDyadicMatrix(int32_t n, bool fine, uint32_t seed) {
  IntRng rng(seed);
  std::vector<float> mat(static_cast<size_t>(n) * n);
  for (float& value : mat) {
    const float magnitude = fine && rng.Below(2) == 0 ? 1.0f / 1024.0f : 0.125f;
    value = rng.Sign() * magnitude;
  }
  return mat;
}

// A dense matrix [n, n] of entries uniform in +-1/sqrt(n).
std::vector<float> MakeUniformMatrix(int32_t n, uint32_t seed) {
  DeterministicRng rng(seed);
  std::vector<float> mat(static_cast<size_t>(n) * n);
  const float spread = 1.0f / std::sqrt(static_cast<float>(n));
  for (float& value : mat) value = rng.NextSigned() * spread;
  return mat;
}

std::vector<float> MakeIdentityMatrix(int32_t n) {
  std::vector<float> mat(static_cast<size_t>(n) * n, 0.0f);
  for (int32_t r = 0; r < n; ++r) mat[static_cast<size_t>(r) * n + r] = 1.0f;
  return mat;
}

// Rows of integers in [-limit, limit], as BF16.
std::vector<uint16_t> MakeIntegerRows(int32_t rows, int32_t input_size,
                                      int32_t limit, uint32_t seed) {
  IntRng rng(seed);
  std::vector<uint16_t> x(static_cast<size_t>(rows) * input_size);
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t k = 0; k < input_size; ++k) {
      const int32_t value = r % 12 == 1 ? 0 : rng.Below(2 * limit + 1) - limit;
      x[static_cast<size_t>(r) * input_size + k] =
          ref::FloatToBf16Bits(static_cast<float>(value));
    }
  }
  return x;
}

// The codes, offsets, scales and sums a launch stored against those the host
// quantizer gives for the rotated rows the launch itself reported.
void ExpectQuantizerExactOnOwnRows(const CodesRun& got, int32_t rows,
                                   int32_t input_size) {
  ASSERT_EQ(got.rotated.size(), static_cast<size_t>(rows) * input_size);
  ASSERT_FALSE(got.row_sum.empty());
  const ref::CodesOutput own =
      ref::CodesOfRows(got.rotated.data(), rows, input_size);
  CodesRun without_rows = got;
  without_rows.rotated.clear();
  ASSERT_NO_FATAL_FAILURE(
      ExpectCodesEqual(own, without_rows, rows, input_size));
}

// The tensor-core rows `got` (codes, offsets, scales, sums and rotated rows
// of a launch) against the FP32 rows `fp32` of the same launch otherwise,
// within the bounds the tensor-core rotation is held to.
void ExpectWithinTcBounds(const CodesRun& got, const CodesRun& fp32,
                          int32_t rows, int32_t input_size,
                          bool expect_some_difference) {
  ASSERT_EQ(got.rotated.size(), static_cast<size_t>(rows) * input_size);
  ASSERT_EQ(fp32.rotated.size(), got.rotated.size());
  int64_t codes_differ = 0;
  int64_t rows_zero_point_differs = 0;
  size_t rows_bits_differ = 0;
  ref::RowDeviation worst;
  for (int32_t r = 0; r < rows; ++r) {
    const float* z = got.rotated.data() + static_cast<size_t>(r) * input_size;
    const float* reference =
        fp32.rotated.data() + static_cast<size_t>(r) * input_size;
    const ref::RowDeviation row = ref::DeviationOfRow(z, reference, input_size);
    ASSERT_TRUE(row.zero_row_kept) << "row " << r;
    ASSERT_LE(row.rms, ref::kTcMaxRowRms) << "row " << r;
    ASSERT_LE(row.max, ref::kTcMaxRowMax) << "row " << r;
    ASSERT_EQ(row.codes_far, 0) << "row " << r;
    ASSERT_LE(row.zero_point, 1) << "row " << r;
    ASSERT_LE(row.scale, ref::kTcMaxScale) << "row " << r;
    ASSERT_LE(row.row_sum, ref::kTcMaxRowSum) << "row " << r;
    // On rows of values of the order of one, the absolute floor too.
    double largest = 0.0;
    for (int32_t k = 0; k < input_size; ++k) {
      largest =
          std::fmax(largest, std::fabs(static_cast<double>(reference[k])));
    }
    if (largest > 0.0 && largest <= 20.0) {
      ASSERT_LE(row.max_abs, 1e-3) << "row " << r;
      ASSERT_GE(row.cosine, 0.99999) << "row " << r;
    }
    codes_differ += row.codes_differ;
    rows_zero_point_differs += row.zero_point != 0 ? 1 : 0;
    worst.rms = std::fmax(worst.rms, row.rms);
    worst.max = std::fmax(worst.max, row.max);
    worst.scale = std::fmax(worst.scale, row.scale);
    worst.row_sum = std::fmax(worst.row_sum, row.row_sum);
    rows_bits_differ +=
        std::memcmp(z, reference, static_cast<size_t>(input_size) * 4) != 0 ? 1
                                                                            : 0;
    // What the launch stored is what the quantizer gives for these rows.
    ASSERT_EQ(
        std::fabs(static_cast<double>(got.row_offset[r]) - fp32.row_offset[r]),
        static_cast<double>(row.zero_point))
        << "row " << r;
  }
  // Exact bit fingerprint of rotated_fp32 (two independent 64-bit hashes over
  // raw float bits) for step-by-step bit-identity checks across P0/P1/P2/P3.
  uint64_t h1 = 14695981039346656037ull;
  uint64_t h2 = 0x9E3779B97F4A7C15ull;
  for (const float v : got.rotated) {
    const uint32_t b = FloatBits(v);
    h1 ^= b;
    h1 *= 1099511628211ull;
    h2 ^= b + 0x9E3779B97F4A7C15ull + (h2 << 6) + (h2 >> 2);
  }
  const double elements = static_cast<double>(rows) * input_size;
  // What was measured, for the record: the bounds are several times these.
  std::printf(
      "[tensor cores vs FP32] rows=%d I=%d: worst row rms %.2e (bound %.0e), "
      "max %.2e (%.0e), scale %.2e (%.0e), row sum %.2e (%.0e); codes "
      "differing %.2e of the elements (%.0e), zero points in %d of the "
      "rows; fp32_hash=%08x%08x%08x%08x\n",
      rows, input_size, worst.rms, ref::kTcMaxRowRms, worst.max,
      ref::kTcMaxRowMax, worst.scale, ref::kTcMaxScale, worst.row_sum,
      ref::kTcMaxRowSum, static_cast<double>(codes_differ) / elements,
      ref::kTcMaxCodesDiffer, static_cast<int>(rows_zero_point_differs),
      static_cast<uint32_t>(h1 >> 32), static_cast<uint32_t>(h1),
      static_cast<uint32_t>(h2 >> 32), static_cast<uint32_t>(h2));
  EXPECT_LE(static_cast<double>(codes_differ),
            ref::kTcMaxCodesDiffer * elements);
  EXPECT_LE(static_cast<double>(rows_zero_point_differs),
            ref::kTcMaxZeroPointRows * rows);
  if (expect_some_difference) {
    // Dense rotations do not come out of two arithmetics with the same
    // bits: were the rows the FP32 kernel's, the tensor cores did not run.
    EXPECT_GT(rows_bits_differ, 0u);
  }
}

// A codes launch with math == Auto, the tensor cores on.
void RunCodesOnTensorCores(const LiteRtNvidiaRotatedLinearPrologueShape& shape,
                           const CodesDevice& device, bool want_sum,
                           bool want_rotated, CodesRun* run) {
  const ScopedTensorCores on(1);
  ASSERT_TRUE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape));
  ASSERT_NO_FATAL_FAILURE(RunCodes(shape, device, want_sum, want_rotated,
                                   kLiteRtNvidiaRotatedLinearCodesMathAuto,
                                   run));
}

TEST(RotatedLinearPrologueTest, TcSwitchAndShapesContract) {
  const LiteRtNvidiaRotatedLinearPrologueShape wide = TcShape(kTcDims[0], 128);
  {
    // Off whatever the device: nothing of it is asked.
    const ScopedTensorCores off(0);
    EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&wide));
    EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(nullptr));
  }
  if (!HaveTensorCores()) return;
  if (std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_PROLOGUE_TC") == nullptr) {
    // On by default on capable devices when the env kill-switch is unset.
    EXPECT_TRUE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&wide));
  }
  const ScopedTensorCores on(1);
  for (const TcDims& dims : kTcDims) {
    const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, 1024);
    EXPECT_TRUE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape))
        << "I=" << dims.input_size << " d=" << dims.d;
  }
  struct Other {
    const char* what;
    TcDims dims;
    int32_t rows;
  };
  const Other others[] = {
      {"input below 2048", {1024, 32, 1}, 128},
      {"d = 16", {2048, 16, 1}, 128},
      {"d = 256", {8192, 256, 1}, 128},
      {"m % 16 != 0", {2560, 64, 1}, 128},
      {"m not a power of two", {3072, 64, 1}, 128},
      {"two stages of m > 64", {8192, 64, 1}, 128},
      {"unlisted two-stage (4096, 128)", {4096, 128, 1}, 128},
      {"unlisted two-stage (2048, 32)", {2048, 32, 1}, 128},
      {"one-stage (8192, 128)", {8192, 128, 0}, 128},
      {"one-stage (2048, 64)", {2048, 64, 0}, 128},
      {"rows not a multiple of 128", {2048, 64, 1}, 64},
      {"unrotated", {2048, 0, 0}, 128},
  };
  for (const Other& other : others) {
    const LiteRtNvidiaRotatedLinearPrologueShape shape =
        TcShape(other.dims, other.rows);
    EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape))
        << other.what;
  }
}

TEST(RotatedLinearPrologueTest, TcSignedPermutationRotationsBitExact) {
  SKIP_WITHOUT_TENSOR_CORES();
  // Every sum of a signed permutation is one value of x with its sign, so
  // the tensor-core kernel's rows are the FP32 chains', bit for bit: which
  // lane holds which element of a product, the staging of rot_d, the stages
  // in place and the emit are all there is to get wrong.
  for (const TcDims& dims : kTcDims) {
    const int32_t m = dims.input_size / dims.d;
    const std::vector<float> rot_d =
        MakeSignedPermutation(dims.d, 7100u + dims.d);
    const std::vector<float> rot_m = dims.two_stage != 0
                                         ? MakeSignedPermutation(m, 7200u + m)
                                         : std::vector<float>{};
    const std::vector<uint16_t> base =
        MakeCodesRows(kCodesRowPeriod, dims.input_size, 7300u + dims.d);
    const ref::Shape base_shape = {kCodesRowPeriod, dims.input_size,
                                   dims.d,          dims.two_stage,
                                   ref::kQuantMain, ref::kEmitInteger};
    const ref::CodesOutput base_expected =
        ref::RunPrologueCodes(base_shape, base.data(), rot_d.data(),
                              dims.two_stage != 0 ? rot_m.data() : nullptr);
    const ref::CodesOutput base_unrotated =
        ref::RunUnrotatedCodes(kCodesRowPeriod, dims.input_size, base.data());
    for (const int32_t rows : {128, 1024, 1152}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " I=" << dims.input_size
                   << " d=" << dims.d << " two_stage=" << dims.two_stage);
      const std::vector<uint16_t> x =
          RepeatRows(base, kCodesRowPeriod, rows, dims.input_size);
      const ref::CodesOutput expected =
          RepeatCodes(base_expected, kCodesRowPeriod, rows, dims.input_size);
      CodesDevice device;
      ASSERT_NO_FATAL_FAILURE(
          UploadCodesOperands(rows, dims.input_size, x, rot_d, rot_m, &device));
      const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, rows);
      for (const bool want_sum : {true, false}) {
        CodesRun got;
        ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
            shape, device, want_sum, /*want_rotated=*/false, &got));
        ASSERT_NO_FATAL_FAILURE(
            ExpectCodesEqual(expected, got, rows, dims.input_size));
      }
      // With the unrotated key, which is exact whatever the rotation.
      {
        const ScopedTensorCores on(1);
        const ref::CodesOutput expected_unrotated =
            RepeatCodes(base_unrotated, kCodesRowPeriod, rows, dims.input_size);
        UnrotatedDevice unrotated;
        ASSERT_NO_FATAL_FAILURE(AllocateUnrotated(device, &unrotated));
        CodesRun got_rotated;
        CodesRun got_unrotated;
        ASSERT_NO_FATAL_FAILURE(
            RunCodesWithUnrotated(shape, device, unrotated, /*want_sum=*/true,
                                  /*want_unrotated_sum=*/true,
                                  kLiteRtNvidiaRotatedLinearCodesMathAuto,
                                  &got_rotated, &got_unrotated));
        ASSERT_NO_FATAL_FAILURE(
            ExpectCodesEqual(expected, got_rotated, rows, dims.input_size));
        ASSERT_NO_FATAL_FAILURE(ExpectCodesEqual(
            expected_unrotated, got_unrotated, rows, dims.input_size));
      }
    }
  }
}

TEST(RotatedLinearPrologueTest, TcEveryShapeItTakesIsBitExactOnPermutations) {
  SKIP_WITHOUT_TENSOR_CORES();
  // The warps' shares of the rows and columns differ from shape to shape:
  // every shape the kernel takes, by its own account, over signed
  // permutations.
  int shapes_run = 0;
  for (const int32_t input_size : {2048, 4096, 8192}) {
    for (const int32_t d : {32, 64, 128}) {
      for (const int32_t two_stage : {0, 1}) {
        const TcDims dims = {input_size, d, two_stage};
        constexpr int32_t kRows = 128;
        const LiteRtNvidiaRotatedLinearPrologueShape shape =
            TcShape(dims, kRows);
        {
          const ScopedTensorCores on(1);
          if (!LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape)) {
            continue;
          }
        }
        SCOPED_TRACE(::testing::Message() << "I=" << input_size << " d=" << d
                                          << " two_stage=" << two_stage);
        ++shapes_run;
        const int32_t m = input_size / d;
        const std::vector<float> rot_d = MakeSignedPermutation(d, 7150u + d);
        const std::vector<float> rot_m =
            two_stage != 0 ? MakeSignedPermutation(m, 7250u + m)
                           : std::vector<float>{};
        const std::vector<uint16_t> base =
            MakeCodesRows(kCodesRowPeriod, input_size, 7350u + d + m);
        const ref::Shape base_shape = {
            kCodesRowPeriod, input_size,      d,
            two_stage,       ref::kQuantMain, ref::kEmitInteger};
        const ref::CodesOutput expected = RepeatCodes(
            ref::RunPrologueCodes(base_shape, base.data(), rot_d.data(),
                                  two_stage != 0 ? rot_m.data() : nullptr),
            kCodesRowPeriod, kRows, input_size);
        CodesDevice device;
        ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(
            kRows, input_size,
            RepeatRows(base, kCodesRowPeriod, kRows, input_size), rot_d, rot_m,
            &device));
        CodesRun got;
        ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
            shape, device, /*want_sum=*/true, /*want_rotated=*/true, &got));
        ASSERT_NO_FATAL_FAILURE(
            ExpectCodesEqual(expected, got, kRows, input_size));
      }
    }
  }
  // The compile-time list of eligible two-stage shapes: (64, 128), (64, 64),
  // (32, 64).
  EXPECT_EQ(shapes_run, 3);
}

TEST(RotatedLinearPrologueTest, TcDyadicRotationsIntegerInputsBitExact) {
  SKIP_WITHOUT_TENSOR_CORES();
  // Entries of +-2^-3 over integers of at most 31: every partial sum of
  // either stage is an exact FP32 value in any order, so the rows are the
  // FP32 chains' although every product of the kernel takes part. With
  // entries of +-2^-10 among rot_d's (and integers of at most 15, which keeps
  // the sums within 24 bits), stage d's results have more bits than TF32
  // holds: their lo halves take part too.
  for (const bool fine : {false, true}) {
    for (const TcDims& dims : kTcDims) {
      const int32_t m = dims.input_size / dims.d;
      SCOPED_TRACE(::testing::Message()
                   << "fine=" << fine << " I=" << dims.input_size
                   << " d=" << dims.d << " two_stage=" << dims.two_stage);
      const std::vector<float> rot_d =
          MakeDyadicMatrix(dims.d, fine, 7400u + dims.d);
      const std::vector<float> rot_m =
          dims.two_stage != 0 ? MakeDyadicMatrix(m, false, 7500u + m)
                              : std::vector<float>{};
      constexpr int32_t kRows = 128;
      const std::vector<uint16_t> base = MakeIntegerRows(
          kCodesRowPeriod, dims.input_size, fine ? 15 : 31, 7600u + dims.d);
      const ref::Shape base_shape = {kCodesRowPeriod, dims.input_size,
                                     dims.d,          dims.two_stage,
                                     ref::kQuantMain, ref::kEmitInteger};
      const ref::CodesOutput base_expected =
          ref::RunPrologueCodes(base_shape, base.data(), rot_d.data(),
                                dims.two_stage != 0 ? rot_m.data() : nullptr);
      if (fine && dims.two_stage != 0) {
        // The host's stage d results that do not fit TF32.
        const ref::Shape stage_d = {1, dims.input_size, dims.d,
                                    0, ref::kQuantMain, ref::kEmitInteger};
        const std::vector<float> y = ref::RotateRowInKernelOrder(
            base.data(), rot_d.data(), nullptr, stage_d);
        size_t split = 0;
        for (const float value : y) split += ref::Tf32Lo(value) != 0.0f ? 1 : 0;
        EXPECT_GT(split, y.size() / 4);
      }
      const std::vector<uint16_t> x =
          RepeatRows(base, kCodesRowPeriod, kRows, dims.input_size);
      const ref::CodesOutput expected =
          RepeatCodes(base_expected, kCodesRowPeriod, kRows, dims.input_size);
      CodesDevice device;
      ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(kRows, dims.input_size, x,
                                                  rot_d, rot_m, &device));
      CodesRun got;
      ASSERT_NO_FATAL_FAILURE(
          RunCodesOnTensorCores(TcShape(dims, kRows), device, /*want_sum=*/true,
                                /*want_rotated=*/true, &got));
      // The rotated rows by value (a zero has no sign to compare), the rest
      // by bits.
      ASSERT_EQ(got.rotated.size(), expected.rotated.size());
      for (size_t i = 0; i < expected.rotated.size(); ++i) {
        ASSERT_EQ(got.rotated[i], expected.rotated[i])
            << "row " << i / dims.input_size << " k " << i % dims.input_size;
      }
      got.rotated.clear();
      ASSERT_NO_FATAL_FAILURE(
          ExpectCodesEqual(expected, got, kRows, dims.input_size));
    }
  }
}

TEST(RotatedLinearPrologueTest, TcQuantizerIsExactOnItsOwnRows) {
  SKIP_WITHOUT_TENSOR_CORES();
  // Whatever the tensor cores made of a row, its range, scale, zero point,
  // codes and sum are the host quantizer's on that row.
  for (const TcDims& dims : kTcDims) {
    const int32_t m = dims.input_size / dims.d;
    const std::vector<float> rot_d =
        MakeNonSymmetricMatrix(dims.d, 7700u + dims.d);
    const std::vector<float> rot_m = dims.two_stage != 0
                                         ? MakeUniformMatrix(m, 7800u + m)
                                         : std::vector<float>{};
    for (const int32_t rows : {128, 1024}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " I=" << dims.input_size
                   << " d=" << dims.d << " two_stage=" << dims.two_stage);
      const std::vector<uint16_t> x =
          MakeCodesRows(rows, dims.input_size, 7900u + dims.d + rows);
      CodesDevice device;
      ASSERT_NO_FATAL_FAILURE(
          UploadCodesOperands(rows, dims.input_size, x, rot_d, rot_m, &device));
      CodesRun got;
      ASSERT_NO_FATAL_FAILURE(
          RunCodesOnTensorCores(TcShape(dims, rows), device, /*want_sum=*/true,
                                /*want_rotated=*/true, &got));
      ASSERT_NO_FATAL_FAILURE(
          ExpectQuantizerExactOnOwnRows(got, rows, dims.input_size));
    }
  }
}

TEST(RotatedLinearPrologueTest, TcRotationWithinBoundsOfFp32) {
  SKIP_WITHOUT_TENSOR_CORES();
  // Dense rotations: the tensor-core rows against the FP32 kernel's of the
  // same launch otherwise (which PrologueCodesFp32MatchesReferenceBitForBit
  // holds to the host reference), over at least four million elements a
  // shape, and against the host's own FP32 rows on the first of them.
  for (const TcDims& dims : kTcDims) {
    const int32_t m = dims.input_size / dims.d;
    const int32_t rows =
        dims.input_size >= 8192 ? 512 : (dims.input_size >= 4096 ? 1024 : 2048);
    for (const int kind : {0, 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " I=" << dims.input_size
                   << " d=" << dims.d << " two_stage=" << dims.two_stage
                   << " kind=" << kind);
      const std::vector<float> rot_d =
          kind == 0 ? MakeUniformMatrix(dims.d, 8000u + dims.d)
                    : MakeNonSymmetricMatrix(dims.d, 8100u + dims.d);
      const std::vector<float> rot_m =
          dims.two_stage == 0
              ? std::vector<float>{}
              : (kind == 0 ? MakeUniformMatrix(m, 8200u + m)
                           : MakeNonSymmetricMatrix(m, 8300u + m));
      const std::vector<uint16_t> x =
          MakeCodesRows(rows, dims.input_size, 8400u + dims.d + kind);
      CodesDevice device;
      ASSERT_NO_FATAL_FAILURE(
          UploadCodesOperands(rows, dims.input_size, x, rot_d, rot_m, &device));
      const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, rows);
      CodesRun fp32;
      ASSERT_NO_FATAL_FAILURE(
          RunCodes(shape, device, /*want_sum=*/true, /*want_rotated=*/true,
                   kLiteRtNvidiaRotatedLinearCodesMathFp32, &fp32));
      CodesRun got;
      ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
          shape, device, /*want_sum=*/true, /*want_rotated=*/true, &got));
      ASSERT_NO_FATAL_FAILURE(ExpectWithinTcBounds(
          got, fp32, rows, dims.input_size, /*expect_some_difference=*/true));
      ASSERT_NO_FATAL_FAILURE(
          ExpectQuantizerExactOnOwnRows(got, rows, dims.input_size));
      // The host's FP32 rows of the first rows: the FP32 kernel's, bit for
      // bit.
      constexpr int32_t kHostRows = 8;
      const ref::Shape host_shape = {1,
                                     dims.input_size,
                                     dims.d,
                                     dims.two_stage,
                                     ref::kQuantMain,
                                     ref::kEmitInteger};
      for (int32_t r = 0; r < kHostRows; ++r) {
        const std::vector<float> host = ref::RotateRowInKernelOrder(
            x.data() + static_cast<size_t>(r) * dims.input_size, rot_d.data(),
            dims.two_stage != 0 ? rot_m.data() : nullptr, host_shape);
        ASSERT_EQ(std::memcmp(host.data(),
                              fp32.rotated.data() +
                                  static_cast<size_t>(r) * dims.input_size,
                              host.size() * sizeof(float)),
                  0)
            << "row " << r;
      }
    }
  }
}

TEST(RotatedLinearPrologueTest, TcStageIsolation) {
  SKIP_WITHOUT_TENSOR_CORES();
  // Each stage on its own, the other an identity: the bounds hold of either.
  constexpr int32_t kRows = 256;
  for (const TcDims& dims : kTcDims) {
    if (dims.two_stage == 0) continue;
    const int32_t m = dims.input_size / dims.d;
    for (const int stage : {1, 2}) {
      SCOPED_TRACE(::testing::Message() << "I=" << dims.input_size << " d="
                                        << dims.d << " stage=" << stage);
      const std::vector<float> rot_d =
          stage == 1 ? MakeUniformMatrix(dims.d, 8500u + dims.d)
                     : MakeIdentityMatrix(dims.d);
      const std::vector<float> rot_m =
          stage == 2 ? MakeUniformMatrix(m, 8600u + m) : MakeIdentityMatrix(m);
      const std::vector<uint16_t> x =
          MakeCodesRows(kRows, dims.input_size, 8700u + dims.d + stage);
      CodesDevice device;
      ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(kRows, dims.input_size, x,
                                                  rot_d, rot_m, &device));
      const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, kRows);
      CodesRun fp32;
      ASSERT_NO_FATAL_FAILURE(
          RunCodes(shape, device, /*want_sum=*/true, /*want_rotated=*/true,
                   kLiteRtNvidiaRotatedLinearCodesMathFp32, &fp32));
      CodesRun got;
      ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
          shape, device, /*want_sum=*/true, /*want_rotated=*/true, &got));
      ASSERT_NO_FATAL_FAILURE(ExpectWithinTcBounds(
          got, fp32, kRows, dims.input_size, /*expect_some_difference=*/true));
    }
  }
}

TEST(RotatedLinearPrologueTest, TcIsDeterministicAndLayoutIndependent) {
  SKIP_WITHOUT_TENSOR_CORES();
  // A row's results depend on the row alone: not on the launch, on the rows
  // beside it, or on how many blocks share the rows out.
  constexpr int32_t kRows = 1024;
  for (const TcDims& dims : kTcDims) {
    SCOPED_TRACE(::testing::Message()
                 << "I=" << dims.input_size << " d=" << dims.d
                 << " two_stage=" << dims.two_stage);
    const int32_t m = dims.input_size / dims.d;
    const std::vector<float> rot_d = MakeUniformMatrix(dims.d, 8800u + dims.d);
    const std::vector<float> rot_m = dims.two_stage != 0
                                         ? MakeUniformMatrix(m, 8900u + m)
                                         : std::vector<float>{};
    const std::vector<uint16_t> x =
        MakeCodesRows(kRows, dims.input_size, 9000u + dims.d);
    CodesDevice device;
    ASSERT_NO_FATAL_FAILURE(
        UploadCodesOperands(kRows, dims.input_size, x, rot_d, rot_m, &device));
    const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, kRows);
    CodesRun first;
    ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
        shape, device, /*want_sum=*/true, /*want_rotated=*/true, &first));
    const auto expect_same = [&](const CodesRun& other, int32_t rows) {
      ASSERT_EQ(std::memcmp(other.row_offset.data(), first.row_offset.data(),
                            static_cast<size_t>(rows) * sizeof(int32_t)),
                0);
      ASSERT_EQ(std::memcmp(other.row_scale.data(), first.row_scale.data(),
                            static_cast<size_t>(rows) * sizeof(float)),
                0);
      ASSERT_EQ(std::memcmp(other.row_sum.data(), first.row_sum.data(),
                            static_cast<size_t>(rows) * sizeof(float)),
                0);
      ASSERT_EQ(std::memcmp(other.rotated.data(), first.rotated.data(),
                            static_cast<size_t>(rows) * dims.input_size *
                                sizeof(float)),
                0);
      // The codes of whole tiles of rows are at the same places.
      ASSERT_EQ(std::memcmp(other.codes.data(), first.codes.data(),
                            static_cast<size_t>(rows) * dims.input_size),
                0);
    };
    CodesRun again;
    ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
        shape, device, /*want_sum=*/true, /*want_rotated=*/true, &again));
    ASSERT_NO_FATAL_FAILURE(expect_same(again, kRows));
    for (const int32_t blocks : {1, 7, kRows}) {
      SCOPED_TRACE(::testing::Message() << "blocks=" << blocks);
      const ScopedTensorCoreBlocks forced(blocks);
      CodesRun shared_out;
      ASSERT_NO_FATAL_FAILURE(
          RunCodesOnTensorCores(shape, device, /*want_sum=*/true,
                                /*want_rotated=*/true, &shared_out));
      ASSERT_NO_FATAL_FAILURE(expect_same(shared_out, kRows));
    }
    // The first 128 rows launched alone.
    CodesDevice alone;
    ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(
        128, dims.input_size,
        std::vector<uint16_t>(
            x.begin(), x.begin() + static_cast<size_t>(128) * dims.input_size),
        rot_d, rot_m, &alone));
    CodesRun few;
    ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(TcShape(dims, 128), alone,
                                                  /*want_sum=*/true,
                                                  /*want_rotated=*/true, &few));
    ASSERT_NO_FATAL_FAILURE(expect_same(few, 128));
  }
}

TEST(RotatedLinearPrologueTest, TcFallsBackWhenNotEligible) {
  SKIP_WITHOUT_TENSOR_CORES();
  // Shapes the tensor-core kernel does not take, and any shape with the
  // switch off, give the FP32 kernel's bits.
  struct Fallback {
    const char* what;
    TcDims dims;
    int32_t tensor_cores;  // the switch
  };
  const Fallback fallbacks[] = {
      {"input below 2048", {1024, 32, 1}, 1},
      {"d = 16", {2048, 16, 1}, 1},
      {"d = 256", {8192, 256, 1}, 1},
      {"m % 16 != 0", {2560, 64, 1}, 1},
      {"m not a power of two", {3072, 64, 1}, 1},
      {"two stages of m > 64", {8192, 64, 1}, 1},
      {"unlisted two-stage (4096, 128)", {4096, 128, 1}, 1},
      {"one-stage (8192, 128)", {8192, 128, 0}, 1},
      {"one-stage (2048, 64)", {2048, 64, 0}, 1},
      {"switch off", {8192, 128, 1}, 0},
      {"switch off", {4096, 64, 1}, 0},
      {"switch off", {2048, 64, 1}, 0},
  };
  constexpr int32_t kRows = 128;
  for (const Fallback& fallback : fallbacks) {
    SCOPED_TRACE(fallback.what);
    const TcDims& dims = fallback.dims;
    const int32_t m = dims.input_size / dims.d;
    const std::vector<float> rot_d = MakeUniformMatrix(dims.d, 9100u + dims.d);
    const std::vector<float> rot_m = dims.two_stage != 0
                                         ? MakeUniformMatrix(m, 9200u + m)
                                         : std::vector<float>{};
    const std::vector<uint16_t> x =
        MakeCodesRows(kRows, dims.input_size, 9300u + dims.d);
    CodesDevice device;
    ASSERT_NO_FATAL_FAILURE(
        UploadCodesOperands(kRows, dims.input_size, x, rot_d, rot_m, &device));
    const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, kRows);
    CodesRun fp32;
    ASSERT_NO_FATAL_FAILURE(
        RunCodes(shape, device, /*want_sum=*/true, /*want_rotated=*/true,
                 kLiteRtNvidiaRotatedLinearCodesMathFp32, &fp32));
    const ScopedTensorCores scoped(fallback.tensor_cores);
    EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape));
    CodesRun automatic;
    ASSERT_NO_FATAL_FAILURE(
        RunCodes(shape, device, /*want_sum=*/true, /*want_rotated=*/true,
                 kLiteRtNvidiaRotatedLinearCodesMathAuto, &automatic));
    ASSERT_EQ(automatic.codes, fp32.codes);
    ASSERT_EQ(automatic.row_offset, fp32.row_offset);
    ASSERT_EQ(std::memcmp(automatic.row_scale.data(), fp32.row_scale.data(),
                          kRows * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(automatic.row_sum.data(), fp32.row_sum.data(),
                          kRows * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(automatic.rotated.data(), fp32.rotated.data(),
                          fp32.rotated.size() * sizeof(float)),
              0);
  }

  // math == Fp32 is the FP32 kernel whatever the switch, and operands
  // neither kernel takes are declined with it on as with it off.
  const TcDims& dims = kTcDims[2];
  const int32_t m = dims.input_size / dims.d;
  const std::vector<float> rot_d = MakeUniformMatrix(dims.d, 9100u + dims.d);
  const std::vector<float> rot_m = MakeUniformMatrix(m, 9200u + m);
  const std::vector<uint16_t> x =
      MakeCodesRows(kRows + 1, dims.input_size, 9300u + dims.d);
  std::vector<float> shifted_rot_d(rot_d.size() + 4, 0.0f);
  std::copy(rot_d.begin(), rot_d.end(), shifted_rot_d.begin() + 1);
  CodesDevice device;
  ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(kRows + 1, dims.input_size, x,
                                              shifted_rot_d, rot_m, &device));
  const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, kRows);
  const LiteRtNvidiaRotatedLinearCodesOutput output =
      CodesOutputOf(device, /*want_sum=*/true, /*want_rotated=*/false);
  const ScopedTensorCores on(1);
  ScopedStream stream;
  ASSERT_TRUE(stream.Create());
  ASSERT_EQ(
      cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  // rot_d aligned to 4 bytes.
  EXPECT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &shape, device.x.ptr, static_cast<const float*>(device.rot_d.ptr) + 1,
          static_cast<const float*>(device.rot_m.ptr), &output, nullptr,
          kLiteRtNvidiaRotatedLinearCodesMathAuto, stream.stream),
      cudaErrorNotSupported);
  // x aligned to 2 bytes.
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
                &shape, static_cast<const uint16_t*>(device.x.ptr) + 1,
                static_cast<const float*>(device.rot_d.ptr) + 4,
                static_cast<const float*>(device.rot_m.ptr), &output, nullptr,
                kLiteRtNvidiaRotatedLinearCodesMathAuto, stream.stream),
            cudaErrorNotSupported);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream.stream, &graph), cudaSuccess);
  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 0u);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST(RotatedLinearPrologueTest, TcFirstLaunchUnderThreadLocalGraphCapture) {
  SKIP_WITHOUT_TENSOR_CORES();
  // The widest row needs most of a block's shared memory opted in, which the
  // first launch of the kernel does: run alone (--gtest_filter), that launch
  // is the one captured here, in the capture mode TensorRT uses. Replayed
  // over other rows, the graph gives what a launch outside a capture gives
  // for them, and the quantizer is exact on the rows it reports.
  constexpr int32_t kRows = 256;
  const TcDims& dims = kTcDims[0];
  const int32_t m = dims.input_size / dims.d;
  const std::vector<float> rot_d = MakeUniformMatrix(dims.d, 9500u);
  const std::vector<float> rot_m = MakeUniformMatrix(m, 9600u);
  std::vector<uint16_t> x = MakeCodesRows(kRows, dims.input_size, 9700u);
  CodesDevice device;
  ASSERT_NO_FATAL_FAILURE(
      UploadCodesOperands(kRows, dims.input_size, x, rot_d, rot_m, &device));
  ASSERT_NO_FATAL_FAILURE(ResetCodesOutputs(device));
  const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, kRows);
  const LiteRtNvidiaRotatedLinearCodesOutput output =
      CodesOutputOf(device, /*want_sum=*/true, /*want_rotated=*/true);
  const ScopedTensorCores on(1);
  ASSERT_TRUE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape));

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());
  ASSERT_EQ(
      cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  const cudaError_t launched = LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
      &shape, device.x.ptr, static_cast<const float*>(device.rot_d.ptr),
      static_cast<const float*>(device.rot_m.ptr), &output, nullptr,
      kLiteRtNvidiaRotatedLinearCodesMathAuto, stream.stream);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream.stream, &graph), cudaSuccess);
  ASSERT_EQ(launched, cudaSuccess);
  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  EXPECT_EQ(num_nodes, 1u);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int replay = 0; replay < 3; ++replay) {
    SCOPED_TRACE(::testing::Message() << "replay=" << replay);
    if (replay > 0) {
      x = MakeCodesRows(kRows, dims.input_size, 9700u + replay);
      ASSERT_EQ(cudaMemcpy(device.x.ptr, x.data(), x.size() * sizeof(uint16_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    ASSERT_NO_FATAL_FAILURE(ResetCodesOutputs(device));
    ASSERT_EQ(cudaGraphLaunch(exec, stream.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    CodesRun replayed;
    ASSERT_NO_FATAL_FAILURE(DownloadCodes(device, /*want_sum=*/true,
                                          /*want_rotated=*/true, &replayed));
    ASSERT_NO_FATAL_FAILURE(
        ExpectQuantizerExactOnOwnRows(replayed, kRows, dims.input_size));
    CodesRun direct;
    ASSERT_NO_FATAL_FAILURE(
        RunCodes(shape, device, /*want_sum=*/true, /*want_rotated=*/true,
                 kLiteRtNvidiaRotatedLinearCodesMathAuto, &direct));
    ASSERT_EQ(replayed.codes, direct.codes);
    ASSERT_EQ(replayed.row_offset, direct.row_offset);
    ASSERT_EQ(std::memcmp(replayed.row_scale.data(), direct.row_scale.data(),
                          kRows * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(replayed.row_sum.data(), direct.row_sum.data(),
                          kRows * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(replayed.rotated.data(), direct.rotated.data(),
                          direct.rotated.size() * sizeof(float)),
              0);
    // And the rows are a rotation of this replay's x, not of another's.
    CodesRun fp32;
    ASSERT_NO_FATAL_FAILURE(
        RunCodes(shape, device, /*want_sum=*/true, /*want_rotated=*/true,
                 kLiteRtNvidiaRotatedLinearCodesMathFp32, &fp32));
    ASSERT_NO_FATAL_FAILURE(
        ExpectWithinTcBounds(replayed, fp32, kRows, dims.input_size,
                             /*expect_some_difference=*/true));
  }
  ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST(RotatedLinearPrologueTest, TcNonFiniteRowsMatchContract) {
  SKIP_WITHOUT_TENSOR_CORES();
  // A6: a row of x containing NaN gives the FP32 path's result (every code
  // -128, zero point -128, scale 0.0f, row_sum NaN) and leaves every other
  // row's bits alone; rows with +/-inf leave other rows unaffected, even when
  // one persistent CTA processes finite rows before and after non-finite ones.
  constexpr int32_t kRows = 256;
  for (const TcDims& dims : kTcDims) {
    const int32_t m = dims.input_size / dims.d;
    const std::vector<float> rot_d = MakeUniformMatrix(dims.d, 9800u + dims.d);
    const std::vector<float> rot_m = dims.two_stage != 0
                                         ? MakeUniformMatrix(m, 9900u + m)
                                         : std::vector<float>{};
    const std::vector<uint16_t> clean_x =
        MakeCodesRows(kRows, dims.input_size, 9950u + dims.d);
    std::vector<uint16_t> bad_x = clean_x;
    // Inject quiet NaN (0x7FC0), max-payload NaN (0x7FFF), +inf (0x7F80), and
    // -inf (0xFF80) across two tiles of rows.
    const int32_t kNanRow0 = 3;
    const int32_t kNanRow1 = 131;
    const int32_t kPosInfRow = 5;
    const int32_t kNegInfRow = 133;
    bad_x[static_cast<size_t>(kNanRow0) * dims.input_size + 17] = 0x7FC0u;
    bad_x[static_cast<size_t>(kNanRow1) * dims.input_size + 1025] = 0x7FFFu;
    bad_x[static_cast<size_t>(kPosInfRow) * dims.input_size + 33] = 0x7F80u;
    bad_x[static_cast<size_t>(kNegInfRow) * dims.input_size + 511] = 0xFF80u;

    CodesDevice clean_dev;
    CodesDevice bad_dev;
    ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(kRows, dims.input_size, clean_x,
                                                rot_d, rot_m, &clean_dev));
    ASSERT_NO_FATAL_FAILURE(UploadCodesOperands(kRows, dims.input_size, bad_x,
                                                rot_d, rot_m, &bad_dev));
    const LiteRtNvidiaRotatedLinearPrologueShape shape = TcShape(dims, kRows);

    CodesRun clean_tc;
    ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
        shape, clean_dev, /*want_sum=*/true, /*want_rotated=*/true, &clean_tc));
    CodesRun bad_fp32;
    ASSERT_NO_FATAL_FAILURE(
        RunCodes(shape, bad_dev, /*want_sum=*/true, /*want_rotated=*/false,
                 kLiteRtNvidiaRotatedLinearCodesMathFp32, &bad_fp32));

    for (const int32_t blocks : {0, 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "I=" << dims.input_size << " d=" << dims.d
                   << " two_stage=" << dims.two_stage << " blocks=" << blocks);
      const ScopedTensorCoreBlocks forced(blocks);
      CodesRun bad_tc;
      ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
          shape, bad_dev, /*want_sum=*/true, /*want_rotated=*/true, &bad_tc));
      for (int32_t r = 0; r < kRows; ++r) {
        if (r == kNanRow0 || r == kNanRow1) {
          ASSERT_EQ(bad_fp32.row_offset[r], -128) << "row " << r;
          ASSERT_EQ(FloatBits(bad_fp32.row_scale[r]), 0u) << "row " << r;
          ASSERT_TRUE(std::isnan(bad_fp32.row_sum[r])) << "row " << r;
          EXPECT_EQ(bad_tc.row_offset[r], -128) << "row " << r;
          EXPECT_EQ(FloatBits(bad_tc.row_scale[r]), 0u) << "row " << r;
          EXPECT_TRUE(std::isnan(bad_tc.row_sum[r])) << "row " << r;
          for (int32_t k = 0; k < dims.input_size; ++k) {
            const size_t at = ref::CodesOffset(r, k, dims.input_size);
            ASSERT_EQ(static_cast<int>(bad_tc.codes[at]), -128)
                << "row " << r << " k " << k;
          }
          continue;
        }
        if (r == kPosInfRow || r == kNegInfRow) {
          continue;
        }
        ASSERT_EQ(bad_tc.row_offset[r], clean_tc.row_offset[r]) << "row " << r;
        ASSERT_EQ(FloatBits(bad_tc.row_scale[r]),
                  FloatBits(clean_tc.row_scale[r]))
            << "row " << r;
        ASSERT_EQ(FloatBits(bad_tc.row_sum[r]), FloatBits(clean_tc.row_sum[r]))
            << "row " << r;
        ASSERT_EQ(
            std::memcmp(bad_tc.rotated.data() +
                            static_cast<size_t>(r) * dims.input_size,
                        clean_tc.rotated.data() +
                            static_cast<size_t>(r) * dims.input_size,
                        static_cast<size_t>(dims.input_size) * sizeof(float)),
            0)
            << "row " << r;
        for (int32_t k = 0; k < dims.input_size; ++k) {
          const size_t at = ref::CodesOffset(r, k, dims.input_size);
          ASSERT_EQ(bad_tc.codes[at], clean_tc.codes[at])
              << "row " << r << " k " << k;
        }
      }
    }
  }
}

TEST(RotatedLinearPrologueTest, TcTf32SplitEdgeCasesOnDevice) {
  SKIP_WITHOUT_TENSOR_CORES();
  // Probes the TF32 split on device across ordinary values, exact ties
  // (verifying half-away vs half-to-even), subnormals, +/-0.0, and stage-m
  // NaN preservation on y.
  auto bits_to_float = [](uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
  };
  constexpr int32_t kRows = 128;
  constexpr int32_t kD = 64;
  constexpr int32_t kM = 32;
  constexpr int32_t kInput = kD * kM;
  constexpr int32_t kProbes = 26;
  const uint32_t probe_bits[kProbes] = {
      0x00000000u,  // +0.0
      0x80000000u,  // -0.0
      0x3F800000u,  // +1.0
      0xBF800000u,  // -1.0
      0x3F801000u,  // +1.0 + 2^-11 (exact tie at even)
      0xBF801000u,  // -1.0 - 2^-11 (exact tie at even)
      0x3F803000u,  // +1.0 + 3*2^-11 (exact tie at odd)
      0xBF803000u,  // -1.0 - 3*2^-11 (exact tie at odd)
      0x3F801001u,  // just above tie
      0x3F800FFFu,  // just below tie
      0x3F800001u,  // 1.0 + 2^-23
      0x3FA921FBu,  // ~1.32135 (general 23-bit mantissa)
      0xBFA921FBu,  // negative general
      0x00800000u,  // smallest normal 2^-126
      0x80800000u,  // -2^-126
      0x00801000u,  // smallest normal + tie
      0x00800001u,  // smallest normal + subnormal residual
      0x00000001u,  // smallest subnormal 2^-149
      0x80000001u,  // -2^-149
      0x00400000u,  // 2^-127 (subnormal)
      0x80400000u,  // -2^-127 (subnormal)
      0x007FEFFFu,  // subnormal below tie-to-normal
      0x007FF000u,  // subnormal at tie-to-normal
      0x007FFFFFu,  // largest subnormal
      0x807FFFFFu,  // -largest subnormal
      0x7F7FE000u,  // largest finite TF32
  };
  // Two-stage with rot_m = I and x[0][0] = 1.0f, rest 0, rot_d[o][0] =
  // probe[o]: stage d computes y[0][o] = hi(probe[o]) + lo(probe[o]) and
  // stage m passes y through Tf32HiSafeBits + Tf32LoBits with rot_m = I.
  std::vector<float> rot_d(static_cast<size_t>(kD) * kD, 0.0f);
  for (int32_t o = 0; o < kProbes; ++o) {
    rot_d[static_cast<size_t>(o) * kD] = bits_to_float(probe_bits[o]);
  }
  const std::vector<float> rot_m = MakeIdentityMatrix(kM);
  std::vector<uint16_t> x(static_cast<size_t>(kRows) * kInput, 0u);
  x[0] = ref::FloatToBf16Bits(1.0f);
  // Row 1 tests NaN in x propagating through stage d (producing canonical NaN
  // 0x7FFFFFFF in y) and surviving stage m's Tf32HiSafeBits(y).
  x[static_cast<size_t>(kInput)] = 0x7FFFu;
  CodesDevice dev;
  ASSERT_NO_FATAL_FAILURE(
      UploadCodesOperands(kRows, kInput, x, rot_d, rot_m, &dev));
  CodesRun got;
  const TcDims two_stage = {kInput, kD, 1};
  ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(TcShape(two_stage, kRows), dev,
                                                /*want_sum=*/true,
                                                /*want_rotated=*/true, &got));
  for (int32_t o = 0; o < kProbes; ++o) {
    const float v = bits_to_float(probe_bits[o]);
    const float y_expected = ref::Tf32Hi(v) + ref::Tf32Lo(v);
    const float z_expected = ref::Tf32Hi(y_expected) + ref::Tf32Lo(y_expected);
    const float actual = got.rotated[o];
    if (z_expected == 0.0f) {
      EXPECT_EQ(actual, 0.0f) << "o=" << o;
    } else {
      EXPECT_EQ(FloatBits(actual), FloatBits(z_expected))
          << "o=" << o << " in=0x" << std::hex << probe_bits[o];
    }
  }
  // Row 1 col 2 (rot_d[2][0] = 1.0f, rot_m = I): NaN from x must survive both
  // stage d and stage m.
  EXPECT_TRUE(std::isnan(got.rotated[static_cast<size_t>(kInput) + 2]));

  // Distinguish round-half-away (rna) from round-half-even (rne) via stage m:
  // w = 1 + 2^-11 (tie at even), y = 1 + 3*2^-11 (tie at odd).
  // Under rna: lo(w) = -2^-11, lo(y) = -2^-11 -> z = w*y - 2^-22.
  // Under rne: lo(w) = +2^-11, lo(y) = -2^-11 -> z = w*y + 2^-22 (4 ULP apart).
  std::fill(rot_d.begin(), rot_d.end(), 0.0f);
  rot_d[0] = bits_to_float(0x3F803000u);  // y[0][0] = 1 + 3*2^-11
  std::vector<float> rot_m_tie(static_cast<size_t>(kM) * kM, 0.0f);
  rot_m_tie[0] = bits_to_float(0x3F801000u);  // w = 1 + 2^-11
  x[static_cast<size_t>(kInput)] = 0u;
  CodesDevice dev_tie;
  ASSERT_NO_FATAL_FAILURE(
      UploadCodesOperands(kRows, kInput, x, rot_d, rot_m_tie, &dev_tie));
  CodesRun got_tie;
  ASSERT_NO_FATAL_FAILURE(RunCodesOnTensorCores(
      TcShape(two_stage, kRows), dev_tie, /*want_sum=*/false,
      /*want_rotated=*/true, &got_tie));
  const float w = bits_to_float(0x3F801000u);
  const float y = bits_to_float(0x3F803000u);
  const float rna_expected = ref::Tf32Hi(w) * ref::Tf32Hi(y) +
                             ref::Tf32Hi(w) * ref::Tf32Lo(y) +
                             ref::Tf32Lo(w) * ref::Tf32Hi(y);
  EXPECT_EQ(FloatBits(got_tie.rotated[0]), FloatBits(rna_expected));
}

class ScopedPrologueTiled {
 public:
  explicit ScopedPrologueTiled(int32_t enabled) {
    LiteRtNvidiaSetRotatedLinearPrologueTiledForTest(enabled);
  }
  ~ScopedPrologueTiled() {
    LiteRtNvidiaSetRotatedLinearPrologueTiledForTest(-1);
  }
  ScopedPrologueTiled(const ScopedPrologueTiled&) = delete;
  ScopedPrologueTiled& operator=(const ScopedPrologueTiled&) = delete;
};

TEST(RotatedLinearPrologueTest,
     PrologueTiledDelegationMatchesPrologueBitForBit) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  // All shapes from MoeHiddenRotationTest plus power-of-two wide shapes,
  // tested across rows 1..8 and both 1-stage and 2-stage rotations: tiled
  // delegation (on) vs direct prologue (off) must be memcmp-identical.
  struct ShapeDim {
    int32_t d;
    int32_t m;
  };
  const ShapeDim shapes[] = {
      {32, 4},   {16, 8},   {16, 32}, {64, 1},   {8, 12},
      {7, 5},    {1, 24},   {33, 3},  {256, 32}, {32, 256},
      {32, 176}, {32, 177}, {64, 32}, {64, 64},  {128, 64},
  };
  for (const ShapeDim& sd : shapes) {
    const int32_t dim = sd.d * sd.m;
    const std::vector<float> rot_d =
        MakeNonSymmetricMatrix(sd.d, 8100u + static_cast<uint32_t>(sd.d));
    const std::vector<float> rot_m =
        MakeNonSymmetricMatrix(sd.m, 8200u + static_cast<uint32_t>(sd.m));
    DeterministicRng rng(8300u + static_cast<uint32_t>(dim + sd.d));
    constexpr int32_t kMaxRows = 8;
    std::vector<uint16_t> x(static_cast<size_t>(kMaxRows) * dim);
    for (uint16_t& v : x) {
      v = ref::FloatToBf16Bits(rng.NextSigned() * 3.0f);
    }
    ScopedDeviceBuffer d_x, d_rd, d_rm, d_out_off, d_out_on;
    ASSERT_TRUE(d_x.Allocate(x.size() * sizeof(uint16_t)));
    ASSERT_TRUE(d_rd.Allocate(rot_d.size() * sizeof(float)));
    ASSERT_TRUE(d_rm.Allocate(rot_m.size() * sizeof(float)));
    ASSERT_TRUE(d_out_off.Allocate(x.size() * sizeof(uint16_t)));
    ASSERT_TRUE(d_out_on.Allocate(x.size() * sizeof(uint16_t)));
    ASSERT_EQ(cudaMemcpy(d_x.ptr, x.data(), x.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_rd.ptr, rot_d.data(), rot_d.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_rm.ptr, rot_m.data(), rot_m.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    for (const int32_t two_stage : {0, 1}) {
      for (int32_t rows = 1; rows <= kMaxRows; ++rows) {
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << rows << " d=" << sd.d << " m=" << sd.m
                     << " two_stage=" << two_stage);
        const LiteRtNvidiaRotatedLinearPrologueShape shape = {
            rows,
            dim,
            sd.d,
            two_stage,
            kLiteRtNvidiaRotatedLinearQuantNone,
            kLiteRtNvidiaRotatedLinearEmitDequantized};
        const size_t bytes = static_cast<size_t>(rows) *
                             static_cast<size_t>(dim) * sizeof(uint16_t);
        ASSERT_EQ(cudaMemset(d_out_off.ptr, 0xA5, bytes), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_out_on.ptr, 0x5A, bytes), cudaSuccess);
        {
          const ScopedPrologueTiled off(0);
          ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                        &shape, d_x.ptr, static_cast<const float*>(d_rd.ptr),
                        two_stage != 0 ? static_cast<const float*>(d_rm.ptr)
                                       : nullptr,
                        d_out_off.ptr, nullptr, nullptr, nullptr),
                    cudaSuccess);
        }
        {
          const ScopedPrologueTiled on(1);
          ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologue(
                        &shape, d_x.ptr, static_cast<const float*>(d_rd.ptr),
                        two_stage != 0 ? static_cast<const float*>(d_rm.ptr)
                                       : nullptr,
                        d_out_on.ptr, nullptr, nullptr, nullptr),
                    cudaSuccess);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> h_off(static_cast<size_t>(rows) * dim);
        std::vector<uint16_t> h_on(static_cast<size_t>(rows) * dim);
        ASSERT_EQ(cudaMemcpy(h_off.data(), d_out_off.ptr, bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(h_on.data(), d_out_on.ptr, bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(std::memcmp(h_off.data(), h_on.data(), bytes), 0);
      }
    }
  }
}

TEST(RotatedLinearPrologueTest,
     PrologueTiledDelegationKernelIdentityAndGraphCapture) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  constexpr int32_t kInput = 2048;
  constexpr int32_t kD = 64;
  constexpr int32_t kM = kInput / kD;
  constexpr int32_t kMaxRows = 16;
  const std::vector<float> rot_d = MakeNonSymmetricMatrix(kD, 8501u);
  const std::vector<float> rot_m = MakeNonSymmetricMatrix(kM, 8502u);
  DeterministicRng rng(8503u);
  std::vector<uint16_t> x(static_cast<size_t>(kMaxRows) * kInput);
  for (uint16_t& v : x) v = ref::FloatToBf16Bits(rng.NextSigned() * 2.0f);

  ScopedDeviceBuffer d_x, d_out, d_rd, d_rm, d_scale, d_sum;
  ASSERT_TRUE(d_x.Allocate(x.size() * sizeof(uint16_t)));
  ASSERT_TRUE(d_out.Allocate(x.size() * sizeof(uint16_t)));
  ASSERT_TRUE(d_rd.Allocate(rot_d.size() * sizeof(float)));
  ASSERT_TRUE(d_rm.Allocate(rot_m.size() * sizeof(float)));
  ASSERT_TRUE(d_scale.Allocate(kMaxRows * sizeof(float)));
  ASSERT_TRUE(d_sum.Allocate(kMaxRows * sizeof(float)));
  ASSERT_EQ(cudaMemcpy(d_x.ptr, x.data(), x.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rd.ptr, rot_d.data(), rot_d.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_rm.ptr, rot_m.data(), rot_m.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  auto capture_one = [&](auto launch_fn, void** func_out,
                         dim3* grid_out) -> void {
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t status = launch_fn(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    size_t n = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &n), cudaSuccess);
    ASSERT_EQ(n, 1u);
    cudaGraphNode_t node = nullptr;
    ASSERT_EQ(cudaGraphGetNodes(graph, &node, &n), cudaSuccess);
    cudaKernelNodeParams params = {};
    ASSERT_EQ(cudaGraphKernelNodeGetParams(node, &params), cudaSuccess);
    *func_out = params.func;
    *grid_out = params.gridDim;
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  };

  void* tiled_func = nullptr;
  dim3 tiled_grid = {};
  {
    const LiteRtNvidiaRotatedLinearRotationShape rs = {
        1, kInput, kD, 1, kLiteRtNvidiaRotatedLinearRotationOutBf16};
    ASSERT_GT(LiteRtNvidiaRotatedLinearRotationTiles(&rs), 1);
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearRotation(
              &rs, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr, nullptr, 0, s);
        },
        &tiled_func, &tiled_grid));
    EXPECT_GT(tiled_grid.y, 1u);
  }

  void* prologue_func = nullptr;
  dim3 prologue_grid = {};
  {
    const ScopedPrologueTiled off(0);
    const LiteRtNvidiaRotatedLinearPrologueShape ps = {
        1,
        kInput,
        kD,
        1,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr, nullptr, nullptr,
              s);
        },
        &prologue_func, &prologue_grid));
    EXPECT_EQ(prologue_grid.y, 1u);
  }
  ASSERT_NE(tiled_func, prologue_func);

  // Default (unset env) delegates to tiled for rows <= 8.
  if (std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_PROLOGUE_TILED") == nullptr) {
    const LiteRtNvidiaRotatedLinearPrologueShape ps = {
        1,
        kInput,
        kD,
        1,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    void* func = nullptr;
    dim3 grid = {};
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr, nullptr, nullptr,
              s);
        },
        &func, &grid));
    EXPECT_EQ(func, tiled_func);
    EXPECT_GT(grid.y, 1u);
  }

  // Explicit on delegates for rows <= 8.
  for (const int32_t rows : {1, 4, 8}) {
    const ScopedPrologueTiled on(1);
    const LiteRtNvidiaRotatedLinearPrologueShape ps = {
        rows,
        kInput,
        kD,
        1,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    void* func = nullptr;
    dim3 grid = {};
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr, nullptr, nullptr,
              s);
        },
        &func, &grid));
    EXPECT_EQ(func, tiled_func) << "rows=" << rows;
    EXPECT_GT(grid.y, 1u) << "rows=" << rows;
  }

  // Rows > 8 stay on the prologue kernel.
  for (const int32_t rows : {9, 16}) {
    const ScopedPrologueTiled on(1);
    const LiteRtNvidiaRotatedLinearPrologueShape ps = {
        rows,
        kInput,
        kD,
        1,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    void* func = nullptr;
    dim3 grid = {};
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr, nullptr, nullptr,
              s);
        },
        &func, &grid));
    EXPECT_EQ(func, prologue_func) << "rows=" << rows;
    EXPECT_EQ(grid.y, 1u) << "rows=" << rows;
  }

  // Any guard failing stays on the prologue kernel: quant != None, row_scale,
  // row_sum, in-place (activation == x), tiles == 1 shape, or switch off.
  {
    const ScopedPrologueTiled on(1);
    const LiteRtNvidiaRotatedLinearPrologueShape ps = {
        1,
        kInput,
        kD,
        1,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    void* func = nullptr;
    dim3 grid = {};

    // row_scale != nullptr
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr,
              static_cast<float*>(d_scale.ptr), nullptr, s);
        },
        &func, &grid));
    EXPECT_EQ(func, prologue_func);

    // row_sum != nullptr
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr, nullptr,
              static_cast<float*>(d_sum.ptr), s);
        },
        &func, &grid));
    EXPECT_EQ(func, prologue_func);

    // in-place (activation == x)
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_x.ptr, nullptr, nullptr,
              s);
        },
        &func, &grid));
    EXPECT_EQ(func, prologue_func);

    // quant != None
    LiteRtNvidiaRotatedLinearPrologueShape ps_quant = ps;
    ps_quant.quant = kLiteRtNvidiaRotatedLinearQuantMain;
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps_quant, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr,
              static_cast<float*>(d_scale.ptr), nullptr, s);
        },
        &func, &grid));
    EXPECT_NE(func, tiled_func);
    EXPECT_EQ(grid.y, 1u);

    // Small shape with tiles == 1 (I=128, d=32, m=4)
    const LiteRtNvidiaRotatedLinearPrologueShape ps_small = {
        1,
        128,
        32,
        1,
        kLiteRtNvidiaRotatedLinearQuantNone,
        kLiteRtNvidiaRotatedLinearEmitDequantized};
    ASSERT_NO_FATAL_FAILURE(capture_one(
        [&](cudaStream_t s) {
          return LiteRtNvidiaLaunchRotatedLinearPrologue(
              &ps_small, d_x.ptr, static_cast<const float*>(d_rd.ptr),
              static_cast<const float*>(d_rm.ptr), d_out.ptr, nullptr, nullptr,
              s);
        },
        &func, &grid));
    EXPECT_NE(func, tiled_func);
    EXPECT_EQ(grid.y, 1u);
  }

  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
}  // namespace litert::nvidia
