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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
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
  ScopedDeviceBuffer d_rot_d;
  ScopedDeviceBuffer d_rot_m;
  ASSERT_TRUE(d_x.Allocate(kMaxElems * sizeof(uint16_t)));
  ASSERT_TRUE(d_act.Allocate(kMaxElems * sizeof(uint16_t)));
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
      std::printf(
          "  rows=%4d I=%4d d=%3d m=%3d two_stage=%d : %7.2f us/launch\n", rows,
          bc.input_size, bc.d, bc.d > 0 ? (bc.input_size / bc.d) : 0,
          bc.two_stage, us_per_launch);
    }
  }
  std::fflush(stdout);
}

}  // namespace
}  // namespace litert::nvidia
