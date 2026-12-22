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

// What the wide residual kernels decide on the host, their references
// against closed forms and cases worked by hand, and the layers of
// odml.clamped_relu_square against its definition: needs no GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/clamped_relu_square.h"
#include "litert/vendors/nvidia/trtllm/wide_residual.h"
#include "litert/vendors/nvidia/trtllm/wide_residual_reference.h"

namespace {

namespace ref = litert::nvidia::wide_residual_reference;
namespace crs = litert::nvidia::clamped_relu_square;
using Params = LiteRtNvidiaWideResidualParams;

Params Shape(int rows, int streams, int dim) {
  Params p{};
  p.rows = rows;
  p.streams = streams;
  p.dim = dim;
  p.act_type = kLiteRtNvidiaWideResidualFloat32;
  p.eps = 1e-5f;
  return p;
}

// Deterministic values in [lo, hi).
std::vector<float> Fill(size_t count, uint32_t seed, float lo, float hi) {
  std::vector<float> values(count);
  uint32_t x = seed * 2654435761u + 1;
  for (auto& value : values) {
    x = x * 1664525u + 1013904223u;
    value = lo + (hi - lo) * static_cast<float>(x >> 8) / 16777216.0f;
  }
  return values;
}

// ---------------------------------------------------------------------------
// odml.wide_residual_read
// ---------------------------------------------------------------------------

TEST(WideResidualReferenceTest, ReadWorkedByHand) {
  Params p = Shape(2, 2, 4);
  p.eps = 0.125f;
  p.w0[0] = 0.5f;
  p.w0[1] = 2.0f;
  const std::vector<float> streams = {
      1.0f, 2.0f, 3.0f, 4.0f,    // row 0, stream 0
      4.0f, 3.0f, 2.0f, 1.0f,    // row 0, stream 1
      2.0f, 0.0f, 0.0f, 0.0f,    // row 1, stream 0
      0.0f, 0.0f, 0.0f, -1.0f};  // row 1, stream 1
  const std::vector<float> norm_w = {1.0f, 2.0f, -1.0f, 0.5f};
  std::vector<double> out;
  ref::Read(p, streams, norm_w, out);
  ASSERT_EQ(out.size(), 8u);
  // Row 0: acc = (8.5, 7, 5.5, 4), mean square 167.5 / 4 = 41.875.
  const double f0 = 1.0 / std::sqrt(42.0);
  EXPECT_NEAR(out[0], 8.5 * f0, 1e-12);
  EXPECT_NEAR(out[1], 14.0 * f0, 1e-12);
  EXPECT_NEAR(out[2], -5.5 * f0, 1e-12);
  EXPECT_NEAR(out[3], 2.0 * f0, 1e-12);
  // Row 1: acc = (1, 0, 0, -2), mean square 5 / 4.
  const double f1 = 1.0 / std::sqrt(1.375);
  EXPECT_NEAR(out[4], 1.0 * f1, 1e-12);
  EXPECT_EQ(out[5], 0.0);
  EXPECT_EQ(out[6], 0.0);
  EXPECT_NEAR(out[7], -1.0 * f1, 1e-12);
}

TEST(WideResidualReferenceTest, ReadOfConstantStreams) {
  // Stream s holds c_s everywhere: acc = A = sum w_s c_s for every value, so
  // out[d] = A / sqrt(A^2 + eps) * norm_w[d].
  for (const int streams : {1, 3, 8}) {
    SCOPED_TRACE(streams);
    Params p = Shape(3, streams, 8);
    p.eps = 0.5f;
    std::vector<float> x(static_cast<size_t>(p.rows) * streams * p.dim);
    const std::vector<float> norm_w = Fill(p.dim, 3, -2.0f, 2.0f);
    std::vector<double> sums(p.rows, 0.0);
    for (int row = 0; row < p.rows; ++row) {
      for (int s = 0; s < streams; ++s) {
        p.w0[s] = 0.25f * static_cast<float>(s + 1);
        const float value = static_cast<float>(row + 1) - 0.5f * s;
        std::fill_n(
            x.begin() + (static_cast<size_t>(row) * streams + s) * p.dim, p.dim,
            value);
        sums[row] += 0.25 * (s + 1) * value;
      }
    }
    std::vector<double> out;
    ref::Read(p, x, norm_w, out);
    for (int row = 0; row < p.rows; ++row) {
      const double a = sums[row];
      for (int d = 0; d < p.dim; ++d) {
        EXPECT_NEAR(out[row * p.dim + d],
                    a / std::sqrt(a * a + 0.5) * norm_w[d], 1e-12)
            << row << " " << d;
      }
    }
  }
}

TEST(WideResidualReferenceTest, ReadWithoutEpsilonHasUnitRms) {
  for (const int streams : {1, 3, 8}) {
    Params p = Shape(4, streams, 64);
    p.eps = 0.0f;
    for (int s = 0; s < streams; ++s) p.w0[s] = 0.3f + 0.2f * s;
    const std::vector<float> x =
        Fill(static_cast<size_t>(p.rows) * streams * p.dim, 7, -3.0f, 3.0f);
    const std::vector<float> norm_w(p.dim, 1.0f);
    std::vector<double> out;
    ref::Read(p, x, norm_w, out);
    for (int row = 0; row < p.rows; ++row) {
      double squares = 0.0;
      for (int d = 0; d < p.dim; ++d) {
        squares += out[row * p.dim + d] * out[row * p.dim + d];
      }
      EXPECT_NEAR(squares / p.dim, 1.0, 1e-12) << streams << " " << row;
    }
  }
}

TEST(WideResidualReferenceTest, ReadOfZeroStreamsIsZero) {
  for (const int streams : {1, 3, 8}) {
    Params p = Shape(2, streams, 16);
    for (int s = 0; s < streams; ++s) p.w0[s] = 1.0f;
    const std::vector<float> x(static_cast<size_t>(p.rows) * streams * p.dim,
                               0.0f);
    const std::vector<float> norm_w = Fill(p.dim, 9, 0.5f, 1.5f);
    std::vector<double> out;
    ref::Read(p, x, norm_w, out);
    ASSERT_EQ(out.size(), static_cast<size_t>(p.rows) * p.dim);
    for (const double value : out) EXPECT_EQ(value, 0.0);
  }
}

// ---------------------------------------------------------------------------
// odml.wide_residual_write
// ---------------------------------------------------------------------------

TEST(WideResidualReferenceTest, WriteWorkedByHand) {
  Params p = Shape(2, 2, 4);
  p.w0[0] = 0.5f;
  p.w0[1] = -1.0f;
  p.w1[0] = 2.0f;
  p.w1[1] = 0.25f;
  const std::vector<float> streams = {
      1.0f, 2.0f, 3.0f, 4.0f,   // row 0, stream 0
      4.0f, 3.0f, 2.0f, 1.0f,   // row 0, stream 1
      0.0f, 0.0f, 0.0f, 8.0f,   // row 1, stream 0
      1.0f, 1.0f, 1.0f, 1.0f};  // row 1, stream 1
  const std::vector<float> update = {10.0f, 20.0f, 30.0f, 40.0f,   // row 0
                                     4.0f,  0.0f,  0.0f,  -4.0f};  // row 1
  std::vector<double> out;
  ref::Write(p, streams, update, out);
  const std::vector<double> want = {20.5, 41.0, 61.5, 82.0,  //
                                    -1.5, 2.0,  5.5,  9.0,   //
                                    8.0,  0.0,  0.0,  -4.0,  //
                                    0.0,  -1.0, -1.0, -2.0};
  ASSERT_EQ(out.size(), want.size());
  for (size_t i = 0; i < want.size(); ++i) {
    EXPECT_NEAR(out[i], want[i], 1e-12) << i;
  }
}

TEST(WideResidualReferenceTest, WriteKeepsOrReplacesAStream) {
  for (const int streams : {1, 3, 8}) {
    SCOPED_TRACE(streams);
    Params p = Shape(3, streams, 8);
    const std::vector<float> x =
        Fill(static_cast<size_t>(p.rows) * streams * p.dim, 13, -2.0f, 2.0f);
    const std::vector<float> update =
        Fill(static_cast<size_t>(p.rows) * p.dim, 14, -2.0f, 2.0f);
    std::vector<double> out;
    // Full retention, no write: the streams as they were.
    for (int s = 0; s < streams; ++s) {
      p.w0[s] = 1.0f;
      p.w1[s] = 0.0f;
    }
    ref::Write(p, x, update, out);
    ASSERT_EQ(out.size(), x.size());
    for (size_t i = 0; i < x.size(); ++i) EXPECT_EQ(out[i], x[i]);
    // No retention, a write of s + 1: every stream a multiple of the update.
    for (int s = 0; s < streams; ++s) {
      p.w0[s] = 0.0f;
      p.w1[s] = static_cast<float>(s + 1);
    }
    ref::Write(p, x, update, out);
    for (int row = 0; row < p.rows; ++row) {
      for (int s = 0; s < streams; ++s) {
        for (int d = 0; d < p.dim; ++d) {
          EXPECT_EQ(out[(static_cast<size_t>(row) * streams + s) * p.dim + d],
                    (s + 1) * static_cast<double>(update[row * p.dim + d]));
        }
      }
    }
    // Zero streams take only the update's share, whatever the retention.
    for (int s = 0; s < streams; ++s) p.w0[s] = 0.75f;
    const std::vector<float> zeros(x.size(), 0.0f);
    ref::Write(p, zeros, update, out);
    for (int row = 0; row < p.rows; ++row) {
      for (int s = 0; s < streams; ++s) {
        for (int d = 0; d < p.dim; ++d) {
          EXPECT_EQ(out[(static_cast<size_t>(row) * streams + s) * p.dim + d],
                    (s + 1) * static_cast<double>(update[row * p.dim + d]));
        }
      }
    }
  }
}

TEST(WideResidualReferenceTest, StoredRoundsAndSaturatesFloat16) {
  EXPECT_EQ(ref::Stored(ref::kFloat32, 1e6), 1e6f);
  EXPECT_EQ(ref::Stored(ref::kFloat16, 1e6), 65504.0f);
  EXPECT_EQ(ref::Stored(ref::kFloat16, -1e6), -65504.0f);
  EXPECT_EQ(ref::Stored(ref::kFloat16, 1.0 + std::ldexp(1.0, -11)), 1.0f);
  EXPECT_EQ(ref::Stored(ref::kBFloat16, 1.0 + 3 * std::ldexp(1.0, -8)),
            1.0f + std::ldexp(1.0f, -6));
  EXPECT_EQ(ref::Rounded(ref::kBFloat16, 1.0f + std::ldexp(1.0f, -8)), 1.0f);
  EXPECT_EQ(ref::Rounded(ref::kFloat32, 0.1f), 0.1f);
  // A comparison expects the exact value, saturated for float16 alone.
  EXPECT_EQ(ref::Expected(ref::kFloat32, 1e6), 1e6);
  EXPECT_EQ(ref::Expected(ref::kBFloat16, -1e6), -1e6);
  EXPECT_EQ(ref::Expected(ref::kFloat16, 1e6), 65504.0);
  EXPECT_EQ(ref::Expected(ref::kFloat16, -1e6), -65504.0);
  EXPECT_EQ(ref::Expected(ref::kFloat16, 0.1), 0.1);
  EXPECT_EQ(static_cast<int>(kLiteRtNvidiaWideResidualFloat32), ref::kFloat32);
  EXPECT_EQ(static_cast<int>(kLiteRtNvidiaWideResidualFloat16), ref::kFloat16);
  EXPECT_EQ(static_cast<int>(kLiteRtNvidiaWideResidualBFloat16),
            ref::kBFloat16);
}

// ---------------------------------------------------------------------------
// Supports
// ---------------------------------------------------------------------------

TEST(WideResidualParamsTest, SupportsAcceptsTheContractShapes) {
  for (const int rows : {1, 128, 1024, 2 * 1024}) {
    for (const int act :
         {kLiteRtNvidiaWideResidualFloat32, kLiteRtNvidiaWideResidualFloat16,
          kLiteRtNvidiaWideResidualBFloat16}) {
      Params p = Shape(rows, 3, 3072);
      p.act_type = act;
      EXPECT_TRUE(LiteRtNvidiaWideResidualSupports(&p)) << rows << " " << act;
    }
  }
  for (int streams = 1; streams <= 8; ++streams) {
    Params p = Shape(4, streams, 3072);
    EXPECT_TRUE(LiteRtNvidiaWideResidualSupports(&p)) << streams;
  }
  for (const int dim : {4, 8, 64, 4096, 8192, 8196, 65536}) {
    Params p = Shape(4, 3, dim);
    EXPECT_TRUE(LiteRtNvidiaWideResidualSupports(&p)) << dim;
  }
  Params p = Shape(1, 3, 3072);
  p.eps = 0.0f;
  p.w0[0] = -1e30f;
  p.w1[2] = 1e30f;
  EXPECT_TRUE(LiteRtNvidiaWideResidualSupports(&p));
  // The weights past the last stream do not count.
  p.w0[3] = std::numeric_limits<float>::quiet_NaN();
  p.w1[7] = std::numeric_limits<float>::infinity();
  EXPECT_TRUE(LiteRtNvidiaWideResidualSupports(&p));
}

TEST(WideResidualParamsTest, SupportsRefusesEverythingElse) {
  const Params good = Shape(4, 3, 3072);
  ASSERT_TRUE(LiteRtNvidiaWideResidualSupports(&good));
  EXPECT_FALSE(LiteRtNvidiaWideResidualSupports(nullptr));
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const auto refuses = [&](void (*change)(Params*)) {
    Params p = good;
    change(&p);
    return !LiteRtNvidiaWideResidualSupports(&p);
  };
  EXPECT_TRUE(refuses([](Params* p) { p->rows = 0; }));
  EXPECT_TRUE(refuses([](Params* p) { p->rows = -1; }));
  EXPECT_TRUE(refuses([](Params* p) { p->streams = 0; }));
  EXPECT_TRUE(refuses([](Params* p) { p->streams = 9; }));
  EXPECT_TRUE(refuses([](Params* p) { p->dim = 0; }));
  EXPECT_TRUE(refuses([](Params* p) { p->dim = 2; }));
  EXPECT_TRUE(refuses([](Params* p) { p->dim = 6; }));
  EXPECT_TRUE(refuses([](Params* p) { p->dim = 3073; }));
  EXPECT_TRUE(refuses([](Params* p) { p->dim = 65540; }));
  EXPECT_TRUE(refuses([](Params* p) { p->act_type = -1; }));
  EXPECT_TRUE(refuses([](Params* p) { p->act_type = 3; }));
  EXPECT_TRUE(refuses([](Params* p) { p->eps = -1e-6f; }));
  // More chunks than the write's grid has blocks for.
  EXPECT_TRUE(refuses([](Params* p) {
    p->rows = std::numeric_limits<int32_t>::max();
    p->dim = 65536;
  }));
  for (const float bad : {nan, inf, -inf}) {
    Params p = good;
    p.eps = bad;
    EXPECT_FALSE(LiteRtNvidiaWideResidualSupports(&p)) << bad;
    for (int s = 0; s < 3; ++s) {
      p = good;
      p.w0[s] = bad;
      EXPECT_FALSE(LiteRtNvidiaWideResidualSupports(&p)) << bad << " " << s;
      p = good;
      p.w1[s] = bad;
      EXPECT_FALSE(LiteRtNvidiaWideResidualSupports(&p)) << bad << " " << s;
    }
  }
}

// ---------------------------------------------------------------------------
// odml.clamped_relu_square
// ---------------------------------------------------------------------------

TEST(ClampedReluSquareTest, ReferenceWorkedByHand) {
  EXPECT_NEAR(crs::Reference(16.0, 16.0),
              256.0 * std::tanh(1.0) * std::tanh(1.0), 1e-10);
  EXPECT_NEAR(crs::Reference(8.0, 16.0),
              256.0 * std::tanh(0.5) * std::tanh(0.5), 1e-10);
  EXPECT_EQ(crs::Reference(-1.0, 16.0), 0.0);
  EXPECT_EQ(crs::Reference(0.0, 16.0), 0.0);
  EXPECT_NEAR(crs::Reference(1e30, 16.0), 256.0, 1e-10);
  // A small x passes: tanh(x) ~ x.
  EXPECT_NEAR(crs::Reference(0.001, 16.0), 1e-6, 1e-12);
  // Without a limit: a squared ReLU.
  EXPECT_EQ(crs::Reference(3.0, 0.0), 9.0);
  EXPECT_EQ(crs::Reference(3.0, -1.0), 9.0);
  EXPECT_EQ(crs::Reference(-5.0, -1.0), 0.0);
  EXPECT_DOUBLE_EQ(crs::Reference(1e30, 0.0), 1e60);
}

TEST(ClampedReluSquareTest, PlanOfALimit) {
  for (const bool half : {false, true}) {
    for (const bool scaled : {false, true}) {
      const crs::Plan plan = crs::MakePlan(16.0f, half, scaled);
      EXPECT_EQ(plan.limit, 16.0f);
      EXPECT_EQ(plan.clip_max, 320.0f);
      EXPECT_EQ(plan.inv_limit, 0.0625f);
      EXPECT_EQ(plan.scaled_tanh, scaled);
      // 16^2 fits a float16.
      EXPECT_FALSE(plan.saturate);
      // 16-bit tensors compute in FP32 unless told otherwise.
      EXPECT_TRUE(plan.widen);
    }
  }
  EXPECT_TRUE(crs::MakePlan(16.0f, false).scaled_tanh);
  // 300^2 does not fit a float16; it fits the others.
  EXPECT_TRUE(crs::MakePlan(300.0f, true).saturate);
  EXPECT_FALSE(crs::MakePlan(300.0f, false).saturate);
  EXPECT_FALSE(crs::MakePlan(255.9f, true).saturate);
  EXPECT_TRUE(crs::MakePlan(256.0f, true).saturate);
  // No limit: nothing bounds the square.
  for (const float limit : {0.0f, -1.0f}) {
    const crs::Plan plan = crs::MakePlan(limit, true);
    EXPECT_EQ(plan.limit, 0.0f);
    EXPECT_TRUE(plan.saturate);
    EXPECT_FALSE(crs::MakePlan(limit, false).saturate);
  }
}

TEST(ClampedReluSquareTest, TanhOfTwentyRoundsToOne) {
  // What makes the clip to [0, 20 * limit] equal the definition's clamp.
  EXPECT_EQ(std::tanh(20.0f), 1.0f);
}

TEST(ClampedReluSquareTest, LayersEqualTheDefinition) {
  const float inf = std::numeric_limits<float>::infinity();
  const float xs[] = {-inf,   -1e30f, -320.1f, -1.0f, -0.0f,  0.0f,
                      1e-30f, 1.0f,   15.9f,   16.0f, 100.0f, 319.9f,
                      320.0f, 320.1f, 1e30f,   inf};
  for (const float limit : {16.0f, 1.0f, 0.5f, 300.0f, 0.0f, -1.0f}) {
    for (const bool scaled : {true, false}) {
      for (const bool half : {false, true}) {
        const crs::Plan plan = crs::MakePlan(limit, half, scaled);
        for (const float x : xs) {
          SCOPED_TRACE(::testing::Message()
                       << "x=" << x << " limit=" << limit
                       << " scaled=" << scaled << " half=" << half);
          double want = crs::Reference(x, limit);
          if (plan.saturate) want = std::min(want, 65500.0);
          const float got = crs::EvalPlan(plan, x);
          if (want > std::numeric_limits<float>::max()) {
            EXPECT_EQ(got, inf);
          } else {
            EXPECT_NEAR(got, want, 1e-5 * std::max(1.0, want));
          }
          EXPECT_GE(got, 0.0f);
          if (half) EXPECT_LE(got, 65500.0f);
        }
      }
    }
  }
}

}  // namespace
