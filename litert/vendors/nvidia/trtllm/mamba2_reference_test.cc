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

#include "litert/vendors/nvidia/trtllm/mamba2_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"

namespace {

namespace ref = litert::nvidia::mamba2_reference;
using Shape = LiteRtNvidiaMamba2BlockShape;

TEST(Mamba2BlockTest, WorkspaceHoldsConvolutionTwoHeadArraysAndScan) {
  for (Shape s : {Shape{4096, 8, 16, 16, 2, 2, 4, 0, 1e-5, 0, 0, 20},
                  Shape{128, 32, 32, 64, 4, 4, 4, 1, 1e-5, 0, 0, 20},
                  Shape{1024, 128, 64, 128, 8, 8, 4, 7, 1e-5, .01, 1, 20}}) {
    SCOPED_TRACE(s.heads);
    EXPECT_TRUE(LiteRtNvidiaMamba2BlockSupports(&s));
    const size_t bytes = LiteRtNvidiaMamba2BlockWorkspaceBytes(&s);
    EXPECT_EQ(bytes % 256, 0);
    EXPECT_EQ(bytes, sizeof(float) * s.rows * 2 *
                         (s.heads * (s.head_dim + 1) + s.groups * s.state_size));
    s.rows = 1;
    EXPECT_TRUE(LiteRtNvidiaMamba2BlockSupports(&s));
    EXPECT_EQ(LiteRtNvidiaMamba2BlockWorkspaceBytes(&s) % 256, 0);
  }
}

TEST(Mamba2BlockTest, AcceptsTensorRtSuballocationAt128ByteOffset) {
  alignas(256) std::byte storage[512];
  EXPECT_TRUE(LiteRtNvidiaMamba2BlockWorkspaceAligned(storage));
  EXPECT_TRUE(LiteRtNvidiaMamba2BlockWorkspaceAligned(storage + 128));
  EXPECT_FALSE(LiteRtNvidiaMamba2BlockWorkspaceAligned(storage + 129));
  EXPECT_FALSE(LiteRtNvidiaMamba2BlockWorkspaceAligned(nullptr));
}

TEST(Mamba2BlockTest, RejectsInvalidShapesBeforeWorkspaceArithmetic) {
  const Shape good{1, 8, 16, 16, 2, 2, 4, 7, 1e-5, .1, .5, 20};
  EXPECT_EQ(LiteRtNvidiaMamba2BlockWorkspaceBytes(nullptr), 0);
  const auto reject = [](Shape bad) {
    EXPECT_FALSE(LiteRtNvidiaMamba2BlockSupports(&bad));
    EXPECT_EQ(LiteRtNvidiaMamba2BlockWorkspaceBytes(&bad), 0);
  };
  for (auto field : {&Shape::rows, &Shape::heads, &Shape::head_dim,
                     &Shape::state_size, &Shape::groups, &Shape::norm_groups,
                     &Shape::conv_kernel}) {
    Shape bad = good;
    bad.*field = 0;
    reject(bad);
    bad.*field = std::numeric_limits<int>::max();
    reject(bad);
  }
  Shape bad = good;
  bad.groups = 3;
  reject(bad);
  bad = good;
  bad.norm_groups = 5;
  reject(bad);
  bad = good;
  bad.dt_min = 1;
  reject(bad);
  bad = good;
  bad.dt_max = std::numeric_limits<float>::quiet_NaN();
  reject(bad);
  bad = good;
  bad.flags = 8;
  reject(bad);
  bad = good;
  bad.eps = 0;
  reject(bad);
}

std::vector<float> Values(int length, int seed) {
  std::vector<float> result(length);
  for (int i = 0; i < length; ++i) {
    result[i] = .6 * std::sin((seed + .13) * (i + 1));
  }
  return result;
}

struct Example {
  Shape shape{11, 4, 3, 16, 2, 3, 4, 0, 1e-4, .55, .8, 20};
  static constexpr int kI = 12, kC = 76, kW = 92;
  std::vector<float> projected = Values(shape.rows * kW, 1);
  std::vector<float> conv = Values(3 * kC, 2);
  std::vector<float> state = Values(kI * 16, 3);
  std::vector<float> kernel = Values(4 * kC, 4);
  std::vector<float> bias = Values(kC, 5);
  std::vector<float> dt_bias = Values(4, 6);
  std::vector<float> a = {-.3, -.2, -.1, -.4};
  std::vector<float> d = Values(4, 7);
  std::vector<float> norm = Values(kI, 8);

  LiteRtNvidiaMamba2BlockWeights Weights() const {
    return {kernel.data(), bias.data(), dt_bias.data(),
            a.data(), d.data(), norm.data()};
  }
};

// Independent SSD formulation on the example (inputs are below the softplus
// threshold). In each chunk form the causal matrix C B^T, modulate it by
// exp(prefix[t]-prefix[j]), then contract with dt*x. Only chunk boundaries
// carry state, via a single weighted sum of outer products for the chunk.
ref::Result<double> Chunked(const Example& e, const std::vector<float>& mask,
                            bool clamp) {
  constexpr int kI = Example::kI, kC = Example::kC, kW = Example::kW;
  const int rows = e.shape.rows;
  std::vector<float> window = e.conv;
  for (int r = 0; r < rows; ++r) {
    const auto raw = e.projected.begin() + r * kW + kI;
    window.insert(window.end(), raw, raw + kC);
  }
  const int count = std::count(mask.begin(), mask.end(), 1);
  ref::Result<double> result;
  result.conv_state.assign(window.begin() + count * kC,
                           window.begin() + (count + 3) * kC);
  result.ssm_state.assign(e.state.begin(), e.state.end());
  result.output.resize(rows * kI);
  std::vector<double> x(rows * kC);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < kC; ++c) {
      double v = e.bias[c];
      for (int j = 0; j < 4; ++j) {
        v += double(e.kernel[j * kC + c]) * window[(r + j) * kC + c];
      }
      x[r * kC + c] = mask[r] * v / (1 + std::exp(-v));
    }
  }
  constexpr int kChunk = 4;
  for (int i = 0; i < kI; ++i) {
    const int h = i / 3;
    const int b = kI + (h / 2) * 16, c = b + 32;
    double* state = result.ssm_state.data() + 16 * i;
    for (int start = 0; start < rows; start += kChunk) {
      const int length = std::min(kChunk, rows - start);
      double prefix[kChunk + 1] = {}, dx[kChunk];
      for (int j = 0; j < length; ++j) {
        const int r = start + j;
        const double z = double(e.projected[(r + 1) * kW - 4 + h]) + e.dt_bias[h];
        double dt = std::log(1 + std::exp(z));
        if (clamp) dt = std::clamp<double>(dt, e.shape.dt_min, e.shape.dt_max);
        prefix[j + 1] = prefix[j] + e.a[h] * dt * mask[r];
        dx[j] = dt * mask[r] * x[r * kC + i];
      }
      for (int t = 0; t < length; ++t) {
        const int r = start + t;
        double y = e.d[h] * x[r * kC + i];
        for (int n = 0; n < 16; ++n) {
          y += std::exp(prefix[t + 1]) * state[n] * x[r * kC + c + n];
        }
        for (int j = 0; j <= t; ++j) {
          double cb = 0;
          for (int n = 0; n < 16; ++n) {
            cb += x[r * kC + c + n] * x[(start + j) * kC + b + n];
          }
          y += cb * std::exp(prefix[t + 1] - prefix[j + 1]) * dx[j];
        }
        const double gate = e.projected[r * kW + i];
        result.output[r * kI + i] = y * gate / (1 + std::exp(-gate));
      }
      for (int n = 0; n < 16; ++n) {
        state[n] *= std::exp(prefix[length]);
        for (int j = 0; j < length; ++j) {
          state[n] += std::exp(prefix[length] - prefix[j + 1]) * dx[j] *
                      x[(start + j) * kC + b + n];
        }
      }
    }
  }
  for (int i = 0; i < rows * kI; i += 4) {
    double variance = 0;
    for (int j = i; j < i + 4; ++j) variance += std::pow(result.output[j], 2) / 4;
    for (int j = i; j < i + 4; ++j) {
      result.output[j] *= e.norm[j % kI] / std::sqrt(e.shape.eps + variance);
    }
  }
  return result;
}

TEST(Mamba2ReferenceTest, IndependentChunkedSsdIncludingPartialLastChunk) {
  Example e;
  for (bool clamp : {false, true}) {
    for (int valid : {11, 7, 0}) {
      SCOPED_TRACE(clamp);
      SCOPED_TRACE(valid);
      std::vector<float> mask(11);
      std::fill_n(mask.begin(), valid, 1);
      e.shape.flags = (valid == 11 ? 0 : kLiteRtNvidiaMamba2HasValid) |
                      (clamp ? kLiteRtNvidiaMamba2ClampMin |
                                   kLiteRtNvidiaMamba2ClampMax : 0);
      const auto want = Chunked(e, mask, clamp);
      const auto got = ref::Run<double>(e.shape, e.Weights(), e.projected.data(),
                                       valid == 11 ? nullptr : mask.data(),
                                       e.conv.data(), e.state.data());
      EXPECT_EQ(got.conv_state, want.conv_state);
      for (size_t i = 0; i < want.output.size(); ++i) {
        ASSERT_NEAR(got.output[i], want.output[i], 1e-9 * std::abs(want.output[i]))
            << i;
      }
      for (size_t i = 0; i < want.ssm_state.size(); ++i) {
        ASSERT_NEAR(got.ssm_state[i], want.ssm_state[i],
                    1e-9 * std::abs(want.ssm_state[i])) << i;
      }
    }
  }
}

TEST(Mamba2ReferenceTest, RightPaddingDoesNotAdvanceEitherState) {
  Example e;
  e.shape.flags = kLiteRtNvidiaMamba2HasValid;
  const float mask[] = {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const auto all = ref::Run<float>(e.shape, e.Weights(), e.projected.data(),
                                   mask, e.conv.data(), e.state.data());
  Shape step = e.shape;
  step.rows = 1;
  auto conv = e.conv, state = e.state;
  for (int r = 0; r < e.shape.rows; ++r) {
    auto one = ref::Run<float>(step, e.Weights(),
                               e.projected.data() + r * Example::kW, mask + r,
                               conv.data(), state.data());
    if (r >= 2) {
      EXPECT_EQ(one.ssm_state, state) << r;
      EXPECT_EQ(one.conv_state, conv) << r;
      EXPECT_EQ(one.output, std::vector<float>(Example::kI, 0)) << r;
    }
    EXPECT_TRUE(std::equal(one.output.begin(), one.output.end(),
                           all.output.begin() + r * Example::kI)) << r;
    conv = one.conv_state;
    state = one.ssm_state;
  }
  EXPECT_EQ(all.ssm_state, state);
  EXPECT_EQ(all.conv_state, conv);
}

TEST(Mamba2ReferenceTest, NonPrefixMaskSelectsRawWindowByCountNotPositions) {
  Example e;
  e.shape.flags = kLiteRtNvidiaMamba2HasValid;
  e.shape.rows = 3;
  const std::vector<float> mask{0, 1, 0};
  auto got = ref::Run<double>(e.shape, e.Weights(), e.projected.data(),
                              mask.data(), e.conv.data(), e.state.data());
  auto want = Chunked(e, mask, false);
  EXPECT_EQ(got.conv_state, want.conv_state);
  EXPECT_EQ(got.conv_state.back(), e.projected[Example::kI + Example::kC - 1]);
  for (size_t i = 0; i < want.output.size(); ++i) {
    ASSERT_NEAR(got.output[i], want.output[i], 1e-12) << i;
  }
}

TEST(Mamba2ReferenceTest, SoftplusBranchesTapOrderAndGatedNorm) {
  // One active state value: x = SiLU(2*3 + 5*7 - 40), B = C = SiLU(1).
  // With A = D = 0, S' = dt*x*B, y = S'*C. Gate weight is one.
  Shape s{1, 1, 1, 16, 1, 1, 2, 0, .25, 0, 0, 1};
  std::vector<float> kernel(66), bias(33), state(16), history(33), proj(35);
  kernel[0] = 2;
  kernel[33] = 5;
  history[0] = 3;
  bias[0] = -40;
  bias[1] = bias[17] = 1;
  proj[0] = 1;
  proj[1] = 7;
  const float zero = 0, scale = 2;
  LiteRtNvidiaMamba2BlockWeights w{kernel.data(), bias.data(), &zero,
                                  &zero, &zero, &scale};
  const double a = 1 / (1 + std::exp(-1.0));
  for (float dt : {0.f, 1.f, 2.f}) {
    proj.back() = dt;
    const auto got = ref::Run<double>(s, w, proj.data(), nullptr,
                                      history.data(), state.data());
    const double step = dt == 2 ? 2 : std::log1p(std::exp(double(dt)));
    const double u = step * a * a * a * a;
    EXPECT_NEAR(got.ssm_state[0], step * a * a, 1e-12) << dt;
    EXPECT_NEAR(got.output[0], 2 * u / std::sqrt(u * u + .25), 1e-12) << dt;
    EXPECT_EQ(got.conv_state[0], 7) << dt;
  }
}

}  // namespace
