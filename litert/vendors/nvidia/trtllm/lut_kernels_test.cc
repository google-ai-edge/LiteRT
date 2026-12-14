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

// The LUT-coded weight kernels (lut_linear.h, lut_moe.h) against a double
// precision host reference, on NVFP4 and FP8 weights with the tables of
// NVIDIA Model Optimizer exports.

#include "cuda_runtime_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_moe.h"

namespace {

// E2M1 (the order of a 4-bit code's unsigned bit pattern) and E4M3 values.
float E2m1(int code) {
  static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[code & 7];
  return (code & 8) ? -v : v;
}

float E4m3(int code) {
  const int sign = (code >> 7) & 1;
  const int exp = (code >> 3) & 15;
  const int man = code & 7;
  float v;
  if (exp == 15 && man == 7) {
    v = NAN;
  } else if (exp == 0) {
    v = std::ldexp(static_cast<float>(man) / 8.0f, -6);
  } else {
    v = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  }
  return sign ? -v : v;
}

LiteRtNvidiaLutTables Tables(int code_bits) {
  LiteRtNvidiaLutTables t{};
  for (int i = 0; i < 256; ++i) {
    t.code[i] = code_bits == 4 ? (i < 16 ? E2m1(i) : 0.0f) : E4m3(i);
    t.scale[i] = E4m3(i);
  }
  return t;
}

uint16_t ToBf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  const uint32_t rounding = 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

float FromBf16(uint16_t v) {
  const uint32_t bits = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

struct Weights {
  int n, k, bits, block;
  std::vector<uint8_t> codes;   // [n, k * bits / 8]
  std::vector<uint8_t> scales;  // [n, k / block]
  float tensor_scale;
  double At(const LiteRtNvidiaLutTables& t, int row, int col) const {
    const size_t row_bytes = static_cast<size_t>(k) * bits / 8;
    int code;
    if (bits == 4) {
      const uint8_t b = codes[row * row_bytes + col / 2];
      code = (col & 1) ? (b >> 4) : (b & 15);
    } else {
      code = codes[row * row_bytes + col];
    }
    double s = 1.0;
    if (block != 0) s = t.scale[scales[row * (k / block) + col / block]];
    return static_cast<double>(t.code[code]) * s * tensor_scale;
  }
};

// Random codes; scale codes of positive, finite E4M3 values of moderate size.
Weights RandomWeights(std::mt19937& rng, int n, int k, int bits, int block,
                      float tensor_scale) {
  Weights w{n, k, bits, block, {}, {}, tensor_scale};
  w.codes.resize(static_cast<size_t>(n) * k * bits / 8);
  std::uniform_int_distribution<int> byte(0, 255);
  for (auto& b : w.codes) {
    int v = byte(rng);
    if (bits == 8) {
      // No NaN codes (0x7f, 0xff).
      if ((v & 0x7f) == 0x7f) v &= 0xfe;
    }
    b = static_cast<uint8_t>(v);
  }
  if (block != 0) {
    w.scales.resize(static_cast<size_t>(n) * (k / block));
    // E4M3 codes 0x28..0x48: 2^-2 .. 2^2 roughly.
    std::uniform_int_distribution<int> sc(0x28, 0x48);
    for (auto& s : w.scales) s = static_cast<uint8_t>(sc(rng));
  }
  return w;
}

template <typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&device),
                       host.size() * sizeof(T) + 16),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpy(device, host.data(), host.size() * sizeof(T),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return device;
}

template <typename T>
std::vector<T> Download(const T* device, size_t count) {
  std::vector<T> host(count);
  EXPECT_EQ(cudaMemcpy(host.data(), device, count * sizeof(T),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return host;
}

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

double Act(double v, int fn) {
  if (fn == kLiteRtNvidiaLutActivationRelu) return v > 0 ? v : 0;
  if (fn == kLiteRtNvidiaLutActivationReluSquare) return v > 0 ? v * v : 0;
  return v;
}

struct LinearCase {
  int rows, n, k, bits, block, act_type, out_type, fn;
};

class LutLinearTest : public ::testing::TestWithParam<LinearCase> {};

TEST_P(LutLinearTest, MatchesReference) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU";
  const LinearCase c = GetParam();
  std::mt19937 rng(1234 + c.rows * 7 + c.n + c.bits);
  const auto tables = Tables(c.bits);
  const Weights w = RandomWeights(rng, c.n, c.k, c.bits, c.block, 0.0123f);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(c.rows) * c.k);
  for (auto& v : x) v = normal(rng);
  std::vector<uint16_t> x16(x.size());
  if (c.act_type == kLiteRtNvidiaLutBf16) {
    for (size_t i = 0; i < x.size(); ++i) {
      x16[i] = ToBf16(x[i]);
      x[i] = FromBf16(x16[i]);  // the reference sees the BF16 values
    }
  }
  void* d_x = c.act_type == kLiteRtNvidiaLutBf16
                  ? static_cast<void*>(Upload(x16))
                  : static_cast<void*>(Upload(x));
  uint8_t* d_codes = Upload(w.codes);
  uint8_t* d_scales = c.block != 0 ? Upload(w.scales) : nullptr;
  const size_t out_count = static_cast<size_t>(c.rows) * c.n;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_out, out_count * 4), cudaSuccess);

  LiteRtNvidiaLutLinearArgs args{};
  args.activation = d_x;
  args.activation_type = c.act_type;
  args.output = d_out;
  args.output_type = c.out_type;
  args.rows = c.rows;
  args.input_size = c.k;
  args.output_size = c.n;
  args.activation_fn = c.fn;
  args.weights = {d_codes, d_scales, w.tensor_scale, c.bits, c.block};
  ASSERT_EQ(LiteRtNvidiaLaunchLutLinear(&args, &tables, nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<float> got(out_count);
  if (c.out_type == kLiteRtNvidiaLutBf16) {
    auto raw = Download(static_cast<const uint16_t*>(d_out), out_count);
    for (size_t i = 0; i < out_count; ++i) got[i] = FromBf16(raw[i]);
  } else {
    got = Download(static_cast<const float*>(d_out), out_count);
  }
  // The GEMV sums FP32 products; the GEMM takes FP32 activations as a BF16
  // high and low part (16 of 24 bits) or BF16 ones exactly.
  const bool gemm = c.rows > kLiteRtNvidiaLutGemvMaxRows;
  const double rel =
      c.out_type == kLiteRtNvidiaLutBf16 ? 8e-3
      : (gemm && c.act_type == kLiteRtNvidiaLutFloat32) ? 4e-5
                                                        : 2e-5;
  int bad = 0;
  for (int r = 0; r < c.rows; ++r) {
    for (int n = 0; n < c.n; ++n) {
      double ref = 0.0;
      double mag = 0.0;
      for (int k = 0; k < c.k; ++k) {
        const double p = static_cast<double>(x[r * c.k + k]) * w.At(tables, n, k);
        ref += p;
        mag += std::fabs(p);
      }
      const double want = Act(ref, c.fn);
      const double got_v = got[static_cast<size_t>(r) * c.n + n];
      double tol = rel * mag + 1e-7;
      if (c.fn == kLiteRtNvidiaLutActivationReluSquare) {
        tol = rel * mag * (2 * std::fabs(ref) + rel * mag) + 1e-7;
      }
      if (c.out_type == kLiteRtNvidiaLutBf16) tol += std::fabs(want) * 8e-3;
      if (!(std::fabs(got_v - want) <= tol)) {
        if (++bad <= 5) {
          ADD_FAILURE() << "row " << r << " n " << n << " got " << got_v
                        << " want " << want << " tol " << tol;
        }
      }
    }
  }
  EXPECT_EQ(bad, 0);
  cudaFree(d_x);
  cudaFree(d_codes);
  if (d_scales) cudaFree(d_scales);
  cudaFree(d_out);
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, LutLinearTest,
    ::testing::Values(
        // NVFP4 decode / verify / prefill rows, the expert and shared shapes.
        LinearCase{1, 1856, 2688, 4, 16, 0, 0, 0},
        LinearCase{1, 2688, 1856, 4, 16, 0, 0, 2},
        LinearCase{3, 512, 3712, 4, 16, 0, 0, 1},
        LinearCase{8, 384, 2688, 4, 16, 1, 0, 0},
        LinearCase{1, 448, 4096, 4, 16, 1, 1, 0},
        LinearCase{9, 448, 2688, 4, 16, 0, 0, 0},
        LinearCase{128, 1856, 2688, 4, 16, 0, 0, 2},
        LinearCase{130, 200, 1856, 4, 16, 1, 0, 0},
        LinearCase{64, 256, 2688, 4, 32, 0, 1, 0},
        // FP8 per-tensor (Mamba projections).
        LinearCase{1, 640, 2688, 8, 0, 0, 0, 0},
        LinearCase{2, 384, 4096, 8, 0, 0, 0, 0},
        LinearCase{128, 640, 2688, 8, 0, 0, 0, 0},
        LinearCase{77, 130, 4096, 8, 16, 1, 0, 0}));

struct MoeCase {
  int rows, experts, top_k, model_dim, hidden_dim, fn;
};

class LutMoeTest : public ::testing::TestWithParam<MoeCase> {};

TEST_P(LutMoeTest, MatchesReference) {
  if (!HaveGpu()) GTEST_SKIP() << "no GPU";
  const MoeCase c = GetParam();
  std::mt19937 rng(99 + c.rows);
  const auto tables = Tables(4);
  const int block = 16;
  // The arena: per expert, up codes, up scales, down codes, down scales.
  const size_t up_codes = static_cast<size_t>(c.hidden_dim) * c.model_dim / 2;
  const size_t up_scales = static_cast<size_t>(c.hidden_dim) * c.model_dim / block;
  const size_t down_codes = static_cast<size_t>(c.model_dim) * c.hidden_dim / 2;
  const size_t down_scales = static_cast<size_t>(c.model_dim) * c.hidden_dim / block;
  const size_t stride = up_codes + up_scales + down_codes + down_scales;
  std::vector<uint8_t> arena(stride * c.experts);
  std::vector<Weights> ups, downs;
  std::vector<float> up_ts(c.experts), down_ts(c.experts);
  std::uniform_real_distribution<float> ts(0.005f, 0.02f);
  for (int e = 0; e < c.experts; ++e) {
    up_ts[e] = ts(rng);
    down_ts[e] = ts(rng);
    ups.push_back(RandomWeights(rng, c.hidden_dim, c.model_dim, 4, block, up_ts[e]));
    downs.push_back(RandomWeights(rng, c.model_dim, c.hidden_dim, 4, block, down_ts[e]));
    uint8_t* at = arena.data() + e * stride;
    std::memcpy(at, ups[e].codes.data(), up_codes);
    std::memcpy(at + up_codes, ups[e].scales.data(), up_scales);
    std::memcpy(at + up_codes + up_scales, downs[e].codes.data(), down_codes);
    std::memcpy(at + up_codes + up_scales + down_codes, downs[e].scales.data(),
                down_scales);
  }
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(c.rows) * c.model_dim);
  for (auto& v : x) v = normal(rng);
  std::vector<int32_t> idx(static_cast<size_t>(c.rows) * c.top_k);
  std::vector<float> wts(idx.size());
  for (int r = 0; r < c.rows; ++r) {
    std::vector<int> perm(c.experts);
    for (int e = 0; e < c.experts; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < c.top_k; ++j) {
      idx[r * c.top_k + j] = perm[j];
      wts[r * c.top_k + j] = 0.1f + 0.3f * (j + 1) / c.top_k;
    }
  }
  uint8_t* d_arena = Upload(arena);
  float* d_up_ts = Upload(up_ts);
  float* d_down_ts = Upload(down_ts);
  float* d_x = Upload(x);
  int32_t* d_idx = Upload(idx);
  float* d_w = Upload(wts);
  float* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_out), x.size() * 4),
            cudaSuccess);
  const LiteRtNvidiaLutMoeShape shape{c.rows, c.top_k, c.experts,
                                      c.model_dim, c.hidden_dim, c.fn};
  const size_t ws_bytes = LiteRtNvidiaLutMoeWorkspaceBytes(&shape);
  void* d_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&d_ws, ws_bytes), cudaSuccess);
  LiteRtNvidiaLutMoeWeights mw{};
  mw.up_codes = d_arena;
  mw.up_scales = d_arena + up_codes;
  mw.down_codes = d_arena + up_codes + up_scales;
  mw.down_scales = d_arena + up_codes + up_scales + down_codes;
  mw.expert_stride = stride;
  mw.up_tensor_scale = d_up_ts;
  mw.down_tensor_scale = d_down_ts;
  mw.code_bits = 4;
  mw.block = block;
  ASSERT_EQ(LiteRtNvidiaLaunchLutMoe(&shape, &mw, &tables, d_x,
                                     kLiteRtNvidiaLutFloat32, d_idx, d_w,
                                     d_out, kLiteRtNvidiaLutFloat32, d_ws,
                                     nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got = Download(d_out, x.size());
  int bad = 0;
  for (int r = 0; r < c.rows; ++r) {
    std::vector<double> out(c.model_dim, 0.0), mag(c.model_dim, 0.0);
    for (int j = 0; j < c.top_k; ++j) {
      const int e = idx[r * c.top_k + j];
      const double weight = wts[r * c.top_k + j];
      std::vector<double> h(c.hidden_dim);
      double hmag = 0.0;
      for (int o = 0; o < c.hidden_dim; ++o) {
        double s = 0.0;
        for (int k = 0; k < c.model_dim; ++k) {
          s += x[r * c.model_dim + k] * ups[e].At(tables, o, k);
        }
        h[o] = Act(s, c.fn);
        hmag = std::max(hmag, std::fabs(h[o]));
      }
      for (int n = 0; n < c.model_dim; ++n) {
        double s = 0.0, m = 0.0;
        for (int o = 0; o < c.hidden_dim; ++o) {
          const double p = h[o] * downs[e].At(tables, n, o);
          s += p;
          m += std::fabs(p);
        }
        out[n] += weight * s;
        mag[n] += weight * m;
      }
    }
    for (int n = 0; n < c.model_dim; ++n) {
      const double got_v = got[static_cast<size_t>(r) * c.model_dim + n];
      const double tol = 1e-4 * mag[n] + 1e-6;
      if (!(std::fabs(got_v - out[n]) <= tol)) {
        if (++bad <= 5) {
          ADD_FAILURE() << "row " << r << " n " << n << " got " << got_v
                        << " want " << out[n] << " tol " << tol;
        }
      }
    }
  }
  EXPECT_EQ(bad, 0);
  cudaFree(d_arena);
  cudaFree(d_up_ts);
  cudaFree(d_down_ts);
  cudaFree(d_x);
  cudaFree(d_idx);
  cudaFree(d_w);
  cudaFree(d_out);
  cudaFree(d_ws);
}

INSTANTIATE_TEST_SUITE_P(Shapes, LutMoeTest,
                         ::testing::Values(
                             // Decode, a verify step, a prefill chunk.
                             MoeCase{1, 16, 6, 256, 192, 2},
                             MoeCase{3, 16, 6, 256, 192, 2},
                             MoeCase{40, 8, 6, 192, 128, 2},
                             MoeCase{5, 32, 4, 128, 256, 1}));

TEST(RowGatherInt8Test, GathersAndDequantizesPerRowAndZeroesOutOfRange) {
  if (!HaveGpu()) GTEST_SKIP() << "no CUDA device";
  constexpr int32_t kRows = 17;
  constexpr int32_t kCols = 2304;
  std::vector<int8_t> table(static_cast<size_t>(kRows) * kCols);
  std::vector<float> scales(kRows);
  for (int r = 0; r < kRows; ++r) {
    scales[r] = (r == 5) ? 0.0f : (0.0125f * (r + 1));
    for (int c = 0; c < kCols; ++c) {
      int v = ((r * 37 + c * 13) % 256) - 128;
      table[static_cast<size_t>(r) * kCols + c] = static_cast<int8_t>(v);
    }
  }
  const std::vector<int32_t> ids = {0, 5, 16, -1, 17, 3};
  int8_t* d_table = Upload(table);
  float* d_scales = Upload(scales);
  int32_t* d_ids = Upload(ids);
  float* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_out),
                       ids.size() * kCols * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchRowGatherInt8(
                d_table, d_scales, kRows, kCols, d_ids,
                static_cast<int32_t>(ids.size()), d_out, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got = Download(d_out, ids.size() * kCols);
  for (size_t i = 0; i < ids.size(); ++i) {
    const int32_t id = ids[i];
    const bool valid = id >= 0 && id < kRows;
    for (int c = 0; c < kCols; ++c) {
      const float expected =
          valid
              ? static_cast<float>(table[static_cast<size_t>(id) * kCols + c]) *
                    scales[id]
              : 0.0f;
      EXPECT_FLOAT_EQ(got[i * kCols + c], expected) << "i=" << i << " c=" << c;
    }
  }
  cudaFree(d_table);
  cudaFree(d_scales);
  cudaFree(d_ids);
  cudaFree(d_out);
}

}  // namespace
