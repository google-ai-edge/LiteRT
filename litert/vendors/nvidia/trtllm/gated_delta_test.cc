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

#include "litert/vendors/nvidia/trtllm/gated_delta.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_reference.h"

namespace {

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation Upload(const std::vector<float>& values) {
  void* pointer = nullptr;
  EXPECT_EQ(cudaMalloc(&pointer, values.size() * sizeof(float)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(pointer, values.data(), values.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return CudaAllocation(pointer);
}

std::vector<float> Download(const void* pointer, size_t count) {
  std::vector<float> values(count);
  EXPECT_EQ(cudaMemcpy(values.data(), pointer, count * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return values;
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

// ComputeGatedDeltaUpdateRecurrent of
// litert/experimental/custom_ops/gated_delta_net, in double precision.
void ReferenceGatedDelta(
    const LiteRtNvidiaGatedDeltaParams& p, const std::vector<float>& q,
    const std::vector<float>& k, const std::vector<float>& v,
    const std::vector<float>& beta, const std::vector<float>& g,
    const std::vector<float>& state, std::optional<int32_t> valid_len,
    std::vector<float>& out, std::vector<float>& new_state) {
  const int n = p.tokens, dk = p.key_dim, dv = p.value_dim;
  const int ratio = p.heads / p.key_heads;
  const int active = valid_len.has_value() ? std::clamp(*valid_len, 0, n) : n;
  out.assign(static_cast<size_t>(p.heads) * n * dv, 0.0f);
  new_state.assign(state.size(), 0.0f);
  std::vector<double> s(static_cast<size_t>(dk) * dv);
  std::vector<double> memory(dv);
  for (int h = 0; h < p.heads; ++h) {
    const int hk = h / ratio;
    for (size_t i = 0; i < s.size(); ++i) {
      s[i] = state[static_cast<size_t>(h) * dk * dv + i];
    }
    for (int t = 0; t < active; ++t) {
      const float g_t = g[static_cast<size_t>(h) * n + t];
      const float b_t = beta[static_cast<size_t>(h) * n + t];
      const double decay = g_t <= 0.0f ? std::exp(g_t) : 1.0;
      const double rate = b_t > 0.0f ? b_t : 0.0;
      const float* k_t = &k[(static_cast<size_t>(hk) * n + t) * dk];
      const float* q_t = &q[(static_cast<size_t>(hk) * n + t) * dk];
      const float* v_t = &v[(static_cast<size_t>(h) * n + t) * dv];
      for (auto& value : s) value *= decay;
      for (int j = 0; j < dv; ++j) {
        double acc = 0.0;
        for (int i = 0; i < dk; ++i) acc += s[i * dv + j] * k_t[i];
        memory[j] = acc;
      }
      for (int j = 0; j < dv; ++j) {
        const double delta = (v_t[j] - memory[j]) * rate;
        for (int i = 0; i < dk; ++i) s[i * dv + j] += k_t[i] * delta;
      }
      for (int j = 0; j < dv; ++j) {
        double acc = 0.0;
        for (int i = 0; i < dk; ++i) acc += s[i * dv + j] * q_t[i];
        out[(static_cast<size_t>(h) * n + t) * dv + j] =
            static_cast<float>(acc);
      }
    }
    for (size_t i = 0; i < s.size(); ++i) {
      new_state[static_cast<size_t>(h) * dk * dv + i] =
          static_cast<float>(s[i]);
    }
  }
}

void ExpectNear(const std::vector<float>& got, const std::vector<float>& want,
                float tolerance, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], tolerance * (1.0f + std::fabs(want[i])))
        << what << " index " << i;
  }
}

void RunGatedDelta(LiteRtNvidiaGatedDeltaParams p,
                   std::optional<int32_t> valid_len, bool in_place) {
  SCOPED_TRACE(::testing::Message()
               << "heads=" << p.heads << " key_heads=" << p.key_heads
               << " tokens=" << p.tokens << " dk=" << p.key_dim << " dv="
               << p.value_dim << " valid=" << (valid_len ? *valid_len : -1)
               << " in_place=" << in_place);
  ASSERT_TRUE(LiteRtNvidiaGatedDeltaSupports(&p));
  const size_t n = p.tokens;
  // L2-normalized-scale keys and queries, as the model feeds them.
  const float key_scale = 1.0f / std::sqrt(static_cast<float>(p.key_dim));
  auto q = Fill(p.key_heads * n * p.key_dim, 1, -key_scale, key_scale);
  auto k = Fill(p.key_heads * n * p.key_dim, 2, -key_scale, key_scale);
  auto v = Fill(p.heads * n * p.value_dim, 3, -1.0f, 1.0f);
  auto beta = Fill(p.heads * n, 4, 0.05f, 1.0f);
  auto g = Fill(p.heads * n, 5, -2.0f, 0.0f);
  auto state = Fill(static_cast<size_t>(p.heads) * p.key_dim * p.value_dim, 6,
                    -0.5f, 0.5f);
  // Right-padding sentinels on a few rows of the first head.
  if (n > 3) {
    g[1] = 0.5f;
    beta[2] = -1.0f;
  }
  std::vector<float> want_out, want_state;
  ReferenceGatedDelta(p, q, k, v, beta, g, state, valid_len, want_out,
                      want_state);

  auto d_q = Upload(q), d_k = Upload(k), d_v = Upload(v);
  auto d_beta = Upload(beta), d_g = Upload(g), d_state = Upload(state);
  auto d_out = Upload(std::vector<float>(want_out.size(), 7.0f));
  CudaAllocation d_new =
      in_place ? CudaAllocation() : Upload(std::vector<float>(state.size()));
  CudaAllocation d_valid;
  if (valid_len.has_value()) {
    void* pointer = nullptr;
    ASSERT_EQ(cudaMalloc(&pointer, sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(pointer, &*valid_len, sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    d_valid.reset(pointer);
  }
  float* new_state =
      static_cast<float*>(in_place ? d_state.get() : d_new.get());
  ASSERT_EQ(LiteRtNvidiaLaunchGatedDeltaUpdate(
                &p, static_cast<const float*>(d_q.get()),
                static_cast<const float*>(d_k.get()),
                static_cast<const float*>(d_v.get()),
                static_cast<const float*>(d_beta.get()),
                static_cast<const float*>(d_g.get()),
                static_cast<const float*>(d_state.get()),
                static_cast<const int32_t*>(d_valid.get()),
                static_cast<float*>(d_out.get()), new_state, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ExpectNear(Download(d_out.get(), want_out.size()), want_out, 2e-4f, "out");
  ExpectNear(Download(new_state, want_state.size()), want_state, 2e-4f,
             "state");
}

TEST(GatedDeltaTest, DecodeMatchesReference) {
  // Qwen 3.5 27B: 48 value heads over 16 key heads of 128 x 128.
  RunGatedDelta({48, 16, 1, 128, 128}, std::nullopt, /*in_place=*/false);
  RunGatedDelta({48, 16, 1, 128, 128}, std::nullopt, /*in_place=*/true);
}

TEST(GatedDeltaTest, PrefillMatchesReference) {
  RunGatedDelta({6, 2, 37, 128, 64}, std::nullopt, /*in_place=*/false);
  RunGatedDelta({6, 2, 128, 128, 128}, std::nullopt, /*in_place=*/true);
  RunGatedDelta({4, 4, 9, 64, 32}, std::nullopt, /*in_place=*/false);
  RunGatedDelta({2, 1, 5, 256, 32}, std::nullopt, /*in_place=*/false);
}

TEST(GatedDeltaTest, ValidLengthMasksPaddedRows) {
  RunGatedDelta({6, 2, 40, 128, 64}, 17, /*in_place=*/true);
  RunGatedDelta({6, 2, 40, 128, 64}, 0, /*in_place=*/false);
  RunGatedDelta({6, 2, 40, 128, 64}, 40, /*in_place=*/false);
  RunGatedDelta({6, 2, 40, 128, 64}, 1000, /*in_place=*/false);
}

TEST(GatedDeltaTest, RejectsUnsupportedShapes) {
  LiteRtNvidiaGatedDeltaParams p = {48, 16, 1, 128, 128};
  EXPECT_TRUE(LiteRtNvidiaGatedDeltaSupports(&p));
  p.heads = 40;  // not a multiple of the key heads
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaSupports(&p));
  p = {48, 16, 1, 96, 128};
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaSupports(&p));
  p = {48, 16, 1, 128, 48};
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaSupports(&p));
  EXPECT_FALSE(LiteRtNvidiaGatedDeltaSupports(nullptr));
}

TEST(GatedDeltaTest, ChunkedPrefillMatchesReferenceAcrossLengthsAndLayouts) {
  // Exercise chunk boundaries (16, 17, 64, 128) and arbitrary value_dim
  // multiples of 32 (32, 64, 96, 128, 160).
  for (int value_dim : {32, 64, 96, 128, 160}) {
    RunGatedDelta({6, 2, 16, 128, value_dim}, std::nullopt, /*in_place=*/false);
    RunGatedDelta({6, 2, 17, 128, value_dim}, std::nullopt, /*in_place=*/true);
  }
  RunGatedDelta({8, 4, 64, 128, 128}, 49, /*in_place=*/true);
  RunGatedDelta({8, 4, 128, 128, 96}, 113, /*in_place=*/false);

  // Full 1024-token prefill shape (32 value heads over 16 key heads of
  // 128 x 128) across valid_len boundary values and in-place / out-of-place.
  {
    const LiteRtNvidiaGatedDeltaParams p = {32, 16, 1024, 128, 128};
    const size_t n = p.tokens;
    const float key_scale = 1.0f / std::sqrt(static_cast<float>(p.key_dim));
    const auto q =
        Fill(p.key_heads * n * p.key_dim, 101, -key_scale, key_scale);
    const auto k =
        Fill(p.key_heads * n * p.key_dim, 102, -key_scale, key_scale);
    const auto v = Fill(p.heads * n * p.value_dim, 103, -1.0f, 1.0f);
    auto beta = Fill(p.heads * n, 104, 0.05f, 1.0f);
    auto g = Fill(p.heads * n, 105, -2.0f, 0.0f);
    const auto state =
        Fill(static_cast<size_t>(p.heads) * p.key_dim * p.value_dim, 106, -0.5f,
             0.5f);
    // Inject sentinels across chunk boundaries: g > 0, beta <= 0, and -inf g.
    g[0] = 0.5f;
    beta[15] = 0.0f;
    g[16] = -std::numeric_limits<float>::infinity();
    beta[17] = -2.0f;
    g[700] = 1.0f;
    beta[701] = -0.25f;

    auto d_q = Upload(q), d_k = Upload(k), d_v = Upload(v);
    auto d_beta = Upload(beta), d_g = Upload(g);
    for (int32_t valid : {0, 1, 15, 16, 17, 713, 1024}) {
      std::vector<float> want_out, want_state;
      ReferenceGatedDelta(p, q, k, v, beta, g, state, valid, want_out,
                          want_state);
      void* d_valid_raw = nullptr;
      ASSERT_EQ(cudaMalloc(&d_valid_raw, sizeof(int32_t)), cudaSuccess);
      CudaAllocation d_valid(d_valid_raw);
      ASSERT_EQ(cudaMemcpy(d_valid.get(), &valid, sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      for (bool in_place : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "valid=" << valid << " in_place=" << in_place);
        auto d_state = Upload(state);
        auto d_out = Upload(std::vector<float>(want_out.size(), 7.0f));
        CudaAllocation d_new = in_place
                                   ? CudaAllocation()
                                   : Upload(std::vector<float>(state.size()));
        float* new_state =
            static_cast<float*>(in_place ? d_state.get() : d_new.get());
        ASSERT_EQ(LiteRtNvidiaLaunchGatedDeltaUpdate(
                      &p, static_cast<const float*>(d_q.get()),
                      static_cast<const float*>(d_k.get()),
                      static_cast<const float*>(d_v.get()),
                      static_cast<const float*>(d_beta.get()),
                      static_cast<const float*>(d_g.get()),
                      static_cast<const float*>(d_state.get()),
                      static_cast<const int32_t*>(d_valid.get()),
                      static_cast<float*>(d_out.get()), new_state, nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got_out = Download(d_out.get(), want_out.size());
        const auto got_state = Download(new_state, want_state.size());
        ExpectNear(got_out, want_out, 2e-4f, "out");
        ExpectNear(got_state, want_state, 2e-4f, "state");
        // Trailing rows past valid_len must be exact zero; valid == 0 must
        // preserve state bit-for-bit.
        for (int h = 0; h < p.heads; ++h) {
          for (int t = valid; t < p.tokens; ++t) {
            const size_t base =
                (static_cast<size_t>(h) * p.tokens + t) * p.value_dim;
            for (int c = 0; c < p.value_dim; ++c) {
              ASSERT_EQ(got_out[base + c], 0.0f)
                  << "h=" << h << " t=" << t << " c=" << c;
            }
          }
        }
        if (valid == 0) {
          EXPECT_EQ(got_state, state);
        }
      }
    }
  }
}

TEST(GatedDeltaTest, ChunkedPrefillMisalignedPointersMatchReference) {
  const LiteRtNvidiaGatedDeltaParams p = {4, 2, 37, 128, 64};
  const size_t n = p.tokens;
  const float key_scale = 1.0f / std::sqrt(static_cast<float>(p.key_dim));
  const auto q = Fill(p.key_heads * n * p.key_dim, 201, -key_scale, key_scale);
  const auto k = Fill(p.key_heads * n * p.key_dim, 202, -key_scale, key_scale);
  const auto v = Fill(p.heads * n * p.value_dim, 203, -1.0f, 1.0f);
  const auto beta = Fill(p.heads * n, 204, 0.05f, 1.0f);
  const auto g = Fill(p.heads * n, 205, -2.0f, 0.0f);
  const auto state = Fill(
      static_cast<size_t>(p.heads) * p.key_dim * p.value_dim, 206, -0.5f, 0.5f);
  const int32_t valid = 33;
  std::vector<float> want_out, want_state;
  ReferenceGatedDelta(p, q, k, v, beta, g, state, valid, want_out, want_state);

  // Prepend 1 float (4-byte offset) to every buffer so none is 8- or 16-byte
  // aligned, exercising the scalar alignment fallback paths.
  const auto upload_shifted = [](const std::vector<float>& src) {
    std::vector<float> padded(src.size() + 1, 9.0f);
    std::copy(src.begin(), src.end(), padded.begin() + 1);
    return Upload(padded);
  };
  auto d_q = upload_shifted(q);
  auto d_k = upload_shifted(k);
  auto d_v = upload_shifted(v);
  auto d_beta = upload_shifted(beta);
  auto d_g = upload_shifted(g);
  void* d_valid_raw = nullptr;
  ASSERT_EQ(cudaMalloc(&d_valid_raw, sizeof(int32_t)), cudaSuccess);
  CudaAllocation d_valid(d_valid_raw);
  ASSERT_EQ(cudaMemcpy(d_valid.get(), &valid, sizeof(int32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);

  for (bool in_place : {false, true}) {
    auto d_state = upload_shifted(state);
    auto d_out = upload_shifted(std::vector<float>(want_out.size(), 7.0f));
    CudaAllocation d_new =
        in_place ? CudaAllocation()
                 : upload_shifted(std::vector<float>(state.size(), 5.0f));
    float* new_state =
        static_cast<float*>(in_place ? d_state.get() : d_new.get()) + 1;
    ASSERT_EQ(LiteRtNvidiaLaunchGatedDeltaUpdate(
                  &p, static_cast<const float*>(d_q.get()) + 1,
                  static_cast<const float*>(d_k.get()) + 1,
                  static_cast<const float*>(d_v.get()) + 1,
                  static_cast<const float*>(d_beta.get()) + 1,
                  static_cast<const float*>(d_g.get()) + 1,
                  static_cast<const float*>(d_state.get()) + 1,
                  static_cast<const int32_t*>(d_valid.get()),
                  static_cast<float*>(d_out.get()) + 1, new_state, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ExpectNear(
        Download(static_cast<const float*>(d_out.get()) + 1, want_out.size()),
        want_out, 2e-4f, "misaligned out");
    ExpectNear(Download(new_state, want_state.size()), want_state, 2e-4f,
               "misaligned state");
  }
}

// Captures and times a prefill chunk's update, with the update's workspace
// (the chunks' key products ahead of the update) or without one.
void CaptureAndTimeChunkedPrefill(bool with_workspace) {
  const LiteRtNvidiaGatedDeltaParams p = {32, 16, 1024, 128, 128};
  const size_t n = p.tokens;
  const float key_scale = 1.0f / std::sqrt(static_cast<float>(p.key_dim));
  auto d_q =
      Upload(Fill(p.key_heads * n * p.key_dim, 301, -key_scale, key_scale));
  auto d_k =
      Upload(Fill(p.key_heads * n * p.key_dim, 302, -key_scale, key_scale));
  auto d_v = Upload(Fill(p.heads * n * p.value_dim, 303, -1.0f, 1.0f));
  auto d_beta = Upload(Fill(p.heads * n, 304, 0.05f, 1.0f));
  auto d_g = Upload(Fill(p.heads * n, 305, -2.0f, 0.0f));
  auto d_state =
      Upload(Fill(static_cast<size_t>(p.heads) * p.key_dim * p.value_dim, 306,
                  -0.5f, 0.5f));
  auto d_out = Upload(
      std::vector<float>(static_cast<size_t>(p.heads) * n * p.value_dim, 0.0f));

  CudaAllocation d_workspace;
  if (with_workspace) {
    const size_t bytes = LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p);
    ASSERT_GT(bytes, 0u);
    void* pointer = nullptr;
    ASSERT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
    d_workspace.reset(pointer);
  }

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  auto launch = [&]() {
    return LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
        &p, static_cast<const float*>(d_q.get()),
        static_cast<const float*>(d_k.get()),
        static_cast<const float*>(d_v.get()),
        static_cast<const float*>(d_beta.get()),
        static_cast<const float*>(d_g.get()),
        static_cast<const float*>(d_state.get()), nullptr,
        static_cast<float*>(d_out.get()), static_cast<float*>(d_state.get()),
        d_workspace.get(), stream);
  };
  // Capture first (even before any uncaptured launch in a fresh process) to
  // verify device capability caching is stream-capture safe.
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(launch(), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

  for (int i = 0; i < 5; ++i) ASSERT_EQ(launch(), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  constexpr int kIters = 50;
  ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
  for (int i = 0; i < kIters; ++i) ASSERT_EQ(launch(), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
  float stream_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&stream_ms, start, stop), cudaSuccess);

  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
  float graph_ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&graph_ms, start, stop), cudaSuccess);
  std::printf("GatedDeltaUpdate 1024x32x128%s: stream=%.2f us graph=%.2f us\n",
              with_workspace ? " with a workspace" : "",
              stream_ms * 1000.0f / kIters, graph_ms * 1000.0f / kIters);

  ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
  ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(GatedDeltaTest, ChunkedPrefillStreamCaptureAndTiming) {
  CaptureAndTimeChunkedPrefill(/*with_workspace=*/false);
}

TEST(GatedDeltaTest, ChunkedPrefillWithWorkspaceStreamCaptureAndTiming) {
  CaptureAndTimeChunkedPrefill(/*with_workspace=*/true);
}

// LiteRtNvidiaSetGatedDeltaWyPrepForTest's values.
constexpr int32_t kWyPrepAuto = 0;
constexpr int32_t kWyPrepOff = 1;

// Restores a launch's use of its workspace at scope exit.
struct RestoreWyPrep {
  ~RestoreWyPrep() { LiteRtNvidiaSetGatedDeltaWyPrepForTest(kWyPrepAuto); }
};

// The bytes of a chunk's key products in the update's workspace.
constexpr size_t kPrepChunkBytes = 2048;
constexpr int kChunkTokens = 16;

// The host operands of an update.
struct UpdateData {
  std::vector<float> q, k, v, beta, g, state;
  std::optional<int32_t> valid;
};

UpdateData RandomUpdateData(const LiteRtNvidiaGatedDeltaParams& p,
                            uint32_t seed) {
  const size_t n = p.tokens;
  const float key_scale = 1.0f / std::sqrt(static_cast<float>(p.key_dim));
  UpdateData d;
  d.q = Fill(p.key_heads * n * p.key_dim, seed, -key_scale, key_scale);
  d.k = Fill(p.key_heads * n * p.key_dim, seed + 1, -key_scale, key_scale);
  d.v = Fill(p.heads * n * p.value_dim, seed + 2, -1.0f, 1.0f);
  d.beta = Fill(p.heads * n, seed + 3, 0.05f, 1.0f);
  d.g = Fill(p.heads * n, seed + 4, -2.0f, 0.0f);
  d.state = Fill(static_cast<size_t>(p.heads) * p.key_dim * p.value_dim,
                 seed + 5, -0.5f, 0.5f);
  // Right-padding sentinels, a decay to nothing, and a rate of nothing, in
  // the first head and across the first chunks' boundaries.
  if (n > 15) {
    d.g[1] = 0.5f;
    d.beta[2] = -1.0f;
    d.beta[15] = 0.0f;
  }
  if (n > 17) {
    d.g[16] = -std::numeric_limits<float>::infinity();
    d.beta[17] = -2.0f;
  }
  return d;
}

struct UpdateResults {
  std::vector<float> out, state;
};

void ExpectSameBits(const std::vector<float>& got,
                    const std::vector<float>& want, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    uint32_t got_bits = 0;
    uint32_t want_bits = 0;
    std::memcpy(&got_bits, &got[i], sizeof(got_bits));
    std::memcpy(&want_bits, &want[i], sizeof(want_bits));
    ASSERT_EQ(got_bits, want_bits)
        << what << " index " << i << " got=" << got[i] << " want=" << want[i];
  }
}

void ExpectSameBits(const UpdateResults& got, const UpdateResults& want) {
  ASSERT_NO_FATAL_FAILURE(ExpectSameBits(got.out, want.out, "out"));
  ASSERT_NO_FATAL_FAILURE(ExpectSameBits(got.state, want.state, "state"));
}

// The device buffers of an update with a workspace. Every float operand lies
// `shift` floats into a buffer of its own (1: aligned to neither 8 nor 16
// bytes) and the workspace `workspace_shift` bytes into its buffer. They may
// be filled anew between launches: a captured launch keeps their addresses.
class UpdateDevice {
 public:
  UpdateDevice(const LiteRtNvidiaGatedDeltaParams& p, const UpdateData& d,
               bool in_place, size_t shift = 0, size_t workspace_shift = 0)
      : p_(p),
        in_place_(in_place),
        shift_(shift),
        workspace_shift_(workspace_shift),
        out_count_(static_cast<size_t>(p.heads) * p.tokens * p.value_dim),
        state_count_(d.state.size()),
        workspace_bytes_(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p)) {
    q_ = Allocate(d.q.size());
    k_ = Allocate(d.k.size());
    v_ = Allocate(d.v.size());
    beta_ = Allocate(d.beta.size());
    g_ = Allocate(d.g.size());
    state_ = Allocate(state_count_);
    out_ = Allocate(out_count_);
    if (!in_place) new_state_ = Allocate(state_count_);
    if (d.valid.has_value()) valid_ = AllocateBytes(sizeof(int32_t));
    workspace_ =
        AllocateBytes(std::max<size_t>(workspace_bytes_, 1) + workspace_shift_);
  }

  // Copies the operands of `d`, and fills the outputs and the workspace with
  // values no launch writes.
  void Upload(const UpdateData& d) {
    Copy(q_, d.q);
    Copy(k_, d.k);
    Copy(v_, d.v);
    Copy(beta_, d.beta);
    Copy(g_, d.g);
    Copy(state_, d.state);
    Copy(out_, std::vector<float>(out_count_, 7.0f));
    if (!in_place_) Copy(new_state_, std::vector<float>(state_count_, 5.0f));
    if (valid_ != nullptr) {
      EXPECT_EQ(cudaMemcpy(valid_.get(), &d.valid.value(), sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    EXPECT_EQ(
        cudaMemset(workspace_.get(), kUnwritten,
                   std::max<size_t>(workspace_bytes_, 1) + workspace_shift_),
        cudaSuccess);
  }

  // Enqueues the update, with its workspace unless `no_workspace`.
  cudaError_t Launch(cudaStream_t stream, bool no_workspace = false) const {
    return LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
        &p_, Floats(q_), Floats(k_), Floats(v_), Floats(beta_), Floats(g_),
        Floats(state_), static_cast<const int32_t*>(valid_.get()), Floats(out_),
        Floats(in_place_ ? state_ : new_state_),
        no_workspace ? nullptr : Workspace(), stream);
  }

  // What the launches on the device have written, once they have finished.
  UpdateResults Download() const {
    UpdateResults results;
    results.out = ::Download(Floats(out_), out_count_);
    results.state =
        ::Download(Floats(in_place_ ? state_ : new_state_), state_count_);
    return results;
  }

  // The workspace's bytes that are not as Upload left them.
  size_t WorkspaceBytesWritten() const {
    if (workspace_bytes_ == 0) return 0;
    std::vector<uint8_t> bytes(workspace_bytes_);
    EXPECT_EQ(cudaMemcpy(bytes.data(), Workspace(), workspace_bytes_,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return bytes.size() -
           static_cast<size_t>(std::count(bytes.begin(), bytes.end(),
                                          static_cast<uint8_t>(kUnwritten)));
  }

  size_t workspace_bytes() const { return workspace_bytes_; }

 private:
  // No byte of a chunk's key products is all of this value: its products
  // hold zeros above their diagonals.
  static constexpr int kUnwritten = 0xa5;

  static CudaAllocation AllocateBytes(size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<size_t>(bytes, 1)), cudaSuccess);
    return CudaAllocation(pointer);
  }
  CudaAllocation Allocate(size_t floats) const {
    return AllocateBytes((floats + shift_) * sizeof(float));
  }
  float* Floats(const CudaAllocation& buffer) const {
    return static_cast<float*>(buffer.get()) + shift_;
  }
  void Copy(const CudaAllocation& target,
            const std::vector<float>& host) const {
    EXPECT_EQ(cudaMemcpy(Floats(target), host.data(),
                         host.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  void* Workspace() const {
    return static_cast<char*>(workspace_.get()) + workspace_shift_;
  }

  const LiteRtNvidiaGatedDeltaParams p_;
  const bool in_place_;
  const size_t shift_;
  const size_t workspace_shift_;
  const size_t out_count_;
  const size_t state_count_;
  const size_t workspace_bytes_;
  CudaAllocation q_, k_, v_, beta_, g_, state_, out_, new_state_, valid_;
  CudaAllocation workspace_;
};

// The results of one launch on buffers of its own, and the bytes of the
// workspace it wrote.
UpdateResults RunUpdate(const LiteRtNvidiaGatedDeltaParams& p,
                        const UpdateData& d, bool in_place, size_t shift,
                        int32_t prep_mode, bool no_workspace,
                        size_t* workspace_written, size_t workspace_shift = 0) {
  LiteRtNvidiaSetGatedDeltaWyPrepForTest(prep_mode);
  UpdateDevice device(p, d, in_place, shift, workspace_shift);
  device.Upload(d);
  EXPECT_EQ(device.Launch(/*stream=*/nullptr, no_workspace), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  *workspace_written = device.WorkspaceBytesWritten();
  return device.Download();
}

// The update takes a workspace for a prefill chunk of key_dim 128 alone: the
// key products of each 16 rows of each value head.
TEST(GatedDeltaTest, UpdateWorkspaceHoldsTheChunksKeyProducts) {
  LiteRtNvidiaGatedDeltaParams p = {6, 2, 16, 128, 64};
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p),
            6 * 1 * kPrepChunkBytes);
  p.tokens = 17;
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p),
            6 * 2 * kPrepChunkBytes);
  p.tokens = 1024;
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p),
            6 * 64 * kPrepChunkBytes);
  p.tokens = 15;
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p), 0u);
  p.tokens = 1;
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p), 0u);
  p = {6, 2, 64, 64, 64};
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p), 0u);
  p = {6, 2, 64, 256, 64};
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p), 0u);
  p = {6, 2, 64, 128, 48};  // unsupported
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(&p), 0u);
  EXPECT_EQ(LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(nullptr), 0u);
}

// An update that takes no workspace is the same launch with one or without.
TEST(GatedDeltaTest, UpdatesWithoutAWorkspaceIgnoreIt) {
  const RestoreWyPrep restore;
  for (const LiteRtNvidiaGatedDeltaParams& p :
       {LiteRtNvidiaGatedDeltaParams{6, 2, 1, 128, 64},
        LiteRtNvidiaGatedDeltaParams{6, 2, 15, 128, 64},
        LiteRtNvidiaGatedDeltaParams{4, 4, 40, 64, 32},
        LiteRtNvidiaGatedDeltaParams{2, 1, 40, 256, 32}}) {
    SCOPED_TRACE(::testing::Message()
                 << "tokens=" << p.tokens << " dk=" << p.key_dim);
    UpdateData d = RandomUpdateData(p, 700 + p.tokens);
    if (p.tokens > 16) d.valid = p.tokens - 3;
    size_t written = 0;
    const UpdateResults with =
        RunUpdate(p, d, /*in_place=*/true, /*shift=*/0, kWyPrepAuto,
                  /*no_workspace=*/false, &written);
    EXPECT_EQ(written, 0u);
    const UpdateResults without =
        RunUpdate(p, d, /*in_place=*/true, /*shift=*/0, kWyPrepAuto,
                  /*no_workspace=*/true, &written);
    ASSERT_NO_FATAL_FAILURE(ExpectSameBits(with, without));
    std::vector<float> want_out, want_state;
    ReferenceGatedDelta(p, d.q, d.k, d.v, d.beta, d.g, d.state, d.valid,
                        want_out, want_state);
    ExpectNear(with.out, want_out, 2e-4f, "out");
    ExpectNear(with.state, want_state, 2e-4f, "state");
  }
}

// With the chunks' key products computed ahead of the update into its
// workspace, the update's bits are those of the update that computes them
// between its updates of the state: one chunk, a chunk and a row, a row short
// of two chunks, two chunks, chunks with a part of one, and a prefill
// chunk's rows; value columns of one block and of several; a head of keys for
// one value head and for several; no valid length and those around a chunk's
// rows; operands aligned to 16 bytes and to 4; the new state in place and
// not. The workspace is written wherever a chunk has a valid row, and not at
// all by a launch told not to use it, given none, or given one that is not
// aligned to 8 bytes.
TEST(GatedDeltaTest, WyPrepMatchesInlineWyBitForBit) {
  const RestoreWyPrep restore;
  constexpr int kValueDims[] = {32, 64, 96, 128, 160};
  constexpr int kHeads[][2] = {{6, 2}, {4, 4}, {8, 2}, {2, 1}};
  int variant = 0;
  for (const int tokens : {16, 17, 31, 32, 250, 1024}) {
    std::vector<std::optional<int32_t>> valids = {std::nullopt, 0,  1,     15,
                                                  16,           17, tokens};
    for (const std::optional<int32_t>& valid : valids) {
      const int heads = kHeads[variant % 4][0];
      const int key_heads = kHeads[variant % 4][1];
      const LiteRtNvidiaGatedDeltaParams p = {heads, key_heads, tokens, 128,
                                              kValueDims[variant % 5]};
      const bool in_place = variant % 2 == 0;
      const size_t shift = (variant / 2) % 2;
      SCOPED_TRACE(::testing::Message()
                   << "heads=" << heads << " key_heads=" << key_heads
                   << " tokens=" << tokens << " dv=" << p.value_dim
                   << " valid=" << (valid ? *valid : -1)
                   << " in_place=" << in_place << " shift=" << shift);
      ASSERT_TRUE(LiteRtNvidiaGatedDeltaSupports(&p));
      UpdateData d = RandomUpdateData(p, 800 + 10 * variant);
      d.valid = valid;
      ++variant;
      size_t prep_written = 0;
      size_t written = 0;
      const UpdateResults prep =
          RunUpdate(p, d, in_place, shift, kWyPrepAuto,
                    /*no_workspace=*/false, &prep_written);
      const UpdateResults told_not_to = RunUpdate(
          p, d, in_place, shift, kWyPrepOff, /*no_workspace=*/false, &written);
      EXPECT_EQ(written, 0u);
      const UpdateResults without = RunUpdate(
          p, d, in_place, shift, kWyPrepAuto, /*no_workspace=*/true, &written);
      EXPECT_EQ(written, 0u);
      const UpdateResults unaligned =
          RunUpdate(p, d, in_place, shift, kWyPrepAuto, /*no_workspace=*/false,
                    &written, /*workspace_shift=*/4);
      EXPECT_EQ(written, 0u);
      ASSERT_NO_FATAL_FAILURE(ExpectSameBits(prep, told_not_to));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBits(prep, without));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBits(prep, unaligned));
      // The chunks with a valid row, of every head: all of their bytes but
      // the few that happen to be the value they held.
      const int active = valid ? std::min(*valid, tokens) : tokens;
      const size_t chunks = (active + kChunkTokens - 1) / kChunkTokens;
      const size_t expected = heads * chunks * kPrepChunkBytes;
      EXPECT_LE(prep_written, expected);
      EXPECT_GE(prep_written, expected - expected / 16);
      std::vector<float> want_out, want_state;
      ReferenceGatedDelta(p, d.q, d.k, d.v, d.beta, d.g, d.state, d.valid,
                          want_out, want_state);
      ExpectNear(prep.out, want_out, 2e-4f, "out");
      ExpectNear(prep.state, want_state, 2e-4f, "state");
    }
  }
}

// An update with a workspace is two nodes of a graph captured under either
// mode (one where it is told not to use the workspace), and every replay
// gives the bits of the same launch enqueued on a stream, and of the update
// without a workspace, for the operands and valid length the buffers hold at
// that replay.
TEST(GatedDeltaTest, WyPrepCapturesAsTwoNodesAndReplays) {
  const RestoreWyPrep restore;
  const LiteRtNvidiaGatedDeltaParams p = {8, 4, 72, 128, 96};
  struct Replay {
    uint32_t seed;
    int32_t valid;
  };
  const Replay replays[] = {{901, 72}, {911, 37}, {921, 0}, {931, 64}};
  const auto make_data = [&p](const Replay& r) {
    UpdateData d = RandomUpdateData(p, r.seed);
    d.valid = r.valid;
    return d;
  };
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (const int32_t prep_mode : {kWyPrepAuto, kWyPrepOff}) {
    for (const cudaStreamCaptureMode capture_mode :
         {cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeGlobal}) {
      SCOPED_TRACE(::testing::Message()
                   << "prep_mode=" << prep_mode
                   << " capture_mode=" << static_cast<int>(capture_mode));
      LiteRtNvidiaSetGatedDeltaWyPrepForTest(prep_mode);
      UpdateDevice device(p, make_data(replays[0]), /*in_place=*/true);
      ASSERT_EQ(cudaStreamBeginCapture(stream, capture_mode), cudaSuccess);
      const cudaError_t launch_status = device.Launch(stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(launch_status, cudaSuccess);
      size_t num_nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
      EXPECT_EQ(num_nodes, prep_mode == kWyPrepAuto ? 2u : 1u);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (const Replay& r : replays) {
        SCOPED_TRACE(::testing::Message() << "seed=" << r.seed);
        const UpdateData d = make_data(r);
        device.Upload(d);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const UpdateResults replayed = device.Download();
        size_t written = 0;
        const UpdateResults enqueued =
            RunUpdate(p, d, /*in_place=*/true, /*shift=*/0, prep_mode,
                      /*no_workspace=*/false, &written);
        const UpdateResults without =
            RunUpdate(p, d, /*in_place=*/true, /*shift=*/0, prep_mode,
                      /*no_workspace=*/true, &written);
        ASSERT_NO_FATAL_FAILURE(ExpectSameBits(replayed, enqueued));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBits(replayed, without));
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

void RunShortConv(LiteRtNvidiaShortConvParams p,
                  std::optional<int32_t> valid_len, bool in_place) {
  SCOPED_TRACE(::testing::Message()
               << "channels=" << p.channels << " tokens=" << p.tokens
               << " taps=" << p.taps << " silu=" << p.silu << " channels_last="
               << p.channels_last << " valid=" << (valid_len ? *valid_len : -1)
               << " in_place=" << in_place);
  ASSERT_TRUE(LiteRtNvidiaShortConvSupports(&p));
  auto x = Fill(static_cast<size_t>(p.tokens) * p.channels, 11, -2.0f, 2.0f);
  auto state =
      Fill(static_cast<size_t>(p.channels) * (p.taps - 1), 12, -2.0f, 2.0f);
  auto weight = Fill(static_cast<size_t>(p.channels) * p.taps, 13, -1.0f, 1.0f);
  std::vector<float> want_y, want_state;
  litert::nvidia::gated_delta_reference::ShortConv(
      p, x, state, weight, valid_len, want_y, want_state);
  auto d_x = Upload(x), d_state = Upload(state), d_w = Upload(weight);
  auto d_y = Upload(std::vector<float>(want_y.size(), 7.0f));
  CudaAllocation d_new =
      in_place ? CudaAllocation() : Upload(std::vector<float>(state.size()));
  CudaAllocation d_valid;
  if (valid_len.has_value()) {
    void* pointer = nullptr;
    ASSERT_EQ(cudaMalloc(&pointer, sizeof(int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(pointer, &*valid_len, sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    d_valid.reset(pointer);
  }
  float* new_state =
      static_cast<float*>(in_place ? d_state.get() : d_new.get());
  ASSERT_EQ(LiteRtNvidiaLaunchShortConv(
                &p, static_cast<const float*>(d_x.get()),
                static_cast<const float*>(d_state.get()),
                static_cast<const float*>(d_w.get()),
                static_cast<const int32_t*>(d_valid.get()),
                static_cast<float*>(d_y.get()), new_state, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ExpectNear(Download(d_y.get(), want_y.size()), want_y, 1e-5f, "y");
  ExpectNear(Download(new_state, want_state.size()), want_state, 0.0f, "state");
}

TEST(ShortConvTest, MatchesReference) {
  // Qwen 3.5 27B: 10240 channels, 4 taps, SiLU; decode and a prefill chunk.
  RunShortConv({10240, 1, 4, 1}, std::nullopt, /*in_place=*/true);
  RunShortConv({10240, 128, 4, 1}, 128, /*in_place=*/true);
  RunShortConv({300, 33, 4, 0}, std::nullopt, /*in_place=*/false);
  RunShortConv({300, 33, 3, 1}, 10, /*in_place=*/true);
  // Fewer valid rows than the history keeps part of the old state.
  RunShortConv({300, 33, 4, 1}, 2, /*in_place=*/true);
  RunShortConv({300, 33, 4, 1}, 0, /*in_place=*/false);
  // Qwen 4's PLE convolution: 4 taps at dilation 3 as 10 (the hc streams of
  // 2560), and the most taps.
  RunShortConv({10240, 1, 10, 1}, std::nullopt, /*in_place=*/true);
  RunShortConv({10240, 128, 10, 1}, 100, /*in_place=*/true);
  RunShortConv({300, 33, 10, 1}, 5, /*in_place=*/false);
  RunShortConv({300, 33, 16, 0}, 33, /*in_place=*/true);
}

// The layout the composite's exporter gives state and weight now: a row of
// channels per state entry and per tap.
TEST(ShortConvTest, ChannelsLastMatchesReference) {
  RunShortConv({4100, 1, 4, 1, 1}, std::nullopt, /*in_place=*/true);
  RunShortConv({4100, 128, 4, 1, 1}, 128, /*in_place=*/true);
  RunShortConv({300, 33, 4, 0, 1}, std::nullopt, /*in_place=*/false);
  RunShortConv({300, 33, 3, 1, 1}, 10, /*in_place=*/true);
  // Fewer valid rows than the history keeps part of the old state.
  RunShortConv({300, 33, 4, 1, 1}, 2, /*in_place=*/true);
  RunShortConv({300, 33, 4, 0, 1}, 0, /*in_place=*/false);
  RunShortConv({300, 33, 16, 0, 1}, 33, /*in_place=*/true);
  // One channel, where only the weight's shape tells the layouts apart.
  RunShortConv({1, 5, 2, 0, 1}, 3, /*in_place=*/true);
}

// A delay line, as a convolution dilated beyond the taps of one composite
// chains them: with its oldest tap alone at one and no activation, row t of
// the output is row t of state ++ x, the input taps - 1 rows earlier.
TEST(ShortConvTest, ChannelsLastDelaysByItsHistory) {
  const LiteRtNvidiaShortConvParams p = {70, 9, 4, 0, 1};
  const int history = p.taps - 1;
  const auto x =
      Fill(static_cast<size_t>(p.tokens) * p.channels, 21, -2.0f, 2.0f);
  const auto state =
      Fill(static_cast<size_t>(history) * p.channels, 22, -2.0f, 2.0f);
  std::vector<float> weight(static_cast<size_t>(p.taps) * p.channels, 0.0f);
  std::fill(weight.begin(), weight.begin() + p.channels, 1.0f);
  // state ++ x, rows of channels.
  std::vector<float> window = state;
  window.insert(window.end(), x.begin(), x.end());
  auto d_x = Upload(x), d_state = Upload(state), d_w = Upload(weight);
  auto d_y = Upload(std::vector<float>(x.size(), 7.0f));
  ASSERT_EQ(
      LiteRtNvidiaLaunchShortConv(&p, static_cast<const float*>(d_x.get()),
                                  static_cast<const float*>(d_state.get()),
                                  static_cast<const float*>(d_w.get()), nullptr,
                                  static_cast<float*>(d_y.get()),
                                  static_cast<float*>(d_state.get()), nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const std::vector<float> delayed(window.begin(), window.begin() + x.size());
  const std::vector<float> kept(window.end() - state.size(), window.end());
  ExpectNear(Download(d_y.get(), x.size()), delayed, 0.0f, "y");
  ExpectNear(Download(d_state.get(), state.size()), kept, 0.0f, "state");
}

TEST(ShortConvTest, ResidualScaleAndDynamicLagIndexedWeightsMatchReference) {
  auto run_case = [](LiteRtNvidiaShortConvParams p,
                     std::optional<int32_t> valid_len, bool in_place) {
    ASSERT_TRUE(LiteRtNvidiaShortConvSupports(&p));
    auto x = Fill(static_cast<size_t>(p.tokens) * p.channels, 31, -2.0f, 2.0f);
    auto state =
        Fill(static_cast<size_t>(p.channels) * (p.taps - 1), 32, -2.0f, 2.0f);
    auto weight =
        Fill(static_cast<size_t>(p.channels) * p.taps, 33, -1.0f, 1.0f);
    std::vector<float> dyn_weight;
    if (p.num_heads > 0) {
      // Strongly asymmetric across lags so a lag-vs-tap reversal fails.
      dyn_weight.resize(static_cast<size_t>(p.tokens) * p.num_heads * p.taps);
      for (int t = 0; t < p.tokens; ++t) {
        for (int h = 0; h < p.num_heads; ++h) {
          for (int lag = 0; lag < p.taps; ++lag) {
            dyn_weight[(t * p.num_heads + h) * p.taps + lag] =
                (lag == 0 ? 1.5f : -0.25f * static_cast<float>(lag)) +
                0.05f * static_cast<float>((t + h) % 5);
          }
        }
      }
    }
    std::vector<float> want_y, want_state;
    litert::nvidia::gated_delta_reference::ShortConv(
        p, x, state, weight, valid_len, want_y, want_state,
        p.num_heads > 0 ? &dyn_weight : nullptr);
    auto d_x = Upload(x), d_state = Upload(state), d_w = Upload(weight);
    CudaAllocation d_dyn =
        p.num_heads > 0 ? Upload(dyn_weight) : CudaAllocation();
    auto d_y = Upload(std::vector<float>(want_y.size(), 7.0f));
    CudaAllocation d_new =
        in_place ? CudaAllocation() : Upload(std::vector<float>(state.size()));
    CudaAllocation d_valid;
    if (valid_len.has_value()) {
      void* pointer = nullptr;
      ASSERT_EQ(cudaMalloc(&pointer, sizeof(int32_t)), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pointer, &*valid_len, sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      d_valid.reset(pointer);
    }
    float* new_state =
        static_cast<float*>(in_place ? d_state.get() : d_new.get());
    ASSERT_EQ(LiteRtNvidiaLaunchShortConvWithDynamic(
                  &p, static_cast<const float*>(d_x.get()),
                  static_cast<const float*>(d_state.get()),
                  static_cast<const float*>(d_w.get()),
                  static_cast<const float*>(d_dyn.get()),
                  static_cast<const int32_t*>(d_valid.get()),
                  static_cast<float*>(d_y.get()), new_state, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ExpectNear(Download(d_y.get(), want_y.size()), want_y, 1e-5f, "y");
    ExpectNear(Download(new_state, want_state.size()), want_state, 0.0f,
               "state");
  };

  // Static Inkling forms (2304 and 1024 channels, decode & prefill).
  run_case({2304, 1, 4, 0, 1, 0.4472136f, 0}, std::nullopt, /*in_place=*/true);
  run_case({1024, 33, 4, 0, 1, 0.4472136f, 0}, 19, /*in_place=*/true);
  // Dynamic Inkling forms (1024 channels, 8 heads, decode & prefill).
  run_case({1024, 1, 4, 0, 1, 0.3333333f, 8}, std::nullopt, /*in_place=*/true);
  run_case({1024, 33, 4, 0, 1, 0.3333333f, 8}, 17, /*in_place=*/true);
  run_case({1024, 33, 4, 0, 1, 0.3333333f, 8}, 0, /*in_place=*/false);
}

}  // namespace
