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

#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_litert_custom_op.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/litert_tensor_buffer_types.h"
#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_impl.h"
#include "litert/test/matchers.h"

using testing::FloatNear;
using testing::Pointwise;

namespace litert {
namespace gated_delta_net {
namespace {

// ============================================================================
// Reference Implementation for Golden Value Derivations
// ============================================================================
// Mathematical specification for single recurrent step t:
//   1. S'_t = S_{t-1} * exp(g_t)
//   2. kv_mem = (S'_t)^T * k_t
//   3. delta = (v_t - kv_mem) * beta_t
//   4. S_t = S'_t + k_t * delta^T
//   5. y_t = (S_t)^T * q_t
void ComputeGoldenRecurrentGatedDelta(
    const std::vector<float>& q, const std::vector<float>& k,
    const std::vector<float>& v, const std::vector<float>& beta,
    const std::vector<float>& g, const std::vector<float>& initial_state,
    std::vector<float>& golden_out, std::vector<float>& golden_final_state,
    int B, int H, int N, int D_k, int D_v, int H_k = -1) {
  golden_out.resize(B * H * N * D_v);
  golden_final_state = initial_state;

  const int actual_H_k = (H_k > 0) ? H_k : H;
  const int gqa_ratio = H / actual_H_k;

  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < H; ++h) {
      const int bh = b * H + h;
      const int bh_k = b * actual_H_k + (h / gqa_ratio);
      float* S = golden_final_state.data() + bh * D_k * D_v;

      for (int t = 0; t < N; ++t) {
        const float* q_t = q.data() + (bh_k * N + t) * D_k;
        const float* k_t = k.data() + (bh_k * N + t) * D_k;
        const float* v_t = v.data() + (bh * N + t) * D_v;
        const float beta_raw = beta[bh * N + t];
        const float beta_t = (beta_raw > 0.0f) ? beta_raw : 0.0f;
        const float g_raw = g[bh * N + t];
        const float g_decay = (g_raw <= 0.0f) ? std::exp(g_raw) : 1.0f;
        float* out_t = golden_out.data() + (bh * N + t) * D_v;

        // 1. Decay state S = S * exp(g)
        for (int i = 0; i < D_k * D_v; ++i) {
          S[i] *= g_decay;
        }

        // 2. kv_mem[j] = sum_i (S[i, j] * k_t[i])
        std::vector<float> kv_mem(D_v, 0.0f);
        for (int j = 0; j < D_v; ++j) {
          for (int i = 0; i < D_k; ++i) {
            kv_mem[j] += S[i * D_v + j] * k_t[i];
          }
        }

        // 3. delta[j] = (v_t[j] - kv_mem[j]) * beta_t
        std::vector<float> delta(D_v, 0.0f);
        for (int j = 0; j < D_v; ++j) {
          delta[j] = (v_t[j] - kv_mem[j]) * beta_t;
        }

        // 4. Update state: S[i, j] += k_t[i] * delta[j]
        for (int i = 0; i < D_k; ++i) {
          for (int j = 0; j < D_v; ++j) {
            S[i * D_v + j] += k_t[i] * delta[j];
          }
        }

        // 5. Read out: y_t[j] = sum_i (S[i, j] * q_t[i])
        for (int j = 0; j < D_v; ++j) {
          float sum = 0.0f;
          for (int i = 0; i < D_k; ++i) {
            sum += S[i * D_v + j] * q_t[i];
          }
          out_t[j] = sum;
        }
      }
    }
  }
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest, TrilInvKernelNameAndVersion) {
  TrilInvCustomOpKernel kernel;
  EXPECT_EQ(kernel.OpName(), "gdn_tril_inv");
  EXPECT_EQ(kernel.OpVersion(), 1);
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest, GatedDeltaUpdateKernelNameAndVersion) {
  GatedDeltaUpdateCustomOpKernel kernel;
  EXPECT_EQ(kernel.OpName(), "gated_delta_update");
  EXPECT_EQ(kernel.OpVersion(), 1);
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest, TrilInvKernelComputation2x2) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));

  TrilInvCustomOpKernel kernel;

  auto tensor_type = MakeRankedTensorType<float>({1, 2, 2});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_buffer,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  tensor_type, sizeof(float) * 4));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto output_buffer,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  tensor_type, sizeof(float) * 4));

  // Lower triangular matrix A:
  // [0, 0]
  // [2, 0]
  // Inversion (I + A)^(-1) is [1, 0; 2, 1] for strictly lower triangular
  // forward substitution
  const std::vector<float> input_data = {0.0f, 0.0f, 2.0f, 0.0f};
  ASSERT_TRUE(input_buffer.Write<float>(absl::MakeConstSpan(input_data)));

  std::vector<Layout> in_layouts = {Layout(Dimensions({1, 2, 2}))};
  std::vector<Layout> out_layouts = {Layout(Dimensions({1, 2, 2}))};
  EXPECT_TRUE(kernel.GetOutputLayouts(in_layouts, out_layouts));

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(input_buffer));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(output_buffer));

  EXPECT_TRUE(kernel.Run(inputs, outputs));

  LITERT_ASSERT_OK_AND_ASSIGN(auto lock_and_addr,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[0], TensorBuffer::LockMode::kRead));
  auto output_span = absl::MakeSpan(lock_and_addr.second, 4);

  const std::vector<float> expected_data = {1.0f, 0.0f, 2.0f, 1.0f};
  EXPECT_THAT(output_span, Pointwise(FloatNear(1e-5f), expected_data));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest, TrilInvKernelComputation4x4) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));

  TrilInvCustomOpKernel kernel;

  auto tensor_type = MakeRankedTensorType<float>({1, 1, 4, 4});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto input_buffer,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  tensor_type, sizeof(float) * 16));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto output_buffer,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  tensor_type, sizeof(float) * 16));

  const std::vector<float> input_data = {
      0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f,
      0.2f, 0.3f, 0.0f, 0.0f, 0.1f, 0.4f, 0.6f, 0.0f,
  };
  ASSERT_TRUE(input_buffer.Write<float>(absl::MakeConstSpan(input_data)));

  std::vector<Layout> in_layouts = {Layout(Dimensions({1, 1, 4, 4}))};
  std::vector<Layout> out_layouts = {Layout(Dimensions({1, 1, 4, 4}))};
  EXPECT_TRUE(kernel.GetOutputLayouts(in_layouts, out_layouts));

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(input_buffer));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(output_buffer));

  EXPECT_TRUE(kernel.Run(inputs, outputs));

  LITERT_ASSERT_OK_AND_ASSIGN(auto lock_and_addr,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[0], TensorBuffer::LockMode::kRead));
  auto output_span = absl::MakeSpan(lock_and_addr.second, 16);

  // Reference forward substitution:
  // row 0: [1, 0, 0, 0]
  // row 1: [0.5, 1, 0, 0]
  // row 2: [0.2 + 0.3*0.5 = 0.35, 0.3, 1, 0]
  // row 3: [0.1 + 0.4*0.5 + 0.6*0.35 = 0.51, 0.4 + 0.6*0.3 = 0.58, 0.6, 1]
  const std::vector<float> expected_data = {
      1.0f,  0.0f, 0.0f, 0.0f, 0.5f,  1.0f,  0.0f, 0.0f,
      0.35f, 0.3f, 1.0f, 0.0f, 0.51f, 0.58f, 0.6f, 1.0f,
  };
  EXPECT_THAT(output_span, Pointwise(FloatNear(1e-5f), expected_data));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest, SingleTokenDecodeExactGoldenMath) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));

  GatedDeltaUpdateCustomOpKernel kernel;

  // B=1, H=1, N=1, D_k=2, D_v=2
  auto q_type = MakeRankedTensorType<float>({1, 1, 1, 2});
  auto v_type = MakeRankedTensorType<float>({1, 1, 1, 2});
  auto beta_type = MakeRankedTensorType<float>({1, 1, 1});
  auto rec_type = MakeRankedTensorType<float>({1, 1, 2, 2});

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto q_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * 2));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto k_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * 2));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto v_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * 2));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto beta_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * 1));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto g_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * 1));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * 4));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto out_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * 2));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * 4));

  // Hand-derived values:
  // S_prev = [1, 2; 3, 4]
  // g = 0 (decay = 1.0) -> S' = [1, 2; 3, 4]
  // k = [1, 0]^T
  // kv_mem = S'^T * k = [1, 2]^T
  // v = [3, 4]^T, beta = 0.5
  // delta = (v - kv_mem) * beta = ([3, 4] - [1, 2]) * 0.5 = [1, 1]^T
  // S_new = S' + k * delta^T = [1, 2; 3, 4] + [1, 1; 0, 0] = [2, 3; 3, 4]
  // q = [0, 1]^T
  // y = S_new^T * q = [3, 4]^T
  const std::vector<float> q_data = {0.0f, 1.0f};
  const std::vector<float> k_data = {1.0f, 0.0f};
  const std::vector<float> v_data = {3.0f, 4.0f};
  const std::vector<float> beta_data = {0.5f};
  const std::vector<float> g_data = {0.0f};
  const std::vector<float> rec_data = {1.0f, 2.0f, 3.0f, 4.0f};

  ASSERT_TRUE(q_buf.Write<float>(absl::MakeConstSpan(q_data)));
  ASSERT_TRUE(k_buf.Write<float>(absl::MakeConstSpan(k_data)));
  ASSERT_TRUE(v_buf.Write<float>(absl::MakeConstSpan(v_data)));
  ASSERT_TRUE(beta_buf.Write<float>(absl::MakeConstSpan(beta_data)));
  ASSERT_TRUE(g_buf.Write<float>(absl::MakeConstSpan(g_data)));
  ASSERT_TRUE(rec_buf.Write<float>(absl::MakeConstSpan(rec_data)));

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(q_buf));
  inputs.push_back(std::move(k_buf));
  inputs.push_back(std::move(v_buf));
  inputs.push_back(std::move(beta_buf));
  inputs.push_back(std::move(g_buf));
  inputs.push_back(std::move(rec_buf));

  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(out_buf));
  outputs.push_back(std::move(new_rec_buf));

  std::vector<Layout> in_layouts = {
      Layout(Dimensions({1, 1, 1, 2})), Layout(Dimensions({1, 1, 1, 2})),
      Layout(Dimensions({1, 1, 1, 2})), Layout(Dimensions({1, 1, 1})),
      Layout(Dimensions({1, 1, 1})),    Layout(Dimensions({1, 1, 2, 2}))};
  std::vector<Layout> out_layouts = {Layout(Dimensions({1, 1, 1, 2})),
                                     Layout(Dimensions({1, 1, 2, 2}))};
  EXPECT_TRUE(kernel.GetOutputLayouts(in_layouts, out_layouts));
  EXPECT_TRUE(kernel.Run(inputs, outputs));

  LITERT_ASSERT_OK_AND_ASSIGN(auto out_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[0], TensorBuffer::LockMode::kRead));
  LITERT_ASSERT_OK_AND_ASSIGN(auto state_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[1], TensorBuffer::LockMode::kRead));

  auto out_span = absl::MakeSpan(out_lock.second, 2);
  auto state_span = absl::MakeSpan(state_lock.second, 4);

  const std::vector<float> expected_out = {3.0f, 4.0f};
  const std::vector<float> expected_state = {2.0f, 3.0f, 3.0f, 4.0f};

  EXPECT_THAT(out_span, Pointwise(FloatNear(1e-5f), expected_out));
  EXPECT_THAT(state_span, Pointwise(FloatNear(1e-5f), expected_state));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest,
     MultiBatchMultiHeadMultiStepRecurrent) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));

  GatedDeltaUpdateCustomOpKernel kernel;

  const int B = 2;
  const int H = 2;
  const int N = 8;
  const int D_k = 4;
  const int D_v = 4;

  auto q_type = MakeRankedTensorType<float>({B, H, N, D_k});
  auto v_type = MakeRankedTensorType<float>({B, H, N, D_v});
  auto beta_type = MakeRankedTensorType<float>({B, H, N});
  auto rec_type = MakeRankedTensorType<float>({B, H, D_k, D_v});

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto q_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto k_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto v_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto beta_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto g_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto out_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));

  std::vector<float> q_data(B * H * N * D_k);
  std::vector<float> k_data(B * H * N * D_k);
  std::vector<float> v_data(B * H * N * D_v);
  std::vector<float> beta_data(B * H * N);
  std::vector<float> g_data(B * H * N);
  std::vector<float> rec_data(B * H * D_k * D_v);

  for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = std::sin(i * 0.1f);
  for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = std::cos(i * 0.2f);
  for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = std::sin(i * 0.3f);
  for (size_t i = 0; i < beta_data.size(); ++i)
    beta_data[i] = 0.5f + 0.4f * std::sin(i * 0.4f);
  for (size_t i = 0; i < g_data.size(); ++i)
    g_data[i] = -0.1f * std::abs(std::cos(i * 0.5f));
  for (size_t i = 0; i < rec_data.size(); ++i)
    rec_data[i] = 0.1f * std::sin(i * 0.6f);

  ASSERT_TRUE(q_buf.Write<float>(absl::MakeConstSpan(q_data)));
  ASSERT_TRUE(k_buf.Write<float>(absl::MakeConstSpan(k_data)));
  ASSERT_TRUE(v_buf.Write<float>(absl::MakeConstSpan(v_data)));
  ASSERT_TRUE(beta_buf.Write<float>(absl::MakeConstSpan(beta_data)));
  ASSERT_TRUE(g_buf.Write<float>(absl::MakeConstSpan(g_data)));
  ASSERT_TRUE(rec_buf.Write<float>(absl::MakeConstSpan(rec_data)));

  std::vector<float> golden_out;
  std::vector<float> golden_final_state;
  ComputeGoldenRecurrentGatedDelta(q_data, k_data, v_data, beta_data, g_data,
                                   rec_data, golden_out, golden_final_state, B,
                                   H, N, D_k, D_v);

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(q_buf));
  inputs.push_back(std::move(k_buf));
  inputs.push_back(std::move(v_buf));
  inputs.push_back(std::move(beta_buf));
  inputs.push_back(std::move(g_buf));
  inputs.push_back(std::move(rec_buf));

  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(out_buf));
  outputs.push_back(std::move(new_rec_buf));

  std::vector<Layout> in_layouts = {
      Layout(Dimensions({B, H, N, D_k})), Layout(Dimensions({B, H, N, D_k})),
      Layout(Dimensions({B, H, N, D_v})), Layout(Dimensions({B, H, N})),
      Layout(Dimensions({B, H, N})),      Layout(Dimensions({B, H, D_k, D_v}))};
  std::vector<Layout> out_layouts = {Layout(Dimensions({B, H, N, D_v})),
                                     Layout(Dimensions({B, H, D_k, D_v}))};
  EXPECT_TRUE(kernel.GetOutputLayouts(in_layouts, out_layouts));
  EXPECT_TRUE(kernel.Run(inputs, outputs));

  LITERT_ASSERT_OK_AND_ASSIGN(auto out_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[0], TensorBuffer::LockMode::kRead));
  LITERT_ASSERT_OK_AND_ASSIGN(auto state_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[1], TensorBuffer::LockMode::kRead));

  auto out_span = absl::MakeSpan(out_lock.second, golden_out.size());
  auto state_span =
      absl::MakeSpan(state_lock.second, golden_final_state.size());

  EXPECT_THAT(out_span, Pointwise(FloatNear(1e-4f), golden_out));
  EXPECT_THAT(state_span, Pointwise(FloatNear(1e-4f), golden_final_state));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest,
     GqaRatio2MultiBatchMultiStepRecurrent) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));

  GatedDeltaUpdateCustomOpKernel kernel;

  const int B = 2;
  const int H = 4;    // value heads
  const int H_k = 2;  // key/query heads (GQA ratio = 2)
  const int N = 8;
  const int D_k = 4;
  const int D_v = 4;

  auto q_type = MakeRankedTensorType<float>({B, H_k, N, D_k});
  auto v_type = MakeRankedTensorType<float>({B, H, N, D_v});
  auto beta_type = MakeRankedTensorType<float>({B, H, N});
  auto rec_type = MakeRankedTensorType<float>({B, H, D_k, D_v});

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto q_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H_k * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto k_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H_k * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto v_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto beta_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto g_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto out_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));

  std::vector<float> q_data(B * H_k * N * D_k);
  std::vector<float> k_data(B * H_k * N * D_k);
  std::vector<float> v_data(B * H * N * D_v);
  std::vector<float> beta_data(B * H * N);
  std::vector<float> g_data(B * H * N);
  std::vector<float> rec_data(B * H * D_k * D_v);

  for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = std::sin(i * 0.13f);
  for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = std::cos(i * 0.17f);
  for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = std::sin(i * 0.23f);
  for (size_t i = 0; i < beta_data.size(); ++i)
    beta_data[i] = 0.5f + 0.4f * std::sin(i * 0.31f);
  for (size_t i = 0; i < g_data.size(); ++i)
    g_data[i] = -0.1f * std::abs(std::cos(i * 0.41f));
  for (size_t i = 0; i < rec_data.size(); ++i)
    rec_data[i] = 0.1f * std::sin(i * 0.53f);

  ASSERT_TRUE(q_buf.Write<float>(absl::MakeConstSpan(q_data)));
  ASSERT_TRUE(k_buf.Write<float>(absl::MakeConstSpan(k_data)));
  ASSERT_TRUE(v_buf.Write<float>(absl::MakeConstSpan(v_data)));
  ASSERT_TRUE(beta_buf.Write<float>(absl::MakeConstSpan(beta_data)));
  ASSERT_TRUE(g_buf.Write<float>(absl::MakeConstSpan(g_data)));
  ASSERT_TRUE(rec_buf.Write<float>(absl::MakeConstSpan(rec_data)));

  std::vector<float> golden_out;
  std::vector<float> golden_final_state;
  ComputeGoldenRecurrentGatedDelta(q_data, k_data, v_data, beta_data, g_data,
                                   rec_data, golden_out, golden_final_state, B,
                                   H, N, D_k, D_v, H_k);

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(q_buf));
  inputs.push_back(std::move(k_buf));
  inputs.push_back(std::move(v_buf));
  inputs.push_back(std::move(beta_buf));
  inputs.push_back(std::move(g_buf));
  inputs.push_back(std::move(rec_buf));

  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(out_buf));
  outputs.push_back(std::move(new_rec_buf));

  std::vector<Layout> in_layouts = {Layout(Dimensions({B, H_k, N, D_k})),
                                    Layout(Dimensions({B, H_k, N, D_k})),
                                    Layout(Dimensions({B, H, N, D_v})),
                                    Layout(Dimensions({B, H, N})),
                                    Layout(Dimensions({B, H, N})),
                                    Layout(Dimensions({B, H, D_k, D_v}))};
  std::vector<Layout> out_layouts(2);
  EXPECT_TRUE(kernel.GetOutputLayouts(in_layouts, out_layouts));
  EXPECT_EQ(out_layouts[0].Dimensions(), Dimensions({B, H, N, D_v}));
  EXPECT_EQ(out_layouts[1].Dimensions(), Dimensions({B, H, D_k, D_v}));
  EXPECT_TRUE(kernel.Run(inputs, outputs));

  LITERT_ASSERT_OK_AND_ASSIGN(auto out_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[0], TensorBuffer::LockMode::kRead));
  LITERT_ASSERT_OK_AND_ASSIGN(auto state_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[1], TensorBuffer::LockMode::kRead));

  auto out_span = absl::MakeSpan(out_lock.second, golden_out.size());
  auto state_span =
      absl::MakeSpan(state_lock.second, golden_final_state.size());

  EXPECT_THAT(out_span, Pointwise(FloatNear(1e-4f), golden_out));
  EXPECT_THAT(state_span, Pointwise(FloatNear(1e-4f), golden_final_state));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest,
     GqaRatio3RecurrentAndChunkedParityAndClamping) {
  // B=1, H=6, H_k=2 (GQA ratio = 3, matching Qwen 27B 48/16), N=72 (> 64 chunk)
  const int B = 1;
  const int H = 6;
  const int H_k = 2;
  const int N = 72;
  const int D_k = 4;
  const int D_v = 4;

  std::vector<float> q_data(B * H_k * N * D_k);
  std::vector<float> k_data(B * H_k * N * D_k);
  std::vector<float> v_data(B * H * N * D_v);
  std::vector<float> beta_data(B * H * N);
  std::vector<float> g_data(B * H * N);
  std::vector<float> rec_data(B * H * D_k * D_v);

  for (size_t i = 0; i < q_data.size(); ++i)
    q_data[i] = 0.2f * std::sin(i * 0.1f);
  for (size_t i = 0; i < k_data.size(); ++i)
    k_data[i] = 0.2f * std::cos(i * 0.2f);
  for (size_t i = 0; i < v_data.size(); ++i)
    v_data[i] = 0.2f * std::sin(i * 0.3f);
  for (size_t i = 0; i < beta_data.size(); ++i) {
    // Include some negative values to verify beta clamping to 0.0
    beta_data[i] = (i % 7 == 0) ? -0.25f : (0.3f + 0.2f * std::sin(i * 0.4f));
  }
  for (size_t i = 0; i < g_data.size(); ++i) {
    // Include some positive values to verify g clamping to 0.0 (decay = 1.0)
    g_data[i] = (i % 11 == 0) ? 0.5f : (-0.05f * std::abs(std::cos(i * 0.5f)));
  }
  for (size_t i = 0; i < rec_data.size(); ++i)
    rec_data[i] = 0.1f * std::sin(i * 0.6f);

  std::vector<float> golden_out;
  std::vector<float> golden_state;
  ComputeGoldenRecurrentGatedDelta(q_data, k_data, v_data, beta_data, g_data,
                                   rec_data, golden_out, golden_state, B, H, N,
                                   D_k, D_v, H_k);

  std::vector<float> rec_out(B * H * N * D_v);
  std::vector<float> rec_state(B * H * D_k * D_v);
  ComputeGatedDeltaUpdateRecurrent(
      q_data.data(), k_data.data(), v_data.data(), beta_data.data(),
      g_data.data(), rec_data.data(), rec_out.data(), rec_state.data(), B, H, N,
      D_k, D_v, H_k);

  std::vector<float> chunked_out(B * H * N * D_v);
  std::vector<float> chunked_state(B * H * D_k * D_v);
  ComputeGatedDeltaUpdateChunked(
      q_data.data(), k_data.data(), v_data.data(), beta_data.data(),
      g_data.data(), rec_data.data(), chunked_out.data(), chunked_state.data(),
      B, H, N, D_k, D_v, H_k);

  EXPECT_THAT(rec_out, Pointwise(FloatNear(1e-4f), golden_out));
  EXPECT_THAT(rec_state, Pointwise(FloatNear(1e-4f), golden_state));
  EXPECT_THAT(chunked_out, Pointwise(FloatNear(1e-4f), golden_out));
  EXPECT_THAT(chunked_state, Pointwise(FloatNear(1e-4f), golden_state));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest, ValidLenSkipsRightPaddedTokens) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));

  GatedDeltaUpdateCustomOpKernel kernel;

  const int B = 1;
  const int H = 1;
  const int N = 4;
  const int D_k = 2;
  const int D_v = 2;
  const int valid_steps = 2;

  auto q_type = MakeRankedTensorType<float>({B, H, N, D_k});
  auto v_type = MakeRankedTensorType<float>({B, H, N, D_v});
  auto beta_type = MakeRankedTensorType<float>({B, H, N});
  auto rec_type = MakeRankedTensorType<float>({B, H, D_k, D_v});
  auto valid_len_type = MakeRankedTensorType<int32_t>({B});

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto q_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto k_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto v_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto beta_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto g_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto valid_len_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  valid_len_type, sizeof(int32_t) * B));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto out_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));

  std::vector<float> q_data(B * H * N * D_k);
  std::vector<float> k_data(B * H * N * D_k);
  std::vector<float> v_data(B * H * N * D_v);
  std::vector<float> beta_data(B * H * N, 0.5f);
  std::vector<float> g_data(B * H * N, -0.1f);
  std::vector<float> rec_data = {1.0f, 0.5f, -0.5f, 1.0f};
  std::vector<int32_t> valid_len_data = {valid_steps};

  for (size_t i = 0; i < q_data.size(); ++i) q_data[i] = 0.3f * (i + 1);
  for (size_t i = 0; i < k_data.size(); ++i) k_data[i] = 0.2f * (i + 1);
  for (size_t i = 0; i < v_data.size(); ++i) v_data[i] = 0.4f * (i + 1);

  ASSERT_TRUE(q_buf.Write<float>(absl::MakeConstSpan(q_data)));
  ASSERT_TRUE(k_buf.Write<float>(absl::MakeConstSpan(k_data)));
  ASSERT_TRUE(v_buf.Write<float>(absl::MakeConstSpan(v_data)));
  ASSERT_TRUE(beta_buf.Write<float>(absl::MakeConstSpan(beta_data)));
  ASSERT_TRUE(g_buf.Write<float>(absl::MakeConstSpan(g_data)));
  ASSERT_TRUE(rec_buf.Write<float>(absl::MakeConstSpan(rec_data)));
  ASSERT_TRUE(
      valid_len_buf.Write<int32_t>(absl::MakeConstSpan(valid_len_data)));

  // Golden over only the first `valid_steps` tokens
  std::vector<float> q_valid(q_data.begin(),
                             q_data.begin() + valid_steps * D_k);
  std::vector<float> k_valid(k_data.begin(),
                             k_data.begin() + valid_steps * D_k);
  std::vector<float> v_valid(v_data.begin(),
                             v_data.begin() + valid_steps * D_v);
  std::vector<float> beta_valid(beta_data.begin(),
                                beta_data.begin() + valid_steps);
  std::vector<float> g_valid(g_data.begin(), g_data.begin() + valid_steps);
  std::vector<float> golden_valid_out;
  std::vector<float> golden_final_state;
  ComputeGoldenRecurrentGatedDelta(
      q_valid, k_valid, v_valid, beta_valid, g_valid, rec_data,
      golden_valid_out, golden_final_state, B, H, valid_steps, D_k, D_v);

  std::vector<float> expected_out = golden_valid_out;
  expected_out.resize(B * H * N * D_v, 0.0f);  // right-padded tokens are zeroed

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(q_buf));
  inputs.push_back(std::move(k_buf));
  inputs.push_back(std::move(v_buf));
  inputs.push_back(std::move(beta_buf));
  inputs.push_back(std::move(g_buf));
  inputs.push_back(std::move(rec_buf));
  inputs.push_back(std::move(valid_len_buf));

  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(out_buf));
  outputs.push_back(std::move(new_rec_buf));

  std::vector<Layout> in_layouts = {Layout(Dimensions({B, H, N, D_k})),
                                    Layout(Dimensions({B, H, N, D_k})),
                                    Layout(Dimensions({B, H, N, D_v})),
                                    Layout(Dimensions({B, H, N})),
                                    Layout(Dimensions({B, H, N})),
                                    Layout(Dimensions({B, H, D_k, D_v})),
                                    Layout(Dimensions({B}))};
  std::vector<Layout> out_layouts(2);
  EXPECT_TRUE(kernel.GetOutputLayouts(in_layouts, out_layouts));
  EXPECT_TRUE(kernel.Run(inputs, outputs));

  LITERT_ASSERT_OK_AND_ASSIGN(auto out_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[0], TensorBuffer::LockMode::kRead));
  LITERT_ASSERT_OK_AND_ASSIGN(auto state_lock,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[1], TensorBuffer::LockMode::kRead));

  auto out_span = absl::MakeSpan(out_lock.second, expected_out.size());
  auto state_span =
      absl::MakeSpan(state_lock.second, golden_final_state.size());

  EXPECT_THAT(out_span, Pointwise(FloatNear(1e-5f), expected_out));
  EXPECT_THAT(state_span, Pointwise(FloatNear(1e-5f), golden_final_state));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest, ValidLenMismatchedBatchSizeRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));

  GatedDeltaUpdateCustomOpKernel kernel;

  const int B = 2;
  const int H = 1;
  const int N = 4;
  const int D_k = 2;
  const int D_v = 2;

  auto q_type = MakeRankedTensorType<float>({B, H, N, D_k});
  auto v_type = MakeRankedTensorType<float>({B, H, N, D_v});
  auto beta_type = MakeRankedTensorType<float>({B, H, N});
  auto rec_type = MakeRankedTensorType<float>({B, H, D_k, D_v});
  auto valid_len_type = MakeRankedTensorType<int32_t>({1});

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto q_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto k_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, q_type,
                                  sizeof(float) * B * H * N * D_k));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto v_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto beta_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto g_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, beta_type,
                                  sizeof(float) * B * H * N));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto valid_len_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  valid_len_type, sizeof(int32_t) * 1));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto out_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, v_type,
                                  sizeof(float) * B * H * N * D_v));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto new_rec_buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, rec_type,
                                  sizeof(float) * B * H * D_k * D_v));

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(q_buf));
  inputs.push_back(std::move(k_buf));
  inputs.push_back(std::move(v_buf));
  inputs.push_back(std::move(beta_buf));
  inputs.push_back(std::move(g_buf));
  inputs.push_back(std::move(rec_buf));
  inputs.push_back(std::move(valid_len_buf));

  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(out_buf));
  outputs.push_back(std::move(new_rec_buf));

  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

TEST(GatedDeltaUpdateLiteRtCustomOpTest,
     RegisterGatedDeltaNetCustomOpsSucceeds) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  EXPECT_TRUE(RegisterGatedDeltaNetCustomOps(options));
}

// ---------------------------------------------------------------------------
// Cross-tensor element-count regression cases.
//
// ComputeGatedDeltaUpdateRecurrent walks every operand with strides built from
// the scalar geometry (B, H, H_k, N, D_k, D_v) taken from q and v. Each operand
// must therefore hold exactly the element count those strides produce, and the
// kernel does not check that. These cases pin the wrapper-level checks.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Cross-tensor element-count regression cases.
//
// ComputeGatedDeltaUpdateRecurrent walks every operand with strides built from
// the scalar geometry (B, H, H_k, N, D_k, D_v) taken from q and v. Each operand
// must therefore hold exactly the element count those strides produce, and the
// kernel itself does not check that. These cases pin the wrapper-level checks.
// ---------------------------------------------------------------------------

namespace oob {

struct Buffers {
  TensorBuffer q, k, v, beta, g, rec, out, new_rec;
};

inline size_t Product(const Dimensions& dims) {
  size_t n = 1;
  for (int d : dims) n *= static_cast<size_t>(d);
  return n;
}

// Each operand is given its own dims, so a case can declare an extent that
// disagrees with the strides the kernel derives from q and v.
inline Expected<Buffers> MakeBuffers(Environment& env, const Dimensions& q,
                                     const Dimensions& k, const Dimensions& v,
                                     const Dimensions& beta,
                                     const Dimensions& g,
                                     const Dimensions& rec,
                                     const Dimensions& out,
                                     const Dimensions& new_rec) {
  auto make = [&env](const Dimensions& dims) -> Expected<TensorBuffer> {
    RankedTensorType type = MakeRankedTensorType<float>(dims);
    return TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory, type,
                                       sizeof(float) * Product(dims));
  };

  Buffers b;
  LITERT_ASSIGN_OR_RETURN(b.q, make(q));
  LITERT_ASSIGN_OR_RETURN(b.k, make(k));
  LITERT_ASSIGN_OR_RETURN(b.v, make(v));
  LITERT_ASSIGN_OR_RETURN(b.beta, make(beta));
  LITERT_ASSIGN_OR_RETURN(b.g, make(g));
  LITERT_ASSIGN_OR_RETURN(b.rec, make(rec));
  LITERT_ASSIGN_OR_RETURN(b.out, make(out));
  LITERT_ASSIGN_OR_RETURN(b.new_rec, make(new_rec));
  return b;
}

// Real on-device geometry for the recurrent path: one token, 16 heads, head
// dims 128, so the rec state extent is 16 * 128 * 128 = 262144 floats.
struct Geo {
  int B, H, H_k, N, D_k, D_v;
};

inline void Fill(TensorBuffer& buf, size_t n) {
  std::vector<float> data(n);
  for (size_t i = 0; i < n; ++i) data[i] = 0.5f + 0.001f * i;
  LITERT_ASSERT_OK(buf.Write<float>(absl::MakeConstSpan(data)));
}

}  // namespace oob

// rec_state holds fewer than B * H * D_k * D_v floats. Device fault family:
// truncated rec_state (d3/d8/d32/d64/d127 in the on-device run).
TEST(GatedDeltaUpdateLiteRtCustomOpTest, TruncatedRecStateRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{1, 16, 16, 1, 128, 128};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions vd{g.B, g.H, g.N, g.D_v};
  const Dimensions sd{g.B, g.H, g.N};

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto b, oob::MakeBuffers(env, qk, qk, vd, sd, sd,
                               /*rec=*/{g.B, g.H, g.D_k, 3},
                               /*out=*/vd,
                               /*new_rec=*/{g.B, g.H, g.D_k, g.D_v}));
  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

// new_rec is the output mirror of rec_state and is written with the same
// scalar-derived stride, so it is checked the same way.
TEST(GatedDeltaUpdateLiteRtCustomOpTest, TruncatedNewRecRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{1, 16, 16, 1, 128, 128};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions vd{g.B, g.H, g.N, g.D_v};
  const Dimensions sd{g.B, g.H, g.N};
  const Dimensions rd{g.B, g.H, g.D_k, g.D_v};

  LITERT_ASSERT_OK_AND_ASSIGN(auto b,
                              oob::MakeBuffers(env, qk, qk, vd, sd, sd, rd, vd,
                                               /*new_rec=*/{g.B, g.H, g.D_k, 3}));
  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

// k_t holds half the elements the q/k stride walks (gdn-kt).
TEST(GatedDeltaUpdateLiteRtCustomOpTest, TruncatedKRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{2, 2, 2, 8, 4, 4};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions vd{g.B, g.H, g.N, g.D_v};
  const Dimensions sd{g.B, g.H, g.N};
  const Dimensions rd{g.B, g.H, g.D_k, g.D_v};

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto b, oob::MakeBuffers(env, qk, /*k=*/{g.B, g.H_k, g.N, 2}, vd, sd, sd,
                               rd, vd, rd));
  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

// beta_t holds one element where B * H * N are walked (gdn-beta).
TEST(GatedDeltaUpdateLiteRtCustomOpTest, TruncatedBetaRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{2, 2, 2, 8, 4, 4};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions vd{g.B, g.H, g.N, g.D_v};
  const Dimensions sd{g.B, g.H, g.N};
  const Dimensions rd{g.B, g.H, g.D_k, g.D_v};

  LITERT_ASSERT_OK_AND_ASSIGN(auto b, oob::MakeBuffers(
                                          env, qk, qk, vd,
                                          /*beta=*/{g.B, g.H, 1}, sd, rd, vd,
                                          rd));
  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

// g_t holds one element where B * H * N are walked (gdn-beta sibling).
TEST(GatedDeltaUpdateLiteRtCustomOpTest, TruncatedGRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{2, 2, 2, 8, 4, 4};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions vd{g.B, g.H, g.N, g.D_v};
  const Dimensions sd{g.B, g.H, g.N};
  const Dimensions rd{g.B, g.H, g.D_k, g.D_v};

  LITERT_ASSERT_OK_AND_ASSIGN(auto b, oob::MakeBuffers(
                                          env, qk, qk, vd, sd,
                                          /*g=*/{g.B, g.H, 1}, rd, vd, rd));
  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

// N disagrees between v and the q/k/beta/g operands (gdn-n): the strides come
// from v, so the other operands walk past their own extents.
TEST(GatedDeltaUpdateLiteRtCustomOpTest, NMismatchRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{1, 2, 2, 4, 4, 4};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions sd{g.B, g.H, g.N};
  const Dimensions rd{g.B, g.H, g.D_k, g.D_v};

  LITERT_ASSERT_OK_AND_ASSIGN(auto b, oob::MakeBuffers(
                                          env, qk, qk,
                                          /*v=*/{g.B, g.H, 1, g.D_v}, sd, sd,
                                          rd, /*out=*/{g.B, g.H, 1, g.D_v}, rd));
  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

// H is not a multiple of H_k (gdn-gqa, H = 6 / H_k = 4). The kernel computes
// gqa_ratio = H / H_k truncated and indexes the q/k head table with
// bh_k = b * H_k + h / gqa_ratio, which leaves that table when H_k does not
// divide H. The composite ml_drift parser already rejects this; the direct
// LiteRt path must too.
TEST(GatedDeltaUpdateLiteRtCustomOpTest, NonDividingHkRejected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{1, 6, 4, 2, 4, 4};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions vd{g.B, g.H, g.N, g.D_v};
  const Dimensions sd{g.B, g.H, g.N};
  const Dimensions rd{g.B, g.H, g.D_k, g.D_v};

  LITERT_ASSERT_OK_AND_ASSIGN(auto b,
                              oob::MakeBuffers(env, qk, qk, vd, sd, sd, rd, vd,
                                               rd));
  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_FALSE(kernel.Run(inputs, outputs));
}

// Negative control: identical geometry with H divisible by H_k and every
// extent consistent runs clean.
TEST(GatedDeltaUpdateLiteRtCustomOpTest, ConsistentExtentsStillPass) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, litert::Environment::Create({}));
  GatedDeltaUpdateCustomOpKernel kernel;
  const oob::Geo g{1, 16, 16, 1, 128, 128};
  const Dimensions qk{g.B, g.H_k, g.N, g.D_k};
  const Dimensions vd{g.B, g.H, g.N, g.D_v};
  const Dimensions sd{g.B, g.H, g.N};
  const Dimensions rd{g.B, g.H, g.D_k, g.D_v};

  LITERT_ASSERT_OK_AND_ASSIGN(auto b, oob::MakeBuffers(env, qk, qk, vd, sd, sd,
                                                       rd, vd, rd));
  oob::Fill(b.q, oob::Product(qk));
  oob::Fill(b.k, oob::Product(qk));
  oob::Fill(b.v, oob::Product(vd));
  oob::Fill(b.beta, oob::Product(sd));
  oob::Fill(b.g, oob::Product(sd));
  oob::Fill(b.rec, oob::Product(rd));

  std::vector<TensorBuffer> inputs;
  inputs.push_back(std::move(b.q));
  inputs.push_back(std::move(b.k));
  inputs.push_back(std::move(b.v));
  inputs.push_back(std::move(b.beta));
  inputs.push_back(std::move(b.g));
  inputs.push_back(std::move(b.rec));
  std::vector<TensorBuffer> outputs;
  outputs.push_back(std::move(b.out));
  outputs.push_back(std::move(b.new_rec));
  EXPECT_TRUE(kernel.Run(inputs, outputs));

}
}  // namespace
}  // namespace gated_delta_net
}  // namespace litert
