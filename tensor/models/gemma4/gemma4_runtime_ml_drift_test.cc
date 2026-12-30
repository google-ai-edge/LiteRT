/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// GPU (ML Drift / OpenCL & Metal) runtime tests for the Gemma 4 decoder on
// `common::MlDriftRuntimeBackend<Gemma4ModelTraits>`:
//   - E2B/E4B-style hybrid sliding + full attention with Per-Layer Input
//     Embeddings (PLE), KV cache sharing, and double-wide MLP;
//   - 26B-A4B-style parallel Sparse GeGLU Mixture-of-Experts (`router.norm`,
//     `router.scale`, `per_expert_scale`, Softmax top-k) and `attention_k_eq_v`
//     on full-attention layers across FP32, FP16, INT8 per-channel, and Q4_0.

#include <stdlib.h>

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::gemma4 {
namespace {

using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

using MlDriftBackend = common::MlDriftRuntimeBackend<Gemma4ModelTraits>;
using XnnpackBackend = common::XnnpackRuntimeBackend<Gemma4ModelTraits>;

Config TinyE2bConfig() {
  Config c;
  c.vocab_size = 64;
  c.hidden_size = 32;
  c.intermediate_size = 64;
  c.num_hidden_layers = 4;
  c.num_attention_heads = 2;
  c.num_key_value_heads = 1;
  c.num_global_key_value_heads = 1;
  c.head_dim = 16;
  c.global_head_dim = 32;
  c.sliding_window = 16;
  c.num_kv_shared_layers = 2;
  c.vocab_size_per_layer_input = 64;
  c.hidden_size_per_layer_input = 16;
  c.use_double_wide_mlp = true;
  c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                   LayerType::kLocalAttention, LayerType::kFullAttention};
  return c;
}

TEST(Gemma4MlDriftRuntimeTest, PleAndKvSharedMatchesCpuAndCarriesDeviceState) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config config = TinyE2bConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu_runtime,
                       Gemma4Runtime::CreateSynthetic(
                           config, {.max_seq_len = 8},
                           std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(auto gpu_runtime,
                       Gemma4Runtime::CreateSynthetic(
                           config, {.max_seq_len = 8},
                           std::make_unique<MlDriftBackend>()));

  const std::vector<int> full_tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu_runtime->Prefill(full_tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu_runtime->Prefill(full_tokens));
  ASSERT_THAT(gpu_logits, SizeIs(4u * 64u));
  EXPECT_THAT(gpu_logits, Pointwise(FloatNear(2e-3f), cpu_logits));

  // Decode from GPU-resident KV cache (shared by layers 2 and 3) reproduces
  // full prefill at position 3.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       gpu_runtime->Prefill({1, 3, 5}));
  ASSERT_THAT(prefix_logits, SizeIs(3u * 64u));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       gpu_runtime->Decode(2));
  ASSERT_THAT(decode_logits, SizeIs(64u));
  EXPECT_THAT(
      decode_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(gpu_logits).last(64)));

  // KV-only prefix prefill (`last_token_logits_only = true`) matches full
  // prefill's last-token logits and carries identical GPU KV caches into
  // subsequent Decode steps.
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> kv_only_logits,
      gpu_runtime->Prefill(full_tokens, /*last_token_logits_only=*/true));
  ASSERT_THAT(kv_only_logits, SizeIs(64u));
  EXPECT_THAT(
      kv_only_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(gpu_logits).last(64)));
}

TEST(Gemma4MlDriftRuntimeTest, Fp16ModePrefillAndDecodeAgree) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config config = TinyE2bConfig();
  ASSERT_OK_AND_ASSIGN(
      auto runtime, Gemma4Runtime::CreateSynthetic(
                        config, {.max_seq_len = 8},
                        std::make_unique<MlDriftBackend>(
                            common::MlDriftBackendOptions{.use_fp16 = true})));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill({1, 3, 5, 2}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       runtime->Prefill({1, 3, 5}));
  (void)prefix_logits;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       runtime->Decode(2));
  EXPECT_THAT(
      decode_logits,
      Pointwise(FloatNear(5e-2f), absl::MakeConstSpan(full_logits).last(64)));
}

Config TinyMoeConfig() {
  Config c;
  c.vocab_size = 64;
  c.hidden_size = 32;
  c.intermediate_size = 64;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.num_global_key_value_heads = 1;
  c.head_dim = 32;
  c.global_head_dim = 32;
  c.sliding_window = 16;
  c.attention_k_eq_v = true;
  c.num_kv_shared_layers = 0;
  c.hidden_size_per_layer_input = 0;
  c.use_double_wide_mlp = false;
  c.enable_moe_block = true;
  c.num_experts = 4;
  c.top_k_experts = 2;
  c.moe_intermediate_size = 32;
  c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention};
  return c;
}

TEST(Gemma4MlDriftRuntimeTest,
     MoeAndKEqVMatchesCpuAcrossQuantizationModesAndCarriesState) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config config = TinyMoeConfig();
  const std::vector<int> tokens = {1, 3, 5, 2};

  for (common::WeightQuantization q_scheme :
       {common::WeightQuantization::kNone,
        common::WeightQuantization::kInt8Channel,
        common::WeightQuantization::kQ4_0}) {
    ASSERT_OK_AND_ASSIGN(
        auto cpu_rt,
        Gemma4Runtime::CreateSynthetic(
            config, {.max_seq_len = 8, .weight_quantization = q_scheme},
            std::make_unique<XnnpackBackend>()));
    ASSERT_OK_AND_ASSIGN(
        auto gpu_rt,
        Gemma4Runtime::CreateSynthetic(
            config, {.max_seq_len = 8, .weight_quantization = q_scheme},
            std::make_unique<MlDriftBackend>(
                common::MlDriftBackendOptions{.use_fp16 = false})));

    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                         cpu_rt->Prefill(tokens));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                         gpu_rt->Prefill(tokens));
    const float cpu_gpu_tol =
        (q_scheme == common::WeightQuantization::kNone) ? 1e-3f : 8e-2f;
    EXPECT_THAT(gpu_logits, Pointwise(FloatNear(cpu_gpu_tol), cpu_logits));

    ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                         gpu_rt->Prefill({1, 3, 5}));
    (void)prefix_logits;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_dec, gpu_rt->Decode(2));
    EXPECT_THAT(gpu_dec, Pointwise(FloatNear(1e-4f),
                                   absl::MakeConstSpan(gpu_logits).last(64)));
  }
}

TEST(Gemma4MlDriftRuntimeTest,
     RealHeadDimsFusedAttentionMatchesCpuAcrossLocalGlobalKvSharedAndKEqV) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  Config config;
  config.vocab_size = 64;
  config.hidden_size = 64;
  config.intermediate_size = 64;
  config.num_hidden_layers = 4;
  config.num_attention_heads = 2;
  config.num_key_value_heads = 1;
  config.num_global_key_value_heads = 1;
  config.head_dim = 256;
  config.global_head_dim = 512;
  config.global_partial_rotary_factor = 0.25f;
  // `max_seq_len = 136` gives `cache_len = 135` during decode (`kv_len = 136 >=
  // 128`), exercising the Split-KV decode kernels for both `head_dim = 256`
  // (`d_slices = 64`) and `head_dim = 512` (`d_slices = 128`).
  config.sliding_window = 136;
  config.attention_k_eq_v = true;
  config.num_kv_shared_layers = 2;
  config.hidden_size_per_layer_input = 0;
  config.use_double_wide_mlp = false;
  config.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                        LayerType::kLocalAttention, LayerType::kFullAttention};

  ASSERT_OK_AND_ASSIGN(auto cpu_rt, Gemma4Runtime::CreateSynthetic(
                                        config, {.max_seq_len = 136},
                                        std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(auto gpu_rt, Gemma4Runtime::CreateSynthetic(
                                        config, {.max_seq_len = 136},
                                        std::make_unique<MlDriftBackend>()));

  const std::vector<int> full_tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu_rt->Prefill(full_tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu_rt->Prefill(full_tokens));
  EXPECT_THAT(gpu_logits, Pointwise(FloatNear(2e-3f), cpu_logits));

  // Verify decode (uses Split-KV `d_slices = 64 / 128` SDPA + `q_only` shared
  // KV) matches full prefill at the final token.
  ASSERT_OK(gpu_rt->Prefill({1, 3, 5}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       gpu_rt->Decode(2));
  EXPECT_THAT(
      decode_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(gpu_logits).last(64)));

  // Verify KV-only prefix prefill (`last_token_logits_only = true`) agrees too.
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> kv_only_logits,
      gpu_rt->Prefill(full_tokens, /*last_token_logits_only=*/true));
  EXPECT_THAT(
      kv_only_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(gpu_logits).last(64)));

  // Verify bucketed early-slice `Append` (uncached + cached chunks slicing
  // query/gate/mask before `GqaSdpaGate` on `last_owner`) matches full prefill
  // and subsequent decode.
  ASSERT_OK_AND_ASSIGN(auto bucket_rt,
                       Gemma4Runtime::CreateSynthetic(
                           config, {.max_seq_len = 136, .prefill_buckets = {2}},
                           std::make_unique<MlDriftBackend>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> bucket_logits,
                       bucket_rt->Append(full_tokens));
  EXPECT_THAT(
      bucket_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(gpu_logits).last(64)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_after, gpu_rt->Decode(7));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> bucket_after,
                       bucket_rt->Decode(7));
  EXPECT_THAT(bucket_after, Pointwise(FloatNear(1e-4f), ref_after));
}

TEST(Gemma4MlDriftRuntimeTest,
     EarlySliceLastOwnerWithPleMatchesFullPrefillAndMultiChunkAppend) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config config = TinyE2bConfig();
  const int vocab = config.vocab_size;
  const std::vector<int> tokens = {1, 3, 5, 2, 4, 6};

  ASSERT_OK_AND_ASSIGN(auto ref_rt, Gemma4Runtime::CreateSynthetic(
                                        config, {.max_seq_len = 16},
                                        std::make_unique<MlDriftBackend>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       ref_rt->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_dec, ref_rt->Decode(7));

  ASSERT_OK_AND_ASSIGN(
      auto bucket_rt,
      Gemma4Runtime::CreateSynthetic(
          config, {.max_seq_len = 16, .prefill_buckets = {4, 2}},
          std::make_unique<MlDriftBackend>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> bucket_logits,
                       bucket_rt->Append(tokens));
  EXPECT_THAT(bucket_logits,
              Pointwise(FloatNear(1e-4f),
                        absl::MakeConstSpan(full_logits).last(vocab)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> bucket_dec,
                       bucket_rt->Decode(7));
  EXPECT_THAT(bucket_dec, Pointwise(FloatNear(1e-4f), ref_dec));
}

// Restores `LRT_SDPA_DECODE` to its value at construction on scope exit.
class RestoreSdpaDecodeEnvOnExit {
 public:
  RestoreSdpaDecodeEnvOnExit() {
    if (const char* value = getenv(kName); value != nullptr) {
      saved_value_ = value;
    }
  }
  RestoreSdpaDecodeEnvOnExit(const RestoreSdpaDecodeEnvOnExit&) = delete;
  RestoreSdpaDecodeEnvOnExit& operator=(const RestoreSdpaDecodeEnvOnExit&) =
      delete;
  ~RestoreSdpaDecodeEnvOnExit() {
    if (saved_value_.has_value()) {
      setenv(kName, saved_value_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(kName);
    }
  }

 private:
  static constexpr char kName[] = "LRT_SDPA_DECODE";
  std::optional<std::string> saved_value_;
};

TEST(Gemma4MlDriftRuntimeTest,
     InlineQPrepKvSharedDecodeMatchesCpuAcrossDecodeSdpaKernels) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  // KV-shared local layer 2 (`head_dim = 256`, full RoPE, `gqa_ratio = 4`)
  // decodes through `inline_q_prep`. The default kernel fuses the Q prep into
  // 32-lane decode SDPA; `LRT_SDPA_DECODE=generic` materializes Q first and
  // runs the generic (`kv_len < 128`) and Split-KV (`kv_len >= 128`) kernels.
  Config config;
  config.vocab_size = 64;
  config.hidden_size = 64;
  config.intermediate_size = 64;
  config.num_hidden_layers = 4;
  config.num_attention_heads = 4;
  config.num_key_value_heads = 1;
  config.num_global_key_value_heads = 1;
  config.head_dim = 256;
  config.global_head_dim = 512;
  config.global_partial_rotary_factor = 0.25f;
  config.sliding_window = 136;
  config.attention_k_eq_v = false;
  config.num_kv_shared_layers = 2;
  config.hidden_size_per_layer_input = 0;
  config.use_double_wide_mlp = false;
  config.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                        LayerType::kLocalAttention, LayerType::kFullAttention};

  std::vector<int> long_prefix(130);
  for (int i = 0; i < 130; ++i) long_prefix[i] = (i * 7 + 1) % 64;
  const std::vector<int> short_prefix = {1, 3, 5, 2};

  ASSERT_OK_AND_ASSIGN(auto cpu_rt, Gemma4Runtime::CreateSynthetic(
                                        config, {.max_seq_len = 136},
                                        std::make_unique<XnnpackBackend>()));
  ASSERT_OK(cpu_rt->Prefill(short_prefix));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_short0, cpu_rt->Decode(11));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_short1, cpu_rt->Decode(23));
  ASSERT_OK(cpu_rt->Prefill(long_prefix));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_long, cpu_rt->Decode(19));

  const RestoreSdpaDecodeEnvOnExit restore_env;
  for (const char* mode : {"", "d128", "generic"}) {
    if (*mode == '\0') {
      unsetenv("LRT_SDPA_DECODE");
    } else {
      setenv("LRT_SDPA_DECODE", mode, /*overwrite=*/1);
    }
    ASSERT_OK_AND_ASSIGN(auto gpu_rt, Gemma4Runtime::CreateSynthetic(
                                          config, {.max_seq_len = 136},
                                          std::make_unique<MlDriftBackend>()));
    ASSERT_OK(gpu_rt->Prefill(short_prefix));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_short0,
                         gpu_rt->Decode(11));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_short1,
                         gpu_rt->Decode(23));
    ASSERT_OK(gpu_rt->Prefill(long_prefix));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_long, gpu_rt->Decode(19));
    EXPECT_THAT(gpu_short0, Pointwise(FloatNear(2e-3f), cpu_short0))
        << "LRT_SDPA_DECODE=" << mode;
    EXPECT_THAT(gpu_short1, Pointwise(FloatNear(2e-3f), cpu_short1))
        << "LRT_SDPA_DECODE=" << mode;
    EXPECT_THAT(gpu_long, Pointwise(FloatNear(2e-3f), cpu_long))
        << "LRT_SDPA_DECODE=" << mode;
  }
}

TEST(Gemma4MlDriftRuntimeTest,
     FusedRmsNormResidualRmsNormMatchesCpuAcrossDecodeAndCoalescedPrefill) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  // `hidden_size = 140` exercises `slices = 35` (not a multiple of `wg_z=32`)
  // and `seq_len = 20 >= 16` exercises the 2-D coalesced prefill path alongside
  // the 1-D register-resident decode path, with PLE and `layer_scalar`.
  Config config;
  config.vocab_size = 64;
  config.hidden_size = 140;
  config.intermediate_size = 64;
  config.num_hidden_layers = 4;
  config.num_attention_heads = 2;
  config.num_key_value_heads = 1;
  config.num_global_key_value_heads = 1;
  config.head_dim = 32;
  config.global_head_dim = 32;
  config.sliding_window = 32;
  config.num_kv_shared_layers = 2;
  config.hidden_size_per_layer_input = 16;
  config.use_double_wide_mlp = true;
  config.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                        LayerType::kLocalAttention, LayerType::kFullAttention};

  ASSERT_OK_AND_ASSIGN(auto cpu_rt, Gemma4Runtime::CreateSynthetic(
                                        config, {.max_seq_len = 32},
                                        std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(auto gpu_rt, Gemma4Runtime::CreateSynthetic(
                                        config, {.max_seq_len = 32},
                                        std::make_unique<MlDriftBackend>()));

  const std::vector<int> tokens = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                   11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu_rt->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu_rt->Prefill(tokens));
  EXPECT_THAT(gpu_logits, Pointwise(FloatNear(2e-3f), cpu_logits));

  const std::vector<int> prefix(tokens.begin(), tokens.end() - 1);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       gpu_rt->Prefill(prefix));
  (void)prefix_logits;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       gpu_rt->Decode(tokens.back()));
  EXPECT_THAT(
      decode_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(gpu_logits).last(64)));

  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> last_only_logits,
      gpu_rt->Prefill(tokens, /*last_token_logits_only=*/true));
  EXPECT_THAT(
      last_only_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(gpu_logits).last(64)));
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name)) {
      prev_ = prev;
    }
    if (value != nullptr) {
      setenv(name, value, /*overwrite=*/1);
    } else {
      unsetenv(name);
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
  ~ScopedEnv() {
    if (prev_.has_value()) {
      setenv(name_.c_str(), prev_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::optional<std::string> prev_;
};

Config RealHeadDimsGqaConfig(int num_kv_heads, int sliding_window) {
  Config c;
  c.vocab_size = 64;
  c.hidden_size = 64;
  c.intermediate_size = 64;
  c.num_hidden_layers = 4;
  c.num_attention_heads = 8;
  c.num_key_value_heads = num_kv_heads;
  c.num_global_key_value_heads = num_kv_heads;
  c.head_dim = 256;
  c.global_head_dim = 512;
  c.global_partial_rotary_factor = 0.25f;
  c.sliding_window = sliding_window;
  c.attention_k_eq_v = false;
  c.num_kv_shared_layers = 2;
  c.hidden_size_per_layer_input = 0;
  c.use_double_wide_mlp = false;
  c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                   LayerType::kLocalAttention, LayerType::kFullAttention};
  return c;
}

TEST(Gemma4MlDriftRuntimeTest,
     WgWideDecodeSdpaMatchesCpuAcrossHeadDimsAndGqaRatios) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  // `max_seq_len = 136`, `sliding_window = 16` exercises `splits > 1` on
  // global (`d_slices = 128`, `kv_len = 136`) and `splits == 1` + ring-buffer
  // wrap on local (`d_slices = 64`, `kv_len = 16`).
  const Config e2b_cfg = RealHeadDimsGqaConfig(/*num_kv_heads=*/1,
                                               /*sliding_window=*/16);
  std::vector<int> tokens(20);
  for (int i = 0; i < 20; ++i) tokens[i] = (i * 7 + 1) % 64;

  ASSERT_OK_AND_ASSIGN(auto cpu_rt, Gemma4Runtime::CreateSynthetic(
                                        e2b_cfg, {.max_seq_len = 136},
                                        std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_prefill,
                       cpu_rt->Prefill(tokens));
  (void)cpu_prefill;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_dec0, cpu_rt->Decode(11));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_dec1, cpu_rt->Decode(23));

  ScopedEnv env_decode("LRT_SDPA_DECODE", "wg_wide");
  for (const char* heads_str : {"2", "4", "8"}) {
    ScopedEnv env_heads("LRT_SDPA_DECODE_HEADS", heads_str);
    ASSERT_OK_AND_ASSIGN(
        auto gpu_rt,
        Gemma4Runtime::CreateSynthetic(
            e2b_cfg, {.max_seq_len = 136},
            std::make_unique<MlDriftBackend>(
                common::MlDriftBackendOptions{.use_fp16 = false})));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_prefill,
                         gpu_rt->Prefill(tokens));
    (void)gpu_prefill;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_dec0, gpu_rt->Decode(11));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_dec1, gpu_rt->Decode(23));
    EXPECT_THAT(gpu_dec0, Pointwise(FloatNear(2e-3f), cpu_dec0))
        << "heads=" << heads_str;
    EXPECT_THAT(gpu_dec1, Pointwise(FloatNear(2e-3f), cpu_dec1))
        << "heads=" << heads_str;
  }

  // Also verify E4B `gqa_ratio = 4` (`heads = 4`) in FP16 mode with large
  // sliding window (`splits > 1` on both local and global).
  const Config e4b_cfg = RealHeadDimsGqaConfig(/*num_kv_heads=*/2,
                                               /*sliding_window=*/136);
  ASSERT_OK_AND_ASSIGN(auto cpu_e4b, Gemma4Runtime::CreateSynthetic(
                                         e4b_cfg, {.max_seq_len = 136},
                                         std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_e4b_pre,
                       cpu_e4b->Prefill(tokens));
  (void)cpu_e4b_pre;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_e4b_dec,
                       cpu_e4b->Decode(19));

  ScopedEnv env_heads4("LRT_SDPA_DECODE_HEADS", "4");
  ASSERT_OK_AND_ASSIGN(
      auto gpu_e4b, Gemma4Runtime::CreateSynthetic(
                        e4b_cfg, {.max_seq_len = 136},
                        std::make_unique<MlDriftBackend>(
                            common::MlDriftBackendOptions{.use_fp16 = true})));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_e4b_pre,
                       gpu_e4b->Prefill(tokens));
  (void)gpu_e4b_pre;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_e4b_dec,
                       gpu_e4b->Decode(19));
  EXPECT_THAT(gpu_e4b_dec, Pointwise(FloatNear(5e-2f), cpu_e4b_dec));
}

TEST(Gemma4MlDriftRuntimeTest, CoalescedPrefillMatchesCpuAtNonMultipleSeqLen) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  // `seq_len = 37` is >= 32 and non-multiple of 32, exercising the 2-D
  // coalesced `rms_norm`, `gqa_qkv_prep_fused` (with full and partial RoPE +
  // `value_rms_norm`), and `per_layer_input_prep` kernels including tail
  // inactive work-items across `SyncThreads`.
  Config cfg = TinyE2bConfig();
  cfg.global_partial_rotary_factor = 0.5f;
  std::vector<int> tokens(37);
  for (int i = 0; i < 37; ++i) tokens[i] = (i * 7 + 1) % 64;

  ASSERT_OK_AND_ASSIGN(auto cpu_rt, Gemma4Runtime::CreateSynthetic(
                                        cfg, {.max_seq_len = 64},
                                        std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu_rt->Prefill(tokens));

  for (const bool use_fp16 : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        auto gpu_rt,
        Gemma4Runtime::CreateSynthetic(
            cfg, {.max_seq_len = 64},
            std::make_unique<MlDriftBackend>(
                common::MlDriftBackendOptions{.use_fp16 = use_fp16})));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                         gpu_rt->Prefill(tokens));
    EXPECT_THAT(gpu_logits,
                Pointwise(FloatNear(use_fp16 ? 5e-2f : 2e-3f), cpu_logits))
        << "use_fp16=" << use_fp16;
  }
}

TEST(Gemma4MlDriftRuntimeTest,
     InlineQPrepHeadDim128DecodeMatchesCpuAcrossWaveAndLocalFallback) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  // KV-shared layers 2 & 3 have `head_dim = 128` (`d_slices = 32`, `spt = 1`),
  // with full RoPE on local layer 2 and 50% proportional RoPE on global
  // layer 3.
  Config config;
  config.vocab_size = 64;
  config.hidden_size = 64;
  config.intermediate_size = 64;
  config.num_hidden_layers = 4;
  config.num_attention_heads = 4;
  config.num_key_value_heads = 1;
  config.num_global_key_value_heads = 1;
  config.head_dim = 128;
  config.global_head_dim = 128;
  config.global_partial_rotary_factor = 0.5f;
  config.sliding_window = 136;
  config.attention_k_eq_v = false;
  config.num_kv_shared_layers = 2;
  config.hidden_size_per_layer_input = 0;
  config.use_double_wide_mlp = false;
  config.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                        LayerType::kLocalAttention, LayerType::kFullAttention};

  std::vector<int> long_prefix(130);
  for (int i = 0; i < 130; ++i) long_prefix[i] = (i * 7 + 1) % 64;
  const std::vector<int> short_prefix = {1, 3, 5, 2};

  ASSERT_OK_AND_ASSIGN(auto cpu_rt, Gemma4Runtime::CreateSynthetic(
                                        config, {.max_seq_len = 136},
                                        std::make_unique<XnnpackBackend>()));
  ASSERT_OK(cpu_rt->Prefill(short_prefix));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_short, cpu_rt->Decode(11));
  ASSERT_OK(cpu_rt->Prefill(long_prefix));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_long, cpu_rt->Decode(19));

  struct Mode {
    const char* decode;
    const char* wave;
  };
  for (const Mode mode :
       {Mode{"d128", nullptr}, Mode{"d128", "0"}, Mode{"generic", nullptr}}) {
    ScopedEnv env_decode("LRT_SDPA_DECODE", mode.decode);
    ScopedEnv env_wave("LRT_SDPA_DECODE_WAVE", mode.wave);
    ASSERT_OK_AND_ASSIGN(auto gpu_rt, Gemma4Runtime::CreateSynthetic(
                                          config, {.max_seq_len = 136},
                                          std::make_unique<MlDriftBackend>()));
    ASSERT_OK(gpu_rt->Prefill(short_prefix));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_short,
                         gpu_rt->Decode(11));
    ASSERT_OK(gpu_rt->Prefill(long_prefix));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_long, gpu_rt->Decode(19));
    EXPECT_THAT(gpu_short, Pointwise(FloatNear(2e-3f), cpu_short))
        << "decode=" << mode.decode
        << " wave=" << (mode.wave ? mode.wave : "default");
    EXPECT_THAT(gpu_long, Pointwise(FloatNear(2e-3f), cpu_long))
        << "decode=" << mode.decode
        << " wave=" << (mode.wave ? mode.wave : "default");
  }
}

TEST(Gemma4MlDriftRuntimeTest, ChunkedPrefillMatchesCpu) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config config = TinyE2bConfig();
  const std::vector<int> prompt = {1, 2, 3, 4, 5, 6};
  ASSERT_OK_AND_ASSIGN(
      auto cpu_rt,
      Gemma4Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                                     std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> cpu_last,
      cpu_rt->Prefill(prompt, /*last_token_logits_only=*/true));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_dec, cpu_rt->Decode(7));

  ASSERT_OK_AND_ASSIGN(
      auto gpu_rt,
      Gemma4Runtime::CreateSynthetic(
          config, {.max_seq_len = 16, .prefill_chunk_size = 2},
          std::make_unique<MlDriftBackend>()));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> gpu_last,
      gpu_rt->Prefill(prompt, /*last_token_logits_only=*/true));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_dec, gpu_rt->Decode(7));
  EXPECT_THAT(gpu_last, Pointwise(FloatNear(2e-3f), cpu_last));
  EXPECT_THAT(gpu_dec, Pointwise(FloatNear(2e-3f), cpu_dec));
}
}  // namespace
}  // namespace litert::tensor::models::gemma4
